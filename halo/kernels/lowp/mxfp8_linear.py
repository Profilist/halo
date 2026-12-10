"""Bias-free linear layers on MXFP8 operands through cuBLASLt's block-scaled ``torch._scaled_mm``: the product and the
input gradient quantize both operands along their contraction axis (:mod:`halo.kernels.lowp.blocked_mxfp8`, whose
blocked scales are cuBLASLt's swizzled layout), the weight gradient stays bf16, and the weight is quantized from its
bf16 copy at each use. The input-gradient-only variant keeps the product bf16; the relu² variant takes the activation
into the product's row quantize."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F

from halo.fallbacks import record_fallback
from halo.kernels.lowp.blocked_mxfp8 import MX_BLOCK, quantize_relu_squared_rows, quantize_rows, quantize_weights
from halo.kernels.moe_gate_scale import relu_squared_grad

# cuBLASLt's FP8 GEMMs take operand extents in multiples of 16; MX blocks take the contraction axes in 32.
_ROW_MULTIPLE = 16


def product_operand(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``weight`` ``[N, K]`` as the MXFP8 operand of ``x @ weight.T``: quantized along ``K``, ``[K, N]`` contraction-major,
    with its scales, for :func:`mxfp8_mm`."""
    q, scales = quantize_rows(weight)
    return q.t(), scales.view(-1)


def input_grad_operand(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``weight`` ``[N, K]`` as the MXFP8 operand of ``grad @ weight``: quantized along ``N``, stored transposed so it is
    ``[N, K]`` contraction-major, with its scales, for :func:`mxfp8_mm`."""
    q, scales = quantize_weights(weight.unsqueeze(0), dim=-2, transposed=True)
    return q[0].t(), scales.view(-1)


def mxfp8_mm(
    a: torch.Tensor, operand: tuple[torch.Tensor, torch.Tensor], out: torch.Tensor | None = None
) -> torch.Tensor:
    """``a @ b`` for ``a`` ``[M, K]`` quantized along ``K`` and ``operand`` a weight's (:func:`product_operand`,
    :func:`input_grad_operand`), quantized once for any number of products, in ``a``'s dtype (into ``out``)."""
    rows, rows_scales = quantize_rows(a)
    b, b_scales = operand
    return torch._scaled_mm(rows, b, rows_scales.view(-1), b_scales, out_dtype=a.dtype, out=out)


def mxfp8_matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for ``x`` ``[M, K]`` and ``weight`` ``[N, K]``, both quantized along ``K``, in ``x``'s dtype."""
    return mxfp8_mm(x, product_operand(weight))


def mxfp8_input_grad(grad: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``grad @ weight`` for ``grad`` ``[M, N]`` and ``weight`` ``[N, K]``, both quantized along ``N``, in ``grad``'s
    dtype: the input gradient of ``x @ weight.T``."""
    return mxfp8_mm(grad, input_grad_operand(weight))


class _MXFP8Linear(torch.autograd.Function):
    """``x @ weight.T`` on MXFP8 operands; its input gradient on MXFP8 operands, its weight gradient in ``x``'s dtype."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        out = mxfp8_matmul(x.reshape(-1, x.shape[-1]), weight)
        return out.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.reshape(-1, grad.shape[-1]).contiguous()
        grad_x = mxfp8_input_grad(grad, weight).view(x.shape) if ctx.needs_input_grad[0] else None
        grad_weight = grad.t().mm(x.reshape(-1, x.shape[-1])) if ctx.needs_input_grad[1] else None
        return grad_x, grad_weight


class _MXFP8InputGradLinear(_MXFP8Linear):
    """``x @ weight.T`` as ``nn.Linear`` computes it, in ``x``'s dtype; its gradients as :class:`_MXFP8Linear`'s."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return F.linear(x, weight)


def mxfp8_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` over ``x``'s last axis (:class:`_MXFP8Linear`)."""
    return _MXFP8Linear.apply(x, weight)


def _relu_squared_product(
    hidden: torch.Tensor, weight: torch.Tensor, activated: bool
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """``relu(hidden)² @ weight.T`` on MXFP8 operands whose row quantize squares the activation in the same pass, with
    the bf16 activation (None unless ``activated``) and ``hidden``'s rows as that pass read them: ``(act, rows, out)``."""
    flat = hidden.reshape(-1, hidden.shape[-1])
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    act, rows, rows_scales = quantize_relu_squared_rows(flat, activated=activated)
    b, b_scales = product_operand(weight)
    out = torch._scaled_mm(rows, b, rows_scales.view(-1), b_scales, out_dtype=hidden.dtype)
    return act, flat, out.view(*hidden.shape[:-1], weight.shape[0])


class _ReluSquaredMXFP8Linear(torch.autograd.Function):
    """``relu(h)² @ weight.T`` on MXFP8 operands with relu² taken into the product's row quantize; its gradients those of
    the relu² kernel then :class:`_MXFP8Linear`, bit for bit."""

    @staticmethod
    def forward(ctx, hidden, weight):
        act, flat, out = _relu_squared_product(hidden, weight, activated=True)
        ctx.save_for_backward(flat, act, weight)
        ctx.hidden_shape = hidden.shape
        return out

    @staticmethod
    def backward(ctx, grad):
        flat, act, weight = ctx.saved_tensors
        grad = grad.reshape(-1, grad.shape[-1]).contiguous()
        grad_hidden = None
        if ctx.needs_input_grad[0]:
            grad_hidden = relu_squared_grad(flat, mxfp8_input_grad(grad, weight)).view(ctx.hidden_shape)
        grad_weight = grad.t().mm(act) if ctx.needs_input_grad[1] else None
        return grad_hidden, grad_weight


def relu_squared_mxfp8_linear(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``relu(hidden)² @ weight.T`` over ``hidden``'s last axis, the relu² kernel then :func:`mxfp8_linear` bit for bit,
    with relu² squared in the product's row quantize: one pass over ``hidden`` writes the MXFP8 rows and, only where
    autograd records the call, the bf16 activation the weight gradient reads."""
    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        return _ReluSquaredMXFP8Linear.apply(hidden, weight)
    return _relu_squared_product(hidden, weight, activated=False)[2]


class LinearKernels(NamedTuple):
    """How a bias-free projection multiplies: ``product(x, weight)``, differentiable, and ``input_grad(grad, weight)``
    for a backward that rebuilds the product's gradient itself (a replayed or graph-only projection)."""

    product: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    input_grad: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


MXFP8_LINEAR = LinearKernels(mxfp8_linear, mxfp8_input_grad)
# The input gradient alone on MXFP8: the product, so a forward and its loss, keeps bf16's bits.
MXFP8_INPUT_GRAD_LINEAR = LinearKernels(_MXFP8InputGradLinear.apply, mxfp8_input_grad)


@functools.cache
def supports_mxfp8_gemms(device: torch.device) -> bool:
    """Whether ``device``, a CUDA GPU, runs Halo's MXFP8 GEMMs: SM100/SM103, where cuBLASLt and quack hold the
    block-scaled kernels. Cached, so the projections' per-call gate reads no capability."""
    major, minor = torch.cuda.get_device_capability(device)
    if major != 10:
        record_fallback(
            "mxfp8-off:gpu",
            "%s is SM%d%d, and Halo's MXFP8 GEMMs run on SM100/SM103 only: the MXFP8 projections, the fused loss's "
            "and the quack expert FFN's MXFP8 operands and the MXFP8 dispatch stay bf16",
            device,
            major,
            minor,
            expected=True,
        )
    return major == 10


def supports_mxfp8_linear(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether :data:`MXFP8_LINEAR` takes ``x @ weight.T`` here: bf16 operands on an SM100/SM103 GPU, every extent a
    multiple of cuBLASLt's 16 and both contraction axes (``K``, and ``N`` for the input gradient) of the MX block's 32."""
    rows = x.numel() // max(x.shape[-1], 1)
    return (
        x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and supports_mxfp8_gemms(x.device)
        and rows % _ROW_MULTIPLE == 0
        and weight.shape[0] % MX_BLOCK == 0
        and weight.shape[1] % MX_BLOCK == 0
    )


def warm_mxfp8_linear(device: torch.device, shapes: set[tuple[int, int]]) -> None:
    """Compile the quantize kernels :data:`MXFP8_LINEAR` launches and load cuBLASLt's block-scaled GEMMs for each
    ``(out_features, in_features)`` of ``shapes`` it takes on ``device`` (:func:`supports_mxfp8_linear`: none off
    SM100/SM103, none off whole MX blocks), forward and backward, so no step compiles one. Call with grad on."""
    for out_features, in_features in sorted(shapes):
        x = torch.zeros(_ROW_MULTIPLE * 8, in_features, device=device, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.zeros(out_features, in_features, device=device, dtype=torch.bfloat16, requires_grad=True)
        if not supports_mxfp8_linear(x, weight):
            continue
        out = mxfp8_linear(x, weight)
        torch.autograd.grad(out, (x, weight), torch.zeros_like(out))


def warm_relu_squared_mxfp8_linear(device: torch.device, shapes: set[tuple[int, int]]) -> None:
    """Compile what :func:`relu_squared_mxfp8_linear` launches, with and without autograd recording, and load its
    GEMMs, for each ``(out_features, in_features)`` of ``shapes`` :func:`supports_mxfp8_linear` takes on ``device``, so
    no step compiles one. Call with grad on."""
    for out_features, in_features in sorted(shapes):
        hidden = torch.zeros(_ROW_MULTIPLE * 8, in_features, device=device, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.zeros(out_features, in_features, device=device, dtype=torch.bfloat16, requires_grad=True)
        if not supports_mxfp8_linear(hidden, weight):
            continue
        out = relu_squared_mxfp8_linear(hidden, weight)
        torch.autograd.grad(out, (hidden, weight), torch.zeros_like(out))
        with torch.no_grad():
            relu_squared_mxfp8_linear(hidden, weight)
