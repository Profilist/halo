"""Matmuls with an fp32 (or wider) result that keep half-precision CUDA inputs on the tensor cores."""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

# Dtypes whose CUDA GEMM runs on the tensor cores and can return an fp32 result.
_TENSOR_CORE_DTYPES = (torch.float16, torch.bfloat16)
# A bf16 GEMM runs 4-9x slower when either dimension of its second operand is off a multiple of this; fp32 is flat.
GEMM_ALIGNMENT = 8


def gemm_dtype(t: torch.Tensor) -> torch.dtype:
    """``t``'s half dtype on CUDA, where the tensor cores accumulate in fp32, and fp32 otherwise. Half operands are
    never upcast there, as under the pinned ``highest`` fp32 matmul precision they would run on the CUDA cores."""
    return t.dtype if t.is_cuda and t.dtype in _TENSOR_CORE_DTYPES else torch.float32


def wide_dtype(dtype: torch.dtype) -> torch.dtype:
    """What an fp32-result matmul of ``dtype`` operands returns."""
    return torch.promote_types(dtype, torch.float32)


def to_autocast_dtype(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Autocast casts SDPA's inputs, fp64 excepted; a kernel calling ``out_dtype`` matmuls or running with autocast off
    is outside its reach."""
    device_type = tensors[0].device.type
    if not torch.is_autocast_enabled(device_type):
        return tensors
    dtype = torch.get_autocast_dtype(device_type)
    return tuple(t if t.dtype == torch.float64 else t.to(dtype) for t in tensors)


def bmm_fp32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``a @ b`` per batch entry at a width of at least fp32, or ``out += a @ b`` into such an ``out``, which a half CUDA
    GEMM accumulates itself. ``out_dtype`` has no derivative and no CPU kernel; a caller needing gradients wraps this
    itself."""
    wide = wide_dtype(a.dtype)
    if gemm_dtype(a) != torch.float32:
        if out is None:
            return torch.bmm(a, b, out_dtype=wide)
        return torch.baddbmm(out, a, b, out_dtype=wide, out=out)
    product = torch.bmm(a.to(wide), b.to(wide))
    return product if out is None else out.add_(product)


def mm_fp32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``a @ b`` as fp32, or ``out += a @ b`` into an fp32 ``out``. With a half-precision CUDA ``b`` both operands take
    its dtype and the tensor-core GEMM accumulates in fp32, so neither product nor sum rounds to half precision."""
    dtype = gemm_dtype(b)
    if dtype != torch.float32:
        a = a.to(dtype)
        if out is None:
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.addmm(out, a, b, out_dtype=torch.float32, out=out)
    product = a.float() @ b.float()
    return product if out is None else out.add_(product)


def _takes_tensor_cores(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether :func:`linear_fp32` runs ``x`` and ``weight`` on the tensor cores rather than in fp32."""
    return (
        x.is_cuda
        and x.dim() == 2
        and x.dtype == weight.dtype
        and x.dtype in _TENSOR_CORE_DTYPES
        and x.shape[1] % GEMM_ALIGNMENT == 0
        and weight.shape[0] % GEMM_ALIGNMENT == 0
    )


def _linear_fp32_grads(
    grad: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, needs_x: bool, needs_weight: bool
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The tensor-core :func:`linear_fp32`'s input and weight gradients from its fp32 output gradient: the gradient
    split into its half-precision rounding and the rounded remainder, two GEMMs each way that keep about 16 more bits
    than one rounding would."""
    high = grad.to(x.dtype)
    low = (grad - high.float()).to(x.dtype)
    grad_x = grad_weight = None
    if needs_x:
        grad_x = mm_fp32(low, weight, out=mm_fp32(high, weight)).to(x.dtype)
    if needs_weight:
        grad_weight = mm_fp32(low.t(), x, out=mm_fp32(high.t(), x)).to(weight.dtype)
    return grad_x, grad_weight


class _LinearFp32(torch.autograd.Function):
    """``x @ weight.T`` as fp32 from half-precision operands on the tensor cores, whose products are exact in fp32 and
    whose sums accumulate in fp32."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        return torch.mm(x, weight.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, weight = ctx.saved_tensors
        return _linear_fp32_grads(grad, x, weight, *ctx.needs_input_grad)


def linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(x.float(), weight.float())`` for a 2-D ``x``: on the tensor cores where both are the same half dtype
    on CUDA with widths on :data:`GEMM_ALIGNMENT`, else in fp32."""
    if _takes_tensor_cores(x, weight):
        return _LinearFp32.apply(x, weight)
    return F.linear(x.float(), weight.float())


class _ReplayedLinearFp32Columns(torch.autograd.Function):
    """Columns of :func:`linear_fp32`'s output given their values; the backward scatters their gradient into the full
    output's and runs that product's backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, columns: torch.Tensor, values: torch.Tensor):
        ctx.save_for_backward(x, weight, columns)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        x, weight, columns = ctx.saved_tensors
        full = grad.new_zeros(x.shape[0], weight.shape[0]).scatter_(1, columns, grad)
        needs_x, needs_weight = ctx.needs_input_grad[:2]
        if _takes_tensor_cores(x, weight):
            grad_x, grad_weight = _linear_fp32_grads(full, x, weight, needs_x, needs_weight)
        else:
            # In the operand order of the fp32 ``F.linear``'s own backward, which takes the weight's as ``(x.T @ g).T``.
            grad_x = full.mm(weight.float()).to(x.dtype) if needs_x else None
            grad_weight = x.float().t().mm(full).t().to(weight.dtype) if needs_weight else None
        return grad_x, grad_weight, None, None


def replayed_linear_fp32_columns(
    x: torch.Tensor, weight: torch.Tensor, columns: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """``linear_fp32(x, weight).gather(1, columns)`` handed back as the ``values`` an earlier pass computed, with no
    product: the gradient reaches ``x`` and ``weight`` as the full product's would, zero off ``columns``."""
    return _ReplayedLinearFp32Columns.apply(x, weight, columns, values)
