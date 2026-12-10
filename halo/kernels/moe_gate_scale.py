"""The routing (gate) weight applied to each row of an expert activation, ``w * act(h)`` with ``act`` the identity or
ReLU², one Triton kernel each way: the forward scales, the backward writes the activation's gradient and the weight's.
Without a weight, ReLU² alone, bit-exact against torch's two-op form."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_ROWS = 4
_BLOCK_M = 1024


@triton.jit
def _live_rows(rows, n_rows, rows_ptr, DEVICE_ROWS: tl.constexpr):
    # With DEVICE_ROWS the rows from the count at rows_ptr on are padding, neither read nor written.
    live = rows < n_rows
    if DEVICE_ROWS:
        live = live & (rows < tl.load(rows_ptr))
    return live


# ``n_rows`` (the expert-sorted slots) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _gate_scale_fwd_kernel(
    hidden_ptr,
    weight_ptr,
    out_ptr,
    rows_ptr,
    n_rows,
    width,
    hidden_stride,
    RELU_SQUARED: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = _live_rows(rows, n_rows, rows_ptr, DEVICE_ROWS)
    mask = row_mask[:, None] & (cols < width)[None, :]
    h = tl.load(hidden_ptr + rows[:, None] * hidden_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if RELU_SQUARED:
        # A comparison keeps NaN, which tl.maximum would turn into 0.
        h = tl.where(h < 0, 0.0, h)
        h = h * h
    if HAS_WEIGHTS:
        w = tl.load(weight_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
        h = h * w[:, None]
    out = h.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + rows[:, None] * width + cols[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _gate_scale_bwd_kernel(
    grad_ptr,
    hidden_ptr,
    weight_ptr,
    grad_hidden_ptr,
    grad_weight_ptr,
    rows_ptr,
    n_rows,
    width,
    hidden_stride,
    grad_stride,
    RELU_SQUARED: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    # grad_h = grad * w * act'(h); grad_w = <grad, act(h)> per row, in fp32, without atomics.
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = _live_rows(rows, n_rows, rows_ptr, DEVICE_ROWS)
    if HAS_WEIGHTS:
        w = tl.load(weight_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    dot = tl.zeros((ROWS,), dtype=tl.float32)
    for start in range(0, width, BLOCK_M):
        cols = start + tl.arange(0, BLOCK_M)
        mask = row_mask[:, None] & (cols < width)[None, :]
        g = tl.load(grad_ptr + rows[:, None] * grad_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h = tl.load(hidden_ptr + rows[:, None] * hidden_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        if RELU_SQUARED:
            r = tl.where(h < 0, 0.0, h)
            activated = r * r
            # Unweighted, torch's bits, signed zeros included: its square's backward rounds 2 * relu(h) to the input's
            # dtype (infinite past half its max) before the product, and its ReLU backward zeroes h <= 0 last, so a NaN
            # or infinite gradient there never leaks while a NaN h is kept.
            factor = (2.0 * r).to(hidden_ptr.dtype.element_ty).to(tl.float32)
            grad_h = g * w[:, None] * (2.0 * r) if HAS_WEIGHTS else tl.where(h <= 0, 0.0, g * factor)
        else:
            activated = h
            grad_h = g
            if HAS_WEIGHTS:
                grad_h = g * w[:, None]
        grad_out_ptrs = grad_hidden_ptr + rows[:, None] * width + cols[None, :]
        tl.store(grad_out_ptrs, grad_h.to(grad_hidden_ptr.dtype.element_ty), mask=mask)
        if HAS_WEIGHTS:
            dot += tl.sum(g * activated, axis=1)
    if HAS_WEIGHTS:
        tl.store(grad_weight_ptr + rows, dot, mask=row_mask)


def _row_strided(t: torch.Tensor) -> torch.Tensor:
    """The kernels read a row stride and unit columns."""
    return t if t.stride(-1) == 1 else t.contiguous()


def _gate_scale_grads(
    grad: torch.Tensor,
    hidden: torch.Tensor,
    weights: torch.Tensor | None,
    rows: torch.Tensor | None,
    relu_squared: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The activation's gradient and, with ``weights``, theirs in fp32, from one backward kernel."""
    grad = _row_strided(grad)
    n_rows, width = hidden.shape
    grad_hidden = torch.empty((n_rows, width), device=hidden.device, dtype=hidden.dtype)
    grad_weights = None if weights is None else torch.empty(n_rows, device=hidden.device, dtype=torch.float32)
    any_pointer = hidden if weights is None else weights
    if n_rows:
        _gate_scale_bwd_kernel[(triton.cdiv(n_rows, _ROWS),)](
            grad,
            hidden,
            any_pointer,
            grad_hidden,
            any_pointer if grad_weights is None else grad_weights,
            any_pointer if rows is None else rows,
            n_rows,
            width,
            hidden.stride(0),
            grad.stride(0),
            RELU_SQUARED=relu_squared,
            HAS_WEIGHTS=weights is not None,
            ROWS=_ROWS,
            BLOCK_M=_BLOCK_M,
            DEVICE_ROWS=rows is not None,
        )
    return grad_hidden, grad_weights


class _GateScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden: torch.Tensor, weights: torch.Tensor | None, relu_squared: bool, rows: torch.Tensor | None
    ):
        hidden = _row_strided(hidden)
        weights = None if weights is None else weights.contiguous()
        n_rows, width = hidden.shape
        out = torch.empty((n_rows, width), device=hidden.device, dtype=hidden.dtype)
        # A pointer the kernels never read stands in for an absent weight or row count.
        any_pointer = hidden if weights is None else weights
        if n_rows:
            grid = (triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK_M))
            _gate_scale_fwd_kernel[grid](
                hidden,
                any_pointer,
                out,
                any_pointer if rows is None else rows,
                n_rows,
                width,
                hidden.stride(0),
                RELU_SQUARED=relu_squared,
                HAS_WEIGHTS=weights is not None,
                ROWS=_ROWS,
                BLOCK_M=_BLOCK_M,
                DEVICE_ROWS=rows is not None,
            )
        ctx.save_for_backward(hidden, weights, rows)
        ctx.relu_squared = relu_squared
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        hidden, weights, rows = ctx.saved_tensors
        grad_hidden, grad_weights = _gate_scale_grads(grad, hidden, weights, rows, ctx.relu_squared)
        return grad_hidden, None if weights is None else grad_weights.to(weights.dtype), None, None


def gate_scaled(
    hidden: torch.Tensor, weights: torch.Tensor, *, relu_squared: bool = False, rows: torch.Tensor | None = None
) -> torch.Tensor:
    """``weights[:, None] * act(hidden)`` in ``hidden``'s dtype, computed in fp32 and rounded once; ``hidden`` is
    ``[rows, width]``, ``weights`` one per row, ``act`` ReLU² with ``relu_squared``, else the identity. ``rows``, a
    one-element int32 CUDA tensor, counts the live rows: those past it are padding, left unwritten both ways."""
    if hidden.is_cuda:
        return _GateScale.apply(hidden, weights, relu_squared, rows)
    activated = torch.square(F.relu(hidden.float())) if relu_squared else hidden.float()
    return (activated * weights.float().unsqueeze(-1)).to(hidden.dtype)


def relu_squared(hidden: torch.Tensor) -> torch.Tensor:
    """``torch.square(F.relu(hidden))`` for a ``[rows, width]`` CUDA ``hidden``, in one kernel each way and with the
    same bits both ways: the square in fp32, rounded once, and the backward torch's ``grad * 2 * relu(hidden)``
    masked where ``hidden <= 0``."""
    return _GateScale.apply(hidden, None, True, None)


def relu_squared_grad(hidden: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """The gradient :func:`relu_squared`'s backward takes for ``grad`` at ``hidden``, both ``[rows, width]`` CUDA, bit for
    bit, for a forward that computed ``relu(hidden)²`` in another kernel."""
    return _gate_scale_grads(grad, hidden, None, None, True)[0]


def warm_relu_squared(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """Compile :func:`relu_squared` forward and backward for ``dtype`` rows of ``width``, so no step compiles it."""
    hidden = torch.zeros((1, width), device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(relu_squared(hidden).sum(), hidden)
