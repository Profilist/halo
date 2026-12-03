"""The routing (gate) weight applied to each row of an expert activation, ``w * act(h)`` with ``act`` the identity or
ReLU², one Triton kernel each way: the forward scales, the backward writes the activation's gradient and the weight's."""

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
    w = tl.load(weight_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    out = (h * w[:, None]).to(out_ptr.dtype.element_ty)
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
    ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    # grad_h = grad * w * act'(h); grad_w = <grad, act(h)> per row, in fp32, without atomics.
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = _live_rows(rows, n_rows, rows_ptr, DEVICE_ROWS)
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
            grad_h = g * w[:, None] * (2.0 * r)
        else:
            activated = h
            grad_h = g * w[:, None]
        grad_out_ptrs = grad_hidden_ptr + rows[:, None] * width + cols[None, :]
        tl.store(grad_out_ptrs, grad_h.to(grad_hidden_ptr.dtype.element_ty), mask=mask)
        dot += tl.sum(g * activated, axis=1)
    tl.store(grad_weight_ptr + rows, dot, mask=row_mask)


def _row_strided(t: torch.Tensor) -> torch.Tensor:
    """The kernels read a row stride and unit columns."""
    return t if t.stride(-1) == 1 else t.contiguous()


class _GateScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weights: torch.Tensor, relu_squared: bool, rows: torch.Tensor | None):
        hidden, weights = _row_strided(hidden), weights.contiguous()
        n_rows, width = hidden.shape
        out = torch.empty((n_rows, width), device=hidden.device, dtype=hidden.dtype)
        if n_rows:
            grid = (triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK_M))
            _gate_scale_fwd_kernel[grid](
                hidden,
                weights,
                out,
                weights if rows is None else rows,
                n_rows,
                width,
                hidden.stride(0),
                RELU_SQUARED=relu_squared,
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
        grad = _row_strided(grad)
        n_rows, width = hidden.shape
        grad_hidden = torch.empty((n_rows, width), device=hidden.device, dtype=hidden.dtype)
        grad_weights = torch.empty(n_rows, device=hidden.device, dtype=torch.float32)
        if n_rows:
            _gate_scale_bwd_kernel[(triton.cdiv(n_rows, _ROWS),)](
                grad,
                hidden,
                weights,
                grad_hidden,
                grad_weights,
                weights if rows is None else rows,
                n_rows,
                width,
                hidden.stride(0),
                grad.stride(0),
                RELU_SQUARED=ctx.relu_squared,
                ROWS=_ROWS,
                BLOCK_M=_BLOCK_M,
                DEVICE_ROWS=rows is not None,
            )
        return grad_hidden, grad_weights.to(weights.dtype), None, None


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
