"""Triton kernels for a gated, grouped RMS norm, ``weight * rms_norm(x * silu(gate))`` over groups of features, as
Mamba-2's mixers apply it before their output projection: one autograd function computing in fp32 and rounding where
the eager form rounds. No atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rows one program normalizes per group; each row block also leaves one fp32 row of weight-gradient partials.
_ROWS = 16
_WARPS = 8


@triton.jit(do_not_specialize=["rows"])
def _gated_norm_fwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    rows,
    stride_x,
    stride_gate,
    eps,
    HIDDEN: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row_block, group = tl.program_id(0), tl.program_id(1)
    row = row_block.to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = group * GROUP + tl.arange(0, BLOCK)
    in_group = tl.arange(0, BLOCK) < GROUP
    mask = (row < rows)[:, None] & in_group[None, :]
    x = tl.load(x_ptr + row[:, None] * stride_x + col[None, :], mask=mask, other=0.0)
    gate = tl.load(gate_ptr + row[:, None] * stride_gate + col[None, :], mask=mask, other=0.0).to(tl.float32)
    gated = x.to(tl.float32) * gate * tl.sigmoid(gate)
    rstd = tl.rsqrt(tl.sum(gated * gated, axis=1) / GROUP + eps)
    # The eager form rounds the normalized value to the input's dtype before the weight multiplies it.
    normed = (gated * rstd[:, None]).to(x.dtype).to(tl.float32)
    weight = tl.load(weight_ptr + col, mask=in_group, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + row[:, None] * HIDDEN + col[None, :],
        (normed * weight[None, :]).to(out_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(rstd_ptr + row * (HIDDEN // GROUP) + group, rstd, mask=row < rows)


@triton.jit(do_not_specialize=["rows"])
def _gated_norm_bwd_kernel(
    dout_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dweight_ptr,
    rows,
    stride_x,
    stride_gate,
    HIDDEN: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """With ``n = g·r`` and ``r = rsqrt(mean(g²) + eps)``: ``dg = r·(dn - n·mean(dn·n))``, then through ``g = x·silu(z)``.
    Each row block's ``Σ dout·n`` goes to its own partial row of ``dweight``."""
    row_block, group = tl.program_id(0), tl.program_id(1)
    row = row_block.to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = group * GROUP + tl.arange(0, BLOCK)
    in_row, in_group = row < rows, tl.arange(0, BLOCK) < GROUP
    mask = in_row[:, None] & in_group[None, :]
    x = tl.load(x_ptr + row[:, None] * stride_x + col[None, :], mask=mask, other=0.0)
    xf = x.to(tl.float32)
    gate = tl.load(gate_ptr + row[:, None] * stride_gate + col[None, :], mask=mask, other=0.0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    gated = xf * gate * sigmoid
    rstd = tl.load(rstd_ptr + row * (HIDDEN // GROUP) + group, mask=in_row, other=0.0)
    normed = gated * rstd[:, None]
    dout = tl.load(dout_ptr + row[:, None] * HIDDEN + col[None, :], mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + col, mask=in_group, other=0.0).to(tl.float32)
    rounded = normed.to(x.dtype).to(tl.float32)
    tl.store(dweight_ptr + row_block.to(tl.int64) * HIDDEN + col, tl.sum(dout * rounded, axis=0), mask=in_group)
    # Autograd hands the product's gradient back in the dtype the normalized value was rounded to.
    dnormed = (dout * weight[None, :]).to(x.dtype).to(tl.float32)
    dgated = rstd[:, None] * (dnormed - normed * (tl.sum(dnormed * normed, axis=1) / GROUP)[:, None])
    tl.store(
        dx_ptr + row[:, None] * HIDDEN + col[None, :], (dgated * gate * sigmoid).to(dx_ptr.dtype.element_ty), mask=mask
    )
    dgate = dgated * xf * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    tl.store(dgate_ptr + row[:, None] * HIDDEN + col[None, :], dgate.to(dgate_ptr.dtype.element_ty), mask=mask)


def _rows_of(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    """``[rows, hidden]`` with a contiguous last axis, a view where the leading axes merge."""
    rows = tensor.reshape(-1, hidden)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


class _GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, group, out_dtype):
        hidden = x.shape[-1]
        x_rows, gate_rows = _rows_of(x, hidden), _rows_of(gate, hidden)
        rows = x_rows.shape[0]
        out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
        rstd = torch.empty(rows, hidden // group, device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(rows, _ROWS), hidden // group)
        _gated_norm_fwd_kernel[grid](
            x_rows, gate_rows, weight, out, rstd, rows, x_rows.stride(0), gate_rows.stride(0), eps, HIDDEN=hidden,
            GROUP=group, BLOCK=triton.next_power_of_2(group), ROWS=_ROWS, num_warps=_WARPS,
        )  # fmt: skip
        ctx.save_for_backward(x_rows, gate_rows, weight, rstd)
        ctx.shapes = (x.shape, gate.shape, group)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        x_rows, gate_rows, weight, rstd = ctx.saved_tensors
        x_shape, gate_shape, group = ctx.shapes
        rows, hidden = x_rows.shape
        dout = dout.reshape(rows, hidden).contiguous()
        dx = torch.empty(x_shape, device=dout.device, dtype=x_rows.dtype)
        dgate = torch.empty(gate_shape, device=dout.device, dtype=gate_rows.dtype)
        row_blocks = triton.cdiv(rows, _ROWS)
        dweight = torch.empty(row_blocks, hidden, device=dout.device, dtype=torch.float32)
        _gated_norm_bwd_kernel[(row_blocks, hidden // group)](
            dout, x_rows, gate_rows, weight, rstd, dx, dgate, dweight, rows, x_rows.stride(0), gate_rows.stride(0),
            HIDDEN=hidden, GROUP=group, BLOCK=triton.next_power_of_2(group), ROWS=_ROWS, num_warps=_WARPS,
        )  # fmt: skip
        return dx, dgate, dweight.sum(0), None, None, None


def gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int
) -> torch.Tensor:
    """``weight * (g * rsqrt(mean(g², group) + eps)).to(x.dtype)`` for ``g = x * silu(gate)`` in fp32, over groups of
    ``group_size`` features of the last axis: transformers' ``NemotronHRMSNormGated`` with a gate. Returns
    ``promote_types(weight.dtype, x.dtype)``; raises on a CUDA-less input or a group that does not divide the features."""
    hidden = x.shape[-1]
    if not x.is_cuda or gate.shape != x.shape or weight.shape != (hidden,) or hidden % group_size:
        raise ValueError(
            f"gated_rms_norm takes CUDA x and gate of one shape and a weight over their last axis, split into groups "
            f"of group_size: got x {tuple(x.shape)} on {x.device}, gate {tuple(gate.shape)}, weight "
            f"{tuple(weight.shape)}, group_size {group_size}."
        )
    # The weight goes in as fp32, so its storage dtype selects no kernel; the output keeps the eager form's dtype.
    out_dtype = torch.promote_types(weight.dtype, x.dtype)
    return _GatedRMSNorm.apply(x, gate, weight.float().contiguous(), eps, group_size, out_dtype)
