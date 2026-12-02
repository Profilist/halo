"""Triton kernels for a gated, grouped RMS norm, ``weight * rms_norm(x * silu(gate))`` over groups of features, as
Mamba-2's mixers apply it before their output projection: one autograd function computing in fp32 and rounding where
the eager form rounds. No atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Rows one forward program normalizes per group. A backward program takes ``_BWD_ROWS`` rows a step for
# ``_BWD_STEPS`` steps and leaves one fp32 row of weight-gradient partials; its eight live fp32 tiles stay in registers
# at two rows a step.
_ROWS = 2
_WARPS = 2
_BWD_ROWS = 2
_BWD_STEPS = 16
_BWD_WARPS = 2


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
    stride_dout,
    stride_x,
    stride_gate,
    stride_dx,
    stride_dgate,
    HIDDEN: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    STEPS: tl.constexpr,
):
    """With ``n = g·r`` and ``r = rsqrt(mean(g²) + eps)``: ``dg = r·(dn - n·mean(dn·n))``, then through ``g = x·silu(z)``.
    Each program's ``Σ dout·n`` over its ``STEPS·ROWS`` rows goes to its own partial row of ``dweight``."""
    program, group = tl.program_id(0), tl.program_id(1)
    col = group * GROUP + tl.arange(0, BLOCK)
    in_group = tl.arange(0, BLOCK) < GROUP
    weight = tl.load(weight_ptr + col, mask=in_group, other=0.0).to(tl.float32)
    dweight = tl.zeros((BLOCK,), dtype=tl.float32)
    for step in range(0, STEPS):
        row = (program.to(tl.int64) * STEPS + step) * ROWS + tl.arange(0, ROWS)
        in_row = row < rows
        mask = in_row[:, None] & in_group[None, :]
        x = tl.load(x_ptr + row[:, None] * stride_x + col[None, :], mask=mask, other=0.0)
        xf = x.to(tl.float32)
        gate = tl.load(gate_ptr + row[:, None] * stride_gate + col[None, :], mask=mask, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        rstd = tl.load(rstd_ptr + row * (HIDDEN // GROUP) + group, mask=in_row, other=0.0)
        normed = xf * gate * sigmoid * rstd[:, None]
        dout = tl.load(dout_ptr + row[:, None] * stride_dout + col[None, :], mask=mask, other=0.0).to(tl.float32)
        dweight += tl.sum(dout * normed.to(x.dtype).to(tl.float32), axis=0)
        # Autograd hands the product's gradient back in the dtype the normalized value was rounded to.
        dnormed = (dout * weight[None, :]).to(x.dtype).to(tl.float32)
        dgated = rstd[:, None] * (dnormed - normed * (tl.sum(dnormed * normed, axis=1) / GROUP)[:, None])
        tl.store(
            dx_ptr + row[:, None] * stride_dx + col[None, :],
            (dgated * gate * sigmoid).to(dx_ptr.dtype.element_ty),
            mask=mask,
        )
        dgate = dgated * xf * sigmoid * (1.0 + gate * (1.0 - sigmoid))
        tl.store(
            dgate_ptr + row[:, None] * stride_dgate + col[None, :], dgate.to(dgate_ptr.dtype.element_ty), mask=mask
        )
    tl.store(dweight_ptr + program.to(tl.int64) * HIDDEN + col, dweight, mask=in_group)


def gated_rms_norm_forward(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, group: int, out_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel on ``[rows, hidden]`` views with contiguous features, fp32 ``weight``. Returns the contiguous output
    and the fp32 ``rstd [rows, hidden // group]`` the backward reads."""
    rows, hidden = x.shape
    out = torch.empty(rows, hidden, device=x.device, dtype=out_dtype)
    rstd = torch.empty(rows, hidden // group, device=x.device, dtype=torch.float32)
    _gated_norm_fwd_kernel[(triton.cdiv(rows, _ROWS), hidden // group)](
        x, gate, weight, out, rstd, rows, x.stride(0), gate.stride(0), eps, HIDDEN=hidden, GROUP=group,
        BLOCK=triton.next_power_of_2(group), ROWS=_ROWS, num_warps=_WARPS,
    )  # fmt: skip
    return out, rstd


def gated_rms_norm_backward(
    dout: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    group: int,
    dx: torch.Tensor,
    dgate: torch.Tensor,
) -> torch.Tensor:
    """Writes the gradients of ``x`` and ``gate`` into ``dx`` and ``dgate``, ``[rows, hidden]`` views with contiguous
    features as every argument; returns the fp32 weight gradient."""
    rows, hidden = x.shape
    programs = triton.cdiv(rows, _BWD_ROWS * _BWD_STEPS)
    dweight = torch.empty(programs, hidden, device=x.device, dtype=torch.float32)
    _gated_norm_bwd_kernel[(programs, hidden // group)](
        dout, x, gate, weight, rstd, dx, dgate, dweight, rows, dout.stride(0), x.stride(0), gate.stride(0),
        dx.stride(0), dgate.stride(0), HIDDEN=hidden, GROUP=group, BLOCK=triton.next_power_of_2(group),
        ROWS=_BWD_ROWS, STEPS=_BWD_STEPS, num_warps=_BWD_WARPS,
    )  # fmt: skip
    return dweight.sum(0)


def _rows_of(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    """``[rows, hidden]`` with a contiguous last axis, a view where the leading axes merge."""
    rows = tensor.reshape(-1, hidden)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


class _GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, group, out_dtype):
        hidden = x.shape[-1]
        x_rows, gate_rows = _rows_of(x, hidden), _rows_of(gate, hidden)
        out, rstd = gated_rms_norm_forward(x_rows, gate_rows, weight, eps, group, out_dtype)
        ctx.save_for_backward(x_rows, gate_rows, weight, rstd)
        ctx.shapes = (x.shape, gate.shape, group)
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        x_rows, gate_rows, weight, rstd = ctx.saved_tensors
        x_shape, gate_shape, group = ctx.shapes
        dx = torch.empty(x_rows.shape, device=dout.device, dtype=x_rows.dtype)
        dgate = torch.empty(gate_rows.shape, device=dout.device, dtype=gate_rows.dtype)
        dweight = gated_rms_norm_backward(
            _rows_of(dout, x_rows.shape[1]), x_rows, gate_rows, weight, rstd, group, dx, dgate
        )
        return dx.view(x_shape), dgate.view(gate_shape), dweight, None, None, None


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
