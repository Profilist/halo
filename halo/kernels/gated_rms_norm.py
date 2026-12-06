"""Triton kernels for a gated, grouped RMS norm, ``weight * rms_norm(x * silu(gate))`` over groups of features, as
Mamba-2's mixers apply it before their output projection: one autograd function computing in fp32 and rounding where
the eager form rounds. On SM100/SM103 the backward runs a Gluon kernel with the Triton one's tiles, arithmetic and
partials, its rows streamed through cp.async rings. No atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.utils.weak import WeakIdKeyDictionary
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy

from halo.env import env_flag
from halo.kernels.gpu_fallback import supports_gluon

# Rows one forward program normalizes per group. A backward program takes ``_BWD_ROWS`` rows a step for
# ``_BWD_STEPS`` steps and leaves one fp32 row of weight-gradient partials; its eight live fp32 tiles stay in registers
# at two rows a step.
_ROWS = 2
_WARPS = 2
_BWD_ROWS = 2
_BWD_STEPS = 16
_BWD_WARPS = 2
# The backward writes a strided gate's gradient at the gate's row stride (on), which the Mamba mixer's conv-scan backward
# takes whole as its projection's gradient instead of copying the gate's columns in; 0 writes it contiguous.
DGATE_AT_GATE_STRIDE = env_flag("HALO_GATED_NORM_DGATE_AT_GATE_STRIDE", True)
# The gate gradients the backward wrote into rows of their own, wider than the gate: no one else's columns lie beside.
_dgates_in_own_rows = WeakIdKeyDictionary()


def is_dgate_in_own_rows(dgate: torch.Tensor | None) -> bool:
    """Whether the backward wrote ``dgate`` into fresh rows at the gate's stride, whose other columns are free."""
    return dgate is not None and dgate in _dgates_in_own_rows


# The Gluon backward on the GPUs it was measured on: one program per Triton block of _BWD_STEPS steps, the next step's
# rows in flight beside the step's own (a ring of 2), and its rstd two steps ahead.
_GLUON_BWD_RING = 2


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
            dx_ptr + row[:, None] * HIDDEN + col[None, :],
            (dgated * gate * sigmoid).to(dx_ptr.dtype.element_ty),
            mask=mask,
        )
        dgate = dgated * xf * sigmoid * (1.0 + gate * (1.0 - sigmoid))
        tl.store(
            dgate_ptr + row[:, None] * stride_dgate + col[None, :], dgate.to(dgate_ptr.dtype.element_ty), mask=mask
        )
    tl.store(dweight_ptr + program.to(tl.int64) * HIDDEN + col, dweight, mask=in_group)


@gluon.jit
def _gluon_step_copy(ring, slot, ptr, stride, row, rows, col, in_group):
    """One step's rows ``row`` into ring slot ``slot``, zeros at or past ``rows`` and outside the group."""
    mask = (row < rows)[:, None] & in_group[None, :]
    async_copy.async_copy_global_to_shared(ring.index(slot), ptr + row[:, None] * stride + col[None, :], mask=mask)


@gluon.jit
def _gluon_step_rows(item, program, programs, lane_rows, STEPS: gl.constexpr, ROWS: gl.constexpr):
    """The rows of a program's step ``item``: step ``item % STEPS`` of block ``program + (item // STEPS) * programs``."""
    return (((program + (item // STEPS) * programs) * STEPS + item % STEPS) * ROWS + lane_rows).to(gl.int64)


@gluon.jit(do_not_specialize=["rows", "blocks"])
def _gluon_gated_norm_bwd_kernel(
    dout_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dgate_ptr,
    dweight_ptr,
    rows,
    blocks,
    stride_dout,
    stride_x,
    stride_gate,
    stride_dgate,
    HIDDEN: gl.constexpr,
    GROUP: gl.constexpr,
    BLOCK: gl.constexpr,
    ROWS: gl.constexpr,
    STEPS: gl.constexpr,
    RING: gl.constexpr,
    num_warps: gl.constexpr,
):
    """:func:`_gated_norm_bwd_kernel` over blocks ``program, program + programs, ...`` of one group, in its tiles, so
    each row's sums and each block's partial row of ``dweight`` hold the same bits. A thread copies its own features of
    the next steps' rows into its own slice of each ring."""
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [1, num_warps], [1, 0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    program, group = gl.program_id(0), gl.program_id(1)
    programs = gl.num_programs(0)
    features = gl.arange(0, BLOCK, gl.SliceLayout(0, layout))
    col = group * GROUP + features
    in_group = features < GROUP
    lane_rows = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    weight = gl.load(weight_ptr + col, mask=in_group, other=0.0).to(gl.float32)
    x_ring = gl.allocate_shared_memory(x_ptr.dtype.element_ty, [RING, ROWS, BLOCK], shared)
    gate_ring = gl.allocate_shared_memory(gate_ptr.dtype.element_ty, [RING, ROWS, BLOCK], shared)
    dout_ring = gl.allocate_shared_memory(dout_ptr.dtype.element_ty, [RING, ROWS, BLOCK], shared)
    items = gl.cdiv(blocks - program, programs) * STEPS
    for prefetched in gl.static_range(RING - 1):
        row = _gluon_step_rows(prefetched, program, programs, lane_rows, STEPS, ROWS)
        limit = gl.where(prefetched < items, rows, 0)
        _gluon_step_copy(x_ring, prefetched, x_ptr, stride_x, row, limit, col, in_group)
        _gluon_step_copy(gate_ring, prefetched, gate_ptr, stride_gate, row, limit, col, in_group)
        _gluon_step_copy(dout_ring, prefetched, dout_ptr, stride_dout, row, limit, col, in_group)
        async_copy.commit_group()
    # Each step's rstd loads two steps ahead, off the step's chain.
    rstd_index = HIDDEN // GROUP
    first = _gluon_step_rows(0, program, programs, lane_rows, STEPS, ROWS)
    second = _gluon_step_rows(1, program, programs, lane_rows, STEPS, ROWS)
    rstd_next = gl.load(rstd_ptr + first * rstd_index + group, mask=first < gl.where(items > 0, rows, 0), other=0.0)
    rstd_after = gl.load(rstd_ptr + second * rstd_index + group, mask=second < gl.where(items > 1, rows, 0), other=0.0)
    dweight = gl.zeros([BLOCK], gl.float32, gl.SliceLayout(0, layout))
    for item in range(items):
        ahead = item + RING - 1
        ahead_row = _gluon_step_rows(ahead, program, programs, lane_rows, STEPS, ROWS)
        limit = gl.where(ahead < items, rows, 0)
        _gluon_step_copy(x_ring, ahead % RING, x_ptr, stride_x, ahead_row, limit, col, in_group)
        _gluon_step_copy(gate_ring, ahead % RING, gate_ptr, stride_gate, ahead_row, limit, col, in_group)
        _gluon_step_copy(dout_ring, ahead % RING, dout_ptr, stride_dout, ahead_row, limit, col, in_group)
        async_copy.commit_group()
        row = _gluon_step_rows(item, program, programs, lane_rows, STEPS, ROWS)
        in_row = row < rows
        mask = in_row[:, None] & in_group[None, :]
        later = _gluon_step_rows(item + 2, program, programs, lane_rows, STEPS, ROWS)
        rstd = rstd_next
        rstd_next = rstd_after
        rstd_after = gl.load(
            rstd_ptr + later * rstd_index + group, mask=later < gl.where(item + 2 < items, rows, 0), other=0.0
        )
        async_copy.wait_group(RING - 1)
        x = x_ring.index(item % RING).load(layout)
        xf = x.to(gl.float32)
        gate = gate_ring.index(item % RING).load(layout).to(gl.float32)
        sigmoid = 1 / (1 + gl.exp(-gate))
        normed = xf * gate * sigmoid * rstd[:, None]
        dout = dout_ring.index(item % RING).load(layout).to(gl.float32)
        dweight += gl.sum(dout * normed.to(x.dtype).to(gl.float32), axis=0)
        dnormed = (dout * weight[None, :]).to(x.dtype).to(gl.float32)
        dgated = rstd[:, None] * (dnormed - normed * (gl.sum(dnormed * normed, axis=1) / GROUP)[:, None])
        out = row[:, None] * HIDDEN + col[None, :]
        gl.store(dx_ptr + out, (dgated * gate * sigmoid).to(dx_ptr.dtype.element_ty), mask=mask)
        dgate = dgated * xf * sigmoid * (1.0 + gate * (1.0 - sigmoid))
        gl.store(
            dgate_ptr + row[:, None] * stride_dgate + col[None, :], dgate.to(dgate_ptr.dtype.element_ty), mask=mask
        )
        if item % STEPS == STEPS - 1:
            block = program + (item // STEPS) * programs
            gl.store(dweight_ptr + block.to(gl.int64) * HIDDEN + col, dweight, mask=in_group)
            dweight = gl.zeros([BLOCK], gl.float32, gl.SliceLayout(0, layout))
    async_copy.wait_group(0)


def _uses_gluon_backward(dout: torch.Tensor, x: torch.Tensor, gate: torch.Tensor, group: int) -> bool:
    """SM100/SM103, 2-byte rows starting on 16 bytes with row strides that are multiples of 16, groups of whole 16-byte
    copies at least as wide as the Triton backward's tile (8 features by 32 lanes by 2 warps), which it then shares."""
    return (
        x.is_cuda
        and group % 8 == 0
        and triton.next_power_of_2(group) >= 8 * 32 * _BWD_WARPS
        and all(t.element_size() == 2 and t.data_ptr() % 16 == 0 and t.stride(0) % 16 == 0 for t in (dout, x, gate))
        and supports_gluon(x.device)
    )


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
        dout = _rows_of(dout, hidden)
        dx = torch.empty(x_shape, device=dout.device, dtype=x_rows.dtype)
        # A gate that is the leading columns of wider rows (a fused projection's) takes its gradient at their stride, in
        # rows as wide, so the projection's backward can take those rows whole instead of copying the columns in.
        width = max(gate_rows.stride(0), hidden) if DGATE_AT_GATE_STRIDE else hidden
        dgate = torch.empty(rows, width, device=dout.device, dtype=gate_rows.dtype)[:, :hidden]
        programs = triton.cdiv(rows, _BWD_ROWS * _BWD_STEPS)
        dweight = torch.empty(programs, hidden, device=dout.device, dtype=torch.float32)
        groups = hidden // group
        if _uses_gluon_backward(dout, x_rows, gate_rows, group):
            _gluon_gated_norm_bwd_kernel[(programs, groups)](
                dout, x_rows, gate_rows, weight, rstd, dx, dgate, dweight, rows, programs, dout.stride(0),
                x_rows.stride(0), gate_rows.stride(0), dgate.stride(0), HIDDEN=hidden, GROUP=group,
                BLOCK=triton.next_power_of_2(group), ROWS=_BWD_ROWS, STEPS=_BWD_STEPS, RING=_GLUON_BWD_RING,
                num_warps=_BWD_WARPS,
            )  # fmt: skip
        else:
            _gated_norm_bwd_kernel[(programs, groups)](
                dout, x_rows, gate_rows, weight, rstd, dx, dgate, dweight, rows, dout.stride(0), x_rows.stride(0),
                gate_rows.stride(0), dgate.stride(0), HIDDEN=hidden, GROUP=group, BLOCK=triton.next_power_of_2(group),
                ROWS=_BWD_ROWS, STEPS=_BWD_STEPS, num_warps=_BWD_WARPS,
            )  # fmt: skip
        dgate = dgate.unflatten(0, gate_shape[:-1])
        if width > hidden:
            _dgates_in_own_rows[dgate] = True
        return dx, dgate, dweight.sum(0).to(weight.dtype), None, None, None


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
    # The output keeps the eager form's dtype; the weight's own dtype selects a kernel variant, both of which the mixer's
    # warm-up compiles (the weight as stored and cast to the compute dtype).
    out_dtype = torch.promote_types(weight.dtype, x.dtype)
    return _GatedRMSNorm.apply(x, gate, weight.contiguous(), eps, group_size, out_dtype)
