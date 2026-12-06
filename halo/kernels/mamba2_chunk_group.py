"""Mamba-2's scan on Blackwell in Gluon, persistent and warp-specialized over (chunk, B/C group) tiles. Forward: each
of the group's heads' output from one C·Bᵀ, the decay mask from the time-step kernel's direct-sum factors. Backward: dx
with ``dCB`` summed over the group's heads and each head's intra-chunk ``d(A·dt)`` sums; then dC and dB, the heads
summed in tensor memory, with each head's gradient of ``cs`` through the entering state's output."""

from __future__ import annotations

import functools

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    fence_async_shared,
    get_tmem_reg_layout,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tma,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from halo.env import env_flag
from halo.kernels.gpu_fallback import supports_gluon

_cta_barrier = getattr(gl, "thread_barrier", None) or gl.barrier

_FORWARD_ENABLED = env_flag("HALO_MAMBA2_GROUP_FORWARD", True)
_BACKWARD_ENABLED = env_flag("HALO_MAMBA2_GROUP_BACKWARD", True)
_FUSED_ENABLED = env_flag("HALO_MAMBA2_FUSED_BACKWARD", True)
_CHUNK_DECAY_ENABLED = env_flag("HALO_MAMBA2_DC_DB_CHUNK_DECAY", True)
# One target row per thread over four warps: the 128-step chunk, whose 32-row blocks are the mask group's row tiles.
_CHUNK = 128
# The state the kernels were built and measured at: they reuse shared buffers sized for it.
_STATE = 128
_WARPS = 4
# Registers per thread of the fused backward's dx epilogue group; the mask group takes the rest.
_FUSED_EPILOGUE_REGS = 192
_FUSED_WORKER_REGS = 64
# The dC/dB kernel's output group, its warps and registers per thread, and its TMA and MMA warps' registers; the scale
# group takes the rest.
_DC_DB_WARPS = 8
_DC_DB_OUTPUT_REGS = 128
_DC_DB_WORKER_REGS = 48
_QUARTER = 32
_HEAD_DIMS = (32, 64)
_TMA_ALIGN = 16


@gluon.jit
def _exclusive_sum(before_left, last_left, before_right, last_right):
    """Scan step over runs held as (sum of all but the last value, last value)."""
    return before_left + last_left + before_right, last_right


@gluon.jit
def _fused_tile(tile, groups, chunks):
    """(batch row, chunk, group) of a persistent tile index, the group fastest."""
    group = tile % groups
    rest = tile // groups
    return rest // chunks, rest % chunks, group


@gluon.jit
def _fused_load_partition(
    c_desc, b_desc, x_desc, dy_desc, ds_desc, dt_desc, to_end_desc, into_desc, out_of_desc, within_desc, c_smem,
    b_smem, x_bufs, dy_bufs, ds_bufs, vec_bufs, within_bufs, bc_ready, bc_free, stage_ready, stage_free, tiles, groups,
    chunks, heads, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
):  # fmt: skip
    count = (tiles - pid + nprog - 1) // nprog
    stage_bytes: gl.constexpr = (
        x_desc.block_type.nbytes + dy_desc.block_type.nbytes + ds_desc.block_type.nbytes
        + 4 * dt_desc.block_type.nbytes + within_desc.block_type.nbytes
    )  # fmt: skip
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        if i > 0:
            mbarrier.wait(bc_free, (i - 1) & 1)
        mbarrier.expect(bc_ready, c_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_copy_global_to_shared(c_desc, [row, chunk * CHUNK, group * STATE], bc_ready, c_smem)
        tma.async_copy_global_to_shared(b_desc, [row, chunk * CHUNK, group * STATE], bc_ready, b_smem)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            if k >= 2:
                mbarrier.wait(stage_free.index(slot), ((k // 2) - 1) & 1)
            head = group * HEADS_PER_GROUP + member
            mbarrier.expect(stage_ready.index(slot), stage_bytes)
            tma.async_copy_global_to_shared(
                x_desc, [row, chunk * CHUNK, head * HEAD_DIM], stage_ready.index(slot), x_bufs.index(slot)
            )
            tma.async_copy_global_to_shared(
                dy_desc, [row, chunk * CHUNK, head * HEAD_DIM], stage_ready.index(slot), dy_bufs.index(slot)
            )
            tma.async_copy_global_to_shared(
                ds_desc, [((row * chunks + chunk) * heads + head) * HEAD_DIM, 0], stage_ready.index(slot),
                ds_bufs.index(slot),
            )  # fmt: skip
            # The head's time steps, decays to the chunk's end, into and out of each block, and within each block.
            sequence = row * heads + head
            ready = stage_ready.index(slot)
            tma.async_copy_global_to_shared(dt_desc, [sequence, chunk * CHUNK], ready, vec_bufs.index(slot * 4))
            tma.async_copy_global_to_shared(
                to_end_desc, [sequence, chunk * CHUNK], ready, vec_bufs.index(slot * 4 + 1)
            )
            tma.async_copy_global_to_shared(into_desc, [sequence, chunk * CHUNK], ready, vec_bufs.index(slot * 4 + 2))
            tma.async_copy_global_to_shared(
                out_of_desc, [sequence, chunk * CHUNK], ready, vec_bufs.index(slot * 4 + 3)
            )
            tma.async_copy_global_to_shared(
                within_desc,
                [sequence * (chunks * CHUNK) + chunk * CHUNK, 0],
                stage_ready.index(slot),
                within_bufs.index(slot),
            )


@gluon.jit
def _quarter_between(
    local, between_ptr, batch, chunk, chunks, heads, group, factor_rows, factor_blocks,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, QUARTER: gl.constexpr, GROUP: gl.constexpr,
):  # fmt: skip
    """The decay across whole blocks per (target, source block) of step ``local``'s quarter, zero where the source
    block is not before the target's."""
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    BLOCKS: gl.constexpr = QUARTER // GROUP
    GROUPS: gl.constexpr = CHUNK // GROUP
    head = group * HEADS_PER_GROUP + local // QUARTERS
    table = ((batch * heads + head) * chunks + chunk) * GROUPS * GROUPS
    row_block = factor_rows // GROUP
    source_block = (local % QUARTERS) * BLOCKS + factor_blocks
    return gl.load(
        between_ptr + table + row_block[:, None] * GROUPS + source_block[None, :] + 1,
        mask=source_block[None, :] < row_block[:, None], other=0.0,
    )  # fmt: skip


@gluon.jit
def _staged_between(
    between, quarter, factor_rows, factor_blocks, CHUNK: gl.constexpr, QUARTER: gl.constexpr, GROUP: gl.constexpr,
    LAYOUT: gl.constexpr,
):  # fmt: skip
    """The decay across whole blocks per (target row, source block) of ``quarter``, zero where the source block is not
    before the target's, from the head's table staged in shared memory (``between [blocks, blocks]``, block g's factor
    across blocks h + 1 to g - 1 at (g, h + 1)): read once per 8-row block by its 8 lanes and spread to their rows in
    registers, returned in ``LAYOUT``, the factor rows' layout."""
    BLOCKS: gl.constexpr = QUARTER // GROUP
    GROUPS: gl.constexpr = CHUNK // GROUP
    gl.static_assert(CHUNK == 128 and GROUP == 8 and BLOCKS == 4, "the spread layout below")
    # (target block, member, source block): a block's 8 members on lanes holding the same values.
    spread: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2]],
        lane_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [1, 0, 0], [2, 0, 0]],
        warp_bases=[[4, 0, 0], [8, 0, 0]],
        block_bases=[],
        shape=[GROUPS, GROUP, BLOCKS],
    )
    pairs_shape: gl.constexpr = [GROUPS, BLOCKS // 2, 2]
    # Source block h's factor sits at column h + 1: this quarter's columns past its first, and the next quarter's
    # first (none past the last quarter, where no target block is later than the source).
    here = between.slice(quarter * BLOCKS, BLOCKS, dim=1).load(gl.SliceLayout(1, spread))
    if quarter + 1 < GROUPS // BLOCKS:
        after = between.slice((quarter + 1) * BLOCKS, BLOCKS, dim=1).load(gl.SliceLayout(1, spread))
    else:
        after = gl.zeros_like(here)
    here_even, here_odd = gl.split(gl.reshape(here, pairs_shape))
    after_even, _ = gl.split(gl.reshape(after, pairs_shape))
    _, here_third = gl.split(here_even)
    after_first, _ = gl.split(after_even)
    shifted = gl.reshape(gl.join(here_odd, gl.join(here_third, after_first)), [GROUPS, BLOCKS])
    blocks = gl.convert_layout(shifted, gl.SliceLayout(1, spread))
    rows = gl.broadcast(blocks[:, None, :], gl.zeros([GROUPS, GROUP, BLOCKS], gl.float32, spread))[0]
    factors = gl.convert_layout(gl.reshape(rows, [CHUNK, BLOCKS]), LAYOUT)
    source_block = quarter * BLOCKS + factor_blocks
    return gl.where(source_block[None, :] < (factor_rows // GROUP)[:, None], factors, 0.0)


@gluon.jit
def _fused_issue_dx(
    k,
    w_smem,
    b_smem,
    dy_bufs,
    ds_bufs,
    dxi_tmem,
    dxs_tmem,
    w_ready,
    w_free,
    dx_ready,
    dx_free,
    CHUNK: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    STATE: gl.constexpr,
):
    """Head ``k``'s ``dx`` products: Wᵀ·dy into one accumulator, B·dSᵀ into the other."""
    slot = k % 2
    mbarrier.wait(w_ready, k & 1)
    if k >= 1:
        mbarrier.wait(dx_free, (k - 1) & 1)
    tcgen05_mma(w_smem.permute((1, 0)), dy_bufs.index(slot).reshape([CHUNK, HEAD_DIM]), dxi_tmem, use_acc=False)
    tcgen05_mma(
        b_smem.reshape([CHUNK, STATE]), ds_bufs.index(slot).permute((1, 0)), dxs_tmem, use_acc=False,
        mbarriers=[dx_ready, w_free],
    )  # fmt: skip


@gluon.jit
def _fused_mma_partition(
    c_smem, b_smem, x_bufs, dy_bufs, ds_bufs, w_smem, cb_tmem, g_tmem, dxi_tmem, dxs_tmem, bc_ready, bc_free,
    stage_ready, cb_ready, cb_free, g_ready, g_free, w_ready, w_free, dx_ready, dx_free, tiles, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
    QUARTER: gl.constexpr,
):  # fmt: skip
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    count = (tiles - pid + nprog - 1) // nprog
    for i in range(count):
        mbarrier.wait(bc_ready, i & 1)
        if i > 0:
            mbarrier.wait(cb_free, (i - 1) & 1)
        c_tile = c_smem.reshape([CHUNK, STATE])
        b_tile = b_smem.reshape([CHUNK, STATE])
        for quarter in gl.static_range(QUARTERS):
            tcgen05_mma(
                c_tile,
                b_tile.slice(quarter * QUARTER, QUARTER, dim=0).permute((1, 0)),
                cb_tmem.index(quarter),
                use_acc=False,
            )
        tcgen05_commit(cb_ready)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            mbarrier.wait(stage_ready.index(slot), (k // 2) & 1)
            dy = dy_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            x = x_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            for quarter in gl.static_range(QUARTERS):
                if k >= 1:
                    mbarrier.wait(g_free.index(quarter), (k - 1) & 1)
                tcgen05_mma(
                    dy,
                    x.slice(quarter * QUARTER, QUARTER, dim=0).permute((1, 0)),
                    g_tmem.index(quarter),
                    use_acc=False,
                    mbarriers=[g_ready.index(quarter)],
                )
                # The previous head's dx goes after this head's first two products, which feed the mask group.
                if quarter == 1 and member > 0:
                    _fused_issue_dx(
                        k - 1,
                        w_smem,
                        b_smem,
                        dy_bufs,
                        ds_bufs,
                        dxi_tmem,
                        dxs_tmem,
                        w_ready,
                        w_free,
                        dx_ready,
                        dx_free,
                        CHUNK,
                        HEAD_DIM,
                        STATE,
                    )
        # B serves the tile's last dx before the next tile's load may take it.
        _fused_issue_dx(
            (i + 1) * HEADS_PER_GROUP - 1,
            w_smem,
            b_smem,
            dy_bufs,
            ds_bufs,
            dxi_tmem,
            dxs_tmem,
            w_ready,
            w_free,
            dx_ready,
            dx_free,
            CHUNK,
            HEAD_DIM,
            STATE,
        )
        tcgen05_commit(bc_free)


@gluon.jit
def _fused_epilogue_partition(
    x_bufs, dy_bufs, vec_bufs, dxi_tmem, dxs_tmem, stage_ready, stage_free, dx_ready, dx_free, d_ptr, dx_ptr, ddt_ptr,
    dstate_cumsum_ptr, dd_ptr, length, stride_dx_row, tiles, groups, chunks, heads, pid, nprog,
    HAS_D: gl.constexpr, HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr,
):  # fmt: skip
    count = (tiles - pid + nprog - 1) // nprog
    PIECE: gl.constexpr = 16
    piece_tl: gl.constexpr = TensorMemoryLayout([CHUNK, PIECE], col_stride=1)
    dx_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, PIECE), piece_tl, gl.num_warps())
    rows = gl.arange(0, CHUNK, gl.SliceLayout(1, dx_layout))
    dims = gl.arange(0, PIECE, gl.SliceLayout(0, dx_layout))
    padded = chunks * CHUNK
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        batch = row.to(gl.int64)
        steps = chunk * CHUNK + rows
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            head = group * HEADS_PER_GROUP + member
            sequence = (batch * heads + head) * padded + chunk * CHUNK
            mbarrier.wait(stage_ready.index(slot), (k // 2) & 1)
            dt = vec_bufs.index(slot * 4).permute((1, 0)).load(dx_layout)
            to_end = vec_bufs.index(slot * 4 + 1).permute((1, 0)).load(dx_layout)
            d = 0.0
            if HAS_D:
                d = gl.load(d_ptr + head).to(gl.float32)
            mbarrier.wait(dx_ready, k & 1)
            x_tile = x_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            dy_tile = dy_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            ddt = gl.zeros([CHUNK], gl.float32, gl.SliceLayout(1, dx_layout))
            dstate = gl.zeros_like(ddt)
            dd = gl.zeros_like(ddt)
            # By 16-wide pieces of the head's dims, which keeps the epilogue's live values in registers.
            for piece in gl.static_range(HEAD_DIM // PIECE):
                intra = dxi_tmem.slice(piece * PIECE, PIECE).load(dx_layout)
                through_state = dxs_tmem.slice(piece * PIECE, PIECE).load(dx_layout) * to_end
                x = x_tile.slice(piece * PIECE, PIECE, dim=1).load(dx_layout).to(gl.float32)
                dy = dy_tile.slice(piece * PIECE, PIECE, dim=1).load(dx_layout).to(gl.float32)
                dxdt = intra + through_state
                dx = dxdt * dt
                if HAS_D:
                    dx += d * dy
                    dd += gl.sum(dy * x, 1)
                gl.store(
                    dx_ptr + (batch * length + steps)[:, None] * stride_dx_row + head * HEAD_DIM + piece * PIECE
                    + dims[None, :],
                    dx.to(dx_ptr.dtype.element_ty), mask=(steps < length)[:, None],
                )  # fmt: skip
                ddt += gl.sum(dxdt * x, 1)
                dstate += gl.sum(through_state * x, 1)
            _cta_barrier()
            mbarrier.arrive(dx_free)
            mbarrier.arrive(stage_free.index(slot))
            if HAS_D:
                gl.store(dd_ptr + (batch * chunks + chunk) * heads + head, gl.sum(dd, 0))
            gl.store(ddt_ptr + sequence + rows, ddt)
            gl.store(dstate_cumsum_ptr + sequence + rows, dstate * gl.sum(dt, 1))


@gluon.jit
def _fused_mask_partition(
    cb_tmem, g_tmem, dcb_tmem, w_smem, transposed, vec_bufs, within_bufs, stage_ready, cb_ready, cb_free, g_ready,
    g_free, w_ready, w_free, between_ptr, dcb_ptr, dintra_ptr, tiles, groups, chunks, heads, batches, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, QUARTER: gl.constexpr, GROUP: gl.constexpr,
):  # fmt: skip
    num_warps: gl.constexpr = gl.num_warps()
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    BLOCKS: gl.constexpr = QUARTER // GROUP
    count = (tiles - pid + nprog - 1) // nprog
    quarter_tl: gl.constexpr = TensorMemoryLayout([CHUNK, QUARTER], col_stride=1)
    tmem_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, QUARTER), quarter_tl, num_warps)
    layout: gl.constexpr = gl.BlockedLayout([1, QUARTER], [32, 1], [num_warps, 1], [1, 0])
    factor_layout: gl.constexpr = gl.BlockedLayout([1, BLOCKS, GROUP], [32, 1, 1], [num_warps, 1, 1], [2, 1, 0])
    column_layout: gl.constexpr = gl.BlockedLayout([CHUNK // num_warps, 1], [1, 32], [num_warps, 1], [0, 1])
    targets = gl.arange(0, CHUNK, gl.SliceLayout(1, layout))
    columns = gl.arange(0, QUARTER, gl.SliceLayout(0, layout))
    target_group = targets // GROUP
    factor_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, gl.SliceLayout(2, factor_layout)))
    factor_blocks = gl.arange(0, BLOCKS, gl.SliceLayout(0, gl.SliceLayout(2, factor_layout)))
    widths = gl.zeros([CHUNK, BLOCKS, GROUP], gl.float32, factor_layout)
    # The layout the column sums of each warp's 32-row block come back in.
    block_layout: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([1, CHUNK // num_warps, 1], [1, 1, 32], [num_warps, 1, 1], [1, 0, 2])
    )
    block = gl.arange(0, num_warps, gl.SliceLayout(1, block_layout))
    block_column = gl.arange(0, QUARTER, gl.SliceLayout(0, block_layout))
    padded = chunks * CHUNK
    plane = batches.to(gl.int64) * heads * padded
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        batch = row.to(gl.int64)
        chunk_start = chunk * CHUNK
        between_next = _quarter_between(
            0, between_ptr, batch, chunk, chunks, heads, group, factor_rows, factor_blocks, HEADS_PER_GROUP, CHUNK,
            QUARTER, GROUP,
        )  # fmt: skip
        mbarrier.wait(cb_ready, i & 1)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            sequence = (batch * heads + group * HEADS_PER_GROUP + member) * padded + chunk_start
            carry = gl.zeros([CHUNK], gl.float32, gl.SliceLayout(1, layout))
            # The head's decay rows, staged by the TMA warp.
            mbarrier.wait(stage_ready.index(slot), (k // 2) & 1)
            into = vec_bufs.index(slot * 4 + 2).permute((1, 0)).load(layout)
            within = within_bufs.index(slot).load(gl.SliceLayout(1, factor_layout))
            for quarter in gl.static_range(QUARTERS):
                local = member * QUARTERS + quarter
                source = quarter * QUARTER + columns
                # The decay across blocks comes from global memory a step ahead; the rest from the staged rows.
                between = between_next
                between_next = _quarter_between(
                    gl.minimum(local + 1, HEADS_PER_GROUP * QUARTERS - 1), between_ptr, batch, chunk, chunks, heads,
                    group, factor_rows, factor_blocks, HEADS_PER_GROUP, CHUNK, QUARTER, GROUP,
                )  # fmt: skip
                out_of = vec_bufs.index(slot * 4 + 3).slice(quarter * QUARTER, QUARTER, dim=1).load(layout)
                dt = vec_bufs.index(slot * 4).slice(quarter * QUARTER, QUARTER, dim=1).load(layout)
                mbarrier.wait(g_ready.index(quarter), k & 1)
                product_dy_x = gl.convert_layout(g_tmem.index(quarter).load(tmem_layout), layout)
                cb = gl.convert_layout(cb_tmem.index(quarter).load(tmem_layout), layout)
                _cta_barrier()
                mbarrier.arrive(g_free.index(quarter))
                between = gl.convert_layout(
                    gl.reshape(gl.broadcast(between[:, :, None], widths)[0], [CHUNK, QUARTER]), layout
                )
                within_wide = gl.convert_layout(
                    gl.reshape(gl.broadcast(within[:, None, :], widths)[0], [CHUNK, QUARTER]), layout
                )
                diagonal = (source // GROUP)[None, :] == target_group[:, None]
                decay = into * between * out_of + gl.where(diagonal, within_wide, 0.0)
                dweights = product_dy_x * decay * dt
                dcb = dcb_tmem.index(quarter)
                if member == 0:
                    dcb.store(gl.convert_layout(dweights, tmem_layout))
                else:
                    dcb.store(dcb.load(tmem_layout) + gl.convert_layout(dweights, tmem_layout))
                # W for dx, one source quarter's columns (the dx MMA reads it transposed): C·Bᵀ times the decay, the
                # time step applied after the dot.
                if quarter == 0 and k >= 1:
                    mbarrier.wait(w_free, (k - 1) & 1)
                w_smem.slice(quarter * QUARTER, QUARTER, dim=1).store((cb * decay).to(w_smem.dtype))
                # Each source's intra-chunk d(A·dt): the products before it in each later target row, summed directly.
                product = dweights * cb
                preceding, _ = gl.associative_scan((gl.zeros_like(product), product), 1, _exclusive_sum)
                preceding = carry[:, None] + preceding
                carry = carry + gl.sum(product, 1)
                transposed.store(gl.where(targets[:, None] >= source[None, :], preceding, 0.0))
                _cta_barrier()
                by_column = transposed.load(column_layout)
                per_block = gl.sum(gl.reshape(by_column, [num_warps, CHUNK // num_warps, QUARTER]), 1)
                gl.store(
                    dintra_ptr + block[:, None] * plane + sequence + quarter * QUARTER + block_column[None, :],
                    per_block,
                )
            fence_async_shared()
            _cta_barrier()
            mbarrier.arrive(w_ready)
        mbarrier.arrive(cb_free)
        cb_offset = ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK
        for quarter in gl.static_range(QUARTERS):
            source = quarter * QUARTER + columns
            dcb = gl.convert_layout(dcb_tmem.index(quarter).load(tmem_layout), layout)
            gl.store(
                dcb_ptr + cb_offset + targets[:, None] * CHUNK + source[None, :], dcb.to(dcb_ptr.dtype.element_ty)
            )


@gluon.jit(do_not_specialize=["length", "chunks", "batches", "tiles"])
def _fused_dx_dcb_kernel(
    c_desc, b_desc, x_desc, dy_desc, ds_desc, dt_desc, to_end_desc, into_desc, out_of_desc, within_desc, between_ptr,
    d_ptr, dx_ptr, ddt_ptr, dstate_cumsum_ptr, dd_ptr, dcb_ptr, dintra_ptr, length, stride_dx_row, chunks, heads,
    groups, batches, tiles,
    HAS_D: gl.constexpr, HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr,
    STATE: gl.constexpr, QUARTER: gl.constexpr, GROUP: gl.constexpr, W_LAYOUT: gl.constexpr,
    EPILOGUE_REGS: gl.constexpr, WORKER_REGS: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """Per (chunk, group) tile, persistent: C·Bᵀ once into tensor memory; per head and 32-source quarter dy·xᵀ, the
    masked dCB summed over the heads, each source's intra-chunk ``d(A·dt)`` sums per 32-row target block, and
    Wᵀ = (C·Bᵀ∘decay)ᵀ in shared memory; per head dx = (Wᵀ·dy + to_end∘(B·dSᵀ))·dt + D·dy and its time-step and
    ``dD`` partials. Warp roles: the mask group (default), the dx epilogue, the MMA warp and the TMA warp."""
    gl.static_assert(QUARTER == 32, "one column per lane")
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    c_smem = gl.allocate_shared_memory(c_desc.dtype, [1, CHUNK, STATE], c_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, [1, CHUNK, STATE], b_desc.layout)
    x_bufs = gl.allocate_shared_memory(x_desc.dtype, [2, 1, CHUNK, HEAD_DIM], x_desc.layout)
    dy_bufs = gl.allocate_shared_memory(dy_desc.dtype, [2, 1, CHUNK, HEAD_DIM], dy_desc.layout)
    ds_bufs = gl.allocate_shared_memory(ds_desc.dtype, [2, HEAD_DIM, STATE], ds_desc.layout)
    w_smem = gl.allocate_shared_memory(x_desc.dtype, [CHUNK, CHUNK], W_LAYOUT)
    vec_bufs = gl.allocate_shared_memory(gl.float32, [8, 1, CHUNK], dt_desc.layout)
    within_bufs = gl.allocate_shared_memory(gl.float32, [2, CHUNK, GROUP], within_desc.layout)
    # Once C·Bᵀ is done, C's buffer holds the mask group's column sums until the tile's last dx.
    transposed = c_smem._reinterpret(gl.float32, [CHUNK, QUARTER], gl.SwizzledSharedLayout(1, 1, 32, [1, 0]))
    bar_layout: gl.constexpr = mbarrier.MBarrierLayout()
    # One barrier each, the order fixed: bc_ready, bc_free, cb_ready, cb_free, w_ready, w_free, dx_ready, dx_free.
    singles = gl.allocate_shared_memory(gl.int64, [8, 1], bar_layout)
    bc_ready = singles.index(0)
    bc_free = singles.index(1)
    cb_ready = singles.index(2)
    cb_free = singles.index(3)
    w_ready = singles.index(4)
    w_free = singles.index(5)
    dx_ready = singles.index(6)
    dx_free = singles.index(7)
    stage_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    stage_free = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    g_ready = gl.allocate_shared_memory(gl.int64, [QUARTERS, 1], bar_layout)
    g_free = gl.allocate_shared_memory(gl.int64, [QUARTERS, 1], bar_layout)
    for i in gl.static_range(8):
        mbarrier.init(singles.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(stage_ready.index(i), count=1)
        mbarrier.init(stage_free.index(i), count=1)
    for i in gl.static_range(QUARTERS):
        mbarrier.init(g_ready.index(i), count=1)
        mbarrier.init(g_free.index(i), count=1)
    quarter_tl: gl.constexpr = TensorMemoryLayout([CHUNK, QUARTER], col_stride=1)
    cb_tmem = allocate_tensor_memory(gl.float32, [QUARTERS, CHUNK, QUARTER], quarter_tl)
    dcb_tmem = allocate_tensor_memory(gl.float32, [QUARTERS, CHUNK, QUARTER], quarter_tl)
    g_tmem = allocate_tensor_memory(gl.float32, [QUARTERS, CHUNK, QUARTER], quarter_tl)
    dx_tl: gl.constexpr = TensorMemoryLayout([CHUNK, HEAD_DIM], col_stride=1)
    dxi_tmem = allocate_tensor_memory(gl.float32, [CHUNK, HEAD_DIM], dx_tl)
    dxs_tmem = allocate_tensor_memory(gl.float32, [CHUNK, HEAD_DIM], dx_tl)
    gl.warp_specialize(
        [
            (_fused_mask_partition, (
                cb_tmem, g_tmem, dcb_tmem, w_smem, transposed, vec_bufs, within_bufs, stage_ready, cb_ready, cb_free,
                g_ready, g_free, w_ready, w_free, between_ptr, dcb_ptr, dintra_ptr, tiles, groups, chunks, heads,
                batches, pid, nprog, HEADS_PER_GROUP, CHUNK, QUARTER, GROUP,
            )),
            (_fused_epilogue_partition, (
                x_bufs, dy_bufs, vec_bufs, dxi_tmem, dxs_tmem, stage_ready, stage_free, dx_ready, dx_free, d_ptr,
                dx_ptr, ddt_ptr, dstate_cumsum_ptr, dd_ptr, length, stride_dx_row, tiles, groups, chunks, heads, pid, nprog,
                HAS_D,
                HEADS_PER_GROUP, CHUNK, HEAD_DIM,
            )),
            (_fused_mma_partition, (
                c_smem, b_smem, x_bufs, dy_bufs, ds_bufs, w_smem, cb_tmem, g_tmem, dxi_tmem, dxs_tmem, bc_ready,
                bc_free, stage_ready, cb_ready, cb_free, g_ready, g_free, w_ready, w_free, dx_ready, dx_free, tiles,
                pid, nprog, HEADS_PER_GROUP, CHUNK, HEAD_DIM, STATE, QUARTER,
            )),
            (_fused_load_partition, (
                c_desc, b_desc, x_desc, dy_desc, ds_desc, dt_desc, to_end_desc, into_desc, out_of_desc, within_desc,
                c_smem, b_smem, x_bufs, dy_bufs, ds_bufs, vec_bufs, within_bufs, bc_ready, bc_free, stage_ready,
                stage_free, tiles, groups, chunks, heads, pid, nprog, HEADS_PER_GROUP, CHUNK, HEAD_DIM, STATE,
            )),
        ],
        [4, 1, 1],
        [EPILOGUE_REGS, WORKER_REGS, WORKER_REGS],
    )  # fmt: skip
    _cta_barrier()
    for i in gl.static_range(8):
        mbarrier.invalidate(singles.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(stage_ready.index(i))
        mbarrier.invalidate(stage_free.index(i))
    for i in gl.static_range(QUARTERS):
        mbarrier.invalidate(g_ready.index(i))
        mbarrier.invalidate(g_free.index(i))


@gluon.jit
def _out_load_partition(
    c_desc, b_desc, x_desc, h_desc, dt_desc, cumsum_desc, into_desc, out_of_desc, within_desc, between_desc, c_smem,
    b_smem, x_bufs, h_bufs, vec_bufs, within_bufs, between_bufs, bc_ready, bc_free, stage_ready, stage_free, tiles,
    groups, chunks, heads, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
):  # fmt: skip
    count = (tiles - pid + nprog - 1) // nprog
    stage_bytes: gl.constexpr = (
        x_desc.block_type.nbytes + h_desc.block_type.nbytes + 4 * dt_desc.block_type.nbytes
        + within_desc.block_type.nbytes + between_desc.block_type.nbytes
    )  # fmt: skip
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        if i > 0:
            mbarrier.wait(bc_free, (i - 1) & 1)
        mbarrier.expect(bc_ready, c_desc.block_type.nbytes + b_desc.block_type.nbytes)
        tma.async_copy_global_to_shared(c_desc, [row, chunk * CHUNK, group * STATE], bc_ready, c_smem)
        tma.async_copy_global_to_shared(b_desc, [row, chunk * CHUNK, group * STATE], bc_ready, b_smem)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            if k >= 2:
                mbarrier.wait(stage_free.index(slot), ((k // 2) - 1) & 1)
            head = group * HEADS_PER_GROUP + member
            sequence = row * heads + head
            ready = stage_ready.index(slot)
            mbarrier.expect(ready, stage_bytes)
            tma.async_copy_global_to_shared(x_desc, [row, chunk * CHUNK, head * HEAD_DIM], ready, x_bufs.index(slot))
            tma.async_copy_global_to_shared(
                h_desc, [((row * chunks + chunk) * heads + head) * HEAD_DIM, 0], ready, h_bufs.index(slot)
            )
            tma.async_copy_global_to_shared(dt_desc, [sequence, chunk * CHUNK], ready, vec_bufs.index(slot * 4))
            tma.async_copy_global_to_shared(
                cumsum_desc, [sequence, chunk * CHUNK], ready, vec_bufs.index(slot * 4 + 1)
            )
            tma.async_copy_global_to_shared(into_desc, [sequence, chunk * CHUNK], ready, vec_bufs.index(slot * 4 + 2))
            tma.async_copy_global_to_shared(
                out_of_desc, [sequence, chunk * CHUNK], ready, vec_bufs.index(slot * 4 + 3)
            )
            tma.async_copy_global_to_shared(
                within_desc, [sequence * (chunks * CHUNK) + chunk * CHUNK, 0], ready, within_bufs.index(slot)
            )
            tma.async_copy_global_to_shared(
                between_desc, [(sequence * chunks + chunk) * (CHUNK // 8), 0], ready, between_bufs.index(slot)
            )


@gluon.jit
def _out_mma_partition(
    c_smem, b_smem, x_bufs, h_bufs, w_bufs, cb_tmem, intra_tmem, q_tmem, bc_ready, bc_free, stage_ready, cb_ready,
    cb_free, w_ready, w_free, head_ready, acc_free, tiles, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
    QUARTER: gl.constexpr,
):  # fmt: skip
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    count = (tiles - pid + nprog - 1) // nprog
    for i in range(count):
        mbarrier.wait(bc_ready, i & 1)
        if i > 0:
            mbarrier.wait(cb_free, (i - 1) & 1)
        c_tile = c_smem.reshape([CHUNK, STATE])
        b_tile = b_smem.reshape([CHUNK, STATE])
        for quarter in gl.static_range(QUARTERS):
            tcgen05_mma(
                c_tile, b_tile.slice(quarter * QUARTER, QUARTER, dim=0).permute((1, 0)), cb_tmem.index(quarter),
                use_acc=False,
            )  # fmt: skip
        tcgen05_commit(cb_ready)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            mbarrier.wait(stage_ready.index(slot), (k // 2) & 1)
            if k >= 2:
                mbarrier.wait(acc_free.index(slot), ((k // 2) - 1) & 1)
            x_tile = x_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            for quarter in gl.static_range(QUARTERS):
                step = k * QUARTERS + quarter
                mbarrier.wait(w_ready.index(quarter % 2), (step // 2) & 1)
                tcgen05_mma(
                    w_bufs.index(quarter % 2), x_tile.slice(quarter * QUARTER, QUARTER, dim=0),
                    intra_tmem.index(slot), use_acc=quarter > 0, mbarriers=[w_free.index(quarter % 2)],
                )  # fmt: skip
            tcgen05_mma(
                c_tile, h_bufs.index(slot).permute((1, 0)), q_tmem.index(slot), use_acc=False,
                mbarriers=[head_ready.index(slot)],
            )  # fmt: skip
        # C serves the tile's last C·Hᵀ before the next tile's load may take it.
        tcgen05_commit(bc_free)


@gluon.jit
def _out_weight_partition(
    cb_tmem, w_bufs, vec_bufs, within_bufs, between_bufs, stage_ready, cb_ready, cb_free, w_ready, w_free, tiles,
    groups, chunks, heads, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, QUARTER: gl.constexpr, GROUP: gl.constexpr,
):  # fmt: skip
    num_warps: gl.constexpr = gl.num_warps()
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    BLOCKS: gl.constexpr = QUARTER // GROUP
    count = (tiles - pid + nprog - 1) // nprog
    quarter_tl: gl.constexpr = TensorMemoryLayout([CHUNK, QUARTER], col_stride=1)
    tmem_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, QUARTER), quarter_tl, num_warps)
    layout: gl.constexpr = gl.BlockedLayout([1, QUARTER], [32, 1], [num_warps, 1], [1, 0])
    factor_layout: gl.constexpr = gl.BlockedLayout([1, BLOCKS, GROUP], [32, 1, 1], [num_warps, 1, 1], [2, 1, 0])
    targets = gl.arange(0, CHUNK, gl.SliceLayout(1, layout))
    columns = gl.arange(0, QUARTER, gl.SliceLayout(0, layout))
    target_group = targets // GROUP
    factor_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, gl.SliceLayout(2, factor_layout)))
    factor_blocks = gl.arange(0, BLOCKS, gl.SliceLayout(0, gl.SliceLayout(2, factor_layout)))
    widths = gl.zeros([CHUNK, BLOCKS, GROUP], gl.float32, factor_layout)
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        mbarrier.wait(cb_ready, i & 1)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            mbarrier.wait(stage_ready.index(slot), (k // 2) & 1)
            into = vec_bufs.index(slot * 4 + 2).permute((1, 0)).load(layout)
            within = within_bufs.index(slot).load(gl.SliceLayout(1, factor_layout))
            for quarter in gl.static_range(QUARTERS):
                step = k * QUARTERS + quarter
                source = quarter * QUARTER + columns
                between = _staged_between(
                    between_bufs.index(slot), quarter, factor_rows, factor_blocks, CHUNK, QUARTER, GROUP,
                    gl.SliceLayout(2, factor_layout),
                )  # fmt: skip
                out_of = vec_bufs.index(slot * 4 + 3).slice(quarter * QUARTER, QUARTER, dim=1).load(layout)
                dt = vec_bufs.index(slot * 4).slice(quarter * QUARTER, QUARTER, dim=1).load(layout)
                cb = gl.convert_layout(cb_tmem.index(quarter).load(tmem_layout), layout)
                between = gl.convert_layout(
                    gl.reshape(gl.broadcast(between[:, :, None], widths)[0], [CHUNK, QUARTER]), layout
                )
                within_wide = gl.convert_layout(
                    gl.reshape(gl.broadcast(within[:, None, :], widths)[0], [CHUNK, QUARTER]), layout
                )
                diagonal = (source // GROUP)[None, :] == target_group[:, None]
                decay = into * between * out_of + gl.where(diagonal, within_wide, 0.0)
                weights = (cb * decay * dt).to(w_bufs.dtype)
                # The MMA two steps back has finished with this W buffer.
                if step >= 2:
                    mbarrier.wait(w_free.index(quarter % 2), ((step - 2) // 2) & 1)
                w_bufs.index(quarter % 2).store(weights)
                fence_async_shared()
                _cta_barrier()
                mbarrier.arrive(w_ready.index(quarter % 2))
        mbarrier.arrive(cb_free)


@gluon.jit
def _out_epilogue_partition(
    x_bufs, vec_bufs, intra_tmem, q_tmem, y_smem, y_desc, stage_free, head_ready, acc_free, d_ptr, tiles, groups,
    chunks, heads, pid, nprog,
    HAS_D: gl.constexpr, HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr,
):  # fmt: skip
    """y = exp(cs_t)·(C·Hᵀ) + W·x + D·x per head, by 16-wide pieces, into shared memory and out by TMA."""
    count = (tiles - pid + nprog - 1) // nprog
    PIECE: gl.constexpr = 16
    piece_tl: gl.constexpr = TensorMemoryLayout([CHUNK, PIECE], col_stride=1)
    y_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, PIECE), piece_tl, gl.num_warps())
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            head = group * HEADS_PER_GROUP + member
            d = 0.0
            if HAS_D:
                d = gl.load(d_ptr + head).to(gl.float32)
            mbarrier.wait(head_ready.index(slot), (k // 2) & 1)
            decay_in = gl.exp(vec_bufs.index(slot * 4 + 1).permute((1, 0)).load(y_layout))
            x_tile = x_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            # The last head's output has left the staging buffer.
            tma.store_wait(0)
            _cta_barrier()
            for piece in gl.static_range(HEAD_DIM // PIECE):
                y = q_tmem.index(slot).slice(piece * PIECE, PIECE).load(y_layout) * decay_in
                y += intra_tmem.index(slot).slice(piece * PIECE, PIECE).load(y_layout)
                if HAS_D:
                    y += d * x_tile.slice(piece * PIECE, PIECE, dim=1).load(y_layout).to(gl.float32)
                y_smem.reshape([CHUNK, HEAD_DIM]).slice(piece * PIECE, PIECE, dim=1).store(y.to(y_desc.dtype))
            fence_async_shared()
            _cta_barrier()
            mbarrier.arrive(acc_free.index(slot))
            mbarrier.arrive(stage_free.index(slot))
            # TMA drops the rows past the sequence.
            tma.async_copy_shared_to_global(y_desc, [row, chunk * CHUNK, head * HEAD_DIM], y_smem)
    tma.store_wait(0)


@gluon.jit(do_not_specialize=["chunks", "tiles"])
def _fused_out_kernel(
    c_desc, b_desc, x_desc, h_desc, y_desc, dt_desc, cumsum_desc, into_desc, out_of_desc, within_desc, between_desc,
    d_ptr, chunks, heads, groups, tiles,
    HAS_D: gl.constexpr, HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr,
    STATE: gl.constexpr, QUARTER: gl.constexpr, GROUP: gl.constexpr, W_LAYOUT: gl.constexpr,
    EPILOGUE_REGS: gl.constexpr, WORKER_REGS: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """``y_t = exp(cs_t)·C_t·H_c + Σ_{s≤t} C_t·B_s·exp(Σ_{s<k≤t} A·dt_k)·dt_s·x_s + D·x_t`` for each head of a (chunk,
    group) tile, C·Bᵀ once per tile, persistent over the tiles with warp roles: the weight group (default), the output
    epilogue, the MMA warp and the TMA warp, which stages each head's x, entering state and decay rows."""
    gl.static_assert(QUARTER == 32, "the weight group takes one 32-source quarter a step")
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    c_smem = gl.allocate_shared_memory(c_desc.dtype, [1, CHUNK, STATE], c_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, [1, CHUNK, STATE], b_desc.layout)
    x_bufs = gl.allocate_shared_memory(x_desc.dtype, [2, 1, CHUNK, HEAD_DIM], x_desc.layout)
    h_bufs = gl.allocate_shared_memory(h_desc.dtype, [2, HEAD_DIM, STATE], h_desc.layout)
    vec_bufs = gl.allocate_shared_memory(gl.float32, [8, 1, CHUNK], dt_desc.layout)
    within_bufs = gl.allocate_shared_memory(gl.float32, [2, CHUNK, GROUP], within_desc.layout)
    between_bufs = gl.allocate_shared_memory(gl.float32, [2, CHUNK // GROUP, CHUNK // GROUP], between_desc.layout)
    w_bufs = gl.allocate_shared_memory(x_desc.dtype, [2, CHUNK, QUARTER], W_LAYOUT)
    y_smem = gl.allocate_shared_memory(y_desc.dtype, [1, CHUNK, HEAD_DIM], y_desc.layout)
    bar_layout: gl.constexpr = mbarrier.MBarrierLayout()
    # One barrier each, the order fixed: bc_ready, bc_free, cb_ready, cb_free.
    singles = gl.allocate_shared_memory(gl.int64, [4, 1], bar_layout)
    bc_ready = singles.index(0)
    bc_free = singles.index(1)
    cb_ready = singles.index(2)
    cb_free = singles.index(3)
    stage_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    stage_free = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    w_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    w_free = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    head_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    acc_free = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    for i in gl.static_range(4):
        mbarrier.init(singles.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(stage_ready.index(i), count=1)
        mbarrier.init(stage_free.index(i), count=1)
        mbarrier.init(w_ready.index(i), count=1)
        mbarrier.init(w_free.index(i), count=1)
        mbarrier.init(head_ready.index(i), count=1)
        mbarrier.init(acc_free.index(i), count=1)
    quarter_tl: gl.constexpr = TensorMemoryLayout([CHUNK, QUARTER], col_stride=1)
    cb_tmem = allocate_tensor_memory(gl.float32, [QUARTERS, CHUNK, QUARTER], quarter_tl)
    head_tl: gl.constexpr = TensorMemoryLayout([CHUNK, HEAD_DIM], col_stride=1)
    intra_tmem = allocate_tensor_memory(gl.float32, [2, CHUNK, HEAD_DIM], head_tl)
    q_tmem = allocate_tensor_memory(gl.float32, [2, CHUNK, HEAD_DIM], head_tl)
    gl.warp_specialize(
        [
            (_out_weight_partition, (
                cb_tmem, w_bufs, vec_bufs, within_bufs, between_bufs, stage_ready, cb_ready, cb_free, w_ready, w_free,
                tiles, groups, chunks, heads, pid, nprog, HEADS_PER_GROUP, CHUNK, QUARTER, GROUP,
            )),
            (_out_epilogue_partition, (
                x_bufs, vec_bufs, intra_tmem, q_tmem, y_smem, y_desc, stage_free, head_ready, acc_free, d_ptr, tiles,
                groups, chunks, heads, pid, nprog, HAS_D, HEADS_PER_GROUP, CHUNK, HEAD_DIM,
            )),
            (_out_mma_partition, (
                c_smem, b_smem, x_bufs, h_bufs, w_bufs, cb_tmem, intra_tmem, q_tmem, bc_ready, bc_free, stage_ready,
                cb_ready, cb_free, w_ready, w_free, head_ready, acc_free, tiles, pid, nprog, HEADS_PER_GROUP, CHUNK,
                HEAD_DIM, STATE, QUARTER,
            )),
            (_out_load_partition, (
                c_desc, b_desc, x_desc, h_desc, dt_desc, cumsum_desc, into_desc, out_of_desc, within_desc, between_desc,
                c_smem, b_smem, x_bufs, h_bufs, vec_bufs, within_bufs, between_bufs, bc_ready, bc_free, stage_ready,
                stage_free, tiles,
                groups, chunks, heads, pid, nprog, HEADS_PER_GROUP, CHUNK, HEAD_DIM, STATE,
            )),
        ],
        [4, 1, 1],
        [EPILOGUE_REGS, WORKER_REGS, WORKER_REGS],
    )  # fmt: skip
    _cta_barrier()
    for i in gl.static_range(4):
        mbarrier.invalidate(singles.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(stage_ready.index(i))
        mbarrier.invalidate(stage_free.index(i))
        mbarrier.invalidate(w_ready.index(i))
        mbarrier.invalidate(w_free.index(i))
        mbarrier.invalidate(head_ready.index(i))
        mbarrier.invalidate(acc_free.index(i))


@gluon.jit
def _dc_db_load_partition(
    c_desc, b_desc, dcb_desc, dy_desc, x_desc, ds_desc, h_desc, cumsum_desc, scale_desc, c_smem, b_smem, dcb_smem,
    h_bufs, dy_bufs, x_bufs, ds_bufs, vec_bufs, tile_ready, tile_free, dcb_done, stage_ready, stage_free, h_ready,
    h_free, tiles, groups, chunks, heads, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
    CHUNK_DECAY: gl.constexpr,
):  # fmt: skip
    count = (tiles - pid + nprog - 1) // nprog
    tile_bytes: gl.constexpr = c_desc.block_type.nbytes + b_desc.block_type.nbytes + dcb_desc.block_type.nbytes
    stage_bytes: gl.constexpr = (
        dy_desc.block_type.nbytes + x_desc.block_type.nbytes + ds_desc.block_type.nbytes
        + 2 * cumsum_desc.block_type.nbytes
    )  # fmt: skip
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        # The last tile's MMAs are done with C, B and the dCB buffer, which its entering states took.
        if i > 0:
            mbarrier.wait(tile_free, (i - 1) & 1)
        mbarrier.expect(tile_ready, tile_bytes)
        tma.async_copy_global_to_shared(c_desc, [row, chunk * CHUNK, group * STATE], tile_ready, c_smem)
        tma.async_copy_global_to_shared(b_desc, [row, chunk * CHUNK, group * STATE], tile_ready, b_smem)
        if CHUNK_DECAY:
            # The scale group may still be reading the last two heads' entering states.
            for back in gl.static_range(1, 3):
                last = i * HEADS_PER_GROUP - back
                if last >= 0:
                    mbarrier.wait(h_free.index(last % 2), (last // 2) & 1)
        tma.async_copy_global_to_shared(
            dcb_desc, [((row * chunks + chunk) * groups + group) * CHUNK, 0], tile_ready, dcb_smem
        )
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            head = group * HEADS_PER_GROUP + member
            if k >= 2:
                mbarrier.wait(stage_free.index(slot), ((k // 2) - 1) & 1)
            ready = stage_ready.index(slot)
            mbarrier.expect(ready, stage_bytes)
            tma.async_copy_global_to_shared(dy_desc, [row, chunk * CHUNK, head * HEAD_DIM], ready, dy_bufs.index(slot))
            tma.async_copy_global_to_shared(x_desc, [row, chunk * CHUNK, head * HEAD_DIM], ready, x_bufs.index(slot))
            state_row = ((row * chunks + chunk) * heads + head) * HEAD_DIM
            tma.async_copy_global_to_shared(ds_desc, [state_row, 0], ready, ds_bufs.index(slot))
            tma.async_copy_global_to_shared(
                cumsum_desc, [row * heads + head, chunk * CHUNK], ready, vec_bufs.index(slot * 2)
            )
            tma.async_copy_global_to_shared(
                scale_desc, [row * heads + head, chunk * CHUNK], ready, vec_bufs.index(slot * 2 + 1)
            )
            # The entering states share the dCB buffer, free once the tile's dCB MMAs are done.
            if member == 0:
                mbarrier.wait(dcb_done, i & 1)
            if k >= 2:
                mbarrier.wait(h_free.index(slot), ((k // 2) - 1) & 1)
            mbarrier.expect(h_ready.index(slot), h_desc.block_type.nbytes)
            tma.async_copy_global_to_shared(h_desc, [state_row, 0], h_ready.index(slot), h_bufs.index(slot))


@gluon.jit
def _dc_db_scale_partition(
    dy_bufs, x_bufs, ds_bufs, h_bufs, vec_bufs, stage_ready, scaled_ready, stage_free, h_ready, h_free, dlast_ptr,
    tiles, groups, chunks, heads, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
    CHUNK_DECAY: gl.constexpr,
):  # fmt: skip
    """Each head's dy rows times exp(cs) and x rows times the state scale, in bf16 in place, so the heads' sums
    accumulate in tensor memory; then, where ``CHUNK_DECAY``, the gradient of the chunk's ``cs_last`` through the state
    passing, exp(cs_last)·Σ dS∘H, while the head's MMAs run."""
    count = (tiles - pid + nprog - 1) // nprog
    head_tl: gl.constexpr = TensorMemoryLayout([CHUNK, HEAD_DIM], col_stride=1)
    row_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, HEAD_DIM), head_tl, gl.num_warps())
    rows = gl.arange(0, CHUNK, gl.SliceLayout(1, row_layout))[:, None]
    # The exit dot by pieces of a few rows of dS and H, so it holds few registers.
    STATE_THREADS: gl.constexpr = min(STATE // 8, 32)
    PIECE_ROWS: gl.constexpr = 32 // STATE_THREADS * gl.num_warps()
    gl.static_assert(HEAD_DIM % PIECE_ROWS == 0)
    state_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32 // STATE_THREADS, STATE_THREADS], [gl.num_warps(), 1], [1, 0]
    )
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            mbarrier.wait(stage_ready.index(slot), (k // 2) & 1)
            cs = vec_bufs.index(slot * 2).permute((1, 0)).load(row_layout)
            scale = vec_bufs.index(slot * 2 + 1).permute((1, 0)).load(row_layout)
            dy_tile = dy_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            x_tile = x_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            dy_tile.store((dy_tile.load(row_layout).to(gl.float32) * gl.exp(cs)).to(dy_tile.dtype))
            x_tile.store((x_tile.load(row_layout).to(gl.float32) * scale).to(x_tile.dtype))
            fence_async_shared()
            _cta_barrier()
            mbarrier.arrive(scaled_ready.index(slot))
            if CHUNK_DECAY:
                cs_last = gl.max(gl.max(gl.where(rows == CHUNK - 1, cs, -float("inf")), 1), 0)
                mbarrier.wait(h_ready.index(slot), (k // 2) & 1)
                products = gl.zeros([PIECE_ROWS, STATE], gl.float32, state_layout)
                for piece in gl.static_range(HEAD_DIM // PIECE_ROWS):
                    ds = ds_bufs.index(slot).slice(piece * PIECE_ROWS, PIECE_ROWS).load(state_layout)
                    entering = h_bufs.index(slot).slice(piece * PIECE_ROWS, PIECE_ROWS).load(state_layout)
                    products += ds.to(gl.float32) * entering.to(gl.float32)
                exit_dot = gl.sum(gl.sum(products, 1), 0)
                _cta_barrier()
                mbarrier.arrive(h_free.index(slot))
                mbarrier.arrive(stage_free.index(slot))
                head = group * HEADS_PER_GROUP + member
                gl.store(dlast_ptr + (row.to(gl.int64) * heads + head) * chunks + chunk, gl.exp(cs_last) * exit_dot)


@gluon.jit
def _dc_db_mma_partition(
    c_smem, b_smem, dcb_smem, h_bufs, dy_bufs, x_bufs, ds_bufs, dc_tmem, db_tmem, q_tmem, tile_ready, tile_free,
    dcb_done, acc_ready, acc_free, scaled_ready, h_ready, h_free, head_done, q_free, tiles, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
):  # fmt: skip
    count = (tiles - pid + nprog - 1) // nprog
    for i in range(count):
        mbarrier.wait(tile_ready, i & 1)
        if i > 0:
            mbarrier.wait(acc_free, (i - 1) & 1)
        c_tile = c_smem.reshape([CHUNK, STATE])
        b_tile = b_smem.reshape([CHUNK, STATE])
        tcgen05_mma(dcb_smem, b_tile, dc_tmem, use_acc=False)
        tcgen05_mma(dcb_smem.permute((1, 0)), c_tile, db_tmem, use_acc=False, mbarriers=[dcb_done])
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            mbarrier.wait(scaled_ready.index(slot), (k // 2) & 1)
            mbarrier.wait(h_ready.index(slot), (k // 2) & 1)
            if k >= 2:
                mbarrier.wait(q_free.index(slot), ((k // 2) - 1) & 1)
            h = h_bufs.index(slot)
            tcgen05_mma(dy_bufs.index(slot).reshape([CHUNK, HEAD_DIM]), h, dc_tmem, use_acc=True)
            tcgen05_mma(x_bufs.index(slot).reshape([CHUNK, HEAD_DIM]), ds_bufs.index(slot), db_tmem, use_acc=True)
            tcgen05_mma(
                c_tile, h.permute((1, 0)), q_tmem.index(slot), use_acc=False,
                mbarriers=[head_done.index(slot), h_free.index(slot)],
            )  # fmt: skip
        tcgen05_commit(acc_ready)
        tcgen05_commit(tile_free)


@gluon.jit
def _dc_db_output_partition(
    dy_bufs, dc_tmem, db_tmem, q_tmem, stage_free, head_done, q_free, acc_ready, acc_free, dc_ptr, db_ptr,
    dout_cumsum_ptr, length, stride_dc_row, stride_db_row, tiles, groups, chunks, heads, pid, nprog,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
):  # fmt: skip
    """Per head the gradient of ``cs_t`` through the entering state's output, Σ_p (exp(cs)∘dy)·(C·Hᵀ); per tile dC
    and dB, by 32-wide pieces."""
    count = (tiles - pid + nprog - 1) // nprog
    head_tl: gl.constexpr = TensorMemoryLayout([CHUNK, HEAD_DIM], col_stride=1)
    row_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, HEAD_DIM), head_tl, gl.num_warps())
    PIECE: gl.constexpr = 32
    piece_tl: gl.constexpr = TensorMemoryLayout([CHUNK, PIECE], col_stride=1)
    acc_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, PIECE), piece_tl, gl.num_warps())
    rows = gl.arange(0, CHUNK, gl.SliceLayout(1, row_layout))
    acc_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, acc_layout))
    acc_columns = gl.arange(0, PIECE, gl.SliceLayout(0, acc_layout))
    padded = chunks * CHUNK
    for i in range(count):
        row, chunk, group = _fused_tile(pid + i * nprog, groups, chunks)
        batch = row.to(gl.int64)
        for member in range(HEADS_PER_GROUP):
            k = i * HEADS_PER_GROUP + member
            slot = k % 2
            head = group * HEADS_PER_GROUP + member
            mbarrier.wait(head_done.index(slot), (k // 2) & 1)
            dys = dy_bufs.index(slot).reshape([CHUNK, HEAD_DIM]).load(row_layout).to(gl.float32)
            dout = gl.sum(dys * q_tmem.index(slot).load(row_layout), 1)
            _cta_barrier()
            mbarrier.arrive(q_free.index(slot))
            mbarrier.arrive(stage_free.index(slot))
            gl.store(dout_cumsum_ptr + (batch * heads + head) * padded + chunk * CHUNK + rows, dout)
        mbarrier.wait(acc_ready, i & 1)
        steps = chunk * CHUNK + acc_rows
        in_sequence = (steps < length)[:, None]
        token = (batch * length + steps)[:, None]
        for piece in gl.static_range(STATE // PIECE):
            columns = group * STATE + piece * PIECE + acc_columns[None, :]
            gl.store(
                dc_ptr + token * stride_dc_row + columns,
                dc_tmem.slice(piece * PIECE, PIECE).load(acc_layout).to(dc_ptr.dtype.element_ty), mask=in_sequence,
            )  # fmt: skip
            gl.store(
                db_ptr + token * stride_db_row + columns,
                db_tmem.slice(piece * PIECE, PIECE).load(acc_layout).to(db_ptr.dtype.element_ty), mask=in_sequence,
            )  # fmt: skip
        _cta_barrier()
        mbarrier.arrive(acc_free)


@gluon.jit(do_not_specialize=["length", "chunks", "tiles"])
def _persistent_dc_db_kernel(
    c_desc, b_desc, dcb_desc, dy_desc, x_desc, ds_desc, h_desc, cumsum_desc, scale_desc, dc_ptr, db_ptr,
    dout_cumsum_ptr, dlast_ptr, length, chunks, heads, groups, tiles, stride_dc_row, stride_db_row,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
    H_LAYOUT: gl.constexpr, CHUNK_DECAY: gl.constexpr, OUTPUT_WARPS: gl.constexpr, OUTPUT_REGS: gl.constexpr,
    WORKER_REGS: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """``dC = dCB·B + Σ_h (exp(cs)∘dy_h)·H_h`` and ``dB = dCBᵀ·C + Σ_h (state_scale∘x_h)·dS_h`` for each (chunk,
    group) tile, the head sums accumulating in tensor memory, and per head the gradient of ``cs_t`` through the entering
    state's output, persistent over the tiles with warp roles: the scale group (default), the output group, the MMA
    warp and the TMA warp, which stages each head's dy, x, state gradient, entering state and decay rows. Where
    ``CHUNK_DECAY`` the scale group also takes each chunk's ``cs_last`` gradient through the state passing, which the
    gradient walk then skips."""
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    c_smem = gl.allocate_shared_memory(c_desc.dtype, [1, CHUNK, STATE], c_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, [1, CHUNK, STATE], b_desc.layout)
    dcb_smem = gl.allocate_shared_memory(dcb_desc.dtype, [CHUNK, CHUNK], dcb_desc.layout)
    # Once a tile's dCB MMAs are done, its buffer holds two heads' entering states.
    h_bufs = dcb_smem._reinterpret(h_desc.dtype, [2, HEAD_DIM, STATE], H_LAYOUT)
    dy_bufs = gl.allocate_shared_memory(dy_desc.dtype, [2, 1, CHUNK, HEAD_DIM], dy_desc.layout)
    x_bufs = gl.allocate_shared_memory(x_desc.dtype, [2, 1, CHUNK, HEAD_DIM], x_desc.layout)
    ds_bufs = gl.allocate_shared_memory(ds_desc.dtype, [2, HEAD_DIM, STATE], ds_desc.layout)
    vec_bufs = gl.allocate_shared_memory(gl.float32, [4, 1, CHUNK], cumsum_desc.layout)
    bar_layout: gl.constexpr = mbarrier.MBarrierLayout()
    # One barrier each, the order fixed: tile_ready, tile_free, dcb_done, acc_ready, acc_free.
    singles = gl.allocate_shared_memory(gl.int64, [5, 1], bar_layout)
    tile_ready = singles.index(0)
    tile_free = singles.index(1)
    dcb_done = singles.index(2)
    acc_ready = singles.index(3)
    acc_free = singles.index(4)
    stage_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    stage_free = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    scaled_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    h_ready = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    h_free = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    head_done = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    q_free = gl.allocate_shared_memory(gl.int64, [2, 1], bar_layout)
    for i in gl.static_range(5):
        mbarrier.init(singles.index(i), count=1)
    # Where the scale group takes the exit dot, it frees the head's state gradient and entering state too.
    readers: gl.constexpr = 2 if CHUNK_DECAY else 1
    for i in gl.static_range(2):
        mbarrier.init(stage_ready.index(i), count=1)
        mbarrier.init(stage_free.index(i), count=readers)
        mbarrier.init(scaled_ready.index(i), count=1)
        mbarrier.init(h_ready.index(i), count=1)
        mbarrier.init(h_free.index(i), count=readers)
        mbarrier.init(head_done.index(i), count=1)
        mbarrier.init(q_free.index(i), count=1)
    acc_tl: gl.constexpr = TensorMemoryLayout([CHUNK, STATE], col_stride=1)
    dc_tmem = allocate_tensor_memory(gl.float32, [CHUNK, STATE], acc_tl)
    db_tmem = allocate_tensor_memory(gl.float32, [CHUNK, STATE], acc_tl)
    head_tl: gl.constexpr = TensorMemoryLayout([CHUNK, HEAD_DIM], col_stride=1)
    q_tmem = allocate_tensor_memory(gl.float32, [2, CHUNK, HEAD_DIM], head_tl)
    gl.warp_specialize(
        [
            (_dc_db_scale_partition, (
                dy_bufs, x_bufs, ds_bufs, h_bufs, vec_bufs, stage_ready, scaled_ready, stage_free, h_ready, h_free,
                dlast_ptr, tiles, groups, chunks, heads, pid, nprog, HEADS_PER_GROUP, CHUNK, HEAD_DIM, STATE,
                CHUNK_DECAY,
            )),
            (_dc_db_output_partition, (
                dy_bufs, dc_tmem, db_tmem, q_tmem, stage_free, head_done, q_free, acc_ready, acc_free, dc_ptr, db_ptr,
                dout_cumsum_ptr, length, stride_dc_row, stride_db_row, tiles, groups, chunks, heads, pid, nprog,
                HEADS_PER_GROUP, CHUNK, HEAD_DIM, STATE,
            )),
            (_dc_db_mma_partition, (
                c_smem, b_smem, dcb_smem, h_bufs, dy_bufs, x_bufs, ds_bufs, dc_tmem, db_tmem, q_tmem, tile_ready,
                tile_free, dcb_done, acc_ready, acc_free, scaled_ready, h_ready, h_free, head_done, q_free, tiles, pid,
                nprog, HEADS_PER_GROUP, CHUNK, HEAD_DIM, STATE,
            )),
            (_dc_db_load_partition, (
                c_desc, b_desc, dcb_desc, dy_desc, x_desc, ds_desc, h_desc, cumsum_desc, scale_desc, c_smem, b_smem,
                dcb_smem, h_bufs, dy_bufs, x_bufs, ds_bufs, vec_bufs, tile_ready, tile_free, dcb_done, stage_ready,
                stage_free, h_ready, h_free, tiles, groups, chunks, heads, pid, nprog, HEADS_PER_GROUP, CHUNK,
                HEAD_DIM, STATE, CHUNK_DECAY,
            )),
        ],
        [OUTPUT_WARPS, 1, 1],
        [OUTPUT_REGS, WORKER_REGS, WORKER_REGS],
    )  # fmt: skip
    _cta_barrier()
    for i in gl.static_range(5):
        mbarrier.invalidate(singles.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(stage_ready.index(i))
        mbarrier.invalidate(stage_free.index(i))
        mbarrier.invalidate(scaled_ready.index(i))
        mbarrier.invalidate(h_ready.index(i))
        mbarrier.invalidate(h_free.index(i))
        mbarrier.invalidate(head_done.index(i))
        mbarrier.invalidate(q_free.index(i))


_GLUON_DTYPES = {torch.bfloat16: gl.bfloat16, torch.float16: gl.float16}


@functools.cache
def _shared_layout(shape: tuple[int, ...], dtype: torch.dtype) -> gl.NVMMASharedLayout:
    return gl.NVMMASharedLayout.get_default_for(list(shape), _GLUON_DTYPES[dtype])


def supports_chunk_group(device: torch.device, dtype: torch.dtype, chunk: int, head_dim: int, state: int) -> bool:
    """Whether the per-chunk-and-group Gluon kernels take a layer: SM100/SM103 Blackwell, a 16-bit dtype, chunk 128,
    head width 32 or 64 and state 128."""
    return (
        supports_gluon(device)
        and dtype in (torch.bfloat16, torch.float16)
        and chunk == _CHUNK
        and head_dim in _HEAD_DIMS
        and state == _STATE
    )


def _takes(x: torch.Tensor, B: torch.Tensor, chunk: int) -> bool:
    return x.numel() > 0 and supports_chunk_group(x.device, x.dtype, chunk, x.shape[3], B.shape[3])


def _takes_states(x: torch.Tensor, B: torch.Tensor, chunk: int, states: torch.Tensor) -> bool:
    """:func:`_takes`, ``B [batch, length, groups, state]`` giving the state, with entering states in x's dtype,
    contiguous, as the state walk stores them by default, so TMA reads them as MMA operands."""
    return _takes(x, B, chunk) and states.dtype == x.dtype and states.is_contiguous()


def uses_group_forward(x: torch.Tensor, B: torch.Tensor, chunk: int, states: torch.Tensor) -> bool:
    """Whether the scan's forward takes the Gluon output kernel: ``HALO_MAMBA2_GROUP_FORWARD`` on (the default) where
    :func:`_takes_states` holds."""
    return _FORWARD_ENABLED and _takes_states(x, B, chunk, states)


def uses_group_backward(x: torch.Tensor, B: torch.Tensor, chunk: int, states: torch.Tensor) -> bool:
    """Whether the scan's backward takes the Gluon dC/dB kernel: ``HALO_MAMBA2_GROUP_BACKWARD`` on (the default) where
    :func:`_takes_states` holds."""
    return _BACKWARD_ENABLED and _takes_states(x, B, chunk, states)


def uses_dc_db_chunk_decay(x: torch.Tensor, B: torch.Tensor, chunk: int, states: torch.Tensor) -> bool:
    """Whether the dC/dB kernel also takes each chunk's ``cs_last`` gradient through the state passing,
    ``exp(cs_last)·Σ dS∘H``, from the tiles it holds, so the gradient walk need not read the entering states:
    ``HALO_MAMBA2_DC_DB_CHUNK_DECAY`` on (the default) where :func:`uses_group_backward` holds."""
    return _CHUNK_DECAY_ENABLED and uses_group_backward(x, B, chunk, states)


def fuses_backward(x: torch.Tensor, B: torch.Tensor, chunk: int) -> bool:
    """Whether the backward's dx and dCB take the fused persistent kernel, given state gradients in x's dtype:
    ``HALO_MAMBA2_FUSED_BACKWARD`` on (the default) and a layer :func:`supports_chunk_group` takes. That kernel
    computes C·Bᵀ itself."""
    return _FUSED_ENABLED and _takes(x, B, chunk)


def uses_fused_backward(x: torch.Tensor, B: torch.Tensor, chunk: int, dstates: torch.Tensor) -> bool:
    """:func:`fuses_backward` with the state gradients in hand: in x's dtype and contiguous, as the gradient walk
    stores them."""
    return fuses_backward(x, B, chunk) and dstates.dtype == x.dtype and dstates.is_contiguous()


@functools.cache
def _multiprocessors(device: int | None) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _tma_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor [batch, length, a, b]`` itself where TMA reads it as ``[batch, length, a * b]``; else a contiguous
    copy."""
    size = tensor.element_size()
    if (
        tensor.stride(3) == 1
        and tensor.stride(2) == tensor.shape[3]
        and tensor.data_ptr() % _TMA_ALIGN == 0
        and (tensor.stride(1) * size) % _TMA_ALIGN == 0
        and (tensor.shape[0] == 1 or (tensor.stride(0) * size) % _TMA_ALIGN == 0)
    ):
        return tensor
    return tensor.contiguous()


def _descriptor(tensor: torch.Tensor, rows: int) -> TensorDescriptor:
    """The ``[batch, length, heads * head_dim]`` descriptor with a ``[1, rows, head_dim]`` box: each batch row bounds
    its own reads and writes, so the rows past it arrive as zeros and are not written."""
    batch, length, heads, head_dim = tensor.shape
    batch_stride = tensor.stride(0) if batch > 1 else length * tensor.stride(1)
    block = (1, rows, head_dim)
    return TensorDescriptor(
        tensor, [batch, length, heads * head_dim], [batch_stride, tensor.stride(1), 1], list(block),
        _shared_layout(block, tensor.dtype),
    )  # fmt: skip


def persistent_chunk_out(
    x: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    states: torch.Tensor,
    dt: torch.Tensor,
    cumsum: torch.Tensor,
    into: torch.Tensor,
    out_of: torch.Tensor,
    across: torch.Tensor,
    within: torch.Tensor,
    D: torch.Tensor | None,
) -> torch.Tensor:
    """The scan's output ``[batch, length, heads, head_dim]`` in x's dtype from the forward's entering states and the
    time-step kernel's steps and decay factors, from one persistent warp-specialized program per SM over (chunk, group)
    tiles, where :func:`uses_group_forward` holds."""
    x, B, C = _tma_rows(x), _tma_rows(B), _tma_rows(C)
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, _CHUNK)
    padded = chunks * _CHUNK
    y = torch.empty(batch, length, heads, head_dim, device=x.device, dtype=x.dtype)
    vec_layout = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)

    def rows_desc(table: torch.Tensor) -> TensorDescriptor:
        flat = table.view(batch * heads, padded)
        return TensorDescriptor(flat, list(flat.shape), [padded, 1], [1, _CHUNK], vec_layout)

    flat_within = within.view(-1, 8)
    within_desc = TensorDescriptor(flat_within, list(flat_within.shape), [8, 1], [_CHUNK, 8], vec_layout)
    blocks = _CHUNK // 8
    flat_across = across.view(-1, blocks)
    between_desc = TensorDescriptor(flat_across, list(flat_across.shape), [blocks, 1], [blocks, blocks], vec_layout)
    h_block = (head_dim, state)
    flat_states = states.view(-1, state)
    h_desc = TensorDescriptor(
        flat_states, list(flat_states.shape), [state, 1], list(h_block), _shared_layout(h_block, x.dtype)
    )
    tiles = batch * chunks * groups
    grid = min(tiles, _multiprocessors(x.device.index))
    _fused_out_kernel[(grid,)](
        _descriptor(C, _CHUNK), _descriptor(B, _CHUNK), _descriptor(x, _CHUNK), h_desc, _descriptor(y, _CHUNK),
        rows_desc(dt), rows_desc(cumsum), rows_desc(into), rows_desc(out_of), within_desc, between_desc, D, chunks,
        heads,
        groups, tiles, HAS_D=D is not None, HEADS_PER_GROUP=heads // groups, CHUNK=_CHUNK, HEAD_DIM=head_dim,
        STATE=state, QUARTER=_QUARTER, GROUP=8, W_LAYOUT=_shared_layout((_CHUNK, _QUARTER), x.dtype),
        EPILOGUE_REGS=_FUSED_EPILOGUE_REGS, WORKER_REGS=_FUSED_WORKER_REGS, num_warps=_WARPS,
    )  # fmt: skip
    return y


def group_dx_dcb(
    x: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dy: torch.Tensor,
    dstates: torch.Tensor,
    dt: torch.Tensor,
    to_end: torch.Tensor,
    into: torch.Tensor,
    out_of: torch.Tensor,
    across: torch.Tensor,
    within: torch.Tensor,
    D: torch.Tensor | None,
    dx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Writes ``dx`` and returns the time step's gradient through ``dt·x`` and through the chunk state ``[batch, heads,
    padded]``, the per-(chunk, head) ``dD`` partials, ``dCB [batch, chunks, groups, chunk, chunk]`` summed over each
    group's heads in x's dtype and the intra-chunk ``d(A·dt)`` sums per 32-row target block ``[4, batch, heads,
    padded]``, fp32, from one persistent program per SM over (chunk, group) tiles that computes C·Bᵀ itself, where
    :func:`uses_fused_backward` holds."""
    x, dy, B, C = _tma_rows(x), _tma_rows(dy), _tma_rows(B), _tma_rows(C)
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, _CHUNK)
    padded = chunks * _CHUNK
    fp32 = {"device": x.device, "dtype": torch.float32}
    ddt_x = torch.empty(batch, heads, padded, **fp32)
    dstate_cumsum = torch.empty_like(ddt_x)
    dd = torch.empty(batch, chunks, 1, heads, **fp32) if D is not None else None
    dcb = torch.empty(batch, chunks, groups, _CHUNK, _CHUNK, device=x.device, dtype=x.dtype)
    dintra = torch.empty(_CHUNK // 32, batch, heads, padded, **fp32)
    ds_block = (head_dim, state)
    flat_ds = dstates.view(-1, state)
    ds_desc = TensorDescriptor(
        flat_ds, list(flat_ds.shape), [state, 1], list(ds_block), _shared_layout(ds_block, x.dtype)
    )
    vec_layout = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)

    def rows_desc(table: torch.Tensor) -> TensorDescriptor:
        flat = table.view(batch * heads, padded)
        return TensorDescriptor(flat, list(flat.shape), [padded, 1], [1, _CHUNK], vec_layout)

    flat_within = within.view(-1, 8)
    within_desc = TensorDescriptor(flat_within, list(flat_within.shape), [8, 1], [_CHUNK, 8], vec_layout)
    tiles = batch * chunks * groups
    grid = min(tiles, _multiprocessors(x.device.index))
    _fused_dx_dcb_kernel[(grid,)](
        _descriptor(C, _CHUNK), _descriptor(B, _CHUNK), _descriptor(x, _CHUNK), _descriptor(dy, _CHUNK), ds_desc,
        rows_desc(dt), rows_desc(to_end), rows_desc(into), rows_desc(out_of), within_desc, across, D, dx, ddt_x, dstate_cumsum, dd, dcb, dintra, length, dx.stride(1),
        chunks, heads, groups, batch, tiles, HAS_D=D is not None, HEADS_PER_GROUP=heads // groups, CHUNK=_CHUNK, HEAD_DIM=head_dim,
        STATE=state, QUARTER=_QUARTER, GROUP=8, W_LAYOUT=_shared_layout((_CHUNK, _CHUNK), x.dtype),
        EPILOGUE_REGS=_FUSED_EPILOGUE_REGS, WORKER_REGS=_FUSED_WORKER_REGS, num_warps=_WARPS,
    )  # fmt: skip
    return ddt_x, dstate_cumsum, dd, dcb, dintra


def group_dc_db(
    x: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dy: torch.Tensor,
    dcb: torch.Tensor,
    states: torch.Tensor,
    dstates: torch.Tensor,
    cumsum: torch.Tensor,
    state_scale: torch.Tensor,
    dB: torch.Tensor,
    dC: torch.Tensor,
    dlast: torch.Tensor | None = None,
) -> torch.Tensor:
    """Writes ``dB`` and ``dC`` (views laid out as B and C) and returns the gradient of each step's ``cs`` through
    the entering state's output ``[batch, heads, padded]``, fp32, from the forward's entering states, the state
    gradients and dCB, where :func:`uses_group_backward` holds. A given contiguous fp32 ``dlast`` of ``batch * heads *
    chunks`` values takes each chunk's ``cs_last`` gradient through the state passing."""
    x, B, C, dy = _tma_rows(x), _tma_rows(B), _tma_rows(C), _tma_rows(dy)
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, _CHUNK)
    padded = chunks * _CHUNK
    # The Triton kernels leave dCB and the state gradients in fp32; the MMAs read them in x's dtype either way.
    dcb, dstates = dcb.to(x.dtype), dstates.to(x.dtype)
    dout_cumsum = torch.empty(batch, heads, padded, device=x.device, dtype=torch.float32)
    square = (_CHUNK, _CHUNK)
    dcb_desc = TensorDescriptor(
        dcb, [dcb.numel() // _CHUNK, _CHUNK], [_CHUNK, 1], list(square), _shared_layout(square, dcb.dtype)
    )
    ds_block = (head_dim, state)
    ds_desc = TensorDescriptor(
        dstates, [dstates.numel() // state, state], [state, 1], list(ds_block), _shared_layout(ds_block, dstates.dtype)
    )
    vec_layout = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)

    def rows_desc(table: torch.Tensor) -> TensorDescriptor:
        flat = table.view(batch * heads, padded)
        return TensorDescriptor(flat, list(flat.shape), [padded, 1], [1, _CHUNK], vec_layout)

    flat_states = states.view(-1, state)
    h_desc = TensorDescriptor(
        flat_states, list(flat_states.shape), [state, 1], list(ds_block), _shared_layout(ds_block, x.dtype)
    )
    tiles = batch * chunks * groups
    _persistent_dc_db_kernel[(min(tiles, _multiprocessors(x.device.index)),)](
        _descriptor(C, _CHUNK), _descriptor(B, _CHUNK), dcb_desc, _descriptor(dy, _CHUNK), _descriptor(x, _CHUNK),
        ds_desc, h_desc, rows_desc(cumsum), rows_desc(state_scale), dC, dB, dout_cumsum, dlast, length,
        chunks, heads, groups, tiles, dC.stride(1), dB.stride(1), HEADS_PER_GROUP=heads // groups, CHUNK=_CHUNK,
        HEAD_DIM=head_dim, STATE=state, H_LAYOUT=_shared_layout(ds_block, x.dtype), CHUNK_DECAY=dlast is not None,
        OUTPUT_WARPS=_DC_DB_WARPS, OUTPUT_REGS=_DC_DB_OUTPUT_REGS, WORKER_REGS=_DC_DB_WORKER_REGS,
        num_warps=_WARPS,
    )  # fmt: skip
    return dout_cumsum
