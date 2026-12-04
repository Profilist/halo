"""Mamba-2's scan on Blackwell in Gluon, one program per chunk and B/C group. Forward: each of the group's heads'
output from one C·Bᵀ, the decay mask from the time-step kernel's direct-sum factors. Backward: ``dCB`` summed over the
group's heads with each head's intra-chunk ``d(A·dt)`` rectangle sums, one target row per thread; then dC and dB, the
heads summed in tensor memory, with each head's gradient of ``cs`` through the entering state's output. dx stays on
the scan's Triton kernel."""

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

_cta_barrier = getattr(gl, "thread_barrier", None) or gl.barrier

_FORWARD_ENABLED = env_flag("HALO_MAMBA2_GROUP_FORWARD", True)
_BACKWARD_ENABLED = env_flag("HALO_MAMBA2_GROUP_BACKWARD", True)
# One target row per thread over four warps: the 128-step chunk, whose 32-row blocks are the dCB kernel's row tiles.
_CHUNK = 128
_WARPS = 4
# The dC/dB kernel stores two [chunk, state] fp32 accumulators at the end: eight warps hold them in registers.
_DC_DB_WARPS = 8
_QUARTER = 32
_HEAD_DIMS = (32, 64)
_BUFFERS = 2
_TMA_ALIGN = 16


@gluon.jit
def _exclusive_sum(before_left, last_left, before_right, last_right):
    """Scan step over runs held as (sum of all but the last value, last value)."""
    return before_left + last_left + before_right, last_right


@gluon.jit
def _issue_step_loads(
    step, dy_desc, x_desc, cb_desc, dy_bufs, x_bufs, cb_bufs, ready, row, chunk_start, group_column, cb_row,
    QUARTERS: gl.constexpr, QUARTER: gl.constexpr, HEAD_DIM: gl.constexpr, BUFFERS: gl.constexpr,
):  # fmt: skip
    """Into ring slot ``step % BUFFERS``: dy of step's head, x of its quarter and that quarter's C·Bᵀ columns; the
    group's heads outer, quarters inner."""
    slot = step % BUFFERS
    column = group_column + (step // QUARTERS) * HEAD_DIM
    quarter = (step % QUARTERS) * QUARTER
    nbytes: gl.constexpr = dy_desc.block_type.nbytes + x_desc.block_type.nbytes + cb_desc.block_type.nbytes
    mbarrier.expect(ready.index(slot), nbytes)
    tma.async_copy_global_to_shared(dy_desc, [row, chunk_start, column], ready.index(slot), dy_bufs.index(slot))
    tma.async_copy_global_to_shared(
        x_desc, [row, chunk_start + quarter, column], ready.index(slot), x_bufs.index(slot)
    )
    tma.async_copy_global_to_shared(cb_desc, [cb_row, quarter], ready.index(slot), cb_bufs.index(slot))


@gluon.jit
def _issue_step_mma(step, dy_bufs, x_bufs, ready, g_bars, g_tmem, BUFFERS: gl.constexpr):
    """dy·xᵀ of step's head and quarter into ``g_tmem[step % 2]``, asynchronously."""
    slot = step % BUFFERS
    mbarrier.wait(ready.index(slot), (step // BUFFERS) & 1)
    dy = dy_bufs.index(slot)
    x = x_bufs.index(slot)
    tcgen05_mma(
        dy.reshape([dy.shape[1], dy.shape[2]]), x.reshape([x.shape[1], x.shape[2]]).permute((1, 0)),
        g_tmem.index(step % 2), use_acc=False,
    )  # fmt: skip
    tcgen05_commit(g_bars.index(step % 2))


@gluon.jit
def _step_factors(
    step, dt_ptr, into_ptr, out_of_ptr, between_ptr, within_ptr, batch, chunk, chunks, heads, group, padded,
    targets, columns, factor_rows, factor_blocks, member_rows, factor_members,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, QUARTER: gl.constexpr, GROUP: gl.constexpr,
):  # fmt: skip
    """Step's decay factors, loaded a step ahead of their use: into each target from its block's start, out of each
    source to its block's end, the time steps, across whole blocks per (target, source block) and within each target's
    block, the last two narrow and widened where they are used."""
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    BLOCKS: gl.constexpr = QUARTER // GROUP
    GROUPS: gl.constexpr = CHUNK // GROUP
    quarter = step % QUARTERS
    head = group * HEADS_PER_GROUP + step // QUARTERS
    sequence = (batch * heads + head) * padded + chunk * CHUNK
    table = ((batch * heads + head) * chunks + chunk) * GROUPS * GROUPS
    source = quarter * QUARTER + columns
    into = gl.load(into_ptr + sequence + targets)
    out_of = gl.load(out_of_ptr + sequence + source)
    dt = gl.load(dt_ptr + sequence + source)
    # Block g's factor across blocks v + 1 to g - 1 sits at (g, v + 1); zero where v >= g.
    row_block = factor_rows // GROUP
    source_block = quarter * BLOCKS + factor_blocks
    between = gl.load(
        between_ptr + table + row_block[:, None] * GROUPS + source_block[None, :] + 1,
        mask=source_block[None, :] < row_block[:, None], other=0.0,
    )  # fmt: skip
    in_quarter = (member_rows // GROUP) // BLOCKS == quarter
    within = gl.load(
        within_ptr + sequence * GROUP + member_rows[:, None] * GROUP + factor_members[None, :],
        mask=in_quarter[:, None], other=0.0,
    )  # fmt: skip
    return into, out_of, dt, between, within


@gluon.jit(do_not_specialize=["length", "chunks"])
def _dcb_kernel(
    dy_desc,
    x_desc,
    cb_desc,
    dt_ptr,
    into_ptr,
    out_of_ptr,
    between_ptr,
    within_ptr,
    dcb_ptr,
    dintra_ptr,
    length,
    chunks,
    heads,
    groups,
    HEADS_PER_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    QUARTER: gl.constexpr,
    GROUP: gl.constexpr,
    BUFFERS: gl.constexpr,
    num_warps: gl.constexpr,
):
    group = gl.program_id(0)
    chunk = gl.program_id(1)
    row = gl.program_id(2)
    batch = row.to(gl.int64)
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    STEPS: gl.constexpr = QUARTERS * HEADS_PER_GROUP
    BLOCKS: gl.constexpr = QUARTER // GROUP
    gl.static_assert(STEPS >= BUFFERS, "the ring fills in the prologue")
    chunk_start = chunk * CHUNK
    group_column = group * HEADS_PER_GROUP * HEAD_DIM
    cb_row = ((row * chunks + chunk) * groups + group) * CHUNK

    dy_bufs = gl.allocate_shared_memory(dy_desc.dtype, [BUFFERS, 1, CHUNK, HEAD_DIM], dy_desc.layout)
    x_bufs = gl.allocate_shared_memory(x_desc.dtype, [BUFFERS, 1, QUARTER, HEAD_DIM], x_desc.layout)
    cb_bufs = gl.allocate_shared_memory(cb_desc.dtype, [BUFFERS, CHUNK, QUARTER], cb_desc.layout)
    ready = gl.allocate_shared_memory(gl.int64, [BUFFERS, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(BUFFERS):
        mbarrier.init(ready.index(i), count=1)
    g_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(g_bars.index(i), count=1)
    quarter_tl: gl.constexpr = TensorMemoryLayout([CHUNK, QUARTER], col_stride=1)
    g_tmem = allocate_tensor_memory(gl.float32, [2, CHUNK, QUARTER], quarter_tl)
    dcb_tmem = allocate_tensor_memory(gl.float32, [QUARTERS, CHUNK, QUARTER], quarter_tl)
    tmem_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, QUARTER), quarter_tl, num_warps)
    # The same one-row-per-thread placement as a blocked layout, which the scan along the row takes.
    layout: gl.constexpr = gl.BlockedLayout([1, QUARTER], [32, 1], [num_warps, 1], [1, 0])
    factor_layout: gl.constexpr = gl.BlockedLayout([1, BLOCKS, GROUP], [32, 1, 1], [num_warps, 1, 1], [2, 1, 0])
    # The masked prefix sums go through shared memory to come back one column per lane, a warp's 32 rows in each
    # thread, so its column sums take no shuffle; the swizzle keeps both the row stores and the column loads free of
    # bank conflicts.
    gl.static_assert(QUARTER == 32, "one column per lane")
    transposed = gl.allocate_shared_memory(gl.float32, [CHUNK, QUARTER], gl.SwizzledSharedLayout(1, 1, 32, [1, 0]))
    column_layout: gl.constexpr = gl.BlockedLayout([CHUNK // num_warps, 1], [1, 32], [num_warps, 1], [0, 1])

    for i in gl.static_range(BUFFERS):
        _issue_step_loads(
            i, dy_desc, x_desc, cb_desc, dy_bufs, x_bufs, cb_bufs, ready, row, chunk_start, group_column, cb_row,
            QUARTERS, QUARTER, HEAD_DIM, BUFFERS,
        )  # fmt: skip
    _issue_step_mma(0, dy_bufs, x_bufs, ready, g_bars, g_tmem, BUFFERS)

    targets = gl.arange(0, CHUNK, gl.SliceLayout(1, layout))
    columns = gl.arange(0, QUARTER, gl.SliceLayout(0, layout))
    target_group = targets // GROUP
    factor_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, gl.SliceLayout(2, factor_layout)))
    factor_blocks = gl.arange(0, BLOCKS, gl.SliceLayout(0, gl.SliceLayout(2, factor_layout)))
    member_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, gl.SliceLayout(1, factor_layout)))
    factor_members = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(1, factor_layout)))
    widths = gl.zeros([CHUNK, BLOCKS, GROUP], gl.float32, factor_layout)
    padded = chunks * CHUNK
    plane = gl.num_programs(2).to(gl.int64) * heads * padded
    cb_offset = ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK
    factors = _step_factors(
        0, dt_ptr, into_ptr, out_of_ptr, between_ptr, within_ptr, batch, chunk, chunks, heads, group, padded, targets,
        columns, factor_rows, factor_blocks, member_rows, factor_members, HEADS_PER_GROUP, CHUNK, QUARTER, GROUP,
    )  # fmt: skip
    carry = gl.zeros([CHUNK], gl.float32, gl.SliceLayout(1, layout))
    for step in range(STEPS):
        member = step // QUARTERS
        quarter = step % QUARTERS
        sequence = (batch * heads + group * HEADS_PER_GROUP + member) * padded + chunk_start
        source = quarter * QUARTER + columns
        into, out_of, dt, between, within = factors
        factors = _step_factors(
            gl.minimum(step + 1, STEPS - 1), dt_ptr, into_ptr, out_of_ptr, between_ptr, within_ptr, batch, chunk,
            chunks, heads, group, padded, targets, columns, factor_rows, factor_blocks, member_rows, factor_members,
            HEADS_PER_GROUP, CHUNK, QUARTER, GROUP,
        )  # fmt: skip
        if step + 1 < STEPS:
            _issue_step_mma(step + 1, dy_bufs, x_bufs, ready, g_bars, g_tmem, BUFFERS)
        mbarrier.wait(g_bars.index(step % 2), (step // 2) & 1)
        product_dy_x = gl.convert_layout(g_tmem.index(step % 2).load(tmem_layout), layout)
        cb = cb_bufs.index(step % BUFFERS).load(layout)
        # The MMA and the C·Bᵀ load are done with this step's buffers: they take step + BUFFERS.
        _cta_barrier()
        if step + BUFFERS < STEPS:
            _issue_step_loads(
                step + BUFFERS, dy_desc, x_desc, cb_desc, dy_bufs, x_bufs, cb_bufs, ready, row, chunk_start,
                group_column, cb_row, QUARTERS, QUARTER, HEAD_DIM, BUFFERS,
            )  # fmt: skip
        between = gl.convert_layout(gl.reshape(gl.broadcast(between[:, :, None], widths)[0], [CHUNK, QUARTER]), layout)
        within = gl.convert_layout(gl.reshape(gl.broadcast(within[:, None, :], widths)[0], [CHUNK, QUARTER]), layout)
        diagonal = (source // GROUP)[None, :] == target_group[:, None]
        decay = into[:, None] * between * out_of[None, :] + gl.where(diagonal, within, 0.0)
        dweights = product_dy_x * decay * dt[None, :]
        dcb = dcb_tmem.index(quarter)
        if member == 0:
            dcb.store(gl.convert_layout(dweights, tmem_layout))
        else:
            dcb.store(dcb.load(tmem_layout) + gl.convert_layout(dweights, tmem_layout))
        # Each source's intra-chunk d(A·dt): the products before it in each later target row, summed directly.
        if quarter == 0:
            carry = gl.zeros_like(carry)
        product = dweights * cb
        preceding, _ = gl.associative_scan((gl.zeros_like(product), product), 1, _exclusive_sum)
        preceding = carry[:, None] + preceding
        carry = carry + gl.sum(product, 1)
        transposed.store(gl.where(targets[:, None] >= source[None, :], preceding, 0.0))
        _cta_barrier()
        # Each warp's 32-row block is one plane.
        by_column = transposed.load(column_layout)
        per_block = gl.sum(gl.reshape(by_column, [num_warps, CHUNK // num_warps, QUARTER]), 1)
        block_layout: gl.constexpr = per_block.type.layout
        block = gl.arange(0, num_warps, gl.SliceLayout(1, block_layout))
        block_column = gl.arange(0, QUARTER, gl.SliceLayout(0, block_layout))
        gl.store(dintra_ptr + block[:, None] * plane + sequence + quarter * QUARTER + block_column[None, :], per_block)
    for quarter in gl.static_range(QUARTERS):
        source = quarter * QUARTER + columns
        dcb = gl.convert_layout(dcb_tmem.index(quarter).load(tmem_layout), layout)
        gl.store(dcb_ptr + cb_offset + targets[:, None] * CHUNK + source[None, :], dcb.to(dcb_ptr.dtype.element_ty))
    _cta_barrier()
    for i in gl.static_range(BUFFERS):
        mbarrier.invalidate(ready.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(g_bars.index(i))


@gluon.jit
def _issue_head_tiles(
    member,
    dy_desc,
    x_desc,
    ds_desc,
    dy_bufs,
    x_bufs,
    ds_bufs,
    ready,
    row,
    chunk_start,
    group_column,
    ds_row,
    HEAD_DIM: gl.constexpr,
):
    """dy, x and the state gradient of the group's head ``member`` into ring slot ``member % 2``."""
    slot = member % 2
    column = group_column + member * HEAD_DIM
    nbytes: gl.constexpr = dy_desc.block_type.nbytes + x_desc.block_type.nbytes + ds_desc.block_type.nbytes
    mbarrier.expect(ready.index(slot), nbytes)
    tma.async_copy_global_to_shared(dy_desc, [row, chunk_start, column], ready.index(slot), dy_bufs.index(slot))
    tma.async_copy_global_to_shared(x_desc, [row, chunk_start, column], ready.index(slot), x_bufs.index(slot))
    tma.async_copy_global_to_shared(ds_desc, [ds_row + member * HEAD_DIM, 0], ready.index(slot), ds_bufs.index(slot))


@gluon.jit
def _issue_head_products(
    member,
    entering,
    decay_in,
    scale,
    dy_bufs,
    x_bufs,
    ds_bufs,
    h_bufs,
    c_tile,
    ready,
    mma_bars,
    dc_tmem,
    db_tmem,
    q_tmem,
    row_layout: gl.constexpr,
    CHUNK: gl.constexpr,
    HEAD_DIM: gl.constexpr,
):
    """Head ``member``'s rows scaled in place (dy by exp(cs), x by the state scale) so the heads' sums accumulate in
    tensor memory, its entering state as an MMA operand, then dC += (exp(cs)∘dy)·H, dB += (scale∘x)·dS and C·Hᵀ into
    ``q_tmem[member % 2]``; ``mma_bars[member % 2]`` signals them."""
    slot = member % 2
    mbarrier.wait(ready.index(slot), (member // 2) & 1)
    dy_tile = dy_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
    x_tile = x_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
    dy_tile.store((dy_tile.load(row_layout).to(gl.float32) * decay_in[:, None]).to(dy_tile.dtype))
    x_tile.store((x_tile.load(row_layout).to(gl.float32) * scale[:, None]).to(x_tile.dtype))
    h = h_bufs.index(slot)
    h.store(entering.to(h.dtype))
    fence_async_shared()
    _cta_barrier()
    tcgen05_mma(dy_tile, h, dc_tmem, use_acc=True)
    tcgen05_mma(x_tile, ds_bufs.index(slot), db_tmem, use_acc=True)
    tcgen05_mma(c_tile, h.permute((1, 0)), q_tmem.index(slot), use_acc=False)
    tcgen05_commit(mma_bars.index(slot))


@gluon.jit(do_not_specialize=["length", "chunks"])
def _dc_db_kernel(
    c_desc,
    b_desc,
    dcb_desc,
    dy_desc,
    x_desc,
    ds_desc,
    states_ptr,
    cumsum_ptr,
    state_scale_ptr,
    dc_ptr,
    db_ptr,
    dout_cumsum_ptr,
    length,
    chunks,
    heads,
    stride_dc_row,
    stride_db_row,
    HEADS_PER_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    STATE: gl.constexpr,
    H_LAYOUT: gl.constexpr,
    num_warps: gl.constexpr,
):
    """``dC = dCB·B + Σ_h (exp(cs)∘dy_h)·H_h`` and ``dB = dCBᵀ·C + Σ_h (state_scale∘x_h)·dS_h`` for a chunk and group,
    the head sums accumulating in tensor memory, and per head the gradient of ``cs_t`` through the entering state's
    output, ``Σ_p (exp(cs)∘dy_h)·(C·H_hᵀ)``; head h + 1's MMAs run while head h's output term is summed."""
    group = gl.program_id(0)
    chunk = gl.program_id(1)
    row = gl.program_id(2)
    batch = row.to(gl.int64)
    chunk_start = chunk * CHUNK
    group_column = group * HEADS_PER_GROUP * HEAD_DIM
    ds_row = ((row * chunks + chunk) * heads + group * HEADS_PER_GROUP) * HEAD_DIM
    dcb_row = ((row * chunks + chunk) * (heads // HEADS_PER_GROUP) + group) * CHUNK
    padded = chunks * CHUNK

    c_smem = gl.allocate_shared_memory(c_desc.dtype, [1, CHUNK, STATE], c_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, [1, CHUNK, STATE], b_desc.layout)
    dcb_smem = gl.allocate_shared_memory(dcb_desc.dtype, [CHUNK, CHUNK], dcb_desc.layout)
    dy_bufs = gl.allocate_shared_memory(dy_desc.dtype, [2, 1, CHUNK, HEAD_DIM], dy_desc.layout)
    x_bufs = gl.allocate_shared_memory(x_desc.dtype, [2, 1, CHUNK, HEAD_DIM], x_desc.layout)
    ds_bufs = gl.allocate_shared_memory(ds_desc.dtype, [2, HEAD_DIM, STATE], ds_desc.layout)
    shared_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(shared_bar, count=1)
    ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mma_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(mma_bars.index(i), count=1)
    acc_tl: gl.constexpr = TensorMemoryLayout([CHUNK, STATE], col_stride=1)
    dc_tmem = allocate_tensor_memory(gl.float32, [CHUNK, STATE], acc_tl)
    db_tmem = allocate_tensor_memory(gl.float32, [CHUNK, STATE], acc_tl)
    head_tl: gl.constexpr = TensorMemoryLayout([CHUNK, HEAD_DIM], col_stride=1)
    q_tmem = allocate_tensor_memory(gl.float32, [2, CHUNK, HEAD_DIM], head_tl)
    row_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, HEAD_DIM), head_tl, num_warps)
    acc_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, STATE), acc_tl, num_warps)
    state_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [num_warps, 1], [1, 0])

    nbytes: gl.constexpr = c_desc.block_type.nbytes + b_desc.block_type.nbytes + dcb_desc.block_type.nbytes
    mbarrier.expect(shared_bar, nbytes)
    tma.async_copy_global_to_shared(c_desc, [row, chunk_start, group * STATE], shared_bar, c_smem)
    tma.async_copy_global_to_shared(b_desc, [row, chunk_start, group * STATE], shared_bar, b_smem)
    tma.async_copy_global_to_shared(dcb_desc, [dcb_row, 0], shared_bar, dcb_smem)
    for i in gl.static_range(2):
        _issue_head_tiles(
            i, dy_desc, x_desc, ds_desc, dy_bufs, x_bufs, ds_bufs, ready, row, chunk_start, group_column, ds_row,
            HEAD_DIM,
        )  # fmt: skip
    rows = gl.arange(0, CHUNK, gl.SliceLayout(1, row_layout))
    state_rows = gl.arange(0, HEAD_DIM, gl.SliceLayout(1, state_layout))
    state_columns = gl.arange(0, STATE, gl.SliceLayout(0, state_layout))
    state_offsets = state_rows[:, None] * STATE + state_columns[None, :]
    states_base = states_ptr + ((batch * chunks + chunk) * heads + group * HEADS_PER_GROUP) * HEAD_DIM * STATE
    vectors = (batch * heads + group * HEADS_PER_GROUP) * padded + chunk_start + rows
    entering = gl.load(states_base + state_offsets)
    decay_in = gl.exp(gl.load(cumsum_ptr + vectors))
    scale = gl.load(state_scale_ptr + vectors)
    mbarrier.wait(shared_bar, 0)
    c_tile = c_smem.reshape([CHUNK, STATE])
    b_tile = b_smem.reshape([CHUNK, STATE])
    tcgen05_mma(dcb_smem, b_tile, dc_tmem, use_acc=False)
    tcgen05_mma(dcb_smem.permute((1, 0)), c_tile, db_tmem, use_acc=False)
    tcgen05_commit(shared_bar)
    # Once dCB's MMAs are done its buffer holds two heads' entering states.
    mbarrier.wait(shared_bar, 1)
    h_bufs = dcb_smem._reinterpret(ds_desc.dtype, [2, HEAD_DIM, STATE], H_LAYOUT)
    _issue_head_products(
        0, entering, decay_in, scale, dy_bufs, x_bufs, ds_bufs, h_bufs, c_tile, ready, mma_bars, dc_tmem, db_tmem,
        q_tmem, row_layout, CHUNK, HEAD_DIM,
    )  # fmt: skip
    for member in range(HEADS_PER_GROUP):
        slot = member % 2
        # Head member + 1's products run while head member's output term is summed.
        if member + 1 < HEADS_PER_GROUP:
            ahead = member + 1
            entering = gl.load(states_base + ahead * HEAD_DIM * STATE + state_offsets)
            decay_in = gl.exp(gl.load(cumsum_ptr + vectors + ahead * padded))
            scale = gl.load(state_scale_ptr + vectors + ahead * padded)
            # Head member - 1's MMAs have finished with the buffers head member + 1 takes.
            if member > 0:
                mbarrier.wait(mma_bars.index(1 - slot), ((member - 1) // 2) & 1)
            _issue_head_products(
                ahead, entering, decay_in, scale, dy_bufs, x_bufs, ds_bufs, h_bufs, c_tile, ready, mma_bars, dc_tmem,
                db_tmem, q_tmem, row_layout, CHUNK, HEAD_DIM,
            )  # fmt: skip
        mbarrier.wait(mma_bars.index(slot), (member // 2) & 1)
        dys = dy_bufs.index(slot).reshape([CHUNK, HEAD_DIM]).load(row_layout).to(gl.float32)
        dout = gl.sum(dys * q_tmem.index(slot).load(row_layout), 1)
        gl.store(dout_cumsum_ptr + vectors + member * padded, dout)
        # Head member's tiles are free: they take head member + 2.
        _cta_barrier()
        if member + 2 < HEADS_PER_GROUP:
            _issue_head_tiles(
                member + 2, dy_desc, x_desc, ds_desc, dy_bufs, x_bufs, ds_bufs, ready, row, chunk_start, group_column,
                ds_row, HEAD_DIM,
            )  # fmt: skip
    # The last head's commit covers every MMA into dC and dB.
    last = HEADS_PER_GROUP - 1
    mbarrier.wait(mma_bars.index(last % 2), (last // 2) & 1)
    acc_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, acc_layout))
    acc_columns = gl.arange(0, STATE, gl.SliceLayout(0, acc_layout))
    steps = chunk_start + acc_rows
    in_sequence = (steps < length)[:, None]
    token = (batch * length + steps)[:, None]
    gl.store(
        dc_ptr + token * stride_dc_row + group * STATE + acc_columns[None, :],
        dc_tmem.load(acc_layout).to(dc_ptr.dtype.element_ty), mask=in_sequence,
    )  # fmt: skip
    gl.store(
        db_ptr + token * stride_db_row + group * STATE + acc_columns[None, :],
        db_tmem.load(acc_layout).to(db_ptr.dtype.element_ty), mask=in_sequence,
    )  # fmt: skip
    _cta_barrier()
    mbarrier.invalidate(shared_bar)
    for i in gl.static_range(2):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(mma_bars.index(i))


@gluon.jit(do_not_specialize=["chunks"])
def _chunk_out_kernel(
    c_desc,
    b_desc,
    x_desc,
    y_desc,
    states_ptr,
    dt_ptr,
    cumsum_ptr,
    into_ptr,
    out_of_ptr,
    between_ptr,
    within_ptr,
    d_ptr,
    chunks,
    heads,
    HAS_D: gl.constexpr,
    HEADS_PER_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    STATE: gl.constexpr,
    QUARTER: gl.constexpr,
    GROUP: gl.constexpr,
    H_LAYOUT: gl.constexpr,
    num_warps: gl.constexpr,
):
    """``y_t = exp(cs_t)·C_t·H_c + Σ_{s≤t} C_t·B_s·exp(Σ_{s<k≤t} A·dt_k)·dt_s·x_s + D·x_t`` for each head of a chunk and
    group: C·Bᵀ once into tensor memory, then per head and 32-source quarter the masked weights into shared memory and
    their MMA with x, then C·Hᵀ and the epilogue, whose output leaves through the weights' buffers by TMA."""
    group = gl.program_id(0)
    chunk = gl.program_id(1)
    row = gl.program_id(2)
    batch = row.to(gl.int64)
    QUARTERS: gl.constexpr = CHUNK // QUARTER
    STEPS: gl.constexpr = QUARTERS * HEADS_PER_GROUP
    BLOCKS: gl.constexpr = QUARTER // GROUP
    PARTS: gl.constexpr = HEAD_DIM // QUARTER
    SLICE: gl.constexpr = HEAD_DIM // QUARTERS
    chunk_start = chunk * CHUNK
    group_column = group * HEADS_PER_GROUP * HEAD_DIM
    padded = chunks * CHUNK

    c_smem = gl.allocate_shared_memory(c_desc.dtype, [1, CHUNK, STATE], c_desc.layout)
    b_smem = gl.allocate_shared_memory(b_desc.dtype, [1, CHUNK, STATE], b_desc.layout)
    x_bufs = gl.allocate_shared_memory(x_desc.dtype, [2, 1, CHUNK, HEAD_DIM], x_desc.layout)
    w_bufs = gl.allocate_shared_memory(y_desc.dtype, [2, 1, CHUNK, QUARTER], y_desc.layout)
    shared_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    head_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(shared_bar, count=1)
    mbarrier.init(head_bar, count=1)
    ready = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    w_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(w_bars.index(i), count=1)
    quarter_tl: gl.constexpr = TensorMemoryLayout([CHUNK, QUARTER], col_stride=1)
    cb_tmem = allocate_tensor_memory(gl.float32, [QUARTERS, CHUNK, QUARTER], quarter_tl)
    head_tl: gl.constexpr = TensorMemoryLayout([CHUNK, HEAD_DIM], col_stride=1)
    intra_tmem = allocate_tensor_memory(gl.float32, [CHUNK, HEAD_DIM], head_tl)
    q_tmem = allocate_tensor_memory(gl.float32, [CHUNK, HEAD_DIM], head_tl)
    tmem_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (CHUNK, QUARTER), quarter_tl, num_warps)
    # One target row per thread, as the 32x32b tensor-memory layout places it.
    layout: gl.constexpr = gl.BlockedLayout([1, QUARTER], [32, 1], [num_warps, 1], [1, 0])
    factor_layout: gl.constexpr = gl.BlockedLayout([1, BLOCKS, GROUP], [32, 1, 1], [num_warps, 1, 1], [2, 1, 0])
    state_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [num_warps, 1], [1, 0])

    mbarrier.expect(shared_bar, c_desc.block_type.nbytes + b_desc.block_type.nbytes)
    tma.async_copy_global_to_shared(c_desc, [row, chunk_start, group * STATE], shared_bar, c_smem)
    tma.async_copy_global_to_shared(b_desc, [row, chunk_start, group * STATE], shared_bar, b_smem)
    for i in gl.static_range(2):
        mbarrier.expect(ready.index(i), x_desc.block_type.nbytes)
        tma.async_copy_global_to_shared(
            x_desc, [row, chunk_start, group_column + i * HEAD_DIM], ready.index(i), x_bufs.index(i)
        )
    targets = gl.arange(0, CHUNK, gl.SliceLayout(1, layout))
    columns = gl.arange(0, QUARTER, gl.SliceLayout(0, layout))
    target_group = targets // GROUP
    factor_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, gl.SliceLayout(2, factor_layout)))
    factor_blocks = gl.arange(0, BLOCKS, gl.SliceLayout(0, gl.SliceLayout(2, factor_layout)))
    member_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, gl.SliceLayout(1, factor_layout)))
    factor_members = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(1, factor_layout)))
    widths = gl.zeros([CHUNK, BLOCKS, GROUP], gl.float32, factor_layout)
    out_rows = gl.arange(0, CHUNK, gl.SliceLayout(1, tmem_layout))
    state_rows = gl.arange(0, SLICE, gl.SliceLayout(1, state_layout))
    state_columns = gl.arange(0, STATE, gl.SliceLayout(0, state_layout))
    state_offsets = state_rows[:, None] * STATE + state_columns[None, :]
    states_base = states_ptr + ((batch * chunks + chunk) * heads + group * HEADS_PER_GROUP) * HEAD_DIM * STATE
    factors = _step_factors(
        0, dt_ptr, into_ptr, out_of_ptr, between_ptr, within_ptr, batch, chunk, chunks, heads, group, padded, targets,
        columns, factor_rows, factor_blocks, member_rows, factor_members, HEADS_PER_GROUP, CHUNK, QUARTER, GROUP,
    )  # fmt: skip
    mbarrier.wait(shared_bar, 0)
    c_tile = c_smem.reshape([CHUNK, STATE])
    b_tile = b_smem.reshape([CHUNK, STATE])
    for quarter in gl.static_range(QUARTERS):
        tcgen05_mma(
            c_tile,
            b_tile.slice(quarter * QUARTER, QUARTER, dim=0).permute((1, 0)),
            cb_tmem.index(quarter),
            use_acc=False,
        )
    tcgen05_commit(shared_bar)
    # Once C·Bᵀ is done, B's buffer holds the entering state of the head in flight, a quarter of its rows a step.
    mbarrier.wait(shared_bar, 1)
    h_smem = b_smem._reinterpret(x_desc.dtype, [HEAD_DIM, STATE], H_LAYOUT)
    piece = gl.load(states_base + state_offsets)
    for member in range(HEADS_PER_GROUP):
        slot = member % 2
        for quarter in gl.static_range(QUARTERS):
            step = member * QUARTERS + quarter
            source = quarter * QUARTER + columns
            into, out_of, dt, between, within = factors
            factors = _step_factors(
                gl.minimum(step + 1, STEPS - 1), dt_ptr, into_ptr, out_of_ptr, between_ptr, within_ptr, batch, chunk,
                chunks, heads, group, padded, targets, columns, factor_rows, factor_blocks, member_rows,
                factor_members, HEADS_PER_GROUP, CHUNK, QUARTER, GROUP,
            )  # fmt: skip
            between = gl.convert_layout(
                gl.reshape(gl.broadcast(between[:, :, None], widths)[0], [CHUNK, QUARTER]), layout
            )
            within = gl.convert_layout(
                gl.reshape(gl.broadcast(within[:, None, :], widths)[0], [CHUNK, QUARTER]), layout
            )
            diagonal = (source // GROUP)[None, :] == target_group[:, None]
            decay = into[:, None] * between * out_of[None, :] + gl.where(diagonal, within, 0.0)
            cb = gl.convert_layout(cb_tmem.index(quarter).load(tmem_layout), layout)
            weights = (cb * decay * dt[None, :]).to(w_bufs.dtype)
            # The MMA two steps back has finished with this W buffer, and the last head's output has left both.
            if step >= 2:
                mbarrier.wait(w_bars.index(quarter % 2), ((step - 2) // 2) & 1)
            if quarter == 0 and member > 0:
                tma.store_wait(0)
                _cta_barrier()
            w_bufs.index(quarter % 2).reshape([CHUNK, QUARTER]).store(weights)
            h_smem.slice(quarter * SLICE, SLICE, dim=0).store(piece.to(h_smem.dtype))
            if quarter == QUARTERS - 1:
                piece_offset = gl.minimum(member + 1, HEADS_PER_GROUP - 1) * HEAD_DIM * STATE
            else:
                piece_offset = member * HEAD_DIM * STATE + (quarter + 1) * SLICE * STATE
            piece = gl.load(states_base + piece_offset + state_offsets)
            fence_async_shared()
            _cta_barrier()
            if quarter == 0:
                mbarrier.wait(ready.index(slot), (member // 2) & 1)
            x_tile = x_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
            tcgen05_mma(
                w_bufs.index(quarter % 2).reshape([CHUNK, QUARTER]), x_tile.slice(quarter * QUARTER, QUARTER, dim=0),
                intra_tmem,
                use_acc=quarter > 0, mbarriers=[w_bars.index(quarter % 2)],
            )  # fmt: skip
        tcgen05_mma(c_tile, h_smem.permute((1, 0)), q_tmem, use_acc=False)
        tcgen05_commit(head_bar)
        # y = exp(cs_t)·(C·Hᵀ) + W·x + D·x, a quarter's width of the head's dims a buffer.
        head = group * HEADS_PER_GROUP + member
        sequence = (batch * heads + head) * padded + chunk_start
        decay_in = gl.exp(gl.load(cumsum_ptr + sequence + out_rows))
        d = 0.0
        if HAS_D:
            d = gl.load(d_ptr + head).to(gl.float32)
        mbarrier.wait(head_bar, member & 1)
        x_tile = x_bufs.index(slot).reshape([CHUNK, HEAD_DIM])
        for part in gl.static_range(PARTS):
            y = q_tmem.slice(part * QUARTER, QUARTER).load(tmem_layout) * decay_in[:, None]
            y += intra_tmem.slice(part * QUARTER, QUARTER).load(tmem_layout)
            if HAS_D:
                y += d * x_tile.slice(part * QUARTER, QUARTER, dim=1).load(tmem_layout).to(gl.float32)
            w_bufs.index(part).reshape([CHUNK, QUARTER]).store(y.to(y_desc.dtype))
        fence_async_shared()
        _cta_barrier()
        # TMA drops the rows past the sequence. Head member's x is free: it takes head member + 2.
        for part in gl.static_range(PARTS):
            tma.async_copy_shared_to_global(
                y_desc, [row, chunk_start, head * HEAD_DIM + part * QUARTER], w_bufs.index(part)
            )
        if member + 2 < HEADS_PER_GROUP:
            mbarrier.expect(ready.index(slot), x_desc.block_type.nbytes)
            tma.async_copy_global_to_shared(
                x_desc, [row, chunk_start, group_column + (member + 2) * HEAD_DIM], ready.index(slot),
                x_bufs.index(slot),
            )  # fmt: skip
    tma.store_wait(0)
    _cta_barrier()
    mbarrier.invalidate(shared_bar)
    mbarrier.invalidate(head_bar)
    for i in gl.static_range(2):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(w_bars.index(i))


@functools.cache
def _is_blackwell(device: int | None) -> bool:
    return torch.cuda.get_device_properties(device).major == 10


_GLUON_DTYPES = {torch.bfloat16: gl.bfloat16, torch.float16: gl.float16, torch.float32: gl.float32}


@functools.cache
def _shared_layout(shape: tuple[int, ...], dtype: torch.dtype) -> gl.NVMMASharedLayout:
    return gl.NVMMASharedLayout.get_default_for(list(shape), _GLUON_DTYPES[dtype])


def supports_chunk_group(device: torch.device, dtype: torch.dtype, chunk: int, head_dim: int) -> bool:
    """Whether the per-chunk-and-group Gluon kernels take a layer: SM100/SM103 Blackwell, a 16-bit dtype, chunk 128 and
    head width 32 or 64."""
    return (
        device.type == "cuda"
        and _is_blackwell(device.index)
        and dtype in (torch.bfloat16, torch.float16)
        and chunk == _CHUNK
        and head_dim in _HEAD_DIMS
    )


def uses_group_forward(x: torch.Tensor, chunk: int) -> bool:
    """Whether the scan's forward takes the Gluon output kernel: ``HALO_MAMBA2_GROUP_FORWARD`` on (the default), a
    non-empty batch and a layer :func:`supports_chunk_group` takes."""
    return _FORWARD_ENABLED and x.numel() > 0 and supports_chunk_group(x.device, x.dtype, chunk, x.shape[3])


def uses_group_backward(x: torch.Tensor, chunk: int) -> bool:
    """Whether the scan's backward takes the Gluon dCB and dC/dB kernels: ``HALO_MAMBA2_GROUP_BACKWARD`` on (the
    default), a non-empty batch and a layer :func:`supports_chunk_group` takes."""
    return _BACKWARD_ENABLED and x.numel() > 0 and supports_chunk_group(x.device, x.dtype, chunk, x.shape[3])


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


def _descriptor(tensor: torch.Tensor, rows: int, columns: int | None = None) -> TensorDescriptor:
    """The ``[batch, length, heads * head_dim]`` descriptor with a ``[1, rows, columns]`` box, a head wide by default:
    each batch row bounds its own reads and writes, so the rows past it arrive as zeros and are not written."""
    batch, length, heads, head_dim = tensor.shape
    batch_stride = tensor.stride(0) if batch > 1 else length * tensor.stride(1)
    block = (1, rows, columns or head_dim)
    return TensorDescriptor(
        tensor, [batch, length, heads * head_dim], [batch_stride, tensor.stride(1), 1], list(block),
        _shared_layout(block, tensor.dtype),
    )  # fmt: skip


def group_dcb(
    x: torch.Tensor,
    dy: torch.Tensor,
    cb: torch.Tensor,
    dt: torch.Tensor,
    into: torch.Tensor,
    out_of: torch.Tensor,
    across: torch.Tensor,
    within: torch.Tensor,
    groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``dCB [batch, chunks, groups, chunk, chunk]`` summed over each group's heads and the intra-chunk ``d(A·dt)``
    sums per 32-row target block ``[4, batch, heads, padded]``, fp32, from ``x`` and ``dy [batch, length, heads,
    head_dim]``, the forward's ``C·Bᵀ`` and the time-step kernel's step and decay factors, where
    :func:`uses_group_backward` holds."""
    x, dy = _tma_rows(x), _tma_rows(dy)
    batch, length, heads, head_dim = x.shape
    chunks = triton.cdiv(length, _CHUNK)
    fp32 = {"device": x.device, "dtype": torch.float32}
    # Its readers take dCB as a bf16 or fp16 dot operand.
    dcb = torch.empty(cb.shape, device=cb.device, dtype=x.dtype)
    dintra = torch.empty(_CHUNK // 32, batch, heads, chunks * _CHUNK, **fp32)
    cb_block = (_CHUNK, _QUARTER)
    cb_desc = TensorDescriptor(
        cb, [cb.numel() // _CHUNK, _CHUNK], [_CHUNK, 1], list(cb_block), _shared_layout(cb_block, cb.dtype)
    )
    _dcb_kernel[(groups, chunks, batch)](
        _descriptor(dy, _CHUNK), _descriptor(x, _QUARTER), cb_desc, dt, into, out_of, across, within, dcb, dintra,
        length,
        chunks, heads, groups, HEADS_PER_GROUP=heads // groups, CHUNK=_CHUNK, HEAD_DIM=head_dim, QUARTER=_QUARTER,
        GROUP=8, BUFFERS=_BUFFERS, num_warps=_WARPS,
    )  # fmt: skip
    return dcb, dintra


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
) -> torch.Tensor:
    """Writes ``dB`` and ``dC`` (views laid out as B and C) and returns the gradient of each step's ``cs`` through
    the entering state's output ``[batch, heads, padded]``, fp32, from the forward's entering states, the state
    gradients and dCB, where :func:`uses_group_backward` holds."""
    x, B, C, dy = _tma_rows(x), _tma_rows(B), _tma_rows(C), _tma_rows(dy)
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, _CHUNK)
    # The Triton kernels leave dCB and the state gradients in fp32; the MMAs read them in x's dtype either way.
    dcb, dstates = dcb.to(x.dtype), dstates.to(x.dtype)
    dout_cumsum = torch.empty(batch, heads, chunks * _CHUNK, device=x.device, dtype=torch.float32)
    square = (_CHUNK, _CHUNK)
    dcb_desc = TensorDescriptor(
        dcb, [dcb.numel() // _CHUNK, _CHUNK], [_CHUNK, 1], list(square), _shared_layout(square, dcb.dtype)
    )
    ds_block = (head_dim, state)
    ds_desc = TensorDescriptor(
        dstates, [dstates.numel() // state, state], [state, 1], list(ds_block), _shared_layout(ds_block, dstates.dtype)
    )
    _dc_db_kernel[(groups, chunks, batch)](
        _descriptor(C, _CHUNK), _descriptor(B, _CHUNK), dcb_desc, _descriptor(dy, _CHUNK), _descriptor(x, _CHUNK),
        ds_desc, states, cumsum, state_scale, dC, dB, dout_cumsum, length, chunks, heads, dC.stride(1), dB.stride(1),
        HEADS_PER_GROUP=heads // groups, CHUNK=_CHUNK, HEAD_DIM=head_dim, STATE=state,
        H_LAYOUT=_shared_layout(ds_block, x.dtype), num_warps=_DC_DB_WARPS,
    )  # fmt: skip
    return dout_cumsum


def group_chunk_out(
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
    time-step kernel's steps and decay factors, where :func:`uses_group_forward` holds."""
    x, B, C = _tma_rows(x), _tma_rows(B), _tma_rows(C)
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, _CHUNK)
    y = torch.empty(batch, length, heads, head_dim, device=x.device, dtype=x.dtype)
    _chunk_out_kernel[(groups, chunks, batch)](
        _descriptor(C, _CHUNK), _descriptor(B, _CHUNK), _descriptor(x, _CHUNK), _descriptor(y, _CHUNK, _QUARTER),
        states, dt, cumsum, into, out_of, across, within, D, chunks, heads, HAS_D=D is not None,
        HEADS_PER_GROUP=heads // groups, CHUNK=_CHUNK, HEAD_DIM=head_dim, STATE=state, QUARTER=_QUARTER, GROUP=8,
        H_LAYOUT=_shared_layout((head_dim, state), x.dtype), num_warps=_WARPS,
    )  # fmt: skip
    return y
