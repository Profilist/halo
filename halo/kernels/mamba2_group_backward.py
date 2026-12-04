"""Mamba-2's scan backward on Blackwell in Gluon, one program per chunk and B/C group: ``dCB`` summed over the group's
heads, and each head's intra-chunk ``d(A·dt)`` rectangle sums, the same quantities as the scan's Triton dCB kernel.
Per head and 32-source quarter, TMA brings dy and x, a tcgen05 MMA forms dy·xᵀ into tensor memory, and each thread
takes one target row: the decay mask from the time-step kernel's direct-sum factors and the exclusive scan along the
row in registers; each 32-row block's column sums come back through shared memory one column per lane."""

from __future__ import annotations

import functools

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    get_tmem_reg_layout,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tma,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from halo.env import env_flag

_cta_barrier = getattr(gl, "thread_barrier", None) or gl.barrier

_ENABLED = env_flag("HALO_MAMBA2_GROUP_BACKWARD", True)
# One target row per thread over four warps: the 128-step chunk, whose 32-row blocks are the dCB kernel's row tiles.
_CHUNK = 128
_WARPS = 4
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
        gl.store(dcb_ptr + cb_offset + targets[:, None] * CHUNK + source[None, :], dcb)
    _cta_barrier()
    for i in gl.static_range(BUFFERS):
        mbarrier.invalidate(ready.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(g_bars.index(i))


@functools.cache
def _is_blackwell(device: int | None) -> bool:
    return torch.cuda.get_device_properties(device).major == 10


_GLUON_DTYPES = {torch.bfloat16: gl.bfloat16, torch.float16: gl.float16, torch.float32: gl.float32}


@functools.cache
def _shared_layout(shape: tuple[int, ...], dtype: torch.dtype) -> gl.NVMMASharedLayout:
    return gl.NVMMASharedLayout.get_default_for(list(shape), _GLUON_DTYPES[dtype])


def supports_group_backward(device: torch.device, dtype: torch.dtype, chunk: int, head_dim: int) -> bool:
    """Whether the Gluon dCB kernel takes a layer: SM100/SM103 Blackwell, a 16-bit dtype, chunk 128, head width 32 or
    64."""
    return (
        device.type == "cuda"
        and _is_blackwell(device.index)
        and dtype in (torch.bfloat16, torch.float16)
        and chunk == _CHUNK
        and head_dim in _HEAD_DIMS
    )


def uses_group_backward(x: torch.Tensor, chunk: int) -> bool:
    """Whether the scan's backward takes the Gluon dCB kernel: ``HALO_MAMBA2_GROUP_BACKWARD`` on (the default), a
    non-empty batch and a layer :func:`supports_group_backward` takes."""
    return _ENABLED and x.numel() > 0 and supports_group_backward(x.device, x.dtype, chunk, x.shape[3])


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
    its own reads, so the rows past it arrive as zeros."""
    batch, length, heads, head_dim = tensor.shape
    batch_stride = tensor.stride(0) if batch > 1 else length * tensor.stride(1)
    block = (1, rows, head_dim)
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
    dcb = torch.empty_like(cb)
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
