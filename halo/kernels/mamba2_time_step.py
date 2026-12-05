"""The Mamba-2 scan's time-step forward as a Gluon kernel for Blackwell: each chunk's clamped time steps, decay sums and
decay-mask factors, the tables the Triton time-step kernel in ``mamba2_scan`` writes. One thread sums a block of eight
steps of one head in its registers, and the within-block factors leave through shared memory by TMA."""

from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.extra import libdevice
from triton.experimental.gluon.language.nvidia.blackwell import fence_async_shared, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from halo.env import env_flag

_cta_barrier = getattr(gl, "thread_barrier", None) or gl.barrier

_ENABLED = env_flag("HALO_MAMBA2_GLUON_TIME_STEP", True)
# torch's ``F.softplus`` threshold, above which it returns its input.
SOFTPLUS_THRESHOLD = gl.constexpr(20.0)
_CHUNK = 128
_GROUP = 8
# Heads per program: two per warp, each over a half warp's sixteen lanes, one block of eight steps per lane.
_HEADS = 8
_WARPS = 4
# The within-block factors leave as boxes of [heads, rows, 32] floats, each row 128 bytes, swizzled in shared memory.
_ROW = 32
_TABLE_LAYOUT = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=3)


@gluon.jit
def _add(left, right):
    return left + right


@gluon.jit
def _exclusive_sum(before_left, last_left, before_right, last_right):
    """Scan step over runs held as (sum of all but the last value, last value): each position's sum of the values
    before it in the scan's order, never formed by subtracting its own value from an inclusive sum."""
    return before_left + last_left + before_right, last_right


@gluon.jit
def _decay_rate(a, LOG_A: gl.constexpr):
    """``A`` in fp32 from its loaded value, from ``A_log`` as ``-exp(A_log)`` where ``LOG_A``."""
    a = a.to(gl.float32)
    if LOG_A:
        a = -libdevice.exp(a)
    return a


@gluon.jit(do_not_specialize=["length", "chunks"])
def _time_step_kernel(
    dt_ptr, dt_bias_ptr, a_ptr, dt_out_ptr, cumsum_ptr, to_end_ptr, scale_ptr, into_ptr, out_of_ptr, between_ptr,
    within_desc, length, chunks, heads, stride_dt_row, dt_min, dt_max,
    HAS_BIAS: gl.constexpr, SOFTPLUS: gl.constexpr, LOG_A: gl.constexpr, CHUNK: gl.constexpr, GROUP: gl.constexpr,
    HEADS: gl.constexpr,
):  # fmt: skip
    """One chunk's tables for ``HEADS`` heads: each time step clamped, the chunk's sum of ``A·dt`` through each step,
    the decay past it to the chunk's end and the state scale, and the decay mask's factors in blocks of ``GROUP`` steps
    (into and out of each step's block, across whole blocks, within each block). Every sum adds the increments it
    spans directly, the ones past a step included, so no exponent is a difference of prefixes."""
    gl.static_assert(CHUNK == 128 and GROUP == 8 and HEADS == 8 and gl.num_warps() == 4)
    GROUPS: gl.constexpr = CHUNK // GROUP
    # A block's eight steps of one head per thread, over (block, step, head), so every sum inside a block stays in a
    # thread; across blocks, each thread takes its head's sixteen block totals from shared memory. Lanes run over a
    # head's blocks, so a warp's stores fill whole lines and spread over the swizzled staging's banks.
    steps_layout: gl.constexpr = gl.BlockedLayout([1, GROUP, 1], [GROUPS, 1, 2], [1, 1, 4], [1, 0, 2])
    blocks_layout: gl.constexpr = gl.BlockedLayout([1, GROUPS, 1], [GROUPS, 1, 2], [1, 1, 4], [1, 0, 2])
    within_layout: gl.constexpr = gl.BlockedLayout([1, GROUP, GROUP, 1], [GROUPS, 1, 1, 2], [1, 1, 1, 4], [2, 1, 0, 3])
    rows_layout: gl.constexpr = gl.SliceLayout(2, steps_layout)
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    chunk = gl.program_id(0)
    batch = gl.program_id(1).to(gl.int64)
    first_head = gl.program_id(2) * HEADS
    block = gl.arange(0, GROUPS, gl.SliceLayout(1, rows_layout))
    member = gl.arange(0, GROUP, gl.SliceLayout(0, rows_layout))
    head = first_head + gl.arange(0, HEADS, gl.SliceLayout(0, gl.SliceLayout(1, steps_layout)))
    steps = chunk * CHUNK + (block[:, None] * GROUP + member[None, :])[:, :, None]
    in_seq = steps < length
    dt = gl.load(dt_ptr + (batch * length + steps) * stride_dt_row + head[None, None, :], mask=in_seq, other=0.0)
    dt = dt.to(gl.float32)
    if HAS_BIAS:
        dt += gl.load(dt_bias_ptr + head).to(gl.float32)[None, None, :]
    if SOFTPLUS:
        dt = gl.where(dt > SOFTPLUS_THRESHOLD, dt, libdevice.log1p(gl.exp(dt)))
    dt = gl.where(in_seq, gl.minimum(gl.maximum(dt, dt_min), dt_max), 0.0)
    increments = dt * _decay_rate(gl.load(a_ptr + head), LOG_A)[None, None, :]

    # Within each block, in-thread: the sums through each step and past it to the end of its quarter (two steps), half
    # and block, each level adding the totals of the runs before or after it below to the level beneath.
    run_shape: gl.constexpr = [GROUPS, 2, 2, 2, HEADS]
    steps_ = gl.reshape(increments, run_shape)
    member_ = gl.reshape(gl.zeros([GROUPS, GROUP, HEADS], gl.int32, steps_layout) + member[None, :, None], run_shape)
    in_pair = member_ % 2
    pair = member_ // 2 % 2
    half = member_ // 4
    pair_totals = gl.sum(steps_, 3)
    second = gl.sum(gl.where(in_pair == 1, steps_, 0.0), 3)[:, :, :, None, :]
    into_quarter = gl.where(in_pair == 0, steps_, pair_totals[:, :, :, None, :])
    out_of_quarter = gl.where(in_pair == 0, second, 0.0)
    pair_ = gl.max(pair, 3)
    first_pair = gl.sum(gl.where(pair_ == 0, pair_totals, 0.0), 2)[:, :, None, None, :]
    second_pair = gl.sum(gl.where(pair_ == 1, pair_totals, 0.0), 2)[:, :, None, None, :]
    into_half = into_quarter + gl.where(pair == 1, first_pair, 0.0)
    out_of_half = out_of_quarter + gl.where(pair == 0, second_pair, 0.0)
    half_totals = gl.sum(pair_totals, 2)
    half_ = gl.max(gl.max(half, 3), 2)
    first_half = gl.sum(gl.where(half_ == 0, half_totals, 0.0), 1)[:, None, None, None, :]
    second_half = gl.sum(gl.where(half_ == 1, half_totals, 0.0), 1)[:, None, None, None, :]
    into = gl.reshape(into_half + gl.where(half == 1, first_half, 0.0), [GROUPS, GROUP, HEADS])
    out_of = gl.reshape(out_of_half + gl.where(half == 0, second_half, 0.0), [GROUPS, GROUP, HEADS])
    into_half = gl.reshape(into_half, [GROUPS, GROUP, HEADS])
    out_of_half = gl.reshape(out_of_half, [GROUPS, GROUP, HEADS])
    into_quarter = gl.reshape(into_quarter, [GROUPS, GROUP, HEADS])
    out_of_quarter = gl.reshape(out_of_quarter, [GROUPS, GROUP, HEADS])

    # Across blocks: every block's total per head, from shared memory to each of the head's threads.
    totals_smem = gl.allocate_shared_memory(gl.float32, [GROUPS, HEADS], plain)
    totals_smem.store(gl.sum(half_totals, 1))
    # The within-block factors per head as rows of 32 floats, the TMA box's 128-byte swizzled rows.
    within = gl.allocate_shared_memory(gl.float32, [HEADS, CHUNK * GROUP // 32, 32], within_desc.layout)
    _cta_barrier()
    totals = totals_smem.load(gl.SliceLayout(0, blocks_layout))[None, :, :]
    own = gl.arange(0, GROUPS, gl.SliceLayout(1, gl.SliceLayout(2, blocks_layout)))[:, None, None]
    other = gl.arange(0, GROUPS, gl.SliceLayout(0, gl.SliceLayout(2, blocks_layout)))[None, :, None]
    before = gl.convert_layout(gl.sum(gl.where(other < own, totals, 0.0), 1), gl.SliceLayout(1, steps_layout))
    after = gl.convert_layout(gl.sum(gl.where(other > own, totals, 0.0), 1), gl.SliceLayout(1, steps_layout))
    before = before[:, None, :]
    after = after[:, None, :]
    # Whole blocks [v, g) by source block v (this thread's) and target block g: the totals from v up to g.
    spans = gl.where(other >= own, totals, 0.0)
    spans, _ = gl.associative_scan((gl.zeros_like(spans), spans), 1, _exclusive_sum)
    spans = gl.where(own <= other, gl.exp(spans), 0.0)
    sequence = batch * heads + head
    vector = (sequence * (chunks * CHUNK))[None, None, :] + steps
    to_end = gl.exp(after + out_of)
    gl.store(dt_out_ptr + vector, dt)
    gl.store(cumsum_ptr + vector, before + into)
    gl.store(to_end_ptr + vector, to_end)
    gl.store(scale_ptr + vector, to_end * dt)
    gl.store(into_ptr + vector, gl.exp(into))
    gl.store(out_of_ptr + vector, gl.exp(out_of))
    between_head = first_head + gl.arange(0, HEADS, gl.SliceLayout(0, gl.SliceLayout(1, blocks_layout)))
    between_tables = ((batch * heads + between_head) * chunks + chunk) * (GROUPS * GROUPS)
    gl.store(between_ptr + between_tables[None, None, :] + other * GROUPS + own, spans)

    # Member j to member i >= j of a block: across the halves of the smallest aligned 2- or 4-step segment holding
    # both, out of j's half and into i's; zero where j is later.
    pairs_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(3, within_layout))
    target = gl.arange(0, GROUP, gl.SliceLayout(1, pairs_layout))
    source = gl.arange(0, GROUP, gl.SliceLayout(0, pairs_layout))
    apart = (target[:, None] ^ source[None, :])[None, :, :, None]
    into_half = gl.convert_layout(into_half, gl.SliceLayout(2, within_layout))[:, :, None, :]
    into_quarter = gl.convert_layout(into_quarter, gl.SliceLayout(2, within_layout))[:, :, None, :]
    out_of_half = gl.convert_layout(out_of_half, gl.SliceLayout(1, within_layout))[:, None, :, :]
    out_of_quarter = gl.convert_layout(out_of_quarter, gl.SliceLayout(1, within_layout))[:, None, :, :]
    segments = gl.where(apart < 4, out_of_quarter + into_quarter, out_of_half + into_half)
    segments = gl.where(apart == 1, out_of_quarter, segments)
    segments = gl.where(apart == 0, 0.0, segments)
    segments = gl.where((source[None, :] <= target[:, None])[None, :, :, None], gl.exp(segments), 0.0)
    within.permute((1, 2, 0)).store(gl.reshape(segments, [CHUNK * GROUP // 32, 32, HEADS]))
    fence_async_shared()
    _cta_barrier()
    row = (batch * heads + first_head).to(gl.int32)
    tma.async_copy_shared_to_global(within_desc, [row, chunk * (CHUNK * GROUP // 32), 0], within)
    tma.store_wait(0)


def supports_gluon_time_step(device: torch.device, chunk: int, heads: int) -> bool:
    """Whether the Gluon time-step kernel takes a layer: SM100/SM103 Blackwell, chunk 128 and heads a multiple of 8."""
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] == 10
        and chunk == _CHUNK
        and heads % _HEADS == 0
    )


def uses_gluon_time_step(dt_raw: torch.Tensor, chunk: int) -> bool:
    """Whether the scan's forward takes the Gluon time-step kernel: ``HALO_MAMBA2_GLUON_TIME_STEP`` on (the default), a
    non-empty batch and a layer :func:`supports_gluon_time_step` takes."""
    return _ENABLED and dt_raw.numel() > 0 and supports_gluon_time_step(dt_raw.device, chunk, dt_raw.shape[2])


def store_time_step_tables(
    dt_raw: torch.Tensor,
    dt_bias: torch.Tensor | None,
    A: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    across: torch.Tensor,
    within: torch.Tensor,
    dt_limit: tuple[float, float],
    softplus: bool,
    log_a: bool,
) -> None:
    """Fills ``tables`` (dt, cumsum, to_end, state_scale, into and out_of, each ``[batch, heads, padded]`` fp32),
    ``across [batch, heads, chunks, 16, 16]`` and ``within [batch, heads, padded, 8]`` from the raw time steps ``[batch,
    length, heads]`` (heads contiguous), as the Triton time-step kernel does, where :func:`uses_gluon_time_step` holds."""
    batch, length, heads = dt_raw.shape
    padded = tables[0].shape[2]
    chunks = padded // _CHUNK

    def descriptor(table: torch.Tensor, rows: int) -> TensorDescriptor:
        view = table.view(batch * heads, -1, _ROW)
        return TensorDescriptor(view, list(view.shape), list(view.stride()), [_HEADS, rows, _ROW], _TABLE_LAYOUT)

    _time_step_kernel[(chunks, batch, heads // _HEADS)](
        dt_raw, dt_bias, A, *tables, across, descriptor(within, _CHUNK * _GROUP // _ROW),
        length, chunks, heads, dt_raw.stride(1), float(dt_limit[0]), float(dt_limit[1]), HAS_BIAS=dt_bias is not None,
        SOFTPLUS=softplus, LOG_A=log_a, CHUNK=_CHUNK, GROUP=_GROUP, HEADS=_HEADS, num_warps=_WARPS,
    )  # fmt: skip
