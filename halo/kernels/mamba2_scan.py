"""Triton kernels for Mamba-2's chunked scan (SSD), forward and backward, as one autograd function: C·Bᵀ once per
group, time steps, decays and the state passing in fp32, bf16 or fp16 operands into fp32-accumulating dots. Every decay
is the exponential of a direct sum of its steps' increments, never of a difference of prefix sums, which cancels in
fp32. No Triton dot reduces inside a loop or is pipelined, and no kernel takes an atomic, so a run is repeatable and clear
of the register-operand races Triton 3.6 has with pipelined dots (the Gluon state walk fences its MMA operands)."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.env import env_flag
from halo.kernels.mamba2_chunk_group import (
    group_dc_db,
    group_dx_dcb,
    persistent_chunk_out,
    uses_chunk_group,
    uses_chunk_group_states,
)
from halo.kernels.mamba2_state_walk import uses_state_walk, walk_chunk_states, walk_state_gradients, warm_state_walk
from halo.kernels.mamba2_time_step import SOFTPLUS_THRESHOLD, store_time_step_tables, uses_gluon_time_step

_DOT_DTYPES = (torch.bfloat16, torch.float16)
# The smallest side ``tl.dot`` takes, and the chunks, heads and states the pinned tiles hold.
_MIN_DOT = 16
_CHUNKS = (64, 128)
_MAX_HEAD_DIM = 128
_MAX_STATE = 256
# CUDA's limit on a launch grid's second and third axes, which take the batch.
MAX_GRID_YZ = 65535
# Heads one program of the time-step kernels takes: four programs per chunk at 64 heads for the backward, sixteen for the
# forward, which builds every decay-mask factor of the chunk per head.
_TIME_STEP_HEADS = 16
_TIME_STEP_FWD_HEADS = 4
# Rounds of four rows per warp each loop of the per-head sums loads before it adds them, so their loads overlap.
_HEAD_SUM_UNROLL = 4
# Steps per block of the intra-chunk decay mask, which the time-step kernel stores as per-step, per-block-pair and
# within-block factors, so the kernels that apply it take no exponential.
_DECAY_GROUP = 8
# The dCB kernel's narrowest causal band (:func:`_dcb_bands`), and the programs a band's grid needs before the bands
# pay: fewer leave the GPU idle between the bands' launches.
_NARROWEST_BAND = 32
_BANDED_PROGRAMS = 256
# The fused dx and dCB kernel takes each step's intra-chunk d(A·dt) by the strict-sum identity, not by direct sums.
_STRICT_SUM = env_flag("HALO_MAMBA2_STRICT_SUM", False)
# A step's A·dt under which the exponential flushes every decay across the step to zero, e^-87 being about fp32's
# smallest normal: the direct sums of its d(A·dt) are exactly zero there.
_DECAY_UNDERFLOW = tl.constexpr(-87.0)


class _Tiles(NamedTuple):
    """The launch shape: ``rows`` is the chunk rows one program of a row-tiled kernel takes, ``warps`` a dot kernel's
    warp count, with the dCB kernel's own rows and warps and the dx and dB kernels' own warps; the state passing walks
    ``passing_block`` state elements per program."""

    rows: int
    warps: int
    dcb_rows: int
    dcb_warps: int
    dx_warps: int
    db_warps: int
    passing_block: int
    passing_warps: int


# Pinned per compute capability major (Hopper, and Blackwell's SM100 and SM103), the GPUs the scan is offered on, as no
# autotuning may run inside a training step: 200k forward and backward calls at the release's shapes on B200 and on H100
# gave no call differing from the first and no non-finite value. The dCB kernel holds one fp32 tile of its rows by the
# chunk per live value, so half the rows keep them in registers; Hopper's dx kernel runs 1.6x slower at eight warps,
# Blackwell's 1.3x faster.
_TILES = {
    9: _Tiles(rows=64, warps=4, dcb_rows=32, dcb_warps=4, dx_warps=4, db_warps=4, passing_block=256, passing_warps=2),
    10: _Tiles(rows=64, warps=4, dcb_rows=32, dcb_warps=4, dx_warps=8, db_warps=8, passing_block=256, passing_warps=2),
}


class _Band(NamedTuple):
    """Row blocks ``first + [0, blocks)`` of a chunk, launched together over the ``width`` columns they all reach."""

    first: int
    blocks: int
    width: int


class SavedChunkScan(NamedTuple):
    """What the forward keeps for the backward, in fp32: the time steps, the sums of ``A·dt`` from each chunk's start
    through each step, the decay from past each step to the chunk's end (alone and times the step, as the chunk state
    scales its input), into each step from its mask block's start and out of it to the block's end ``[batch, heads,
    padded]``, across whole blocks ``[batch, heads, chunks, blocks,
    blocks]`` and within a block ``[batch, heads, padded, block]``; ``C·Bᵀ`` ``[batch, chunks, groups, chunk, chunk]``,
    ``None`` where no backward reads it (a pass that discards its saved state, or one the fused backward follows),
    and the state entering each chunk ``[batch, chunks, heads, head_dim, state]``, in the inputs' dtype where the state
    walk computes it."""

    dt: torch.Tensor
    cumsum: torch.Tensor
    to_end: torch.Tensor
    state_scale: torch.Tensor
    into_block: torch.Tensor
    out_of_block: torch.Tensor
    across_blocks: torch.Tensor
    within_block: torch.Tensor
    cb: torch.Tensor | None
    states: torch.Tensor


class ChunkStates(NamedTuple):
    """The state entering each chunk ``[batch, chunks, heads, head_dim, state]`` and the fp32 state past the last
    ``[batch, heads, head_dim, state]``, as :func:`chunk_scan_forward` computes them, the entering states in its saved
    state's dtype."""

    entering: torch.Tensor
    final: torch.Tensor


class ScanGradients(NamedTuple):
    """Where the backward writes ``dx [batch, length, heads, head_dim]``, the raw time step's gradient ``[batch, length,
    heads]`` and ``dB``/``dC [batch, length, groups, state]``."""

    dx: torch.Tensor
    ddt: torch.Tensor
    dB: torch.Tensor
    dC: torch.Tensor


@triton.jit
def _softplus(value):
    return tl.where(value > SOFTPLUS_THRESHOLD, value, libdevice.log1p(tl.exp(value)))


@triton.jit
def _decay_rate(a, LOG_A: tl.constexpr):
    """``A`` in fp32 from its loaded value, from ``A_log`` as ``-exp(A_log)`` where ``LOG_A``."""
    a = a.to(tl.float32)
    if LOG_A:
        a = -libdevice.exp(a)
    return a


@triton.jit
def _exclusive_sum(before_left, last_left, before_right, last_right):
    """Scan step over runs held as (sum of all but the last value, last value): each position's sum of the values
    before it, never formed by subtracting its own value from an inclusive sum."""
    return before_left + last_left + before_right, last_right


@triton.jit
def _target_decays(
    into_ptr,
    out_of_ptr,
    between_ptr,
    within_ptr,
    first_row,
    ROWS: tl.constexpr,
    SOURCES: tl.constexpr,
    CHUNK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """``exp(Σ_{s<k≤t} A·dt_k)`` for targets ``t`` in ``first_row + [0, ROWS)`` by the chunk's first ``SOURCES``
    sources ``s``, zero where ``s > t``, as ``[ROWS, SOURCES]``, from the chunk's block factors
    (:func:`_time_step_fwd_kernel`): below the diagonal blocks the product of the decays into ``t`` from its block's
    start, across the blocks between and out of ``s`` to its block's end, as the mask is rank one there; on them, the
    within-block decay."""
    ROW_GROUPS: tl.constexpr = ROWS // GROUP
    GROUPS: tl.constexpr = CHUNK // GROUP
    target_group = first_row // GROUP + tl.arange(0, ROW_GROUPS)
    source_group, member = tl.arange(0, SOURCES // GROUP), tl.arange(0, GROUP)
    targets = target_group[:, None] * GROUP + member[None, :]
    into = tl.load(into_ptr + targets)[:, :, None, None]
    # Block g's factor across blocks h + 1 to g - 1 sits at (g, h + 1); zero where h >= g.
    across = target_group[:, None] * GROUPS + source_group[None, :] + 1
    below = source_group[None, :] < target_group[:, None]
    between = tl.load(between_ptr + across, mask=below, other=0.0)[:, None, :, None]
    out_of = tl.load(out_of_ptr + source_group[:, None] * GROUP + member[None, :])[None, None, :, :]
    within = tl.load(within_ptr + targets[:, :, None] * GROUP + member[None, None, :])[:, :, None, :]
    diagonal = source_group[None, None, :, None] == target_group[:, None, None, None]
    decays = into * between * out_of + tl.where(diagonal, within, 0.0)
    return tl.reshape(decays, (ROWS, SOURCES))


@triton.jit
def _source_decays(
    into_ptr,
    out_of_ptr,
    between_ptr,
    within_ptr,
    first_row,
    ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """:func:`_target_decays` transposed: sources ``s`` in ``first_row + [0, ROWS)`` by every target ``t``."""
    ROW_GROUPS: tl.constexpr = ROWS // GROUP
    GROUPS: tl.constexpr = CHUNK // GROUP
    source_group = first_row // GROUP + tl.arange(0, ROW_GROUPS)
    target_group, member = tl.arange(0, GROUPS), tl.arange(0, GROUP)
    sources = source_group[:, None] * GROUP + member[None, :]
    out_of = tl.load(out_of_ptr + sources)[:, :, None, None]
    across = target_group[None, :] * GROUPS + source_group[:, None] + 1
    below = source_group[:, None] < target_group[None, :]
    between = tl.load(between_ptr + across, mask=below, other=0.0)[:, None, :, None]
    into = tl.load(into_ptr + target_group[:, None] * GROUP + member[None, :])[None, None, :, :]
    # Target ``g·GROUP + i`` of the source's own block, source member ``j``: [blocks, j, i].
    targets = source_group[:, None, None] * GROUP + member[None, None, :]
    within = tl.load(within_ptr + targets * GROUP + member[None, :, None])[:, :, None, :]
    diagonal = target_group[None, None, :, None] == source_group[:, None, None, None]
    decays = out_of * between * into + tl.where(diagonal, within, 0.0)
    return tl.reshape(decays, (ROWS, CHUNK))


@triton.jit
def _segment_decays(increments, after, local, SEGMENT: tl.constexpr, CHUNK: tl.constexpr, BLOCK_H: tl.constexpr):
    """The increments summed from the start of each step's aligned ``SEGMENT`` through it, and from past it to the
    segment's end (the next steps' increments summed from the end), ``[CHUNK // SEGMENT, SEGMENT, BLOCK_H]`` each."""
    COUNT: tl.constexpr = CHUNK // SEGMENT
    into = tl.cumsum(tl.reshape(increments, (COUNT, SEGMENT, BLOCK_H)), axis=1)
    rest = tl.where(((local + 1) % SEGMENT != 0)[:, None], after, 0.0)
    return into, tl.cumsum(tl.reshape(rest, (COUNT, SEGMENT, BLOCK_H)), axis=1, reverse=True)


@triton.jit
def _clamped_time_steps(
    dt_ptr,
    dt_bias_ptr,
    rows,
    in_seq,
    heads_,
    in_head,
    stride_dt_row,
    dt_min,
    dt_max,
    HAS_BIAS: tl.constexpr,
    SOFTPLUS: tl.constexpr,
):
    """The time steps of ``rows`` by ``heads_`` in fp32 through the bias, softplus and clamp, zero outside ``in_seq``."""
    dt = tl.load(
        dt_ptr + rows[:, None] * stride_dt_row + heads_[None, :], mask=in_seq[:, None] & in_head[None, :], other=0.0
    ).to(tl.float32)
    if HAS_BIAS:
        dt += tl.load(dt_bias_ptr + heads_, mask=in_head, other=0.0).to(tl.float32)[None, :]
    if SOFTPLUS:
        dt = _softplus(dt)
    return tl.where(in_seq[:, None], tl.minimum(tl.maximum(dt, dt_min), dt_max), 0.0)


@triton.jit(do_not_specialize=["length", "chunks"])
def _time_step_fwd_kernel(
    dt_ptr,
    dt_bias_ptr,
    a_ptr,
    dt_out_ptr,
    cumsum_ptr,
    to_end_ptr,
    state_scale_ptr,
    into_ptr,
    out_of_ptr,
    between_ptr,
    within_ptr,
    length,
    chunks,
    heads,
    stride_dt_row,
    dt_min,
    dt_max,
    HAS_BIAS: tl.constexpr,
    SOFTPLUS: tl.constexpr,
    LOG_A: tl.constexpr,
    CHUNK: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Each time step clamped and in fp32, zero past the sequence; the chunk's sum of ``A·dt`` through each step and the
    decay past it to the chunk's end; and the factors of its decay mask in blocks of ``GROUP`` steps: the decay into each step from its block's
    start and out of it to its block's end, across whole blocks ``[v, g)`` at ``(g, v)``, and within each block from
    each member to each later one. Every sum adds increments directly (the ones past a step as the next step's summed
    from the end), so no exponent is a difference of prefixes."""
    chunk, batch, head_block = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2)
    local = tl.arange(0, CHUNK)
    steps = chunk * CHUNK + local
    heads_ = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    in_seq, in_head = steps < length, heads_ < heads
    rows = batch * length + steps
    dt = _clamped_time_steps(
        dt_ptr, dt_bias_ptr, rows, in_seq, heads_, in_head, stride_dt_row, dt_min, dt_max, HAS_BIAS, SOFTPLUS
    )
    ahead = (local + 1 < CHUNK) & (steps + 1 < length)
    following = _clamped_time_steps(
        dt_ptr, dt_bias_ptr, rows + 1, ahead, heads_, in_head, stride_dt_row, dt_min, dt_max, HAS_BIAS, SOFTPLUS
    )
    a = _decay_rate(tl.load(a_ptr + heads_, mask=in_head, other=0.0), LOG_A)[None, :]
    increments, after = dt * a, following * a
    sequence = (batch * heads + heads_) * (chunks * CHUNK) + chunk * CHUNK
    out = sequence[None, :] + local[:, None]
    stored = in_head[None, :]
    tl.store(dt_out_ptr + out, dt, mask=stored)
    tl.store(cumsum_ptr + out, tl.cumsum(increments, axis=0), mask=stored)
    to_end = tl.exp(tl.cumsum(after, axis=0, reverse=True))
    tl.store(to_end_ptr + out, to_end, mask=stored)
    # One factor for the chunk state's input: two would each take a layout conversion before their product.
    tl.store(state_scale_ptr + out, to_end * dt, mask=stored)

    tl.static_assert(GROUP == 8, "the within-block decays split a block into halves and quarters")
    GROUPS: tl.constexpr = CHUNK // GROUP
    block, member = tl.arange(0, GROUPS), tl.arange(0, GROUP)
    into, out_of = _segment_decays(increments, after, local, GROUP, CHUNK, BLOCK_H)
    tl.store(into_ptr + out, tl.reshape(tl.exp(into), (CHUNK, BLOCK_H)), mask=stored)
    tl.store(out_of_ptr + out, tl.reshape(tl.exp(out_of), (CHUNK, BLOCK_H)), mask=stored)
    # Whole blocks [v, g): the totals of blocks v' < g summed from the right; one where v = g, zero past it.
    totals = tl.sum(tl.reshape(increments, (GROUPS, GROUP, BLOCK_H)), axis=1)
    ahead = block[None, :, None] < block[:, None, None]
    spans = tl.cumsum(tl.where(ahead, totals[None, :, :], 0.0), axis=1, reverse=True)
    spans = tl.where(block[None, :, None] <= block[:, None, None], tl.exp(spans), 0.0)
    tables = (batch * heads + heads_) * chunks + chunk
    across = tables[None, None, :] * (GROUPS * GROUPS) + block[:, None, None] * GROUPS + block[None, :, None]
    tl.store(between_ptr + across, spans, mask=in_head[None, None, :])
    # Member j to member i >= j of a block, summed directly: across the halves of the smallest aligned 2- or 4-step
    # segment holding both, out of j's half and into i's (the step after j where they share a pair); zero where j is
    # later.
    into_half, out_of_half = _segment_decays(increments, after, local, GROUP // 2, CHUNK, BLOCK_H)
    into_quarter, out_of_quarter = _segment_decays(increments, after, local, GROUP // 4, CHUNK, BLOCK_H)
    into_half = tl.reshape(into_half, (GROUPS, GROUP, BLOCK_H))[:, :, None, :]
    into_quarter = tl.reshape(into_quarter, (GROUPS, GROUP, BLOCK_H))[:, :, None, :]
    out_of_half = tl.reshape(out_of_half, (GROUPS, GROUP, BLOCK_H))[:, None, :, :]
    out_of_quarter = tl.reshape(out_of_quarter, (GROUPS, GROUP, BLOCK_H))[:, None, :, :]
    apart = (member[:, None] ^ member[None, :])[None, :, :, None]
    segments = tl.where(apart < 4, out_of_quarter + into_quarter, out_of_half + into_half)
    segments = tl.where(apart == 1, out_of_quarter, segments)
    segments = tl.where(apart == 0, 0.0, segments)
    segments = tl.where((member[None, :] <= member[:, None])[None, :, :, None], tl.exp(segments), 0.0)
    steps_in = sequence[None, None, None, :] + block[:, None, None, None] * GROUP + member[None, :, None, None]
    tl.store(within_ptr + steps_in * GROUP + member[None, None, :, None], segments, mask=in_head[None, None, None, :])


@triton.jit(do_not_specialize=["length", "chunks"])
def _cb_fwd_kernel(
    c_ptr,
    b_ptr,
    cb_ptr,
    length,
    chunks,
    groups,
    stride_c_row,
    stride_c_group,
    stride_b_row,
    stride_b_group,
    CHUNK: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``C·Bᵀ`` of one chunk and group, fp32."""
    group, chunk, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    steps = chunk * CHUNK + tl.arange(0, CHUNK)
    state = tl.arange(0, BLOCK_N)
    mask = (steps < length)[:, None] & (state < STATE)[None, :]
    rows = batch * length + steps
    c = tl.load(c_ptr + rows[:, None] * stride_c_row + group * stride_c_group + state[None, :], mask=mask, other=0.0)
    b = tl.load(b_ptr + rows[:, None] * stride_b_row + group * stride_b_group + state[None, :], mask=mask, other=0.0)
    cb = tl.dot(c, tl.trans(b))
    local = tl.arange(0, CHUNK)
    out = ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK + local[:, None] * CHUNK + local[None, :]
    tl.store(cb_ptr + out, cb)


@triton.jit(do_not_specialize=["length", "chunks"])
def _chunk_state_fwd_kernel(
    x_ptr,
    b_ptr,
    state_scale_ptr,
    states_ptr,
    length,
    chunks,
    heads,
    stride_x_row,
    stride_x_head,
    stride_b_row,
    stride_b_group,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """The state one chunk adds alone: ``Σ_s exp(Σ_{k>s} A·dt_k)·dt_s·x_s ⊗ B_s``."""
    head, chunk, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    group = head // HEADS_PER_GROUP
    local = tl.arange(0, CHUNK)
    steps = chunk * CHUNK + local
    rows = batch * length + steps
    in_seq = steps < length
    dim, state = tl.arange(0, BLOCK_P), tl.arange(0, BLOCK_N)
    sequence = (batch * heads + head) * (chunks * CHUNK) + chunk * CHUNK
    # Selected rather than used bare: Triton hoists a bare load's conversion to the dot's layout up to the load, holding
    # it replicated across the x and B loads (spills, 1.4x slower on Hopper).
    scale = tl.where(in_seq, tl.load(state_scale_ptr + sequence + local), 0.0)
    x = tl.load(
        x_ptr + rows[:, None] * stride_x_row + head * stride_x_head + dim[None, :],
        mask=in_seq[:, None] & (dim < HEAD_DIM)[None, :],
        other=0.0,
    )
    b = tl.load(
        b_ptr + rows[:, None] * stride_b_row + group * stride_b_group + state[None, :],
        mask=in_seq[:, None] & (state < STATE)[None, :],
        other=0.0,
    )
    scaled = (x.to(tl.float32) * scale[:, None]).to(x.dtype)
    added = tl.dot(tl.trans(scaled), b)
    out = ((batch * chunks + chunk) * heads + head) * HEAD_DIM * STATE + dim[:, None] * STATE + state[None, :]
    tl.store(states_ptr + out, added, mask=(dim < HEAD_DIM)[:, None] & (state < STATE)[None, :])


@triton.jit(do_not_specialize=["chunks"])
def _state_passing_fwd_kernel(
    states_ptr,
    cumsum_ptr,
    initial_ptr,
    final_ptr,
    chunks,
    heads,
    CHUNK: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
):
    """In place: each chunk's added state becomes the state entering it, ``H_{c+1} = exp(cs_last)·H_c + S_c``. The
    next chunk's loads issue ahead of this chunk's store, which they could not pass once it is in flight."""
    block, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    elements = block * BLOCK + tl.arange(0, BLOCK)
    in_size = elements < SIZE
    sequence = batch * heads + head
    first = (batch * chunks * heads + head) * SIZE + elements
    stride = heads * SIZE
    lasts = cumsum_ptr + sequence * (chunks * CHUNK) + CHUNK - 1
    if HAS_INITIAL:
        running = tl.load(initial_ptr + sequence * SIZE + elements, mask=in_size, other=0.0).to(tl.float32)
    else:
        running = tl.zeros((BLOCK,), dtype=tl.float32)
    added = tl.load(states_ptr + first, mask=in_size, other=0.0)
    last = tl.load(lasts)
    for chunk in range(0, chunks):
        ahead = tl.minimum(chunk + 1, chunks - 1).to(tl.int64)
        next_added = tl.load(states_ptr + first + ahead * stride, mask=in_size, other=0.0)
        next_last = tl.load(lasts + ahead * CHUNK)
        tl.store(states_ptr + first + chunk.to(tl.int64) * stride, running, mask=in_size)
        running = running * tl.exp(last) + added
        added, last = next_added, next_last
    tl.store(final_ptr + sequence * SIZE + elements, running, mask=in_size)


@triton.jit(do_not_specialize=["length", "chunks"])
def _chunk_out_fwd_kernel(
    x_ptr,
    c_ptr,
    cb_ptr,
    states_ptr,
    dt_ptr,
    cumsum_ptr,
    into_ptr,
    out_of_ptr,
    between_ptr,
    within_ptr,
    d_ptr,
    y_ptr,
    length,
    chunks,
    heads,
    groups,
    stride_x_row,
    stride_x_head,
    stride_c_row,
    stride_c_group,
    HAS_D: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    GROUP: tl.constexpr,
):
    """``y_t = exp(cs_t)·C_t·H_c + Σ_{s≤t} C_t·B_s·exp(Σ_{s<k≤t} A·dt_k)·dt_s·x_s + D·x_t`` for ``ROWS`` rows of a
    chunk."""
    head, tile, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    chunk, row_block = tile // (CHUNK // ROWS), tile % (CHUNK // ROWS)
    group = head // HEADS_PER_GROUP
    target = row_block * ROWS + tl.arange(0, ROWS)
    source = tl.arange(0, CHUNK)
    dim, state = tl.arange(0, BLOCK_P), tl.arange(0, BLOCK_N)
    in_dim = dim < HEAD_DIM
    target_steps, source_steps = chunk * CHUNK + target, chunk * CHUNK + source
    in_target, in_source = target_steps < length, source_steps < length
    target_rows, source_rows = batch * length + target_steps, batch * length + source_steps
    sequence = (batch * heads + head) * (chunks * CHUNK) + chunk * CHUNK
    cumsum_target = tl.load(cumsum_ptr + sequence + target)

    c = tl.load(
        c_ptr + target_rows[:, None] * stride_c_row + group * stride_c_group + state[None, :],
        mask=in_target[:, None] & (state < STATE)[None, :],
        other=0.0,
    )
    entering = tl.load(
        states_ptr
        + ((batch * chunks + chunk) * heads + head) * HEAD_DIM * STATE
        + dim[:, None] * STATE
        + state[None, :],
        mask=in_dim[:, None] & (state < STATE)[None, :],
        other=0.0,
    ).to(c.dtype)
    y = tl.dot(c, tl.trans(entering)) * tl.exp(cumsum_target)[:, None]

    cb = tl.load(
        cb_ptr
        + ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK
        + target[:, None] * CHUNK
        + source[None, :]
    )
    table = ((batch * heads + head) * chunks + chunk) * (CHUNK // GROUP) * (CHUNK // GROUP)
    decay = _target_decays(
        into_ptr + sequence, out_of_ptr + sequence, between_ptr + table, within_ptr + sequence * GROUP,
        row_block * ROWS, ROWS, CHUNK, CHUNK, GROUP,
    )  # fmt: skip
    weights = cb * decay * tl.load(dt_ptr + sequence + source)[None, :]
    x_source = tl.load(
        x_ptr + source_rows[:, None] * stride_x_row + head * stride_x_head + dim[None, :],
        mask=in_source[:, None] & in_dim[None, :],
        other=0.0,
    )
    y += tl.dot(weights.to(x_source.dtype), x_source)
    if HAS_D:
        x_target = tl.load(
            x_ptr + target_rows[:, None] * stride_x_row + head * stride_x_head + dim[None, :],
            mask=in_target[:, None] & in_dim[None, :],
            other=0.0,
        )
        y += tl.load(d_ptr + head).to(tl.float32) * x_target.to(tl.float32)
    tl.store(
        y_ptr + target_rows[:, None] * (heads * HEAD_DIM) + head * HEAD_DIM + dim[None, :],
        y.to(y_ptr.dtype.element_ty),
        mask=in_target[:, None] & in_dim[None, :],
    )


@triton.jit(do_not_specialize=["length", "chunks"])
def _entering_state_bwd_kernel(
    dy_ptr,
    c_ptr,
    cumsum_ptr,
    dstates_ptr,
    length,
    chunks,
    heads,
    stride_c_row,
    stride_c_group,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """The gradient a chunk's own outputs give the state entering it: ``Σ_t exp(cs_t)·dy_t ⊗ C_t``."""
    head, chunk, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    group = head // HEADS_PER_GROUP
    local = tl.arange(0, CHUNK)
    steps = chunk * CHUNK + local
    rows = batch * length + steps
    in_seq = steps < length
    dim, state = tl.arange(0, BLOCK_P), tl.arange(0, BLOCK_N)
    sequence = (batch * heads + head) * (chunks * CHUNK) + chunk * CHUNK
    dy = tl.load(
        dy_ptr + rows[:, None] * (heads * HEAD_DIM) + head * HEAD_DIM + dim[None, :],
        mask=in_seq[:, None] & (dim < HEAD_DIM)[None, :],
        other=0.0,
    )
    c = tl.load(
        c_ptr + rows[:, None] * stride_c_row + group * stride_c_group + state[None, :],
        mask=in_seq[:, None] & (state < STATE)[None, :],
        other=0.0,
    )
    scaled = (dy.to(tl.float32) * tl.exp(tl.load(cumsum_ptr + sequence + local))[:, None]).to(c.dtype)
    gradient = tl.dot(tl.trans(scaled), c)
    out = ((batch * chunks + chunk) * heads + head) * HEAD_DIM * STATE + dim[:, None] * STATE + state[None, :]
    tl.store(dstates_ptr + out, gradient, mask=(dim < HEAD_DIM)[:, None] & (state < STATE)[None, :])


@triton.jit(do_not_specialize=["chunks"])
def _state_passing_bwd_kernel(
    dstates_ptr,
    states_ptr,
    cumsum_ptr,
    dfinal_ptr,
    dinitial_ptr,
    dlast_ptr,
    chunks,
    heads,
    CHUNK: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DFINAL: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
):
    """In place, last chunk first: each chunk's entering-state gradient becomes the gradient of the state it adds, and
    ``cs_last`` takes its share per block of state elements."""
    block, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    blocks = tl.num_programs(0)
    elements = block * BLOCK + tl.arange(0, BLOCK)
    in_size = elements < SIZE
    sequence = batch * heads + head
    first = (batch * chunks * heads + head) * SIZE + elements
    stride = heads * SIZE
    lasts = cumsum_ptr + sequence * (chunks * CHUNK) + CHUNK - 1
    if HAS_DFINAL:
        running = tl.load(dfinal_ptr + sequence * SIZE + elements, mask=in_size, other=0.0).to(tl.float32)
    else:
        running = tl.zeros((BLOCK,), dtype=tl.float32)
    offset = first + (chunks - 1).to(tl.int64) * stride
    own = tl.load(dstates_ptr + offset, mask=in_size, other=0.0)
    entering = tl.load(states_ptr + offset, mask=in_size, other=0.0).to(tl.float32)
    last = tl.load(lasts + (chunks - 1) * CHUNK)
    for step in range(0, chunks):
        chunk = chunks - 1 - step
        behind = tl.maximum(chunk - 1, 0).to(tl.int64)
        next_own = tl.load(dstates_ptr + first + behind * stride, mask=in_size, other=0.0)
        next_entering = tl.load(states_ptr + first + behind * stride, mask=in_size, other=0.0).to(tl.float32)
        next_last = tl.load(lasts + behind * CHUNK)
        decay = tl.exp(last)
        tl.store(dstates_ptr + first + chunk.to(tl.int64) * stride, running, mask=in_size)
        tl.store(dlast_ptr + (sequence * chunks + chunk) * blocks + block, tl.sum(running * entering) * decay)
        running = own + decay * running
        own, entering, last = next_own, next_entering, next_last
    if HAS_INITIAL:
        tl.store(dinitial_ptr + sequence * SIZE + elements, running, mask=in_size)


@triton.jit(do_not_specialize=["length", "chunks"])
def _dx_bwd_kernel(
    x_ptr,
    b_ptr,
    dy_ptr,
    cb_ptr,
    dstates_ptr,
    dt_ptr,
    to_end_ptr,
    into_ptr,
    out_of_ptr,
    between_ptr,
    within_ptr,
    d_ptr,
    dx_ptr,
    ddt_ptr,
    dstate_cumsum_ptr,
    dd_ptr,
    length,
    chunks,
    heads,
    groups,
    stride_x_row,
    stride_x_head,
    stride_b_row,
    stride_b_group,
    stride_dx_row,
    HAS_D: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    GROUP: tl.constexpr,
):
    """For ``ROWS`` source rows: ``dx``, the time step's gradient through ``dt·x``, the share of the chunk-state term
    in the decays (``w_s``), and this tile's part of ``dD``."""
    head, tile, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    tiles = CHUNK // ROWS
    chunk, row_block = tile // tiles, tile % tiles
    group = head // HEADS_PER_GROUP
    source = row_block * ROWS + tl.arange(0, ROWS)
    target = tl.arange(0, CHUNK)
    dim, state = tl.arange(0, BLOCK_P), tl.arange(0, BLOCK_N)
    in_dim = dim < HEAD_DIM
    source_steps, target_steps = chunk * CHUNK + source, chunk * CHUNK + target
    in_source, in_target = source_steps < length, target_steps < length
    source_rows, target_rows = batch * length + source_steps, batch * length + target_steps
    sequence = (batch * heads + head) * (chunks * CHUNK) + chunk * CHUNK
    dt_source = tl.load(dt_ptr + sequence + source)

    cb_t = tl.load(
        cb_ptr
        + ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK
        + target[None, :] * CHUNK
        + source[:, None]
    )
    table = ((batch * heads + head) * chunks + chunk) * (CHUNK // GROUP) * (CHUNK // GROUP)
    weights_t = cb_t * _source_decays(
        into_ptr + sequence, out_of_ptr + sequence, between_ptr + table, within_ptr + sequence * GROUP,
        row_block * ROWS, ROWS, CHUNK, GROUP,
    )  # fmt: skip
    dy_target = tl.load(
        dy_ptr + target_rows[:, None] * (heads * HEAD_DIM) + head * HEAD_DIM + dim[None, :],
        mask=in_target[:, None] & in_dim[None, :],
        other=0.0,
    )
    dxdt = tl.dot(weights_t.to(dy_target.dtype), dy_target)

    b = tl.load(
        b_ptr + source_rows[:, None] * stride_b_row + group * stride_b_group + state[None, :],
        mask=in_source[:, None] & (state < STATE)[None, :],
        other=0.0,
    )
    # The decay to the chunk's end scales B before the dot, as the chunk state's does x: applied to the dot's result,
    # its load waits out a memory round trip after the dot on Blackwell (dx 1.3x slower at 8,192 tokens).
    b = (b.to(tl.float32) * tl.load(to_end_ptr + sequence + source)[:, None]).to(b.dtype)
    dadded = tl.load(
        dstates_ptr
        + ((batch * chunks + chunk) * heads + head) * HEAD_DIM * STATE
        + dim[:, None] * STATE
        + state[None, :],
        mask=in_dim[:, None] & (state < STATE)[None, :],
        other=0.0,
    ).to(b.dtype)
    through_state = tl.dot(b, tl.trans(dadded))
    dxdt += through_state

    x = tl.load(
        x_ptr + source_rows[:, None] * stride_x_row + head * stride_x_head + dim[None, :],
        mask=in_source[:, None] & in_dim[None, :],
        other=0.0,
    ).to(tl.float32)
    dx = dxdt * dt_source[:, None]
    if HAS_D:
        dy_source = tl.load(
            dy_ptr + source_rows[:, None] * (heads * HEAD_DIM) + head * HEAD_DIM + dim[None, :],
            mask=in_source[:, None] & in_dim[None, :],
            other=0.0,
        ).to(tl.float32)
        dx += tl.load(d_ptr + head).to(tl.float32) * dy_source
        tl.store(dd_ptr + ((batch * chunks + chunk) * tiles + row_block) * heads + head, tl.sum(dy_source * x))
    tl.store(
        dx_ptr + source_rows[:, None] * stride_dx_row + head * HEAD_DIM + dim[None, :],
        dx.to(dx_ptr.dtype.element_ty),
        mask=in_source[:, None] & in_dim[None, :],
    )
    tl.store(ddt_ptr + sequence + source, tl.sum(dxdt * x, axis=1))
    tl.store(dstate_cumsum_ptr + sequence + source, tl.sum(through_state * x, axis=1) * dt_source)


@triton.jit(do_not_specialize=["length", "chunks"])
def _dcb_bwd_kernel(
    x_ptr,
    dy_ptr,
    cb_ptr,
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
    stride_x_row,
    stride_x_head,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_P: tl.constexpr,
    ROWS: tl.constexpr,
    FIRST_BLOCK: tl.constexpr,
    BAND_BLOCKS: tl.constexpr,
    SOURCES: tl.constexpr,
    GROUP: tl.constexpr,
):
    """For ``ROWS`` target rows of a chunk and group, in row blocks ``FIRST_BLOCK + [0, BAND_BLOCKS)`` whose sources
    all lie in the chunk's first ``SOURCES``: ``dCB`` summed over the group's heads (zero past those sources), and per
    head the intra-chunk term of ``d(A·dt)_k = Σ_{t≥k} Σ_{s<k} dM_ts·M_ts`` for the steps through the last row,
    summed over the rectangle by an exclusive scan of each row: a difference of row and column sums, or an inclusive
    scan less its own term, cancels in fp32 wherever one term dominates the ones before it, as the next source does
    under strong decay."""
    group, tile, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    chunk, row_block = tile // BAND_BLOCKS, FIRST_BLOCK + tile % BAND_BLOCKS
    target = row_block * ROWS + tl.arange(0, ROWS)
    source = tl.arange(0, SOURCES)
    dim = tl.arange(0, BLOCK_P)
    in_dim = dim < HEAD_DIM
    target_steps, source_steps = chunk * CHUNK + target, chunk * CHUNK + source
    in_target, in_source = target_steps < length, source_steps < length
    target_rows, source_rows = batch * length + target_steps, batch * length + source_steps
    causal = target[:, None] >= source[None, :]
    cb_offset = ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK + target[:, None] * CHUNK + source[None, :]
    cb = tl.load(cb_ptr + cb_offset)
    dcb = tl.zeros((ROWS, SOURCES), dtype=tl.float32)
    padded = chunks * CHUNK
    plane = row_block * (tl.num_programs(2).to(tl.int64) * heads * padded)
    for member in range(0, HEADS_PER_GROUP):
        head = group * HEADS_PER_GROUP + member
        sequence = (batch * heads + head) * padded + chunk * CHUNK
        dt_source = tl.load(dt_ptr + sequence + source)
        dy = tl.load(
            dy_ptr + target_rows[:, None] * (heads * HEAD_DIM) + head * HEAD_DIM + dim[None, :],
            mask=in_target[:, None] & in_dim[None, :],
            other=0.0,
        )
        x = tl.load(
            x_ptr + source_rows[:, None] * stride_x_row + head * stride_x_head + dim[None, :],
            mask=in_source[:, None] & in_dim[None, :],
            other=0.0,
        )
        table = ((batch * heads + head) * chunks + chunk) * (CHUNK // GROUP) * (CHUNK // GROUP)
        decay = _target_decays(
            into_ptr + sequence, out_of_ptr + sequence, between_ptr + table, within_ptr + sequence * GROUP,
            row_block * ROWS, ROWS, SOURCES, CHUNK, GROUP,
        )  # fmt: skip
        dweights = tl.dot(dy, tl.trans(x.to(dy.dtype))) * decay * dt_source[None, :]
        dcb += dweights
        product = dweights * cb
        preceding, _ = tl.associative_scan((tl.zeros_like(product), product), 1, _exclusive_sum)
        tl.store(dintra_ptr + plane + sequence + source, tl.sum(tl.where(causal, preceding, 0.0), axis=0))
    tl.store(dcb_ptr + cb_offset, dcb)
    if SOURCES < CHUNK:
        rest = tl.arange(0, CHUNK)
        rows_offset = ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK + target * CHUNK
        tl.store(
            dcb_ptr + rows_offset[:, None] + rest[None, :],
            tl.zeros((ROWS, CHUNK), dtype=tl.float32),
            mask=(rest >= SOURCES)[None, :],
        )


@triton.jit(do_not_specialize=["length", "chunks"])
def _dc_bwd_kernel(
    c_ptr,
    b_ptr,
    dy_ptr,
    dcb_ptr,
    states_ptr,
    cumsum_ptr,
    dc_ptr,
    dout_cumsum_ptr,
    length,
    chunks,
    heads,
    groups,
    stride_c_row,
    stride_c_group,
    stride_b_row,
    stride_b_group,
    stride_dc_row,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
):
    """For ``ROWS`` rows: ``dC = dCB·B + Σ_h exp(cs_t)·dy_t·H_c``, and per head the gradient of ``cs_t`` through the
    entering state's output, ``exp(cs_t)·dy_t·(H_c·C_t)``."""
    group, tile, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    tiles = CHUNK // ROWS
    chunk, row_block = tile // tiles, tile % tiles
    target = row_block * ROWS + tl.arange(0, ROWS)
    source = tl.arange(0, CHUNK)
    dim, state = tl.arange(0, BLOCK_P), tl.arange(0, BLOCK_N)
    in_dim, in_state = dim < HEAD_DIM, state < STATE
    target_steps, source_steps = chunk * CHUNK + target, chunk * CHUNK + source
    in_target, in_source = target_steps < length, source_steps < length
    target_rows, source_rows = batch * length + target_steps, batch * length + source_steps
    dcb = tl.load(
        dcb_ptr
        + ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK
        + target[:, None] * CHUNK
        + source[None, :]
    )
    b = tl.load(
        b_ptr + source_rows[:, None] * stride_b_row + group * stride_b_group + state[None, :],
        mask=in_source[:, None] & in_state[None, :],
        other=0.0,
    )
    dc = tl.dot(dcb.to(b.dtype), b)
    c = tl.load(
        c_ptr + target_rows[:, None] * stride_c_row + group * stride_c_group + state[None, :],
        mask=in_target[:, None] & in_state[None, :],
        other=0.0,
    ).to(tl.float32)
    padded = chunks * CHUNK
    for member in range(0, HEADS_PER_GROUP):
        head = group * HEADS_PER_GROUP + member
        sequence = (batch * heads + head) * padded + chunk * CHUNK
        dy = tl.load(
            dy_ptr + target_rows[:, None] * (heads * HEAD_DIM) + head * HEAD_DIM + dim[None, :],
            mask=in_target[:, None] & in_dim[None, :],
            other=0.0,
        )
        entering = tl.load(
            states_ptr
            + ((batch * chunks + chunk) * heads + head) * HEAD_DIM * STATE
            + dim[:, None] * STATE
            + state[None, :],
            mask=in_dim[:, None] & in_state[None, :],
            other=0.0,
        ).to(dy.dtype)
        through_state = tl.dot(dy, entering) * tl.exp(tl.load(cumsum_ptr + sequence + target))[:, None]
        dc += through_state
        tl.store(dout_cumsum_ptr + sequence + target, tl.sum(through_state * c, axis=1))
    tl.store(
        dc_ptr + target_rows[:, None] * stride_dc_row + group * STATE + state[None, :],
        dc.to(dc_ptr.dtype.element_ty),
        mask=in_target[:, None] & in_state[None, :],
    )


@triton.jit(do_not_specialize=["length", "chunks"])
def _db_bwd_kernel(
    x_ptr,
    c_ptr,
    dcb_ptr,
    dstates_ptr,
    state_scale_ptr,
    db_ptr,
    length,
    chunks,
    heads,
    groups,
    stride_x_row,
    stride_x_head,
    stride_c_row,
    stride_c_group,
    stride_db_row,
    HEADS_PER_GROUP: tl.constexpr,
    CHUNK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
):
    """For ``ROWS`` source rows: ``dB = dCBᵀ·C + Σ_h exp(Σ_{k>s} A·dt_k)·dt_s·x_s·dS_c``."""
    group, tile, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    tiles = CHUNK // ROWS
    chunk, row_block = tile // tiles, tile % tiles
    source = row_block * ROWS + tl.arange(0, ROWS)
    target = tl.arange(0, CHUNK)
    dim, state = tl.arange(0, BLOCK_P), tl.arange(0, BLOCK_N)
    in_dim, in_state = dim < HEAD_DIM, state < STATE
    source_steps, target_steps = chunk * CHUNK + source, chunk * CHUNK + target
    in_source, in_target = source_steps < length, target_steps < length
    source_rows, target_rows = batch * length + source_steps, batch * length + target_steps
    dcb_t = tl.load(
        dcb_ptr
        + ((batch * chunks + chunk) * groups + group) * CHUNK * CHUNK
        + target[None, :] * CHUNK
        + source[:, None]
    )
    c = tl.load(
        c_ptr + target_rows[:, None] * stride_c_row + group * stride_c_group + state[None, :],
        mask=in_target[:, None] & in_state[None, :],
        other=0.0,
    )
    db = tl.dot(dcb_t.to(c.dtype), c)
    padded = chunks * CHUNK
    for member in range(0, HEADS_PER_GROUP):
        head = group * HEADS_PER_GROUP + member
        sequence = (batch * heads + head) * padded + chunk * CHUNK
        scale = tl.load(state_scale_ptr + sequence + source)
        x = tl.load(
            x_ptr + source_rows[:, None] * stride_x_row + head * stride_x_head + dim[None, :],
            mask=in_source[:, None] & in_dim[None, :],
            other=0.0,
        )
        dadded = tl.load(
            dstates_ptr
            + ((batch * chunks + chunk) * heads + head) * HEAD_DIM * STATE
            + dim[:, None] * STATE
            + state[None, :],
            mask=in_dim[:, None] & in_state[None, :],
            other=0.0,
        ).to(x.dtype)
        db += tl.dot(x, dadded) * scale[:, None]
    tl.store(
        db_ptr + source_rows[:, None] * stride_db_row + group * STATE + state[None, :],
        db.to(db_ptr.dtype.element_ty),
        mask=in_source[:, None] & in_state[None, :],
    )


@triton.jit(do_not_specialize=["length", "chunks"])
def _time_step_bwd_kernel(
    dt_raw_ptr,
    dt_bias_ptr,
    a_ptr,
    dt_ptr,
    ddt_x_ptr,
    dstate_cumsum_ptr,
    dout_cumsum_ptr,
    dintra_ptr,
    dlast_ptr,
    ddt_raw_ptr,
    da_ptr,
    dbias_ptr,
    length,
    chunks,
    heads,
    stride_dt_row,
    stride_ddt_row,
    dt_min,
    dt_max,
    HAS_BIAS: tl.constexpr,
    SOFTPLUS: tl.constexpr,
    LOG_A: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROW_TILES: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    STRICT: tl.constexpr,
):
    """Gathers ``d(A·dt)`` per step, each term summed where its decays depend on the step, then the raw time step's
    gradient through the clamp and softplus, and this chunk's parts of ``dA`` (of ``dA_log = dA·A`` where ``LOG_A``)
    and ``d dt_bias``. ``STRICT`` reads the intra-chunk term as the ``ROW_TILES`` planes of the strict-sum identity,
    whose sums over the earlier steps it is."""
    chunk, batch, head_block = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2)
    local = tl.arange(0, CHUNK)
    steps = chunk * CHUNK + local
    heads_ = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    in_seq, in_head = steps < length, heads_ < heads
    padded = chunks * CHUNK
    offset = (batch * heads + heads_[None, :]) * padded + steps[:, None]
    plane = tl.num_programs(1).to(tl.int64) * heads * padded
    mask = in_head[None, :]
    dcumsum = tl.zeros((CHUNK, BLOCK_H), dtype=tl.float32)
    if STRICT:
        # One step behind, as the sums run over the earlier steps; zero where the step's own decay underflows.
        for row_tile in range(0, ROW_TILES):
            dcumsum += tl.load(dintra_ptr + row_tile * plane + offset - 1, mask=mask & (local[:, None] > 0), other=0.0)
        rate = _decay_rate(tl.load(a_ptr + heads_, mask=in_head, other=0.0), LOG_A)[None, :]
        increment = tl.load(dt_ptr + offset, mask=mask, other=0.0) * rate
        dcumsum = tl.where(increment < _DECAY_UNDERFLOW, 0.0, tl.cumsum(dcumsum, axis=0))
    else:
        # A tile of target rows adds to steps up to its last row only, and its plane holds nothing past them.
        for row_tile in range(0, ROW_TILES):
            within = mask & (local < (row_tile + 1) * TILE_ROWS)[:, None]
            dcumsum += tl.load(dintra_ptr + row_tile * plane + offset, mask=within, other=0.0)
    dout = tl.load(dout_cumsum_ptr + offset, mask=mask, other=0.0)
    # Each step's chunk-state share sums over the steps before it, read one step behind rather than subtracted.
    dstate_before = tl.load(dstate_cumsum_ptr + offset - 1, mask=mask & (local[:, None] > 0), other=0.0)
    dcumsum += tl.cumsum(dout, axis=0, reverse=True) + tl.cumsum(dstate_before, axis=0)
    last = (batch * heads + heads_) * chunks + chunk
    dcumsum += tl.load(dlast_ptr + last, mask=in_head, other=0.0)[None, :]
    dt = tl.load(dt_ptr + offset, mask=mask, other=0.0)
    a = _decay_rate(tl.load(a_ptr + heads_, mask=in_head, other=0.0), LOG_A)
    ddt = tl.load(ddt_x_ptr + offset, mask=mask, other=0.0) + a[None, :] * dcumsum
    ddt = tl.where(in_seq[:, None], ddt, 0.0)
    out = (batch * chunks + chunk) * heads + heads_
    da = tl.sum(dt * dcumsum, axis=0)
    if LOG_A:
        da *= a
    tl.store(da_ptr + out, da, mask=in_head)
    rows = batch * length + steps
    raw_mask = in_seq[:, None] & in_head[None, :]
    raw = tl.load(dt_raw_ptr + rows[:, None] * stride_dt_row + heads_[None, :], mask=raw_mask, other=0.0)
    raw = raw.to(tl.float32)
    if HAS_BIAS:
        raw += tl.load(dt_bias_ptr + heads_, mask=in_head, other=0.0).to(tl.float32)[None, :]
    unclamped = raw
    if SOFTPLUS:
        unclamped = _softplus(raw)
        ddt *= tl.sigmoid(raw)
    ddt = tl.where((unclamped >= dt_min) & (unclamped <= dt_max), ddt, 0.0)
    tl.store(
        ddt_raw_ptr + rows[:, None] * stride_ddt_row + heads_[None, :],
        ddt.to(ddt_raw_ptr.dtype.element_ty),
        mask=raw_mask,
    )
    tl.store(dbias_ptr + out, tl.sum(ddt, axis=0), mask=in_head)


@triton.jit
def _row_sum(src_ptr, rows, split, heads, WARPS: tl.constexpr, BLOCK_H: tl.constexpr, UNROLL: tl.constexpr):
    """Each head's sum over the rows of a contiguous fp32 ``[rows, heads]``, added as torch's CUDA sum adds them: each
    of ``split`` warps (1 or ``WARPS``) takes every ``split``-th row into four sums begun at +0 in turn and adds them in
    order, then each warp in the first half adds its partner's, halving to one."""
    warp = tl.arange(0, WARPS)[:, None]
    head = tl.arange(0, BLOCK_H)[None, :]
    lanes = (warp < split) & (head < heads)
    sum0 = tl.zeros((WARPS, BLOCK_H), dtype=tl.float32)
    sum1, sum2, sum3 = sum0, sum0, sum0
    # A masked row adds +0, which leaves a sum begun at +0 as it is.
    for start in range(0, rows, 4 * UNROLL * split):
        for turn in tl.static_range(4 * UNROLL):
            row = start + turn * split + warp
            part = tl.load(src_ptr + row * heads + head, mask=lanes & (row < rows), other=0.0)
            if turn % 4 == 0:
                sum0 += part
            elif turn % 4 == 1:
                sum1 += part
            elif turn % 4 == 2:
                sum2 += part
            else:
                sum3 += part
    total = ((sum0 + sum1) + sum2) + sum3
    for level in tl.static_range(7):
        if WARPS >> level > 1:
            total = tl.sum(tl.reshape(total, (2, WARPS >> (level + 1), BLOCK_H)), axis=0)
    return tl.reshape(total, (BLOCK_H,))


@triton.jit(do_not_specialize=["rows", "rows_d", "split", "split_d"])
def _head_sums_kernel(
    da_ptr,
    dbias_ptr,
    dd_ptr,
    dA_ptr,
    ddt_bias_ptr,
    dD_ptr,
    rows,
    rows_d,
    split,
    split_d,
    heads,
    HAS_BIAS: tl.constexpr,
    HAS_D: tl.constexpr,
    WARPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """``dA``, ``d dt_bias`` and ``dD`` in their parameters' dtypes from their parts, one program each."""
    which = tl.program_id(0)
    head = tl.arange(0, BLOCK_H)
    if which == 0:
        total = _row_sum(da_ptr, rows, split, heads, WARPS, BLOCK_H, UNROLL)
        tl.store(dA_ptr + head, total.to(dA_ptr.dtype.element_ty), mask=head < heads)
    elif which == 1:
        if HAS_BIAS:
            total = _row_sum(dbias_ptr, rows, split, heads, WARPS, BLOCK_H, UNROLL)
            tl.store(ddt_bias_ptr + head, total.to(ddt_bias_ptr.dtype.element_ty), mask=head < heads)
    elif HAS_D:
        total = _row_sum(dd_ptr, rows_d, split_d, heads, WARPS, BLOCK_H, UNROLL)
        tl.store(dD_ptr + head, total.to(dD_ptr.dtype.element_ty), mask=head < heads)


def _last_pow2(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def _row_sum_split(rows: int, heads: int) -> int | None:
    """The warps torch's CUDA sum of a contiguous fp32 ``[rows, heads]`` over its rows, from a 16-byte aligned start,
    splits each head's rows across, as its ``setReduceConfig`` picks them at four heads per thread and 128 threads: 1
    where one thread adds them all; None where it would split them across blocks too, or heads are not a multiple of
    four, which takes fewer heads per thread: orders :func:`_row_sum` does not follow."""
    if heads % 4:
        return None
    lanes = min(_last_pow2(heads // 4), 32)
    warps = min(_last_pow2(rows) if rows < 128 else 128, 128 // lanes)
    if rows < min(warps * 16, 256):
        return 1
    return warps if triton.cdiv(rows, warps) < 256 else None


def _head_gradients(
    da: torch.Tensor,
    dd: torch.Tensor | None,
    dbias: torch.Tensor,
    A: torch.Tensor,
    D: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """The gradients of ``A``, ``D`` and ``dt_bias`` in their dtypes from the parts the backward stores per chunk, and
    per row tile for ``D``: one launch where torch's sums and casts take six, with torch's bits, as each head adds its
    parts in the order torch's sum does. Torch's sum takes the parts where its order is not that one."""
    heads = da.shape[-1]
    rows, rows_d = da.numel() // heads, 1 if dd is None else dd.numel() // heads
    split, split_d = _row_sum_split(rows, heads), _row_sum_split(rows_d, heads)
    aligned = all(part.data_ptr() % 16 == 0 for part in (da, dbias, dd) if part is not None)
    if split is None or split_d is None or not aligned:
        return (
            da.sum((0, 1)).to(A.dtype),
            None if D is None else dd.sum((0, 1, 2)).to(D.dtype),
            None if dt_bias is None else dbias.sum((0, 1)).to(dt_bias.dtype),
        )
    dA = torch.empty(heads, device=da.device, dtype=A.dtype)
    dD = None if D is None else torch.empty(heads, device=da.device, dtype=D.dtype)
    ddt_bias = None if dt_bias is None else torch.empty(heads, device=da.device, dtype=dt_bias.dtype)
    _head_sums_kernel[(3,)](
        da, dbias, dd, dA, ddt_bias, dD, rows, rows_d, split, split_d, heads, HAS_BIAS=dt_bias is not None,
        HAS_D=D is not None, WARPS=128 // min(_last_pow2(heads // 4), 32), BLOCK_H=triton.next_power_of_2(heads),
        UNROLL=_HEAD_SUM_UNROLL, num_warps=4,
    )  # fmt: skip
    return dA, dD, ddt_bias


def _dcb_bands(chunk: int, rows: int, groups: int, chunk_rows: int) -> tuple[_Band, ...]:
    """The dCB kernel's blocks of ``rows`` target rows grouped by the power-of-two width of the sources through their
    last row, at least :data:`_NARROWEST_BAND`, one launch per band, so the masked part of the chunk is not computed;
    one band over the whole chunk where the narrowest band's grid would hold under :data:`_BANDED_PROGRAMS`."""
    if groups * chunk_rows < _BANDED_PROGRAMS:
        return (_Band(0, chunk // rows, chunk),)
    bands: list[_Band] = []
    for block in range(chunk // rows):
        width = max(triton.next_power_of_2((block + 1) * rows), min(_NARROWEST_BAND, chunk))
        if bands and bands[-1].width == width:
            bands[-1] = bands[-1]._replace(blocks=bands[-1].blocks + 1)
        else:
            bands.append(_Band(block, 1, width))
    return tuple(bands)


def _token_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` itself when its batch and sequence axes merge into one row axis and its last axis is contiguous, as
    every kernel indexes ``batch * length + step``; else a contiguous copy."""
    batch, length = tensor.shape[:2]
    if tensor.stride(-1) == 1 and (batch == 1 or tensor.stride(0) == length * tensor.stride(1)):
        return tensor
    return tensor.contiguous()


def supports_triton_scan(device: torch.device, dtype: torch.dtype, chunk_size: int, head_dim: int, state: int) -> bool:
    """Whether the scan's kernels take a layer: bf16 or fp16 inputs, as its dots take those operands, on a GPU its
    tiles were swept on, and a chunk, head and state those tiles hold."""
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] in _TILES
        and dtype in _DOT_DTYPES
        and chunk_size in _CHUNKS
        and _MIN_DOT <= head_dim <= _MAX_HEAD_DIM
        and _MIN_DOT <= state <= _MAX_STATE
    )


def supports_triton_chunk_scan(hidden_states: torch.Tensor, B: torch.Tensor, chunk_size: int) -> bool:
    """Whether :func:`mamba2_chunk_scan` takes this layer (:func:`supports_triton_scan`, B in the inputs' dtype). C is
    checked against B by the scan."""
    return B.dtype == hidden_states.dtype and supports_triton_scan(
        hidden_states.device, hidden_states.dtype, chunk_size, hidden_states.shape[-1], B.shape[-1]
    )


def chunk_scan_forward(
    x,
    dt_raw,
    A,
    B,
    C,
    D,
    dt_bias,
    initial_states,
    chunk,
    softplus,
    dt_limit,
    output,
    log_a: bool = False,
    discards_saved: bool = False,
    states: ChunkStates | None = None,
    time_states: Callable[[], contextlib.AbstractContextManager] | None = None,
):
    """The scan's kernels on prepared inputs (any row stride, contiguous last axes, batch rows that merge; ``A``, or
    ``A_log`` where ``log_a``, ``D``, ``dt_bias`` and the entering state read in fp32). Returns the output, or ``output``
    itself when given, the fp32 final state and what the backward reads; ``discards_saved``, that no backward reads it,
    leaves out the ``C·Bᵀ`` only the backward would read. ``states``, a pass's on the same inputs, stand in for the
    chunk states this pass would compute; raises where their shapes are not this scan's."""
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, chunk)
    padded = chunks * chunk
    tiles = _TILES[torch.cuda.get_device_capability(x.device)[0]]
    rows = min(tiles.rows, chunk)
    block_p, block_n = triton.next_power_of_2(head_dim), triton.next_power_of_2(state)
    heads_per_group = heads // groups
    fp32 = {"device": x.device, "dtype": torch.float32}
    dt = torch.empty(batch, heads, padded, **fp32)
    cumsum, to_end, state_scale, into, out_of = (torch.empty_like(dt) for _ in range(5))
    blocks = chunk // _DECAY_GROUP
    across = torch.empty(batch, heads, chunks, blocks, blocks, **fp32)
    within = torch.empty(batch, heads, padded, _DECAY_GROUP, **fp32)
    if uses_gluon_time_step(dt_raw, chunk):
        store_time_step_tables(
            dt_raw, dt_bias, A, (dt, cumsum, to_end, state_scale, into, out_of), across, within, dt_limit, softplus,
            log_a,
        )  # fmt: skip
    else:
        block_h = min(_TIME_STEP_FWD_HEADS, triton.next_power_of_2(heads))
        _time_step_fwd_kernel[(chunks, batch, triton.cdiv(heads, block_h))](
            dt_raw, dt_bias, A, dt, cumsum, to_end, state_scale, into, out_of, across, within, length, chunks, heads,
            dt_raw.stride(1), float(dt_limit[0]), float(dt_limit[1]), HAS_BIAS=dt_bias is not None, SOFTPLUS=softplus,
            LOG_A=log_a, CHUNK=chunk, GROUP=_DECAY_GROUP, BLOCK_H=block_h, num_warps=4,
        )  # fmt: skip
    if states is not None:
        expected = ((batch, chunks, heads, head_dim, state), (batch, heads, head_dim, state))
        if (tuple(states.entering.shape), tuple(states.final.shape)) != expected:
            raise ValueError(
                f"The Mamba-2 scan was handed chunk states of shapes {tuple(states.entering.shape)} and "
                f"{tuple(states.final.shape)}, not {expected[0]} and {expected[1]}: hand back only a pass's own states "
                "for the same inputs."
            )
        states, final = states
    else:
        # ``time_states``: a recompute's timer around the chunk states it rebuilds (a keep's ``timed``), so a plan
        # prices holding them by what computing them costs.
        with time_states() if time_states is not None else contextlib.nullcontext():
            if uses_state_walk(x, B):
                states, final = walk_chunk_states(x, B, state_scale, cumsum, initial_states, chunk)
            else:
                states = torch.empty(batch, chunks, heads, head_dim, state, **fp32)
                _chunk_state_fwd_kernel[(heads, chunks, batch)](
                    x, B, state_scale, states, length, chunks, heads, x.stride(1), x.stride(2), B.stride(1),
                    B.stride(2), HEADS_PER_GROUP=heads_per_group, CHUNK=chunk, HEAD_DIM=head_dim, STATE=state,
                    BLOCK_P=block_p, BLOCK_N=block_n, num_warps=tiles.warps, num_stages=1,
                )  # fmt: skip
                final = torch.empty(batch, heads, head_dim, state, **fp32)
                size = head_dim * state
                _state_passing_fwd_kernel[(triton.cdiv(size, tiles.passing_block), heads, batch)](
                    states, cumsum, initial_states, final, chunks, heads, CHUNK=chunk, SIZE=size,
                    BLOCK=tiles.passing_block, HAS_INITIAL=initial_states is not None, num_warps=tiles.passing_warps,
                    num_stages=1,
                )  # fmt: skip
    group_forward = output is None and uses_chunk_group_states(x, B, chunk, states)
    # The Triton output, dx and dCB kernels read C·Bᵀ; the group forward and the fused backward compute their own.
    output_reads_cb = output is None and not group_forward
    backward_reads_cb = not (discards_saved or uses_chunk_group(x, B, chunk))
    cb = None
    if output_reads_cb or backward_reads_cb:
        cb = torch.empty(batch, chunks, groups, chunk, chunk, **fp32)
        _cb_fwd_kernel[(groups, chunks, batch)](
            C, B, cb, length, chunks, groups, C.stride(1), C.stride(2), B.stride(1), B.stride(2), CHUNK=chunk,
            STATE=state, BLOCK_N=block_n, num_warps=tiles.warps, num_stages=1,
        )  # fmt: skip
    saved = SavedChunkScan(
        dt, cumsum, to_end, state_scale, into, out_of, across, within, cb if backward_reads_cb else None, states
    )
    if output is not None:
        return output, final, saved
    if group_forward:
        return persistent_chunk_out(x, B, C, states, dt, cumsum, into, out_of, across, within, D), final, saved
    y = torch.empty(batch, length, heads, head_dim, device=x.device, dtype=x.dtype)
    _chunk_out_fwd_kernel[(heads, chunks * (chunk // rows), batch)](
        x, C, cb, states, dt, cumsum, into, out_of, across, within, D, y, length, chunks, heads, groups, x.stride(1),
        x.stride(2), C.stride(1), C.stride(2), HAS_D=D is not None, HEADS_PER_GROUP=heads_per_group, CHUNK=chunk,
        HEAD_DIM=head_dim, STATE=state, BLOCK_P=block_p, BLOCK_N=block_n, ROWS=rows, GROUP=_DECAY_GROUP,
        num_warps=tiles.warps, num_stages=1,
    )  # fmt: skip
    return y, final, saved


def chunk_scan_backward(
    dy,
    dfinal,
    x,
    dt_raw,
    A,
    B,
    C,
    D,
    dt_bias,
    initial_states,
    scan,
    chunk,
    softplus,
    dt_limit,
    gradients=None,
    log_a: bool = False,
):
    """The scan's backward kernels on :func:`chunk_scan_forward`'s inputs and saved state. ``gradients`` takes ``dx``,
    ``ddt``, ``dB`` and ``dC`` in views laid out as the forward's inputs, in place of new tensors. Returns the gradients
    of ``x, dt, A`` (``A_log`` where ``log_a``) ``, B, C, D, dt_bias, initial_states``."""
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, chunk)
    padded = chunks * chunk
    tiles = _TILES[torch.cuda.get_device_capability(x.device)[0]]
    rows = min(tiles.rows, chunk)
    row_tiles = chunk // rows
    dcb_rows = min(tiles.dcb_rows, chunk)
    dcb_tiles = chunk // dcb_rows
    block_p, block_n = triton.next_power_of_2(head_dim), triton.next_power_of_2(state)
    heads_per_group = heads // groups
    size = head_dim * state
    state_blocks = triton.cdiv(size, tiles.passing_block)
    fp32 = {"device": x.device, "dtype": torch.float32}
    dy = dy.contiguous()
    dfinal = None if dfinal is None else dfinal.contiguous()

    walks = uses_state_walk(dy, C)
    # The dC/dB kernel holds each chunk's state gradient and entering state, and takes their dot itself.
    group_backward = uses_chunk_group_states(x, B, chunk, scan.states)
    if walks:
        dstates, dlast, dinitial = walk_state_gradients(
            dy, C, scan.cumsum, scan.states, dfinal, initial_states is not None, chunk, not group_backward
        )
    else:
        dstates = torch.empty(batch, chunks, heads, head_dim, state, **fp32)
        _entering_state_bwd_kernel[(heads, chunks, batch)](
            dy, C, scan.cumsum, dstates, length, chunks, heads, C.stride(1), C.stride(2),
            HEADS_PER_GROUP=heads_per_group, CHUNK=chunk, HEAD_DIM=head_dim, STATE=state, BLOCK_P=block_p,
            BLOCK_N=block_n, num_warps=tiles.warps, num_stages=1,
        )  # fmt: skip
        dlast = torch.empty(batch, heads, chunks, state_blocks, **fp32)
        dinitial = None if initial_states is None else torch.empty(batch, heads, head_dim, state, **fp32)
        _state_passing_bwd_kernel[(state_blocks, heads, batch)](
            dstates, scan.states, scan.cumsum, dfinal, dinitial, dlast, chunks, heads, CHUNK=chunk, SIZE=size,
            BLOCK=tiles.passing_block, HAS_DFINAL=dfinal is not None, HAS_INITIAL=initial_states is not None,
            num_warps=tiles.passing_warps, num_stages=1,
        )  # fmt: skip

    if gradients is None:
        gradients = ScanGradients(
            torch.empty(batch, length, heads, head_dim, device=x.device, dtype=x.dtype),
            torch.empty(batch, length, heads, device=x.device, dtype=dt_raw.dtype),
            torch.empty(batch, length, groups, state, device=x.device, dtype=B.dtype),
            torch.empty(batch, length, groups, state, device=x.device, dtype=C.dtype),
        )
    dx, ddt_raw, dB, dC = gradients
    decays = (scan.into_block, scan.out_of_block, scan.across_blocks, scan.within_block)
    # The gradient walk stores the state gradients in dy's dtype, which autograd makes y's and so x's.
    strict = False
    if walks and uses_chunk_group(x, B, chunk):
        strict = _STRICT_SUM and heads_per_group > 1
        ddt_x, dstate_cumsum, dd, dcb, dintra = group_dx_dcb(
            x, B, C, dy, dstates, scan.dt, scan.to_end, *decays, D, dx, strict
        )
    else:
        if scan.cb is None:
            raise RuntimeError(
                "The Mamba-2 scan's backward needs the forward's C·Bᵀ, which a forward that ran with "
                "discards_saved=True, or one expecting the fused backward, leaves out: pass discards_saved=True only "
                "where no backward runs through that pass's graph, and turn the Gluon kernels off "
                "(disable_gluon_kernels) only before a forward, never between it and its backward."
            )
        ddt_x = torch.empty(batch, heads, padded, **fp32)
        dstate_cumsum = torch.empty_like(ddt_x)
        dd = torch.empty(batch, chunks, row_tiles, heads, **fp32) if D is not None else None
        _dx_bwd_kernel[(heads, chunks * row_tiles, batch)](
            x, B, dy, scan.cb, dstates, scan.dt, scan.to_end, *decays, D, dx, ddt_x, dstate_cumsum, dd, length,
            chunks, heads, groups, x.stride(1), x.stride(2), B.stride(1), B.stride(2), dx.stride(1),
            HAS_D=D is not None, HEADS_PER_GROUP=heads_per_group, CHUNK=chunk, HEAD_DIM=head_dim, STATE=state,
            BLOCK_P=block_p, BLOCK_N=block_n, ROWS=rows, GROUP=_DECAY_GROUP, num_warps=tiles.dx_warps, num_stages=1,
        )  # fmt: skip
        dcb = torch.empty_like(scan.cb)
        dintra = torch.empty(dcb_tiles, batch, heads, padded, **fp32)
        for band in _dcb_bands(chunk, dcb_rows, groups, batch * chunks):
            _dcb_bwd_kernel[(groups, chunks * band.blocks, batch)](
                x, dy, scan.cb, scan.dt, *decays, dcb, dintra, length, chunks, heads, groups, x.stride(1),
                x.stride(2), HEADS_PER_GROUP=heads_per_group, CHUNK=chunk, HEAD_DIM=head_dim, BLOCK_P=block_p,
                ROWS=dcb_rows, FIRST_BLOCK=band.first, BAND_BLOCKS=band.blocks, SOURCES=band.width,
                GROUP=_DECAY_GROUP, num_warps=tiles.dcb_warps, num_stages=1,
            )  # fmt: skip
    if group_backward:
        # The time-step kernel takes the sum of each chunk's parts: one here.
        dlast = torch.empty(batch, heads, chunks, 1, **fp32)
        dout_cumsum = group_dc_db(x, B, C, dy, dcb, scan.states, dstates, scan.cumsum, scan.state_scale, dB, dC, dlast)
    else:
        dout_cumsum = torch.empty_like(ddt_x)
        _dc_bwd_kernel[(groups, chunks * row_tiles, batch)](
            C, B, dy, dcb, scan.states, scan.cumsum, dC, dout_cumsum, length, chunks, heads, groups, C.stride(1),
            C.stride(2), B.stride(1), B.stride(2), dC.stride(1), HEADS_PER_GROUP=heads_per_group, CHUNK=chunk,
            HEAD_DIM=head_dim, STATE=state, BLOCK_P=block_p, BLOCK_N=block_n, ROWS=rows, num_warps=tiles.warps,
            num_stages=1,
        )  # fmt: skip
        _db_bwd_kernel[(groups, chunks * row_tiles, batch)](
            x, C, dcb, dstates, scan.state_scale, dB, length, chunks, heads, groups, x.stride(1), x.stride(2),
            C.stride(1), C.stride(2), dB.stride(1), HEADS_PER_GROUP=heads_per_group, CHUNK=chunk, HEAD_DIM=head_dim,
            STATE=state, BLOCK_P=block_p, BLOCK_N=block_n, ROWS=rows, num_warps=tiles.db_warps, num_stages=1,
        )  # fmt: skip

    da = torch.empty(batch, chunks, heads, **fp32)
    dbias = torch.empty_like(da)
    block_h = min(_TIME_STEP_HEADS, triton.next_power_of_2(heads))
    # One part goes in as its own sum: torch's sum adds it to +0, which turns only -0 into +0, and the kernel adds it to
    # a sum begun at +0, which -0 and +0 leave alike.
    dlast = dlast if dlast.shape[-1] == 1 else dlast.sum(-1)
    _time_step_bwd_kernel[(chunks, batch, triton.cdiv(heads, block_h))](
        dt_raw, dt_bias, A, scan.dt, ddt_x, dstate_cumsum, dout_cumsum, dintra, dlast, ddt_raw, da, dbias,
        length, chunks, heads, dt_raw.stride(1), ddt_raw.stride(1), float(dt_limit[0]), float(dt_limit[1]),
        HAS_BIAS=dt_bias is not None, SOFTPLUS=softplus, LOG_A=log_a, CHUNK=chunk, BLOCK_H=block_h,
        ROW_TILES=dintra.shape[0], TILE_ROWS=chunk // dintra.shape[0], STRICT=strict, num_warps=4,
    )  # fmt: skip
    dA, dD, ddt_bias = _head_gradients(da, dd, dbias, A, D, dt_bias)
    dinitial = None if dinitial is None else dinitial.to(initial_states.dtype)
    return dx, ddt_raw, dA, dB, dC, dD, ddt_bias, dinitial


class _ChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, A, B, C, D, dt_bias, initial_states, output, chunk, softplus, dt_limit, discards_saved):
        y, final, scan = chunk_scan_forward(
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            initial_states,
            chunk,
            softplus,
            dt_limit,
            output,
            discards_saved=discards_saved,
        )
        ctx.save_for_backward(x, dt, A, B, C, D, dt_bias, initial_states, *scan)
        ctx.options = (chunk, softplus, dt_limit)
        ctx.set_materialize_grads(False)
        return y, final

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dfinal):
        x, dt, A, B, C, D, dt_bias, initial_states, *scan = ctx.saved_tensors
        if dy is None:
            dy = torch.zeros_like(x)
        grads = chunk_scan_backward(
            dy, dfinal, x, dt, A, B, C, D, dt_bias, initial_states, SavedChunkScan(*scan), *ctx.options
        )
        return *grads, None, None, None, None, None


def mamba2_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    output: torch.Tensor | None = None,
    discards_saved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mamba-2's chunked scan of ``hidden_states [batch, length, heads, head_dim]`` with time steps ``dt [batch,
    length, heads]``, ``A [heads]``, ``B``/``C [batch, length, groups, state]``, a per-head skip ``D`` and an optional
    entering state ``[batch, heads, head_dim, state]``, as transformers' ``mamba2_chunk_scan`` computes it. Returns the
    output in ``hidden_states``' dtype and the fp32 state past the last step; raises where
    :func:`supports_triton_chunk_scan` refuses the layer. ``output``, a first pass's output of the same inputs, is
    returned in place of computing it again, as a checkpoint's recompute can; the backward is unchanged.
    ``discards_saved`` says this pass's saved state is discarded, no backward running through its graph (a reentrant
    checkpoint's first pass, a no_grad forward): the forward then skips what only the backward reads, and a backward
    through it raises."""
    batch, length, heads, head_dim = hidden_states.shape
    groups = B.shape[2]
    if not supports_triton_chunk_scan(hidden_states, B, chunk_size):
        raise ValueError(
            f"mamba2_chunk_scan takes bf16 or fp16 inputs on compute capability {tuple(_TILES)}, chunk in {_CHUNKS}, "
            f"head_dim and state in [{_MIN_DOT}, {_MAX_HEAD_DIM}] and [{_MIN_DOT}, {_MAX_STATE}], not "
            f"{hidden_states.dtype} on {hidden_states.device}, chunk {chunk_size}, head_dim {head_dim}, state "
            f"{B.shape[-1]}: run the eager scan."
        )
    if (
        heads % groups
        or dt.shape != (batch, length, heads)
        or C.shape != B.shape
        or C.dtype != B.dtype
        or B.shape[:2] != (batch, length)
    ):
        raise ValueError(
            f"mamba2_chunk_scan got hidden_states {tuple(hidden_states.shape)}, dt {tuple(dt.shape)}, B "
            f"{tuple(B.shape)} {B.dtype} and C {tuple(C.shape)} {C.dtype}: dt must be [batch, length, heads], B and C "
            f"[batch, length, groups, state] alike, and the groups must divide the heads."
        )
    per_head = {"A": A, "D": D, "dt_bias": dt_bias}
    if any(value is not None and value.shape != (heads,) for value in per_head.values()):
        shapes = {name: None if value is None else tuple(value.shape) for name, value in per_head.items()}
        raise ValueError(f"mamba2_chunk_scan takes A, D and dt_bias of shape ({heads},), not {shapes}")
    if initial_states is not None and initial_states.shape != (batch, heads, head_dim, B.shape[-1]):
        raise ValueError(
            f"mamba2_chunk_scan takes initial_states of shape {(batch, heads, head_dim, B.shape[-1])}, not "
            f"{tuple(initial_states.shape)}"
        )
    if batch > MAX_GRID_YZ:
        raise ValueError(
            f"mamba2_chunk_scan launches one grid row per batch entry, at most {MAX_GRID_YZ}, not {batch}: split the "
            f"batch."
        )
    if output is not None and (output.shape != hidden_states.shape or output.dtype != hidden_states.dtype):
        raise ValueError(
            f"mamba2_chunk_scan got a first-pass output {tuple(output.shape)} {output.dtype} to replay for inputs "
            f"{tuple(hidden_states.shape)} {hidden_states.dtype}: the recompute must replay its own first pass."
        )
    # The per-head vectors and the entering state go in as fp32, so a parameter's storage dtype selects no kernel.
    D, dt_bias, initial_states = (
        None if value is None else value.float().contiguous() for value in (D, dt_bias, initial_states)
    )
    y, final = _ChunkScan.apply(
        _token_rows(hidden_states),
        _token_rows(dt),
        A.float().contiguous(),
        _token_rows(B),
        _token_rows(C),
        D,
        dt_bias,
        initial_states,
        output,
        chunk_size,
        dt_softplus,
        tuple(dt_limit),
        discards_saved,
    )
    return y, final


def warm_mamba2_scan_kernels(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    head_dim: int,
    groups: int,
    state: int,
    chunk_size: int,
    state_walk: bool = True,
) -> None:
    """Compile every forward and backward kernel for one layer geometry, with and without an entering state, on ragged
    two-chunk rows, one row and as many as the dCB kernel's bands take, and the state walk (``state_walk``), so no
    step compiles one. Rank-local."""
    length = chunk_size + chunk_size // 2 + 1
    banded_rows = triton.cdiv(_BANDED_PROGRAMS, groups * 2)
    for batch, initial in ((1, False), (1, True), (banded_rows, False)):
        options = {"device": device, "requires_grad": True}
        x = torch.randn(batch, length, heads, head_dim, dtype=dtype, **options)
        dt = torch.randn(batch, length, heads, dtype=dtype, **options)
        A = (-torch.rand(heads, device=device)).requires_grad_(True)
        B = torch.randn(batch, length, groups, state, dtype=dtype, **options)
        C = torch.randn(batch, length, groups, state, dtype=dtype, **options)
        D = torch.randn(heads, dtype=dtype, **options)
        dt_bias = torch.randn(heads, dtype=dtype, **options)
        entering = torch.randn(batch, heads, head_dim, state, **options) if initial else None
        y, final = mamba2_chunk_scan(x, dt, A, B, C, chunk_size, D, dt_bias, entering, True)
        leaves = [x, dt, A, B, C, D, dt_bias] + ([entering] if initial else [])
        torch.autograd.grad((y.float().sum() + final.sum()) if initial else y.float().sum(), leaves)
    if state_walk:
        warm_state_walk(device, dtype, heads, head_dim, groups, state, chunk_size)
