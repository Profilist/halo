"""Mamba-2's chunk states on Blackwell as one Gluon walk per sequence: the state entering each chunk, written once, and
the state past the last, bit-identical to the scan's chunk-state and state-passing kernels. TMA brings B and x a few
chunks ahead, each chunk's Bᵀ·(x∘state_scale) runs as a tcgen05 MMA a chunk ahead into tensor memory, and the running
state stays in fp32 registers, so the walk's only serial step per chunk is ``H = exp(cs_last)·H + contribution``."""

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

# The CTA barrier: ``thread_barrier`` in upstream Triton 3.6, ``barrier`` in the NVIDIA build the Blackwell image ships.
_cta_barrier = getattr(gl, "thread_barrier", None) or gl.barrier

# The MMA's M is the state (tensor memory's 128 lanes); a slice is 16 to 64 state rows.
_STATE = 128
_CHUNKS = (64, 128)
_HEAD_DIMS = (32, 64)
_MIN_SLICE = 16
_WARPS = 4
# Shared-memory buffers of B and x per slice width: four chunks in flight at 32 rows or fewer, three at 64.
_BUFFERS = {16: 4, 32: 4, 64: 3}
# TMA's alignment of a tensor's base and of its row stride, in bytes.
_TMA_ALIGN = 16


@gluon.jit
def _issue_contribution(
    c, scale, b_bufs, x_bufs, xs_bufs, ready, mma_bars, acc, x_layout: gl.constexpr, BUFFERS: gl.constexpr
):
    """Chunk ``c``'s ``Bᵀ·(x∘state_scale)`` into ``acc[c % 2]``, asynchronously; ``mma_bars[c % 2]`` signals it."""
    slot = c % BUFFERS
    mbarrier.wait(ready.index(slot), (c // BUFFERS) & 1)
    x = x_bufs.index(slot).load(x_layout)
    xs = xs_bufs.index(c % 2)
    xs.store((x.to(gl.float32) * scale[:, None]).to(x.dtype))
    fence_async_shared()
    _cta_barrier()
    tcgen05_mma(b_bufs.index(slot).permute((1, 0)), xs, acc.index(c % 2), use_acc=False)
    tcgen05_commit(mma_bars.index(c % 2))


@gluon.jit(do_not_specialize=["length", "chunks"])
def _state_walk_kernel(
    b_desc,
    x_desc,
    state_scale_ptr,
    cumsum_ptr,
    initial_ptr,
    states_ptr,
    final_ptr,
    length,
    chunks,
    heads,
    HEADS_PER_GROUP: gl.constexpr,
    CHUNK: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    STATE: gl.constexpr,
    SLICE: gl.constexpr,
    BUFFERS: gl.constexpr,
    HAS_INITIAL: gl.constexpr,
    num_warps: gl.constexpr,
):
    part = gl.program_id(0)
    head = gl.program_id(1)
    batch = gl.program_id(2).to(gl.int64)
    first_row = (batch * length).to(gl.int32)
    b_column = (head // HEADS_PER_GROUP) * STATE
    x_column = head * HEAD_DIM + part * SLICE

    b_bufs = gl.allocate_shared_memory(b_desc.dtype, [BUFFERS, CHUNK, STATE], b_desc.layout)
    x_bufs = gl.allocate_shared_memory(x_desc.dtype, [BUFFERS, CHUNK, SLICE], x_desc.layout)
    xs_bufs = gl.allocate_shared_memory(x_desc.dtype, [2, CHUNK, SLICE], x_desc.layout)
    ready = gl.allocate_shared_memory(gl.int64, [BUFFERS, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(BUFFERS):
        mbarrier.init(ready.index(i), count=1)
    mma_bars = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(mma_bars.index(i), count=1)
    tmem_layout: gl.constexpr = TensorMemoryLayout([STATE, SLICE], col_stride=1)
    acc = allocate_tensor_memory(gl.float32, [2, STATE, SLICE], tmem_layout)
    state_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (STATE, SLICE), tmem_layout, num_warps)

    # Rows past the sequence (the next row's, or zeros past the tensor) meet a zero scale, so they add nothing.
    nbytes: gl.constexpr = b_desc.block_type.nbytes + x_desc.block_type.nbytes
    for i in gl.static_range(BUFFERS):
        go = i < chunks
        mbarrier.expect(ready.index(i), nbytes, pred=go)
        tma.async_copy_global_to_shared(
            b_desc, [first_row + i * CHUNK, b_column], ready.index(i), b_bufs.index(i), pred=go
        )
        tma.async_copy_global_to_shared(
            x_desc, [first_row + i * CHUNK, x_column], ready.index(i), x_bufs.index(i), pred=go
        )

    x_layout: gl.constexpr = gl.BlockedLayout([1, SLICE // 4], [8, 4], [num_warps, 1], [1, 0])
    local = gl.arange(0, CHUNK, gl.SliceLayout(1, x_layout))
    state = gl.arange(0, STATE, gl.SliceLayout(1, state_layout))
    dim = part * SLICE + gl.arange(0, SLICE, gl.SliceLayout(0, state_layout))
    # The state transposed, [state, dims], into the backward's [head_dim, state] layout.
    offsets = dim[None, :] * STATE + state[:, None]
    sequence = batch * heads + head
    padded = chunks * CHUNK
    if HAS_INITIAL:
        running = gl.load(initial_ptr + sequence * HEAD_DIM * STATE + offsets)
    else:
        running = gl.zeros([STATE, SLICE], gl.float32, state_layout)
    scales = state_scale_ptr + sequence * padded + local
    lasts = cumsum_ptr + sequence * padded + CHUNK - 1
    _issue_contribution(0, gl.load(scales), b_bufs, x_bufs, xs_bufs, ready, mma_bars, acc, x_layout, BUFFERS)
    # The next chunk's scale and this chunk's decay load a chunk ahead, off the per-chunk chain.
    scale_next = gl.load(scales + gl.minimum(1, chunks - 1) * CHUNK)
    last = gl.load(lasts)
    for c in range(chunks):
        scale_after = gl.load(scales + gl.minimum(c + 2, chunks - 1) * CHUNK)
        last_next = gl.load(lasts + gl.minimum(c + 1, chunks - 1) * CHUNK)
        if c + 1 < chunks:
            _issue_contribution(c + 1, scale_next, b_bufs, x_bufs, xs_bufs, ready, mma_bars, acc, x_layout, BUFFERS)
        gl.store(states_ptr + ((batch * chunks + c) * heads + head) * HEAD_DIM * STATE + offsets, running)
        mbarrier.wait(mma_bars.index(c % 2), (c // 2) & 1)
        running = running * gl.exp(last) + acc.index(c % 2).load(state_layout)
        scale_next, last = scale_after, last_next
        # Chunk c's MMA is done with its buffers: they take chunk c + BUFFERS.
        slot = c % BUFFERS
        ahead = c + BUFFERS
        go = ahead < chunks
        mbarrier.expect(ready.index(slot), nbytes, pred=go)
        tma.async_copy_global_to_shared(
            b_desc, [first_row + ahead * CHUNK, b_column], ready.index(slot), b_bufs.index(slot), pred=go
        )
        tma.async_copy_global_to_shared(
            x_desc, [first_row + ahead * CHUNK, x_column], ready.index(slot), x_bufs.index(slot), pred=go
        )
    gl.store(final_ptr + sequence * HEAD_DIM * STATE + offsets, running)
    for i in gl.static_range(BUFFERS):
        mbarrier.invalidate(ready.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(mma_bars.index(i))


@functools.cache
def _multiprocessors(device: int) -> int | None:
    """The SM count of a Blackwell SM100/SM103 GPU, the only GPUs whose tensor memory and tcgen05 the walk runs on;
    ``None`` on any other."""
    properties = torch.cuda.get_device_properties(device)
    return properties.multi_processor_count if properties.major == 10 else None


@functools.cache
def _shared_layout(rows: int, columns: int, dtype: torch.dtype) -> gl.NVMMASharedLayout:
    return gl.NVMMASharedLayout.get_default_for(
        [rows, columns], gl.bfloat16 if dtype == torch.bfloat16 else gl.float16
    )


def _rows_merge(tensor: torch.Tensor) -> bool:
    return tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1)


def _is_tma_matrix(tensor: torch.Tensor, columns_per_row: int) -> bool:
    """Whether ``[batch, length, a, b]`` reads as one TMA matrix of ``batch * length`` rows: contiguous inner axes,
    batch rows that merge, base and row stride on TMA's 16 bytes."""
    size = tensor.element_size()
    return (
        tensor.stride(3) == 1
        and tensor.stride(2) == tensor.shape[3]
        and tensor.shape[2] * tensor.shape[3] == columns_per_row
        and _rows_merge(tensor)
        and tensor.data_ptr() % _TMA_ALIGN == 0
        and (tensor.stride(1) * size) % _TMA_ALIGN == 0
    )


def _supports_geometry(dtype: torch.dtype, head_dim: int, state: int, chunk: int) -> bool:
    return dtype in (torch.bfloat16, torch.float16) and state == _STATE and head_dim in _HEAD_DIMS and chunk in _CHUNKS


def uses_state_walk(x: torch.Tensor, B: torch.Tensor, chunk: int) -> bool:
    """Whether the scan's forward takes the walk for its chunk states: ``HALO_MAMBA2_STATE_WALK`` on (the default),
    SM100/SM103 Blackwell, a 16-bit dtype, state 128, head width 32 or 64, chunk 64 or 128, and x and B that TMA reads
    as matrices of the batch's rows."""
    _, _, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    return (
        x.is_cuda
        and env_flag("HALO_MAMBA2_STATE_WALK", True)
        and _multiprocessors(x.device.index) is not None
        and B.dtype == x.dtype
        and _supports_geometry(x.dtype, head_dim, state, chunk)
        and _is_tma_matrix(x, heads * head_dim)
        and _is_tma_matrix(B, groups * state)
    )


def _launch(x, B, state_scale, cumsum, initial_states, chunk, parts):
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, chunk)
    slice_ = head_dim // parts
    b_layout, x_layout = _shared_layout(chunk, state, x.dtype), _shared_layout(chunk, slice_, x.dtype)
    b_desc = TensorDescriptor(B, [batch * length, groups * state], [B.stride(1), 1], [chunk, state], b_layout)
    x_desc = TensorDescriptor(x, [batch * length, heads * head_dim], [x.stride(1), 1], [chunk, slice_], x_layout)
    fp32 = {"device": x.device, "dtype": torch.float32}
    states = torch.empty(batch, chunks, heads, head_dim, state, **fp32)
    final = torch.empty(batch, heads, head_dim, state, **fp32)
    _state_walk_kernel[(parts, heads, batch)](
        b_desc, x_desc, state_scale, cumsum, initial_states, states, final, length, chunks, heads,
        HEADS_PER_GROUP=heads // groups, CHUNK=chunk, HEAD_DIM=head_dim, STATE=state, SLICE=slice_,
        BUFFERS=_BUFFERS[slice_], HAS_INITIAL=initial_states is not None, num_warps=_WARPS,
    )  # fmt: skip
    return states, final


def _slice_counts(head_dim: int) -> tuple[int, ...]:
    return (1, 2) if head_dim // 2 >= _MIN_SLICE else (1,)


def walk_chunk_states(
    x: torch.Tensor,
    B: torch.Tensor,
    state_scale: torch.Tensor,
    cumsum: torch.Tensor,
    initial_states: torch.Tensor | None,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The state entering each chunk ``[batch, chunks, heads, head_dim, state]`` and the state past the last
    ``[batch, heads, head_dim, state]``, fp32, from ``x [batch, length, heads, head_dim]``, ``B [batch, length, groups,
    state]``, the time-step kernel's ``state_scale`` and ``cumsum [batch, heads, padded]`` and an optional fp32
    entering state, where :func:`uses_state_walk` holds. A head takes two slices where twice the programs still fit
    the GPU at one per SM, as a walk's chunks run in series."""
    batch, _, heads, head_dim = x.shape
    parts = max(p for p in _slice_counts(head_dim) if p == 1 or p * batch * heads <= _multiprocessors(x.device.index))
    return _launch(x, B, state_scale, cumsum, initial_states, chunk, parts)


def warm_state_walk(
    device: torch.device, dtype: torch.dtype, heads: int, head_dim: int, groups: int, state: int, chunk: int
) -> None:
    """Compile the walk for every slice count and entering-state option a layer of this geometry can take, so no step
    compiles one; a no-op where :func:`uses_state_walk` never holds. Rank-local."""
    if not (
        env_flag("HALO_MAMBA2_STATE_WALK", True)
        and _multiprocessors(device.index) is not None
        and _supports_geometry(dtype, head_dim, state, chunk)
    ):
        return
    length = chunk + chunk // 2 + 1
    x = torch.zeros(1, length, heads, head_dim, device=device, dtype=dtype)
    B = torch.zeros(1, length, groups, state, device=device, dtype=dtype)
    vectors = torch.zeros(1, heads, 2 * chunk, device=device)
    entering = torch.zeros(1, heads, head_dim, state, device=device)
    for parts in _slice_counts(head_dim):
        for initial in (None, entering):
            _launch(x, B, vectors, vectors, initial, chunk, parts)
