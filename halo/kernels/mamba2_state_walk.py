"""Mamba-2's state recurrence on Blackwell as warp-specialized Gluon walks, one per sequence slice: forward, the state
entering each chunk (the scan's chunk-state and state-passing kernels' bits, stored in fp32 or the inputs' dtype);
backward, last chunk first, the gradient of the state each chunk adds. A TMA warp, a scale warpgroup and an MMA warp
run each chunk's contribution a few chunks ahead into tensor memory; the state warpgroup keeps the running state in
fp32 registers, its one multiply-add per chunk the only serial step."""

from __future__ import annotations

import functools
import itertools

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
    tcgen05_mma,
    tma,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from halo.env import env_flag

# The CTA barrier: ``thread_barrier`` in upstream Triton 3.6, ``barrier`` in the NVIDIA build of the Blackwell image.
_cta_barrier = getattr(gl, "thread_barrier", None) or gl.barrier

_ENABLED = env_flag("HALO_MAMBA2_STATE_WALK", True)
_GRADIENT_ENABLED = env_flag("HALO_MAMBA2_STATE_GRADIENT_WALK", True)
_COMPACT_STATES = env_flag("HALO_MAMBA2_COMPACT_STATES", True)
# The MMA's M is the state (tensor memory's 128 lanes); a slice is 16 to 64 state rows.
_STATE = 128
_HEAD_DIMS = (32, 64)
_MIN_SLICE = 16
_WARPS = 4
# Shared-memory buffers of B and x per slice width: four chunks in flight at 32 rows or fewer, three at 64.
_BUFFERS = {16: 4, 32: 4, 64: 3}
# The gradient walk also holds the next chunk's entering state: eight warps keep a 64-row slice in registers.
_GRADIENT_WARPS = {16: 4, 32: 4, 64: 8}
# Scaled operands and tensor-memory accumulators in flight per slice width: the MMAs run that many chunks ahead of the
# running state, which waits only on its own multiply-add.
_SCALES = 2
_ACCUMULATORS = {16: 4, 32: 4, 64: 3}
# Registers per thread of the scale warpgroup; the state warpgroup takes the rest.
_SCALE_REGS = 128
# TMA's alignment of a tensor's base and of its strides, in bytes.
_TMA_ALIGN = 16


@gluon.jit
def _walk_load_partition(
    b_desc, x_desc, b_bufs, x_bufs, ready, slot_free, row, b_column, x_column, chunks,
    CHUNK: gl.constexpr, BUFFERS: gl.constexpr, REVERSE: gl.constexpr,
):  # fmt: skip
    """B (or C) and x (or dy) of each step's chunk into the ring, ``BUFFERS`` steps ahead of the MMA."""
    nbytes: gl.constexpr = b_desc.block_type.nbytes + x_desc.block_type.nbytes
    for step in range(chunks):
        slot = step % BUFFERS
        if step >= BUFFERS:
            mbarrier.wait(slot_free.index(slot), ((step // BUFFERS) - 1) & 1)
        start = (chunks - 1 - step) * CHUNK if REVERSE else step * CHUNK
        mbarrier.expect(ready.index(slot), nbytes)
        tma.async_copy_global_to_shared(b_desc, [row, start, b_column], ready.index(slot), b_bufs.index(slot))
        tma.async_copy_global_to_shared(x_desc, [row, start, x_column], ready.index(slot), x_bufs.index(slot))


@gluon.jit
def _walk_scale_partition(
    x_bufs, xs_bufs, ready, xs_ready, xs_free, scale_ptr, sequence, chunks,
    CHUNK: gl.constexpr, BUFFERS: gl.constexpr, SCALES: gl.constexpr, REVERSE: gl.constexpr,
):  # fmt: skip
    """Each step's x rows times their scale into a bf16 operand: the forward's decay to the chunk's end times the time
    step (``state_scale``), the backward's exp of the sum from the chunk's start (``cumsum``)."""
    slice_: gl.constexpr = xs_bufs.shape[2]
    x_layout: gl.constexpr = gl.BlockedLayout([1, slice_ // 4], [8, 4], [gl.num_warps(), 1], [1, 0])
    local = gl.arange(0, CHUNK, gl.SliceLayout(1, x_layout))
    rows = scale_ptr + sequence * (chunks * CHUNK) + local
    first = chunks - 1 if REVERSE else 0
    scale_next = gl.load(rows + first * CHUNK)
    for step in range(chunks):
        slot = step % BUFFERS
        xslot = step % SCALES
        scale = gl.exp(scale_next) if REVERSE else scale_next
        ahead = gl.minimum(step + 1, chunks - 1)
        scale_next = gl.load(rows + ((chunks - 1 - ahead) if REVERSE else ahead) * CHUNK)
        mbarrier.wait(ready.index(slot), (step // BUFFERS) & 1)
        if step >= SCALES:
            mbarrier.wait(xs_free.index(xslot), ((step // SCALES) - 1) & 1)
        xs = xs_bufs.index(xslot)
        x = x_bufs.index(slot).reshape([CHUNK, slice_]).load(x_layout)
        xs.store((x.to(gl.float32) * scale[:, None]).to(x.dtype))
        fence_async_shared()
        _cta_barrier()
        mbarrier.arrive(xs_ready.index(xslot))


@gluon.jit
def _walk_mma_partition(
    b_bufs, xs_bufs, acc, xs_ready, xs_free, acc_ready, acc_free, slot_free, chunks,
    BUFFERS: gl.constexpr, SCALES: gl.constexpr, ACCUMULATORS: gl.constexpr,
):  # fmt: skip
    """Each step's ``Bᵀ·(x∘scale)`` into a ring of tensor-memory accumulators, as far ahead as the ring allows: the
    contributions do not depend on the running state."""
    for step in range(chunks):
        slot = step % BUFFERS
        xslot = step % SCALES
        a = step % ACCUMULATORS
        mbarrier.wait(xs_ready.index(xslot), (step // SCALES) & 1)
        if step >= ACCUMULATORS:
            mbarrier.wait(acc_free.index(a), ((step // ACCUMULATORS) - 1) & 1)
        b = b_bufs.index(slot)
        tcgen05_mma(
            b.reshape([b.shape[1], b.shape[2]]).permute((1, 0)), xs_bufs.index(xslot), acc.index(a), use_acc=False,
            mbarriers=[acc_ready.index(a), xs_free.index(xslot), slot_free.index(slot)],
        )  # fmt: skip


@gluon.jit
def _state_partition(
    acc, acc_ready, acc_free, cumsum_ptr, initial_ptr, states_ptr, final_ptr, batch, head, part, chunks, heads,
    CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr, SLICE: gl.constexpr,
    ACCUMULATORS: gl.constexpr, HAS_INITIAL: gl.constexpr,
):  # fmt: skip
    """The running state in fp32 registers: store the state entering each chunk, then H = exp(cs_last)·H + the chunk's
    contribution, the only serial step per chunk."""
    tmem_layout: gl.constexpr = TensorMemoryLayout([STATE, SLICE], col_stride=1)
    state_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (STATE, SLICE), tmem_layout, gl.num_warps())
    state = gl.arange(0, STATE, gl.SliceLayout(1, state_layout))
    dim = part * SLICE + gl.arange(0, SLICE, gl.SliceLayout(0, state_layout))
    # The state transposed, [state, dims], into the backward's [head_dim, state] layout.
    offsets = dim[None, :] * STATE + state[:, None]
    sequence = batch * heads + head
    if HAS_INITIAL:
        running = gl.load(initial_ptr + sequence * HEAD_DIM * STATE + offsets).to(gl.float32)
    else:
        running = gl.zeros([STATE, SLICE], gl.float32, state_layout)
    lasts = cumsum_ptr + sequence * (chunks * CHUNK) + CHUNK - 1
    last = gl.load(lasts)
    for c in range(chunks):
        a = c % ACCUMULATORS
        last_next = gl.load(lasts + gl.minimum(c + 1, chunks - 1) * CHUNK)
        gl.store(
            states_ptr + ((batch * chunks + c) * heads + head) * HEAD_DIM * STATE + offsets,
            running.to(states_ptr.dtype.element_ty),
        )
        mbarrier.wait(acc_ready.index(a), (c // ACCUMULATORS) & 1)
        running = running * gl.exp(last) + acc.index(a).load(state_layout)
        _cta_barrier()
        mbarrier.arrive(acc_free.index(a))
        last = last_next
    gl.store(final_ptr + sequence * HEAD_DIM * STATE + offsets, running)


@gluon.jit
def _walk_barriers(BUFFERS: gl.constexpr, SCALES: gl.constexpr, ACCUMULATORS: gl.constexpr):
    """ready and slot_free per ring slot, xs_ready and xs_free per scaled operand, acc_ready and acc_free per
    accumulator, each initialized for one arrival."""
    layout: gl.constexpr = mbarrier.MBarrierLayout()
    ready = gl.allocate_shared_memory(gl.int64, [BUFFERS, 1], layout)
    slot_free = gl.allocate_shared_memory(gl.int64, [BUFFERS, 1], layout)
    xs_ready = gl.allocate_shared_memory(gl.int64, [SCALES, 1], layout)
    xs_free = gl.allocate_shared_memory(gl.int64, [SCALES, 1], layout)
    acc_ready = gl.allocate_shared_memory(gl.int64, [ACCUMULATORS, 1], layout)
    acc_free = gl.allocate_shared_memory(gl.int64, [ACCUMULATORS, 1], layout)
    for i in gl.static_range(BUFFERS):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(slot_free.index(i), count=1)
    for i in gl.static_range(SCALES):
        mbarrier.init(xs_ready.index(i), count=1)
        mbarrier.init(xs_free.index(i), count=1)
    for i in gl.static_range(ACCUMULATORS):
        mbarrier.init(acc_ready.index(i), count=1)
        mbarrier.init(acc_free.index(i), count=1)
    return ready, slot_free, xs_ready, xs_free, acc_ready, acc_free


@gluon.jit
def _invalidate_walk_barriers(
    ready, slot_free, xs_ready, xs_free, acc_ready, acc_free,
    BUFFERS: gl.constexpr, SCALES: gl.constexpr, ACCUMULATORS: gl.constexpr,
):  # fmt: skip
    # No warp invalidates a barrier another may still be waiting on.
    _cta_barrier()
    for i in gl.static_range(BUFFERS):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(slot_free.index(i))
    for i in gl.static_range(SCALES):
        mbarrier.invalidate(xs_ready.index(i))
        mbarrier.invalidate(xs_free.index(i))
    for i in gl.static_range(ACCUMULATORS):
        mbarrier.invalidate(acc_ready.index(i))
        mbarrier.invalidate(acc_free.index(i))


@gluon.jit(do_not_specialize=["length", "chunks"])
def _state_walk_kernel(
    b_desc, x_desc, state_scale_ptr, cumsum_ptr, initial_ptr, states_ptr, final_ptr, length, chunks, heads,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
    SLICE: gl.constexpr, BUFFERS: gl.constexpr, HAS_INITIAL: gl.constexpr, XS_LAYOUT: gl.constexpr,
    SCALES: gl.constexpr, ACCUMULATORS: gl.constexpr, SCALE_REGS: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """Warp roles: the state group (default), the scale group, the MMA warp and the TMA warp."""
    part = gl.program_id(0)
    head = gl.program_id(1)
    row = gl.program_id(2)
    batch = row.to(gl.int64)
    b_bufs = gl.allocate_shared_memory(b_desc.dtype, [BUFFERS, 1, CHUNK, STATE], b_desc.layout)
    x_bufs = gl.allocate_shared_memory(x_desc.dtype, [BUFFERS, 1, CHUNK, SLICE], x_desc.layout)
    xs_bufs = gl.allocate_shared_memory(x_desc.dtype, [SCALES, CHUNK, SLICE], XS_LAYOUT)
    ready, slot_free, xs_ready, xs_free, acc_ready, acc_free = _walk_barriers(BUFFERS, SCALES, ACCUMULATORS)
    acc = allocate_tensor_memory(gl.float32, [ACCUMULATORS, STATE, SLICE], TensorMemoryLayout([STATE, SLICE], 1))
    gl.warp_specialize(
        [
            (_state_partition, (
                acc, acc_ready, acc_free, cumsum_ptr, initial_ptr, states_ptr, final_ptr, batch, head, part, chunks,
                heads, CHUNK, HEAD_DIM, STATE, SLICE, ACCUMULATORS, HAS_INITIAL,
            )),
            (_walk_scale_partition, (
                x_bufs, xs_bufs, ready, xs_ready, xs_free, state_scale_ptr, batch * heads + head, chunks, CHUNK,
                BUFFERS, SCALES, False,
            )),
            (_walk_mma_partition, (
                b_bufs, xs_bufs, acc, xs_ready, xs_free, acc_ready, acc_free, slot_free, chunks, BUFFERS, SCALES,
                ACCUMULATORS,
            )),
            (_walk_load_partition, (
                b_desc, x_desc, b_bufs, x_bufs, ready, slot_free, row, (head // HEADS_PER_GROUP) * STATE,
                head * HEAD_DIM + part * SLICE, chunks, CHUNK, BUFFERS, False,
            )),
        ],
        [4, 1, 1],
        [SCALE_REGS, 32, 32],
    )  # fmt: skip
    _invalidate_walk_barriers(ready, slot_free, xs_ready, xs_free, acc_ready, acc_free, BUFFERS, SCALES, ACCUMULATORS)


@gluon.jit
def _gradient_state_partition(
    acc, acc_ready, acc_free, cumsum_ptr, states_ptr, dfinal_ptr, dstates_ptr, dlast_ptr, dinitial_ptr, batch, head,
    part, parts, chunks, heads,
    CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr, SLICE: gl.constexpr,
    ACCUMULATORS: gl.constexpr, HAS_DFINAL: gl.constexpr, HAS_DINITIAL: gl.constexpr, CHUNK_DECAY: gl.constexpr,
):  # fmt: skip
    """Last chunk first, the running gradient in fp32 registers: store the gradient of the state the chunk adds, where
    ``CHUNK_DECAY`` its share of ``cs_last``'s gradient per state row, then G = the chunk's contribution +
    exp(cs_last)·G."""
    tmem_layout: gl.constexpr = TensorMemoryLayout([STATE, SLICE], col_stride=1)
    state_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (STATE, SLICE), tmem_layout, gl.num_warps())
    state = gl.arange(0, STATE, gl.SliceLayout(1, state_layout))
    dim = part * SLICE + gl.arange(0, SLICE, gl.SliceLayout(0, state_layout))
    offsets = dim[None, :] * STATE + state[:, None]
    sequence = batch * heads + head
    if HAS_DFINAL:
        running = gl.load(dfinal_ptr + sequence * HEAD_DIM * STATE + offsets).to(gl.float32)
    else:
        running = gl.zeros([STATE, SLICE], gl.float32, state_layout)
    lasts = cumsum_ptr + sequence * (chunks * CHUNK) + CHUNK - 1
    last_chunk = chunks - 1
    if CHUNK_DECAY:
        entering = gl.load(
            states_ptr + ((batch * chunks + last_chunk) * heads + head) * HEAD_DIM * STATE + offsets
        ).to(gl.float32)
    last = gl.load(lasts + last_chunk * CHUNK)
    for i in range(chunks):
        c = last_chunk - i
        a = i % ACCUMULATORS
        last_next = gl.load(lasts + gl.maximum(c - 1, 0) * CHUNK)
        state_offset = ((batch * chunks + c) * heads + head) * HEAD_DIM * STATE
        gl.store(dstates_ptr + state_offset + offsets, running.to(dstates_ptr.dtype.element_ty))
        decay = gl.exp(last)
        if CHUNK_DECAY:
            entering_next = gl.load(
                states_ptr + state_offset - gl.minimum(c, 1) * heads * HEAD_DIM * STATE + offsets
            ).to(gl.float32)
            # Per state row, so no step waits on a reduction across warps; the caller sums the rows.
            rows_sum = gl.sum(running * entering, 1) * decay
            gl.store(dlast_ptr + ((sequence * chunks + c) * parts + part) * STATE + state, rows_sum)
            entering = entering_next
        mbarrier.wait(acc_ready.index(a), (i // ACCUMULATORS) & 1)
        running = acc.index(a).load(state_layout) + decay * running
        _cta_barrier()
        mbarrier.arrive(acc_free.index(a))
        last = last_next
    if HAS_DINITIAL:
        gl.store(dinitial_ptr + sequence * HEAD_DIM * STATE + offsets, running)


@gluon.jit(do_not_specialize=["length", "chunks"])
def _gradient_walk_kernel(
    c_desc, dy_desc, cumsum_ptr, states_ptr, dfinal_ptr, dstates_ptr, dlast_ptr, dinitial_ptr, length, chunks, heads,
    HEADS_PER_GROUP: gl.constexpr, CHUNK: gl.constexpr, HEAD_DIM: gl.constexpr, STATE: gl.constexpr,
    SLICE: gl.constexpr, BUFFERS: gl.constexpr, HAS_DFINAL: gl.constexpr, HAS_DINITIAL: gl.constexpr,
    CHUNK_DECAY: gl.constexpr, XS_LAYOUT: gl.constexpr, SCALES: gl.constexpr, ACCUMULATORS: gl.constexpr,
    SCALE_REGS: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """Last chunk first: the gradient of the state each chunk adds (the next chunk's entering state), then that of the
    state entering it, ``G_c = Cᵀ·(dy∘exp(cs)) + exp(cs_last)·G_{c+1}``, and where ``CHUNK_DECAY`` per state row of
    this slice its share of ``cs_last``'s gradient ``exp(cs_last)·Σ G_{c+1}∘H_c``. Warp roles as the forward walk's."""
    part = gl.program_id(0)
    head = gl.program_id(1)
    row = gl.program_id(2)
    batch = row.to(gl.int64)
    c_bufs = gl.allocate_shared_memory(c_desc.dtype, [BUFFERS, 1, CHUNK, STATE], c_desc.layout)
    dy_bufs = gl.allocate_shared_memory(dy_desc.dtype, [BUFFERS, 1, CHUNK, SLICE], dy_desc.layout)
    dys_bufs = gl.allocate_shared_memory(dy_desc.dtype, [SCALES, CHUNK, SLICE], XS_LAYOUT)
    ready, slot_free, xs_ready, xs_free, acc_ready, acc_free = _walk_barriers(BUFFERS, SCALES, ACCUMULATORS)
    acc = allocate_tensor_memory(gl.float32, [ACCUMULATORS, STATE, SLICE], TensorMemoryLayout([STATE, SLICE], 1))
    gl.warp_specialize(
        [
            (_gradient_state_partition, (
                acc, acc_ready, acc_free, cumsum_ptr, states_ptr, dfinal_ptr, dstates_ptr, dlast_ptr, dinitial_ptr,
                batch, head, part, gl.num_programs(0), chunks, heads, CHUNK, HEAD_DIM, STATE, SLICE, ACCUMULATORS,
                HAS_DFINAL, HAS_DINITIAL, CHUNK_DECAY,
            )),
            (_walk_scale_partition, (
                dy_bufs, dys_bufs, ready, xs_ready, xs_free, cumsum_ptr, batch * heads + head, chunks, CHUNK, BUFFERS,
                SCALES, True,
            )),
            (_walk_mma_partition, (
                c_bufs, dys_bufs, acc, xs_ready, xs_free, acc_ready, acc_free, slot_free, chunks, BUFFERS, SCALES,
                ACCUMULATORS,
            )),
            (_walk_load_partition, (
                c_desc, dy_desc, c_bufs, dy_bufs, ready, slot_free, row, (head // HEADS_PER_GROUP) * STATE,
                head * HEAD_DIM + part * SLICE, chunks, CHUNK, BUFFERS, True,
            )),
        ],
        [4, 1, 1],
        [SCALE_REGS, 32, 32],
    )  # fmt: skip
    _invalidate_walk_barriers(ready, slot_free, xs_ready, xs_free, acc_ready, acc_free, BUFFERS, SCALES, ACCUMULATORS)


@functools.cache
def _multiprocessors(device: int | None) -> int | None:
    """The SM count of a Blackwell SM100/SM103 GPU, the only GPUs whose tensor memory and tcgen05 the walk runs on;
    ``None`` on any other."""
    properties = torch.cuda.get_device_properties(device)
    return properties.multi_processor_count if properties.major == 10 else None


@functools.cache
def _shared_layout(shape: tuple[int, ...], dtype: torch.dtype) -> gl.NVMMASharedLayout:
    return gl.NVMMASharedLayout.get_default_for(list(shape), gl.bfloat16 if dtype == torch.bfloat16 else gl.float16)


def supports_state_walk(device: torch.device, dtype: torch.dtype, head_dim: int, state: int) -> bool:
    """Whether the walk takes a layer: SM100/SM103 Blackwell, a 16-bit dtype, state 128 and head width 32 or 64."""
    return (
        device.type == "cuda"
        and _multiprocessors(device.index) is not None
        and dtype in (torch.bfloat16, torch.float16)
        and state == _STATE
        and head_dim in _HEAD_DIMS
    )


def uses_state_walk(x: torch.Tensor, B: torch.Tensor) -> bool:
    """Whether the scan's forward takes the walk for its chunk states: ``HALO_MAMBA2_STATE_WALK`` on (the default), a
    non-empty batch and a layer :func:`supports_state_walk` takes; any layout of x and B, as the walk copies one TMA
    cannot read."""
    return _ENABLED and x.numel() > 0 and supports_state_walk(x.device, x.dtype, x.shape[3], B.shape[3])


def uses_gradient_walk(dy: torch.Tensor, C: torch.Tensor) -> bool:
    """Whether the scan's backward takes the walk for its state gradients: ``HALO_MAMBA2_STATE_GRADIENT_WALK`` on (the
    default), a non-empty batch and a layer :func:`supports_state_walk` takes."""
    return _GRADIENT_ENABLED and dy.numel() > 0 and supports_state_walk(dy.device, dy.dtype, dy.shape[3], C.shape[3])


def _tma_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor [batch, length, a, b]`` itself where TMA reads it as ``[batch, length, a * b]``: contiguous inner axes,
    and base and strides on TMA's 16 bytes; else a contiguous copy."""
    size = tensor.element_size()
    batch_stride_ok = tensor.shape[0] == 1 or (tensor.stride(0) * size) % _TMA_ALIGN == 0
    if (
        tensor.stride(3) == 1
        and tensor.stride(2) == tensor.shape[3]
        and tensor.data_ptr() % _TMA_ALIGN == 0
        and (tensor.stride(1) * size) % _TMA_ALIGN == 0
        and batch_stride_ok
    ):
        return tensor
    return tensor.contiguous()


def _descriptor(tensor: torch.Tensor, chunk: int, columns: int) -> TensorDescriptor:
    """The ``[batch, length, a * b]`` descriptor of a :func:`_tma_rows` tensor, ``[1, chunk, columns]`` a box, so each
    batch row bounds its own reads."""
    batch, length = tensor.shape[:2]
    # A batch of one takes any batch stride; TMA wants a multiple of 16 bytes even there.
    batch_stride = tensor.stride(0) if batch > 1 else length * tensor.stride(1)
    width = tensor.shape[2] * tensor.shape[3]
    block = (1, chunk, columns)
    return TensorDescriptor(
        tensor, [batch, length, width], [batch_stride, tensor.stride(1), 1], list(block),
        _shared_layout(block, tensor.dtype),
    )  # fmt: skip


def _states_dtype(dtype: torch.dtype) -> torch.dtype:
    return dtype if _COMPACT_STATES else torch.float32


def _launch(x, B, state_scale, cumsum, initial_states, chunk, parts):
    x, B = _tma_rows(x), _tma_rows(B)
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    chunks = triton.cdiv(length, chunk)
    slice_ = head_dim // parts
    fp32 = {"device": x.device, "dtype": torch.float32}
    # Every forward reader rounds the entering states to x's dtype before its dot, so storing them rounded keeps its bits.
    states = torch.empty(batch, chunks, heads, head_dim, state, device=x.device, dtype=_states_dtype(x.dtype))
    final = torch.empty(batch, heads, head_dim, state, **fp32)
    _state_walk_kernel[(parts, heads, batch)](
        _descriptor(B, chunk, state), _descriptor(x, chunk, slice_), state_scale, cumsum, initial_states, states,
        final, length, chunks, heads, HEADS_PER_GROUP=heads // groups, CHUNK=chunk, HEAD_DIM=head_dim, STATE=state,
        SLICE=slice_, BUFFERS=_BUFFERS[slice_], HAS_INITIAL=initial_states is not None,
        XS_LAYOUT=_shared_layout((chunk, slice_), x.dtype), SCALES=_SCALES, ACCUMULATORS=_ACCUMULATORS[slice_],
        SCALE_REGS=_SCALE_REGS, num_warps=_WARPS,
    )  # fmt: skip
    return states, final


def _gradient_launch(dy, C, cumsum, states, dfinal, has_initial, chunk, parts, chunk_decay):
    dy, C = _tma_rows(dy), _tma_rows(C)
    batch, length, heads, head_dim = dy.shape
    groups, state = C.shape[2:]
    chunks = triton.cdiv(length, chunk)
    slice_ = head_dim // parts
    fp32 = {"device": dy.device, "dtype": torch.float32}
    # Every reader takes the gradient as a bf16 or fp16 dot operand, so it is stored in that dtype.
    dstates = torch.empty(batch, chunks, heads, head_dim, state, device=dy.device, dtype=dy.dtype)
    dlast = torch.empty(batch, heads, chunks, parts, state, **fp32) if chunk_decay else None
    dinitial = torch.empty(batch, heads, head_dim, state, **fp32) if has_initial else None
    _gradient_walk_kernel[(parts, heads, batch)](
        _descriptor(C, chunk, state), _descriptor(dy, chunk, slice_), cumsum, states, dfinal, dstates, dlast, dinitial,
        length, chunks, heads, HEADS_PER_GROUP=heads // groups, CHUNK=chunk, HEAD_DIM=head_dim, STATE=state,
        SLICE=slice_, BUFFERS=_BUFFERS[slice_], HAS_DFINAL=dfinal is not None, HAS_DINITIAL=has_initial,
        CHUNK_DECAY=chunk_decay, XS_LAYOUT=_shared_layout((chunk, slice_), dy.dtype), SCALES=_SCALES,
        ACCUMULATORS=_ACCUMULATORS[slice_], SCALE_REGS=_SCALE_REGS, num_warps=_GRADIENT_WARPS[slice_],
    )  # fmt: skip
    return dstates, None if dlast is None else dlast.view(batch, heads, chunks, parts * state), dinitial


def _slice_counts(head_dim: int) -> tuple[int, ...]:
    return (1, 2) if head_dim // 2 >= _MIN_SLICE else (1,)


def _parts(batch: int, heads: int, head_dim: int, device: torch.device) -> int:
    """Two slices per head where twice the programs still fit the GPU at one per SM: a walk's chunks run in series."""
    sms = _multiprocessors(device.index)
    return max(p for p in _slice_counts(head_dim) if p == 1 or p * batch * heads <= sms)


def walk_chunk_states(
    x: torch.Tensor,
    B: torch.Tensor,
    state_scale: torch.Tensor,
    cumsum: torch.Tensor,
    initial_states: torch.Tensor | None,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The state entering each chunk ``[batch, chunks, heads, head_dim, state]``, in x's dtype under
    ``HALO_MAMBA2_COMPACT_STATES`` (the default) and fp32 otherwise, and the fp32 state past the last ``[batch, heads,
    head_dim, state]``, from ``x [batch, length, heads, head_dim]``, ``B [batch, length, groups, state]``, the
    time-step kernel's ``state_scale`` and ``cumsum [batch, heads, padded]`` and an optional fp32 entering state, where
    :func:`uses_state_walk` holds."""
    batch, _, heads, head_dim = x.shape
    return _launch(x, B, state_scale, cumsum, initial_states, chunk, _parts(batch, heads, head_dim, x.device))


def walk_state_gradients(
    dy: torch.Tensor,
    C: torch.Tensor,
    cumsum: torch.Tensor,
    states: torch.Tensor,
    dfinal: torch.Tensor | None,
    has_initial: bool,
    chunk: int,
    chunk_decay: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """From ``dy [batch, length, heads, head_dim]``, ``C [batch, length, groups, state]``, the time-step kernel's
    ``cumsum``, the forward's entering states and an optional fp32 gradient of the final state: the gradient of the
    state each chunk adds ``[batch, chunks, heads, head_dim, state]`` in dy's dtype, where ``chunk_decay`` each chunk's
    ``cs_last`` gradient in parts per slice and state row ``[batch, heads, chunks, parts * state]`` (else None, and the
    states go unread) and, where ``has_initial``, the entering state's gradient, both fp32, where
    :func:`uses_gradient_walk` holds."""
    batch, _, heads, head_dim = dy.shape
    parts = _parts(batch, heads, head_dim, dy.device)
    return _gradient_launch(dy, C, cumsum, states, dfinal, has_initial, chunk, parts, chunk_decay)


def warm_state_walk(
    device: torch.device, dtype: torch.dtype, heads: int, head_dim: int, groups: int, state: int, chunk: int
) -> None:
    """Compile both walks for every slice count, entering-state and final-gradient option a layer of this geometry can
    take, so no step compiles one; a no-op where neither walk is on or takes the layer. Rank-local."""
    if not ((_ENABLED or _GRADIENT_ENABLED) and supports_state_walk(device, dtype, head_dim, state)):
        return
    length = chunk + chunk // 2 + 1
    x = torch.zeros(1, length, heads, head_dim, device=device, dtype=dtype)
    B = torch.zeros(1, length, groups, state, device=device, dtype=dtype)
    vectors = torch.zeros(1, heads, 2 * chunk, device=device)
    entering = torch.zeros(1, heads, head_dim, state, device=device)
    # The entering states as the forward hands them to the gradient walk.
    states_dtype = _states_dtype(dtype) if _ENABLED else torch.float32
    states = torch.zeros(1, 2, heads, head_dim, state, device=device, dtype=states_dtype)
    for parts in _slice_counts(head_dim):
        for initial in (None, entering):
            if _ENABLED:
                _launch(x, B, vectors, vectors, initial, chunk, parts)
            if _GRADIENT_ENABLED:
                for dfinal, chunk_decay in itertools.product((None, entering), (True, False)):
                    _gradient_launch(x, B, vectors, states, dfinal, initial is not None, chunk, parts, chunk_decay)
