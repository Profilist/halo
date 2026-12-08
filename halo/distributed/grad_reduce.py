"""Gradient all-reduce primitives for every gradient sync path, in-backward hooks and post-backward sweeps."""

from __future__ import annotations

import contextlib
from collections import defaultdict
from collections.abc import Iterator
from typing import NamedTuple

import torch
import torch.distributed as dist

from halo.env import env_flag, env_positive_int
from halo.kernels.hook_casts import take_into, write_back
from halo.models.gradient_checkpointing import in_backward_pass
from halo.runtime.collectives import collective_device

# Flat-buffer cap for bucketed reduction: bounds the transient cat allocation while keeping collectives few.
GRAD_BUCKET_MB = env_positive_int("HALO_GRAD_BUCKET_MB", 256)
BUCKET_MAX_BYTES = GRAD_BUCKET_MB * 1024 * 1024
# Buckets in flight: after backward the only latency to hide is the sweep's own framing (cat, fp32
# upcast, scatter-back). Peak transient is this many flat buffers, 3x under ``fp32`` (bf16 flat + upcast).
BUCKET_MAX_INFLIGHT = 2
# In-backward hook reduces pack into flat buckets of HALO_GRAD_BUCKET_MB, one all-reduce each, instead of one per
# gradient with its own copy, zero, divide and add.
GRAD_HOOK_BUCKETS = env_flag("HALO_GRAD_HOOK_BUCKETS", True)
# The EP router and shared-expert hooks reduce without blocking, overlapping the rest of the backward (on); 0 runs each
# hook's reduce_grad in place, as before the hooks overlapped.
GRAD_HOOK_ASYNC = env_flag("HALO_GRAD_HOOK_ASYNC", True)
# Hook buckets reducing while the next one fills: the hooks hold at most two buckets' worth beyond the gradients.
HOOK_BUCKETS_IN_FLIGHT = 1
# An fp32 hook bucket takes a bf16 gradient in one Triton pass, and writes its reduced value back by a cast copy where
# nothing accumulated into the gradient since its take (dividing in the same pass where all of the bucket's do), in
# place of torch's divide, unvectorized casting copy and mixed-dtype add. The same values (a zero gradient plus x is x; the copy keeps the sign of a -0.0 the add would make +0.0) (on);
# 0 keeps torch's.
GRAD_HOOK_FUSED = env_flag("HALO_GRAD_HOOK_FUSED", True)

# The all-reduces started inside the running backward and finished as it ends, oldest first.
_pending_grads: list[_PendingGrad] = []
# Hook buckets still filling, by what their reduce takes (group, op, divisor, dtype, device), and those whose reduce
# is in flight, oldest first.
_filling_buckets: dict[tuple, _HookBucket] = {}
_reducing_buckets: list[_HookBucket] = []
# Elements of each gradient the hooks took per key since the last finish, in order, and in the window before it, which
# sizes and starts the next window's buckets: a window's hooked gradients are the same from step to step.
_window_takes: dict[tuple, list[int]] = defaultdict(list)
# The gradients a fused take zeroed, by id, with their version counter just after it. One whose version has moved since
# (autograd accumulated a later microbatch into it, as a deferred bucket allows) takes the add-back; the rest a copy.
_zeroed: dict[int, int] = {}
_last_window_takes: dict[tuple, list[int]] = {}
# Open deferred_grad_reductions() contexts: inside one, a backward's end leaves its hook reduces in flight.
_deferring = 0


class _PendingGrad(NamedTuple):
    """One gradient's in-flight all-reduce: ``buf`` holds what was taken out of ``grad``, its reduce in flight."""

    grad: torch.Tensor
    buf: torch.Tensor
    work: dist.Work
    divisor: float | None


class _PendingChunk(NamedTuple):
    """One chunk's in-flight all-reduce: ``buf`` is ``flat`` or its fp32 upcast; ``scatter`` marks a
    concatenated ``flat`` that must be copied back into ``bucket``."""

    bucket: list[torch.Tensor]
    flat: torch.Tensor
    buf: torch.Tensor
    work: dist.Work
    scatter: bool


def _untouched(grad: torch.Tensor) -> bool:
    """Whether a fused take zeroed ``grad`` and nothing has written it since, so its add-back can be a copy."""
    return _zeroed.get(id(grad)) == grad._version


class _HookBucket:
    """Gradients hooks took out of their parameters, packed into one flat buffer whose all-reduce starts once it is
    full or its backward ends; each slice is added back, divided, when the reduce is done. Hooks fire on the stream
    that produced their gradient (a shared expert's side stream among them), so the start and the add-back run on the
    device's default stream, where the clip and the optimizer read the gradients: the start waits for every stream
    that wrote into the buffer, and no side stream waits on the reduce."""

    def __init__(self, key: tuple, numel: int):
        self.key = key
        _group, _op, _divisor, dtype, device = key
        self.flat = torch.empty(numel, dtype=dtype, device=device)
        self.home = torch.cuda.default_stream(self.flat.device) if self.flat.is_cuda else None
        self.writers: set = set()
        self.used = 0
        self.grads: list[tuple[torch.Tensor, int]] = []
        self.work: dist.Work | None = None
        if self.home is not None:
            # Allocated on the stream of the hook that opened it; every other stream that touches it records its use.
            self.allocated_on = torch.cuda.current_stream(self.flat.device)
            if self.home != self.allocated_on:
                self.flat.record_stream(self.home)

    def take(self, grad: torch.Tensor) -> None:
        slot = self.flat[self.used : self.used + grad.numel()]
        # The kernels take a bf16 gradient into an fp32 slot only (fp32_grad_reduce off keeps a bf16 bucket).
        fusable = (
            slot.is_cuda and slot.dtype == torch.float32 and grad.dtype == torch.bfloat16 and grad.is_contiguous()
        )
        if GRAD_HOOK_FUSED and fusable:
            take_into(grad, slot)
            _zeroed[id(grad)] = grad._version
        else:
            slot.view(grad.shape).copy_(grad)
            grad.zero_()
        self.grads.append((grad, self.used))
        self.used += grad.numel()
        if self.home is not None:
            writer = torch.cuda.current_stream(self.flat.device)
            if writer not in self.writers:
                self.writers.add(writer)
                if writer != self.allocated_on:
                    self.flat.record_stream(writer)

    def start(self) -> None:
        group, op, _divisor, _dtype, _device = self.key
        with self._on_home():
            for writer in self.writers:
                if writer != self.home:
                    self.home.wait_stream(writer)
            self.work = dist.all_reduce(self.flat[: self.used], op=op, group=group, async_op=True)

    def finish(self) -> None:
        _group, _op, divisor, _dtype, _device = self.key
        with self._on_home():
            self.work.wait()
            reduced = self.flat[: self.used]
            # Every gradient zeroed by its fused take, each once: one pass per gradient divides and writes it back.
            ids = [id(grad) for grad, _ in self.grads]
            fused = GRAD_HOOK_FUSED and reduced.is_cuda and reduced.dtype == torch.float32
            fused = fused and len(set(ids)) == len(ids) and all(_untouched(grad) for grad, _ in self.grads)
            if divisor is not None and not fused:
                reduced.div_(divisor)
            for grad, offset in self.grads:
                part = reduced[offset : offset + grad.numel()].view(grad.shape)
                if fused:
                    write_back(part, grad, divisor)
                elif _untouched(grad):
                    grad.copy_(part)
                else:
                    grad.add_(part)
                _zeroed.pop(id(grad), None)

    def _on_home(self):
        return torch.cuda.stream(self.home) if self.home is not None else contextlib.nullcontext()


def _scale_and_write_back(buf: torch.Tensor, target: torch.Tensor, divisor: float | None) -> None:
    if divisor is not None:
        buf.div_(divisor)
    if buf is not target:
        target.copy_(buf)


def reduce_grad(
    grad: torch.Tensor,
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """All-reduce a gradient in place over ``group``, then divide by ``divisor`` if given. ``fp32`` reduces an fp32
    copy (FSDP2's ``reduce_dtype=fp32``), since a bf16 reduce loses ~10^4x precision."""
    t = grad if grad.is_contiguous() else grad.contiguous()
    buf = t.float() if fp32 and t.dtype != torch.float32 else t
    dist.all_reduce(buf, op=op, group=group)
    _scale_and_write_back(buf, t, divisor)
    if t is not grad:
        grad.copy_(t)


def _finish_pending_grad(pending: _PendingGrad) -> None:
    pending.work.wait()
    if pending.divisor is not None:
        pending.buf.div_(pending.divisor)
    pending.grad.add_(pending.buf)


def _finish_pending_grads() -> None:
    while _pending_grads:
        _finish_pending_grad(_pending_grads.pop(0))


def _start_bucket(bucket: _HookBucket) -> None:
    del _filling_buckets[bucket.key]
    bucket.start()
    _reducing_buckets.append(bucket)
    if len(_reducing_buckets) > HOOK_BUCKETS_IN_FLIGHT:
        _reducing_buckets.pop(0).finish()


def _finish_hook_buckets() -> None:
    for bucket in list(_filling_buckets.values()):
        _start_bucket(bucket)
    while _reducing_buckets:
        _reducing_buckets.pop(0).finish()
    _last_window_takes.update(_window_takes)
    _window_takes.clear()


def _drop_hook_buckets() -> None:
    """Forget every hook bucket and window without waiting: a step that raised may leave a peer's reduces unstarted."""
    _filling_buckets.clear()
    _reducing_buckets.clear()
    _window_takes.clear()
    _zeroed.clear()


def _take_into_bucket(grad: torch.Tensor, op, divisor: float | None, group, fp32: bool) -> None:
    dtype = torch.float32 if fp32 else grad.dtype
    key = (group, op, divisor, dtype, grad.device)
    bucket = _filling_buckets.get(key)
    if bucket is not None and bucket.used + grad.numel() > bucket.flat.numel():
        _start_bucket(bucket)
        bucket = None
    takes, last = _window_takes[key], _last_window_takes.get(key, [])
    if bucket is None:
        # Sized for what the last window's hooks took beyond this one's so far, up to the cap, which also stands in
        # before any window ended and once this one outgrows the last; a gradient above it takes a bucket of its own.
        cap = BUCKET_MAX_BYTES // torch.empty(0, dtype=dtype).element_size()
        rest = (sum(last) if key in _last_window_takes else cap) - sum(takes)
        bucket = _filling_buckets[key] = _HookBucket(key, max(min(cap, rest if rest > 0 else cap), grad.numel()))
    bucket.take(grad)
    takes.append(grad.numel())
    # Started once full, or once the last window's next gradient would not fit where this window took the same so far:
    # at a layer's last hook, beside the backward's compute, rather than at the next layer's first, beside its dispatch.
    room = bucket.flat.numel() - bucket.used
    if not room or (len(takes) < len(last) and last[len(takes)] > room and last[: len(takes)] == takes):
        _start_bucket(bucket)


@contextlib.contextmanager
def deferred_grad_reductions() -> Iterator[None]:
    """COLLECTIVE as it exits, where hooks took gradients inside it. The hook reduces :func:`reduce_grad_after_backward`
    buckets finish as it exits rather than as each backward ends, so a reentrant checkpoint's nested backward leaves its
    layer's reduces in flight beside the layers after it. Wrap a step's forward and backward; read no hooked gradient,
    and replay no graphed layer's backward twice, before it exits, as each reduce adds back into the gradient tensor it
    took from."""
    global _deferring
    _deferring += 1
    try:
        yield
    except BaseException:
        _drop_hook_buckets()
        raise
    finally:
        _deferring -= 1
    if not _deferring:
        _finish_hook_buckets()


def reduce_grad_after_backward(
    grad: torch.Tensor,
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """:func:`reduce_grad` without blocking, called from a backward hook: ``grad``'s current value moves into a copy
    whose all-reduce starts now and is added back, divided by ``divisor``, when the running backward ends, so the
    collective overlaps the rest of that backward. What later accumulates into ``grad`` reduces on its own, which the
    sum makes the same. A reentrant checkpoint's backward is a backward of its own. In-flight copies stay within
    ``HALO_GRAD_BUCKET_MB`` (a copy above it alone), the oldest finishing first. Outside a backward, :func:`reduce_grad`
    itself, as with ``HALO_GRAD_HOOK_ASYNC=0`` everywhere.

    Under ``HALO_GRAD_HOOK_BUCKETS`` the copies pack into flat buffers of that size, each reduced in one collective
    once full, or once the last window's next gradient would not fit, or as the backward ends (inside
    :func:`deferred_grad_reductions`, as it exits), with
    :data:`HOOK_BUCKETS_IN_FLIGHT` in flight: the same divides per element, and on two ranks the same sums. Every rank
    must hook the same gradients in the same order, as a bucket's boundaries follow them."""
    if not GRAD_HOOK_ASYNC or not in_backward_pass():
        reduce_grad(grad, op=op, divisor=divisor, group=group, fp32=fp32)
        return
    if GRAD_HOOK_BUCKETS:
        if not _deferring:
            torch.autograd.Variable._execution_engine.queue_callback(_finish_hook_buckets)
        _take_into_bucket(grad, op, divisor, group, fp32)
        return
    # First, so a refusal leaves the gradient and the queue as they were.
    torch.autograd.Variable._execution_engine.queue_callback(_finish_pending_grads)
    buf = grad.to(dtype=torch.float32 if fp32 else grad.dtype, memory_format=torch.contiguous_format, copy=True)
    grad.zero_()
    while _pending_grads and sum(p.buf.nbytes for p in _pending_grads) + buf.nbytes > BUCKET_MAX_BYTES:
        _finish_pending_grad(_pending_grads.pop(0))
    work = dist.all_reduce(buf, op=op, group=group, async_op=True)
    _pending_grads.append(_PendingGrad(grad, buf, work, divisor))


class SumAcrossGroup(torch.autograd.Function):
    """In-place SUM all-reduce in forward, identity backward, for a partial output each rank of ``group`` holds a share
    of (a rowwise TP linear's, expert-TP's combined MoE output). Hand it a tensor nothing else reads."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):
        dist.all_reduce(x, group=group)
        ctx.mark_dirty(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class SumGradAcrossGroup(torch.autograd.Function):
    """Identity forward; SUM all-reduce of the gradient in backward, for an activation whose consumers are sharded over
    ``group`` (expert-TP's MoE input, TP's MLA rope rows). A hook on the weight would re-reduce per micro-step."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        reduce_grad(grad, group=ctx.group)
        return grad, None


def agree_grad_presence(
    params: list[torch.nn.Parameter], group: dist.ProcessGroup | None = None
) -> list[torch.nn.Parameter]:
    """COLLECTIVE over ``group``: the ``params`` some rank has a gradient for, zero-filled where absent; the rest keep
    ``grad is None``. Grad presence is rank-local (a router tie-break, a text-only batch), so a sweep reducing only its
    own grads would skip a collective its peers enter. ``params`` must be the same list on every rank."""
    if not params:
        return []
    local = [p.grad is not None for p in params]
    device = collective_device()
    full = all(local)
    present = (
        torch.ones(len(params), dtype=torch.uint8, device=device)
        if full
        else torch.tensor(local, dtype=torch.uint8, device=device)
    )
    dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group)
    if full:
        return list(params)
    entering = []
    for param, any_rank_has_grad in zip(params, present.tolist(), strict=True):
        if any_rank_has_grad:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            entering.append(param)
    return entering


def _launch_flat_chunk(
    bucket: list[torch.Tensor], *, op: dist.ReduceOp, group: dist.ProcessGroup | None, fp32: bool
) -> _PendingChunk:
    """Flatten one same-dtype chunk and start its all-reduce. A lone contiguous gradient (a fused expert above the
    bucket cap) reduces in its own storage, since ``torch.cat`` would cost two full copies."""
    if len(bucket) == 1 and bucket[0].is_contiguous():
        flat, scatter = bucket[0].view(-1), False
    else:
        flat, scatter = torch.cat([g.reshape(-1) for g in bucket]), True
    buf = flat.float() if fp32 and flat.dtype != torch.float32 else flat
    work = dist.all_reduce(buf, op=op, group=group, async_op=True)
    return _PendingChunk(bucket, flat, buf, work, scatter)


def _finish_flat_chunk(pending: _PendingChunk, *, divisor: float | None) -> None:
    pending.work.wait()
    _scale_and_write_back(pending.buf, pending.flat, divisor)
    if not pending.scatter:
        return
    offset = 0
    for g in pending.bucket:
        n = g.numel()
        g.copy_(pending.flat[offset : offset + n].view_as(g))
        offset += n


def reduce_grads_bucketed(
    grads: list[torch.Tensor],
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """Reduce many gradients in few collectives per dtype, numerically identical to :func:`reduce_grad` per tensor.
    Every rank of ``group`` must pass matching shapes in the same order so chunk boundaries line up."""
    if not grads:
        return
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
    for grad in grads:
        by_dtype[grad.dtype].append(grad)
    chunks: list[list[torch.Tensor]] = []
    for dtype in sorted(by_dtype, key=str):
        itemsize = torch.empty(0, dtype=dtype).element_size()
        max_numel = max(1, BUCKET_MAX_BYTES // itemsize)
        chunk: list[torch.Tensor] = []
        chunk_numel = 0
        for grad in by_dtype[dtype]:
            # A param above the cap forms its own chunk, never split, so offsets align.
            if chunk and chunk_numel + grad.numel() > max_numel:
                chunks.append(chunk)
                chunk, chunk_numel = [], 0
            chunk.append(grad)
            chunk_numel += grad.numel()
        if chunk:
            chunks.append(chunk)

    with torch.profiler.record_function("grad_sync.reduce_bucketed"):
        inflight: list[_PendingChunk] = []
        for chunk in chunks:
            inflight.append(_launch_flat_chunk(chunk, op=op, group=group, fp32=fp32))
            if len(inflight) >= BUCKET_MAX_INFLIGHT:
                _finish_flat_chunk(inflight.pop(0), divisor=divisor)
        for pending in inflight:
            _finish_flat_chunk(pending, divisor=divisor)
