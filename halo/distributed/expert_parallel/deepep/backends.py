"""DeepEP buffer backends. ``elastic`` (default) is V2 ``ElasticBuffer``, Gin across NVLink domains and NVLink within
one; ``legacy`` is the V1 CUDA-IPC ``Buffer``, intranode only, for long-context ep8 where the elastic combine barrier
races FSDP2's reduce-scatter. The one ``deep_ep`` importer, lazily, since importing it runs ``cuInit``."""

from __future__ import annotations

import itertools
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import lru_cache
from types import ModuleType
from typing import TYPE_CHECKING, Self, get_args

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.config import EPBufferBackend
from halo.distributed.expert_parallel.deepep.capacity import (
    ForwardAgreement,
    arena_capacity,
    capacity_scope,
    ep_dispatch_capacity,
    padded_wire_hidden,
    reject_legacy_backend_topology,
    reject_oversized_dispatch,
)
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_COMBINE_GRAD_NUM_SMS,
    DEEPEP_COMBINE_NUM_SMS,
    DEEPEP_DEFAULT_GPU_TIMEOUT_S,
    DEEPEP_DEFAULT_INTERNODE_NUM_SMS,
    DEEPEP_DISPATCH_NUM_SMS,
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_CAPACITY_DEDUP,
    EP_CPU_AGREE,
    EP_MXFP8_RECV_CACHE,
    EP_UNPADDED_DISPATCH,
)
from halo.env import nccl_timeout
from halo.fallbacks import record_fallback
from halo.hardware import current_device
from halo.kernels.lowp.blocked_mxfp8 import dequantize_rows, nan_carrier, quantize_rows
from halo.kernels.row_pad import pad_rows, warm_row_pad_kernel
from halo.log import warn_once
from halo.runtime.consensus import rank_consensus, rank_max
from halo.runtime.ranks import get_local_world_size, has_process_group, is_global_main_process

if TYPE_CHECKING:
    from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher

logger = logging.getLogger(__name__)

# ``warn_once`` scope of the knob warnings: every MoE layer builds its own backend.
_warned_env: set = set()
# Keys apart the private per-layer arenas built when sharing is off.
_arena_serial = itertools.count()
_deepep_env_configured = False
# The world's CPU gloo group the forward's agreement runs on (HALO_EP_CPU_AGREE), built at the first agreement.
_cpu_world_gloo: list[dist.ProcessGroup] = []


def _gloo_agree_group(group) -> dist.ProcessGroup | None:
    """COLLECTIVE over the world on first use. A CPU gloo group over the world when ``EP_CPU_AGREE`` is on, gloo is
    built in and ``group`` spans the world (building one is a world collective, which every rank's first MoE layer
    reaches together); else None, for the NCCL all-reduce. A build that fails raises: a rank falling back alone would
    run the other collective than its peers and hang. Either NCCL route is an expected fallback, the failed build an
    unexpected one."""
    if not (EP_CPU_AGREE and has_process_group()):
        return None
    if not dist.is_gloo_available():
        record_fallback(
            "ep-cpu-agree-off:no-gloo",
            "HALO_EP_CPU_AGREE is on, but this torch has no gloo: the forward's agreement all-reduces on NCCL, behind "
            "the GPU's queue",
            expected=True,
        )
        return None
    if dist.get_world_size(group) != dist.get_world_size():
        record_fallback(
            "ep-cpu-agree-off:subgroup",
            "The EP group spans %d of %d ranks: the forward's agreement all-reduces on NCCL over it, not on the "
            "world's CPU gloo group",
            dist.get_world_size(group),
            dist.get_world_size(),
            expected=True,
        )
        return None
    if not _cpu_world_gloo:
        try:
            _cpu_world_gloo.append(dist.new_group(backend="gloo", timeout=nccl_timeout()))
        except Exception as error:
            record_fallback(
                "ep-cpu-agree-failed",
                "Building the world's CPU gloo group for the forward's agreement raised %s: %s; the run stops, as a "
                "rank that fell back alone would hang its peers (HALO_EP_CPU_AGREE=0 keeps the NCCL all-reduce)",
                type(error).__name__,
                error,
                expected=False,
            )
            raise
    return _cpu_world_gloo[0]


@lru_cache(maxsize=1)
def deep_ep() -> ModuleType:
    import deep_ep  # noqa: PLC0415 — optional native extension; importing it runs cuInit

    return deep_ep


def deep_ep_available() -> bool:
    try:
        deep_ep()
    except (ImportError, OSError):
        return False
    return True


def _destroy(buffers: list) -> None:
    """COLLECTIVE over each buffer's group: destroy them in order."""
    for buffer in buffers:
        try:
            buffer.destroy()
        except Exception as e:
            record_fallback(
                "deepep-destroy-failed",
                "Failed to destroy DeepEP buffer (%s: %s); its memory and its peers' barrier may outlive it",
                type(e).__name__,
                e,
                expected=False,
            )


class _Arena:
    """One DeepEP buffer shared by every MoE layer dispatching one shape on one EP group: dispatch copies its
    results out and the handle carries the routing layout, so a later layer leaves a pending backward intact."""

    # Every arena, shared or private, in build order: the one registry every free walks.
    _registry: dict[tuple, _Arena] = {}

    def __init__(self, group, key: tuple):
        # Strong ref: the key holds id(group), which the allocator could otherwise recycle.
        self.group = group
        self.key = key
        self.buffer = None
        self._users = 0

    @classmethod
    def is_shared(cls) -> bool:
        return True

    @classmethod
    def acquire(cls, group, *shape) -> Self:
        key = (cls.__name__, id(group), *shape)
        arena = _Arena._registry.get(key) if cls.is_shared() else None
        # The key carries the class name, so anything filed under it is of this class.
        if not isinstance(arena, cls):
            # A private arena is registered too, under a key nothing else can collide with.
            arena = cls(group, key if cls.is_shared() else (*key, next(_arena_serial)), *shape)
            _Arena._registry[arena.key] = arena
        arena._users += 1
        return arena

    def release(self, *, free_buffer: bool) -> None:
        """Drop one layer's claim; with ``free_buffer``, COLLECTIVE over the group, free the buffer once no rank
        claims it. Freeing spins on DeepEP's device-side barrier, so a finalizer passes ``free_buffer=False``."""
        self._users -= 1
        if free_buffer and self._unclaimed_on_every_rank():
            self._free()

    def _unclaimed_on_every_rank(self) -> bool:
        """COLLECTIVE over the group."""
        return rank_consensus(self._users <= 0, group=self.group).all_ok

    def free_retired(self) -> int:
        """COLLECTIVE over the group: destroy buffers earlier grows retired, keeping the live one; returns how many."""
        return 0

    def _free(self) -> None:
        """Destroy every buffer this arena holds (collective; host-aligned callers only)."""
        _Arena._registry.pop(self.key, None)
        _destroy(self._owned_buffers())
        self.buffer = None

    def _owned_buffers(self) -> list:
        return [self.buffer] if self.buffer is not None else []


class _ElasticArena(_Arena):
    """A DeepEP V2 ``ElasticBuffer``: receive-side and grow-only, ``ep_size × tokens/rank × (2·hidden + 4·top_k)``;
    shared only under the capacity dedup, which fixes one capacity for the whole forward."""

    def __init__(self, group, key: tuple, padded_hidden: int, num_topk: int, num_qps: int, deterministic: bool):
        super().__init__(group, key)
        self.padded_hidden = padded_hidden
        self.num_topk = num_topk
        self.num_qps = num_qps
        # DeepEP's deterministic mode places each received token by prefix sums, not an atomic claim.
        self.deterministic = deterministic
        self.capacity = 0
        # A grow retires the old buffer rather than freeing it: an in-flight microbatch's backward may still name
        # it until the optimizer step's backwards are done, where the trainer frees it (free_retired_ep_buffers).
        self._retired: list = []

    @classmethod
    def is_shared(cls) -> bool:
        return EP_CAPACITY_DEDUP

    def ensure(self, needed: int) -> bool:
        """Build or grow the buffer to ``needed`` tokens per rank (collective). True if it (re)built."""
        if self.buffer is not None and needed <= self.capacity:
            return False
        if self.buffer is not None:
            self._retired.append(self.buffer)
            # Logged per EP group: each group grows its own capacity.
            if not has_process_group() or dist.get_rank(group=self.group) == 0:
                logger.info(
                    f"DeepEP arena grew {self.capacity} -> {needed} tokens/rank; the previous arena is "
                    f"retired rather than freed (handles from in-flight microbatches may still name it) "
                    f"and is released once this optimizer step's backwards are done."
                )
        self.buffer = deep_ep().ElasticBuffer(
            self.group,
            num_max_tokens_per_rank=needed,
            hidden=self.padded_hidden,
            num_topk=self.num_topk,
            deterministic=self.deterministic,
            explicitly_destroy=True,
            # Dispatch asserts `num_qps <= num_allocated_qps`; 0 keeps DeepEP's automatic sizing.
            num_allocated_qps=self.num_qps,
            num_gpu_timeout_secs=DEEPEP_GPU_TIMEOUT_S,
        )
        self.capacity = needed
        return True

    def free_retired(self) -> int:
        retired, self._retired = self._retired, []
        _destroy(retired)
        return len(retired)

    def _free(self) -> None:
        super()._free()
        self._retired.clear()
        self.capacity = 0

    def _owned_buffers(self) -> list:
        return [*self._retired, *super()._owned_buffers()]


class _LegacyArena(_Arena):
    """A DeepEP V1 ``Buffer``: a fixed chunked pipeline sized by hidden and ep_size, never grown, so
    every layer on the group shares one whatever the capacity dedup is set to."""

    def __init__(self, group, key: tuple, num_nvl_bytes: int):
        super().__init__(group, key)
        self.num_nvl_bytes = num_nvl_bytes

    def ensure(self) -> bool:
        """Build the buffer on first use (collective). True if it built."""
        if self.buffer is not None:
            return False
        self.buffer = deep_ep().Buffer(
            self.group,
            num_nvl_bytes=self.num_nvl_bytes,
            num_rdma_bytes=0,
            low_latency_mode=False,
            explicitly_destroy=True,
        )
        return True


def _configure_deepep_env(spans_domains: bool) -> None:
    """Set DeepEP's process-global env once: Gin only across NVLink domains unless ``EP_DISABLE_GIN`` is set, and an
    asynchronous pass's tensors held by its event until the wait unless ``EP_AVOID_RECORD_STREAM`` is set."""
    global _deepep_env_configured
    if _deepep_env_configured:
        return
    _deepep_env_configured = True
    # V2 otherwise marks every tensor of an asynchronous pass for DeepEP's stream (record_stream), so the allocator holds
    # each freed block until that stream passes it, and new blocks are reserved meanwhile. Every asynchronous pass here
    # waits for its event before dropping it, so the blocks are safe to reuse once freed.
    if not os.environ.get("EP_AVOID_RECORD_STREAM", "").strip():
        os.environ["EP_AVOID_RECORD_STREAM"] = "1"
    if not os.environ.get("EP_DISABLE_GIN", "").strip():
        os.environ["EP_DISABLE_GIN"] = "0" if spans_domains else "1"
    elif is_global_main_process():
        logger.info(f"DeepEP Gin backend: honoring explicit EP_DISABLE_GIN={os.environ['EP_DISABLE_GIN']}")
    if is_global_main_process():
        backend = "NCCL Gin (RDMA)" if spans_domains else "NVLink intranode (Gin disabled)"
        logger.info(f"DeepEP ElasticBuffer backend: {backend} (EP_DISABLE_GIN={os.environ['EP_DISABLE_GIN']})")


class DeepEPBackend(ABC):
    """A dispatcher's transport: its claim on an arena and the four dispatch/combine ops."""

    # Whether the dispatch can keep its receive counts on the device (``dispatch_forward(sync_free=True)``).
    SUPPORTS_SYNC_FREE: bool = False
    # Whether the dispatch can carry MXFP8 rows (``dispatch_forward(mxfp8=True)``).
    SUPPORTS_MXFP8_DISPATCH: bool = False

    def __init__(self, dispatcher: DeepEPDispatcher):
        self._d = dispatcher
        self._arena: _Arena | None = None

    @property
    def buffer(self):
        return self._arena.buffer if self._arena is not None else None

    @property
    def wire_width(self) -> int:
        """The row width the transport carries."""
        return self._d.hidden_dim

    def wire_rows(self, t: torch.Tensor) -> torch.Tensor:
        """``t`` as the transport takes it in: contiguous rows."""
        return t.contiguous()

    @abstractmethod
    def ensure(
        self, num_tokens: int, num_topk: int, *, deterministic: bool, call_digest: Callable[[], int] | None = None
    ) -> None:
        """COLLECTIVE over the EP group. Build or grow the buffer to serve ``num_tokens`` per rank; the forward's first
        call agrees ``call_digest()`` too (:attr:`call_digest`), where the backend takes one."""

    @abstractmethod
    def dispatch_forward(self, x, topk_idx, topk_weights, *, sync_free: bool = False, mxfp8: bool = False):
        """Dispatch → ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)``; ``recv_counts`` is the
        host-side (token, expert) slots per local expert, exact at DeepEP's default ``expert_alignment`` of 1. With
        ``sync_free`` the host waits for nothing: the receive is sized for the most every rank can send at this
        forward's agreed capacity, the rows past :meth:`valid_receive_rows` hold garbage, and ``recv_counts`` is
        None. With ``mxfp8`` (every rank of the group alike) the rows travel as MXFP8 and ``recv_x`` holds their bf16
        values, laid out as a bf16 receive is."""

    def valid_receive_rows(self, handle) -> torch.Tensor:
        """The received row count of a sync-free dispatch, as a one-element int32 CUDA tensor."""
        raise NotImplementedError(f"{type(self).__name__} has no sync-free dispatch")

    @property
    def capacity_needed(self) -> int:
        """The tokens per rank the last :meth:`ensure` agreed on, which bounds a sync-free receive."""
        return 0

    @property
    def tokens_uniform(self) -> bool:
        """Whether the last :meth:`ensure` found every rank of the group dispatching the same tokens."""
        return False

    @property
    def call_digest(self) -> int | None:
        """The call digest every rank of the group sent this forward, None where they differ."""
        return None

    @abstractmethod
    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle, under: Callable[[], None] | None = None):
        """A dispatch's backward, a combine → ``(grad_x, grad_topk_weights)``. ``under`` is compute that reads neither,
        launched on the current stream while the combine transfers where the backend runs it asynchronously, else
        after it."""

    @abstractmethod
    def combine_forward(self, x, handle):
        """Combine → ``combined_x``. The top-k weights stay home: a combine would only sum and return them alongside,
        and nothing reads that, while sending them costs a remote store per received row."""

    @abstractmethod
    def combine_backward(self, grad_combined_x, handle, *, mxfp8: bool = False):
        """A combine's backward, a dispatch reusing the routing layout ``handle`` carries → ``grad_x``. With ``mxfp8``
        (every rank of the group alike, after a forward dispatch that sent MXFP8 rows) the gradient's rows travel as
        MXFP8 and ``grad_x`` holds their bf16 values, laid out as a bf16 receive is."""

    def combine_forward_under(self, x, handle, under: Callable[[], None]):
        """:meth:`combine_forward` with ``under``, compute that reads neither, launched on the current stream while the
        combine transfers where the backend runs it asynchronously, else after it."""
        combined_x = self.combine_forward(x, handle)
        under()
        return combined_x

    def combine_backward_overlapped(
        self, grad_combined_x, handle, *, mxfp8: bool = False
    ) -> tuple[torch.Tensor, Callable[[], None] | None]:
        """:meth:`combine_backward` left transferring where the backend runs it asynchronously → ``(grad_x, wait)``:
        nothing on the current stream may read ``grad_x`` before ``wait()``, which makes the current stream wait for
        the transfer (and, under ``mxfp8``, widen its rows into ``grad_x``). ``wait`` is None where the transfer has
        already finished on the current stream."""
        return self.combine_backward(grad_combined_x, handle, mxfp8=mxfp8), None

    def destroy(self, *, free_buffer: bool) -> None:
        arena, self._arena = self._arena, None
        if arena is not None:
            arena.release(free_buffer=free_buffer)


class _ElasticBackend(DeepEPBackend):
    """DeepEP V2 ``ElasticBuffer``, the default: grow-only sizing, hidden zero-padded to a multiple of
    256 on the wire and sliced back before results re-enter autograd."""

    SUPPORTS_SYNC_FREE = True
    SUPPORTS_MXFP8_DISPATCH = True

    _arena: _ElasticArena | None

    def __init__(self, dispatcher: DeepEPDispatcher):
        super().__init__(dispatcher)
        self._num_topk = 0
        self._resolved_num_sms = 0
        # The forward combine's and its backward's SMs: no routed-expert compute runs beside those two transfers.
        self._combine_num_sms = 0
        self._combine_grad_num_sms = 0
        self._dispatch_num_sms = 0
        # This forward's agreement: the capacity, which bounds a sync-free receive tighter than the arena's headroom
        # does, whether every rank of the group dispatches the same tokens, and the call digest they all sent.
        self._capacity_needed = 0
        self._tokens_uniform = False
        self._call_digest: int | None = None
        self._padded_hidden = padded_wire_hidden(dispatcher.hidden_dim)
        self._needs_pad = self._padded_hidden != dispatcher.hidden_dim

    def ensure(
        self, num_tokens: int, num_topk: int, *, deterministic: bool, call_digest: Callable[[], int] | None = None
    ) -> None:
        d = self._d
        needed, self._tokens_uniform, self._call_digest = self._resolve_capacity(num_tokens, num_topk, call_digest)
        reject_oversized_dispatch(needed, spans_domains=d.spans_domains)
        self._capacity_needed = needed

        # A changed top-k reshapes the wire and a changed mode (a forward ahead of Trainer.__init__)
        # rebuilds the buffer, so this layer moves to the arena for the new kind.
        mode_changed = self._arena is not None and self._arena.deterministic != deterministic
        new_kind = num_topk != self._num_topk or mode_changed
        if self.buffer is not None and needed <= self._arena.capacity and not new_kind:
            return

        _configure_deepep_env(d.spans_domains)
        if self._arena is not None and new_kind:
            self._arena.release(free_buffer=True)
            self._arena = None
        if self._arena is None:
            self._arena = _ElasticArena.acquire(
                d.dispatch_group, self._padded_hidden, num_topk, DEEPEP_NUM_QPS, deterministic
            )
        # A shared arena already holding `needed` is reused as it is; only a build or grow takes headroom.
        target = needed
        if needed > self._arena.capacity:
            target = arena_capacity(needed, spans_domains=d.spans_domains)
        built = self._arena.ensure(target)
        self._num_topk = num_topk
        self._resolved_num_sms = self._agree_num_sms(num_topk)
        self._combine_num_sms = self._lone_pass_num_sms(DEEPEP_COMBINE_NUM_SMS)
        self._combine_grad_num_sms = self._lone_pass_num_sms(DEEPEP_COMBINE_GRAD_NUM_SMS)
        self._dispatch_num_sms = self._lone_pass_num_sms(DEEPEP_DISPATCH_NUM_SMS)
        if built:
            self._log_built(self._arena.capacity, deterministic)
            if self._needs_pad:
                # Before the first dispatch, so no rank compiles inside DeepEP's barrier, at each dtype of DeepEP's
                # 2-byte transport.
                dtypes = (torch.bfloat16, torch.float16)
                warm_row_pad_kernel(d.hidden_dim, self._padded_hidden, current_device(), dtypes)

    def _resolve_capacity(
        self, num_tokens: int, num_topk: int, call_digest: Callable[[], int] | None = None
    ) -> ForwardAgreement:
        """The arena capacity this forward needs, whether every rank of the group dispatches ``num_tokens``, and the
        ``call_digest()`` every rank sent: the first MoE layer all-reduces them, the rest reuse them."""
        d = self._d
        gid = id(d.dispatch_group)
        cached = capacity_scope.lookup(gid, num_topk) if EP_CAPACITY_DEDUP else None
        if cached is not None:
            # Judged against the group capacity, as per-layer counts are data-dependent per rank: the rank
            # that outgrows it raises while its peers wait in the dispatch for HALO_DEEPEP_GPU_TIMEOUT_SECONDS.
            if num_tokens > cached.capacity:
                raise RuntimeError(
                    f"EP capacity dedup: a MoE layer dispatched {num_tokens} tokens/rank, over the "
                    f"capacity {cached} cached at forward generation {capacity_scope.generation}. Either this "
                    f"model's later MoE layers dispatch more tokens than its first, or this forward "
                    f"never opened a capacity scope of its own (see bump_forward_generation). Set "
                    f"HALO_EP_CAPACITY_DEDUP=0 to size every layer with its own all-reduce."
                )
            return cached
        # The largest and the negated smallest count and digest in one all-reduce.
        digest = call_digest() if call_digest is not None else 0
        gloo = _gloo_agree_group(d.dispatch_group)
        if gloo is not None:
            cap = torch.tensor([num_tokens, -num_tokens, digest, -digest], dtype=torch.int64)
            dist.all_reduce(cap, op=dist.ReduceOp.MAX, group=gloo)
            most, fewest, digest_most, digest_fewest = cap.tolist()
        else:
            cap = torch.tensor([num_tokens, -num_tokens, digest, -digest], device="cuda", dtype=torch.int64)
            dist.all_reduce(cap, op=dist.ReduceOp.MAX, group=d.dispatch_group)
            most, fewest, digest_most, digest_fewest = cap.tolist()
        # 0 is what an ask without a digest sends: a forward whose first MoE layer runs outside a graphed checkpoint (a
        # layer the recompute plan unchecks) agrees on no call, so none of its blocks replays.
        agreed_digest = digest_most if digest_most == -digest_fewest and digest_most != 0 else None
        agreement = ForwardAgreement(ep_dispatch_capacity(most), most == -fewest, agreed_digest)
        if EP_CAPACITY_DEDUP:
            capacity_scope.store(d.dispatch_group, gid, num_topk, agreement)
        return agreement

    def _agree_num_sms(self, num_topk: int) -> int:
        """``HALO_DEEPEP_NUM_SMS``, else COLLECTIVE over the dispatch group, at a build, grow or first attach every rank
        of it makes alike: the fewest SMs any rank's DeepEP picks, as a dispatch's ranks launch the same channels and a
        rank's zero-division fallback is its own."""
        if DEEPEP_NUM_SMS:
            return DEEPEP_NUM_SMS
        try:
            picked = self.buffer.get_theoretical_num_sms(self._d.num_experts, num_topk)
        except ZeroDivisionError:
            # Seen on some cross-NVLink-domain Blackwell topologies.
            record_fallback(
                "deepep-num-sms-default",
                "DeepEP get_theoretical_num_sms hit a zero-division on this inter-node topology; falling back to "
                "num_sms=%d (override with HALO_DEEPEP_NUM_SMS).",
                DEEPEP_DEFAULT_INTERNODE_NUM_SMS,
                expected=False,
            )
            picked = DEEPEP_DEFAULT_INTERNODE_NUM_SMS
        most, negated_fewest = rank_max([picked, -picked], group=self._d.dispatch_group)
        if most != -negated_fewest:
            record_fallback(
                "deepep-num-sms-disagree",
                "DeepEP picked from %d to %d SMs across the dispatch group's ranks (this rank %d); every rank takes %d, "
                "as a dispatch's ranks launch the same channels",
                -negated_fewest,
                most,
                picked,
                -negated_fewest,
                expected=False,
            )
        return -negated_fewest

    def _lone_pass_num_sms(self, requested: int) -> int:
        """The SMs of a pass no routed-expert compute runs beside: ``requested`` within one NVLink domain; the
        dispatch's count across domains, whose channel tables it cuts, at 0, or under ``HALO_DEEPEP_NUM_SMS``."""
        if DEEPEP_NUM_SMS or not requested or self._d.spans_domains:
            return self._resolved_num_sms
        return requested

    def _log_built(self, capacity: int, deterministic: bool) -> None:
        d = self._d
        mode = "inter-node (Gin)" if d.spans_domains else "intra-node (NVLink)"
        ep_tp = d.ep_config.expert_tp_size
        tp_info = f", expert_tp={ep_tp}" if ep_tp > 1 else ""
        pad_info = f", hidden_padded={self._padded_hidden}" if self._needs_pad else ""
        scope = "shared by every MoE layer" if self._arena.is_shared() else "private to this layer"
        det_info = ", deterministic dispatch" if deterministic else ""
        logger.info(
            f"DeepEP ElasticBuffer ({mode}, {scope}): ep_size={d.ep_size}, hidden={d.hidden_dim}"
            f"{pad_info}, num_max_tokens_per_rank={capacity}, num_sms={self._resolved_num_sms} (dispatch "
            f"{self._dispatch_num_sms}, combine {self._combine_num_sms}, its backward {self._combine_grad_num_sms})"
            f"{tp_info}"
            f"{det_info}"
        )

    def dispatch_forward(self, x, topk_idx, topk_weights, *, sync_free=False, mxfp8=False, keep_mxfp8=False):
        if mxfp8 and sync_free:
            raise ValueError("The MXFP8 dispatch runs where the receive counts reach the host, not sync-free.")
        # MXFP8 rows ride unpadded: H e4m3 bytes plus H / 32 scales packed four to an int32 are 16-byte aligned.
        payload = quantize_rows(x.contiguous(), packed=True) if mxfp8 else x if EP_UNPADDED_DISPATCH else self._pad(x)
        recv_x, recv_topk_idx, recv_topk_weights, handle, _ = self.buffer.dispatch(
            payload,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=self._d.num_experts,
            # Every rank of the group passes the same value: the agreed capacity, or the arena's.
            num_max_tokens_per_rank=self._capacity_needed if sync_free else self._arena.capacity,
            num_sms=self._dispatch_num_sms,
            num_qps=DEEPEP_NUM_QPS,
            do_cpu_sync=not sync_free,
        )
        recv_counts = None if sync_free else tuple(handle.num_recv_tokens_per_expert_list)
        if mxfp8:
            if keep_mxfp8 and EP_MXFP8_RECV_CACHE and recv_x[0].shape[0] > 0:
                # Kept packed for the quack expert FFN, which gathers them as MXFP8: the receive is a NaN carrier, the
                # rows reach the dispatcher (DeepEPDispatcher.dispatch) on the side.
                self._d._last_mxfp8_recv = recv_x
                carrier = nan_carrier(recv_x[0].shape, x.dtype, x.device)
                return carrier, recv_topk_idx, recv_topk_weights, handle, recv_counts
            # Widened at the wire width, as a bf16 receive lies, so the rows' consumers see one layout.
            recv_x = dequantize_rows(*recv_x, width=self._padded_hidden)
        return self._slice(recv_x), recv_topk_idx, recv_topk_weights, handle, recv_counts

    @property
    def capacity_needed(self) -> int:
        return self._capacity_needed

    @property
    def tokens_uniform(self) -> bool:
        return self._tokens_uniform

    @property
    def call_digest(self) -> int | None:
        return self._call_digest

    def valid_receive_rows(self, handle) -> torch.Tensor:
        # Inclusive prefix sum over the source ranks: its last element is every row received.
        return handle.psum_num_recv_tokens_per_scaleup_rank[-1:]

    # ``num_qps`` is passed on the combines too: a combine inherits only ``num_sms`` from the handle and
    # recomputes the QP count, so without it the knob would cover only the dispatch half.

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle, under=None):
        # The combine kernels go first on DeepEP's high-priority stream, so `under` fills the SMs they leave.
        grad_x, grad_w, event = self.buffer.combine(
            self._pad(grad_recv_x),
            handle=handle,
            topk_weights=grad_recv_topk_weights,
            # Explicit: the handle carries the forward dispatch's count, and this pass shares the SMs with `under`.
            num_sms=self._resolved_num_sms,
            num_qps=DEEPEP_NUM_QPS,
            async_with_compute_stream=under is not None,
        )
        if under is not None:
            try:
                under()
            finally:
                # Even past a raise, the current stream must not reuse what the combine still reads or writes.
                event.current_stream_wait()
        return self._slice(grad_x), grad_w

    def combine_forward(self, x, handle):
        combined_x, _, _ = self.buffer.combine(
            self._pad(x),
            handle=handle,
            num_sms=self._combine_num_sms,
            num_qps=DEEPEP_NUM_QPS,
        )
        return self._slice(combined_x)

    def combine_forward_under(self, x, handle, under):
        # The combine kernels go first on DeepEP's high-priority stream, so `under` fills the SMs they leave.
        combined_x, _, event = self.buffer.combine(
            self._pad(x),
            handle=handle,
            num_sms=self._combine_num_sms,
            num_qps=DEEPEP_NUM_QPS,
            async_with_compute_stream=True,
        )
        try:
            under()
        finally:
            # Even past a raise, the current stream must not reuse what the combine still reads or writes.
            event.current_stream_wait()
        return self._slice(combined_x)

    def combine_backward(self, grad_combined_x, handle, *, mxfp8=False):
        return self._combine_backward(grad_combined_x, handle, overlapped=False, mxfp8=mxfp8)[0]

    def combine_backward_overlapped(self, grad_combined_x, handle, *, mxfp8=False):
        return self._combine_backward(grad_combined_x, handle, overlapped=True, mxfp8=mxfp8)

    def _combine_backward(self, grad_combined_x, handle, *, overlapped: bool, mxfp8: bool):
        if mxfp8:
            payload = quantize_rows(grad_combined_x.contiguous(), packed=True)
        else:
            payload = grad_combined_x if EP_UNPADDED_DISPATCH else self._pad(grad_combined_x)
        # num_sms must be explicit here: a handle-reuse dispatch resolves it too late, so 0 raises NoneType % int.
        grad_x, _, _, _, event = self.buffer.dispatch(
            payload,
            handle=handle,
            num_sms=self._combine_grad_num_sms,
            num_qps=DEEPEP_NUM_QPS,
            async_with_compute_stream=overlapped,
        )
        if not mxfp8:
            return self._slice(grad_x), event.current_stream_wait if overlapped else None
        # The bf16 rows land in a buffer allocated now, at the wire width as a bf16 receive lies, and are written once
        # the transfer is in: an overlapped caller's wait widens them, after the stream waits for the transfer.
        q, packs = grad_x
        widened = torch.empty((q.shape[0], self._padded_hidden), dtype=torch.bfloat16, device=q.device)
        if not overlapped:
            return self._slice(dequantize_rows(q, packs, out=widened)), None

        def wait(sent=payload) -> None:
            # ``sent``, the quantized rows the transfer reads, stays referenced until the stream waits for it.
            event.current_stream_wait()
            dequantize_rows(q, packs, out=widened)

        return self._slice(widened), wait

    @property
    def wire_width(self) -> int:
        return self._padded_hidden

    def wire_rows(self, t: torch.Tensor) -> torch.Tensor:
        # The pad pass reads rows at their own stride, so unit-strided rows need no contiguous copy first.
        if self._needs_pad and t.dim() == 2 and t.stride(-1) == 1:
            return t
        return t.contiguous()

    def _pad(self, t: torch.Tensor) -> torch.Tensor:
        """Zero-pad the feature dim to the wire width in one pass (``F.pad`` makes two). Rows already laid out at the
        wire width (the quack expert FFN writes its combine's rows so) are taken as they lie: the columns past the
        hidden width ride the wire and are dropped after it."""
        if not self._needs_pad:
            return t
        padded = self._padded_hidden
        if (
            t.dim() == 2
            and t.stride() == (padded, 1)
            and (t.storage_offset() + t.shape[0] * padded) * t.element_size() <= t.untyped_storage().nbytes()
        ):
            return t.as_strided((t.shape[0], padded), (padded, 1))
        return pad_rows(t, padded)

    def _slice(self, t: torch.Tensor) -> torch.Tensor:
        """Drop the wire padding as a view: every consumer reads the padded row stride like a contiguous row."""
        if not self._needs_pad:
            return t
        return t[..., : self._d.hidden_dim]


class _LegacyBackend(DeepEPBackend):
    """DeepEP V1 ``Buffer`` (CUDA IPC over NVLink), intranode only: a token-count-independent chunked
    pipeline with no NVLink spin barrier, built once, no hidden padding."""

    _arena: _LegacyArena | None

    def __init__(self, dispatcher: DeepEPDispatcher):
        super().__init__(dispatcher)
        if DEEPEP_NUM_QPS:
            warn_once(
                logger,
                _warned_env,
                "legacy_num_qps",
                "HALO_DEEPEP_NUM_QPS=%d is ignored under ep_buffer_backend='legacy': the V1 buffer is "
                "intranode CUDA-IPC and takes no per-call queue-pair count. It applies to the default "
                "'elastic' backend only.",
                DEEPEP_NUM_QPS,
            )
        # The parsed value, not the variable's presence: compose's ``${VAR:-}`` and a blank ``--env-file`` line
        # export the name empty, which resolves to the default.
        if DEEPEP_GPU_TIMEOUT_S != DEEPEP_DEFAULT_GPU_TIMEOUT_S:
            warn_once(
                logger,
                _warned_env,
                "legacy_gpu_timeout",
                "HALO_DEEPEP_GPU_TIMEOUT_SECONDS is ignored under ep_buffer_backend='legacy': the V1 "
                "buffer's ctor takes no timeout (its CUDA-IPC path has no NVLink spin barrier). It "
                "applies to the default 'elastic' backend only.",
            )

    def ensure(
        self, num_tokens: int, num_topk: int, *, deterministic: bool, call_digest: Callable[[], int] | None = None
    ) -> None:
        # V1 places received tokens at offsets prefix-summed over source rank and channel, so the
        # receive order is fixed whatever ``deterministic`` asks.
        if self.buffer is not None:
            return
        d = self._d
        # The size hint takes a per-token byte size (bf16), not a token count.
        hidden_bytes = d.hidden_dim * 2
        num_nvl_bytes = 0
        buffer_cls = deep_ep().Buffer
        if DEEPEP_NUM_SMS:
            # V1 carries the SM count in its per-rank-count Config tables, so the pin lands before they
            # are read; DeepEP asserts an even count, surfaced here as a config error.
            if DEEPEP_NUM_SMS % 2:
                raise ValueError(
                    f"HALO_DEEPEP_NUM_SMS={DEEPEP_NUM_SMS} must be even on ep_buffer_backend='legacy' "
                    f"(DeepEP V1 splits SMs into send/recv channel pairs)."
                )
            buffer_cls.set_num_sms(DEEPEP_NUM_SMS)
        for cfg in (buffer_cls.get_dispatch_config(d.ep_size), buffer_cls.get_combine_config(d.ep_size)):
            num_nvl_bytes = max(num_nvl_bytes, cfg.get_nvl_buffer_size_hint(hidden_bytes, d.ep_size))
        # The byte size is the whole shape: it already folds in hidden, ep_size and the SM pin.
        self._arena = _LegacyArena.acquire(d.dispatch_group, num_nvl_bytes)
        if self._arena.ensure():
            logger.info(
                f"DeepEP legacy Buffer (intranode CUDA-IPC, shared by every MoE layer): "
                f"ep_size={d.ep_size}, hidden={d.hidden_dim}, num_nvl_bytes={num_nvl_bytes:,} "
                f"(token-count-independent buffer)"
            )

    def dispatch_forward(self, x, topk_idx, topk_weights, *, sync_free=False, mxfp8=False):
        if sync_free or mxfp8:
            raise NotImplementedError("The legacy V1 buffer has no sync-free or MXFP8 dispatch")
        n_per_rank, n_per_rdma, n_per_expert, is_in_rank, _ = self.buffer.get_dispatch_layout(
            topk_idx, self._d.num_experts
        )
        recv_x, recv_topk_idx, recv_topk_weights, recv_counts, handle, _ = self.buffer.dispatch(
            x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_tokens_per_rank=n_per_rank,
            num_tokens_per_rdma_rank=n_per_rdma,
            is_token_in_rank=is_in_rank,
            num_tokens_per_expert=n_per_expert,
        )
        return recv_x, recv_topk_idx, recv_topk_weights, handle, tuple(recv_counts)

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle, under=None):
        grad_x, grad_w, _ = self.buffer.combine(grad_recv_x, handle=handle, topk_weights=grad_recv_topk_weights)
        if under is not None:
            under()
        return grad_x, grad_w

    def combine_forward(self, x, handle):
        combined_x, _, _ = self.buffer.combine(x, handle=handle)
        return combined_x

    def combine_backward(self, grad_combined_x, handle, *, mxfp8=False):
        if mxfp8:
            raise NotImplementedError("The legacy V1 buffer has no MXFP8 dispatch")
        grad_x, _, _, _, _, _ = self.buffer.dispatch(grad_combined_x, handle=handle)
        return grad_x


def build_ep_backend(dispatcher: DeepEPDispatcher, backend: str) -> DeepEPBackend:
    """A legacy one is checked against the dispatch group first, the backstop for a hand-built ``EPConfig``."""
    if backend not in get_args(EPBufferBackend):
        expected = ", ".join(repr(name) for name in sorted(get_args(EPBufferBackend)))
        raise ValueError(f"Unknown ep_buffer_backend={backend!r}; expected one of {expected}.")
    if backend != "legacy":
        return _ElasticBackend(dispatcher)
    reject_legacy_backend_topology(
        dispatcher.ep_size,
        is_cross_node=dispatcher.spans_domains,
        gpus_per_node=get_local_world_size(),
        scope=f"expert_parallel_size={dispatcher.ep_size}, cross-node={dispatcher.spans_domains}",
    )
    return _LegacyBackend(dispatcher)


def free_unclaimed_ep_buffers() -> int:
    """COLLECTIVE over each arena's EP group; call after a barrier. Free every buffer no MoE layer on any rank of its
    group claims, in build order; returns how many. Sweeps up claims the GC dropped, which a finalizer cannot free."""
    unclaimed = [arena for arena in _Arena._registry.values() if arena._unclaimed_on_every_rank()]
    for arena in unclaimed:
        arena._free()
    return len(unclaimed)


def free_retired_ep_buffers() -> int:
    """COLLECTIVE over each arena's EP group: destroy every arena's retired buffers in build order; returns how many.
    Call on every rank once a step's backwards are done, when no handle names a retired buffer. A grow reaches the
    group's all-reduced capacity, so every rank retired the same buffers."""
    return sum(arena.free_retired() for arena in list(_Arena._registry.values()))


def free_all_ep_buffers() -> None:
    """COLLECTIVE over each arena's EP group; teardown only. Free every arena, claimed or not, in build
    order, which every rank of a group shares whatever its collector reclaimed."""
    for arena in list(_Arena._registry.values()):
        arena._free()
    for group in _cpu_world_gloo:
        dist.destroy_process_group(group)
    _cpu_world_gloo.clear()
