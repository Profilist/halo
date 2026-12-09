"""The DeepEP token dispatcher, its dispatch/combine autograd functions and their checkpoint-recompute replay."""

from __future__ import annotations

import contextlib
import logging
import sys
import weakref
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import (
    DeepEPBackend,
    build_ep_backend,
    deep_ep,
    deep_ep_available,
    free_all_ep_buffers,
)
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.deepep.settings import (
    EP_CAPACITY_DEDUP,
    EP_GRAPH_OVERLAP,
    EP_MXFP8_BACKWARD_DISPATCH,
    EP_MXFP8_DISPATCH,
    EP_MXFP8_DISPATCH_MIN_TOKENS,
    EP_OVERLAP_MIN_TOKENS,
    EP_WGRAD_OVERLAP,
)
from halo.env import env_flag
from halo.fallbacks import record_fallback
from halo.kernels.deferred_weight_grads import (
    is_capturing_deferred_weight_grads,
    open_weight_grad_window,
    take_deferred_weight_grads,
)
from halo.kernels.lowp.blocked_mxfp8 import PACKED_SCALE_COLUMNS
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Holds one entry once this process sent a backward dispatch's gradient as MXFP8 rows and logged it.
_mxfp8_gradient_logged: set[str] = set()

# Dispatchers holding a claim, which teardown drops. Weak, so it follows each rank's garbage collector and never
# decides which buffers are freed or in what order.
_live_dispatchers: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


class AgreedDispatch(NamedTuple):
    """A forward's dispatch as its group agreed on it: the transport buffer, the tokens per rank it is sized for (the
    largest count on any rank, aligned), whether every rank dispatches the same count, and the call digest every rank
    sent with the forward's first ask, None where they differ."""

    buffer: object
    capacity: int
    tokens_uniform: bool
    call_digest: int | None


def _deterministic_dispatch() -> bool:
    """HF's ``Trainer.__init__`` turns torch's deterministic mode on for ``full_determinism``."""
    return torch.are_deterministic_algorithms_enabled()


# Drop DeepEP's cached combine output from the reentrant recompute scope when the caller's downstream sum discards its
# value (``_OUTPUT_IS_RESIDUAL_TERM``): frees ~3.95 GiB at 32k tokens / ~5.93 GiB at 49k across 23 MoE layers. 0 keeps it.
EP_DROP_DEAD_COMBINED = env_flag("HALO_EP_DROP_DEAD_COMBINED", True)


def _unused_combined_placeholder(spec: tuple[torch.Size, torch.dtype, torch.device]) -> torch.Tensor:
    """Zero-byte-overhead stride-0 view matching ``spec`` for a reentrant recompute whose value is never read."""
    shape, dtype, device = spec
    return torch.empty(1, dtype=dtype, device=device).expand(shape)


def _release_uninitialized_memory_fill() -> None:
    """Switch off ``fill_uninitialized_memory`` under deterministic mode, for the process: DeepEP asserts the two are
    not on together (the fill races its communication-stream allocations)."""
    if torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory:
        torch.utils.deterministic.fill_uninitialized_memory = False
        if is_global_main_process():
            logger.warning(
                "Deterministic algorithms are on with an EP model: setting "
                "torch.utils.deterministic.fill_uninitialized_memory=False for the rest of the process, "
                "which DeepEP's dispatch and combine require under deterministic mode."
            )


def _dispatch_backward(ctx, grad_recv_x: torch.Tensor, grad_recv_topk_weights) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of a dispatch: a combine over the layout cached on ``ctx.handle``, with the expert weight gradients
    the layer's backward deferred computed while it transfers."""
    backend = ctx.dispatcher.backend
    grad_x, grad_topk_weights = backend.dispatch_backward(
        backend.wire_rows(grad_recv_x), grad_recv_topk_weights, ctx.handle, under=take_deferred_weight_grads()
    )
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x, grad_topk_weights


def _combine_backward(ctx, grad_combined_x: torch.Tensor, pending: _PendingTransfer | None = None) -> torch.Tensor:
    """The gradient of a combine: a dispatch over the layout cached on ``ctx.handle``. It opens the window in which the
    layer's expert backward defers its weight GEMMs to the dispatch's backward: in a graphed block's backward only
    under ``HALO_EP_GRAPH_OVERLAP``, into the capture's collecting scope. With ``pending`` the dispatch is left
    transferring and ``pending`` waits for it, so what backward reaches before the expert output's gradient runs under
    it."""
    backend = ctx.dispatcher.backend
    if pending is None:
        grad_x = backend.combine_backward(grad_combined_x.contiguous(), ctx.handle, mxfp8=ctx.mxfp8_gradient)
    else:
        grad_x, pending.wait = backend.combine_backward_overlapped(
            grad_combined_x.contiguous(), ctx.handle, mxfp8=ctx.mxfp8_gradient
        )
        # The wait runs by this backward's end even where nothing reads the gradient: the transfer's tensors (held on
        # its event, EP_AVOID_RECORD_STREAM) must not return to the allocator while it runs.
        torch.autograd.Variable._execution_engine.queue_callback(pending.finish)
    # A graphed block's backward (its capture and the eager passes before it) runs under ``torch.autograd.grad``, where
    # the weight gradients defer only into the graphs' collecting scope, and only under HALO_EP_GRAPH_OVERLAP.
    if EP_WGRAD_OVERLAP and grad_combined_x.shape[0] >= EP_OVERLAP_MIN_TOKENS:
        capturing, collecting = torch.cuda.is_current_stream_capturing(), is_capturing_deferred_weight_grads()
        if not (capturing or collecting) or (EP_GRAPH_OVERLAP and collecting):
            open_weight_grad_window(queue_callback=not capturing)
    if grad_x.dtype != ctx.input_dtype:
        if pending is not None:
            pending.finish()  # the cast reads the received rows
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x


class _PendingTransfer:
    """The dispatch an overlapped combine's backward left transferring, which the expert output's gradient waits for."""

    __slots__ = ("wait",)

    def __init__(self):
        self.wait: Callable[[], None] | None = None

    def finish(self) -> None:
        """Make the current stream wait for the transfer, once."""
        wait, self.wait = self.wait, None
        if wait is not None:
            wait()


class _AwaitTransferFunction(torch.autograd.Function):
    """The identity on an overlapped combine's input; its backward makes the stream wait for the gradient's transfer
    before the expert backward reads it."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, pending: _PendingTransfer):
        ctx.pending = pending
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_x):
        ctx.pending.finish()
        return grad_x, None


class DeepEPDispatchFunction(torch.autograd.Function):
    """DeepEP dispatch; its backward is a combine. The handle and receive counts pass through as non-tensor outputs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        dispatcher,
        sync_free,
        mxfp8,
        keep_mxfp8=False,
    ):
        x = x.contiguous()
        topk_idx = topk_idx.contiguous().to(deep_ep().topk_idx_t)
        # DeepEP asserts contiguous float32 top-k weights.
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.backend.dispatch_forward(
            x, topk_idx, topk_weights, sync_free=sync_free, mxfp8=mxfp8, keep_mxfp8=keep_mxfp8
        )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle, grad_recv_counts):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None, None, None, None


class DeepEPCombineFunction(torch.autograd.Function):
    """DeepEP combine; its backward is a dispatch reusing the layout ``handle`` carries, of MXFP8 rows under
    ``mxfp8_gradient``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, dispatcher, mxfp8_gradient):
        combined_x = dispatcher.backend.combine_forward(dispatcher.backend.wire_rows(x), handle)
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.mxfp8_gradient = mxfp8_gradient
        return combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        return _combine_backward(ctx, grad_combined_x), None, None, None, None


class ReplayDispatchFunction(torch.autograd.Function):
    """A dispatch replayed from its cached results during the GC recompute; its backward is the combine."""

    @staticmethod
    def forward(
        ctx,
        x,
        topk_idx,
        topk_weights,
        dispatcher,
        cached_recv_x,
        cached_recv_topk_idx,
        cached_recv_topk_weights,
        cached_handle,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = cached_handle
        ctx.input_dtype = x.dtype
        return cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None, None, None, None, None


class ReplayCombineFunction(torch.autograd.Function):
    """A combine replayed from its cached result during the GC recompute; its backward is the dispatch, in the format
    its first pass chose."""

    @staticmethod
    def forward(ctx, x, topk_weights, handle, dispatcher, cached_combined_x, mxfp8_gradient):
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.mxfp8_gradient = mxfp8_gradient
        return cached_combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        return _combine_backward(ctx, grad_combined_x), None, None, None, None, None


class OverlappedCombineFunction(torch.autograd.Function):
    """A combine whose rows already transferred with compute under it, or a recompute's replay of one; its backward is
    the dispatch of the gradient, left transferring for ``pending``. Built after that compute, so backward reaches it
    first and the compute's own backward, which sits between it and ``pending``'s wait, runs under the dispatch."""

    @staticmethod
    def forward(ctx, x, topk_weights, handle, dispatcher, combined_x, pending, mxfp8_gradient):
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.pending = pending
        ctx.mxfp8_gradient = mxfp8_gradient
        return combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        return _combine_backward(ctx, grad_combined_x, ctx.pending), None, None, None, None, None, None


class DeepEPDispatcher:
    """One MoE layer's token dispatcher. At ``ep_size <= 1`` every expert is local (and DeepEP cannot run), so dispatch
    and combine are the identity and no backend is built."""

    # The handle of this layer's last dispatch whose combine's backward sends MXFP8 rows, until that combine runs.
    _mxfp8_gradient_handle: object | None = None
    # A dispatch's packed MXFP8 receive, which the backend hands over beside its NaN carrier, read once by dispatch.
    _last_mxfp8_recv: tuple[torch.Tensor, torch.Tensor] | None = None

    def __init__(self, ep_config: EPConfig, num_experts: int, hidden_dim: int):
        self.ep_config = ep_config
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        # Under expert TP each ETP group dispatches within its own sub-EP group; without it this is the EP group.
        self.dispatch_group = ep_config.dispatch_ep_group
        self.ep_size = ep_config.ep_size
        self.spans_domains = ep_config.spans_domains
        self._noop = self.ep_size <= 1
        self._live = False
        self.backend: DeepEPBackend | None = None
        # The last agreement and what it was for: (forward generation, tokens, top-k). The layer asks before its
        # dispatch whether to keep the counts on the device, to overlap and to replay, and the dispatch asks again.
        self._agreed: tuple[tuple[int, int, int], AgreedDispatch] | None = None

        if self._noop:
            if is_global_main_process():
                logger.info(f"DeepEPDispatcher (noop): all experts local, ep_size={self.ep_size}")
            return
        if not deep_ep_available():
            raise ImportError(
                "DeepEP is required for Expert Parallelism but is not installed. "
                "See agent-docs/infrastructure/deepep.md for installation instructions."
            )
        self.backend = build_ep_backend(self, ep_config.ep_buffer_backend)

    @property
    def supports_sync_free(self) -> bool:
        return self.backend is not None and self.backend.SUPPORTS_SYNC_FREE

    @property
    def wire_width(self) -> int:
        """The row width the combine and the dispatch's backward carry: the hidden width, padded where the backend
        pads it."""
        return self.hidden_dim if self.backend is None else self.backend.wire_width

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        owner: nn.Module,
        sync_free: bool = False,
        mxfp8: bool = False,
        keep_mxfp8: bool = False,
    ):
        """Dispatch tokens to their experts' ranks →
        ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)``; the identity in no-op mode. In a recompute
        scope the original pass caches its results under ``owner`` and the recompute replays them, since a second
        DeepEP dispatch invalidates the original backward's handle and corrupts every gradient. ``sync_free``: see
        :meth:`DeepEPBackend.dispatch_forward`. ``mxfp8``, a layer whose experts take MXFP8 operands, sends the rows as
        MXFP8 where :meth:`dispatches_mxfp8` says so; ``keep_mxfp8`` (``HALO_EP_MXFP8_RECV_CACHE``) then keeps a non-empty
        receive packed, ``recv_x`` its NaN carrier holding the packed rows as ``_halo_mxfp8_recv``, in the recompute's
        replay too."""
        if self._noop:
            return x, topk_idx, topk_weights, None, None
        scope = active_recompute_scope()
        if scope is None and owner.training and in_backward_pass():
            raise RuntimeError(
                f"{type(owner).__name__}: training forward inside backward with no EP checkpoint "
                f"scope — gradient checkpointing was re-enabled without install_recompute_scopes "
                f"(TRL's disable_gradient_checkpointing context manager re-installs a bare "
                f"checkpoint on exit). A second DeepEP dispatch here corrupts every gradient."
            )
        slot = scope.slot(owner, "dispatch") if scope is not None else None
        if scope is not None and scope.is_recompute:
            replayed = ReplayDispatchFunction.apply(
                x,
                topk_idx,
                topk_weights,
                self,
                slot["recv_x"],
                slot["recv_topk_idx"],
                slot["recv_topk_weights"],
                slot["handle"],
            )
            if (mxfp8_recv := slot.get("mxfp8_recv")) is not None:
                replayed[0]._halo_mxfp8_recv = mxfp8_recv
            return (*replayed, slot["recv_counts"])
        agreed = self.agree_dispatch(x.shape[0], topk_idx.shape[1])
        mxfp8 = mxfp8 and self.dispatches_mxfp8(agreed, sync_free=sync_free)
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = DeepEPDispatchFunction.apply(
            x, topk_idx, topk_weights, self, sync_free, mxfp8, keep_mxfp8
        )
        self._mxfp8_gradient_handle = handle if mxfp8 and EP_MXFP8_BACKWARD_DISPATCH else None
        mxfp8_recv = self._last_mxfp8_recv
        self._last_mxfp8_recv = None
        if mxfp8_recv is not None:
            recv_x._halo_mxfp8_recv = mxfp8_recv
        if slot is not None:
            # Detached aliases, not clones: DeepEP's copy epilogue lands every result in an allocator-owned
            # tensor (never a view of the shared arena) and nothing downstream writes into them in place.
            slot.update(
                recv_x=recv_x.detach(),
                mxfp8_recv=mxfp8_recv,
                recv_topk_idx=recv_topk_idx.detach() if recv_topk_idx is not None else None,
                recv_topk_weights=recv_topk_weights.detach() if recv_topk_weights is not None else None,
                handle=handle,
                recv_counts=recv_counts,
            )
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    def dispatches_mxfp8(self, agreed: AgreedDispatch, *, sync_free: bool) -> bool:
        """Whether a dispatch of a layer whose experts take MXFP8 operands sends MXFP8 rows: under
        ``HALO_EP_MXFP8_DISPATCH``, on a backend that carries them, off the sync-free path, at a hidden width whole
        packed scale words cover (``PACKED_SCALE_COLUMNS``, as the rows carry four 32-column scales to an int32), and
        where the group agreed on at least ``HALO_EP_MXFP8_DISPATCH_MIN_TOKENS`` tokens per rank. Every input is the
        layer's or the group's own agreement, so every rank answers alike. The first gate that keeps the rows bf16 is
        an expected fallback."""
        if not (EP_MXFP8_DISPATCH and self.backend.SUPPORTS_MXFP8_DISPATCH):
            record_fallback(
                "mxfp8-dispatch-off:setup",
                "Dispatches send bf16 rows: HALO_EP_MXFP8_DISPATCH is off or the backend carries no MXFP8 rows",
                expected=True,
            )
            return False
        if sync_free:
            record_fallback(
                "mxfp8-dispatch-off:sync-free", "A sync-free dispatch sends bf16 rows, not MXFP8", expected=True
            )
            return False
        if self.hidden_dim % PACKED_SCALE_COLUMNS != 0:
            record_fallback(
                "mxfp8-dispatch-off:width",
                "Dispatches send bf16 rows: a hidden width of %d is off whole packed scale words (%d columns)",
                self.hidden_dim,
                PACKED_SCALE_COLUMNS,
                expected=True,
            )
            return False
        if agreed.capacity < EP_MXFP8_DISPATCH_MIN_TOKENS:
            record_fallback(
                "mxfp8-dispatch-off:tokens",
                "A dispatch of %d tokens per rank, below HALO_EP_MXFP8_DISPATCH_MIN_TOKENS=%d, sends bf16 rows",
                agreed.capacity,
                EP_MXFP8_DISPATCH_MIN_TOKENS,
                expected=True,
            )
            return False
        return True

    def _sends_mxfp8_gradient(self, handle: object, slot: dict | None) -> bool:
        """Whether the backward of the combine over ``handle`` dispatches the gradient as MXFP8 rows
        (``HALO_EP_MXFP8_BACKWARD_DISPATCH``): only after a forward dispatch over that handle sent MXFP8 rows, so the
        group answers alike under :meth:`dispatches_mxfp8`'s gates. Asked once by the combine's first pass, which hands
        the answer to its recompute's replay in ``slot``."""
        sends = handle is not None and handle is self._mxfp8_gradient_handle
        self._mxfp8_gradient_handle = None
        if slot is not None:
            slot["mxfp8_gradient"] = sends
        if sends and not _mxfp8_gradient_logged:
            _mxfp8_gradient_logged.add("sent")
            if is_global_main_process():
                logger.info("A backward dispatch sends its gradient as MXFP8 rows (HALO_EP_MXFP8_BACKWARD_DISPATCH).")
        return sends

    def agree_dispatch(
        self, num_tokens: int, num_topk: int, *, call_digest: Callable[[], int] | None = None
    ) -> AgreedDispatch:
        """COLLECTIVE over the EP group, once per forward: build or grow the buffer a dispatch of ``num_tokens`` tokens
        by ``num_topk`` experts takes, as the dispatch does first, and return what every rank agreed on, with
        ``call_digest()`` if this is the forward's first ask. Asked again in the same forward for the same dispatch,
        with the capacity deduplicated per forward, it answers from the first ask without a second look at the buffer:
        the per-forward capacity cannot grow it, and every rank asks alike."""
        key = (capacity_scope.generation, num_tokens, num_topk)
        agreed = self._agreed
        if EP_CAPACITY_DEDUP and agreed is not None and agreed[0] == key and agreed[1].buffer is self.backend.buffer:
            return agreed[1]
        self._ensure_buffer(num_tokens, num_topk, call_digest)
        backend = self.backend
        answer = AgreedDispatch(backend.buffer, backend.capacity_needed, backend.tokens_uniform, backend.call_digest)
        self._agreed = (key, answer)
        return answer

    def valid_receive_rows(self, handle) -> torch.Tensor:
        """A sync-free dispatch's received row count, on the device."""
        return self.backend.valid_receive_rows(handle)

    def _ensure_buffer(self, num_tokens: int, num_topk: int, call_digest: Callable[[], int] | None = None) -> None:
        """COLLECTIVE over the EP group."""
        _release_uninitialized_memory_fill()
        self.backend.ensure(num_tokens, num_topk, deterministic=_deterministic_dispatch(), call_digest=call_digest)
        if not self._live:
            _live_dispatchers[id(self)] = self
            self._live = True

    def combine(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: object,
        *,
        owner: nn.Module,
        output_unused_in_recompute: bool = False,
    ) -> torch.Tensor:
        """Combine expert outputs back to their tokens' positions; the identity in no-op mode. Replayed under
        ``owner`` in a recompute like :meth:`dispatch`, since the combine writes the same shared buffer."""
        if self._noop:
            return x
        scope = active_recompute_scope()
        if scope is None:
            return DeepEPCombineFunction.apply(x, topk_weights, handle, self, self._sends_mxfp8_gradient(handle, None))
        slot = scope.slot(owner, "combine")
        if scope.is_recompute:
            cached = (
                _unused_combined_placeholder(slot["combined_spec"]) if "combined_spec" in slot else slot["combined"]
            )
            return ReplayCombineFunction.apply(x, topk_weights, handle, self, cached, slot["mxfp8_gradient"])
        combined = DeepEPCombineFunction.apply(x, topk_weights, handle, self, self._sends_mxfp8_gradient(handle, slot))
        if EP_DROP_DEAD_COMBINED and output_unused_in_recompute and scope.is_reentrant:
            slot["combined_spec"] = (combined.shape, combined.dtype, combined.device)
        else:
            slot["combined"] = combined.detach()
        return combined

    def combine_under(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: object,
        under: Callable[[], torch.Tensor],
        *,
        owner: nn.Module,
        output_unused_in_recompute: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`combine` with ``under``, compute that reads neither the expert output nor the combined rows (a shared
        expert), on the current stream while they transfer → ``(combined, under())``. Its backward, reached first as
        ``under`` is built before the combine's node, starts the dispatch of the gradient asynchronously, so
        ``under``'s backward runs while it transfers, and the expert output's gradient waits for it. In a recompute
        the combine replays and ``under`` runs alone, in the same order."""
        if self._noop:
            return x, under()
        pending = _PendingTransfer()
        x = _AwaitTransferFunction.apply(x, pending)
        scope = active_recompute_scope()
        slot = scope.slot(owner, "combine") if scope is not None else None
        if slot is not None and scope.is_recompute:
            result = under()
            cached = (
                _unused_combined_placeholder(slot["combined_spec"]) if "combined_spec" in slot else slot["combined"]
            )
            mxfp8_gradient = slot["mxfp8_gradient"]
            return OverlappedCombineFunction.apply(
                x, topk_weights, handle, self, cached, pending, mxfp8_gradient
            ), result
        mxfp8_gradient = self._sends_mxfp8_gradient(handle, slot)
        results: list[torch.Tensor] = []
        combined_x = self.backend.combine_forward_under(
            self.backend.wire_rows(x.detach()), handle, lambda: results.append(under())
        )
        combined = OverlappedCombineFunction.apply(x, topk_weights, handle, self, combined_x, pending, mxfp8_gradient)
        if slot is not None:
            if EP_DROP_DEAD_COMBINED and output_unused_in_recompute and scope.is_reentrant:
                slot["combined_spec"] = (combined.shape, combined.dtype, combined.device)
            else:
                slot["combined"] = combined.detach()
        return combined, results[0]

    def is_combine_input_unused(self) -> bool:
        """Whether this pass's combine replays its cached output in a reentrant recompute, whose graph backward walks:
        the expert output then matters only through its gradient path, never its value."""
        if self._noop:
            return False
        scope = active_recompute_scope()
        return scope is not None and scope.is_recompute and scope.is_reentrant

    def destroy(self, *, free_buffer: bool = True) -> None:
        """Drop this layer's claim (idempotent). With ``free_buffer``, COLLECTIVE over the EP group: freed once no
        layer on any rank claims it, so call only from a rank-synchronized point."""
        if not self._live:
            return
        self._live = False  # first, against re-entry
        self._agreed = None
        self._mxfp8_gradient_handle = None
        _live_dispatchers.pop(id(self), None)
        self.backend.destroy(free_buffer=free_buffer)

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # Interpreter teardown can clear this module's globals before the finalizer runs, so the
        # shutdown probe is bound as a default; past it the CUDA context may already be gone.
        if _is_finalizing():
            return
        # Drop the claim only: freeing is a collective, and the garbage collector fires at a moment no
        # other rank agrees on. destroy_all_dispatchers() frees what this leaves, at a barriered teardown.
        with contextlib.suppress(Exception):
            self.destroy(free_buffer=False)


def destroy_all_dispatchers() -> None:
    """COLLECTIVE over the world. Free every DeepEP buffer; call before ``dist.destroy_process_group()``, as Gin frees
    through the group communicator (after it, ``cudaErrorIllegalAddress``). The leading barrier aligns ranks after
    rank-asymmetric work under the process-group timeout, instead of the device-side
    ``HALO_DEEPEP_GPU_TIMEOUT_SECONDS`` spin of ``buffer.destroy()``; a MoE-less pipeline stage enters it too.
    Dispatchers only drop claims and arenas free in build order, since live dispatchers depend on each rank's GC and a
    free on the last claim would spin ranks in different barriers."""
    barrier()
    for dispatcher in list(_live_dispatchers.values()):
        dispatcher.destroy(free_buffer=False)
    free_all_ep_buffers()
    # The capacity entries hold their EP groups, which would pin every communicator past teardown.
    capacity_scope.clear()
