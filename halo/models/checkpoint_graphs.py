"""CUDA graphs of a decoder layer on a short fixed-shape forward: its first pass and its recompute with backward, or
without recompute its forward with grad and its backward, each replay as one graph, so a step bound by host launches
stops paying them. A family declares which layers keep every shape and value on the device
(``register_graph_safe_layer``), and a layer running collectives the hooks its ranks capture by
(``CollectiveGraphHooks``); any other call, and any shape the warm-up did not capture, runs eagerly."""

from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import logging
import weakref
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_non_negative_int
from halo.fallbacks import record_fallback
from halo.kernels import gpu_fallback
from halo.kernels.deferred_weight_grads import capture_deferred_weight_grads
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Tokens per forward up to which a layer replays as graphs: past it the GPU outruns the host's launches anyway, and
# the captured shapes' static buffers grow with the row.
DEFAULT_GRAPH_TOKENS = 4096
# Tokens per forward up to which a layer the recompute plan left unchecked replays as graphs without recompute: its
# activations are the plan's to hold, and a batch-1 forward of 8,192 tokens is still bound by its host.
DEFAULT_UNCHECKED_GRAPH_TOKENS = 8192
# Passes of each graph's function on the capture stream before capture, as cuBLAS and the allocator set up per stream.
WARMUP_PASSES = 3
# The call that captures: the one before runs the layer's own checkpoint and warms every kernel at the step's shapes.
CAPTURE_CALL = 2

# Keyword values a graph takes by value; a tensor is copied into a static buffer before each replay.
_SCALAR_TYPES = (bool, int, float, str, type(None))
# A tensor at least this large copies into its static buffer on its own, a device memcpy near HBM speed; the foreach
# copy moves large tensors at about a third of it, and it stays for the small ones, which share a launch.
_MEMCPY_NUMEL = 1 << 20

_graph_safe_layers: dict[type, tuple[Callable, Callable, Callable]] = {}
_capture_resources: dict[torch.device, tuple[torch.cuda.Stream, tuple, tuple]] = {}
_shapes_logged: set[tuple] = set()
# Parameters whose storage stays put for the run (``register_pinned_parameters``), by id, each with a weak reference so
# a freed parameter's reused id never matches.
_pinned_parameters: dict[int, weakref.ref] = {}
# Per device, the pool the recompute-free captures of one forward share (see ``_recompute_free_pool``).
_recompute_free_pools: dict[torch.device, _PoolGeneration] = {}
# HALO_GRAPH_ZERO_COPY: a capture whose input is the previous capture's static output reads that buffer in place, and
# one whose output gradient is the next capture's static input gradient likewise, instead of copying in each replay.
GRAPH_ZERO_COPY = env_flag("HALO_GRAPH_ZERO_COPY", True)
# Live captures' static outputs and static input gradients by address: (the buffer, its capture), both weak.
_static_outputs: dict[int, tuple[weakref.ref, weakref.ref]] = {}
_static_grad_inputs: dict[int, tuple[weakref.ref, weakref.ref]] = {}


def _live_static_owner(registry: dict[int, tuple[weakref.ref, weakref.ref]], tensor: torch.Tensor):
    """The live capture whose static buffer ``tensor`` is, the whole buffer in its layout; None otherwise."""
    entry = registry.get(tensor.data_ptr())
    if entry is None:
        return None
    buffer, owner = entry[0](), entry[1]()
    if buffer is None or owner is None or buffer.data_ptr() != tensor.data_ptr():
        registry.pop(tensor.data_ptr(), None)
        return None
    same = buffer.shape == tensor.shape and buffer.dtype == tensor.dtype and buffer.stride() == tensor.stride()
    return owner if same and tensor.is_contiguous() else None


@dataclass(frozen=True)
class CollectiveGraphHooks:
    """What a layer whose forward runs collectives (an EP layer's dispatch) gives its graphs. Its ranks agree to
    capture, as the warm-up runs the collectives: ``agree(ok)``, a COLLECTIVE over the layer's group, is whether every
    rank's ``ok`` holds. ``prepare(tokens, digest)`` runs the layer's per-forward
    collectives on every call before any graph decision and returns ``(key, replayable)``: the objects a capture bakes
    in (the transport buffer), a change of which drops the graphs, and whether the call can replay, both the same on
    every rank, so all of them replay a call or none does. ``digest()`` is what this rank's decision reads (the call's
    :func:`call_geometry_digest`, a refusal, its parameters, the capture's state), for the collectives to carry: a call
    replays only where every rank's is the same, so no rank runs eagerly a call its peers replay. A layer whose graphs
    every rank refused together passes no digest and replays nothing. ``state()`` lists the tensors the forward updates
    in place, put back after the warm-up; ``scope()``
    opens the recompute scope the two passes share, whose first-pass results stay alive for the backward graph;
    ``forward()``, where given, opens the context a recompute-free forward with grad runs in, as no scope does, and
    without it the layer's graphs recompute;
    ``pinned`` names the parameters whose storage never moves, which the graphs read in place; ``tokens``, where above
    ``HALO_CHECKPOINT_GRAPH_TOKENS``, the tokens per forward up to which the layer's checkpointed calls may replay (an
    EP layer's sync-free budget, beyond which ``prepare`` finds no call replayable anyway)."""

    agree: Callable[[bool], bool]
    prepare: Callable[[int, Callable[[], int] | None], tuple[tuple, bool]]
    state: Callable[[], list[torch.Tensor]]
    scope: Callable[[], contextlib.AbstractContextManager]
    pinned: frozenset[int]
    forward: Callable[[], contextlib.AbstractContextManager] | None = None
    tokens: int = 0


def _no_hooks(_layer: nn.Module) -> None:
    return None


def _same_key(first: tuple | None, second: tuple) -> bool:
    """Objects by identity, held by the keys so none is freed and its id reused; sizes by value."""
    if first is None or len(first) != len(second):
        return False
    return all(a == b if isinstance(a, int) else a is b for a, b in zip(first, second, strict=True))


def _stable_digest(value: object) -> int:
    """A non-negative 62-bit digest of ``value``'s repr, the same in every process, where ``hash()`` is salted."""
    return int.from_bytes(hashlib.blake2b(repr(value).encode(), digest_size=8).digest(), "big") >> 2


def call_geometry_digest(hidden: torch.Tensor, keywords: dict) -> int:
    """A digest, the same on every rank for the same batch, of a call's geometry: the hidden state's shape, dtype and
    grad, and each keyword's value, or for a tensor its geometry and which earlier keyword it shares, and for any other
    object its type: what a call's key compares beside its parameters."""
    parts = [tuple(hidden.shape), str(hidden.dtype), hidden.requires_grad]
    seen: dict[int, int] = {}
    for name, value in keywords.items():
        if isinstance(value, torch.Tensor):
            shared = seen.setdefault(id(value), len(seen))
            parts.append((name, tuple(value.shape), str(value.dtype), shared))
        elif isinstance(value, _SCALAR_TYPES):
            parts.append((name, repr(value)))
        else:
            parts.append((name, type(value).__qualname__))
    return _stable_digest(parts)


def register_pinned_parameters(parameters: Iterable[torch.Tensor]) -> None:
    """Have the graphs captured from now on read ``parameters`` in place: tensors whose storage stays put for the run,
    as FSDP2's gathered parameters do under :func:`halo.distributed.fsdp.install_kept_unsharded_storage`. Any other
    parameter is read through a static copy each first pass refreshes. A call whose pinned parameter is another tensor,
    or has moved, runs eagerly."""
    for parameter in parameters:
        _pinned_parameters[id(parameter)] = weakref.ref(parameter)


def _pinned_ids(parameters: list[torch.Tensor]) -> frozenset[int]:
    return frozenset(
        id(parameter)
        for parameter in parameters
        if (pinned := _pinned_parameters.get(id(parameter))) is not None and pinned() is parameter
    )


def register_graph_safe_layer(
    layer_cls: type,
    admits: Callable[[nn.Module], bool],
    refusal: Callable[[nn.Module, dict], str | None],
    hooks: Callable[[nn.Module], CollectiveGraphHooks | None] = _no_hooks,
) -> None:
    """``admits(layer)`` names the instances whose forward, given keywords ``refusal(layer, kwargs)`` returns ``None``
    for, runs no host sync, data-dependent shape or random draw, and changes nothing outside its output but the tensors
    its ``hooks(layer)`` declare; otherwise ``refusal`` returns why the call runs eagerly."""
    _graph_safe_layers[layer_cls] = (admits, refusal, hooks)


def graph_tokens() -> int:
    return env_non_negative_int("HALO_CHECKPOINT_GRAPH_TOKENS", DEFAULT_GRAPH_TOKENS)


def uses_recompute_free_graphs() -> bool:
    """Whether a layer replays its forward with grad and its backward, keeping its activations, instead of its first
    pass and its recompute: on the checkpoint's short forwards and, without collectives, on unchecked layers. On by
    default: +5.1-5.7% on 8x B200 at 1024x1 to 8192x1 (Lightning, losses in band)."""
    return env_flag("HALO_GRAPHS_NO_RECOMPUTE", True)


def unchecked_graph_tokens() -> int:
    return env_non_negative_int("HALO_UNCHECKED_GRAPH_TOKENS", DEFAULT_UNCHECKED_GRAPH_TOKENS)


def _registration(layer: nn.Module) -> tuple | None:
    return next((_graph_safe_layers[cls] for cls in type(layer).__mro__ if cls in _graph_safe_layers), None)


def admits_checkpoint_graphs(layer: nn.Module) -> bool:
    registration = _registration(layer)
    return registration is not None and registration[0](layer)


def admits_recompute_free_graphs(layer: nn.Module) -> bool:
    """An admitted layer without collectives: its graphs replay without recompute under
    :func:`uses_recompute_free_graphs`."""
    return admits_checkpoint_graphs(layer) and _registration(layer)[2](layer) is None


def has_live_graph_capture(layer: nn.Module) -> bool:
    """Whether ``layer`` holds a capture its calls replay as CUDA graphs, which run no recompute scope."""
    graphs = getattr(layer, "_checkpoint_graphs", None)
    captured = None if graphs is None else graphs.captured
    return captured is not None and not captured.dropped


def _capture_resources_for(device: torch.device, *, collective: bool) -> tuple[torch.cuda.Stream, tuple]:
    """One capture stream per device and two memory pools: one for the layers without collectives, one for those with.
    Every graph replays on the step's stream, one at a time, and writes its outputs outside its pool, so the graphs of a
    pool share their temporaries; one stream keeps one cuBLAS workspace for every capture. A layer running collectives
    keeps its first pass's results alive in its pool until its backward graph, which is safe against the temporaries of
    the graphs captured with it in one forward, layer by layer, but not against those captured in an earlier one.
    Recompute-free captures take :func:`_recompute_free_pool` instead."""
    if device not in _capture_resources:
        _capture_resources[device] = (
            torch.cuda.Stream(device),
            torch.cuda.graph_pool_handle(),
            torch.cuda.graph_pool_handle(),
        )
    stream, pool, collective_pool = _capture_resources[device]
    return stream, collective_pool if collective else pool


@dataclass
class _PoolGeneration:
    handle: tuple
    backward_replayed: bool = False
    # The pool its captures' backward graphs take, and the backward pass (autograd's graph task) that captured into it.
    backward_handle: tuple | None = None
    backward_task: int = -1
    # Per capture, each trainable parameter of its last backward replay and where the gradient it returned starts,
    # kept past the capture's drop; and the backward pass that last released them.
    taken: list[list[tuple[weakref.ref, int]]] = field(default_factory=list)
    released_in: int = -1

    def backward_pool(self) -> tuple:
        """The pool for a backward graph captured at its layer's first backward. One backward pass's captures enter it
        in the order they replay, so each graph's gradients, which it keeps as its outputs, sit at most in the
        temporaries of those replaying before it; a capture in another pass takes a new pool."""
        task = torch._C._current_graph_task_id()
        if self.backward_handle is None or task != self.backward_task:
            self.backward_handle, self.backward_task = torch.cuda.graph_pool_handle(), task
        return self.backward_handle

    def release_taken_gradients(self) -> None:
        """Once per backward pass, before its first replay: a parameter gradient autograd took over from one of these
        backward graphs in an earlier pass (accumulating, it outlives the pass), its capture dropped or not, becomes
        its own copy, as a graph replaying before its own may overwrite it."""
        task = torch._C._current_graph_task_id()
        if task == self.released_in:
            return
        self.released_in = task
        for reference, start in (pair for pairs in self.taken for pair in pairs):
            parameter = reference()
            grad = None if parameter is None else parameter.grad
            if grad is not None and grad.data_ptr() == start:
                parameter.grad = grad.clone()


def _recompute_free_pool(device: torch.device) -> _PoolGeneration:
    """The pool a recompute-free capture takes for its forward graph. Its saved activations and output stay allocated
    past the capture, so a later capture places nothing in them, but it may place its own in an earlier graph's
    temporaries. Captured in one forward, layer by layer, each graph replays its forward after the earlier ones and its
    backward before theirs, so that reuse is safe; a capture in a later step (a layer the recompute plan unchecks in its
    second round) may sit before an earlier-captured layer, whose replay would overwrite its activations. So once a
    graph of the pool replays its backward, the next capture takes a new pool."""
    generation = _recompute_free_pools.get(device)
    if generation is None or generation.backward_replayed:
        generation = _recompute_free_pools[device] = _PoolGeneration(torch.cuda.graph_pool_handle())
    return generation


def _own_bytes(gradients: tuple, output_gradient: torch.Tensor) -> list:
    """``gradients`` with each one whose bytes overlap the output gradient's slot, which each replay refills, or an
    earlier gradient's copied, so no two parameters take the same bytes. Disjoint views of one storage (the conv's weight
    and bias gradients, rows of one sum) keep their place: a copy there would only add a memcpy node."""
    spans = [_byte_span(output_gradient)]
    owned = []
    for gradient in gradients:
        if gradient is not None:
            span = _byte_span(gradient)
            if any(span[0] == other[0] and span[1] < other[2] and other[1] < span[2] for other in spans):
                gradient = gradient.clone()
                span = _byte_span(gradient)
            spans.append(span)
        owned.append(gradient)
    return owned


def _byte_span(tensor: torch.Tensor) -> tuple[int, int, int]:
    """``(storage, first byte, past the last byte)`` a tensor's elements cover, its strides' whole reach."""
    reach = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True)) + 1
    start = tensor.data_ptr()
    return tensor.untyped_storage().data_ptr(), start, start + reach * tensor.element_size() * (tensor.numel() > 0)


def _copy_into(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Each ``(buffer, source)``: a large source copied alone, the small ones in one foreach copy per dtype, as one of
    mixed dtypes copies each tensor apart. Through ``.data``, so no buffer's version moves: each call refills the
    static buffers by design, and the held forward's autograd graph, which the backward capture walks at the layer's
    first backward, saved the parameters' copies when it was captured."""
    small: dict[torch.dtype, list] = {}
    for buffer, source in pairs:
        buffer = buffer.data
        if buffer.numel() >= _MEMCPY_NUMEL:
            buffer.copy_(source)
        else:
            small.setdefault(source.dtype, []).append((buffer, source))
    for group in small.values():
        torch._foreach_copy_(*map(list, zip(*group, strict=True)))


@functools.cache
def _refusal_slug(reason: str) -> str:
    return "-".join("".join(c if c.isalnum() else " " for c in reason.lower()).split())


def _log_refusal(layer: nn.Module, reason: str, *, expected: bool, slug: str | None = None) -> None:
    """On every rank, as a refusal may be one rank's alone: ``expected`` where the call's shape or the layer's setup
    keeps it off the graphs, unexpected where a capture failed or graphs were dropped."""
    record_fallback(
        f"graph-eager:{type(layer).__name__}:{slug or _refusal_slug(reason)}",
        "%s runs eagerly, not as CUDA graphs: %s.",
        type(layer).__name__,
        reason,
        expected=expected,
    )


def _submodule_refusal(layer: nn.Module, modules: list[nn.Module] | None = None) -> str | None:
    """A replay runs no module hook, so one on a submodule (a profiler's, accelerate's, a nested FSDP2 group's) would be
    skipped; the layer's own run outside the checkpoint, as FSDP2's unit hooks do. A dropout would draw other values in
    the recompute than in the first pass, where the eager checkpoint restores the generator. ``modules``, the layer's
    modules listed once, spares the walk."""
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        return "a global module hook"
    for module in layer.modules() if modules is None else modules:
        if module is layer:
            continue
        if (
            module._forward_hooks
            or module._forward_pre_hooks
            or module._backward_hooks
            or module._backward_pre_hooks
            or getattr(module, "_hf_hook", None) is not None
        ):
            return f"a hook on its {type(module).__name__}"
        if isinstance(module, nn.modules.dropout._DropoutNd) and module.training and module.p > 0:
            return f"dropout in its {type(module).__name__}"
    return None


@contextlib.contextmanager
def _collector_paused() -> Iterator[None]:
    """No cyclic garbage collection inside a capture: one that frees a CUDA graph (another layer's, of a model dropped
    earlier in the process) destroys its executable mid-capture, which invalidates the capture."""
    if not gc.isenabled():
        yield
        return
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


@contextlib.contextmanager
def _syncs_raise() -> Iterator[None]:
    """A host sync raises before it runs, as one under capture would end the capture."""
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@contextlib.contextmanager
def _parameters_swapped(slots: list[tuple[nn.Module, str]], tensors: list[torch.Tensor]) -> Iterator[None]:
    """The layer reading ``tensors`` in place of its parameters, set past ``nn.Module.__setattr__`` as FSDP2 sets its
    own."""
    saved = [module._parameters[name] for module, name in slots]
    for (module, name), tensor in zip(slots, tensors, strict=True):
        module._parameters[name] = tensor
    try:
        yield
    finally:
        for (module, name), parameter in zip(slots, saved, strict=True):
            module._parameters[name] = parameter


@dataclass(frozen=True)
class _CallKey:
    """What a capture fixes: the hidden state's geometry, each keyword's value or tensor geometry and which keywords
    share a tensor, and each parameter's geometry."""

    hidden: tuple
    keywords: tuple
    parameters: tuple


@dataclass
class _Call:
    function: functools.partial
    hidden: torch.Tensor
    # One entry per distinct tensor among the keywords: the names it is passed as, and the tensor.
    keyword_tensors: list[tuple[tuple[str, ...], torch.Tensor]]
    parameters: list[torch.Tensor]
    key: _CallKey


class _Refused(Exception):
    """A layer whose warm-up showed it cannot replay; it keeps its eager checkpoint. ``slug`` names the refusal, which
    is ``expected`` where the layer's forward, not a failure, rules the graphs out."""

    def __init__(self, reason: str, slug: str = "refused", *, expected: bool = False):
        super().__init__(reason)
        self.slug, self.expected = slug, expected


class _CapturedLayer:
    """One layer's two graphs over static buffers: its first pass (no grad, nothing kept) and its recompute with the
    gradients of its input and trainable parameters from a static output gradient; or, not ``recomputes``, its forward
    with grad, whose saved activations and output stay in the pool, and its backward, captured at its first backward
    into the generation's backward pool, whose gradients are the graph's own outputs. The parameters are static copies,
    refreshed before each first pass, as FSDP2 re-gathers them each step, possibly elsewhere; a pinned one (an EP
    layer's, or one :func:`register_pinned_parameters` names) is read in place."""

    def __init__(
        self,
        call: _Call,
        slots: list[tuple[nn.Module, str]],
        hooks: CollectiveGraphHooks | None,
        *,
        recomputes: bool = True,
    ):
        self.key = call.key
        self.recomputes = recomputes
        self.pending = False
        # A recompute-free backward graph that failed to capture: the layer's graphs go.
        self.dropped = False
        self.live_parameters: list[torch.Tensor] = []
        # Zero-copy: the capture whose static output this static input is (it then writes it on each replay), and the
        # captures whose static input is this one's static output. Never a layer running collectives: whether a shared
        # buffer is busy turns on its neighbours' per-rank replays, which its ranks' agreement would have to cover. One
        # owner feeds one consumer: the decoder stack hands each layer's output to the next layer alone.
        self.shares_buffers = GRAPH_ZERO_COPY and hooks is None
        owner = _live_static_owner(_static_outputs, call.hidden) if self.shares_buffers else None
        self.hidden_owner = None if owner is None else weakref.ref(owner)
        self.aliased_by: list[weakref.ref] = []
        if owner is not None:
            owner.aliased_by.append(weakref.ref(self))
        self.hidden = (
            call.hidden.detach()
            if owner is not None
            else torch.empty_like(call.hidden, memory_format=torch.contiguous_format)
        )
        self.keyword_buffers = [torch.empty_like(tensor) for _, tensor in call.keyword_tensors]
        layer_pinned = hooks.pinned if hooks is not None else frozenset()
        registered = _pinned_ids(call.parameters)
        self.pinned = [
            index for index, parameter in enumerate(call.parameters) if id(parameter) in layer_pinned | registered
        ]
        # Each pinned parameter, and where its storage was at capture: a replay reads it there.
        self.pinned_sources = [call.parameters[index] for index in self.pinned]
        self.pinned_storage = [call.parameters[index].data_ptr() for index in self.pinned]
        self.pinned_checks = [
            (slots[index][0], slots[index][1], call.parameters[index], call.parameters[index].data_ptr())
            for index in self.pinned
        ]
        # A layer's own pinned parameter is read in place. A registered one (FSDP2's kept storage) is read through a
        # leaf of its own over the same storage: the live parameter's gradient node, made on the step's stream, would
        # sync that stream inside the backward capture. Every other parameter goes through a static copy the first pass
        # refreshes.
        self.parameters = [
            parameter
            if id(parameter) in layer_pinned
            else parameter.detach().requires_grad_(parameter.requires_grad)
            if id(parameter) in registered
            else torch.empty_like(parameter).requires_grad_(parameter.requires_grad)
            for parameter in call.parameters
        ]
        self.copied = [index for index in range(len(call.parameters)) if index not in self.pinned]
        swapped = self.copied + [
            index for index, parameter in enumerate(call.parameters) if id(parameter) in registered
        ]
        self.slots = [slots[index] for index in swapped]
        self.swapped = [self.parameters[index] for index in swapped]
        self.trainable = [index for index, parameter in enumerate(call.parameters) if parameter.requires_grad]
        self.new_scope = hooks.scope if hooks is not None else contextlib.nullcontext
        self.agree = hooks.agree if hooks is not None else None
        self.forward_context = getattr(hooks, "forward", None) or contextlib.nullcontext
        self.scope: contextlib.AbstractContextManager = contextlib.nullcontext()
        # The first pass's results the backward graph reads, kept out of the pool's reuse.
        self.kept: list = []
        # Without recompute, the forward graph's output, which holds the autograd graph and the saved activations the
        # backward graph reads.
        self.held_output: torch.Tensor | None = None
        self.input_needs_grad = call.hidden.requires_grad
        if not recomputes:
            self.hidden.requires_grad_(self.input_needs_grad)
        static_keywords = {
            name: buffer
            for (names, _), buffer in zip(call.keyword_tensors, self.keyword_buffers, strict=True)
            for name in names
        }
        self.function = functools.partial(
            call.function.func, *call.function.args, **{**call.function.keywords, **static_keywords}
        )
        self.stream, pool = _capture_resources_for(call.hidden.device, collective=hooks is not None)
        self.pool_generation = None if recomputes else _recompute_free_pool(call.hidden.device)
        if self.pool_generation is not None:
            pool = self.pool_generation.handle
            # Where this capture lists what autograd takes from its backward replays.
            self.taken_slot = len(self.pool_generation.taken)
            self.pool_generation.taken.append([])
        self._load(call)
        state = hooks.state() if hooks is not None else []
        saved_state = [tensor.clone() for tensor in state]
        self.stream.wait_stream(torch.cuda.current_stream())
        try:
            output, gradients = self._warm_up(collective=hooks is not None)
            captured = self._capture(output, gradients, pool, collective=hooks is not None)
        finally:
            torch.cuda.current_stream().wait_stream(self.stream)
            with torch.no_grad():
                for tensor, saved in zip(state, saved_state, strict=True):
                    tensor.copy_(saved)
        # A capture runs no collective, so a rank whose capture raised leaves its peers' captures whole: every rank
        # drops its graphs together and keeps the eager checkpoint.
        if hooks is not None and not hooks.agree(captured):
            raise _Refused("a rank's capture of a layer running collectives raised", "rank-capture-raised")

    def _warm_up(self, *, collective: bool) -> tuple[torch.Tensor, tuple]:
        """Each function's passes on the capture stream, host syncs raising; the output and the last gradients."""
        try:
            with torch.cuda.stream(self.stream), _syncs_raise():
                output = self._first_pass() if self.recomputes else self._forward()
                if not isinstance(output, torch.Tensor):
                    raise _Refused(
                        f"its forward returns a {type(output).__name__}, not one tensor",
                        "not-one-tensor",
                        expected=True,
                    )
                self.output_gradient = torch.zeros_like(output)
                # Without recompute, dropping its graph frees the warm-up's saved activations before the next pass.
                output = output.detach()
                for _ in range(WARMUP_PASSES):
                    if self.recomputes:
                        self._first_pass()
                        gradients = self._recompute_backward()
                    else:
                        gradients = self._backward(self._forward(), retain_graph=False)
        except RuntimeError as error:
            if not collective:
                raise _Refused(f"its warm-up raised {error}", "warmup-raised") from error
            # Its peers wait inside the warm-up's collectives, so no rank can fall back alone.
            raise RuntimeError(
                f"The CUDA graph warm-up of a layer running collectives raised {error}. Set "
                f"HALO_EP_CHECKPOINT_GRAPHS=0 to run the layer's eager checkpoint."
            ) from error
        return output, gradients

    def _capture(self, output: torch.Tensor, gradients: tuple, pool: tuple, *, collective: bool) -> bool:
        """Capture both graphs, or without recompute the forward graph; whether they captured. A layer running
        collectives reports a capture that raised, for its ranks to agree on; any other layer raises, or under
        ``FALL_BACK`` is refused and keeps its eager checkpoint."""
        # With recompute, outputs stay out of the shared pool, which then holds only what each graph is done with by its
        # end: a later capture's output placed in an earlier graph's temporaries would be overwritten by that graph's
        # next replay, and the backward graphs replay in the reverse of their capture.
        self.first_graph, self.backward_graph = torch.cuda.CUDAGraph(), None
        if self.recomputes:
            self.output = torch.empty_like(output)
            self.gradients = [None if gradient is None else torch.empty_like(gradient) for gradient in gradients]
            self.backward_graph = torch.cuda.CUDAGraph()
        try:
            with _collector_paused():
                with torch.cuda.graph(
                    self.first_graph, pool=pool, stream=self.stream, capture_error_mode="thread_local"
                ):
                    if self.recomputes:
                        self.output.copy_(self._first_pass())
                    else:
                        # Held past the capture, so the pool never hands its saved activations to another capture.
                        self.output = self.held_output = self._forward()
                if self.recomputes:
                    self.kept = self.scope.held() if collective else []
                    with torch.cuda.graph(
                        self.backward_graph, pool=pool, stream=self.stream, capture_error_mode="thread_local"
                    ):
                        computed = self._recompute_backward()
                        _copy_into([(b, g) for b, g in zip(self.gradients, computed, strict=True) if g is not None])
        except RuntimeError as error:
            if not collective:
                if not gpu_fallback.FALL_BACK:
                    raise
                raise _Refused(f"its capture raised {error}", "capture-raised") from error
            record_fallback(
                "graph-capture-raised",
                "Capturing a layer that runs collectives raised %s; every rank keeps it eager.",
                error,
                expected=False,
            )
            return False
        return True

    def _capture_backward(self) -> bool:
        """Capture the recompute-free backward graph at the layer's first backward, its gradients the graph's outputs,
        in the backward pool; whether it captured, on every rank of a layer running collectives."""
        graph = torch.cuda.CUDAGraph()
        self.stream.wait_stream(torch.cuda.current_stream())
        try:
            pool = self.pool_generation.backward_pool()
            with (
                _collector_paused(),
                torch.cuda.graph(graph, pool=pool, stream=self.stream, capture_error_mode="thread_local"),
            ):
                gradients = _own_bytes(self._backward(self.held_output), self.output_gradient)
            captured = True
        except RuntimeError as error:
            if self.agree is None and not gpu_fallback.FALL_BACK:
                raise
            record_fallback(
                "graph-backward-capture-raised",
                "Capturing a layer's backward graph raised %s; it runs this backward eagerly.",
                error,
                expected=False,
            )
            captured = False
        finally:
            torch.cuda.current_stream().wait_stream(self.stream)
        if self.agree is not None:
            captured = self.agree(captured)
        if captured:
            self.backward_graph, self.gradients = graph, gradients
            if GRAPH_ZERO_COPY and gradients[0] is not None and gradients[0].is_contiguous():
                _static_grad_inputs[gradients[0].data_ptr()] = (weakref.ref(gradients[0]), weakref.ref(self))
        return captured

    def _load(self, call: _Call) -> None:
        with torch.no_grad():
            pairs = []
            if call.hidden.data_ptr() != self.hidden.data_ptr():
                pairs.append((self.hidden, call.hidden))
            pairs += [(self.parameters[index], call.parameters[index]) for index in self.copied]
            pairs += [
                (buffer, tensor)
                for buffer, (_, tensor) in zip(self.keyword_buffers, call.keyword_tensors, strict=True)
            ]
            if pairs:
                _copy_into(pairs)

    def _first_pass(self) -> torch.Tensor:
        # Opened under the call's grad mode, which the scope reads to tell the reentrant passes apart.
        self.scope = self.new_scope()
        with torch.no_grad(), _parameters_swapped(self.slots, self.swapped), self.scope:
            return self.function(self.hidden)

    def _recompute_backward(self) -> tuple[torch.Tensor | None, ...]:
        hidden = self.hidden.detach().requires_grad_(self.input_needs_grad)
        with torch.enable_grad(), _parameters_swapped(self.slots, self.swapped), self.scope:
            output = self.function(hidden)
        return self._gradients(output, hidden, retain_graph=False)

    def _forward(self) -> torch.Tensor:
        """The forward with grad, as the layer runs unchecked: no recompute scope, so it keeps nothing for one."""
        with torch.enable_grad(), _parameters_swapped(self.slots, self.swapped), self.forward_context():
            return self.function(self.hidden)

    def _backward(self, output: torch.Tensor, *, retain_graph: bool = True) -> tuple[torch.Tensor | None, ...]:
        return self._gradients(output, self.hidden, retain_graph=retain_graph)

    def _gradients(self, output: torch.Tensor, hidden: torch.Tensor, *, retain_graph: bool) -> tuple:
        """The gradients of ``hidden`` (``None`` where it takes none) and of the trainable parameters."""
        trainable_params = [self.parameters[index] for index in self.trainable]
        inputs = ([hidden] if self.input_needs_grad else []) + trainable_params
        with capture_deferred_weight_grads(trainable_params) as deferred:
            gradients = torch.autograd.grad(
                output, inputs, self.output_gradient, allow_unused=True, retain_graph=retain_graph
            )
        offset = 1 if self.input_needs_grad else 0
        merged = list(gradients)
        for i, param in enumerate(trainable_params):
            captured = deferred.get(id(param))
            if captured is not None:
                prev = merged[offset + i]
                merged[offset + i] = captured if prev is None else prev + captured
        result = tuple(merged)
        return result if self.input_needs_grad else (None, *result)

    def reads_parameters_of(self, call: _Call) -> bool:
        """Whether the pinned parameters the graphs read in place are still the call's, where they were at capture."""
        return all(
            call.parameters[index] is source and call.parameters[index].data_ptr() == storage
            for index, source, storage in zip(self.pinned, self.pinned_sources, self.pinned_storage, strict=True)
        )

    def reads_live_parameters(self) -> bool:
        """Fast pointer check directly against each module's ``_parameters`` slot without rebuilding a parameter list."""
        return all(
            (param := module._parameters.get(name)) is source and param.data_ptr() == storage
            for module, name, source, storage in self.pinned_checks
        )

    def shares_live_buffer(self, call: _Call) -> bool:
        """Whether a replay of ``call`` would overwrite a static buffer another forward still reads (zero-copy, with two
        forwards in flight): this static input is a waiting capture's output the call does not bring, so loading it would
        overwrite that output, or a waiting capture's static input is this static output."""
        owner = None if self.hidden_owner is None else self.hidden_owner()
        if owner is not None and owner.pending and call.hidden.data_ptr() != self.hidden.data_ptr():
            return True
        return any((consumer := ref()) is not None and consumer.pending for ref in self.aliased_by)

    def replay_first_pass(self, call: _Call) -> torch.Tensor:
        self._load(call)
        self.live_parameters = call.parameters
        self.first_graph.replay()
        self.pending = True
        if self.shares_buffers and self.output.is_contiguous():
            _static_outputs[self.output.data_ptr()] = (weakref.ref(self.output), weakref.ref(self))
        return self.output.detach()

    def replay_backward(self, output_gradient: torch.Tensor) -> tuple[torch.Tensor | None, list[torch.Tensor | None]]:
        if not self.pending:
            raise RuntimeError(
                "A graphed layer ran backward with no first pass waiting on it, so its static input holds another "
                "call's. Set HALO_CHECKPOINT_GRAPH_TOKENS=0 and HALO_GRAPHS_NO_RECOMPUTE=0 to run the layer eagerly."
            )
        if (
            not self.recomputes
            and self.backward_graph is None
            and GRAPH_ZERO_COPY
            and _live_static_owner(_static_grad_inputs, output_gradient) is not None
        ):
            self.output_gradient = output_gradient.detach()
        if output_gradient.data_ptr() != self.output_gradient.data_ptr():
            self.output_gradient.copy_(output_gradient)
        if self.recomputes:
            for index, gradient in zip(self.trainable, self.gradients[1:], strict=True):
                live = self.live_parameters[index]
                # A gradient autograd took over from the last replay would take this replay's values before it
                # accumulates.
                if gradient is not None and live.grad is not None and live.grad.data_ptr() == gradient.data_ptr():
                    live.grad = live.grad.clone()
            self.backward_graph.replay()
        else:
            self.pool_generation.release_taken_gradients()
            if self.backward_graph is not None or self._capture_backward():
                self.backward_graph.replay()
            else:
                self.dropped = True
                self.gradients = list(self._backward(self.held_output))
            self.pool_generation.taken[self.taken_slot] = [
                (weakref.ref(self.live_parameters[index]), gradient.data_ptr())
                for index, gradient in zip(self.trainable, self.gradients[1:], strict=True)
                if gradient is not None
            ]
        static_gradients = self.gradients[1:]
        self.pending = False
        if self.pool_generation is not None:
            self.pool_generation.backward_replayed = True
        # Not held to the next step: under FSDP2 these are the unsharded parameters.
        self.live_parameters = []
        parameter_gradients: list[torch.Tensor | None] = [None] * len(self.parameters)
        for index, gradient in zip(self.trainable, static_gradients, strict=True):
            parameter_gradients[index] = None if gradient is None else gradient.detach()
        hidden_gradient = self.gradients[0]
        return (None if hidden_gradient is None else hidden_gradient.detach()), parameter_gradients


class _GraphedCheckpoint(torch.autograd.Function):
    """A captured layer's replays under autograd: the forward replays its forward graph, keeping only the static input
    (or, without recompute, the activations in the pool), and the backward replays its backward graph and returns its
    input's and parameters' gradients, which autograd accumulates."""

    @staticmethod
    def forward(ctx, captured: _CapturedLayer, call: _Call, hidden: torch.Tensor, *parameters: torch.Tensor):
        ctx.captured = captured
        return captured.replay_first_pass(call)

    @staticmethod
    @once_differentiable
    def backward(ctx, output_gradient: torch.Tensor):
        hidden_gradient, parameter_gradients = ctx.captured.replay_backward(output_gradient)
        needs = ctx.needs_input_grad
        parameter_gradients = [
            gradient if need else None for gradient, need in zip(parameter_gradients, needs[3:], strict=True)
        ]
        return None, None, hidden_gradient if needs[2] else None, *parameter_gradients


class _LayerGraphs:
    """A layer's capture state. Its first eligible call runs eagerly and fixes the key, the next captures if its key
    matches, and later calls with that key replay. A key the warm-up did not capture, and a call while the graphs wait
    on a backward (a second forward in flight), run the eager checkpoint. A layer running collectives counts every call
    instead and captures at the same one on every rank or on none."""

    def __init__(self, layer: nn.Module):
        self.layer = weakref.ref(layer)
        self.slots: list[tuple[nn.Module, str]] | None = None
        # The layer's modules, listed with the slots, which the fast path checks for hooks without walking the layer.
        self.modules: list[nn.Module] | None = None
        self.calls = 0
        self.first_key: _CallKey | None = None
        self.captured: _CapturedLayer | None = None
        self.refused = False
        self.hooks: CollectiveGraphHooks | None = None
        self.hooks_read = False
        # What the capture baked in, what this call's prepare returned, and whether every rank may replay the call.
        self.baked: tuple | None = None
        self.prepared: tuple | None = None
        self.replayable = False
        self._cached_digest: tuple[tuple, bool, int] | None = None

    def _fast_call(self, function: Callable, args: tuple, kwargs: dict, limit: int) -> _Call | None:
        """Under ``HALO_GRAPH_ZERO_COPY``, the call of a live, idle capture taken without :meth:`call`'s walk of the
        layer and its hashing: a call matching the capture's key, its modules checked from the list the slow path made
        (a module added to the layer after the capture goes unseen); any other call returns ``None`` and takes the slow
        path."""
        captured = self.captured
        if (
            captured is None
            or captured.dropped
            or captured.pending
            or self.refused
            or not GRAPH_ZERO_COPY
            or not torch.is_grad_enabled()
            or len(args) != 1
            or kwargs
        ):
            return None
        hidden = args[0]
        if (
            not isinstance(hidden, torch.Tensor)
            or not hidden.is_cuda
            or hidden.numel() // max(hidden.shape[-1], 1) > limit
            or (tuple(hidden.shape), hidden.dtype, hidden.device, hidden.requires_grad) != captured.key.hidden
            or not isinstance(function, functools.partial)
            or function.args != (self.layer(),)
            or self.modules is None
            or _submodule_refusal(self.layer(), self.modules) is not None
            or torch.is_autocast_enabled(hidden.device.type)
            or not captured.reads_live_parameters()
            or len(function.keywords) != len(captured.key.keywords)
        ):
            return None
        distinct: dict[int, tuple[list[str], torch.Tensor]] = {}
        for (name, value), expected in zip(function.keywords.items(), captured.key.keywords, strict=True):
            if isinstance(value, torch.Tensor):
                names, _ = distinct.setdefault(id(value), ([], value))
                names.append(name)
                key = (name, tuple(value.shape), value.dtype, list(distinct).index(id(value)))
                if value.device != hidden.device or key != expected:
                    return None
            elif expected != (name, value):
                return None
        if _registration(self.layer())[1](self.layer(), function.keywords) is not None:
            return None
        parameters = [module._parameters[name] for module, name in self.slots]
        if (
            any(type(parameter) not in (nn.Parameter, torch.Tensor) for parameter in parameters)
            or tuple((tuple(parameter.shape), parameter.dtype, parameter.requires_grad) for parameter in parameters)
            != captured.key.parameters
        ):
            return None
        keyword_tensors = [(tuple(names), tensor) for names, tensor in distinct.values()]
        return _Call(function, hidden, keyword_tensors, parameters, captured.key)

    def call(self, function: Callable, args: tuple, kwargs: dict, limit: int) -> _Call | None:
        """The call as a graph takes it, or ``None`` for the eager path, logged unless graphs are off for it: past
        ``limit`` tokens per forward among them."""
        fast = self._fast_call(function, args, kwargs, limit)
        if fast is not None:
            return fast
        layer = self.layer()
        if self.slots is None:
            self.modules = list(layer.modules())
            self.slots = [
                (module, name)
                for module in self.modules
                for name, parameter in module._parameters.items()
                if parameter is not None
            ]
        reason = self._refusal(layer, function, args, kwargs, limit)
        if reason is not None:
            if reason:
                _log_refusal(layer, reason, expected=True)
            return None
        hidden = args[0]
        distinct: dict[int, tuple[list[str], torch.Tensor]] = {}
        keyword_key = []
        for name, value in function.keywords.items():
            if isinstance(value, torch.Tensor):
                names, _ = distinct.setdefault(id(value), ([], value))
                names.append(name)
                keyword_key.append((name, tuple(value.shape), value.dtype, list(distinct).index(id(value))))
            else:
                keyword_key.append((name, value))
        parameters = [module._parameters[name] for module, name in self.slots]
        key = _CallKey(
            (tuple(hidden.shape), hidden.dtype, hidden.device, hidden.requires_grad),
            tuple(keyword_key),
            tuple((tuple(parameter.shape), parameter.dtype, parameter.requires_grad) for parameter in parameters),
        )
        keyword_tensors = [(tuple(names), tensor) for names, tensor in distinct.values()]
        call = _Call(function, hidden, keyword_tensors, parameters, key)
        captured = self.captured
        if (
            GRAPH_ZERO_COPY
            and captured is not None
            and not (captured.pending or captured.dropped)
            and key == captured.key
            and captured.reads_parameters_of(call)
            and not captured.shares_live_buffer(call)
        ):
            record_fallback(
                f"graph-fastpath-miss:{type(layer).__name__}",
                "%s: a call its live capture replays missed the replay fast path and took the slow path's walk of the "
                "layer (host time only)",
                type(layer).__name__,
                expected=True,
            )
        return call

    def _refusal(self, layer: nn.Module, function: Callable, args: tuple, kwargs: dict, limit: int) -> str | None:
        """``""`` where graphs are off for the call (past ``limit``, no grad, a layer refused before)."""
        if self.refused or limit <= 0 or not torch.is_grad_enabled():
            return ""
        if len(args) != 1 or not isinstance(args[0], torch.Tensor) or kwargs:
            return "its checkpoint takes more than the hidden state"
        hidden = args[0]
        if not hidden.is_cuda:
            return ""
        tokens = hidden.numel() // max(hidden.shape[-1], 1)
        if tokens > limit:
            record_fallback(
                f"graph-eager:{type(layer).__name__}:over-token-limit",
                "%s runs eagerly, not as CUDA graphs: a forward of %d tokens, past its limit of %d",
                type(layer).__name__,
                tokens,
                limit,
                expected=True,
            )
            return ""
        if not (isinstance(function, functools.partial) and function.args == (layer,)):
            return "its checkpointed function is not a partial of the layer's forward"
        if torch.is_autocast_enabled(hidden.device.type):
            return "autocast"
        for name, value in function.keywords.items():
            if isinstance(value, torch.Tensor):
                if value.device != hidden.device:
                    return f"its keyword {name} on {value.device}"
            elif not isinstance(value, _SCALAR_TYPES):
                return f"its keyword {name}, a {type(value).__name__}"
        for module, name in self.slots:
            parameter = module._parameters[name]
            if type(parameter) not in (nn.Parameter, torch.Tensor):
                # A sharded DTensor would run its collectives inside the capture.
                return f"its parameter {name} of {type(module).__name__}, a {type(parameter).__name__}"
        return _submodule_refusal(layer) or _registration(layer)[1](layer, function.keywords)

    def prepare(
        self, function: Callable, args: tuple, call: Callable[[], _Call | None]
    ) -> CollectiveGraphHooks | None:
        """A layer running collectives: its per-forward collectives, on every call of every rank before any graph
        decision, carrying the digest of what this rank's decision reads (built from ``call()`` only where they ask
        for it), and the hooks; None for any other layer. A rebuilt transport buffer or a replaced expert-load counter
        drops the graphs, on every rank alike, as the rebuild is itself collective; a call off the capture in any other
        way only runs eagerly."""
        layer = self.layer()
        if self._collective_hooks() is None:
            return None
        hidden = args[0] if args and isinstance(args[0], torch.Tensor) else None
        if hidden is None:
            # A call the graphs cannot take (_refusal names it), every rank's alike: its forward runs the collectives.
            self.replayable = False
            return self.hooks
        keywords = function.keywords if isinstance(function, functools.partial) else {}
        # Every rank refuses a layer running collectives together (an agreed capture failure, a rebuilt buffer), so a
        # refused layer sends no digest: it runs eagerly on every rank, where its own digest would differ from the
        # forward's first graphed layer's.
        digest = None if self.refused else functools.cache(lambda: self._call_digest(call(), hidden, keywords))
        self.prepared, self.replayable = self.hooks.prepare(hidden.numel() // max(hidden.shape[-1], 1), digest)
        if self.captured is not None and not _same_key(self.baked, self.prepared):
            self.captured, self.refused = None, True
            _log_refusal(
                layer,
                "its transport buffer or expert-load counter changed after the capture",
                expected=False,
                slug="transport-changed",
            )
        return self.hooks

    def _call_digest(self, call: _Call | None, hidden: torch.Tensor, keywords: dict) -> int:
        """What this rank's replay decision reads, as one digest: the call's geometry, whether a refusal keeps it eager,
        its parameters' geometry, and whether the capture waits on a backward or reads other parameters."""
        captured = self.captured
        busy = (
            captured is not None
            and call is not None
            and (captured.pending or not captured.reads_parameters_of(call) or captured.shares_live_buffer(call))
        )
        if (
            GRAPH_ZERO_COPY
            and call is not None
            and captured is not None
            and call.key == captured.key
            and self._cached_digest is not None
            and self._cached_digest[0] == (call.key.hidden, call.key.keywords, call.key.parameters)
            and self._cached_digest[1] == busy
        ):
            return self._cached_digest[2]
        parameters = None if call is None else call.key.parameters
        digest = _stable_digest((call_geometry_digest(hidden, keywords), call is None, parameters, busy))
        if GRAPH_ZERO_COPY and call is not None and captured is not None and call.key == captured.key:
            self._cached_digest = ((call.key.hidden, call.key.keywords, call.key.parameters), busy, digest)
        return digest

    def run_collective(self, call: _Call | None, hooks: CollectiveGraphHooks, eager: Callable[[], torch.Tensor]):
        """:meth:`run` for a layer running collectives, on a call every rank may replay (a call none may, with no grad
        or off the prepared conditions, runs eagerly before this and is not counted). Its warm-up runs the collectives,
        so its ranks agree to capture at its :data:`CAPTURE_CALL`-th such call. The hooks reduce the gradients a replay
        returns in another order than an eager backward does, so no rank may run eagerly a call its peers replay: the
        prepared digest holds every fallback below (a refusal, a call off the captured shapes or parameters, a second
        forward in flight), so the forward's agreement keeps such a call off the graphs on every rank."""
        layer = self.layer()
        self.calls += 1
        captured = self._live_capture(layer)
        if captured is not None:
            if call is None:
                return eager()
            if (
                captured.key == call.key
                and not captured.pending
                and captured.reads_parameters_of(call)
                and not captured.shares_live_buffer(call)
            ):
                return _GraphedCheckpoint.apply(captured, call, call.hidden, *call.parameters)
            if captured.pending:
                _log_refusal(
                    layer, "a second forward before the first's backward", expected=False, slug="second-forward"
                )
            elif captured.shares_live_buffer(call):
                _log_refusal(
                    layer,
                    "a replay would overwrite a zero-copy buffer another forward in flight still reads",
                    expected=False,
                    slug="zero-copy-busy",
                )
            elif captured.key != call.key:
                _log_refusal(
                    layer,
                    f"a call off the captured shapes (hidden state {list(call.hidden.shape)})",
                    expected=True,
                    slug="shape-change",
                )
            else:
                _log_refusal(
                    layer, "a parameter it reads in place was replaced", expected=False, slug="parameter-replaced"
                )
            return eager()
        if self.refused or self.calls > CAPTURE_CALL:
            return eager()
        if self.calls < CAPTURE_CALL:
            self.first_key = None if call is None else call.key
            return eager()
        if not hooks.agree(call is not None and call.key == self.first_key):
            self.refused = True
            _log_refusal(
                layer,
                "a rank's first two calls differ, and a layer running collectives captures on all",
                expected=True,
                slug="first-calls-differ",
            )
            return eager()
        try:
            recomputes = hooks.forward is None or not uses_recompute_free_graphs()
            self.captured = _CapturedLayer(call, self.slots, hooks, recomputes=recomputes)
        except _Refused as refused:
            self.refused = True
            _log_refusal(layer, str(refused), expected=refused.expected, slug=refused.slug)
            return eager()
        self.baked = self.prepared
        self._log_capture(layer, call)
        return _GraphedCheckpoint.apply(self.captured, call, call.hidden, *call.parameters)

    def run(self, call: _Call, eager: Callable[[], torch.Tensor], *, capture_at: int = CAPTURE_CALL) -> torch.Tensor:
        """A layer without collectives: replay the call, or capture at its ``capture_at``-th one, else ``eager()`` (its
        checkpoint, or its plain forward where unchecked). Without recompute, one capture serves both."""
        self.calls += 1
        layer = self.layer()
        captured = self._live_capture(layer)
        if captured is not None:
            if (
                captured.key == call.key
                and not captured.pending
                and captured.reads_parameters_of(call)
                and not captured.shares_live_buffer(call)
            ):
                return _GraphedCheckpoint.apply(captured, call, call.hidden, *call.parameters)
            if captured.pending:
                _log_refusal(
                    layer, "a second forward before the first's backward", expected=False, slug="second-forward"
                )
            elif captured.shares_live_buffer(call):
                _log_refusal(
                    layer,
                    "a replay would overwrite a zero-copy buffer another forward in flight still reads",
                    expected=False,
                    slug="zero-copy-busy",
                )
            elif captured.key != call.key:
                _log_refusal(
                    layer,
                    f"a call off the captured shapes (hidden state {list(call.hidden.shape)})",
                    expected=True,
                    slug="shape-change",
                )
            else:
                _log_refusal(
                    layer,
                    "a parameter it reads in place was replaced or moved",
                    expected=False,
                    slug="parameter-replaced",
                )
        elif self.calls == 1 and capture_at > 1:
            self.first_key = call.key
        elif self.calls == capture_at and (capture_at == 1 or call.key == self.first_key):
            try:
                self.captured = _CapturedLayer(call, self.slots, None, recomputes=not uses_recompute_free_graphs())
            except _Refused as refused:
                self.refused = True
                _log_refusal(layer, str(refused), expected=refused.expected, slug=refused.slug)
            else:
                self._log_capture(layer, call)
                return _GraphedCheckpoint.apply(self.captured, call, call.hidden, *call.parameters)
        elif self.calls == capture_at:
            _log_refusal(
                layer,
                "its first two calls differ in shape, and graphs capture only in the warm-up",
                expected=True,
                slug="first-calls-differ",
            )
        return eager()

    def run_unchecked(self, function: Callable, args: tuple) -> torch.Tensor:
        """An unchecked call of ``function``, a partial of the layer's forward: replayed without recompute on a forward
        of at most :func:`unchecked_graph_tokens` tokens. A layer running collectives runs it as is, as its graphs
        exist only inside its checkpoint. The recompute plan unchecks only a layer whose checkpoint already ran, which
        warmed its kernels at the run's shapes, so it captures at its first unchecked call: in the step the plan's
        change takes effect, which that step's check then prices, rather than a step later."""
        call = (
            None if self._collective_hooks() is not None else self.call(function, args, {}, unchecked_graph_tokens())
        )
        if call is None:
            return function(*args)
        return self.run(call, functools.partial(function, *args), capture_at=1)

    def drop_recompute_free_capture(self, hidden: torch.Tensor) -> None:
        """A checkpointed training call past the checkpoint's budget, of a layer holding a recompute-free capture made
        unchecked: the recompute plan checkpointed it again to free its activations, which the capture holds, so the
        capture goes and the layer runs its checkpoint from now on."""
        captured = self.captured
        if (
            captured is None
            or captured.recomputes
            or not torch.is_grad_enabled()
            or hidden.numel() // max(hidden.shape[-1], 1) <= graph_tokens()
        ):
            return
        self.captured, self.refused = None, True
        _log_refusal(
            self.layer(),
            "checkpointed again past the checkpoint's budget, it drops its recompute-free graphs",
            expected=False,
            slug="dropped-past-budget",
        )

    def checkpoint_tokens(self) -> int:
        """The tokens per forward up to which a checkpointed call may replay: ``HALO_CHECKPOINT_GRAPH_TOKENS``, raised to
        a collective layer's own ``tokens`` where graphs are on."""
        limit = graph_tokens()
        hooks = self._collective_hooks()
        return max(limit, hooks.tokens) if limit > 0 and hooks is not None else limit

    def _live_capture(self, layer: nn.Module) -> _CapturedLayer | None:
        """The capture, dropped where its backward graph failed to capture, on every rank of a layer running
        collectives alike."""
        if self.captured is not None and self.captured.dropped:
            self.captured, self.refused = None, True
            _log_refusal(layer, "its backward graph failed to capture", expected=False, slug="backward-capture-failed")
        return self.captured

    def _collective_hooks(self) -> CollectiveGraphHooks | None:
        if not self.hooks_read:
            layer = self.layer()
            self.hooks, self.hooks_read = _registration(layer)[2](layer), True
        return self.hooks

    @staticmethod
    def _log_capture(layer: nn.Module, call: _Call) -> None:
        shape = (type(layer).__name__, call.key.hidden)
        if is_global_main_process() and shape not in _shapes_logged:
            _shapes_logged.add(shape)
            logger.info(
                f"Replaying {type(layer).__name__} layers as CUDA graphs at hidden state {list(call.hidden.shape)} "
                f"(HALO_CHECKPOINT_GRAPH_TOKENS={graph_tokens()}, HALO_GRAPHS_NO_RECOMPUTE={uses_recompute_free_graphs()}, "
                f"HALO_UNCHECKED_GRAPH_TOKENS={unchecked_graph_tokens()})"
            )


def may_replay_graphs(layer: nn.Module, tokens: int) -> bool:
    """Whether a training call of ``layer`` on ``tokens`` per forward may capture or replay graphs, which read its input
    into their static buffer: within its checkpoint's budget while checkpointed, else within the unchecked budget for a
    layer without collectives. False only where the call surely runs its forward eagerly."""
    graphs = getattr(layer, "_checkpoint_graphs", None)
    if graphs is None:
        return False
    if getattr(layer, "gradient_checkpointing", False):
        return tokens <= graphs.checkpoint_tokens()
    return uses_recompute_free_graphs() and graphs._collective_hooks() is None and tokens <= unchecked_graph_tokens()


def graphed_checkpoint_func(layer: nn.Module, inner: Callable) -> Callable:
    """``inner``, the reentrant checkpoint function of an admitted ``layer``, replaying the layer as CUDA graphs where a
    call allows. The capture state stays on the layer, so a re-enable keeps it."""
    if getattr(inner, "_graphed", False):
        return inner
    if not hasattr(layer, "_checkpoint_graphs"):
        layer._checkpoint_graphs = _LayerGraphs(layer)

    @functools.wraps(inner)
    def graphed(function: Callable, *args, **kwargs):
        graphs = layer._checkpoint_graphs
        # Built at most once, and for a layer running collectives only where a decision reads it.
        build_call = functools.cache(lambda: graphs.call(function, args, kwargs, graphs.checkpoint_tokens()))
        hooks = graphs.prepare(function, args, build_call)
        if hooks is not None:
            if not (graphs.replayable and torch.is_grad_enabled()):
                # No rank replays it (no grad, off the prepared conditions): the eager checkpoint, as an unregistered
                # layer runs it.
                return inner(function, *args, **kwargs)
            return graphs.run_collective(build_call(), hooks, functools.partial(inner, function, *args, **kwargs))
        call = build_call()
        if call is None:
            if args and isinstance(args[0], torch.Tensor):
                graphs.drop_recompute_free_capture(args[0])
            return inner(function, *args, **kwargs)
        return graphs.run(call, functools.partial(inner, function, *args, **kwargs))

    graphed._graphed = True
    return graphed


def unchecked_graphs_forward(forward: Callable) -> Callable:
    """``forward``, a registered layer class's, that under :func:`uses_recompute_free_graphs` replays an instance the
    recompute plan left unchecked as graphs, where its checkpoint function was made graphed; checkpointed and eval calls
    run ``forward``, the checkpointed ones through their checkpoint's graphs."""

    @functools.wraps(forward)
    def forward_or_replay(self, *args, **kwargs):
        graphs = getattr(self, "_checkpoint_graphs", None)
        if graphs is None or self.gradient_checkpointing or not self.training or not uses_recompute_free_graphs():
            return forward(self, *args, **kwargs)
        return graphs.run_unchecked(functools.partial(forward, self, **kwargs), args)

    return forward_or_replay
