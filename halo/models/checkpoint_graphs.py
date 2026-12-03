"""CUDA graphs of a reentrant-checkpointed decoder layer on a short fixed-shape forward: its first pass and its
recompute with backward each replay as one graph, so a step bound by host launches stops paying them. A family
declares which of its layers keep every shape and value on the device (``register_graph_safe_layer``); any other
call, and any shape the warm-up did not capture, runs the layer's own checkpoint."""

from __future__ import annotations

import contextlib
import functools
import gc
import logging
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import env_int
from halo.log import warn_once
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Tokens per forward up to which a layer replays as graphs: past it the GPU outruns the host's launches anyway, and
# the captured shapes' static buffers grow with the row.
DEFAULT_GRAPH_TOKENS = 4096
# Passes of each graph's function on the capture stream before capture, as cuBLAS and the allocator set up per stream.
WARMUP_PASSES = 3
# The call that captures: the one before runs the layer's own checkpoint and warms every kernel at the step's shapes.
CAPTURE_CALL = 2

# Keyword values a graph takes by value; a tensor is copied into a static buffer before each replay.
_SCALAR_TYPES = (bool, int, float, str, type(None))

_graph_safe_layers: dict[type, tuple[Callable[[nn.Module], bool], Callable[[nn.Module, dict], str | None]]] = {}
_capture_resources: dict[torch.device, tuple[torch.cuda.Stream, tuple]] = {}
_refusals_logged: set[tuple[str, str]] = set()
_shapes_logged: set[tuple] = set()


def register_graph_safe_layer(
    layer_cls: type, admits: Callable[[nn.Module], bool], refusal: Callable[[nn.Module, dict], str | None]
) -> None:
    """``admits(layer)`` names the instances whose forward, given keywords ``refusal(layer, kwargs)`` returns ``None``
    for, runs no host sync, data-dependent shape or random draw, and changes nothing outside its output; otherwise
    ``refusal`` returns why the call runs eagerly."""
    _graph_safe_layers[layer_cls] = (admits, refusal)


def graph_tokens() -> int:
    return env_int("HALO_CHECKPOINT_GRAPH_TOKENS", DEFAULT_GRAPH_TOKENS)


def _registration(layer: nn.Module) -> tuple | None:
    return next((_graph_safe_layers[cls] for cls in type(layer).__mro__ if cls in _graph_safe_layers), None)


def admits_checkpoint_graphs(layer: nn.Module) -> bool:
    registration = _registration(layer)
    return registration is not None and registration[0](layer)


def _capture_resources_for(device: torch.device) -> tuple[torch.cuda.Stream, tuple]:
    """One capture stream and one memory pool per device. Every graph replays on the step's stream, one at a time, and
    writes its outputs outside the pool, so the graphs share their temporaries; one stream keeps one cuBLAS workspace
    for every capture."""
    if device not in _capture_resources:
        _capture_resources[device] = (torch.cuda.Stream(device), torch.cuda.graph_pool_handle())
    return _capture_resources[device]


def _log_refusal(layer: nn.Module, reason: str) -> None:
    if is_global_main_process():
        warn_once(
            logger,
            _refusals_logged,
            (type(layer).__name__, reason),
            f"{type(layer).__name__} runs its eager checkpoint, not CUDA graphs: {reason}.",
        )


def _submodule_refusal(layer: nn.Module) -> str | None:
    """A replay runs no module hook, so one on a submodule (a profiler's, accelerate's, a nested FSDP2 group's) would be
    skipped; the layer's own run outside the checkpoint, as FSDP2's unit hooks do. A dropout would draw other values in
    the recompute than in the first pass, where the eager checkpoint restores the generator."""
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        return "a global module hook"
    for module in layer.modules():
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
    """A layer whose warm-up showed it cannot replay; it keeps its eager checkpoint."""


class _CapturedLayer:
    """One layer's two graphs over static buffers: its first pass (no grad, nothing kept) and its recompute with the
    gradients of its input and trainable parameters from a static output gradient. The parameters are static copies,
    refreshed before each first pass, as FSDP2 re-gathers them each step, possibly elsewhere."""

    def __init__(self, call: _Call, slots: list[tuple[nn.Module, str]]):
        self.key = call.key
        self.slots = slots
        self.pending = False
        self.live_parameters: list[torch.Tensor] = []
        self.hidden = torch.empty_like(call.hidden, memory_format=torch.contiguous_format)
        self.keyword_buffers = [torch.empty_like(tensor) for _, tensor in call.keyword_tensors]
        self.parameters = [
            torch.empty_like(parameter).requires_grad_(parameter.requires_grad) for parameter in call.parameters
        ]
        self.trainable = [index for index, parameter in enumerate(call.parameters) if parameter.requires_grad]
        self.input_needs_grad = call.hidden.requires_grad
        static_keywords = {
            name: buffer
            for (names, _), buffer in zip(call.keyword_tensors, self.keyword_buffers, strict=True)
            for name in names
        }
        self.function = functools.partial(
            call.function.func, *call.function.args, **{**call.function.keywords, **static_keywords}
        )
        self.stream, pool = _capture_resources_for(call.hidden.device)
        self._load(call)
        self.stream.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(self.stream), _syncs_raise():
                output = self._first_pass()
                if not isinstance(output, torch.Tensor):
                    raise _Refused(f"its forward returns a {type(output).__name__}, not one tensor")
                self.output_gradient = torch.zeros_like(output)
                for _ in range(WARMUP_PASSES):
                    self._first_pass()
                    gradients = self._recompute_backward()
        except RuntimeError as error:
            raise _Refused(f"its warm-up raised {error}") from error
        finally:
            torch.cuda.current_stream().wait_stream(self.stream)
        # Outputs stay out of the shared pool, which then holds only what each graph is done with by its end: a later
        # capture's output placed in an earlier graph's temporaries would be overwritten by that graph's next replay,
        # and the backward graphs replay in the reverse of their capture.
        self.output = torch.empty_like(output)
        self.gradients = [None if gradient is None else torch.empty_like(gradient) for gradient in gradients]
        self.first_graph, self.backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with _collector_paused():
            with torch.cuda.graph(self.first_graph, pool=pool, stream=self.stream, capture_error_mode="thread_local"):
                self.output.copy_(self._first_pass())
            with torch.cuda.graph(
                self.backward_graph, pool=pool, stream=self.stream, capture_error_mode="thread_local"
            ):
                computed = [gradient for gradient in self._recompute_backward() if gradient is not None]
                torch._foreach_copy_([buffer for buffer in self.gradients if buffer is not None], computed)

    def _load(self, call: _Call) -> None:
        with torch.no_grad():
            torch._foreach_copy_([self.hidden, *self.parameters], [call.hidden, *call.parameters])
            for buffer, (_, tensor) in zip(self.keyword_buffers, call.keyword_tensors, strict=True):
                buffer.copy_(tensor)

    def _first_pass(self) -> torch.Tensor:
        with torch.no_grad(), _parameters_swapped(self.slots, self.parameters):
            return self.function(self.hidden)

    def _recompute_backward(self) -> tuple[torch.Tensor | None, ...]:
        hidden = self.hidden.detach().requires_grad_(self.input_needs_grad)
        inputs = ([hidden] if self.input_needs_grad else []) + [self.parameters[index] for index in self.trainable]
        with torch.enable_grad(), _parameters_swapped(self.slots, self.parameters):
            output = self.function(hidden)
        gradients = torch.autograd.grad(output, inputs, self.output_gradient, allow_unused=True)
        return gradients if self.input_needs_grad else (None, *gradients)

    def replay_first_pass(self, call: _Call) -> torch.Tensor:
        self._load(call)
        self.live_parameters = call.parameters
        self.first_graph.replay()
        self.pending = True
        return self.output.detach()

    def replay_backward(self, output_gradient: torch.Tensor) -> tuple[torch.Tensor | None, list[torch.Tensor | None]]:
        if not self.pending:
            raise RuntimeError(
                "A graphed checkpoint ran backward with no first pass waiting on it, so its static input holds another "
                "call's. Set HALO_CHECKPOINT_GRAPH_TOKENS=0 to run the layer's own checkpoint."
            )
        self.output_gradient.copy_(output_gradient)
        static_gradients = self.gradients[1:]
        for index, gradient in zip(self.trainable, static_gradients, strict=True):
            live = self.live_parameters[index]
            # A gradient autograd took over from the last replay would take this replay's values before it accumulates.
            if gradient is not None and live.grad is not None and live.grad.data_ptr() == gradient.data_ptr():
                live.grad = live.grad.clone()
        self.backward_graph.replay()
        self.pending = False
        parameter_gradients: list[torch.Tensor | None] = [None] * len(self.parameters)
        for index, gradient in zip(self.trainable, static_gradients, strict=True):
            parameter_gradients[index] = None if gradient is None else gradient.detach()
        hidden_gradient = self.gradients[0]
        return (None if hidden_gradient is None else hidden_gradient.detach()), parameter_gradients


class _GraphedCheckpoint(torch.autograd.Function):
    """The reentrant checkpoint's contract on replays: the forward keeps only the static input, and the backward
    recomputes the layer and returns its input's and parameters' gradients, which autograd accumulates."""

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
    on a backward (a second forward in flight), run the eager checkpoint."""

    def __init__(self, layer: nn.Module):
        self.layer = weakref.ref(layer)
        self.slots: list[tuple[nn.Module, str]] | None = None
        self.calls = 0
        self.first_key: _CallKey | None = None
        self.captured: _CapturedLayer | None = None
        self.refused = False

    def call(self, function: Callable, args: tuple, kwargs: dict) -> _Call | None:
        """The call as a graph takes it, or ``None`` for the eager checkpoint, logged unless graphs are off for it."""
        layer = self.layer()
        if self.slots is None:
            self.slots = [
                (module, name)
                for module in layer.modules()
                for name, parameter in module._parameters.items()
                if parameter is not None
            ]
        reason = self._refusal(layer, function, args, kwargs)
        if reason is not None:
            if reason:
                _log_refusal(layer, reason)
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
        return _Call(function, hidden, keyword_tensors, parameters, key)

    def _refusal(self, layer: nn.Module, function: Callable, args: tuple, kwargs: dict) -> str | None:
        """``""`` where graphs are off for the call (past the token budget, no grad, a layer refused before)."""
        limit = graph_tokens()
        if self.refused or limit <= 0 or not torch.is_grad_enabled():
            return ""
        if len(args) != 1 or not isinstance(args[0], torch.Tensor) or kwargs:
            return "its checkpoint takes more than the hidden state"
        hidden = args[0]
        if not hidden.is_cuda or hidden.numel() // max(hidden.shape[-1], 1) > limit:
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

    def run(self, call: _Call, inner: Callable) -> torch.Tensor:
        self.calls += 1
        layer = self.layer()
        captured = self.captured
        if captured is not None:
            if captured.key == call.key and not captured.pending:
                return _GraphedCheckpoint.apply(captured, call, call.hidden, *call.parameters)
            if captured.pending:
                _log_refusal(layer, "a second forward before the first's backward")
            else:
                _log_refusal(layer, f"a call off the captured shapes (hidden state {list(call.hidden.shape)})")
        elif self.calls == 1:
            self.first_key = call.key
        elif self.calls == CAPTURE_CALL and call.key == self.first_key:
            try:
                self.captured = _CapturedLayer(call, self.slots)
            except _Refused as refused:
                self.refused = True
                _log_refusal(layer, str(refused))
            else:
                self._log_capture(layer, call)
                return _GraphedCheckpoint.apply(self.captured, call, call.hidden, *call.parameters)
        elif self.calls == CAPTURE_CALL:
            _log_refusal(layer, "its first two calls differ in shape, and graphs capture only in the warm-up")
        return inner(call.function, call.hidden)

    @staticmethod
    def _log_capture(layer: nn.Module, call: _Call) -> None:
        shape = (type(layer).__name__, call.key.hidden)
        if is_global_main_process() and shape not in _shapes_logged:
            _shapes_logged.add(shape)
            logger.info(
                f"Replaying the reentrant checkpoint of {type(layer).__name__} layers as CUDA graphs at hidden state "
                f"{list(call.hidden.shape)} (HALO_CHECKPOINT_GRAPH_TOKENS={graph_tokens()})"
            )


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
        call = graphs.call(function, args, kwargs)
        if call is None:
            return inner(function, *args, **kwargs)
        return graphs.run(call, inner)

    graphed._graphed = True
    return graphed
