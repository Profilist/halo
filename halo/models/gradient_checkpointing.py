"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results, keep
what its recompute plan names, or skip a product whose value the recompute's backward never reads. Also the input a
reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward replacement that
keeps a transformers layer checkpointing."""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import threading
from collections.abc import Callable, Iterator

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable
from torch.utils._pytree import tree_leaves
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.kernels.lowp.mxfp8_linear import LinearKernels
from halo.kernels.row_sum import row_sum, uses_row_sum
from halo.models.checkpoint_graphs import admits_checkpoint_graphs, graphed_checkpoint_func
from halo.models.residual_handoff import hand_off

logger = logging.getLogger(__name__)

_local = threading.local()


def _stack() -> list[RecomputeScope]:
    """Per thread, as the recompute pass runs on an autograd engine thread."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


class RecomputeReading:
    """What one layer's checkpoint showed over a measured step: the most tokens its first pass took; over the first
    pass that held the most, the bytes its keep sites offered and the FLOPs its recompute spends rebuilding them; per
    recompute, the CUDA events around the keep sites' rebuilds; the most a recompute left allocated (what the layer
    would hold unchecked), and each recompute's CUDA events."""

    __slots__ = ("tokens", "keep_bytes", "keep_flops", "keep_events", "recompute_bytes", "recompute_events")

    def __init__(self):
        self.tokens = 0
        self.keep_bytes = 0
        self.keep_flops = 0
        self.keep_events: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = []
        self.recompute_bytes = 0
        self.recompute_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def keep_microseconds(self) -> int:
        """The GPU time the keep sites' rebuilds took in the longest recompute; reads the events, so the step's work
        must have finished. 0 where no site timed its rebuild."""
        totals = (sum(start.elapsed_time(end) for start, end in events) for events in self.keep_events)
        return int(1000 * max(totals, default=0.0))

    def recompute_microseconds(self) -> int:
        """The longest recompute's GPU time; reads the events, so the step's work must have finished."""
        return int(1000 * max((start.elapsed_time(end) for start, end in self.recompute_events), default=0.0))


class LayerRecompute:
    """A checkpointed layer's recompute plan: whether its first pass keeps what its keep sites offer for the recompute,
    and, while a plan measures, the reading its passes fill. ``units`` holds the keep sites planned apart from the
    layer's others, by name, each a plan of its own."""

    __slots__ = ("keeps", "reading", "units")

    def __init__(self):
        self.keeps = False
        self.reading: RecomputeReading | None = None
        self.units: dict[str, LayerRecompute] = {}

    def unit(self, name: str) -> LayerRecompute:
        """The keep unit ``name``, made on first use; it measures while its layer does."""
        unit = self.units.get(name)
        if unit is None:
            unit = self.units[name] = LayerRecompute()
        if self.reading is not None and unit.reading is None:
            unit.reading = RecomputeReading()
        return unit


def layer_recompute(module: nn.Module) -> LayerRecompute:
    """``module``'s plan state, made on first use; its recompute scopes read it at each checkpoint call."""
    state = getattr(module, "_layer_recompute", None)
    if state is None:
        state = module._layer_recompute = LayerRecompute()
    return state


class RecomputeScope:
    """``slot(owner, name)`` hands out that owner's cache dict in call order within the pass: the first pass creates
    slots, the recompute re-reads them positionally. Keyed by checkpoint frame, as a 1F1B pipeline schedule keeps
    several microbatches in flight and the non-reentrant checkpoint runs both passes with grad enabled. ``layer`` is the
    checkpointed layer's plan state, where its checkpoint function installed one."""

    __slots__ = (
        "_slots",
        "_cursors",
        "_pass",
        "grad_enabled",
        "_original_pass_grad",
        "layer",
        "_keep_bytes",
        "_keep_flops",
        "_unit_keeps",
        "_keep_events",
        "_recompute_start",
    )

    def __init__(self, layer: LayerRecompute | None = None):
        self._slots: dict[tuple[int, str], list[dict]] = {}
        self._cursors: dict[tuple[int, str], int] = {}
        self._pass = 0
        # Read before the checkpoint's internal no_grad, so this tells a training microbatch from a no_grad reference
        # or eval forward through the same checkpointed block.
        self.grad_enabled = torch.is_grad_enabled()
        self._original_pass_grad = False
        self.layer = layer
        self._keep_bytes = 0
        self._keep_flops = 0
        self._unit_keeps: dict[str, list[int]] = {}
        self._keep_events: dict[str | None, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}
        self._recompute_start: tuple[int, torch.cuda.Event] | None = None

    @property
    def is_recompute(self) -> bool:
        return self._pass > 1

    @property
    def is_reentrant(self) -> bool:
        """Whether a grad-driven checkpoint ran its original pass without grad, as the reentrant one does: backward then
        walks the graph the recompute builds, so the recompute may take another path to the same gradients. The
        non-reentrant recompute refills the original graph's saved tensors in order and must retrace it."""
        return self.grad_enabled and not self._original_pass_grad

    def slot(self, owner: object, name: str) -> dict:
        key = (id(owner), name)
        index = self._cursors.get(key, 0)
        self._cursors[key] = index + 1
        slots = self._slots.setdefault(key, [])
        if index == len(slots):
            if self.is_recompute:
                raise RuntimeError(
                    f"{type(owner).__name__}: checkpoint recompute reached call {index + 1} of "
                    f"'{name}' but the original forward made only {len(slots)} — the recompute took "
                    f"a different path than the forward it must reproduce."
                )
            slots.append({})
        return slots[index]

    def held(self) -> list:
        """Every value the passes have cached so far, for a caller that keeps them alive past the scope (a CUDA graph's
        first pass, whose results its backward graph reads)."""
        return [value for slots in self._slots.values() for slot in slots for value in slot.values()]

    def measuring(self) -> RecomputeReading | None:
        """The reading a grad-driven first pass fills while its layer's plan measures, else None."""
        layer = self.layer
        if layer is None or layer.reading is None or self.is_recompute or not self.grad_enabled:
            return None
        return layer.reading

    def note_keep(self, nbytes: int, flops: int, unit: str | None = None) -> None:
        if unit is None:
            self._keep_bytes += nbytes
            self._keep_flops += flops
            return
        offered = self._unit_keeps.setdefault(unit, [0, 0])
        offered[0] += nbytes
        offered[1] += flops

    @contextlib.contextmanager
    def time_keep(self, unit: str | None) -> Iterator[None]:
        """CUDA events around a keep site's rebuild in a measured recompute, for its layer's (or ``unit``'s) reading."""
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self._keep_events.setdefault(unit, []).append((start, end))

    def __enter__(self) -> RecomputeScope:
        self._pass += 1
        if self._pass == 1:
            self._original_pass_grad = torch.is_grad_enabled()
        elif self._pass == 2 and self._times_recompute():
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self._recompute_start = (torch.cuda.memory_allocated(), start)
        self._cursors.clear()
        _stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _stack().pop()
        reading = self.measuring()
        if reading is not None and self._keep_bytes > reading.keep_bytes:
            reading.keep_bytes, reading.keep_flops = self._keep_bytes, self._keep_flops
        if reading is not None:
            for name, (nbytes, flops) in self._unit_keeps.items():
                unit_reading = self.layer.units[name].reading
                if nbytes > unit_reading.keep_bytes:
                    unit_reading.keep_bytes, unit_reading.keep_flops = nbytes, flops
        if self._recompute_start is not None:
            allocated, start = self._recompute_start
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.layer.reading.recompute_events.append((start, end))
            held = torch.cuda.memory_allocated() - allocated
            self.layer.reading.recompute_bytes = max(self.layer.reading.recompute_bytes, held)
            self._recompute_start = None
            for name, events in self._keep_events.items():
                plan = self.layer if name is None else self.layer.units.get(name)
                if plan is not None and plan.reading is not None:
                    plan.reading.keep_events.append(events)
            self._keep_events = {}
        # The last pass that reads the slots; the reentrant checkpoint keeps this scope until the loss is dropped, and
        # with it every layer's replay cache, DeepEP receive buffers included.
        if self.is_recompute:
            self._slots.clear()
        return False

    def _times_recompute(self) -> bool:
        """Whether this recompute is a measured step's grad-driven reentrant one on a CUDA device, whose allocation
        delta and time price leaving its layer unchecked."""
        layer = self.layer
        return layer is not None and layer.reading is not None and self.is_reentrant and torch.cuda.is_available()


def current_graph_task() -> int:
    """``-1`` outside backward."""
    return torch._C._current_graph_task_id()


def in_backward_pass() -> bool:
    """A training forward reaching a layer here is a checkpoint recompute (the signal torch's FSDP2 uses)."""
    return current_graph_task() != -1


def active_recompute_scope() -> RecomputeScope | None:
    stack = _stack()
    return stack[-1] if stack else None


def counts_toward_expert_load() -> bool:
    """Inside a scope, the original pass of a grad-driven invocation; outside one, a grad-enabled pass, as a frozen
    reference forward would skew the balance. The scope's outer grad mode is read, as the reentrant checkpoint runs its
    original forward under ``no_grad``."""
    scope = active_recompute_scope()
    if scope is not None:
        return scope.grad_enabled and not scope.is_recompute
    return torch.is_grad_enabled()


class RecomputeKeep:
    """A keep site's view of the pass it runs in. ``kept`` is what the first pass held, in the recompute of a layer that
    keeps; ``holding`` is whether this first pass holds what it hands :meth:`hold`."""

    __slots__ = ("kept", "holding", "_slot", "_scope", "_unit", "_timer")

    def __init__(
        self,
        kept: object = None,
        holding: bool = False,
        slot: dict | None = None,
        scope: RecomputeScope | None = None,
        unit: str | None = None,
        timer: RecomputeScope | None = None,
    ):
        self.kept = kept
        self.holding = holding
        self._slot = slot
        self._scope = scope
        self._unit = unit
        self._timer = timer

    @property
    def first_pass(self) -> bool:
        """Whether this is a first pass, whose :meth:`hold` counts or keeps."""
        return self._scope is not None

    def hold(self, value: object, *, nbytes: int, flops: int) -> None:
        """In a first pass: ``value`` (what the site would otherwise rebuild in the recompute, ``nbytes`` of it, costing
        the recompute ``flops``) is held where the layer keeps, and counted where its plan measures."""
        if self._scope is None:
            return
        if self._scope.measuring() is not None:
            self._scope.note_keep(nbytes, flops, self._unit)
        if self.holding:
            self._slot["value"] = value

    def timed(self) -> contextlib.AbstractContextManager:
        """Around a recompute's rebuild of what the site would keep: in a measured step, the CUDA events that price the
        keep in milliseconds per byte; elsewhere nothing."""
        return contextlib.nullcontext() if self._timer is None else self._timer.time_keep(self._unit)


_inert_keep = RecomputeKeep()


def recompute_keep(owner: object, unit: str | None = None) -> RecomputeKeep:
    """The keep of ``owner``'s call in a grad-driven reentrant checkpoint of a planned layer, whose recompute builds the
    graph backward walks and may take a held value in place of computing it. Takes a slot in both passes, so a site
    calls it once per call, in the first pass and the recompute alike. Outside such a scope nothing is kept. A site
    naming a ``unit`` is planned apart from its layer's other keeps (:meth:`LayerRecompute.unit`), so a keep that saves
    little per byte takes only the memory the others leave."""
    scope = active_recompute_scope()
    if scope is None or scope.layer is None or not scope.is_reentrant:
        return _inert_keep
    slot = scope.slot(owner, "keep")
    if scope.is_recompute:
        kept = slot.pop("value", None)
        timer = scope if kept is None and scope._times_recompute() else None
        return RecomputeKeep(kept=kept, unit=unit, timer=timer)
    plan = scope.layer if unit is None else scope.layer.unit(unit)
    return RecomputeKeep(holding=plan.keeps, slot=slot, scope=scope, unit=unit)


def _linear_backward(ctx, grad):
    """A bias-free linear's input and weight gradients, as autograd's matmul backward computes them; the input gradient
    through ``ctx.input_grad`` where the product ran on other kernels (:class:`LinearKernels`)."""
    hidden_states, weight = ctx.saved_tensors
    grad = grad.reshape(-1, grad.shape[-1])
    grad_input = None
    if ctx.needs_input_grad[0]:
        grad_input = (grad.mm(weight) if ctx.input_grad is None else ctx.input_grad(grad.contiguous(), weight)).view(
            hidden_states.shape
        )
    grad_weight = grad.t().mm(hidden_states.reshape(-1, hidden_states.shape[-1])) if ctx.needs_input_grad[1] else None
    return grad_input, grad_weight


class _GraphOnlyLinear(torch.autograd.Function):
    """A bias-free linear's backward under an unwritten tensor standing in for its output."""

    @staticmethod
    def forward(ctx, hidden_states, weight, input_grad):
        ctx.save_for_backward(hidden_states, weight)
        ctx.input_grad = input_grad
        # Uninitialized, as nothing reads it, and dense, so the residual add consuming it takes its vectorized kernel.
        return hidden_states.new_empty(*hidden_states.shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return *_linear_backward(ctx, grad), None


class _ReplayedLinear(torch.autograd.Function):
    """A bias-free linear's backward under the output its first pass computed."""

    @staticmethod
    def forward(ctx, hidden_states, weight, output, input_grad):
        ctx.save_for_backward(hidden_states, weight)
        ctx.input_grad = input_grad
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return *_linear_backward(ctx, grad), None, None


class _GraphOnlySum(torch.autograd.Function):
    """A sum's backward under an unwritten tensor standing in for it."""

    @staticmethod
    def forward(ctx, *terms):
        ctx.terms = len(terms)
        return torch.empty_like(terms[0], memory_format=torch.contiguous_format)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return (grad,) * ctx.terms


def _in_reentrant_recompute() -> bool:
    scope = active_recompute_scope()
    return scope is not None and scope.is_recompute and scope.is_reentrant


def is_plain_projection(linear: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``linear(hidden_states)`` is one bias-free, hook-free ``nn.Linear`` product of operands as stored, whose
    backward :func:`replayed_projection` and the graph-only output projection rebuild: autocast, or operands of two
    dtypes, would have the product cast them."""
    return (
        type(linear).forward is nn.Linear.forward
        and linear.bias is None
        and not (linear._forward_hooks or linear._forward_pre_hooks or getattr(linear, "_hf_hook", None))
        and hidden_states.dtype == linear.weight.dtype
        and not torch.is_autocast_enabled(hidden_states.device.type)
    )


def replayed_projection(
    linear: nn.Linear, hidden_states: torch.Tensor, output: torch.Tensor, kernels: LinearKernels | None = None
) -> torch.Tensor:
    """``output``, a first pass's ``linear(hidden_states)`` for a :func:`is_plain_projection` linear, carrying the
    product's backward in a recompute that keeps it; ``kernels``, those the first pass multiplied on."""
    return _ReplayedLinear.apply(hidden_states, linear.weight, output, None if kernels is None else kernels.input_grad)


def plain_product(
    linear: nn.Module, hidden_states: torch.Tensor, kernels: LinearKernels | None = None
) -> torch.Tensor:
    """``linear(hidden_states)``, or on ``kernels`` for a :func:`is_plain_projection` linear (the caller checks)."""
    return linear(hidden_states) if kernels is None else kernels.product(hidden_states, linear.weight)


def _projects_graph_only(linear: nn.Module, hidden_states: torch.Tensor) -> bool:
    return _in_reentrant_recompute() and is_plain_projection(linear, hidden_states)


def output_projection(
    linear: nn.Module, hidden_states: torch.Tensor, kernels: LinearKernels | None = None
) -> torch.Tensor:
    """``linear(hidden_states)`` for a checkpointed layer's last projection, whose output reaches the checkpoint's output
    through value-free ops only (a residual add). In the recompute of a reentrant checkpoint the backward reads that
    output's graph and never its value, so a bias-free, hook-free ``nn.Linear`` there returns an unwritten tensor
    carrying its backward, and the product is not computed. ``kernels`` multiply a :func:`is_plain_projection`
    linear (the caller checks), both ways."""
    if _projects_graph_only(linear, hidden_states):
        input_grad = None if kernels is None else kernels.input_grad
        return _GraphOnlyLinear.apply(hidden_states, linear.weight, input_grad)
    return plain_product(linear, hidden_states, kernels)


def _output_projection_forward(linear: nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
    if _projects_graph_only(linear, hidden_states):
        return _GraphOnlyLinear.apply(hidden_states, linear.weight, None)
    return nn.Linear.forward(linear, hidden_states)


def install_output_projection(linear: nn.Linear) -> None:
    """Make every call of ``linear`` an :func:`output_projection`, for a last projection an upstream forward calls. An
    adapter wrapping it later calls it as its base layer, so only the adapter's own product is computed there."""
    linear.forward = functools.partial(_output_projection_forward, linear)


def output_sum(first: torch.Tensor, second: torch.Tensor, third: torch.Tensor | None = None) -> torch.Tensor:
    """``first + second``, or ``first + (second + third)``, for terms of a checkpointed layer's output that reaches the
    checkpoint's output through value-free ops only, as :func:`output_projection`: in a reentrant recompute an
    unwritten tensor carrying the sum's backward when the terms match in shape and dtype."""
    terms = (first, second) if third is None else (first, second, third)
    if _in_reentrant_recompute() and all(t.shape == first.shape and t.dtype == first.dtype for t in terms):
        return _GraphOnlySum.apply(*terms)
    # A block handing its sum to the next block's fused norm (``hand_over``) returns it unwritten.
    handed = hand_off(first, terms)
    if handed is not None:
        return handed
    if third is not None:
        # One pass with the bits of the two adds, which would write the inner sum and read it back.
        if uses_row_sum(second, third, first):
            return row_sum(second, third, first)
        return first + output_sum(second, third)
    # A row-strided term (an EP combine's view of its padded transport buffer) sums in one pass.
    if uses_row_sum(first, second):
        return row_sum(first, second)
    return first + second


def scoped_checkpoint_func(inner: Callable, layer: LayerRecompute | None = None) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all.
    ``layer`` is the checkpointed layer's plan state, which each call's scope reads."""
    if getattr(inner, "_ep_scoped", False):
        return inner

    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        scope = RecomputeScope(layer)
        reading = scope.measuring()
        if reading is not None and args and isinstance(args[0], torch.Tensor):
            reading.tokens = max(reading.tokens, args[0].numel() // max(args[0].shape[-1], 1))

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        return inner(in_scope, *args, **kwargs)

    scoped._ep_scoped = True
    return scoped


def install_recompute_scopes(model) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``; a reentrant layer a family admits also replays as
    CUDA graphs on short forwards. Returns the checkpoint functions now scoped, already-scoped ones included, so a caller
    re-enabling GC can tell scopes in place from no checkpoint function."""
    installed = 0
    for module in model.modules():
        inner = getattr(module, "_gradient_checkpointing_func", None)
        if inner is None:
            continue
        scoped = scoped_checkpoint_func(inner, layer_recompute(module))
        if admits_checkpoint_graphs(module) and not _declares_non_reentrant(scoped):
            scoped = graphed_checkpoint_func(module, scoped)
        module._gradient_checkpointing_func = scoped
        installed += 1
    return installed


def _split_enable_kwargs(
    gradient_checkpointing_kwargs: dict | None, every_n_layers: int = 1, offload: bool = False
) -> tuple[dict | None, int, bool]:
    """Left in the checkpoint kwargs they would reach ``torch.utils.checkpoint`` and fail the first recompute (TRL's
    re-enable passes the args dict unchanged)."""
    kwargs = dict(gradient_checkpointing_kwargs or {})
    every_n_layers = kwargs.pop("every_n_layers", every_n_layers)
    offload = kwargs.pop("offload", offload)
    return kwargs or None, every_n_layers, offload


def _scoped_enable(model: nn.Module, enable: Callable, kwargs_name: str) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        result = enable(**{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
        install_recompute_scopes(model)
        return result

    enable_with_scopes._ep_scoped = True
    return enable_with_scopes


def _rescope_on_reenable(model: nn.Module) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is not None and not getattr(enable, "_ep_scoped", False):
            setattr(model, method, _scoped_enable(model, enable, kwargs_name))


def enable_scoped_gradient_checkpointing(model: nn.Module, *, gradient_checkpointing_kwargs: dict) -> None:
    """An EP layer replays its DeepEP dispatch/combine from the scope, as a fresh all-to-all in the recompute would
    invalidate the handle the first pass's backward still holds."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__} has no "
            f"gradient_checkpointing_enable(): the EP path has already disabled HF Trainer's own GC "
            f"setup, so returning here would train with NO gradient checkpointing at the memory "
            f"profile of a run that asked for it. Disable gradient_checkpointing for this model."
        )

    kwargs, every_n_layers, offload = _split_enable_kwargs(gradient_checkpointing_kwargs)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=kwargs, every_n_layers=every_n_layers, offload=offload
    )
    scoped = install_recompute_scopes(model)
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(model)
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules (kwargs={kwargs}, every_n_layers={every_n_layers})"
    )


def patch_layer_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner.forward`` with ``forward``. transformers checkpoints a ``GradientCheckpointingLayer`` inside the
    wrapper its ``__init_subclass__`` puts around the class's ``forward``, and only while that wrapper is the class's
    outermost ``forward``. A bare replacement on such a layer therefore runs it unchecked with no error, so the
    replacement is wrapped the same way, and the wrapper it replaces passes through as an inner one."""
    owner.forward = forward
    if issubclass(owner, GradientCheckpointingLayer):
        GradientCheckpointingLayer.__init_subclass__.__func__(owner)


def _declares_non_reentrant(checkpoint_func: Callable) -> bool:
    """Read through :func:`scoped_checkpoint_func` to the ``partial`` transformers installs. A function that declares
    nothing counts as reentrant, as the input it then gets changes no gradient under a non-reentrant one."""
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


def _with_gradient_carrying_input(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A reentrant checkpoint's outputs carry a gradient only if a positional input does. transformers' input-grad hook
    gives that to the text embedding and to a tower declaring ``get_input_embeddings``; any other layer behind frozen
    modules, a tower block behind its patch embedding above all, would keep its trainable parameters at no gradient, and
    a frozen one would drop a gradient arriving in another argument. A hidden state passed by keyword moves to the
    positional slot it names, and a detached alias leaves the caller's tensor out of the graph. A layer with nothing
    trainable and no gradient arriving takes no new input."""
    if any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return args, kwargs
    if _declares_non_reentrant(layer._gradient_checkpointing_func):
        return args, kwargs
    if not args:
        first_parameter = next(iter(inspect.signature(layer.forward).parameters), None)
        if isinstance(kwargs.get(first_parameter), torch.Tensor):
            args = (kwargs[first_parameter],)
            kwargs = {name: value for name, value in kwargs.items() if name != first_parameter}
            if args[0].requires_grad:
                return args, kwargs
    arriving = any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in tree_leaves((args, kwargs)))
    if not arriving and not any(param.requires_grad for param in layer.parameters()):
        return args, kwargs
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :]), kwargs
    raise ValueError(
        f"{type(layer).__name__} trains or takes a gradient under reentrant gradient checkpointing, and takes no "
        f"floating tensor as its first argument or positionally, so its checkpoint's outputs could carry no gradient. "
        f"Pass its hidden state positionally, or train it without gradient checkpointing."
    )


_stock_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_stock_layer_call)
def _call_with_gradient_carrying_input(self, *args, **kwargs):
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        args, kwargs = _with_gradient_carrying_input(self, args, kwargs)
    return _stock_layer_call(self, *args, **kwargs)


# At import, as every trainer imports this module and every transformers layer that checkpoints itself runs this call.
GradientCheckpointingLayer.__call__ = _call_with_gradient_carrying_input
