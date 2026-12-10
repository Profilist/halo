"""The recompute plan: which layers keep (FLOPs per byte against the measured budget), the keep a reentrant
checkpoint's two passes share (held in the first, replayed in the recompute, the same gradients), a keep unit planned
apart from its layer, what a measured step records, the replayed projection's backward, and the callback's world
agreement, refusal on an off-shape step and its check that turns every keep off."""

import functools
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo import fallbacks
from halo.callbacks import recompute_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import MEASURE_STEP, MemoryReader
from halo.callbacks.recompute_plan import RecomputePlanCallback, resolve_recompute_plan_refusal
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing import (
    RecomputeReading,
    is_plain_projection,
    layer_recompute,
    recompute_keep,
    replayed_projection,
    scoped_checkpoint_func,
)
from halo.models.recompute_plan import (
    LayerKeepReading,
    LayerUncheckReading,
    StepMemoryPeaks,
    is_over_check_headroom,
    resolve_allowed_allocated_bytes,
    resolve_keep_budget_bytes,
    resolve_kept_layers,
    resolve_plan_margin,
    resolve_predicted_peak_bytes,
    resolve_second_round_budget_bytes,
    resolve_unchecked_layers,
)
from tests.common.gloo import run_gloo_ranks

WIDTH = 16


def _peaks(**changes) -> StepMemoryPeaks:
    values = {"total": 1000, "non_torch": 100, "peak": 400, "backward_peak": 380, "reserved_peak": 500}
    return StepMemoryPeaks(**{**values, **changes})


def test_the_budget_is_the_device_net_of_margin_and_outside_memory_scaled_by_the_reserve_ratio():
    peaks = _peaks()
    # (1000 * 0.9 - 100) * 400 / 500 = 640 allocated, 640 - 380 for the keeps.
    assert resolve_allowed_allocated_bytes(peaks, 0.1) == 640
    assert resolve_keep_budget_bytes(peaks, 0.1) == 260
    assert resolve_keep_budget_bytes(_peaks(non_torch=300), 0.1) == 100  # (600 * 0.8) - 380
    # A step whose own peak passes the allowed bytes keeps nothing, even with room before its optimizer step.
    assert resolve_keep_budget_bytes(_peaks(peak=850, backward_peak=300, reserved_peak=850), 0.1) == 0
    assert resolve_predicted_peak_bytes(peaks, 50) == 430
    assert resolve_predicted_peak_bytes(_peaks(peak=500), 50) == 500


def test_layers_keep_by_flops_per_byte_then_order_filling_what_fits():
    readings = [
        LayerKeepReading(0, 100, 100),  # 1 per byte
        LayerKeepReading(1, 100, 100),  # 1 per byte, after layer 0
        LayerKeepReading(2, 30, 300),  # 10 per byte: first
        LayerKeepReading(3, 0, 0),  # offers nothing
        LayerKeepReading(4, 150, 1500),  # 10 per byte, after layer 2
    ]
    assert resolve_kept_layers(readings, 1000) == [0, 1, 2, 4]
    assert resolve_kept_layers(readings, 280) == [0, 2, 4]  # layer 1 no longer fits after 2, 4 and 0
    assert resolve_kept_layers(readings, 179) == [0, 2]  # 4 does not fit beside 2, and a 100-byte layer still does
    assert resolve_kept_layers(readings, 0) == []


def test_keeps_rank_by_measured_time_per_byte_before_the_untimed_by_flops():
    """Equal FLOPs per byte (every K=2688 GEMM output) separate by what their rebuilds took; untimed entries follow."""
    readings = [
        LayerKeepReading(0, 100, 268_800, 165),  # 1.65 us per byte
        LayerKeepReading(1, 100, 268_800, 240),  # 2.4: first
        LayerKeepReading(2, 50, 1_000_000),  # untimed, the most FLOPs per byte: after every timed entry
        LayerKeepReading(3, 50, 6_400),  # untimed, few FLOPs per byte: last
    ]
    assert resolve_kept_layers(readings, 1000) == [0, 1, 2, 3]
    assert resolve_kept_layers(readings, 250) == [0, 1, 2]
    assert resolve_kept_layers(readings, 150) == [1, 2]
    assert resolve_kept_layers(readings, 100) == [1]
    # A second round adds to what the first chose, from the bytes it adds alone.
    assert resolve_kept_layers(readings, 100, chosen=(1,)) == [0, 1]
    assert resolve_kept_layers(readings, 99, chosen=(1,)) == [1, 2]


def test_a_second_round_spends_the_reserved_bytes_left_at_the_measured_growth():
    gib = 2**30
    # 90 GiB under the margin, 4 outside the allocator, 70 reserved after the first round: 16 left. Reserving grew 20
    # GiB for 16 planned: 1.25 a byte, so 12.8 GiB more; growth under 1 counts as 1, as every allocated byte is held.
    assert resolve_second_round_budget_bytes(100 * gib, 4 * gib, 0.1, 50 * gib, 70 * gib, 16 * gib) == int(
        16 * gib / 1.25
    )
    assert resolve_second_round_budget_bytes(100 * gib, 4 * gib, 0.1, 50 * gib, 70 * gib, 40 * gib) == 16 * gib
    assert resolve_second_round_budget_bytes(100 * gib, 4 * gib, 0.1, 50 * gib, 95 * gib, 40 * gib) == 0
    assert resolve_second_round_budget_bytes(100 * gib, 4 * gib, 0.1, 50 * gib, 70 * gib, 0) == 0


def test_layers_leave_checkpointing_off_by_recompute_time_per_added_byte():
    """A kept layer adds only what its recompute leaves beyond its keep; the rest of the budget goes by time a byte."""
    readings = [
        LayerUncheckReading(0, 100, 50),  # 0.5 per byte
        LayerUncheckReading(1, 100, 50),  # kept 80 of it: adds 20, 2.5 per byte
        LayerUncheckReading(2, 40, 100),  # 2.5 per byte, after layer 1
        LayerUncheckReading(3, 100, 0),  # no recompute measured
    ]
    held = {1: 80}
    assert resolve_unchecked_layers(readings, held, 1000) == [0, 1, 2]
    assert resolve_unchecked_layers(readings, held, 60) == [1, 2]
    assert resolve_unchecked_layers(readings, held, 59) == [1]  # layer 2 no longer fits, nor layer 0
    assert resolve_unchecked_layers(readings, {}, 0) == []


def test_an_uncheck_saves_only_the_recompute_time_its_keeps_do_not():
    """Layer 1's keeps already save 280 of its 300 us: 20 us for its 20 added bytes is 1 per byte, below layer 0's 1.5,
    where the whole recompute time would rank it first at 15. A layer whose keeps save more than its recompute took
    saves nothing but still fits last."""
    readings = [LayerUncheckReading(0, 100, 150), LayerUncheckReading(1, 100, 300)]
    held = {1: 80}
    assert resolve_unchecked_layers(readings, held, 100) == [1]
    assert resolve_unchecked_layers(readings, held, 100, saved={1: 280}) == [0]
    readings.append(LayerUncheckReading(2, 10, 50))
    assert resolve_unchecked_layers(readings, held, 130, saved={1: 280, 2: 60}) == [0, 1, 2]
    assert resolve_unchecked_layers(readings, held, 129, saved={1: 280, 2: 60}) == [0, 1]


def test_the_callback_prices_an_uncheck_net_of_its_kept_entries_time(monkeypatch):
    """Layer 1's own keep (entry 1, 80 bytes, 280 us) and its unit (entry 2, 10 bytes, 20 us) fit the 190-byte budget;
    the 100 left uncheck layer 0, as layer 1's 300 us recompute leaves nothing its keeps do not save.
    ``HALO_RECOMPUTE_PLAN_NET_UNCHECK=0`` prices the whole 300 us and unchecks layer 1, which then keeps nothing."""
    callback = RecomputePlanCallback(expected_tokens=1, total_device_bytes=GIB, margin=0.1, reader=_reader(0, 0, 0))
    callback._entries = [(0, "0", None), (1, "1", None), (1, "1.states", None)]
    keeps = [LayerKeepReading(0, 0, 0), LayerKeepReading(1, 80, 1, 280), LayerKeepReading(2, 10, 1, 20)]
    recomputes = [LayerUncheckReading(0, 100, 150), LayerUncheckReading(1, 100, 300)]
    monkeypatch.delenv("HALO_RECOMPUTE_PLAN_NET_UNCHECK", raising=False)
    callback._choose(keeps, recomputes, 190)
    assert (callback.kept, callback.unchecked) == ([1, 2], [0])
    monkeypatch.setenv("HALO_RECOMPUTE_PLAN_NET_UNCHECK", "0")
    callback._choose(keeps, recomputes, 190)
    assert (callback.kept, callback.unchecked) == ([], [1])


def test_the_check_trips_in_the_last_half_of_the_margin():
    assert not is_over_check_headroom(800, 100, 1000, 0.2)
    assert is_over_check_headroom(801, 100, 1000, 0.2)


def test_the_margin_is_a_device_share(monkeypatch):
    monkeypatch.delenv("HALO_RECOMPUTE_PLAN_MARGIN", raising=False)
    assert resolve_plan_margin() == 0.10
    monkeypatch.setenv("HALO_RECOMPUTE_PLAN_MARGIN", "1.5")
    with pytest.raises(ValueError, match="device share"):
        resolve_plan_margin()


class _Layer(nn.Module):
    """A layer whose middle product is a keep site, counting the products its passes compute."""

    def __init__(self):
        super().__init__()
        self.first = nn.Linear(WIDTH, WIDTH, bias=False)
        self.second = nn.Linear(WIDTH, WIDTH, bias=False)
        self.products = 0
        self.replays = 0

    def forward(self, hidden):
        keep = recompute_keep(self)
        if keep.kept is not None:
            self.replays += 1
            middle = replayed_projection(self.first, hidden, keep.kept)
        else:
            self.products += 1
            middle = self.first(hidden)
            keep.hold(middle, nbytes=middle.numel() * middle.element_size(), flops=7)
        return self.second(torch.relu(middle))


def _run(layer: _Layer, hidden: torch.Tensor, *, reentrant: bool = True, keeps: bool = False, measure: bool = False):
    state = layer_recompute(layer)
    state.keeps = keeps
    state.reading = RecomputeReading() if measure else None
    function = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=reentrant), state)
    layer.zero_grad(set_to_none=True)
    layer.products = layer.replays = 0
    x = hidden.detach().requires_grad_(True)
    output = function(layer.forward, x)
    output.square().sum().backward()
    return output.detach(), x.grad, [p.grad.clone() for p in layer.parameters()], state.reading


def test_a_kept_product_is_replayed_in_the_recompute_with_the_full_recompute_gradients():
    torch.manual_seed(0)
    layer, hidden = _Layer(), torch.randn(3, 5, WIDTH)
    full = _run(layer, hidden)
    assert (layer.products, layer.replays) == (2, 0)
    kept = _run(layer, hidden, keeps=True)
    assert (layer.products, layer.replays) == (1, 1)
    torch.testing.assert_close(kept[0], full[0], rtol=0, atol=0)
    torch.testing.assert_close(kept[1], full[1])
    for got, want in zip(kept[2], full[2], strict=True):
        torch.testing.assert_close(got, want)


def test_the_non_reentrant_checkpoint_and_a_no_grad_forward_keep_nothing():
    torch.manual_seed(0)
    layer, hidden = _Layer(), torch.randn(2, 4, WIDTH)
    _run(layer, hidden, reentrant=False, keeps=True)
    assert (layer.products, layer.replays) == (2, 0)
    state = layer_recompute(layer)
    with torch.no_grad():
        scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True), state)(layer.forward, hidden)
    assert layer.products == 3 and layer.replays == 0


def test_a_measured_step_records_tokens_and_what_the_first_pass_offers_without_keeping():
    torch.manual_seed(0)
    layer, hidden = _Layer(), torch.randn(3, 5, WIDTH)
    reading = _run(layer, hidden, measure=True)[3]
    assert (reading.tokens, reading.keep_bytes, reading.keep_flops) == (15, 15 * WIDTH * 4, 7)
    assert (layer.products, layer.replays) == (2, 0)  # measuring keeps nothing


class _UnitLayer(_Layer):
    """A :class:`_Layer` whose last product is a keep site of its own unit, ``"last"``, planned apart."""

    def __init__(self):
        super().__init__()
        self.last_products = 0
        self.last_replays = 0

    def forward(self, hidden):
        keep = recompute_keep(self)
        if keep.kept is not None:
            self.replays += 1
            middle = replayed_projection(self.first, hidden, keep.kept)
        else:
            self.products += 1
            middle = self.first(hidden)
            keep.hold(middle, nbytes=middle.numel() * middle.element_size(), flops=7)
        last_keep = recompute_keep(self.second, unit="last")
        activated = torch.relu(middle)
        if last_keep.kept is not None:
            self.last_replays += 1
            last = replayed_projection(self.second, activated, last_keep.kept)
        else:
            self.last_products += 1
            last = self.second(activated)
            last_keep.hold(last, nbytes=3 * last.numel() * last.element_size(), flops=5)
        # Not the product itself: the checkpoint's output takes its graph, and a kept output would run its backward
        # again from inside itself.
        return torch.tanh(last)


def _run_units(layer: _UnitLayer, hidden: torch.Tensor, *, keeps: bool, unit_keeps: bool, measure: bool = False):
    state = layer_recompute(layer)
    state.unit("last").reading = RecomputeReading() if measure else None
    state.unit("last").keeps = unit_keeps
    layer.last_products = layer.last_replays = 0
    return _run(layer, hidden, keeps=keeps, measure=measure)


def test_a_unit_is_measured_and_kept_apart_from_its_layer():
    torch.manual_seed(0)
    layer, hidden = _UnitLayer(), torch.randn(3, 5, WIDTH)
    full = _run_units(layer, hidden, keeps=False, unit_keeps=False)
    reading = _run_units(layer, hidden, keeps=False, unit_keeps=False, measure=True)[3]
    unit = layer_recompute(layer).units["last"].reading
    assert (reading.keep_bytes, reading.keep_flops) == (15 * WIDTH * 4, 7)
    assert (unit.keep_bytes, unit.keep_flops) == (3 * 15 * WIDTH * 4, 5)
    kept = _run_units(layer, hidden, keeps=False, unit_keeps=True)
    # The layer recomputes its first product; only the unit's last one is replayed.
    assert (layer.products, layer.replays, layer.last_products, layer.last_replays) == (2, 0, 1, 1)
    torch.testing.assert_close(kept[0], full[0], rtol=0, atol=0)
    for got, want in zip(kept[1:3], full[1:3], strict=True):
        torch.testing.assert_close(got, want)


def test_the_replayed_projection_carries_the_linears_gradients():
    torch.manual_seed(0)
    linear = nn.Linear(WIDTH, 2 * WIDTH, bias=False).double()
    hidden = torch.randn(2, 3, WIDTH, dtype=torch.float64, requires_grad=True)
    upstream = torch.randn(2, 3, 2 * WIDTH, dtype=torch.float64)
    linear(hidden).backward(upstream)
    want = hidden.grad.clone(), linear.weight.grad.clone()
    hidden.grad, linear.weight.grad = None, None
    with torch.no_grad():
        output = linear(hidden)
    replayed_projection(linear, hidden, output).backward(upstream)
    torch.testing.assert_close(hidden.grad, want[0])
    torch.testing.assert_close(linear.weight.grad, want[1])
    assert is_plain_projection(linear, hidden)
    assert not is_plain_projection(nn.Linear(WIDTH, WIDTH).double(), hidden)  # a bias
    assert not is_plain_projection(linear, hidden.float())  # operands of two dtypes


def _training_config(**changes):
    values = {
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "torch_compile": False,
        "auto_find_batch_size": False,
        "max_length": 512,
        "per_device_train_batch_size": 2,
    }
    return SimpleNamespace(**{**values, **changes})


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"gradient_checkpointing": False}, "checkpointing is off"),
        ({"torch_compile": True}, "torch_compile"),
        ({"auto_find_batch_size": True}, "auto_find_batch_size"),
        ({"gradient_checkpointing_kwargs": {"offload": True}}, "offload"),
        ({"gradient_checkpointing_kwargs": {"every_n_layers": 2}}, "every_n_layers"),
        ({"max_length": None}, "max_length"),
    ],
)
def test_a_run_the_plan_cannot_price_takes_none(monkeypatch, change, reason):
    monkeypatch.setattr(plan_callback.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(plan_callback, "named_ep_layers", lambda _model: [("layers.1.mixer", None)])
    trainer = SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=False)
    parallelism, model = ParallelismConfig(), _model()
    assert resolve_recompute_plan_refusal(_training_config(), model, parallelism, trainer) is None
    assert reason in resolve_recompute_plan_refusal(_training_config(**change), model, parallelism, trainer)


def _model(**config) -> nn.Module:
    model = nn.Linear(2, 2)
    model.config = SimpleNamespace(num_hidden_layers=4, **config)
    return model


def test_a_run_with_no_recompute_scope_or_with_looped_layers_takes_none(monkeypatch):
    """Without an EP layer nothing installs the scopes the plan measures; a looped layer holds a keep per pass."""
    monkeypatch.setattr(plan_callback.torch.cuda, "is_available", lambda: True)
    trainer, parallelism = SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=False), ParallelismConfig()
    assert "no EP layer" in resolve_recompute_plan_refusal(_training_config(), _model(), parallelism, trainer)
    monkeypatch.setattr(plan_callback, "named_ep_layers", lambda _model: [("layers.1.mixer", None)])
    looped = _model(loop_num_passes=2, loop_layer_index_start=1, loop_layer_index_end=3)
    assert "looped layer" in resolve_recompute_plan_refusal(_training_config(), looped, parallelism, trainer)


LAYERS = 4
GIB = 2**30


def _reader(peak: int, reserved: int, non_torch: int) -> MemoryReader:
    return MemoryReader(lambda: 0, lambda: peak, lambda: reserved, lambda: None, lambda: non_torch)


class _Elapsed:
    """A recompute's start event as the plan reads it: the milliseconds to its end."""

    def __init__(self, milliseconds: float):
        self.milliseconds = milliseconds

    def elapsed_time(self, _end) -> float:
        return self.milliseconds


@pytest.mark.parametrize(
    ("captured", "kind", "expected"),
    [
        ((True, True), "recompute-plan-off:all-graphed", True),
        ((True, False), "recompute-plan-off:unread", False),
        ((False, False), "recompute-plan-off:unread", False),
    ],
    ids=["every_layer_graphed", "one_layer_eager", "no_layer_graphed"],
)
def test_a_step_with_nothing_to_read_is_expected_only_where_every_layer_replays_as_graphs(
    monkeypatch, captured, kind, expected
):
    """At short forwards every layer replays a recompute-free capture, which runs no recompute scope, so the measured
    step reads nothing by design; a layer off the graphs that still read nothing is the plan turned off."""
    monkeypatch.setattr(fallbacks, "_tallies", {})
    layers = [nn.Linear(2, 2) for _ in captured]
    for layer, live in zip(layers, captured, strict=True):
        layer.gradient_checkpointing = True
        if live:
            layer._checkpoint_graphs = SimpleNamespace(captured=SimpleNamespace(dropped=False))
    monkeypatch.setattr(plan_callback, "plan_layers", lambda _model: layers)
    reader = _reader(peak=40 * GIB, reserved=50 * GIB, non_torch=4 * GIB)
    callback = RecomputePlanCallback(expected_tokens=1024, total_device_bytes=100 * GIB, margin=0.1, reader=reader)
    state = SimpleNamespace(global_step=0)
    for _ in range(MEASURE_STEP):
        callback.on_step_begin(None, state, None, model=None)
        callback.on_pre_optimizer_step(None, state, None)
        callback.on_step_end(None, state, None)
    taken = fallbacks.taken_fallbacks()
    assert list(taken) == [kind] and taken[kind].expected is expected
    assert not callback.kept and not callback.unchecked, "a step that read nothing planned keeps"


def _callback_worker(rank: int, out_dir: str, case: str):
    layers = [nn.Linear(2, 2) for _ in range(LAYERS)]
    for layer in layers:
        layer.gradient_checkpointing = True
    plan_callback.plan_layers = lambda _model: layers
    reader = _reader(peak=40 * GIB, reserved=50 * GIB, non_torch=4 * GIB)
    callback = RecomputePlanCallback(expected_tokens=1024, total_device_bytes=100 * GIB, margin=0.1, reader=reader)
    state = SimpleNamespace(global_step=0)
    for step in (1, 2):
        callback.on_step_begin(None, state, None, model=None)
        if step == 2:
            for index, layer in enumerate(layers):
                reading = layer_recompute(layer).reading
                reading.tokens = 1024 if not (case == "off_shape" and rank == 1 and index == 2) else 512
                # Rank 1 routes more rows into layer 1; layer 3 offers the most FLOPs per byte.
                reading.keep_bytes = (8 + 6 * rank * (index == 1)) * GIB
                reading.keep_flops = (10 if index == 3 else 1) * reading.keep_bytes
                if case == "unchecked":
                    # What each recompute left allocated, and its time; rank 1's layer 1 recompute runs longest.
                    reading.recompute_bytes = (12, 4, 30, 9)[index] * GIB
                    microseconds = (1000, 3000 if rank == 1 else 1000, 5000, 100)[index]
                    reading.recompute_events = [(_Elapsed(microseconds / 1000), None)]
        callback.on_pre_optimizer_step(None, state, None)
        callback.on_step_end(None, state, None)
    planned = [layer_recompute(layer).keeps for layer in layers]
    checkpointed = [layer.gradient_checkpointing for layer in layers]
    held = []
    # Steps 3 to 5: within the margin's first half, then rank 1's reserve grows into its last half at step 5.
    for reserved in (70, 80, 80 if case == "plan" else 92):
        callback.reader = _reader(peak=60 * GIB, reserved=(reserved if rank == 1 else 70) * GIB, non_torch=4 * GIB)
        callback.on_step_begin(None, state, None, model=None)
        callback.on_step_end(None, state, None)
        held.append(any(layer_recompute(layer).keeps for layer in layers))
    after = [layer.gradient_checkpointing for layer in layers]
    taken = {kind: [tally.expected, tally.count] for kind, tally in fallbacks.taken_fallbacks().items()}
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as handle:
        json.dump(
            {"planned": planned, "checkpointed": checkpointed, "held": held, "after": after, "taken": taken}, handle
        )


def _units_worker(rank: int, out_dir: str, case: str):
    layers = [nn.Linear(2, 2) for _ in range(2)]
    for layer in layers:
        layer.gradient_checkpointing = True
    plan_callback.plan_layers = lambda _model: layers
    reader = _reader(peak=40 * GIB, reserved=50 * GIB, non_torch=4 * GIB)
    callback = RecomputePlanCallback(expected_tokens=1024, total_device_bytes=100 * GIB, margin=0.1, reader=reader)
    state = SimpleNamespace(global_step=0)
    for step in (1, 2):
        callback.on_step_begin(None, state, None, model=None)
        if step == 2:
            for index, layer in enumerate(layers):
                reading = layer_recompute(layer).reading
                reading.tokens = 1024
                reading.keep_bytes, reading.keep_flops = 12 * GIB, 100 * 12 * GIB
                if case == "unchecked":
                    # Layer 1's recompute leaves half a GiB past its keep and its unit's, and runs longest.
                    reading.recompute_bytes = (30 * GIB, 33 * GIB // 2)[index]
                    reading.recompute_events = [(_Elapsed((1, 5)[index]), None)]
                if case == "one_rank" and rank == 1:
                    # Rank 1's rows took a path without the unit's site, which then never made it there.
                    continue
                unit = layer_recompute(layer).unit("states").reading
                # Layer 1's unit saves more per byte than layer 0's, and both less than either layer's own keeps.
                unit.keep_bytes, unit.keep_flops = 4 * GIB, (2 + index) * 4 * GIB
        callback.on_pre_optimizer_step(None, state, None)
        callback.on_step_end(None, state, None)
    planned = [[layer_recompute(layer).keeps, layer_recompute(layer).units["states"].keeps] for layer in layers]
    checkpointed = [layer.gradient_checkpointing for layer in layers]
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as handle:
        json.dump({"planned": planned, "checkpointed": checkpointed, "kept": callback.kept}, handle)


class _Allocator:
    """A device's allocator stats as torch keeps them without the efficiency callback: the allocated peak since the
    last reset, the reserved bytes each step reports, and the resets the plan made."""

    def __init__(self):
        self.peak = 0
        self.reserved = 0
        self.resets: list[int] = []
        self.step = 0

    def run(self, peak: int, reserved: int) -> None:
        self.peak, self.reserved = max(self.peak, peak), reserved

    def reset(self) -> None:
        self.resets.append(self.step)
        self.peak = 0

    def reader(self, non_torch: int) -> MemoryReader:
        return MemoryReader(lambda: 0, lambda: self.peak, lambda: self.reserved, self.reset, lambda: non_torch)


def _second_round_worker(rank: int, out_dir: str):
    layers = [nn.Linear(2, 2) for _ in range(LAYERS)]
    for layer in layers:
        layer.gradient_checkpointing = True
    plan_callback.plan_layers = lambda _model: layers
    allocator = _Allocator()
    callback = RecomputePlanCallback(
        expected_tokens=1024, total_device_bytes=100 * GIB, margin=0.1, reader=allocator.reader(4 * GIB)
    )
    state = SimpleNamespace(global_step=0)
    keeps = []
    # Step 1 peaks at 150 GiB in its warm-ups; step 2 at 40 (50 reserved); the planned steps at 60 (70, then 80).
    for allocator.step, (peak, reserved) in enumerate(((150, 60), (40, 50), (60, 70), (60, 80)), start=1):
        callback.on_step_begin(None, state, None, model=None)
        allocator.run(peak * GIB, reserved * GIB)
        if allocator.step == 2:
            for index, layer in enumerate(layers):
                reading = layer_recompute(layer).reading
                reading.tokens = 1024
                reading.keep_bytes = (8 + 6 * rank * (index == 1)) * GIB
                reading.keep_flops = (10 if index == 3 else 1) * reading.keep_bytes
        callback.on_pre_optimizer_step(None, state, None)
        callback.on_step_end(None, state, None)
        keeps.append([layer_recompute(layer).keeps for layer in layers])
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as handle:
        json.dump({"keeps": keeps, "resets": allocator.resets}, handle)


def test_without_the_efficiency_callback_each_read_step_is_its_own_and_a_second_round_fills_the_margin(tmp_path):
    """Without the plan's own resets, step 1's warm-up peak (150 GiB, past the 68.8 allowed) would read as step 2's and
    nothing would keep."""
    run_gloo_ranks(_second_round_worker, 2, str(tmp_path))
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    assert results[0] == results[1]
    # Reset at the measured step and at each planned step's start.
    assert results[0]["resets"] == [2, 3, 4]
    keeps = results[0]["keeps"]
    assert keeps[0] == [False] * LAYERS
    # The first round as in the one-set test: 28.8 GiB, layer 1 at rank 1's 14 GiB left out.
    assert keeps[1] == [True, False, True, True]
    # Step 3 reserved 70 GiB, 20 more for 24 planned: growth counts as 1, so the 16 GiB left under the margin take
    # layer 1's 14 GiB.
    assert keeps[2] == [True] * LAYERS
    assert keeps[3] == [True] * LAYERS


@pytest.mark.parametrize("case", ["plan", "one_rank", "unchecked"])
def test_the_callback_plans_a_layers_units_apart_from_it(tmp_path, case):
    """``one_rank``: a unit only rank 0 made is priced from rank 0's reading on every rank, the same plan as ``plan``."""
    run_gloo_ranks(_units_worker, 2, str(tmp_path), case)
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    assert results[0] == results[1]
    if case in ("plan", "one_rank"):
        # Budget 28.8 GiB: both layers' own keeps (24 GiB) first, then layer 1's states unit (4 GiB), not layer 0's.
        assert results[0]["planned"] == [[True, False], [True, True]]
        assert results[0]["checkpointed"] == [True, True]
        return
    # 0.8 GiB left: layer 1's recompute holds 16.5 GiB, half a GiB past the 16 its keep and its unit hold, so it goes
    # unchecked and keeps neither, as it has no recompute; counting only its own keep it would add 4.5 GiB and stay.
    assert results[0]["planned"] == [[True, False], [False, False]]
    assert results[0]["checkpointed"] == [True, False]


@pytest.mark.parametrize("case", ["plan", "off_shape", "check", "unchecked"])
def test_the_callback_plans_one_set_for_the_world_and_a_later_step_can_turn_it_off(tmp_path, case):
    run_gloo_ranks(_callback_worker, 2, str(tmp_path), case)
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    assert results[0] == results[1]
    planned, checkpointed = results[0]["planned"], results[0]["checkpointed"]
    # Each rank reports the world's verdict as its own unexpected fallback, once.
    turned_off = {
        "off_shape": "recompute-plan-off:off-shape",
        "check": "recompute-plan-over",
        "unchecked": "recompute-plan-over",
    }.get(case)
    assert results[0]["taken"] == ({turned_off: [False, 1]} if turned_off else {})
    if case == "off_shape":
        assert planned == [False] * LAYERS and checkpointed == [True] * LAYERS
        return
    # Budget (90 - 4) * 40 / 50 - 40 = 28.8 GiB: layer 3 (8 GiB), layer 0 (8), not layer 1 at rank 1's 14, which rank 0
    # alone (8) would have taken, then layer 2 (8).
    assert planned == [True, False, True, True]
    # 4.8 GiB left: layer 1's 4 GiB recompute at rank 1's 3 ms goes unchecked, where a lone rank 0 would have taken
    # layer 0's (4 GiB beyond its keep at 1 ms); no other fits beside it.
    assert checkpointed == ([True, False, True, True] if case == "unchecked" else [True] * LAYERS)
    # Checked every step: the plan holds through step 4 and, under the check, every rank drops it at step 5, its
    # unchecked layers checkpointed again.
    assert results[0]["held"] == ([True, True, True] if case == "plan" else [True, True, False])
    assert results[0]["after"] == [True] * LAYERS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
