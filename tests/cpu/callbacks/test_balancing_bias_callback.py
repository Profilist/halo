#!/usr/bin/env python
""":class:`BalancingBiasCallback`: zero-load warning, summary gate, lazy counter.
All-zero counters make the DeepSeek-V3 sign update ``sign(0-0)=0``, a silent no-op every step."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import halo.callbacks.balancing as balancing
from halo.callbacks.balancing import BalancingBiasCallback


class _Router(torch.nn.Module):
    def __init__(self, counts=None, num_experts=4):
        super().__init__()
        self.balancing_biases = torch.zeros(num_experts)
        self.expert_load_counter = None if counts is None else torch.tensor(counts, dtype=torch.float32)


class _Model(torch.nn.Module):
    def __init__(self, routers):
        super().__init__()
        self.routers = torch.nn.ModuleList(routers)


def _capture_warnings(fn):
    calls: list[str] = []
    orig = balancing.logger.warning
    balancing.logger.warning = lambda msg, *a, **k: calls.append(str(msg))
    try:
        fn()
    finally:
        balancing.logger.warning = orig
    return calls


def _step(callback, model):
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None, model=model)


def test_warns_once_on_all_zero_counters_at_first_update():
    model = _Model([_Router(counts=[0, 0, 0, 0])])
    callback = BalancingBiasCallback()
    warnings = _capture_warnings(lambda: _step(callback, model))
    assert any("ZERO" in w for w in warnings), f"no zero-counter warning emitted: {warnings}"
    assert torch.equal(model.routers[0].balancing_biases, torch.zeros(4))
    model.routers[0].expert_load_counter = torch.zeros(4)
    warnings2 = _capture_warnings(lambda: _step(callback, model))
    assert not any("ZERO" in w for w in warnings2), f"zero-counter warning repeated: {warnings2}"


def test_no_warning_with_real_load_and_bias_moves():
    model = _Model([_Router(counts=[10, 0, 0, 0])])
    callback = BalancingBiasCallback(update_rate=1e-3)
    warnings = _capture_warnings(lambda: _step(callback, model))
    assert not any("ZERO" in w for w in warnings), f"spurious zero-counter warning: {warnings}"
    biases = model.routers[0].balancing_biases
    assert biases[0] < 0 < biases[1], "sign update did not move the biases toward balance"


def test_metric_summary_derives_on_the_first_step_and_every_nth():
    """Slot 0 carries the lowest load, so each update raises its bias by one ``update_rate`` step."""
    model = _Model([_Router(counts=[1, 2, 3, 4])])
    callback = BalancingBiasCallback(log_every_n_steps=3)
    derived, slot0_bias = [], []
    for step in range(1, 8):
        model.routers[0].expert_load_counter = torch.tensor([1.0, 2.0, 3.0, 4.0])
        callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None, model=model)
        slot0_bias.append(model.routers[0].balancing_biases[0].item())
        logs: dict = {}
        callback.on_log(args=None, state=None, control=None, logs=logs)
        if "moe/load_cv" in logs:
            derived.append(step)
    assert derived == [1, 3, 6]
    assert slot0_bias == pytest.approx([1e-3 * k for k in range(1, 8)])


def test_deferred_reads_log_and_update_as_the_step_end_reads(monkeypatch):
    """``HALO_BALANCING_DEFERRED_READS``: over several routers and steps, the biases and the logged ``moe/*`` match the
    step-end read bit for bit; deferred, a step end leaves the summary to its on_log."""
    runs = {}
    for deferred in (False, True):
        monkeypatch.setattr(balancing, "DEFERRED_READS", deferred)
        model = _Model([_Router(counts=[1, 2, 3, 4]), _Router(counts=[4, 0, 7, 1])])
        callback, logged = BalancingBiasCallback(), []
        for step in range(1, 4):
            for router, counts in zip(
                model.routers, ([1.0, 2.0, 3.0, 4.0], [4.0, float(step), 7.0, 1.0]), strict=True
            ):
                router.expert_load_counter = torch.tensor(counts)
            callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None, model=model)
            if deferred and step > 1:
                assert not callback._pending and callback._pending_counts is not None
            logs: dict = {}
            callback.on_log(args=None, state=None, control=None, logs=logs)
            logged.append(logs)
        runs[deferred] = ([router.balancing_biases.clone() for router in model.routers], logged)
    assert all(torch.equal(a, b) for a, b in zip(runs[False][0], runs[True][0], strict=True))
    assert runs[False][1] == runs[True][1]


@pytest.mark.parametrize("exclude_last_slot", [False, True], ids=["all_slots", "discard_slot"])
def test_a_step_end_read_ahead_steps_counts_and_logs_as_the_step_end(exclude_last_slot):
    """``read_step_end_ahead``, which the trainer launches during the optimizer update: from step 2 on, the biases, the
    run totals and the logged ``moe/*`` match the step end's own bit for bit, and the step end then reduces nothing."""
    runs = {}
    for ahead in (False, True):
        model = _Model([_Router(counts=[1, 2, 3, 4]), _Router(counts=[4, 0, 7, 1])])
        callback, logged, step_end_reduces = BalancingBiasCallback(exclude_last_slot=exclude_last_slot), [], []
        reduce = callback._reduced_counters
        callback._reduced_counters = lambda step, routers: step_end_reduces.append(step) or reduce(step, routers)
        for step in range(1, 5):
            for router, counts in zip(
                model.routers, ([1.0, 2.0, 3.0, 4.0], [4.0, float(step), 7.0, 1.0]), strict=True
            ):
                router.expert_load_counter = torch.tensor(counts)
            state = SimpleNamespace(global_step=step - 1)
            if ahead:
                callback.read_step_end_ahead(model, state)
            reduces_before = len(step_end_reduces)
            state.global_step = step
            callback.on_step_end(args=None, state=state, control=None, model=model)
            if ahead and step > 1:
                assert len(step_end_reduces) == reduces_before, "the step end reduced the counters again"
                assert all(not router.expert_load_counter.any() for router in model.routers)
            logs: dict = {}
            callback.on_log(args=None, state=None, control=None, logs=logs)
            logged.append(logs)
        runs[ahead] = (
            [router.balancing_biases.clone() for router in model.routers],
            [counts.clone() for counts in callback._run_counts],
            logged,
            step_end_reduces,
        )
    assert all(torch.equal(a, b) for a, b in zip(runs[False][0], runs[True][0], strict=True))
    assert all(torch.equal(a, b) for a, b in zip(runs[False][1], runs[True][1], strict=True))
    assert runs[False][2] == runs[True][2] and all("moe/load_cv" in logs for logs in runs[True][2])
    assert runs[True][3] == [1, 2, 3, 4], "premise: step 1 reduces at its end, the later steps ahead of it"


def test_a_read_ahead_of_another_run_never_stands_in_for_a_step_end():
    """A run interrupted between its read-ahead and its step end leaves the read-ahead behind; a later ``train()``,
    whose state is new, steps its biases at its own step end even at the same step number."""
    model = _Model([_Router(counts=[1, 2, 3, 4])])
    callback = BalancingBiasCallback()
    _step(callback, model)
    interrupted = SimpleNamespace(global_step=1)
    callback.read_step_end_ahead(model, interrupted)
    stepped = model.routers[0].balancing_biases.clone()
    model.routers[0].expert_load_counter = torch.tensor([1.0, 2.0, 3.0, 4.0])
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=2), control=None, model=model)
    assert not torch.equal(model.routers[0].balancing_biases, stepped), (
        "the new run's step 2 took the stale read-ahead"
    )


def test_missing_counter_is_created_at_the_bias_width():
    router = _Router(counts=None, num_experts=5)
    _step(BalancingBiasCallback(), _Model([router]))
    assert router.expert_load_counter.dtype == torch.float32
    assert torch.equal(router.expert_load_counter, torch.zeros(5))
    assert torch.equal(router.balancing_biases, torch.zeros(5))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
