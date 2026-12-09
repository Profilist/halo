#!/usr/bin/env python
"""Which call of a layer without collectives captures its graphs: a checkpointed call the second, after one eager call
fixed the key and warmed its kernels; an unchecked call (a layer the recompute plan stopped checkpointing, whose
checkpoint already warmed them) its first, so the capture lands in the step the plan's change takes effect, which that
step's check then prices, and not a step later. The capture itself and its replay are stand-ins on the CPU."""

import functools

import pytest
import torch

from halo.models import checkpoint_graphs

_WIDTH = 4


class _Captured:
    def __init__(self, call, slots, hooks, *, recomputes):
        self.key, self.pending, self.recomputes, self.dropped = call.key, False, recomputes, False

    def reads_parameters_of(self, call) -> bool:
        return True

    def shares_live_buffer(self, call) -> bool:
        return False


def _call(layer: torch.nn.Module, tokens: int = 8) -> checkpoint_graphs._Call:
    hidden = torch.zeros(1, tokens, _WIDTH)
    key = checkpoint_graphs._CallKey((tuple(hidden.shape),), (), ())
    return checkpoint_graphs._Call(functools.partial(type(layer).forward, layer), hidden, [], [], key)


@pytest.fixture
def layer(monkeypatch) -> torch.nn.Module:
    """A layer holding its graphs, which hold it weakly."""
    monkeypatch.setattr(checkpoint_graphs, "_CapturedLayer", _Captured)
    monkeypatch.setattr(checkpoint_graphs._GraphedCheckpoint, "apply", lambda captured, call, *rest: "replayed")
    layer = torch.nn.Linear(_WIDTH, _WIDTH)
    layer._checkpoint_graphs = checkpoint_graphs._LayerGraphs(layer)
    layer._checkpoint_graphs.slots = []
    return layer


def test_a_checkpointed_call_captures_at_the_second_call(layer):
    graphs = layer._checkpoint_graphs
    call = _call(layer)
    assert graphs.run(call, lambda: "eager") == "eager", "the first checkpointed call captured"
    assert graphs.captured is None
    assert graphs.run(call, lambda: "eager") == "replayed", "the second checkpointed call did not capture"
    assert graphs.captured is not None


def test_an_unchecked_call_captures_at_the_first_call(layer, monkeypatch):
    graphs = layer._checkpoint_graphs
    call = _call(layer)
    monkeypatch.setattr(graphs, "call", lambda function, args, kwargs, limit: call)
    monkeypatch.setattr(graphs, "_collective_hooks", lambda: None)
    assert graphs.run_unchecked(functools.partial(type(layer).forward, layer), (call.hidden,)) == "replayed"
    assert graphs.captured is not None and graphs.calls == 1, "the first unchecked call did not capture"


def test_an_unchecked_call_off_the_capture_runs_its_forward(layer, monkeypatch):
    graphs = layer._checkpoint_graphs
    calls = iter([_call(layer, 8), _call(layer, 16)])
    monkeypatch.setattr(graphs, "call", lambda function, args, kwargs, limit: next(calls))
    monkeypatch.setattr(graphs, "_collective_hooks", lambda: None)
    forward = functools.partial(type(layer).forward, layer)
    assert graphs.run_unchecked(forward, (torch.zeros(1, 8, _WIDTH),)) == "replayed"
    out = graphs.run_unchecked(forward, (torch.zeros(1, 16, _WIDTH),))
    assert isinstance(out, torch.Tensor) and out.shape == (1, 16, _WIDTH), "a call off the captured shape replayed"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
