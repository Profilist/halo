#!/usr/bin/env python
"""Which calls of a graph-safe layer reach its graphs without recompute: only an unchecked training call with grad
under HALO_GRAPHS_NO_RECOMPUTE, as a partial of the wrapped forward over the hidden state; a checkpointed or eval call,
the knob off, or a layer whose checkpoint was never made graphed runs the forward as is. On the CPU no call is graphed,
so the unchecked one runs its plain forward and counts toward no capture."""

import functools

import pytest
import torch
import torch.nn as nn

from halo.models.checkpoint_graphs import _LayerGraphs, unchecked_graphs_forward

_KNOB = "HALO_GRAPHS_NO_RECOMPUTE"


class _Layer(nn.Module):
    gradient_checkpointing = False

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, hidden, scale=1.0):
        return self.proj(hidden) * scale


_Layer.forward = unchecked_graphs_forward(_Layer.forward)


class _RecordingGraphs:
    def __init__(self):
        self.calls = []

    def run_unchecked(self, function, args):
        self.calls.append((function, args))
        return function(*args)


@pytest.mark.cpu
def test_only_an_unchecked_training_call_reaches_the_graphs(monkeypatch):
    layer = _Layer().train()
    graphs = layer._checkpoint_graphs = _RecordingGraphs()
    hidden = torch.randn(2, 4)
    monkeypatch.setenv(_KNOB, "1")
    out = layer(hidden, scale=2.0)
    ((function, args),) = graphs.calls
    assert (
        isinstance(function, functools.partial) and function.args == (layer,) and function.keywords == {"scale": 2.0}
    )
    assert args == (hidden,) and torch.equal(out, layer.proj(hidden) * 2.0)
    layer.gradient_checkpointing = True
    layer(hidden)
    layer.gradient_checkpointing = False
    layer.eval()
    layer(hidden)
    layer.train()
    monkeypatch.setenv(_KNOB, "0")
    layer(hidden)
    assert len(graphs.calls) == 1, "a checkpointed, eval or knob-off call reached the graphs"
    del layer._checkpoint_graphs
    monkeypatch.setenv(_KNOB, "1")
    assert torch.equal(layer(hidden), layer.proj(hidden)), "a layer without graphs runs its forward"


@pytest.mark.cpu
def test_an_unchecked_call_off_the_device_runs_its_forward(monkeypatch):
    layer = _Layer().train()
    graphs = layer._checkpoint_graphs = _LayerGraphs(layer)
    graphs.hooks, graphs.hooks_read = None, True
    monkeypatch.setenv(_KNOB, "1")
    hidden = torch.randn(1, 3, 4, requires_grad=True)
    out = layer(hidden)
    out.sum().backward()
    assert out.grad_fn is not None and type(out.grad_fn).__name__ == "MulBackward0", type(out.grad_fn).__name__
    assert hidden.grad is not None and graphs.calls == 0 and graphs.captured is None


@pytest.mark.cpu
def test_a_layer_running_collectives_runs_its_unchecked_forward(monkeypatch):
    layer = _Layer().train()
    graphs = layer._checkpoint_graphs = _LayerGraphs(layer)
    graphs.hooks, graphs.hooks_read = object(), True
    monkeypatch.setenv(_KNOB, "1")
    hidden = torch.randn(1, 3, 4)
    assert torch.equal(layer(hidden), layer.proj(hidden))
    assert graphs.calls == 0 and graphs.slots is None, "a collective layer's unchecked call reached a graph decision"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
