#!/usr/bin/env python
"""A recompute-free capture the recompute plan drops is freed by reference counting alone: with cyclic collection off
and every object frozen, as TrainingGCCallback leaves the process from step 2 (``gc.freeze`` puts the step-2 captures
where no ``gc.collect`` looks), dropping the layer's capture frees it, its held output and the activations its forward's
autograd graph saved. A reference cycle through any of them would keep a graph pool's activations for the rest of the
run, and fails here. On the CPU the CUDA stream, pool and graph calls are stand-ins under which the captured passes run
eagerly."""

import contextlib
import functools
import gc
import weakref

import pytest
import torch
import torch.nn as nn

from halo.models import checkpoint_graphs

_WIDTH = 8
# Saved activations of the layer's forwards, by weak reference.
_saved: list[weakref.ref] = []


class _Scale(torch.autograd.Function):
    """``x * w``, saving its inputs and a non-tensor on the context as the toolkit's kernels do."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        ctx.width = x.shape[-1]
        _saved.append(weakref.ref(x))
        return x * w

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, w = ctx.saved_tensors
        return grad * w, (grad * x).sum(0)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(_WIDTH, _WIDTH)
        self.scale = nn.Parameter(torch.ones(_WIDTH))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return _Scale.apply(torch.relu(self.proj(hidden)), self.scale)


class _Stream:
    def wait_stream(self, other) -> None:
        pass


class _Graph:
    def replay(self) -> None:
        pass


@contextlib.contextmanager
def _nothing(*args, **kwargs):
    yield


@pytest.fixture
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: _Stream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kwargs: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", _nothing)
    monkeypatch.setattr(torch.cuda, "graph", _nothing)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 0))
    monkeypatch.setattr(checkpoint_graphs, "_syncs_raise", _nothing)
    monkeypatch.setattr(checkpoint_graphs, "_capture_resources", {})
    monkeypatch.setattr(checkpoint_graphs, "_recompute_free_pools", {})


def _captured_layer(layer: _Layer) -> tuple[checkpoint_graphs._LayerGraphs, list[weakref.ref]]:
    """The layer's graphs holding a recompute-free capture that replayed one forward and backward, and weak references
    to the capture, its held output and the activations its forward graph saved."""
    graphs = checkpoint_graphs._LayerGraphs(layer)
    graphs.slots = [(m, n) for m in layer.modules() for n, p in m._parameters.items() if p is not None]
    parameters = [module._parameters[name] for module, name in graphs.slots]
    hidden = torch.randn(4, _WIDTH, requires_grad=True)
    key = checkpoint_graphs._CallKey((tuple(hidden.shape),), (), tuple(tuple(p.shape) for p in parameters))
    call = checkpoint_graphs._Call(functools.partial(_Layer.forward, layer), hidden, [], parameters, key)
    captured = checkpoint_graphs._CapturedLayer(call, graphs.slots, None, recomputes=False)
    held = len(_saved)
    out = checkpoint_graphs._GraphedCheckpoint.apply(captured, call, call.hidden, *call.parameters)
    out.sum().backward()
    assert captured.backward_graph is not None and layer.scale.grad is not None, "the capture never replayed"
    graphs.captured = captured
    references = [weakref.ref(captured), weakref.ref(captured.held_output), _saved[held - 1]]
    assert all(reference() is not None for reference in references)
    return graphs, references


def test_a_dropped_recompute_free_capture_is_freed_without_the_cyclic_collector(no_cuda):
    layer = _Layer()
    graphs, references = _captured_layer(layer)
    enabled = gc.isenabled()
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        tokens = checkpoint_graphs.graph_tokens() + 1
        graphs.drop_recompute_free_capture(torch.zeros(tokens, _WIDTH))
        assert graphs.captured is None and graphs.refused, "the capture was not dropped"
        alive = [name for name, ref in zip(("capture", "output", "activation"), references, strict=True) if ref()]
        assert not alive, f"reference counting left the dropped {alive} alive: a cycle holds them"
    finally:
        gc.unfreeze()
        if enabled:
            gc.enable()


def test_the_control_with_a_cycle_keeps_the_capture(no_cuda):
    """A capture its own held output points back to stays alive once dropped, so the check above can fail."""
    layer = _Layer()
    graphs, references = _captured_layer(layer)
    graphs.captured.held_output.cycle = graphs.captured
    enabled = gc.isenabled()
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        graphs.drop_recompute_free_capture(torch.zeros(checkpoint_graphs.graph_tokens() + 1, _WIDTH))
        assert references[0]() is not None, "a capture in a cycle was freed with the collector off"
    finally:
        gc.unfreeze()
        if enabled:
            gc.enable()
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
