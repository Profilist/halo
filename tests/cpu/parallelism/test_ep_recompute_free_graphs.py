"""MoE blocks replayed as recompute-free CUDA graphs (``HALO_GRAPHS_NO_RECOMPUTE``): a layer running collectives
captures without recompute exactly where the knob says, and its forward with grad, which no recompute scope frames,
dispatches with the receive counts on the device inside the graph forward's context at the short capacity only,
as a reentrant first pass does, and with them on the host outside it."""

import contextlib
import functools
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models import checkpoint_graphs
from halo.models.gradient_checkpointing import RecomputeScope


def _sync_free_layer():
    return SimpleNamespace(
        _in_graph_forward=False,
        _dispatch_stays_on_device=lambda: True,
        dispatcher=SimpleNamespace(agree_dispatch=lambda tokens, top_k: SimpleNamespace(capacity=tokens)),
    )


def test_a_graph_forward_dispatches_sync_free_at_the_short_capacity(monkeypatch):
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_DISPATCH", True)
    layer = _sync_free_layer()
    budget = ep_layer.EP_SYNC_FREE_TOKENS
    assert not EPMoELayerBase._agree_sync_free(layer, budget, 6), "no scope and no graph forward kept counts on device"
    with EPMoELayerBase._graph_forward(layer):
        assert EPMoELayerBase._agree_sync_free(layer, budget, 6)
        assert not EPMoELayerBase._agree_sync_free(layer, budget + 1, 6)
    assert not layer._in_graph_forward
    with pytest.raises(RuntimeError), EPMoELayerBase._graph_forward(layer):
        raise RuntimeError("capture")
    assert not layer._in_graph_forward, "a forward that raised left the flag on"


@pytest.mark.parametrize("recompute_free, forward", [(True, True), (False, True), (True, False)])
def test_a_collective_capture_recomputes_as_the_knobs_say(monkeypatch, recompute_free, forward):
    """Without recompute only where the knob says and the layer gives a graph forward context (an EP layer under
    ``HALO_EP_GRAPHS_NO_RECOMPUTE``)."""
    seen = []

    def captured_layer(call, slots, hooks, *, recomputes=True):
        seen.append(recomputes)
        raise checkpoint_graphs._Refused("recorded")

    monkeypatch.setattr(checkpoint_graphs, "_CapturedLayer", captured_layer)
    monkeypatch.setattr(checkpoint_graphs, "uses_recompute_free_graphs", lambda: recompute_free)
    module = nn.Linear(2, 2)
    graphs = checkpoint_graphs._LayerGraphs(module)
    graphs.slots = []
    call = SimpleNamespace(key="key")
    hooks = checkpoint_graphs.CollectiveGraphHooks(
        agree=bool,
        prepare=None,
        state=list,
        scope=RecomputeScope,
        pinned=frozenset(),
        forward=contextlib.nullcontext if forward else None,
    )
    eager = functools.partial(torch.zeros, 1)
    for _ in range(checkpoint_graphs.CAPTURE_CALL):
        graphs.run_collective(call, hooks, eager)
    assert seen == [not (recompute_free and forward)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
