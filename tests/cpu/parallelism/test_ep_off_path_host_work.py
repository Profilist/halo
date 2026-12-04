#!/usr/bin/env python
"""What an EP layer's forward costs the host where the short-forward paths stay off: the dispatcher answers a second
ask for the same forward's agreement without touching the buffer again (the layer asks before its dispatch, and the
dispatch asks again), and a graph-registered layer running collectives goes straight to its eager checkpoint for a call
no rank may replay, building nothing a graph takes. Each check has its positive side, so a cache that never refreshes
or a wrapper that skips a replayable call fails too."""

import functools
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.models import checkpoint_graphs
from halo.models.checkpoint_graphs import CollectiveGraphHooks, graphed_checkpoint_func
from halo.models.gradient_checkpointing import RecomputeScope
from tests.common.ep_stubs import LoopbackBackend
from tests.common.parallelism import single_process_ep_config

NUM_EXPERTS, HIDDEN, TOP_K = 4, 8, 2


class _CountingBackend(LoopbackBackend):
    def __init__(self, dispatcher, log: list):
        super().__init__(dispatcher, log)
        self.ensures = 0

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool, call_digest=None) -> None:
        self.ensures += 1


@pytest.fixture
def dispatcher(monkeypatch):
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())
    d = DeepEPDispatcher(single_process_ep_config(NUM_EXPERTS), NUM_EXPERTS, HIDDEN)
    d._noop = False
    d.backend = _CountingBackend(d, [])
    capacity_scope.bump()
    return d


def _dispatch(d: DeepEPDispatcher, tokens: int):
    x = torch.randn(tokens, HIDDEN)
    topk_idx = torch.randint(0, NUM_EXPERTS, (tokens, TOP_K))
    return d.dispatch(x, topk_idx, torch.rand(tokens, TOP_K), owner=nn.Linear(1, 1).eval())


@pytest.mark.cpu
def test_a_forward_asks_the_buffer_once(dispatcher):
    for _ in range(3):
        dispatcher.agree_dispatch(16, TOP_K)
    _dispatch(dispatcher, 16)
    assert dispatcher.backend.ensures == 1, "the layer's asks and its dispatch each looked at the buffer"
    capacity_scope.bump()
    dispatcher.agree_dispatch(16, TOP_K)
    _dispatch(dispatcher, 16)
    assert dispatcher.backend.ensures == 2, "the next forward answered from the last one's agreement"
    dispatcher.agree_dispatch(24, TOP_K)
    assert dispatcher.backend.ensures == 3, "another dispatch size answered from the first's agreement"
    dispatcher.backend._arena = SimpleNamespace(buffer=object(), release=lambda free_buffer: None)
    dispatcher.agree_dispatch(24, TOP_K)
    assert dispatcher.backend.ensures == 4, "a rebuilt buffer answered from the old one's agreement"
    dispatcher.destroy(free_buffer=False)
    dispatcher.agree_dispatch(24, TOP_K)
    assert dispatcher.backend.ensures == 5, "a destroyed dispatcher answered from its old agreement"


@pytest.mark.cpu
def test_without_the_capacity_dedup_every_ask_looks(dispatcher, monkeypatch):
    monkeypatch.setattr(ep_dispatcher, "EP_CAPACITY_DEDUP", False)
    dispatcher.agree_dispatch(16, TOP_K)
    dispatcher.agree_dispatch(16, TOP_K)
    _dispatch(dispatcher, 16)
    assert dispatcher.backend.ensures == 3


class _CollectiveLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(HIDDEN, HIDDEN)
        self.replayable = False
        self.prepared = 0

    def forward(self, hidden):
        return self.proj(hidden)

    def prepare(self, tokens: int, digest):
        self.prepared += 1
        return (), self.replayable


@pytest.mark.cpu
def test_a_call_no_rank_replays_builds_nothing_for_a_graph(monkeypatch):
    layer = _CollectiveLayer()
    hooks = CollectiveGraphHooks(
        agree=bool, prepare=layer.prepare, state=list, scope=RecomputeScope, pinned=frozenset()
    )
    registration = (lambda _layer: True, lambda _layer, _kwargs: None, lambda _layer: hooks)
    monkeypatch.setitem(checkpoint_graphs._graph_safe_layers, _CollectiveLayer, registration)
    built = []
    original_call = checkpoint_graphs._LayerGraphs.call
    monkeypatch.setattr(
        checkpoint_graphs._LayerGraphs, "call", lambda self, *a: built.append(1) or original_call(self, *a)
    )
    eager = []
    graphed = graphed_checkpoint_func(layer, lambda function, *args: eager.append(1) or function(*args))
    function = functools.partial(_CollectiveLayer.forward, layer)
    hidden = torch.randn(4, HIDDEN, requires_grad=True)
    for _ in range(3):
        graphed(function, hidden).sum().backward()
    assert layer.prepared == 3, "the per-forward collectives must run on every call"
    assert len(eager) == 3 and not built, "a call no rank replays built a graph call"
    assert layer._checkpoint_graphs.calls == 0, "a call no rank replays counted toward the capture"
    layer.replayable = True
    graphed(function, hidden).sum().backward()
    assert built == [1] and len(eager) == 4, "a replayable call skipped the graph path"
    assert layer._checkpoint_graphs.calls == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
