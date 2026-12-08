#!/usr/bin/env python
"""What every rank agrees on before a graphed EP block replays: the call's geometry digest, the same on every rank and
process for the same batch and different for the same token count in another shape, rides the per-forward capacity
all-reduce, which hands back the digest only where every rank sent the same one."""

import functools
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import backends as ep_backends
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.deepep.dispatcher import AgreedDispatch
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.models import checkpoint_graphs
from halo.models.checkpoint_graphs import call_geometry_digest

HIDDEN = 8


def _digest(batch: int, seq: int, **keywords) -> int:
    return call_geometry_digest(torch.zeros(batch, seq, HIDDEN), keywords)


@pytest.mark.cpu
def test_the_digest_follows_the_geometry_not_the_token_count():
    assert _digest(1, 1024) == _digest(1, 1024)
    assert _digest(2, 512) != _digest(1, 1024), "the same tokens in another shape took the same digest"
    rows = torch.tensor([0, 512, 1024])
    assert _digest(1, 1024, cu_seq_lens_q=rows) == _digest(1, 1024, cu_seq_lens_q=rows.clone())
    assert _digest(1, 1024, cu_seq_lens_q=rows) != _digest(1, 1024, cu_seq_lens_q=rows[::2])
    assert _digest(1, 1024, seq_idx=None) != _digest(1, 1024, seq_idx=torch.zeros(1, 1024))
    assert _digest(1, 1024, use_cache=False) != _digest(1, 1024, use_cache=True)
    # Another rank's object of the same type: its repr names an address.
    assert _digest(1, 1024, cache=object()) == _digest(1, 1024, cache=object())
    # Which keywords share a tensor, as a capture's key holds.
    mask = torch.ones(1, 1024)
    assert _digest(1, 1024, a=mask, b=mask) != _digest(1, 1024, a=mask, b=mask.clone())
    assert 0 <= _digest(1, 1024) < 2**62


@pytest.mark.cpu
def test_the_digest_is_the_same_in_every_process():
    code = (
        "import torch; from halo.models.checkpoint_graphs import call_geometry_digest; "
        f"hidden = torch.zeros(2, 512, {HIDDEN}); "
        "print(call_geometry_digest(hidden, {'use_cache': False, 'mask': torch.ones(2, 512)}))"
    )
    seen = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert len(seen) == 1, f"the digest moved with the process's hash seed: {seen}"


def _agree(monkeypatch, tokens: tuple[int, int], digests: tuple[int | None, int]):
    """The forward agreement rank 0 resolves when rank 1 sends ``tokens[1]`` and ``digests[1]``; rank 0 asks with no
    digest where ``digests[0]`` is None."""
    real_tensor = torch.tensor
    monkeypatch.setattr(
        ep_backends.torch, "tensor", lambda data, **kwargs: real_tensor(data, **{**kwargs, "device": "cpu"})
    )
    peer = real_tensor([tokens[1], -tokens[1], digests[1], -digests[1]])
    monkeypatch.setattr(
        ep_backends.dist, "all_reduce", lambda tensor, **kwargs: torch.maximum(tensor, peer, out=tensor)
    )
    monkeypatch.setattr(ep_backends, "EP_CAPACITY_DEDUP", True)
    capacity_scope.bump()
    resolver = SimpleNamespace(_d=SimpleNamespace(dispatch_group=object()))
    digest = None if digests[0] is None else functools.partial(int, digests[0])
    return ep_backends._ElasticBackend._resolve_capacity(resolver, tokens[0], 2, digest)


@pytest.mark.cpu
def test_the_agreement_hands_back_the_digest_only_where_every_rank_sent_it(monkeypatch):
    same = _agree(monkeypatch, (1024, 1024), (7, 7))
    assert same.tokens_uniform and same.call_digest == 7
    reshaped = _agree(monkeypatch, (1024, 1024), (7, 9))
    assert reshaped.tokens_uniform and reshaped.call_digest is None, "a rank's other shape still agreed a digest"
    uneven = _agree(monkeypatch, (1024, 512), (7, 7))
    assert not uneven.tokens_uniform and uneven.capacity == 1024


def _graph_call(monkeypatch, agreed: AgreedDispatch, local_digest: int, **placement) -> tuple[tuple, bool]:
    """``placement``: the layer's expert placement state, contiguous and not counting by default."""
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_TOKENS", 2048)
    layer = SimpleNamespace(
        expert_load_counter=None,
        top_k=2,
        dispatcher=SimpleNamespace(agree_dispatch=lambda *a, **k: agreed),
        **{"_placement_counts": None, "_expert_table": None, **placement},
    )
    return ep_layer.EPMoELayerBase._agree_graph_call(layer, 1024, lambda: local_digest)


def _replayable(monkeypatch, agreed: AgreedDispatch, local_digest: int) -> bool:
    return _graph_call(monkeypatch, agreed, local_digest)[1]


@pytest.mark.cpu
def test_a_forward_whose_first_layer_sent_no_digest_replays_nothing(monkeypatch):
    """A forward's first MoE layer outside a graphed checkpoint, as the recompute plan unchecks it, asks with no
    digest on every rank: the forward agrees on no call, so a later graphed block runs eagerly where it would raise on
    its own digest."""
    unsent = _agree(monkeypatch, (1024, 1024), (None, 0))
    assert unsent.tokens_uniform and unsent.call_digest is None, "an ask without a digest agreed on digest 0"
    agreed = AgreedDispatch(buffer=object(), capacity=1024, tokens_uniform=True, call_digest=unsent.call_digest)
    assert not _replayable(monkeypatch, agreed, 7)


@pytest.mark.cpu
def test_a_layer_replays_only_its_forwards_agreed_call(monkeypatch):
    """Every rank sent digest 7 with the forward's first call: a call of a forward whose ranks sent different digests
    runs eagerly, and a later layer whose own digest is 9, which no collective can agree on, raises."""
    agreed = AgreedDispatch(buffer=object(), capacity=1024, tokens_uniform=True, call_digest=7)
    assert _replayable(monkeypatch, agreed, 7)
    with pytest.raises(RuntimeError, match="HALO_EP_CHECKPOINT_GRAPHS=0"):
        _replayable(monkeypatch, agreed, 9)
    assert not _replayable(monkeypatch, agreed._replace(call_digest=None), 7)
    assert not _replayable(monkeypatch, agreed._replace(capacity=4096), 7), "a call past the budget replayed"
    assert not _replayable(monkeypatch, agreed._replace(tokens_uniform=False), 7)


def test_a_block_every_rank_refused_runs_eagerly_beside_a_replayed_forward(monkeypatch):
    """A block whose capture every rank refused together sends no digest: it runs eagerly instead of raising on a
    digest of its own that differs from the forward's agreed one, and as a forward's first block it makes the forward
    agree on no call, so no later block replays either."""
    agreed = AgreedDispatch(buffer=object(), capacity=1024, tokens_uniform=True, call_digest=7)
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_TOKENS", 2048)
    _, replayable = ep_layer.EPMoELayerBase._agree_graph_call(
        SimpleNamespace(
            expert_load_counter=None,
            top_k=2,
            dispatcher=SimpleNamespace(agree_dispatch=lambda *a, **k: agreed),
            _placement_counts=None,
            _expert_table=None,
        ),
        1024,
        None,
    )
    assert not replayable, "a refused block replayed"
    unsent = _agree(monkeypatch, (1024, 1024), (None, 0))
    assert not _replayable(monkeypatch, agreed._replace(call_digest=unsent.call_digest), 7)


def test_a_refused_layers_prepare_sends_no_digest():
    """The digest a layer's prepare hands its hooks: its call's while it may capture, none once its graphs are
    refused."""
    sent = []

    def prepare(tokens: int, digest):
        sent.append(digest)
        return (), digest is not None

    layer = torch.nn.Linear(HIDDEN, HIDDEN)
    graphs = checkpoint_graphs._LayerGraphs(layer)
    graphs.hooks, graphs.hooks_read = SimpleNamespace(prepare=prepare), True
    function = functools.partial(lambda module, hidden: hidden, layer)
    hidden = torch.zeros(1, 4, HIDDEN)
    graphs.prepare(function, (hidden,), lambda: None)
    assert callable(sent[-1]) and graphs.replayable, "a live layer sent no digest"
    graphs.refused = True
    graphs.prepare(function, (hidden,), lambda: None)
    assert sent[-1] is None and not graphs.replayable, "a refused layer sent a digest"


@pytest.mark.cpu
def test_a_layer_counting_for_its_expert_placement_still_replays_and_keys_the_table_it_maps_through(monkeypatch):
    """Counting leaves a capture's timing alone, as a capture counts nothing; the table a placed layer's dispatch reads
    in place is part of what a capture holds."""
    agreed = AgreedDispatch(buffer=object(), capacity=1024, tokens_uniform=True, call_digest=7)
    table = torch.arange(5)
    key, replayable = _graph_call(
        monkeypatch, agreed, 7, _placement_counts=torch.zeros(4, dtype=torch.int64), _expert_table=table
    )
    assert replayable and key[-1] is table


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
