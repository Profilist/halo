#!/usr/bin/env python
"""Which dispatches send MXFP8 rows: only under HALO_EP_MXFP8_DISPATCH, on a backend that carries them, off the
sync-free path, at a hidden width whole packed scale words cover, and from the agreed tokens-per-rank threshold, all
read off the layer or the group's agreement; the legacy V1 backend refuses them."""

from types import SimpleNamespace

import pytest

from halo.distributed.expert_parallel.deepep import backends
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.dispatcher import AgreedDispatch, DeepEPDispatcher


@pytest.mark.parametrize(
    ("knob", "carries", "sync_free", "capacity", "hidden", "sends"),
    [
        (True, True, False, 16384, 2688, True),  # at the threshold, Lightning's width
        (True, True, False, 16383, 2688, False),  # one token short
        (False, True, False, 65536, 2688, False),  # the knob off
        (True, False, False, 65536, 2688, False),  # a backend that cannot carry them
        (True, True, True, 65536, 2688, False),  # the sync-free path
        (True, True, False, 65536, 2880, False),  # whole 32-column blocks, a part-filled scale word
        (True, True, False, 65536, 160, False),
        (True, True, False, 65536, 4096, True),
    ],
)
def test_mxfp8_dispatch_reads_the_agreement(monkeypatch, knob, carries, sync_free, capacity, hidden, sends):
    monkeypatch.setattr(ep_dispatcher, "EP_MXFP8_DISPATCH", knob)
    monkeypatch.setattr(ep_dispatcher, "EP_MXFP8_DISPATCH_MIN_TOKENS", 16384)
    dispatcher = SimpleNamespace(backend=SimpleNamespace(SUPPORTS_MXFP8_DISPATCH=carries), hidden_dim=hidden)
    agreed = AgreedDispatch(buffer=object(), capacity=capacity, tokens_uniform=True, call_digest=None)
    assert DeepEPDispatcher.dispatches_mxfp8(dispatcher, agreed, sync_free=sync_free) is sends


def test_only_the_elastic_backend_carries_mxfp8_rows():
    assert backends._ElasticBackend.SUPPORTS_MXFP8_DISPATCH
    assert not backends._LegacyBackend.SUPPORTS_MXFP8_DISPATCH
    with pytest.raises(NotImplementedError, match="MXFP8"):
        backends._LegacyBackend.dispatch_forward(object.__new__(backends._LegacyBackend), None, None, None, mxfp8=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
