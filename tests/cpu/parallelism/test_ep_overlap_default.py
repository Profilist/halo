#!/usr/bin/env python
"""The default overlap of compute beside DeepEP starts at 4,096 tokens per rank, where the backward is bound by the
GPU with every DeepEP pass exposed; a 2,048-token forward, which dispatches sync-free, keeps them apart. The decision
reads the capacity the dispatch group agreed on, so every rank decides alike."""

from types import SimpleNamespace

import pytest

from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from tests.common.ep_stubs import StubEPLayerBase


@pytest.mark.parametrize(("capacity", "overlaps"), [(2048, False), (4095, False), (4096, True), (8192, True)])
def test_the_shared_expert_overlaps_from_4096_tokens(monkeypatch, capacity, overlaps):
    monkeypatch.setattr(ep_layer, "_SHARED_OVERLAP", None)
    layer = StubEPLayerBase()
    layer.ep_size = 8
    layer.dispatcher = SimpleNamespace(agree_dispatch=lambda tokens, top_k: SimpleNamespace(capacity=capacity))
    assert layer._agree_shared_overlap(capacity, 6) is overlaps


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
