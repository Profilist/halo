#!/usr/bin/env python
"""Which EP layers latch the quack expert FFN: expert tensor parallelism keeps the torch path, as its sharded FFN (a
partial down projection and routing-weight gradient per shard, summed outside) has no quack test."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import compute
from tests.common.ep_stubs import StubEPLayerBase


def _layer(expert_tp_size: int) -> StubEPLayerBase:
    layer = StubEPLayerBase()
    layer.expert_tp_size = expert_tp_size
    layer._use_grouped_mm = True
    layer._expert_ffn_activation = "relu_sq"
    layer.ep_config = SimpleNamespace(experts_fsdp_managed=False)
    return layer


@pytest.mark.parametrize(("expert_tp_size", "takes"), [(1, True), (2, False)])
def test_expert_tensor_parallelism_keeps_the_torch_path(monkeypatch, expert_tp_size, takes):
    monkeypatch.setattr(compute, "EXPERT_FFN_ENABLED", True)
    monkeypatch.setattr(compute, "supports_quack_expert_ffn", lambda device, activation: True)
    assert _layer(expert_tp_size)._takes_quack_expert_ffn(torch.device("cuda"), torch.bfloat16) is takes


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
