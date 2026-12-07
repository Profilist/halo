#!/usr/bin/env python
"""Which EP layers latch the quack expert FFN: expert tensor parallelism keeps the torch path, as its sharded FFN (a
partial down projection and routing-weight gradient per shard, summed outside) has no quack test. Which receives take
its MXFP8 operands: only with the knob latched, and from the rows-per-expert threshold, a sync-free receive judged by
its agreed capacity. The pinned GEMM configs follow each device's capability, read once per device."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels import moe_expert_ffn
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


@pytest.mark.parametrize(
    ("latched", "recv_counts", "valid_rows", "takes"),
    [
        (True, (64,) * 16, None, True),  # 64 slots per expert, at the threshold
        (True, (64,) * 15 + (63,), None, False),  # one slot short
        (False, (640,) * 16, None, False),  # the knob off
        (True, None, torch.tensor([1]), True),  # sync-free: a 256-row capacity x top-4 over 16 experts is 64
    ],
)
def test_mxfp8_takes_receives_from_the_rows_threshold(monkeypatch, latched, recv_counts, valid_rows, takes):
    monkeypatch.setattr(compute, "EXPERT_FFN_MXFP8_MIN_ROWS", 64)
    layer = _layer(1)
    layer._quack_expert_mxfp8 = latched
    layer.experts_per_rank, layer.ep_size = 16, 8
    experts = torch.zeros((8 * 256 if valid_rows is not None else 256, 4), dtype=torch.long)
    assert layer._runs_mxfp8(experts, recv_counts, valid_rows) is takes


def test_the_pinned_configs_read_each_devices_capability_once(monkeypatch):
    """The forward looks its configs up per call: the same objects every time, as quack keys their plans by identity,
    and a device of another capability gets its own answer."""
    capabilities, reads = {0: (10, 0), 1: (9, 0)}, []
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device: reads.append(device.index) or capabilities[device.index]
    )
    monkeypatch.setattr(moe_expert_ffn, "_quack", lambda: SimpleNamespace(config_cls=SimpleNamespace))
    monkeypatch.setattr(moe_expert_ffn, "_disabled", [])
    moe_expert_ffn._configs.cache_clear()
    blackwell, hopper = torch.device("cuda", 0), torch.device("cuda", 1)
    try:
        first = moe_expert_ffn._configs(blackwell)
        for _ in range(3):
            assert moe_expert_ffn._configs(blackwell) is first and first["up"].tile_n == 256
            assert moe_expert_ffn.supports_quack_expert_ffn(blackwell, "relu_sq")
            assert not moe_expert_ffn.supports_quack_expert_ffn(hopper, "relu_sq")
        assert reads == [0, 1], "a config lookup read the device capability again"
    finally:
        moe_expert_ffn._configs.cache_clear()


@pytest.mark.parametrize(("hidden", "expert", "takes"), [(2688, 1856, True), (16, 1856, False), (2688, 48, False)])
def test_mxfp8_latches_only_on_whole_scale_blocks(monkeypatch, hidden, expert, takes):
    """Lightning's widths take MXFP8; a tiny model's 16-wide hidden state or an expert width off 32 keeps bf16, as the
    row quantize takes whole 32-element blocks."""
    layer = _layer(1)
    monkeypatch.setattr(layer, "_expert_intermediate_width", lambda: expert, raising=False)
    monkeypatch.setattr(layer, "_combine_width", lambda: None, raising=False)
    assert layer._mxfp8_widths(hidden) is takes


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
