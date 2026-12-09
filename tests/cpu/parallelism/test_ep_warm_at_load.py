#!/usr/bin/env python
"""``HALO_EP_WARM_AT_LOAD``: the load-time warm-up warms each EP layer's expert kernels with the layer's half dtype,
latent width and top-k, as its first forward would, and none with the knob off or on a layer without CUDA weights."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import layer as layer_module


class _Layer:
    def __init__(self, cuda: bool):
        self.hidden_dim, self.top_k, self.calls, self.sync_free_reads = 64, 6, [], 0
        self._params = [SimpleNamespace(is_cuda=cuda, dtype=torch.bfloat16, device=torch.device("cuda", 0))]

    def parameters(self):
        return iter(self._params)

    def _warm_expert_kernels(self, device, dtype, hidden, top_k):
        self.calls.append((device, dtype, hidden, top_k))

    def _dispatch_stays_on_device(self):
        self.sync_free_reads += 1
        return False


@pytest.mark.parametrize("knob", [True, False])
def test_each_cuda_layer_warms_as_its_first_forward_would(monkeypatch, knob):
    layers = [_Layer(cuda=True), _Layer(cuda=False)]
    monkeypatch.setattr(
        layer_module, "named_ep_layers", lambda _model: [(f"l{i}", lay) for i, lay in enumerate(layers)]
    )
    monkeypatch.setattr(layer_module, "WARM_EP_AT_LOAD", knob)
    layer_module.warm_ep_layer_kernels(torch.nn.Linear(1, 1))
    expected = [(torch.device("cuda", 0), torch.bfloat16, 64, 6)] if knob else []
    assert layers[0].calls == expected and layers[1].calls == []
    # Read once at load, so a GPU without sync-free dispatch reports it before the first step.
    assert [lay.sync_free_reads for lay in layers] == [int(knob), 0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
