#!/usr/bin/env python
"""An unchecked Nemotron-H EP layer (grad on, no checkpoint scope) gates on its selected logits replayed as columns of
the router's product, as a reentrant recompute does, and routes and differentiates as the dense path did: the same
experts, gate weights and gradients, the dispatch reading the replay's view of the input so one backward sums both
readers' gradients. A no-grad forward keeps the dense routing and takes no replay."""

import pytest
import torch
from torch import nn
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import shared_experts_layer
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.models import TINY_NEMOTRON_H_CONFIG


def _layer() -> EPNemotronHMoELayer:
    torch.manual_seed(0)
    block = NemotronHMoE(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=1)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.05)
    return stubbed_rank_ep_layer(EPNemotronHMoELayer, block, 1, 1, 0, grouped=True).float()


def _route(layer, flat, route):
    layer.gate.weight.grad = None
    x = flat.clone().requires_grad_(True)
    indices, weights = route(x)
    weights.backward(torch.linspace(-1, 1, weights.numel()).view_as(weights))
    return indices, weights.detach(), x.grad, layer.gate.weight.grad


def test_an_unchecked_layer_replays_the_selected_logits(monkeypatch):
    layer = _layer()
    flat = torch.randn(37, TINY_NEMOTRON_H_CONFIG["hidden_size"], generator=torch.Generator().manual_seed(1))
    replays = []
    replay = shared_experts_layer.replayed_linear_fp32_columns
    monkeypatch.setattr(
        shared_experts_layer,
        "replayed_linear_fp32_columns",
        lambda *args: replays.append(args[2].shape) or replay(*args),
    )
    got = _route(layer, flat, layer._route_hidden_states)
    assert replays == [torch.Size([37, layer.top_k])]
    want = _route(layer, flat, lambda x: EPSharedExpertsMoELayerBase._route_hidden_states(layer, x))
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    for a, b in zip(got[2:], want[2:], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)


def test_the_dispatch_reads_a_view_whose_gradient_the_router_backward_adds(monkeypatch):
    """Where the input takes a gradient the dispatch reads the replay's view of it, and the replay's one backward adds
    the dispatch's gradient to the router's: the input gradient of the two readers apart, bit for bit. Off, or without
    a gradient, the dispatch reads the input itself."""
    layer = _layer()
    flat = torch.randn(37, TINY_NEMOTRON_H_CONFIG["hidden_size"], generator=torch.Generator().manual_seed(1))
    x = flat.clone().requires_grad_(True)
    _, weights, dispatched, shared = layer._route_for_dispatch(x)
    assert dispatched is not x and dispatched.data_ptr() == x.data_ptr()
    assert shared is not None and shared is not dispatched and shared.data_ptr() == x.data_ptr()
    grad_weights = torch.linspace(-1, 1, weights.numel()).view_as(weights)
    grad_dispatch = torch.randn(flat.shape, generator=torch.Generator().manual_seed(2))
    got = torch.autograd.grad((weights, dispatched), x, (grad_weights, grad_dispatch))[0]
    alone = flat.clone().requires_grad_(True)
    want = torch.autograd.grad(layer._route_hidden_states(alone)[1], alone, grad_weights)[0] + grad_dispatch
    assert torch.equal(got, want)
    with torch.no_grad():
        routed = layer._route_for_dispatch(x)
    assert routed[2] is x and routed[3] is None
    monkeypatch.setattr(shared_experts_layer, "DISPATCH_GRAD_SUM", False)
    routed = layer._route_for_dispatch(x)
    assert routed[2] is x and routed[3] is None


def test_a_no_grad_forward_takes_no_replay(monkeypatch):
    layer = _layer()
    monkeypatch.setattr(shared_experts_layer, "replayed_linear_fp32_columns", pytest.fail)
    with torch.no_grad():
        indices, weights = layer._route_hidden_states(torch.randn(5, TINY_NEMOTRON_H_CONFIG["hidden_size"]))
    assert indices.shape == weights.shape == (5, layer.top_k)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
