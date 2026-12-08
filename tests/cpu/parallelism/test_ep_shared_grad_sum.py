#!/usr/bin/env python
"""A Nemotron-H EP layer's shared expert reads a view of the layer input that the router replay returns, so the replay's
one backward adds the shared expert's input gradient after the router's and the dispatch's: the layer's output and
every gradient equal autograd's sum of the three readers bit for bit, unchecked and under a reentrant recompute, with
or without the latent projections. A no-grad forward and ``HALO_EP_ROUTER_DISPATCH_GRAD_SUM`` off hand the shared
expert the layer input itself."""

import functools

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import shared_experts_layer
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import fill_release_scale_bias

E = TINY_NEMOTRON_H_CONFIG["n_routed_experts"]
H = TINY_NEMOTRON_H_CONFIG["hidden_size"]


def _layer(latent: bool) -> EPNemotronHMoELayer:
    torch.manual_seed(0)
    config = TINY_NEMOTRON_H_CONFIG if latent else {**TINY_NEMOTRON_H_CONFIG, "moe_latent_size": None}
    block = NemotronHMoE(NemotronHConfig(**config), layer_idx=1)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    fill_release_scale_bias(block)
    return EPNemotronHMoELayer(block, single_process_ep_config(E)).cpu().train()


def _unchecked(layer, x):
    return layer(x)


_RECOMPUTED = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))


def _step(layer: nn.Module, run) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    x = torch.randn(2, 32, H, generator=torch.Generator().manual_seed(1), requires_grad=True)
    y = run(layer, x)
    y.backward(torch.randn(y.shape, generator=torch.Generator().manual_seed(2)))
    gradients = {"tokens": x.grad} | {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
    layer.zero_grad(set_to_none=True)
    return y.detach(), gradients


@pytest.mark.parametrize("latent", [True, False], ids=["latent", "no_latent"])
@pytest.mark.parametrize("run", [_unchecked, _RECOMPUTED], ids=["unchecked", "recomputed"])
def test_the_summed_gradients_are_autograds(monkeypatch, latent, run):
    layer = _layer(latent)
    readers = []
    replay = shared_experts_layer.replayed_linear_fp32_columns
    monkeypatch.setattr(
        shared_experts_layer,
        "replayed_linear_fp32_columns",
        lambda *args: readers.append(args[4:]) or replay(*args),
    )
    got = _step(layer, run)
    assert readers[-1] == (2,), "the shared expert did not read the replay's view"
    monkeypatch.setattr(shared_experts_layer, "DISPATCH_GRAD_SUM", False)
    readers.clear()
    want = _step(layer, run)
    assert readers[-1] == (), "with the knob off the replay still handed out views"
    assert torch.equal(got[0], want[0])
    assert got[1].keys() == want[1].keys() and "shared_experts.up_proj.weight" in got[1]
    for name, gradient in got[1].items():
        assert torch.equal(gradient, want[1][name]), f"{name}'s gradient left autograd's bits"


def test_a_no_grad_forward_hands_the_shared_expert_the_input():
    layer = _layer(latent=False)
    flat = torch.randn(16, H)
    with torch.no_grad():
        _, _, dispatched, shared = layer._route_for_dispatch(flat)
    assert dispatched is flat and shared is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
