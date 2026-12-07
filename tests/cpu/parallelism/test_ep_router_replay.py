#!/usr/bin/env python
"""A reentrant recompute of a router whose logits are ``linear_fp32`` of the tokens (Nemotron-H's) replays the first
pass's selection and its logits instead of computing them: the output and every gradient (tokens, router weight, routed
and shared experts, latent projections) match the recompute that computes the logits, while the router's product runs
once. A first pass, a non-reentrant checkpoint and an unscoped one compute the logits as before."""

import functools
from unittest import mock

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
# The router weight's gradient in fp32 off the tensor cores: one GEMM either way, its operands possibly reordered.
_OPERAND_ORDER = 1e-6


def _layer() -> EPNemotronHMoELayer:
    torch.manual_seed(0)
    block = NemotronHMoE(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=1)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    fill_release_scale_bias(block)
    return EPNemotronHMoELayer(block, single_process_ep_config(E)).cpu().train()


def _checkpoint(*, reentrant: bool, scoped: bool):
    run = functools.partial(checkpoint, use_reentrant=reentrant)
    return scoped_checkpoint_func(run) if scoped else run


def _step(layer: nn.Module, run) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
    """The output, every gradient, and how many times the router's logits were computed."""
    x = torch.randn(2, 32, H, generator=torch.Generator().manual_seed(1), requires_grad=True)
    with mock.patch.object(
        shared_experts_layer, "linear_fp32", wraps=shared_experts_layer.linear_fp32
    ) as router_products:
        y = run(layer, x)
        y.backward(torch.randn(y.shape, generator=torch.Generator().manual_seed(2)))
    gradients = {"tokens": x.grad} | {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
    layer.zero_grad(set_to_none=True)
    return y.detach(), gradients, router_products.call_count


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    norm = want.double().norm()
    assert norm > 0, "a zero reference gradient checks nothing"
    return ((got.double() - want.double()).norm() / norm).item()


def test_a_reentrant_recompute_replays_the_selection_and_keeps_every_gradient():
    layer = _layer()
    plain_out, plain, plain_products = _step(layer, _checkpoint(reentrant=True, scoped=False))
    out, replayed, products = _step(layer, _checkpoint(reentrant=True, scoped=True))
    assert (plain_products, products) == (2, 1), "the recompute still computed the router's logits"
    assert torch.equal(out, plain_out)
    assert replayed.keys() == plain.keys() and "gate.weight" in plain and "shared_experts.up_proj.weight" in plain
    for name, gradient in plain.items():
        if name == "gate.weight":
            assert _rel(replayed[name], gradient) < _OPERAND_ORDER, name
        else:
            assert torch.equal(replayed[name], gradient), name


@pytest.mark.parametrize("reentrant", [True, False])
def test_only_a_scoped_reentrant_recompute_replays(reentrant):
    layer = _layer()
    _, _, products = _step(layer, _checkpoint(reentrant=reentrant, scoped=not reentrant))
    assert products == 2


def test_the_gradient_check_fails_when_the_replayed_logits_carry_no_gradient():
    """The negative control: logits handed back without the product's backward leave the router untrained."""
    layer = _layer()
    _, plain, _ = _step(layer, _checkpoint(reentrant=True, scoped=False))

    def detached(x, weight, columns, values, through=False):
        return (x, values) if through else values

    with mock.patch.object(shared_experts_layer, "replayed_linear_fp32_columns", detached):
        _, replayed, _ = _step(layer, _checkpoint(reentrant=True, scoped=True))
    assert "gate.weight" not in replayed or _rel(replayed["gate.weight"], plain["gate.weight"]) > 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
