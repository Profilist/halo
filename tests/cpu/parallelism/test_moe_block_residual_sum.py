#!/usr/bin/env python
"""A Nemotron-H MoE block's residual summed with its EP layer's routed and shared outputs as one output sum: the same
bits and gradients as upstream's block, which adds the residual to the layer's sum; no add at all in a scoped reentrant
recompute; the residual reaching only a layer that takes it."""

import functools
from unittest import mock

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.families.qwen3 import EPQwen3MoELayer
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import output_sum, scoped_checkpoint_func
from tests.common.models import TINY_NEMOTRON_H_CONFIG

TOKENS = 7
_MOE_LAYER = TINY_NEMOTRON_H_CONFIG["layers_block_type"].index("moe")


class _ResidualMoE(nn.Module):
    """Stands in for an EP MoE layer: routed and shared terms from two linears, summed as the EP layer sums them, with
    the block's residual where it takes one."""

    def __init__(self, hidden: int, takes_residual: bool):
        super().__init__()
        self.routed = nn.Linear(hidden, hidden, bias=False)
        self.shared = nn.Linear(hidden, hidden, bias=False)
        self.takes_residual = takes_residual
        self.residuals: list[torch.Tensor | None] = []

    def supports_block_residual(self) -> bool:
        return self.takes_residual

    def forward(self, hidden_states, residual=None):
        self.residuals.append(residual)
        if residual is None:
            return output_sum(self.routed(hidden_states), self.shared(hidden_states))
        return output_sum(residual, self.routed(hidden_states), self.shared(hidden_states))


def _block(takes_residual: bool) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(0)
    config = NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_MOE_LAYER)
    block.mixer = _ResidualMoE(config.hidden_size, takes_residual)
    return block.to(torch.bfloat16)


def _step(block: nn.Module, run=None) -> tuple[torch.Tensor, list[torch.Tensor]]:
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(1, TOKENS, block.norm.weight.shape[0], generator=generator).to(torch.bfloat16).requires_grad_()
    y = block(x) if run is None else run(block, x)
    (y.float() * torch.linspace(-1.0, 1.0, y.numel()).view_as(y)).sum().backward()
    return y.detach(), [x.grad] + [parameter.grad for parameter in block.parameters()]


@pytest.fixture
def patched():
    apply_nemotron_h_patches()


def test_the_block_hands_its_residual_to_a_layer_that_takes_it_to_upstreams_bits(patched):
    upstream, summing = _block(takes_residual=False), _block(takes_residual=True)
    expected, expected_grads = _step(upstream)
    got, grads = _step(summing)
    assert upstream.mixer.residuals == [None]
    assert len(summing.mixer.residuals) == 1 and summing.mixer.residuals[0] is not None
    assert torch.equal(got, expected)
    for ours, theirs in zip(grads, expected_grads, strict=True):
        assert torch.equal(ours, theirs)


def _counting_term_adds(step) -> tuple[int, tuple]:
    """``step()`` and the adds of two tensors it ran, the norm's add of its epsilon left out."""
    real_add = torch.Tensor.__add__
    adds = []

    def counting(self, other):
        if isinstance(other, torch.Tensor):
            adds.append(1)
        return real_add(self, other)

    with mock.patch.object(torch.Tensor, "__add__", counting):
        result = step()
    return len(adds), result


def test_a_scoped_reentrant_recompute_runs_no_add_of_the_block(patched):
    """The first pass sums the residual, routed and shared terms; the recompute leaves the block's output unwritten,
    where an unscoped one sums them again."""
    plain = functools.partial(checkpoint, use_reentrant=True)
    plain_adds, (plain_output, plain_grads) = _counting_term_adds(lambda: _step(_block(takes_residual=True), plain))
    run = scoped_checkpoint_func(plain)
    adds, (output, grads) = _counting_term_adds(lambda: _step(_block(takes_residual=True), run))
    assert (plain_adds, adds) == (4, 2), "the recompute still summed the block's terms"
    assert torch.equal(output, plain_output)
    for ours, theirs in zip(grads, plain_grads, strict=True):
        assert torch.equal(ours, theirs)


def test_outside_a_checkpoint_three_terms_add_the_inner_pair_first():
    generator = torch.Generator().manual_seed(2)
    first, second, third = (torch.randn(64, 32, generator=generator).to(torch.bfloat16) * 100 for _ in range(3))
    assert torch.equal(output_sum(first, second, third), first + (second + third))
    assert not torch.equal(first + (second + third), (first + second) + third), "the terms round alike either way"


def test_the_ep_layer_sums_the_residual_with_its_routed_and_shared_outputs():
    layer = object.__new__(EPNemotronHMoELayer)
    nn.Module.__init__(layer)
    assert layer.supports_block_residual()
    generator = torch.Generator().manual_seed(3)
    routed, shared, residual = (torch.randn(2, 5, 8, generator=generator).to(torch.bfloat16) for _ in range(3))
    assert torch.equal(layer._routed_plus_shared(routed, shared, residual), residual + (routed + shared))
    assert torch.equal(layer._routed_plus_shared(routed, shared), routed + shared)


def test_a_layer_whose_block_adds_its_own_residual_refuses_one():
    layer = object.__new__(EPQwen3MoELayer)
    nn.Module.__init__(layer)
    assert not layer.supports_block_residual()
    with pytest.raises(ValueError, match="residual"):
        layer(torch.zeros(1, 2, 4), residual=torch.zeros(1, 2, 4))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
