#!/usr/bin/env python
"""Nemotron-H attention's Q, K and V as one bf16 product over their stacked weights under HALO_ATTENTION_FUSED_QKV:
one product where upstream takes three, upstream's output and every gradient, the output projection as upstream calls
it, the same path in a reentrant recompute, and upstream's three products for a projection the stacked weight cannot
stand in for."""

import pytest
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from torch.utils.checkpoint import checkpoint
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

from halo.models.families import nemotron_h
from tests.common.nemotron_h import tiny_lightning_config


@pytest.fixture
def attention():
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**tiny_lightning_config())
    torch.manual_seed(0)
    return nemotron_modeling.NemotronHAttention(config, layer_idx=0)


def _products(monkeypatch) -> list[tuple[int, ...]]:
    """The weight shape of every ``F.linear`` the forward runs."""
    shapes: list[tuple[int, ...]] = []
    linear = F.linear

    def recorded(x, weight, bias=None):
        shapes.append(tuple(weight.shape))
        return linear(x, weight, bias)

    monkeypatch.setattr(F, "linear", recorded)
    return shapes


def _step(attention, hidden, *, recompute=False):
    x = hidden.clone().requires_grad_(True)
    call = lambda h: attention(h)[0]  # noqa: E731
    output = checkpoint(call, x, use_reentrant=True) if recompute else call(x)
    attention.zero_grad(set_to_none=True)
    output.square().sum().backward()  # a reentrant checkpoint takes no autograd.grad
    return output.detach(), (x.grad, *(p.grad for p in attention.parameters()))


def test_one_product_gives_upstreams_output_and_gradients(monkeypatch, attention):
    hidden = torch.randn(1, 64, attention.config.hidden_size)
    upstream = _step(attention, hidden)
    shapes = _products(monkeypatch)
    monkeypatch.setattr(nemotron_h, "ATTENTION_FUSED_QKV", True)
    fused = _step(attention, hidden)
    qkv = (attention.q_proj, attention.k_proj, attention.v_proj)
    stacked = (sum(linear.out_features for linear in qkv), attention.config.hidden_size)
    assert shapes == [stacked, tuple(attention.o_proj.weight.shape)]
    torch.testing.assert_close(fused[0], upstream[0])
    for grad, expected in zip(fused[1], upstream[1], strict=True):
        torch.testing.assert_close(grad, expected)


def test_the_recompute_multiplies_as_its_first_pass(monkeypatch, attention):
    monkeypatch.setattr(nemotron_h, "ATTENTION_FUSED_QKV", True)
    hidden = torch.randn(1, 32, attention.config.hidden_size)
    eager = _step(attention, hidden)
    shapes = _products(monkeypatch)
    recomputed = _step(attention, hidden, recompute=True)
    stacked = sum(linear.out_features for linear in (attention.q_proj, attention.k_proj, attention.v_proj))
    assert [shape for shape in shapes if shape[0] == stacked] == [(stacked, attention.config.hidden_size)] * 2
    assert torch.equal(recomputed[0], eager[0])
    for grad, expected in zip(recomputed[1], eager[1], strict=True):
        assert torch.equal(grad, expected)


def test_a_hooked_projection_keeps_three_products(monkeypatch, attention):
    monkeypatch.setattr(nemotron_h, "ATTENTION_FUSED_QKV", True)
    attention.k_proj.register_forward_hook(lambda module, args, output: output)
    shapes = _products(monkeypatch)
    _step(attention, torch.randn(1, 16, attention.config.hidden_size))
    assert shapes[:3] == [
        tuple(linear.weight.shape) for linear in (attention.q_proj, attention.k_proj, attention.v_proj)
    ]


def test_off_keeps_three_products(monkeypatch, attention):
    monkeypatch.setattr(nemotron_h, "ATTENTION_FUSED_QKV", False)
    shapes = _products(monkeypatch)
    _step(attention, torch.randn(1, 16, attention.config.hidden_size))
    assert len(shapes) == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
