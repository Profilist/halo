#!/usr/bin/env python
"""A checkpointed layer's output projection under the recompute scope: a reentrant recompute skips the product and
keeps every gradient bit for bit; a first pass, a non-reentrant checkpoint, a biased or hooked linear and a layer run
outside any checkpoint compute it."""

import functools
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.models.gradient_checkpointing import active_recompute_scope, output_projection, scoped_checkpoint_func

TOKENS, HIDDEN, INNER = 5, 8, 16


class _Layer(nn.Module):
    """A residual block whose last projection reaches its output through the add alone."""

    def __init__(self, bias: bool = False):
        super().__init__()
        self.inner = nn.Linear(HIDDEN, INNER)
        self.out = nn.Linear(INNER, HIDDEN, bias=bias)
        self.skips_product: list[bool] = []

    def forward(self, x):
        scope = active_recompute_scope()
        self.skips_product.append(scope is not None and scope.is_recompute and scope.is_reentrant)
        return x + output_projection(self.out, torch.tanh(self.inner(x)))


def _step(layer: _Layer, run) -> tuple[torch.Tensor, list[torch.Tensor], int]:
    """The output, the input's and every parameter's gradient, and the products ``F.linear`` computed."""
    x = torch.randn(3, TOKENS, HIDDEN, generator=torch.Generator().manual_seed(1), requires_grad=True)
    with mock.patch.object(F, "linear", wraps=F.linear) as linear:
        y = run(layer, x)
        (y * torch.linspace(-1.0, 1.0, y.numel()).view_as(y)).sum().backward()
    gradients = [x.grad] + [parameter.grad.clone() for parameter in layer.parameters()]
    layer.zero_grad(set_to_none=True)
    return y.detach(), gradients, linear.call_count


def _checkpoint(reentrant: bool, scoped: bool):
    run = functools.partial(checkpoint, use_reentrant=reentrant)
    return scoped_checkpoint_func(run) if scoped else run


def _layer(bias: bool = False) -> _Layer:
    torch.manual_seed(0)
    return _Layer(bias)


def test_a_reentrant_recompute_skips_the_projection_and_keeps_every_gradient():
    layer = _layer()
    plain_output, plain_gradients, plain_products = _step(layer, _checkpoint(reentrant=True, scoped=False))
    output, gradients, products = _step(layer, _checkpoint(reentrant=True, scoped=True))
    assert (plain_products, products) == (4, 3), "the recompute still computed the output projection"
    assert torch.equal(output, plain_output)
    for ours, theirs in zip(gradients, plain_gradients, strict=True):
        assert torch.equal(ours, theirs), "a gradient moved without the recompute's product"


def test_only_a_reentrant_recompute_skips_the_product():
    layer = _layer()
    _step(layer, _checkpoint(reentrant=True, scoped=True))
    assert layer.skips_product == [False, True]
    layer.skips_product.clear()
    _, _, products = _step(layer, _checkpoint(reentrant=False, scoped=True))
    assert layer.skips_product == [False, False] and products == 4


@pytest.mark.parametrize("variant", ["bias", "forward_hook", "forward_pre_hook"])
def test_a_biased_or_hooked_projection_computes_its_product(variant):
    layer = _layer(bias=variant == "bias")
    if variant == "forward_hook":
        layer.out.register_forward_hook(lambda module, args, output: None)
    if variant == "forward_pre_hook":
        layer.out.register_forward_pre_hook(lambda module, args: None)
    _, _, products = _step(layer, _checkpoint(reentrant=True, scoped=True))
    assert products == 4


def test_outside_a_checkpoint_the_projection_is_the_linear():
    layer = _layer()
    hidden = torch.randn(TOKENS, INNER)
    assert torch.equal(output_projection(layer.out, hidden), layer.out(hidden))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
