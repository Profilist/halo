#!/usr/bin/env python
"""Which Mamba mixers multiply their projections on MXFP8: only under HALO_MAMBA_MXFP8_PROJECTIONS, on forwards of at
least HALO_MAMBA_MXFP8_MIN_TOKENS tokens, off the model's first and last HALO_MAMBA_MXFP8_EDGE_LAYERS Mamba layers, and
where both projections are plain ones the kernels take; the MLP's and attention's under their own knobs. A keep site
checks its projection only where kernels, a replay or a hold read the answer."""

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

from halo.kernels.lowp import mxfp8_linear
from halo.kernels.lowp.mxfp8_linear import LinearKernels
from halo.model_loading.parallel import ep
from halo.models import gradient_checkpointing
from halo.models.families import nemotron_h
from halo.models.gradient_checkpointing import layer_recompute, scoped_checkpoint_func
from halo.models.kernel_warmups import declared_forward_tokens, forward_token_budget
from tests.common.nemotron_h import tiny_lightning_config

_TYPES = ["mamba", "moe", "mamba", "attention", "mamba", "moe", "mamba", "mamba"]  # Mamba at 0, 2, 4, 6, 7


def _mixer(layer_idx):
    linear = SimpleNamespace(weight=torch.zeros(64, 32))
    return SimpleNamespace(
        config=SimpleNamespace(layers_block_type=_TYPES), layer_idx=layer_idx, in_proj=linear, out_proj=linear
    )


@pytest.mark.parametrize(
    ("knob", "tokens", "layer_idx", "edges", "takes", "multiplies"),
    [
        (True, 8192, 4, 1, True, True),  # a middle Mamba layer at the threshold
        (True, 8176, 4, 1, True, False),  # under the threshold
        (False, 8192, 4, 1, True, False),  # the knob off
        (True, 8192, 0, 1, True, False),  # the first Mamba layer
        (True, 8192, 7, 1, True, False),  # the last
        (True, 8192, 6, 2, True, False),  # the second from last under two edge layers
        (True, 8192, 0, 0, True, True),  # no edge layers
        (True, 8192, 4, 1, False, False),  # a projection the kernels do not take
    ],
)
def test_mxfp8_projections_gate(monkeypatch, knob, tokens, layer_idx, edges, takes, multiplies):
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_PROJECTIONS", knob)
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_MIN_TOKENS", 8192)
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_EDGE_LAYERS", edges)
    monkeypatch.setattr(nemotron_h, "is_plain_projection", lambda linear, x: True)
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_linear", lambda x, weight: takes)
    hidden = torch.zeros(1, tokens, 32)
    kernels = nemotron_h._projection_kernels(_mixer(layer_idx), hidden)
    assert (kernels is nemotron_h.MXFP8_LINEAR) is multiplies


@pytest.mark.parametrize(
    ("on", "tokens", "takes", "multiplies"),
    [(True, 4096, True, True), (True, 4080, True, False), (False, 4096, True, False), (True, 4096, False, False)],
)
def test_the_dense_projections_gate(monkeypatch, on, tokens, takes, multiplies):
    """The MLP's and attention's projections: under their knob, at 4,096 tokens or more, where every projection is one
    the kernels take."""
    monkeypatch.setattr(nemotron_h, "is_plain_projection", lambda linear, x: True)
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_linear", lambda x, weight: takes or weight.shape[0] != 256)
    linears = [SimpleNamespace(weight=torch.zeros(rows, 32)) for rows in (4096, 256, 256)]
    kernels = nemotron_h._mxfp8_kernels(on, torch.zeros(1, tokens, 32), nemotron_h._DENSE_MXFP8_MIN_TOKENS, *linears)
    assert (kernels is nemotron_h.MXFP8_LINEAR) is multiplies


def test_the_warm_up_takes_attentions_stacked_product(monkeypatch):
    monkeypatch.setattr(nemotron_h, "ATTENTION_MXFP8_PROJECTIONS", True)
    attention = object.__new__(nemotron_h.nemotron_modeling.NemotronHAttention)
    attention.__dict__.update(q_proj="q", k_proj="k", v_proj="v", o_proj="o")
    assert nemotron_h._mxfp8_products(attention) == (("q", "k", "v"), ("o",))
    monkeypatch.setattr(nemotron_h, "ATTENTION_MXFP8_PROJECTIONS", False)
    assert nemotron_h._mxfp8_products(attention) == ()


@pytest.mark.parametrize(
    ("declared", "warms"), [(0, True), (8192, False), (32767, False), (32768, True), (49152, True)]
)
def test_the_warm_up_skips_the_mamba_products_no_forward_reaches(monkeypatch, declared, warms):
    """Under a declared budget of tokens per forward below HALO_MAMBA_MXFP8_MIN_TOKENS (8192x1) no Mamba product warms;
    at or above it (8192x6), or with none declared (a loader that knows none), both do."""
    warmed = []
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_PROJECTIONS", True)
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_MIN_TOKENS", 32768)
    monkeypatch.setattr(nemotron_h, "warm_mxfp8_linear", lambda device, shapes: warmed.extend(sorted(shapes)))
    mixer = object.__new__(nemotron_h.nemotron_modeling.NemotronHMamba2Mixer)
    weight = functools.partial(SimpleNamespace, is_cuda=True, dtype=torch.bfloat16, device="cuda:0")
    mixer.__dict__.update(
        in_proj=SimpleNamespace(weight=weight(shape=(10304, 2688))),
        out_proj=SimpleNamespace(weight=weight(shape=(2688, 4096))),
    )
    with declared_forward_tokens(declared):
        nemotron_h.warm_mxfp8_projections(SimpleNamespace(modules=lambda: [mixer]))
    assert warmed == ([(2688, 4096), (10304, 2688)] if warms else [])


def test_the_ep_load_declares_the_runs_tokens_per_forward(monkeypatch):
    seen = []
    monkeypatch.setattr(ep, "_load_ep_model", lambda *args, **kwargs: seen.append(forward_token_budget()))
    ep.load_ep_model(None, SimpleNamespace(forward_token_budget=8192), None, {}, preserve_checkpoint_precision=False)
    assert seen == [8192] and forward_token_budget() == 0


def test_the_warm_up_skips_what_the_kernels_do_not_take(monkeypatch):
    """A shape off whole MX blocks (a tiny model's 64 x 168), or a GPU off SM100/SM103 (a Hopper rerun), warms nothing,
    as the forward never multiplies it on MXFP8; a shape the kernels take still warms."""
    warmed = []
    monkeypatch.setattr(
        mxfp8_linear, "mxfp8_linear", lambda x, weight: warmed.append(tuple(weight.shape)) or x @ weight.t()
    )
    monkeypatch.setattr(mxfp8_linear, "supports_mxfp8_linear", lambda x, weight: weight.shape[1] % 32 == 0)
    mxfp8_linear.warm_mxfp8_linear(torch.device("cpu"), {(64, 168), (10304, 2688)})
    assert warmed == [(10304, 2688)]
    monkeypatch.setattr(mxfp8_linear, "supports_mxfp8_linear", lambda x, weight: False)
    mxfp8_linear.warm_mxfp8_linear(torch.device("cpu"), {(10304, 2688)})
    assert warmed == [(10304, 2688)]


@pytest.mark.parametrize("kind", ["shared_expert", "attention"])
def test_the_dense_paths_match_upstream_on_a_plain_product(monkeypatch, kind):
    """With a plain product in the kernels' place, the MLP's and attention's MXFP8 paths (Q, K and V stacked into one
    product) give upstream's output and every gradient."""
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**tiny_lightning_config())
    torch.manual_seed(0)
    if kind == "shared_expert":
        module = nemotron_modeling.NemotronHMLP(config, intermediate_size=config.moe_shared_expert_intermediate_size)
        call = module
    else:
        module = nemotron_modeling.NemotronHAttention(config, layer_idx=0)
        call = lambda h: module(h)[0]  # noqa: E731
    hidden = torch.randn(1, 64, config.hidden_size)

    def step():
        x = hidden.clone().requires_grad_(True)
        output = call(x)
        return output, torch.autograd.grad(output.square().sum(), (x, *module.parameters()))

    reference = step()
    products = []
    plain = LinearKernels(lambda x, weight: products.append(tuple(weight.shape)) or F.linear(x, weight), torch.mm)
    monkeypatch.setattr(nemotron_h, "MLP_MXFP8_PROJECTIONS", True)
    monkeypatch.setattr(nemotron_h, "ATTENTION_MXFP8_PROJECTIONS", True)
    monkeypatch.setattr(nemotron_h, "_DENSE_MXFP8_MIN_TOKENS", 0)
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_linear", lambda x, weight: True)
    monkeypatch.setattr(nemotron_h, "MXFP8_LINEAR", plain)
    output, grads = step()
    if kind == "attention":
        stacked = sum(linear.out_features for linear in (module.q_proj, module.k_proj, module.v_proj))
        assert products == [(stacked, config.hidden_size), tuple(module.o_proj.weight.shape)]
    else:
        assert products == [tuple(module.up_proj.weight.shape), tuple(module.down_proj.weight.shape)]
    torch.testing.assert_close(output, reference[0])
    for grad, expected in zip(grads, reference[1], strict=True):
        torch.testing.assert_close(grad, expected)


@pytest.mark.parametrize(
    ("planned", "keeps", "checks", "products"), [(False, False, 0, 1), (True, False, 1, 2), (True, True, 2, 1)]
)
def test_a_keep_site_checks_its_projection_only_where_the_answer_is_read(
    monkeypatch, planned, keeps, checks, products
):
    """Unchecked, the product alone; a planned layer's first pass checks it, and a keeping layer's recompute checks it
    again to replay the held product in place of computing it, with the unchecked output and gradients."""
    counts = {"checks": 0, "products": 0}

    def counted(name, function):
        def call(*args):
            counts[name] += 1
            return function(*args)

        return call

    monkeypatch.setattr(
        nemotron_h, "is_plain_projection", counted("checks", gradient_checkpointing.is_plain_projection)
    )
    monkeypatch.setattr(nemotron_h, "plain_product", counted("products", gradient_checkpointing.plain_product))
    torch.manual_seed(0)
    owner = nn.Linear(16, 16, bias=False)
    hidden = torch.randn(4, 16)

    def forward(x):
        return torch.tanh(nemotron_h._kept_projection(forward, owner, x))

    def step(function):
        owner.weight.grad = None
        x = hidden.clone().requires_grad_(True)
        output = function(forward, x) if function is not None else forward(x)
        output.square().sum().backward()  # the reentrant checkpoint takes no autograd.grad
        return output.detach(), x.grad, owner.weight.grad

    reference = step(None)
    counts.update(checks=0, products=0)
    function = None
    if planned:
        layer_recompute(owner).keeps = keeps
        function = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True), layer_recompute(owner))
    got = step(function)
    assert (counts["checks"], counts["products"]) == (checks, products), counts
    for value, expected in zip(got, reference, strict=True):
        assert torch.equal(value, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
