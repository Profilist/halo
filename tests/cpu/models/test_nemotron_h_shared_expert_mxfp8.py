#!/usr/bin/env python
"""Which shared experts multiply on MXFP8 under HALO_SHARED_EXPERT_MXFP8: a MoE's shared expert, on forwards of at
least HALO_SHARED_EXPERT_MXFP8_MIN_TOKENS tokens, off the model's first and last HALO_SHARED_EXPERT_MXFP8_EDGE_LAYERS
MoE layers, in place of HALO_MLP_MXFP8_PROJECTIONS where set (which still decides every other MLP); each shared expert
latches its MoE block's layer index at construction. The MLP's forward takes relu² into the down product's quantize
where its product runs on MXFP8, except in the recompute, whose down projection is graph-only; outputs and gradients
stay upstream's with plain stand-ins. The warm-up skips the shared experts no declared forward reaches."""

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from torch.utils.checkpoint import checkpoint
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

from halo.kernels.lowp import mxfp8_linear
from halo.kernels.lowp.mxfp8_linear import LinearKernels
from halo.models.families import nemotron_h
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.kernel_warmups import declared_forward_tokens
from tests.common.nemotron_h import tiny_lightning_config

# MoE at 1, 5 and 8, a block's own MLP at 3.
_TYPES = ["mamba", "moe", "mamba", "mlp", "mamba", "moe", "attention", "mamba", "moe", "mamba"]
_MX = mxfp8_linear.MXFP8_LINEAR
_DGRAD = mxfp8_linear.MXFP8_INPUT_GRAD_LINEAR


def _mlp(layer_idx):
    linear = SimpleNamespace(weight=torch.zeros(64, 32))
    return SimpleNamespace(
        config=SimpleNamespace(layers_block_type=_TYPES), layer_idx=layer_idx, up_proj=linear, down_proj=linear
    )


@pytest.mark.parametrize(
    ("layer_idx", "edges", "inner"),
    [
        (1, 1, False),
        (5, 1, True),
        (8, 1, False),
        (1, 0, True),
        (8, 0, True),
        (5, 2, False),
        (4, 1, True),
        (None, 0, False),
    ],
)
def test_the_edge_rule_counts_layers_of_the_own_block_type(layer_idx, edges, inner):
    config = SimpleNamespace(layers_block_type=_TYPES)
    assert nemotron_h._is_inner_layer(config, layer_idx, edges) is inner
    assert nemotron_h._is_inner_layer(SimpleNamespace(), 5, 0) is False


@pytest.mark.parametrize(
    ("shared", "mlp", "tokens", "layer_idx", "edges", "selected"),
    [
        (_MX, None, 16384, 5, 1, _MX),  # a middle MoE layer at the threshold
        (_MX, None, 16368, 5, 1, None),  # under it
        (_MX, None, 16384, 1, 1, None),  # the first MoE layer
        (_MX, None, 16384, 8, 1, None),  # the last
        (_MX, None, 16384, 1, 0, _MX),  # no edge layers
        (_DGRAD, None, 16384, 5, 1, _DGRAD),
        (_MX, _MX, 4096, 5, 1, None),  # the shared knob decides a shared expert, at its own threshold
        (_MX, _MX, 4096, 1, 1, None),  # and keeps its edge layers bf16 under the MLP knob too
        (None, _MX, 4096, 5, 1, _MX),  # unset, the MLP knob decides it from HALO_DENSE_MXFP8_MIN_TOKENS
        (None, None, 16384, 5, 1, None),  # both off
        (_MX, None, 16384, 3, 0, None),  # a block's own MLP stays under the MLP knob
        (_MX, _DGRAD, 4096, 3, 0, _DGRAD),
        (_MX, None, 16384, None, 0, None),  # an MLP with no layer index (a vision tower's)
    ],
)
def test_the_shared_expert_gate(monkeypatch, shared, mlp, tokens, layer_idx, edges, selected):
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8", shared)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8_MIN_TOKENS", 16384)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8_EDGE_LAYERS", edges)
    monkeypatch.setattr(nemotron_h, "MLP_MXFP8_PROJECTIONS", mlp)
    monkeypatch.setattr(nemotron_h, "DENSE_MXFP8_MIN_TOKENS", 4096)
    monkeypatch.setattr(nemotron_h, "is_plain_projection", lambda linear, x: True)
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_linear", lambda x, weight: True)
    assert nemotron_h._mlp_kernels(_mlp(layer_idx), torch.zeros(1, tokens, 32)) is selected


def test_the_first_mxfp8_shared_expert_logs_once(monkeypatch, caplog):
    """run2's arm reads this line to tell the knob engaged."""
    monkeypatch.setattr(nemotron_h, "_shared_expert_mxfp8_logged", set())
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8", _MX)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8_MIN_TOKENS", 16384)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8_EDGE_LAYERS", 1)
    monkeypatch.setattr(nemotron_h, "is_plain_projection", lambda linear, x: True)
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_linear", lambda x, weight: True)
    monkeypatch.setattr(nemotron_h, "is_global_main_process", lambda: True)
    with caplog.at_level("INFO", logger=nemotron_h.__name__):
        nemotron_h._mlp_kernels(_mlp(1), torch.zeros(1, 16384, 32))  # an edge layer: bf16, no line
        for _ in range(2):
            nemotron_h._mlp_kernels(_mlp(5), torch.zeros(1, 16384, 32))
    lines = [record.getMessage() for record in caplog.records if "HALO_SHARED_EXPERT_MXFP8" in record.getMessage()]
    assert lines == ["A shared expert multiplies its projections on MXFP8 (HALO_SHARED_EXPERT_MXFP8)."]


@pytest.mark.parametrize(("value", "selected"), [(None, None), ("0", None), ("1", _MX), ("dgrad", _DGRAD)])
def test_the_shared_expert_knob_is_off_by_default(monkeypatch, value, selected):
    if value is None:
        monkeypatch.delenv("HALO_SHARED_EXPERT_MXFP8", raising=False)
    else:
        monkeypatch.setenv("HALO_SHARED_EXPERT_MXFP8", value)
    assert nemotron_h._projection_kernels_knob("HALO_SHARED_EXPERT_MXFP8", "0") is selected


def _tiny_config() -> NemotronHConfig:
    nemotron_h.apply_nemotron_h_patches()
    return NemotronHConfig(**tiny_lightning_config())


def test_each_shared_expert_latches_its_moe_blocks_layer_index():
    config = _tiny_config()
    moe_layers = [index for index, block in enumerate(config.layers_block_type) if block == "moe"]
    assert len(moe_layers) >= 3, config.layers_block_type
    for index in moe_layers:
        block = nemotron_modeling.NemotronHBlock(config, layer_idx=index)
        shared = block.mixer.shared_experts
        assert shared.layer_idx == index and nemotron_h._is_shared_expert(shared)
    bare = nemotron_modeling.NemotronHMLP(config, intermediate_size=config.moe_shared_expert_intermediate_size)
    assert bare.layer_idx is None and not nemotron_h._is_shared_expert(bare)


def _shared_expert(config, rank):
    """The shared expert of the model's ``rank``-th MoE layer, in fp32 for exact stand-ins."""
    index = [i for i, block in enumerate(config.layers_block_type) if block == "moe"][rank]
    torch.manual_seed(0)
    return nemotron_modeling.NemotronHMoE(config, layer_idx=index).shared_experts


def _upstream(module, x):
    return module.down_proj(torch.square(F.relu(module.up_proj(x))))


@pytest.mark.parametrize(("rank", "fused_calls"), [(1, 1), (0, 0)])
@pytest.mark.parametrize("recomputed", [False, True])
def test_the_forward_takes_relu_squared_into_the_down_quantize_outside_the_recompute(
    monkeypatch, rank, fused_calls, recomputed
):
    """A middle MoE layer's shared expert takes the fused down product in its first pass and relu² then a graph-only
    down projection in the recompute; the first MoE layer's neither. Outputs and gradients are upstream's bit for bit
    with plain stand-ins for the MXFP8 products."""
    config = _tiny_config()
    module = _shared_expert(config, rank)
    counts = {"fused": 0, "relu_squared": 0, "products": []}
    plain = LinearKernels(
        lambda x, weight: counts["products"].append(tuple(weight.shape)) or F.linear(x, weight), torch.mm
    )

    def fused(hidden, weight):
        counts["fused"] += 1
        return F.linear(torch.square(F.relu(hidden)), weight)

    def relu_squared(hidden):
        counts["relu_squared"] += 1
        return torch.square(F.relu(hidden))

    monkeypatch.setattr(nemotron_h, "MXFP8_LINEAR", plain)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8", plain)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8_MIN_TOKENS", 0)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8_EDGE_LAYERS", 1)
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_linear", lambda x, weight: True)
    monkeypatch.setattr(nemotron_h, "_takes_relu_squared_kernel", lambda mlp, hidden: True)
    monkeypatch.setattr(nemotron_h, "relu_squared_mxfp8_linear", fused)
    monkeypatch.setattr(nemotron_h, "relu_squared", relu_squared)
    hidden = torch.randn(1, 64, config.hidden_size)

    def step(call):
        module.zero_grad(set_to_none=True)
        x = hidden.clone().requires_grad_(True)
        output = call(x)
        output.square().sum().backward()  # the reentrant checkpoint takes no autograd.grad
        return output.detach(), (x.grad, *(parameter.grad for parameter in module.parameters()))

    reference = step(functools.partial(_upstream, module))
    wrap = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True)) if recomputed else None
    output, grads = step((lambda x: wrap(module, x)) if recomputed else module)
    assert counts["fused"] == fused_calls, counts
    # relu² alone: in the recompute of a fused layer, in every pass of a bf16 one.
    assert counts["relu_squared"] == (int(recomputed) if fused_calls else 1 + int(recomputed)), counts
    up = tuple(module.up_proj.weight.shape)
    # The up product in each pass, the down product never: fused in the first pass, graph-only in the recompute.
    assert counts["products"] == (([up, up] if recomputed else [up]) if fused_calls else []), counts
    assert torch.equal(output, reference[0])
    for grad, expected in zip(grads, reference[1], strict=True):
        assert torch.equal(grad, expected)


def _warm_mlp(layer_idx, out_features=2688, intermediate=3712):
    mlp = object.__new__(nemotron_modeling.NemotronHMLP)
    weight = functools.partial(SimpleNamespace, is_cuda=True, dtype=torch.bfloat16, device="cuda:0")
    mlp.__dict__.update(
        config=SimpleNamespace(layers_block_type=_TYPES),
        layer_idx=layer_idx,
        _relu_squared=True,
        up_proj=SimpleNamespace(weight=weight(shape=(intermediate, out_features))),
        down_proj=SimpleNamespace(weight=weight(shape=(out_features, intermediate))),
    )
    return mlp


@pytest.mark.parametrize(
    ("kernels", "declared", "products", "fused"),
    [
        (_MX, 0, True, True),
        (_MX, 16384, True, True),
        (_MX, 49152, True, True),
        (_MX, 8192, False, False),  # no forward of 8192x1 reaches the 16,384-token threshold
        (_DGRAD, 16384, True, False),  # a bf16 product takes no relu² quantize
        (None, 16384, False, False),
    ],
)
def test_the_warm_up_takes_the_shared_experts_a_forward_reaches(monkeypatch, kernels, declared, products, fused):
    warmed, warmed_fused = [], []
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_gemms", lambda device: True)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8", kernels)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8_MIN_TOKENS", 16384)
    monkeypatch.setattr(nemotron_h, "MLP_MXFP8_PROJECTIONS", None)
    monkeypatch.setattr(nemotron_h, "uses_mlp_relu_squared_kernel", lambda: True)
    monkeypatch.setattr(nemotron_h, "warm_mxfp8_linear", lambda device, shapes: warmed.extend(sorted(shapes)))
    monkeypatch.setattr(
        nemotron_h, "warm_relu_squared_mxfp8_linear", lambda device, shapes: warmed_fused.extend(sorted(shapes))
    )
    with declared_forward_tokens(declared):
        nemotron_h.warm_mxfp8_projections(SimpleNamespace(modules=lambda: [_warm_mlp(5)]))
    assert warmed == ([(2688, 3712), (3712, 2688)] if products else [])
    assert warmed_fused == ([(2688, 3712)] if fused else [])


def test_the_mlp_knob_warms_the_fused_down_product_at_any_declared_tokens(monkeypatch):
    """Under HALO_MLP_MXFP8_PROJECTIONS alone a shared expert follows the dense threshold, so no declared budget skips
    it, and its relu² down product warms."""
    warmed_fused = []
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_gemms", lambda device: True)
    monkeypatch.setattr(nemotron_h, "SHARED_EXPERT_MXFP8", None)
    monkeypatch.setattr(nemotron_h, "MLP_MXFP8_PROJECTIONS", _MX)
    monkeypatch.setattr(nemotron_h, "uses_mlp_relu_squared_kernel", lambda: True)
    monkeypatch.setattr(nemotron_h, "warm_mxfp8_linear", lambda device, shapes: None)
    monkeypatch.setattr(
        nemotron_h, "warm_relu_squared_mxfp8_linear", lambda device, shapes: warmed_fused.extend(sorted(shapes))
    )
    with declared_forward_tokens(8192):
        nemotron_h.warm_mxfp8_projections(SimpleNamespace(modules=lambda: [_warm_mlp(5)]))
    assert warmed_fused == [(2688, 3712)]


def test_the_fused_warm_up_skips_what_the_kernels_do_not_take(monkeypatch):
    warmed = []
    monkeypatch.setattr(
        mxfp8_linear,
        "relu_squared_mxfp8_linear",
        lambda hidden, weight: warmed.append(tuple(weight.shape)) or F.linear(hidden, weight),
    )
    monkeypatch.setattr(mxfp8_linear, "supports_mxfp8_linear", lambda x, weight: weight.shape[1] % 32 == 0)
    mxfp8_linear.warm_relu_squared_mxfp8_linear(torch.device("cpu"), {(64, 168), (2688, 3712)})
    # With and without autograd recording.
    assert warmed == [(2688, 3712), (2688, 3712)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
