#!/usr/bin/env python
"""An expert compute whose output nobody reads (a reentrant recompute whose combine replays its cached result) builds
the output's backward without computing it: the routing weight scales the activation, ``(w·a)·W = w·(a·W)``, and the
gradients of the tokens, the routing weights and every expert parameter match the computed path's, while the down
projection runs no GEMM. Off a dispatch group, or under low precision, the computed path runs as before."""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import compute
from tests.common.adapters import randomize_adapters
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.grouped_gemm_layers import GEMM_FAMILIES, GEMM_VARIANTS, gemm_layer, routed_receive
from tests.common.models import TINY_NEMOTRON_H_CONFIG

ROWS_PER_EXPERT = 24
# fp32 end to end: the two paths differ by where the routing weight multiplies, a few fp32 roundings.
GRAD_REL_TOL = 1e-5
FAMILIES = (*GEMM_FAMILIES, "nemotron_h")


def _layer(family: str, layout: str, variant: str) -> nn.Module:
    if family != "nemotron_h":
        layer = gemm_layer(family, layout, variant)
    else:
        torch.manual_seed(0)
        block = NemotronHMoE(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=1)
        for parameter in block.parameters():
            nn.init.normal_(parameter, std=0.05)
        world_size, ep_size = {"ep1": (1, 1), "ep2": (2, 2)}[layout]
        layer = stubbed_rank_ep_layer(
            EPNemotronHMoELayer, block, world_size, ep_size, 0, grouped=True, **GEMM_VARIANTS[variant]
        )
    # lora_B starts at zero, which would leave every lora_A gradient zero on both paths.
    randomize_adapters(layer, std=0.05)
    return layer.float() if variant != "mxfp8" else layer


class _GroupedGemmCount:
    def __init__(self):
        self.calls = 0
        self._grouped_mm = F.grouped_mm

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self._grouped_mm(*args, **kwargs)


def _run(layer: nn.Module, *, output_unused: bool, dtype: torch.dtype):
    """``(forward grouped GEMMs, gradients)`` of one routed receive against a fixed output gradient."""
    tokens, experts, weights, counts = routed_receive(layer, ROWS_PER_EXPERT)
    # The receive's tokens are zeros, whose expert outputs, and so routing-weight gradients, would be zero too.
    tokens = torch.randn(tokens.shape, generator=torch.Generator().manual_seed(0)).to(dtype).requires_grad_(True)
    params = [param for _, param in layer.expert_named_params() if param.requires_grad]
    count = _GroupedGemmCount()
    torch.manual_seed(1)  # the expert-LoRA dropout draws alike on both paths
    with mock.patch.object(F, "grouped_mm", count):
        out = layer._compute_experts(tokens, experts, weights, dtype, recv_counts=counts, output_unused=output_unused)
    forward_gemms = count.calls
    grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(2)).to(out.dtype)
    inputs = [tokens, weights, *params]
    grads = torch.autograd.grad(out, inputs, grad, allow_unused=True)
    grads = [torch.zeros_like(x) if g is None else g for x, g in zip(inputs, grads, strict=True)]
    names = ["tokens", "weights", *(f"param{i}" for i in range(len(params)))]
    return forward_gemms, dict(zip(names, grads, strict=True))


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    """Raises on a zero reference, against which no error tells a lost gradient from a kept one."""
    norm = want.double().norm()
    if norm == 0:
        raise ValueError("a zero reference gradient checks nothing")
    return ((got.double() - want.double()).norm() / norm).item()


@pytest.mark.parametrize("family", FAMILIES)
def test_only_the_families_that_opt_in_skip_by_default(monkeypatch, family):
    """Unset, Nemotron-H skips the unused output and every other family keeps the computed path, bit for bit the
    no-checkpoint step's; ``HALO_EP_RECOMPUTE_OUTPUT_SKIP=1`` turns it on for all of them."""
    layer = _layer(family, "ep2", "defaults")
    monkeypatch.setattr(compute, "RECOMPUTE_OUTPUT_SKIP", None)
    assert layer._supports_output_skip == (family == "nemotron_h"), family
    monkeypatch.setattr(compute, "RECOMPUTE_OUTPUT_SKIP", True)
    assert layer._supports_output_skip


@pytest.mark.parametrize("variant", ("defaults", "expert_lora"))
@pytest.mark.parametrize("family", FAMILIES)
def test_an_unused_output_keeps_every_gradient_and_skips_the_down_projection(monkeypatch, family, variant):
    monkeypatch.setattr(compute, "RECOMPUTE_OUTPUT_SKIP", True)
    layer = _layer(family, "ep2", variant)
    computed_gemms, computed = _run(layer, output_unused=False, dtype=torch.float32)
    skipped_gemms, skipped = _run(layer, output_unused=True, dtype=torch.float32)
    errors = {name: _rel_err(skipped[name], computed[name]) for name in computed}
    assert max(errors.values()) < GRAD_REL_TOL, errors
    # The base GEMM, and with an adapter on the down projection its outer one, are the ones only the sum reads.
    down_adapted = "down_proj" in layer._expert_lora_attrs
    assert skipped_gemms == computed_gemms - (2 if down_adapted else 1), (skipped_gemms, computed_gemms)


@pytest.mark.parametrize(("layout", "variant"), (("ep1", "defaults"), ("ep2", "mxfp8")))
@pytest.mark.parametrize("family", ("qwen3_moe", "gpt_oss"))
def test_off_a_dispatch_group_or_under_low_precision_the_output_is_computed(monkeypatch, family, layout, variant):
    """No replayed combine at ``ep_size`` 1; a quantized down projection would round the moved weight into its input."""
    monkeypatch.setattr(compute, "RECOMPUTE_OUTPUT_SKIP", True)
    layer = _layer(family, layout, variant)
    dtype = torch.bfloat16 if variant == "mxfp8" else torch.float32
    computed_gemms, computed = _run(layer, output_unused=False, dtype=dtype)
    unused_gemms, unused = _run(layer, output_unused=True, dtype=dtype)
    assert unused_gemms == computed_gemms
    for name, grad in computed.items():
        assert torch.equal(unused[name], grad), name


@pytest.mark.parametrize("family", ("qwen3_moe", "nemotron_h"))
def test_the_skip_turns_off(monkeypatch, family):
    """``HALO_EP_RECOMPUTE_OUTPUT_SKIP=0``: an unused output is computed, and every gradient is the computed path's."""
    monkeypatch.setattr(compute, "RECOMPUTE_OUTPUT_SKIP", False)
    layer = _layer(family, "ep2", "defaults")
    computed_gemms, computed = _run(layer, output_unused=False, dtype=torch.float32)
    unused_gemms, unused = _run(layer, output_unused=True, dtype=torch.float32)
    assert unused_gemms == computed_gemms
    for name, grad in computed.items():
        assert torch.equal(unused[name], grad), name


def test_an_fp32_expert_bias_leaves_the_unused_output_at_the_run_dtype(monkeypatch):
    """GptOss under fp32_experts keeps fp32 bias masters, which would widen the output; the combine's gradient takes its
    dtype, and with it the unpermute's backward would launch a binary the warm-up never built."""
    monkeypatch.setattr(compute, "RECOMPUTE_OUTPUT_SKIP", True)
    layer = gemm_layer("gpt_oss", "ep2", "fp32_experts")
    tokens, experts, weights, counts = routed_receive(layer, ROWS_PER_EXPERT)
    out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts, output_unused=True)
    assert out.dtype == torch.bfloat16


def test_the_gradient_check_fails_without_the_routing_weight_gradient(monkeypatch):
    """The negative control: a routing weight detached from the moved scaling loses its gradient."""
    monkeypatch.setattr(compute, "RECOMPUTE_OUTPUT_SKIP", True)
    layer = _layer("qwen3_moe", "ep2", "defaults")
    _, computed = _run(layer, output_unused=False, dtype=torch.float32)
    real = compute.gate_scaled
    with mock.patch.object(compute, "gate_scaled", lambda h, w, **kw: real(h, w.detach(), **kw)):
        _, skipped = _run(layer, output_unused=True, dtype=torch.float32)
    assert _rel_err(skipped["weights"], computed["weights"]) > 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
