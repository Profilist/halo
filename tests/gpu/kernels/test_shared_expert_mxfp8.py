#!/usr/bin/env python
"""The shared expert on MXFP8 (HALO_SHARED_EXPERT_MXFP8) on one B200: relu² squared in the down product's row
quantize gives the relu² kernel then ``quantize_rows`` bit for bit at Lightning's widths (activation, e4m3 rows and
every scale byte, poisoned scale buffers), and the fused down product the relu² kernel then ``mxfp8_linear`` bit for
bit, output and both gradients, with and without autograd recording. Lightning's shared expert: an inner MoE layer's
multiplies both projections on MXFP8 within fp8's error of bf16 at 16,384 tokens, the first and last MoE layers' and a
forward one tile short of the threshold stay bf16, a scoped reentrant checkpoint (first pass fused, recompute relu² then
a graph-only down projection) gives the plain run's gradients bit for bit, the warm-up runs no MXFP8 GEMM under a
declared 8,192 tokens per forward and all of them from 16,384, and the control, the activation's scales one tile off,
fails the error bound."""

import functools
from unittest.mock import patch

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from torch.utils.checkpoint import checkpoint
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

from halo.kernels.lowp import blocked_mxfp8, mxfp8_linear
from halo.kernels.lowp.blocked_mxfp8 import quantize_relu_squared_rows, quantize_rows
from halo.kernels.moe_gate_scale import relu_squared
from halo.models.families import nemotron_h
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.kernel_warmups import declared_forward_tokens
from tests.common.harness import gpu_test_main, record_check
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 0
# Rows: a multiple of 16 off a 128-row tile, the dense threshold, and 8192x6's tokens per rank.
_ROWS = (272, 4096, 49152)
# Lightning's shared expert: hidden 2688, intermediate 3712.
_HIDDEN, _INTERMEDIATE = 2688, 3712
_TOKENS = 16384
# Against bf16: e4m3 rounds each operand to ~3%, ~4% on a product.
_FP8_TOL = 0.1


def _poisoned_scale_buffers(lead, tiles, k, device):
    shape = (lead, tiles, -(-k // 128), 32, 4, 4)
    return torch.full(shape, 0xFF, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)


def _same_bytes(got, want) -> bool:
    return torch.equal(got.view(torch.uint8).flatten(), want.view(torch.uint8).flatten())


def _up_output(device, rows):
    generator = torch.Generator(device=device).manual_seed(_SEED + rows)
    x = torch.randn(rows, _INTERMEDIATE, generator=generator, device=device) * 2
    x[0, :32] = 0.0
    x[1, 3], x[1, 7] = float("nan"), float("inf")
    x[2, 32:64] = 1e-25
    return x.bfloat16()


def test_relu_squared_in_the_quantize_matches_the_two_passes(device, rows) -> None:
    x = _up_output(device, rows)
    with patch.object(blocked_mxfp8, "_scale_buffer", _poisoned_scale_buffers):
        act, q, scales = quantize_relu_squared_rows(x)
        bare, q_bare, scales_bare = quantize_relu_squared_rows(x, activated=False)
        want_act = relu_squared(x)
        want_q, want_scales = quantize_rows(want_act)
    assert _same_bytes(act, want_act), "activation"
    assert _same_bytes(q, want_q) and _same_bytes(scales, want_scales), "rows or scales"
    assert bare is None and _same_bytes(q_bare, q) and _same_bytes(scales_bare, scales), "without the activation"


def test_the_fused_product_matches_relu_squared_then_the_mxfp8_linear(device, rows) -> None:
    generator = torch.Generator(device=device).manual_seed(_SEED)
    hidden = _up_output(device, rows).nan_to_num(posinf=8.0).view(1, rows, _INTERMEDIATE)
    weight = (torch.randn(_HIDDEN, _INTERMEDIATE, generator=generator, device=device) / _INTERMEDIATE**0.5).bfloat16()
    grad = torch.randn(1, rows, _HIDDEN, generator=generator, device=device).bfloat16()

    def step(fused):
        h, w = hidden.clone().requires_grad_(True), weight.clone().requires_grad_(True)
        if fused:
            out = mxfp8_linear.relu_squared_mxfp8_linear(h, w)
        else:
            out = mxfp8_linear.mxfp8_linear(relu_squared(h.view(rows, _INTERMEDIATE)).view(h.shape), w)
        return out.detach(), torch.autograd.grad(out, (h, w), grad)

    (want, want_grads), (got, got_grads) = step(False), step(True)
    assert torch.equal(got, want), "output"
    assert torch.equal(got_grads[0], want_grads[0]) and torch.equal(got_grads[1], want_grads[1]), "gradients"
    with torch.no_grad():
        assert torch.equal(mxfp8_linear.relu_squared_mxfp8_linear(hidden, weight), want), "no-grad output"


def _shared_expert(device, layer_idx):
    """Lightning's shared expert as the MoE at ``layer_idx`` latches it, and a hidden batch of 1 x 16,384."""
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**nemotron_h_lightning_config())
    assert config.layers_block_type[layer_idx] == "moe", layer_idx
    torch.manual_seed(_SEED)
    module = nemotron_modeling.NemotronHMLP(config, intermediate_size=config.moe_shared_expert_intermediate_size)
    module.layer_idx = layer_idx
    return module.to(device, torch.bfloat16), torch.randn(1, _TOKENS, config.hidden_size, device=device).bfloat16()


def _moe_layers():
    types = nemotron_h_lightning_config()["layers_block_type"]
    return [index for index, block in enumerate(types) if block == "moe"]


def _knob(kernels=nemotron_h.MXFP8_LINEAR):
    """The shared-expert knob at Lightning's defaults (16,384 tokens, one edge layer); ``torch._scaled_mm`` counted."""
    return (
        patch.object(nemotron_h, "SHARED_EXPERT_MXFP8", kernels),
        patch.object(nemotron_h, "SHARED_EXPERT_MXFP8_MIN_TOKENS", _TOKENS),
        patch.object(nemotron_h, "SHARED_EXPERT_MXFP8_EDGE_LAYERS", 1),
        patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm),
    )


def _direct(function, x):
    return function(x)


def _step(module, hidden, wrap):
    x = hidden.clone().requires_grad_(True)
    output = wrap(lambda h: h + module(h), x)
    (output.float() * torch.linspace(-1.0, 1.0, output.numel(), device=output.device).view_as(output)).sum().backward()
    grads = {"hidden": x.grad} | {name: parameter.grad.clone() for name, parameter in module.named_parameters()}
    module.zero_grad(set_to_none=True)
    return output.detach(), grads


def test_an_inner_shared_expert_multiplies_on_mxfp8(device) -> None:
    module, hidden = _shared_expert(device, _moe_layers()[1])
    bf16 = _step(module, hidden, _direct)
    knob = _knob()
    with knob[0], knob[1], knob[2], knob[3] as scaled_mm:
        mxfp8 = _step(module, hidden, _direct)
    # Both products (the down one fused with relu²) and both input gradients.
    assert scaled_mm.call_count == 4, f"MXFP8 GEMMs: {scaled_mm.call_count}"
    errors = {"output": fro_rel_err(mxfp8[0] - hidden, bf16[0] - hidden)}
    errors |= {f"d{name}": fro_rel_err(grad, bf16[1][name]) for name, grad in mxfp8[1].items()}
    log("  mxfp8 vs bf16 shared expert: " + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
    for name, error in errors.items():
        assert 0 < error <= _FP8_TOL, f"{name}: rel-L2 {error:.3e}"


def test_the_edge_layers_and_short_forwards_stay_bf16(device) -> None:
    moe = _moe_layers()
    cases = {"first": (moe[0], _TOKENS), "last": (moe[-1], _TOKENS), "one tile short": (moe[1], _TOKENS - 16)}
    for name, (layer_idx, tokens) in cases.items():
        module, hidden = _shared_expert(device, layer_idx)
        knob = _knob()
        with knob[0], knob[1], knob[2], knob[3] as scaled_mm:
            _step(module, hidden[:, :tokens], _direct)
        assert scaled_mm.call_count == 0, f"{name}: MXFP8 GEMMs {scaled_mm.call_count}"


def test_the_recompute_keeps_the_plain_runs_gradients(device) -> None:
    """The first pass multiplies the down projection fused with relu²; the recompute takes relu² alone and a graph-only
    down projection whose input gradient runs on MXFP8. Every gradient equals the unchecked run's bit for bit."""
    module, hidden = _shared_expert(device, _moe_layers()[1])
    results, calls = [], []
    for wrap in (_direct, scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))):
        knob = _knob()
        with knob[0], knob[1], knob[2], knob[3] as scaled_mm:
            results.append(_step(module, hidden, wrap))
        calls.append(scaled_mm.call_count)
    # The recompute multiplies the up projection again and the down projection graph-only.
    assert calls == [4, 5], f"MXFP8 GEMMs per run: {calls}"
    (plain, plain_grads), (recomputed, recomputed_grads) = results
    assert torch.equal(plain, recomputed)
    for name, grad in recomputed_grads.items():
        assert torch.equal(grad, plain_grads[name]), f"d{name} moved under the recompute"


def test_the_warm_up_skips_the_shared_experts_no_forward_reaches(device) -> None:
    module, _ = _shared_expert(device, _moe_layers()[1])
    counts = {}
    for declared in (8192, _TOKENS, 0):
        knob = _knob()
        with knob[0], knob[1], knob[2], knob[3] as scaled_mm, declared_forward_tokens(declared):
            nemotron_h.warm_mxfp8_projections(module)
        counts[declared] = scaled_mm.call_count
    # Both products and both input gradients, then the fused down product with and without autograd and its input
    # gradient; or none.
    assert counts == {8192: 0, _TOKENS: 7, 0: 7}, f"MXFP8 GEMMs by declared tokens per forward: {counts}"


def test_the_control_with_scales_one_tile_off_fails(device) -> None:
    stock = mxfp8_linear.quantize_relu_squared_rows

    def shifted(*args, **kwargs):
        act, q, scales = stock(*args, **kwargs)
        return act, q, torch.roll(scales.view(torch.uint8), 1, dims=1).view(scales.dtype)

    with patch.object(mxfp8_linear, "quantize_relu_squared_rows", shifted):
        try:
            test_an_inner_shared_expert_multiplies_on_mxfp8(device)
        except AssertionError:
            return
    raise AssertionError("the check passed with every activation scale of the down product read one tile off")


@gpu_test_main(exact_world_size=1, prefix="shared_expert_mxfp8")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for rows in _ROWS:
        record_check(
            checks,
            f"relu_squared_in_the_quantize_matches_the_two_passes[rows={rows}]",
            functools.partial(test_relu_squared_in_the_quantize_matches_the_two_passes, device, rows),
        )
        record_check(
            checks,
            f"fused_product_matches_relu_squared_then_the_mxfp8_linear[rows={rows}]",
            functools.partial(test_the_fused_product_matches_relu_squared_then_the_mxfp8_linear, device, rows),
        )
    record_check(
        checks,
        "an_inner_shared_expert_multiplies_on_mxfp8",
        functools.partial(test_an_inner_shared_expert_multiplies_on_mxfp8, device),
    )
    record_check(
        checks,
        "the_edge_layers_and_short_forwards_stay_bf16",
        functools.partial(test_the_edge_layers_and_short_forwards_stay_bf16, device),
    )
    record_check(
        checks,
        "the_recompute_keeps_the_plain_runs_gradients",
        functools.partial(test_the_recompute_keeps_the_plain_runs_gradients, device),
    )
    record_check(
        checks,
        "the_warm_up_skips_the_shared_experts_no_forward_reaches",
        functools.partial(test_the_warm_up_skips_the_shared_experts_no_forward_reaches, device),
    )
    record_check(
        checks,
        "the_control_with_scales_one_tile_off_fails",
        functools.partial(test_the_control_with_scales_one_tile_off_fails, device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        log("SKIP: cuBLASLt's MXFP8 GEMMs and the shared expert's gate are SM100/SM103 (B200, B300) only")
        raise SystemExit(0)
    run()
