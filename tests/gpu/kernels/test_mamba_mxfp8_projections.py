#!/usr/bin/env python
"""MXFP8 projections (HALO_MAMBA_MXFP8_PROJECTIONS, HALO_MLP_ and HALO_ATTENTION_MXFP8_PROJECTIONS): cuBLASLt's block-scaled product and input gradient against an fp64
product of the same quantized operands (the GEMM itself) and within fp8's error of bf16, at Lightning's in and out
projection shapes; the same bits with every scale buffer allocated as NaN; the transposed weight quantization the input
gradient reads equal to the plain one's transpose; the weight gradient bf16 bit for bit. Then Lightning's Mamba mixer: a middle layer multiplies both projections on MXFP8,
forward and input gradient, within fp8's error of bf16, a scoped reentrant checkpoint (the recompute replaying the
out projection graph-only) gives the plain run's gradients bit for bit, the model's first Mamba layer stays bf16, and
the control, scales read from the wrong tile, fails the error bound. Lightning's shared expert and attention (Q, K and V
stacked into one product) the same way: within fp8's error of bf16 with every parameter's gradient, and bit for bit
under the recompute. The mixer's warm-up runs no MXFP8 GEMM under a declared 8,192 tokens per forward, and all four at
32,768 or with none declared. Under each knob's ``dgrad`` the Mamba mixer and the shared expert keep bf16's forward bit for
bit and take only their input gradients on MXFP8, within fp8's error of bf16."""

import contextlib
import functools
from unittest.mock import patch

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from quack.blockscaled.quantize import to_mx
from torch.utils.checkpoint import checkpoint
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

from halo.kernels.lowp import blocked_mxfp8, mxfp8_linear
from halo.kernels.lowp.blocked_mxfp8 import quantize_weights
from halo.kernels.lowp.mxfp8_linear import mxfp8_input_grad, mxfp8_matmul
from halo.kernels.lowp.mxfp8_linear import mxfp8_linear as mx_linear
from halo.models.families import nemotron_h
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.kernel_warmups import declared_forward_tokens
from tests.common.harness import gpu_test_main, record_check
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 0
# (out_features, in_features): Lightning's in_proj and out_proj.
_SHAPES = ((10304, 2688), (2688, 4096))
# Rows: a multiple of 16 off a 128-row tile, and a few tiles.
_ROWS = (272, 1024)
# cuBLASLt against an fp64 product of the dequantized operands: fp32 accumulation over K up to 10,304.
_GEMM_TOL = 2e-3
# Against bf16: e4m3 rounds each operand to ~3%, ~4% on a product.
_FP8_TOL = 0.1
# The mixer's gradients against bf16: the scan's backward amplifies the projections' fp8 error into its own parameters'
# gradients, up to 15% on conv1d and dt_bias on one B200 (a wrong scale layout gives 50-200%).
_MIXER_GRAD_TOL = 0.25


def _dequantized_rows(x):
    q, s = to_mx(x.float().contiguous(), 32, "rceil")
    return (q.float().view(x.shape[0], -1, 32) * torch.exp2(s.view(torch.uint8).float() - 127)[..., None]).view_as(x)


def test_the_product_and_input_gradient_match_their_operands(device, out_features, in_features, rows) -> None:
    generator = torch.Generator(device=device).manual_seed(_SEED + rows)
    x = torch.randn(rows, in_features, generator=generator, device=device).bfloat16()
    weight = (torch.randn(out_features, in_features, generator=generator, device=device) / in_features**0.5).bfloat16()
    grad = torch.randn(rows, out_features, generator=generator, device=device).bfloat16()
    product, input_grad = mxfp8_matmul(x, weight), mxfp8_input_grad(grad, weight)
    reference = _dequantized_rows(x).double() @ _dequantized_rows(weight).double().t()
    reference_grad = _dequantized_rows(grad).double() @ _dequantized_rows(weight.t().contiguous()).double().t()
    errors = {
        "product_vs_its_operands": fro_rel_err(product, reference),
        "input_grad_vs_its_operands": fro_rel_err(input_grad, reference_grad),
        "product_vs_bf16": fro_rel_err(product, x.double() @ weight.double().t()),
        "input_grad_vs_bf16": fro_rel_err(input_grad, grad.double() @ weight.double()),
    }
    log(f"  {out_features}x{in_features} rows {rows}: " + ", ".join(f"{k} {v:.2e}" for k, v in errors.items()))
    assert errors["product_vs_its_operands"] <= _GEMM_TOL and errors["input_grad_vs_its_operands"] <= _GEMM_TOL
    assert errors["product_vs_bf16"] <= _FP8_TOL and errors["input_grad_vs_bf16"] <= _FP8_TOL


def _poisoned_scale_buffers(lead, tiles, k, device):
    shape = (lead, tiles, -(-k // 128), 32, 4, 4)
    return torch.full(shape, 0xFF, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)


def test_unwritten_scale_bytes_never_reach_an_output(device, out_features, in_features) -> None:
    """With every scale buffer allocated as 0xFF (e8m0's NaN), the product and the input gradient are finite and the same
    bits: cuBLASLt reads the bytes no kernel writes (rows past M, a weight's rows past N) only for outputs it drops, and
    every K-tail pad (in_proj's input gradient contracts over 10,304 = 322 blocks) is written as 2^0."""
    generator = torch.Generator(device=device).manual_seed(_SEED)
    x = torch.randn(272, in_features, generator=generator, device=device).bfloat16()
    weight = (torch.randn(out_features, in_features, generator=generator, device=device) / in_features**0.5).bfloat16()
    grad = torch.randn(272, out_features, generator=generator, device=device).bfloat16()
    clean = (mxfp8_matmul(x, weight), mxfp8_input_grad(grad, weight))
    with patch.object(blocked_mxfp8, "_scale_buffer", _poisoned_scale_buffers):
        poisoned = (mxfp8_matmul(x, weight), mxfp8_input_grad(grad, weight))
    for name, a, b in zip(("product", "input_grad"), clean, poisoned, strict=True):
        assert bool(torch.isfinite(b).all()), f"{name}: a NaN scale byte reached it"
        assert torch.equal(a, b), f"{name} moved with the unwritten scale bytes poisoned"


def test_the_transposed_weight_is_the_plain_ones_transpose(device, out_features, in_features) -> None:
    weight = torch.randn(1, out_features, in_features, device=device).bfloat16()
    plain, plain_scales = quantize_weights(weight, -2)
    transposed, transposed_scales = quantize_weights(weight, -2, transposed=True)
    assert transposed.is_contiguous() and transposed.shape == (1, in_features, out_features)
    assert torch.equal(transposed.view(torch.uint8), plain.transpose(-2, -1).contiguous().view(torch.uint8))
    assert torch.equal(transposed_scales.view(torch.uint8), plain_scales.view(torch.uint8))


def test_the_weight_gradient_stays_bf16(device) -> None:
    x = torch.randn(1024, 2688, device=device).bfloat16().requires_grad_(True)
    weight = (torch.randn(10304, 2688, device=device) / 2688**0.5).bfloat16().requires_grad_(True)
    grad = torch.randn(1024, 10304, device=device).bfloat16()
    mx_linear(x, weight).backward(grad)
    assert torch.equal(weight.grad, grad.t().mm(x.detach())), "the weight gradient is not bf16's"


def _lightning_mixer(device, position):
    """Lightning's Mamba mixer at its ``position``-th Mamba layer of the model, and a hidden batch of 2 x 4096."""
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**nemotron_h_lightning_config())
    mamba = [i for i, block in enumerate(config.layers_block_type) if block == config.layers_block_type[0]]
    torch.manual_seed(_SEED)
    mixer = nemotron_modeling.NemotronHMamba2Mixer(config, layer_idx=mamba[position]).to(device, torch.bfloat16)
    with torch.no_grad():
        mixer.norm.weight.normal_(1.0, 0.1)
    return mixer, torch.randn(2, 4096, config.hidden_size, device=device, dtype=torch.bfloat16)


def _mixer_step(mixer, hidden, wrap, owner=None):
    owner = mixer if owner is None else owner
    x = hidden.clone().requires_grad_(True)
    output = wrap(lambda h: h + mixer(h), x)
    (output.float() * torch.linspace(-1.0, 1.0, output.numel(), device=output.device).view_as(output)).sum().backward()
    grads = {"hidden": x.grad} | {name: parameter.grad.clone() for name, parameter in owner.named_parameters()}
    owner.zero_grad(set_to_none=True)
    return output.detach(), grads


def _knob(edges: int = 1, kernels=nemotron_h.MXFP8_LINEAR):
    """The projections' knob on at every token count; ``torch._scaled_mm`` (only the MXFP8 kernels call it here)
    counted."""
    return (
        patch.object(nemotron_h, "MAMBA_MXFP8_PROJECTIONS", kernels),
        patch.object(nemotron_h, "MAMBA_MXFP8_MIN_TOKENS", 0),
        patch.object(nemotron_h, "MAMBA_MXFP8_EDGE_LAYERS", edges),
        patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm),
    )


def _direct(function, x):
    return function(x)


def test_a_middle_mamba_layer_multiplies_on_mxfp8(device) -> None:
    mixer, hidden = _lightning_mixer(device, 1)
    bf16 = _mixer_step(mixer, hidden, _direct)
    knob = _knob()
    with knob[0], knob[1], knob[2], knob[3] as scaled_mm:
        mxfp8 = _mixer_step(mixer, hidden, _direct)
    # Both products and both input gradients.
    assert scaled_mm.call_count == 4, f"MXFP8 GEMMs: {scaled_mm.call_count}"
    errors = {"output": fro_rel_err(mxfp8[0], bf16[0])}
    errors |= {f"d{name}": fro_rel_err(grad, bf16[1][name]) for name, grad in mxfp8[1].items()}
    log("  mxfp8 vs bf16 mixer: " + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
    for name, error in errors.items():
        assert 0 < error <= (_FP8_TOL if name == "output" else _MIXER_GRAD_TOL), f"{name}: rel-L2 {error:.3e}"


def test_the_recompute_keeps_the_plain_runs_gradients(device) -> None:
    """Under a scoped reentrant checkpoint the recompute replays the out projection graph-only, its input gradient on
    MXFP8 too; every gradient equals the unchecked MXFP8 run's bit for bit."""
    mixer, hidden = _lightning_mixer(device, 1)
    results, calls = [], []
    for wrap in (_direct, scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))):
        knob = _knob()
        with knob[0], knob[1], knob[2], knob[3] as scaled_mm:
            results.append(_mixer_step(mixer, hidden, wrap))
        calls.append(scaled_mm.call_count)
    # The checkpoint's first pass and its recompute each multiply in_proj; the recompute skips out_proj's product.
    assert calls == [4, 5], f"MXFP8 GEMMs per run: {calls}"
    (plain, plain_grads), (recomputed, recomputed_grads) = results
    assert torch.equal(plain, recomputed)
    for name, grad in recomputed_grads.items():
        assert torch.equal(grad, plain_grads[name]), f"d{name} moved under the recompute"


def _lightning_dense(device, kind):
    """Lightning's shared expert or attention, and a hidden batch of 1 x 4096 (the dense projections' threshold)."""
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**nemotron_h_lightning_config())
    torch.manual_seed(_SEED)
    if kind == "shared_expert":
        module = nemotron_modeling.NemotronHMLP(config, intermediate_size=config.moe_shared_expert_intermediate_size)
    else:
        module = nemotron_modeling.NemotronHAttention(config, layer_idx=0)
    return module.to(device, torch.bfloat16), torch.randn(1, 4096, config.hidden_size, device=device).bfloat16()


def _dense_knob(kind, kernels=nemotron_h.MXFP8_LINEAR):
    flag = "MLP_MXFP8_PROJECTIONS" if kind == "shared_expert" else "ATTENTION_MXFP8_PROJECTIONS"
    return patch.object(nemotron_h, flag, kernels), patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm)


def _dense_call(module):
    return module if isinstance(module, nemotron_modeling.NemotronHMLP) else (lambda h: module(h)[0])


def test_the_shared_expert_and_attention_multiply_on_mxfp8(device, kind) -> None:
    module, hidden = _lightning_dense(device, kind)
    bf16 = _mixer_step(_dense_call(module), hidden, _direct, module)
    knob = _dense_knob(kind)
    with knob[0], knob[1] as scaled_mm:
        mxfp8 = _mixer_step(_dense_call(module), hidden, _direct, module)
    # Two products (attention's Q, K and V one of them) and their input gradients.
    assert scaled_mm.call_count == 4, f"MXFP8 GEMMs: {scaled_mm.call_count}"
    errors = {"output": fro_rel_err(mxfp8[0], bf16[0])}
    errors |= {f"d{name}": fro_rel_err(grad, bf16[1][name]) for name, grad in mxfp8[1].items()}
    log(f"  mxfp8 vs bf16 {kind}: " + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
    for name, error in errors.items():
        assert 0 < error <= _FP8_TOL, f"{name}: rel-L2 {error:.3e}"


def test_the_dense_recompute_keeps_the_plain_runs_gradients(device, kind) -> None:
    module, hidden = _lightning_dense(device, kind)
    results, calls = [], []
    for wrap in (_direct, scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))):
        knob = _dense_knob(kind)
        with knob[0], knob[1] as scaled_mm:
            results.append(_mixer_step(_dense_call(module), hidden, wrap, module))
        calls.append(scaled_mm.call_count)
    # The recompute multiplies the first product again and the output projection graph-only.
    assert calls == [4, 5], f"MXFP8 GEMMs per run: {calls}"
    (plain, plain_grads), (recomputed, recomputed_grads) = results
    assert torch.equal(plain, recomputed)
    for name, grad in recomputed_grads.items():
        assert torch.equal(grad, plain_grads[name]), f"d{name} moved under the recompute"


def test_dgrad_keeps_the_bf16_forward(device, kind) -> None:
    """``dgrad``: the forward is bf16's bit for bit, the two input gradients run on MXFP8 and every gradient stays within
    fp8's error of bf16."""
    if kind == "mamba":
        module, hidden = _lightning_mixer(device, 1)
        call, knob, tolerance = module, _knob(kernels=nemotron_h.MXFP8_INPUT_GRAD_LINEAR), _MIXER_GRAD_TOL
    else:
        module, hidden = _lightning_dense(device, kind)
        call, knob, tolerance = module, _dense_knob(kind, nemotron_h.MXFP8_INPUT_GRAD_LINEAR), _FP8_TOL
    bf16 = _mixer_step(call, hidden, _direct, module)
    with contextlib.ExitStack() as stack:
        *_, scaled_mm = [stack.enter_context(context) for context in knob]
        dgrad = _mixer_step(call, hidden, _direct, module)
    assert scaled_mm.call_count == 2, f"MXFP8 GEMMs: {scaled_mm.call_count}"
    assert torch.equal(dgrad[0], bf16[0]), "the forward moved under dgrad"
    errors = {f"d{name}": fro_rel_err(grad, bf16[1][name]) for name, grad in dgrad[1].items()}
    log(f"  dgrad vs bf16 {kind}: " + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
    assert errors["dhidden"] > 0, "the input gradient kept bf16's bits"
    for name, error in errors.items():
        assert error <= tolerance, f"{name}: rel-L2 {error:.3e}"


def test_the_first_mamba_layer_stays_bf16(device) -> None:
    mixer, hidden = _lightning_mixer(device, 0)
    knob = _knob()
    with knob[0], knob[1], knob[2], knob[3] as scaled_mm:
        _mixer_step(mixer, hidden, _direct)
    assert scaled_mm.call_count == 0, f"MXFP8 GEMMs in an edge layer: {scaled_mm.call_count}"


def test_the_warm_up_skips_the_products_no_forward_reaches(device) -> None:
    mixer, _ = _lightning_mixer(device, 1)
    counts = {}
    for declared in (8192, 32768, 0):
        with (
            patch.object(nemotron_h, "MAMBA_MXFP8_PROJECTIONS", nemotron_h.MXFP8_LINEAR),
            patch.object(nemotron_h, "MAMBA_MXFP8_MIN_TOKENS", 32768),
            patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm) as scaled_mm,
            declared_forward_tokens(declared),
        ):
            nemotron_h.warm_mxfp8_projections(mixer)
        counts[declared] = scaled_mm.call_count
    # Both products and both input gradients, or none.
    assert counts == {8192: 0, 32768: 4, 0: 4}, f"MXFP8 GEMMs by declared tokens per forward: {counts}"


def test_the_control_with_scales_one_tile_off_fails(device) -> None:
    stock = blocked_mxfp8.quantize_rows

    def shifted(*args, **kwargs):
        q, scales = stock(*args, **kwargs)
        return q, torch.roll(scales.view(torch.uint8), 1, dims=1).view(scales.dtype)

    with patch.object(mxfp8_linear, "quantize_rows", shifted):
        try:
            test_a_middle_mamba_layer_multiplies_on_mxfp8(torch.device("cuda"))
        except AssertionError:
            return
    raise AssertionError("the check passed with every activation scale read one tile off")


@gpu_test_main(exact_world_size=1, prefix="mamba_mxfp8_projections")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for out_features, in_features in _SHAPES:
        for rows in _ROWS:
            record_check(
                checks,
                f"product_and_input_gradient_match_their_operands[{out_features}x{in_features},rows={rows}]",
                functools.partial(
                    test_the_product_and_input_gradient_match_their_operands, device, out_features, in_features, rows
                ),
            )
        record_check(
            checks,
            f"unwritten_scale_bytes_never_reach_an_output[{out_features}x{in_features}]",
            functools.partial(test_unwritten_scale_bytes_never_reach_an_output, device, out_features, in_features),
        )
        record_check(
            checks,
            f"transposed_weight_is_the_plain_ones_transpose[{out_features}x{in_features}]",
            functools.partial(
                test_the_transposed_weight_is_the_plain_ones_transpose, device, out_features, in_features
            ),
        )
    record_check(checks, "weight_gradient_stays_bf16", functools.partial(test_the_weight_gradient_stays_bf16, device))
    record_check(
        checks,
        "a_middle_mamba_layer_multiplies_on_mxfp8",
        functools.partial(test_a_middle_mamba_layer_multiplies_on_mxfp8, device),
    )
    record_check(
        checks,
        "the_recompute_keeps_the_plain_runs_gradients",
        functools.partial(test_the_recompute_keeps_the_plain_runs_gradients, device),
    )
    record_check(
        checks, "the_first_mamba_layer_stays_bf16", functools.partial(test_the_first_mamba_layer_stays_bf16, device)
    )
    record_check(
        checks,
        "the_warm_up_skips_the_products_no_forward_reaches",
        functools.partial(test_the_warm_up_skips_the_products_no_forward_reaches, device),
    )
    record_check(
        checks,
        "the_control_with_scales_one_tile_off_fails",
        functools.partial(test_the_control_with_scales_one_tile_off_fails, device),
    )
    for kind in ("shared_expert", "attention"):
        record_check(
            checks,
            f"{kind}_multiplies_on_mxfp8",
            functools.partial(test_the_shared_expert_and_attention_multiply_on_mxfp8, device, kind),
        )
        record_check(
            checks,
            f"{kind}_recompute_keeps_the_plain_runs_gradients",
            functools.partial(test_the_dense_recompute_keeps_the_plain_runs_gradients, device, kind),
        )
    for kind in ("mamba", "shared_expert"):
        record_check(
            checks,
            f"{kind}_dgrad_keeps_the_bf16_forward",
            functools.partial(test_dgrad_keeps_the_bf16_forward, device, kind),
        )
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        log("SKIP: cuBLASLt's MXFP8 GEMMs and the projections' gate are SM100/SM103 (B200, B300) only")
        raise SystemExit(0)
    run()
