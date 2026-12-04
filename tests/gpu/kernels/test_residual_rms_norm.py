#!/usr/bin/env python
"""The block norm with its residual against an fp64 reference, output and the input's and weight's gradients, with
both incoming gradients and with each alone, no further off than torch's fused rms_norm with autograd's residual sum;
repeat calls bit-identical; an empty input passing through; the warm-up compiling every variant a step takes; and
Nemotron-H's patched block taking it on a long forward, to the gradients upstream's block gives under a scoped reentrant
checkpoint."""

import functools
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
from torch.utils.checkpoint import checkpoint
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import residual_rms_norm as residual_norm_module
from halo.kernels.residual_rms_norm import residual_rms_norm, warm_residual_rms_norm
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_EPS = 1e-5
# (batch, length, hidden): Lightning's width on ragged rows and past the patched block's token floor, Super VL's.
_SHAPES = ((2, 300, 2688), (1, 8200, 2688), (3, 77, 4096))
# The kernel against fp64, over torch's kernel against fp64; the floor covers results both get exactly.
_ERROR_RATIO_MAX = 1.5
_ERROR_FLOOR = 1e-6
_REPEATS = 20
_SEED = 0


def _torch_norm(x, weight):
    return F.rms_norm(x, (x.shape[-1],), weight, _EPS), x.view_as(x)


def _reference(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _EPS) * weight, x.view_as(x)


def _run(function, x, weight, dnormed, dresidual, dtype=None):
    leaves = [tensor.detach().to(dtype or tensor.dtype).requires_grad_(True) for tensor in (x, weight)]
    normed, residual = function(*leaves)
    pairs = [(out, grad) for out, grad in ((normed, dnormed), (residual, dresidual)) if grad is not None]
    torch.autograd.backward([out for out, _ in pairs], [grad.to(out.dtype) for out, grad in pairs])
    return [normed.detach()] + [leaf.grad for leaf in leaves]


def test_the_kernel_matches_fp64(device, batch, length, hidden, dtype, gradients) -> None:
    generator = torch.Generator(device=device).manual_seed(_SEED + length)
    x = (3 * torch.randn(batch, length, hidden, generator=generator, device=device)).to(dtype)
    weight = (1.0 + 0.3 * torch.randn(hidden, generator=generator, device=device)).to(dtype)
    dnormed, dresidual = (
        torch.randn(batch, length, hidden, generator=generator, device=device, dtype=torch.float64) if wanted else None
        for wanted in (gradients != "residual", gradients != "normed")
    )
    results = {
        "kernel": _run(functools.partial(residual_rms_norm, eps=_EPS), x, weight, dnormed, dresidual),
        "torch": _run(_torch_norm, x, weight, dnormed, dresidual),
        "fp64": _run(_reference, x, weight, dnormed, dresidual, torch.float64),
    }
    assert results["kernel"][0].dtype == dtype
    names = ("out", "dx", "dweight") if dnormed is not None else ("out", "dx")
    for index, name in enumerate(names):
        ours = fro_rel_err(results["kernel"][index], results["fp64"][index])
        torch_error = fro_rel_err(results["torch"][index], results["fp64"][index])
        log(f"  {name}: kernel {ours:.2e}, torch {torch_error:.2e}")
        assert ours <= max(_ERROR_RATIO_MAX * torch_error, _ERROR_FLOOR), f"{name}: {ours:.3e} vs {torch_error:.3e}"
    if dnormed is None:
        assert results["kernel"][2] is None, "the weight took a gradient no output passed it"


def test_repeat_calls_are_identical(device) -> None:
    """A race in a kernel shows as a call that differs from the first, as no kernel reads an atomic."""
    generator = torch.Generator(device=device).manual_seed(_SEED)
    x = torch.randn(1, 20000, 2688, generator=generator, device=device).bfloat16()
    weight = torch.randn(2688, generator=generator, device=device).bfloat16()
    dnormed, dresidual = (torch.randn_like(x, dtype=torch.float64) for _ in range(2))
    run = functools.partial(_run, functools.partial(residual_rms_norm, eps=_EPS), x, weight, dnormed, dresidual)
    first = run()
    for _ in range(_REPEATS):
        for name, ours, theirs in zip(("out", "dx", "dweight"), run(), first, strict=True):
            assert torch.equal(ours, theirs), f"{name} changed between identical calls"


def test_an_empty_input_passes_through(device) -> None:
    """No rows: empty outputs and gradients, and a zero weight gradient, with no launch sized by the row count."""
    x = torch.empty(0, 2688, device=device, dtype=torch.bfloat16)
    weight = torch.ones(2688, device=device, dtype=torch.bfloat16)
    out, dx, dweight = _run(functools.partial(residual_rms_norm, eps=_EPS), x, weight, torch.empty_like(x), None)
    assert out.shape == dx.shape == x.shape
    assert dweight.shape == weight.shape and not dweight.any()


def _compiled_kernels() -> int:
    return sum(
        len(cache[0])
        for value in vars(residual_norm_module).values()
        if isinstance(value, triton.runtime.JITFunction)
        for cache in value.device_caches.values()
    )


def test_the_gluon_kernels_match_triton(device, rows, hidden, gradients) -> None:
    """On SM100/SM103 the Gluon kernels share the Triton ones' rows, layout and partials: the same bits."""
    generator = torch.Generator(device=device).manual_seed(_SEED + rows)
    x = torch.randn(rows, hidden, generator=generator, device=device).bfloat16()
    weight = (1.0 + 0.1 * torch.randn(hidden, generator=generator, device=device)).bfloat16()
    grads = [torch.randn(rows, hidden, generator=generator, device=device) if wanted else None for wanted in gradients]
    results = []
    for gluon in (True, False):
        with patch.object(residual_norm_module, "_uses_gluon", lambda *rows, gluon=gluon: gluon):
            results.append(_run(functools.partial(residual_rms_norm, eps=_EPS), x, weight, *grads))
    for name, ours, theirs in zip(("normed", "dx", "dweight"), *results, strict=True):
        assert (ours is None and theirs is None) or torch.equal(ours, theirs), name


def test_the_warm_up_covers_every_variant(device) -> None:
    """After the warm-up, every pair of incoming gradients at any row count compiles no kernel."""
    warm_residual_rms_norm(device, torch.bfloat16, 2688)
    compiled = _compiled_kernels()
    for rows in (5, 9000, 30000):
        x = torch.randn(rows, 2688, device=device, dtype=torch.bfloat16)
        weight = torch.ones(2688, device=device, dtype=torch.bfloat16)
        for gradients in ((True, True), (True, False), (False, True)):
            grads = [torch.randn_like(x, dtype=torch.float64) if wanted else None for wanted in gradients]
            _run(functools.partial(residual_rms_norm, eps=_EPS), x, weight, *grads)
    assert _compiled_kernels() == compiled, "a step compiled a kernel the warm-up left out"


def _mlp_block(device) -> torch.nn.Module:
    config = nemotron_modeling.NemotronHConfig(
        hidden_size=512, intermediate_size=1024, layers_block_type=["mlp"], layer_norm_epsilon=_EPS
    )
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=0).to(device).bfloat16()
    with torch.no_grad():
        block.norm.weight.normal_(1.0, 0.2)
    return block


def test_the_patched_block_takes_the_kernel(device) -> None:
    """Past the token floor the block takes the kernel, at it upstream's norm; under a scoped reentrant checkpoint
    the output and every gradient match upstream's block within its rounding."""
    apply_nemotron_h_patches()
    block = _mlp_block(device)
    calls = []

    def spy(*arguments):
        calls.append(arguments[0].shape[1])
        return residual_rms_norm(*arguments)

    floor = nemotron_h._RESIDUAL_NORM_MIN_TOKENS
    with patch.object(nemotron_h, "residual_rms_norm", spy):
        for length in (floor, floor + 1):
            block(torch.randn(1, length, 512, device=device, dtype=torch.bfloat16))
    assert calls == [floor + 1], f"the kernel took rows of {calls}: one call, past the floor"

    generator = torch.Generator(device=device).manual_seed(_SEED)
    x = torch.randn(1, floor + 77, 512, generator=generator, device=device).bfloat16()
    weights = torch.randn(1, floor + 77, 512, generator=generator, device=device)
    results = []
    for knob in ("1", "0"):
        block.zero_grad()
        leaf = x.detach().clone().requires_grad_(True)
        with patch.dict("os.environ", {"HALO_NEMOTRON_H_BLOCK_NORM": knob}):
            output = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))(block, leaf)
            (output.float() * weights).sum().backward()
        results.append((output.detach(), leaf.grad, [p.grad.clone() for p in block.parameters()]))
    (ours, ours_dx, ours_dparams), (upstream, upstream_dx, upstream_dparams) = results
    assert fro_rel_err(ours, upstream) < 5e-3, "the output moved past the norm's rounding"
    assert fro_rel_err(ours_dx, upstream_dx) < 1e-2, "the input's gradient moved past the norm's rounding"
    for (name, _), mine, theirs in zip(block.named_parameters(), ours_dparams, upstream_dparams, strict=True):
        assert fro_rel_err(mine, theirs) < 1e-2, f"d{name} moved past the norm's rounding"


@gpu_test_main(exact_world_size=1, prefix="residual_rms_norm")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for batch, length, hidden in _SHAPES:
        for dtype in (torch.bfloat16, torch.float16):
            for gradients in ("both", "normed", "residual"):
                record_check(
                    checks,
                    f"the_kernel_matches_fp64[{batch}x{length}x{hidden}-{dtype}-{gradients}]",
                    functools.partial(test_the_kernel_matches_fp64, device, batch, length, hidden, dtype, gradients),
                )
    for rows, hidden in ((3, 2688), (517, 2688), (49152, 2688), (300, 4096), (130, 1024)):
        for gradients in ((True, True), (True, False), (False, True)):
            record_check(
                checks,
                f"the_gluon_kernels_match_triton[{rows}x{hidden}-dout{int(gradients[0])}-dres{int(gradients[1])}]",
                functools.partial(test_the_gluon_kernels_match_triton, device, rows, hidden, gradients),
            )
    record_check(checks, "repeat_calls_are_identical", lambda: test_repeat_calls_are_identical(device))
    record_check(checks, "an_empty_input_passes_through", lambda: test_an_empty_input_passes_through(device))
    record_check(checks, "the_warm_up_covers_every_variant", lambda: test_the_warm_up_covers_every_variant(device))
    record_check(checks, "the_patched_block_takes_the_kernel", lambda: test_the_patched_block_takes_the_kernel(device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
