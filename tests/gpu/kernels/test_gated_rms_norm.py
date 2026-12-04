#!/usr/bin/env python
"""The gated RMS norm kernel against an fp64 reference, output and every gradient, no further off than transformers'
eager ``NemotronHRMSNormGated``, on a strided gate, bf16 and fp32 inputs and groups of Lightning's and Super VL's width;
and Nemotron-H's patched norm taking it."""

import functools
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import gated_rms_norm as gated_norm_module
from halo.kernels.gated_rms_norm import gated_rms_norm
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_EAGER_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
_EPS = 1e-5
# (batch, length, features, group): Lightning's 4096 in groups of 512, ragged rows, Super VL's groups of 1024.
_SHAPES = ((2, 300, 4096, 512), (1, 8192, 4096, 512), (1, 257, 8192, 1024))
# The kernel against fp64, over the eager form against fp64; the floor covers results both get exactly.
_ERROR_RATIO_MAX = 1.5
_ERROR_FLOOR = 1e-6
_SEED = 0


def _reference(x, gate, weight, group):
    gated = x.double() * F.silu(gate.double())
    grouped = gated.view(*gated.shape[:-1], -1, group)
    normed = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + _EPS)
    return weight.double() * normed.view_as(gated)


def _run(function, x, gate, weight, dout, dtype=None):
    leaves = [tensor.detach().to(dtype or tensor.dtype).requires_grad_(True) for tensor in (x, gate, weight)]
    out = function(*leaves)
    out.backward(dout.to(out.dtype))
    return [out.detach()] + [leaf.grad for leaf in leaves]


def test_the_kernel_matches_fp64(device, batch, length, features, group, x_dtype, weight_dtype=torch.bfloat16) -> None:
    generator = torch.Generator(device=device).manual_seed(_SEED + length)
    x = torch.randn(batch, length, features, generator=generator, device=device).to(x_dtype)
    # The gate is a view into the projection's wider rows, as the mixer splits it.
    wide = torch.randn(batch, length, features + 72, generator=generator, device=device).bfloat16()
    gate = wide[..., :features]
    weight = (1.0 + 0.1 * torch.randn(features, generator=generator, device=device)).to(weight_dtype)
    dout = torch.randn(batch, length, features, generator=generator, device=device, dtype=torch.float64)
    norm = nemotron_modeling.NemotronHRMSNormGated(features, group_size=group, eps=_EPS).to(device)
    # A plain tensor in the parameter's place, so the eager form's weight gradient reaches the leaf passed in.
    del norm.weight

    def eager(x, gate, weight):
        norm.weight = weight
        return _EAGER_FORWARD(norm, x, gate)

    results = {
        "kernel": _run(functools.partial(gated_rms_norm, eps=_EPS, group_size=group), x, gate, weight, dout),
        "eager": _run(eager, x, gate, weight, dout),
        "fp64": _run(lambda x, g, w: _reference(x, g, w, group), x, gate, weight, dout, torch.float64),
    }
    assert results["kernel"][0].dtype == results["eager"][0].dtype
    for index, name in enumerate(("out", "dx", "dgate", "dweight")):
        ours = fro_rel_err(results["kernel"][index], results["fp64"][index])
        eager_error = fro_rel_err(results["eager"][index], results["fp64"][index])
        log(f"  {name}: kernel {ours:.2e}, eager {eager_error:.2e}")
        assert ours <= max(_ERROR_RATIO_MAX * eager_error, _ERROR_FLOOR), (
            f"{name}: {ours:.3e} vs eager {eager_error:.3e}"
        )


def test_the_gluon_backward_matches_triton(device, batch, length, features, group) -> None:
    """On SM100/SM103 the Gluon backward shares the Triton one's tiles, blocks and partials: the same bits."""
    generator = torch.Generator(device=device).manual_seed(_SEED + length + group)
    x = torch.randn(batch, length, features, generator=generator, device=device).bfloat16()
    wide = torch.randn(batch, length, features + 64, generator=generator, device=device).bfloat16()
    weight = (1.0 + 0.1 * torch.randn(features, generator=generator, device=device)).bfloat16()
    dout = torch.randn(batch, length, features, generator=generator, device=device)
    results = []
    for gluon in (True, False):
        with patch.object(gated_norm_module, "_uses_gluon_backward", lambda *args, gluon=gluon: gluon):
            norm = functools.partial(gated_rms_norm, eps=_EPS, group_size=group)
            results.append(_run(norm, x, wide[..., :features], weight, dout))
    for name, ours, theirs in zip(("out", "dx", "dgate", "dweight"), *results, strict=True):
        assert torch.equal(ours, theirs), name


def test_the_patched_norm_takes_the_kernel(device) -> None:
    apply_nemotron_h_patches()
    norm = nemotron_modeling.NemotronHRMSNormGated(4096, group_size=512, eps=_EPS).to(device).bfloat16()
    x = torch.randn(1, 64, 4096, device=device, dtype=torch.bfloat16)
    gate = torch.randn(1, 64, 4096, device=device, dtype=torch.bfloat16)
    calls = []

    def spy(*arguments):
        calls.append(arguments[0].shape)
        return gated_rms_norm(*arguments)

    with patch.object(nemotron_h, "gated_rms_norm", spy):
        norm(x, gate)
        norm(x)
    assert calls == [x.shape], f"the kernel took {calls}: one call with a gate, none without"


@gpu_test_main(exact_world_size=1, prefix="gated_rms_norm")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for batch, length, features, group in _SHAPES:
        for x_dtype in (torch.bfloat16, torch.float32):
            record_check(
                checks,
                f"the_kernel_matches_fp64[{batch}x{length}x{features}-group{group}-{x_dtype}]",
                functools.partial(test_the_kernel_matches_fp64, device, batch, length, features, group, x_dtype),
            )
    # An fp32 weight over bf16 activations, as fp32 masters without a mixed-precision cast give.
    record_check(
        checks,
        "the_kernel_matches_fp64[2x300x4096-group512-bf16-fp32_weight]",
        functools.partial(test_the_kernel_matches_fp64, device, 2, 300, 4096, 512, torch.bfloat16, torch.float32),
    )
    for batch, length, features, group in (
        (2, 300, 4096, 512),
        (1, 8192, 4096, 512),
        (3, 517, 8192, 1024),
        (1, 77, 2560, 640),
    ):
        record_check(
            checks,
            f"the_gluon_backward_matches_triton[{batch}x{length}x{features}-group{group}]",
            functools.partial(test_the_gluon_backward_matches_triton, device, batch, length, features, group),
        )
    record_check(checks, "the_patched_norm_takes_the_kernel", lambda: test_the_patched_norm_takes_the_kernel(device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
