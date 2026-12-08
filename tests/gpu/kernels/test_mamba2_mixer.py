#!/usr/bin/env python
"""Mamba-2's fused conv and scan, under the gated norm, against an fp64 reference and against the unfused kernels it
replaces: output and every gradient at Nemotron-H's geometries on ragged rows; repeat calls bit-identical; Nemotron-H's
mixer taking it where it applies and upstream's forward elsewhere, to the same values; and a scoped reentrant
checkpoint, whose recompute replays the scan and skips the output projection, to the plain checkpoint's gradients bit
for bit; on Blackwell the scan's state walks keeping the bits of both but where the time step's gradient reaches."""

import contextlib
import functools
import os
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from causal_conv1d import causal_conv1d_fn
from torch.utils.checkpoint import checkpoint
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

import halo.kernels.gated_rms_norm as gated_norm_kernels
from halo.kernels import mamba2_mixer, mamba2_scan
from halo.kernels.gated_rms_norm import gated_rms_norm
from halo.kernels.mamba2_mixer import Mamba2Geometry, mamba2_conv_scan
from halo.kernels.mamba2_scan import mamba2_chunk_scan
from halo.models.families import nemotron_h
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.mamba2_reference import mamba2_mixer_reference
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_LIMIT = (0.0, float("inf"))
# Lightning; Super VL's sixteen heads per group; head width 80 at four heads per group. The norm takes one B/C group.
_GEOMETRIES = {
    "lightning": Mamba2Geometry(64, 64, 8, 128, 128, _LIMIT),
    "super_vl": Mamba2Geometry(128, 64, 8, 128, 128, _LIMIT),
    "head_dim80": Mamba2Geometry(32, 80, 4, 128, 128, _LIMIT),
}
_NORM_EPS = 1e-5
# (batch, length): fewer tokens than the conv's taps, off a chunk edge, several rows, a row of chunks.
_SHAPES = ((2, 3), (1, 129), (3, 517), (1, 4096))
# Rel-L2 against fp64, as the scan's test bounds its bf16 dots; the fused path against the unfused kernels within the
# same bound, as both round to bf16 at different points.
_OUTPUT_TOL = 1.5e-2
_GRAD_TOL = 3e-2
_REPEATS = 30
# The gradients the time step's reaches: its own through A and dt_bias, and through the projection that holds it.
_DECAY_REACHED = ("projected", "A_log", "dt_bias", "hidden", "in_proj.weight")
_SEED = 0


def _inputs(batch, length, geometry, device, conv_width=4):
    generator = torch.Generator(device=device).manual_seed(_SEED + length)

    def randn(*shape, scale=1.0, shift=0.0):
        return torch.randn(*shape, generator=generator, device=device) * scale + shift

    channels = geometry.conv_channels
    # Raw time steps around softplus's bend, as the scan's test draws them.
    dt = randn(batch, length, geometry.heads, scale=2.0, shift=-2.0)
    projected = torch.cat([randn(batch, length, geometry.inner + channels), dt], -1).bfloat16()
    return {
        "projected": projected,
        "conv_weight": randn(channels, 1, conv_width, scale=0.5).bfloat16(),
        "conv_bias": randn(channels, scale=0.1).bfloat16(),
        # Decays from barely any over a row to most of one chunk's worth per step, as the scan's test spans them.
        "A_log": torch.linspace(-4.0, 2.5, geometry.heads, device=device).bfloat16(),
        "D": randn(geometry.heads).bfloat16(),
        "dt_bias": randn(geometry.heads, scale=0.5).bfloat16(),
        "norm_weight": randn(geometry.inner, scale=0.1, shift=1.0).bfloat16(),
    }


def _unfused(projected, conv_weight, conv_bias, A_log, D, dt_bias, norm_weight, geometry):
    """The kernels the mixer ran before: causal-conv1d, the scan on split views, the gated norm."""
    batch, length, _ = projected.shape
    inner, width = geometry.inner, geometry.groups * geometry.state
    gate, conv_input, dt = projected.split([inner, geometry.conv_channels, geometry.heads], -1)
    conv = causal_conv1d_fn(conv_input.transpose(1, 2), conv_weight.squeeze(1), conv_bias, activation="silu")
    x, B, C = conv.transpose(1, 2).split([inner, width, width], -1)
    y, _ = mamba2_chunk_scan(
        x.reshape(batch, length, geometry.heads, geometry.head_dim),
        dt,
        -torch.exp(A_log.float()),
        B.reshape(batch, length, geometry.groups, geometry.state),
        C.reshape(batch, length, geometry.groups, geometry.state),
        geometry.chunk,
        D,
        dt_bias,
        None,
        True,
        geometry.dt_limit,
    )
    return gated_rms_norm(y.reshape(batch, length, inner), gate, norm_weight, _NORM_EPS, inner // geometry.groups)


def _fused(projected, conv_weight, conv_bias, A_log, D, dt_bias, norm_weight, geometry):
    batch, length, _ = projected.shape
    y, gate, _ = mamba2_conv_scan(projected, conv_weight, conv_bias, A_log, D, dt_bias, geometry)
    group = geometry.inner // geometry.groups
    return gated_rms_norm(y.reshape(batch, length, -1), gate, norm_weight, _NORM_EPS, group)


def _fp64(projected, conv_weight, conv_bias, A_log, D, dt_bias, norm_weight, geometry):
    reference = (projected, conv_weight, conv_bias, -torch.exp(A_log.double()), D, dt_bias, norm_weight, geometry)
    return mamba2_mixer_reference(*reference, geometry.inner // geometry.groups, _NORM_EPS)


def _run(function, inputs, weights, geometry):
    leaves = {name: value.detach().clone().requires_grad_(True) for name, value in inputs.items()}
    output = function(**leaves, geometry=geometry)
    (output.double() * weights).sum().backward()
    return output.detach(), {name: leaf.grad for name, leaf in leaves.items()}


def test_the_fused_mixer_matches_fp64_and_the_unfused_kernels(device, geometry, batch, length) -> None:
    inputs = _inputs(batch, length, geometry, device)
    weights = torch.randn(
        batch, length, geometry.inner, generator=torch.Generator(device=device).manual_seed(_SEED + 1), device=device,
        dtype=torch.float64,
    )  # fmt: skip
    runs = {name: _run(function, inputs, weights, geometry) for name, function in (
        ("fused", _fused), ("unfused", _unfused), ("fp64", _fp64)
    )}  # fmt: skip
    output, grads = runs["fused"]
    for against, bound in (("fp64", (_OUTPUT_TOL, _GRAD_TOL)), ("unfused", (_OUTPUT_TOL, _GRAD_TOL))):
        their_output, their_grads = runs[against]
        errors = {"output": fro_rel_err(output, their_output)}
        errors.update({f"d{name}": fro_rel_err(grads[name], their_grads[name]) for name in grads})
        log(f"  vs {against}: " + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
        for name, error in errors.items():
            limit = bound[0] if name == "output" else bound[1]
            assert error <= limit, f"{name} vs {against}: rel-L2 {error:.3e} > {limit}"


def test_repeat_calls_are_identical(device, geometry, batch, length) -> None:
    """A race in a kernel shows as a call that differs from the first, or a NaN, as no kernel reads an atomic."""
    inputs = _inputs(batch, length, geometry, device)
    weights = torch.randn(batch, length, geometry.inner, device=device, dtype=torch.float64)
    first_output, first_grads = _run(_fused, inputs, weights, geometry)
    assert first_output.isfinite().all() and all(grad.isfinite().all() for grad in first_grads.values())
    for _ in range(_REPEATS):
        output, grads = _run(_fused, inputs, weights, geometry)
        assert torch.equal(output, first_output), "the output changed between identical calls"
        for name, grad in grads.items():
            assert torch.equal(grad, first_grads[name]), f"d{name} changed between identical calls"


def test_the_projection_gradient_takes_the_gate_rows_whole(device) -> None:
    """``HALO_GATED_NORM_DGATE_AT_GATE_STRIDE``: the gated norm writes the gate's gradient into rows of the projection's
    width, which the conv-scan backward takes whole, to the copying path's bits; the scan's backward writes dt's
    gradient into its columns either way, so only the copying path copies, the gate's columns alone."""
    geometry = _GEOMETRIES["lightning"]
    inputs = _inputs(2, 333, geometry, device)
    weights = torch.randn(2, 333, geometry.inner, device=device, dtype=torch.float64)
    runs, copies = {}, {}
    for strided in (False, True):
        calls = []
        copy = mamba2_mixer._copy_columns
        with (
            patch.object(gated_norm_kernels, "DGATE_AT_GATE_STRIDE", strided),
            patch.object(
                mamba2_mixer, "_copy_columns", lambda src, dst: (calls.append(src.shape[-1]), copy(src, dst))
            ),
        ):
            runs[strided] = _run(_fused, inputs, weights, geometry)
        copies[strided] = calls
    assert copies == {False: [geometry.inner], True: []}, copies
    (output, grads), (strided_output, strided_grads) = runs[False], runs[True]
    assert torch.equal(output, strided_output)
    for name, grad in grads.items():
        assert torch.equal(grad, strided_grads[name]), f"d{name} moved"


def _lightning_mixer(device):
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**nemotron_h_lightning_config())
    torch.manual_seed(_SEED)
    mixer = nemotron_modeling.NemotronHMamba2Mixer(config, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        mixer.norm.weight.normal_(1.0, 0.1)
    hidden = torch.randn(2, 300, config.hidden_size, device=device, dtype=torch.bfloat16)
    return mixer, hidden


def _mixer_step(mixer, hidden, wrap, **kwargs):
    x = hidden.clone().requires_grad_(True)
    output = wrap(lambda h: h + mixer(h, **kwargs), x)
    (output.float() * torch.linspace(-1.0, 1.0, output.numel(), device=output.device).view_as(output)).sum().backward()
    grads = {"hidden": x.grad} | {name: parameter.grad.clone() for name, parameter in mixer.named_parameters()}
    mixer.zero_grad(set_to_none=True)
    return output.detach(), grads


def test_the_mixer_takes_the_fused_path_where_it_applies(device) -> None:
    """No mask, no cache, one document per row: the fused path; a padding mask takes upstream's forward, to the same
    output and gradients."""
    mixer, hidden = _lightning_mixer(device)
    fused_calls = []
    stock = nemotron_h.mamba2_conv_scan

    def spy(*arguments, **options):
        fused_calls.append(True)
        return stock(*arguments, **options)

    def direct(function, x):
        return function(x)

    with patch.object(nemotron_h, "mamba2_conv_scan", spy):
        fused = _mixer_step(mixer, hidden, direct)
        mask = torch.ones(hidden.shape[:2], device=device, dtype=torch.bool)
        unfused = _mixer_step(mixer, hidden, direct, attention_mask=mask)
        with patch.dict(os.environ, {"HALO_MAMBA2_KERNELS": "0"}):
            mixer(hidden)
    assert fused_calls == [True], f"fused calls: {fused_calls}"
    errors = {"output": fro_rel_err(fused[0], unfused[0])}
    errors.update({f"d{name}": fro_rel_err(grad, unfused[1][name]) for name, grad in fused[1].items()})
    log("  fused vs upstream forward: " + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
    for name, error in errors.items():
        assert error <= (_OUTPUT_TOL if name == "output" else _GRAD_TOL), f"{name}: rel-L2 {error:.3e}"


def test_the_recompute_replays_the_scan_and_skips_the_projection(device) -> None:
    """Under a scoped reentrant checkpoint the recompute takes the first pass's scan output and computes no output
    projection, and every gradient equals the plain checkpoint's bit for bit. Each first pass, under no_grad, says its
    saved state is discarded; each recompute keeps it."""
    mixer, hidden = _lightning_mixer(device)
    replayed, discarded = [], []
    stock = nemotron_h.mamba2_conv_scan

    def spy(*arguments, discards_saved, states, **options):
        replayed.append(arguments[-1] is not None)
        discarded.append(discards_saved)
        return stock(*arguments, discards_saved=discards_saved, states=states, **options)

    results, products = [], []
    for wrap in (lambda function: function, scoped_checkpoint_func):
        with (
            patch.object(nemotron_h, "mamba2_conv_scan", spy),
            patch.object(F, "linear", wraps=F.linear) as linear,
        ):
            results.append(_mixer_step(mixer, hidden, wrap(functools.partial(checkpoint, use_reentrant=True))))
        products.append(linear.call_count)
    assert replayed == [False, False, False, True], f"replayed per call: {replayed}"
    assert discarded == [True, False, True, False], f"saved state discarded per call: {discarded}"
    assert products == [4, 3], f"projections computed per checkpoint: {products}"
    (plain, plain_grads), (replay, replay_grads) = results
    assert torch.equal(plain, replay)
    for name, grad in replay_grads.items():
        assert torch.equal(grad, plain_grads[name]), f"d{name} moved under the replay"


def test_the_state_walks_keep_the_mixer_bits(device) -> None:
    """On SM100/SM103 the fused mixer's forward, and the Lightning mixer under a scoped reentrant checkpoint whose
    recompute replays the scan, take the state walks. Behind the scan's Triton output, dx, dCB, dC and dB kernels their
    outputs and the gradients the time step's does not reach equal those of the Triton chunk-state, state-passing and
    state-gradient kernels bit for bit; the time step's, A's and dt_bias's, whose decay sums read the entering states
    the walk stores in the inputs' dtype, move, and with them the projection's input and weight gradients, within 5e-3
    rel L2."""
    blackwell = torch.cuda.get_device_capability(device)[0] == 10
    walks = []
    stock = mamba2_scan.walk_chunk_states

    def spy(*arguments):
        walks.append(True)
        return stock(*arguments)

    def never(*arguments):
        return False

    mixer, hidden = _lightning_mixer(device)
    replayed = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))
    for batch, length in ((1, 4096), (3, 517)):
        geometry = _GEOMETRIES["lightning"]
        inputs = _inputs(batch, length, geometry, device)
        weights = torch.randn(batch, length, geometry.inner, device=device, dtype=torch.float64)
        runs = {}
        for walk in (True, False):
            walks.clear()
            gates = ("uses_chunk_group_states", "uses_chunk_group") + (() if walk else ("uses_state_walk",))
            with contextlib.ExitStack() as stack:
                for gate in gates:
                    stack.enter_context(patch.object(mamba2_scan, gate, never))
                stack.enter_context(patch.object(mamba2_scan, "walk_chunk_states", spy))
                runs[walk] = (_run(_fused, inputs, weights, geometry), _mixer_step(mixer, hidden, replayed))
            assert bool(walks) == (walk and blackwell), f"walk on={walk}: walks {len(walks)}"
        for (output, grads), (base_output, base_grads) in zip(runs[True], runs[False], strict=True):
            assert torch.equal(output, base_output), f"{batch}x{length}: the walk moved the output"
            for name, grad in grads.items():
                if name in _DECAY_REACHED:
                    moved = fro_rel_err(grad, base_grads[name])
                    log(f"  {batch}x{length}: d{name} moved {moved:.2e} by the walks")
                    assert moved <= 5e-3, f"{batch}x{length}: the walk moved d{name} by {moved:.2e}"
                else:
                    assert torch.equal(grad, base_grads[name]), f"{batch}x{length}: the walk moved d{name}"


@gpu_test_main(exact_world_size=1, prefix="mamba2_mixer")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for name, geometry in _GEOMETRIES.items():
        for batch, length in _SHAPES if name == "lightning" else ((2, 333),):
            record_check(
                checks,
                f"the_fused_mixer_matches_fp64_and_the_unfused_kernels[{name}-{batch}x{length}]",
                functools.partial(
                    test_the_fused_mixer_matches_fp64_and_the_unfused_kernels, device, geometry, batch, length
                ),
            )
    record_check(
        checks,
        "repeat_calls_are_identical[lightning-1x2048]",
        functools.partial(test_repeat_calls_are_identical, device, _GEOMETRIES["lightning"], 1, 2048),
    )
    record_check(
        checks,
        "the_mixer_takes_the_fused_path_where_it_applies",
        lambda: test_the_mixer_takes_the_fused_path_where_it_applies(device),
    )
    record_check(
        checks,
        "the_recompute_replays_the_scan_and_skips_the_projection",
        lambda: test_the_recompute_replays_the_scan_and_skips_the_projection(device),
    )
    record_check(
        checks, "the_state_walks_keep_the_mixer_bits", lambda: test_the_state_walks_keep_the_mixer_bits(device)
    )
    record_check(
        checks,
        "the_projection_gradient_takes_the_gate_rows_whole",
        lambda: test_the_projection_gradient_takes_the_gate_rows_whole(device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
