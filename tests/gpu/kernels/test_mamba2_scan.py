#!/usr/bin/env python
"""The Triton Mamba-2 scan against an fp64 chunked reference: output, final state and every gradient, at Nemotron-H's
geometries and on ragged lengths, with and without an entering state; repeat calls bit-identical and finite; the
Nemotron-H dispatch taking the kernel for bf16 and the fp32 body for fp32; and a scoped checkpoint's recompute
replaying the first pass's output to the same gradients."""

import functools
import os
from math import inf
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.kernels.mamba2_scan import mamba2_chunk_scan, supports_triton_chunk_scan
from halo.models.families import nemotron_h
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

# (heads, head_dim, groups, state): Lightning, then Super VL's sixteen heads per group.
_LIGHTNING = (64, 64, 8, 128)
_SUPER_VL = (128, 64, 8, 128)
# Head width 80, off a power of two, at four heads per group.
_HEAD_DIM_80 = (32, 80, 4, 128)
# The paths Nemotron-H does not take: fp16, no D, no dt_bias, raw time steps clamped on both sides.
_BARE = {"dtype": torch.float16, "bare": True, "softplus": False, "dt_limit": (0.01, 0.5)}
# (batch, length, chunk): inside one chunk, on and off chunk edges, several rows, a row of chunks, chunk 64.
_SHAPES = ((1, 64, 128), (1, 128, 128), (1, 129, 128), (3, 517, 128), (2, 1000, 128), (1, 4096, 128), (1, 300, 64))
# Rel-L2 against fp64 of the bf16 kernel, whose dots round their operands to bf16: about 4x what it measures, and far
# under what a wrong decay or a dropped term costs (order 1).
_OUTPUT_TOL = 1.5e-2
_GRAD_TOL = 3e-2
_REPEATS = 50
_SEED = 0


def _inputs(batch, length, geometry, chunk, *, initial: bool, device, dtype=torch.bfloat16, bare=False):
    heads, head_dim, groups, state = geometry
    generator = torch.Generator(device=device).manual_seed(_SEED + length)

    def randn(*shape, scale=1.0, dtype=dtype):
        return (torch.randn(*shape, generator=generator, device=device) * scale).to(dtype)

    # Decays from barely any over a row (state passing carries far) to most of one chunk's worth per step.
    a_log = torch.linspace(-4.0, 2.5, heads, device=device)
    return {
        "hidden_states": randn(batch, length, heads, head_dim),
        # Raw steps around the clamp's two bounds when nothing softplusses them.
        "dt": randn(batch, length, heads, scale=0.3) + 0.2 if bare else randn(batch, length, heads, scale=2.0) - 2.0,
        "A": -torch.exp(a_log),
        "B": randn(batch, length, groups, state, scale=0.3),
        "C": randn(batch, length, groups, state, scale=0.3),
        "D": None if bare else randn(heads),
        "dt_bias": None if bare else randn(heads, scale=0.5),
        "initial_states": randn(batch, heads, head_dim, state, scale=0.5, dtype=torch.float32) if initial else None,
    }


def _reference(hidden_states, dt, A, B, C, D, dt_bias, initial_states, chunk, softplus=True, dt_limit=(0.0, inf)):
    """fp64: the quadratic form within each chunk and the state recurrence across chunks, B and C per head."""
    x, dt, A, B, C = (t.double() for t in (hidden_states, dt, A, B, C))
    batch, length, heads, head_dim = x.shape
    per_group = heads // B.shape[2]
    B, C = B.repeat_interleave(per_group, 2), C.repeat_interleave(per_group, 2)
    dt = dt if dt_bias is None else dt + dt_bias.double()
    dt = (F.softplus(dt) if softplus else dt).clamp(*dt_limit)
    state = x.new_zeros(batch, heads, head_dim, B.shape[-1]) if initial_states is None else initial_states.double()
    outputs = []
    for start in range(0, length, chunk):
        rows = slice(start, start + chunk)
        cumsum = (dt[:, rows] * A).cumsum(1)
        size = cumsum.shape[1]
        causal = torch.ones(size, size, dtype=torch.bool, device=x.device).tril()
        gaps = (cumsum[:, :, None] - cumsum[:, None]).masked_fill(~causal[None, :, :, None], float("-inf"))
        scores = torch.einsum("bthn,bshn->btsh", C[:, rows], B[:, rows]) * gaps.exp()
        xdt = x[:, rows] * dt[:, rows, :, None]
        y = torch.einsum("btsh,bshp->bthp", scores, xdt)
        y = y + torch.einsum("bthn,bhpn->bthp", C[:, rows], state) * cumsum.exp()[..., None]
        outputs.append(y if D is None else y + D.double()[:, None] * x[:, rows])
        tail = (cumsum[:, -1:] - cumsum).exp()
        state = state * cumsum[:, -1].exp()[..., None, None] + torch.einsum(
            "bshn,bshp->bhpn", B[:, rows] * tail[..., None], xdt
        )
    return torch.cat(outputs, 1), state


def _run(function, inputs, weights, final_weights, chunk, **options):
    leaves = {name: value.detach().clone().requires_grad_(True) for name, value in inputs.items() if value is not None}
    arguments = {name: leaves.get(name) for name in inputs}
    output, final = function(**arguments, chunk=chunk, **options)
    loss = (output.double() * weights).sum()
    if final_weights is not None:
        loss = loss + (final.double() * final_weights).sum()
    loss.backward()
    return output.detach(), final.detach(), {name: leaf.grad for name, leaf in leaves.items()}


def _kernel(hidden_states, dt, A, B, C, D, dt_bias, initial_states, chunk, softplus=True, dt_limit=(0.0, inf)):
    return mamba2_chunk_scan(hidden_states, dt, A, B, C, chunk, D, dt_bias, initial_states, softplus, dt_limit)


def test_the_kernel_matches_fp64(
    device, geometry, batch, length, chunk, initial: bool, dtype=torch.bfloat16, bare=False, **options
) -> None:
    inputs = _inputs(batch, length, geometry, chunk, initial=initial, device=device, dtype=dtype, bare=bare)
    generator = torch.Generator(device=device).manual_seed(_SEED + 1)
    weights = torch.randn(*inputs["hidden_states"].shape, generator=generator, device=device, dtype=torch.float64)
    final_weights = None
    if initial:
        final_weights = torch.randn(
            *inputs["initial_states"].shape, generator=generator, device=device, dtype=torch.float64
        )
    output, final, grads = _run(_kernel, inputs, weights, final_weights, chunk, **options)
    ref_output, ref_final, ref_grads = _run(_reference, inputs, weights, final_weights, chunk, **options)
    assert output.dtype == inputs["hidden_states"].dtype and final.dtype == torch.float32
    errors = {"output": fro_rel_err(output, ref_output), "final": fro_rel_err(final, ref_final)}
    errors.update({f"d{name}": fro_rel_err(grads[name], ref_grads[name]) for name in ref_grads})
    log("  " + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
    for name, error in errors.items():
        bound = _OUTPUT_TOL if name in ("output", "final") else _GRAD_TOL
        assert error <= bound, f"{name}: rel-L2 {error:.3e} > {bound}"


def test_repeat_calls_are_identical(device, geometry, batch, length) -> None:
    """A race in a kernel shows as a call that differs from the first, or a NaN, as no kernel reads an atomic."""
    inputs = _inputs(batch, length, geometry, 128, initial=False, device=device)
    weights = torch.randn_like(inputs["hidden_states"], dtype=torch.float64)
    first_output, _, first_grads = _run(_kernel, inputs, weights, None, 128)
    assert first_output.isfinite().all() and all(grad.isfinite().all() for grad in first_grads.values())
    for _ in range(_REPEATS):
        output, _, grads = _run(_kernel, inputs, weights, None, 128)
        assert torch.equal(output, first_output), "the output changed between identical calls"
        for name, grad in grads.items():
            assert torch.equal(grad, first_grads[name]), f"d{name} changed between identical calls"


def test_the_family_dispatch(device) -> None:
    """bf16 takes the kernel and returns bf16; fp32 keeps the fp32 body; the knob off keeps it for bf16 too."""
    inputs = _inputs(1, 256, _LIGHTNING, 128, initial=False, device=device)
    arguments = {key: value for key, value in inputs.items() if key != "initial_states"}
    options = {"chunk_size": 128, "dt_softplus": True, "dt_limit": (0.0, float("inf")), "return_final_states": False}
    assert supports_triton_chunk_scan(arguments["hidden_states"], arguments["B"], 128)
    assert nemotron_h._document_chunk_scan(**arguments, initial_states=None, **options).dtype == torch.bfloat16
    fp32 = {key: value.float() for key, value in arguments.items()}
    assert nemotron_h._document_chunk_scan(**fp32, initial_states=None, **options).dtype == torch.float32
    with patch.dict(os.environ, {"HALO_MAMBA2_KERNELS": "0"}):
        out = nemotron_h._document_chunk_scan(**arguments, initial_states=None, **options)
    assert out.dtype == torch.float32, "the knob off still took the kernel"


def test_the_recompute_replays_the_first_pass(device) -> None:
    """Under a scoped reentrant checkpoint the recompute takes the first pass's output, and every gradient equals the
    plain checkpoint's bit for bit."""
    inputs = _inputs(2, 700, _LIGHTNING, 128, initial=False, device=device)
    fixed = {"A": inputs["A"], "D": inputs["D"], "dt_bias": inputs["dt_bias"]}
    options = {"chunk_size": 128, "dt_softplus": True, "dt_limit": (0.0, float("inf")), "return_final_states": False}
    weights = torch.randn_like(inputs["hidden_states"], dtype=torch.float32)
    replayed = []
    stock = nemotron_h.mamba2_chunk_scan

    def spy(*arguments, output=None):
        replayed.append(output is not None)
        return stock(*arguments, output=output)

    def layer(hidden_states, dt, B, C):
        return nemotron_h._document_chunk_scan(hidden_states, dt, B=B, C=C, initial_states=None, **fixed, **options)

    results = []
    for wrap in (lambda function: function, scoped_checkpoint_func):
        leaves = [inputs[key].detach().clone().requires_grad_(True) for key in ("hidden_states", "dt", "B", "C")]
        with patch.object(nemotron_h, "mamba2_chunk_scan", spy):
            output = wrap(functools.partial(checkpoint, use_reentrant=True))(layer, *leaves)
            (output.float() * weights).sum().backward()
        results.append((output.detach(), [leaf.grad for leaf in leaves]))
    assert replayed == [False, False, False, True], f"replayed per call: {replayed}"
    (plain, plain_grads), (replay, replay_grads) = results
    assert torch.equal(plain, replay)
    for name, ours, theirs in zip(("hidden_states", "dt", "B", "C"), replay_grads, plain_grads, strict=True):
        assert torch.equal(ours, theirs), f"d{name} moved under the replay"


@gpu_test_main(exact_world_size=1, prefix="mamba2_scan")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for batch, length, chunk in _SHAPES:
        for initial in (False, True):
            record_check(
                checks,
                f"the_kernel_matches_fp64[lightning-{batch}x{length}-chunk{chunk}-initial={initial}]",
                functools.partial(test_the_kernel_matches_fp64, device, _LIGHTNING, batch, length, chunk, initial),
            )
    record_check(
        checks,
        "the_kernel_matches_fp64[super_vl-2x700]",
        functools.partial(test_the_kernel_matches_fp64, device, _SUPER_VL, 2, 700, 128, False),
    )
    record_check(
        checks,
        "the_kernel_matches_fp64[head_dim80-fp16-bare-2x333-initial=True]",
        functools.partial(test_the_kernel_matches_fp64, device, _HEAD_DIM_80, 2, 333, 128, True, **_BARE),
    )
    record_check(
        checks,
        "repeat_calls_are_identical[lightning-1x2048]",
        functools.partial(test_repeat_calls_are_identical, device, _LIGHTNING, 1, 2048),
    )
    record_check(checks, "the_family_dispatch", lambda: test_the_family_dispatch(device))
    record_check(
        checks, "the_recompute_replays_the_first_pass", lambda: test_the_recompute_replays_the_first_pass(device)
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
