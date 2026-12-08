#!/usr/bin/env python
"""The Triton Mamba-2 scan against an fp64 chunked reference: output, final state and every gradient, at Nemotron-H's
geometries, at states other than 128 on the Triton kernels, on ragged lengths, with and without an entering state, and
under decays whose prefix sums dwarf their segment sums; repeat calls bit-identical and finite; the per-head gradient
sums equal torch's sums bit for bit, one part of the last step's gradient as its sum; the load-time warm-up
compiling every kernel a short and a banded row take; the Nemotron-H dispatch taking the kernel for bf16 and the fp32
body for fp32; and a scoped checkpoint's recompute replaying the first pass's output to the same gradients; on
Blackwell each Gluon kernel against the Triton kernels it stands in for, the others held on one side, and the fused
backward's strict-sum intra sums against fp64 and against its direct sums."""

import contextlib
import functools
import os
from math import inf
from unittest.mock import patch

import torch
import triton
from torch.utils.checkpoint import checkpoint

from halo.kernels import mamba2_chunk_group, mamba2_scan, mamba2_state_walk, mamba2_time_step
from halo.kernels.mamba2_scan import mamba2_chunk_scan, supports_triton_chunk_scan, warm_mamba2_scan_kernels
from halo.models.families import nemotron_h
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.mamba2_reference import mamba2_scan_reference
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

# (heads, head_dim, groups, state): Lightning, then Super VL's sixteen heads per group.
_LIGHTNING = (64, 64, 8, 128)
_SUPER_VL = (128, 64, 8, 128)
# Head width 80, off a power of two, at four heads per group; head width 32, the state walk's narrowest slices.
_HEAD_DIM_80 = (32, 80, 4, 128)
_HEAD_DIM_32 = (32, 32, 4, 128)
# States the Triton kernels take and the group kernels, which take only state 128, do not: the narrowest, one under 128
# and the widest.
_OTHER_STATES = (16, 64, 256)
_GROUP_KERNELS = ("persistent_chunk_out", "group_dx_dcb", "group_dc_db")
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
# Adversarial time steps at A = -1, as (decay of each chunk's first step, the others' mean decay): the first step's
# input is zero, so it only resets the state. 2^24 and 2^30 put the running sum where an fp32 ulp is 2 and 128, so each
# later step is under half an ulp of it; 30 a step makes every earlier source a factor e^-30 smaller than the next.
# The time-step kernel's tables, the clamped steps first.
_DECAY_TABLES = (
    "dt",
    "cumsum",
    "to_end",
    "state_scale",
    "into_block",
    "out_of_block",
    "across_blocks",
    "within_block",
)
_DECAYS = {"burst24": (2.0**24, 0.5), "burst30": (2.0**30, 32.0), "strong": (30.0, 30.0)}
# Single steps inside a chunk, their inputs nonzero, at one A for every head: (A, {chunk step: its decay A·dt}). The
# 2^24 bursts zero every decay across them; -40 and -80 leave those decays tiny but above the exponential's underflow.
_STEEP = {
    "burst24-mid": (-1.0, {37: -(2.0**24), 101: -(2.0**24)}),
    "burst24-mid-A0.02": (-0.02, {64: -(2.0**24)}),
    "steep-A12": (-12.0, {50: -40.0, 90: -80.0}),
    "steep-A0.02": (-0.02, {50: -40.0, 90: -80.0}),
}
# The gradients whose decay sums read the entering states unrounded.
_DECAY_GRADIENTS = ("dt", "A", "dt_bias")
# The scan's gates of the Gluon kernels that read the walks' states: off, the Triton output, dx, dCB, dC and dB run.
_STATE_READERS = ("uses_chunk_group_states", "uses_chunk_group")


def _adversarial_steps(batch, length, heads, chunk, decays, generator, device):
    """Raw steps whose softplus is ``decays``' first-step decay at each chunk's start and its mean decay times
    U(0.5, 1.5) elsewhere, and the mask of the first steps."""
    first, mean = _DECAYS[decays]
    steps = mean * (0.5 + torch.rand(batch, length, heads, generator=generator, device=device))
    opens = (torch.arange(length, device=device) % chunk == 0)[None, :, None]
    steps = torch.where(opens, first, steps).double()
    return torch.where(steps > 20, steps, torch.log(torch.expm1(steps))), opens


def _inputs(
    batch, length, geometry, chunk, *, initial: bool, device, dtype=torch.bfloat16, bare=False, decays=None, steep=None
):
    heads, head_dim, groups, state = geometry
    generator = torch.Generator(device=device).manual_seed(_SEED + length)

    def randn(*shape, scale=1.0, dtype=dtype):
        return (torch.randn(*shape, generator=generator, device=device) * scale).to(dtype)

    # Decays from barely any over a row (state passing carries far) to most of one chunk's worth per step.
    a_log = torch.linspace(-4.0, 2.5, heads, device=device)
    inputs = {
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
    if decays is not None:
        dt, opens = _adversarial_steps(batch, length, heads, chunk, decays, generator, device)
        inputs.update(
            dt=dt.to(dtype),
            A=-torch.ones(heads, device=device),
            dt_bias=None,
            hidden_states=inputs["hidden_states"].masked_fill(opens[..., None], 0.0),
        )
    if steep is not None:
        rate, decays_at = _STEEP[steep]
        local = torch.arange(length, device=device)[None, :, None] % chunk
        dt = torch.nn.functional.softplus(inputs["dt"].double())
        for step, decay in decays_at.items():
            dt = torch.where(local == step, decay / rate, dt)
        raw = torch.where(dt > 20, dt, torch.log(torch.expm1(dt)))
        inputs.update(dt=raw.to(dtype), A=torch.full((heads,), rate, device=device), dt_bias=None)
    return inputs


def _strict(enabled=True):
    """The patch that takes the fused backward's intra-chunk sums by the strict-sum identity (or not)."""
    return (patch.object(mamba2_scan, "_STRICT_SUM", enabled),)


def _never(*arguments):
    return False


def _off(*gates):
    """Patches that turn the scan's ``gates`` off, so it takes the Triton kernels in place of the Gluon ones."""
    return [patch.object(mamba2_scan, gate, _never) for gate in gates]


@contextlib.contextmanager
def _patched(*contexts):
    with contextlib.ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context)
        yield


def _run(function, inputs, weights, final_weights, chunk, *, forward=(), backward=(), **options):
    """Output, final state and gradients of ``function``, with the patches ``forward`` around its forward and
    ``backward`` around its backward."""
    leaves = {name: value.detach().clone().requires_grad_(True) for name, value in inputs.items() if value is not None}
    arguments = {name: leaves.get(name) for name in inputs}
    with _patched(*forward):
        output, final = function(**arguments, chunk=chunk, **options)
    loss = (output.double() * weights).sum()
    if final_weights is not None:
        loss = loss + (final.double() * final_weights).sum()
    with _patched(*backward):
        loss.backward()
    return output.detach(), final.detach(), {name: leaf.grad for name, leaf in leaves.items()}


def _kernel(hidden_states, dt, A, B, C, D, dt_bias, initial_states, chunk, softplus=True, dt_limit=(0.0, inf)):
    return mamba2_chunk_scan(hidden_states, dt, A, B, C, chunk, D, dt_bias, initial_states, softplus, dt_limit)


def test_the_kernel_matches_fp64(
    device, geometry, batch, length, chunk, initial: bool, dtype=torch.bfloat16, bare=False, decays=None, steep=None,
    strict=False, **options,
) -> None:  # fmt: skip
    inputs = _inputs(
        batch, length, geometry, chunk, initial=initial, device=device, dtype=dtype, bare=bare, decays=decays,
        steep=steep,
    )  # fmt: skip
    generator = torch.Generator(device=device).manual_seed(_SEED + 1)
    weights = torch.randn(*inputs["hidden_states"].shape, generator=generator, device=device, dtype=torch.float64)
    final_weights = None
    if initial:
        final_weights = torch.randn(
            *inputs["initial_states"].shape, generator=generator, device=device, dtype=torch.float64
        )
    output, final, grads = _run(_kernel, inputs, weights, final_weights, chunk, backward=_strict(strict), **options)
    ref_output, ref_final, ref_grads = _run(mamba2_scan_reference, inputs, weights, final_weights, chunk, **options)
    assert output.dtype == inputs["hidden_states"].dtype and final.dtype == torch.float32
    errors = {"output": fro_rel_err(output, ref_output), "final": fro_rel_err(final, ref_final)}
    errors.update({f"d{name}": fro_rel_err(grads[name], ref_grads[name]) for name in ref_grads})
    log("  " + ", ".join(f"{name} {error:.2e}" for name, error in errors.items()))
    for name, error in errors.items():
        bound = _OUTPUT_TOL if name in ("output", "final") else _GRAD_TOL
        assert error <= bound, f"{name}: rel-L2 {error:.3e} > {bound}"


def test_repeat_calls_are_identical(device, geometry, batch, length, strict=False) -> None:
    """A race in a kernel shows as a call that differs from the first, or a NaN, as no kernel reads an atomic."""
    inputs = _inputs(batch, length, geometry, 128, initial=False, device=device)
    weights = torch.randn_like(inputs["hidden_states"], dtype=torch.float64)
    first_output, _, first_grads = _run(_kernel, inputs, weights, None, 128, backward=_strict(strict))
    assert first_output.isfinite().all() and all(grad.isfinite().all() for grad in first_grads.values())
    for _ in range(_REPEATS):
        output, _, grads = _run(_kernel, inputs, weights, None, 128, backward=_strict(strict))
        assert torch.equal(output, first_output), "the output changed between identical calls"
        for name, grad in grads.items():
            assert torch.equal(grad, first_grads[name]), f"d{name} changed between identical calls"


def _compiled_kernels(*modules) -> int:
    return sum(
        len(cache[0])
        for module in modules
        for value in vars(module).values()
        if isinstance(value, triton.runtime.JITFunction)
        for cache in value.device_caches.values()
    )


def test_the_warm_up_covers_every_band(device) -> None:
    """After the warm-up, rows under and over the dCB kernel's banding threshold, with and without an entering state,
    compile no kernel: a compile inside a step stalls every rank at its next collective."""
    heads, head_dim, groups, state = _LIGHTNING
    warm_mamba2_scan_kernels(device, torch.bfloat16, heads, head_dim, groups, state, 128)
    compiled = _compiled_kernels(mamba2_scan, mamba2_state_walk, mamba2_time_step)
    for batch, length in ((1, 1000), (1, 4096), (3, 2100)):
        for initial in (False, True):
            inputs = _inputs(batch, length, _LIGHTNING, 128, initial=initial, device=device)
            weights = torch.randn_like(inputs["hidden_states"], dtype=torch.float64)
            _run(_kernel, inputs, weights, torch.ones_like(inputs["initial_states"]) if initial else None, 128)
    assert _compiled_kernels(mamba2_scan, mamba2_state_walk, mamba2_time_step) == compiled, (
        "a step compiled a kernel the warm-up left out"
    )


def _refuse(name, *arguments, **options):
    raise AssertionError(f"took {name}")


def _walk_spy(walks):
    """Records each forward walk, which stores the entering states in the inputs' dtype."""
    stock = mamba2_scan.walk_chunk_states

    def spy(x, *arguments):
        states, final = stock(x, *arguments)
        assert states.dtype == x.dtype, f"the walk stored {states.dtype} states for {x.dtype} inputs"
        walks.append(True)
        return states, final

    return patch.object(mamba2_scan, "walk_chunk_states", spy)


def _walk_and_base(device, run):
    """``run()`` with the forward and gradient walks on and off, the Gluon kernels that read their states off in both:
    both results, the forward walk taken exactly when on, on SM100/SM103."""
    blackwell = torch.cuda.get_device_capability(device)[0] == 10
    results = {}
    for enabled in (True, False):
        walks = []
        with _patched(*_off(*_STATE_READERS, *(() if enabled else ("uses_state_walk",))), _walk_spy(walks)):
            results[enabled] = run()
        assert bool(walks) == (enabled and blackwell), f"walk on={enabled}: taken {bool(walks)}"
    return results[True], results[False]


def _assert_the_walks_kept(walked, base, reference_grads):
    """The output, final state and every gradient but :data:`_DECAY_GRADIENTS` of the walks' run equal the Triton
    kernels' bit for bit; those three stay within the fp64 tolerance of ``reference_grads()``."""
    (output, final, grads), (base_output, base_final, base_grads) = walked, base
    assert torch.equal(output, base_output) and torch.equal(final, base_final), "the walk moved the output"
    for name, grad in grads.items():
        if name not in _DECAY_GRADIENTS:
            assert torch.equal(grad, base_grads[name]), f"the walk moved d{name}"
    reference = reference_grads()
    for name in _DECAY_GRADIENTS:
        if name in grads:
            moved, error = fro_rel_err(grads[name], base_grads[name]), fro_rel_err(grads[name], reference[name])
            log(f"  d{name}: moved {moved:.2e} by the walks, {error:.2e} against fp64")
            assert error <= _GRAD_TOL, f"d{name}: rel-L2 {error:.3e} against fp64 > {_GRAD_TOL}"


def test_the_state_walks_keep_their_bits(
    device, geometry, batch, length, chunk, initial: bool, dtype=torch.bfloat16, decays=None
) -> None:
    """On SM100/SM103 the forward takes the state walk, which stores the entering states in the inputs' dtype, and the
    backward the gradient walk. Behind the Triton output, dx, dCB, dC and dB kernels the output, final state and x's,
    B's, C's, D's and the entering state's gradients equal those of the Triton chunk-state, state-passing and
    state-gradient kernels bit for bit, as each of their readers rounds the states to that dtype first; the time
    step's, A's and dt_bias's, whose decay sums read them unrounded, stay within the fp64 tolerance. Elsewhere the
    walks are never taken."""
    inputs = _inputs(batch, length, geometry, chunk, initial=initial, device=device, dtype=dtype, decays=decays)
    weights = torch.randn(*inputs["hidden_states"].shape, device=device, dtype=torch.float64)
    final_weights = torch.ones_like(inputs["initial_states"], dtype=torch.float64) if initial else None
    walked, base = _walk_and_base(device, lambda: _run(_kernel, inputs, weights, final_weights, chunk))
    _assert_the_walks_kept(walked, base, lambda: _run(mamba2_scan_reference, inputs, weights, final_weights, chunk)[2])


def test_other_states_take_the_triton_kernels(device, state: int) -> None:
    """A layer whose state is not 128 takes the Triton kernels, forward and backward, and matches fp64: the group
    kernels take only state 128."""
    with contextlib.ExitStack() as stack:
        for name in _GROUP_KERNELS:
            stack.enter_context(patch.object(mamba2_scan, name, functools.partial(_refuse, name)))
        test_the_kernel_matches_fp64(device, (32, 64, 4, state), 2, 333, 128, True)


def test_the_gradient_walk_keeps_its_bits(device, geometry, batch, length, chunk, initial: bool) -> None:
    """On SM100/SM103 the backward takes the gradient walk; behind the Triton output, dx, dCB, dC and dB kernels every
    gradient the state's gradient reaches unrounded (x, B, C, D, the entering state) equals that of the Triton
    entering-state and state-passing kernels bit for bit, and the time step's, A's and dt_bias's, which also take the
    per-slice sums of ``cs_last``'s gradient in another order, within 1e-4: the time step's gradient nearly cancels
    for some output weights, which turns a last-bit difference into up to 5e-5 rel L2."""
    inputs = _inputs(batch, length, geometry, chunk, initial=initial, device=device)
    weights = torch.randn(*inputs["hidden_states"].shape, device=device, dtype=torch.float64)
    final_weights = torch.ones_like(inputs["initial_states"], dtype=torch.float64) if initial else None
    blackwell = torch.cuda.get_device_capability(device)[0] == 10
    stock = mamba2_scan.walk_state_gradients
    runs = {}
    for enabled in (True, False):
        walks = []

        def spy(*arguments):
            walks.append(True)
            return stock(*arguments)

        gates = _STATE_READERS if enabled else (*_STATE_READERS, "uses_state_walk")
        backward = (*_off(*gates), patch.object(mamba2_scan, "walk_state_gradients", spy))
        runs[enabled] = _run(
            _kernel, inputs, weights, final_weights, chunk, forward=_off(*_STATE_READERS), backward=backward
        )
        assert bool(walks) == (enabled and blackwell), f"gradient walk on={enabled}: taken {bool(walks)}"
    (output, final, grads), (base_output, base_final, base_grads) = runs[True], runs[False]
    assert torch.equal(output, base_output) and torch.equal(final, base_final)
    for name, grad in grads.items():
        if name in _DECAY_GRADIENTS:
            assert fro_rel_err(grad, base_grads[name]) <= 1e-4, f"d{name}: {fro_rel_err(grad, base_grads[name]):.2e}"
        else:
            assert torch.equal(grad, base_grads[name]), f"the gradient walk moved d{name}"


def test_the_group_backward_keeps_its_bits(
    device, geometry, batch, length, initial: bool, dtype=torch.bfloat16
) -> None:
    """On SM100/SM103 the backward takes the Gluon dC/dB kernel, which also takes each chunk's ``cs_last`` gradient
    through the state passing, exp(cs_last)·Σ dS∘H, so the gradient walk skips it. x's, D's and the entering state's
    gradients, which it does not reach, are bit-identical to those of the Triton dC and dB kernels behind the walk's
    sums; B's, C's, the time step's, A's and dt_bias's within 5e-3, as the Gluon kernel scales each head's dy and x
    rows in the inputs' dtype before their MMAs so the head sums accumulate in tensor memory, where the Triton kernels
    scale each head's fp32 product, and reads the state gradient in that dtype for the decay's."""
    inputs = _inputs(batch, length, geometry, 128, initial=initial, device=device, dtype=dtype)
    weights = torch.randn(*inputs["hidden_states"].shape, device=device, dtype=torch.float64)
    final_weights = torch.ones_like(inputs["initial_states"], dtype=torch.float64) if initial else None
    blackwell = torch.cuda.get_device_capability(device)[0] == 10
    stock, stock_walk = mamba2_scan.group_dc_db, mamba2_scan.walk_state_gradients
    runs = {}
    for enabled in (True, False):
        calls, walk_decays = [], []

        def spy(*arguments):
            calls.append(True)
            return stock(*arguments)

        def walk_spy(*arguments):
            walk_decays.append(arguments[-1])
            return stock_walk(*arguments)

        backward = (
            *(() if enabled else _off("uses_chunk_group_states")),
            patch.object(mamba2_scan, "group_dc_db", spy),
            patch.object(mamba2_scan, "walk_state_gradients", walk_spy),
        )
        runs[enabled] = _run(_kernel, inputs, weights, final_weights, 128, backward=backward)
        assert bool(calls) == (enabled and blackwell), f"group backward on={enabled}: taken {bool(calls)}"
        assert walk_decays == ([not enabled] if blackwell else []), f"on={enabled}: the walk took {walk_decays}"
    (output, final, grads), (base_output, base_final, base_grads) = runs[True], runs[False]
    assert torch.equal(output, base_output) and torch.equal(final, base_final)
    bounds = {"B": 5e-3, "C": 5e-3, "dt": 5e-3, "A": 5e-3, "dt_bias": 5e-3}
    for name, grad in grads.items():
        if name in bounds:
            error = fro_rel_err(grad, base_grads[name])
            log(f"  d{name} vs the Triton kernels: {error:.2e}")
            assert error <= bounds[name], f"d{name}: {error:.2e} > {bounds[name]}"
        else:
            assert torch.equal(grad, base_grads[name]), f"the group backward moved d{name}"


def test_the_fused_backward_keeps_its_gradients(
    device, geometry, batch, length, initial: bool, dtype=torch.bfloat16
) -> None:
    """On SM100/SM103 the backward takes the fused persistent dx and dCB kernel, which computes C·Bᵀ itself: the
    entering state's gradient, which neither reaches, equals that of the Triton dx and dCB kernels bit for bit, and
    the others agree within the bounds below, as the fused kernel scales dx's chunk-state term by the decay to the
    chunk's end after its MMA where the Triton dx kernel rounds the scaled B to bf16 first; B's and C's, which take
    dCB from another kernel, within the 5e-3 the Gluon dC/dB kernel keeps against the Triton kernels."""
    inputs = _inputs(batch, length, geometry, 128, initial=initial, device=device, dtype=dtype)
    weights = torch.randn(*inputs["hidden_states"].shape, device=device, dtype=torch.float64)
    final_weights = torch.ones_like(inputs["initial_states"], dtype=torch.float64) if initial else None
    blackwell = torch.cuda.get_device_capability(device)[0] == 10
    stock = mamba2_scan.group_dx_dcb
    runs = {}
    for enabled in (True, False):
        calls = []

        def spy(*arguments):
            calls.append(True)
            return stock(*arguments)

        gates = () if enabled else ("uses_chunk_group",)
        with patch.object(mamba2_scan, "group_dx_dcb", spy):
            runs[enabled] = _run(
                _kernel, inputs, weights, final_weights, 128, forward=_off(*gates), backward=_off(*gates)
            )
        assert bool(calls) == (enabled and blackwell), f"fused backward on={enabled}: taken {bool(calls)}"
    (output, final, grads), (base_output, base_final, base_grads) = runs[True], runs[False]
    assert torch.equal(output, base_output) and torch.equal(final, base_final)
    bounds = {"hidden_states": 5e-3, "B": 5e-3, "C": 5e-3, "D": 1e-5, "dt": 5e-3, "A": 5e-3, "dt_bias": 5e-3}
    errors = {}
    for name, grad in grads.items():
        if name in bounds:
            errors[name] = fro_rel_err(grad, base_grads[name])
        else:
            assert torch.equal(grad, base_grads[name]), f"the fused backward moved d{name}"
    log("  fused vs the Triton kernels: " + ", ".join(f"d{name} {error:.2e}" for name, error in errors.items()))
    for name, error in errors.items():
        assert error <= bounds[name], f"d{name}: {error:.2e} > {bounds[name]}"


def test_the_fused_backward_takes_any_grid(device, strict=False) -> None:
    """The fused backward's persistent programs give the same bits however many of them share the tiles: one program
    walking every tile, a few wrapping each barrier's phase many times, or one per SM. A missed wait between its warp
    roles, or a ring slot reused early, shows as a difference between grids."""
    if torch.cuda.get_device_capability(device)[0] != 10:
        return
    inputs = _inputs(2, 700, _LIGHTNING, 128, initial=True, device=device)
    weights = torch.randn(*inputs["hidden_states"].shape, device=device, dtype=torch.float64)
    final_weights = torch.ones_like(inputs["initial_states"], dtype=torch.float64)
    runs = []
    for programs in (1, 3, 7, torch.cuda.get_device_properties(device).multi_processor_count):
        with patch.object(mamba2_chunk_group, "multiprocessor_count", lambda _, programs=programs: programs):
            runs.append(_run(_kernel, inputs, weights, final_weights, 128, backward=_strict(strict)))
    (_, _, first), *rest = runs
    for _, _, grads in rest:
        for name, grad in grads.items():
            assert torch.equal(grad, first[name]), f"d{name} depends on the fused backward's grid"


def test_the_strict_sums_keep_the_direct_sums(
    device, geometry, batch, length, initial: bool, dtype=torch.bfloat16
) -> None:
    """Under ``HALO_MAMBA2_STRICT_SUM`` the fused backward takes each step's intra-chunk ``d(A·dt)`` by the strict-sum
    identity: the output, the final state and D's and the entering state's gradients equal the direct sums' bit for
    bit; x's moves by its diagonal term, added in fp32 where W held it in bf16, B's and C's by dCB's products taken in
    another order, and the time step's, A's and dt_bias's, whose sums the identity takes off the bf16 W the dx MMA
    reads, by at most the bounds below."""
    inputs = _inputs(batch, length, geometry, 128, initial=initial, device=device, dtype=dtype)
    weights = torch.randn(*inputs["hidden_states"].shape, device=device, dtype=torch.float64)
    final_weights = torch.ones_like(inputs["initial_states"], dtype=torch.float64) if initial else None
    blackwell = torch.cuda.get_device_capability(device)[0] == 10
    stock = mamba2_scan.group_dx_dcb
    runs = {}
    for strict in (True, False):
        taken = []

        def spy(*arguments):
            taken.append(arguments[-1])
            return stock(*arguments)

        backward = (*_strict(strict), patch.object(mamba2_scan, "group_dx_dcb", spy))
        runs[strict] = _run(_kernel, inputs, weights, final_weights, 128, backward=backward)
        assert taken == ([strict] if blackwell else []), f"strict={strict}: the fused backward took {taken}"
    (output, final, grads), (base_output, base_final, base_grads) = runs[True], runs[False]
    assert torch.equal(output, base_output) and torch.equal(final, base_final)
    bounds = {"hidden_states": 5e-3, "B": 5e-3, "C": 5e-3, "dt": 1e-2, "A": 1e-2, "dt_bias": 1e-2}
    errors = {}
    for name, grad in grads.items():
        if name in bounds:
            errors[name] = fro_rel_err(grad, base_grads[name])
        else:
            assert torch.equal(grad, base_grads[name]), f"the strict sums moved d{name}"
    log("  strict vs direct sums: " + ", ".join(f"d{name} {error:.2e}" for name, error in errors.items()))
    for name, error in errors.items():
        assert error <= bounds[name], f"d{name}: {error:.2e} > {bounds[name]}"


def test_the_group_forward_keeps_its_output(
    device, geometry, batch, length, initial: bool, dtype=torch.bfloat16
) -> None:
    """On SM100/SM103 the forward takes the persistent Gluon output kernel, and its output equals the Triton output
    kernel's within 1e-4 rel L2: both round fp32 sums to the inputs' dtype, accumulated in another order, so a few
    elements land one step apart. The final state and every gradient, which it does not reach, are bit-identical; any
    number of persistent programs, one walking every tile, a few wrapping each barrier's phase many times, or one per
    SM, gives the same bits."""
    inputs = _inputs(batch, length, geometry, 128, initial=initial, device=device, dtype=dtype)
    weights = torch.randn(*inputs["hidden_states"].shape, device=device, dtype=torch.float64)
    final_weights = torch.ones_like(inputs["initial_states"], dtype=torch.float64) if initial else None
    blackwell = torch.cuda.get_device_capability(device)[0] == 10
    stock = mamba2_scan.persistent_chunk_out
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    runs = []
    for enabled, programs in ((False, sms), (True, sms), (True, 1), (True, 3)):
        calls = []

        def spy(*arguments):
            calls.append(True)
            return stock(*arguments)

        with (
            patch.object(mamba2_chunk_group, "multiprocessor_count", lambda _, programs=programs: programs),
            patch.object(mamba2_scan, "persistent_chunk_out", spy),
        ):
            gates = () if enabled else _off("uses_chunk_group_states")
            runs.append(_run(_kernel, inputs, weights, final_weights, 128, forward=gates))
        assert bool(calls) == (enabled and blackwell), f"group forward on={enabled}: taken {bool(calls)}"
    (base_output, base_final, base_grads), (output, final, grads), *rest = runs
    error = fro_rel_err(output, base_output)
    log(f"  output vs the Triton output kernel: {error:.2e}")
    assert error <= 1e-4, f"output: {error:.2e}"
    assert torch.equal(final, base_final), "the group forward moved the final state"
    for name, grad in grads.items():
        assert torch.equal(grad, base_grads[name]), f"the group forward moved d{name}"
    for other_output, other_final, other_grads in rest:
        assert torch.equal(other_output, output) and torch.equal(other_final, final), "the program count moved them"
        for name, grad in other_grads.items():
            assert torch.equal(grad, grads[name]), f"the program count moved d{name}"


def test_the_gluon_time_step_matches_the_triton_kernel(
    device, geometry, batch, length, initial: bool, dtype=torch.bfloat16, bare=False, decays=None, **options
) -> None:
    """On SM100/SM103 the time-step forward takes the Gluon kernel: its clamped steps equal the Triton kernel's bit for
    bit, and every decay table, summed in another order, within a few units in the last place (the exponentials are
    at most 1, so 1e-6 absolute; the prefix sums and the state scale 2e-6 of their size, or of 1 below it). A
    last-place change in a factor flips a few of the bf16 output's roundings: the output stays within 1e-4 rel L2 of
    the Triton kernel's, and every gradient within 5e-4 (the time step's and dt_bias's, sums over every step that
    nearly cancel, move the most, up to 1.5e-4)."""
    inputs = _inputs(
        batch, length, geometry, 128, initial=initial, device=device, dtype=dtype, bare=bare, decays=decays
    )
    weights = torch.randn(*inputs["hidden_states"].shape, device=device, dtype=torch.float64)
    final_weights = torch.ones_like(inputs["initial_states"], dtype=torch.float64) if initial else None
    takes = torch.cuda.get_device_capability(device)[0] == 10 and geometry[0] % 8 == 0
    softplus, dt_limit = options.get("softplus", True), options.get("dt_limit", (0.0, inf))
    x, dt, A, B, C = (inputs[name] for name in ("hidden_states", "dt", "A", "B", "C"))
    D, dt_bias = inputs["D"], inputs["dt_bias"]
    stock = mamba2_scan.store_time_step_tables
    runs, tables = [], []
    for enabled in (False, True):
        calls = []

        def spy(*arguments):
            calls.append(True)
            return stock(*arguments)

        with _patched(
            *(() if enabled else _off("uses_gluon_time_step")),
            patch.object(mamba2_scan, "store_time_step_tables", spy),
        ):
            runs.append(_run(_kernel, inputs, weights, final_weights, 128, **options))
            saved = mamba2_scan.chunk_scan_forward(
                x, dt, A, B, C, None if D is None else D.float(), None if dt_bias is None else dt_bias.float(),
                None, 128, softplus, dt_limit, None, discards_saved=True,
            )[2]  # fmt: skip
        tables.append({name: getattr(saved, name) for name in _DECAY_TABLES})
        assert bool(calls) == (enabled and takes), f"Gluon time step on={enabled}: taken {bool(calls)}"
    (base_output, base_final, base_grads), (output, final, grads) = runs
    base_tables, gluon_tables = tables
    assert torch.equal(gluon_tables["dt"], base_tables["dt"]), "the Gluon time step moved the clamped steps"
    for name in _DECAY_TABLES[1:]:
        gluon, base = gluon_tables[name], base_tables[name]
        assert torch.equal(torch.isfinite(gluon), torch.isfinite(base)), f"{name}: non-finite entries moved"
        relative = name in ("cumsum", "state_scale")
        scale = base.abs().clamp_min(1.0) if relative else torch.ones_like(base)
        moved = ((gluon - base).abs() / scale).nan_to_num().max().item()
        bound = 2e-6 if relative else 1e-6
        log(f"Gluon time step: {name} moved {moved:.2e}")
        assert moved <= bound, f"{name}: the Gluon time step moved it by {moved:.2e} > {bound}"
    for name, gluon, base in (("output", output, base_output), ("final", final, base_final)):
        moved = fro_rel_err(gluon, base)
        log(f"Gluon time step: {name} moved {moved:.2e} rel L2")
        assert moved <= 1e-4, f"{name}: {moved:.2e}"
    for name, grad in grads.items():
        moved = fro_rel_err(grad, base_grads[name])
        log(f"Gluon time step: d{name} moved {moved:.2e} rel L2")
        assert moved <= 5e-4, f"d{name}: {moved:.2e}"


def test_the_state_walk_reads_any_layout(device) -> None:
    """x with a gap between heads and B on an unaligned base, which TMA cannot read as they are, still take the walk
    (on copies), to the Triton kernels' bits."""
    inputs = _inputs(1, 700, _LIGHTNING, 128, initial=False, device=device)
    x, B = inputs["hidden_states"], inputs["B"]
    gapped = torch.zeros(*x.shape[:3], x.shape[3] + 16, device=device, dtype=x.dtype)
    gapped[..., : x.shape[3]] = x
    flat = torch.zeros(B.numel() + 1, device=device, dtype=B.dtype)
    flat[1:] = B.flatten()
    inputs.update(hidden_states=gapped[..., : x.shape[3]], B=flat[1:].view(B.shape))
    assert inputs["hidden_states"].stride(2) != x.shape[3] and inputs["B"].data_ptr() % 16
    weights = torch.randn(*x.shape, device=device, dtype=torch.float64)
    walked, base = _walk_and_base(device, lambda: _run(_kernel, inputs, weights, None, 128))
    _assert_the_walks_kept(walked, base, lambda: _run(mamba2_scan_reference, inputs, weights, None, 128)[2])


def test_the_state_walk_keeps_each_row_to_itself(device) -> None:
    """Infinities and NaNs in a row's x and B leave the row before it alone: its output and final state stay finite and
    equal the Triton kernels', though its last chunk ends inside the next row's first chunk."""
    inputs = _inputs(2, 200, _LIGHTNING, 128, initial=False, device=device)
    inputs["hidden_states"][1, :8] = float("inf")
    inputs["B"][1, 8:16] = float("nan")

    def forward():
        with torch.no_grad():
            return _kernel(**inputs, chunk=128)

    (output, final), (base_output, base_final) = _walk_and_base(device, forward)
    assert output[0].isfinite().all() and final[0].isfinite().all(), "the next row's non-finite values leaked in"
    assert torch.equal(output[0], base_output[0]) and torch.equal(final[0], base_final[0])


def test_the_state_walk_takes_no_empty_rows(device) -> None:
    """An empty batch or row takes the Triton kernels, which an empty batch returns empty from."""
    heads, head_dim, groups, state = _LIGHTNING
    for batch, length in ((0, 300), (2, 0)):
        x = torch.zeros(batch, length, heads, head_dim, device=device, dtype=torch.bfloat16)
        B = torch.zeros(batch, length, groups, state, device=device, dtype=torch.bfloat16)
        assert not mamba2_state_walk.uses_state_walk(x, B), f"{batch}x{length} took the walk"
    inputs = _inputs(1, 300, _LIGHTNING, 128, initial=False, device=device)
    empty = {name: value[:0] if value is not None and value.dim() > 1 else value for name, value in inputs.items()}
    output, final = _kernel(**empty, chunk=128)
    assert output.shape == (0, 300, heads, head_dim) and final.shape == (0, heads, head_dim, state)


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
    plain checkpoint's and the uncheckpointed layer's bit for bit. Each first pass, under no_grad, says its saved state
    is discarded; each recompute and the uncheckpointed pass keep it. C·Bᵀ runs only where a kernel will read it: on
    SM100/SM103 the group forward and the fused backward compute their own."""
    inputs = _inputs(2, 700, _LIGHTNING, 128, initial=False, device=device)
    fixed = {"A": inputs["A"], "D": inputs["D"], "dt_bias": inputs["dt_bias"]}
    options = {"chunk_size": 128, "dt_softplus": True, "dt_limit": (0.0, float("inf")), "return_final_states": False}
    weights = torch.randn_like(inputs["hidden_states"], dtype=torch.float32)
    blackwell = torch.cuda.get_device_capability(device)[0] == 10
    calls = []
    stock = nemotron_h.mamba2_chunk_scan
    cb_kernel = mamba2_scan._cb_fwd_kernel

    class CountedLaunch:
        def __getitem__(self, grid):
            calls[-1][2] += 1
            return cb_kernel[grid]

    def spy(*arguments, output=None, discards_saved):
        calls.append([output is not None, discards_saved, 0])
        return stock(*arguments, output=output, discards_saved=discards_saved)

    def layer(hidden_states, dt, B, C):
        return nemotron_h._document_chunk_scan(hidden_states, dt, B=B, C=C, initial_states=None, **fixed, **options)

    def uncheckpointed(function, *arguments):
        return function(*arguments)

    results = []
    for wrap in (uncheckpointed, functools.partial(checkpoint, use_reentrant=True)):
        for scoped in (False, True):
            if wrap is uncheckpointed and scoped:
                continue
            leaves = [inputs[key].detach().clone().requires_grad_(True) for key in ("hidden_states", "dt", "B", "C")]
            with (
                patch.object(nemotron_h, "mamba2_chunk_scan", spy),
                patch.object(mamba2_scan, "_cb_fwd_kernel", CountedLaunch()),
            ):
                output = (scoped_checkpoint_func(wrap) if scoped else wrap)(layer, *leaves)
                (output.float() * weights).sum().backward()
            results.append((output.detach(), [leaf.grad for leaf in leaves]))
    # C·Bᵀ runs where the Triton output, dx or dCB kernel will read it.
    passes = [(False, False), (False, True), (False, False), (False, True), (True, False)]
    expected = [
        [replayed, discards, int((not replayed and not blackwell) or not (discards or blackwell))]
        for replayed, discards in passes
    ]
    assert calls == expected, f"(replayed, discards saved, C·Bᵀ launches) per call: {calls}"
    (base, base_grads), *checkpointed = results
    for output, grads in checkpointed:
        assert torch.equal(output, base)
        for name, ours, theirs in zip(("hidden_states", "dt", "B", "C"), grads, base_grads, strict=True):
            assert torch.equal(ours, theirs), f"d{name} moved under the checkpoint"


def test_a_backward_through_a_discarding_pass_raises(device) -> None:
    """On SM100/SM103 with the Triton dx and dCB kernels (the scan's ``uses_chunk_group`` off), a pass that says its
    saved state is discarded keeps no C·Bᵀ, so a backward through it refuses to run instead of reading what was never
    computed."""
    if torch.cuda.get_device_capability(device)[0] != 10:
        return
    inputs = _inputs(1, 300, _LIGHTNING, 128, initial=False, device=device)
    x = inputs["hidden_states"].detach().clone().requires_grad_(True)
    with _patched(*_off("uses_chunk_group")):
        output, _ = mamba2_chunk_scan(
            x, inputs["dt"], inputs["A"], inputs["B"], inputs["C"], 128, inputs["D"], inputs["dt_bias"], None, True,
            discards_saved=True,
        )  # fmt: skip
        try:
            output.float().sum().backward()
        except RuntimeError as error:
            assert "discards_saved=True" in str(error), str(error)
        else:
            raise AssertionError("a backward through a discarding pass ran")


# Rows of the per-head sums: one row of 8 to 256 chunks and batch-max rows of 32x8 to 6x64, under and over torch's
# split across warps and past its split across blocks.
_HEAD_SUM_ROWS = (1, 2, 7, 8, 16, 32, 64, 127, 128, 256, 320, 352, 384, 1000, 2047, 2048, 4096)


def _same_bits(first: torch.Tensor, second: torch.Tensor) -> bool:
    return first.dtype == second.dtype and torch.equal(first.view(torch.uint8), second.view(torch.uint8))


def _sum_parts(*shape, generator, device):
    """Parts of wide range, with a head of -0s, a head holding a few -0s and a head whose later rows cancel its first."""
    parts = torch.randn(*shape, generator=generator, device=device)
    parts *= 10.0 ** torch.randint(-6, 7, shape, generator=generator, device=device)
    rows = parts.view(-1, shape[-1])
    rows[:, 0] = -0.0
    rows[::3, 1] = -0.0
    half = rows.shape[0] // 2
    rows[half : 2 * half, 2] = -rows[:half, 2]
    return parts


def test_the_head_sums_keep_torchs_bits(device) -> None:
    """The per-head gradients of A, D and dt_bias, summed from their parts in one launch, equal torch's CUDA sums and
    casts bit for bit at every score shape's rows, at 32, 64 and 128 heads, in bf16, fp16 and fp32, from the group
    backward's parts and the Triton dx kernel's row tiles."""
    generator = torch.Generator(device=device).manual_seed(_SEED)
    for heads in (64, 32, 128):
        for rows in _HEAD_SUM_ROWS:
            for dtype, row_tiles in ((torch.bfloat16, 1), (torch.float16, 1), (torch.float32, 2)):
                da, dbias = (_sum_parts(1, rows, heads, generator=generator, device=device) for _ in range(2))
                dd = _sum_parts(1, rows, row_tiles, heads, generator=generator, device=device)
                parameter = torch.zeros(heads, device=device, dtype=dtype)
                got = mamba2_scan._head_gradients(da, dd, dbias, parameter, parameter, parameter)
                want = (da.sum((0, 1)).to(dtype), dd.sum((0, 1, 2)).to(dtype), dbias.sum((0, 1)).to(dtype))
                for name, value, expected in zip(("dA", "dD", "ddt_bias"), got, want, strict=True):
                    assert _same_bits(value, expected), (name, heads, rows, dtype, row_tiles)
    da = _sum_parts(6, 64, 64, generator=generator, device=device)
    got = mamba2_scan._head_gradients(da, None, da, torch.zeros(64, device=device), None, None)
    assert _same_bits(got[0], da.sum((0, 1))) and got[1] is None and got[2] is None


def test_one_part_of_the_last_steps_gradient_is_its_own_sum(device) -> None:
    """The time-step backward reads one part of the last step's gradient per chunk as it reads torch's sum of it, bit for
    bit, where the part is -0, +0 or not and every other term of its chunk is -0 or +0."""
    batch, heads, chunks, chunk = 2, 64, 3, 128
    padded = chunks * chunk
    length = padded - 77
    generator = torch.Generator(device=device).manual_seed(_SEED)
    fp32 = {"device": device, "dtype": torch.float32}
    signed_zeros = torch.where(torch.rand(batch, heads, padded, generator=generator, device=device) < 0.5, 0.0, -0.0)
    tables = [signed_zeros.clone() for _ in range(3)]
    dintra = signed_zeros.expand(4, -1, -1, -1).contiguous()
    dt = torch.rand(batch, heads, padded, generator=generator, **fp32)
    dlast = torch.randn(batch, heads, chunks, 1, generator=generator, **fp32)
    dlast[:, ::3] = -0.0
    dlast[:, 1::3] = 0.0
    dt_raw = torch.randn(batch, length, heads, generator=generator, device=device).to(torch.bfloat16)
    dt_bias = torch.randn(heads, generator=generator, device=device).to(torch.bfloat16)
    a_log = torch.linspace(-4.0, 2.5, heads, device=device).to(torch.bfloat16)
    outputs = []
    for last in (dlast, dlast.sum(-1)):
        ddt_raw = torch.empty_like(dt_raw)
        da, dbias = torch.empty(batch, chunks, heads, **fp32), torch.empty(batch, chunks, heads, **fp32)
        mamba2_scan._time_step_bwd_kernel[(chunks, batch, heads // 16)](
            dt_raw, dt_bias, a_log, dt, *tables, dintra, last, ddt_raw, da, dbias, length, chunks, heads,
            dt_raw.stride(1), ddt_raw.stride(1), 0.0, inf, HAS_BIAS=True, SOFTPLUS=True, LOG_A=True, CHUNK=chunk,
            BLOCK_H=16, ROW_TILES=4, TILE_ROWS=chunk // 4, STRICT=False, num_warps=4,
        )  # fmt: skip
        outputs.append((ddt_raw, da, dbias))
    for name, part, summed in zip(("ddt", "dA parts", "dt_bias parts"), *outputs, strict=True):
        assert _same_bits(part, summed), name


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
    for decays in _DECAYS:
        for strict in (False, True):
            record_check(
                checks,
                f"the_kernel_matches_fp64[lightning-{decays}-2x1000{'-strict' * strict}]",
                functools.partial(
                    test_the_kernel_matches_fp64, device, _LIGHTNING, 2, 1000, 128, False, decays=decays, strict=strict
                ),
            )
    for steep in _STEEP:
        for strict in (False, True):
            record_check(
                checks,
                f"the_kernel_matches_fp64[lightning-{steep}-2x1000{'-strict' * strict}]",
                functools.partial(
                    test_the_kernel_matches_fp64, device, _LIGHTNING, 2, 1000, 128, False, steep=steep, strict=strict
                ),
            )
    for name, geometry, batch, length, initial in (
        ("lightning", _LIGHTNING, 3, 517, True),
        ("super_vl", _SUPER_VL, 2, 700, False),
    ):
        record_check(
            checks,
            f"the_kernel_matches_fp64[{name}-{batch}x{length}-initial={initial}-strict]",
            functools.partial(
                test_the_kernel_matches_fp64, device, geometry, batch, length, 128, initial, strict=True
            ),
        )
    walk_cases = (
        ("lightning", _LIGHTNING, 1, 1000, 128, False, torch.bfloat16, None),
        ("lightning", _LIGHTNING, 3, 517, 128, False, torch.bfloat16, None),
        ("lightning", _LIGHTNING, 3, 517, 128, True, torch.bfloat16, None),
        ("lightning", _LIGHTNING, 1, 4096, 128, True, torch.bfloat16, None),
        ("lightning", _LIGHTNING, 2, 1000, 128, False, torch.bfloat16, None),
        ("lightning", _LIGHTNING, 2, 1000, 128, True, torch.bfloat16, None),
        ("lightning", _LIGHTNING, 1, 300, 64, False, torch.bfloat16, None),
        ("lightning-fp16", _LIGHTNING, 3, 517, 128, True, torch.float16, None),
        ("super_vl", _SUPER_VL, 2, 700, 128, False, torch.bfloat16, None),
        ("head_dim32", _HEAD_DIM_32, 2, 517, 128, True, torch.bfloat16, None),
        ("head_dim32-fp16", _HEAD_DIM_32, 2, 517, 128, True, torch.float16, None),
        *((f"lightning-{decays}", _LIGHTNING, 2, 1000, 128, False, torch.bfloat16, decays) for decays in _DECAYS),
    )
    for name, geometry, batch, length, chunk, initial, dtype, decays in walk_cases:
        record_check(
            checks,
            f"the_state_walks_keep_their_bits[{name}-{batch}x{length}-chunk{chunk}-initial={initial}]",
            functools.partial(
                test_the_state_walks_keep_their_bits, device, geometry, batch, length, chunk, initial, dtype, decays
            ),
        )
    for name, geometry, batch, length, chunk, initial in (
        ("lightning", _LIGHTNING, 1, 1000, 128, False),
        ("lightning", _LIGHTNING, 3, 517, 128, True),
        ("lightning", _LIGHTNING, 1, 300, 64, False),
        ("super_vl", _SUPER_VL, 2, 700, 128, False),
        ("head_dim32", _HEAD_DIM_32, 2, 517, 128, True),
    ):
        record_check(
            checks,
            f"the_gradient_walk_keeps_its_bits[{name}-{batch}x{length}-chunk{chunk}-initial={initial}]",
            functools.partial(test_the_gradient_walk_keeps_its_bits, device, geometry, batch, length, chunk, initial),
        )
    for name, geometry, batch, length, initial, dtype in (
        ("lightning", _LIGHTNING, 1, 1000, False, torch.bfloat16),
        ("lightning", _LIGHTNING, 3, 517, True, torch.bfloat16),
        ("super_vl", _SUPER_VL, 2, 700, False, torch.bfloat16),
        ("head_dim32", _HEAD_DIM_32, 2, 517, True, torch.bfloat16),
        ("head_dim32-fp16", _HEAD_DIM_32, 2, 517, True, torch.float16),
    ):
        record_check(
            checks,
            f"the_group_backward_keeps_its_bits[{name}-{batch}x{length}-initial={initial}]",
            functools.partial(test_the_group_backward_keeps_its_bits, device, geometry, batch, length, initial, dtype),
        )
    fused_cases = (
        ("lightning", _LIGHTNING, 1, 1000, False, torch.bfloat16),
        ("lightning", _LIGHTNING, 3, 517, True, torch.bfloat16),
        ("super_vl", _SUPER_VL, 2, 700, False, torch.bfloat16),
        ("head_dim32-fp16", _HEAD_DIM_32, 2, 517, True, torch.float16),
    )
    for name, geometry, batch, length, initial, dtype in fused_cases:
        record_check(
            checks,
            f"the_fused_backward_keeps_its_gradients[{name}-{batch}x{length}-initial={initial}]",
            functools.partial(
                test_the_fused_backward_keeps_its_gradients, device, geometry, batch, length, initial, dtype
            ),
        )
    record_check(checks, "the_fused_backward_takes_any_grid", lambda: test_the_fused_backward_takes_any_grid(device))
    record_check(
        checks,
        "the_fused_backward_takes_any_grid[strict]",
        lambda: test_the_fused_backward_takes_any_grid(device, strict=True),
    )
    for name, geometry, batch, length, initial, dtype in fused_cases:
        record_check(
            checks,
            f"the_strict_sums_keep_the_direct_sums[{name}-{batch}x{length}-initial={initial}]",
            functools.partial(
                test_the_strict_sums_keep_the_direct_sums, device, geometry, batch, length, initial, dtype
            ),
        )
    for state in _OTHER_STATES:
        record_check(
            checks,
            f"other_states_take_the_triton_kernels[state{state}]",
            functools.partial(test_other_states_take_the_triton_kernels, device, state),
        )
    persistent_cases = (
        ("lightning", _LIGHTNING, 1, 1000, False, torch.bfloat16),
        ("lightning", _LIGHTNING, 3, 517, True, torch.bfloat16),
        ("super_vl", _SUPER_VL, 2, 700, False, torch.bfloat16),
        ("head_dim32-fp16", _HEAD_DIM_32, 2, 517, True, torch.float16),
    )
    for name, geometry, batch, length, initial, dtype in persistent_cases:
        record_check(
            checks,
            f"the_group_forward_keeps_its_output[{name}-{batch}x{length}-initial={initial}]",
            functools.partial(
                test_the_group_forward_keeps_its_output, device, geometry, batch, length, initial, dtype
            ),
        )
    time_step_cases = (
        ("lightning", _LIGHTNING, 1, 1000, False, {}),
        ("lightning", _LIGHTNING, 3, 517, True, {}),
        ("super_vl", _SUPER_VL, 2, 700, False, {}),
        ("head_dim32-fp16-bare", _HEAD_DIM_32, 2, 333, True, _BARE),
        *((f"lightning-{decays}", _LIGHTNING, 2, 1000, False, {"decays": decays}) for decays in _DECAYS),
    )
    for name, geometry, batch, length, initial, options in time_step_cases:
        record_check(
            checks,
            f"the_gluon_time_step_matches_the_triton_kernel[{name}-{batch}x{length}-initial={initial}]",
            functools.partial(
                test_the_gluon_time_step_matches_the_triton_kernel, device, geometry, batch, length, initial, **options
            ),
        )
    record_check(checks, "the_state_walk_reads_any_layout", lambda: test_the_state_walk_reads_any_layout(device))
    record_check(
        checks, "the_state_walk_keeps_each_row_to_itself", lambda: test_the_state_walk_keeps_each_row_to_itself(device)
    )
    record_check(checks, "the_state_walk_takes_no_empty_rows", lambda: test_the_state_walk_takes_no_empty_rows(device))
    for strict in (False, True):
        record_check(
            checks,
            f"repeat_calls_are_identical[lightning-1x2048{'-strict' * strict}]",
            functools.partial(test_repeat_calls_are_identical, device, _LIGHTNING, 1, 2048, strict),
        )
    record_check(checks, "the_head_sums_keep_torchs_bits", lambda: test_the_head_sums_keep_torchs_bits(device))
    record_check(
        checks,
        "one_part_of_the_last_steps_gradient_is_its_own_sum",
        lambda: test_one_part_of_the_last_steps_gradient_is_its_own_sum(device),
    )
    record_check(checks, "the_warm_up_covers_every_band", lambda: test_the_warm_up_covers_every_band(device))
    record_check(checks, "the_family_dispatch", lambda: test_the_family_dispatch(device))
    record_check(
        checks, "the_recompute_replays_the_first_pass", lambda: test_the_recompute_replays_the_first_pass(device)
    )
    record_check(
        checks,
        "a_backward_through_a_discarding_pass_raises",
        lambda: test_a_backward_through_a_discarding_pass_raises(device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
