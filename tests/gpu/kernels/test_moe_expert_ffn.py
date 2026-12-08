#!/usr/bin/env python
"""The quack routed-expert FFN against fp64, output and every gradient, no further off than the eager bf16 loop, at
Lightning's widths and a small one with empty experts, on DeepEP's row-strided input; without its output the gradients
are the same, frozen banks take none, a routing never seen builds no launch plan and a replayed plan matches one built
at its shape bit for bit, each weight gradient's B operand keeps the bytes quack's ragged TMA load reads from its base,
at Lightning's width and a narrow one, and every kernel is compiled without programmatic dependent launch. The control
drops the routing-weight gradient the down projection's epilogue reduces. A sync-free receive of padding alone comes back
zero."""

import functools
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F

from halo.kernels import moe_expert_ffn
from halo.kernels.moe_expert_ffn import expert_ffn, supports_quack_expert_ffn, warm_expert_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 0
_TOP_K = 6
# (received rows, local experts, hidden, expert width, experts left empty): Lightning's widths at ~4 rows per slot of a
# 1k-token rank, and a small layout with a third of the experts empty.
_SHAPES = ((1500, 16, 2688, 1856, 0), (300, 12, 512, 384, 4))
# The kernel against fp64, over the eager bf16 loop against fp64; the floor covers results both get exactly.
_ERROR_RATIO_MAX = 1.5
_ERROR_FLOOR = 1e-6
_WIRE_PAD = 128


def _routing(rows, groups, empty, generator, device):
    """Each received row's local picks among ``groups`` experts, -1 elsewhere, as DeepEP's receive hands them over."""
    live = groups - empty
    picks = torch.rand(rows, _TOP_K, generator=generator, device=device).argsort(dim=1)[:, :_TOP_K]
    experts = torch.where(picks < live, picks, torch.full_like(picks, -1))
    experts[:, 0] = picks[:, 0] % live  # every received row has a local pick
    weights = torch.rand(rows, _TOP_K, generator=generator, device=device)
    counts = tuple(int((experts == e).sum()) for e in range(groups))
    return experts, weights, counts


def _eager(x, weights, experts, up_w, down_w):
    """The per-expert loop at the operands' dtype."""
    out = torch.zeros(x.shape[0], down_w.shape[-1], device=x.device, dtype=x.dtype)
    for e in range(up_w.shape[0]):
        rows, slot = torch.where(experts == e)
        if rows.numel():
            y = torch.square(F.relu(x[rows] @ up_w[e])) @ down_w[e]
            out = out.index_add(0, rows, y * weights[rows, slot, None].to(x.dtype))
    return out


def _kernel(x, weights, experts, up_w, down_w, counts, *, output_unused=False, out_width=None):
    sorted_token_idx, sorted_weights, _, offs, inv_map, _ = sort_routing_by_expert(
        experts, weights, up_w.shape[0], counts
    )
    return expert_ffn(
        x,
        sorted_weights,
        up_w,
        down_w,
        sorted_token_idx,
        offs,
        inv_map,
        "relu_sq",
        output_unused=output_unused,
        out_width=out_width,
    )


def _operands(shape, device):
    rows, groups, hidden, width, empty = shape
    generator = torch.Generator(device=device).manual_seed(_SEED + rows)
    experts, weights, counts = _routing(rows, groups, empty, generator, device)
    wire = torch.randn(rows, hidden + _WIRE_PAD, generator=generator, device=device)
    up_w = torch.randn(groups, hidden, width, generator=generator, device=device) / hidden**0.5
    down_w = torch.randn(groups, width, hidden, generator=generator, device=device) / width**0.5
    dout = torch.randn(rows, hidden, generator=generator, device=device, dtype=torch.float64)
    return wire, weights, experts, up_w, down_w, counts, dout


def _run(function, wire, weights, up_w, down_w, dout, dtype, hidden, *, trains_banks=True):
    """Output and gradients of ``function(x, weights, up_w, down_w)``, ``x`` a row-strided view of ``wire``."""
    wire = wire.detach().to(dtype)
    x = wire[:, :hidden].requires_grad_(True)
    w = weights.detach().clone().requires_grad_(True)  # the routing weights stay fp32, as DeepEP hands them over
    banks = [b.detach().to(dtype).requires_grad_(trains_banks) for b in (up_w, down_w)]
    out = function(x, w, *banks)
    out.backward(dout.to(out.dtype))
    return [out.detach(), x.grad, w.grad, *(b.grad for b in banks)]


def test_the_kernel_matches_fp64(device, shape) -> None:
    wire, weights, experts, up_w, down_w, counts, dout = _operands(shape, device)
    hidden = shape[2]
    eager = functools.partial(lambda x, w, u, d: _eager(x, w, experts, u, d))
    results = {
        "kernel": _run(
            lambda x, w, u, d: _kernel(x, w, experts, u, d, counts),
            wire,
            weights,
            up_w,
            down_w,
            dout,
            torch.bfloat16,
            hidden,
        ),
        "eager": _run(eager, wire, weights, up_w, down_w, dout, torch.bfloat16, hidden),
        "fp64": _run(eager, wire, weights.double(), up_w, down_w, dout, torch.float64, hidden),
    }
    assert results["kernel"][0].dtype == torch.bfloat16
    for index, name in enumerate(("out", "dx", "dweights", "dup", "ddown")):
        ours = fro_rel_err(results["kernel"][index], results["fp64"][index])
        eager_error = fro_rel_err(results["eager"][index], results["fp64"][index])
        log(f"  {name}: kernel {ours:.2e}, eager bf16 {eager_error:.2e}")
        assert ours <= max(_ERROR_RATIO_MAX * eager_error, _ERROR_FLOOR), f"{name}: {ours:.3e} vs {eager_error:.3e}"


def test_without_its_output_the_gradients_are_the_same(device, shape) -> None:
    wire, weights, experts, up_w, down_w, counts, dout = _operands(shape, device)
    computed, unused = (
        _run(
            lambda x, w, u, d, o=o: _kernel(x, w, experts, u, d, counts, output_unused=o),
            wire,
            weights,
            up_w,
            down_w,
            dout,
            torch.bfloat16,
            shape[2],
        )
        for o in (False, True)
    )
    for name, a, b in zip(("dx", "dweights", "dup", "ddown"), computed[1:], unused[1:], strict=True):
        assert torch.equal(a, b), f"{name} differs without the output: {fro_rel_err(b, a):.3e}"


def test_at_the_wire_width_the_rows_are_the_same(device, shape) -> None:
    """Laid at the wire width, the output and the received rows' gradient hold the same bits under views of the hidden
    width, the output's padding zero in its storage."""
    wire, weights, experts, up_w, down_w, counts, dout = _operands(shape, device)
    hidden = shape[2]
    plain, laid = (
        _run(
            lambda x, w, u, d, o=o: _kernel(x, w, experts, u, d, counts, out_width=o),
            wire,
            weights,
            up_w,
            down_w,
            dout,
            torch.bfloat16,
            hidden,
        )
        for o in (None, hidden + _WIRE_PAD)
    )
    assert laid[0].stride() == (hidden + _WIRE_PAD, 1)
    assert not laid[0].as_strided((laid[0].shape[0], hidden + _WIRE_PAD), (hidden + _WIRE_PAD, 1))[:, hidden:].any()
    for name, a, b in zip(("out", "dx", "dweights", "dup", "ddown"), plain, laid, strict=True):
        assert torch.equal(a, b), f"{name} moved at the wire width: {fro_rel_err(b, a):.3e}"


def test_a_receive_of_padding_alone_is_zero(device) -> None:
    """A sync-free receive whose device row count is zero (no token routed to this rank's experts): its worst-case slots
    all sort as padding behind group ends of zero, and the output and every gradient come back zero, the weight
    gradients written over memory the allocator last held as NaN rather than left as it was."""
    rows, groups, hidden, width = 1500, 16, 2688, 1856
    generator = torch.Generator(device=device).manual_seed(_SEED)
    experts = torch.randint(0, groups, (rows, _TOP_K), generator=generator, device=device)
    weights = torch.rand(rows, _TOP_K, generator=generator, device=device, requires_grad=True)
    x = torch.randn(rows, hidden, generator=generator, device=device).bfloat16().requires_grad_(True)
    up_w = (torch.randn(groups, hidden, width, generator=generator, device=device) / hidden**0.5).bfloat16()
    down_w = (torch.randn(groups, width, hidden, generator=generator, device=device) / width**0.5).bfloat16()
    up_w.requires_grad_(True)
    down_w.requires_grad_(True)
    valid_rows = torch.zeros(1, dtype=torch.int32, device=device)
    sorted_token_idx, sorted_weights, _, offs, inv_map, _ = sort_routing_by_expert(
        experts, weights, groups, None, valid_rows
    )
    assert sorted_token_idx.numel() == rows * _TOP_K and not offs.any()
    out = expert_ffn(x, sorted_weights, up_w, down_w, sorted_token_idx, offs, inv_map, "relu_sq")
    for like in (up_w, down_w):
        torch.full_like(like, float("nan"))  # freed at once: the gradient below takes this block
    out.backward(torch.randn(out.shape, generator=generator, device=device).to(out.dtype))
    for name, tensor in (("out", out), ("dx", x.grad), ("dweights", weights.grad), ("dup", up_w.grad)):
        assert tensor is not None and not tensor.isnan().any() and not tensor.any(), f"{name} is not zero"
    assert down_w.grad is not None and not down_w.grad.isnan().any() and not down_w.grad.any(), "ddown is not zero"


def test_frozen_banks_take_no_gradient(device, shape) -> None:
    wire, weights, experts, up_w, down_w, counts, dout = _operands(shape, device)
    run = functools.partial(
        _run,
        lambda x, w, u, d: _kernel(x, w, experts, u, d, counts),
        wire,
        weights,
        up_w,
        down_w,
        dout,
        torch.bfloat16,
        shape[2],
    )
    trained, frozen = run(), run(trains_banks=False)
    assert frozen[3] is None and frozen[4] is None, "a frozen bank got a gradient"
    for name, a, b in zip(("dx", "dweights"), trained[1:3], frozen[1:3], strict=True):
        assert torch.equal(a, b), f"{name} changed with the banks frozen"


def _quack_plan_counts() -> list[int]:
    """Sizes of quack's own per-shape plan caches the FFN's first call of each layout fills."""
    act, dact = moe_expert_ffn._epilogue_mods("relu_sq")
    caches = (sys.modules["quack.gemm"]._gemm_plan_cache, act._call_cache, act._plan_cache, dact._plan_cache)
    return [len(moe_expert_ffn._launch_plans), *map(len, caches)]


def _small_step(device, rows: int) -> list:
    wire, weights, experts, up_w, down_w, counts, dout = _operands((rows, 12, 512, 384, 0), device)
    return _run(
        lambda x, w, u, d: _kernel(x, w, experts, u, d, counts),
        wire,
        weights,
        up_w,
        down_w,
        dout,
        torch.bfloat16,
        512,
    )


def test_a_new_routing_builds_no_plan(device) -> None:
    """Every routing is a new operand shape; the launch plans of the first serve the rest, so no cache grows."""
    _small_step(device, 200)
    before = _quack_plan_counts()
    for rows in range(201, 206):
        _small_step(device, rows)
    assert _quack_plan_counts() == before, f"plans {before} -> {_quack_plan_counts()} over five new routings"


def test_a_replayed_plan_matches_one_built_at_its_shape(device) -> None:
    """The plans built at one routing's shapes, replayed at another's, give exactly what plans built there give."""
    _small_step(device, 300)
    replayed = _small_step(device, 333)
    with patch.dict(moe_expert_ffn._launch_plans, clear=True):
        built = _small_step(device, 333)
    for name, a, b in zip(("out", "dx", "dweights", "dup", "ddown"), replayed, built, strict=True):
        assert torch.equal(a, b), f"{name} differs replayed: {fro_rel_err(a, b):.3e}"


def test_weight_gradient_operands_keep_a_tail(device, width: int) -> None:
    """quack's ragged TMA load of a varlen-K GEMM's B reads up to ~127.5 KiB from its base, past a short operand's end:
    each B the backward hands it has that much allocated from its base, else one just before unmapped memory faults. One
    row per expert, the warm-up's layout, is the shortest."""
    stock = moe_expert_ffn._gemm
    reaches = []

    def gemm(a, b, out, config, **kwargs):
        if kwargs.get("cu_seqlens_k") is not None:
            reaches.append(b.untyped_storage().nbytes() - b.storage_offset() * b.element_size())
        return stock(a, b, out, config, **kwargs)

    with patch.object(moe_expert_ffn, "_gemm", gemm):
        warm_expert_ffn(16, 2688, width, _TOP_K, "relu_sq", device)
    assert len(reaches) == 4, f"{len(reaches)} weight-gradient GEMMs, not 4"
    assert min(reaches) >= moe_expert_ffn._RAGGED_TMA_REACH_BYTES, f"bytes from each B's base: {reaches}"


def test_the_kernels_launch_without_pdl(device) -> None:
    """quack's scheduler and A-index warps read cu_seqlens and A_idx before griddepcontrol_wait, and the FFN writes both
    right before its GEMMs: every plan holds a kernel compiled without programmatic dependent launch, the plain GEMMs'
    from the FFN's own compile and the epilogue GEMMs' from a plan quack keyed with the flag."""
    compile_without_pdl = moe_expert_ffn._compile_gemm_without_pdl()
    compiled = []

    def recorded(*args, **kwargs):
        compiled.append(compile_without_pdl(*args, **kwargs))
        return compiled[-1]

    with (
        patch.dict(moe_expert_ffn._launch_plans, clear=True),
        patch.object(moe_expert_ffn, "_compile_gemm_without_pdl", lambda: recorded),
    ):
        _small_step(device, 210)
        plans = dict(moe_expert_ffn._launch_plans)
    flagged = [
        plan
        for mod in moe_expert_ffn._epilogue_mods("relu_sq")
        for key, plan in mod._plan_cache.items()
        if moe_expert_ffn._WITHOUT_PDL in key
    ]
    assert {key[0] for key in plans} == {"gemm", "epilogue"}, f"plans {list(plans)}"
    for key, plan in plans.items():
        if key[0] == "gemm":
            assert any(plan.compiled_fn is kernel for kernel in compiled), f"{key[:4]}: a kernel compiled with PDL"
        else:
            assert any(plan.gemm_plan is flagged_plan for flagged_plan in flagged), f"{key[:3]}: a plan keyed with PDL"


def test_the_control_without_the_weight_gradient_fails(device, shape) -> None:
    """The routing-weight gradient is the reduce in the down projection's epilogue: dropping it must fail the check."""
    stock = moe_expert_ffn._epilogue_gemm

    def without_reduce(*args, **kwargs):
        return {name: torch.zeros_like(value) for name, value in stock(*args, **kwargs).items()}

    with patch.object(moe_expert_ffn, "_epilogue_gemm", without_reduce):
        try:
            test_the_kernel_matches_fp64(device, shape)
        except AssertionError:
            return
    raise AssertionError("the check passed with the routing-weight gradient dropped")


@gpu_test_main(exact_world_size=1, prefix="moe_expert_ffn")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    warm_expert_ffn(16, 2688, 1856, _TOP_K, "relu_sq", device)
    for shape in _SHAPES:
        tag = "x".join(map(str, shape[:4])) + f"-empty{shape[4]}"
        record_check(
            checks, f"the_kernel_matches_fp64[{tag}]", functools.partial(test_the_kernel_matches_fp64, device, shape)
        )
        record_check(
            checks,
            f"without_its_output_the_gradients_are_the_same[{tag}]",
            functools.partial(test_without_its_output_the_gradients_are_the_same, device, shape),
        )
        record_check(
            checks,
            f"at_the_wire_width_the_rows_are_the_same[{tag}]",
            functools.partial(test_at_the_wire_width_the_rows_are_the_same, device, shape),
        )
        record_check(
            checks,
            f"frozen_banks_take_no_gradient[{tag}]",
            functools.partial(test_frozen_banks_take_no_gradient, device, shape),
        )
    record_check(
        checks,
        "a_receive_of_padding_alone_is_zero",
        functools.partial(test_a_receive_of_padding_alone_is_zero, device),
    )
    record_check(checks, "a_new_routing_builds_no_plan", functools.partial(test_a_new_routing_builds_no_plan, device))
    record_check(
        checks,
        "a_replayed_plan_matches_one_built_at_its_shape",
        functools.partial(test_a_replayed_plan_matches_one_built_at_its_shape, device),
    )
    for width in (1856, 384):
        record_check(
            checks,
            f"weight_gradient_operands_keep_a_tail[width={width}]",
            functools.partial(test_weight_gradient_operands_keep_a_tail, device, width),
        )
    record_check(
        checks, "the_kernels_launch_without_pdl", functools.partial(test_the_kernels_launch_without_pdl, device)
    )
    record_check(
        checks,
        "the_control_without_the_weight_gradient_fails",
        functools.partial(test_the_control_without_the_weight_gradient_fails, device, _SHAPES[1]),
    )
    return {"checks": checks}


if __name__ == "__main__":
    if not supports_quack_expert_ffn(torch.device("cuda"), "relu_sq"):
        log("SKIP: the quack expert FFN pins configs for SM100/SM103 (B200, B300) only")
        sys.exit(0)
    run()
