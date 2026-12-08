#!/usr/bin/env python
"""The quack routed-expert FFN, run back to back many times on one routing, writes the same bits every time: output,
input gradient, routing-weight gradient and both weight gradients, on bf16 and on MXFP8, at Lightning's widths and the
received rows of a 1k-, 8k- and 49k-token rank at ep8 (top-6 of 128, 16 local experts), with one routing skewed onto
a few experts so the dynamic tile scheduler's last wave is ragged. Between runs the freed blocks are refilled with NaN,
so a tile a run leaves unwritten shows as a changed fingerprint instead of the last run's bits. The runs queue without
a host sync in between; each writes a fingerprint per result into its own row, compared at the end. The control
perturbs one element of a reference result and must change its fingerprint."""

import sys

import torch

from halo.kernels.moe_expert_ffn import expert_ffn, supports_quack_expert_ffn, warm_expert_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_SEED = 0
_TOP_K = 6
_GROUPS, _HIDDEN, _WIDTH = 16, 2688, 1856
_WIRE_PAD = 128
# Back-to-back runs per case: the scheduler's tile order varies run to run, so many runs give a skipped tile chances.
_REPEATS = 100
# (label, received rows, skewed): a rank's received rows at ep8 top-6 are about 8 x tokens x (1 - (7/8)^6), 0.55 x
# 8 x tokens: 1k-, 8k- and 49k-token ranks; the skewed routing sends most slots to four experts.
_CASES = (("1k", 4_514, False), ("8k", 36_110, False), ("49k", 216_700, False), ("8k-skewed", 36_110, True))


def _routing(rows: int, skewed: bool, generator: torch.Generator, device: torch.device):
    """Each received row's local picks among the 16 local experts, -1 for picks on other ranks, as DeepEP hands them
    over; at least one local pick per row. Skewed draws most picks from experts 0-3."""
    scores = torch.rand(rows, _GROUPS, generator=generator, device=device)
    if skewed:
        scores[:, :4] += 1.0
    picks = scores.argsort(dim=1, descending=True)[:, :_TOP_K]
    local = torch.rand(rows, _TOP_K, generator=generator, device=device) < 0.125
    local[:, 0] = True
    experts = torch.where(local, picks, torch.full_like(picks, -1))
    weights = torch.rand(rows, _TOP_K, generator=generator, device=device)
    counts = tuple(int((experts == e).sum()) for e in range(_GROUPS))
    return experts, weights, counts


def _operands(rows: int, skewed: bool, device: torch.device):
    generator = torch.Generator(device=device).manual_seed(_SEED + rows + int(skewed))
    experts, weights, counts = _routing(rows, skewed, generator, device)
    wire = torch.randn(rows, _HIDDEN + _WIRE_PAD, generator=generator, device=device).to(torch.bfloat16)
    up_w = (torch.randn(_GROUPS, _HIDDEN, _WIDTH, generator=generator, device=device) / _HIDDEN**0.5).bfloat16()
    down_w = (torch.randn(_GROUPS, _WIDTH, _HIDDEN, generator=generator, device=device) / _WIDTH**0.5).bfloat16()
    dout = torch.randn(rows, _HIDDEN, generator=generator, device=device).to(torch.bfloat16)
    sort = sort_routing_by_expert(experts, weights, _GROUPS, counts)
    return wire, up_w, down_w, dout, sort


def _step(wire, up_w, down_w, dout, sort, *, mxfp8: bool) -> list[torch.Tensor]:
    """Output, input gradient, routing-weight gradient and the two weight gradients of one forward and backward."""
    sorted_token_idx, sorted_weights, _, offs, inv_map, _ = sort
    x = wire[:, :_HIDDEN].detach().requires_grad_(True)
    w = sorted_weights.detach().clone().requires_grad_(True)
    up, down = up_w.detach().requires_grad_(True), down_w.detach().requires_grad_(True)
    out = expert_ffn(x, w, up, down, sorted_token_idx, offs, inv_map, "relu_sq", mxfp8=mxfp8)
    out.backward(dout)
    return [out.detach(), x.grad, w.grad, up.grad, down.grad]


def _fingerprint(t: torch.Tensor) -> torch.Tensor:
    """Three int64 sums over ``t``'s bits: the total, the row sums weighted by row and the column sums weighted by
    column. Equal bits give equal triples; a changed element (NaN included) or two swapped ones change them. On the
    device, with no host read and no int64 copy of ``t``."""
    bits = t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)
    bits = bits.view(bits.shape[0], -1) if bits.dim() > 1 else bits.view(1, -1)
    rows, cols = bits.sum(dim=1, dtype=torch.int64), bits.sum(dim=0, dtype=torch.int64)
    row_index = torch.arange(1, rows.numel() + 1, device=t.device, dtype=torch.int64)
    col_index = torch.arange(1, cols.numel() + 1, device=t.device, dtype=torch.int64)
    return torch.stack((rows.sum(), (rows * row_index).sum(), (cols * col_index).sum()))


def _poison(results: list[torch.Tensor]) -> None:
    """Take blocks of the results' sizes from the allocator and fill them with NaN, then free them, so the next run's
    outputs most likely land on NaN rather than on the last run's bits."""
    junk = [torch.full_like(r, float("nan")) for r in results]
    del junk


def test_back_to_back_runs_write_the_same_bits(device: torch.device, rows: int, skewed: bool, mxfp8: bool) -> None:
    wire, up_w, down_w, dout, sort = _operands(rows, skewed, device)
    reference = _step(wire, up_w, down_w, dout, sort, mxfp8=mxfp8)
    ref_prints = torch.stack([_fingerprint(r) for r in reference])
    prints = torch.empty((_REPEATS, *ref_prints.shape), device=device, dtype=torch.int64)
    results = reference
    for i in range(_REPEATS):
        _poison(results)
        results = _step(wire, up_w, down_w, dout, sort, mxfp8=mxfp8)
        prints[i] = torch.stack([_fingerprint(r) for r in results])
    names = ("output", "input gradient", "routing-weight gradient", "up weight gradient", "down weight gradient")
    differing = (prints != ref_prints).any(dim=-1)  # [repeats, results]
    bad = differing.nonzero().tolist()
    if bad:
        runs = sorted({run for run, _ in bad})
        which = sorted({names[k] for _, k in bad})
        raise AssertionError(
            f"{len(runs)} of {_REPEATS} runs wrote other bits ({', '.join(which)}); first run {runs[0]}"
        )
    for name, ref, last in zip(names, reference, results, strict=True):
        assert torch.equal(ref, last), f"the last run's {name} differs from the first's"


def test_the_fingerprint_sees_one_changed_element(device: torch.device) -> None:
    wire, up_w, down_w, dout, sort = _operands(_CASES[0][1], False, device)
    reference = _step(wire, up_w, down_w, dout, sort, mxfp8=False)
    for r in reference:
        changed = r.clone()
        changed.view(-1)[changed.numel() // 2] = float("nan")
        assert not torch.equal(_fingerprint(changed), _fingerprint(r)), "a NaN element left the fingerprint unchanged"


@gpu_test_main(exact_world_size=1, prefix="moe_expert_ffn_repeat")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    warm_expert_ffn(_GROUPS, _HIDDEN, _WIDTH, _TOP_K, "relu_sq", device, mxfp8=True)
    for label, rows, skewed in _CASES:
        for mxfp8 in (False, True):
            name = f"back_to_back_runs_write_the_same_bits[{label}-{'mxfp8' if mxfp8 else 'bf16'}]"
            record_check(checks, name, lambda: test_back_to_back_runs_write_the_same_bits(device, rows, skewed, mxfp8))
    record_check(
        checks,
        "the_fingerprint_sees_one_changed_element",
        lambda: test_the_fingerprint_sees_one_changed_element(device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    if not supports_quack_expert_ffn(torch.device("cuda"), "relu_sq"):
        log("SKIP: the quack expert FFN pins configs for SM100/SM103 (B200, B300) only")
        sys.exit(0)
    run()
