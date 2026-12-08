#!/usr/bin/env python
"""FSDP2's reduce-scatter copy-in as one Triton pass against ``torch._chunk_cat`` on one GPU, bit for bit: a Lightning
decoder unit's spine gradients (13 layers, bf16, into an fp32 input of 8 rows), its embedding, and lengths off the
chunk count. Both are timed on the unit, the step's largest copy-in at short shapes. Forty copy-ins queued behind a long
kernel, each with its own table, all match torch: the pinned ring takes a slot more for each copy still queued rather
than rewriting it, and grows no more once the stream drains."""

import torch

from halo.kernels import pinned_staging
from halo.kernels.chunk_cat import chunk_cat_into
from tests.common.harness import gpu_test_main, record_check

RANKS = 8
HIDDEN = 2688
# One Lightning Mamba layer's FSDP2 parameters: in_proj, out_proj, conv weight and bias, A_log, D, dt_bias, the gated
# norm and the block norm; an attention layer's q, k, v, o and norm.
MAMBA = [(10304, HIDDEN), (HIDDEN, 4096), (6144, 1, 4), (6144,), (64,), (64,), (64,), (4096,), (HIDDEN,)]
ATTENTION = [(4096, HIDDEN), (256, HIDDEN), (256, HIDDEN), (HIDDEN, 4096), (HIDDEN,)]
UNIT = 6 * MAMBA + 1 * ATTENTION + 6 * [(HIDDEN,)]
# About 50 ms of a B200's clock: far longer than forty copy-ins take to issue, so every one of them stays queued.
DELAY_CYCLES = 100_000_000
QUEUED = 40


def _gradients(shapes: list[tuple[int, ...]]) -> list[torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(0)
    return [torch.randn(shape, generator=generator, device="cuda").to(torch.bfloat16) for shape in shapes]


def _row(tensors: list[torch.Tensor]) -> int:
    return sum(-(-t.size(0) // RANKS) * (t.numel() // t.size(0)) for t in tensors)


def _same_as_torch(shapes: list[tuple[int, ...]]) -> None:
    tensors = _gradients(shapes)
    want = torch.empty(RANKS, _row(tensors), device="cuda")
    torch._chunk_cat(tensors, 0, RANKS, out=want)
    got = torch.full_like(want, float("nan"))
    assert chunk_cat_into(tensors, RANKS, got), "the one-pass copy-in refused the list"
    assert torch.equal(got, want), "the one-pass copy-in left torch's values"


def _queued_copy_ins_keep_their_tables() -> None:
    lists = [_gradients([(10 + i, 3), (4 + i,), (5000 - i,)]) for i in range(QUEUED)]
    wants = []
    for tensors in lists:
        wants.append(torch.empty(RANKS, _row(tensors), device="cuda"))
        torch._chunk_cat(tensors, 0, RANKS, out=wants[-1])
    gots = [torch.full_like(want, float("nan")) for want in wants]
    torch.cuda.synchronize()
    torch.cuda._sleep(DELAY_CYCLES)
    for tensors, got in zip(lists, gots, strict=True):
        assert chunk_cat_into(tensors, RANKS, got), "the one-pass copy-in refused the list"
    # Three tensors: a table of 5 rows, a column capacity of 4.
    slots = len(pinned_staging._pinned_rings[(torch.int64, 5, 4)][0])
    torch.cuda.synchronize()
    assert all(torch.equal(got, want) for got, want in zip(gots, wants, strict=True)), (
        "a queued copy-in read a reused table"
    )
    assert slots >= QUEUED, f"{slots} slots held {QUEUED} queued copies: one was rewritten"
    for tensors, got in zip(lists, gots, strict=True):
        chunk_cat_into(tensors, RANKS, got)
    torch.cuda.synchronize()
    assert len(pinned_staging._pinned_rings[(torch.int64, 5, 4)][0]) == slots, "the ring grew with nothing queued"


def _bench_unit(metrics: dict) -> None:
    tensors = _gradients(UNIT)
    out = torch.empty(RANKS, _row(tensors), device="cuda")
    for name, run in (
        ("kernel", lambda: chunk_cat_into(tensors, RANKS, out)),
        ("torch", lambda: torch._chunk_cat(tensors, 0, RANKS, out=out)),
    ):
        run()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            run()
        end.record()
        torch.cuda.synchronize()
        metrics[f"unit_ms_{name}"] = start.elapsed_time(end) / 20
    moved = sum(t.numel() for t in tensors) * 2 + out.numel() * 4
    metrics["unit_tb_per_s_kernel"] = moved / metrics["unit_ms_kernel"] / 1e9


@gpu_test_main(exact_world_size=1, prefix="chunk_cat", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "a_decoder_unit_matches_torch", lambda: _same_as_torch(UNIT))
    record_check(checks, "the_embedding_matches_torch", lambda: _same_as_torch([(131072, HIDDEN)]))
    record_check(checks, "padded_lengths_match_torch", lambda: _same_as_torch([(10, 3), (4,), (5000,), (24, 5, 2)]))
    record_check(checks, "queued_copy_ins_keep_their_tables", _queued_copy_ins_keep_their_tables)
    _bench_unit(metrics)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
