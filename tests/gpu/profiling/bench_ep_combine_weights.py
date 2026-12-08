#!/usr/bin/env python
"""Forward-combine time of a DeepEP V2 arena with the received rows' top-k weights shipped back (as DeepEP's API
offers) against without them (what the elastic backend sends), at the wire shape of a shipped family, and whether the
combined rows match bit for bit. No model: random routing over the whole EP group, one dispatch, then the two combines
timed alternately, inside one NVLink domain. Exits 1 where the combined rows differ."""

import argparse
import statistics
import sys

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep.backends import (
    _configure_deepep_env,
    _ElasticArena,
    deep_ep,
    free_all_ep_buffers,
)
from halo.distributed.expert_parallel.deepep.capacity import ep_dispatch_capacity, padded_wire_hidden
from halo.distributed.expert_parallel.deepep.settings import DEEPEP_COMBINE_NUM_SMS, DEEPEP_NUM_QPS
from tests.common.distributed import init_distributed, teardown_distributed
from tests.common.rank_log import log

# name -> (hidden, top_k, experts)
SHAPES = {
    "nemotron_3_5_lightning": (2688, 6, 128),
    "qwen3_5_35b_a3b": (2048, 8, 256),
    "gpt_oss_20b": (2880, 4, 32),
}
WARMUP = 5
ITERS = 50


def time_combines(shape: str, tokens: int) -> tuple[float, float, bool]:
    """Median ms of the forward combine with and without top-k weights, and whether their combined rows agree."""
    hidden, top_k, experts = SHAPES[shape]
    torch.manual_seed(1234 + dist.get_rank())
    padded = padded_wire_hidden(hidden)
    arena = _ElasticArena.acquire(dist.group.WORLD, padded, top_k, DEEPEP_NUM_QPS, False)
    arena.ensure(ep_dispatch_capacity(tokens))
    buffer = arena.buffer
    x = torch.randn(tokens, padded, device="cuda", dtype=torch.bfloat16)
    scores = torch.rand(tokens, experts, device="cuda")
    topk_weights, topk_idx = scores.topk(top_k, dim=-1)
    recv_x, _, recv_weights, handle, _ = buffer.dispatch(
        x,
        topk_idx=topk_idx.to(deep_ep().topk_idx_t),
        topk_weights=topk_weights,
        num_experts=experts,
        num_max_tokens_per_rank=arena.capacity,
        num_sms=buffer.get_theoretical_num_sms(experts, top_k),
    )
    num_sms = DEEPEP_COMBINE_NUM_SMS or buffer.get_theoretical_num_sms(experts, top_k)

    def combine(weights) -> torch.Tensor:
        return buffer.combine(recv_x, handle=handle, topk_weights=weights, num_sms=num_sms)[0]

    same = torch.equal(combine(recv_weights), combine(None))
    for _ in range(WARMUP):
        combine(recv_weights)
        combine(None)
    times: dict[bool, list[float]] = {True: [], False: []}
    for _ in range(ITERS):
        for weighted in (True, False):
            dist.barrier()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            combine(recv_weights if weighted else None)
            end.record()
            torch.cuda.synchronize()
            times[weighted].append(start.elapsed_time(end))
    dist.barrier()
    free_all_ep_buffers()
    return statistics.median(times[True]), statistics.median(times[False]), same


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=list(SHAPES), default="nemotron_3_5_lightning")
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 49152], help="tokens/rank in flight")
    args = parser.parse_args()
    rank, _, _ = init_distributed()
    # The arena is acquired without an EP layer, so DeepEP's Gin switch is set here as the layer's first dispatch does.
    _configure_deepep_env(spans_domains=False)
    agreed_all = True
    for tokens in args.tokens:
        weighted_ms, plain_ms, same = time_combines(args.shape, tokens)
        agreed = torch.tensor([int(same)], device="cuda")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN)
        agreed_all = agreed_all and bool(agreed.item())
        if rank == 0:
            log(f"\n{'=' * 60}\n  forward combine, {args.shape}, {tokens} tokens/rank, ep={dist.get_world_size()}")
            log(f"  with top-k weights:    {weighted_ms:.3f} ms (median of {ITERS})")
            log(f"  without top-k weights: {plain_ms:.3f} ms ({plain_ms / weighted_ms:.3f}x)")
            log(f"  combined rows bit for bit: {bool(agreed.item())}")
    teardown_distributed()
    return 0 if agreed_all else 1


if __name__ == "__main__":
    sys.exit(main())
