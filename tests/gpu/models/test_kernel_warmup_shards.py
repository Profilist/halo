#!/usr/bin/env python
"""``HALO_SHARD_KERNEL_WARMUPS`` on 2 GPUs with the EP loader's share, real Triton kernels and a fresh shared cache:
each rank compiles only its share of the warm-ups before the barrier, every kernel is in the cache after it, and the
pass every rank then runs over all the warm-ups compiles nothing (its launches are cache hits, so the cache gains no
entry).

Usage:
    torchrun --nproc_per_node=2 tests/gpu/models/test_kernel_warmup_shards.py
"""

import os
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch import nn

from halo.model_loading.parallel import ep
from halo.models import kernel_warmups
from halo.runtime.collectives import barrier
from tests.common.distributed import shared_output_dir
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log


@triton.jit
def _scaled(x_ptr, n, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(x_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) * SCALE, mask=mask)


def _warmup(scale: int, calls: list):
    def warm(_model: nn.Module) -> None:
        calls.append(scale)
        x = torch.zeros(1024, device="cuda")
        _scaled[(1,)](x, x.numel(), SCALE=scale, BLOCK=1024)

    warm.__name__ = f"warm_scaled_{scale}"
    return warm


def _entries(cache: Path) -> int:
    return sum(1 for _ in cache.rglob("*.cubin"))


@gpu_test_main(exact_world_size=2, prefix="kernel_warmup_shards")
def run(ctx):
    cache = Path(shared_output_dir(ctx)) / "triton_cache"
    # Read when each kernel compiles; every rank names the same fresh directory.
    os.environ["TRITON_CACHE_DIR"] = str(cache)
    barrier()
    calls: list = []
    kernel_warmups._warmups = {_warmup(scale, calls): None for scale in (2, 3, 5, 7)}
    start = time.perf_counter()
    kernel_warmups.warm_registered_kernels(nn.Linear(1, 1), ep.kernel_warmup_share())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    after_warm = _entries(cache)
    # One more full pass: every kernel is cached, so nothing new is written.
    for warmup in kernel_warmups._warmups:
        warmup(None)
    torch.cuda.synchronize()
    log(f"rank {ctx.rank}: calls {calls}, {after_warm} cached kernels, {elapsed:.2f} s")
    own = [2, 5] if ctx.rank == 0 else [3, 7]
    checks = {
        "each_rank_compiles_its_share_first": calls[: len(own)] == own and calls[len(own) :] == [2, 3, 5, 7],
        "every_kernel_is_cached": after_warm >= 4,
        "a_later_pass_compiles_nothing": _entries(cache) == after_warm,
    }
    return {"checks": checks, "metrics": {"seconds": elapsed, "cached": after_warm}}


if __name__ == "__main__":
    run()
