#!/usr/bin/env python
"""``HALO_CLIP_SUM_OF_SQUARES`` on one GPU: the clip's squared norm over Lightning-sized bf16 gradient shards (16
expert banks, router, shared and spine shards of 23 layers) by the multi-tensor pass agrees with torch's norm of norms
to fp32 rounding, repeats bit for bit, and is timed against it.

Usage:
    torchrun --nproc_per_node=1 tests/gpu/optimizers/test_clip_sum_of_squares.py
"""

import torch

from halo.trainers.parallelism import grad_clipping
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

# Per MoE layer: this rank's 16 experts' up and down banks, the router, the shared up and down, an eighth of a Mamba layer.
_SHAPES = [(16, 2688, 1856), (16, 1856, 2688), (128, 2688), (3712, 2688), (2688, 3712), (39_000_000 // 8,)] * 23


def _timed(fn, repeats: int = 10) -> float:
    fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


@gpu_test_main(exact_world_size=1, prefix="clip_sum_of_squares")
def run(ctx):
    generator = torch.Generator(device=ctx.device).manual_seed(0)
    shards = [torch.randn(shape, generator=generator, device=ctx.device).mul_(1e-3).bfloat16() for shape in _SHAPES]
    grad_clipping.CLIP_SUM_OF_SQUARES = False
    reference = grad_clipping.local_grad_norm_sq(shards, device=ctx.device)
    torch_ms = _timed(lambda: grad_clipping.local_grad_norm_sq(shards, device=ctx.device))
    grad_clipping.CLIP_SUM_OF_SQUARES = True
    fused = grad_clipping.local_grad_norm_sq(shards, device=ctx.device)
    again = grad_clipping.local_grad_norm_sq(shards, device=ctx.device)
    fused_ms = _timed(lambda: grad_clipping.local_grad_norm_sq(shards, device=ctx.device))
    relative = float((fused - reference).abs() / reference)
    log(
        f"sum of squares {float(fused):.6e} vs {float(reference):.6e} ({relative:.1e}); {fused_ms:.2f} vs {torch_ms:.2f} ms"
    )
    checks = {
        "agrees_to_fp32_rounding": relative < 1e-5,
        "repeats_bit_for_bit": torch.equal(fused, again),
        "is_faster": fused_ms < torch_ms,
    }
    return {"checks": checks, "metrics": {"relative": relative, "fused_ms": fused_ms, "torch_ms": torch_ms}}


if __name__ == "__main__":
    run()
