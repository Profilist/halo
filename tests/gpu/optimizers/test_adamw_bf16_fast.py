#!/usr/bin/env python
"""GPU test for ``HALO_ADAMW_FAST_KERNEL``: verifies bit-for-bit equality against ``HALO_ADAMW_FAST_KERNEL=0`` and against
one tensor per launch (the path of a GPU outside the multi-tensor capabilities) across multiple divisors, clip scales,
skip flags, and alignments, and checks speedup on Lightning-sized bf16 parameters."""

from unittest.mock import patch

import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16, sum_of_squares
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log


def _timed(fn, warmup: int = 2, repeats: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


@gpu_test_main(exact_world_size=1, prefix="adamw_bf16_fast")
def run(ctx):
    gen = torch.Generator(device=ctx.device).manual_seed(7)
    shapes = [(4096,), (1031,), (33, 65), (16, 128, 64), (1,), (2048,), (64, 64)]
    params_ref = [nn.Parameter((torch.randn(s, generator=gen, device=ctx.device) * 0.02).bfloat16()) for s in shapes]
    params_fast = [nn.Parameter(p.detach().clone()) for p in params_ref]
    params_lone = [nn.Parameter(p.detach().clone()) for p in params_ref]
    opt_ref = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params_ref)], lr=1e-4, weight_decay=0.01)
    opt_fast = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params_fast)], lr=1e-4, weight_decay=0.01)
    opt_lone = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params_lone)], lr=1e-4, weight_decay=0.01)

    mismatches = []
    for step in range(1, 5):
        grads = [torch.randn(p.shape, generator=gen, device=ctx.device).bfloat16() for p in params_ref]
        scale = torch.tensor(0.35, device=ctx.device) if step in (2, 4) else None
        skip = torch.tensor(step == 3, device=ctx.device)
        for p, g in zip(params_ref, grads, strict=True):
            p.grad = g.clone()
        for p, g in zip(params_fast, grads, strict=True):
            p.grad = g.clone()
        for p, g in zip(params_lone, grads, strict=True):
            p.grad = g.clone()

        adamw_bf16.ADAMW_FAST_KERNEL = False
        if scale is not None:
            opt_ref.defer_grad_scale(scale)
        opt_ref.defer_grad_divide([params_ref[0], params_ref[3]], 8)
        opt_ref.skip_next_step_if(skip)
        opt_ref.step()
        opt_ref.settle_step(bool(skip))

        adamw_bf16.ADAMW_FAST_KERNEL = True
        if scale is not None:
            opt_fast.defer_grad_scale(scale)
        opt_fast.defer_grad_divide([params_fast[0], params_fast[3]], 8)
        opt_fast.skip_next_step_if(skip)
        opt_fast.step()
        opt_fast.settle_step(bool(skip))

        with patch.object(adamw_bf16, "_tensors_per_launch", lambda device: 1):
            if scale is not None:
                opt_lone.defer_grad_scale(scale)
            opt_lone.defer_grad_divide([params_lone[0], params_lone[3]], 8)
            opt_lone.skip_next_step_if(skip)
            opt_lone.step()
            opt_lone.settle_step(bool(skip))

        for arm, params, opt in (("base", params_ref, opt_ref), ("lone", params_lone, opt_lone)):
            for i, (pr, pf) in enumerate(zip(params, params_fast, strict=True)):
                if not torch.equal(pr, pf):
                    mismatches.append(f"{arm} step={step} param[{i}]")
                if opt.state[pr]["step"] != opt_fast.state[pf]["step"]:
                    mismatches.append(f"{arm} step={step} count[{i}]")
                for k in ("exp_avg", "exp_avg_sq"):
                    if not torch.equal(opt.state[pr][k], opt_fast.state[pf][k]):
                        mismatches.append(f"{arm} step={step} {k}[{i}]")

    # Lightning-scale benchmark (378 tensors, ~4.35B params)
    big = []
    for _ in range(23):
        big.append(nn.Parameter(torch.randn(16, 1856, 2688, device=ctx.device, dtype=torch.bfloat16)))
        big.append(nn.Parameter(torch.randn(16, 2688, 1856, device=ctx.device, dtype=torch.bfloat16)))
    for _ in range(23):
        big.append(nn.Parameter(torch.randn(128, 2688, device=ctx.device, dtype=torch.bfloat16)))
        big.append(nn.Parameter(torch.randn(3712, 2688, device=ctx.device, dtype=torch.bfloat16)))
        big.append(nn.Parameter(torch.randn(2688, 3712, device=ctx.device, dtype=torch.bfloat16)))
    for _ in range(23):
        big.append(nn.Parameter(torch.randn(10304 * 2688 // 8, device=ctx.device, dtype=torch.bfloat16)))
        big.append(nn.Parameter(torch.randn(2688 * 4096 // 8, device=ctx.device, dtype=torch.bfloat16)))
    for p in big:
        p.grad = torch.randn_like(p)
    opt_big = AdamWBF16([(f"b{i}", p) for i, p in enumerate(big)], lr=1e-5, weight_decay=0.0)
    clip_s = torch.tensor(0.9, device=ctx.device)
    skip_f = torch.tensor(False, device=ctx.device)

    def _one_step():
        opt_big.defer_grad_scale(clip_s)
        opt_big.defer_grad_divide(big[:46], 8)
        opt_big.skip_next_step_if(skip_f)
        opt_big.step()
        opt_big.settle_step(False)

    adamw_bf16.ADAMW_FAST_KERNEL = False
    base_ms = _timed(_one_step)
    base_sos_ms = _timed(lambda: sum_of_squares([p.grad for p in big]))

    with patch.object(adamw_bf16, "_tensors_per_launch", lambda device: 1):
        lone_ms = _timed(_one_step)

    adamw_bf16.ADAMW_FAST_KERNEL = True
    fast_ms = _timed(_one_step)
    fast_sos_ms = _timed(lambda: sum_of_squares([p.grad for p in big]))

    log(
        f"AdamWBF16: fast={fast_ms:.2f} ms vs base={base_ms:.2f} ms vs one tensor a launch={lone_ms:.2f} ms; "
        f"SoS: fast={fast_sos_ms:.2f} ms vs base={base_sos_ms:.2f} ms"
    )
    checks = {
        "bit_exact_with_base_and_lone": not mismatches,
        "adamw_faster": fast_ms < base_ms,
        "adamw_faster_than_lone": fast_ms < lone_ms,
        "sos_faster": fast_sos_ms < base_sos_ms,
    }
    return {
        "checks": checks,
        "metrics": {
            "fast_ms": fast_ms,
            "base_ms": base_ms,
            "lone_ms": lone_ms,
            "fast_sos_ms": fast_sos_ms,
            "base_sos_ms": base_sos_ms,
        },
    }


if __name__ == "__main__":
    run()
