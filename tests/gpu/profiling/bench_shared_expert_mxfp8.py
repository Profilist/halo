#!/usr/bin/env python
"""Lightning's shared expert (2688 -> 3712 -> 2688, relu²) on one GPU at the batch-1 and batch-max tokens per rank:
forward, backward and the no-grad first pass of a reentrant checkpoint, bf16 against MXFP8 with relu² in the down
product's quantize (HALO_SHARED_EXPERT_MXFP8=1) and against MXFP8 with relu² and the quantize as two passes; and the
relu² pass alone against relu² in the quantize. CUDA events, median of ``--iters``; one JSON line per row to stdout
and ``--out``. On one B200: ``python tests/gpu/profiling/bench_shared_expert_mxfp8.py --out /tmp/shared.jsonl``."""

import argparse
import json
import statistics
from contextlib import nullcontext
from unittest.mock import patch

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

from halo.kernels.lowp import mxfp8_linear
from halo.kernels.lowp.blocked_mxfp8 import quantize_relu_squared_rows, quantize_rows
from halo.kernels.moe_gate_scale import relu_squared
from halo.models.families import nemotron_h
from tests.common.nemotron_h import nemotron_h_lightning_config


def _time(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _two_pass_product(hidden, weight):
    """relu² then the MXFP8 product's own row quantize: the path before the fusion."""
    return mxfp8_linear.mxfp8_linear(relu_squared(hidden.reshape(-1, hidden.shape[-1])).view(hidden.shape), weight)


def _two_pass_arm():
    """MXFP8 products with relu² and the quantize as two passes: the fused product swapped for its two-pass form."""
    return patch.multiple(
        nemotron_h, SHARED_EXPERT_MXFP8=nemotron_h.MXFP8_LINEAR, relu_squared_mxfp8_linear=_two_pass_product
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="16384,32768,49152")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    nemotron_h.apply_nemotron_h_patches()
    config = NemotronHConfig(**nemotron_h_lightning_config())
    device = torch.device("cuda")
    torch.manual_seed(0)
    module = nemotron_modeling.NemotronHMLP(config, intermediate_size=config.moe_shared_expert_intermediate_size)
    module.layer_idx = [i for i, block in enumerate(config.layers_block_type) if block == "moe"][1]
    module = module.to(device, torch.bfloat16)
    arms = {
        "bf16": nullcontext,
        "mxfp8_fused": lambda: patch.object(nemotron_h, "SHARED_EXPERT_MXFP8", nemotron_h.MXFP8_LINEAR),
        "mxfp8_two_pass": _two_pass_arm,
    }
    rows = []
    for tokens in (int(t) for t in args.tokens.split(",")):
        hidden = torch.randn(1, tokens, config.hidden_size, device=device, dtype=torch.bfloat16)
        grad = torch.randn_like(hidden)
        for arm, context in arms.items():
            with context(), patch.object(nemotron_h, "SHARED_EXPERT_MXFP8_MIN_TOKENS", 0):
                x = hidden.clone().requires_grad_(True)

                def forward(x=x):
                    return module(x)

                def backward(x=x):
                    module(x).backward(grad)

                def first_pass():
                    with torch.no_grad():
                        module(hidden)

                fwd = _time(forward, args.iters)
                fwd_bwd = _time(backward, args.iters)
                no_grad = _time(first_pass, args.iters)
            rows.append(
                {
                    "tokens": tokens,
                    "arm": arm,
                    "forward_ms": fwd,
                    "backward_ms": fwd_bwd - fwd,
                    "no_grad_forward_ms": no_grad,
                }
            )
        up = torch.randn(tokens, module.intermediate_size, device=device, dtype=torch.bfloat16)
        rows.append(
            {
                "tokens": tokens,
                "arm": "passes",
                "relu_squared_ms": _time(lambda up=up: relu_squared(up), args.iters),
                "relu_squared_then_quantize_ms": _time(lambda up=up: quantize_rows(relu_squared(up)), args.iters),
                "fused_ms": _time(lambda up=up: quantize_relu_squared_rows(up), args.iters),
                "fused_no_activation_ms": _time(
                    lambda up=up: quantize_relu_squared_rows(up, activated=False), args.iters
                ),
            }
        )
        module.zero_grad(set_to_none=True)
    for row in rows:
        line = json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        print(line, flush=True)
        if args.out:
            with open(args.out, "a") as out:
                out.write(line + "\n")


if __name__ == "__main__":
    main()
