#!/usr/bin/env python
"""GPU test verifying bit-exact zero-copy inter-layer CUDA graph chaining and fast-path replay."""

import functools
from unittest import mock

import torch
import torch.nn as nn

from halo.models import checkpoint_graphs
from halo.models.checkpoint_graphs import (
    graphed_checkpoint_func,
    register_graph_safe_layer,
    register_pinned_parameters,
)
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log


class _TinyBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.l1 = nn.Linear(d, d, bias=False)
        self.l2 = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.l2(torch.relu(self.l1(x)))


register_graph_safe_layer(_TinyBlock, lambda m: True, lambda m, kw: None)


def _run_chain(device, *, zero_copy: bool):
    with mock.patch.object(checkpoint_graphs, "GRAPH_ZERO_COPY", zero_copy):
        return _chain(device)


def _chain(device):
    torch.manual_seed(0)
    blocks = nn.ModuleList([_TinyBlock(128).to(device=device, dtype=torch.bfloat16) for _ in range(4)])
    register_pinned_parameters(blocks.parameters())
    wrapped = [graphed_checkpoint_func(b, lambda fn, *a, **kw: fn(*a, **kw)) for b in blocks]
    outs = []
    for step in range(5):
        torch.manual_seed(step + 10)
        x = torch.randn((2, 64, 128), device=device, dtype=torch.bfloat16, requires_grad=True)
        h = x
        for b, w in zip(blocks, wrapped, strict=True):
            h = w(functools.partial(_TinyBlock.forward, b), h)
        loss = h.float().square().mean()
        loss.backward()
        outs.append((h.detach().clone(), x.grad.detach().clone(), blocks[0].l1.weight.grad.detach().clone()))
        for p in blocks.parameters():
            p.grad = None
    aliased_fwd = sum(
        1
        for i in range(1, len(blocks))
        if blocks[i]._checkpoint_graphs.captured.hidden.data_ptr()
        == blocks[i - 1]._checkpoint_graphs.captured.output.data_ptr()
    )
    aliased_bwd = sum(
        1
        for i in range(len(blocks) - 1)
        if blocks[i]._checkpoint_graphs.captured.output_gradient.data_ptr()
        == blocks[i + 1]._checkpoint_graphs.captured.gradients[0].data_ptr()
    )
    return outs, aliased_fwd, aliased_bwd


@gpu_test_main(exact_world_size=1, prefix="graph_zero_copy")
def run(ctx):
    ref_outs, ref_af, ref_ab = _run_chain(ctx.device, zero_copy=False)
    zc_outs, zc_af, zc_ab = _run_chain(ctx.device, zero_copy=True)
    exact = all(
        torch.equal(r[0], z[0]) and torch.equal(r[1], z[1]) and torch.equal(r[2], z[2])
        for r, z in zip(ref_outs, zc_outs, strict=True)
    )
    log(f"bit_exact={exact}, aliased_fwd={zc_af}/3 (ref={ref_af}), aliased_bwd={zc_ab}/3 (ref={ref_ab})")
    return {
        "checks": {
            "bit_exact": exact,
            "aliased_fwd": zc_af == 3 and ref_af == 0,
            "aliased_bwd": zc_ab == 3 and ref_ab == 0,
        }
    }


if __name__ == "__main__":
    run()
