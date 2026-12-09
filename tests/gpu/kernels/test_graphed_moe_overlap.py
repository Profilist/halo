#!/usr/bin/env python
"""GPU test verifying bit-exact deferred weight-gradient capture inside a CUDA graph backward."""

import functools

import torch
import torch.nn as nn

from halo.kernels.deferred_weight_grads import defer_weight_grad, open_weight_grad_window, take_deferred_weight_grads
from halo.models.checkpoint_graphs import (
    graphed_checkpoint_func,
    register_graph_safe_layer,
    register_pinned_parameters,
)
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log


class _FakeDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        under = take_deferred_weight_grads()
        if under is not None:
            under()
        return g


class _FakeCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        open_weight_grad_window(queue_callback=False)
        return g


class _DeferredExpertOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x @ w.t()

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gw = None if defer_weight_grad(ctx, 1, lambda: g.t() @ x) else (g.t() @ x)
        return g @ w, gw


class _MockMoEBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d, d) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = _FakeDispatch.apply(x)
        y = _DeferredExpertOp.apply(d, self.w)
        return x + _FakeCombine.apply(y)


register_graph_safe_layer(_MockMoEBlock, lambda m: True, lambda m, kw: None)


@gpu_test_main(exact_world_size=1, prefix="graphed_moe_overlap")
def run(ctx):
    torch.manual_seed(0)
    blk = _MockMoEBlock(128).to(device=ctx.device, dtype=torch.bfloat16)
    ref_blk = _MockMoEBlock(128).to(device=ctx.device, dtype=torch.bfloat16)
    ref_blk.load_state_dict(blk.state_dict())
    register_pinned_parameters(blk.parameters())
    wrapped = graphed_checkpoint_func(blk, lambda fn, *a, **kw: fn(*a, **kw))

    exact = True
    for step in range(4):
        torch.manual_seed(step + 5)
        x1 = torch.randn((32, 128), device=ctx.device, dtype=torch.bfloat16, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)

        y1 = wrapped(functools.partial(_MockMoEBlock.forward, blk), x1)
        y1.float().square().mean().backward()

        y2 = x2 + (x2 @ ref_blk.w.t())
        y2.float().square().mean().backward()

        if not (torch.equal(y1, y2) and torch.equal(x1.grad, x2.grad) and torch.equal(blk.w.grad, ref_blk.w.grad)):
            exact = False
        blk.w.grad = None
        ref_blk.w.grad = None

    captured = (
        blk._checkpoint_graphs.captured is not None and blk._checkpoint_graphs.captured.backward_graph is not None
    )
    log(f"bit_exact={exact}, backward_graph_captured={captured}")
    return {"checks": {"bit_exact": exact, "backward_graph_captured": captured}}


if __name__ == "__main__":
    run()
