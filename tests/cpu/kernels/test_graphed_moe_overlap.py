#!/usr/bin/env python
"""CPU tests for ``HALO_EP_GRAPH_OVERLAP`` and ``capture_deferred_weight_grads``."""

import pytest
import torch

from halo.distributed.expert_parallel.deepep import settings as deepep_settings
from halo.kernels import deferred_weight_grads
from halo.kernels.deferred_weight_grads import (
    capture_deferred_weight_grads,
    defer_weight_grad,
    open_weight_grad_window,
    take_deferred_weight_grads,
)


class _DeferLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x @ w.t()

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        gw = None if defer_weight_grad(ctx, 1, lambda: g.t() @ x) else (g.t() @ x)
        return g @ w, gw


def test_capture_deferred_weight_grads_under_autograd_grad():
    assert deepep_settings.EP_GRAPH_OVERLAP is True
    torch.manual_seed(0)
    x = torch.randn(8, 16, requires_grad=True)
    w = torch.randn(12, 16, requires_grad=True)
    y = _DeferLinear.apply(x, w)
    dy = torch.randn_like(y)

    with capture_deferred_weight_grads([w]) as captured:
        open_weight_grad_window(queue_callback=False)
        gx, gw = torch.autograd.grad(y, (x, w), dy, allow_unused=True)
        run_deferred = take_deferred_weight_grads()
        assert run_deferred is not None
        assert gw is None
        run_deferred()

    assert torch.allclose(gx, dy @ w)
    assert captured[id(w)] is not None
    assert torch.allclose(captured[id(w)], dy.t() @ x)


def test_a_window_open_outside_the_scope_keeps_its_own_gradients():
    """A window open when a graphed layer's backward starts is set aside: the scope's weight gradients neither join it
    nor run its eager accumulations inside the capture."""
    outer = []
    open_weight_grad_window(queue_callback=False)
    deferred_weight_grads._window.append(lambda: outer.append("outer"))
    x = torch.randn(8, 16, requires_grad=True)
    w = torch.randn(12, 16, requires_grad=True)
    y = _DeferLinear.apply(x, w)
    with capture_deferred_weight_grads([w]) as captured:
        open_weight_grad_window(queue_callback=False)
        torch.autograd.grad(y, (x, w), torch.ones_like(y), allow_unused=True)
    assert torch.allclose(captured[id(w)], torch.ones_like(y).t() @ x), "the scope's own window did not run"
    assert outer == [], "the outer window ran inside the scope"
    run_outer = take_deferred_weight_grads()
    assert run_outer is not None
    run_outer()
    assert outer == ["outer"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
