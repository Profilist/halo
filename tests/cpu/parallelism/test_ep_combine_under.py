#!/usr/bin/env python
"""A combine with compute under it (a shared expert): the compute runs between the combine's launch and the wait for
it, and in the backward the gradient's dispatch starts first, the compute's backward runs while it transfers, and the
expert output's gradient is read only after the wait. The gradients equal the plain combine's plus the compute's."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from tests.common.ep_stubs import LoopbackBackend
from tests.common.parallelism import single_process_ep_config

HIDDEN, ROWS = 8, 4


class _OverlappingBackend(LoopbackBackend):
    """The loopback transport, with the overlapped combines logged where the elastic backend launches and waits."""

    def __init__(self, dispatcher, log: list):
        super().__init__(dispatcher, [])
        self.order = log

    def combine_forward_under(self, x, topk_weights, handle, under):
        self.order.append("launch")
        under()
        self.order.append("forward_wait")
        return x.clone()

    def combine_backward_overlapped(self, grad_combined_x, handle, *, mxfp8=False):
        self.order.append("start")
        return grad_combined_x.clone(), lambda: self.order.append("wait")


@pytest.fixture
def dispatcher(monkeypatch):
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())
    built = DeepEPDispatcher(single_process_ep_config(), 4, HIDDEN)
    built._noop = False
    return built


def _branches(log: list):
    torch.manual_seed(0)
    x = torch.randn(ROWS, HIDDEN, requires_grad=True)
    expert_w = torch.randn(HIDDEN, HIDDEN, requires_grad=True)
    shared_w = torch.randn(HIDDEN, HIDDEN, requires_grad=True)
    shared_w.register_post_accumulate_grad_hook(lambda _: log.append("shared"))
    return x, expert_w, shared_w


@pytest.mark.cpu
def test_the_shared_backward_runs_between_the_gradient_dispatch_and_its_wait(dispatcher):
    log: list[str] = []
    dispatcher.backend = _OverlappingBackend(dispatcher, log)
    x, expert_w, shared_w = _branches(log)
    expert_out = x @ expert_w
    expert_out.register_hook(lambda grad: log.append("expert"))
    combined, shared = dispatcher.combine_under(
        expert_out, torch.ones(ROWS, 1), "handle", lambda: x @ shared_w, owner=nn.Module()
    )
    assert log == ["launch", "forward_wait"], "the shared expert did not run under the forward combine"
    (combined + shared).square().sum().backward()
    assert log[2:] == ["start", "shared", "wait", "expert"], log


@pytest.mark.cpu
def test_the_gradients_equal_the_plain_combine_plus_the_shared_branch(dispatcher):
    dispatcher.backend = _OverlappingBackend(dispatcher, [])
    x, expert_w, shared_w = _branches([])
    combined, shared = dispatcher.combine_under(
        x @ expert_w, torch.ones(ROWS, 1), "handle", lambda: x @ shared_w, owner=nn.Module()
    )
    (combined + shared).square().sum().backward()
    overlapped = [t.grad.clone() for t in (x, expert_w, shared_w)]
    for t in (x, expert_w, shared_w):
        t.grad = None
    plain = dispatcher.combine(x @ expert_w, torch.ones(ROWS, 1), "handle", owner=nn.Module())
    (plain + x @ shared_w).square().sum().backward()
    for got, want in zip(overlapped, (x.grad, expert_w.grad, shared_w.grad), strict=True):
        assert torch.equal(got, want)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
