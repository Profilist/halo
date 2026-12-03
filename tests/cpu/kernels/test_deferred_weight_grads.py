"""``halo/kernels/deferred_weight_grads.py`` through the grouped GEMM's backward, on a CPU reference for the CUDA-only
``F.grouped_mm``: inside a window the weight gradient waits for the backward that takes it, accumulates as autograd
would, and is never lost or deferred where autograd would not accumulate it."""

import pytest
import torch
import torch.nn.functional

from halo.kernels import deferred_weight_grads
from halo.kernels.deferred_weight_grads import open_weight_grad_window, take_deferred_weight_grads
from halo.kernels.grouped_mm import grouped_mm


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(zip(starts, ends, strict=True))])
    return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in zip(starts, ends, strict=True)])


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


class _OpensWindow(torch.autograd.Function):
    """Identity whose backward opens the window, as a combine's backward does."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        open_weight_grad_window()
        return grad


class _TakesWindow(torch.autograd.Function):
    """Identity whose backward records the weight's gradient before and after running what the window deferred, as a
    dispatch's backward does. The weight rides in ``seen``, so its accumulation does not wait for this node."""

    @staticmethod
    def forward(ctx, x, seen):
        ctx.seen = seen
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        weight = ctx.seen["weight"]
        deferred = take_deferred_weight_grads()
        ctx.seen["before"] = None if weight.grad is None else weight.grad.clone()
        if deferred is not None:
            deferred()
        ctx.seen["after"] = None if weight.grad is None else weight.grad.clone()
        return grad, None


def _leaves():
    torch.manual_seed(0)
    x = torch.randn(6, 8, requires_grad=True)
    weight = torch.randn(2, 8, 4, requires_grad=True)
    return x, weight, torch.tensor([3, 6], dtype=torch.int32)


def _loss(x, weight, offs, *, window: bool, seen: dict | None = None):
    if seen is not None:
        seen["weight"] = weight
        x = _TakesWindow.apply(x, seen)
    out = grouped_mm(x, weight, offs=offs)
    if window:
        out = _OpensWindow.apply(out)
    return (out * torch.arange(out.numel(), dtype=out.dtype).view_as(out)).sum()


def _reference_grads():
    x, weight, offs = _leaves()
    _loss(x, weight, offs, window=False).backward()
    return x.grad, weight.grad


def test_weight_gradient_waits_for_the_backward_that_takes_it():
    ref_x, ref_w = _reference_grads()
    x, weight, offs = _leaves()
    inline = {}
    _loss(x, weight, offs, window=False, seen=inline).backward()
    assert torch.equal(inline["before"], ref_w), "without a window the gradient should precede the take"
    x, weight, offs = _leaves()
    seen = {}
    _loss(x, weight, offs, window=True, seen=seen).backward()
    assert seen["before"] is None, "the weight gradient was computed before the window was taken"
    assert torch.equal(seen["after"], ref_w)
    assert torch.equal(weight.grad, ref_w) and torch.equal(x.grad, ref_x)


def test_a_window_nothing_takes_is_computed_when_the_backward_ends():
    _, ref_w = _reference_grads()
    x, weight, offs = _leaves()
    _loss(x, weight, offs, window=True).backward()
    assert torch.equal(weight.grad, ref_w)
    assert deferred_weight_grads._window is None, "the window outlived its backward"


def test_deferred_gradient_adds_to_an_existing_one():
    _, ref_w = _reference_grads()
    x, weight, offs = _leaves()
    weight.grad = torch.ones_like(weight)
    seen = {}
    _loss(x, weight, offs, window=True, seen=seen).backward()
    assert torch.equal(seen["before"], torch.ones_like(weight))
    assert torch.equal(weight.grad, ref_w + 1)


def test_autograd_grad_is_answered_not_deferred():
    _, ref_w = _reference_grads()
    x, weight, offs = _leaves()
    (grad_w,) = torch.autograd.grad(_loss(x, weight, offs, window=True), [weight])
    assert torch.equal(grad_w, ref_w)
    assert weight.grad is None


def test_a_hooked_weight_is_not_deferred():
    _, ref_w = _reference_grads()
    x, weight, offs = _leaves()
    hooked = []
    weight.register_post_accumulate_grad_hook(lambda p: hooked.append(p.grad.clone()))
    seen = {}
    _loss(x, weight, offs, window=True, seen=seen).backward()
    assert torch.equal(seen["before"], ref_w), "a hooked weight's gradient waited for the window"
    assert len(hooked) == 1 and torch.equal(hooked[0], ref_w)


def test_a_cast_weight_is_not_deferred():
    _, ref_w = _reference_grads()
    x, weight, offs = _leaves()
    seen = {"weight": weight}
    out = _OpensWindow.apply(grouped_mm(_TakesWindow.apply(x, seen), weight * 1, offs=offs))
    (out * torch.arange(out.numel(), dtype=out.dtype).view_as(out)).sum().backward()
    assert torch.equal(seen["before"], ref_w), "a non-leaf weight's gradient waited for the window"
    assert torch.equal(weight.grad, ref_w)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
