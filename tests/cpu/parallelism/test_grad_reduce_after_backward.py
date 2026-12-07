#!/usr/bin/env python
"""``reduce_grad_after_backward`` leaves every gradient its group average once the backward returns, as the blocking
``reduce_grad`` does: in a plain backward, across the nested backwards of reentrant checkpoints that each accumulate into
the same parameter, and when the in-flight cap finishes earlier reduces inside the backward. Inside the backward a
hooked gradient holds only what accumulated after its last reduce started.

Packed into buckets (``HALO_GRAD_HOOK_BUCKETS``) the gradients come out bit for bit as one reduce per gradient leaves
them, in fewer collectives: one per bucket and backward, or, inside ``deferred_grad_reductions``, one per bucket across
every nested backward, finished as the context exits."""

import contextlib
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from halo.distributed import grad_reduce
from halo.distributed.grad_reduce import deferred_grad_reductions, reduce_grad_after_backward
from tests.common.gloo import run_gloo_ranks

WORLD_SIZE = 2
WIDTH = 512  # an fp32 copy of a WIDTH x WIDTH gradient is 1 MiB
ONE_COPY_BYTES = WIDTH * WIDTH * 4


def _rank_input(rank: int, index: int) -> torch.Tensor:
    return torch.randn(WIDTH, WIDTH, generator=torch.Generator().manual_seed(10 * rank + index))


def _worker(rank: int, segments: int, reentrant: bool, params: int, cap_bytes: int) -> None:
    left_behind, in_flight = [], []

    def hook(p):
        reduce_grad_after_backward(p.grad, divisor=WORLD_SIZE, fp32=True)
        left_behind.append(p.grad.abs().max().item())
        in_flight.append(len(grad_reduce._pending_grads))

    torch.manual_seed(0)
    weights = [torch.nn.Parameter(torch.randn(WIDTH, WIDTH)) for _ in range(params)]
    for weight in weights:
        weight.register_post_accumulate_grad_hook(hook)
    inputs = [_rank_input(rank, index) for index in range(params)]

    # The weights are closed over, as a checkpointed layer's are, so a reentrant checkpoint accumulates them in its
    # nested backward; the anchor gives its output a gradient.
    anchor = torch.zeros((), requires_grad=True)

    def segment(a):
        return a + sum((w * x).sum() for w, x in zip(weights, inputs, strict=True))

    with (
        mock.patch.object(grad_reduce, "GRAD_HOOK_BUCKETS", False),
        mock.patch.object(grad_reduce, "BUCKET_MAX_BYTES", cap_bytes),
    ):
        losses = [
            checkpoint(segment, anchor, use_reentrant=True) if reentrant else segment(anchor) for _ in range(segments)
        ]
        sum(losses).backward()
    assert not grad_reduce._pending_grads, "a reduce outlived the backward"
    assert left_behind and all(value == 0.0 for value in left_behind), left_behind
    # Each nested backward finishes the reduces its hooks started, and every backward holds at most the cap in flight.
    assert len(in_flight) == params * (segments if reentrant else 1), in_flight
    assert max(in_flight) == min(params, cap_bytes // ONE_COPY_BYTES), in_flight
    for index, weight in enumerate(weights):
        # The control: the blocking reduce of the same accumulated gradient, up to fp32 summation order.
        reference = inputs[index] * segments
        dist.all_reduce(reference)
        torch.testing.assert_close(weight.grad, reference / WORLD_SIZE, rtol=1e-5, atol=1e-5)


def _outside_backward_worker(rank: int) -> None:
    grad = _rank_input(rank, 0)
    reference = grad.clone()
    dist.all_reduce(reference)
    reduce_grad_after_backward(grad, divisor=WORLD_SIZE, fp32=True)
    assert not grad_reduce._pending_grads, "a reduce outside a backward has no backward to wait for"
    torch.testing.assert_close(grad, reference / WORLD_SIZE, rtol=1e-5, atol=1e-5)


def _blocking_worker(rank: int) -> None:
    """``HALO_GRAD_HOOK_ASYNC=0``: the hook's reduce finishes inside the backward, leaving nothing in flight."""
    in_hook = []

    def hook(p):
        reduce_grad_after_backward(p.grad, divisor=WORLD_SIZE, fp32=True)
        in_hook.append((p.grad.clone(), len(grad_reduce._pending_grads), len(grad_reduce._reducing_buckets)))

    weight = torch.nn.Parameter(torch.zeros(WIDTH, WIDTH))
    weight.register_post_accumulate_grad_hook(hook)
    x = _rank_input(rank, 0)
    reference = x.clone()
    dist.all_reduce(reference)
    with mock.patch.object(grad_reduce, "GRAD_HOOK_ASYNC", False):
        (weight * x).sum().backward()
    ((grad, pending, buckets),) = in_hook
    assert pending == 0 and buckets == 0, (pending, buckets)
    torch.testing.assert_close(grad, reference / WORLD_SIZE, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(weight.grad, reference / WORLD_SIZE, rtol=1e-5, atol=1e-5)


def _hooked_grads(rank: int, *, buckets: bool, deferred: bool, cap_bytes: int, shared: bool = False):
    """The weights' gradients after a backward of three reentrant checkpoints whose hooks reduce, the sizes of the
    all-reduces it ran, and whether every hooked gradient was empty when the backward returned. Each checkpoint takes
    three weights of its own, as each EP layer accumulates its router and shared expert once a backward, or with
    ``shared`` the same three, as a looped layer does."""
    reduces = []
    real_all_reduce = dist.all_reduce

    def counted(*args, **kwargs):
        reduces.append(args[0].numel())
        return real_all_reduce(*args, **kwargs)

    # Each case sizes its buckets afresh, not from the last case's backward.
    grad_reduce._last_window_takes.clear()
    torch.manual_seed(0)
    weights = [torch.nn.Parameter(torch.randn(WIDTH, WIDTH)) for _ in range(3 if shared else 9)]
    for weight in weights:
        weight.register_post_accumulate_grad_hook(
            lambda p: reduce_grad_after_backward(p.grad, divisor=WORLD_SIZE, fp32=True)
        )
    inputs = [_rank_input(rank, index) for index in range(9)]
    anchor = torch.zeros((), requires_grad=True)

    def segment(a, index):
        taken = weights if shared else weights[3 * index : 3 * index + 3]
        return a + sum((w * x).sum() for w, x in zip(taken, inputs[3 * index : 3 * index + 3], strict=True))

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(grad_reduce, "GRAD_HOOK_BUCKETS", buckets))
        stack.enter_context(mock.patch.object(grad_reduce, "BUCKET_MAX_BYTES", cap_bytes))
        stack.enter_context(mock.patch.object(grad_reduce.dist, "all_reduce", counted))
        if deferred:
            stack.enter_context(deferred_grad_reductions())
        sum(checkpoint(segment, anchor, index, use_reentrant=True) for index in range(3)).backward()
        emptied = all(not weight.grad.any() for weight in weights)
    assert not grad_reduce._filling_buckets and not grad_reduce._reducing_buckets, "a bucket outlived its reduces"
    return [weight.grad.clone() for weight in weights], reduces, emptied


def _bucket_worker(rank: int) -> None:
    big = 64 * ONE_COPY_BYTES
    one = WIDTH * WIDTH
    reference, per_gradient, _ = _hooked_grads(rank, buckets=False, deferred=False, cap_bytes=big)
    assert per_gradient == [one] * 9, per_gradient
    for deferred, cap_copies, expected, emptied_expected in (
        # One bucket per nested backward, each holding its layer's three gradients.
        (False, 64, [3 * one] * 3, False),
        # One bucket across the nested backwards, reduced as the context exits.
        (True, 64, [9 * one], True),
        # Two copies a bucket: each full one starts at once, and the one in flight is added back as the next starts.
        (True, 2, [2 * one] * 4 + [one], False),
    ):
        cap_bytes = cap_copies * ONE_COPY_BYTES
        grads, reduces, emptied = _hooked_grads(rank, buckets=True, deferred=deferred, cap_bytes=cap_bytes)
        assert reduces == expected, (deferred, cap_copies, reduces)
        assert all(map(torch.equal, grads, reference)), (deferred, cap_copies, "differ from one reduce per gradient")
        assert emptied == emptied_expected, (deferred, cap_copies, "a reduce finished early or late")
    # A weight every checkpoint accumulates: a reduce per nested backward re-reduces the average the last one added
    # back, which the deferred buckets never do, so the two round apart.
    looped, _, _ = _hooked_grads(rank, buckets=False, deferred=False, cap_bytes=big, shared=True)
    deferred_looped, reduces, _ = _hooked_grads(rank, buckets=True, deferred=True, cap_bytes=big, shared=True)
    assert reduces == [9 * one], reduces
    for got, want in zip(deferred_looped, looped, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def _layer_boundary_worker(rank: int) -> None:
    """Three layers of three hooked weights, in buckets of three and a half copies. On the first step, which knows no
    window, a full bucket starts at the next layer's first hook (where the cap's stand-in also sizes the next to one
    copy); on the second, which knows the first's gradients, at its own layer's last, the same buckets."""
    hooks, started = [], []
    real_all_reduce = dist.all_reduce

    def counted(*args, **kwargs):
        started.append(len(hooks))
        return real_all_reduce(*args, **kwargs)

    def hook(p):
        hooks.append(p)
        reduce_grad_after_backward(p.grad, divisor=WORLD_SIZE, fp32=True)

    grad_reduce._last_window_takes.clear()
    torch.manual_seed(0)
    weights = [torch.nn.Parameter(torch.randn(WIDTH, WIDTH)) for _ in range(9)]
    for weight in weights:
        weight.register_post_accumulate_grad_hook(hook)
    inputs = [_rank_input(rank, index) for index in range(9)]
    anchor = torch.zeros((), requires_grad=True)

    def layer(a, index):
        taken = zip(weights[3 * index : 3 * index + 3], inputs[3 * index : 3 * index + 3], strict=True)
        return a + sum((w * x).sum() for w, x in taken)

    with (
        mock.patch.object(grad_reduce, "BUCKET_MAX_BYTES", 7 * ONE_COPY_BYTES // 2),
        mock.patch.object(grad_reduce.dist, "all_reduce", counted),
    ):
        for step_starts in ([4, 4, 8, 9], [3, 6, 9]):
            hooks.clear()
            started.clear()
            for weight in weights:
                weight.grad = None
            with deferred_grad_reductions():
                sum(checkpoint(layer, anchor, index, use_reentrant=True) for index in range(3)).backward()
            assert started == step_starts, (step_starts, started)
            for index, weight in enumerate(weights):
                reference = inputs[index].clone()
                dist.all_reduce(reference)
                assert torch.equal(weight.grad, reference / WORLD_SIZE), index


def test_buckets_start_at_the_last_hook_that_fits():
    run_gloo_ranks(_layer_boundary_worker, WORLD_SIZE)


def test_a_step_that_raises_leaves_no_bucket_behind(monkeypatch):
    """A peer of a rank that raised may never start a reduce: nothing waits on it, and no later step meets it."""
    monkeypatch.setattr(grad_reduce, "_filling_buckets", {"key": object()})
    monkeypatch.setattr(grad_reduce, "_reducing_buckets", [object()])
    with pytest.raises(RuntimeError, match="step"), deferred_grad_reductions():
        raise RuntimeError("step")
    assert not grad_reduce._filling_buckets and not grad_reduce._reducing_buckets


def test_buckets_reduce_bit_for_bit_in_fewer_collectives():
    run_gloo_ranks(_bucket_worker, WORLD_SIZE)


def test_the_overlap_turns_off():
    run_gloo_ranks(_blocking_worker, WORLD_SIZE)


def test_outside_a_backward_the_reduce_finishes_in_place():
    """A hook driven by hand, as the EP bitwise harness probes one, has no backward to finish it."""
    run_gloo_ranks(_outside_backward_worker, WORLD_SIZE)


@pytest.mark.parametrize(
    ("segments", "reentrant", "params", "cap_bytes"),
    (
        (1, False, 2, 64 * ONE_COPY_BYTES),
        (3, False, 1, 64 * ONE_COPY_BYTES),
        (3, True, 2, 64 * ONE_COPY_BYTES),
        (1, False, 3, ONE_COPY_BYTES),
    ),
    ids=("plain", "one_param_three_uses", "three_nested_backwards", "cap_of_one_copy"),
)
def test_every_gradient_holds_its_average_when_the_backward_returns(segments, reentrant, params, cap_bytes):
    run_gloo_ranks(_worker, WORLD_SIZE, segments, reentrant, params, cap_bytes)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
