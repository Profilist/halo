#!/usr/bin/env python
"""``reduce_grad_after_backward`` leaves every gradient its group average once the backward returns, as the blocking
``reduce_grad`` does: in a plain backward, across the nested backwards of reentrant checkpoints that each accumulate into
the same parameter, and when the in-flight cap finishes earlier reduces inside the backward. Inside the backward a
hooked gradient holds only what accumulated after its last reduce started."""

from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from halo.distributed import grad_reduce
from halo.distributed.grad_reduce import reduce_grad_after_backward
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

    with mock.patch.object(grad_reduce, "BUCKET_MAX_BYTES", cap_bytes):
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
