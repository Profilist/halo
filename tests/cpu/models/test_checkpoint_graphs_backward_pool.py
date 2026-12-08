#!/usr/bin/env python
"""The bookkeeping around recompute-free graphs' backward pool, on the CPU: one backward pass's captures share a pool
and another pass's take a new one; once per backward pass each parameter whose gradient still is a backward graph's
output, its capture dropped or not, gets a copy, and others are left alone; static buffers take large sources as one
copy each and the small ones in one foreach copy per dtype."""

import weakref

import pytest
import torch

from halo.models import checkpoint_graphs


def test_one_backward_pass_captures_into_one_pool(monkeypatch):
    task, handles = [5], iter(range(100))
    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: task[0])
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (next(handles), 0))
    generation = checkpoint_graphs._PoolGeneration((99, 0))
    first = generation.backward_pool()
    assert generation.backward_pool() == first, "a capture in the same pass took a new pool"
    task[0] = 6
    second = generation.backward_pool()
    assert second != first, "a capture in a later pass shared the earlier pass's pool"
    assert generation.backward_pool() == second


def test_each_backward_pass_copies_the_gradients_autograd_took(monkeypatch):
    task = [7]
    monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: task[0])
    taken, kept, replaced = (torch.nn.Parameter(torch.zeros(4)) for _ in range(3))
    outputs = [torch.arange(4.0) + offset for offset in range(3)]
    taken.grad = outputs[0].detach()
    kept.grad = outputs[1].clone()
    replaced.grad = None
    # Held by the generation alone, as for a capture dropped since its replay.
    pairs = [(weakref.ref(p), g.data_ptr()) for p, g in zip((taken, kept, replaced), outputs, strict=True)]
    generation = checkpoint_graphs._PoolGeneration((0, 0), taken=[pairs])
    kept_grad = kept.grad
    generation.release_taken_gradients()
    assert taken.grad.data_ptr() != outputs[0].data_ptr() and torch.equal(taken.grad, outputs[0])
    assert kept.grad is kept_grad and replaced.grad is None
    taken.grad = outputs[0].detach()
    generation.release_taken_gradients()
    assert taken.grad.data_ptr() == outputs[0].data_ptr(), "the same pass released twice"
    task[0] = 8
    generation.release_taken_gradients()
    assert taken.grad.data_ptr() != outputs[0].data_ptr(), "a new pass kept a taken gradient"


def test_static_buffers_take_large_sources_alone_and_small_ones_by_dtype(monkeypatch):
    foreach = []
    monkeypatch.setattr(torch, "_foreach_copy_", lambda buffers, sources: foreach.append(len(buffers)))
    large = torch.zeros(checkpoint_graphs._MEMCPY_NUMEL)
    small = [torch.zeros(3), torch.zeros(5), torch.zeros(2, dtype=torch.int32)]
    sources = [torch.ones_like(large), *(torch.ones_like(buffer) for buffer in small)]
    checkpoint_graphs._copy_into(list(zip([large, *small], sources, strict=True)))
    assert torch.equal(large, sources[0]) and sorted(foreach) == [1, 2]
    assert small[0].sum() == 0, "a small source copied outside the foreach copies"


def test_refilling_static_buffers_leaves_their_versions():
    """A replay's refill must not move the versions autograd saved at the forward's capture: the backward capture walks
    that graph at the layer's first backward, after the call's own refill (a parameter copied in, without FSDP2)."""
    large = torch.zeros(checkpoint_graphs._MEMCPY_NUMEL, requires_grad=True)
    small = torch.zeros(3, requires_grad=True)
    versions = (large._version, small._version)
    checkpoint_graphs._copy_into([(large, torch.ones_like(large)), (small, torch.ones_like(small))])
    assert (large._version, small._version) == versions and large.detach().min() == 1 and small.detach().min() == 1


def test_disjoint_views_keep_their_place_and_overlaps_are_copied():
    """The conv's weight and bias gradients are disjoint views of one sum: both kept in place (a copy would put a memcpy
    node in the backward graph); one tensor returned twice, a gradient on the output gradient's slot, and views that
    overlap are copied."""
    output_gradient = torch.zeros(4, 6)
    sums = torch.zeros(5, 6)
    weight, bias = sums[:4].t().reshape(6, 1, 4), sums[4]
    owned = checkpoint_graphs._own_bytes((None, weight, bias), output_gradient)
    assert owned[0] is None and owned[1] is weight and owned[2] is bias
    twice, first, overlapping = torch.zeros(3), sums[1:3], sums[2:4]
    owned = checkpoint_graphs._own_bytes((twice, twice, output_gradient, first, overlapping), output_gradient)
    assert owned[0] is twice and owned[3] is first
    for copy, source in zip((owned[1], owned[2], owned[4]), (twice, output_gradient, overlapping), strict=True):
        assert copy is not source and copy.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
        assert torch.equal(copy, source)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
