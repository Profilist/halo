#!/usr/bin/env python
"""The sync-free routing histogram replacing ``torch.bincount``, whose read-back costs a sync per MoE layer per
forward. Miscounts mis-slice experts silently; DeepEP hands back int32 ids. An unweighted count goes straight into its
live counter (a scatter of ones off CUDA; on CUDA one histogram kernel, checked under Triton's interpreter), with the
bits of counting apart."""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from halo.kernels import histogram
from halo.kernels.histogram import accumulate_bincount, sync_free_bincount
from tests.common.repo import probe_findings


def test_counts_match_bincount():
    indices = torch.tensor([3, 0, 0, 7, 3, 3])
    counts = sync_free_bincount(indices, 8, dtype=torch.long)
    assert torch.equal(counts, torch.bincount(indices, minlength=8))


def test_a_multi_dimensional_selection_is_flattened():
    """Routing selections arrive as ``[T, top_k]``."""
    topk_indices = torch.tensor([[0, 1], [1, 2], [1, 1]])
    counts = sync_free_bincount(topk_indices, 4, dtype=torch.long)
    assert counts.tolist() == [1, 4, 1, 0]
    assert int(counts.sum()) == topk_indices.numel()


def test_empty_selection_yields_a_zero_histogram():
    counts = sync_free_bincount(torch.empty(0, dtype=torch.long), 3, dtype=torch.long)
    assert counts.tolist() == [0, 0, 0]


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64, torch.int16])
def test_narrow_index_dtypes_are_accepted(index_dtype):
    """DeepEP returns int32 expert ids at ``ep_size > 1``; scatter_add_ demands int64."""
    indices = torch.tensor([2, 2, 0], dtype=index_dtype)
    assert sync_free_bincount(indices, 3, dtype=torch.long).tolist() == [1, 0, 2]


@pytest.mark.parametrize("dtype", [torch.float32, torch.long])
def test_the_counter_dtype_is_the_callers(dtype):
    counts = sync_free_bincount(torch.tensor([1, 1]), 2, dtype=dtype)
    assert counts.dtype is dtype


def test_size_is_the_counter_width_not_the_max_index():
    """No host read-back of ``indices.max()``."""
    assert sync_free_bincount(torch.tensor([0]), 16, dtype=torch.long).numel() == 16


def test_accumulate_creates_on_the_first_call_and_adds_afterwards():
    counter = accumulate_bincount(None, torch.tensor([0, 1]), 3)
    assert counter.tolist() == [1.0, 1.0, 0.0]
    assert counter.dtype is torch.float32

    same = accumulate_bincount(counter, torch.tensor([1, 2]), 3)
    assert same is counter, "the accumulation must be in place — a fresh tensor per step leaks"
    assert counter.tolist() == [1.0, 2.0, 1.0]


def test_weights_count_an_occurrence_that_many_times():
    """What a token shared by several examples needs."""
    indices = torch.tensor([[0, 2], [2, 1]])
    weights = torch.tensor([[3, 3], [1, 1]])
    assert sync_free_bincount(indices, 4, weights=weights).tolist() == [3.0, 1.0, 4.0, 0.0]
    counter = accumulate_bincount(torch.ones(4), indices, 4, weights=weights)
    assert counter.tolist() == [4.0, 2.0, 5.0, 1.0]


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("in_place", [True, False])
def test_an_unweighted_count_scatters_into_the_counter_with_the_counted_apart_bits(monkeypatch, in_place):
    """No zeroed buffer and no add where the knob is on, and the counts-apart fp32 integers up to the last one fp32
    holds exactly; ``HALO_MOE_LOAD_COUNT_IN_PLACE=0`` counts apart and adds."""
    indices = torch.randint(0, 8, (512, 6), generator=torch.Generator().manual_seed(0))
    start = torch.full((8,), 2.0**24 - 2048) - torch.arange(8.0)
    monkeypatch.setattr(histogram, "LOAD_COUNT_IN_PLACE", False)
    expected = accumulate_bincount(start.clone(), indices, 8)
    monkeypatch.setattr(histogram, "LOAD_COUNT_IN_PLACE", in_place)
    counter = start.clone()
    with _Ops() as ops:
        assert accumulate_bincount(counter, indices, 8) is counter
    assert torch.equal(counter, expected) and counter.max() < 2**24
    assert ("add_" in ops.names) is not in_place and ("scatter_add_" in ops.names), ops.names


_MARKER = "HISTOGRAM_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
from halo.kernels.histogram import _HISTOGRAM_BLOCK, _histogram_add_kernel
findings = []
generator = torch.Generator().manual_seed(0)
for n, size, dtype in ((1, 128, torch.int64), (4097, 128, torch.int64), (10_000, 128, torch.int32), (5_000, 100, torch.int64)):
    ids = torch.randint(0, size, (n,), generator=generator, dtype=dtype)
    counter = torch.arange(size, dtype=torch.float32)
    want = counter + torch.bincount(ids.long(), minlength=size).float()
    grid = (triton.cdiv(n, _HISTOGRAM_BLOCK),)
    _histogram_add_kernel[grid](ids, counter, n, SIZE=size, BINS=triton.next_power_of_2(size), BLOCK=_HISTOGRAM_BLOCK)
    if not torch.equal(counter, want):
        findings.append(f"{{n}} ids into {{size}} bins")
print({_MARKER!r} + "|".join(findings))
"""


def test_the_cuda_counter_adds_each_programs_histogram_as_the_scatter_counts():
    """The one-pass kernel under Triton's interpreter: per-program histograms added into an existing counter equal
    ``torch.bincount`` added to it, across block boundaries, int32 ids and a bin count off a power of two."""
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
