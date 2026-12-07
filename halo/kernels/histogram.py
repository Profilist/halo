"""Sync-free integer histograms for MoE routing. ``torch.bincount`` sizes its output from the largest index, so CUDA
reads that value back to the host, a full device sync per MoE layer per forward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# Unweighted counts go straight into a live counter, the same fp32 integers while each count stays below 2**24, where
# every partial sum is exact: on CUDA one kernel adds each program's histogram into it, without a scatter of ones
# contending on its bins; elsewhere a scatter of ones, two launches where counting apart and adding takes four. 0 counts
# apart.
LOAD_COUNT_IN_PLACE = env_flag("HALO_MOE_LOAD_COUNT_IN_PLACE", True)
# Ids one program counts, and the most bins its histogram holds in registers.
_HISTOGRAM_BLOCK = 4096
_HISTOGRAM_MAX_BINS = 1024


@triton.jit(do_not_specialize=["n"])
def _histogram_add_kernel(indices_ptr, counter_ptr, n, SIZE: tl.constexpr, BINS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offsets < n
    counts = tl.histogram(tl.load(indices_ptr + offsets, mask=live, other=0).to(tl.int32), BINS, mask=live)
    bins = tl.arange(0, BINS)
    tl.atomic_add(counter_ptr + bins, counts.to(counter_ptr.dtype.element_ty), mask=bins < SIZE, sem="relaxed")


def sync_free_bincount(
    indices: torch.Tensor, size: int, *, dtype: torch.dtype = torch.float32, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """The caller filters out-of-range values, which ``scatter_add_`` would write out of bounds. ``dtype`` is fp32
    where counts feed metric math, int64 where they become offsets (integer adds are exactly associative)."""
    flat = indices.flatten().long()
    counts = torch.zeros(size, dtype=dtype, device=flat.device)
    occurrences = torch.ones_like(flat, dtype=dtype) if weights is None else weights.flatten().to(dtype)
    counts.scatter_add_(0, flat, occurrences)
    return counts


def accumulate_bincount(
    counter: torch.Tensor | None, indices: torch.Tensor, size: int, *, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """``counter`` is ``None`` until the first forward that routes and is added into in place afterwards
    (:data:`LOAD_COUNT_IN_PLACE`)."""
    if weights is None and LOAD_COUNT_IN_PLACE:
        if (
            indices.is_cuda
            and size <= _HISTOGRAM_MAX_BINS
            and (counter is None or (counter.dtype == torch.float32 and counter.is_contiguous()))
        ):
            counter = torch.zeros(size, device=indices.device) if counter is None else counter
            flat = indices.reshape(-1)
            _histogram_add_kernel[(triton.cdiv(flat.numel(), _HISTOGRAM_BLOCK),)](
                flat, counter, flat.numel(), SIZE=size, BINS=triton.next_power_of_2(size), BLOCK=_HISTOGRAM_BLOCK
            )
            return counter
        if counter is not None:
            flat = indices.flatten().long()
            return counter.scatter_add_(0, flat, torch.ones_like(flat, dtype=counter.dtype))
    counts = sync_free_bincount(indices, size, weights=weights)
    return counts if counter is None else counter.add_(counts)


def warm_bincount(size: int, device: torch.device) -> None:
    """Compile :func:`accumulate_bincount`'s kernel for ``size`` bins, so no forward compiles it."""
    accumulate_bincount(None, torch.zeros(1, dtype=torch.long, device=device), size)
