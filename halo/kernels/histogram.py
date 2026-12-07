"""Sync-free integer histograms for MoE routing. ``torch.bincount`` sizes its output from the largest index, so CUDA
reads that value back to the host, a full device sync per MoE layer per forward."""

from __future__ import annotations

import torch

from halo.env import env_flag

# Unweighted counts scatter straight into a live counter: two launches where counting apart and adding takes four, and
# the same fp32 integers while each count stays below 2**24, where every partial sum is exact. 0 counts apart.
LOAD_COUNT_IN_PLACE = env_flag("HALO_MOE_LOAD_COUNT_IN_PLACE", True)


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
    """``counter`` is ``None`` until the first forward that routes and is added into in place afterwards."""
    if counter is not None and weights is None and LOAD_COUNT_IN_PLACE:
        flat = indices.flatten().long()
        return counter.scatter_add_(0, flat, torch.ones_like(flat, dtype=counter.dtype))
    counts = sync_free_bincount(indices, size, weights=weights)
    return counts if counter is None else counter.add_(counts)
