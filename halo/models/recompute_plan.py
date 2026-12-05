"""The recompute plan: which reentrant-checkpointed decoder layers keep, from their first pass to their recompute, the
tensors their keep sites offer, chosen from one measured step against the device's memory. A keep hands the recompute
a value its first pass computed, so losses and gradients match the full recompute's on deterministic kernels."""

from __future__ import annotations

from dataclasses import dataclass

from halo.env import env_flag, env_float

# The device share left unplanned, for the allocator's fragmentation beyond the measured step's and the step-to-step
# drift of the busiest EP rank's receive.
DEFAULT_MARGIN = 0.10


@dataclass(frozen=True)
class StepMemoryPeaks:
    """Bytes of the measured step, the world's: ``backward_peak`` before its optimizer step, ``peak`` over it,
    ``reserved_peak`` what the allocator reserved at the most fragmented rank's ratio, ``non_torch`` the memory outside
    the allocator (CUDA context, DeepEP and NCCL buffers), ``total`` the smallest device."""

    total: int
    non_torch: int
    peak: int
    backward_peak: int
    reserved_peak: int


@dataclass(frozen=True)
class LayerKeepReading:
    """One decoder layer's keep, the world's: the bytes its first pass would hold and the FLOPs its recompute spends
    rebuilding them."""

    index: int
    nbytes: int
    flops: int


def uses_recompute_plan() -> bool:
    return env_flag("HALO_RECOMPUTE_PLAN", True)


def resolve_plan_margin() -> float:
    """``HALO_RECOMPUTE_PLAN_MARGIN``, the device share no plan fills; a value outside ``[0, 1)`` raises."""
    margin = env_float("HALO_RECOMPUTE_PLAN_MARGIN", DEFAULT_MARGIN)
    if not 0 <= margin < 1:
        raise ValueError(f"HALO_RECOMPUTE_PLAN_MARGIN={margin} is not a device share in [0, 1).")
    return margin


def resolve_allowed_allocated_bytes(peaks: StepMemoryPeaks, margin: float) -> int:
    """What the allocator may hold: the device net of the margin and the memory outside it, scaled by the measured
    allocated-to-reserved ratio, since a device holds what its caching allocator reserves."""
    usable = int(peaks.total * (1 - margin)) - peaks.non_torch
    return usable * peaks.peak // max(peaks.reserved_peak, peaks.peak, 1)


def resolve_keep_budget_bytes(peaks: StepMemoryPeaks, margin: float) -> int:
    """The bytes kept tensors may add to the measured step's peak before the optimizer step, where every one of them is
    alive (each is held from its layer's first pass to its recompute); 0 where the step's own peak leaves none."""
    allowed = resolve_allowed_allocated_bytes(peaks, margin)
    if peaks.peak > allowed:
        return 0
    return max(allowed - peaks.backward_peak, 0)


def resolve_kept_layers(readings: list[LayerKeepReading], budget_bytes: int) -> list[int]:
    """The layers that keep, in decoder order: by the recompute FLOPs a byte saves, most first, then by layer, each
    taken while the kept bytes fit ``budget_bytes``."""
    order = sorted((r for r in readings if r.nbytes > 0), key=lambda r: (-r.flops / r.nbytes, r.index))
    chosen, used = [], 0
    for reading in order:
        if used + reading.nbytes <= budget_bytes:
            chosen.append(reading.index)
            used += reading.nbytes
    return sorted(chosen)


def resolve_predicted_peak_bytes(peaks: StepMemoryPeaks, kept_bytes: int) -> int:
    return max(peaks.backward_peak + kept_bytes, peaks.peak)


def is_over_check_headroom(reserved_peak: int, non_torch: int, total: int, margin: float) -> bool:
    """Whether a step under the plan reserved into the last half of its margin, which turns the plan off."""
    return reserved_peak + non_torch > total * (1 - margin / 2)
