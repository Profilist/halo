"""The recompute plan: which reentrant-checkpointed decoder layers keep, from their first pass to their recompute, the
tensors their keep sites offer, and which leave checkpointing off altogether, chosen from one measured step against the
device's memory. A keep hands the recompute a value its first pass computed, and an unchecked layer runs as without
checkpointing, so losses and gradients match on deterministic kernels."""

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
    """One keep entry's reading, the world's: the bytes its first pass would hold, the FLOPs its recompute spends
    rebuilding them and, where its sites timed the rebuild, the GPU microseconds that took."""

    index: int
    nbytes: int
    flops: int
    microseconds: int = 0


@dataclass(frozen=True)
class LayerUncheckReading:
    """One decoder layer's recompute, the world's: the bytes it left allocated, which the layer holds from its forward
    to its backward unchecked, and its GPU time in microseconds, which unchecked it no longer spends."""

    index: int
    nbytes: int
    microseconds: int


def uses_recompute_plan() -> bool:
    return env_flag("HALO_RECOMPUTE_PLAN", True)


def uses_unchecked_layers() -> bool:
    return env_flag("HALO_RECOMPUTE_PLAN_UNCHECKED", True)


def uses_net_uncheck_time() -> bool:
    return env_flag("HALO_RECOMPUTE_PLAN_NET_UNCHECK", True)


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


def _keep_order(reading: LayerKeepReading) -> tuple:
    """Timed entries first, by the recompute time a byte saves, then the untimed by the FLOPs a byte saves, then by
    index: a measured time prices what FLOPs cannot (a GEMM's shape, a memory-bound rebuild)."""
    if reading.microseconds > 0:
        return (0, -reading.microseconds / reading.nbytes, reading.index)
    return (1, -reading.flops / reading.nbytes, reading.index)


def resolve_kept_layers(
    readings: list[LayerKeepReading], budget_bytes: int, chosen: tuple[int, ...] = ()
) -> list[int]:
    """The entries that keep, in index order: ``chosen`` (already kept), then the others in :func:`_keep_order`, each
    taken while the bytes added past ``chosen`` fit ``budget_bytes``."""
    kept, used = list(chosen), 0
    for reading in sorted((r for r in readings if r.nbytes > 0 and r.index not in chosen), key=_keep_order):
        if used + reading.nbytes <= budget_bytes:
            kept.append(reading.index)
            used += reading.nbytes
    return sorted(kept)


def resolve_unchecked_layers(
    readings: list[LayerUncheckReading],
    held: dict[int, int],
    budget_bytes: int,
    chosen: tuple[int, ...] = (),
    saved: dict[int, int] | None = None,
) -> list[int]:
    """The layers that leave checkpointing off, in decoder order: ``chosen`` (already unchecked), then from what the
    keeps left of the budget, each adding what its recompute left allocated beyond the bytes ``held[index]`` it
    already keeps, taken by recompute time a byte saves past the microseconds ``saved[index]`` its keeps already save
    (a kept layer's recompute is measured before any keep), most first, then by layer, while the added bytes fit
    ``budget_bytes``."""
    saved = saved or {}

    def added(reading: LayerUncheckReading) -> int:
        return max(reading.nbytes - held.get(reading.index, 0), 0)

    def gained(reading: LayerUncheckReading) -> int:
        return max(reading.microseconds - saved.get(reading.index, 0), 0)

    candidates = [r for r in readings if r.nbytes > 0 and r.microseconds > 0 and r.index not in chosen]
    order = sorted(candidates, key=lambda r: (-gained(r) / max(added(r), 1), r.index))
    unchecked, used = list(chosen), 0
    for reading in order:
        if used + added(reading) <= budget_bytes:
            unchecked.append(reading.index)
            used += added(reading)
    return sorted(unchecked)


def resolve_second_round_budget_bytes(
    total: int, non_torch: int, margin: float, reserved_before: int, reserved_after: int, planned_bytes: int
) -> int:
    """What a second round may add once the first ran a step: the reserved bytes left under the device net of the
    margin and the memory outside the allocator, divided by what reserving grew per planned byte (never below 1, as
    the allocator holds every allocated byte); 0 where the first round planned nothing."""
    if planned_bytes <= 0:
        return 0
    growth = max((reserved_after - reserved_before) / planned_bytes, 1.0)
    left = int(total * (1 - margin)) - non_torch - reserved_after
    return max(int(left / growth), 0)


def resolve_predicted_peak_bytes(peaks: StepMemoryPeaks, held_bytes: int) -> int:
    """The measured step's peak with ``held_bytes`` more alive from the forward to the backward: the kept tensors and
    the unchecked layers' activations."""
    return max(peaks.backward_peak + held_bytes, peaks.peak)


def is_over_check_headroom(reserved_peak: int, non_torch: int, total: int, margin: float) -> bool:
    """Whether a step under the plan reserved into the last half of its margin, which turns the plan off."""
    return reserved_peak + non_torch > total * (1 - margin / 2)
