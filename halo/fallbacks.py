"""Loud fallbacks: each path that takes a slower or different route than its fast one reports here, once per process
per kind under one greppable prefix, and the train end merges every rank's tallies into one summary."""

import dataclasses

import torch
import torch.distributed as dist

from halo.env import env_flag
from halo.log import info_logger

logger = info_logger(__name__)

PREFIX = "[halo-fallback]"
# For test runs: an unexpected fallback raises instead of carrying on.
STRICT = env_flag("HALO_FALLBACK_STRICT", False)

_tallies: dict[str, "FallbackTally"] = {}


@dataclasses.dataclass(slots=True)
class FallbackTally:
    """A kind's count in one process, with the verdict and reason of its first time."""

    expected: bool
    count: int
    reason: str


class FallbackError(RuntimeError):
    """An unexpected fallback under ``HALO_FALLBACK_STRICT``."""


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def record_fallback(kind: str, reason: str, *args: object, expected: bool) -> None:
    """Count one fallback of ``kind``, a slug without spaces. Its first in the process logs ``reason % args`` under
    :data:`PREFIX` with the rank: at INFO where ``expected`` (a deliberate shape or hardware gate), else at WARNING as
    UNEXPECTED, which raises :class:`FallbackError` under ``HALO_FALLBACK_STRICT``. Host-only and formatting only the
    first time, so a gate read per call may report every call."""
    if torch.compiler.is_compiling():
        return
    tally = _tallies.get(kind)
    if tally is not None:
        tally.count += 1
        if expected or not STRICT:
            return
    text = reason % args if args else reason
    if tally is None:
        _tallies[kind] = FallbackTally(expected, 1, text)
    if expected:
        logger.info(f"{PREFIX} expected {kind} on rank {_rank()}: {text}")
        return
    line = f"{PREFIX} UNEXPECTED {kind} on rank {_rank()}: {text}"
    if tally is None:
        logger.warning(line)
    if STRICT:
        raise FallbackError(
            f"{line} (HALO_FALLBACK_STRICT=1 turns an unexpected fallback into this error; unset it to carry on over "
            "the fallback path)"
        )


def taken_fallbacks() -> dict[str, FallbackTally]:
    """This process's fallbacks so far, by kind."""
    return {kind: dataclasses.replace(tally) for kind, tally in _tallies.items()}


def log_fallback_summary(per_rank: list[dict[str, FallbackTally]]) -> None:
    """Log the run's fallbacks from every rank's :func:`taken_fallbacks`, in rank order: a headline, then per kind,
    unexpected kinds first, its count over all ranks, how many ranks took it and the first such rank's reason."""
    merged: dict[str, tuple[FallbackTally, int]] = {}
    for tallies in per_rank:
        for kind, tally in tallies.items():
            held = merged.get(kind)
            if held is None:
                merged[kind] = (tally, 1)
            else:
                merged[kind] = (dataclasses.replace(held[0], count=held[0].count + tally.count), held[1] + 1)
    world = len(per_rank)
    if not merged:
        logger.info(f"{PREFIX} summary: none on {world} ranks")
        return
    unexpected = sum(not tally.expected for tally, _ in merged.values())
    log = logger.warning if unexpected else logger.info
    log(f"{PREFIX} summary: {len(merged)} kinds, {unexpected} unexpected, on {world} ranks")
    for kind, (tally, ranks) in sorted(merged.items(), key=lambda item: (item[1][0].expected, item[0])):
        verdict = "expected" if tally.expected else "UNEXPECTED"
        log(f"{PREFIX} summary {verdict} {kind}: {tally.count} times on {ranks}/{world} ranks; {tally.reason}")
