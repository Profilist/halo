"""The load-time kernel warm-ups a family's patches register, run once by the post-load finalization so no kernel
compiles mid-run."""

import contextlib
import functools
import logging
import time
from collections.abc import Callable

import torch
from torch import nn

from halo.env import env_flag
from halo.fallbacks import record_fallback
from halo.kernels.gpu_fallback import warm_or_fall_back
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

KernelWarmup = Callable[[nn.Module], None]

_warmups: dict[KernelWarmup, Callable[[], None] | None] = {}
_parts: dict[KernelWarmup, int] = {}
# Each warm-up's cold compile seconds, one per part, which weigh the ranks' split.
_costs: dict[KernelWarmup, tuple[float, ...]] = {}
# The ranks' split hands out each part of a warm-up registered in parts, rather than the whole warm-up, so its disjoint
# kernel families compile on different ranks at once. 0 hands out whole warm-ups.
SPLIT_WARMUP_PARTS = env_flag("HALO_KERNEL_WARMUP_PARTS", True)


# Tokens one forward of the run carries per device, as it declares them (0: unknown), for warm-ups that skip kernels no
# forward can reach; set around a load by the loader that knows it (:func:`declared_forward_tokens`).
_forward_token_budget = 0


@contextlib.contextmanager
def declared_forward_tokens(tokens: int):
    global _forward_token_budget
    previous, _forward_token_budget = _forward_token_budget, tokens
    try:
        yield
    finally:
        _forward_token_budget = previous


def forward_token_budget() -> int:
    """The declared tokens per forward per device of the load in progress, 0 where no loader declared them."""
    return _forward_token_budget


def register_kernel_warmup(
    warmup: KernelWarmup,
    fallback: Callable[[], None] | None = None,
    parts: int = 1,
    costs: tuple[float, ...] | None = None,
) -> None:
    """Idempotent. ``warmup(model)`` is rank-local, takes no collective and compiles only what ``model``'s own
    modules run. ``fallback()`` turns its kernels off for the process, where a GPU cannot build one of them. With
    ``parts``, ``warmup(model, part=(i, parts))`` compiles only its ``i``-th disjoint kernel family, latching and
    falling back nothing: the split pass's work, which the whole warm-up then loads. ``costs``, one per part (one for
    the whole warm-up without parts), are its cold compile seconds, which only balance the ranks' split."""
    if costs is not None and len(costs) != parts:
        raise ValueError(f"{warmup.__name__}: {len(costs)} costs for {parts} parts; give one cost per part.")
    _warmups.setdefault(warmup, fallback)
    if parts > 1:
        _parts[warmup] = parts
    if costs is not None:
        _costs[warmup] = tuple(costs)


def _cost(warmup: KernelWarmup, index: int | None = None) -> float:
    """Part ``index``'s registered cost, the whole warm-up's (its parts summed) where None, 1.0 where none is."""
    costs = _costs.get(warmup)
    if costs is None:
        return 1.0
    return sum(costs) if index is None else costs[index]


def _share_entries() -> list[tuple[str, KernelWarmup, float]]:
    """The split pass's work in hand-out order, each entry with its cost: the parts of the warm-ups registered in
    parts, interleaved so one warm-up's parts reach different ranks, then the whole warm-ups."""
    parted = [warmup for warmup in _warmups if SPLIT_WARMUP_PARTS and warmup in _parts]
    entries = [
        (f"{warmup.__name__}[{index}]", functools.partial(warmup, part=(index, _parts[warmup])), _cost(warmup, index))
        for index in range(max((_parts[warmup] for warmup in parted), default=0))
        for warmup in parted
        if index < _parts[warmup]
    ]
    return entries + [(warmup.__name__, warmup, _cost(warmup)) for warmup in _warmups if warmup not in parted]


def _share_of(index: int, count: int) -> list[tuple[str, KernelWarmup]]:
    """Rank ``index``'s entries of the split among ``count`` ranks: longest first, each to the rank with the least
    cost so far (the lowest such rank on a tie), so no rank carries the long parts in turn while others wait at the
    barrier. Read off the registrations alone, so every rank computes the same split; equal costs deal the entries
    round robin in hand-out order."""
    entries = _share_entries()
    loads, mine = [0.0] * count, []
    # A stable sort: equal costs keep the hand-out order.
    for name, warmup, cost in sorted(entries, key=lambda entry: -entry[2]):
        rank = min(range(count), key=lambda r: loads[r])
        loads[rank] += cost
        if rank == index:
            mine.append((name, warmup))
    return mine


def warm_registered_kernels(model: nn.Module, share: tuple[int, int, Callable[[], None]] | None = None) -> None:
    """Runs every registered warm-up with autograd on and inference mode off: a warm-up compiles the backward by
    running it, which a model loaded under ``no_grad`` or ``inference_mode`` would otherwise forbid. A warm-up that
    raises takes its fallback and runs again over the kernels left on; one without a fallback raises. ``share``
    ``(index, count, meet)``, from a caller whose ranks share their compile caches: first rank ``index``'s share of
    the warm-ups among ``count`` (:func:`_share_of`) alone, to fill the caches, then ``meet`` (their barrier), so the
    full pass loads what peers built."""
    with torch.inference_mode(False), torch.enable_grad():
        if share is not None:
            built = []
            for name, warmup in _share_of(share[0], share[1]):
                start = time.perf_counter()
                # Only to fill the caches: the full pass raises or falls back on every rank alike.
                try:
                    warmup(model)
                except Exception as error:
                    record_fallback(
                        f"kernel-warmup-share:{name}",
                        "The split warm-up's %s raised %s: %s; the full pass compiles its kernels cold.",
                        name,
                        type(error).__name__,
                        error,
                        expected=False,
                    )
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                built.append(f"{name} {time.perf_counter() - start:.1f} s")
            start = time.perf_counter()
            share[2]()
            # Every rank's line: the cold compile time of each warm-up, wherever the split put it.
            waited = time.perf_counter() - start
            logger.info(
                f"Kernel warm-up share {share[0]}/{share[1]}: {', '.join(built) or 'none'}; waited {waited:.1f} s"
            )
        for warmup, fallback in _warmups.items():
            start = time.perf_counter()
            if fallback is None or not warm_or_fall_back(
                lambda warmup=warmup: warmup(model), fallback, warmup.__name__
            ):
                warmup(model)
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            if is_global_main_process():
                logger.info(f"Kernel warm-up {warmup.__name__}: {time.perf_counter() - start:.1f} s")
