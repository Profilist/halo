"""The load-time kernel warm-ups a family's patches register, run once by the post-load finalization so no kernel
compiles mid-run."""

import contextlib
from collections.abc import Callable

import torch
from torch import nn

from halo.kernels.gpu_fallback import warm_or_fall_back

KernelWarmup = Callable[[nn.Module], None]

_warmups: dict[KernelWarmup, Callable[[], None] | None] = {}


def register_kernel_warmup(warmup: KernelWarmup, fallback: Callable[[], None] | None = None) -> None:
    """Idempotent. ``warmup(model)`` is rank-local, takes no collective and compiles only what ``model``'s own
    modules run. ``fallback()`` turns its kernels off for the process, where a GPU cannot build one of them."""
    _warmups.setdefault(warmup, fallback)


def warm_registered_kernels(model: nn.Module, share: tuple[int, int, Callable[[], None]] | None = None) -> None:
    """Runs every registered warm-up with autograd on and inference mode off: a warm-up compiles the backward by
    running it, which a model loaded under ``no_grad`` or ``inference_mode`` would otherwise forbid. A warm-up that
    raises takes its fallback and runs again over the kernels left on; one without a fallback raises. ``share``
    ``(index, count, meet)``, from a caller whose ranks share their compile caches: first every ``count``-th warm-up
    from ``index`` alone, to fill the caches, then ``meet`` (their barrier), so the full pass loads what peers
    built."""
    with torch.inference_mode(False), torch.enable_grad():
        if share is not None:
            for warmup in list(_warmups)[share[0] :: share[1]]:
                # Only to fill the caches: the full pass raises or falls back on every rank alike.
                with contextlib.suppress(Exception):
                    warmup(model)
            share[2]()
        for warmup, fallback in _warmups.items():
            if fallback is None or not warm_or_fall_back(
                lambda warmup=warmup: warmup(model), fallback, warmup.__name__
            ):
                warmup(model)
