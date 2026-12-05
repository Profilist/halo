"""Falling back from kernels a GPU cannot build: the process-wide switch of Halo's Gluon kernels, and the warm-up that
turns a family off when one of its kernels fails to build, so its Triton or torch path runs instead."""

import functools
import logging
from collections.abc import Callable

import torch

logger = logging.getLogger(__name__)

# Off while the kernels are tuned, so a fallback never hides a regression in a measurement: a warm-up or block capture
# that raises then fails the run. On for the submission.
FALL_BACK = False

# Holds one entry once a warm-up turned the Gluon kernels off.
_gluon_disabled: list[bool] = []


@functools.cache
def _is_sm100_family(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 10


def supports_gluon(device: torch.device) -> bool:
    """Whether Halo's Gluon kernels may run on ``device``: an SM100/SM103 GPU, while no warm-up turned them off."""
    return device.type == "cuda" and not _gluon_disabled and _is_sm100_family(device)


def disable_gluon_kernels() -> None:
    """Every Gluon kernel off for the rest of the process; each gate then takes its Triton kernels."""
    _gluon_disabled.append(True)


def warm_or_fall_back(warm: Callable[[], None], disable: Callable[[], None], kernels: str) -> bool:
    """Run ``warm``; whether it passed. One that raises, as a kernel this GPU cannot build or launch does, re-raises
    unless :data:`FALL_BACK`; with it, logs once, calls ``disable`` to turn ``kernels`` off for the process and returns
    False. A launch that faulted poisons the CUDA context, so the probe below raises instead of falling back."""
    try:
        warm()
    except Exception as error:  # any compiler stack's build error; a faulted launch raises in the probe
        if not FALL_BACK:
            raise
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        logger.warning(
            f"Warming {kernels} raised {type(error).__name__}: {error}. They are off for this run, and their Triton or "
            "torch path runs instead."
        )
        disable()
        return False
    return True
