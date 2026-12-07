"""Expert placement by measured load (``HALO_EP_EXPERT_PLACEMENT``): count every EP layer's routing over the run's
first optimizer step and place its experts from those counts before that step's update, when no optimizer state exists
yet and the move lands outside the steps that follow."""

from __future__ import annotations

import logging

import torch.nn as nn
from transformers import TrainerCallback

from halo.distributed.expert_parallel.placement import (
    EXPERT_PLACEMENT,
    apply_measured_expert_placement,
    arm_expert_placement,
    resolve_expert_placement_refusal,
)
from halo.distributed.parallelism_config import ParallelismConfig
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


class ExpertPlacementCallback(TrainerCallback):
    """Arms the count at the start of training, unless a resume restored a placement, and places at the first
    optimizer step."""

    def __init__(self):
        self._armed = False

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._armed = arm_expert_placement(model)

    def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kwargs):
        if self._armed:
            self._armed = False
            apply_measured_expert_placement(model, optimizer)


def build_expert_placement_callback(
    model: nn.Module, parallelism_config: ParallelismConfig, *, save_sharded_ep: bool
) -> ExpertPlacementCallback | None:
    """The callback where ``HALO_EP_EXPERT_PLACEMENT`` asks for a placement and the run can take one; None, logged once,
    where it cannot."""
    if not EXPERT_PLACEMENT:
        return None
    refusal = (
        "sharded EP saves (save_sharded_ep), whose per-rank shards merge as contiguous experts"
        if save_sharded_ep
        else resolve_expert_placement_refusal(model, parallelism_config)
    )
    if refusal is not None:
        if is_global_main_process():
            logger.info(
                f"Expert placement (HALO_EP_EXPERT_PLACEMENT) keeps each EP layer's experts contiguous: {refusal}."
            )
        return None
    return ExpertPlacementCallback()
