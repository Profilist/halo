"""Freeze and disable Python cyclic GC during steady-state training steps so unsynchronized Gen-1/Gen-2 pauses never
stall multi-rank collectives; reference counting continues freeing acyclic tensors immediately."""

import gc

from transformers import TrainerCallback

from halo.env import env_flag

# Read by the callback factory, which adds this callback only where it is on.
DISABLE_TRAINING_GC = env_flag("HALO_DISABLE_TRAINING_GC", True)
_WARMUP_FREEZE_STEP = 2
_SYNC_COLLECT_INTERVAL = 100


class TrainingGCCallback(TrainerCallback):
    """Freeze cyclic GC after warmup step 2, run a full collection every 100 steps (the same step on every rank, so no
    rank stalls a collective alone; a Gen-1 collect would leave cyclic garbage promoted past it, GPU tensors included,
    for good), and restore on exit."""

    def __init__(self):
        self._disabled_by_us = False
        self._was_enabled = False

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if not self._disabled_by_us and step >= _WARMUP_FREEZE_STEP:
            self._was_enabled = gc.isenabled()
            gc.collect()
            gc.freeze()
            gc.disable()
            self._disabled_by_us = True
        elif self._disabled_by_us and step % _SYNC_COLLECT_INTERVAL == 0:
            gc.collect()

    def on_train_end(self, args, state, control, **kwargs):
        if not self._disabled_by_us:
            return
        self._disabled_by_us = False
        gc.unfreeze()
        if self._was_enabled:
            gc.enable()
