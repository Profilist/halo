"""The recompute plan's callback: measure step :data:`MEASURE_STEP` under the full recompute, agree across the world
which decoder layers keep their keep sites' tensors for the recompute (each layer's separately planned keep units
apart) and which leave checkpointing off, apply that from the next step, and turn it off on every rank at the first
later step that reserves into the margin."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, MEASURE_STEP, RESERVED_RATIO_SCALE, MemoryReader
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.fa4_output_keep import install_fa4_output_keep
from halo.models.gradient_checkpointing import LayerRecompute, RecomputeReading, layer_recompute
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.loops import is_looped
from halo.models.recompute_plan import (
    LayerKeepReading,
    LayerUncheckReading,
    StepMemoryPeaks,
    is_over_check_headroom,
    resolve_allowed_allocated_bytes,
    resolve_keep_budget_bytes,
    resolve_kept_layers,
    resolve_plan_margin,
    resolve_predicted_peak_bytes,
    resolve_unchecked_layers,
    uses_unchecked_layers,
)
from halo.runtime.consensus import DeferredRankFailure, rank_max, rank_min, reject_divergent_settings
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_GIB = 2**30


class RecomputePlanCallback(TrainerCallback):
    """Measures this process's step :data:`MEASURE_STEP`, where every checkpointed decoder layer's scope records its
    first passes' tokens, what its keep sites offer and what its recompute left allocated in what time, then plans from
    the next step on, and checks every step the plan runs. Plans only where each layer's largest measured first pass
    took ``expected_tokens``, the largest micro-batch the run can hold."""

    def __init__(self, *, expected_tokens: int, total_device_bytes: int, margin: float, reader: MemoryReader):
        self.expected_tokens = expected_tokens
        self.total_device_bytes = total_device_bytes
        self.margin = margin
        self.reader = reader
        # Indices into the plan's entries (each layer's own keeps, then its units), and unchecked layers' indices.
        self.kept: list[int] = []
        self.unchecked: list[int] = []
        self._steps_begun = 0
        self._backward_peak: int | None = None
        self._layers: list = []
        self._entries: list[tuple[int, str, LayerRecompute]] = []
        self._checkpointed: list[bool] = []
        self._checked = False
        # The world's largest reserved and allocated bytes over the planned steps, for the train-end line.
        self._planned_peaks = (0, 0)

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self._steps_begun == MEASURE_STEP:
            self._layers = plan_layers(model)
            for layer in self._layers:
                layer_recompute(layer).reading = RecomputeReading()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._steps_begun == MEASURE_STEP:
            self._backward_peak = self.reader.peak()

    def on_step_end(self, args, state, control, **kwargs):
        if self._steps_begun == MEASURE_STEP:
            self._plan(state.global_step)
        elif self.kept or self.unchecked:
            self._check(state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        if self._checked and is_global_main_process():
            reserved, allocated = self._planned_peaks
            logger.info(
                f"Recompute plan over the run: {len(self.kept)} keep entries keeping and {len(self.unchecked)} layers "
                f"unchecked at the end, largest step under the plan "
                f"{allocated / _GIB:.2f} GiB allocated and {reserved / _GIB:.2f} GiB reserved of "
                f"{self.total_device_bytes / _GIB:.2f} GiB."
            )

    def _plan_entries(self) -> list[tuple[int, str, LayerRecompute]]:
        """Every keep the plan prices, as (layer index, name, plan state): each layer's own keeps, then its separately
        planned units by name."""
        entries = []
        for index, layer in enumerate(self._layers):
            state = layer_recompute(layer)
            entries.append((index, str(index), state))
            entries += [(index, f"{index}.{name}", state.units[name]) for name in sorted(state.units)]
        return entries

    def _plan(self, step: int) -> None:
        """COLLECTIVE: one agreement on the plan's entries, one all-reduce of the readings, one agreement on the
        plan."""
        self._entries = self._plan_entries()
        # The readings' all-reduce lines up entry by entry, so every rank must have seen the same keep units.
        reject_divergent_settings(
            {"keep_entries": [name for _, name, _ in self._entries]},
            "The recompute plan's keep entries",
            "Every rank must run the same layers through the same keep sites; set HALO_RECOMPUTE_PLAN=0 otherwise.",
        )
        readings = [state.reading or RecomputeReading() for _, _, state in self._entries]
        for _, _, state in self._entries:
            state.reading = None
        peak = self.reader.peak()
        backward_peak = peak if self._backward_peak is None else self._backward_peak
        ratio = -(-self.reader.reserved_peak() * RESERVED_RATIO_SCALE // max(peak, 1))
        read = [reading for reading in readings if reading.tokens]
        off_shape = any(reading.tokens != self.expected_tokens for reading in read)
        if torch.cuda.is_available() and any(reading.recompute_events for reading in readings):
            # Once, at the measured step's end, so each recompute's events can be read.
            torch.cuda.synchronize()
        local = [peak, backward_peak, ratio, self.reader.non_torch(), int(off_shape), int(not read)]
        for reading in readings:
            local += [
                reading.keep_bytes,
                reading.keep_flops,
                reading.recompute_bytes,
                reading.recompute_microseconds(),
            ]
        world = rank_max(local)
        peak, backward_peak, ratio, non_torch, off_shape, unread = world[:6]
        if unread or off_shape:
            if is_global_main_process():
                why = (
                    "no checkpointed layer ran a recompute scope (CUDA graphs replay every layer, or no EP layer)"
                    if unread
                    else f"a first pass took other than {self.expected_tokens} tokens, the largest micro-batch"
                )
                logger.info(f"Recompute plan at step {step}: every layer recomputes in full, as {why}.")
            return
        peaks = StepMemoryPeaks(
            total=self.total_device_bytes,
            non_torch=non_torch,
            peak=peak,
            backward_peak=backward_peak,
            reserved_peak=-(-peak * ratio // RESERVED_RATIO_SCALE),
        )
        fields = [world[6 + 4 * index : 10 + 4 * index] for index in range(len(self._entries))]
        keeps = [LayerKeepReading(index, keep, flops) for index, (keep, flops, _, _) in enumerate(fields)]
        budget = resolve_keep_budget_bytes(peaks, self.margin)
        kept = resolve_kept_layers(keeps, budget)
        unchecked = []
        if uses_unchecked_layers():
            # An unchecked layer frees every keep it held, its units' too: what it adds is its recompute's bytes past
            # all of them, from what the keeps left.
            held: dict[int, int] = {}
            for entry in kept:
                layer = self._entries[entry][0]
                held[layer] = held.get(layer, 0) + keeps[entry].nbytes
            left = budget - sum(held.values())
            recomputes = [
                LayerUncheckReading(layer, fields[entry][2], fields[entry][3])
                for entry, (layer, name, _) in enumerate(self._entries)
                if name == str(layer)
            ]
            unchecked = resolve_unchecked_layers(recomputes, held, left)
        # An unchecked layer has no recompute to hand anything to.
        self.kept = [entry for entry in kept if self._entries[entry][0] not in unchecked]
        self.unchecked = unchecked
        reject_divergent_settings(
            {"kept_layers": self.kept, "unchecked_layers": self.unchecked},
            "The recompute plan",
            "Set HALO_RECOMPUTE_PLAN=0 to recompute every layer in full.",
        )
        self._checkpointed = [layer.gradient_checkpointing for layer in self._layers]
        self._apply(self.kept, self.unchecked)
        if is_global_main_process():
            kept_bytes = sum(keeps[index].nbytes for index in self.kept)
            own = {layer: entry for entry, (layer, name, _) in enumerate(self._entries) if name == str(layer)}
            unchecked_bytes = sum(fields[own[layer]][2] for layer in self.unchecked)
            offered = [reading for reading in keeps if reading.nbytes]
            predicted = resolve_predicted_peak_bytes(peaks, kept_bytes + unchecked_bytes)
            logger.info(
                f"Recompute plan at step {step}: {len(self.kept)} of {len(offered)} keep entries keep "
                f"{kept_bytes / _GIB:.2f} of {sum(r.nbytes for r in offered) / _GIB:.2f} GiB for their recompute "
                f"(entries {[self._entries[index][1] for index in self.kept]}, layer index then unit), "
                f"{len(self.unchecked)} layers leave checkpointing off for "
                f"{unchecked_bytes / _GIB:.2f} GiB (layers {self.unchecked}); predicted peak {predicted / _GIB:.2f} "
                f"GiB allocated against {resolve_allowed_allocated_bytes(peaks, self.margin) / _GIB:.2f} GiB allowed "
                f"(measured: "
                f"peak {peak / _GIB:.2f}, before the optimizer {backward_peak / _GIB:.2f}, reserved "
                f"{peaks.reserved_peak / _GIB:.2f}, outside the allocator {non_torch / _GIB:.2f}, device "
                f"{self.total_device_bytes / _GIB:.2f} GiB, margin {self.margin})."
            )

    def _check(self, step: int) -> None:
        """COLLECTIVE: one all-reduce at the end of every planned step; every rank drops the plan the first time any
        rank reserved into the margin's last half, logged then and at the first check."""
        reserved, non_torch, allocated = rank_max(
            [self.reader.reserved_peak(), self.reader.non_torch(), self.reader.peak()]
        )
        self._planned_peaks = (max(self._planned_peaks[0], reserved), max(self._planned_peaks[1], allocated))
        over = is_over_check_headroom(reserved, non_torch, self.total_device_bytes, self.margin)
        if (over or not self._checked) and is_global_main_process():
            verdict = "turns every keep off" if over else "holds"
            logger.log(
                logging.WARNING if over else logging.INFO,
                f"Recompute plan check at step {step}: peak {allocated / _GIB:.2f} GiB allocated, "
                f"{reserved / _GIB:.2f} GiB reserved, {non_torch / _GIB:.2f} GiB outside the allocator, of "
                f"{self.total_device_bytes / _GIB:.2f} GiB: the plan {verdict}.",
            )
        self._checked = True
        if over:
            self.kept, self.unchecked = [], []
            self._apply(self.kept, self.unchecked)

    def _apply(self, kept: list[int], unchecked: list[int]) -> None:
        """Only the flags move, between steps: each entry's keep, and a layer's checkpointing, off where it is
        unchecked and as the plan found it elsewhere."""
        for entry, (_, _, state) in enumerate(self._entries):
            state.keeps = entry in kept
        for index, layer in enumerate(self._layers):
            layer.gradient_checkpointing = self._checkpointed[index] and index not in unchecked


def resolve_recompute_plan_refusal(
    training_config, model: nn.Module, parallelism_config: ParallelismConfig, trainer_cls: type
) -> str | None:
    """Why this run takes no recompute plan, or None."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    reasons = {
        "gradient checkpointing is off": not training_config.gradient_checkpointing,
        "no EP layer, so no recompute scope": not named_ep_layers(model),
        "a looped layer holds one keep per pass, where the plan prices one per layer": is_looped(model.config),
        "pipeline parallelism checkpoints per stage": parallelism_config.pp_size > 1,
        "torch_compile would retrace": bool(training_config.torch_compile),
        "auto_find_batch_size changes the batch mid-run": bool(training_config.auto_find_batch_size),
        "activation offload holds the checkpoints on the host": bool(gc_kwargs.get("offload", False)),
        "every_n_layers sets the policy": "every_n_layers" in gc_kwargs,
        "the trainer re-enables checkpointing around generation": trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        "no max_length bounds a micro-batch": getattr(training_config, "max_length", None) is None,
        "no GPU": not torch.cuda.is_available(),
    }
    named = [reason for reason, holds in reasons.items() if holds]
    return "; ".join(named) if named else None


def build_recompute_plan_callback(
    training_config, model: nn.Module, parallelism_config: ParallelismConfig, trainer_cls: type
) -> RecomputePlanCallback | None:
    """COLLECTIVE (one agreement on FA4's install, the device total's world MIN) where the run takes a plan: the
    callback, budgeted on the world's smallest device, with FA4's output keep installed; None, logged, where it does
    not. Raises on every rank where any rank's install raised."""
    refusal = resolve_recompute_plan_refusal(training_config, model, parallelism_config, trainer_cls)
    if refusal is not None:
        if is_global_main_process():
            logger.info(f"No recompute plan: {refusal}.")
        return None
    guard = DeferredRankFailure("Installing FA4's output keep for the recompute plan")
    guard.run(install_fa4_output_keep)
    guard.reject()
    total = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    return RecomputePlanCallback(
        expected_tokens=training_config.per_device_train_batch_size * training_config.max_length,
        total_device_bytes=total,
        margin=resolve_plan_margin(),
        reader=CUDA_MEMORY,
    )
