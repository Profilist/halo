"""The recompute plan's callback: measure step :data:`MEASURE_STEP` under the full recompute, agree across the world
which decoder layers keep their keep sites' tensors for the recompute (each layer's separately planned keep units
apart) and which leave checkpointing off, apply that from the next step, plan once more on what that step reserved,
and turn it off on every rank at the first later step that reserves into the margin."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, MEASURE_STEP, RESERVED_RATIO_SCALE, MemoryReader
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_positive_int
from halo.fallbacks import record_fallback
from halo.models.attention.fa4_output_keep import install_fa4_output_keep
from halo.models.checkpoint_graphs import has_live_graph_capture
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
    resolve_second_round_budget_bytes,
    resolve_unchecked_layers,
    uses_net_uncheck_time,
    uses_unchecked_layers,
)
from halo.runtime.consensus import (
    DeferredRankFailure,
    agree_across_ranks,
    rank_max,
    rank_min,
    reject_divergent_settings,
)
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# After the second-round plan settles, check world memory headroom every N steps (rank-uniform by step index) instead
# of calling cuMemGetInfo + NCCL all-reduce + host sync on every step. 1 checks every step.
RECOMPUTE_CHECK_INTERVAL = env_positive_int("HALO_RECOMPUTE_CHECK_INTERVAL", 4)

_GIB = 2**30


class RecomputePlanCallback(TrainerCallback):
    """Measures this process's step :data:`MEASURE_STEP`, where every checkpointed decoder layer's scope records its
    first passes' tokens, what its keep sites offer and how long their rebuilds take, and what its recompute left
    allocated in what time, then plans from the next step on. The first planned step's reserved bytes price a second
    round, and every planned step is checked. The peak stats are reset at the start of each step read, so a reading
    is that step's alone. Plans only where each layer's largest measured first pass took ``expected_tokens``, the
    largest micro-batch the run can hold."""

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
        # What the second round reads, from the first: its readings and the measured step's reserved bytes.
        self._first_round: dict | None = None
        self._peak_read = True

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self._steps_begun == MEASURE_STEP:
            self._layers = plan_layers(model)
            for layer in self._layers:
                layer_recompute(layer).reading = RecomputeReading()
        if self._steps_begun == MEASURE_STEP or ((self.kept or self.unchecked) and self._peak_read):
            self.reader.reset_peak()
            self._peak_read = False

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._steps_begun == MEASURE_STEP:
            self._backward_peak = self.reader.peak()

    def on_step_end(self, args, state, control, **kwargs):
        if self._steps_begun == MEASURE_STEP:
            self._plan(state.global_step)
            self._peak_read = True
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

    def _agreed_entries(self) -> list[tuple[int, str, LayerRecompute]]:
        """COLLECTIVE: :meth:`_plan_entries` over every keep unit any rank made, as the readings' all-reduce lines up
        entry by entry. A unit is made on its first use, and one rank's batches can miss a site another's took: a padded
        preference row runs upstream's Mamba forward, which offers no ``states`` keep. A unit made here reads nothing,
        so the ranks that ran it price it."""
        names = [name for _, name, _ in self._plan_entries()]
        if is_multi_rank_run() and not agree_across_ranks(names):
            gathered: list[list[str]] = [[] for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered, names)
            for name in sorted(set().union(*gathered) - set(names)):
                index, unit = name.split(".", 1)
                layer_recompute(self._layers[int(index)]).unit(unit)
        return self._plan_entries()

    def _plan(self, step: int) -> None:
        """COLLECTIVE: one agreement on the plan's entries, one all-reduce of the readings, one agreement on the
        plan."""
        self._entries = self._agreed_entries()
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
        reserved = self.reader.reserved_peak()
        # Read only for the verdict when nothing was read: every layer replaying as graphs leaves no scope to read.
        graphed = bool(self._layers) and all(has_live_graph_capture(layer) for layer in self._layers)
        local = [
            peak,
            backward_peak,
            ratio,
            self.reader.non_torch(),
            int(off_shape),
            int(not read),
            reserved,
            int(not graphed),
        ]
        for reading in readings:
            local += [
                reading.keep_bytes,
                reading.keep_flops,
                reading.keep_microseconds(),
                reading.recompute_bytes,
                reading.recompute_microseconds(),
            ]
        world = rank_max(local)
        peak, backward_peak, ratio, non_torch, off_shape, unread, reserved, not_graphed = world[:8]
        if unread and not not_graphed:
            record_fallback(
                "recompute-plan-off:all-graphed",
                "Recompute plan at step %d: every layer replays as CUDA graphs on every rank, which run no recompute "
                "scope, so the plan has nothing to read and plans nothing.",
                step,
                expected=True,
            )
            return
        if unread or off_shape:
            why = (
                "no checkpointed layer ran a recompute scope, though not every layer replays as CUDA graphs (no EP "
                "layer, or a checkpoint that opens no scope)"
                if unread
                else f"a first pass took other than {self.expected_tokens} tokens, the largest micro-batch"
            )
            record_fallback(
                "recompute-plan-off:unread" if unread else "recompute-plan-off:off-shape",
                "Recompute plan at step %d: every layer recomputes in full, as %s.",
                step,
                why,
                expected=False,
            )
            return
        peaks = StepMemoryPeaks(
            total=self.total_device_bytes,
            non_torch=non_torch,
            peak=peak,
            backward_peak=backward_peak,
            reserved_peak=-(-peak * ratio // RESERVED_RATIO_SCALE),
        )
        fields = [world[8 + 5 * index : 13 + 5 * index] for index in range(len(self._entries))]
        keeps = [LayerKeepReading(index, keep, flops, us) for index, (keep, flops, us, _, _) in enumerate(fields)]
        recomputes = [
            LayerUncheckReading(layer, fields[entry][3], fields[entry][4])
            for entry, (layer, name, _) in enumerate(self._entries)
            if name == str(layer)
        ]
        budget = resolve_keep_budget_bytes(peaks, self.margin)
        if budget == 0:
            record_fallback(
                "recompute-plan-limited:no-room",
                "Recompute plan at step %d: the measured step leaves no room under the margin, so nothing is kept and "
                "no layer is unchecked",
                step,
                expected=True,
            )
        self._choose(keeps, recomputes, budget)
        self._checkpointed = [layer.gradient_checkpointing for layer in self._layers]
        self._apply(self.kept, self.unchecked)
        held_bytes = self._held_bytes(keeps, recomputes)
        self._first_round = {
            "keeps": keeps,
            "recomputes": recomputes,
            "reserved": reserved,
            "held": held_bytes,
        }
        if is_global_main_process():
            kept_bytes = sum(keeps[index].nbytes for index in self.kept)
            unchecked_bytes = held_bytes - kept_bytes
            offered = [reading for reading in keeps if reading.nbytes]
            predicted = resolve_predicted_peak_bytes(peaks, held_bytes)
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

    def _choose(
        self, keeps: list[LayerKeepReading], recomputes: list[LayerUncheckReading], budget: int, first: bool = True
    ) -> None:
        """COLLECTIVE (one agreement): the kept entries and unchecked layers within ``budget``, added to the first
        round's where ``first`` is off."""
        chosen_keeps = () if first else tuple(self.kept)
        chosen_unchecked = () if first else tuple(self.unchecked)
        # A layer already unchecked runs no recompute, so none of its keeps can join.
        open_keeps = [reading for reading in keeps if self._entries[reading.index][0] not in chosen_unchecked]
        kept = resolve_kept_layers(open_keeps, budget, chosen_keeps)
        unchecked = list(chosen_unchecked)
        if uses_unchecked_layers():
            # An unchecked layer frees every keep it held, its units' too: what it adds is its recompute's bytes past
            # all of them, from what the new keeps left.
            held: dict[int, int] = {}
            saved: dict[int, int] = {}
            for entry in kept:
                layer = self._entries[entry][0]
                held[layer] = held.get(layer, 0) + keeps[entry].nbytes
                saved[layer] = saved.get(layer, 0) + keeps[entry].microseconds
            left = budget - sum(keeps[entry].nbytes for entry in kept if entry not in chosen_keeps)
            saved = saved if uses_net_uncheck_time() else {}
            unchecked = resolve_unchecked_layers(recomputes, held, left, chosen_unchecked, saved)
        # An unchecked layer has no recompute to hand anything to.
        self.kept = [entry for entry in kept if self._entries[entry][0] not in unchecked]
        self.unchecked = unchecked
        reject_divergent_settings(
            {"kept_layers": self.kept, "unchecked_layers": self.unchecked},
            "The recompute plan",
            "Set HALO_RECOMPUTE_PLAN=0 to recompute every layer in full.",
        )

    def _held_bytes(self, keeps: list[LayerKeepReading], recomputes: list[LayerUncheckReading]) -> int:
        """What the plan holds from the forward to the backward: its kept entries' bytes and its unchecked layers'."""
        by_layer = {reading.index: reading.nbytes for reading in recomputes}
        return sum(keeps[entry].nbytes for entry in self.kept) + sum(by_layer[layer] for layer in self.unchecked)

    def _second_round(self, step: int, reserved: int, non_torch: int) -> None:
        """COLLECTIVE (one agreement): plan once more on what the first planned step reserved, from world-reduced
        readings, so every rank adds the same entries."""
        first, self._first_round = self._first_round, None
        budget = resolve_second_round_budget_bytes(
            self.total_device_bytes, non_torch, self.margin, first["reserved"], reserved, first["held"]
        )
        before = (len(self.kept), len(self.unchecked))
        self._choose(first["keeps"], first["recomputes"], budget, first=False)
        self._apply(self.kept, self.unchecked)
        if is_global_main_process():
            held = self._held_bytes(first["keeps"], first["recomputes"])
            growth = (reserved - first["reserved"]) / max(first["held"], 1)
            logger.info(
                f"Recompute plan, second round at step {step}: reserving grew {growth:.2f} bytes per planned byte, so "
                f"{budget / _GIB:.2f} GiB more fit under the margin; {len(self.kept) - before[0]} more keep entries "
                f"and {len(self.unchecked) - before[1]} more unchecked layers, holding {held / _GIB:.2f} GiB in all "
                f"(entries {[self._entries[index][1] for index in self.kept]}, layers {self.unchecked})."
            )

    def _check(self, step: int) -> None:
        """COLLECTIVE: check memory headroom across ranks; every rank drops the plan the first time any rank reserves
        into the margin's last half. Once the second round completes, steady-state checks run every
        :data:`RECOMPUTE_CHECK_INTERVAL` steps so cuMemGetInfo and NCCL all-reduce stay off the critical path."""
        if self._checked and self._first_round is None and step > 5 and step % RECOMPUTE_CHECK_INTERVAL != 0:
            return
        # The peaks since the last check: a skipped step's stay in them, as the next step begins without a reset.
        self._peak_read = True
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
            record_fallback(
                "recompute-plan-over",
                "Recompute plan check at step %d: %.2f GiB reserved and %.2f GiB outside the allocator reach the "
                "margin's last half on a %.2f GiB device, so every keep goes off and every unchecked layer is "
                "checkpointed again for the rest of the run (its recompute-free CUDA graphs drop at their next "
                "checkpointed call)",
                step,
                reserved / _GIB,
                non_torch / _GIB,
                self.total_device_bytes / _GIB,
                expected=False,
            )
            self.kept, self.unchecked, self._first_round = [], [], None
            self._apply(self.kept, self.unchecked)
        elif self._first_round is not None:
            self._second_round(step, reserved, non_torch)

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
        record_fallback("recompute-plan-none", "No recompute plan: %s.", refusal, expected=True)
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
