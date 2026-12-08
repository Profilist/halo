#!/usr/bin/env python
"""A step's metric collectives and host reads, launched during its optimizer update (``HALO_STEP_TAIL_READS``), on the
SFT trainer's own loop over two gloo ranks: every log, the saved trainer state and the weights match the knob off bit
for bit, through a skipped step on the guard's host path and on its device path and through a step whose log a callback
calls off, and once the step has ended a logged step issues no metric collective and reads back the gradient norm
alone."""

import dataclasses
import datetime
import json
import math
import os
import pickle
import sys
from collections import Counter, defaultdict
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset
from torch.distributed.tensor import DTensor
from transformers import TrainerCallback
from trl import SFTConfig

from halo.callbacks.efficiency import DataWaitMetrics, EfficiencyCallback, StepTimeMetrics, ThroughputMetrics
from halo.distributed import fsdp, mesh
from halo.kernels.pinned_staging import PendingRead
from halo.trainers.metrics import step_tail
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model

WORLD = 2
PG_TIMEOUT = datetime.timedelta(seconds=120)
BATCH = 2
GRAD_ACCUM = 2
MAX_STEPS = 8
LOGGING_STEPS = 2
EVAL_STEPS = 3
SAVE_STEP = 5
# Step 1 logs the first flush, which agrees the metric keys; step 4 logs with no eval or save; step 7 neither logs,
# evaluates nor saves.
LOGGED_STEP, PLAIN_STEP = 4, 7
# The skipped step, a logged and evaluated one: its last micro-batch's loss is NaN.
POISONED_STEP = 6
# A step the flow callback logs and another callback calls the log off, after the update read it ahead.
UNLOGGED_STEP = 2
# The metric path's modules, transformers' log and TRL's: never a dependency's read or the guard's verdict.
METRIC_SOURCES = (
    "halo/trainers/metrics/",
    "halo/trainers/sft.py",
    "halo/callbacks/efficiency.py",
    "transformers",
    "trl/",
)
_READS = ("item", "tolist", "__bool__", "__float__", "__int__", "cpu", "numpy")
_COLLECTIVES = ("all_reduce", "all_gather", "all_gather_into_tensor", "all_gather_object", "broadcast")
# Wall-clock metrics, which differ between any two runs.
_TIMED = {
    field.name
    for metrics in (StepTimeMetrics, ThroughputMetrics, DataWaitMetrics)
    for field in dataclasses.fields(metrics)
}


def _source(filename: str) -> str:
    """``filename`` from its package root on (``halo/trainers/sft.py``), or the bare package of a dependency."""
    parts = filename.split(os.sep)
    for package in ("halo", "trl", "transformers", "accelerate", "torch", "tests"):
        if package in parts:
            index = len(parts) - 1 - parts[::-1].index(package)
            return "/".join(parts[index:]) if package in ("halo", "trl") else package
    return "other"


class _Phases:
    """Files every metric collective and host read under the optimizer step and the phase of it they fall in: the
    update (the optimizer step's call), the step's end (from the step's return to the last ``on_step_end``, where the
    kit synchronizes) and after it (up to the next step's begin, where a log, eval or save runs)."""

    def __init__(self):
        self.step: int | None = None
        self.phase: str | None = None
        self.calls: dict[tuple[int, str], Counter] = defaultdict(Counter)
        self.muted = 0

    def record(self, kind: str, name: str, frame) -> None:
        if self.phase is not None and not self.muted:
            source = _source(frame.f_code.co_filename)
            if source.startswith(METRIC_SOURCES):
                self.calls[(self.step, self.phase)][(kind, name, source)] += 1


class _PhaseMarks(TrainerCallback):
    def __init__(self, phases: _Phases):
        self.phases = phases

    def on_step_begin(self, args, state, control, **kwargs):
        self.phases.step, self.phases.phase = state.global_step + 1, None

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.phases.phase = "update"

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.phases.phase = "step_end"

    def on_train_end(self, args, state, control, **kwargs):
        self.phases.phase = None


class _AfterStepEnd(TrainerCallback):
    """Last in the roster, where the kit's recording callback synchronizes the device."""

    def __init__(self, phases: _Phases):
        self.phases = phases

    def on_step_end(self, args, state, control, **kwargs):
        self.phases.phase = "after"


class _StepEndReader(TrainerCallback):
    """Offers its step end to the update, as the bias-update callback does: files where each step's read lands."""

    def __init__(self, phases: _Phases):
        self.phases = phases
        self.read: list[tuple[int, str | None, bool]] = []

    def read_step_end_ahead(self, model, state) -> None:
        self.read.append((state.global_step + 1, self.phases.phase, model is self.model))

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.model = model


def _count_calls(phases: _Phases) -> None:
    def counted(kind, name, original):
        def call(*args, **kwargs):
            phases.record(kind, name, sys._getframe(1))
            return original(*args, **kwargs)

        return call

    for name in _READS:
        setattr(torch.Tensor, name, counted("read", name, getattr(torch.Tensor, name)))
    for name in _COLLECTIVES:
        setattr(dist, name, counted("collective", name, getattr(dist, name)))
    original_read = PendingRead.read

    def pending_read(self):
        phases.record("pending", "read", sys._getframe(1))
        phases.muted += 1
        try:
            return original_read(self)
        finally:
            phases.muted -= 1

    PendingRead.read = pending_read


class _PoisonStep(TrainerCallback):
    """NaN into the embeddings of ``step``'s last micro-batch, so its loss and gradient norm are non-finite."""

    def __init__(self, model, step: int):
        self.step, self.armed, self.micro = step, False, 0
        model.get_input_embeddings().register_forward_hook(self._poison)

    def on_step_begin(self, args, state, control, **kwargs):
        self.armed, self.micro = state.global_step + 1 == self.step, 0

    def _poison(self, module, args, output):
        if not (self.armed and module.training):
            return output
        self.micro += 1
        return output * float("nan") if self.micro == GRAD_ACCUM else output


class _CallOffLog(TrainerCallback):
    """Clears ``should_log`` at ``step``'s end, after the flow callback set it."""

    def __init__(self, step: int):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_log = False


def _trainer(rank: int, output_dir: str, callbacks: list, device_path: bool) -> DistributedSFTTrainer:
    torch.manual_seed(0)
    tokenizer = make_offline_tokenizer()
    model = tiny_family_model(
        TINY_DENSE_FAMILY, overrides={"num_hidden_layers": 2, "vocab_size": len(OFFLINE_VOCAB), "pad_token_id": 0}
    )
    vocab = len(OFFLINE_VOCAB)
    # Lengths that differ within a batch and between the ranks' shards, so the padded batches do too.
    rows = [[3 + (i + j) % (vocab - 3) for j in range(6 + (5 * i) % 11)] for i in range(160)]
    callbacks = [*callbacks[:-1], _PoisonStep(model, POISONED_STEP), _CallOffLog(UNLOGGED_STEP), callbacks[-1]]
    args = SFTConfig(
        output_dir=output_dir,
        use_cpu=True,
        bf16=False,
        max_length=32,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        max_steps=MAX_STEPS,
        logging_steps=LOGGING_STEPS,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEP,
        save_only_model=True,
        max_grad_norm=1.0,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        include_num_input_tokens_seen="all",
        dataloader_num_workers=0,
        report_to="none",
        disable_tqdm=True,
        seed=0,
    )
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": rows[:128]}),
        eval_dataset=Dataset.from_dict({"input_ids": rows[128:]}),
        processing_class=tokenizer,
        parallelism_config=make_parallelism_config(world_size=WORLD, gpus_per_node=WORLD, rank=rank),
        callbacks=callbacks,
        # AdamWBF16 skips a non-finite step on the device and restores the loss there; torch's AdamW on the host.
        bf16_optimizer=device_path,
    )


def _worker(rank: int, out: str, reads_ahead: bool, device_path: bool) -> None:
    phases = _Phases()
    efficiency = EfficiencyCallback(make_parallelism_config(world_size=WORLD, gpus_per_node=WORLD), 0)
    reader = _StepEndReader(phases)
    callbacks = [_PhaseMarks(phases), reader, efficiency, _AfterStepEnd(phases)]
    run_dir = os.path.join(out, "run")
    with (
        patch.object(step_tail, "STEP_TAIL_READS", reads_ahead),
        # The data-parallel FSDP2 wrap of a two-rank run, on the CPU mesh gloo runs.
        patch.object(fsdp, "build_dp_mesh", partial(mesh.build_dp_mesh, device_type="cpu")),
    ):
        trainer = _trainer(rank, run_dir, callbacks, device_path)
        _count_calls(phases)
        trainer.train()
    with open(os.path.join(run_dir, f"checkpoint-{SAVE_STEP}", "trainer_state.json")) as fh:
        saved = json.load(fh)
    shards = [p.to_local() if isinstance(p, DTensor) else p for p in trainer.model.parameters()]
    result = {
        "calls": {key: dict(counts) for key, counts in phases.calls.items()},
        "logs": trainer.state.log_history,
        "saved": {key: saved[key] for key in ("num_input_tokens_seen", "total_flos", "log_history")},
        "final": (trainer.state.num_input_tokens_seen, trainer.state.total_flos),
        "skipped": trainer._nonfinite_steps_skipped,
        "shards": [shard.detach().clone() for shard in shards],
        "installed": getattr(getattr(trainer.optimizer, "optimizer", trainer.optimizer), "_step_tail_reads", False),
        "step_end_reads": reader.read,
    }
    with open(os.path.join(out, f"result.{rank}"), "wb") as fh:
        pickle.dump(result, fh)


def _run(tmp_path_factory, reads_ahead: bool, device_path: bool) -> list[dict]:
    out = str(tmp_path_factory.mktemp(f"tail_{int(reads_ahead)}_{int(device_path)}"))
    run_gloo_ranks(_worker, WORLD, out, reads_ahead, device_path, pg_timeout=PG_TIMEOUT)
    results = []
    for rank in range(WORLD):
        with open(os.path.join(out, f"result.{rank}"), "rb") as fh:
            results.append(pickle.load(fh))
    return results


@pytest.fixture(scope="module", params=[False, True], ids=["host_path", "device_path"])
def runs(request, tmp_path_factory) -> tuple[bool, list[dict], list[dict]]:
    """The knob on and off over the same run, on the guard's host path or its device path."""
    device_path = request.param
    return device_path, _run(tmp_path_factory, True, device_path), _run(tmp_path_factory, False, device_path)


def _exact(value):
    """A log value compared bit for bit, NaN equal to itself."""
    if isinstance(value, float):
        return float.hex(value)
    if isinstance(value, list):
        return [_exact(item) for item in value]
    if isinstance(value, dict):
        return {key: _exact(item) for key, item in value.items() if not _timed(key)}
    return value


def _timed(key: str) -> bool:
    return key in _TIMED or key.endswith(("_runtime", "_per_second", "_preparation_time"))


def test_every_log_the_saved_state_and_the_weights_match_the_knob_off(runs):
    device_path, ahead, base = runs
    for rank, (on, off) in enumerate(zip(ahead, base, strict=True)):
        assert on["installed"] and not off["installed"], f"rank {rank}: premise: the knob decides the install"
        # A step the host skips never runs the optimizer's hooks.
        stepped = [step for step in range(1, MAX_STEPS + 1) if device_path or step != POISONED_STEP]
        assert on["step_end_reads"] == [(step, "update", True) for step in stepped], f"rank {rank}"
        assert off["step_end_reads"] == [], f"rank {rank}"
        logged = [entry for entry in on["logs"] if "loss" in entry]
        assert [entry["step"] for entry in logged] == [1, 4, 6, 8], f"rank {rank}"
        assert {"grad_norm", "learning_rate", "mean_token_accuracy", "num_input_tokens_seen"} <= set(logged[-1])
        assert any("eval_loss" in entry for entry in on["logs"]), f"rank {rank}: premise: the run evaluates"
        assert _exact(on["logs"]) == _exact(off["logs"]), f"rank {rank}"
        assert _exact(on["saved"]) == _exact(off["saved"]), f"rank {rank}"
        assert on["final"] == off["final"] and on["skipped"] == off["skipped"] == 1, f"rank {rank}"
        assert all(torch.equal(a, b) for a, b in zip(on["shards"], off["shards"], strict=True)), f"rank {rank}"
        poisoned = next(entry for entry in on["logs"] if entry.get("step") == POISONED_STEP and "loss" in entry)
        assert math.isfinite(poisoned["loss"]), f"rank {rank}: the skipped step's loss was left in its window"


# A logged step with the knob on: the step work, the loss gather, the loss metrics and the token counts launch in the
# update; the step's end and the log read host copies, and only the gradient norm off a tensor.
_AHEAD_LOGGED = {
    "update": {
        ("collective", "all_reduce", "halo/trainers/metrics/world_metrics.py"): 3,
        ("collective", "all_gather", "transformers"): 1,
    },
    "step_end": {("pending", "read", "halo/trainers/metrics/token_metrics.py"): 1},
    "after": {
        ("pending", "read", "halo/trainers/metrics/step_tail.py"): 1,
        ("pending", "read", "halo/trainers/metrics/world_metrics.py"): 1,
        ("pending", "read", "halo/trainers/metrics/token_metrics.py"): 1,
        ("read", "item", "halo/trainers/metrics/step_tail.py"): 1,
    },
}
# The same step with the knob off: the efficiency callback's sum at the step's end, then the log's gather, reductions
# and reads once the step has ended.
_BASE_LOGGED = {
    "step_end": {
        ("collective", "all_reduce", "halo/trainers/metrics/world_metrics.py"): 1,
        ("read", "tolist", "halo/trainers/metrics/world_metrics.py"): 1,
    },
    "after": {
        ("collective", "all_gather", "transformers"): 1,
        ("collective", "all_reduce", "halo/trainers/metrics/world_metrics.py"): 2,
        ("read", "item", "transformers"): 2,
        ("read", "tolist", "halo/trainers/metrics/world_metrics.py"): 2,
    },
}
_AHEAD_PLAIN = {
    "update": {("collective", "all_reduce", "halo/trainers/metrics/world_metrics.py"): 1},
    "step_end": {("pending", "read", "halo/trainers/metrics/token_metrics.py"): 1},
}
_BASE_PLAIN = {"step_end": _BASE_LOGGED["step_end"]}


def _phases_of(result: dict, step: int) -> dict:
    return {phase: counts for (at, phase), counts in result["calls"].items() if at == step and counts}


@pytest.mark.parametrize(
    ("step", "ahead", "base"),
    [(LOGGED_STEP, _AHEAD_LOGGED, _BASE_LOGGED), (PLAIN_STEP, _AHEAD_PLAIN, _BASE_PLAIN)],
    ids=["logged", "plain"],
)
def test_the_metric_collectives_and_reads_leave_the_end_of_the_step(runs, step, ahead, base):
    _, on, off = runs
    for rank in range(WORLD):
        assert _phases_of(on[rank], step) == ahead, f"rank {rank}"
        assert _phases_of(off[rank], step) == base, f"rank {rank}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
