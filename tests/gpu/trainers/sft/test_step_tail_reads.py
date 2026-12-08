#!/usr/bin/env python
"""``HALO_STEP_TAIL_READS`` on 2 GPUs: a tiny Nemotron-H under EP=2 with AdamWBF16, the bias-update balancer, the
efficiency callback and Liger's fused loss, logging every step, trains and logs bit for bit with a step's metric
collectives and reads launched during its optimizer update as with them at the step's end and log, under
``full_determinism``: every logged value but the wall-clock ones, the trained weights and the router biases. A stall
queued inside each update, behind the mark the side stream waits on, keeps the update running while the reads must
land: each one is launched on the trainer's side stream, lands before the update ends and is read exactly once. The
run takes eight hardware queues, so no stream's work waits behind another's in a shared queue. A repeat with the knob
off is the control that the run repeats bit for bit, and launches no read ahead.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_step_tail_reads.py
"""

import os

# The driver reads it at the first CUDA call, which comes after this.
os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"

import dataclasses
import math
from collections import Counter
from unittest.mock import patch

import torch
from transformers import TrainerCallback
from trl import SFTConfig

from halo.callbacks.balancing import BalancingBiasCallback, configure_moe_balancing
from halo.callbacks.efficiency import EfficiencyCallback
from halo.callbacks.factory import build_run_callbacks
from halo.configs.script_arguments import CommonScriptArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.pinned_staging import PendingRead
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.moe.balancing import iter_balancing_routers
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.metrics import step_tail
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.distributed import shared_output_dir, world_all
from tests.common.harness import gpu_test_main
from tests.common.memory import finish_phase
from tests.common.models import NEMOTRON_3_5_LIGHTNING, QWEN3_0_6B
from tests.common.mtp_heads import collate_tokenized_rows, tokenized_rows
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint
from tests.common.tokenizers import load_cached_tokenizer, try_cached_tokenizer

SEED = 42
STEPS = 6
LENGTH = 1024
LEARNING_RATE = 1e-4
LIGHTNING_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
# About 0.2 s of B200 clock queued inside each update, behind the update's start: far longer than the side work.
STALL_CYCLES = 400_000_000
# Reads launched per step: the step work, the loss gather and the token counts; from step 2 also the bias update's
# summary (step 1 reads its counters on the host) and the loss metrics (step 1's flush agrees their layout).
READS_PER_STEP = [3] + [5] * (STEPS - 1)


def _whole(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor().detach() if hasattr(tensor, "full_tensor") else tensor.detach()


class _Reads:
    """Every ``PendingRead`` an arm creates: the optimizer step and the stream it was launched on, and how often it was
    read."""

    def __init__(self):
        self.trainer = None
        self.created: list[tuple[PendingRead, int, torch.cuda.Stream]] = []
        self.reads: Counter = Counter()

    def install(self):
        """The patch over ``PendingRead`` for the arm's training."""
        original_init, original_read = PendingRead.__init__, PendingRead.read
        probe = self

        def init(pending, values, inputs=()):
            original_init(pending, values, inputs)
            probe.created.append((pending, probe.trainer.state.global_step + 1, torch.cuda.current_stream()))

        def read(pending):
            probe.reads[id(pending)] += 1
            return original_read(pending)

        return patch.multiple(PendingRead, __init__=init, read=read)

    def of_step(self, step: int) -> list[PendingRead]:
        return [read for read, at, _ in self.created if at == step]


class _StalledUpdate(TrainerCallback):
    """A stall queued inside each optimizer step, after the step tail marks the update's start (its pre-hook was
    registered first); then, once each step's reads have landed, whether the update was still running. Added last, it
    also keeps each log as the callbacks before it left it: transformers appends a log to ``log_history`` before any
    ``on_log``, so the ``moe/*`` summary the metrics callback adds there never reaches the history."""

    def __init__(self, trainer, reads: _Reads):
        self.trainer = trainer
        self.reads = reads
        self.landed_under_update: list[bool] = []
        self.logs: list[dict] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            self.logs.append(dict(logs))

    def on_train_begin(self, args, state, control, **kwargs):
        optimizer = getattr(self.trainer.optimizer, "optimizer", self.trainer.optimizer)
        optimizer.register_step_pre_hook(lambda _optimizer, _args, _kwargs: torch.cuda._sleep(STALL_CYCLES))

    def on_optimizer_step(self, args, state, control, **kwargs):
        update_end = torch.cuda.Event()
        update_end.record()
        launched = self.reads.of_step(state.global_step + 1)
        for pending in launched:
            pending._landed.synchronize()
        if launched:
            self.landed_under_update.append(not update_end.query())


def _timed_keys(efficiency: EfficiencyCallback) -> set[str]:
    """The efficiency callback's wall-clock and allocator readings, which differ between any two runs."""
    timed = (efficiency.time, efficiency.tps, efficiency.data_wait, efficiency.mfu, efficiency.memory)
    return {field.name for metrics in timed for field in dataclasses.fields(metrics)}


def _exact(logs: list[dict], timed: set[str]) -> list[dict]:
    """Each log entry without its wall-clock values, floats as their bit patterns (NaN equal to itself)."""
    return [
        {
            key: float.hex(value) if isinstance(value, float) else value
            for key, value in entry.items()
            if key not in timed and not key.endswith(("_runtime", "_per_second", "_preparation_time"))
        }
        for entry in logs
    ]


def _arm(ctx, base: str, tokenizer, *, reads_ahead: bool, tag: str) -> dict:
    step_tail.STEP_TAIL_READS = reads_ahead
    parallelism = ParallelismConfig(ep_size=ctx.world_size, ep_rows_per_device=1, ep_declared_max_length=LENGTH)
    model, _ = load_distributed_model(
        base,
        parallelism,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=False,
        use_liger_kernel=True,
    )
    config = SFTConfig(
        output_dir=os.path.join(shared_output_dir(ctx), tag),
        max_steps=STEPS,
        per_device_train_batch_size=1,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="constant",
        max_grad_norm=1.0,
        bf16=True,
        full_determinism=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        max_length=LENGTH,
        seed=SEED,
        use_liger_kernel=True,
    )
    script_args = CommonScriptArguments(moe_balancing="bias_update", enable_efficiency_metrics=True)
    mode = configure_moe_balancing(script_args, model, parallelism)
    callbacks = build_run_callbacks(script_args, config, model, parallelism, balancing_mode=mode)
    vocab_size = model.config.get_text_config().vocab_size
    rows = tokenized_rows(vocab_size, STEPS * ctx.world_size, seed=SEED, length=LENGTH, prompt=LENGTH // 8)
    trainer = DistributedSFTTrainer(
        model=model,
        args=config,
        train_dataset=rows,
        processing_class=tokenizer,
        data_collator=collate_tokenized_rows,
        callbacks=callbacks,
        parallelism_config=parallelism,
        moe_balancing=script_args.moe_balancing,
    )
    reads = _Reads()
    reads.trainer = trainer
    stalled = _StalledUpdate(trainer, reads)
    trainer.add_callback(stalled)
    with reads.install():
        trainer.train()
    roster = trainer.callback_handler.callbacks
    efficiency = next(callback for callback in roster if isinstance(callback, EfficiencyCallback))
    side = trainer._tail_stream
    result = {
        "logs": _exact(stalled.logs, _timed_keys(efficiency)),
        "logged_keys": set().union(*(entry.keys() for entry in stalled.logs)),
        "weights": {name: _whole(param).float().cpu() for name, param in trainer.model.named_parameters()},
        "biases": [router.balancing_biases.detach().float().cpu() for router in iter_balancing_routers(trainer.model)],
        "optimizer": type(getattr(trainer.optimizer, "optimizer", trainer.optimizer)).__name__,
        "balances": any(isinstance(callback, BalancingBiasCallback) for callback in roster),
        "reads_per_step": [len(reads.of_step(step)) for step in range(1, STEPS + 1)],
        "on_the_side_stream": bool(reads.created)
        and side is not None
        and side != torch.cuda.default_stream()
        and all(stream == side for _, _, stream in reads.created),
        "read_once": all(reads.reads[id(read)] == 1 for read, _, _ in reads.created),
        "landed_under_update": stalled.landed_under_update,
    }
    finish_phase(trainer)
    del trainer, model, reads, stalled
    return result


def _differing(first: dict, second: dict) -> list[str]:
    differing = [] if first["logs"] == second["logs"] else ["logs"]
    a, b = first["weights"], second["weights"]
    if set(a) != set(b):
        differing.append("different weight sets")
    differing += [f"weight {name}" for name in sorted(set(a) & set(b)) if not torch.equal(a[name], b[name])]
    if len(first["biases"]) != len(second["biases"]) or not all(
        torch.equal(x, y) for x, y in zip(first["biases"], second["biases"], strict=False)
    ):
        differing.append("router biases")
    return differing


@gpu_test_main(exact_world_size=2, prefix="step_tail_reads")
def run(ctx):
    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(TINY_MOE_FAMILIES["nemotron_h"], base, tokenizer, seed=SEED)
    barrier()
    plain = _arm(ctx, base, tokenizer, reads_ahead=False, tag="plain")
    ahead = _arm(ctx, base, tokenizer, reads_ahead=True, tag="ahead")
    repeat = _arm(ctx, base, tokenizer, reads_ahead=False, tag="repeat")

    control = _differing(plain, repeat)
    differing = _differing(plain, ahead)
    losses = [entry.get("loss") for entry in ahead["logs"] if "loss" in entry]
    log(
        f"step tail: {ahead['optimizer']}, reads per step {ahead['reads_per_step']}, on the side stream "
        f"{ahead['on_the_side_stream']}, read once {ahead['read_once']}, landed under the update "
        f"{ahead['landed_under_update']}; losses {[float.fromhex(loss) for loss in losses]}; control differs in "
        f"{control[:4]}, the read-ahead in {differing[:4]}"
    )
    checks = {
        "the_run_steps_adamw_bf16": ahead["optimizer"] == "AdamWBF16",
        "the_bias_update_balances": ahead["balances"],
        "every_step_logs_its_loss_grad_norm_accuracy_and_moe_load": len(losses) == STEPS
        and all(math.isfinite(float.fromhex(loss)) for loss in losses)
        and {"grad_norm", "mean_token_accuracy", "moe/load_cv", "num_input_tokens_seen"} <= ahead["logged_keys"],
        "the_plain_run_repeats_bit_for_bit": world_all(not control),
        "the_plain_runs_read_nothing_ahead": plain["reads_per_step"] == repeat["reads_per_step"] == [0] * STEPS,
        "every_step_launches_its_reads_ahead": world_all(ahead["reads_per_step"] == READS_PER_STEP),
        "every_read_runs_on_the_side_stream": world_all(ahead["on_the_side_stream"]),
        "every_read_lands_while_the_update_runs": world_all(
            len(ahead["landed_under_update"]) == STEPS and all(ahead["landed_under_update"])
        ),
        "every_read_is_read_once": world_all(ahead["read_once"]),
        "logs_weights_and_biases_are_bit_identical": world_all(not differing),
    }
    return {"checks": checks, "metrics": {"differing": len(differing), "control_differing": len(control)}}


if __name__ == "__main__":
    run()
