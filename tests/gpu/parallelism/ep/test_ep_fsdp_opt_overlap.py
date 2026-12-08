#!/usr/bin/env python
"""``HALO_FSDP_OPT_OVERLAP`` on 2 GPUs: a tiny Nemotron-H under EP=2 with AdamWBF16, the next forward's FSDP2
all-gathers started inside each optimizer step beside the expert update, trains bit for bit like the gathers at the
forward's start under ``full_determinism``: every step's loss, the first and last steps' gradients past every reduce,
and the trained weights. Before each step the compute stream stalls, so the update of the gathered parameters runs
late: a gather that did not wait for it would read the shards it replaces, as the arm whose gather streams skip that
wait shows. The run takes eight hardware queues, so no stream's work waits behind another's in a shared queue and the
ordering under test is the streams' own. A repeat without the knob is the control that the run repeats bit for bit,
and the overlapping run must leave every group's gather in flight after each step but the last.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_fsdp_opt_overlap.py
"""

import os

# The driver reads it at the first CUDA call, which comes after this.
os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"

import torch
from transformers import TrainerCallback
from trl import SFTConfig

from halo.distributed import fsdp
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.distributed import shared_output_dir
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import NEMOTRON_3_5_LIGHTNING, QWEN3_0_6B
from tests.common.mtp_heads import collate_tokenized_rows, tokenized_rows
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint
from tests.common.tokenizers import load_cached_tokenizer, try_cached_tokenizer

SEED = 42
STEPS = 4
LENGTH = 1024
LEARNING_RATE = 1e-4
LIGHTNING_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
# About 0.1 s of B200 clock queued ahead of each optimizer step.
STALL_CYCLES = 200_000_000


def _whole(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor().detach() if hasattr(tensor, "full_tensor") else tensor.detach()


class _Record(TrainerCallback):
    """COLLECTIVE in one order on every rank: the first and last steps' gradients past every reduce; a stall queued
    before each step; and, after each, how many next-forward groups hold a gather in flight."""

    def __init__(self, model):
        self.model = model
        self.gradients: dict[int, dict[str, torch.Tensor]] = {}
        self.in_flight: list[int] = []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step in (0, STEPS - 1):
            self.gradients[state.global_step] = {
                name: _whole(param.grad).float().cpu()
                for name, param in self.model.named_parameters()
                if param.grad is not None
            }
        torch.cuda._sleep(STALL_CYCLES)

    def on_optimizer_step(self, args, state, control, **kwargs):
        groups = fsdp._next_forward_groups(self.model)
        self.in_flight.append(sum(group._all_gather_result is not None for group in groups))


class _SkipLeadWait(TrainerCallback):
    """The negative control: the lead still steps first, but the gather streams no longer wait for it."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        optimizer = getattr(self.trainer.optimizer, "optimizer", self.trainer.optimizer)
        optimizer.register_lead_hook(optimizer._lead[0], lambda: None)


def _arm(ctx, base: str, tokenizer, *, overlap: bool, tag: str, skip_lead_wait: bool = False):
    fsdp.OPT_OVERLAP = overlap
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
    )
    vocab_size = model.config.get_text_config().vocab_size
    rows = tokenized_rows(vocab_size, STEPS * ctx.world_size, seed=SEED, length=LENGTH, prompt=LENGTH // 8)
    trainer = DistributedSFTTrainer(
        model=model,
        args=config,
        train_dataset=rows,
        processing_class=tokenizer,
        data_collator=collate_tokenized_rows,
        parallelism_config=parallelism,
    )
    record = _Record(trainer.model)
    trainer.add_callback(record)
    if skip_lead_wait:
        trainer.add_callback(_SkipLeadWait(trainer))
    trainer.train()
    groups = len(fsdp._next_forward_groups(trainer.model))
    fsdp.reshard_fsdp2_modules(trainer.model)
    weights = {name: _whole(param).float().cpu() for name, param in trainer.model.named_parameters()}
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    result = {
        "losses": losses,
        "gradients": record.gradients,
        "weights": weights,
        "groups": groups,
        "optimizer": type(getattr(trainer.optimizer, "optimizer", trainer.optimizer)).__name__,
        "in_flight": record.in_flight,
    }
    del trainer, model, record
    cleanup_memory()
    return result


def _differing(first: dict, second: dict) -> list[str]:
    differing = []
    for step in (0, STEPS - 1):
        a, b = first["gradients"].get(step, {}), second["gradients"].get(step, {})
        if set(a) != set(b):
            differing.append(f"step {step}: different gradient sets")
        differing += [f"step {step}: {name}" for name in sorted(set(a) & set(b)) if not torch.equal(a[name], b[name])]
    a, b = first["weights"], second["weights"]
    differing += [f"weight {name}" for name in sorted(set(a) & set(b)) if not torch.equal(a[name], b[name])]
    return differing


@gpu_test_main(exact_world_size=2, prefix="ep_fsdp_opt_overlap")
def run(ctx):
    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(TINY_MOE_FAMILIES["nemotron_h"], base, tokenizer, seed=SEED)
    barrier()
    plain = _arm(ctx, base, tokenizer, overlap=False, tag="plain")
    overlapping = _arm(ctx, base, tokenizer, overlap=True, tag="overlap")
    racing = _arm(ctx, base, tokenizer, overlap=True, tag="race", skip_lead_wait=True)
    repeat = _arm(ctx, base, tokenizer, overlap=False, tag="repeat")

    control = _differing(plain, repeat)
    differing = _differing(plain, overlapping)
    raced = _differing(plain, racing)
    log(
        f"opt overlap: {overlapping['groups']} groups under {overlapping['optimizer']}, in flight after each step "
        f"{overlapping['in_flight']} (plain {plain['in_flight']}); losses plain {plain['losses']} overlapping "
        f"{overlapping['losses']} repeat {repeat['losses']}; control differs in {len(control)}, overlapping in "
        f"{len(differing)} {differing[:4]}; the race differs in {len(raced)}"
    )
    checks = {
        "the_run_steps_adamw_bf16": overlapping["optimizer"] == "AdamWBF16",
        "every_step_but_the_last_leaves_every_gather_in_flight": overlapping["groups"] > 0
        and overlapping["in_flight"] == [overlapping["groups"]] * (STEPS - 1) + [0],
        "the_race_shows_in_the_bits": bool(raced),
        "the_plain_run_leaves_none": not any(plain["in_flight"]),
        "the_plain_run_repeats_bit_for_bit": not control and plain["losses"] == repeat["losses"],
        "every_loss_is_bit_identical": bool(plain["losses"]) and plain["losses"] == overlapping["losses"],
        "gradients_and_weights_are_bit_identical": bool(plain["gradients"]) and not differing,
    }
    return {"checks": checks, "metrics": {"groups": overlapping["groups"], "differing": len(differing)}}


if __name__ == "__main__":
    run()
