#!/usr/bin/env python
"""The host trims on 2 GPUs (``HALO_PRECOMPUTE_LABELLED_COUNT``, ``HALO_STEP_HOST_TRIM``, ``HALO_DISABLE_TRAINING_GC``):
a tiny Nemotron-H under EP=2 with Liger's fused loss trains bit for bit with all three on against all three off, every
step's loss and every gradient of the first and last steps past every reduce; a repeat with them off is the control. The
fused loss must take its labelled count from the host on every scored forward when on, and never when off.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/trainers/sft/test_host_sync_and_gc.py
"""

import gc
import os

import torch
from transformers import TrainerCallback
from trl import SFTConfig

import halo.callbacks.efficiency as efficiency
import halo.callbacks.training_gc as training_gc
import halo.model_loading.liger.cross_entropy as cross_entropy
import halo.trainers.distributed_trainer as distributed_trainer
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
from tests.common.tiny_models import TINY_NEMOTRON_H_NO_LATENT_FAMILY, build_tiny_family_checkpoint
from tests.common.tokenizers import load_cached_tokenizer, try_cached_tokenizer

SEED = 42
STEPS = 4
LENGTH = 1024
LEARNING_RATE = 1e-4
LIGHTNING_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"


def _whole(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor().detach() if hasattr(tensor, "full_tensor") else tensor.detach()


class _Record(TrainerCallback):
    """COLLECTIVE in one order on every rank: the first and last steps' gradients past every reduce."""

    def __init__(self, model):
        self.model = model
        self.gradients: dict[int, dict[str, torch.Tensor]] = {}

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step not in (0, STEPS - 1):
            return
        self.gradients[state.global_step] = {
            name: _whole(param.grad).float().cpu()
            for name, param in self.model.named_parameters()
            if param.grad is not None
        }


def _set_trims(on: bool) -> None:
    cross_entropy.PRECOMPUTE_LABELLED_COUNT = on
    distributed_trainer.PRECOMPUTE_LABELLED_COUNT = on
    efficiency.STEP_HOST_TRIM = on
    training_gc.DISABLE_TRAINING_GC = on


def _arm(ctx, base: str, tokenizer, *, trims: bool, tag: str) -> dict:
    _set_trims(trims)
    taken = {"host": 0, "device": 0}
    original = cross_entropy._take_pending_labelled_count

    def counted(expected_numel):
        count = original(expected_numel)
        taken["device" if count is None else "host"] += 1
        return count

    cross_entropy._take_pending_labelled_count = counted
    parallelism = ParallelismConfig(ep_size=ctx.world_size, ep_rows_per_device=1, ep_declared_max_length=LENGTH)
    model, _ = load_distributed_model(
        base, parallelism, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=False,
        use_liger_kernel=True,
    )  # fmt: skip
    config = SFTConfig(
        output_dir=os.path.join(shared_output_dir(ctx), tag), max_steps=STEPS, per_device_train_batch_size=1,
        learning_rate=LEARNING_RATE, lr_scheduler_type="constant", max_grad_norm=1.0, bf16=True,
        full_determinism=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": True},
        logging_steps=1, save_strategy="no", report_to="none", dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False, max_length=LENGTH, seed=SEED,
    )  # fmt: skip
    vocab_size = model.config.get_text_config().vocab_size
    rows = tokenized_rows(vocab_size, STEPS * ctx.world_size, seed=SEED, length=LENGTH, prompt=LENGTH // 8)
    trainer = DistributedSFTTrainer(
        model=model, args=config, train_dataset=rows, processing_class=tokenizer,
        data_collator=collate_tokenized_rows, parallelism_config=parallelism,
    )  # fmt: skip
    record = _Record(trainer.model)
    trainer.add_callback(record)
    try:
        trainer.train()
    finally:
        cross_entropy._take_pending_labelled_count = original
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    result = {"losses": losses, "gradients": record.gradients, "taken": dict(taken), "gc_enabled": gc.isenabled()}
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
    return differing


@gpu_test_main(exact_world_size=2, prefix="host_sync_and_gc")
def run(ctx):
    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(TINY_NEMOTRON_H_NO_LATENT_FAMILY, base, tokenizer, seed=SEED)
    barrier()
    plain = _arm(ctx, base, tokenizer, trims=False, tag="plain")
    trimmed = _arm(ctx, base, tokenizer, trims=True, tag="trimmed")
    repeat = _arm(ctx, base, tokenizer, trims=False, tag="repeat")
    differing = _differing(plain, trimmed)
    log(
        f"host trims: counts taken plain {plain['taken']} trimmed {trimmed['taken']}; losses plain {plain['losses']} "
        f"trimmed {trimmed['losses']} repeat {repeat['losses']}; differing {len(differing)} {differing[:4]}; gc on "
        f"after the trimmed run: {trimmed['gc_enabled']}"
    )
    checks = {
        "the_trimmed_run_counts_on_the_host": trimmed["taken"]["host"] > 0 and trimmed["taken"]["device"] == 0,
        "the_plain_run_counts_on_the_device": plain["taken"]["host"] == 0,
        "the_plain_run_repeats_bit_for_bit": plain["losses"] == repeat["losses"] and not _differing(plain, repeat),
        "every_loss_is_bit_identical": bool(plain["losses"]) and plain["losses"] == trimmed["losses"],
        "first_and_last_gradients_are_bit_identical": bool(plain["gradients"]) and not differing,
        "gc_is_restored_after_training": trimmed["gc_enabled"],
    }
    return {"checks": checks, "metrics": {"host_counts": trimmed["taken"]["host"]}}


if __name__ == "__main__":
    run()
