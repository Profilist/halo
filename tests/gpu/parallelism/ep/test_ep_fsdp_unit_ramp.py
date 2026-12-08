#!/usr/bin/env python
"""``HALO_FSDP_SHORT_FORWARD_UNIT_RAMP`` on 2 GPUs: a tiny Nemotron-H of 18 blocks under EP=2, deep enough that a
1,024-token forward's rule widens its FSDP2 units past the default, trains bit for bit with its first units ramped from
one layer (1, 2, 4, then the width) as with every unit at the width, under ``full_determinism``: every step's loss and
every gradient of the first and last steps, past every reduce. A repeat of the flat grouping is the control that the
run itself repeats bit for bit; the flat units must have widened, so the ramp had something to ramp to.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_fsdp_unit_ramp.py
"""

import os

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
# 18 blocks: a short forward's rule then widens the units to ceil(18 / 4) = 5 layers, past the default 2, so the ramp
# has a width to widen toward; the 6-block tiny model stays at the default and never ramps.
BLOCKS = ["mamba", "moe", "attention", "moe", "mamba", "moe"] * 3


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


def _arm(ctx, base: str, tokenizer, *, ramp: bool, tag: str):
    fsdp.SHORT_FORWARD_UNIT_RAMP = ramp
    parallelism = ParallelismConfig(ep_size=ctx.world_size, ep_rows_per_device=1, ep_declared_max_length=LENGTH)
    model, _ = load_distributed_model(
        base,
        parallelism,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=False,
        use_liger_kernel=False,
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
    # Decoder blocks per FSDP2 group, in forward order; groups holding none (the root, the head) drop out.
    blocks = [
        count
        for group in fsdp.fsdp2_param_groups(trainer.model)
        if (count := sum("Block" in type(module).__name__ for module in group.modules))
    ]
    record = _Record(trainer.model)
    trainer.add_callback(record)
    trainer.train()
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    result = {"blocks": blocks, "losses": losses, "gradients": record.gradients}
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


def _worst(first: dict, second: dict) -> float:
    worst = 0.0
    for step in (0, STEPS - 1):
        a, b = first["gradients"].get(step, {}), second["gradients"].get(step, {})
        for name in set(a) & set(b):
            worst = max(worst, float((a[name] - b[name]).abs().max()))
    return worst


@gpu_test_main(exact_world_size=2, prefix="ep_fsdp_unit_ramp")
def run(ctx):
    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(
            TINY_MOE_FAMILIES["nemotron_h"], base, tokenizer, seed=SEED, overrides={"layers_block_type": BLOCKS}
        )
    barrier()
    flat = _arm(ctx, base, tokenizer, ramp=False, tag="flat")
    ramped = _arm(ctx, base, tokenizer, ramp=True, tag="ramped")
    repeat = _arm(ctx, base, tokenizer, ramp=False, tag="repeat")

    control = _differing(flat, repeat)
    differing = _differing(flat, ramped)
    log(
        f"unit ramp: blocks per group flat {flat['blocks']} ramped {ramped['blocks']}; losses flat {flat['losses']} "
        f"ramped {ramped['losses']} repeat {repeat['losses']}; control differs in {len(control)} (worst "
        f"{_worst(flat, repeat):.2e}), ramped in {len(differing)} (worst {_worst(flat, ramped):.2e}) {differing[:4]}"
    )
    checks = {
        "the_short_forward_rule_widened_the_flat_units": max(flat["blocks"], default=0) > fsdp.LAYERS_PER_UNIT,
        "the_ramp_opens_on_one_then_two_layers": ramped["blocks"][:2] == [1, 2],
        "both_arms_cover_every_block": sum(flat["blocks"]) == sum(ramped["blocks"]) == len(BLOCKS),
        "the_flat_run_repeats_bit_for_bit": not control and flat["losses"] == repeat["losses"],
        "every_loss_is_bit_identical": bool(flat["losses"]) and flat["losses"] == ramped["losses"],
        "first_and_last_gradients_are_bit_identical": bool(flat["gradients"]) and not differing,
    }
    metrics = {
        "flat_groups": len(flat["blocks"]),
        "ramped_groups": len(ramped["blocks"]),
        "differing_gradients": len(differing),
        "worst_gradient_difference": _worst(flat, ramped),
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
