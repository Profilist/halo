#!/usr/bin/env python
"""``HALO_EP_REPLICATE_SPINE`` on 2 GPUs: a tiny Nemotron-H under EP=2 at a short forward (graphed Mamba and attention
blocks, the router and shared-expert hooks in buckets) trains with its non-expert spine replicated as it does with the
spine FSDP2-sharded. The first step's loss matches, every first-step gradient (spine, router, shared expert, and each
rank's experts) is within bf16 rounding of the sharded run's, every step's loss stays within the same, and both
arms' median step times are reported. The replicated arm must have taken the path (no FSDP2 wrap, spine hooks on).

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_replicated_spine.py
"""

import math
import os
import statistics
import time

import torch
from transformers import TrainerCallback
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.parallelism import replicated_spine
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
STEPS = 12
LENGTH = 1024
LEARNING_RATE = 1e-4
LIGHTNING_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
# Both arms reduce in fp32 and step bf16 weights; the reduce order differs (reduce-scatter against bucketed
# all-reduce), so gradients agree to bf16 rounding and the losses drift by no more than a few rounding steps.
GRAD_REL_TOL = 2e-2
LOSS_REL_TOL = 1e-2


def _whole(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor().detach() if hasattr(tensor, "full_tensor") else tensor.detach()


class _Record(TrainerCallback):
    """COLLECTIVE in one order on every rank: the first step's gradients past every reduce, and each step's end time."""

    def __init__(self, model):
        self.model = model
        self.gradients: dict[str, torch.Tensor] = {}
        self.step_ends: list[float] = []

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step != 0:
            return
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                self.gradients[name] = _whole(param.grad).float().cpu()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.step_ends.append(time.perf_counter())


def _arm(ctx, base: str, tokenizer, *, replicate: bool):
    replicated_spine.REPLICATE_SPINE = replicate
    # The declared forward the spine's token bound reads, as the launch scripts derive it from the trainer arguments.
    parallelism = ParallelismConfig(ep_size=ctx.world_size, ep_rows_per_device=1, ep_declared_max_length=LENGTH)
    model, _ = load_distributed_model(
        base,
        parallelism,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        use_liger_kernel=False,
    )
    config = SFTConfig(
        output_dir=os.path.join(shared_output_dir(ctx), "replicated" if replicate else "sharded"),
        max_steps=STEPS,
        per_device_train_batch_size=1,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="constant",
        max_grad_norm=0,
        bf16=True,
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
    took_path = bool(trainer._replicated_spine_ids) and not trainer._fsdp_wrapped
    record = _Record(trainer.model)
    trainer.add_callback(record)
    trainer.train()
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    steps = [b - a for a, b in zip(record.step_ends, record.step_ends[1:], strict=False)][2:]
    result = {
        "took_path": took_path,
        "fsdp_wrapped": trainer._fsdp_wrapped,
        "losses": losses,
        "gradients": record.gradients,
        "step_ms": 1e3 * statistics.median(steps) if steps else float("nan"),
    }
    del trainer, model, record
    cleanup_memory()
    return result


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    norm = float(want.norm())
    return float((got - want).norm()) / norm if norm > 0 else float((got - want).norm())


@gpu_test_main(exact_world_size=2, prefix="ep_replicated_spine")
def run(ctx):
    # Either tokenizer serves (the tiny model takes its vocabulary): the suite's Qwen3, else Lightning's own.
    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(TINY_MOE_FAMILIES["nemotron_h"], base, tokenizer, seed=SEED)
    barrier()
    sharded = _arm(ctx, base, tokenizer, replicate=False)
    replicated = _arm(ctx, base, tokenizer, replicate=True)

    shared = sorted(set(sharded["gradients"]) & set(replicated["gradients"]))
    worst, worst_name = max(
        ((_rel(replicated["gradients"][n], sharded["gradients"][n]), n) for n in shared), default=(math.inf, "-")
    )
    loss_gaps = [
        abs(a - b) / max(abs(b), 1e-12) for a, b in zip(replicated["losses"], sharded["losses"], strict=False)
    ]
    log(
        f"spine: sharded wrapped={sharded['fsdp_wrapped']}, replicated took_path={replicated['took_path']}; "
        f"{len(shared)} gradients, worst {worst:.2e} @{worst_name}; losses sharded {sharded['losses'][:3]} replicated "
        f"{replicated['losses'][:3]}; worst loss gap {max(loss_gaps, default=math.nan):.2e}; step ms sharded "
        f"{sharded['step_ms']:.1f} replicated {replicated['step_ms']:.1f}"
    )
    checks = {
        "the_sharded_arm_wraps_fsdp2": bool(sharded["fsdp_wrapped"]),
        "the_replicated_arm_takes_the_path": replicated["took_path"],
        "the_same_gradients_are_recorded": set(sharded["gradients"]) == set(replicated["gradients"]) and bool(shared),
        "first_step_losses_match": bool(sharded["losses"])
        and abs(sharded["losses"][0] - replicated["losses"][0]) <= LOSS_REL_TOL * abs(sharded["losses"][0]),
        "first_step_gradients_match": worst <= GRAD_REL_TOL,
        "every_step_loss_stays_close": bool(loss_gaps) and max(loss_gaps) <= LOSS_REL_TOL,
    }
    metrics = {
        "worst_grad_rel_err": worst,
        "worst_loss_rel_gap": max(loss_gaps, default=math.nan),
        "sharded_step_ms": sharded["step_ms"],
        "replicated_step_ms": replicated["step_ms"],
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
