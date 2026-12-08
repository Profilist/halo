#!/usr/bin/env python
"""``HALO_EP_FSDP_REPLICATED`` on 2 GPUs: a tiny Nemotron-H under EP=2, its router and shared experts sharded by FSDP2
with their blocks and reduce-scattered there in place of the in-backward hooks, takes the first step's loss and every
gradient past every reduce bit for bit as the hooked run does under ``full_determinism`` (two ranks sum alike), and
the later losses within a rounding tolerance: AdamWBF16, which EP's mixed parameters require, draws its stochastic
rounding by position within each rank's tensor, so a sharded update takes other noise. A missing or a doubled average
of the router or shared expert would move the first step's gradients by half their value. The sharded run's router
and shared expert weights must be DTensors with no hook left, the experts plain; the hooked run's all plain, hooked.
A repeat of the hooked run is the control that the run itself repeats bit for bit.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_fsdp_replicated.py
"""

import os

import torch
from torch.distributed.tensor import DTensor
from transformers import TrainerCallback
from trl import SFTConfig

from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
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
# Steps 2-4 after updates whose stochastic rounding differs on the sharded weights (a bf16 ULP each).
LOSS_REL_TOL = 5e-3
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


def _arm(ctx, base: str, tokenizer, *, sharded: bool, tag: str):
    ep_layer.EP_FSDP_REPLICATED = sharded
    parallelism = ParallelismConfig(
        ep_size=ctx.world_size, ep_rows_per_device=1, ep_declared_max_length=LENGTH, fp32_grad_reduce=True
    )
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
        # Enabled but never binding: a coefficient of exactly 1 in both runs, whose squared norms sum in other orders.
        max_grad_norm=1e9,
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
    layers = [layer for _, layer in named_ep_layers(trainer.model)]
    replicated = [param for layer in layers for _, param in layer.named_dp_averaged_params()]
    experts = [param for layer in layers for _, param in layer.expert_named_params()]
    layout = {
        "replicated_sharded": bool(replicated) and all(isinstance(param, DTensor) for param in replicated),
        "replicated_plain": bool(replicated) and not any(isinstance(param, DTensor) for param in replicated),
        "experts_plain": bool(experts) and not any(isinstance(param, DTensor) for param in experts),
        "hooked": bool(layers) and all(layer._grad_sync_hooks for layer in layers),
        "unhooked": bool(layers) and not any(layer._grad_sync_hooks for layer in layers),
    }
    record = _Record(trainer.model)
    trainer.add_callback(record)
    trainer.train()
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    result = {"layout": layout, "losses": losses, "gradients": record.gradients}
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


@gpu_test_main(exact_world_size=2, prefix="ep_fsdp_replicated")
def run(ctx):
    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(TINY_MOE_FAMILIES["nemotron_h"], base, tokenizer, seed=SEED)
    barrier()
    hooked = _arm(ctx, base, tokenizer, sharded=False, tag="hooked")
    sharded = _arm(ctx, base, tokenizer, sharded=True, tag="sharded")
    repeat = _arm(ctx, base, tokenizer, sharded=False, tag="repeat")

    control = _differing(hooked, repeat)
    differing = _differing(hooked, sharded)
    first_differing = [entry for entry in differing if entry.startswith("step 0:")]
    log(
        f"fsdp replicated: layout hooked {hooked['layout']} sharded {sharded['layout']}; losses hooked "
        f"{hooked['losses']} sharded {sharded['losses']} repeat {repeat['losses']}; control differs in "
        f"{len(control)} (worst {_worst(hooked, repeat):.2e}), sharded in {len(differing)} (worst "
        f"{_worst(hooked, sharded):.2e}) {differing[:4]}"
    )
    checks = {
        "the_sharded_run_shards_the_router_and_shared_expert": sharded["layout"]["replicated_sharded"],
        "the_sharded_run_leaves_the_experts_out": sharded["layout"]["experts_plain"],
        "the_sharded_run_keeps_no_hook": sharded["layout"]["unhooked"],
        "the_hooked_run_keeps_them_whole_and_hooked": hooked["layout"]["replicated_plain"]
        and hooked["layout"]["hooked"],
        "the_hooked_run_repeats_bit_for_bit": not control and hooked["losses"] == repeat["losses"],
        "the_first_loss_is_bit_identical": bool(hooked["losses"]) and hooked["losses"][0] == sharded["losses"][0],
        "the_first_gradients_are_bit_identical": bool(hooked["gradients"]) and not first_differing,
        "later_losses_agree_to_rounding": len(sharded["losses"]) == len(hooked["losses"])
        and all(abs(a - b) <= LOSS_REL_TOL * abs(a) for a, b in zip(hooked["losses"], sharded["losses"], strict=True)),
    }
    metrics = {
        "first_step_differing_gradients": len(first_differing),
        "last_step_differing_gradients": len(differing) - len(first_differing),
        "worst_gradient_difference": _worst(hooked, sharded),
        "worst_loss_relative_difference": max(
            (abs(a - b) / abs(a) for a, b in zip(hooked["losses"], sharded["losses"], strict=True)), default=0.0
        ),
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
