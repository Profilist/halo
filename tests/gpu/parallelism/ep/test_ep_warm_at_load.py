#!/usr/bin/env python
"""``HALO_EP_WARM_AT_LOAD`` on 2 GPUs: with it, every EP layer of a tiny Nemotron-H under EP=2 has its expert kernels
warmed when the load returns, before any forward; without it, none has. Both train bit for bit (every step's loss and
every gradient of the first and last steps), and a repeat without it is the control. Step 1's time is logged for each.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_warm_at_load.py
"""

import os

import torch
from transformers import TrainerCallback
from trl import SFTConfig

from halo.distributed.expert_parallel.moe_layer import layer as layer_module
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


def _arm(ctx, base: str, tokenizer, *, warm: bool, tag: str) -> dict:
    layer_module.WARM_EP_AT_LOAD = warm
    parallelism = ParallelismConfig(ep_size=ctx.world_size, ep_rows_per_device=1, ep_declared_max_length=LENGTH)
    model, _ = load_distributed_model(
        base, parallelism, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=False,
        use_liger_kernel=True,
    )  # fmt: skip
    warmed = [layer._expert_kernels_warmed for _, layer in named_ep_layers(model)]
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
    trainer.train()
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    result = {"losses": losses, "gradients": record.gradients, "warmed": warmed}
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


def _same(first: dict, second: dict) -> bool:
    return bool(first["losses"]) and first["losses"] == second["losses"] and not _differing(first, second)


@gpu_test_main(exact_world_size=2, prefix="ep_warm_at_load")
def run(ctx):
    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(TINY_NEMOTRON_H_NO_LATENT_FAMILY, base, tokenizer, seed=SEED)
    barrier()
    cold = _arm(ctx, base, tokenizer, warm=False, tag="first_forward")
    warmed = _arm(ctx, base, tokenizer, warm=True, tag="at_load")
    repeat = _arm(ctx, base, tokenizer, warm=False, tag="repeat")
    log(
        f"warm at load: warmed at load {warmed['warmed']} against {cold['warmed']}; losses {cold['losses']} / "
        f"{warmed['losses']}; differing {_differing(cold, warmed)[:4]}"
    )
    checks = {
        "every_layer_is_warmed_at_load": bool(warmed["warmed"]) and all(warmed["warmed"]),
        "no_layer_is_warmed_at_load_without_it": not any(cold["warmed"]),
        "the_plain_run_repeats_bit_for_bit": _same(cold, repeat),
        "warming_at_load_trains_bit_for_bit": _same(cold, warmed),
    }
    return {"checks": checks, "metrics": {"layers": len(warmed["warmed"])}}


if __name__ == "__main__":
    run()
