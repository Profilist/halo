#!/usr/bin/env python
"""The DeepEP dispatch changes on 2 GPUs: a tiny Nemotron-H under EP=2, whose hidden width is off the 256-column wire
multiple, trains bit for bit under ``full_determinism`` with both dispatches sending unpadded rows
(``HALO_EP_UNPADDED_DISPATCH``) and the forward dispatch on 64 SMs (``HALO_DEEPEP_DISPATCH_NUM_SMS``) as with padded
rows on the automatic count: every step's loss and every gradient of the first and last steps. A repeat of the old
settings is the control that the run itself repeats bit for bit.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_deepep_dispatch_width.py
"""

import os

import torch
from transformers import TrainerCallback
from trl import SFTConfig

from halo.distributed.expert_parallel.deepep import backends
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


def _arm(ctx, base: str, tokenizer, *, new: bool, tag: str):
    backends.EP_UNPADDED_DISPATCH = new
    backends.DEEPEP_DISPATCH_NUM_SMS = 64 if new else 0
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
    units = []
    record = _Record(trainer.model)
    trainer.add_callback(record)
    trainer.train()
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    result = {"units": units, "losses": losses, "gradients": record.gradients}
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


@gpu_test_main(exact_world_size=2, prefix="ep_deepep_dispatch_width")
def run(ctx):
    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(TINY_MOE_FAMILIES["nemotron_h"], base, tokenizer, seed=SEED)
    barrier()
    plain = _arm(ctx, base, tokenizer, new=False, tag="plain")
    unpadded = _arm(ctx, base, tokenizer, new=True, tag="unpadded")
    repeat = _arm(ctx, base, tokenizer, new=False, tag="repeat")

    control = _differing(plain, repeat)
    differing = _differing(plain, unpadded)
    log(
        f"dispatch: plain {len(plain['units'])} groups, unpadded {len(unpadded['units'])}; losses plain "
        f"{plain['losses']} unpadded {unpadded['losses']} repeat {repeat['losses']}; control differs in "
        f"{len(control)} (worst {_worst(plain, repeat):.2e}), unpadded in {len(differing)} (worst "
        f"{_worst(plain, unpadded):.2e}) {differing[:4]}"
    )
    log(f"  plain units {plain['units']}")
    log(f"  unpadded units {unpadded['units']}")
    checks = {
        "the_plain_run_repeats_bit_for_bit": not control and plain["losses"] == repeat["losses"],
        "every_loss_is_bit_identical": bool(plain["losses"]) and plain["losses"] == unpadded["losses"],
        "first_and_last_gradients_are_bit_identical": bool(plain["gradients"]) and not differing,
    }
    metrics = {
        "plain_groups": len(plain["units"]),
        "unpadded_groups": len(unpadded["units"]),
        "differing_gradients": len(differing),
        "worst_gradient_difference": _worst(plain, unpadded),
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
