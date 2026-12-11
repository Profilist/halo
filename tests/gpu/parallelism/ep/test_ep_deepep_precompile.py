#!/usr/bin/env python
"""``HALO_DEEPEP_PRECOMPILE`` on 2 GPUs: a tiny Nemotron-H under EP=2, each arm a fresh pair of ranks over an empty
DeepEP JIT cache. Under ``full_determinism`` the arm whose kernels the load precompiled trains bit for bit as the one
DeepEP compiled in step 1 (every step's loss and every gradient of the first and last steps; a second stock arm is the
control), and its steps add no entry to the cache. A default arm, sync-free dispatches inside graphed checkpoints,
adds none either, and the first step reports no unplanned kernel in either.

Usage:
    HALO_TEST_NPROC=2 python tests/gpu/parallelism/ep/test_ep_deepep_precompile.py
"""

import argparse
import os
import sys
import threading
from pathlib import Path

import torch
from transformers import TrainerCallback
from trl import SFTConfig

from halo import fallbacks
from halo.distributed.expert_parallel.deepep import backends
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_int
from halo.model_loading.parallel.loader import load_distributed_model
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.entry_scripts import run_launch
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import NEMOTRON_3_5_LIGHTNING, QWEN3_0_6B
from tests.common.mtp_heads import collate_tokenized_rows, tokenized_rows
from tests.common.ports import free_port
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint
from tests.common.tokenizers import load_cached_tokenizer, try_cached_tokenizer

SEED = 42
STEPS = 4
LENGTH = 1024
LEARNING_RATE = 1e-4
LIGHTNING_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
NPROC = env_int("HALO_TEST_NPROC", 2)
# (precompile, full_determinism) per arm.
ARMS = {
    "stock": (False, True),
    "precompiled": (True, True),
    "stock_repeat": (False, True),
    "default": (True, False),
}


def _whole(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor().detach() if hasattr(tensor, "full_tensor") else tensor.detach()


def _tokenizer():
    return try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )


def _entries(cache: Path) -> set[str]:
    """DeepEP's cache entries but the barrier, which teardown builds."""
    root = cache / "cache"
    return {p.name for p in root.iterdir() if not p.name.startswith("kernel.barrier.")} if root.is_dir() else set()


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


def _arm(ctx, root: Path, tag: str) -> dict:
    """One arm on this pair of ranks; rank 0 saves what it saw to ``root/<tag>.pt``."""
    precompile, deterministic = ARMS[tag]
    cache = Path(os.environ["EP_JIT_CACHE_DIR"])
    if deterministic:
        # What parse_script_args sets for a full_determinism config, before the load reads it.
        os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    parallelism = ParallelismConfig(ep_size=ctx.world_size, ep_rows_per_device=1, ep_declared_max_length=LENGTH)
    model, _ = load_distributed_model(
        str(root / "base"),
        parallelism,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=False,
        use_liger_kernel=False,
    )
    for thread in threading.enumerate():
        if thread.name == "deepep-precompile":
            thread.join()
    barrier()
    at_load = _entries(cache)

    sync_free = []
    dispatch_forward = backends._ElasticBackend.dispatch_forward

    def recording(self, *args, **kwargs):
        sync_free.append(bool(kwargs.get("sync_free")))
        return dispatch_forward(self, *args, **kwargs)

    backends._ElasticBackend.dispatch_forward = recording
    config = SFTConfig(
        output_dir=str(root / tag),
        max_steps=STEPS,
        per_device_train_batch_size=1,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="constant",
        max_grad_norm=1.0,
        bf16=True,
        full_determinism=deterministic,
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
        processing_class=_tokenizer(),
        data_collator=collate_tokenized_rows,
        parallelism_config=parallelism,
    )
    record = _Record(trainer.model)
    trainer.add_callback(record)
    trainer.train()
    barrier()
    # A block that replayed as CUDA graphs holds its capture.
    graphed = any(
        getattr(getattr(module, "_checkpoint_graphs", None), "captured", None) is not None
        for module in trainer.model.modules()
    )
    result = {
        "precompile": precompile,
        "losses": [entry["loss"] for entry in trainer.state.log_history if "loss" in entry],
        "gradients": record.gradients,
        "at_load": at_load,
        "after": _entries(cache),
        "missed": "deepep-precompile-missed" in fallbacks._tallies,
        "sync_free_dispatches": sum(sync_free),
        "dispatches": len(sync_free),
        "graphed": graphed,
    }
    if is_global_main_process():
        torch.save(result, root / f"{tag}.pt")
    backends._ElasticBackend.dispatch_forward = dispatch_forward
    del trainer, model, record
    cleanup_memory()
    return {"checks": {"arm_trained_every_step": len(result["losses"]) == STEPS}}


def _differing(first: dict, second: dict) -> list[str]:
    differing = []
    for step in (0, STEPS - 1):
        a, b = first["gradients"].get(step, {}), second["gradients"].get(step, {})
        if set(a) != set(b):
            differing.append(f"step {step}: different gradient sets")
        differing += [f"step {step}: {name}" for name in sorted(set(a) & set(b)) if not torch.equal(a[name], b[name])]
    return differing


def _driver(ctx) -> dict:
    """Builds the checkpoint, runs each arm as its own ranks over its own empty DeepEP cache, and judges them."""
    root = Path(ctx.output_dir)
    build_tiny_family_checkpoint(TINY_MOE_FAMILIES["nemotron_h"], str(root / "base"), _tokenizer(), seed=SEED)
    results, checks = {}, {}
    for tag, (precompile, _) in ARMS.items():
        # Read by the arm's ranks at import: its switch, and a cache of its own that starts empty.
        os.environ["EP_JIT_CACHE_DIR"] = str(root / f"jit_{tag}")
        os.environ["HALO_DEEPEP_PRECOMPILE"] = str(int(precompile))
        argv = [
            "torchrun",
            f"--nproc_per_node={NPROC}",
            f"--master_port={free_port()}",
            __file__,
            "--arm",
            tag,
            "--root",
            str(root),
        ]
        launch = run_launch(argv)
        checks[f"{tag}_exits_cleanly"] = launch.returncode == 0
        if launch.returncode != 0 or not (root / f"{tag}.pt").is_file():
            return {"checks": checks}
        results[tag] = torch.load(root / f"{tag}.pt", weights_only=False)

    stock, precompiled, repeat, default = (results[tag] for tag in ARMS)
    for tag, result in results.items():
        log(
            f"{tag}: losses {result['losses']}, {len(result['at_load'])} entries at load, "
            f"{len(result['after'] - result['at_load'])} added by the steps, {result['sync_free_dispatches']}/"
            f"{result['dispatches']} dispatches sync-free, graphed {result['graphed']}, missed {result['missed']}"
        )
    control, differing = _differing(stock, repeat), _differing(stock, precompiled)
    log(f"control differs in {len(control)}, precompiled in {len(differing)}: {differing[:4]}")
    checks |= {
        "the_stock_arm_starts_cold_and_compiles_in_its_steps": not stock["at_load"] and bool(stock["after"]),
        "the_stock_run_repeats_bit_for_bit": not control and stock["losses"] == repeat["losses"],
        "precompiled_losses_are_bit_identical": bool(stock["losses"]) and stock["losses"] == precompiled["losses"],
        "precompiled_gradients_are_bit_identical": bool(stock["gradients"]) and not differing,
        "the_load_precompiled_every_kernel_the_stock_steps_built": stock["after"] <= precompiled["at_load"],
        "the_precompiled_steps_compile_nothing": precompiled["after"] == precompiled["at_load"],
        "the_default_steps_compile_nothing": bool(default["at_load"]) and default["after"] == default["at_load"],
        "the_default_arm_dispatches_sync_free_in_graphed_blocks": default["sync_free_dispatches"] > 0
        and default["graphed"],
        "no_arm_reports_an_unplanned_kernel": not precompiled["missed"] and not default["missed"],
    }
    metrics = {
        "stock_kernels": len(stock["after"]),
        "precompiled_kernels": len(precompiled["at_load"]),
        "default_kernels": len(default["at_load"]),
        "differing_gradients": len(differing),
    }
    return {"checks": checks, "metrics": metrics}


parser = argparse.ArgumentParser()
parser.add_argument("--arm", choices=tuple(ARMS))
parser.add_argument("--root", type=Path)
ARGS, _ = parser.parse_known_args(sys.argv[1:])


@gpu_test_main(exact_world_size=2, prefix="ep_deepep_precompile_arm")
def run_arm(ctx):
    return _arm(ctx, ARGS.root, ARGS.arm)


@gpu_test_main(prefix="ep_deepep_precompile", partial_state=False, process_group=False)
def run(ctx):
    return _driver(ctx)


if __name__ == "__main__":
    run_arm() if ARGS.arm else run()
