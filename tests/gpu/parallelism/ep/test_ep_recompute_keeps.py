#!/usr/bin/env python
"""The recompute plan's keeps on 2 GPUs, a tiny Nemotron-H under EP=2 on the quack expert FFN, reentrant
checkpointing, CUDA graphs off. Model level: with every layer and keep unit keeping, the recompute skips the expert
up projection (counted) and the shared expert's, a measured step records every layer's tokens and each MoE layer's keep, and the loss and every gradient are
bit for bit the full recompute's; with every layer's checkpointing off they are bit for bit the never checkpointed
model's. Trainer level: SFT with the plan's callback keeps every MoE layer from step 3 and trains to the same loss at
every step as without it, and with unchecked layers on leaves every layer unchecked and trains within bf16 rounding of
it. The tiny Mamba layers run upstream's mixer, which offers no keep:
the Mamba and FA4 keeps are checked at Lightning's widths in models/test_nemotron_h_recompute_keeps.py.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_recompute_keeps.py
"""

import contextlib
import os
from unittest import mock

import torch
from transformers import TrainerCallback
from transformers.trainer_utils import enable_full_determinism
from trl import SFTConfig

from halo.callbacks.recompute_plan import build_recompute_plan_callback
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels import moe_expert_ffn
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.gradient_checkpointing import RecomputeReading, enable_scoped_gradient_checkpointing, layer_recompute
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.distributed import shared_output_dir
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import NEMOTRON_3_5_LIGHTNING, QWEN3_0_6B
from tests.common.mtp_heads import collate_tokenized_rows, tokenized_rows
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint, tiny_family_model
from tests.common.tokenizers import load_cached_tokenizer, try_cached_tokenizer

SEED = 42
BATCH, SEQ = 2, 256
STEPS = 6
LEARNING_RATE = 1e-4
# An unchecked MoE layer computes its output where the recompute skips it, which moves where bf16 rounds the routing
# weight, so its steps drift from the full recompute's by a few rounding steps.
LOSS_REL_TOL = 1e-2
LIGHTNING_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
ATTENTION = "sdpa"


@contextlib.contextmanager
def _eager_quack_layers():
    """Every block on its eager checkpoint, the experts on the quack FFN at any row count."""
    previous = os.environ.get("HALO_CHECKPOINT_GRAPH_TOKENS")
    os.environ["HALO_CHECKPOINT_GRAPH_TOKENS"] = "0"
    try:
        with (
            mock.patch.object(ep_layer, "EP_CHECKPOINT_GRAPHS", False),
            mock.patch.object(compute, "EXPERT_FFN_ENABLED", True),
        ):
            yield
    finally:
        if previous is None:
            os.environ.pop("HALO_CHECKPOINT_GRAPH_TOKENS")
        else:
            os.environ["HALO_CHECKPOINT_GRAPH_TOKENS"] = previous


@contextlib.contextmanager
def _counted():
    """What a keep skips, counted: the expert up projections."""
    with mock.patch.object(moe_expert_ffn, "_up_projection", wraps=moe_expert_ffn._up_projection) as up:
        yield {"expert_up_projections": up}


def _model_arm(ctx, keeps: bool = False, checkpointing: str = "on") -> dict:
    """A warm step (measured), then a counted step: its loss, gradients and counts. ``checkpointing`` is ``on``,
    ``unchecked`` (the scoped checkpoint installed, every layer's then off) or ``never``."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).to(ctx.device, torch.bfloat16)
    model.config._attn_implementation = ATTENTION
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    if checkpointing != "never":
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    layers = plan_layers(model)
    for layer in layers:
        layer_recompute(layer).keeps = keeps
        layer_recompute(layer).reading = RecomputeReading()
        if checkpointing == "unchecked":
            layer.gradient_checkpointing = False
    ids, labels = random_token_batch(model.get_input_embeddings().num_embeddings, BATCH, SEQ, ctx.device, SEED)
    with _eager_quack_layers(), _counted() as counts:
        for counted in (False, True):
            model.zero_grad(set_to_none=True)
            if counted:
                for counter in counts.values():
                    counter.reset_mock()
            loss = model(input_ids=ids, labels=labels).loss
            loss.backward()
            if not counted:
                torch.cuda.synchronize()  # the readings' CUDA events
                readings = [layer_recompute(layer).reading for layer in layers]
                for layer in layers:
                    layer_recompute(layer).reading = None
                    # The units the warm step's sites named (the shared expert's up projection) keep alike.
                    for unit in layer_recompute(layer).units.values():
                        unit.keeps, unit.reading = keeps, None
        result = {
            "loss": loss.detach(),
            "grads": {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None},
            "counts": {name: counter.call_count for name, counter in counts.items()},
            "readings": [(r.tokens, r.keep_bytes, r.keep_flops) for r in readings],
            "times": [(r.keep_microseconds(), r.recompute_microseconds()) for r in readings],
            "kinds": [layer.block_type for layer in layers],
        }
    del model
    cleanup_memory()
    return result


class _Losses(TrainerCallback):
    def __init__(self):
        self.losses: list[float] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.losses.append(logs["loss"])


def _trainer_arm(ctx, base: str, tokenizer, planned: bool, unchecked: bool = False) -> dict:
    parallelism = ParallelismConfig(ep_size=ctx.world_size, ep_rows_per_device=BATCH, ep_declared_max_length=SEQ)
    model, _ = load_distributed_model(
        base,
        parallelism,
        dtype=torch.bfloat16,
        attn_implementation=ATTENTION,
        trust_remote_code=False,
        use_liger_kernel=False,
    )
    config = SFTConfig(
        output_dir=os.path.join(
            shared_output_dir(ctx), "unchecked" if unchecked else "planned" if planned else "full"
        ),
        max_steps=STEPS,
        per_device_train_batch_size=BATCH,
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
        max_length=SEQ,
        seed=SEED,
    )
    vocab_size = model.config.get_text_config().vocab_size
    rows = tokenized_rows(vocab_size, STEPS * BATCH * ctx.world_size, seed=SEED, length=SEQ, prompt=SEQ // 8)
    # Built before the trainer, as the scripts build it: the trainer takes checkpointing off its arguments.
    plan = build_recompute_plan_callback(config, model, parallelism, DistributedSFTTrainer) if planned else None
    os.environ["HALO_RECOMPUTE_PLAN_UNCHECKED"] = "1" if unchecked else "0"
    with _eager_quack_layers(), _counted() as counts:
        trainer = DistributedSFTTrainer(
            model=model,
            args=config,
            train_dataset=rows,
            processing_class=tokenizer,
            data_collator=collate_tokenized_rows,
            parallelism_config=parallelism,
        )
        if plan is not None:
            trainer.add_callback(plan)
        losses = _Losses()
        trainer.add_callback(losses)
        trainer.train()
        result = {
            "losses": losses.losses,
            "kept": None if plan is None else [plan._entries[entry][1] for entry in plan.kept],
            "unchecked": None if plan is None else plan.unchecked,
            "layers": len(plan_layers(trainer.model)),
            "up_projections": counts["expert_up_projections"].call_count,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
    del trainer, model
    cleanup_memory()
    return result


@gpu_test_main(exact_world_size=2, prefix="ep_recompute_keeps")
def run(ctx):
    enable_full_determinism(SEED)
    checks, metrics = {}, {}

    full = _model_arm(ctx)
    kept = _model_arm(ctx, keeps=True)
    never = _model_arm(ctx, checkpointing="never")
    unchecked = _model_arm(ctx, checkpointing="unchecked")
    kinds = kept["kinds"]
    moe = kinds.count("moe")
    keeping = [index for index, kind in enumerate(kinds) if kind == "moe"]
    same_grads = full["grads"].keys() == kept["grads"].keys() and all(
        torch.equal(kept["grads"][name], grad) for name, grad in full["grads"].items()
    )
    worst = max(
        ((kept["grads"][n].float() - g.float()).abs().max().item() for n, g in full["grads"].items()), default=0.0
    )
    log(f"model level: kinds {kinds}, counts full {full['counts']} kept {kept['counts']}, worst grad diff {worst:.3e}")
    log(f"readings (tokens, keep bytes, keep flops): {kept['readings']}")
    checks["the_full_recompute_runs_every_up_projection_twice"] = full["counts"] == {"expert_up_projections": 2 * moe}
    checks["the_kept_recompute_skips_each_up_projection"] = kept["counts"] == {"expert_up_projections": moe}
    checks["a_measured_step_reads_every_layer_and_each_keep"] = all(
        tokens == BATCH * SEQ and (nbytes > 0 and flops > 0) == (index in keeping)
        for index, (tokens, nbytes, flops) in enumerate(kept["readings"])
    )
    # The plan prices an uncheck by the recompute time past what the layer's kept entries save, so each MoE layer's
    # timed rebuild (its routed up projection, rebuilt under the full recompute) must lie inside its recompute's time.
    log(f"full recompute (keep us, recompute us): {full['times']}")
    checks["a_measured_step_times_each_rebuild_inside_its_recompute"] = all(
        (0 < keep_us < recompute_us) if index in keeping else (keep_us == 0 and recompute_us > 0)
        for index, (keep_us, recompute_us) in enumerate(full["times"])
    )
    checks["the_loss_is_the_same"] = torch.equal(kept["loss"], full["loss"])
    checks["every_gradient_is_the_same"] = same_grads
    metrics["worst_grad_abs_diff"] = worst
    checks["unchecked_layers_run_each_up_projection_once"] = unchecked["counts"] == {"expert_up_projections": moe}
    checks["unchecked_layers_are_bit_for_bit_the_never_checkpointed_model"] = torch.equal(
        unchecked["loss"], never["loss"]
    ) and all(torch.equal(unchecked["grads"][name], grad) for name, grad in never["grads"].items())

    tokenizer = try_cached_tokenizer(QWEN3_0_6B) or load_cached_tokenizer(
        NEMOTRON_3_5_LIGHTNING, revision=LIGHTNING_REVISION
    )
    base = os.path.join(shared_output_dir(ctx), "base")
    if is_global_main_process():
        build_tiny_family_checkpoint(TINY_MOE_FAMILIES["nemotron_h"], base, tokenizer, seed=SEED)
    barrier()
    trained_full = _trainer_arm(ctx, base, tokenizer, planned=False)
    trained_kept = _trainer_arm(ctx, base, tokenizer, planned=True)
    trained_unchecked = _trainer_arm(ctx, base, tokenizer, planned=True, unchecked=True)
    log(
        f"trainer level: kept {trained_kept['kept']} of {trained_kept['layers']} layers, up projections "
        f"{trained_full['up_projections']} / {trained_kept['up_projections']}, losses full {trained_full['losses']} "
        f"planned {trained_kept['losses']}, "
        f"peak {trained_full['peak_gib']:.3f} / {trained_kept['peak_gib']:.3f} GiB"
    )
    # Each MoE layer's own keep (the routed experts' up projection) and its shared expert's unit.
    offering = sorted([str(index) for index in keeping] + [f"{index}.mlp_up_projection" for index in keeping])
    checks["the_plan_keeps_every_offering_layer_of_a_roomy_run"] = sorted(trained_kept["kept"]) == offering
    # From step 3 on each MoE layer's recompute takes its first pass's up projection (the kernel warm-ups count alike).
    checks["the_planned_steps_replay"] = trained_full["up_projections"] - trained_kept["up_projections"] == (
        (STEPS - 2) * moe
    )
    checks["every_step_loss_is_the_same"] = (
        len(trained_full["losses"]) == STEPS and trained_kept["losses"] == trained_full["losses"]
    )
    gaps = [abs(a - b) / abs(b) for a, b in zip(trained_unchecked["losses"], trained_full["losses"], strict=True)]
    log(f"unchecked: {trained_unchecked['unchecked']} unchecked, losses {trained_unchecked['losses']}")
    checks["the_plan_leaves_every_layer_of_a_roomy_run_unchecked"] = trained_unchecked["unchecked"] == list(
        range(trained_unchecked["layers"])
    )
    # From step 3 the unchecked steps run no recompute, and leave the expert output's rounding where it was.
    checks["the_unchecked_steps_run_no_recompute"] = trained_full["up_projections"] - trained_unchecked[
        "up_projections"
    ] == ((STEPS - 2) * moe)
    checks["every_unchecked_step_loss_stays_close"] = (
        trained_unchecked["losses"][:2] == trained_full["losses"][:2] and max(gaps) <= LOSS_REL_TOL
    )
    metrics["losses"] = trained_kept["losses"]
    metrics["unchecked_loss_gap"] = max(gaps)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
