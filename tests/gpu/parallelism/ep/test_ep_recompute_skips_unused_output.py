#!/usr/bin/env python
"""A reentrant recompute of an EP layer, whose replayed combine never reads the expert output, builds the output's
backward without computing it: no down-projection GEMM runs, and the loss and every gradient match the same step
without checkpointing. A non-reentrant recompute refills the original graph, so it computes the output as before.
GEMMs are counted on torch's grouped path and on the quack expert FFN, which Nemotron-H takes here on B200/B300, forced
on at any receive size. ``--dispatch sync_free`` runs Nemotron-H's short-forward dispatch, its receive counts on the
device and its receive padded to the worst case, which the quack expert FFN runs over to the device row count. The
blocks run their eager checkpoints, as CUDA graph captures would add their warm-up's GEMMs to the count.

The negative control drops the routing weight's gradient from the recompute's activation scaling (the quack FFN's
routing weights), which the gradient check must catch.
"""

import argparse
import contextlib
from unittest import mock

import torch
import torch.nn.functional as F
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_layer
from halo.distributed.expert_parallel.families import nemotron_h as nemotron_h_layer
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels import moe_expert_ffn
from halo.kernels.moe_gate_scale import gate_scaled
from halo.models.gradient_checkpointing import active_recompute_scope, enable_scoped_gradient_checkpointing
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH, SEQ = 2, 128
# The recompute rounds the routing weight into the activation rather than into the gradient: a tiny bf16 model's
# cancelling sums (GptOss's router bias) move by up to 2e-2, while a lost gradient path is off by its whole norm.
GRAD_REL_TOL = 5e-2
LOSS_REL_TOL = 1e-3
# The modules that import the routing-weight kernel by name.
GATE_SCALE_IMPORTERS = (compute, nemotron_h_layer, gpt_oss_layer)


class _GroupedGemmCounter:
    """Grouped GEMM launches by pass: the checkpoint's original pass, its recompute, or neither (the backward); torch's
    and the quack expert FFN's alike."""

    def __init__(self):
        self.counts = {"original": 0, "recompute": 0, "neither": 0}

    def count(self, gemm):
        def counted(*args, **kwargs):
            scope = active_recompute_scope()
            self.counts["neither" if scope is None else "recompute" if scope.is_recompute else "original"] += 1
            return gemm(*args, **kwargs)

        return counted

    def patches(self) -> list:
        patches = [mock.patch.object(F, "grouped_mm", self.count(F.grouped_mm))]
        if moe_expert_ffn._quack() is not None:
            patches += [
                mock.patch.object(moe_expert_ffn, name, self.count(getattr(moe_expert_ffn, name)))
                for name in ("_gemm", "_epilogue_gemm")
            ]
        return patches


def _expert_ffn_without_weight_gradient(x, weights, *args, **kwargs):
    return moe_expert_ffn.expert_ffn(x, weights.detach(), *args, **kwargs)


def _step(ctx, family: str, checkpointing: bool | None, *, control: bool = False):
    """``checkpointing``: None runs without, else it is ``use_reentrant``. The first step warms the expert kernels; the
    second is the one counted and returned."""
    with (
        mock.patch.object(ep_layer, "EP_CHECKPOINT_GRAPHS", False),
        mock.patch.object(ep_layer, "EP_SYNC_FREE_DISPATCH", ARGS.dispatch == "sync_free"),
    ):
        return _counted_step(ctx, family, checkpointing, control=control)


def _counted_step(ctx, family: str, checkpointing: bool | None, *, control: bool):
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    if checkpointing is not None:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": checkpointing})
    model.train()
    ids, labels = random_token_batch(model.get_input_embeddings().num_embeddings, BATCH, SEQ, ctx.device, SEED)
    counter = _GroupedGemmCounter()
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_ENABLED", True))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_MIN_ROWS_PER_GROUP", 0))
        # Forced on: only Nemotron-H skips by default, and this checks the skip on every family.
        stack.enter_context(mock.patch.object(compute, "RECOMPUTE_OUTPUT_SKIP", True))
        if control:
            for module in GATE_SCALE_IMPORTERS:
                stack.enter_context(
                    mock.patch.object(module, "gate_scaled", lambda h, w, **kw: gate_scaled(h, w.detach(), **kw))
                )
            stack.enter_context(mock.patch.object(compute, "expert_ffn", _expert_ffn_without_weight_gradient))
        for counted in (False, True):
            model.zero_grad(set_to_none=True)
            with contextlib.ExitStack() as counting:
                if counted:
                    for patch in counter.patches():
                        counting.enter_context(patch)
                loss = model(input_ids=ids, labels=labels).loss
                loss.backward()
    grads = {name: p.grad.float().clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads, counter.counts, len(named_ep_layers(model))


def _worst_grad_err(grads: dict, reference: dict) -> tuple[float, str]:
    if grads.keys() != reference.keys():
        return float("inf"), f"parameter sets differ: {sorted(grads.keys() ^ reference.keys())[:4]}"
    return max(
        ((fro_rel_err(grads[name], ref), name) for name, ref in reference.items() if ref.norm() > 0),
        default=(float("inf"), "no gradient"),
    )


parser = argparse.ArgumentParser()
parser.add_argument("--family", choices=sorted(TINY_MOE_FAMILIES), required=True)
parser.add_argument("--dispatch", choices=("synced", "sync_free"), default="synced")
ARGS = parser.parse_args()


@gpu_test_main(exact_world_size=2, prefix="ep_recompute_skips_unused_output")
def run(ctx):
    enable_full_determinism(SEED)
    ref_loss, ref_grads, ref_counts, layers = _step(ctx, ARGS.family, None)
    checks, metrics = {"has_ep_layers": layers > 0}, {}
    for label, reentrant, skipped in (("reentrant", True, layers), ("non_reentrant", False, 0)):
        loss, grads, counts, _ = _step(ctx, ARGS.family, reentrant)
        worst, name = _worst_grad_err(grads, ref_grads)
        log(
            f"{ARGS.family} {label}: grouped GEMMs {counts}, loss {loss:.6f} vs {ref_loss:.6f}, worst {worst:.2e} @{name}"
        )
        checks[f"{label}_recompute_skips_one_gemm_per_layer"] = counts["recompute"] == counts["original"] - skipped
        checks[f"{label}_loss_matches_no_checkpointing"] = abs(loss - ref_loss) <= LOSS_REL_TOL * abs(ref_loss)
        checks[f"{label}_grads_match_no_checkpointing"] = worst <= GRAD_REL_TOL
        metrics[f"{label}_worst_grad_rel_err"] = worst
    _, grads, _, _ = _step(ctx, ARGS.family, True, control=True)
    worst, name = _worst_grad_err(grads, ref_grads)
    log(f"{ARGS.family} control: worst {worst:.2e} @{name}")
    checks["control_without_the_weight_gradient_fails_the_gradient_check"] = worst > GRAD_REL_TOL
    metrics["control_worst_grad_rel_err"] = worst
    checks["no_checkpointing_runs_no_recompute"] = ref_counts["recompute"] == 0 and ref_counts["original"] == 0
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
