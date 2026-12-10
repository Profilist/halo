#!/usr/bin/env python
"""``HALO_EP_FINAL_MOE_SCORED_ROWS`` over DeepEP on two ranks: Nemotron-H's last MoE block dispatches only the rows the
fused loss scores. Over steps with an optimizer step between them, under the scoped reentrant checkpoint, every loss
stays within bf16 rounding of routing every row (bitwise where the expert GEMMs' rows are independent of their count),
every gradient within bf16 summation order of it, the expert-load counts are equal, and the final layer sends fewer rows
while every earlier layer sends all of them. On SM100 and SM103, where the dispatch can stay on the device, the
sync-free dispatch (the CUDA-graph budget) routes every row with the knob on.

``--expert-path`` picks torch's grouped GEMMs or the quack expert FFN.

The negative control routes the scored rows to no expert instead, which the loss and gradient checks must catch.
"""

import argparse
import contextlib
from unittest import mock

import torch
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH = 2
SEQ = 512
STEPS = 4
BIAS_SCALE = 0.05
# bf16 weight gradients summed over fewer (all-zero) rows in another tile order, and the loss of rows a GEMM tile choice
# may round apart.
GRAD_REL_TOL = 2e-3
LOSS_REL_TOL = 1e-3


def _model(ctx):
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "nemotron_h" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    generator = torch.Generator().manual_seed(SEED)
    for _, layer in named_ep_layers(model):
        if layer.enable_bias_balancing():
            layer.balancing_biases = (torch.randn(layer.num_experts, generator=generator) * BIAS_SCALE).to(ctx.device)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def _batch(vocab: int, ctx, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every fourth label masked, plus a prompt span of a third of each row, as a chat row's prompt is."""
    ids, labels = random_token_batch(vocab, BATCH, SEQ, ctx.device, SEED + step + 100 * ctx.rank)
    labels[:, : SEQ // 3] = -100
    return ids, labels


def _train(ctx, *, scored_only: bool, sync_free: bool = False, control: bool = False) -> list[dict]:
    records = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(ep_layer, "EP_FINAL_MOE_SCORED_ROWS", scored_only))
        stack.enter_context(mock.patch.object(ep_layer, "EP_SYNC_FREE_DISPATCH", sync_free))
        stack.enter_context(mock.patch.object(ep_layer, "EP_CHECKPOINT_GRAPHS", False))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_ENABLED", ARGS.expert_path == "quack"))
        if control:
            scored_rows = cross_entropy.get_scored_rows
            stack.enter_context(
                mock.patch.object(
                    ep_layer, "get_scored_rows", lambda: None if scored_rows() is None else ~scored_rows()
                )
            )
        model = _model(ctx)
        layers = [layer for _, layer in named_ep_layers(model)]
        sent: dict[int, list[int]] = {index: [] for index in range(len(layers))}
        for index, layer in enumerate(layers):
            dispatch = layer.dispatcher.dispatch

            def spy(x, topk_idx, topk_weights, _dispatch=dispatch, _index=index, **kwargs):
                sent[_index].append(int((topk_idx >= 0).any(1).sum()))
                return _dispatch(x, topk_idx, topk_weights, **kwargs)

            layer.dispatcher.dispatch = spy
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, foreach=False)
        vocab = model.get_input_embeddings().num_embeddings
        for step in range(STEPS):
            ids, labels = _batch(vocab, ctx, step)
            loss = model(input_ids=ids, labels=labels).loss
            loss.backward()
            records.append(
                {
                    "loss": loss.detach(),
                    "grads": {n: p.grad.float().clone() for n, p in model.named_parameters() if p.grad is not None},
                    "counts": [layer.expert_load_counter.clone() for layer in layers],
                    "sent": {index: list(rows) for index, rows in sent.items()},
                    "scored": int((labels[:, 1:] != -100).sum()),
                }
            )
            for rows in sent.values():
                rows.clear()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            for layer in layers:
                layer.expert_load_counter.zero_()
    return records


parser = argparse.ArgumentParser()
parser.add_argument("--expert-path", choices=("torch", "quack"), default="torch")
ARGS = parser.parse_args()


@gpu_test_main(exact_world_size=2, prefix="ep_final_moe_scored_rows")
def run(ctx):
    enable_full_determinism(SEED)
    checks, metrics = {}, {}
    full = _train(ctx, scored_only=False)
    scored = _train(ctx, scored_only=True)
    last = len(full[0]["sent"]) - 1
    for step, (f, s) in enumerate(zip(full, scored, strict=True)):
        worst = max(fro_rel_err(s["grads"][n], f["grads"][n]) for n in f["grads"] if f["grads"][n].norm() > 0)
        log(
            f"step {step + 1}: loss all rows {f['loss'].item():.6f} scored rows {s['loss'].item():.6f}; worst gradient "
            f"rel err {worst:.2e}; final layer sent {f['sent'][last]} -> {s['sent'][last]} of {s['scored']} scored"
        )
        metrics[f"step{step + 1}_worst_grad_rel_err"] = worst
        metrics[f"step{step + 1}_loss_bitwise"] = torch.equal(s["loss"], f["loss"])
        checks[f"step{step + 1}_loss_within_tolerance"] = abs(
            s["loss"].item() - f["loss"].item()
        ) <= LOSS_REL_TOL * abs(f["loss"].item())
        checks[f"step{step + 1}_grads_within_tolerance"] = (
            s["grads"].keys() == f["grads"].keys() and worst <= GRAD_REL_TOL
        )
        checks[f"step{step + 1}_expert_load_equal"] = all(
            torch.equal(a, b) for a, b in zip(s["counts"], f["counts"], strict=True)
        )
        # Each pass that dispatches counts: the first pass and the recompute's replay.
        checks[f"step{step + 1}_final_layer_sends_scored_rows_only"] = set(s["sent"][last]) == {s["scored"]} and set(
            f["sent"][last]
        ) == {BATCH * SEQ}
        checks[f"step{step + 1}_earlier_layers_send_every_row"] = all(
            set(s["sent"][index]) == {BATCH * SEQ} for index in range(last)
        )
    if torch.cuda.get_device_capability()[0] == 10:
        sync_free = _train(ctx, scored_only=True, sync_free=True)
        checks["sync_free_routes_every_row"] = all(set(r["sent"][last]) == {BATCH * SEQ} for r in sync_free)
    control = _train(ctx, scored_only=True, control=True)[0]
    control_worst = max(
        fro_rel_err(control["grads"][n], full[0]["grads"][n])
        for n in full[0]["grads"]
        if full[0]["grads"][n].norm() > 0
    )
    metrics["control_worst_grad_rel_err"] = control_worst
    checks["control_wrong_rows_fail_the_checks"] = control_worst > GRAD_REL_TOL and abs(
        control["loss"].item() - full[0]["loss"].item()
    ) > LOSS_REL_TOL * abs(full[0]["loss"].item())
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
