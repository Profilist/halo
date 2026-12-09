#!/usr/bin/env python
"""Nemotron-H's EP MoE blocks replayed as CUDA graphs under the scoped reentrant checkpoint, their dispatch keeping the
receive counts on the device: over steps of fresh routings with an optimizer step between them, every loss, gradient
and expert-load count equals the eager checkpoint's on the same sync-free dispatch bit for bit, and the host-synced
dispatch's loss and gradients to a tolerance a padding row leaking into them would break; the MoE blocks replay from
the second step. Steps whose rows differ in length across ranks run eagerly on every rank, so no rank replays a call
another runs eagerly, and still match the eager run; so do steps whose rows hold the same tokens in another shape on
one rank, and a no-grad forward at another capacity leaves the graphs in place.

``--expert-path`` picks torch's grouped GEMMs or the quack expert FFN, which then runs over the padded receive too;
``--seq`` the row length (two rows a step), 2,048 for the 4,096-token sync-free budget.
The MoE blocks' graphs run their forward with grad and their backward, holding the activations (the default), with
every run's recompute computing the expert output (``HALO_EP_RECOMPUTE_OUTPUT_SKIP=0``) as a recompute-free backward
does; or with ``--graphs-recompute`` (``HALO_EP_GRAPHS_NO_RECOMPUTE=0``) their first pass and their recompute.

The negative control replays the forward graph of one step's first pass for the next step's input, which the loss check
must catch.
"""

import argparse
import contextlib
from unittest import mock

import torch
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.expert_parallel.deepep.capacity import ep_dispatch_capacity
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_pinned
from halo.models import checkpoint_graphs
from halo.models.families import nemotron_h
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH = 2
STEPS = 6
BIAS_SCALE = 0.05
# The kit's loss check at step 1, for the host-synced dispatch, whose grouped GEMMs take other tile shapes; a padding row
# leaking into a weight gradient would be off by its whole norm.
LOSS_REL_TOL = 1e-2
GRAD_REL_TOL = 1e-2


def _model(ctx):
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    generator = torch.Generator().manual_seed(SEED)
    for _, layer in named_ep_layers(model):
        if layer.enable_bias_balancing():
            layer.balancing_biases = (torch.randn(layer.num_experts, generator=generator) * BIAS_SCALE).to(ctx.device)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def _moe_nodes(outputs) -> list[str]:
    return [type(output.grad_fn).__name__ for output in outputs]


def _train(ctx, mode: str, *, shape_by_step=None, no_grad_before=None, control: bool = False):
    """``mode``: ``graphs`` (sync-free dispatch, MoE blocks graphed), ``sync_free`` (sync-free dispatch, eager) or
    ``synced`` (host-synced dispatch, eager). ``shape_by_step(step)`` gives the step's ``(batch, seq)``;
    ``no_grad_before`` maps a step to the ``(batch, seq)`` of a no-grad forward run before it. Per step: the loss, the
    gradients, the expert-load counts, the MoE blocks' backward nodes and whether a graph still holds the replayed
    parameters."""
    records = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(ep_layer, "EP_GRAPHS_NO_RECOMPUTE", not ARGS.graphs_recompute))
        if not ARGS.graphs_recompute:
            stack.enter_context(mock.patch.object(compute, "RECOMPUTE_OUTPUT_SKIP", False))
        stack.enter_context(mock.patch.object(ep_layer, "EP_CHECKPOINT_GRAPHS", mode == "graphs"))
        stack.enter_context(mock.patch.object(ep_layer, "EP_SYNC_FREE_DISPATCH", mode != "synced"))
        # Every step's capacity within the budget and the checkpoint graphs' limit, the reshaped steps' twice-longer
        # rows among them.
        longest = ep_dispatch_capacity(2 * BATCH * SEQ)
        stack.enter_context(mock.patch.object(ep_layer, "EP_SYNC_FREE_TOKENS", longest))
        limit = max(longest, checkpoint_graphs.DEFAULT_GRAPH_TOKENS)
        # Pinned, not mock.patch.dict: restoring the whole environment would drop DeepEP's process-global settings
        # (EP_DISABLE_GIN), which the first run sets once, and the next run's arena would ask for Gin.
        stack.enter_context(env_pinned("HALO_CHECKPOINT_GRAPH_TOKENS", str(limit)))
        # Graphed blocks take the residual norm kernel from 1,024 tokens, eager ones from 8,192; an MoE block has graphs
        # only in the graphed run, so every block takes the kernel from 1,024 here and the runs compute the same thing.
        stack.enter_context(
            mock.patch.object(nemotron_h, "_RESIDUAL_NORM_MIN_TOKENS", nemotron_h._RESIDUAL_NORM_GRAPH_MIN_TOKENS)
        )
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_ENABLED", ARGS.expert_path == "quack"))
        # The received rows of every quack expert FFN call: the padded receive is ep_size x the agreed capacity.
        quack_rows = []
        expert_ffn = compute.expert_ffn
        stack.enter_context(
            mock.patch.object(
                compute, "expert_ffn", lambda x, *a, **k: quack_rows.append(x.shape[0]) or expert_ffn(x, *a, **k)
            )
        )
        model = _model(ctx)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, foreach=False)
        moe_blocks = [block for block in model.model.layers if isinstance(block.mixer, ep_layer.EPMoELayerBase)]
        vocab = model.get_input_embeddings().num_embeddings
        for step in range(STEPS):
            if no_grad_before and step in no_grad_before:
                with torch.no_grad():
                    model(input_ids=random_token_batch(vocab, *no_grad_before[step], ctx.device, SEED - step)[0])
            batch, seq = shape_by_step(step) if shape_by_step is not None else (BATCH, SEQ)
            ids, labels = random_token_batch(vocab, batch, seq, ctx.device, SEED + step)
            outputs = []
            hooks = [
                block.register_forward_hook(lambda _m, _a, out, sink=outputs: sink.append(out)) for block in moe_blocks
            ]
            if control and step == STEPS - 1:
                # The last step replays with the previous batch's hidden states left in the graphs' static inputs.
                stack.enter_context(
                    mock.patch.object(checkpoint_graphs._CapturedLayer, "_load", lambda self, call: None)
                )
            loss = model(input_ids=ids, labels=labels).loss
            for hook in hooks:
                hook.remove()
            loss.backward()
            counts = [layer.expert_load_counter.clone() for _, layer in named_ep_layers(model)]
            records.append(
                {
                    "loss": loss.detach(),
                    "grads": {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None},
                    "counts": counts,
                    "nodes": _moe_nodes(outputs),
                }
            )
            records[-1]["quack_rows"] = set(quack_rows)
            quack_rows.clear()
            graphs = [getattr(block, "_checkpoint_graphs", None) for block in moe_blocks]
            records[-1]["holds_live_parameters"] = any(
                g is not None and g.captured is not None and g.captured.live_parameters for g in graphs
            )
            records[-1]["recomputes"] = {g.captured.recomputes for g in graphs if g is not None and g.captured}
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            for _, layer in named_ep_layers(model):
                layer.expert_load_counter.zero_()
    return records


def _differing(a: dict, b: dict) -> list[str]:
    if a.keys() != b.keys():
        return sorted(a.keys() ^ b.keys())
    return [name for name in a if not torch.equal(a[name], b[name])]


parser = argparse.ArgumentParser()
parser.add_argument("--expert-path", choices=("torch", "quack"), default="torch")
parser.add_argument("--graphs-recompute", action="store_true")
# Tokens per row: at 2,048 a step holds 4,096 per rank, from which the expert weight gradients overlap the dispatch's
# backward (HALO_EP_OVERLAP_MIN_TOKENS), in a captured backward too under HALO_EP_GRAPH_OVERLAP.
parser.add_argument("--seq", type=int, default=128)
ARGS = parser.parse_args()
SEQ = ARGS.seq


@gpu_test_main(exact_world_size=2, prefix="ep_checkpoint_graphs")
def run(ctx):
    enable_full_determinism(SEED)
    checks, metrics = {}, {}
    graphs = _train(ctx, "graphs")
    eager = _train(ctx, "sync_free")
    # A replay runs no Python: the quack calls show in the eager first step and capture of the graphed run, and in
    # every step of the eager run.
    padded = {ctx.world_size * ep_dispatch_capacity(BATCH * SEQ)}
    log(
        f"quack expert FFN received rows per step, graphs {[sorted(r['quack_rows']) for r in graphs]} eager "
        f"{[sorted(r['quack_rows']) for r in eager]}, padded {padded}"
    )
    if ARGS.expert_path == "quack":
        checks["quack_runs_over_the_padded_receive"] = graphs[0]["quack_rows"] == padded and all(
            record["quack_rows"] == padded for record in eager
        )
    else:
        checks["torch_path_runs_no_quack"] = not any(record["quack_rows"] for record in graphs + eager)
    synced = _train(ctx, "synced")
    for step, (g, e, s) in enumerate(zip(graphs, eager, synced, strict=True)):
        differing = _differing(g["grads"], e["grads"])
        same_counts = all(torch.equal(a, b) for a, b in zip(g["counts"], e["counts"], strict=True))
        rel = abs(g["loss"].item() - s["loss"].item()) / abs(s["loss"].item())
        log(
            f"step {step + 1}: loss graphs {g['loss'].item():.6f} eager {e['loss'].item():.6f} synced "
            f"{s['loss'].item():.6f}; {len(differing)} gradients differ {differing[:3]}; counts equal {same_counts}; "
            f"MoE nodes {g['nodes']}"
        )
        checks[f"step{step + 1}_loss_matches_eager_bitwise"] = torch.equal(g["loss"], e["loss"])
        checks[f"step{step + 1}_grads_match_eager_bitwise"] = not differing
        checks[f"step{step + 1}_expert_load_matches_eager"] = same_counts
        checks[f"step{step + 1}_loss_matches_synced_dispatch"] = rel <= LOSS_REL_TOL
        worst = max(
            fro_rel_err(g["grads"][name], s["grads"][name]) for name in s["grads"] if s["grads"][name].norm() > 0
        )
        checks[f"step{step + 1}_grads_match_synced_dispatch"] = g["grads"].keys() == s["grads"].keys() and (
            worst <= GRAD_REL_TOL
        )
        metrics[f"step{step + 1}_worst_grad_rel_err_vs_synced"] = worst
        expected = "CheckpointFunctionBackward" if step == 0 else "_GraphedCheckpointBackward"
        if step > 0:
            checks[f"step{step + 1}_moe_graphs_recompute_as_asked"] = g["recomputes"] == {ARGS.graphs_recompute}
        checks[f"step{step + 1}_moe_blocks_{'eager' if step == 0 else 'replay'}"] = bool(g["nodes"]) and all(
            node == expected for node in g["nodes"]
        )
        checks[f"step{step + 1}_eager_runs_eager"] = all(node == "CheckpointFunctionBackward" for node in e["nodes"])
        metrics[f"step{step + 1}_loss_rel_vs_synced"] = rel

    # Rank 1 runs shorter rows at steps 2 and 5: every rank runs those eagerly, the graphs capture at step 3, and the
    # steps match the eager run's on the same rows.
    def shorter(step: int) -> tuple[int, int]:
        return BATCH, SEQ // 2 if step in (1, 4) and ctx.rank == 1 else SEQ

    differ = _train(ctx, "graphs", shape_by_step=shorter)
    differ_eager = _train(ctx, "sync_free", shape_by_step=shorter)
    replays = ["_GraphedCheckpointBackward" in record["nodes"] for record in differ]
    log(f"uneven rows: MoE blocks replay at steps {[step + 1 for step, r in enumerate(replays) if r]}")
    checks["uneven_rows_run_eagerly_on_every_rank"] = replays == [False, False, True, True, False, True] and all(
        len(set(record["nodes"])) == 1 for record in differ
    )
    checks["uneven_rows_match_eager"] = all(
        torch.equal(g["loss"], e["loss"]) and not _differing(g["grads"], e["grads"])
        for g, e in zip(differ, differ_eager, strict=True)
    )

    # Rank 0 splits step 4's tokens into twice the rows: the same count on every rank, another hidden shape on one, so
    # every rank runs it eagerly. A no-grad forward at half the capacity before step 5 drops nothing.
    def reshaped(step: int) -> tuple[int, int]:
        return (2 * BATCH, SEQ) if step == 3 and ctx.rank == 0 else (BATCH, 2 * SEQ)

    no_grad_before = {4: (1, SEQ)}
    reshape = _train(ctx, "graphs", shape_by_step=reshaped, no_grad_before=no_grad_before)
    reshape_eager = _train(ctx, "sync_free", shape_by_step=reshaped, no_grad_before=no_grad_before)
    replays = ["_GraphedCheckpointBackward" in record["nodes"] for record in reshape]
    log(f"reshaped rows: MoE blocks replay at steps {[step + 1 for step, r in enumerate(replays) if r]}")
    checks["reshaped_rows_run_eagerly_on_every_rank"] = replays == [False, True, True, False, True, True] and all(
        len(set(record["nodes"])) == 1 for record in reshape
    )
    checks["reshaped_rows_match_eager"] = all(
        torch.equal(g["loss"], e["loss"]) and not _differing(g["grads"], e["grads"])
        for g, e in zip(reshape, reshape_eager, strict=True)
    )
    checks["no_graph_holds_parameters_past_its_backward"] = not any(
        record["holds_live_parameters"] for record in graphs + differ + reshape
    )
    control = _train(ctx, "graphs", control=True)
    checks["control_stale_inputs_fail_the_loss_check"] = not torch.equal(control[-1]["loss"], eager[-1]["loss"])
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
