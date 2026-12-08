#!/usr/bin/env python
"""Expert placement by measured load at ep_size=2 on a tiny ``--family`` model under the scoped reentrant checkpoint;
Nemotron-H's MoE blocks replay as CUDA graphs on its sync-free dispatch, Qwen3 MoE's run eagerly. The routers are drawn
afresh, as a zero-initialized one sends every row to the first experts, and a small selection bias leans the routing
toward the first rank's experts while every rank's still take rows.

``--expandable-segments`` runs it on the allocator policy training runs on, where the move's cache release unmaps
pages after draining the device.

1. Exports: one counted training step, then the placement. Every layer's gathered experts, their gradients and its
   whole checkpoint state equal what was gathered before the move, bit for bit, and the experts did move.
2. Forward: on a fixed batch, the first placed layer's routed output (the combine's, before any shared expert), whose
   input is the same in both as the layers before it moved nothing, matches the contiguous one to bf16 rounding, as the
   combine sums in another order; the control, rows placed while the dispatch keeps contiguous ids, misses by far more.
   Later layers' outputs are reported: upstream rounding flips near-tied top-k picks there.
3. Training: ``STEPS`` AdamW steps of ``MICROBATCHES`` microbatches, placed after step 1's last backward, against the
   same steps contiguous, from the same weights and batches: step 1's losses are the same floats, every later loss
   within bf16 rounding, and the experts' training update the same up to the drift that rounding seeds. On Nemotron-H
   the MoE blocks capture their graphs at step 1's second microbatch, before the placement, and replay it from the
   table they read in place.
"""

import argparse
import os
from unittest import mock

import torch
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.expert_parallel.placement import (
    apply_measured_expert_placement,
    arm_expert_placement,
    expert_placement_tables,
)
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.distributed import pin_deterministic_ep_dispatch, world_all
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH, SEQ = 2, 128
STEPS = 6
MICROBATCHES = 2
# Added to the selection scores of the first rank's experts, so its experts take most rows.
SKEW = 0.03
# A drawn router's scale: wide enough that every rank's experts take rows.
ROUTER_STD = 0.1
# A sum in another order rounds each bf16 MoE output differently, about one unit in the last place of its elements,
# while a row computed by the wrong expert misses by the whole output.
OUTPUT_REL_TOL = 2e-2
# The control must miss by this many times the bound above.
CONTROL_FACTOR = 10
# The trajectories drift apart through that rounding over the steps; a misplaced expert breaks the loss outright.
TRAIN_LOSS_REL_TOL = 1e-2
# The experts' update over the steps, placed against contiguous: AdamW turns rounding-sized gradient differences into
# sign flips on near-zero gradients, while an update applied to the wrong experts misses by the whole update.
TRAIN_UPDATE_REL_TOL = 0.25


def _model(ctx):
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES[ARGS.family]).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    generator = torch.Generator().manual_seed(SEED)
    for _, layer in named_ep_layers(model):
        router = getattr(layer, layer._ROUTER_ATTR).weight
        with torch.no_grad():
            router.copy_(torch.randn(router.shape, generator=generator) * ROUTER_STD)
        if layer.enable_bias_balancing():
            skew = torch.zeros(layer.num_experts, device=ctx.device)
            skew[: layer.experts_per_rank] = SKEW
            layer.balancing_biases = skew
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def _optimizer(model):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, foreach=False)


def _gathered(model, *, grads: bool = False) -> dict[str, torch.Tensor]:
    """COLLECTIVE. Every EP layer's expert tensors, or their gradients, gathered in logical order."""
    out = {}
    for path, layer in named_ep_layers(model):
        local = {
            name: (torch.zeros_like(p) if p.grad is None else p.grad) if grads else p.detach()
            for name, p in layer._base_expert_named_params()
        }
        out |= {f"{path}.{name}": tensor for name, tensor in layer.gather_expert_tensors(local).items()}
    return out


def _layer_states(model) -> dict[str, torch.Tensor]:
    """COLLECTIVE. Every EP layer's checkpoint state in the hub spelling, as the gathered save writes it."""
    out = {}
    for path, layer in named_ep_layers(model):
        out |= layer.gather_layer_state_dict(path)
    return out


def _unequal(a: dict, b: dict) -> list[str]:
    return sorted(a.keys() ^ b.keys()) or [name for name in a if not torch.equal(a[name], b[name])]


def _moe_outputs(model, ids) -> list[torch.Tensor]:
    """Each EP layer's combined routed output for ``ids``, before a shared expert joins it, no grad: a shared expert's
    term would dilute a misplaced row's error."""
    outputs = []
    cls = type(named_ep_layers(model)[0][1])
    combine = cls._dispatch_compute_combine

    def recording(self, *args, **kwargs):
        result = combine(self, *args, **kwargs)
        outputs.append((result[0] if isinstance(result, tuple) else result).float())
        return result

    with mock.patch.object(cls, "_dispatch_compute_combine", recording), torch.no_grad():
        model(input_ids=ids)
    return outputs


def _errors(outputs: list[torch.Tensor], reference: list[torch.Tensor]) -> list[float]:
    return [fro_rel_err(out, ref) for out, ref in zip(outputs, reference, strict=True)]


def _moe_blocks_replay_graphs(model) -> bool:
    """Whether every block holding an EP layer holds captured CUDA graphs; Nemotron-H's other blocks capture too."""
    blocks = [block for block in model.model.layers if isinstance(getattr(block, "mixer", None), EPMoELayerBase)]
    return bool(blocks) and all(
        getattr(block, "_checkpoint_graphs", None) is not None and block._checkpoint_graphs.captured is not None
        for block in blocks
    )


def _train(ctx, *, placed: bool) -> dict:
    """Per-microbatch losses, the experts' update over the run, whether the MoE blocks hold graphs after each step's
    forwards, and the placement."""
    model = _model(ctx)
    optimizer = _optimizer(model)
    vocab = model.get_input_embeddings().num_embeddings
    initial = _gathered(model)
    if placed:
        arm_expert_placement(model)
    losses, replayed = [], []
    for step in range(STEPS):
        for microbatch in range(MICROBATCHES):
            ids, labels = random_token_batch(vocab, BATCH, SEQ, ctx.device, SEED + MICROBATCHES * step + microbatch)
            loss = model(input_ids=ids, labels=labels).loss
            (loss / MICROBATCHES).backward()
            losses.append(loss.detach())
        replayed.append(_moe_blocks_replay_graphs(model))
        if placed and step == 0:
            apply_measured_expert_placement(model, optimizer)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    final = _gathered(model)
    return {
        "losses": losses,
        "update": {name: final[name].float() - initial[name].float() for name in final},
        "replayed": replayed,
        "tables": expert_placement_tables(model),
    }


parser = argparse.ArgumentParser()
parser.add_argument("--family", choices=("nemotron_h", "qwen3_moe"), required=True)
# Training runs on expandable segments (HALO_CUDA_EXPANDABLE_SEGMENTS), where the move's cache release unmaps pages:
# the move then runs under the allocator policy of a real run.
parser.add_argument("--expandable-segments", action="store_true")
ARGS = parser.parse_args()
if ARGS.expandable_segments:
    # Read when the allocator first allocates, which no import above does.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


@gpu_test_main(exact_world_size=2, prefix="ep_expert_placement")
def run(ctx):
    enable_full_determinism(SEED)
    pin_deterministic_ep_dispatch()
    # The tiny models' widths are not multiples of 32, which MXFP8 expert operands need.
    with mock.patch.object(compute, "EXPERT_FFN_MXFP8", False):
        return _run(ctx)


def _run(ctx):
    checks, metrics = {}, {}

    # 1. Exports.
    model = _model(ctx)
    vocab = model.get_input_embeddings().num_embeddings
    fixed, _ = random_token_batch(vocab, BATCH, SEQ, ctx.device, SEED - 1)
    contiguous_outputs = _moe_outputs(model, fixed)
    optimizer = _optimizer(model)
    checks["armed"] = arm_expert_placement(model)
    ids, labels = random_token_batch(vocab, BATCH, SEQ, ctx.device, SEED)
    model(input_ids=ids, labels=labels).loss.backward()
    weights, grads, states = _gathered(model), _gathered(model, grads=True), _layer_states(model)
    apply_measured_expert_placement(model, optimizer)
    tables = expert_placement_tables(model)
    moved = sum(slot != expert for table in tables for expert, slot in enumerate(table))
    log(f"{ARGS.family}: {len(tables)} placed EP layers, {moved} experts moved")
    checks["placement_moved_experts"] = world_all(moved > 0, ctx.device)
    for label, before, after in (
        ("experts", weights, _gathered(model)),
        ("expert_gradients", grads, _gathered(model, grads=True)),
        ("layer_checkpoint_state", states, _layer_states(model)),
    ):
        differing = _unequal(before, after)
        if differing:
            log(f"{label} gathered after the placement differ: {differing[:3]}")
        checks[f"gathered_{label}_unchanged_bitwise"] = world_all(bool(before) and not differing, ctx.device)

    # 2. Forward.
    layers = [layer for _, layer in named_ep_layers(model)]
    first = next((index for index, layer in enumerate(layers) if layer.has_expert_placement), 0)
    errors = _errors(_moe_outputs(model, fixed), contiguous_outputs)
    kept = [(layer._expert_table, layer._expert_placement) for layer in layers]
    for layer in layers:
        layer._expert_table, layer._expert_placement = None, None
    control = _errors(_moe_outputs(model, fixed), contiguous_outputs)[first]
    for layer, (table, placement) in zip(layers, kept, strict=True):
        layer._expert_table, layer._expert_placement = table, placement
    log(
        f"routed outputs placed vs contiguous, by layer: {[f'{e:.2e}' for e in errors]}; first placed layer {first}: "
        f"{errors[first]:.2e}, control {control:.2e}"
    )
    metrics |= {
        "first_placed_layer_output_rel_err": errors[first],
        "later_layers_worst_output_rel_err": max(errors[first + 1 :], default=0.0),
        "control_first_placed_layer_output_rel_err": control,
    }
    checks["first_placed_layer_output_matches_contiguous"] = errors[first] <= OUTPUT_REL_TOL
    checks["control_misplaced_rows_fail_the_output_check"] = control > CONTROL_FACTOR * OUTPUT_REL_TOL
    del model, optimizer

    # 3. Training.
    placed, contiguous = _train(ctx, placed=True), _train(ctx, placed=False)
    checks["training_placed_experts"] = bool(placed["tables"])
    checks["step1_losses_same_floats"] = all(
        torch.equal(a, b)
        for a, b in zip(placed["losses"][:MICROBATCHES], contiguous["losses"][:MICROBATCHES], strict=True)
    )
    for index, (a, b) in enumerate(zip(placed["losses"], contiguous["losses"], strict=True)):
        rel = abs(a.item() - b.item()) / abs(b.item())
        label = f"step{index // MICROBATCHES + 1}_microbatch{index % MICROBATCHES + 1}"
        metrics[f"{label}_loss_rel"] = rel
        checks[f"{label}_loss_within_rounding"] = rel <= TRAIN_LOSS_REL_TOL
    log(
        f"losses placed {[f'{x.item():.5f}' for x in placed['losses']]} contiguous "
        f"{[f'{x.item():.5f}' for x in contiguous['losses']]}"
    )
    update_err = max(fro_rel_err(placed["update"][n], ref) for n, ref in contiguous["update"].items())
    metrics["expert_update_worst_rel_err"] = update_err
    checks["expert_update_within_rounding_drift"] = placed["update"].keys() == contiguous["update"].keys() and (
        update_err <= TRAIN_UPDATE_REL_TOL
    )
    if ARGS.family == "nemotron_h":
        log(f"MoE graphs held after each step's forwards: {placed['replayed']}")
        checks["moe_graphs_captured_before_the_placement_and_kept"] = all(placed["replayed"])
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
