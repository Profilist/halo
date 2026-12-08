"""Expert placement by measured load across a model's EP layers (``HALO_EP_EXPERT_PLACEMENT``): which runs may place,
counting the routing of a run's first optimizer step, deciding and applying every layer's placement from those counts,
and the placement a checkpoint records and a resume restores."""

from __future__ import annotations

import hashlib
import json
import logging
import time

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers
from halo.distributed.expert_parallel.moe_layer.placement import busiest_rank_rows, resolve_expert_placement
from halo.env import env_flag
from halo.runtime.consensus import rank_consensus, rank_max
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Place each EP layer's experts from the routing of the run's first optimizer step.
EXPERT_PLACEMENT = env_flag("HALO_EP_EXPERT_PLACEMENT", False)


def _ep_layers(model: nn.Module) -> list[EPMoELayerBase]:
    return [layer for _, layer in named_ep_layers(model)]


def _release_moved_blocks() -> None:
    """Hand the move's freed gather buffers back to the device, so the recompute plan's step-2 reading starts from the
    reserve training keeps rather than from blocks only the move used. Rank-local; under expandable segments it unmaps
    their pages and keeps the address range. The device drains first: a freed block's last reader (the gather's NCCL
    kernel, the copy out of it) can still be queued, and an unmap does not wait for it as a free does."""
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def resolve_expert_placement_refusal(model: nn.Module, parallelism_config) -> str | None:
    """Why ``model``'s EP layers keep their experts contiguous, or None where they can be placed."""
    layers = _ep_layers(model)
    if not layers:
        return "no EP layers"
    if parallelism_config.is_pp_mode:
        return "pipeline parallelism, whose stages hold different layers"
    return next((refusal for layer in layers if (refusal := layer.expert_placement_refusal()) is not None), None)


def arm_expert_placement(model: nn.Module) -> bool:
    """Start counting every EP layer's routed rows from the next training forward on; False, counting nothing, where a
    placement is already in place, as an exact resume restores one."""
    layers = _ep_layers(model)
    if any(layer.has_expert_placement for layer in layers):
        return False
    for layer in layers:
        layer.arm_placement_counts()
    return True


def apply_measured_expert_placement(model: nn.Module, optimizer) -> None:
    """COLLECTIVE over the ranks holding these EP layers: sum the rows each layer counted since
    :func:`arm_expert_placement` over them, decide every layer's placement from those sums, and move each layer whose
    busiest rank it would lighten. Every layer stays contiguous where the optimizer already holds expert state (a resume
    of an unplaced run), as the move carries weights and gradients only; a layer does where a rank holds no gradient
    for experts its peers hold one for, as a deferred divide is registered only where a gradient was."""
    started = time.perf_counter()
    layers = _ep_layers(model)
    counts = torch.stack([layer.take_placement_counts() for layer in layers])
    dist.all_reduce(counts, group=layers[0].ep_config.dp_scope_group)
    inner = getattr(optimizer, "optimizer", optimizer)
    named = [(index, name, param) for index, layer in enumerate(layers) for name, param in layer.expert_named_params()]
    held = rank_max(
        [int(bool(inner.state.get(param))) for _, _, param in named]
        + [int(param.grad is not None) for _, _, param in named]
        + [int(param.grad is None) for _, _, param in named]
    )
    stateful, present, absent = (held[i * len(named) : (i + 1) * len(named)] for i in range(3))
    if any(stateful):
        if is_global_main_process():
            logger.info(
                "Expert placement (HALO_EP_EXPERT_PLACEMENT) keeps each EP layer's experts contiguous: the optimizer "
                "already holds expert state, which the placement does not move."
            )
        return
    mixed = [(index, name) for (index, name, _), p, a in zip(named, present, absent, strict=True) if p and a]
    before, after = [], []
    for index, (layer, loads) in enumerate(zip(layers, counts.tolist(), strict=True)):
        current = layer.expert_placement
        placement = resolve_expert_placement(loads, layer.ep_size)
        peak, placed_peak = (busiest_rank_rows(loads, p, layer.ep_size) for p in (current, placement))
        if placed_peak >= peak or any(mixed_index == index for mixed_index, _ in mixed):
            continue
        layer.apply_expert_placement(placement)
        mean = sum(loads) / layer.ep_size
        before.append(peak / mean)
        after.append(placed_peak / mean)
    if before:
        _release_moved_blocks()
    if is_global_main_process():
        summary = (
            f"busiest rank's rows over the mean {sum(before) / len(before):.3f} -> {sum(after) / len(after):.3f} on "
            "those counts (mean over the placed layers)"
            if before
            else "no layer's busiest rank would lighten"
        )
        if mixed:
            summary += (
                f"; {len({index for index, _ in mixed})} kept contiguous where a rank holds no gradient for experts its "
                f"peers hold one for (layer, tensor: {mixed[:3]})"
            )
        logger.info(
            f"Expert placement (HALO_EP_EXPERT_PLACEMENT): {len(before)} of {len(layers)} EP layers placed from the "
            f"routing of the first optimizer step, {summary}, in {time.perf_counter() - started:.2f} s."
        )


def expert_placement_tables(model: nn.Module) -> list[list[int]]:
    """Each EP layer's placement (each logical expert's physical slot) in model order; empty where every layer is
    contiguous."""
    layers = _ep_layers(model)
    if not any(layer.has_expert_placement for layer in layers):
        return []
    return [list(layer.expert_placement) for layer in layers]


def expert_placement_digest(tables: list[list[int]]) -> str:
    """What an optimizer fingerprint records of ``tables``: empty while every layer is contiguous."""
    return hashlib.sha256(json.dumps(tables).encode()).hexdigest()[:16] if tables else ""


def restore_expert_placement(model: nn.Module, tables: list[list[int]] | None) -> None:
    """COLLECTIVE (a consensus, then each placed layer's move): place ``model``'s EP layers as a checkpoint's ``tables``
    say, since its optimizer shards hold expert state in that placement; a layer the save kept contiguous stays so.
    Nothing moves unless every rank holds tables that fit contiguous layers that can be placed; the optimizer
    fingerprint then tells the placements apart."""
    layers = _ep_layers(model)
    fits = (
        bool(tables)
        and len(tables) == len(layers)
        and all(
            not layer.has_expert_placement
            and layer.expert_placement_refusal() is None
            and sorted(table) == list(range(layer.num_experts))
            for layer, table in zip(layers, tables, strict=False)
        )
    )
    if not rank_consensus(fits).all_ok:
        return
    placed = [(layer, table) for layer, table in zip(layers, tables, strict=True) if list(table) != sorted(table)]
    for layer, table in placed:
        layer.apply_expert_placement(table)
    if placed:
        _release_moved_blocks()
    if is_global_main_process():
        logger.info(f"Restored the checkpoint's expert placement on {len(placed)} of {len(layers)} EP layers.")
