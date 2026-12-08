#!/usr/bin/env python
"""Expert placement by measured load: the decision and where each row comes from; the move over a real process group
(expert rows and gradients in place, exports still in logical order, the dispatch's ids); the placement decided from
counted routing, recorded in the optimizer meta and restored on resume; and the runs that keep their experts
contiguous."""

import contextlib
import datetime
import json
import logging
import math
import random
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.callbacks import expert_placement as placement_callback
from halo.checkpoint.parallel.ep import reject_unmergeable_ep_sharded_save
from halo.checkpoint.parallel.optimizer_meta import (
    OptimizerStateFingerprint,
    read_optimizer_meta,
    write_optimizer_meta,
)
from halo.distributed.expert_parallel import placement
from halo.distributed.expert_parallel.moe_layer import placement as layer_placement
from halo.distributed.expert_parallel.moe_layer.gather import _reorder_to_logical
from halo.distributed.expert_parallel.moe_layer.placement import (
    MOVE_GATHER_BYTES,
    busiest_rank_rows,
    resolve_expert_placement,
    resolve_expert_source_slots,
    resolve_move_parts,
)
from tests.common.ep_stubs import StubEPLayerBase
from tests.common.gloo import run_gloo_ranks

RANKS, PER_RANK = 4, 3
EXPERTS = RANKS * PER_RANK
PG_TIMEOUT = datetime.timedelta(seconds=90)
# Two permutations of the 12 experts (5 and 7 are coprime with 12), applied one after the other.
FIRST = [(5 * expert + 3) % EXPERTS for expert in range(EXPERTS)]
SECOND = [(7 * expert + 1) % EXPERTS for expert in range(EXPERTS)]
# Each row's value is its logical expert times this plus a pattern below it, so a row names its expert.
_ROW = 1000


def _rows(experts: torch.Tensor, shape: tuple[int, ...], salt: float) -> torch.Tensor:
    pattern = torch.arange(int(torch.Size(shape).numel()), dtype=torch.float32).reshape(shape) + salt
    return experts.view(-1, *([1] * len(shape))) * _ROW + pattern


class _PlacedLayer(StubEPLayerBase):
    """``PER_RANK`` experts on rank ``rank`` of ``RANKS``, the world being the dispatch group."""

    def __init__(self, rank: int, *, salt: float = 0.0, ep_size: int = RANKS):
        super().__init__()
        self.num_experts, self.experts_per_rank, self.ep_size = EXPERTS, PER_RANK, ep_size
        self.expert_tp_size, self.expert_tp_group = 1, None
        self.ep_config = SimpleNamespace(
            ep_size=ep_size,
            dispatch_ep_group=None,
            dispatch_ep_rank=rank,
            process_group=None,
            dp_scope_group=None,
            experts_fsdp_managed=False,
        )
        experts = torch.arange(rank * PER_RANK, (rank + 1) * PER_RANK, dtype=torch.float32)
        self.gate_up_proj = nn.Parameter(_rows(experts, (4, 2), salt))
        self.down_proj = nn.Parameter(_rows(experts, (2, 3), salt + 0.5))


def _weights(layer: _PlacedLayer) -> dict[str, torch.Tensor]:
    return {name: param.detach() for name, param in layer._base_expert_named_params()}


def _experts_held(tensor: torch.Tensor) -> list[int]:
    """The logical expert each row holds, read off its value."""
    return [int(value) // _ROW for value in tensor.flatten(1)[:, 0].abs().tolist()]


def _held_under(placement_: list[int], rank: int) -> list[int]:
    """The logical expert each of ``rank``'s slots holds under ``placement_``."""
    holder = {slot: expert for expert, slot in enumerate(placement_)}
    return [holder[rank * PER_RANK + local] for local in range(PER_RANK)]


def _routing(rank: int, index: int) -> torch.Tensor:
    """``[32, 2]`` selections: experts 0-2, contiguous on rank 0, take most rows; a few rows select no expert (-1)."""
    tokens = torch.arange(32)
    hot = (tokens + index) % 3
    cold = (tokens * (rank + 1) + 3 * index) % (EXPERTS - 3) + 3
    selections = torch.stack([hot, torch.where(tokens % 4 == 0, hot.flip(0), cold)], dim=1)
    selections[tokens % 7 == 0, 1] = -1
    return selections


def _world_loads(index: int) -> list[int]:
    loads = [0] * EXPERTS
    for rank in range(RANKS):
        for expert in _routing(rank, index).flatten().tolist():
            if expert >= 0:
                loads[expert] += 1
    return loads


def _parallelism_config():
    return SimpleNamespace(
        ep_size=RANKS,
        expert_tp_size=1,
        cp_size=1,
        tp_size=1,
        pp_size=1,
        fsdp_shard_ep1_experts=True,
        ep_scope="node",
        use_grouped_gemm=True,
        use_hsdp=False,
        nvlink_domain_size=8,
        experts_fsdp_managed=False,
        num_ep_groups=1,
        is_pp_mode=False,
    )


def test_the_decision_finds_what_longest_processing_time_alone_misses():
    """Longest-processing-time first leaves 17 of these 31 rows on one rank; one swap reaches the even 16."""
    loads = [6, 6, 0, 4, 8, 7]
    decided = resolve_expert_placement(loads, 2)
    assert sorted(decided) == list(range(6))
    assert busiest_rank_rows(loads, decided, 2) == 16
    assert decided == resolve_expert_placement(loads, 2), "the decision is not deterministic"


def test_the_decision_keeps_the_expert_count_per_rank_and_lightens_a_skewed_rank():
    rng = random.Random(0)
    for _ in range(50):
        loads = [rng.randint(0, 100) for _ in range(EXPERTS)]
        loads[0] = loads[1] = loads[2] = 1000
        decided = resolve_expert_placement(loads, RANKS)
        assert sorted(decided) == list(range(EXPERTS))
        assert {slot // PER_RANK for slot in decided[:3]} == set(range(3)), "the three hot experts share a rank"
        assert busiest_rank_rows(loads, decided, RANKS) < busiest_rank_rows(loads, range(EXPERTS), RANKS)


def test_a_move_gathers_a_large_bank_in_parts_within_the_budget_and_a_small_one_whole():
    # Nemotron 3.5 Lightning's fp32 up projection at ep8: 16 local experts of 2688 x 1856, a 2.55 GB bank gathered.
    shape, size, ranks = (16, 2688, 1856), 4, 8
    parts = resolve_move_parts(shape, size, ranks)
    columns = [index[1] for index in parts]
    assert len(parts) > 1 and columns[0].start == 0 and columns[-1].stop == shape[1]
    assert all(a.stop == b.start for a, b in zip(columns, columns[1:], strict=False)), (
        "the parts skip or repeat columns"
    )
    gathered = [ranks * shape[0] * (c.stop - c.start) * shape[2] * size for c in columns]
    assert max(gathered) <= MOVE_GATHER_BYTES and sum(gathered) == ranks * math.prod(shape) * size
    assert resolve_move_parts((3, 4, 2), 4, RANKS) == [(slice(None), slice(0, 4))]
    assert resolve_move_parts((3,), 4, RANKS) == [(slice(None),)]


def test_the_release_hands_cached_blocks_back_only_in_a_process_using_cuda(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: calls.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    placement._release_moved_blocks()
    assert calls == []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    placement._release_moved_blocks()
    assert calls == ["synchronize", "empty_cache"], "the cache release must drain the device before it unmaps"


def test_every_local_slot_takes_its_expert_from_where_the_current_placement_holds_it():
    rng = random.Random(1)
    for _ in range(50):
        current, target = list(range(EXPERTS)), list(range(EXPERTS))
        rng.shuffle(current)
        rng.shuffle(target)
        # Physical slot -> the logical expert it holds now, as a gather over every rank's rows would show it.
        gathered = {slot: expert for expert, slot in enumerate(current)}
        for rank in range(RANKS):
            taken = [gathered[slot] for slot in resolve_expert_source_slots(current, target, RANKS, rank)]
            assert taken == _held_under(target, rank)


def test_the_export_reorder_puts_every_row_at_its_logical_expert_in_place():
    rng = random.Random(2)
    for _ in range(20):
        placement = list(range(EXPERTS))
        rng.shuffle(placement)
        physical = torch.zeros(EXPERTS, 2)
        for expert, slot in enumerate(placement):
            physical[slot] = expert
        rows = physical.clone()
        assert _reorder_to_logical(rows, tuple(placement)) is rows
        assert rows[:, 0].tolist() == list(range(EXPERTS))


def _move_worker(rank: int, out: str) -> None:
    # Gathers this small move every tensor a column or two at a time, as a large bank moves.
    layer_placement.MOVE_GATHER_BYTES = 128
    layer = _PlacedLayer(rank)
    # A rank whose experts got no rows holds no gradient where its peers hold one: refused on every rank.
    for param in layer.parameters():
        param.grad = None if rank == 0 else -param.detach().clone()
    try:
        layer.apply_expert_placement(FIRST)
        mixed = "no raise"
    except RuntimeError as error:
        mixed = str(error)
    unmoved = layer.expert_placement == tuple(range(EXPERTS))
    for param in layer.parameters():
        param.grad = -param.detach().clone()
    params = dict(layer._base_expert_named_params())
    grads = {name: p.grad.clone() for name, p in params.items()}
    exported = layer.gather_expert_tensors(_weights(layer))
    exported_grads = layer.gather_expert_tensors(grads)
    pointers = [param.data_ptr() for param in params.values()]
    versions = [param._version for param in params.values()]
    result = {"rounds": [], "mixed": mixed, "unmoved_after_mixed": unmoved}
    for target in (FIRST, SECOND):
        layer.apply_expert_placement(target)
        result["rounds"].append(
            {
                "rows": {name: _experts_held(param) for name, param in params.items()},
                "grad_rows": {name: _experts_held(param.grad) for name, param in params.items()},
                "exports_logical": all(
                    torch.equal(tensor, exported[name])
                    for name, tensor in layer.gather_expert_tensors(_weights(layer)).items()
                ),
                "grad_exports_logical": all(
                    torch.equal(tensor, exported_grads[name])
                    for name, tensor in layer.gather_expert_tensors(
                        {name: p.grad for name, p in layer._base_expert_named_params()}
                    ).items()
                ),
                "placement": list(layer.expert_placement),
            }
        )
    result["same_storage"] = [param.data_ptr() for param in params.values()] == pointers
    result["versions_moved"] = all(
        param._version > version for param, version in zip(params.values(), versions, strict=True)
    )
    selections = torch.tensor([[0, 11, -1], [5, -1, 7]])
    result["dispatched"] = layer._count_and_place_routing(selections).tolist()
    with open(f"{out}/move_{rank}.json", "w") as f:
        json.dump(result, f)


def test_the_move_lands_rows_and_gradients_in_place_and_exports_stay_logical(tmp_path):
    run_gloo_ranks(_move_worker, RANKS, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(RANKS):
        result = json.loads((tmp_path / f"move_{rank}.json").read_text())
        for target, round_ in zip((FIRST, SECOND), result["rounds"], strict=True):
            expected = _held_under(target, rank)
            assert round_["rows"] == {"gate_up_proj": expected, "down_proj": expected}, f"rank {rank}"
            assert round_["grad_rows"] == {"gate_up_proj": expected, "down_proj": expected}, f"rank {rank}"
            assert round_["exports_logical"] and round_["grad_exports_logical"], f"rank {rank}"
            assert round_["placement"] == target
        assert "holds no gradient" in result["mixed"] and result["unmoved_after_mixed"], f"rank {rank}"
        assert result["same_storage"] and result["versions_moved"], f"rank {rank}"
        assert result["dispatched"] == [[SECOND[0], SECOND[11], -1], [SECOND[5], -1, SECOND[7]]]


def _measured_worker(rank: int, out: str) -> None:
    # Each release of the move's cached blocks.
    released = []
    placement._release_moved_blocks = lambda: released.append(len(released))
    model = nn.ModuleList([_PlacedLayer(rank), _PlacedLayer(rank, salt=0.25)])
    exported = [layer.gather_expert_tensors(_weights(layer)) for layer in model]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    result = {"armed": placement.arm_expert_placement(model)}
    for index, layer in enumerate(model):
        layer.train()
        selections = _routing(rank, index)
        layer._count_and_place_routing(selections)
        with torch.no_grad():
            layer._count_and_place_routing(selections)
        layer.eval()
        layer._count_and_place_routing(selections)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    placement.apply_measured_expert_placement(model, optimizer)
    result["released_after_placing"] = len(released)
    tables = placement.expert_placement_tables(model)
    result["tables"] = tables
    result["exports_logical"] = all(
        torch.equal(tensor, exported[index][name])
        for index, layer in enumerate(model)
        for name, tensor in layer.gather_expert_tensors(_weights(layer)).items()
    )
    if rank == 0:
        write_optimizer_meta(out, _parallelism_config(), optimizer, None, tables)
    dist.barrier()
    saved = read_optimizer_meta(out, shard_any=True)
    result["saved_tables"] = saved.expert_placement
    result["saved_digest"] = saved.fingerprint.get("expert_placement")

    resumed = nn.ModuleList([_PlacedLayer(rank), _PlacedLayer(rank, salt=0.25)])
    placement.restore_expert_placement(resumed, saved.expert_placement)
    result["released_after_restoring"] = len(released)
    result["restored_tables"] = placement.expert_placement_tables(resumed)
    result["restored_rows_equal"] = all(
        torch.equal(a, b) for a, b in zip(model.parameters(), resumed.parameters(), strict=True)
    )
    result["armed_after_restore"] = placement.arm_expert_placement(resumed)
    unplaced = nn.ModuleList([_PlacedLayer(rank)])
    # Rank 0's table does not permute the experts.
    placement.restore_expert_placement(unplaced, [tables[0][:-1]] if rank == 0 else tables[:1])
    result["unfit_restore_moved"] = placement.expert_placement_tables(unplaced)

    stateful = nn.ModuleList([_PlacedLayer(rank)])
    momentum = torch.optim.SGD(stateful.parameters(), lr=0.1, momentum=0.9)
    for param in stateful.parameters():
        param.grad = torch.ones_like(param)
    momentum.step()
    placement.arm_expert_placement(stateful)
    stateful[0].train()
    stateful[0]._count_and_place_routing(_routing(rank, 0))
    placement.apply_measured_expert_placement(stateful, momentum)
    result["released_after_keeping"] = len(released)
    result["placed_over_optimizer_state"] = placement.expert_placement_tables(stateful)

    # A rank whose first layer's experts got no rows holds no gradient for them where its peers hold one.
    gradless = nn.ModuleList([_PlacedLayer(rank), _PlacedLayer(rank, salt=0.25)])
    placement.arm_expert_placement(gradless)
    for index, layer in enumerate(gradless):
        layer._count_and_place_routing(_routing(rank, index))
        for param in layer.parameters():
            param.grad = None if rank == 0 and index == 0 else torch.ones_like(param)
    placement.apply_measured_expert_placement(gradless, torch.optim.SGD(gradless.parameters(), lr=0.1))
    result["placed_with_a_gradient_missing"] = placement.expert_placement_tables(gradless)

    # A layer the save kept contiguous stays so on resume.
    partly = nn.ModuleList([_PlacedLayer(rank), _PlacedLayer(rank, salt=0.25)])
    placement.restore_expert_placement(partly, [tables[0], list(range(EXPERTS))])
    result["partly_placed"] = [layer.has_expert_placement for layer in partly]
    with open(f"{out}/measured_{rank}.json", "w") as f:
        json.dump(result, f)


def test_a_placement_is_decided_from_the_counted_routing_recorded_and_restored(tmp_path):
    run_gloo_ranks(_measured_worker, RANKS, str(tmp_path), pg_timeout=PG_TIMEOUT)
    expected = [resolve_expert_placement(_world_loads(index), RANKS) for index in range(2)]
    assert all(table != list(range(EXPERTS)) for table in expected), "premise: the skewed routing moves experts"
    for rank in range(RANKS):
        result = json.loads((tmp_path / f"measured_{rank}.json").read_text())
        assert result["armed"], f"rank {rank}"
        assert [result[f"released_after_{when}"] for when in ("placing", "restoring", "keeping")] == [1, 2, 2], (
            "the move's cached blocks went back once per placement, and not where nothing moved"
        )
        assert result["tables"] == expected, f"rank {rank}: not the placement of the training pass's world counts"
        assert result["exports_logical"], f"rank {rank}"
        assert result["saved_tables"] == expected and result["saved_digest"] == placement.expert_placement_digest(
            expected
        )
        assert result["restored_tables"] == expected and result["restored_rows_equal"], f"rank {rank}"
        assert not result["armed_after_restore"], "a run whose resume restored a placement decides another"
        assert result["unfit_restore_moved"] == [], "a placement one rank could not take moved the others"
        assert result["placed_over_optimizer_state"] == [], "experts moved under moments that stayed behind"
        assert result["placed_with_a_gradient_missing"] == [list(range(EXPERTS)), expected[1]], (
            "rows moved off a rank holding no gradient for them, or the layers every rank holds gradients for stayed"
        )
        assert result["partly_placed"] == [True, False], "a layer saved contiguous came back placed"


def test_counting_takes_the_selections_of_a_training_pass_with_gradients_only():
    layer = _PlacedLayer(0)
    selections = torch.tensor([[0, 1], [1, -1], [11, 1]])
    assert layer._count_and_place_routing(selections) is selections, "a contiguous layer rewrote the ids"
    layer.arm_placement_counts()
    layer.train()
    layer._count_and_place_routing(selections)
    with torch.no_grad():
        layer._count_and_place_routing(selections)
    layer.eval()
    layer._count_and_place_routing(selections)
    assert any(state is layer._placement_counts for state in layer._graph_mutated_state()), (
        "a capture's warm-up passes would keep their counts"
    )
    counts = layer.take_placement_counts()
    assert counts.tolist() == [1, 3] + [0] * 9 + [1]
    assert layer._placement_counts is None, "counting went on past the decision"
    assert torch.equal(layer._count_and_place_routing(selections), selections), "an armed layer's table moved ids"


class _DispatchRecorder:
    """DeepEP's stand-in: keeps the ids each dispatch was handed and passes the rows through."""

    def __init__(self):
        self.experts: list[torch.Tensor] = []

    def dispatch(self, flat, experts, weights, *, owner, sync_free=False, mxfp8=False, keep_mxfp8=False):
        self.experts.append(experts.clone())
        return flat, experts, weights, None, None

    def combine(self, output, recv_topk_weights, handle, *, owner, output_unused_in_recompute=False):
        return output

    def is_combine_input_unused(self) -> bool:
        return False


class _DispatchingLayer(_PlacedLayer):
    """The layer's own dispatch -> compute -> combine around the recorder, with balancing biases (so the expert-load
    count runs), routing capture on and an identity expert compute."""

    def __init__(self):
        super().__init__(0)
        self.dispatcher = _DispatchRecorder()
        self.balancing_biases = torch.zeros(EXPERTS)
        self.expert_load_counter = None
        self._capture_routing, self._captured_routing_chunks = True, []
        self._expert_kernels_warmed, self._use_grouped_mm = True, True
        self._perf = lambda _label: contextlib.nullcontext()

    def _compute_experts(self, tokens, experts, weights, output_dtype, **kwargs):
        return tokens.to(output_dtype)


def test_the_dispatch_takes_physical_ids_after_the_load_count_and_capture_took_logical_ones():
    layer = _DispatchingLayer().train()
    layer._expert_table, layer._expert_placement = layer._table_of(FIRST, torch.device("cpu")), tuple(FIRST)
    layer.arm_placement_counts()
    selections = torch.tensor([[0, 11], [5, 3], [7, 0]])
    layer._dispatch_compute_combine(torch.randn(3, 4), selections, torch.ones(3, 2), torch.float32)
    logical = torch.bincount(selections.flatten(), minlength=EXPERTS)
    assert layer.dispatcher.experts[0].tolist() == [[FIRST[e] for e in row] for row in selections.tolist()]
    assert layer.expert_load_counter.tolist() == logical.float().tolist(), "the balancing count saw physical ids"
    assert torch.equal(layer._captured_routing_chunks[0], selections.to(torch.int16)), "the capture saw physical ids"
    assert torch.equal(layer.take_placement_counts(), logical), "the placement count saw physical ids"


def test_the_fingerprint_tells_placements_apart_and_reads_metas_without_one():
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
    tables = [FIRST, SECOND]
    digest = placement.expert_placement_digest(tables)
    assert len(digest) == 16 and placement.expert_placement_digest([]) == ""
    assert digest != placement.expert_placement_digest([SECOND, FIRST])
    contiguous = OptimizerStateFingerprint.capture(_parallelism_config(), optimizer, RANKS)
    placed = OptimizerStateFingerprint.capture(_parallelism_config(), optimizer, RANKS, expert_placement=digest)
    assert "expert_placement" not in contiguous.to_dict(), "a contiguous run's meta changed"
    assert placed.to_dict()["expert_placement"] == digest
    assert contiguous.mismatches(contiguous.to_dict()) == [] and placed.mismatches(placed.to_dict()) == []
    assert any(entry.startswith("expert_placement:") for entry in contiguous.mismatches(placed.to_dict()))
    assert any(entry.startswith("expert_placement:") for entry in placed.mismatches(contiguous.to_dict()))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"ep_size": 1}, "a single EP rank"),
        ({"expert_tp_size": 2}, "expert tensor parallelism"),
        ({"experts_fsdp_managed": True}, "experts sharded by FSDP2"),
        ({"_expert_lora_attrs": frozenset({"gate_up_proj"})}, "expert adapters"),
        ({"_lowp": SimpleNamespace(enabled=True)}, "frozen or low-precision expert banks"),
    ],
)
def test_a_layer_keeps_its_experts_contiguous_where_the_move_cannot_carry_them(change, reason):
    change = dict(change)
    layer = _PlacedLayer(0, ep_size=change.pop("ep_size", RANKS))
    for name, value in change.items():
        setattr(layer.ep_config if name == "experts_fsdp_managed" else layer, name, value)
    assert layer.expert_placement_refusal() == reason
    model = nn.ModuleList([_PlacedLayer(0), layer])
    assert placement.resolve_expert_placement_refusal(model, _parallelism_config()) == reason


def test_the_run_level_refusals_and_the_switch(monkeypatch, caplog):
    model = nn.ModuleList([_PlacedLayer(0)])
    pc = _parallelism_config()
    assert placement.resolve_expert_placement_refusal(model, pc) is None
    assert placement.resolve_expert_placement_refusal(nn.Linear(1, 1), pc) == "no EP layers"
    assert "pipeline" in placement.resolve_expert_placement_refusal(model, SimpleNamespace(is_pp_mode=True))
    monkeypatch.setattr(placement_callback, "EXPERT_PLACEMENT", False)
    assert placement_callback.build_expert_placement_callback(model, pc, save_sharded_ep=False) is None
    monkeypatch.setattr(placement_callback, "EXPERT_PLACEMENT", True)
    assert isinstance(
        placement_callback.build_expert_placement_callback(model, pc, save_sharded_ep=False),
        placement_callback.ExpertPlacementCallback,
    )
    with caplog.at_level(logging.INFO, logger=placement_callback.__name__):
        assert placement_callback.build_expert_placement_callback(model, pc, save_sharded_ep=True) is None
    assert "save_sharded_ep" in caplog.text


def test_a_sharded_save_refuses_placed_experts():
    model = nn.Module()
    model.layer = _PlacedLayer(0)
    model.layer._expert_placement = tuple(FIRST)
    with pytest.raises(ValueError, match="HALO_EP_EXPERT_PLACEMENT"):
        reject_unmergeable_ep_sharded_save(model, world_size=RANKS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
