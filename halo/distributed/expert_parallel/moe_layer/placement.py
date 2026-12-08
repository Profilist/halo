"""Expert placement by measured load, mixed into :class:`EPMoELayerBase`: each logical expert's physical slot on the
dispatch group, decided from the routing a step counted, and the collective move of the expert rows to a new placement.
The router, its counts, routing capture and every export stay in logical order; only the dispatch and the expert
tensors' rows are physical."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch

from halo.distributed.expert_parallel.config import EPConfig
from halo.kernels.histogram import sync_free_bincount
from halo.models.gradient_checkpointing import counts_toward_expert_load
from halo.runtime.collectives import all_gather_cat
from halo.runtime.consensus import rank_max

# The most bytes one gather of a move holds: a tensor's whole bank across the group (2.6 GB for a fp32 up projection of
# Nemotron 3.5 Lightning at ep8) moves a slice of columns at a time, and the allocator keeps far less cached after it.
MOVE_GATHER_BYTES = 256 * 2**20


def busiest_rank_rows(loads: Sequence[int], placement: Sequence[int], num_ranks: int) -> int:
    """The most routed rows any rank holds under ``placement`` (each logical expert's physical slot)."""
    per_rank = len(placement) // num_ranks
    totals = [0] * num_ranks
    for expert, slot in enumerate(placement):
        totals[slot // per_rank] += loads[expert]
    return max(totals)


def resolve_expert_placement(loads: Sequence[int], num_ranks: int) -> list[int]:
    """Each logical expert's physical slot (rank times experts per rank plus local index) for ``loads``, the routed rows
    per expert: longest-processing-time first at an equal expert count per rank, then single swaps off the busiest rank
    while one lowers the busiest load. Deterministic, so every rank decides the same placement from the same loads."""
    num_experts = len(loads)
    per_rank = num_experts // num_ranks
    rank_of, totals, sizes = [0] * num_experts, [0] * num_ranks, [0] * num_ranks
    for expert in sorted(range(num_experts), key=lambda e: (-loads[e], e)):
        rank = min((r for r in range(num_ranks) if sizes[r] < per_rank), key=lambda r: (totals[r], r))
        rank_of[expert], totals[rank], sizes[rank] = rank, totals[rank] + loads[expert], sizes[rank] + 1
    while True:
        top = max(range(num_ranks), key=lambda r: (totals[r], -r))
        # The busiest load left on the ranks a swap between ``top`` and ``other`` does not touch.
        rest = {
            other: max((totals[r] for r in range(num_ranks) if r not in (top, other)), default=0)
            for other in range(num_ranks)
            if other != top
        }
        best, swap = totals[top], None
        for hot in (e for e in range(num_experts) if rank_of[e] == top):
            for cold in (e for e in range(num_experts) if rank_of[e] != top):
                gain = loads[hot] - loads[cold]
                if gain <= 0:
                    continue
                other = rank_of[cold]
                peak = max(totals[top] - gain, totals[other] + gain, rest[other])
                if peak < best:
                    best, swap = peak, (hot, cold)
        if swap is None:
            break
        hot, cold = swap
        other, gain = rank_of[cold], loads[hot] - loads[cold]
        totals[top], totals[other] = totals[top] - gain, totals[other] + gain
        rank_of[hot], rank_of[cold] = other, top
    placement, next_local = [0] * num_experts, [0] * num_ranks
    for expert, rank in enumerate(rank_of):
        placement[expert] = rank * per_rank + next_local[rank]
        next_local[rank] += 1
    return placement


def resolve_move_parts(shape: Sequence[int], element_size: int, num_ranks: int) -> list[tuple[slice, ...]]:
    """The indices of the parts an expert tensor of ``shape`` moves by: slices of axis 1 (the axis after the experts),
    each gathered across ``num_ranks`` ranks within :data:`MOVE_GATHER_BYTES`; the whole tensor where it has no axis 1."""
    if len(shape) < 2:
        return [(slice(None),)]
    column_bytes = num_ranks * shape[0] * element_size * math.prod(shape[2:])
    width = max(1, MOVE_GATHER_BYTES // max(column_bytes, 1))
    return [(slice(None), slice(start, min(start + width, shape[1]))) for start in range(0, shape[1], width)]


def resolve_expert_source_slots(current: Sequence[int], target: Sequence[int], num_ranks: int, rank: int) -> list[int]:
    """For each of ``rank``'s local slots under the ``target`` placement, the physical slot its expert holds under
    ``current`` (both each logical expert's physical slot)."""
    per_rank = len(current) // num_ranks
    holder = {slot: expert for expert, slot in enumerate(target)}
    return [current[holder[rank * per_rank + local]] for local in range(per_rank)]


class EPPlacementMixin:
    """Expert placement, mixed into :class:`EPMoELayerBase`, whose construction builds the state annotated here."""

    # Plain attributes, never exported: the device table the dispatch maps logical ids through, made when the layer is
    # armed or placed and updated in place after; the placement it holds, None while contiguous; the routed rows per
    # logical expert while armed.
    _expert_table: torch.Tensor | None = None
    _expert_placement: tuple[int, ...] | None = None
    _placement_counts: torch.Tensor | None = None

    ep_config: EPConfig
    num_experts: int
    experts_per_rank: int
    ep_size: int
    expert_tp_size: int
    training: bool
    _expert_lora_attrs: frozenset[str]
    _lowp: object
    _base_expert_named_params: Callable[[], list]
    _resident_device: Callable[[], torch.device]
    frozen_bank_weight_count: Callable[[], int]

    @property
    def has_expert_placement(self) -> bool:
        """Whether this layer's experts are placed by measured load rather than contiguous."""
        return self._expert_placement is not None

    @property
    def expert_placement(self) -> tuple[int, ...]:
        """Each logical expert's physical slot; ``range(num_experts)`` while contiguous."""
        return self._expert_placement or tuple(range(self.num_experts))

    def expert_placement_refusal(self) -> str | None:
        """Why this layer keeps its experts contiguous, or None: the move carries the expert weights and their
        gradients across a dispatch group of plain tensors, and nothing else."""
        if self.ep_size <= 1:
            return "a single EP rank"
        if self.expert_tp_size > 1:
            return "expert tensor parallelism"
        if self.ep_config.experts_fsdp_managed:
            return "experts sharded by FSDP2"
        if self._expert_lora_attrs:
            return "expert adapters"
        if self.frozen_bank_weight_count() or (self._lowp is not None and self._lowp.enabled):
            return "frozen or low-precision expert banks"
        return None

    def arm_placement_counts(self) -> None:
        """Count this layer's routed rows per logical expert from the next training forward on. The table is made here,
        before any CUDA graph capture, so a capture reads it in place and replays whatever placement it later holds."""
        device = self._resident_device()
        self._placement_counts = torch.zeros(self.num_experts, dtype=torch.int64, device=device)
        if self._expert_table is None:
            self._expert_table = self._table_of(self.expert_placement, device)

    def take_placement_counts(self) -> torch.Tensor:
        """The rows counted since :meth:`arm_placement_counts`, zero where none was, and stop counting."""
        counts, self._placement_counts = self._placement_counts, None
        if counts is None:
            counts = torch.zeros(self.num_experts, dtype=torch.int64, device=self._resident_device())
        return counts

    def apply_expert_placement(self, placement: Sequence[int]) -> None:
        """COLLECTIVE over the dispatch group: this layer's expert rows, and their gradients where held, moved in place
        from the current placement to ``placement`` (each logical expert's physical slot), which the dispatch then
        routes by. Each tensor is all-gathered over the ring, a slice of columns at a time (:func:`resolve_move_parts`),
        as an all-to-all would leave the group's point-to-point buffers allocated for the rest of the run. Parameters
        keep their storage, so the optimizer, CUDA graphs and kernel plans holding one stay valid. Raises on every rank
        where a rank holds a gradient its peers lack."""
        placement = tuple(int(slot) for slot in placement)
        refusal = self.expert_placement_refusal()
        if refusal is not None or sorted(placement) != list(range(self.num_experts)):
            raise ValueError(
                f"{type(self).__name__}: no expert placement applies here "
                f"({refusal or f'the placement must permute 0..{self.num_experts - 1}'})."
            )
        params = [param for _, param in self._base_expert_named_params()]
        for param in params:
            if param.shape[0] != self.experts_per_rank:
                raise RuntimeError(
                    f"{type(self).__name__}: an expert parameter of shape {tuple(param.shape)} does not lead with this "
                    f"rank's {self.experts_per_rank} experts, so its rows cannot be placed by measured load. Unset "
                    "HALO_EP_EXPERT_PLACEMENT."
                )
        group = self.ep_config.dispatch_ep_group
        held = rank_max(
            [int(param.grad is not None) for param in params] + [int(param.grad is None) for param in params],
            group=group,
        )
        if any(present and absent for present, absent in zip(held[: len(params)], held[len(params) :], strict=True)):
            raise RuntimeError(
                f"{type(self).__name__}: a rank holds no gradient for expert rows its peers hold one for, so its rows "
                "would move without theirs. Place the experts before a backward or after every rank's."
            )
        sources = torch.tensor(
            resolve_expert_source_slots(
                self.expert_placement, placement, self.ep_size, self.ep_config.dispatch_ep_rank
            ),
            device=self._resident_device(),
        )
        with torch.no_grad():
            for tensor in [*params, *(param.grad for param in params if param.grad is not None)]:
                # Each slice's gather reads its columns before any of them is overwritten.
                for index in resolve_move_parts(tensor.shape, tensor.element_size(), self.ep_size):
                    part = tensor[index]
                    part.copy_(all_gather_cat(part, 0, group, self.ep_size).index_select(0, sources))
        if self._expert_table is None:
            self._expert_table = self._table_of(placement, self._resident_device())
        else:
            # In place: a captured CUDA graph reads the table where it was.
            self._expert_table.copy_(self._table_of(placement, self._expert_table.device))
        self._expert_placement = placement

    def _table_of(self, placement: Sequence[int], device: torch.device) -> torch.Tensor:
        """``placement`` as the dispatch's table, whose last entry maps a selection of no expert (-1) to itself."""
        return torch.tensor([*placement, -1], dtype=torch.int64, device=device)

    def _count_and_place_routing(self, experts: torch.Tensor) -> torch.Tensor:
        """``experts`` (logical ids, -1 for none), counted while armed in an eager pass that counts toward expert load,
        as the physical ids the dispatch takes. A CUDA graph capture counts nothing, so its replays count nothing."""
        if (
            self._placement_counts is not None
            and self.training
            and counts_toward_expert_load()
            and not (experts.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            with torch.no_grad():
                self._placement_counts.add_(
                    sync_free_bincount(experts.clamp(min=0), self.num_experts, dtype=torch.int64, weights=experts >= 0)
                )
        if self._expert_table is None:
            return experts
        return self._expert_table[experts].to(experts.dtype)
