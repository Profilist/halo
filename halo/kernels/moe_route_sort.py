"""Expert-sorted routing for the grouped-GEMM MoE compute. On CUDA a counting sort in three Triton launches, sized by
the dispatch's host-side receive counts, by every slot at ``ep_size`` 1, or by every slot of a receive whose valid row
count stays on the device; off CUDA the torch construction. A sort of the same ids replays with new weights in one
scatter."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.histogram import sync_free_bincount
from halo.kernels.moe_permute import build_inv_map

# Whole rows of the padded top_k, so every slot of a row lands in the one program that builds its ``inv_map``.
_BLOCK_SLOTS = 1024
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
# Elements of one scan tile, blocks x padded local experts.
_SCAN_TILE = 2048
# 0 places the slots by sorting each block (_place_sorted_kernel) instead of counting each slot's place among its
# expert's; both write the same integers.
_COUNTED_PLACE = env_flag("HALO_MOE_ROUTE_SORT_COUNTED_PLACE", True)
# The counted placement's per-block count is a [_BLOCK_SLOTS, padded local experts] scan: past 16 local experts it
# outgrows shared memory, so a rank holding more places by sorting.
_COUNTED_PLACE_MAX_EXPERTS = 16
RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
# At ep_size 1 no dispatch pads, so an id outside the local range came from the routing itself.
NONLOCAL_EXPERT_ID_MESSAGE = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)


class RoutingSort(NamedTuple):
    """:func:`sort_routing_by_expert`'s result. ``slot_positions[s]`` is slot ``s``'s sorted position (int32), the
    sentinel ``len(sorted_token_idx)`` for a slot that sorts nowhere."""

    sorted_token_idx: torch.Tensor
    sorted_weights: torch.Tensor | None
    sorted_expert_ids: torch.Tensor
    offs: torch.Tensor
    inv_map: torch.Tensor
    slot_positions: torch.Tensor


@triton.jit
def _block_slots(
    experts_ptr,
    valid_rows_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    # This program's ROWS rows as ROWS * K_PAD lanes in slot order; lanes past TOP_K or the last row hold no slot. With
    # DEVICE_ROWS the rows from the count at valid_rows_ptr on are padding: in the tensors, holding no local slot.
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    read = exists
    if DEVICE_ROWS:
        read = exists & (row < tl.load(valid_rows_ptr))
    expert = tl.load(experts_ptr + slot, mask=read, other=-1)
    local = read & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


# The row, block and slot counts change every dispatch; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _histogram_kernel(
    experts_ptr,
    valid_rows_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    # hist[b, e] = the local slots of block b routed to expert e.
    _, _, _, expert, local = _block_slots(
        experts_ptr, valid_rows_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS, DEVICE_ROWS
    )
    counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit(do_not_specialize=["n_blocks", "n_valid"])
def _scan_kernel(
    hist_ptr,
    offs_ptr,
    shift_ptr,
    ok_ptr,
    n_blocks,
    n_local,
    n_valid,
    E_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
    BOUNDED: tl.constexpr,
):
    # offs[e] = the end of expert e's group, its slots and every lower expert's summed over the blocks.
    # shift[b, e] = where block b's first expert-e slot lands, minus that slot's position in the block's sorted order.
    # ok = the local slots number n_valid (or <= n_valid under BOUNDED), the host count that sized the outputs.
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    end = tl.cumsum(totals, axis=0)
    tl.store(offs_ptr + e, end, mask=e < n_local)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)
    total = tl.sum(totals, axis=0)
    tl.store(ok_ptr, (total <= n_valid if BOUNDED else total == n_valid).to(tl.int32))


@triton.jit(do_not_specialize=["n_rows", "n_valid"])
def _place_kernel(
    experts_ptr,
    valid_rows_ptr,
    weights_ptr,
    hist_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    lane, slot, exists, expert, local = _block_slots(
        experts_ptr, valid_rows_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS, DEVICE_ROWS
    )
    pid = tl.program_id(0).to(tl.int64)
    # A local slot's place among the block's slots of its expert, counted in slot order (the expert's group keeps the
    # slots' order), lands it at the block's start in that group: shift places the block's first slot of each expert
    # at its position in the block's slots sorted by expert, the local slots of lower experts before it.
    e = tl.arange(0, E_PAD)
    of_expert = (expert[:, None] == e[None, :]) & local[:, None]
    rank = tl.sum(tl.where(of_expert, tl.cumsum(of_expert.to(tl.int32), axis=0), 0), axis=1) - 1
    hist = tl.load(hist_ptr + pid * E_PAD + e)
    start = tl.load(shift_ptr + pid * E_PAD + e) + tl.cumsum(hist, axis=0) - hist
    dest = tl.where(local, tl.sum(tl.where(of_expert, start[None, :], 0), axis=1).to(tl.int64) + rank, n_valid)
    row = pid * ROWS + lane // K_PAD
    tl.store(sorted_token_ptr + dest, row, mask=local)
    tl.store(sorted_weight_ptr + dest, tl.load(weights_ptr + slot, mask=local), mask=local)
    tl.store(sorted_expert_ptr + dest, expert, mask=local)
    tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
    # Each row's sorted positions ascending, its non-local slots last as the sentinel n_valid.
    row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
    tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


@triton.jit(do_not_specialize=["n_rows", "n_valid"])
def _place_sorted_kernel(
    experts_ptr,
    valid_rows_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    lane, slot, exists, expert, local = _block_slots(
        experts_ptr, valid_rows_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS, DEVICE_ROWS
    )
    pid = tl.program_id(0).to(tl.int64)
    # The block's slots by expert, in slot order within one: (expert, lane) packed in one int64 and sorted, the
    # non-local slots keyed past every expert. A sorted lane's position is its index ``lane``.
    key = tl.where(local, expert, n_local).to(tl.int64)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
    s_key = packed >> LANE_BITS
    s_lane = packed - (s_key << LANE_BITS)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_valid)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
    tl.store(sorted_weight_ptr + s_dest, tl.load(weights_ptr + s_slot, mask=s_local), mask=s_local)
    tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
    # Back in slot order by a sort on the lane (every lane distinct), then each row's sorted positions ascending, its
    # non-local slots last as the sentinel n_valid.
    dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
    tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
    row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
    tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


def _slot_weight_grad(
    sorted_weights_grad: torch.Tensor, dest: torch.Tensor, weights_shape: torch.Size
) -> torch.Tensor:
    """Each slot's gradient read back at its sorted position; the zero padded on at the sentinel is every slot's that
    sorts nowhere. gather, as index_select takes a separate kernel for an index of up to 16 rows: one kernel at every
    receive size, loaded by the warm-up."""
    return F.pad(sorted_weights_grad, (0, 1)).gather(0, dest).view(weights_shape)


class _CountingSort(torch.autograd.Function):
    """Only the gate weights carry a gradient, each slot's read back at its sorted position."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
        valid_rows: torch.Tensor | None,
        max_slots: int | None = None,
        zero_tail: bool = True,
    ):
        n_rows, top_k = experts.shape
        device = experts.device
        k_pad = triton.next_power_of_2(top_k)
        rows = _BLOCK_SLOTS // k_pad
        e_pad = triton.next_power_of_2(num_local_experts)
        n_blocks = triton.cdiv(n_rows, rows)
        bounded = valid_rows is not None and max_slots is not None and max_slots < n_rows * top_k
        n_valid = max_slots if bounded else (n_rows * top_k if counts is None else sum(counts))
        experts, weights = experts.contiguous(), weights.contiguous()
        hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
        shift = torch.empty_like(hist)
        offs = torch.empty(num_local_experts, dtype=torch.int32, device=device)
        ok = torch.empty(1, dtype=torch.int32, device=device)
        dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
        # Under a device row count the local slots fill only a prefix: zeros past it keep the row indices in range and
        # the routing weights finite for kernels that run over every position (skipped when caller only reads [:offs[-1]]).
        alloc = torch.empty if (valid_rows is None or not zero_tail) else torch.zeros
        sorted_token_idx = alloc(n_valid, dtype=torch.long, device=device)
        sorted_weights = alloc(n_valid, dtype=weights.dtype, device=device)
        sorted_expert_ids = alloc(n_valid, dtype=experts.dtype, device=device)
        inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
        block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad, "DEVICE_ROWS": valid_rows is not None}
        rows_ptr = offs if valid_rows is None else valid_rows
        _histogram_kernel[(n_blocks,)](experts, rows_ptr, hist, n_rows, num_local_experts, **block)
        _scan_kernel[(1,)](
            hist,
            offs,
            shift,
            ok,
            n_blocks,
            num_local_experts,
            n_valid,
            E_PAD=e_pad,
            CHUNK=max(1, _SCAN_TILE // e_pad),
            BOUNDED=bounded,
        )
        # Before the placement, as a wrong total would write past the outputs the counts sized or leave them short.
        if valid_rows is None or bounded:
            msg = (
                "Bounded sync-free slot cap exceeded by routing skew; set HALO_EP_BOUNDED_SYNC_FREE=0."
                if bounded
                else (NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
            )
            torch._assert_async(ok, msg)
        outputs = (dest, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map)
        scalars = (n_rows, num_local_experts, n_valid)
        if _COUNTED_PLACE and e_pad <= _COUNTED_PLACE_MAX_EXPERTS:
            _place_kernel[(n_blocks,)](experts, rows_ptr, weights, hist, shift, *outputs, *scalars, **block)
        else:
            _place_sorted_kernel[(n_blocks,)](
                experts, rows_ptr, weights, shift, *outputs, *scalars, LANE_BITS=_LANE_BITS, **block
            )
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map, dest)
        # The integer outputs take no gradient; materialized, each would cost a zero-fill in every backward.
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad, _dest_grad):
        if sorted_weights_grad is None:
            return None, None, None, None, None, None, None
        (dest,) = ctx.saved_tensors
        return _slot_weight_grad(sorted_weights_grad, dest, ctx.weights_shape), None, None, None, None, None, None


# Eager under torch.compile, as its kernels are already fused and, traced, the host counts would become graph inputs
# that change every step.
@torch.compiler.disable
def _counting_sort(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    valid_rows: torch.Tensor | None = None,
    max_slots: int | None = None,
    zero_tail: bool = True,
) -> RoutingSort:
    return RoutingSort(
        *_CountingSort.apply(weights, experts, num_local_experts, counts, valid_rows, max_slots, zero_tail)
    )


def _argsort_routing(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    valid_rows: torch.Tensor | None = None,
) -> RoutingSort:
    """``counts`` sizes the compaction, None when every id is local; ``valid_rows`` as for the counting sort, read
    back on the host."""
    n_rows, top_k = experts.shape
    if valid_rows is not None:
        return _padded_argsort_routing(experts, weights, num_local_experts, int(valid_rows.item()))
    flat_experts = experts.reshape(-1)
    flat_weights = weights.reshape(-1)
    flat_token_idx = torch.arange(n_rows, device=experts.device).unsqueeze(1).expand(-1, top_k).reshape(-1)
    slots = torch.arange(n_rows * top_k, device=experts.device)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        # An id outside the range would be sorted in as an expert of its own, misaligning the groups.
        torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
    else:
        num_valid = sum(counts)
        # A count that disagrees with the received ids would silently truncate or -1-pad the compaction.
        torch._assert_async(valid.sum() == num_valid, RECEIVE_COUNTS_DISAGREE)
        valid_idx = torch.nonzero_static(valid, size=num_valid).squeeze(1)
        flat_experts = flat_experts[valid_idx]
        flat_weights = flat_weights[valid_idx]
        flat_token_idx = flat_token_idx[valid_idx]
        slots = slots[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_token_idx = flat_token_idx[order]
    # unique_consecutive(return_counts=True) would size its output from the run count.
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_rows, top_k)
    n_sorted = sorted_token_idx.numel()
    dest = torch.full((n_rows * top_k,), n_sorted, dtype=torch.int32, device=experts.device)
    dest[slots[order]] = torch.arange(n_sorted, dtype=torch.int32, device=experts.device)
    return RoutingSort(sorted_token_idx, flat_weights[order], sorted_expert_ids, offs, inv_map, dest)


def _padded_argsort_routing(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, valid_rows: int
) -> RoutingSort:
    """The rows from ``valid_rows`` on as padding: the local slots of the rows before it sorted, the outputs sized for
    every slot with zeros after, the sentinel past every slot."""
    n_rows, top_k = experts.shape
    bound = n_rows * top_k
    padded = experts.clone()
    padded[valid_rows:] = -1
    local = (padded >= 0) & (padded < num_local_experts)
    counts = tuple(torch.bincount(padded[local], minlength=num_local_experts).tolist())
    token_idx, sorted_weights, expert_ids, offs, inv_map, dest = _argsort_routing(
        padded, weights, num_local_experts, counts
    )
    pad = bound - token_idx.numel()
    inv_map = torch.where(inv_map == token_idx.numel(), bound, inv_map)
    dest = torch.where(dest == token_idx.numel(), bound, dest)
    return RoutingSort(
        F.pad(token_idx, (0, pad)), F.pad(sorted_weights, (0, pad)), F.pad(expert_ids, (0, pad)), offs, inv_map, dest
    )


def sort_routing_by_expert(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    valid_rows: torch.Tensor | None = None,
    *,
    max_slots: int | None = None,
    zero_tail: bool = True,
) -> RoutingSort:
    """Each local expert's slots in slot order, ids outside ``[0, num_local_experts)`` (DeepEP's ``-1``) dropped,
    ``offs`` the int32 group ends. ``counts[e]`` is the host-side slot count of expert ``e``, None when every id is
    local; a size that disagrees with the ids trips a device-side assert. ``valid_rows``, a one-element int32 tensor in
    place of ``counts``, marks the rows from it on as padding: the outputs then hold every slot (or ``max_slots`` when
    bounded), the local ones first, zeros after ``offs[-1]`` unless ``zero_tail=False``. On CUDA nothing is read back
    and the kernels take only unspecialized launch scalars, so one compile serves every receive, where the torch argsort
    picks kernels by slot count. A per-sort copy of the counts would stage through a pinned host block and grow the
    pinned pool. Both paths return the same integers in the same order."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if valid_rows is not None and counts is not None:
        raise ValueError("A device row count replaces the host counts")
    if experts.is_cuda:
        return _counting_sort(experts, weights, num_local_experts, counts, valid_rows, max_slots, zero_tail)
    return _argsort_routing(experts, weights, num_local_experts, counts, valid_rows)


class _ReplayedSortedWeights(torch.autograd.Function):
    """``weights`` at the sorted positions a sort of the same ids found, with that sort's backward."""

    @staticmethod
    def forward(ctx, weights: torch.Tensor, dest: torch.Tensor, n_sorted: int):
        # Every slot that sorts nowhere lands on the sentinel past the end, which is dropped; a padded sort's tail
        # stays zero, as the sort leaves it.
        sorted_weights = weights.new_zeros(n_sorted + 1).scatter_(0, dest, weights.reshape(-1))[:n_sorted]
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        return sorted_weights

    @staticmethod
    def backward(ctx, sorted_weights_grad):
        (dest,) = ctx.saved_tensors
        return _slot_weight_grad(sorted_weights_grad, dest, ctx.weights_shape), None, None


def replay_routing_sort(sort: RoutingSort, weights: torch.Tensor) -> RoutingSort:
    """``sort`` with ``weights`` sorted in place of its own: what :func:`sort_routing_by_expert` returns for the ids
    ``sort`` sorted and these weights, bit for bit both ways, in one scatter."""
    n_sorted = sort.sorted_token_idx.shape[0]
    return sort._replace(sorted_weights=_ReplayedSortedWeights.apply(weights, sort.slot_positions, n_sorted))


def warm_route_sort_kernels(
    top_k: int, num_local_experts: int, device: torch.device, *, bounded: bool = False
) -> None:
    """Sort one synthetic receive forward and backward with grad enabled, under host counts and under a device row
    count, and replay the second; one call each covers every receive size. The ids and weights carry the dtypes the expert compute is handed:
    int64 (DeepEP's ``topk_idx_t``, the routers' top-k) and fp32 (DeepEP's, and every family's routing casts to it)."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_weights = sort_routing_by_expert(experts, weights, num_local_experts, counts)[1]
    torch.autograd.grad(sorted_weights.sum(), weights)
    valid_rows = torch.ones(1, dtype=torch.int32, device=device)
    sort = sort_routing_by_expert(experts, weights, num_local_experts, None, valid_rows)
    torch.autograd.grad(sort.sorted_weights.sum(), weights)
    torch.autograd.grad(replay_routing_sort(sort, weights).sorted_weights.sum(), weights)
    if bounded:
        # The bounded sort's scan (``max_slots`` below every slot): two rows bounded to one row's slots.
        experts = torch.zeros((2, top_k), dtype=torch.long, device=device)
        weights = torch.zeros((2, top_k), dtype=torch.float32, device=device, requires_grad=True)
        sort = sort_routing_by_expert(experts, weights, num_local_experts, None, valid_rows, max_slots=top_k)
        torch.autograd.grad(sort.sorted_weights.sum(), weights)
