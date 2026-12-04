#!/usr/bin/env python
"""A reentrant recompute handed its first pass's routing ids reuses that pass's expert sort and re-sorts only the
routing weights: its output and the gradients of the tokens, the routing weights and every expert parameter equal a
recompute that sorts again, bit for bit, with one sort between the two passes. Handed other ids, or under a
non-reentrant scope, or with the knob off, the recompute sorts again. The replay matches a fresh sort of the same ids
and weights bit for bit both ways, on host counts, at ``ep_size`` 1 and under a device row count."""

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels.moe_route_sort import replay_routing_sort, sort_routing_by_expert
from halo.models.gradient_checkpointing import RecomputeScope
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive

ROWS_PER_EXPERT = 24


class _SortCount:
    def __init__(self):
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return sort_routing_by_expert(*args, **kwargs)


def _grads(layer, out, tokens, weights):
    params = [param for _, param in layer.expert_named_params() if param.requires_grad]
    grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(2)).to(out.dtype)
    return torch.autograd.grad(out, [tokens, weights, *params], grad)


def _passes(layer, *, replayed_ids: bool, reentrant: bool = True):
    """The recompute's output and gradients after a first pass in the same scope, and the sorts both passes ran."""
    tokens, experts, weights, counts = routed_receive(layer, ROWS_PER_EXPERT)
    tokens = torch.randn(tokens.shape, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
    weights = weights.detach().requires_grad_(True)
    scope = RecomputeScope()
    count = _SortCount()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(compute, "sort_routing_by_expert", count)
        with torch.set_grad_enabled(not reentrant), scope:
            layer._compute_experts(tokens, experts, weights, torch.float32, recv_counts=counts)
        recompute_ids = experts if replayed_ids else experts.clone()
        with scope:
            out = layer._compute_experts(tokens, recompute_ids, weights, torch.float32, recv_counts=counts)
    return out, _grads(layer, out, tokens, weights), count.calls


@pytest.mark.parametrize("layout", ("ep1", "ep2"))
@pytest.mark.parametrize("family", ("qwen3_moe", "gpt_oss"))
def test_a_replayed_sort_keeps_every_bit(monkeypatch, family, layout):
    layer = gemm_layer(family, layout, "defaults").float()
    out, grads, sorts = _passes(layer, replayed_ids=True)
    monkeypatch.setattr(compute, "ROUTING_SORT_REPLAY", False)
    want_out, want_grads, want_sorts = _passes(layer, replayed_ids=True)
    assert (sorts, want_sorts) == (1, 2)
    assert torch.equal(out, want_out)
    for got, want in zip(grads, want_grads, strict=True):
        assert torch.equal(got, want)


def test_other_ids_or_a_non_reentrant_scope_sort_again():
    layer = gemm_layer("qwen3_moe", "ep2", "defaults").float()
    assert _passes(layer, replayed_ids=False)[2] == 2
    assert _passes(layer, replayed_ids=True, reentrant=False)[2] == 2


def _receive(rows: int, top_k: int, local: int, generator: torch.Generator):
    """Ids over twice the local range, so half the slots sort nowhere, each row's ids distinct."""
    experts = torch.stack([torch.randperm(2 * local, generator=generator)[:top_k] for _ in range(rows)])
    return experts, torch.rand(rows, top_k, generator=generator)


@pytest.mark.parametrize("sizing", ("counts", "all_local", "device_rows"))
def test_the_replay_is_a_fresh_sort_of_the_same_ids(sizing):
    generator = torch.Generator().manual_seed(3)
    rows, top_k, local = 37, 4, 8
    experts, first_weights = _receive(rows, top_k, local, generator)
    counts, valid_rows = None, None
    if sizing == "all_local":
        experts = experts % local
    elif sizing == "counts":
        local_ids = experts[experts < local]
        counts = tuple(torch.bincount(local_ids, minlength=local).tolist())
    else:
        valid_rows = torch.tensor([rows - 5], dtype=torch.int32)
    sort = sort_routing_by_expert(experts, first_weights, local, counts, valid_rows)
    weights = torch.rand(rows, top_k, generator=generator)
    upstream = torch.randn(sort.sorted_token_idx.shape, generator=generator)
    results = []
    for build in (
        lambda w: sort_routing_by_expert(experts, w, local, counts, valid_rows),
        lambda w: replay_routing_sort(sort, w),
    ):
        leaf = weights.clone().requires_grad_(True)
        sorted_weights = build(leaf).sorted_weights
        results.append((sorted_weights.detach(), torch.autograd.grad(sorted_weights, leaf, upstream)[0]))
    for got, want in zip(*results, strict=True):
        assert torch.equal(got, want)
    # Each slot's position holds its row and its expert; the slots that sort nowhere hold the sentinel.
    n_sorted = sort.sorted_token_idx.shape[0]
    positions = sort.slot_positions.long()
    placed = positions < n_sorted
    slots = torch.arange(rows * top_k)
    assert torch.equal(sort.sorted_token_idx[positions[placed]], slots[placed] // top_k)
    assert torch.equal(sort.sorted_expert_ids[positions[placed]], experts.reshape(-1)[placed])
    live = (experts.reshape(-1) < local) & (slots // top_k < (rows if valid_rows is None else int(valid_rows)))
    assert torch.equal(placed, live)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
