#!/usr/bin/env python
"""A rank whose experts receive no slot never hands the quack expert FFN an empty sort: a host-counted receive of no
rows takes the per-expert loop, and a sync-free receive of no valid rows sorts every slot of its worst case, all of
them padding behind group ends of zero, which the varlen GEMMs skip on the device."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels.moe_route_sort import sort_routing_by_expert

_HIDDEN = 8
_TOP_K = 6
_LOCAL_EXPERTS = 16


def _compute_path(tokens: torch.Tensor, experts: torch.Tensor, **kwargs) -> list[str]:
    taken = []
    layer = SimpleNamespace(
        _use_grouped_mm=True,
        _compute_experts_grouped=lambda *args, **kw: taken.append("grouped"),
        _compute_experts_loop=lambda *args, **kw: taken.append("loop"),
    )
    weights = torch.rand(experts.shape)
    compute.EPExpertComputeMixin._compute_experts(layer, tokens, experts, weights, torch.bfloat16, **kwargs)
    return taken


def test_a_receive_of_no_rows_takes_the_loop():
    experts = torch.zeros((0, _TOP_K), dtype=torch.long)
    taken = _compute_path(torch.zeros((0, _HIDDEN)), experts, recv_counts=(0,) * _LOCAL_EXPERTS)
    assert taken == ["loop"], f"an empty host-counted receive reached {taken}"


def test_a_sync_free_receive_of_no_valid_rows_sorts_its_worst_case_as_padding():
    rows = 40
    # Padding rows carry local ids, which a device row count of zero must ignore.
    experts = torch.arange(rows * _TOP_K).view(rows, _TOP_K) % _LOCAL_EXPERTS
    valid_rows = torch.zeros(1, dtype=torch.int32)
    taken = _compute_path(torch.zeros((rows, _HIDDEN)), experts, recv_counts=None, valid_rows=valid_rows)
    assert taken == ["grouped"], f"a sync-free receive reached {taken}"
    sorted_token_idx, sorted_weights, _, offs, inv_map, _ = sort_routing_by_expert(
        experts, torch.rand(experts.shape), _LOCAL_EXPERTS, None, valid_rows
    )
    assert sorted_token_idx.numel() == rows * _TOP_K, "the expert FFN would take an empty sort"
    assert not offs.any(), f"a group end past zero: {offs.tolist()}"
    assert not sorted_weights.any(), "a padding slot kept its routing weight"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
