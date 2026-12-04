#!/usr/bin/env python
"""The counting sort replayed with new routing weights equals a fresh counting sort of the same ids and weights bit
for bit, forward and backward, under host counts, at ``ep_size`` 1 and under a device row count, reads nothing back from
the device, and its slot positions agree with the torch construction's."""

import torch

from halo.kernels import moe_route_sort
from halo.kernels.moe_route_sort import replay_routing_sort, sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check

# An ep8 rank's receive at Lightning's top-6 and 16 local experts, half the received slots another rank's.
ROWS, TOP_K, LOCAL = 24577, 6, 16


def _receive(sizing: str):
    """Distinct ids per row, over the local range at ``ep_size`` 1, else over twice it."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    width = LOCAL if sizing == "all_local" else 2 * LOCAL
    experts = torch.rand(ROWS, width, generator=generator, device="cuda").argsort(dim=1)[:, :TOP_K]
    counts, valid_rows = None, None
    if sizing == "counts":
        counts = tuple(torch.bincount(experts[experts < LOCAL], minlength=LOCAL).tolist())
    elif sizing == "device_rows":
        valid_rows = torch.tensor([ROWS - 101], dtype=torch.int32, device="cuda")
    return experts, counts, valid_rows


def test_the_replay_is_a_fresh_sort(sizing: str) -> None:
    experts, counts, valid_rows = _receive(sizing)
    generator = torch.Generator(device="cuda").manual_seed(1)
    sort = sort_routing_by_expert(experts, torch.rand(ROWS, TOP_K, device="cuda"), LOCAL, counts, valid_rows)
    weights = torch.rand(ROWS, TOP_K, generator=generator, device="cuda")
    upstream = torch.randn(sort.sorted_token_idx.shape, generator=generator, device="cuda")
    results = []
    for replayed in (False, True):
        leaf = weights.clone().requires_grad_(True)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error" if replayed else "default")
        try:
            out = (
                replay_routing_sort(sort, leaf)
                if replayed
                else sort_routing_by_expert(experts, leaf, LOCAL, counts, valid_rows)
            )
            (grad,) = torch.autograd.grad(out.sorted_weights, leaf, upstream)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        results.append((out.sorted_weights.detach(), grad))
    for got, want in zip(*results, strict=True):
        assert torch.equal(got.view(torch.int32), want.view(torch.int32)), f"{sizing}: the replay moved a bit"
    reference = moe_route_sort._argsort_routing(
        experts.cpu(), weights.cpu(), LOCAL, counts, None if valid_rows is None else valid_rows.cpu()
    )
    assert torch.equal(sort.slot_positions.cpu(), reference.slot_positions), f"{sizing}: slot positions differ"


@gpu_test_main(exact_world_size=1, prefix="moe_route_sort_replay", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for sizing in ("counts", "all_local", "device_rows"):
        record_check(checks, f"the_replay_is_a_fresh_sort[{sizing}]", lambda: test_the_replay_is_a_fresh_sort(sizing))
    return {"checks": checks}


if __name__ == "__main__":
    run()
