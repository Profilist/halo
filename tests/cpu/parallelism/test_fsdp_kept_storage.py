#!/usr/bin/env python
"""A ZeRO-2 FSDP2 group whose gathered parameters graphs read in place keeps them at one address on two gloo ranks:
a reshard leaves the storage allocated, the next step's all-gather writes the updated shards into it, and the
parameter is pinned for the graphs from its first gather. FSDP2's own reshard frees it, the control."""

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from halo.distributed.fsdp import fsdp2_param_groups, install_kept_unsharded_storage
from halo.models.checkpoint_graphs import _pinned_ids
from tests.common.gloo import run_gloo_ranks

WORLD = 2
STEPS = 3


def _gathered(model: nn.Module) -> list[nn.Parameter]:
    return [fsdp_param._unsharded_param for group in fsdp2_param_groups(model) for fsdp_param in group.fsdp_params]


def _keep_worker(rank: int, keep: bool) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 16))
    fully_shard(model, mesh=init_device_mesh("cpu", (WORLD,)), reshard_after_forward=False)
    (group,) = fsdp2_param_groups(model)
    if keep:
        install_kept_unsharded_storage(group)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    addresses = []
    for step in range(STEPS):
        torch.manual_seed(100 + step + rank)
        model(torch.randn(4, 16)).square().sum().backward()
        gathered = _gathered(model)
        held = [parameter.untyped_storage().size() > 0 for parameter in gathered]
        assert all(held) == keep and any(held) == keep, f"step {step}: storage held {held}, keep={keep}"
        if keep:
            addresses.append([parameter.data_ptr() for parameter in gathered])
            assert _pinned_ids(gathered) == {id(parameter) for parameter in gathered}, "not pinned at its gather"
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        # The next forward reads the updated shards, not the kept storage's previous values.
        expected = [parameter.full_tensor() for parameter in model.parameters()]
        model.unshard()
        assert all(torch.equal(a, b) for a, b in zip(_gathered(model), expected, strict=True)), f"stale at {step}"
        model.reshard()
    if keep:
        assert all(row == addresses[0] for row in addresses), f"the gathered storage moved: {addresses}"
    dist.barrier()


@pytest.mark.cpu
@pytest.mark.parametrize("keep", [True, False], ids=["kept", "fsdp2_frees"])
def test_kept_storage_stays_put_and_reads_the_update(keep):
    run_gloo_ranks(_keep_worker, WORLD, keep)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
