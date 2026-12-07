#!/usr/bin/env python
"""``HALO_FSDP_BF16_WIRE_REDUCE``: an fp32 reduce-scatter of bf16 gradients sent as an all-to-all of bf16 shards and
summed in fp32 by the rank that owns each shard. On gloo ranks each shard's sum lies within fp32 summation error of
the exact sum of the bf16 gradients, and two ranks' sum, one fp32 add, is the fp32 reduce-scatter's bit for bit. Under
FSDP2 the groups it takes reduce like the fp32 path: bit for bit wherever each sum has two terms (two ranks, HSDP over
two shards), within a bf16 ulp over four; it takes no group that computes in fp32 or shards over one rank."""

from __future__ import annotations

import datetime

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from halo.distributed import fsdp
from halo.distributed.fsdp import Bf16WireReduceScatter, install_bf16_wire_reduce
from tests.common.gloo import run_gloo_ranks

_PG_TIMEOUT = datetime.timedelta(seconds=120)
_SHARD = 4096
# The fp32 error of a sum of n terms in any order is at most (n - 1) * 2**-24 of the sum of their magnitudes.
_FP32_UNIT = 2.0**-24


def _gradients(world: int) -> list[torch.Tensor]:
    """Every rank's bf16 gradient, the same on every rank: signed, over 2**-20 to 2**20, so fp32 sums round."""
    generator = torch.Generator().manual_seed(0)
    scale = torch.exp2(torch.randint(-20, 21, (world, world * _SHARD), generator=generator).float())
    return list((torch.randn(world, world * _SHARD, generator=generator) * scale).bfloat16())


def _comm_worker(rank: int) -> None:
    world = dist.get_world_size()
    grads = _gradients(world)
    terms = torch.stack(grads).double()[:, rank * _SHARD : (rank + 1) * _SHARD]
    for op, divisor in ((dist.ReduceOp.SUM, 1), (dist.ReduceOp.AVG, world)):
        comm = Bf16WireReduceScatter()
        wire = comm.allocate((world * _SHARD,), dtype=torch.float32, device=torch.device("cpu"))
        output = comm.allocate((_SHARD,), dtype=torch.float32, device=torch.device("cpu"))
        assert (wire.dtype, output.dtype) == (torch.bfloat16, torch.float32), "the input goes bf16, the output fp32"
        wire.copy_(grads[rank])
        comm(output_tensor=output, input_tensor=wire, group=dist.group.WORLD, op=op)
        error = (output.double() - terms.sum(0) / divisor).abs()
        bound = (world - 1) * _FP32_UNIT * terms.abs().sum(0) / divisor
        assert (error <= bound).all(), f"{op}: an fp32 sum lands {(error - bound).max()} past its error bound"
        ring = torch.empty(_SHARD)
        dist.reduce_scatter_tensor(ring, grads[rank].float(), op=dist.ReduceOp.SUM)
        ring /= divisor
        assert ((ring.double() - terms.sum(0) / divisor).abs() <= bound).all()
        if world == 2:
            assert torch.equal(output, ring), f"{op}: one fp32 add differs from the fp32 reduce-scatter's"
    assert Bf16WireReduceScatter().allocate((4,), dtype=torch.bfloat16, device=torch.device("cpu")).dtype == (
        torch.bfloat16
    ), "an input of another dtype keeps it"


def _sharded_grads(mesh, *, wire: bool, compute: torch.dtype = torch.bfloat16) -> tuple[int, list[torch.Tensor]]:
    """One backward of a two-layer bf16 model sharded per layer: how many groups took the wire, and the gradients."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32, bias=False), nn.Linear(32, 8, bias=False)).bfloat16()
    policy = MixedPrecisionPolicy(param_dtype=compute, reduce_dtype=torch.float32)
    for layer in model:
        fully_shard(layer, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)
    fsdp.BF16_WIRE_REDUCE = wire
    installed = install_bf16_wire_reduce(model)
    torch.manual_seed(1 + dist.get_rank())
    inputs = torch.randn(6, 16) * torch.exp2(torch.randint(-8, 9, (6, 1)).float())
    model(inputs.to(compute)).float().square().sum().backward()
    return installed, [param.grad.full_tensor() for param in model.parameters()]


def _fsdp_worker(rank: int, shapes: list[tuple[int, ...]]) -> None:
    for shape in shapes:
        mesh = init_device_mesh(
            "cpu", shape, **({"mesh_dim_names": ("replicate", "shard")} if len(shape) == 2 else {})
        )
        shards = shape[-1]
        none, fp32 = _sharded_grads(mesh, wire=False)
        installed, wired = _sharded_grads(mesh, wire=True)
        assert installed == (2 if shards > 1 else 0), f"{shape}: {installed} groups took the wire"
        for reference, grad in zip(fp32, wired, strict=True):
            if shards <= 2:
                assert torch.equal(grad, reference), f"{shape}: a two-term fp32 sum moved"
            else:
                assert torch.allclose(grad.float(), reference.float(), rtol=2.0**-7, atol=0), f"{shape}: off by a ulp"
        assert none == 0
        if len(shape) == 1:
            assert _sharded_grads(mesh, wire=True, compute=torch.float32)[0] == 0, "an fp32 group took the wire"


@pytest.mark.parametrize("world", [2, 4])
def test_each_shard_is_an_fp32_sum_of_the_bf16_gradients(world):
    run_gloo_ranks(_comm_worker, world, pg_timeout=_PG_TIMEOUT)


@pytest.mark.parametrize(
    ("world", "shapes"),
    [(2, [(2,), (2, 1)]), (4, [(4,), (2, 2)])],
    ids=("two_ranks_and_one_shard", "four_ranks_and_hsdp"),
)
def test_fsdp2_groups_reduce_as_the_fp32_path(world, shapes):
    run_gloo_ranks(_fsdp_worker, world, shapes, pg_timeout=_PG_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
