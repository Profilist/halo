#!/usr/bin/env python
"""HALO_EP_REPLICATE_SPINE: which EP runs replicate their non-expert spine instead of sharding it with FSDP2 (only plain
EP with backward grad hooks, a short declared forward and the memory budget), what the replication costs per rank, and
that it starts every replica from rank 0's weights and leaves each trainable parameter's gradient its DP average once a
step's backward exits, as an explicit all-reduce would. Off the knob nothing replicates."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.checkpoint.parallel.optimizer_meta import OptimizerStateFingerprint
from halo.distributed.grad_reduce import deferred_grad_reductions
from halo.trainers.parallelism import replicated_spine
from halo.trainers.parallelism.replicated_spine import replicate_spine, spine_extra_bytes, spine_replication_refusal
from tests.common.gloo import run_gloo_ranks

WORLD_SIZE = 2


def _config(**overrides):
    base = {
        "is_pp_mode": False,
        "is_cp_mode": False,
        "is_tp_mode": False,
        "expert_tp_size": 1,
        "experts_fsdp_managed": False,
        "use_hsdp": False,
        "fp32_non_ep_params": False,
        "forward_token_budget": 1024,
        "stage_world_size": 8,
    }
    return SimpleNamespace(**{**base, **overrides})


def _ep_config(**overrides):
    return SimpleNamespace(**{"uses_backward_grad_hooks": True, "has_grad_sync_peers": True, **overrides})


def _spine(numel: int = 1000):
    return [nn.Parameter(torch.zeros(numel, dtype=torch.bfloat16))]


@pytest.fixture
def knob_on(monkeypatch):
    monkeypatch.setattr(replicated_spine, "REPLICATE_SPINE", True)


def _refusal(config=None, ep_config=None, spine=None, **kwargs):
    kwargs = {"multimodal": False, "quantized_base": False, **kwargs}
    return spine_replication_refusal(config or _config(), ep_config or _ep_config(), spine or _spine(), **kwargs)


def test_off_by_default_nothing_replicates():
    assert "off" in _refusal()


@pytest.mark.usefixtures("knob_on")
def test_a_short_plain_ep_run_replicates():
    assert _refusal() is None


@pytest.mark.usefixtures("knob_on")
@pytest.mark.parametrize(
    ("config", "ep_config", "kwargs", "reason"),
    [
        (_config(is_pp_mode=True), None, {}, "pipeline"),
        (_config(is_cp_mode=True), None, {}, "context"),
        (_config(is_tp_mode=True), None, {}, "tensor"),
        (_config(expert_tp_size=2), None, {}, "expert tensor"),
        (_config(experts_fsdp_managed=True), None, {}, "FSDP-managed"),
        (_config(use_hsdp=True), None, {}, "HSDP"),
        (_config(fp32_non_ep_params=True), None, {}, "fp32"),
        (None, _ep_config(uses_backward_grad_hooks=False), {}, "deferred sweep"),
        (None, None, {"multimodal": True}, "multimodal"),
        (None, None, {"quantized_base": True}, "quantized"),
        (_config(forward_token_budget=8192), None, {}, "tokens"),
        (_config(forward_token_budget=0), None, {}, "undeclared"),
    ],
)
def test_every_other_run_keeps_fsdp2(config, ep_config, kwargs, reason):
    assert reason in (_refusal(config, ep_config, **kwargs) or "")


@pytest.mark.usefixtures("knob_on")
def test_the_memory_budget_bounds_it(monkeypatch):
    monkeypatch.setattr(replicated_spine, "REPLICATE_SPINE_GIB", 1)
    # 0.5 GiB of trainable bf16 weight, on the meta device: ~1.75 GiB extra per rank at dp 8.
    big = [nn.Parameter(torch.empty(1 << 28, dtype=torch.bfloat16, device="meta"))]
    assert "GiB" in _refusal(spine=big)


def test_the_extra_memory_counts_weight_gradient_and_moments_minus_the_shard():
    trainable = nn.Parameter(torch.zeros(1024, dtype=torch.bfloat16))
    frozen = nn.Parameter(torch.zeros(1024, dtype=torch.bfloat16), requires_grad=False)
    # trainable: weight + gradient + two moments = 4 x 2 KiB; frozen: weight only, 2 KiB; minus one eighth.
    whole = 4 * 2048 + 2048
    assert spine_extra_bytes([trainable, frozen], 8) == whole - whole // 8


def test_a_meta_without_the_flag_reads_as_a_sharded_spine():
    live = OptimizerStateFingerprint(
        world_size=8,
        ep_size=8,
        expert_tp_size=1,
        cp_size=1,
        tp_size=1,
        pp_size=1,
        fsdp_shard_ep1_experts=False,
        optimizer_class="AdamWBF16",
        ep_scope="node",
        use_grouped_gemm=True,
        use_hsdp=False,
        nvlink_domain_size=8,
        expert_replica_size=1,
    )
    saved = {k: v for k, v in live.to_dict().items() if k != "replicated_spine"}
    assert live.mismatches(saved) == []
    assert replace(live, replicated_spine=True).mismatches(saved) == ["replicated_spine: saved=False current=True"]


def _worker(rank: int) -> None:
    torch.manual_seed(rank)  # every rank starts from its own draw, as an unbroadcast replica could
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    spine = list(model.parameters())
    ep_config = SimpleNamespace(stage_world_size=WORLD_SIZE, dp_scope_group=None, fp32_grad_reduce=True)
    handles = replicate_spine(spine, ep_config)
    assert len(handles) == len(spine)
    for param in spine:
        reference = param.detach().clone()
        dist.broadcast(reference, src=0)
        assert torch.equal(param.detach(), reference), "a replica kept its own weights"
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(100 + rank))
    # The local gradients, then each one's explicit average.
    local = torch.autograd.grad(model(x).square().sum(), spine)
    expected = []
    for grad in local:
        total = grad.clone()
        dist.all_reduce(total)
        expected.append(total / WORLD_SIZE)
    with deferred_grad_reductions():
        model(x).square().sum().backward()
    for param, want in zip(spine, expected, strict=True):
        torch.testing.assert_close(param.grad, want, rtol=1e-6, atol=1e-6)
        mirror = param.grad.clone()
        dist.broadcast(mirror, src=0)
        assert torch.equal(param.grad, mirror), "the replicas' gradients differ"


def test_replicas_start_alike_and_average_their_gradients():
    run_gloo_ranks(_worker, WORLD_SIZE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
