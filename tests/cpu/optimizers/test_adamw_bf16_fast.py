#!/usr/bin/env python
"""CPU tests for ``HALO_ADAMW_FAST_KERNEL``, step-only skip rollback, and coalesced FSDP+EP grad-norm all-reduce, which
takes the real groups of an EP run: FSDP2's full-world mesh group and the EP dispatch group, split from the world."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.distributed.mesh import build_dp_mesh
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.collectives import build_groups
from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from tests.common.gloo import run_gloo_ranks


def test_step_only_skip_rollback_restores_first_and_subsequent_steps():
    p = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    opt = AdamWBF16([("p", p)], lr=1e-3, use_triton=False)

    # First step skipped: state entry should be popped cleanly.
    p.grad = torch.ones_like(p)
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    assert opt.state[p]["step"] == 1
    opt.settle_step(True)
    assert p not in opt.state

    # Real step 1, then skipped step 2: step count rolls back from 2 -> 1 without losing state tensors.
    p.grad = torch.ones_like(p)
    opt.skip_next_step_if(torch.tensor(False))
    opt.step()
    opt.settle_step(False)
    ea_before = opt.state[p]["exp_avg"].clone()
    assert opt.state[p]["step"] == 1

    p.grad = torch.ones_like(p)
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    assert opt.state[p]["step"] == 2
    opt.settle_step(True)
    assert opt.state[p]["step"] == 1
    assert torch.equal(opt.state[p]["exp_avg"], ea_before)


class _FakeClipTrainer(GradientClippingMixin):
    def __init__(self, fsdp_group, ep_group):
        self._device_mesh = None
        self._fsdp_wrapped = True
        self._pp_chain_group = None
        self._ep_config = SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=ep_group)
        self._fsdp_group_obj = fsdp_group
        self._param_id_caches = {}

    def _memoized_param_ids(self, key, fn):
        return fn()

    def _fsdp_norm_group(self):
        return self._fsdp_group_obj

    def _bucket_grad_shards(self, params):
        return {
            "other": [params[0].grad],
            "fsdp_full": [params[1].grad],
            "expert": [params[2].grad],
            "tp1d": [],
            "tp2d": [],
            "dp": [],
        }


def test_coalesced_fsdp_ep_grad_norm_uses_single_all_reduce_when_groups_match():
    shared_group = object()
    other_group = object()
    params = [nn.Parameter(torch.ones(4)) for _ in range(3)]
    params[0].grad = torch.tensor([1.0, 0.0, 0.0, 0.0])  # other: sq=1
    params[1].grad = torch.tensor([2.0, 0.0, 0.0, 0.0])  # fsdp: sq=4
    params[2].grad = torch.tensor([8.0, 0.0, 0.0, 0.0])  # expert/4: sq=64/16=4

    calls_same = []
    calls_diff = []

    def fake_ar(calls):
        def _ar(tensor, op=None, group=None):
            calls.append(group)
            tensor.mul_(2.0)  # simulate 2 identical ranks

        return _ar

    ranks = {id(shared_group): [0, 1], id(other_group): [2, 3]}
    with (
        patch("halo.trainers.parallelism.grad_clipping.current_device", return_value=torch.device("cpu")),
        patch.object(grad_clipping.dist, "get_process_group_ranks", side_effect=lambda group: ranks[id(group)]),
    ):
        with patch("halo.trainers.parallelism.grad_clipping.dist.all_reduce", side_effect=fake_ar(calls_same)):
            norm_same = _FakeClipTrainer(shared_group, shared_group)._compute_global_grad_norm(
                params, expert_divisor=4
            )
        with patch("halo.trainers.parallelism.grad_clipping.dist.all_reduce", side_effect=fake_ar(calls_diff)):
            norm_diff = _FakeClipTrainer(shared_group, other_group)._compute_global_grad_norm(params, expert_divisor=4)

    assert len(calls_same) == 1, f"expected 1 coalesced all_reduce, got {len(calls_same)}"
    assert len(calls_diff) == 2, f"expected 2 all_reduces for distinct groups, got {len(calls_diff)}"
    assert torch.allclose(norm_same, norm_diff)


def _clip_with_real_groups(rank: int) -> None:
    """Rank ``rank`` of two: the clip of an EP run's groups issues one all-reduce, and its norm is the two-reduce one."""
    ep_group = build_groups([[0, 1]], mine=0, what="EP group")
    fsdp_group = build_dp_mesh(2, device_type="cpu").get_group()
    assert fsdp_group is not ep_group, "the mesh took the EP group itself, which the fix does not need"
    params = [nn.Parameter(torch.ones(4)) for _ in range(3)]
    for param, value in zip(params, (1.0 + rank, 2.0, 8.0 * (rank + 1)), strict=True):
        param.grad = torch.tensor([value, 0.0, 0.0, 0.0])
    real_all_reduce, groups = grad_clipping.dist.all_reduce, []

    def counted(tensor, op=None, group=None):
        groups.append(group)
        return real_all_reduce(tensor, op=op, group=group)

    with (
        patch.object(grad_clipping, "current_device", return_value=torch.device("cpu")),
        patch.object(grad_clipping.dist, "all_reduce", side_effect=counted),
    ):
        norm = _FakeClipTrainer(fsdp_group, ep_group)._compute_global_grad_norm(params, expert_divisor=4)
    assert groups == [ep_group], f"rank {rank}: expected one all-reduce over the EP group, got {groups}"
    # other: local 1 + rank; fsdp: 4 per rank; expert: (8 (rank + 1) / 4)^2 per rank.
    expected = (1.0 + rank) ** 2 + 4.0 * 2 + 4.0 + 16.0
    assert torch.equal(norm, torch.tensor(expected).sqrt()), f"rank {rank}: {norm} vs {expected**0.5}"


def test_an_ep_runs_fsdp_and_dispatch_groups_share_one_norm_all_reduce():
    """FSDP2's 1-D mesh over the world takes the default group and the EP dispatch group is split from it: two group
    objects over the same ranks, which the clip still reduces in one all-reduce."""
    run_gloo_ranks(_clip_with_real_groups, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
