#!/usr/bin/env python3
"""``id(param)`` memos must not survive the wrapping that replaces Parameter objects, or every EP param lands in the
wrong grad-norm bucket silently. Setup calls ``_get_ep_param_ids`` before wrapping. The grad sweep's parameter classes
and the norm's group share the store, so a later step walks no parameter."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.ep_layers import EPLayersMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from tests.common.ep_stubs import StubEPLayerBase

E, H, M = 2, 4, 8
# One EP group of two ranks: the sweep divides the expert gradients in place, with no collective.
SINGLE_GROUP_SWEEP = SimpleNamespace(
    runs_post_backward_sweep=True,
    sweep_reduces_across_replicas=False,
    expert_replica_group=None,
    stage_world_size=2,
    expert_tp_size=1,
    fp32_grad_reduce=False,
)


class _StubEPLayer(StubEPLayerBase):
    def __init__(self):
        super().__init__()
        self.ep_config = SimpleNamespace(
            fsdp_shard_ep1_experts=False,
            ep_group_size=2,
            experts_fsdp_managed=False,
            sweep_reduces_across_replicas=False,
        )
        self.gate = nn.Linear(H, E, bias=False)  # The base's default _ROUTER_ATTR.
        self.gate_proj = nn.Parameter(torch.randn(E, H, M))
        self.down_proj = nn.Parameter(torch.randn(E, M, H))


class _StubTrainer(EPLayersMixin, GradientClippingMixin, GradientSyncMixin):
    def __init__(self):
        self.model = nn.Sequential(nn.Linear(H, H), _StubEPLayer())
        self._param_id_caches = {}

    def _top_level_model(self) -> nn.Module:
        return self.model


def _rewrap_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Returns the displaced Parameters, which the caller must keep: CPython recycles freed addresses, and the stale
    set would match by coincidence."""
    displaced = []
    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            displaced.append(param)
            setattr(module, name, nn.Parameter(param.detach().clone(), requires_grad=param.requires_grad))
    return displaced


def _live_ep_ids(model: nn.Module) -> set:
    return {id(p) for m in model.modules() if isinstance(m, EPMoELayerBase) for p in m.parameters()}


def test_the_ep_layer_list_follows_the_model_object():
    """The PP split hands the trainer its stage."""
    trainer = _StubTrainer()
    layers = trainer._ep_layers()
    assert layers == [trainer.model[1]] and trainer._ep_layers() is layers
    trainer.model = nn.Sequential(nn.Linear(H, H))
    assert trainer._ep_layers() == []


def test_stale_ids_would_misclassify_every_ep_param():
    trainer = _StubTrainer()
    pre_wrap = set(trainer._get_ep_param_ids())
    assert pre_wrap, "fixture must expose EP params"

    displaced = _rewrap_parameters(trainer.model)  # noqa: F841 — held so the ids cannot be recycled

    # The memo names nothing the model now holds.
    assert trainer._get_ep_param_ids() == pre_wrap, "memo must genuinely be sticky (else this test proves nothing)"
    assert not (pre_wrap & _live_ep_ids(trainer.model)), (
        "the rewrap must actually replace the objects for this test to be meaningful"
    )


def test_invalidation_makes_the_memo_name_the_surviving_objects():
    trainer = _StubTrainer()
    trainer._get_ep_param_ids()
    trainer._get_sharded_expert_param_ids()

    displaced = _rewrap_parameters(trainer.model)  # noqa: F841 — held so the ids cannot be recycled
    trainer._param_id_caches.clear()

    assert trainer._get_ep_param_ids() == _live_ep_ids(trainer.model)
    # The router is replicated, not distributed.
    sharded = trainer._get_sharded_expert_param_ids()
    assert sharded < trainer._get_ep_param_ids()
    assert sharded == {id(trainer.model[1].gate_proj), id(trainer.model[1].down_proj)}


def test_every_memoized_id_set_lives_in_the_one_store_the_wrap_clears():
    """A memo kept on its own attribute would survive the one ``clear()`` and fail silently in the grad-norm bucket."""
    trainer = _StubTrainer()
    trainer._get_ep_param_ids()
    trainer._get_sharded_expert_param_ids()
    trainer._tp_sharded_plain_param_ids()
    trainer._tp_per_head_norm_param_ids()
    assert len(trainer._param_id_caches) == 4, sorted(trainer._param_id_caches)
    assert set(vars(trainer)) == {"model", "_param_id_caches", "_ep_layers_of"}, sorted(vars(trainer))


def _swept_expert_grads(trainer: _StubTrainer, step: int) -> list[torch.Tensor]:
    """The expert gradients after ``step``'s sweep over unit gradients."""
    trainer.state = SimpleNamespace(global_step=step)
    for param in trainer.model.parameters():
        param.grad = torch.ones_like(param)
    trainer._run_deferred_grad_sweep()
    return [trainer.model[1].gate_proj.grad, trainer.model[1].down_proj.grad]


def test_the_sweep_classifies_once_per_wrap():
    """A stale classification would divide the Parameters the wrap displaced and leave the live experts' gradients
    whole."""
    trainer = _StubTrainer()
    trainer._ep_config = SINGLE_GROUP_SWEEP
    trainer.optimizer = None
    classify = trainer._classify_deferred_params
    classified = []
    trainer._classify_deferred_params = lambda ep_cfg: classified.append(ep_cfg) or classify(ep_cfg)
    halved = [torch.full((E, H, M), 0.5), torch.full((E, M, H), 0.5)]

    for step in range(2):
        assert all(map(torch.equal, _swept_expert_grads(trainer, step), halved))
    assert len(classified) == 1, "a later step walked the parameters again"

    displaced = _rewrap_parameters(trainer.model)  # noqa: F841 — held so the ids cannot be recycled
    trainer._param_id_caches.clear()
    assert all(map(torch.equal, _swept_expert_grads(trainer, 2), halved))
    assert len(classified) == 2


def test_the_sweep_classifies_again_when_a_parameter_starts_or_stops_training():
    """A classification kept past a freeze would still divide the frozen expert, and one kept past a thaw would leave
    the thawed expert's gradient whole."""
    trainer = _StubTrainer()
    trainer._ep_config = SINGLE_GROUP_SWEEP
    trainer.optimizer = None
    classify = trainer._classify_deferred_params
    classified = []
    trainer._classify_deferred_params = lambda ep_cfg: classified.append(ep_cfg) or classify(ep_cfg)
    gate_proj, down_proj = trainer.model[1].gate_proj, trainer.model[1].down_proj

    _swept_expert_grads(trainer, 0)
    gate_proj.requires_grad_(False)
    gate_grad, down_grad = _swept_expert_grads(trainer, 1)
    assert len(classified) == 2, "a freeze kept the last classification"
    assert torch.equal(gate_grad, torch.ones_like(gate_proj)), "the frozen expert's gradient was still divided"
    assert torch.equal(down_grad, torch.full_like(down_proj, 0.5))
    _swept_expert_grads(trainer, 2)
    assert len(classified) == 2, "an unchanged step classified again"
    gate_proj.requires_grad_(True)
    gate_grad, _ = _swept_expert_grads(trainer, 3)
    assert len(classified) == 3, "a thaw kept the last classification"
    assert torch.equal(gate_grad, torch.full_like(gate_proj, 0.5)), "the thawed expert's gradient was left whole"


def test_the_norm_resolves_its_fsdp_group_once_per_wrap(monkeypatch):
    """The group comes off the first sharded parameter; with none, the stage group."""
    reduced_over = []

    def all_reduce(tensor, op=None, group=None):
        reduced_over.append(group)

    fake_dist = SimpleNamespace(ReduceOp=torch.distributed.ReduceOp, all_reduce=all_reduce)
    monkeypatch.setattr(grad_clipping, "dist", fake_dist)
    trainer = _StubTrainer()
    trainer._device_mesh, trainer._fsdp_wrapped, trainer._pp_chain_group = None, True, None
    trainer._pp_stage_group = object()
    trainer._ep_config = SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=None)
    model = trainer.model
    walks = []
    trainer._top_level_model = lambda: walks.append(model) or model
    params = list(model.parameters())
    for param in params:
        param.grad = torch.ones_like(param)

    first = trainer._compute_global_grad_norm(params)
    walked = len(walks)
    assert torch.equal(trainer._compute_global_grad_norm(params), first)
    assert len(walks) == walked, "a later step's norm walked the parameters again"
    assert reduced_over == [trainer._pp_stage_group] * 2

    trainer._param_id_caches.clear()
    trainer._compute_global_grad_norm(params)
    assert len(walks) > walked


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
