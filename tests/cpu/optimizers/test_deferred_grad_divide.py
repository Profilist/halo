"""AdamWBF16's deferred power-of-two gradient divide (``defer_grad_divide``) steps bit for bit as dividing the
gradients in place first, alone and under a deferred clip scale, and the clip's squared norm of undivided expert
gradients scaled by the divisor squared is the divided gradients' bit for bit. The single-group EP sweep hands its
expert divide over through it."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism import grad_clipping, grad_sync
from halo.trainers.parallelism.ep_layers import EPLayersMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient, local_grad_norm_sq
from halo.trainers.parallelism.grad_sync import GradientSyncMixin

SHAPES = (((4099,), torch.bfloat16), ((33, 65), torch.bfloat16), ((17,), torch.float32))


def _steps(divided_in_place: bool, scale: float | None, divisor: int = 8) -> list[torch.Tensor]:
    """Three steps where the first two tensors are "experts" owing ``divisor``; the last never does."""
    torch.manual_seed(0)
    base = [torch.randn(shape).to(dtype) for shape, dtype in SHAPES]
    grads = [[(torch.randn(shape) * 30).to(dtype) for shape, dtype in SHAPES] for _ in range(3)]
    params = [nn.Parameter(t.clone()) for t in base]
    optimizer = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2, weight_decay=0.1, use_triton=False)
    experts = params[:2]
    for step_grads in grads:
        for p, g in zip(params, step_grads, strict=True):
            p.grad = g.clone()
        if divided_in_place:
            for p in experts:
                p.grad.div_(divisor)
        else:
            optimizer.defer_grad_divide(experts, divisor)
        if scale is not None:
            optimizer.defer_grad_scale(torch.tensor(scale))
        optimizer.step()
    return [p.detach() for p in params] + [
        optimizer.state[p][key] for p in params for key in ("exp_avg", "exp_avg_sq")
    ]


@pytest.mark.parametrize("scale", (None, 0.3, 0.25))
def test_deferred_divide_steps_as_dividing_first(scale):
    for a, b in zip(_steps(True, scale), _steps(False, scale), strict=True):
        assert torch.equal(a, b), f"scale {scale}: the deferred divide stepped differently from div_ first"


def test_only_a_power_of_two_defers():
    optimizer = AdamWBF16([("p", nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)))], use_triton=False)
    for divisor in (0, 3, 6):
        with pytest.raises(ValueError, match="power of two"):
            optimizer.defer_grad_divide(optimizer.param_groups[0]["params"], divisor)


def test_a_second_divide_in_one_step_is_refused():
    p = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    optimizer = AdamWBF16([("p", p)], use_triton=False)
    optimizer.defer_grad_divide([p], 8)
    with pytest.raises(RuntimeError, match="already defers"):
        optimizer.defer_grad_divide([p], 8)


def test_zero_grad_drops_a_pending_divide():
    p = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    optimizer = AdamWBF16([("p", p)], use_triton=False)
    optimizer.defer_grad_divide([p], 8)
    optimizer.zero_grad()
    assert optimizer._grad_divisors == {}


def test_scaled_norm_of_undivided_grads_is_the_divided_norm():
    torch.manual_seed(0)
    grads = [(torch.randn(shape) * 3).to(dtype) for shape, dtype in SHAPES[:2]]
    divided = [g / 8 for g in grads]
    assert torch.equal(local_grad_norm_sq(grads, device="cpu") / 64, local_grad_norm_sq(divided, device="cpu"))


class _Sweep(EPLayersMixin, GradientSyncMixin):
    """One EP group of 8 ranks, no expert TP."""

    def __init__(self, optimizer, experts=()):
        self.optimizer = optimizer
        self.state = SimpleNamespace(global_step=3)
        self._param_id_caches = {}
        self._ep_config = SimpleNamespace(
            runs_post_backward_sweep=True,
            sweep_reduces_across_replicas=False,
            expert_replica_group=None,
            stage_world_size=8,
            expert_tp_size=1,
            fp32_grad_reduce=False,
        )
        self._experts = list(experts)

    def _classify_deferred_params(self, ep_cfg):
        return self._experts, [], []

    def _top_level_model(self) -> nn.Module:
        return nn.ParameterList(self._experts)


def _experts(n: int = 2) -> list[nn.Parameter]:
    experts = [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)) for _ in range(n)]
    for p in experts:
        p.grad = torch.full_like(p, 4.0)
    return experts


def test_single_group_sweep_hands_the_divide_to_adamw_bf16():
    experts = _experts()
    optimizer = AdamWBF16([(f"e{i}", p) for i, p in enumerate(experts)], use_triton=False)
    assert _Sweep(optimizer, experts)._run_deferred_grad_sweep() == 8
    assert all((p.grad == 4.0).all() for p in experts), "the sweep divided in place although the step will"
    assert optimizer._grad_divisors == {id(p): 8 for p in experts}


def test_any_other_optimizer_or_a_param_outside_it_keeps_div_in_place():
    experts = _experts()
    assert _Sweep(torch.optim.AdamW(experts), experts)._run_deferred_grad_sweep() == 1
    assert all((p.grad == 0.5).all() for p in experts)
    experts = _experts()
    optimizer = AdamWBF16([("e0", experts[0])], use_triton=False)
    assert _Sweep(optimizer, experts)._run_deferred_grad_sweep() == 1
    assert all((p.grad == 0.5).all() for p in experts) and optimizer._grad_divisors == {}


def test_the_fold_turns_off(monkeypatch):
    """``HALO_EP_FOLD_EXPERT_DIVIDE=0``: the sweep divides in place even for AdamWBF16 and a power of two."""
    monkeypatch.setattr(grad_sync, "EP_FOLD_EXPERT_DIVIDE", False)
    experts = _experts()
    optimizer = AdamWBF16([(f"e{i}", p) for i, p in enumerate(experts)], use_triton=False)
    assert _Sweep(optimizer, experts)._run_deferred_grad_sweep() == 1
    assert all((p.grad == 0.5).all() for p in experts) and optimizer._grad_divisors == {}


@pytest.mark.parametrize("cached", [True, False])
def test_the_host_cache_turns_off(monkeypatch, cached):
    """``HALO_EP_CLIP_HOST_CACHE=0``: the sweep splits the parameters and the optimizer's ids are walked every step."""
    monkeypatch.setattr(grad_clipping, "EP_CLIP_HOST_CACHE", cached)
    experts = _experts()
    optimizer = AdamWBF16([(f"e{i}", p) for i, p in enumerate(experts)], use_triton=False)
    sweep = _Sweep(optimizer, experts)
    splits = []
    classify = sweep._classify_deferred_params
    sweep._classify_deferred_params = lambda ep_cfg: splits.append(1) or classify(ep_cfg)
    for step in range(3):
        sweep.state.global_step = step
        optimizer._grad_divisors.clear()
        assert sweep._run_deferred_grad_sweep() == 8
    assert len(splits) == (1 if cached else 3)
    assert hasattr(sweep, "_stepped_param_ids_of") == cached


class _Norm(GradientClippingMixin):
    """One rank, EP with no expert TP and no dispatch group, no FSDP2, mesh or PP: the norm's buckets, reduced by
    nothing."""

    def __init__(self, experts, optimizer=None):
        self.optimizer = optimizer
        self._expert_ids = {id(p) for p in experts}
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_chain_group = None
        self._ep_config = SimpleNamespace(expert_tp_size=1, expert_tp_group=None, dispatch_ep_group=None)

    def _get_sharded_expert_param_ids(self):
        return self._expert_ids

    def _tp_sharded_plain_param_ids(self):
        return set()


def _norm_params():
    torch.manual_seed(0)
    params = [nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16)) for shape in ((33, 65), (4099,), (17,))]
    for p in params:
        p.grad = (torch.randn(p.shape) * 3).to(torch.bfloat16)
    return params, params[:2]


def test_the_norm_applies_the_divide_the_expert_grads_still_owe():
    params, experts = _norm_params()
    owed = _Norm(experts)._compute_global_grad_norm(params, 8)
    for p in experts:
        p.grad.div_(8)
    divided = _Norm(experts)._compute_global_grad_norm(params)
    assert torch.equal(owed, divided)


def test_the_clip_reads_the_divisor_its_sync_returns():
    params, experts = _norm_params()
    optimizer = AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], use_triton=False)
    trainer = _Norm(experts, optimizer)
    clip = trainer._global_norm_clip("Expert-parallel", lambda _params: 8, defer_to_optimizer=True)
    owed = clip(params, 0.5)
    for p in experts:
        p.grad.div_(8)
    assert torch.equal(owed, _Norm(experts)._compute_global_grad_norm(params))
    assert torch.equal(optimizer._grad_scale, clip_coefficient(0.5, owed).reshape(()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
