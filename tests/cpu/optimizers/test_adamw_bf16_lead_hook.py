#!/usr/bin/env python
"""``AdamWBF16.register_lead_hook``: each step queues the lead parameters' updates first, in launches of their own, then
calls the hook, then queues every other update, on the eager path and the fused multi-tensor one alike, and the step
writes the same bits as without it."""

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16

NAMES = ("a", "b", "c", "d", "e")


def _params(seed: int = 0) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    return [nn.Parameter(torch.randn(64 + 16 * i, generator=generator).bfloat16()) for i in range(len(NAMES))]


def _optimizer(params: list[nn.Parameter]) -> AdamWBF16:
    # Two groups, the lead spread over both, as AdamWBF16 builds decay and no-decay groups.
    groups = [
        {"params": params[:3], "param_names": list(NAMES[:3]), "weight_decay": 0.1},
        {"params": params[3:], "param_names": list(NAMES[3:]), "weight_decay": 0.0},
    ]
    return AdamWBF16(groups, lr=1e-2, use_triton=False)


def _set_grads(params: list[nn.Parameter], step: int) -> None:
    generator = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = torch.randn(p.shape, generator=generator).bfloat16()


def test_eager_steps_take_the_lead_then_the_hook_then_the_rest(monkeypatch):
    params = _params()
    optimizer = _optimizer(params)
    order: list[str] = []
    name_of = {id(p): name for p, name in zip(params, NAMES, strict=True)}
    eager_step = adamw_bf16._eager_adam_bf16_step

    def recorded(p, *args, **kwargs):
        order.append(name_of[id(p)])
        return eager_step(p, *args, **kwargs)

    monkeypatch.setattr(adamw_bf16, "_eager_adam_bf16_step", recorded)
    optimizer.register_lead_hook([params[3], params[1]], lambda: order.append("hook"))
    for step in range(2):
        _set_grads(params, step)
        optimizer.step()
    assert order == ["b", "d", "hook", "a", "c", "e"] * 2


def test_fused_launches_take_the_lead_then_the_hook_then_the_rest(monkeypatch):
    params = _params()
    optimizer = AdamWBF16(
        [{"params": params, "param_names": list(NAMES), "weight_decay": 0.0}], lr=1e-2, use_triton=True
    )
    launches: list[object] = []
    name_of = {id(p): name for p, name in zip(params, NAMES, strict=True)}

    def launch(updates, divisors, grad_scale, skip):
        launches.append(sorted(name_of[id(update.param)] for update in updates))

    # The multi-tensor path of a B200 (one launch per specialization), its launches recorded instead of run.
    monkeypatch.setattr(adamw_bf16, "_tensors_per_launch", lambda device: adamw_bf16._MAX_TENSORS_PER_LAUNCH)
    monkeypatch.setattr(adamw_bf16, "_fused_adam_bf16_step_fast", launch)
    monkeypatch.setattr(adamw_bf16, "_divisibility", lambda tensors: (True,) * 5)
    optimizer.register_lead_hook([params[0], params[4]], lambda: launches.append("hook"))
    _set_grads(params, 0)
    with pytest.MonkeyPatch.context() as cuda:
        cuda.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        optimizer.step()
    assert launches == [["a", "e"], "hook", ["b", "c", "d"]]


def test_the_lead_changes_no_bit():
    led, plain = _params(), _params()
    led_optimizer, plain_optimizer = _optimizer(led), _optimizer(plain)
    led_optimizer.register_lead_hook(led[::2], lambda: None)
    for step in range(3):
        _set_grads(led, step)
        _set_grads(plain, step)
        led_optimizer.step()
        plain_optimizer.step()
    for led_p, plain_p in zip(led, plain, strict=True):
        assert torch.equal(led_p, plain_p)
        for key in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(
                torch.as_tensor(led_optimizer.state[led_p][key]), torch.as_tensor(plain_optimizer.state[plain_p][key])
            )


def test_a_lead_without_gradients_still_calls_the_hook():
    params = _params()
    optimizer = _optimizer(params)
    calls: list[int] = []
    optimizer.register_lead_hook([params[0]], lambda: calls.append(1))
    _set_grads(params, 0)
    params[0].grad = None
    optimizer.step()
    assert calls == [1] and optimizer.state[params[0]]["step"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
