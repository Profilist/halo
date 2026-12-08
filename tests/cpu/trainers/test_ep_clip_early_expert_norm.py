"""The EP clip's expert squared norm summed as the window's last backward ends (``HALO_EP_CLIP_EARLY_EXPERT_NORM``):
the hook the clip's install prepends on the root queues its final callback ahead of the one an output hook registered
after it queues, as FSDP2's root does, once a backward and only on the window's last; it sums the expert gradients as
the clip would, bit for bit; and the clip takes it once, only over the same gradients and where the sweep deferred its
divide."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, local_grad_norm_sq


class _Root(nn.Module):
    """Two bf16 "expert" banks and a dense weight; the output carries the loss and the logits, as a causal LM's does."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.dense = nn.Parameter(torch.randn(16, 16))
        self.up = nn.Parameter(torch.randn(4, 16, 32).bfloat16())
        self.down = nn.Parameter(torch.randn(4, 32, 16).bfloat16())

    def forward(self, x):
        logits = torch.einsum("ti,eio,eoj->tj", (x @ self.dense).bfloat16(), self.up, self.down).float()
        return {"loss": logits.square().mean(), "logits": logits}


class _Clip(GradientClippingMixin):
    def __init__(self, *, sync=True, across_replicas=False, max_grad_norm=1.0):
        self.model = _Root()
        self.accelerator = SimpleNamespace(sync_gradients=sync)
        self.args = SimpleNamespace(max_grad_norm=max_grad_norm)
        self._ep_config = SimpleNamespace(runs_post_backward_sweep=True, sweep_reduces_across_replicas=across_replicas)

    def _ep_layers(self):
        return [self.model]

    def _get_sharded_expert_param_ids(self):
        return {id(self.model.up), id(self.model.down)}

    def _top_level_model(self):
        return self.model


def _backward(clip: _Clip, calls: list[str]) -> None:
    """A step whose root also carries a later output hook queueing a callback, as FSDP2's root post-forward does."""

    def fsdp_like(module, args, output):
        def callback():
            calls.append("fsdp callback, early norm " + ("set" if "_early_expert_norm" in clip.__dict__ else "unset"))

        def queue(grad):
            if "fsdp" not in calls:
                calls.append("fsdp")
                torch.autograd.Variable._execution_engine.queue_callback(callback)

        for tensor in output.values():
            tensor.register_hook(queue)

    handle = clip.model.register_forward_hook(fsdp_like)
    try:
        clip.model(torch.randn(8, 16))["loss"].backward()
    finally:
        handle.remove()


def _expert_shards(clip: _Clip) -> list[torch.Tensor]:
    return [clip.model.up.grad, clip.model.down.grad]


def test_the_early_sum_is_queued_ahead_of_fsdp_and_matches_the_clip():
    clip = _Clip()
    clip._install_ep_clip()
    sums = []
    real = clip._sum_expert_squares_early
    with mock.patch.object(clip, "_sum_expert_squares_early", lambda: (sums.append(1), real())):
        calls: list[str] = []
        _backward(clip, calls)
    assert calls == ["fsdp", "fsdp callback, early norm set"], calls
    assert len(sums) == 1, "the loss and the logits each queued a sum"
    norm_sq, _ids, stream = clip._early_expert_norm
    assert stream is None
    assert torch.equal(norm_sq, local_grad_norm_sq(_expert_shards(clip), device="cpu"))
    taken = clip._take_early_expert_norm_sq(_expert_shards(clip), 8)
    assert taken is norm_sq
    assert clip._take_early_expert_norm_sq(_expert_shards(clip), 8) is None, "taken twice"


@pytest.mark.parametrize("divisor, other", [(1, False), (8, True)])
def test_the_clip_refuses_a_sum_the_sweep_may_have_changed_or_over_other_grads(divisor, other):
    clip = _Clip()
    clip._install_ep_clip()
    _backward(clip, [])
    shards = _expert_shards(clip)[::-1] if other else _expert_shards(clip)
    assert clip._take_early_expert_norm_sq(shards, divisor) is None


def test_only_the_windows_last_backward_sums():
    clip = _Clip(sync=False)
    clip._install_ep_clip()
    _backward(clip, [])
    assert clip.__dict__.get("_early_expert_norm") is None and "_early_expert_norm_task" not in clip.__dict__


def test_an_open_deferred_weight_gradient_window_keeps_the_sum_in_the_clip():
    """A window nothing took closes at the backward's end, in a callback queued after the early sum's, adding into
    expert gradients the side stream would already be reading."""
    clip = _Clip()
    clip._install_ep_clip()
    with mock.patch.object(grad_clipping, "has_deferred_weight_grads", lambda: True):
        _backward(clip, [])
    assert clip.__dict__.get("_early_expert_norm") is None


def test_a_backward_that_raised_does_not_turn_the_sum_off():
    clip = _Clip()
    clip._install_ep_clip()
    out = clip.model(torch.randn(8, 16))
    out["logits"].register_hook(lambda grad: (_ for _ in ()).throw(RuntimeError("backward")))
    with pytest.raises(RuntimeError, match="backward"):
        out["loss"].backward()
    clip.__dict__.pop("_early_expert_norm", None)
    _backward(clip, [])
    assert clip.__dict__.get("_early_expert_norm") is not None


@pytest.mark.parametrize(
    "kwargs, enabled",
    [({}, False), ({"across_replicas": True}, True), ({"max_grad_norm": 0.0}, True), ({"max_grad_norm": None}, True)],
)
def test_no_hook_where_the_sum_cannot_be_used(kwargs, enabled):
    with mock.patch.object(grad_clipping, "EP_CLIP_EARLY_EXPERT_NORM", enabled):
        clip = _Clip(**kwargs)
        clip._install_ep_clip()
    assert not clip.model._forward_hooks
    _backward(clip, [])
    assert clip.__dict__.get("_early_expert_norm") is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
