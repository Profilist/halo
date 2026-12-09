#!/usr/bin/env python
"""``HALO_GRAPH_ZERO_COPY`` and ``HALO_EP_CPU_AGREE`` on the CPU: the replay fast path refuses what the slow path
refuses (a call past its token limit, off the GPU, a parameter unfrozen, a hook on a submodule), a static buffer is
aliased only while its capture lives and whole, two forwards in flight never overwrite a buffer the other still reads,
and the forward's agreement builds its gloo group with the run's timeout and never falls back on one rank alone."""

import functools
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.deepep import backends
from halo.distributed.expert_parallel.deepep import settings as deepep_settings
from halo.models import checkpoint_graphs
from halo.models.checkpoint_graphs import _CallKey, _CapturedLayer, _LayerGraphs, register_graph_safe_layer
from tests.common.fake_cuda import CudaLike

_HIDDEN = 8


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(_HIDDEN, _HIDDEN, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.proj(hidden)


register_graph_safe_layer(_Block, lambda layer: True, lambda layer, kwargs: None)


def test_the_knobs_default_on():
    assert checkpoint_graphs.GRAPH_ZERO_COPY is True
    assert deepep_settings.EP_CPU_AGREE is True


def _graphs(tokens: int) -> tuple[_Block, _LayerGraphs, torch.Tensor]:
    block = _Block()
    graphs = _LayerGraphs(block)
    graphs.slots = [(block.proj, "weight")]
    graphs.modules = list(block.modules())
    hidden = torch.zeros(1, tokens, _HIDDEN).as_subclass(CudaLike).requires_grad_(True)
    weight = block.proj.weight
    key = _CallKey(
        (tuple(hidden.shape), hidden.dtype, hidden.device, True),
        (),
        ((tuple(weight.shape), weight.dtype, True),),
    )
    graphs.captured = SimpleNamespace(key=key, dropped=False, pending=False, reads_live_parameters=lambda: True)
    return block, graphs, hidden


def test_the_fast_path_refuses_what_the_slow_path_refuses():
    block, graphs, hidden = _graphs(tokens=16)
    forward = functools.partial(_Block.forward, block)
    assert graphs._fast_call(forward, (hidden,), {}, limit=16) is not None
    assert graphs._fast_call(forward, (hidden.as_subclass(torch.Tensor),), {}, limit=16) is None, "a CPU call replayed"
    # Past the limit: the slow path's None is what drops a recompute-free capture the plan checkpointed again.
    assert graphs._fast_call(forward, (hidden,), {}, limit=8) is None
    block.proj.weight.requires_grad_(False)
    assert graphs._fast_call(forward, (hidden,), {}, limit=16) is None, "an unfrozen or frozen parameter replayed"
    block.proj.weight.requires_grad_(True)
    handle = block.proj.register_forward_hook(lambda *_: None)
    assert graphs._fast_call(forward, (hidden,), {}, limit=16) is None, "replayed past a submodule hook"
    handle.remove()
    assert graphs._fast_call(forward, (hidden,), {}, limit=16) is not None
    graphs.captured.pending = True
    assert graphs._fast_call(forward, (hidden,), {}, limit=16) is None


def _capture(pending: bool = False) -> _CapturedLayer:
    capture = object.__new__(_CapturedLayer)
    capture.pending, capture.hidden_owner, capture.aliased_by = pending, None, []
    capture.hidden = torch.zeros(2, _HIDDEN)
    capture.output = torch.zeros(2, _HIDDEN)
    return capture


def _alias(owner: _CapturedLayer, consumer: _CapturedLayer) -> None:
    consumer.hidden = owner.output.detach()
    consumer.hidden_owner = weakref.ref(owner)
    owner.aliased_by.append(weakref.ref(consumer))


@pytest.mark.parametrize(
    "owner_pending, consumer_pending, brings_owner_output, consumer_busy, owner_busy",
    [
        (False, False, True, False, False),  # one forward, before either replays
        (True, False, True, False, False),  # one forward: the owner replayed, the consumer reads its output in place
        (True, False, False, True, False),  # the owner's output waits on a backward; loading would overwrite it
        (False, True, True, False, True),  # the consumer's input waits on a backward; replaying would overwrite it
    ],
)
def test_two_forwards_in_flight_never_overwrite_a_shared_buffer(
    owner_pending, consumer_pending, brings_owner_output, consumer_busy, owner_busy
):
    owner, consumer = _capture(owner_pending), _capture(consumer_pending)
    _alias(owner, consumer)
    hidden = owner.output if brings_owner_output else torch.zeros(2, _HIDDEN)
    assert consumer.shares_live_buffer(SimpleNamespace(hidden=hidden)) is consumer_busy
    assert owner.shares_live_buffer(SimpleNamespace(hidden=owner.hidden)) is owner_busy


def test_a_buffer_aliases_only_while_its_capture_lives_and_whole():
    registry: dict = {}
    owner = _capture()
    registry[owner.output.data_ptr()] = (weakref.ref(owner.output), weakref.ref(owner))
    assert checkpoint_graphs._live_static_owner(registry, owner.output) is owner
    assert checkpoint_graphs._live_static_owner(registry, owner.output.view(-1)) is None
    assert checkpoint_graphs._live_static_owner(registry, owner.output.t()) is None
    del owner
    assert checkpoint_graphs._live_static_owner(registry, torch.zeros(2, _HIDDEN)) is None


def test_the_cpu_agreement_builds_its_group_with_the_runs_timeout_and_raises_on_failure(monkeypatch):
    built = []
    monkeypatch.setattr(backends, "_cpu_world_gloo", [])
    monkeypatch.setattr(backends, "has_process_group", lambda: True)
    monkeypatch.setattr(backends.dist, "is_gloo_available", lambda: True)
    monkeypatch.setattr(backends.dist, "get_world_size", lambda group=None: 8)
    monkeypatch.setattr(backends.dist, "new_group", lambda **kwargs: built.append(kwargs) or "gloo-group")
    assert backends._gloo_agree_group("ep-group") == "gloo-group"
    assert backends._gloo_agree_group("ep-group") == "gloo-group"
    assert built == [{"backend": "gloo", "timeout": backends.nccl_timeout()}]
    backends._cpu_world_gloo.clear()

    def failing(**kwargs):
        raise RuntimeError("gloo connect failed")

    monkeypatch.setattr(backends.dist, "new_group", failing)
    with pytest.raises(RuntimeError, match="gloo connect failed"):
        backends._gloo_agree_group("ep-group")


@pytest.mark.parametrize("why", ["knob", "gloo", "group"])
def test_the_cpu_agreement_keeps_nccl_where_it_cannot_run(monkeypatch, why):
    monkeypatch.setattr(backends, "_cpu_world_gloo", [])
    monkeypatch.setattr(backends, "EP_CPU_AGREE", why != "knob")
    monkeypatch.setattr(backends, "has_process_group", lambda: True)
    monkeypatch.setattr(backends.dist, "is_gloo_available", lambda: why != "gloo")
    monkeypatch.setattr(backends.dist, "get_world_size", lambda group=None: 4 if why == "group" and group else 8)
    monkeypatch.setattr(backends.dist, "new_group", lambda **kwargs: pytest.fail("built a gloo group"))
    assert backends._gloo_agree_group("ep-group") is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
