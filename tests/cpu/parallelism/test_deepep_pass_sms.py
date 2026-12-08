#!/usr/bin/env python
"""Each DeepEP pass's SM count on the elastic backend: the dispatch's backward, which the expert weight gradients run
beside, keeps the automatic count; the dispatch, the forward combine and its backward (the output gradient's
dispatch), which no expert compute overlaps, take their own (``HALO_DEEPEP_DISPATCH_NUM_SMS``,
``HALO_DEEPEP_COMBINE_NUM_SMS``, ``HALO_DEEPEP_COMBINE_GRAD_NUM_SMS``) within one NVLink domain. ``HALO_DEEPEP_NUM_SMS``
overrides every pass, and a group spanning domains keeps the dispatch's automatic count."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep import capacity as capacity_mod
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from tests.common.repo import probe_findings

HIDDEN = 256
TOP_K = 2
# What the stub's get_theoretical_num_sms answers: DeepEP's count at Lightning's ep8 shape.
AUTO_SMS = 26


class _Handle(SimpleNamespace):
    num_recv_tokens_per_expert_list = (0,)


class _Buffer:
    """Records the SM count each op is handed; 0 on a combine reuses the dispatch handle's, as DeepEP's does."""

    def __init__(self, group, *, num_max_tokens_per_rank: int, **kwargs):
        self.capacity = num_max_tokens_per_rank
        self.calls: list[tuple[str, int]] = []

    def get_theoretical_num_sms(self, num_experts, num_topk):
        return AUTO_SMS

    def dispatch(self, x, *, handle=None, num_sms=0, **kwargs):
        name = "dispatch" if handle is None else "combine_backward"
        self.calls.append((name, num_sms))
        self.calls.append((f"{name}_width", x.shape[-1]))
        handle = handle or _Handle(num_sms=num_sms)
        return x, None, None, handle, None

    def combine(self, x, *, handle, num_sms=0, async_with_compute_stream=False, **kwargs):
        self.calls.append(("combine", num_sms or handle.num_sms))
        return x, None, SimpleNamespace(current_stream_wait=lambda: None)


def _ops(monkeypatch, *, spans_domains: bool = False, override: int = 0, hidden: int = HIDDEN) -> dict[str, list[int]]:
    """The SMs of each op of one forward and backward."""
    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(ElasticBuffer=_Buffer))
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(backends_mod, "has_process_group", lambda: False)
    monkeypatch.setattr(backends_mod, "_deepep_env_configured", True)
    monkeypatch.setattr(backends_mod, "EP_CAPACITY_DEDUP", True)
    monkeypatch.setattr(backends_mod, "DEEPEP_NUM_SMS", override)
    monkeypatch.setattr(capacity_mod, "GIN_MAX_TOKENS_PER_RANK", 0)
    dispatcher = SimpleNamespace(
        hidden_dim=hidden,
        dispatch_group=object(),
        spans_domains=spans_domains,
        ep_size=8,
        num_experts=64,
        ep_config=SimpleNamespace(expert_tp_size=1),
    )
    backend = _ElasticBackend(dispatcher)
    capacity_mod.capacity_scope.bump()
    capacity_mod.capacity_scope.store(
        dispatcher.dispatch_group, id(dispatcher.dispatch_group), TOP_K, capacity_mod.ForwardAgreement(256, True, None)
    )
    backend.ensure(256, TOP_K, deterministic=False)
    x = torch.zeros(4, hidden)
    *_, handle, _ = backend.dispatch_forward(x, None, None)
    backend.combine_forward(x, None, handle)
    backend.combine_backward(x, handle)
    backend.dispatch_backward(x, None, handle)
    ops: dict[str, list[int]] = {}
    for name, sms in backend.buffer.calls:
        ops.setdefault(name, []).append(sms)
    widths = {name: ops.pop(name) for name in [name for name in ops if name.endswith("_width")]}
    return (ops, widths) if hidden != HIDDEN else ops


@pytest.mark.cpu
def test_the_passes_that_run_alone_take_their_own_sm_count(monkeypatch):
    ops = _ops(monkeypatch)
    # The dispatch's backward is a combine too, given the automatic count rather than the handle's.
    assert ops == {"dispatch": [64], "combine": [64, AUTO_SMS], "combine_backward": [64]}, ops


@pytest.mark.cpu
def test_each_pass_reads_its_own_setting(monkeypatch):
    monkeypatch.setattr(backends_mod, "DEEPEP_COMBINE_NUM_SMS", 40)
    monkeypatch.setattr(backends_mod, "DEEPEP_COMBINE_GRAD_NUM_SMS", 56)
    monkeypatch.setattr(backends_mod, "DEEPEP_DISPATCH_NUM_SMS", 48)
    ops = _ops(monkeypatch)
    assert ops == {"dispatch": [48], "combine": [40, AUTO_SMS], "combine_backward": [56]}, ops


@pytest.mark.cpu
def test_the_global_count_overrides_every_pass(monkeypatch):
    ops = _ops(monkeypatch, override=32)
    assert ops == {"dispatch": [32], "combine": [32, 32], "combine_backward": [32]}, ops


@pytest.mark.cpu
def test_a_group_spanning_domains_keeps_the_dispatchs_count(monkeypatch):
    """The hybrid kernels' channel tables are cut by the dispatch's count, which a combine must match."""
    ops = _ops(monkeypatch, spans_domains=True)
    assert ops == {"dispatch": [AUTO_SMS], "combine": [AUTO_SMS, AUTO_SMS], "combine_backward": [AUTO_SMS]}, ops


@pytest.mark.cpu
def test_zero_takes_the_dispatchs_count(monkeypatch):
    monkeypatch.setattr(backends_mod, "DEEPEP_COMBINE_NUM_SMS", 0)
    monkeypatch.setattr(backends_mod, "DEEPEP_COMBINE_GRAD_NUM_SMS", 0)
    monkeypatch.setattr(backends_mod, "DEEPEP_DISPATCH_NUM_SMS", 0)
    ops = _ops(monkeypatch)
    assert ops == {"dispatch": [AUTO_SMS], "combine": [AUTO_SMS, AUTO_SMS], "combine_backward": [AUTO_SMS]}, ops


@pytest.mark.cpu
@pytest.mark.parametrize("unpadded", [False, True])
def test_the_dispatches_send_the_hidden_width_unpadded(monkeypatch, unpadded):
    """At a hidden width off the 256-column wire multiple (Lightning's 2,688 on a 2,816 wire), both dispatches send it
    as it is under ``HALO_EP_UNPADDED_DISPATCH``, and padded to the wire otherwise."""
    monkeypatch.setattr(backends_mod, "EP_UNPADDED_DISPATCH", unpadded)
    monkeypatch.setattr(backends_mod, "warm_row_pad_kernel", lambda *args, **kwargs: None)
    _, widths = _ops(monkeypatch, hidden=320)
    width = 320 if unpadded else 512
    assert widths == {"dispatch_width": [width], "combine_backward_width": [width]}, widths


def test_the_dispatches_send_unpadded_rows_by_default():
    """Unset, ``HALO_EP_UNPADDED_DISPATCH`` is on: DeepEP's dispatch takes its row bytes from the tensor, so no pad pass
    runs before either dispatch."""
    probe = (
        "import os; os.environ.pop('HALO_EP_UNPADDED_DISPATCH', None); "
        "from halo.distributed.expert_parallel.deepep import settings; "
        "print('UNPADDED:' + str(settings.EP_UNPADDED_DISPATCH))"
    )
    assert probe_findings(probe, "UNPADDED:") == ["True"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
