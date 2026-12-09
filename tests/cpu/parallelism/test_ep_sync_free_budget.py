#!/usr/bin/env python
"""The sync-free budget: unset, each EP layer takes the largest of ``EP_SYNC_FREE_BUDGETS`` whose worst-case buffers fit
its device, above the smallest only on the quack expert FFN; set, ``HALO_EP_SYNC_FREE_TOKENS`` holds on every
layer. The bounded slot sizing stays opt-in, and within the budget the shared expert stays on the current stream."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import dispatcher as dispatcher_mod
from halo.distributed.expert_parallel.deepep import settings as settings_mod
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import (
    EPMoELayerBase,
    resolve_sync_free_tokens,
    sync_free_worst_case_bytes,
)

# Nemotron 3.5 Lightning at ep8: 23 EP layers, top-6, hidden 2688 (DeepEP's wire 2816), expert FFN width 1856.
LIGHTNING = {"layers": 23, "ep_size": 8, "top_k": 6, "wire_width": 2816, "intermediate": 1856}
GIB = 2**30
B200, H100, B300 = int(178.36 * GIB), int(79.11 * GIB), int(268.0 * GIB)


def _layer(*, activation: str = "relu_sq", dtype: torch.dtype = torch.bfloat16) -> SimpleNamespace:
    return SimpleNamespace(
        _resident_device=lambda: torch.device("cuda", 0),
        _expert_ffn_activation=activation,
        down_proj=torch.empty(0, dtype=dtype),
        ep_size=LIGHTNING["ep_size"],
        top_k=LIGHTNING["top_k"],
        dispatcher=SimpleNamespace(wire_width=LIGHTNING["wire_width"]),
        _expert_intermediate_width=lambda: LIGHTNING["intermediate"],
    )


def _budget(monkeypatch, total: int, **layer) -> int:
    monkeypatch.setattr(ep_layer, "_ep_layers", [object()] * LIGHTNING["layers"])
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: SimpleNamespace(total_memory=total))
    return EPMoELayerBase._resolve_sync_free_budget(_layer(**layer))


def test_the_worst_case_counts_every_layer_held_and_one_layer_transient():
    per_token = sync_free_worst_case_bytes(1, **LIGHTNING)
    rows, slots = 8, 48
    held = rows * (2 * 2816 + 20 * 6) + slots * (2 * 1856 + 28)
    transient = slots * 2 * (2 * 1856 + 2816) + rows * 2 * 2816
    assert per_token == 23 * held + transient
    assert sync_free_worst_case_bytes(4096, **LIGHTNING) == 4096 * per_token
    # About 24 GB at 4096 and 48 GB at 8192 tokens per rank.
    assert 23e9 < sync_free_worst_case_bytes(4096, **LIGHTNING) < 25e9
    assert 47e9 < sync_free_worst_case_bytes(8192, **LIGHTNING) < 49e9


def test_the_budget_takes_the_largest_that_fits_on_sm100(monkeypatch):
    assert settings_mod.EP_SYNC_FREE_BUDGETS == (8192, 4096, 2048)
    assert _budget(monkeypatch, B200) == 8192
    assert _budget(monkeypatch, B300) == 8192
    # 30% of 130 GiB holds the 4,096 worst case (24 GB) and not the 8,192 one (48 GB).
    assert _budget(monkeypatch, 130 * GIB) == 4096
    # A device too small for any budget above the smallest keeps the smallest.
    assert _budget(monkeypatch, 40 * GIB) == settings_mod.EP_SYNC_FREE_BUDGETS[-1]


@pytest.mark.parametrize(
    "case",
    [
        {"total": H100},
        {"total": B200, "activation": None},
        {"total": B200, "dtype": torch.float32},
    ],
)
def test_the_budget_stays_at_the_smallest_off_the_quack_expert_ffn(monkeypatch, case):
    """Torch's grouped path runs its elementwise kernels over the whole bound, so only the quack path goes above it, and
    an 80 GB device keeps it whatever its architecture (the dispatch stays on the device on SM100/SM103 alone)."""
    assert _budget(monkeypatch, **case) == settings_mod.EP_SYNC_FREE_BUDGETS[-1]


def test_a_set_budget_holds_and_an_unset_one_resolves_once(monkeypatch):
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_TOKENS", 1024)
    assert resolve_sync_free_tokens(SimpleNamespace()) == 1024
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_TOKENS", None)
    calls = []

    class Layer:
        def _resolve_sync_free_budget(self):
            calls.append(1)
            return 4096

    layer = Layer()
    assert resolve_sync_free_tokens(layer) == resolve_sync_free_tokens(layer) == 4096
    assert calls == [1]

    class Unplaced(Layer):
        def _resolve_sync_free_budget(self):
            calls.append(2)

    unplaced = Unplaced()
    assert resolve_sync_free_tokens(unplaced) == resolve_sync_free_tokens(unplaced) == 2048
    assert calls == [1, 2, 2], "a layer off its GPU cached a budget"


def test_a_layer_off_its_gpu_resolves_nothing():
    layer = _layer()
    layer._resident_device = lambda: torch.device("cpu")
    assert EPMoELayerBase._resolve_sync_free_budget(layer) is None


def test_the_settings_leave_the_budget_unset_and_the_bound_off(monkeypatch):
    monkeypatch.delenv("HALO_EP_SYNC_FREE_TOKENS", raising=False)
    monkeypatch.delenv("HALO_EP_BOUNDED_SYNC_FREE", raising=False)
    try:
        importlib.reload(settings_mod)
        assert settings_mod.EP_SYNC_FREE_TOKENS is None
        assert settings_mod.EP_BOUNDED_SYNC_FREE is False
        monkeypatch.setenv("HALO_EP_SYNC_FREE_TOKENS", "2048")
        importlib.reload(settings_mod)
        assert settings_mod.EP_SYNC_FREE_TOKENS == 2048
        monkeypatch.setenv("HALO_EP_SYNC_FREE_TOKENS", "-1")
        importlib.reload(settings_mod)
        assert settings_mod.EP_SYNC_FREE_TOKENS is None
    finally:
        monkeypatch.undo()
        importlib.reload(settings_mod)


@pytest.mark.parametrize(
    "capacity, sync_free, graph_overlap, expected",
    [(4096, True, False, False), (4096, True, True, True), (4096, False, False, True), (8192, True, False, True)],
)
def test_the_shared_expert_overlap_within_the_budget_follows_the_graph_overlap(
    monkeypatch, capacity, sync_free, graph_overlap, expected
):
    """Within the sync-free budget, whose forwards replay as CUDA graphs, the shared expert runs under the combine only
    with HALO_EP_GRAPH_OVERLAP (the combine's events then capture into the graph); off, it stays on the current
    stream."""
    monkeypatch.setattr(ep_layer, "_SHARED_OVERLAP", None)
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_DISPATCH", True)
    monkeypatch.setattr(ep_layer, "EP_SYNC_FREE_TOKENS", 4096)
    monkeypatch.setattr(ep_layer, "EP_OVERLAP_MIN_TOKENS", 4096)
    monkeypatch.setattr(ep_layer, "EP_GRAPH_OVERLAP", graph_overlap)
    layer = SimpleNamespace(
        ep_size=8,
        _dispatch_stays_on_device=lambda: sync_free,
        dispatcher=SimpleNamespace(agree_dispatch=lambda tokens, top_k: SimpleNamespace(capacity=capacity)),
    )
    assert EPMoELayerBase._agree_shared_overlap(layer, capacity, 6) is expected


@pytest.mark.parametrize(
    "capturing, graph_overlap, collecting, opens",
    [(False, False, False, True), (True, False, True, False), (True, True, False, False), (True, True, True, True)],
)
def test_the_weight_gradient_window_opens_in_a_captured_backward_only_to_collect(
    monkeypatch, capturing, graph_overlap, collecting, opens
):
    """A sync-free block's captured backward runs under ``torch.autograd.grad``: the combine's backward opens the
    expert weight gradients' window there only with HALO_EP_GRAPH_OVERLAP inside the capture's collecting scope, and
    then queues no end-of-backward callback into the capture."""
    opened = []
    monkeypatch.setattr(dispatcher_mod, "EP_WGRAD_OVERLAP", True)
    monkeypatch.setattr(dispatcher_mod, "EP_GRAPH_OVERLAP", graph_overlap)
    monkeypatch.setattr(dispatcher_mod, "EP_OVERLAP_MIN_TOKENS", 4)
    monkeypatch.setattr(dispatcher_mod, "is_capturing_deferred_weight_grads", lambda: collecting)
    monkeypatch.setattr(
        dispatcher_mod, "open_weight_grad_window", lambda queue_callback: opened.append(queue_callback)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    backend = SimpleNamespace(combine_backward=lambda grad, handle, mxfp8=False: grad)
    ctx = SimpleNamespace(
        dispatcher=SimpleNamespace(backend=backend), handle=None, input_dtype=torch.float32, mxfp8_gradient=False
    )
    dispatcher_mod._combine_backward(ctx, torch.zeros(8, 2))
    assert opened == ([not capturing] if opens else [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
