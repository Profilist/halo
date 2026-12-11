#!/usr/bin/env python
"""Warm-ups registered in parts (``HALO_KERNEL_WARMUP_PARTS``): the ranks' split hands out each part, interleaved so
one warm-up's parts reach different ranks, ahead of the whole warm-ups, and balances the registered costs longest
first; the full pass still runs every warm-up whole. The Mamba and EP warm-ups run only the asked family in a part."""

from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.models import kernel_warmups
from halo.models.families import nemotron_h


def _recorder(name: str, calls: list):
    def warm(_model, part=None):
        calls.append((name, part))

    warm.__name__ = name
    return warm


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    monkeypatch.setattr(kernel_warmups, "_parts", {})
    monkeypatch.setattr(kernel_warmups, "_costs", {})
    calls: list = []
    kernel_warmups.register_kernel_warmup(_recorder("single", calls))
    kernel_warmups.register_kernel_warmup(_recorder("big", calls), parts=3)
    kernel_warmups.register_kernel_warmup(_recorder("other", calls), parts=2)
    return calls


@pytest.mark.parametrize("knob", [True, False])
def test_the_split_hands_out_interleaved_parts_then_whole_warm_ups(registry, monkeypatch, knob):
    monkeypatch.setattr(kernel_warmups, "SPLIT_WARMUP_PARTS", knob)
    names = [name for name, _, _ in kernel_warmups._share_entries()]
    expected = ["big[0]", "other[0]", "big[1]", "other[1]", "big[2]", "single"] if knob else ["single", "big", "other"]
    assert names == expected


def test_a_rank_runs_its_parts_then_every_warm_up_whole(registry):
    met = []
    kernel_warmups.warm_registered_kernels(nn.Linear(1, 1), share=(1, 4, lambda: met.append(True)))
    assert met == [True]
    assert registry == [("other", (0, 2)), ("single", None), ("single", None), ("big", None), ("other", None)]


def _shares(count: int) -> list[list[str]]:
    return [[name for name, _ in kernel_warmups._share_of(index, count)] for index in range(count)]


def test_the_split_deals_equal_costs_round_robin(registry):
    assert _shares(4) == [["big[0]", "big[2]"], ["other[0]", "single"], ["big[1]"], ["other[1]"]]


def test_the_split_puts_the_longest_parts_on_ranks_of_their_own(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    monkeypatch.setattr(kernel_warmups, "_parts", {})
    monkeypatch.setattr(kernel_warmups, "_costs", {})
    calls: list = []
    kernel_warmups.register_kernel_warmup(_recorder("ep", calls), parts=3, costs=(10.0, 10.0, 45.0))
    kernel_warmups.register_kernel_warmup(_recorder("mamba", calls), parts=2, costs=(16.0, 23.0))
    kernel_warmups.register_kernel_warmup(_recorder("moe", calls), costs=(12.0,))
    # Round robin over the hand-out order would give rank 0 ep[0] and ep[2] (55 s) while rank 2 holds 10 s.
    assert _shares(4) == [["ep[2]"], ["mamba[1]"], ["mamba[0]", "ep[1]"], ["moe", "ep[0]"]]
    assert sorted(name for share in _shares(4) for name in share) == sorted(
        name for name, _, _ in kernel_warmups._share_entries()
    )


def test_a_parted_warm_up_handed_out_whole_costs_its_parts_summed(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    monkeypatch.setattr(kernel_warmups, "_parts", {})
    monkeypatch.setattr(kernel_warmups, "_costs", {})
    monkeypatch.setattr(kernel_warmups, "SPLIT_WARMUP_PARTS", False)
    calls: list = []
    kernel_warmups.register_kernel_warmup(_recorder("small", calls), costs=(20.0,))
    kernel_warmups.register_kernel_warmup(_recorder("big", calls), parts=2, costs=(15.0, 15.0))
    assert [(name, cost) for name, _, cost in kernel_warmups._share_entries()] == [("small", 20.0), ("big", 30.0)]
    assert _shares(2) == [["big"], ["small"]]


def test_costs_must_match_the_parts(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    monkeypatch.setattr(kernel_warmups, "_costs", {})
    with pytest.raises(ValueError, match="2 costs for 3 parts"):
        kernel_warmups.register_kernel_warmup(_recorder("big", []), parts=3, costs=(1.0, 2.0))


Geometry = namedtuple("Geometry", "heads head_dim groups state chunk inner conv_channels")


@pytest.mark.parametrize(("part", "families"), [(None, ["conv", "scan+walk", "norm"]), ((0, 5), ["conv"]),
                                                ((1, 5), ["scan"]), ((2, 5), ["walk False"]),
                                                ((3, 5), ["walk True"]), ((4, 5), ["norm"])])  # fmt: skip
def test_a_mamba_part_warms_only_its_family(monkeypatch, part, families):
    calls = []
    geometry = Geometry(2, 4, 1, 8, 16, 8, 24)
    layout = (torch.device("cpu"), torch.bfloat16, torch.bfloat16, geometry, 4, True, 8, 1e-5)
    monkeypatch.setattr(nemotron_h, "uses_mamba2_kernels", lambda: True)
    monkeypatch.setattr(nemotron_h, "_mamba_layouts", lambda _model: {layout})
    monkeypatch.setattr(nemotron_h, "_compute_dtypes", lambda _dtype: (torch.bfloat16,))
    monkeypatch.setattr(nemotron_h, "supports_mamba2_conv_scan", lambda *_a: True)
    monkeypatch.setattr(nemotron_h, "supports_triton_chunk_scan", lambda *_a: True)
    monkeypatch.setattr(nemotron_h, "warm_mamba2_conv_scan", lambda *_a: calls.append("conv"))
    monkeypatch.setattr(
        nemotron_h,
        "warm_mamba2_scan_kernels",
        lambda *_a, state_walk: calls.append("scan+walk" if state_walk else "scan"),
    )
    monkeypatch.setattr(
        nemotron_h, "warm_state_walk", lambda *_a, with_entering: calls.append(f"walk {with_entering}")
    )

    def norm(x, gate, weight, _eps, _group):
        calls.append("norm")
        return x * gate * weight

    monkeypatch.setattr(nemotron_h, "gated_rms_norm", norm)
    nemotron_h.warm_mamba2_kernels(nn.Linear(1, 1), part)
    assert calls == families


class _Layer:
    def __init__(self, cuda: bool):
        self.hidden_dim, self.top_k, self.calls = 64, 6, []
        self._params = [SimpleNamespace(is_cuda=cuda, dtype=torch.bfloat16, device=torch.device("cuda", 0))]

    def parameters(self):
        return iter(self._params)

    def _warm_expert_kernels(self, *args):
        self.calls.append(("whole", *args))

    def _warm_expert_kernel_family(self, *args):
        self.calls.append(("family", *args))

    def _dispatch_stays_on_device(self):
        return False


def test_an_ep_part_warms_one_family_of_the_first_cuda_layer(monkeypatch):
    layers = [_Layer(cuda=False), _Layer(cuda=True), _Layer(cuda=True)]
    monkeypatch.setattr(
        layer_module, "named_ep_layers", lambda _model: [(f"l{i}", lay) for i, lay in enumerate(layers)]
    )
    monkeypatch.setattr(layer_module, "WARM_EP_AT_LOAD", True)
    layer_module.warm_ep_layer_kernels(nn.Linear(1, 1), part=(1, 6))
    device = torch.device("cuda", 0)
    assert [lay.calls for lay in layers] == [[], [("family", device, torch.bfloat16, 64, 6, 1)], []]
    layer_module.warm_ep_layer_kernels(nn.Linear(1, 1))
    assert [len(lay.calls) for lay in layers] == [0, 2, 1] and layers[2].calls[0][0] == "whole"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
