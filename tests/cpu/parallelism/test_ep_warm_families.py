#!/usr/bin/env python
"""The EP layer's warm-up families (``_warm_expert_kernel_family``), each the kernels of one disjoint slice of
``_warm_expert_kernels``: 0 the quack expert FFN in bf16, 1 its MXFP8 path behind the knob and the width gate, 2 the
grouped GEMM, routing, permute, activation, combine-sum and load-histogram kernels."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin


def _layer(calls: list, *, widths: bool = True):
    record = lambda name: lambda *a, **k: calls.append((name, k.get("precisions")))  # noqa: E731
    return SimpleNamespace(
        _use_grouped_mm=True, ep_size=8, experts_per_rank=16, num_experts=128, _expert_ffn_activation="relu_sq",
        _expert_intermediate_width=lambda: 1856, _combine_width=lambda: 2816,
        _takes_quack_expert_ffn=lambda *_a: True, _mxfp8_widths=lambda _hidden: widths,
        _warm_expert_gemm=record("gemm"), _warm_expert_activation=lambda t: t * 1.0,
    )  # fmt: skip


@pytest.fixture
def calls(monkeypatch):
    calls: list = []
    for name in (
        "warm_expert_ffn",
        "warm_route_sort_kernels",
        "warm_permute_kernels",
        "warm_row_sum",
        "warm_bincount",
    ):
        monkeypatch.setattr(compute, name, lambda *a, name=name, **k: calls.append((name, k.get("precisions"))))
    monkeypatch.setattr(compute, "padded_wire_hidden", lambda hidden: hidden)
    return calls


@pytest.mark.parametrize(
    ("family", "mxfp8", "widths", "expected"),
    [
        (0, False, True, [("warm_expert_ffn", (False,))]),
        (1, True, True, [("warm_expert_ffn", (True,))]),
        (1, False, True, []),
        (1, True, False, []),
        (2, False, True, ["gemm", "warm_route_sort_kernels", "warm_permute_kernels", "warm_row_sum", "warm_bincount"]),
    ],
    ids=["ffn", "mxfp8", "mxfp8_off", "mxfp8_widths_off", "routing"],
)
def test_each_family_warms_only_its_kernels(calls, monkeypatch, family, mxfp8, widths, expected):
    monkeypatch.setattr(compute, "EXPERT_FFN_MXFP8", mxfp8)
    EPExpertComputeMixin._warm_expert_kernel_family(
        _layer(calls, widths=widths), torch.device("cpu"), torch.float32, 64, 6, family
    )
    names = [call if family < 2 else call[0] for call in calls]
    # The bincount warm-up is CUDA-only; on CPU family 2 stops before it.
    assert names == (expected if family < 2 else expected[:-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
