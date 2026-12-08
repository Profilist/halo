#!/usr/bin/env python
"""A receive kept as packed MXFP8 rows travels as a stride-0 NaN carrier: one element of memory per device and dtype,
refused by every expert path but the quack expert FFN, and refused by ``expert_ffn`` once it lost its rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels.lowp.blocked_mxfp8 import nan_carrier
from halo.kernels.moe_expert_ffn import expert_ffn


def test_a_carrier_is_one_nan_element_shared_per_dtype():
    first = nan_carrier((64, 32), torch.bfloat16, torch.device("cpu"))
    second = nan_carrier((8, 4), torch.bfloat16, torch.device("cpu"))
    assert first.shape == (64, 32) and first.stride() == (0, 0)
    assert first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
    assert first.untyped_storage().nbytes() == 2
    assert torch.isnan(first.float()).all()
    assert nan_carrier((2, 2), torch.float32, "cpu").untyped_storage().nbytes() == 4


def _carrier(rows: int) -> torch.Tensor:
    carrier = nan_carrier((rows, 32), torch.bfloat16, torch.device("cpu"))
    carrier._halo_mxfp8_recv = (torch.empty(rows, 32, dtype=torch.uint8), torch.empty(rows, 1, dtype=torch.int32))
    return carrier


@pytest.mark.parametrize("rows, takes", [(16, False), (0, True), (0, False)])
def test_the_expert_compute_refuses_a_carrier_off_the_quack_path(rows, takes):
    layer = SimpleNamespace(_takes_mxfp8_receive=lambda tokens, dtype: takes)
    experts = torch.zeros((rows, 2), dtype=torch.long)
    with pytest.raises(RuntimeError, match="HALO_EP_MXFP8_RECV_CACHE"):
        EPExpertComputeMixin._compute_experts(
            layer, _carrier(rows), experts, experts.float(), torch.bfloat16, recv_counts=None
        )


def test_expert_ffn_refuses_a_carrier_that_lost_its_rows():
    lost = nan_carrier((16, 32), torch.bfloat16, torch.device("cpu")).detach()
    index = torch.zeros(16, dtype=torch.long)
    with pytest.raises(RuntimeError, match="dropped them"):
        expert_ffn(lost, torch.ones(16), None, None, index, torch.tensor([16]), index[:, None], "relu_sq")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
