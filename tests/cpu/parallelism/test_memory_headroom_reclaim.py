#!/usr/bin/env python
"""CPU tests for ``HALO_EP_DROP_DEAD_COMBINED``, ``HALO_FSDP_EARLY_LM_HEAD_REDUCE``, and
``HALO_CUDA_EXPANDABLE_SEGMENTS``."""

import os
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.deepep import dispatcher as disp_mod
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.entrypoints import script as script_mod
from halo.models.gradient_checkpointing import RecomputeScope, output_sum


class _FakeBackend:
    def wire_rows(self, x):
        return x

    def combine_forward(self, x, topk_weights, handle):
        return x * 2.0

    def combine_forward_under(self, x, topk_weights, handle, under):
        under()
        return x * 2.0

    def combine_backward(self, grad_combined_x, handle, *, mxfp8=False):
        return grad_combined_x * 2.0


def _make_dispatcher() -> disp_mod.DeepEPDispatcher:
    d = object.__new__(disp_mod.DeepEPDispatcher)
    d._noop = False
    d.backend = _FakeBackend()
    return d


def test_drop_dead_combined_stores_zero_bytes_and_preserves_gradients():
    d = _make_dispatcher()
    owner = nn.Linear(4, 4)
    scope = RecomputeScope()
    x1 = torch.randn(2, 4, 8, requires_grad=True)
    shared1 = torch.randn(2, 4, 8, requires_grad=True)
    w = torch.ones(8, 2)

    # First pass under reentrant checkpoint (no_grad): stores only metadata, not the combined tensor!
    with torch.no_grad(), scope:
        out1 = d.combine(x1.view(8, 8), w, handle="h", owner=owner, output_unused_in_recompute=True).view(2, 4, 8)
        sum1 = output_sum(out1, shared1)
    slot = scope._slots[(id(owner), "combine")][0]
    assert "combined_spec" in slot and "combined" not in slot

    # Recompute pass (grad enabled): returns a 0-stride expanded view that views cleanly into (2, 4, 8) and matches backward!
    x2 = x1.detach().clone().requires_grad_(True)
    shared2 = shared1.detach().clone().requires_grad_(True)
    with scope:
        assert scope.is_recompute
        out2 = d.combine(x2.view(8, 8), w, handle="h", owner=owner, output_unused_in_recompute=True).view(2, 4, 8)
        assert out2.untyped_storage().nbytes() == out2.element_size()
        sum2 = output_sum(out2, shared2)
    grad_out = torch.randn_like(sum1)
    sum2.backward(grad_out)
    assert torch.equal(x2.grad, grad_out * 2.0)
    assert torch.equal(shared2.grad, grad_out)


def test_configure_cuda_allocator_respects_env_and_off_switch():
    mock_setter = MagicMock()
    with (
        patch.object(torch._C, "_accelerator_setAllocatorSettings", mock_setter, create=True),
        patch("torch.cuda.is_available", return_value=True),
        patch.dict(os.environ, {}, clear=False),
    ):
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        script_mod.CUDA_EXPANDABLE_SEGMENTS = True
        script_mod._configure_cuda_allocator()
        mock_setter.assert_called_once_with("expandable_segments:True")

        mock_setter.reset_mock()
        script_mod.CUDA_EXPANDABLE_SEGMENTS = False
        script_mod._configure_cuda_allocator()
        mock_setter.assert_not_called()

        script_mod.CUDA_EXPANDABLE_SEGMENTS = True
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
        script_mod._configure_cuda_allocator()
        mock_setter.assert_not_called()


def test_a_latent_keeps_the_combines_cache():
    """A Nemotron-H latent's fc2_latent_proj reads the combined rows for its weight gradient, so the recompute needs
    them; without a latent (Lightning) fc2 is an Identity and the drop applies."""
    layer = object.__new__(EPNemotronHMoELayer)
    nn.Module.__init__(layer)
    layer.fc2_latent_proj = nn.Identity()
    assert not layer._combined_value_read_in_recompute()
    layer.fc2_latent_proj = nn.Linear(4, 8, bias=False)
    assert layer._combined_value_read_in_recompute()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
