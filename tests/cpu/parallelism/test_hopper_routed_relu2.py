#!/usr/bin/env python
"""``HALO_HOPPER_PLAIN_RELU2``: Nemotron-H's plain routed relu2 on Hopper takes ``relu_squared``'s one kernel each way
with the bits of torch's ``square(relu(x))``, checked under Triton's interpreter on NaN, infinities, signed zeros, the
band where ``2 * relu(x)`` overflows the dtype, row-strided and offset views. The warm-up latches it on SM90 at bf16 only,
and a call takes it from the element threshold on, outside torch.compile."""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families import nemotron_h
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.fake_cuda import CudaLike
from tests.common.grouped_gemm_layers import routed_receive
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.repo import probe_findings

ROWS_PER_EXPERT = 24


def _layer() -> EPNemotronHMoELayer:
    torch.manual_seed(0)
    block = NemotronHMoE(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=1)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.05)
    return stubbed_rank_ep_layer(EPNemotronHMoELayer, block, 1, 1, 0, grouped=True)


class _Recorded:
    """``relu_squared`` as torch computes it, counting its calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return torch.square(F.relu(tokens))


def _warm(monkeypatch, capability: tuple[int, int], dtype: torch.dtype, *, knob: bool = True):
    """Run the layer's kernel warm-up on a stand-in CUDA device of ``capability``; return the layer and the widths
    ``warm_relu_squared`` compiled."""
    layer = _layer()
    warmed: list[int] = []
    monkeypatch.setattr(nemotron_h, "ROUTED_RELU2_KERNEL", knob)
    monkeypatch.setattr(nemotron_h, "warm_relu_squared", lambda width, device, dtype: warmed.append(width))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(EPExpertComputeMixin, "_warm_expert_kernels", lambda *args: None)
    layer._warm_expert_kernels(torch.device("cuda"), dtype, 8, 2)
    return layer, warmed


@pytest.mark.parametrize(
    ("capability", "dtype", "knob", "latched"),
    [
        ((9, 0), torch.bfloat16, True, True),
        ((9, 0), torch.bfloat16, False, False),
        ((10, 0), torch.bfloat16, True, False),
        ((8, 0), torch.bfloat16, True, False),
        ((9, 0), torch.float32, True, False),
    ],
)
def test_the_warm_up_latches_the_kernel_on_hopper_at_bf16_only(monkeypatch, capability, dtype, knob, latched):
    layer, warmed = _warm(monkeypatch, capability, dtype, knob=knob)
    assert layer._routed_relu2_kernel is latched
    assert warmed == ([layer._expert_intermediate_width()] if latched else [])


def test_a_call_takes_the_kernel_from_the_threshold(monkeypatch):
    layer, _ = _warm(monkeypatch, (9, 0), torch.bfloat16)
    recorded = _Recorded()
    monkeypatch.setattr(nemotron_h, "relu_squared", recorded)
    monkeypatch.setattr(nemotron_h, "ROUTED_RELU2_MIN_ELEMENTS", 64 * 32)
    plane = torch.randn(64, 32, dtype=torch.bfloat16)
    cases = (
        (plane.as_subclass(CudaLike), 1),  # at the threshold
        (plane[:63].as_subclass(CudaLike), 0),  # below it
        (plane, 0),  # off CUDA
        (plane.float().as_subclass(CudaLike), 0),  # off bf16
    )
    for tokens, calls in cases:
        recorded.calls = 0
        out = layer._expert_activation(tokens)
        assert recorded.calls == calls
        assert torch.equal(out.as_subclass(torch.Tensor), torch.square(F.relu(tokens.as_subclass(torch.Tensor))))
    recorded.calls = 0
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        layer._expert_activation(plane.as_subclass(CudaLike))
    assert recorded.calls == 0, "torch.compile traced the kernel instead of the eager form"
    layer._routed_relu2_kernel = False
    layer._expert_activation(plane.as_subclass(CudaLike))
    assert recorded.calls == 0, "an unlatched layer took the kernel"


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_the_grouped_path_routes_its_relu2_through_the_hook(monkeypatch, grad_enabled):
    """The routed grouped path's relu2, with grad (an unchecked layer) and without (a checkpoint's first pass over a
    host-counted receive), reaches the hook once, with the eager path's output and gradients."""
    recorded = _Recorded()
    results = []
    for takes in (False, True):
        layer = _layer()
        monkeypatch.setattr(nemotron_h, "relu_squared", recorded)
        monkeypatch.setattr(EPNemotronHMoELayer, "_takes_routed_relu2_kernel", lambda self, tokens: takes)
        tokens, experts, weights, counts = routed_receive(layer, ROWS_PER_EXPERT)
        tokens = torch.randn(tokens.shape, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
        recorded.calls = 0
        with torch.set_grad_enabled(grad_enabled):
            out = layer._compute_experts(tokens, experts, weights, torch.float32, recv_counts=counts)
        assert recorded.calls == int(takes)
        grads = ()
        if grad_enabled:
            grads = torch.autograd.grad(out.sum(), [tokens, layer.up_proj, layer.down_proj])
        results.append((out.detach(), *grads))
    for got, want in zip(*results, strict=True):
        assert torch.equal(got, want)


_MARKER = "ROUTED_RELU2_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.moe_gate_scale import relu_squared

def bits(t):
    # NaN payloads are the host's, not the kernel's: any NaN compares as the canonical one.
    t = torch.where(t.isnan(), torch.full_like(t, float("nan")), t).contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)

findings = []
generator = torch.Generator().manual_seed(0)
# The interpreter truncates fp32 to bf16 where CUDA rounds to nearest, so bf16's bits are the GPU test's; fp16 runs the
# same rounding of 2 * relu(h) to the input's dtype, overflow band included.
for dtype in (torch.float16, torch.float32):
    big = torch.finfo(dtype).max
    special = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, -1e-30, 1e-30, big, big * 0.502, big * 0.4999, -big],
        dtype=torch.float64,
    ).to(dtype)
    grad_special = torch.tensor([1.0, 1.0, float("nan"), float("inf"), 0.5, float("nan"), 2.0, 1e-30, 1e-30, 0.0, 1.0])
    # (rows, width, view): a contiguous plane, one at an offset into its storage, a row-strided slice and a
    # column-strided transpose.
    for rows, width, view in ((37, 1856, "plain"), (5, 100, "offset"), (9, 1856, "row_strided"), (40, 24, "transposed")):
        base = torch.randn(rows + 3, width + 64, generator=generator).to(dtype) * 4
        if view == "plain":
            hidden = base[:rows, :width].contiguous()
        elif view == "offset":
            hidden = base.flatten()[7 : 7 + rows * width].view(rows, width)
        elif view == "row_strided":
            hidden = base[1 : rows + 1, :width]
        else:
            hidden = base[:width, :rows].t()
        hidden[0, : special.numel()] = special
        grad = torch.randn(rows, width, generator=generator).to(dtype)
        grad[0, : special.numel()] = grad_special.to(dtype)
        results = []
        for act in (relu_squared, lambda h: torch.square(F.relu(h))):
            leaf = hidden.detach().requires_grad_(True)
            out = act(leaf)
            out.backward(grad)
            results.append((out, leaf.grad))
        for name, got, want in zip(("forward", "backward"), *results, strict=True):
            same = got.dtype == want.dtype and torch.equal(bits(got), bits(want))
            if not same:
                findings.append(f"{{dtype}} {{view}} {{name}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_the_kernel_has_torchs_bits_under_the_interpreter():
    """Forward and backward of ``relu_squared`` against the eager two-op form, bit for bit, at fp16 and fp32."""
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
