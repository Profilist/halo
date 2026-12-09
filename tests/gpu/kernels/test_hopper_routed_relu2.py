#!/usr/bin/env python
"""``HALO_HOPPER_PLAIN_RELU2`` on one GPU: Nemotron-H's routed relu2 on ``relu_squared`` has the eager form's bits,
forward and backward, on special values and strided or offset views; a grouped expert FFN at Lightning's widths keeps
its output, input gradient and both expert weight gradients bit for bit at every per-rank receive of the sweep; and a
stubbed EP layer whose warm-up latched the kernel routes its grouped path through it to the same bits. Off Hopper the
layer check forces the SM90 gate. The activation and the grouped FFN are timed against eager, as metrics."""

from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families import nemotron_h
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels.moe_gate_scale import relu_squared
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.grouped_gemm_layers import routed_receive
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.rank_log import log

# Lightning at ep8: 16 local experts, hidden 2688, expert width 1856, top-6.
EXPERTS, HIDDEN, WIDTH, TOP_K = 16, 2688, 1856, 6
# Tokens per rank of the sweep's points; a balanced receive holds TOP_K rows per token.
TOKENS = (1024, 4096, 8192, 16384, 32768, 49152)
TIMED_ITERS = 20


def _eager(hidden: torch.Tensor) -> torch.Tensor:
    return torch.square(F.relu(hidden))


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """The tensor's bit pattern, so a NaN equals itself."""
    return tensor.contiguous().view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _assert_same_bits(got: tuple, want: tuple, what: str) -> None:
    for index, (a, b) in enumerate(zip(got, want, strict=True)):
        assert a.dtype == b.dtype and a.shape == b.shape, f"{what}[{index}]: {a.dtype}{a.shape} vs {b.dtype}{b.shape}"
        assert torch.equal(_bits(a), _bits(b)), f"{what}[{index}] differs from eager"


def _act_both_ways(act, hidden: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    leaf = hidden.detach().requires_grad_(True)
    out = act(leaf)
    out.backward(grad)
    return out.detach(), leaf.grad


def test_special_values_and_views() -> None:
    """NaN, infinities, signed zeros, the band where ``2 * relu(x)`` overflows bf16, NaN and infinite gradients, on a
    contiguous plane, one at a storage offset, a row-strided slice and a column-strided transpose."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    big = torch.finfo(torch.bfloat16).max
    special = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, -1e-30, 1e-30, big, big * 0.502, big * 0.4999, -big],
        dtype=torch.float64,
    )
    grad_special = [1.0, 1.0, float("nan"), float("inf"), 0.5, float("nan"), 2.0, 1e-30, 1e-30, 0.0, 1.0]
    rows = TOP_K * 8192
    base = torch.randn(rows + 8, WIDTH + 64, generator=generator, device="cuda").to(torch.bfloat16) * 4
    views = {
        "plain": base[:rows, :WIDTH].contiguous(),
        "offset": base.flatten()[7 : 7 + 999 * WIDTH].view(999, WIDTH),
        "row_strided": base[1 : rows + 1, :WIDTH],
        "transposed": base[:WIDTH, :513].t(),
    }
    for name, hidden in views.items():
        hidden = hidden.clone() if name == "plain" else hidden
        hidden[0, : special.numel()] = special.to(torch.bfloat16)
        grad = torch.randn(hidden.shape, generator=generator, device="cuda").to(torch.bfloat16)
        grad[0, : special.numel()] = torch.tensor(grad_special).to(grad)
        _assert_same_bits(_act_both_ways(relu_squared, hidden, grad), _act_both_ways(_eager, hidden, grad), name)


def _receive(tokens: int, generator: torch.Generator):
    """A balanced receive of ``tokens * TOP_K`` rows over the local experts, its int32 group ends, and the weights."""
    rows = tokens * TOP_K
    counts = torch.full((EXPERTS,), rows // EXPERTS, dtype=torch.int32)
    counts[: rows % EXPERTS] += 1
    offs = counts.cumsum(0).to(device="cuda", dtype=torch.int32)
    x = torch.randn(rows, HIDDEN, generator=generator, device="cuda").to(torch.bfloat16)
    up = (torch.randn(EXPERTS, HIDDEN, WIDTH, generator=generator, device="cuda") * HIDDEN**-0.5).to(torch.bfloat16)
    down = (torch.randn(EXPERTS, WIDTH, HIDDEN, generator=generator, device="cuda") * WIDTH**-0.5).to(torch.bfloat16)
    return x, up, down, offs


def _grouped_ffn(act, x, up, down, offs, grad):
    """``act(x @ up) @ down`` over the expert groups, forward and backward, as the routed path runs it."""
    leaves = [t.detach().requires_grad_(True) for t in (x, up, down)]
    out = F.grouped_mm(act(F.grouped_mm(leaves[0], leaves[1], offs=offs)), leaves[2], offs=offs)
    out.backward(grad)
    return (out.detach(), *(leaf.grad for leaf in leaves))


def _median_ms(fn) -> float:
    for _ in range(3):
        fn()
    times = []
    for _ in range(TIMED_ITERS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def test_grouped_ffn_keeps_its_bits(tokens: int, metrics: dict) -> None:
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    x, up, down, offs = _receive(tokens, generator)
    grad = torch.randn(x.shape, generator=generator, device="cuda").to(torch.bfloat16)
    want = _grouped_ffn(_eager, x, up, down, offs, grad)
    _assert_same_bits(_grouped_ffn(relu_squared, x, up, down, offs, grad), want, f"grouped FFN at {tokens} tokens")
    del want
    hidden = F.grouped_mm(x, up, offs=offs)
    hidden_grad = torch.randn(hidden.shape, generator=generator, device="cuda").to(torch.bfloat16)
    timings = {}
    for name, act in (("eager", _eager), ("kernel", relu_squared)):
        torch.cuda.reset_peak_memory_stats()
        base_memory = torch.cuda.memory_allocated()
        timings[f"act_{name}_ms"] = _median_ms(lambda act=act: _act_both_ways(act, hidden, hidden_grad))
        timings[f"ffn_{name}_ms"] = _median_ms(lambda act=act: _grouped_ffn(act, x, up, down, offs, grad))
        timings[f"ffn_{name}_peak_gib"] = (torch.cuda.max_memory_allocated() - base_memory) / 2**30
    timings["act_speedup"] = timings["act_eager_ms"] / timings["act_kernel_ms"]
    timings["ffn_speedup"] = timings["ffn_eager_ms"] / timings["ffn_kernel_ms"]
    log(f"  {tokens} tokens ({tokens * TOP_K} rows): " + ", ".join(f"{k}={v:.3f}" for k, v in timings.items()))
    metrics.update({f"{tokens}_{key}": value for key, value in timings.items()})


def _tiny_layer() -> EPNemotronHMoELayer:
    torch.manual_seed(0)
    block = NemotronHMoE(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG), layer_idx=1)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.05)
    return stubbed_rank_ep_layer(EPNemotronHMoELayer, block, 1, 1, 0, grouped=True).cuda().to(torch.bfloat16)


def test_the_layer_routes_through_the_kernel() -> None:
    """The warm-up latches the kernel on SM90 (forced elsewhere), and the grouped path with grad then runs its relu2
    there, with the eager layer's output and every gradient bit for bit."""
    device = torch.device("cuda")
    capability = torch.cuda.get_device_capability(device)
    forced = capability[0] != 9
    if forced:
        log(f"  SM{capability[0]}{capability[1]}: forcing the SM90 gate")
    calls = []

    def counted(hidden):
        calls.append(hidden.numel())
        return relu_squared(hidden)

    results = []
    for on in (False, True):
        layer = _tiny_layer()
        with (
            mock.patch.object(nemotron_h, "ROUTED_RELU2_KERNEL", on),
            mock.patch.object(nemotron_h, "ROUTED_RELU2_MIN_ELEMENTS", 0),
            mock.patch.object(nemotron_h, "relu_squared", counted),
            mock.patch.object(
                torch.cuda, "get_device_capability", lambda device=None: (9, 0) if forced else capability
            ),
            mock.patch.object(EPExpertComputeMixin, "_warm_expert_kernels", lambda *args: None),
        ):
            layer._warm_expert_kernels(device, torch.bfloat16, layer.down_proj.shape[2], layer.top_k)
            assert layer._routed_relu2_kernel is on
            tokens, experts, weights, counts = routed_receive(layer, 24)
            tokens = torch.randn(tokens.shape, device="cuda").to(torch.bfloat16).requires_grad_(True)
            out = layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
            grads = torch.autograd.grad(out.float().sum(), [tokens, layer.up_proj, layer.down_proj])
        results.append((out.detach(), *grads))
        assert bool(calls) is on, f"kernel calls {calls} with the knob {'on' if on else 'off'}"
    _assert_same_bits(results[1], results[0], "layer")


@gpu_test_main(exact_world_size=1, prefix="hopper_routed_relu2", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "special_values_and_views", test_special_values_and_views)
    for tokens in TOKENS:
        record_check(
            checks, f"grouped_ffn_keeps_its_bits[{tokens}]", lambda: test_grouped_ffn_keeps_its_bits(tokens, metrics)
        )
        torch.cuda.empty_cache()
    record_check(checks, "layer_routes_through_the_kernel", test_the_layer_routes_through_the_kernel)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
