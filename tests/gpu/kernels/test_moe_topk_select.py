#!/usr/bin/env python
"""The top-k selection kernel returns ``torch.topk(scores + biases, k, sorted=False)``'s indices in its order, over
random, heavily tied and saturated scores, every bias count, expert counts off a power of two and strided rows, with
one compile serving every row count; and a group-limited EP layer routes to the same experts with the same weights
through it as through torch."""

import torch

from halo.distributed.expert_parallel.families.glm4 import EPGlm4MoELayer
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.expert_parallel.moe_layer import shared_experts_layer
from halo.kernels import moe_topk_select
from halo.kernels.moe_topk_select import topk_select
from tests.common.harness import gpu_test_main, record_check
from tests.cpu.parallelism.test_ep_group_limited_routing_contract import _build, _GroupRoutedBlock

# (experts, top_k): Lightning's 128/6, powers of two around it, counts off one, top-1 and a wide top-k.
SHAPES = ((128, 6), (8, 1), (64, 8), (160, 6), (256, 8), (512, 22), (1024, 32), (6, 6))
ROWS = 4099


def _scores(kind: str, experts: int, generator: torch.Generator) -> torch.Tensor:
    if kind == "random":
        return torch.rand(ROWS, experts, generator=generator, device="cuda")
    if kind == "tied":
        return torch.randint(0, 6, (ROWS, experts), generator=generator, device="cuda").float() / 8
    # Sigmoid of large logits: many exact 0s and 1s.
    return torch.sigmoid(torch.randn(ROWS, experts, generator=generator, device="cuda") * 40)


def _biases(kind: str, experts: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    if kind == "tied":
        return (torch.randint(0, 2, (experts,), generator=generator, device="cuda").float() / 8,) * 2
    return tuple(torch.randn(experts, generator=generator, device="cuda") * scale for scale in (1e-2, 1e-3))


def _torch_indices(scores: torch.Tensor, top_k: int, biases: tuple[torch.Tensor, ...]) -> torch.Tensor:
    for bias in biases:
        scores = scores + bias
    return torch.topk(scores, top_k, dim=-1, sorted=False).indices


def test_matches_torch_topk(experts: int, top_k: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(experts * 64 + top_k)
    for kind in ("random", "tied", "saturated"):
        scores, biases = _scores(kind, experts, generator), _biases(kind, experts, generator)
        for count in range(3):
            got = topk_select(scores, top_k, biases[:count])
            want = _torch_indices(scores, top_k, biases[:count])
            assert torch.equal(got, want), f"{kind} scores, {count} biases: indices or their order differ from torch"


def test_reads_strided_rows_and_empty_inputs() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    wide = torch.rand(ROWS, 192, generator=generator, device="cuda")
    bias = torch.randn(128, generator=generator, device="cuda") * 1e-2
    assert torch.equal(topk_select(wide[:, :128], 6, (bias,)), _torch_indices(wide[:, :128], 6, (bias,)))
    empty = topk_select(torch.empty(0, 128, device="cuda"), 6)
    assert empty.shape == (0, 6) and empty.dtype == torch.long


def test_one_compile_serves_every_row_count() -> None:
    """The step's token count changes every step; it must select no new binary."""
    kernel = moe_topk_select._topk_select_kernel
    device = torch.cuda.current_device()
    kernel.device_caches.clear()
    topk_select(torch.rand(16, 128, device="cuda"), 6)
    warm = len(kernel.device_caches[device][0])
    for rows in (1, 17, 4096, 4099, 49152):
        topk_select(torch.rand(rows, 128, device="cuda"), 6)
    assert len(kernel.device_caches[device][0]) == warm


def test_a_layer_routes_as_through_torch() -> None:
    """Sigmoid (GLM-4) and softmax (Mistral 4) scores, with and without a transient balancing bias."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    for cls in (EPGlm4MoELayer, EPMistral4MoELayer):
        torch.manual_seed(0)
        layer = _build(cls, _GroupRoutedBlock(n_group=1, topk_group=1, norm_topk_prob=True)).cuda()
        logits = torch.randn(ROWS, layer.num_experts, generator=generator, device="cuda", requires_grad=True)
        for bias in (None, torch.randn(layer.num_experts, generator=generator, device="cuda") * 0.1):
            if bias is not None:
                layer.balancing_biases = bias
            routes = []
            for fused in (True, False):
                saved, shared_experts_layer.TOPK_SELECT_ENABLED = shared_experts_layer.TOPK_SELECT_ENABLED, fused
                try:
                    indices, weights = layer.route_tokens_to_experts(logits)
                finally:
                    shared_experts_layer.TOPK_SELECT_ENABLED = saved
                (grad,) = torch.autograd.grad(weights.sum(), logits)
                routes.append((indices, weights.detach(), grad))
            for got, want in zip(*routes, strict=True):
                assert torch.equal(got, want), f"{cls.__name__}: the fused selection routed differently"


@gpu_test_main(exact_world_size=1, prefix="moe_topk_select", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for experts, top_k in SHAPES:
        record_check(checks, f"matches_torch_topk[{experts},{top_k}]", lambda: test_matches_torch_topk(experts, top_k))
    record_check(checks, "reads_strided_rows_and_empty_inputs", test_reads_strided_rows_and_empty_inputs)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    record_check(checks, "a_layer_routes_as_through_torch", test_a_layer_routes_as_through_torch)
    return {"checks": checks}


if __name__ == "__main__":
    run()
