#!/usr/bin/env python
"""A Nemotron-H EP layer's router takes the sparse backward of its selected logits in every pass that takes a gradient:
unchecked, its indices, gate weights and both gradients equal a reentrant recompute's bit for bit, and against the dense
path the layer took unchecked before, the indices, gate weights and weight gradient are bitwise and the input gradient
is at least as close to fp64; with ``HALO_EP_ROUTER_SPARSE_GRAD`` off it is the dense path's bit for bit. The
selection's product under no_grad, which skips the autograd function, and the expert-load count added into its counter
(one histogram kernel on CUDA) keep the bits of the function's product and of counting apart. The dispatch's gradient,
a strided view of the wire rows, and the shared expert's sum into the input gradient inside the gather's kernel with the
bits of autograd's adds (``HALO_EP_ROUTER_DISPATCH_GRAD_SUM``), at the test's width and at Lightning's 49,152 x 2,688,
where the backwards are timed."""

import torch
from torch import nn
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import shared_experts_layer
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase
from halo.kernels import fp32_matmul, histogram
from halo.models.gradient_checkpointing import RecomputeScope
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.numerics import fro_rel_err

# Lightning's 128 experts at top 6 on a narrower hidden state, 4,096 tokens.
TOKENS = 4096
CONFIG = {**TINY_NEMOTRON_H_CONFIG, "hidden_size": 512, "n_routed_experts": 128, "num_experts_per_tok": 6}


def _layer() -> EPNemotronHMoELayer:
    torch.manual_seed(0)
    block = NemotronHMoE(NemotronHConfig(**CONFIG), layer_idx=1)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.05)
    layer = stubbed_rank_ep_layer(EPNemotronHMoELayer, block, 1, 1, 0, grouped=True)
    return layer.cuda().to(torch.bfloat16)


def _route(layer, flat, grad, mode: str):
    """``(indices, gate weights, input gradient, router weight gradient)`` of one routing in ``mode``."""
    layer.gate.weight.grad = None
    x = flat.detach().requires_grad_(True)
    if mode == "unchecked":
        indices, weights = layer._route_hidden_states(x)
    elif mode == "dense":
        indices, weights = EPSharedExpertsMoELayerBase._route_hidden_states(layer, x)
    else:
        scope = RecomputeScope()
        with torch.no_grad(), scope:
            layer._route_hidden_states(x)
        with scope:
            indices, weights = layer._route_hidden_states(x)
    weights.backward(grad)
    return indices, weights.detach(), x.grad, layer.gate.weight.grad


def _case():
    layer = _layer()
    generator = torch.Generator(device="cuda").manual_seed(1)
    flat = torch.randn(TOKENS, CONFIG["hidden_size"], generator=generator, device="cuda").to(torch.bfloat16)
    grad = torch.randn(TOKENS, CONFIG["num_experts_per_tok"], generator=generator, device="cuda") * 1e-2
    return layer, flat, grad


def test_unchecked_equals_the_recompute() -> None:
    layer, flat, grad = _case()
    calls = []
    replayed = fp32_matmul._column_rows_grad

    def counted(*args):
        calls.append(args[0].shape)
        return replayed(*args)

    fp32_matmul._column_rows_grad = counted
    try:
        unchecked = _route(layer, flat, grad, "unchecked")
    finally:
        fp32_matmul._column_rows_grad = replayed
    assert calls, "the unchecked router did not take the sparse backward"
    for got, want in zip(unchecked, _route(layer, flat, grad, "recompute"), strict=True):
        assert torch.equal(got, want), "the unchecked router differs from the recompute's"


def test_against_the_dense_path() -> None:
    layer, flat, grad = _case()
    dense = _route(layer, flat, grad, "dense")
    sparse = _route(layer, flat, grad, "unchecked")
    for name, got, want in zip(("indices", "weights", "dx", "dw"), sparse, dense, strict=True):
        if name != "dx":
            assert torch.equal(got, want), f"{name} moved off the dense path's bits"
    indices = dense[0]
    weight = layer.gate.weight.detach().double()
    values = (flat.double() @ weight.t()).gather(1, indices)
    sigmoid = values.sigmoid()
    total = sigmoid.sum(dim=-1, keepdim=True)
    scale = layer.routed_scaling_factor
    grad64 = grad.double()
    d_sigmoid = scale * (grad64 / total - (grad64 * sigmoid).sum(-1, keepdim=True) / total**2)
    full = torch.zeros(TOKENS, weight.shape[0], dtype=torch.float64, device="cuda")
    full.scatter_(1, indices, d_sigmoid * sigmoid * (1 - sigmoid))
    exact = full @ weight
    assert fro_rel_err(sparse[2], exact) <= fro_rel_err(dense[2], exact) * (1 + 1e-3)
    fp32_matmul.SPARSE_COLUMN_GRAD = False
    try:
        off = _route(layer, flat, grad, "unchecked")
    finally:
        fp32_matmul.SPARSE_COLUMN_GRAD = True
    for got, want in zip(off, dense, strict=True):
        assert torch.equal(got, want), "with the knob off the unchecked router left the dense path's bits"


def test_the_selection_product_is_the_functions() -> None:
    layer, flat, _ = _case()
    with torch.no_grad():
        selection = fp32_matmul.linear_fp32(flat, layer.gate.weight)
    assert torch.equal(selection, fp32_matmul._LinearFp32.apply(flat, layer.gate.weight).detach())


def test_the_load_count_in_place_keeps_the_counted_apart_bits() -> None:
    layer, flat, _ = _case()
    layer.train().enable_bias_balancing()
    with torch.no_grad():
        selections = [layer._route_hidden_states(flat.roll(shift, 0))[0] for shift in range(8)]
    counters = {}
    for in_place in (False, True):
        histogram.LOAD_COUNT_IN_PLACE = in_place
        layer.expert_load_counter = None
        try:
            with torch.enable_grad():
                for indices in selections:
                    layer._record_expert_load(indices)
        finally:
            histogram.LOAD_COUNT_IN_PLACE = True
        counters[in_place] = layer.expert_load_counter
    assert counters[True].sum().item() == 8 * flat.shape[0] * CONFIG["num_experts_per_tok"]
    assert torch.equal(counters[True], counters[False]), "the in-place count left the counted-apart bits"


def _summed(layer, flat, grad, dispatch_grad, shared_grad=None):
    """``(input gradient, router weight gradient)`` with the dispatch's gradient arriving beside the gate weights', and
    the shared expert's where given: on the replay's view, or with the knob off on the block input that the layer's
    flattened view reads, as the layer's shared expert reads it."""
    layer.gate.weight.grad = None
    x = flat.detach().requires_grad_(True)
    _, weights, dispatched, shared = layer._route_for_dispatch(x.view_as(x))
    outputs, grads = [weights, dispatched], [grad, dispatch_grad]
    if shared_grad is not None:
        outputs.append(x if shared is None else shared)
        grads.append(shared_grad)
    torch.autograd.backward(outputs, grads)
    return x.grad, layer.gate.weight.grad


def _gather_adds(run) -> tuple[list, tuple]:
    """What each input-gradient gather of ``run()`` took to add, and ``run()``'s result."""
    adds = []
    gather = fp32_matmul._column_rows_grad

    def spied(*args):
        adds.append(tuple(args[4]) if len(args) > 4 else ())
        return gather(*args)

    fp32_matmul._column_rows_grad = spied
    try:
        result = run()
    finally:
        fp32_matmul._column_rows_grad = gather
    return adds, result


def _unsummed(run):
    shared_experts_layer.DISPATCH_GRAD_SUM = False
    try:
        return run()
    finally:
        shared_experts_layer.DISPATCH_GRAD_SUM = True


def _wire_grads(seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    wire = torch.randn(TOKENS, CONFIG["hidden_size"] + 128, generator=generator, device="cuda").to(torch.bfloat16)
    shared = torch.randn(TOKENS, CONFIG["hidden_size"], generator=generator, device="cuda").to(torch.bfloat16)
    return wire[:, : CONFIG["hidden_size"]], shared


def test_the_dispatch_gradient_sums_in_the_gather_kernel() -> None:
    layer, flat, grad = _case()
    dispatch_grad, _ = _wire_grads(2)
    adds, fused = _gather_adds(lambda: _summed(layer, flat, grad, dispatch_grad))
    assert len(adds) == 1 and adds[0][0].stride() == dispatch_grad.stride() and adds[0][1] is None, (
        "the gather did not take the dispatch's strided gradient alone"
    )
    added = _unsummed(lambda: _summed(layer, flat, grad, dispatch_grad))
    for got, want in zip(fused, added, strict=True):
        assert torch.equal(got, want), "the summed gradient left autograd's bits"


def test_the_shared_gradient_sums_in_the_gather_kernel() -> None:
    layer, flat, grad = _case()
    dispatch_grad, shared_grad = _wire_grads(4)
    adds, fused = _gather_adds(lambda: _summed(layer, flat, grad, dispatch_grad, shared_grad))
    assert len(adds) == 1 and adds[0][0].stride() == dispatch_grad.stride() and adds[0][1].is_contiguous(), (
        "the gather did not take both readers' gradients"
    )
    added = _unsummed(lambda: _summed(layer, flat, grad, dispatch_grad, shared_grad))
    for got, want in zip(fused, added, strict=True):
        assert torch.equal(got, want), "the summed gradient left autograd's bits"


def _bench_lightning_width(checks: dict, metrics: dict) -> None:
    """At 49,152 tokens x 2,688 with a 2,816-wide wire: the fused backward against the gather plus autograd's add."""
    tokens, width, experts, top_k = 49152, 2688, 128, 6
    generator = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(tokens, width, generator=generator, device="cuda").to(torch.bfloat16).requires_grad_(True)
    weight = (torch.randn(experts, width, generator=generator, device="cuda") * 0.02).to(torch.bfloat16)
    weight.requires_grad_(True)
    values, columns = torch.randn(tokens, experts, generator=generator, device="cuda").topk(top_k, dim=1)
    grad = torch.randn(tokens, top_k, generator=generator, device="cuda") * 1e-2
    dispatch_grad = torch.randn(tokens, width + 128, generator=generator, device="cuda").to(torch.bfloat16)[:, :width]
    shared_grad = torch.randn(tokens, width, generator=generator, device="cuda").to(torch.bfloat16)

    def fused():
        through, replayed = fp32_matmul.replayed_linear_fp32_columns(x, weight, columns, values, True)
        return torch.autograd.grad((replayed, through), (x, weight), (grad, dispatch_grad))

    def added():
        replayed = fp32_matmul.replayed_linear_fp32_columns(x, weight, columns, values)
        grad_x, grad_weight = torch.autograd.grad(replayed, (x, weight), grad)
        return dispatch_grad + grad_x, grad_weight

    def fused_shared():
        dispatched, shared, replayed = fp32_matmul.replayed_linear_fp32_columns(x, weight, columns, values, 2)
        return torch.autograd.grad((replayed, dispatched, shared), (x, weight), (grad, dispatch_grad, shared_grad))

    def added_shared():
        through, replayed = fp32_matmul.replayed_linear_fp32_columns(x, weight, columns, values, True)
        grad_x, grad_weight = torch.autograd.grad((replayed, through), (x, weight), (grad, dispatch_grad))
        return shared_grad + grad_x, grad_weight

    checks["lightning_width_bitwise"] = all(torch.equal(a, b) for a, b in zip(fused(), added(), strict=True))
    checks["lightning_width_shared_bitwise"] = all(
        torch.equal(a, b) for a, b in zip(fused_shared(), added_shared(), strict=True)
    )
    for name, step in (
        ("fused", fused),
        ("added", added),
        ("fused_shared", fused_shared),
        ("added_shared", added_shared),
    ):
        step()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            step()
        end.record()
        torch.cuda.synchronize()
        metrics[f"router_backward_ms_{name}"] = start.elapsed_time(end) / 20


@gpu_test_main(exact_world_size=1, prefix="ep_router_sparse_backward", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "unchecked_equals_the_recompute", test_unchecked_equals_the_recompute)
    record_check(checks, "against_the_dense_path", test_against_the_dense_path)
    record_check(checks, "selection_product_is_the_functions", test_the_selection_product_is_the_functions)
    record_check(checks, "load_count_in_place", test_the_load_count_in_place_keeps_the_counted_apart_bits)
    record_check(
        checks, "dispatch_gradient_sums_in_the_gather_kernel", test_the_dispatch_gradient_sums_in_the_gather_kernel
    )
    record_check(
        checks, "shared_gradient_sums_in_the_gather_kernel", test_the_shared_gradient_sums_in_the_gather_kernel
    )
    _bench_lightning_width(checks, metrics)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
