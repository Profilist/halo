#!/usr/bin/env python
"""A Nemotron-H EP layer's router takes the sparse backward of its selected logits in every pass that takes a gradient:
unchecked, its indices, gate weights and both gradients equal a reentrant recompute's bit for bit, and against the dense
path the layer took unchecked before, the indices, gate weights and weight gradient are bitwise and the input gradient
is at least as close to fp64; with ``HALO_EP_ROUTER_SPARSE_GRAD`` off it is the dense path's bit for bit."""

import torch
from torch import nn
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase
from halo.kernels import fp32_matmul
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


@gpu_test_main(exact_world_size=1, prefix="ep_router_sparse_backward", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "unchecked_equals_the_recompute", test_unchecked_equals_the_recompute)
    record_check(checks, "against_the_dense_path", test_against_the_dense_path)
    return {"checks": checks}


if __name__ == "__main__":
    run()
