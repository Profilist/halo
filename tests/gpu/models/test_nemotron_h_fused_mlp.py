#!/usr/bin/env python
"""A Nemotron-H relu2 MLP (the MoE's shared expert) on CUDA runs its relu2 through the kernel and keeps the eager form's
bits, output and every gradient, on the default stream and a side stream, and with autocast on it keeps the eager form;
the family's MoE warm-up compiles the router and relu2 kernels so a step selects no new binary."""

import torch
import torch.nn.functional as F
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import fp32_matmul, moe_gate_scale, moe_topk_select
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches, warm_moe_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_NEMOTRON_H_CONFIG

# Lightning's shared expert at a 4,096-token forward.
TOKENS, HIDDEN, WIDTH = 4096, 2688, 3712


def _mlp() -> nemotron_modeling.NemotronHMLP:
    config = NemotronHConfig(**{**TINY_NEMOTRON_H_CONFIG, "hidden_size": HIDDEN})
    torch.manual_seed(0)
    return nemotron_modeling.NemotronHMLP(config, intermediate_size=WIDTH).cuda().to(torch.bfloat16)


def _step(mlp, x, grad, *, autocast: bool = False):
    x = x.detach().clone().requires_grad_(True)
    mlp.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        out = mlp(x)
    out.backward(grad.to(out.dtype))
    return out.detach(), x.grad, mlp.up_proj.weight.grad, mlp.down_proj.weight.grad


def _eager(mlp, x, grad):
    forward = mlp.forward
    mlp.forward = lambda h: mlp.down_proj(torch.square(F.relu(mlp.up_proj(h))))
    try:
        return _step(mlp, x, grad)
    finally:
        mlp.forward = forward


def test_the_kernel_keeps_the_eager_bits() -> None:
    mlp = _mlp()
    assert mlp._relu_squared
    generator = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(1, TOKENS, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(1, TOKENS, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16) * 0.01
    want = _eager(mlp, x, grad)
    kernel_calls = []
    relu_squared = nemotron_h.relu_squared

    def counted(hidden):
        kernel_calls.append(hidden.shape)
        return relu_squared(hidden)

    nemotron_h.relu_squared = counted
    try:
        got = _step(mlp, x, grad)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            on_side = _step(mlp, x, grad)
        torch.cuda.current_stream().wait_stream(side)
        under_autocast = _step(mlp, x, grad, autocast=True)
    finally:
        nemotron_h.relu_squared = relu_squared
    assert kernel_calls == [torch.Size([TOKENS, WIDTH])] * 2, "the kernel ran off CUDA-without-autocast or not at all"
    for a, b, c in zip(got, on_side, want, strict=True):
        assert torch.equal(a, c) and torch.equal(b, c), "the kernel moved the shared expert's bits"
    assert all(t is not None for t in under_autocast)


def test_the_warm_up_compiles_every_kernel_a_step_runs() -> None:
    model = nemotron_modeling.NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).cuda()
    model = model.to(torch.bfloat16)
    kernels = (
        moe_topk_select._topk_select_kernel,
        fp32_matmul._split_columns_kernel,
        fp32_matmul._column_rows_grad_kernel,
        moe_gate_scale._gate_scale_fwd_kernel,
        moe_gate_scale._gate_scale_bwd_kernel,
    )
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_moe_kernels(model)
    device = torch.cuda.current_device()
    assert all(len(kernel.device_caches[device][0]) >= 1 for kernel in kernels), "a kernel was left cold"


@gpu_test_main(exact_world_size=1, prefix="nemotron_h_fused_mlp", partial_state=False)
def run(ctx) -> dict:
    apply_nemotron_h_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "the_kernel_keeps_the_eager_bits", test_the_kernel_keeps_the_eager_bits)
    record_check(
        checks, "the_warm_up_compiles_every_kernel_a_step_runs", test_the_warm_up_compiles_every_kernel_a_step_runs
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
