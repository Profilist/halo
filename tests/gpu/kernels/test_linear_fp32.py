#!/usr/bin/env python
"""``linear_fp32`` on the tensor cores keeps fp32 accuracy: its logits and both gradients land within fp32 summation
order of an fp64 reference, as the fp32 ``F.linear`` it replaces does, while one bf16 rounding of the gradient would
land orders of magnitude further. Off its conditions it is that ``F.linear``."""

import torch
import torch.nn.functional as F

from halo.kernels.fp32_matmul import linear_fp32
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# Lightning's router, at an ep8 rank's token counts.
SHAPES = ((8192, 2688, 128), (37, 2688, 128))
# fp32 summation over 2688 (forward) or up to 8192 (weight gradient) terms; a gradient rounded once to bf16 sits near
# 2e-3, and the split's remainder near 2^-16 below it.
FP32_REL_TOL = 1e-5
BF16_ROUNDED_REL_MIN = 1e-4


def _case(tokens: int, hidden: int, experts: int, dtype: torch.dtype):
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, hidden, generator=generator, device="cuda").to(dtype)
    weight = (torch.randn(experts, hidden, generator=generator, device="cuda") * 0.02).to(dtype)
    grad = torch.randn(tokens, experts, generator=generator, device="cuda")
    return x, weight, grad


def _run(fn, x, weight, grad):
    x, weight = x.detach().clone().requires_grad_(True), weight.detach().clone().requires_grad_(True)
    out = fn(x, weight)
    out.backward(grad)
    return out.detach(), x.grad, weight.grad


def test_matches_fp64_as_the_fp32_linear_does(tokens, hidden, experts) -> None:
    x, weight, grad = _case(tokens, hidden, experts, torch.bfloat16)
    out, grad_x, grad_w = _run(linear_fp32, x, weight, grad)
    assert out.dtype == torch.float32 and grad_x.dtype == x.dtype and grad_w.dtype == weight.dtype
    exact = x.double() @ weight.double().t()
    assert fro_rel_err(out, exact) < FP32_REL_TOL, fro_rel_err(out, exact)
    # The gradients round to bf16 at the end on both paths, so they are held to the fp32 linear's own.
    _, ref_x, ref_w = _run(lambda a, b: F.linear(a.float(), b.float()), x, weight, grad)
    for got, ref, exact_grad in (
        (grad_x, ref_x, grad.double() @ weight.double()),
        (grad_w, ref_w, grad.double().t() @ x.double()),
    ):
        assert fro_rel_err(got, exact_grad) <= 1.01 * fro_rel_err(ref, exact_grad) + FP32_REL_TOL
    # The control: the gradient rounded to bf16 once, as a single tensor-core GEMM would take it.
    once = (grad.to(torch.bfloat16).float() @ weight.float()).double()
    assert fro_rel_err(once, grad.double() @ weight.double()) > BF16_ROUNDED_REL_MIN


def test_off_its_conditions_it_is_the_fp32_linear() -> None:
    for x, weight in (
        (torch.randn(5, 2688, device="cuda"), torch.randn(128, 2688, device="cuda")),
        (torch.randn(5, 2688, device="cuda").bfloat16(), torch.randn(128, 2688, device="cuda")),
        (torch.randn(5, 100, device="cuda").bfloat16(), torch.randn(128, 100, device="cuda").bfloat16()),
    ):
        assert torch.equal(linear_fp32(x, weight), F.linear(x.float(), weight.float()))


@gpu_test_main(exact_world_size=1, prefix="linear_fp32", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for tokens, hidden, experts in SHAPES:
        record_check(
            checks,
            f"matches_fp64_as_the_fp32_linear_does[{tokens}x{hidden}x{experts}]",
            lambda: test_matches_fp64_as_the_fp32_linear_does(tokens, hidden, experts),
        )
    record_check(checks, "off_its_conditions_it_is_the_fp32_linear", test_off_its_conditions_it_is_the_fp32_linear)
    return {"checks": checks}


if __name__ == "__main__":
    run()
