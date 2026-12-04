#!/usr/bin/env python
"""``linear_fp32`` on the tensor cores keeps fp32 accuracy: its logits and both gradients land within fp32 summation
order of an fp64 reference, as the fp32 ``F.linear`` it replaces does, while one bf16 rounding of the gradient would
land orders of magnitude further. Off its conditions it is that ``F.linear``. Its columns replayed from their values
take both gradients as the computed product gathered at those columns does: the weight gradient bit for bit on the
tensor cores, the input gradient there summed from the selected weight rows in fp32, at least as close to fp64 (bit for
bit with ``HALO_EP_ROUTER_SPARSE_GRAD`` off), and within fp32 rounding off the tensor cores, where cuBLAS may order the
weight gradient's operands another way."""

import torch
import torch.nn.functional as F

from halo.kernels import fp32_matmul
from halo.kernels.fp32_matmul import linear_fp32, replayed_linear_fp32_columns
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# Lightning's router, at an ep8 rank's token counts.
SHAPES = ((8192, 2688, 128), (37, 2688, 128))
# fp32 summation over 2688 (forward) or up to 8192 (weight gradient) terms; a gradient rounded once to bf16 sits near
# 2e-3, and the split's remainder near 2^-16 below it.
FP32_REL_TOL = 1e-5
BF16_ROUNDED_REL_MIN = 1e-4
# One fp32 GEMM against the same GEMM with its operands in another order.
FP32_ORDER_REL_TOL = 1e-6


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


def test_replayed_columns_take_the_computed_gradients(tokens, hidden, experts, dtype, sparse) -> None:
    """A router's top-6 columns, through the sigmoid its gate weights read, replayed or gathered from the product."""
    x, weight, _ = _case(tokens, hidden, experts, dtype)
    columns = torch.rand(tokens, experts, device="cuda").topk(6, dim=-1).indices
    grad = torch.randn(tokens, 6, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))
    values = linear_fp32(x, weight).gather(1, columns)
    computed = _run(lambda a, b: linear_fp32(a, b).gather(1, columns).sigmoid(), x, weight, grad)
    gathers = []

    def counted(*args):
        gathers.append(args[0].shape)
        return column_rows_grad(*args)

    column_rows_grad = fp32_matmul._column_rows_grad
    saved = fp32_matmul.SPARSE_COLUMN_GRAD
    fp32_matmul.SPARSE_COLUMN_GRAD, fp32_matmul._column_rows_grad = sparse, counted
    try:
        replayed = _run(lambda a, b: replayed_linear_fp32_columns(a, b, columns, values).sigmoid(), x, weight, grad)
    finally:
        fp32_matmul.SPARSE_COLUMN_GRAD, fp32_matmul._column_rows_grad = saved, column_rows_grad
    # The sparse backward runs exactly where its knob and the tensor cores take it.
    assert gathers == ([(tokens, 6)] if sparse and dtype == torch.bfloat16 else [])
    if dtype != torch.bfloat16:
        for got, want in zip(replayed, computed, strict=True):
            assert fro_rel_err(got, want) < FP32_ORDER_REL_TOL
        return
    assert torch.equal(replayed[0], computed[0]) and torch.equal(replayed[2], computed[2])
    if not sparse:
        assert torch.equal(replayed[1], computed[1])
        return
    sigmoid = values.sigmoid().double()
    full = torch.zeros(tokens, experts, device="cuda", dtype=torch.float64)
    full.scatter_(1, columns, grad.double() * sigmoid * (1 - sigmoid))
    exact = full @ weight.double()
    assert fro_rel_err(replayed[1], exact) <= fro_rel_err(computed[1], exact) * (1 + 1e-3)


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
    for tokens, hidden, experts in SHAPES:
        for dtype in (torch.bfloat16, torch.float32):
            for sparse in (True, False):
                record_check(
                    checks,
                    f"replayed_columns_take_the_computed_gradients[{tokens}x{hidden}x{experts},{dtype},{sparse=}]",
                    lambda: test_replayed_columns_take_the_computed_gradients(tokens, hidden, experts, dtype, sparse),
                )
    return {"checks": checks}


if __name__ == "__main__":
    run()
