#!/usr/bin/env python
"""The routing-weight kernels match an fp64 reference, forward and backward: ``w * act(h)`` with ``act`` the identity
or ReLU², the activation's gradient and the weight's, at the run dtypes, on row-strided operands and every row count.
Without a weight, ReLU² alone has torch's ``square(relu(x))`` bits both ways, NaN, infinities and signed zeros included,
on every row count from one compile."""

import torch
import torch.nn.functional as F
import triton

from halo.kernels import moe_gate_scale
from halo.kernels.moe_gate_scale import gate_scaled
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err

DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))
# One rounding of an fp32-accumulated result to bf16; a kernel rounding twice lands well above it.
BF16_FLOOR_RATIO_MAX = 1.1
# (rows, width): Lightning's expert width at its receive sizes, one past a block, and a width no block divides.
SHAPES = ((3001, 1856), (1, 1025), (37, 100), (0, 1856))


def _reference(hidden: torch.Tensor, weights: torch.Tensor, relu_squared: bool) -> torch.Tensor:
    activated = torch.square(F.relu(hidden)) if relu_squared else hidden
    return activated * weights.unsqueeze(-1)


def _check(hidden, weights, grad, relu_squared: bool, tol: float) -> None:
    hidden = hidden.detach().requires_grad_(True)
    weights = weights.detach().requires_grad_(True)
    out = gate_scaled(hidden, weights, relu_squared=relu_squared)
    out.backward(grad)
    ref_hidden = hidden.detach().double().requires_grad_(True)
    ref_weights = weights.detach().double().requires_grad_(True)
    expected = _reference(ref_hidden, ref_weights, relu_squared)
    expected.backward(grad.double())
    assert out.dtype == hidden.dtype and weights.grad.dtype == weights.dtype
    if out.numel() == 0:
        assert hidden.grad.shape == hidden.shape and weights.grad.shape == weights.shape
        return
    for got, want in ((out, expected), (hidden.grad, ref_hidden.grad), (weights.grad, ref_weights.grad)):
        want = want.detach()
        assert max_abs_rel_err(got, want) < tol, (max_abs_rel_err(got, want), tol)
        if got.dtype == torch.bfloat16:
            floor = fro_rel_err(want.to(torch.bfloat16), want)
            assert fro_rel_err(got, want) <= BF16_FLOOR_RATIO_MAX * floor, (fro_rel_err(got, want), floor)


def test_matches_fp64(dtype, tol, rows, width, relu_squared) -> None:
    generator = torch.Generator(device="cuda").manual_seed(rows * width + relu_squared)
    hidden = torch.randn(rows, width, generator=generator, device="cuda", dtype=dtype)
    # fp32 routing weights, as every family's routing hands them over.
    weights = torch.rand(rows, generator=generator, device="cuda", dtype=torch.float32)
    grad = torch.randn(rows, width, generator=generator, device="cuda", dtype=dtype)
    _check(hidden, weights, grad, relu_squared, tol)


def test_takes_row_strided_operands() -> None:
    """The activation arrives as a view of a wider buffer, and the gradient at a row stride of its own."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows, width = 513, 1856
    hidden = torch.randn(rows, width + 64, generator=generator, device="cuda", dtype=torch.bfloat16)[:, :width]
    weights = torch.rand(rows, generator=generator, device="cuda")
    grad = torch.randn(rows, width + 128, generator=generator, device="cuda", dtype=torch.bfloat16)[:, :width]
    for relu_squared in (False, True):
        _check(hidden, weights, grad, relu_squared, 2e-2)


def test_one_compile_serves_every_row_count() -> None:
    """The expert-sorted slot count changes every step; its class must select no new binary."""
    kernels = (moe_gate_scale._gate_scale_fwd_kernel, moe_gate_scale._gate_scale_bwd_kernel)
    device = torch.cuda.current_device()

    def run(rows: int) -> None:
        hidden = torch.randn(rows, 1856, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weights = torch.rand(rows, device="cuda", requires_grad=True)
        gate_scaled(hidden, weights, relu_squared=True).sum().backward()

    for kernel in kernels:
        kernel.device_caches.clear()
    run(16)
    warm = [len(kernel.device_caches[device][0]) for kernel in kernels]
    for rows in (1, 3, 17, 24, 3001):
        run(rows)
    assert [len(kernel.device_caches[device][0]) for kernel in kernels] == warm, "a row count compiled a new binary"


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """The tensor's bit pattern, so a NaN equals itself."""
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def test_device_rows_skip_the_padding() -> None:
    """Under a device row count the live rows match the unpadded call bit for bit, both ways, and the padding rows are
    left as they were; at unit weights the forward is ReLU² as torch computes it, NaN, infinities and -0 included."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows, live, width = 300, 211, 1856
    hidden = torch.randn(rows, width, generator=generator, device="cuda", dtype=torch.bfloat16)
    hidden[0, :4] = torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0])
    weights = torch.rand(rows, generator=generator, device="cuda")
    grad = torch.randn(rows, width, generator=generator, device="cuda", dtype=torch.bfloat16)
    count = torch.tensor([live], dtype=torch.int32, device="cuda")
    padded = [hidden.clone().requires_grad_(True), weights.clone().requires_grad_(True)]
    alone = [hidden[:live].clone().requires_grad_(True), weights[:live].clone().requires_grad_(True)]
    out = gate_scaled(*padded, relu_squared=True, rows=count)
    want = gate_scaled(*alone, relu_squared=True)
    out.backward(grad)
    want.backward(grad[:live])
    for got, expected in ((out, want), (padded[0].grad, alone[0].grad), (padded[1].grad, alone[1].grad)):
        assert torch.equal(_bits(got[:live]), _bits(expected)), "a live row differs from the unpadded call"
    marker = torch.full((rows - live, width), 7.0, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(hidden)
    out[live:] = marker
    moe_gate_scale._gate_scale_fwd_kernel[
        (triton.cdiv(rows, moe_gate_scale._ROWS), triton.cdiv(width, moe_gate_scale._BLOCK_M))
    ](
        hidden,
        weights,
        out,
        count,
        rows,
        width,
        width,
        RELU_SQUARED=True,
        HAS_WEIGHTS=True,
        ROWS=moe_gate_scale._ROWS,
        BLOCK_M=moe_gate_scale._BLOCK_M,
        DEVICE_ROWS=True,
    )
    assert torch.equal(out[live:], marker), "a padding row was written"
    unit = gate_scaled(hidden, torch.ones(rows, device="cuda"), relu_squared=True, rows=count)
    assert torch.equal(_bits(unit[:live]), _bits(torch.square(F.relu(hidden[:live])))), "unit weights are not ReLU2"


def test_relu_squared_has_torchs_bits(dtype, rows, width) -> None:
    """Forward and backward against the eager two-op form, on a row-strided input holding every special value."""
    generator = torch.Generator(device="cuda").manual_seed(rows + width)
    wide = torch.randn(rows, width + 32, generator=generator, device="cuda", dtype=dtype)
    if rows:
        wide[0, :6] = torch.tensor([float("nan"), float("inf"), float("-inf"), -0.0, 0.0, -1e-30], dtype=dtype)
    grad = torch.randn(rows, width, generator=generator, device="cuda", dtype=dtype)
    if rows:
        grad[0, :6] = -1.0
    results = []
    for act in (moe_gate_scale.relu_squared, lambda h: torch.square(F.relu(h))):
        hidden = wide[:, :width].detach().clone().requires_grad_(True)
        out = act(hidden)
        out.backward(grad)
        results.append((out, hidden.grad))
    for got, want in zip(*results, strict=True):
        assert got.dtype == want.dtype and torch.equal(_bits(got), _bits(want)), "ReLU² differs from torch's bits"


def test_relu_squared_compiles_once() -> None:
    kernels = (moe_gate_scale._gate_scale_fwd_kernel, moe_gate_scale._gate_scale_bwd_kernel)
    device = torch.cuda.current_device()

    def run(rows: int) -> None:
        hidden = torch.randn(rows, 3712, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        moe_gate_scale.relu_squared(hidden).sum().backward()

    for kernel in kernels:
        kernel.device_caches.clear()
    run(16)
    warm = [len(kernel.device_caches[device][0]) for kernel in kernels]
    for rows in (1, 3, 17, 8192, 49152):
        run(rows)
    assert [len(kernel.device_caches[device][0]) for kernel in kernels] == warm, "a row count compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="moe_gate_scale", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for rows, width in SHAPES:
            for relu_squared in (False, True):
                record_check(
                    checks,
                    f"matches_fp64[{dtype}-{rows}x{width}-{'relu2' if relu_squared else 'identity'}]",
                    lambda: test_matches_fp64(dtype, tol, rows, width, relu_squared),
                )
    record_check(checks, "takes_row_strided_operands", test_takes_row_strided_operands)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    record_check(checks, "device_rows_skip_the_padding", test_device_rows_skip_the_padding)
    for dtype in (torch.bfloat16, torch.float32):
        for rows, width in ((49152, 3712), (37, 100), (0, 3712)):
            record_check(
                checks,
                f"relu_squared_has_torchs_bits[{dtype}-{rows}x{width}]",
                lambda: test_relu_squared_has_torchs_bits(dtype, rows, width),
            )
    record_check(checks, "relu_squared_compiles_once", test_relu_squared_compiles_once)
    return {"checks": checks}


if __name__ == "__main__":
    run()
