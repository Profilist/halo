#!/usr/bin/env python
"""Fused MoE permute/unpermute kernels match an fp64 ``index_add_`` reference, forward and backward.

Kernels walk sentinel-padded ``inv_map`` instead of materializing ``[recv_N, top_k, H]``, so cases cover sentinel
slots, token-less rows and empty dispatch.
"""

from unittest.mock import patch

import torch

from halo.kernels import moe_permute
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map, gather_reduce_rows
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err

DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))
# A bf16 result accumulated in fp32 is the exact result rounded once; rounding a partial sum to bf16 lands 1.4x-1.7x
# that floor at dense routings.
BF16_FLOOR_RATIO_MAX = 1.1
# (tokens, top_k, hidden, fraction of the top_k slots that hold a row)
ROUTINGS = ((517, 8, 2816, 0.5), (64, 4, 100, 1.0), (33, 8, 1025, 0.1))
# (tokens, top_k, hidden, fraction): one, two and three column blocks of the row gather, and its widest row.
ROW_GATHER_ROUTINGS = ((700, 6, 2688, 0.22), (129, 8, 1100, 0.5), (65, 4, 300, 1.0), (40, 6, 3072, 0.3))


def _routing(n_tokens: int, top_k: int, n_sorted: int, generator: torch.Generator):
    slots = torch.arange(n_tokens, device="cuda").repeat_interleave(top_k)
    token_idx = slots[torch.randperm(slots.numel(), generator=generator, device="cuda")[:n_sorted]]
    return token_idx, build_inv_map(token_idx, n_tokens, top_k)


def _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol):
    out = MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)
    out.backward(grad)
    ref_out = expert_out.detach().double().requires_grad_(True)
    ref_w = weights.detach().double().requires_grad_(True)
    expected = torch.zeros(n_tokens, expert_out.shape[1], dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, ref_out * ref_w.unsqueeze(-1))
    expected.backward(grad.double())
    for got, want in ((out, expected.detach()), (expert_out.grad, ref_out.grad), (weights.grad, ref_w.grad)):
        assert max_abs_rel_err(got, want) < tol
        if got.dtype == torch.bfloat16:
            floor = fro_rel_err(want.to(torch.bfloat16), want)
            assert fro_rel_err(got, want) <= BF16_FLOOR_RATIO_MAX * floor, (fro_rel_err(got, want), floor)


def test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill):
    generator = torch.Generator(device="cuda").manual_seed(n_tokens)
    n_sorted = int(n_tokens * top_k * fill)
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol)


def test_weighted_unpermute_takes_strided_inputs():
    """The backward kernel indexes saved tensors with unit strides, so it needs contiguous copies, and reads the
    incoming gradient at its own row stride."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    n_tokens, top_k, hidden = 257, 8, 704
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    wide_out = torch.randn(n_sorted, 2 * hidden, generator=generator, device="cuda").requires_grad_(True)
    wide_w = torch.rand(n_sorted, 2, generator=generator, device="cuda").requires_grad_(True)
    expert_out, weights = wide_out[:, :hidden], wide_w[:, 0]
    expert_out.retain_grad()
    weights.retain_grad()
    assert not expert_out.is_contiguous() and not weights.is_contiguous()
    grad = torch.randn(n_tokens, hidden + 64, generator=generator, device="cuda")[:, :hidden]
    assert grad.stride() == (hidden + 64, 1)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, 1e-5)


def test_one_backward_compile_serves_every_gradient_row_stride():
    """Training hands the backward a row-strided view of the padded transport buffer; a new binary would compile inside
    the dispatch-combine span."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)
    token_idx, inv_map = _routing(64, 2, 128, generator)

    def run(row_stride: int) -> None:
        expert_out = torch.randn(128, 360, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weights = torch.rand(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn(64, row_stride, device="cuda", dtype=torch.bfloat16)[:, :360]
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map).backward(grad)

    kernel.device_caches.clear()
    run(360)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for row_stride in (384, 361, 3072):
        run(row_stride)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row stride compiled a new binary"


def test_gather_reduce_sums_only_real_rows():
    src = torch.arange(1, 7, device="cuda", dtype=torch.float32).unsqueeze(-1).expand(6, 3).contiguous()
    inv_map = torch.tensor([[0, 3], [5, 6], [6, 6]], device="cuda")  # 6 == len(src): sentinel.
    out = gather_reduce_rows(src, inv_map)
    torch.testing.assert_close(out[:, 0], torch.tensor([1.0 + 4.0, 6.0, 0.0], device="cuda"))


def test_gather_reduce_takes_a_strided_weight():
    """The kernel indexes the weight with a unit stride, so a strided weight must reach it as a contiguous copy."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    n_tokens, top_k, hidden = 65, 4, 300
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    src = torch.randn(n_sorted, hidden, generator=generator, device="cuda")
    weight = torch.rand(n_sorted, 3, generator=generator, device="cuda")[:, 1]
    assert not weight.is_contiguous()
    expected = torch.zeros(n_tokens, hidden, dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, src.double() * weight.double().unsqueeze(-1))
    assert max_abs_rel_err(gather_reduce_rows(src, inv_map, weight), expected) < 1e-5


def _both_gathers(src, inv_map, weight=None, out_width=None):
    """The row gather's result and the column-block gather's, each forced."""
    results = []
    for row in (True, False):
        with patch.object(moe_permute, "_uses_row_gather", lambda device, width, row=row: row):
            results.append(gather_reduce_rows(src, inv_map, weight, out_width=out_width))
    return results


def test_row_gather_matches_column_gather(src_dtype, weight_dtype, n_tokens, top_k, hidden, fill):
    """Both kernels sum a row's slots in slot order in fp32, so their results agree bit for bit, weighted or not,
    including a row whose live slots are not packed at the front."""
    generator = torch.Generator(device="cuda").manual_seed(n_tokens + hidden)
    n_sorted = max(1, int(n_tokens * top_k * fill))
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    if top_k >= 4:
        inv_map[0] = torch.tensor([n_sorted, 1, n_sorted, 3] + [n_sorted] * (top_k - 4), device="cuda")
    src = torch.randn(n_sorted, hidden, generator=generator, device="cuda").to(src_dtype)
    weight = (
        None if weight_dtype is None else torch.rand(n_sorted, generator=generator, device="cuda").to(weight_dtype)
    )
    row, column = _both_gathers(src, inv_map, weight)
    assert torch.equal(row, column)
    expected = torch.zeros(n_tokens, hidden, dtype=torch.float64, device="cuda")
    scale = 1.0 if weight is None else weight.double().unsqueeze(-1)
    nonzero = inv_map[inv_map < n_sorted]
    rows = torch.arange(n_tokens, device="cuda").unsqueeze(1).expand_as(inv_map)[inv_map < n_sorted]
    expected = expected.index_add(0, rows, (src.double() * scale)[nonzero])
    assert max_abs_rel_err(row, expected) < (1e-5 if src_dtype == torch.float32 else 1e-2)


def test_out_width_lays_rows_at_the_wire_width(device):
    """With ``out_width`` the rows sit at that stride, zero past the source width, under a view of the source width
    equal to the unpadded result; on CUDA both kernels write them."""
    generator = torch.Generator(device=device).manual_seed(3)
    n_tokens, top_k, hidden, wire = 97, 6, 2688, 2816
    token_idx = torch.arange(n_tokens, device=device).repeat_interleave(top_k)[::3]
    inv_map = build_inv_map(token_idx, n_tokens, top_k)
    src = torch.randn(token_idx.numel(), hidden, generator=generator, device=device).to(torch.bfloat16)
    weight = torch.rand(token_idx.numel(), generator=generator, device=device)
    plain = gather_reduce_rows(src, inv_map, weight)
    results = (
        _both_gathers(src, inv_map, weight, wire)
        if device == "cuda"
        else [gather_reduce_rows(src, inv_map, weight, out_width=wire)]
    )
    for out in results:
        assert out.shape == (n_tokens, hidden) and out.stride() == (wire, 1)
        assert torch.equal(out, plain)
        laid = out.as_strided((n_tokens, wire), (wire, 1))
        assert not laid[:, hidden:].any()


def test_row_gather_compiles_once_for_every_row_count_and_direction():
    """The receive changes every step and the backward gathers unweighted: neither may select a new binary."""
    kernel = moe_permute._gather_row_reduce_kernel
    generator = torch.Generator(device="cuda").manual_seed(4)

    def run(n_tokens: int, weighted: bool) -> None:
        token_idx, inv_map = _routing(n_tokens, 6, n_tokens * 2, generator)
        src = torch.randn(n_tokens * 2, 2688, device="cuda", dtype=torch.bfloat16)
        weight = torch.rand(n_tokens * 2, device="cuda", dtype=torch.bfloat16) if weighted else None
        with patch.object(moe_permute, "_uses_row_gather", lambda device, width: True):
            gather_reduce_rows(src, inv_map, weight, out_width=2816)

    kernel.device_caches.clear()
    run(8, True)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for n_tokens, weighted in ((1, False), (3, True), (17, False), (513, True), (2048, False)):
        run(n_tokens, weighted)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a receive compiled a new binary"


def test_empty_dispatch():
    inv_map = torch.zeros(0, 8, dtype=torch.long, device="cuda")
    out = MoEWeightedUnpermute.apply(
        torch.zeros(0, 16, device="cuda"),
        torch.zeros(0, device="cuda"),
        torch.zeros(0, dtype=torch.long, device="cuda"),
        inv_map,
    )
    assert out.shape == (0, 16)


def test_weights_needing_no_grad_keep_no_expert_outputs(dtype):
    """The backward neither keeps nor reads expert outputs, writes the same gradient bit for bit, and runs the
    weight-gradient case's binary."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(1)
    n_tokens, top_k, hidden = 129, 8, 1100
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    runs = {}
    for weights_need_grad in (True, False):
        eo, w = expert_out.clone().requires_grad_(True), weights.clone().requires_grad_(weights_need_grad)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = MoEWeightedUnpermute.apply(eo, w, token_idx, inv_map)
        out.backward(grad)
        runs[weights_need_grad] = (sum(t.numel() * t.element_size() for t in saved), eo.grad)
        if weights_need_grad:
            compiled = len(kernel.device_caches[torch.cuda.current_device()][0])
    (full_bytes, full_grad), (saved_bytes, expert_grad) = runs[True], runs[False]
    assert saved_bytes == full_bytes - expert_out.numel() * expert_out.element_size()
    assert torch.equal(expert_grad, full_grad)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == compiled, (
        "the frozen-weight backward compiled a binary of its own"
    )


def test_one_compile_serves_every_row_count():
    """The sorted-row count changes every step; its class (1, a multiple of 16, neither) must not select a new
    binary of the gather this GPU takes."""
    takes_row = moe_permute._uses_row_gather(torch.device("cuda"), 256)
    kernel = moe_permute._gather_row_reduce_kernel if takes_row else moe_permute._gather_reduce_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)

    def run(n_tokens: int) -> None:
        token_idx, inv_map = _routing(n_tokens, 2, n_tokens * 2, generator)
        expert_out = torch.randn(n_tokens * 2, 256, device="cuda", dtype=torch.bfloat16)
        weights = torch.rand(n_tokens * 2, device="cuda", dtype=torch.bfloat16)
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)

    kernel.device_caches.clear()  # Start from an empty cache, whatever earlier checks compiled.
    run(8)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for n_tokens in (1, 3, 17, 24, 513):
        run(n_tokens)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row count compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="moe_permute", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for n_tokens, top_k, hidden, fill in ROUTINGS:
            record_check(
                checks,
                f"weighted_unpermute_matches_index_add[{dtype}-{n_tokens}x{top_k}x{hidden}]",
                lambda: test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill),
            )
    record_check(checks, "weighted_unpermute_takes_strided_inputs", test_weighted_unpermute_takes_strided_inputs)
    for dtype, _ in DTYPE_TOLS:
        record_check(
            checks,
            f"weights_needing_no_grad_keep_no_expert_outputs[{dtype}]",
            lambda: test_weights_needing_no_grad_keep_no_expert_outputs(dtype),
        )
    record_check(checks, "gather_reduce_sums_only_real_rows", test_gather_reduce_sums_only_real_rows)
    record_check(checks, "gather_reduce_takes_a_strided_weight", test_gather_reduce_takes_a_strided_weight)
    for src_dtype in (torch.float32, torch.bfloat16):
        for weight_dtype in (None, torch.float32, torch.bfloat16):
            for n_tokens, top_k, hidden, fill in ROW_GATHER_ROUTINGS:
                record_check(
                    checks,
                    f"row_gather_matches_column_gather[{src_dtype}-{weight_dtype}-{n_tokens}x{top_k}x{hidden}]",
                    lambda: test_row_gather_matches_column_gather(
                        src_dtype, weight_dtype, n_tokens, top_k, hidden, fill
                    ),
                )
    for device in ("cuda", "cpu"):
        record_check(
            checks, f"out_width_lays_rows_at_the_wire_width[{device}]",
            lambda: test_out_width_lays_rows_at_the_wire_width(device),
        )  # fmt: skip
    record_check(
        checks,
        "row_gather_compiles_once_for_every_row_count_and_direction",
        test_row_gather_compiles_once_for_every_row_count_and_direction,
    )
    record_check(checks, "empty_dispatch", test_empty_dispatch)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    record_check(
        checks,
        "one_backward_compile_serves_every_gradient_row_stride",
        test_one_backward_compile_serves_every_gradient_row_stride,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
