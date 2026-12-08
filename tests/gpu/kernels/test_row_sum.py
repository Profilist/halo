#!/usr/bin/env python
"""The row-sum kernel against torch's add, bit for bit with its gradients, over a row-strided term on either side or
both, 2-D and 3-D, in each floating dtype, and with a residual against torch's two adds; contiguous pairs, mismatched
shapes and unmerged rows left to torch; ``output_sum`` taking it for an EP combine's padded view and a block's residual;
one binary each across row counts."""

import functools

import torch

from halo.kernels import row_sum as row_sum_module
from halo.kernels.row_sum import row_sum, uses_row_sum, warm_row_sum
from halo.models.gradient_checkpointing import output_sum
from tests.common.harness import gpu_test_main, record_check

# (rows, width, padded width of the strided term), Lightning's combine at its widths, and a ragged small one.
SHAPES = ((49152, 2688, 2816), (37, 100, 128), (3, 2688, 3072))


def _padded_view(rows, width, padded, dtype, generator):
    return torch.randn(rows, padded, generator=generator, device="cuda").to(dtype)[:, :width]


def test_the_kernel_matches_torch(rows, width, padded, dtype, strided) -> None:
    generator = torch.Generator(device="cuda").manual_seed(rows + width)
    terms = [
        _padded_view(rows, width, padded, dtype, generator)
        if side in strided
        else torch.randn(rows, width, generator=generator, device="cuda").to(dtype)
        for side in ("first", "second")
    ]
    grad = torch.randn(rows, width, generator=generator, device="cuda").to(dtype)
    results = []
    for function in (row_sum, torch.add):
        leaves = [t.detach().clone().requires_grad_(True) if t.is_contiguous() else _leaf_view(t) for t in terms]
        out = function(*leaves)
        out.backward(grad)
        results.append([out.detach(), *(leaf.grad for leaf in leaves)])
    assert results[0][0].is_contiguous()
    for name, ours, theirs in zip(("sum", "dfirst", "dsecond"), *results, strict=True):
        assert torch.equal(ours, theirs), name


def _leaf_view(t: torch.Tensor) -> torch.Tensor:
    """A leaf keeping ``t``'s row stride."""
    base = t.detach().as_strided((t.shape[0], t.stride(0)), (t.stride(0), 1)).clone()
    return base[:, : t.shape[1]].requires_grad_(True)


def test_three_dimensional_views_merge_their_rows() -> None:
    generator = torch.Generator(device="cuda").manual_seed(1)
    routed = torch.randn(6 * 512, 2816, generator=generator, device="cuda").bfloat16()[:, :2688].view(6, 512, 2688)
    shared = torch.randn(6, 512, 2688, generator=generator, device="cuda").bfloat16()
    assert uses_row_sum(routed, shared)
    assert torch.equal(row_sum(routed, shared), routed + shared)


def test_what_torch_keeps() -> None:
    """Contiguous pairs, mismatched shapes or dtypes, a strided last axis and rows that do not merge stay on torch."""
    a = torch.randn(8, 2688, device="cuda").bfloat16()
    assert not uses_row_sum(a, a.clone())
    assert not uses_row_sum(a[:, :100], a[:4, :100])
    assert not uses_row_sum(a[:, :100], a[:, :100].float())
    assert not uses_row_sum(a[:, ::2], a[:, 1::2])
    unmerged = torch.randn(4, 3, 200, device="cuda").bfloat16()[:, :2, :100]
    assert not uses_row_sum(unmerged, unmerged.contiguous())
    assert uses_row_sum(a[:, :100], a[:, 100:200].contiguous()) == (torch.cuda.get_device_capability()[0] == 10)


def test_output_sum_takes_it_for_a_padded_view() -> None:
    generator = torch.Generator(device="cuda").manual_seed(2)
    routed = torch.randn(300, 2816, generator=generator, device="cuda").bfloat16()[:, :2688]
    shared = torch.randn(300, 2688, generator=generator, device="cuda").bfloat16()
    calls = []
    original = row_sum_module._RowSum.apply

    def counted(*args):
        calls.append(1)
        return original(*args)

    row_sum_module._RowSum.apply = counted
    try:
        out = output_sum(routed, shared)
    finally:
        row_sum_module._RowSum.apply = original
    assert torch.equal(out, routed + shared)
    assert calls == ([1] if torch.cuda.get_device_capability()[0] == 10 else [])


def test_a_residual_sums_as_torchs_two_adds(dtype) -> None:
    """``residual + (routed + shared)`` in one pass, an MoE block's three terms, against torch's adds with gradients."""
    generator = torch.Generator(device="cuda").manual_seed(3)
    rows, width, padded = 4099, 2688, 2816
    terms = [
        _padded_view(rows, width, padded, dtype, generator),
        torch.randn(rows, width, generator=generator, device="cuda").to(dtype),
        torch.randn(rows, width, generator=generator, device="cuda").to(dtype),
    ]
    grad = torch.randn(rows, width, generator=generator, device="cuda").to(dtype)
    results = []
    for function in (row_sum, lambda routed, shared, residual: residual + (routed + shared)):
        leaves = [t.detach().clone().requires_grad_(True) if t.is_contiguous() else _leaf_view(t) for t in terms]
        out = function(*leaves)
        out.backward(grad)
        results.append([out.detach(), *(leaf.grad for leaf in leaves)])
    assert uses_row_sum(*terms) == (torch.cuda.get_device_capability()[0] == 10)
    for name, ours, theirs in zip(("sum", "drouted", "dshared", "dresidual"), *results, strict=True):
        assert torch.equal(ours, theirs), name
    contiguous = [t.contiguous() for t in terms]
    assert uses_row_sum(*contiguous) == (torch.cuda.get_device_capability()[0] == 10)
    assert torch.equal(output_sum(contiguous[2], contiguous[0], contiguous[1]), results[1][0])


def test_the_warm_up_serves_every_row_count() -> None:
    """After the warm-up at the combine's widths, no row count compiles a binary."""
    kernel = row_sum_module._row_sum_kernel
    kernel.device_caches.clear()
    warm_row_sum(torch.device("cuda"), torch.bfloat16, 2688, 2816)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    assert warm == (2 if torch.cuda.get_device_capability()[0] == 10 else 0)
    for rows in (2, 3, 17, 4096, 49153):
        routed = torch.randn(rows, 2816, device="cuda").bfloat16()[:, :2688].requires_grad_(True)
        shared = torch.randn(rows, 2688, device="cuda").bfloat16().requires_grad_(True)
        residual = torch.randn(rows, 2688, device="cuda").bfloat16().requires_grad_(True)
        output_sum(routed, shared).sum().backward()
        output_sum(residual, routed, shared).sum().backward()
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm


@gpu_test_main(exact_world_size=1, prefix="row_sum")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for rows, width, padded in SHAPES:
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for strided in (("first",), ("second",), ("first", "second")):
                record_check(
                    checks,
                    f"the_kernel_matches_torch[{rows}x{width}-{padded}-{dtype}-{'+'.join(strided)}]",
                    functools.partial(test_the_kernel_matches_torch, rows, width, padded, dtype, strided),
                )
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        record_check(
            checks,
            f"a_residual_sums_as_torchs_two_adds[{dtype}]",
            functools.partial(test_a_residual_sums_as_torchs_two_adds, dtype),
        )
    record_check(checks, "three_dimensional_views_merge_their_rows", test_three_dimensional_views_merge_their_rows)
    record_check(checks, "what_torch_keeps", test_what_torch_keeps)
    record_check(checks, "output_sum_takes_it_for_a_padded_view", test_output_sum_takes_it_for_a_padded_view)
    record_check(checks, "the_warm_up_serves_every_row_count", test_the_warm_up_serves_every_row_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
