#!/usr/bin/env python
"""``pad_rows`` writes each row followed by zeros up to the wire width, bit for bit what the strided ATen copy writes,
on contiguous and row-strided inputs, every row count served by one compiled binary."""

import torch

from halo.kernels import row_pad
from halo.kernels.row_pad import pad_rows
from tests.common.harness import gpu_test_main, record_check

# (width, padded): Lightning's 2688 and GptOss's 2880 on DeepEP's 256-aligned wire, and a width under one block.
WIDTHS = ((2688, 2816), (2880, 3072), (100, 256))
ROW_COUNTS = (0, 1, 17, 4580)
DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _reference(t: torch.Tensor, padded: int) -> torch.Tensor:
    return torch.cat([t, t.new_zeros((*t.shape[:-1], padded - t.shape[-1]))], dim=-1)


def test_matches_the_padded_copy(dtype, rows, width, padded) -> None:
    generator = torch.Generator(device="cuda").manual_seed(rows * width)
    # NaN in the source would pass torch.equal only where it lands; the wire never carries one.
    t = torch.randn(rows, width, generator=generator, device="cuda").to(dtype)
    out = pad_rows(t, padded)
    assert out.shape == (rows, padded) and out.is_contiguous() and out.dtype == dtype
    assert torch.equal(out, _reference(t, padded))


def test_takes_row_strided_and_batched_inputs() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    wide = torch.randn(513, 3000, generator=generator, device="cuda").to(torch.bfloat16)
    assert torch.equal(pad_rows(wide[:, :2688], 2816), _reference(wide[:, :2688], 2816))
    batched = torch.randn(3, 7, 2688, generator=generator, device="cuda").to(torch.bfloat16)
    assert torch.equal(pad_rows(batched, 2816), _reference(batched, 2816))


def test_one_compile_serves_every_row_count() -> None:
    kernel = row_pad._pad_rows_kernel
    device = torch.cuda.current_device()
    kernel.device_caches.clear()
    pad_rows(torch.zeros(16, 2688, device="cuda", dtype=torch.bfloat16), 2816)
    warm = len(kernel.device_caches[device][0])
    for rows in (1, 3, 17, 24, 36693):
        pad_rows(torch.zeros(rows, 2688, device="cuda", dtype=torch.bfloat16), 2816)
    assert len(kernel.device_caches[device][0]) == warm, "a row count compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="row_pad", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        for rows in ROW_COUNTS:
            for width, padded in WIDTHS:
                record_check(
                    checks,
                    f"matches_the_padded_copy[{dtype}-{rows}x{width}->{padded}]",
                    lambda: test_matches_the_padded_copy(dtype, rows, width, padded),
                )
    record_check(checks, "takes_row_strided_and_batched_inputs", test_takes_row_strided_and_batched_inputs)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
