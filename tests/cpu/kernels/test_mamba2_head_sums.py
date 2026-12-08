#!/usr/bin/env python
"""The Mamba-2 scan's per-head gradient sums (``_head_gradients`` in ``halo/kernels/mamba2_scan.py``) against torch's
CUDA sum order replayed in fp32, bit for bit, under Triton's interpreter in a fresh process: rows under and over the
split across warps, heads at four, two and sixteen warps' splits, parts summing to ``-0``, cancelling and of wide
range, without ``D`` and ``dt_bias``, and the rows past the split across blocks left to torch. In fp32: the interpreter's
casts are not the device's, whose bits the GPU test holds to torch's."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "HEAD_SUM_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.mamba2_scan import _head_gradients, _row_sum_split


def cuda_order_sum(parts, split):
    # Reduce.cuh at four outputs per thread: each warp's rows into four sums from +0 in turn, added in order, then the
    # warps halved pairwise.
    totals = []
    for warp in range(split):
        sums = [torch.zeros(parts.shape[1]) for _ in range(4)]
        for turn, row in enumerate(parts[warp::split]):
            sums[turn % 4] = sums[turn % 4] + row
        totals.append(((sums[0] + sums[1]) + sums[2]) + sums[3])
    while len(totals) > 1:
        totals = [totals[i] + totals[i + len(totals) // 2] for i in range(len(totals) // 2)]
    return totals[0]


def parts_of(rows, heads, generator):
    parts = torch.randn(rows, heads, generator=generator) * 10.0 ** torch.randint(-6, 7, (rows, heads), generator=generator)
    parts[::3, 0] = -0.0
    parts[:, 1] = -0.0
    half = rows // 2
    parts[half : 2 * half, 2] = -parts[:half, 2]
    return parts


findings = []
expected_splits = {{(64, 8): 1, (64, 127): 1, (64, 128): 8, (64, 2040): 8, (64, 2041): None, (128, 63): 1,
                    (128, 64): 4, (8, 255): 1, (8, 256): 64}}
for (heads, rows), split in expected_splits.items():
    if _row_sum_split(rows, heads) != split:
        findings.append(f"split of {{rows}} rows by {{heads}} heads: {{_row_sum_split(rows, heads)}}, not {{split}}")
generator = torch.Generator().manual_seed(0)
order_matters = False
for heads, rows_list in ((64, (1, 2, 7, 8, 9, 64, 127, 128, 200, 384, 2041)), (128, (63, 64, 200)), (8, (300,))):
    for rows in rows_list:
        da, dbias, dd = (parts_of(rows, heads, generator) for _ in range(3))
        parameter = torch.zeros(heads)
        got = _head_gradients(da[None], dd[None, :, None], dbias[None], parameter, parameter, parameter)
        for name, parts, value in (("dA", da, got[0]), ("dD", dd, got[1]), ("ddt_bias", dbias, got[2])):
            split = _row_sum_split(rows, heads)
            want = parts.sum(0) if split is None else cuda_order_sum(parts, split)
            if not torch.equal(value.view(torch.int32), want.view(torch.int32)):
                findings.append(f"{{name}} at {{rows}}x{{heads}}")
            order_matters |= not torch.equal(cuda_order_sum(parts, 1), parts.cumsum(0)[-1])
        bare = _head_gradients(da[None], None, dbias[None], torch.zeros(heads), None, None)
        if bare[1] is not None or bare[2] is not None:
            findings.append(f"a gradient without D or dt_bias at {{rows}}x{{heads}}")
if not order_matters:
    findings.append("no case where the order changes the sum")
print({_MARKER!r} + "|".join(findings))
"""


def test_the_head_sums_add_in_torchs_cuda_order():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
