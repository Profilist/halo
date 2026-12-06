#!/usr/bin/env python
"""The clip's multi-tensor sum of squares (``adamw_bf16.sum_of_squares``) under Triton's interpreter in a fresh process:
within fp32 rounding of a float64 reference over bf16 and fp32 tensors (empty ones, ones spanning several programs, and
more tensors than one launch takes), and the same bits on a second call."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "SUM_OF_SQUARES_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.optimizers import adamw_bf16
adamw_bf16._MAX_TENSORS_PER_LAUNCH = 4
adamw_bf16._BLOCKS_PER_PROGRAM = 2
findings = []
generator = torch.Generator().manual_seed(0)
for dtype in (torch.bfloat16, torch.float32):
    sizes = (0, 1, 1000, 2049, 5000, 3, 0, 4097)
    tensors = [torch.randn(n, generator=generator).to(dtype) for n in sizes]
    got = adamw_bf16.sum_of_squares(tensors)
    want = sum(float(t.double().pow(2).sum()) for t in tensors)
    if abs(float(got) - want) > 1e-5 * want:
        findings.append(f"{{dtype}}: {{float(got)}} against {{want}}")
    if not torch.equal(got, adamw_bf16.sum_of_squares(tensors)):
        findings.append(f"{{dtype}}: a second call differs")
print({_MARKER!r} + "|".join(findings))
"""


def test_the_sum_of_squares_matches_a_float64_sum_and_repeats():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
