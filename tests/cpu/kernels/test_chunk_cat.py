#!/usr/bin/env python
"""FSDP2's reduce-scatter copy-in as one Triton pass (``halo/kernels/chunk_cat.py``) against ``torch._chunk_cat``, bit
for bit, under Triton's interpreter in a fresh process: dim-0 lengths off the chunk count (zero-padded chunks), shorter
than it (whole chunks of zeros), 3-D gradients, offsets on and off the 16-byte grid, and the lists it hands back."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "CHUNK_CAT_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.chunk_cat import chunk_cat_into
findings = []
generator = torch.Generator().manual_seed(0)
cases = {{
    "padded": [(10, 3), (16, 8), (4,), (24, 5, 2), (5000,)],
    "aligned": [(64, 8), (16,), (8, 16)],
}}
for name, shapes in cases.items():
    for num_chunks in (8, 2):
        tensors = [torch.randn(shape, generator=generator).to(torch.bfloat16) for shape in shapes]
        want = torch.empty(num_chunks, sum(-(-t.size(0) // num_chunks) * (t.numel() // t.size(0)) for t in tensors))
        torch._chunk_cat(tensors, 0, num_chunks, out=want)
        got = torch.full_like(want, float("nan"))
        if not chunk_cat_into(tensors, num_chunks, got) or not torch.equal(got, want):
            findings.append(f"{{name}} into {{num_chunks}} chunks")
strided = torch.randn(8, 4).to(torch.bfloat16).t()
if chunk_cat_into([strided], 8, torch.empty(8, 4)):
    findings.append("took a non-contiguous gradient")
print({_MARKER!r} + "|".join(findings))
"""


def test_the_one_pass_copy_in_matches_torch_chunk_cat():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
