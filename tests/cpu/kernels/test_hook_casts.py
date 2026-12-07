#!/usr/bin/env python
"""The EP gradient hooks' Triton take and write-back (``halo/kernels/hook_casts.py``) against torch's casting copy and
zero, and its fp32 divide then casting copy, bit for bit, under Triton's interpreter in a fresh process, at sizes around
the block. The interpreter's fp32-to-bf16 cast does not round as CUDA's does, so the write-back takes bf16 values and a
power-of-two divisor, which round nowhere; tests/gpu/parallelism/ep/test_ep_grad_hook_buckets.py holds the rounding."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "HOOK_CASTS_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.hook_casts import take_into, write_back
findings = []
generator = torch.Generator().manual_seed(0)
for n in (1, 4095, 4096, 10_000):
    grad = (torch.randn(n, generator=generator) * 1e-3).to(torch.bfloat16)
    kept, slot = grad.clone(), torch.empty(n)
    take_into(grad, slot)
    if not torch.equal(slot, kept.float()) or grad.count_nonzero():
        findings.append(f"take of {{n}}")
    for divisor in (None, 8.0, 8):
        part = (torch.randn(n, generator=generator) * 1e-3).to(torch.bfloat16).float()
        want = (part if divisor is None else part / divisor).to(torch.bfloat16)
        write_back(part, grad, divisor)
        if not torch.equal(grad, want):
            findings.append(f"write-back of {{n}} by {{divisor}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_the_fused_take_matches_torch():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
