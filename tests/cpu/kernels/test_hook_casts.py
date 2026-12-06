#!/usr/bin/env python
"""The EP gradient hooks' Triton take (``halo/kernels/hook_casts.py``) against torch's casting copy and zero, bit for
bit, under Triton's interpreter in a fresh process, at sizes around the block."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "HOOK_CASTS_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.hook_casts import take_into
findings = []
generator = torch.Generator().manual_seed(0)
for n in (1, 4095, 4096, 10_000):
    grad = (torch.randn(n, generator=generator) * 1e-3).to(torch.bfloat16)
    kept, slot = grad.clone(), torch.empty(n)
    take_into(grad, slot)
    if not torch.equal(slot, kept.float()) or grad.count_nonzero():
        findings.append(f"take of {{n}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_the_fused_take_matches_torch():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
