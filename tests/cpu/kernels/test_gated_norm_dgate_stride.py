#!/usr/bin/env python
"""The gated RMS norm's backward (``halo/kernels/gated_rms_norm.py``) under Triton's interpreter in a fresh process: a
gate that is the leading columns of wider rows takes its gradient at their stride, in fresh rows the mixer may take
whole, with the bits the contiguous gradient has; a contiguous gate's gradient stays contiguous."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "GATED_NORM_DGATE_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import halo.kernels.gated_rms_norm as norm
findings = []
generator = torch.Generator().manual_seed(0)
batch, length, hidden, width, group = 2, 5, 64, 96, 32
x = torch.randn(batch, length, hidden, generator=generator).to(torch.bfloat16)
projected = torch.randn(batch, length, width, generator=generator).to(torch.bfloat16)
weight = torch.randn(hidden, generator=generator).to(torch.bfloat16)
dout = torch.randn(batch, length, hidden, generator=generator).to(torch.bfloat16)
grads = {{}}
for strided in (False, True):
    norm.DGATE_AT_GATE_STRIDE = strided
    for name, gate in (("wide", projected[..., :hidden]), ("contiguous", projected[..., :hidden].contiguous())):
        leaves = [x.clone().requires_grad_(), gate.detach().requires_grad_(), weight.clone().requires_grad_()]
        gate_in = leaves[1] if name == "contiguous" else projected.clone().requires_grad_()[..., :hidden]
        out = norm._GatedRMSNorm.apply(leaves[0], gate_in, leaves[2], 1e-5, group, torch.bfloat16)
        dx, dgate, dweight = torch.autograd.grad(out, (leaves[0], gate_in, leaves[2]), dout)
        wide_rows = strided and name == "wide"
        if dgate.stride() != (gate_in.stride() if wide_rows else (length * hidden, hidden, 1)):
            findings.append(f"{{name}} gate's gradient strided {{dgate.stride()}} with the knob {{strided}}")
        if norm.is_dgate_in_own_rows(dgate) != wide_rows:
            findings.append(f"{{name}} gate's gradient marked {{not wide_rows}} with the knob {{strided}}")
        grads[strided, name] = (dx, dgate.contiguous(), dweight)
for key, values in grads.items():
    if not all(torch.equal(a, b) for a, b in zip(values, grads[False, "contiguous"])):
        findings.append(f"gradients of {{key}} differ")
print({_MARKER!r} + "|".join(findings))
"""


def test_a_wide_gate_takes_its_gradient_at_its_stride():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
