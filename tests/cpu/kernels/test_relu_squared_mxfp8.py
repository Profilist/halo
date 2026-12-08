#!/usr/bin/env python
"""relu² squared in an MXFP8 row quantize (``quantize_relu_squared_rows``) against the relu² kernel then
``quantize_rows``, bit for bit under Triton's interpreter in a fresh process: the bf16 activation, the e4m3 rows and
every scale word, on rows off the program and atom tiles, K tails, all-zero, negative, NaN, infinite, underflowing and
overflowing blocks, with and without the activation written; ``relu_squared_grad`` against the relu² kernel's backward.
Then ``relu_squared_mxfp8_linear`` against the relu² kernel then ``mxfp8_linear``: the same operands handed to every
block-scaled GEMM (a recording stand-in for cuBLASLt's, which needs a GPU), the same output and gradients, and no
activation written where autograd records nothing."""

import pytest

from tests.common.repo import probe_findings

# mul_rn's PTX replaced by the interpreter's IEEE fp32 product, and every scale buffer filled with 0xFF (e8m0's NaN),
# which no quantize writes: two buffers compare whole, the bytes a writer misses alike.
_INTERPRETER_SETUP = """
@triton.jit
def _product(a, b):
    return a * b


def _filled_scale_buffer(lead, tiles, k, device):
    shape = (lead, tiles, -(-k // 128), 32, 4, 4)
    return torch.full(shape, 0xFF, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)


blocked_mxfp8.mul_rn = _product
blocked_mxfp8._scale_buffer = _filled_scale_buffer
"""
_KERNEL_MARKER = "RELU_SQUARED_ROWS_MISMATCHES:"
_KERNEL_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
import triton.language as tl  # noqa: F401 (the interpreter runs a jit function only beside triton.language)
from halo.kernels.lowp import blocked_mxfp8
from halo.kernels.lowp.blocked_mxfp8 import quantize_relu_squared_rows, quantize_rows
from halo.kernels.moe_gate_scale import relu_squared, relu_squared_grad
{_INTERPRETER_SETUP}
findings = []
generator = torch.Generator().manual_seed(0)


def same_bytes(got, want):
    return torch.equal(got.view(torch.uint8).flatten(), want.view(torch.uint8).flatten())


def rows_with_specials(rows, width):
    x = torch.randn(rows, width, generator=generator) * 3
    x[0, :32] = 0.0
    x[0, 32 : min(64, width)] = -torch.rand(min(64, width) - 32, generator=generator) if width > 32 else 0.0
    if rows > 1:
        x[1, 3], x[1, 7], x[1, 9] = float("nan"), float("inf"), -float("inf")
    if rows > 2 and width >= 96:
        x[2, 32:64] = 1e-25
        x[2, 64:96] = 3e19
    return x.to(torch.bfloat16)


for rows, width in ((1, 32), (3, 96), (64, 128), (130, 160), (257, 3712)):
    x = rows_with_specials(rows, width)
    act, q, scales = quantize_relu_squared_rows(x)
    want_act = relu_squared(x)
    want_q, want_scales = quantize_rows(want_act)
    if not torch.equal(act.view(torch.int16), want_act.view(torch.int16)):
        findings.append(f"activation {{rows}}x{{width}}")
    if not torch.equal(q.view(torch.uint8), want_q.view(torch.uint8)):
        findings.append(f"rows {{rows}}x{{width}}")
    if not same_bytes(scales, want_scales):
        findings.append(f"scales {{rows}}x{{width}}")
    bare, q_bare, scales_bare = quantize_relu_squared_rows(x, activated=False)
    if bare is not None or not torch.equal(q_bare.view(torch.uint8), q.view(torch.uint8)):
        findings.append(f"rows without the activation {{rows}}x{{width}}")
    if not same_bytes(scales_bare, scales):
        findings.append(f"scales without the activation {{rows}}x{{width}}")
    leaf = x.clone().requires_grad_(True)
    grad = torch.randn(rows, width, generator=generator).to(torch.bfloat16)
    (want_grad,) = torch.autograd.grad(relu_squared(leaf), leaf, grad)
    if not torch.equal(relu_squared_grad(x, grad).view(torch.int16), want_grad.view(torch.int16)):
        findings.append(f"gradient {{rows}}x{{width}}")
try:
    quantize_relu_squared_rows(torch.zeros(4, 48, dtype=torch.bfloat16))
    findings.append("took a width off whole MX blocks")
except ValueError:
    pass
print({_KERNEL_MARKER!r} + "|".join(findings))
"""

_LINEAR_MARKER = "RELU_SQUARED_LINEAR_MISMATCHES:"
_LINEAR_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
import triton.language as tl  # noqa: F401 (the interpreter runs a jit function only beside triton.language)
from halo.kernels.lowp import blocked_mxfp8, mxfp8_linear
from halo.kernels.moe_gate_scale import relu_squared
{_INTERPRETER_SETUP}
findings = []
calls = []


def recording_scaled_mm(a, b, scale_a, scale_b, out_dtype=None, out=None):
    # Every operand byte, and a product of the e4m3 values a deterministic function of them.
    calls.append(tuple(t.view(torch.uint8).clone() for t in (a, b, scale_a, scale_b)))
    product = (a.float() @ b.float()).to(out_dtype)
    return product if out is None else out.copy_(product)


torch._scaled_mm = recording_scaled_mm
activated_flags = []
stock_quantize = mxfp8_linear.quantize_relu_squared_rows


def spied_quantize(x, *, activated=True):
    activated_flags.append(activated)
    return stock_quantize(x, activated=activated)


mxfp8_linear.quantize_relu_squared_rows = spied_quantize
generator = torch.Generator().manual_seed(0)
hidden = torch.randn(2, 128, 256, generator=generator).to(torch.bfloat16)
weight = (torch.randn(128, 256, generator=generator) / 16).to(torch.bfloat16)
grad = torch.randn(2, 128, 128, generator=generator).to(torch.bfloat16)


def step(fused, weight_grad=True):
    calls.clear()
    h = hidden.clone().requires_grad_(True)
    w = weight.clone().requires_grad_(weight_grad)
    if fused:
        out = mxfp8_linear.relu_squared_mxfp8_linear(h, w)
    else:
        out = mxfp8_linear.mxfp8_linear(relu_squared(h.reshape(-1, 256)).view(h.shape), w)
    inputs = (h, w) if weight_grad else (h,)
    grads = torch.autograd.grad(out, inputs, grad)
    return out.detach(), grads, list(calls)


for weight_grad in (True, False):
    want, want_grads, want_calls = step(False, weight_grad)
    got, got_grads, got_calls = step(True, weight_grad)
    tag = "with" if weight_grad else "without"
    if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
        findings.append(f"output {{tag}} the weight's gradient")
    for index, (g, w) in enumerate(zip(got_grads, want_grads, strict=True)):
        if not torch.equal(g.view(torch.int16), w.view(torch.int16)):
            findings.append(f"gradient {{index}} {{tag}} the weight's gradient")
    if len(got_calls) != 2 or len(want_calls) != 2:
        findings.append(f"GEMM calls {{len(got_calls)}} vs {{len(want_calls)}} {{tag}} the weight's gradient")
    for index, (g, w) in enumerate(zip(got_calls, want_calls)):
        if not all(torch.equal(x, y) for x, y in zip(g, w, strict=True)):
            findings.append(f"operands of GEMM {{index}} {{tag}} the weight's gradient")
activated_flags.clear()
with torch.no_grad():
    bare = mxfp8_linear.relu_squared_mxfp8_linear(hidden, weight)
if activated_flags != [False]:
    findings.append(f"no-grad call wrote the activation: {{activated_flags}}")
if not torch.equal(bare.view(torch.int16), want.view(torch.int16)):
    findings.append("no-grad output")
print({_LINEAR_MARKER!r} + "|".join(findings))
"""


def test_relu_squared_in_the_row_quantize_matches_relu_squared_then_the_quantize():
    assert probe_findings(_KERNEL_PROBE, _KERNEL_MARKER) == []


def test_the_relu_squared_product_matches_relu_squared_then_the_mxfp8_linear():
    assert probe_findings(_LINEAR_PROBE, _LINEAR_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
