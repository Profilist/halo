"""The EP gradient hooks' take as one Triton pass: a bf16 gradient upcast into an fp32 bucket and zeroed. Torch's
bf16-to-fp32 copy runs its unvectorized casting kernel, at a fraction of the bandwidth; the upcast is exact either way."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 4096


@triton.jit(do_not_specialize=["n"])
def _take_kernel(grad_ptr, slot_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    grad = tl.load(grad_ptr + offsets, mask=mask)
    tl.store(slot_ptr + offsets, grad.to(tl.float32), mask=mask)
    tl.store(grad_ptr + offsets, tl.zeros_like(grad), mask=mask)


def take_into(grad: torch.Tensor, slot: torch.Tensor) -> None:
    """``slot[:] = grad`` in fp32, then ``grad.zero_()``; both contiguous, ``slot`` fp32 of ``grad``'s size."""
    _take_kernel[(triton.cdiv(grad.numel(), _BLOCK),)](grad, slot, grad.numel(), BLOCK=_BLOCK)
