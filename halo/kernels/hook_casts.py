"""The EP gradient hooks' take and write-back as one Triton pass each: a bf16 gradient upcast into an fp32 bucket and
zeroed, and the reduced fp32 slice divided and rounded back into it. Torch's casting copies run unvectorized, at a
fraction of the bandwidth; the bits are the same either way."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 4096


# ``n`` specializes on 16-divisibility (every hooked Lightning gradient), so the masked accesses vectorize.
@triton.jit
def _take_kernel(grad_ptr, slot_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    grad = tl.load(grad_ptr + offsets, mask=mask)
    tl.store(slot_ptr + offsets, grad.to(tl.float32), mask=mask)
    tl.store(grad_ptr + offsets, tl.zeros_like(grad), mask=mask)


@triton.jit
def _write_back_kernel(part_ptr, grad_ptr, n, divisor, BLOCK: tl.constexpr, HAS_DIVISOR: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    value = tl.load(part_ptr + offsets, mask=mask)
    if HAS_DIVISOR:
        # Torch's CUDA divide by a host scalar multiplies by the fp32 reciprocal, taken with IEEE division (Triton's
        # fp32 ``/`` is approximate).
        value = value * tl.math.div_rn(1.0, divisor)
    tl.store(grad_ptr + offsets, value.to(grad_ptr.dtype.element_ty), mask=mask)


def take_into(grad: torch.Tensor, slot: torch.Tensor) -> None:
    """``slot[:] = grad`` in fp32, then ``grad.zero_()``; both contiguous, ``slot`` fp32 of ``grad``'s size."""
    _take_kernel[(triton.cdiv(grad.numel(), _BLOCK),)](grad, slot, grad.numel(), BLOCK=_BLOCK)


def write_back(part: torch.Tensor, grad: torch.Tensor, divisor: float | None) -> None:
    """``grad.copy_(part.div_(divisor))`` (``part`` where ``divisor`` is None) with torch's bits on CUDA, without
    writing the quotient; both contiguous, ``part`` fp32 of ``grad``'s size."""
    n = grad.numel()
    # A float either way: an int divisor (an EP group size) would compile an int32 argument the IEEE division refuses.
    scalar = 1.0 if divisor is None else float(divisor)
    _write_back_kernel[(triton.cdiv(n, _BLOCK),)](part, grad, n, scalar, BLOCK=_BLOCK, HAS_DIVISOR=divisor is not None)


def warm_hook_casts(device: torch.device) -> None:
    """Compile the take and the write-back for 16-divisible and other sizes, with and without a divisor, so no
    backward compiles them."""
    for n in (_BLOCK, _BLOCK - 1):
        grad = torch.zeros(n, device=device, dtype=torch.bfloat16)
        slot = torch.empty(n, device=device)
        take_into(grad, slot)
        for divisor in (None, 2.0):
            write_back(slot, grad, divisor)
