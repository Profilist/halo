"""A block's output sum handed unwritten to the next block, whose norm writes it while norming it in one pass, so the
sum is never read back (``HALO_FUSED_ADD_NORM``). The handing block returns an unwritten tensor carrying the sum's
backward and records its terms here; the next block takes them, or writes the sum first where it cannot fuse."""

from __future__ import annotations

import threading
from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.residual_rms_norm import supports_add_residual_rms_norm


class _Pending(NamedTuple):
    out: torch.Tensor
    terms: tuple[torch.Tensor, ...]


class _Target(threading.local):
    residual: torch.Tensor | None = None
    weight: torch.Tensor | None = None


# Unwritten sums waiting on the next block, by address; the block about to hand its sum over (its residual and the
# next block's norm weight), read once by ``output_sum`` and cleared as the next block starts.
_pending: dict[int, _Pending] = {}
_target = _Target()


def uses_fused_add_norm() -> bool:
    return env_flag("HALO_FUSED_ADD_NORM", False)


class _UnwrittenSum(torch.autograd.Function):
    """The sum's backward under an unwritten tensor standing in for it."""

    @staticmethod
    def forward(ctx, *terms):
        ctx.terms = len(terms)
        return torch.empty_like(terms[0], memory_format=torch.contiguous_format)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return (grad,) * ctx.terms


def hand_over(residual: torch.Tensor, weight: torch.Tensor) -> None:
    """The ``output_sum`` whose first term is ``residual`` hands its sum to the norm whose weight is ``weight``, until
    the next block starts."""
    _target.residual, _target.weight = residual, weight


def hand_off(first: torch.Tensor, terms: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
    """The unwritten sum of ``terms`` where :func:`hand_over` named ``first`` and the next block's fused norm takes
    them, else None (the caller sums)."""
    if _target.residual is not first:
        return None
    weight = _target.weight
    _target.residual = _target.weight = None
    if not supports_add_residual_rms_norm(terms, weight):
        return None
    out = _UnwrittenSum.apply(*terms)
    _pending[out.data_ptr()] = _Pending(out, tuple(t.detach() for t in terms))
    return out


def write_sum(out: torch.Tensor, terms: tuple[torch.Tensor, ...]) -> None:
    """Write ``terms``' sum into ``out`` with ``output_sum``'s bits (each add in fp32, rounded once), leaving its
    version alone: the tensor always stood for that value, so a checkpoint that saved it must not see a change."""
    with torch.no_grad():
        inner = terms[1] if len(terms) == 2 else terms[1] + terms[2]
        torch.add(terms[0], inner, out=out.data)


def take_unwritten_sum(hidden: torch.Tensor, *, first_block: bool) -> tuple[torch.Tensor, ...] | None:
    """The terms of the unwritten sum ``hidden`` is (or views whole), now the caller's to write; any other waiting sum
    is written. Past the first block such a leftover was handed over and read unwritten on the way, which raises; at
    the first block it is a forward's that raised midway."""
    _target.residual = _target.weight = None
    if not _pending:
        return None
    entry = _pending.pop(hidden.data_ptr(), None)
    if entry is not None and not (hidden.is_contiguous() and hidden.shape == entry.out.shape):
        _pending[hidden.data_ptr()], entry = entry, None
    leftovers = list(_pending.values())
    _pending.clear()
    for left in leftovers:
        write_sum(left.out, left.terms)
    if leftovers and not first_block:
        raise RuntimeError(
            "A block's output sum was handed to the next block's norm unwritten, but the next block received another "
            f"tensor ({tuple(hidden.shape)} {hidden.dtype}), so something between the blocks read it unwritten. Set "
            "HALO_FUSED_ADD_NORM=0."
        )
    return None if entry is None else entry.terms
