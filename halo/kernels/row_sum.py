"""The sum of two tensors of rows, either one row-strided (a view of a padded transport buffer), and optionally a
residual added to it, in one Triton pass: torch's add over a row-strided operand takes its unvectorized kernel, at a
fraction of the bandwidth, and a second add would write the sum and read it back."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

# On the GPUs it was measured on; 0 keeps torch's add.
_ROW_SUM = env_flag("HALO_ROW_SUM", True)
_ROWS = 4
_BLOCK = 1024
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


# The row count follows the tokens of a step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _row_sum_kernel(
    first_ptr, second_ptr, residual_ptr, out_ptr, n_rows, width, first_stride, second_stride, residual_stride,
    ROWS: tl.constexpr, BLOCK: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (rows < n_rows)[:, None] & (cols < width)[None, :]
    first = tl.load(first_ptr + rows[:, None] * first_stride + cols[None, :], mask=mask)
    second = tl.load(second_ptr + rows[:, None] * second_stride + cols[None, :], mask=mask)
    total = (first.to(tl.float32) + second.to(tl.float32)).to(out_ptr.dtype.element_ty)
    if HAS_RESIDUAL:
        # Rounded once more, as torch's add of the residual to the stored sum rounds.
        residual = tl.load(residual_ptr + rows[:, None] * residual_stride + cols[None, :], mask=mask)
        total = (residual.to(tl.float32) + total.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + rows[:, None] * width + cols[None, :], total, mask=mask)


def unit_rows(t: torch.Tensor) -> torch.Tensor | None:
    """``t`` as a ``[rows, width]`` view with unit-strided columns, None where its leading axes do not merge."""
    if t.dim() == 0 or t.stride(-1) != 1:
        return None
    try:
        return t.view(-1, t.shape[-1])
    except RuntimeError:
        return None


def contiguous_rows(t: torch.Tensor, width: int) -> torch.Tensor:
    """``t`` as ``[rows, width]`` with a contiguous last axis, a view where the leading axes merge."""
    rows = t.reshape(-1, width)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


@functools.cache
def _is_measured_gpu(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 10


def uses_row_sum(first: torch.Tensor, second: torch.Tensor, residual: torch.Tensor | None = None) -> bool:
    """Whether :func:`row_sum` takes ``first + second``, or ``residual + (first + second)``: CUDA tensors of one shape
    and floating dtype on SM100/SM103, each a run of unit-strided rows; a pair not both contiguous (torch's own add is
    vectorized there), any three."""
    terms = (first, second) if residual is None else (first, second, residual)
    return (
        _ROW_SUM
        and all(t.is_cuda and t.shape == first.shape and t.dtype == first.dtype for t in terms)
        and first.dtype in _DTYPES
        and first.numel() > 0
        and (residual is not None or not (first.is_contiguous() and second.is_contiguous()))
        and all(unit_rows(t) is not None for t in terms)
        and _is_measured_gpu(first.device)
    )


class _RowSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, first: torch.Tensor, second: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
        first_rows, second_rows = unit_rows(first), unit_rows(second)
        residual_rows = second_rows if residual is None else unit_rows(residual)
        n_rows, width = first_rows.shape
        out = torch.empty(first.shape, device=first.device, dtype=first.dtype)
        grid = (triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK))
        _row_sum_kernel[grid](
            first_rows, second_rows, residual_rows, out, n_rows, width, first_rows.stride(0), second_rows.stride(0),
            residual_rows.stride(0), ROWS=_ROWS, BLOCK=_BLOCK, HAS_RESIDUAL=residual is not None,
        )  # fmt: skip
        ctx.has_residual = residual is not None
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        return grad, grad, grad if ctx.has_residual else None


def row_sum(first: torch.Tensor, second: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
    """``first + second``, or ``residual + (first + second)``, contiguous, the same bits as torch's adds (each sums in
    fp32 and rounds once), with its backward. Raises where :func:`uses_row_sum` refuses the operands."""
    if not uses_row_sum(first, second, residual):
        terms = (first, second) if residual is None else (first, second, residual)
        raise ValueError(
            "row_sum takes CUDA tensors of one shape and floating dtype on SM100/SM103, each a run of unit-strided "
            "rows, a pair not both contiguous: got "
            + ", ".join(f"{tuple(t.shape)} {t.dtype} strides {t.stride()} on {t.device}" for t in terms)
            + "."
        )
    return _RowSum.apply(first, second, residual)


def warm_row_sum(device: torch.device, dtype: torch.dtype, width: int, row_stride: int) -> None:
    """Compile and load the kernel for rows of ``width`` read at ``row_stride`` beside contiguous rows, with and without
    a residual, forward and backward, so no step compiles it (one binary each serves every row count). Rank-local; a
    no-op where it does not run."""
    strided = torch.zeros((2, row_stride), device=device, dtype=dtype)[:, :width].requires_grad_(True)
    contiguous = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
    if not uses_row_sum(strided, contiguous):
        return
    with torch.enable_grad():
        torch.autograd.grad(row_sum(strided, contiguous), (strided, contiguous), torch.zeros_like(contiguous))
        terms = (strided, contiguous, contiguous.detach().clone().requires_grad_(True))
        torch.autograd.grad(row_sum(*terms), terms, torch.zeros_like(contiguous))
