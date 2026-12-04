"""The sum of two tensors of rows, either one row-strided (a view of a padded transport buffer), in one Triton pass:
torch's add over a row-strided operand takes its unvectorized kernel, at a fraction of the bandwidth."""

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
    first_ptr, second_ptr, out_ptr, n_rows, width, first_stride, second_stride, ROWS: tl.constexpr, BLOCK: tl.constexpr
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (rows < n_rows)[:, None] & (cols < width)[None, :]
    first = tl.load(first_ptr + rows[:, None] * first_stride + cols[None, :], mask=mask)
    second = tl.load(second_ptr + rows[:, None] * second_stride + cols[None, :], mask=mask)
    total = first.to(tl.float32) + second.to(tl.float32)
    tl.store(out_ptr + rows[:, None] * width + cols[None, :], total.to(out_ptr.dtype.element_ty), mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor | None:
    """``t`` as a ``[rows, width]`` view with unit-strided columns, None where its leading axes do not merge."""
    if t.dim() == 0 or t.stride(-1) != 1:
        return None
    try:
        return t.view(-1, t.shape[-1])
    except RuntimeError:
        return None


@functools.cache
def _is_measured_gpu(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 10


def uses_row_sum(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Whether :func:`row_sum` takes ``first + second``: CUDA tensors of one shape and floating dtype on SM100/SM103,
    each a run of unit-strided rows, not both contiguous (torch's own add is vectorized there)."""
    return (
        _ROW_SUM
        and first.is_cuda
        and first.shape == second.shape
        and first.dtype == second.dtype
        and first.dtype in _DTYPES
        and first.numel() > 0
        and not (first.is_contiguous() and second.is_contiguous())
        and _as_rows(first) is not None
        and _as_rows(second) is not None
        and _is_measured_gpu(first.device)
    )


class _RowSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        first_rows, second_rows = _as_rows(first), _as_rows(second)
        n_rows, width = first_rows.shape
        out = torch.empty(first.shape, device=first.device, dtype=first.dtype)
        grid = (triton.cdiv(n_rows, _ROWS), triton.cdiv(width, _BLOCK))
        _row_sum_kernel[grid](
            first_rows, second_rows, out, n_rows, width, first_rows.stride(0), second_rows.stride(0), ROWS=_ROWS,
            BLOCK=_BLOCK,
        )  # fmt: skip
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        return grad, grad


def row_sum(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """``first + second``, contiguous, the same bits as torch's add (both sum in fp32 and round once), with its
    backward. Raises where :func:`uses_row_sum` refuses the operands."""
    if not uses_row_sum(first, second):
        raise ValueError(
            f"row_sum takes CUDA tensors of one shape and floating dtype on SM100/SM103, each a run of unit-strided "
            f"rows, not both contiguous: got {tuple(first.shape)} {first.dtype} strides {first.stride()} and "
            f"{tuple(second.shape)} {second.dtype} strides {second.stride()} on {first.device}."
        )
    return _RowSum.apply(first, second)


def warm_row_sum(device: torch.device, dtype: torch.dtype, width: int, row_stride: int) -> None:
    """Compile and load the kernel for rows of ``width`` read at ``row_stride`` beside contiguous rows, forward and
    backward, so no step compiles it (one binary serves every row count). Rank-local; a no-op where it does not run."""
    strided = torch.zeros((2, row_stride), device=device, dtype=dtype)[:, :width].requires_grad_(True)
    contiguous = torch.zeros((2, width), device=device, dtype=dtype, requires_grad=True)
    if not uses_row_sum(strided, contiguous):
        return
    with torch.enable_grad():
        torch.autograd.grad(row_sum(strided, contiguous), (strided, contiguous), torch.zeros_like(contiguous))
