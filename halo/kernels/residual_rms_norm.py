"""Triton kernels for a pre-norm block's RMS norm, ``weight * x * rsqrt(mean(x²) + eps)`` in fp32 rounded once, as one
autograd function that also hands back the block's residual: its backward adds the residual's gradient to the norm's
input gradient in the same pass, where autograd would accumulate them in a kernel of its own. No atomic, so a run is
repeatable."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Backward programs per streaming multiprocessor: each walks a strip of rows and keeps one fp32 row of weight-gradient
# partials, enough strips in flight to hide each row's loads behind the others'.
_BWD_PROGRAMS_PER_SM = 4


@triton.jit(do_not_specialize=["rows"])
def _rms_norm_fwd_kernel(x_ptr, weight_ptr, out_ptr, rstd_ptr, rows, stride_x, eps, HIDDEN: tl.constexpr,
                         BLOCK: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    in_col = col < HIDDEN
    x = tl.load(x_ptr + row * stride_x + col, mask=in_col, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + eps)
    weight = tl.load(weight_ptr + col, mask=in_col, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * HIDDEN + col, (x * rstd * weight).to(out_ptr.dtype.element_ty), mask=in_col)
    tl.store(rstd_ptr + row, rstd)


@triton.jit
def _bwd_row_loads(dout_ptr, dresidual_ptr, x_ptr, rstd_ptr, row, rows, col, in_col, stride_dout, stride_dresidual,
                   stride_x, HAS_DOUT: tl.constexpr, HAS_DRESIDUAL: tl.constexpr):  # fmt: skip
    """One row's inputs to the backward, as loaded (zero past ``rows``; a missing gradient's loads are dropped)."""
    in_row = row < rows
    mask = in_col & in_row
    x = tl.load(x_ptr + row * stride_x + col, mask=mask & HAS_DOUT, other=0.0)
    rstd = tl.load(rstd_ptr + row, mask=in_row & HAS_DOUT, other=0.0)
    dout = tl.load(dout_ptr + row * stride_dout + col, mask=mask & HAS_DOUT, other=0.0)
    dresidual = tl.load(dresidual_ptr + row * stride_dresidual + col, mask=mask & HAS_DRESIDUAL, other=0.0)
    return x, rstd, dout, dresidual


@triton.jit(do_not_specialize=["rows", "steps"])
def _rms_norm_bwd_kernel(
    dout_ptr,
    dresidual_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    dweight_ptr,
    rows,
    steps,
    stride_dout,
    stride_dresidual,
    stride_x,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DOUT: tl.constexpr,
    HAS_DRESIDUAL: tl.constexpr,
):
    """With ``n = x·r`` and ``r = rsqrt(mean(x²) + eps)``: ``dx = r·(dn - n·mean(dn·n)) + d(residual)`` for ``dn =
    dout·w``. Each program walks ``steps`` rows, loading the next row's inputs while it works on one, and adds ``Σ
    dout·n`` to its own partial row of ``dweight``."""
    program = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    in_col = col < HIDDEN
    weight = tl.load(weight_ptr + col, mask=in_col, other=0.0).to(tl.float32)
    dweight = tl.zeros((BLOCK,), dtype=tl.float32)
    first = program.to(tl.int64) * steps
    ahead = _bwd_row_loads(
        dout_ptr, dresidual_ptr, x_ptr, rstd_ptr, first, rows, col, in_col, stride_dout, stride_dresidual, stride_x,
        HAS_DOUT, HAS_DRESIDUAL,
    )  # fmt: skip
    for step in range(0, steps):
        row = first + step
        x, rstd, dout, dresidual = ahead
        # Past the program's last row the next loads are masked off: they would be the next program's.
        following = tl.where(step + 1 < steps, row + 1, rows)
        ahead = _bwd_row_loads(
            dout_ptr, dresidual_ptr, x_ptr, rstd_ptr, following, rows, col, in_col, stride_dout, stride_dresidual,
            stride_x, HAS_DOUT, HAS_DRESIDUAL,
        )  # fmt: skip
        dx = dresidual.to(tl.float32)
        if HAS_DOUT:
            normed = x.to(tl.float32) * rstd
            dout = dout.to(tl.float32)
            dweight += dout * normed
            dnormed = dout * weight
            dx += rstd * (dnormed - normed * (tl.sum(dnormed * normed, axis=0) / HIDDEN))
        tl.store(dx_ptr + row * HIDDEN + col, dx.to(dx_ptr.dtype.element_ty), mask=in_col & (row < rows))
    tl.store(dweight_ptr + program.to(tl.int64) * HIDDEN + col, dweight, mask=in_col)


def _rows_of(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    """``[rows, hidden]`` with a contiguous last axis, a view where the leading axes merge."""
    rows = tensor.reshape(-1, hidden)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


def _warps(block: int) -> int:
    return 16 if block >= 8192 else 8 if block >= 2048 else 4


@functools.cache
def _multiprocessors(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


class _ResidualRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        hidden = x.shape[-1]
        x_rows = _rows_of(x, hidden)
        rows = x_rows.shape[0]
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        block = triton.next_power_of_2(hidden)
        if rows:
            _rms_norm_fwd_kernel[(rows,)](
                x_rows, weight, out, rstd, rows, x_rows.stride(0), eps, HIDDEN=hidden, BLOCK=block,
                num_warps=_warps(block),
            )  # fmt: skip
        ctx.save_for_backward(x_rows, weight, rstd)
        ctx.x_shape = x.shape
        ctx.set_materialize_grads(False)
        # The input itself as the residual: autograd hands it out as a view whose gradient reaches this backward.
        return out, x

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dresidual):
        x_rows, weight, rstd = ctx.saved_tensors
        rows, hidden = x_rows.shape
        dout = None if dout is None else _rows_of(dout, hidden)
        dresidual = None if dresidual is None else _rows_of(dresidual, hidden)
        dx = torch.empty(ctx.x_shape, device=x_rows.device, dtype=x_rows.dtype)
        if rows == 0:
            return dx, torch.zeros_like(weight) if dout is not None and ctx.needs_input_grad[1] else None, None
        steps = triton.cdiv(rows, _BWD_PROGRAMS_PER_SM * _multiprocessors(x_rows.device))
        programs = triton.cdiv(rows, steps)
        partials = torch.empty(programs, hidden, device=x_rows.device, dtype=torch.float32)
        block = triton.next_power_of_2(hidden)
        _rms_norm_bwd_kernel[(programs,)](
            x_rows if dout is None else dout, x_rows if dresidual is None else dresidual, x_rows, weight, rstd, dx,
            partials, rows, steps, 0 if dout is None else dout.stride(0),
            0 if dresidual is None else dresidual.stride(0), x_rows.stride(0), HIDDEN=hidden, BLOCK=block,
            HAS_DOUT=dout is not None, HAS_DRESIDUAL=dresidual is not None, num_warps=_warps(block),
        )  # fmt: skip
        dweight = partials.sum(0).to(weight.dtype) if dout is not None and ctx.needs_input_grad[1] else None
        return dx, dweight, None


def supports_residual_rms_norm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """CUDA bf16 or fp16 activations with a weight of their dtype over their last axis."""
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == x.dtype
        and weight.shape == (x.shape[-1],)
    )


def residual_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(weight * x * rsqrt(mean(x², -1) + eps), x)``, the norm computed in fp32 and rounded once to ``x``'s dtype as
    transformers' ``NemotronHRMSNorm`` does, and ``x`` as the block's residual, whose gradient the norm's backward adds
    to its own. Raises where :func:`supports_residual_rms_norm` refuses the inputs."""
    if not supports_residual_rms_norm(x, weight):
        raise ValueError(
            f"residual_rms_norm takes CUDA bf16 or fp16 x and a weight of its dtype over its last axis: got x "
            f"{tuple(x.shape)} {x.dtype} on {x.device}, weight {tuple(weight.shape)} {weight.dtype}."
        )
    return _ResidualRMSNorm.apply(x, weight.contiguous(), eps)


def warm_residual_rms_norm(device: torch.device, dtype: torch.dtype, hidden: int) -> None:
    """Compile the forward and every backward variant for one width, so no step compiles one. Rank-local."""
    x = torch.randn(3, hidden, device=device, dtype=dtype, requires_grad=True)
    weight = torch.ones(hidden, device=device, dtype=dtype, requires_grad=True)
    for outputs in ((0, 1), (0,), (1,)):
        pair = residual_rms_norm(x, weight, 1e-5)
        torch.autograd.grad([pair[index].float().sum() for index in outputs], (x, weight), allow_unused=True)
