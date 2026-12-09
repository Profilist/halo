"""Triton kernels for a pre-norm block's RMS norm, ``weight * x * rsqrt(mean(x²) + eps)`` in fp32 rounded once, as one
autograd function that also hands back the block's residual: its backward adds the residual's gradient to the norm's
input gradient in the same pass, where autograd would accumulate them in a kernel of its own. On SM100/SM103 Gluon
kernels with the Triton ones' rows, arithmetic and partials stream the rows through cp.async rings. No atomic, so a
run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy

from halo.hardware import multiprocessor_count
from halo.kernels.gpu_fallback import supports_gluon

# Backward programs per streaming multiprocessor: each walks a strip of rows and keeps one fp32 row of weight-gradient
# partials, enough strips in flight to hide each row's loads behind the others'.
_BWD_PROGRAMS_PER_SM = 4
# The Gluon kernels on the GPUs they were measured on: rows of each input in flight per program (the ring), and the
# forward's programs per SM, each walking every programs-th row.
_GLUON_FWD_RING = 3
_GLUON_FWD_PROGRAMS_PER_SM = 12
_GLUON_BWD_RING = 3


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


@gluon.jit
def _gluon_row_copy(ring, slot, ptr, stride, row, live, col, in_col):
    async_copy.async_copy_global_to_shared(ring.index(slot), ptr + row * stride + col, mask=in_col & live)


@gluon.jit(do_not_specialize=["rows"])
def _gluon_rms_norm_fwd_kernel(
    x_ptr, weight_ptr, out_ptr, rstd_ptr, rows, stride_x, eps, HIDDEN: gl.constexpr, BLOCK: gl.constexpr,
    RING: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """:func:`_rms_norm_fwd_kernel` on rows ``program, program + programs, ...`` in its layout, the next RING - 1 rows'
    loads in flight, each thread copying its own columns."""
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [num_warps], [0])
    program, programs = gl.program_id(0), gl.num_programs(0)
    col = gl.arange(0, BLOCK, layout)
    in_col = col < HIDDEN
    weight = gl.load(weight_ptr + col, mask=in_col, other=0.0).to(gl.float32)
    ring = gl.allocate_shared_memory(x_ptr.dtype.element_ty, [RING, BLOCK], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    items = gl.cdiv(rows - program, programs)
    for prefetched in gl.static_range(RING - 1):
        row = (program + prefetched * programs).to(gl.int64)
        _gluon_row_copy(ring, prefetched, x_ptr, stride_x, row, prefetched < items, col, in_col)
        async_copy.commit_group()
    for item in range(items):
        ahead = item + RING - 1
        ahead_row = (program + ahead * programs).to(gl.int64)
        _gluon_row_copy(ring, ahead % RING, x_ptr, stride_x, ahead_row, ahead < items, col, in_col)
        async_copy.commit_group()
        async_copy.wait_group(RING - 1)
        row = (program + item * programs).to(gl.int64)
        x = ring.index(item % RING).load(layout).to(gl.float32)
        rstd = gl.rsqrt(gl.sum(x * x, axis=0) / HIDDEN + eps)
        gl.store(out_ptr + row * HIDDEN + col, (x * rstd * weight).to(out_ptr.dtype.element_ty), mask=in_col)
        gl.store(rstd_ptr + row, rstd)
    async_copy.wait_group(0)


@gluon.jit(do_not_specialize=["rows"])
def _gluon_add_rms_norm_fwd_kernel(
    first_ptr, second_ptr, third_ptr, x_ptr, weight_ptr, out_ptr, rstd_ptr, rows, stride_first, stride_second,
    stride_third, eps, HIDDEN: gl.constexpr, BLOCK: gl.constexpr, RING: gl.constexpr, THIRD: gl.constexpr,
    THIRD_RING: gl.constexpr, num_warps: gl.constexpr,
):  # fmt: skip
    """:func:`_gluon_rms_norm_fwd_kernel` on ``x = first + second``, or ``first + (second + third)`` with ``THIRD``,
    each add taken in fp32 and rounded to x's dtype as torch's adds and the row-sum kernel round: it writes those bits
    to ``x``'s contiguous rows and norms them in the norm kernel's layout and order, so ``x``, ``out`` and ``rstd`` hold
    what the sum followed by the norm writes, without reading ``x`` back."""
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [num_warps], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    program, programs = gl.program_id(0), gl.num_programs(0)
    col = gl.arange(0, BLOCK, layout)
    in_col = col < HIDDEN
    weight = gl.load(weight_ptr + col, mask=in_col, other=0.0).to(gl.float32)
    first_ring = gl.allocate_shared_memory(first_ptr.dtype.element_ty, [RING, BLOCK], shared)
    second_ring = gl.allocate_shared_memory(second_ptr.dtype.element_ty, [RING, BLOCK], shared)
    third_ring = gl.allocate_shared_memory(third_ptr.dtype.element_ty, [THIRD_RING, BLOCK], shared)
    items = gl.cdiv(rows - program, programs)
    for prefetched in gl.static_range(RING - 1):
        row = (program + prefetched * programs).to(gl.int64)
        live = prefetched < items
        _gluon_row_copy(first_ring, prefetched, first_ptr, stride_first, row, live, col, in_col)
        _gluon_row_copy(second_ring, prefetched, second_ptr, stride_second, row, live, col, in_col)
        if THIRD:
            _gluon_row_copy(third_ring, prefetched, third_ptr, stride_third, row, live, col, in_col)
        async_copy.commit_group()
    for item in range(items):
        ahead = item + RING - 1
        ahead_row = (program + ahead * programs).to(gl.int64)
        live = ahead < items
        _gluon_row_copy(first_ring, ahead % RING, first_ptr, stride_first, ahead_row, live, col, in_col)
        _gluon_row_copy(second_ring, ahead % RING, second_ptr, stride_second, ahead_row, live, col, in_col)
        if THIRD:
            _gluon_row_copy(third_ring, ahead % RING, third_ptr, stride_third, ahead_row, live, col, in_col)
        async_copy.commit_group()
        async_copy.wait_group(RING - 1)
        row = (program + item * programs).to(gl.int64)
        first = first_ring.index(item % RING).load(layout).to(gl.float32)
        second = second_ring.index(item % RING).load(layout).to(gl.float32)
        if THIRD:
            third = third_ring.index(item % RING).load(layout).to(gl.float32)
            second = (second + third).to(x_ptr.dtype.element_ty).to(gl.float32)
        total = (first + second).to(x_ptr.dtype.element_ty)
        gl.store(x_ptr + row * HIDDEN + col, total, mask=in_col)
        x = total.to(gl.float32)
        rstd = gl.rsqrt(gl.sum(x * x, axis=0) / HIDDEN + eps)
        gl.store(out_ptr + row * HIDDEN + col, (x * rstd * weight).to(out_ptr.dtype.element_ty), mask=in_col)
        gl.store(rstd_ptr + row, rstd)
    async_copy.wait_group(0)


@gluon.jit(do_not_specialize=["rows", "steps"])
def _gluon_rms_norm_bwd_kernel(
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
    HIDDEN: gl.constexpr,
    BLOCK: gl.constexpr,
    HAS_DOUT: gl.constexpr,
    HAS_DRESIDUAL: gl.constexpr,
    RING: gl.constexpr,
    num_warps: gl.constexpr,
):
    """:func:`_rms_norm_bwd_kernel` on its strip of ``steps`` rows in its layout, so each row's sum and the strip's
    partial row of ``dweight`` hold the same bits; the next RING - 1 rows' loads in flight, rstd two rows ahead."""
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [num_warps], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    program = gl.program_id(0)
    col = gl.arange(0, BLOCK, layout)
    in_col = col < HIDDEN
    weight = gl.load(weight_ptr + col, mask=in_col, other=0.0).to(gl.float32)
    dweight = gl.zeros([BLOCK], gl.float32, layout)
    first = program.to(gl.int64) * steps
    x_ring = gl.allocate_shared_memory(x_ptr.dtype.element_ty, [RING, BLOCK], shared)
    dout_ring = gl.allocate_shared_memory(dout_ptr.dtype.element_ty, [RING, BLOCK], shared)
    dresidual_ring = gl.allocate_shared_memory(dresidual_ptr.dtype.element_ty, [RING, BLOCK], shared)
    for prefetched in gl.static_range(RING - 1):
        live = (prefetched < steps) & (first + prefetched < rows)
        if HAS_DOUT:
            _gluon_row_copy(x_ring, prefetched, x_ptr, stride_x, first + prefetched, live, col, in_col)
            _gluon_row_copy(dout_ring, prefetched, dout_ptr, stride_dout, first + prefetched, live, col, in_col)
        if HAS_DRESIDUAL:
            _gluon_row_copy(dresidual_ring, prefetched, dresidual_ptr, stride_dresidual, first + prefetched, live, col,
                            in_col)  # fmt: skip
        async_copy.commit_group()
    rstd_next = gl.load(rstd_ptr + first, mask=HAS_DOUT & (first < rows), other=0.0)
    rstd_after = gl.load(rstd_ptr + first + 1, mask=HAS_DOUT & (steps > 1) & (first + 1 < rows), other=0.0)
    for step in range(0, steps):
        row = first + step
        ahead = step + RING - 1
        live = (ahead < steps) & (first + ahead < rows)
        if HAS_DOUT:
            _gluon_row_copy(x_ring, ahead % RING, x_ptr, stride_x, first + ahead, live, col, in_col)
            _gluon_row_copy(dout_ring, ahead % RING, dout_ptr, stride_dout, first + ahead, live, col, in_col)
        if HAS_DRESIDUAL:
            _gluon_row_copy(dresidual_ring, ahead % RING, dresidual_ptr, stride_dresidual, first + ahead, live, col,
                            in_col)  # fmt: skip
        async_copy.commit_group()
        rstd = rstd_next
        rstd_next = rstd_after
        rstd_after = gl.load(rstd_ptr + row + 2, mask=HAS_DOUT & (step + 2 < steps) & (row + 2 < rows), other=0.0)
        async_copy.wait_group(RING - 1)
        if HAS_DRESIDUAL:
            dx = dresidual_ring.index(step % RING).load(layout).to(gl.float32)
        else:
            dx = gl.zeros([BLOCK], gl.float32, layout)
        if HAS_DOUT:
            normed = x_ring.index(step % RING).load(layout).to(gl.float32) * rstd
            dout = dout_ring.index(step % RING).load(layout).to(gl.float32)
            dweight += dout * normed
            dnormed = dout * weight
            dx += rstd * (dnormed - normed * (gl.sum(dnormed * normed, axis=0) / HIDDEN))
        gl.store(dx_ptr + row * HIDDEN + col, dx.to(dx_ptr.dtype.element_ty), mask=in_col & (row < rows))
    async_copy.wait_group(0)
    gl.store(dweight_ptr + program.to(gl.int64) * HIDDEN + col, dweight, mask=in_col)


def _warps(block: int) -> int:
    return 16 if block >= 8192 else 8 if block >= 2048 else 4


def _uses_gluon(*rows: torch.Tensor) -> bool:
    """SM100/SM103 and 2-byte rows starting on 16 bytes with strides and a width that are multiples of 16, the row's
    block at least the Triton kernels' tile (8 columns by 32 lanes by their warps), which the Gluon ones then share."""
    head = rows[0]
    block = triton.next_power_of_2(head.shape[-1])
    return (
        head.is_cuda
        and head.shape[-1] % 16 == 0
        and block >= 8 * 32 * _warps(block)
        and all(t.element_size() == 2 and t.data_ptr() % 16 == 0 and t.stride(0) % 16 == 0 for t in rows)
        and supports_gluon(head.device)
    )


def _rows_of(tensor: torch.Tensor, hidden: int) -> torch.Tensor:
    """``[rows, hidden]`` with a contiguous last axis, a view where the leading axes merge."""
    rows = tensor.reshape(-1, hidden)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


class _ResidualRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        hidden = x.shape[-1]
        x_rows = _rows_of(x, hidden)
        rows = x_rows.shape[0]
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        block = triton.next_power_of_2(hidden)
        if rows and _uses_gluon(x_rows):
            programs = min(rows, _GLUON_FWD_PROGRAMS_PER_SM * multiprocessor_count(x.device))
            _gluon_rms_norm_fwd_kernel[(programs,)](
                x_rows, weight, out, rstd, rows, x_rows.stride(0), eps, HIDDEN=hidden, BLOCK=block,
                RING=_GLUON_FWD_RING, num_warps=_warps(block),
            )  # fmt: skip
        elif rows:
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
        steps = triton.cdiv(rows, _BWD_PROGRAMS_PER_SM * multiprocessor_count(x_rows.device))
        programs = triton.cdiv(rows, steps)
        partials = torch.empty(programs, hidden, device=x_rows.device, dtype=torch.float32)
        block = triton.next_power_of_2(hidden)
        present = [t for t in (dout, dresidual, x_rows if dout is not None else None) if t is not None]
        kernel = _rms_norm_bwd_kernel
        extra = {}
        if _uses_gluon(*present):
            kernel, extra = _gluon_rms_norm_bwd_kernel, {"RING": _GLUON_BWD_RING}
        kernel[(programs,)](
            x_rows if dout is None else dout, x_rows if dresidual is None else dresidual, x_rows, weight, rstd, dx,
            partials, rows, steps, 0 if dout is None else dout.stride(0),
            0 if dresidual is None else dresidual.stride(0), x_rows.stride(0), HIDDEN=hidden, BLOCK=block,
            HAS_DOUT=dout is not None, HAS_DRESIDUAL=dresidual is not None, num_warps=_warps(block), **extra,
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


class _AddResidualRMSNorm(_ResidualRMSNorm):
    """:class:`_ResidualRMSNorm` of ``x``, an unwritten sum of ``terms``, which its forward writes as it norms it: the
    same saved tensors and backward, whose ``dx`` reaches the terms through ``x``'s own sum node."""

    @staticmethod
    def forward(ctx, x, weight, eps_and_terms):
        eps, terms = eps_and_terms
        hidden = x.shape[-1]
        x_rows, rows_of_terms = x.view(-1, hidden), [_unit_rows(t) for t in terms]
        rows = x_rows.shape[0]
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        if rows:
            first, second, *third = rows_of_terms
            third = third[0] if third else second
            block = triton.next_power_of_2(hidden)
            _gluon_add_rms_norm_fwd_kernel[(min(rows, _GLUON_FWD_PROGRAMS_PER_SM * multiprocessor_count(x.device)),)](
                first, second, third, x_rows, weight, out, rstd, rows, first.stride(0), second.stride(0),
                third.stride(0), eps, HIDDEN=hidden, BLOCK=block, RING=_GLUON_FWD_RING, THIRD=len(terms) == 3,
                THIRD_RING=_GLUON_FWD_RING if len(terms) == 3 else 1, num_warps=_warps(block),
            )  # fmt: skip
        ctx.save_for_backward(x_rows, weight, rstd)
        ctx.x_shape = x.shape
        ctx.set_materialize_grads(False)
        return out, x


def _unit_rows(t: torch.Tensor) -> torch.Tensor | None:
    """``t`` as a ``[rows, hidden]`` view with unit-strided columns, None where that would take a copy."""
    if t.dim() == 0 or t.stride(-1) != 1:
        return None
    try:
        return t.view(-1, t.shape[-1])
    except RuntimeError:
        return None


def supports_add_residual_rms_norm(terms: tuple[torch.Tensor, ...], weight: torch.Tensor) -> bool:
    """Two or three terms of one shape, dtype and device that :func:`residual_rms_norm` takes, each a run of rows the
    Gluon kernel reads in place (SM100/SM103): the fused path only runs where the plain one would run that kernel."""
    first = terms[0]
    rows = [_unit_rows(t) for t in terms]
    return (
        len(terms) in (2, 3)
        and supports_residual_rms_norm(first, weight)
        and all(t.shape == first.shape and t.dtype == first.dtype and t.device == first.device for t in terms)
        and all(r is not None for r in rows)
        and _uses_gluon(*rows)
    )


def add_residual_rms_norm(
    x: torch.Tensor, terms: tuple[torch.Tensor, ...], weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`residual_rms_norm` of ``x``, a contiguous unwritten tensor standing for ``terms[0] + terms[1]`` (or
    ``terms[0] + (terms[1] + terms[2])``), which it writes with the bits of those adds while norming it in one pass:
    the sum is read from its terms, never back from ``x``. Bit for bit the adds followed by :func:`residual_rms_norm`
    on SM100/SM103, where :func:`supports_add_residual_rms_norm` holds."""
    return _AddResidualRMSNorm.apply(x, weight.contiguous(), (eps, tuple(t.detach() for t in terms)))


def warm_add_residual_rms_norm(device: torch.device, dtype: torch.dtype, hidden: int) -> None:
    """Compile the fused forward for two and three terms, so no step does: strides are runtime arguments, so a
    row-strided term whose stride is a multiple of 16 takes the same binary. Rank-local."""
    terms = tuple(torch.zeros(3, hidden, device=device, dtype=dtype) for _ in range(3))
    weight = torch.ones(hidden, device=device, dtype=dtype)
    for count in (2, 3):
        if supports_add_residual_rms_norm(terms[:count], weight):
            add_residual_rms_norm(torch.empty(3, hidden, device=device, dtype=dtype), terms[:count], weight, 1e-5)
