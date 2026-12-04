"""Triton and Gluon kernels for a depthwise causal conv1d with bias and SiLU over channel-last rows, as Mamba-2's mixers
apply it to their projected x, B and C: forward and backward. The Triton forward takes tiles; a Triton backward program
walks a strip of rows of one block of channels and carries the previous rows in registers, so it takes each SiLU
derivative once. On SM100/SM103 Gluon kernels do the same arithmetic in the same order, each thread streaming its rows
through a cp.async ring. The weight and bias gradients are per-strip partials summed after, so a run is repeatable."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy

from halo.env import env_flag

# Taps the kernels hold: a narrower conv takes zero taps on the left.
MAX_WIDTH = 4
# The forward's tile; the rows a backward program walks and the channels it takes.
_ROWS = 32
_BLOCK_C = 128
_WARPS = 4
_BWD_ROWS = 128
_BWD_BLOCK_C = 256
_BWD_WARPS = 4
# The Gluon kernels on the GPUs they were measured on. A thread owns one 16-byte copy of a row, 8 channels of a
# 2-byte dtype, and one warp a block; the forward's ring holds 24 rows and a loop step takes 2, the backward's 24 rows
# of each input and 4. The forward walks strips of 128 rows, the backward the Triton backward's strips.
_GLUON = env_flag("HALO_GLUON_CAUSAL_CONV", True)
_GLUON_VEC = 8
_GLUON_FWD_RING = 24
_GLUON_FWD_STEP = 2
_GLUON_FWD_ROWS = 128
_GLUON_BWD_RING = 24
_GLUON_BWD_STEP = 4


@triton.jit
def _load_tap(w_ptr, channel, in_channel, TAP: tl.constexpr, WIDTH: tl.constexpr):
    """Tap ``TAP`` of four, right-aligned, in fp32: a conv narrower than four has zeros on the left."""
    if TAP >= 4 - WIDTH:
        tap = tl.load(w_ptr + channel * WIDTH + (TAP - 4 + WIDTH), mask=in_channel, other=0.0).to(tl.float32)
    else:
        tap = tl.zeros(channel.shape, dtype=tl.float32)
    return tap


@triton.jit
def _load_taps(w_ptr, b_ptr, channel, in_channel, WIDTH: tl.constexpr, HAS_BIAS: tl.constexpr):
    """The four taps, tap ``k`` multiplying the row ``3 - k`` back, and the bias, in fp32."""
    if HAS_BIAS:
        bias = tl.load(b_ptr + channel, mask=in_channel, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros(channel.shape, dtype=tl.float32)
    return (
        _load_tap(w_ptr, channel, in_channel, 0, WIDTH),
        _load_tap(w_ptr, channel, in_channel, 1, WIDTH),
        _load_tap(w_ptr, channel, in_channel, 2, WIDTH),
        _load_tap(w_ptr, channel, in_channel, 3, WIDTH),
        bias,
    )


@triton.jit
def _load_row(rows_ptr, row, length, stride_row, in_channel):
    """Row ``row`` of a block of channels in fp32, zero outside the sequence."""
    return tl.load(rows_ptr + row * stride_row, mask=in_channel & (row >= 0) & (row < length), other=0.0).to(
        tl.float32
    )


@triton.jit
def _load_tile(rows_ptr, rows, length, stride_row, in_channel):
    """Rows ``rows`` of a block of channels in fp32, zero outside the sequence."""
    mask = ((rows >= 0) & (rows < length))[:, None] & in_channel[None, :]
    return tl.load(rows_ptr[None, :] + rows[:, None] * stride_row, mask=mask, other=0.0).to(tl.float32)


@triton.jit(do_not_specialize=["length"])
def _causal_conv1d_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    length,
    channels,
    stride_x_row,
    stride_out_row,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROWS: tl.constexpr,
):
    """``out_t = silu(bias + Σ_k w_k·x_{t-3+k})`` for a tile of ``ROWS`` rows by ``BLOCK_C`` channels: four shifted
    loads, all but the first rows of each from cache."""
    channel_block, row_block, batch = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    channel = channel_block * BLOCK_C + tl.arange(0, BLOCK_C)
    in_channel = channel < channels
    w0, w1, w2, w3, bias = _load_taps(w_ptr, b_ptr, channel, in_channel, WIDTH, HAS_BIAS)
    row = row_block * ROWS + tl.arange(0, ROWS)
    x_rows = x_ptr + (batch * length) * stride_x_row + channel
    out = bias[None, :] + w0[None, :] * _load_tile(x_rows, row - 3, length, stride_x_row, in_channel)
    out += w1[None, :] * _load_tile(x_rows, row - 2, length, stride_x_row, in_channel)
    out += w2[None, :] * _load_tile(x_rows, row - 1, length, stride_x_row, in_channel)
    out += w3[None, :] * _load_tile(x_rows, row, length, stride_x_row, in_channel)
    if SILU:
        out = out / (1.0 + tl.exp(-out))
    out_rows = out_ptr + (batch * length) * stride_out_row + channel
    tl.store(
        out_rows[None, :] + row[:, None] * stride_out_row,
        out.to(out_ptr.dtype.element_ty),
        mask=(row < length)[:, None] & in_channel[None, :],
    )


@triton.jit
def _input_gradient_step(current, dout, back3, back2, back1, dp3, dp2, dp1, w0, w1, w2, w3, bias, SILU: tl.constexpr):
    """One row: its gradient before the SiLU, and the input gradient of the row three back, which it completes."""
    dp = dout
    if SILU:
        pre = bias + w0 * back3 + w1 * back2 + w2 * back1 + w3 * current
        sigmoid = 1.0 / (1.0 + tl.exp(-pre))
        dp = dout * sigmoid * (1.0 + pre * (1.0 - sigmoid))
    return dp, w3 * dp3 + w2 * dp2 + w1 * dp1 + w0 * dp


@triton.jit(do_not_specialize=["length", "strips"])
def _causal_conv1d_bwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    dout_ptr,
    dx_ptr,
    dparams_ptr,
    length,
    strips,
    channels,
    stride_x_row,
    stride_dout_row,
    stride_dx_row,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROWS: tl.constexpr,
):
    """For a strip of ``ROWS`` rows: ``dx_t = Σ_k w_k·dp_{t+3-k}`` with ``dp`` the gradient before the SiLU, taken once
    per row over the strip and the three rows past it, four rows a step with the next four's loads in flight, and the
    strip's partials of each tap's and the bias's gradient."""
    channel_block, strip, batch = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    channel = channel_block * BLOCK_C + tl.arange(0, BLOCK_C)
    in_channel = channel < channels
    w0, w1, w2, w3, bias = _load_taps(w_ptr, b_ptr, channel, in_channel, WIDTH, HAS_BIAS)
    first = strip * ROWS
    x_rows = x_ptr + (batch * length) * stride_x_row + channel
    dout_rows = dout_ptr + (batch * length) * stride_dout_row + channel
    dx_rows = dx_ptr + (batch * length) * stride_dx_row + channel
    back3 = _load_row(x_rows, first - 3, length, stride_x_row, in_channel)
    back2 = _load_row(x_rows, first - 2, length, stride_x_row, in_channel)
    back1 = _load_row(x_rows, first - 1, length, stride_x_row, in_channel)
    x0 = _load_row(x_rows, first, length, stride_x_row, in_channel)
    x1 = _load_row(x_rows, first + 1, length, stride_x_row, in_channel)
    x2 = _load_row(x_rows, first + 2, length, stride_x_row, in_channel)
    x3 = _load_row(x_rows, first + 3, length, stride_x_row, in_channel)
    g0 = _load_row(dout_rows, first, length, stride_dout_row, in_channel)
    g1 = _load_row(dout_rows, first + 1, length, stride_dout_row, in_channel)
    g2 = _load_row(dout_rows, first + 2, length, stride_dout_row, in_channel)
    g3 = _load_row(dout_rows, first + 3, length, stride_dout_row, in_channel)
    zero = tl.zeros((BLOCK_C,), dtype=tl.float32)
    dp3, dp2, dp1 = zero, zero, zero
    dw0, dw1, dw2, dw3, dbias = zero, zero, zero, zero, zero
    # The strip's rows and the three past it, whose gradients reach the strip's last inputs.
    for block in range(0, ROWS // 4 + 1):
        ahead = first + block * 4 + 4
        n0 = _load_row(x_rows, ahead, length, stride_x_row, in_channel)
        n1 = _load_row(x_rows, ahead + 1, length, stride_x_row, in_channel)
        n2 = _load_row(x_rows, ahead + 2, length, stride_x_row, in_channel)
        n3 = _load_row(x_rows, ahead + 3, length, stride_x_row, in_channel)
        m0 = _load_row(dout_rows, ahead, length, stride_dout_row, in_channel)
        m1 = _load_row(dout_rows, ahead + 1, length, stride_dout_row, in_channel)
        m2 = _load_row(dout_rows, ahead + 2, length, stride_dout_row, in_channel)
        m3 = _load_row(dout_rows, ahead + 3, length, stride_dout_row, in_channel)
        for step in tl.static_range(4):
            if step == 0:
                current, dout = x0, g0
            elif step == 1:
                current, dout = x1, g1
            elif step == 2:
                current, dout = x2, g2
            else:
                current, dout = x3, g3
            offset = block * 4 + step
            dp, dx = _input_gradient_step(
                current, dout, back3, back2, back1, dp3, dp2, dp1, w0, w1, w2, w3, bias, SILU
            )
            own = tl.where(offset < ROWS, dp, 0.0)
            dw0 += own * back3
            dw1 += own * back2
            dw2 += own * back1
            dw3 += own * current
            dbias += own
            target = first + offset - 3
            in_target = in_channel & (offset >= 3) & (offset < ROWS + 3) & (target < length)
            tl.store(dx_rows + target * stride_dx_row, dx.to(dx_ptr.dtype.element_ty), mask=in_target)
            back3, back2, back1 = back2, back1, current
            dp3, dp2, dp1 = dp2, dp1, dp
        x0, x1, x2, x3, g0, g1, g2, g3 = n0, n1, n2, n3, m0, m1, m2, m3
    partial = dparams_ptr + ((batch * strips + strip) * (WIDTH + 1)) * channels + channel
    if WIDTH >= 4:
        tl.store(partial + (WIDTH - 4) * channels, dw0, mask=in_channel)
    if WIDTH >= 3:
        tl.store(partial + (WIDTH - 3) * channels, dw1, mask=in_channel)
    tl.store(partial + (WIDTH - 2) * channels, dw2, mask=in_channel)
    tl.store(partial + (WIDTH - 1) * channels, dw3, mask=in_channel)
    tl.store(partial + WIDTH * channels, dbias, mask=in_channel)


@gluon.jit
def _gluon_taps(w_ptr, b_ptr, channel, in_channel, WIDTH: gl.constexpr, HAS_BIAS: gl.constexpr):
    """As :func:`_load_taps`, over a ``[1, block]`` row of channels."""
    if HAS_BIAS:
        bias = gl.load(b_ptr + channel, mask=in_channel, other=0.0).to(gl.float32)
    else:
        bias = gl.zeros_like(channel, dtype=gl.float32)
    if WIDTH >= 4:
        w0 = gl.load(w_ptr + channel * WIDTH + (WIDTH - 4), mask=in_channel, other=0.0).to(gl.float32)
    else:
        w0 = gl.zeros_like(channel, dtype=gl.float32)
    if WIDTH >= 3:
        w1 = gl.load(w_ptr + channel * WIDTH + (WIDTH - 3), mask=in_channel, other=0.0).to(gl.float32)
    else:
        w1 = gl.zeros_like(channel, dtype=gl.float32)
    w2 = gl.load(w_ptr + channel * WIDTH + (WIDTH - 2), mask=in_channel, other=0.0).to(gl.float32)
    w3 = gl.load(w_ptr + channel * WIDTH + (WIDTH - 1), mask=in_channel, other=0.0).to(gl.float32)
    return w0, w1, w2, w3, bias


@gluon.jit
def _gluon_sigmoid_denominator(pre):
    """``1 + exp(-pre)`` as ``tl.exp`` computes it, through ex2's flush-to-zero form: the two differ only where the
    exponential is denormal, where the sum rounds to 1 either way, and the plain form spends three more instructions."""
    e = gl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;", "=r,r", [-pre * 1.4426950408889634], dtype=gl.float32, is_pure=True, pack=1
    )
    return 1.0 + e


@gluon.jit
def _gluon_row_copy(ring, slot, rows_ptr, stride, row, limit, length, in_channel):
    """Row ``row`` into ring slot ``slot``, zeros at or past ``limit`` and the sequence's end."""
    mask = in_channel & (row < limit) & (row < length)
    async_copy.async_copy_global_to_shared(ring.index(slot), rows_ptr + row * stride, mask=mask)


@gluon.jit(do_not_specialize=["length"])
def _gluon_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    length,
    channels,
    stride_x,
    stride_out,
    WIDTH: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    SILU: gl.constexpr,
    ROWS: gl.constexpr,
    RING: gl.constexpr,
    STEP: gl.constexpr,
    VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    """A strip of ROWS rows of one block of channels, the Triton forward's arithmetic in its order. A thread copies its
    own channels of the next rows into its own slice of the ring, so it reads back only what it copied."""
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [1, 32], [1, num_warps], [1, 0])
    block: gl.constexpr = VEC * 32 * num_warps
    channel_block, strip, batch = gl.program_id(0), gl.program_id(1), gl.program_id(2).to(gl.int64)
    channel = channel_block * block + gl.arange(0, block, gl.SliceLayout(0, layout))[None, :]
    in_channel = channel < channels
    w0, w1, w2, w3, bias = _gluon_taps(w_ptr, b_ptr, channel, in_channel, WIDTH, HAS_BIAS)
    first = strip * ROWS
    limit = gl.minimum(first + ROWS, length)
    x_rows = x_ptr + (batch * length) * stride_x + channel
    out_rows = out_ptr + (batch * length) * stride_out + channel
    ring = gl.allocate_shared_memory(
        x_ptr.dtype.element_ty, [RING, 1, block], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    back3 = gl.load(x_rows + (first - 3) * stride_x, mask=in_channel & (first >= 3), other=0.0).to(gl.float32)
    back2 = gl.load(x_rows + (first - 2) * stride_x, mask=in_channel & (first >= 2), other=0.0).to(gl.float32)
    back1 = gl.load(x_rows + (first - 1) * stride_x, mask=in_channel & (first >= 1), other=0.0).to(gl.float32)
    for prefetched in gl.static_range(RING - STEP):
        _gluon_row_copy(ring, prefetched, x_rows, stride_x, first + prefetched, limit, length, in_channel)
        async_copy.commit_group()
    for start in range(first, limit, STEP):
        for j in gl.static_range(STEP):
            ahead = start - first + j + RING - STEP
            _gluon_row_copy(ring, ahead % RING, x_rows, stride_x, first + ahead, limit, length, in_channel)
            async_copy.commit_group()
        async_copy.wait_group(RING - STEP)
        for j in gl.static_range(STEP):
            row = start + j
            current = ring.index((row - first) % RING).load(layout).to(gl.float32)
            out = bias + w0 * back3
            out += w1 * back2
            out += w2 * back1
            out += w3 * current
            if SILU:
                out = out / _gluon_sigmoid_denominator(out)
            gl.store(out_rows + row * stride_out, out.to(out_ptr.dtype.element_ty), mask=in_channel & (row < limit))
            back3 = back2
            back2 = back1
            back1 = current
    async_copy.wait_group(0)


@gluon.jit
def _gluon_input_gradient(dp3, dp2, dp1, dp, w0, w1, w2, w3, SECOND_OF_FOUR: gl.constexpr):
    """``w3·dp3 + w2·dp2 + w1·dp1 + w0·dp`` with the Triton backward's fused multiply-adds: of the first two products
    its second row of each four fuses ``w2·dp2``, the others ``w3·dp3``. Spelled out, so both kernels write the same
    bits."""
    first = gl.fma(w2, dp2, w3 * dp3) if SECOND_OF_FOUR else gl.fma(w3, dp3, w2 * dp2)
    return gl.fma(w0, dp, gl.fma(w1, dp1, first))


@gluon.jit(do_not_specialize=["length", "strips"])
def _gluon_conv_bwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    dout_ptr,
    dx_ptr,
    dparams_ptr,
    length,
    strips,
    channels,
    stride_x,
    stride_dout,
    stride_dx,
    WIDTH: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    SILU: gl.constexpr,
    ROWS: gl.constexpr,
    RING: gl.constexpr,
    STEP: gl.constexpr,
    VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    """The Triton backward's strip, arithmetic and order: the strip's rows and the three past it, each row's gradient
    before the SiLU once, the input gradient of the row three back, the strip's partials. Rings as the forward's."""
    gl.static_assert(STEP % 4 == 0, "the loop step keeps the Triton backward's rows of four")
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [1, 32], [1, num_warps], [1, 0])
    block: gl.constexpr = VEC * 32 * num_warps
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    channel_block, strip, batch = gl.program_id(0), gl.program_id(1), gl.program_id(2).to(gl.int64)
    channel = channel_block * block + gl.arange(0, block, gl.SliceLayout(0, layout))[None, :]
    in_channel = channel < channels
    w0, w1, w2, w3, bias = _gluon_taps(w_ptr, b_ptr, channel, in_channel, WIDTH, HAS_BIAS)
    first = strip * ROWS
    limit = first + ROWS + 3
    x_rows = x_ptr + (batch * length) * stride_x + channel
    dout_rows = dout_ptr + (batch * length) * stride_dout + channel
    dx_rows = dx_ptr + (batch * length) * stride_dx + channel
    x_ring = gl.allocate_shared_memory(x_ptr.dtype.element_ty, [RING, 1, block], shared)
    dout_ring = gl.allocate_shared_memory(dout_ptr.dtype.element_ty, [RING, 1, block], shared)
    back3 = gl.load(x_rows + (first - 3) * stride_x, mask=in_channel & (first >= 3), other=0.0).to(gl.float32)
    back2 = gl.load(x_rows + (first - 2) * stride_x, mask=in_channel & (first >= 2), other=0.0).to(gl.float32)
    back1 = gl.load(x_rows + (first - 1) * stride_x, mask=in_channel & (first >= 1), other=0.0).to(gl.float32)
    # A tensor each: carried values that start as one object are merged into one across the loop.
    dp3, dp2, dp1 = gl.zeros_like(back1), gl.zeros_like(back1), gl.zeros_like(back1)
    dw0, dw1, dw2, dw3 = gl.zeros_like(back1), gl.zeros_like(back1), gl.zeros_like(back1), gl.zeros_like(back1)
    dbias = gl.zeros_like(back1)
    for prefetched in gl.static_range(RING - STEP):
        _gluon_row_copy(x_ring, prefetched, x_rows, stride_x, first + prefetched, limit, length, in_channel)
        _gluon_row_copy(dout_ring, prefetched, dout_rows, stride_dout, first + prefetched, limit, length, in_channel)
        async_copy.commit_group()
    for start in range(0, ROWS + 3, STEP):
        for j in gl.static_range(STEP):
            ahead = start + j + RING - STEP
            _gluon_row_copy(x_ring, ahead % RING, x_rows, stride_x, first + ahead, limit, length, in_channel)
            _gluon_row_copy(dout_ring, ahead % RING, dout_rows, stride_dout, first + ahead, limit, length, in_channel)
            async_copy.commit_group()
        async_copy.wait_group(RING - STEP)
        for j in gl.static_range(STEP):
            offset = start + j
            current = x_ring.index(offset % RING).load(layout).to(gl.float32)
            dp = dout_ring.index(offset % RING).load(layout).to(gl.float32)
            if SILU:
                pre = bias + w0 * back3 + w1 * back2 + w2 * back1 + w3 * current
                sigmoid = 1.0 / _gluon_sigmoid_denominator(pre)
                dp = dp * sigmoid * (1.0 + pre * (1.0 - sigmoid))
            dx = _gluon_input_gradient(dp3, dp2, dp1, dp, w0, w1, w2, w3, j % 4 == 1)
            own = gl.where(offset < ROWS, dp, 0.0)
            dw0 += own * back3
            dw1 += own * back2
            dw2 += own * back1
            dw3 += own * current
            dbias += own
            target = first + offset - 3
            in_target = in_channel & (offset >= 3) & (offset < ROWS + 3) & (target < length)
            gl.store(dx_rows + target * stride_dx, dx.to(dx_ptr.dtype.element_ty), mask=in_target)
            back3 = back2
            back2 = back1
            back1 = current
            dp3 = dp2
            dp2 = dp1
            dp1 = dp
    async_copy.wait_group(0)
    partial = dparams_ptr + ((batch * strips + strip) * (WIDTH + 1)) * channels + channel
    if WIDTH >= 4:
        gl.store(partial + (WIDTH - 4) * channels, dw0, mask=in_channel)
    if WIDTH >= 3:
        gl.store(partial + (WIDTH - 3) * channels, dw1, mask=in_channel)
    gl.store(partial + (WIDTH - 2) * channels, dw2, mask=in_channel)
    gl.store(partial + (WIDTH - 1) * channels, dw3, mask=in_channel)
    gl.store(partial + WIDTH * channels, dbias, mask=in_channel)


@functools.cache
def _is_gluon_gpu(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 10


def _uses_gluon(*rows: torch.Tensor) -> bool:
    """The Gluon kernels on SM100/SM103 for 2-byte rows starting on 16 bytes whose strides and channel count are
    multiples of 16, which Triton's specialization tells the compiler, so each thread's copy is one 16-byte transfer."""
    head = rows[0]
    return (
        _GLUON
        and head.is_cuda
        and all(t.element_size() == 2 and t.data_ptr() % 16 == 0 and t.stride(1) % 16 == 0 for t in rows)
        and head.shape[-1] % 16 == 0
        and _is_gluon_gpu(head.device)
    )


def causal_conv1d_forward(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, silu: bool, out: torch.Tensor
) -> None:
    """Writes the conv of ``x [batch, length, channels]`` into ``out`` of its shape: both take any row stride with
    contiguous channels and batch rows that merge (``stride(0) == length * stride(1)``). ``weight [channels, width]``
    and ``bias [channels]`` are fp32."""
    batch, length, channels = x.shape
    if _uses_gluon(x, out):
        grid = (triton.cdiv(channels, _GLUON_VEC * 32), triton.cdiv(length, _GLUON_FWD_ROWS), batch)
        _gluon_conv_fwd_kernel[grid](
            x, weight, weight if bias is None else bias, out, length, channels, x.stride(1), out.stride(1),
            WIDTH=weight.shape[1], HAS_BIAS=bias is not None, SILU=silu, ROWS=_GLUON_FWD_ROWS, RING=_GLUON_FWD_RING,
            STEP=_GLUON_FWD_STEP, VEC=_GLUON_VEC, num_warps=1,
        )  # fmt: skip
        return
    grid = (triton.cdiv(channels, _BLOCK_C), triton.cdiv(length, _ROWS), batch)
    _causal_conv1d_fwd_kernel[grid](
        x, weight, bias, out, length, channels, x.stride(1), out.stride(1), WIDTH=weight.shape[1],
        HAS_BIAS=bias is not None, SILU=silu, BLOCK_C=_BLOCK_C, ROWS=_ROWS, num_warps=_WARPS,
    )  # fmt: skip


def causal_conv1d_backward(
    dout: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    silu: bool,
    dx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Writes the input's gradient into ``dx`` (layouts as :func:`causal_conv1d_forward`) and returns the fp32 weight
    gradient ``[channels, width]`` and bias gradient."""
    batch, length, channels = x.shape
    width = weight.shape[1]
    strips = triton.cdiv(length, _BWD_ROWS)
    partials = torch.empty(batch * strips, width + 1, channels, device=x.device, dtype=torch.float32)
    if _uses_gluon(x, dout, dx):
        _gluon_conv_bwd_kernel[(triton.cdiv(channels, _GLUON_VEC * 32), strips, batch)](
            x, weight, weight if bias is None else bias, dout, dx, partials, length, strips, channels, x.stride(1),
            dout.stride(1), dx.stride(1), WIDTH=width, HAS_BIAS=bias is not None, SILU=silu, ROWS=_BWD_ROWS,
            RING=_GLUON_BWD_RING, STEP=_GLUON_BWD_STEP, VEC=_GLUON_VEC, num_warps=1,
        )  # fmt: skip
    else:
        _causal_conv1d_bwd_kernel[(triton.cdiv(channels, _BWD_BLOCK_C), strips, batch)](
            x, weight, bias, dout, dx, partials, length, strips, channels, x.stride(1), dout.stride(1), dx.stride(1),
            WIDTH=width, HAS_BIAS=bias is not None, SILU=silu, BLOCK_C=_BWD_BLOCK_C, ROWS=_BWD_ROWS,
            num_warps=_BWD_WARPS,
        )  # fmt: skip
    sums = partials.sum(0)
    return sums[:width].t(), sums[width] if bias is not None else None
