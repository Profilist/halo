"""Triton kernels for a depthwise causal conv1d with bias and SiLU over channel-last rows, as Mamba-2's mixers apply it
to their projected x, B and C: forward and backward. The forward takes tiles; a backward program walks a strip of rows
of one block of channels and carries the previous rows in registers, so it takes each SiLU derivative once. The weight
and bias gradients are per-strip partials summed after, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Taps the kernels hold: a narrower conv takes zero taps on the left.
MAX_WIDTH = 4
# The forward's tile; the rows a backward program walks and the channels it takes.
_ROWS = 32
_BLOCK_C = 128
_WARPS = 4
_BWD_ROWS = 128
_BWD_BLOCK_C = 256
_BWD_WARPS = 4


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


def causal_conv1d_forward(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, silu: bool, out: torch.Tensor
) -> None:
    """Writes the conv of ``x [batch, length, channels]`` into ``out`` of its shape: both take any row stride with
    contiguous channels and batch rows that merge (``stride(0) == length * stride(1)``). ``weight [channels, width]``
    and ``bias [channels]`` are fp32."""
    batch, length, channels = x.shape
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
    _causal_conv1d_bwd_kernel[(triton.cdiv(channels, _BWD_BLOCK_C), strips, batch)](
        x, weight, bias, dout, dx, partials, length, strips, channels, x.stride(1), dout.stride(1), dx.stride(1),
        WIDTH=width, HAS_BIAS=bias is not None, SILU=silu, BLOCK_C=_BWD_BLOCK_C, ROWS=_BWD_ROWS,
        num_warps=_BWD_WARPS,
    )  # fmt: skip
    sums = partials.sum(0)
    return sums[:width].t(), sums[width] if bias is not None else None
