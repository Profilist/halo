"""Mamba-2's mixer from its projection to its scan as one autograd function on Halo's Triton kernels: the causal conv
with SiLU over the projected x, B and C, then the chunked scan, handing out the gate beside the scan's output. Its
backward writes the projection's gradient into one buffer, the gate's arriving one beside the conv's and the time
steps', so no split is joined back and no strided view is copied."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.causal_conv1d import (
    MAX_WIDTH,
    causal_conv1d_backward,
    causal_conv1d_forward,
    warm_causal_conv1d_backward,
)
from halo.kernels.gated_rms_norm import is_dgate_in_own_rows
from halo.kernels.mamba2_scan import (
    MAX_GRID_YZ,
    ChunkStates,
    SavedChunkScan,
    ScanGradients,
    chunk_scan_backward,
    chunk_scan_forward,
    supports_triton_scan,
)

# The tile of the gradient copies into the projection's columns.
_COPY_ROWS = 16
_COPY_COLUMNS = 256


class Mamba2Geometry(NamedTuple):
    """A mixer's sizes. The projection holds ``gate | x | B | C | dt``: ``heads * head_dim`` features each for the gate
    and x, ``groups * state`` for each of B and C, and one time step per head."""

    heads: int
    head_dim: int
    groups: int
    state: int
    chunk: int
    dt_limit: tuple[float, float]

    @property
    def inner(self) -> int:
        return self.heads * self.head_dim

    @property
    def conv_channels(self) -> int:
        return self.inner + 2 * self.groups * self.state


@triton.jit(do_not_specialize=["rows"])
def _copy_columns_kernel(
    src_ptr,
    dst_ptr,
    rows,
    stride_src,
    stride_dst,
    COLUMNS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    column = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (row < rows)[:, None] & (column < COLUMNS)[None, :]
    values = tl.load(src_ptr + row[:, None] * stride_src + column[None, :], mask=mask)
    tl.store(dst_ptr + row[:, None] * stride_dst + column[None, :], values, mask=mask)


def _copy_columns(src: torch.Tensor, dst: torch.Tensor) -> None:
    """``dst[...] = src`` for ``[batch, length, columns]`` views with contiguous columns and batch rows that merge, where
    torch's copy into a column slice takes its unvectorized kernel."""
    rows, columns = src.shape[0] * src.shape[1], src.shape[2]
    block = min(_COPY_COLUMNS, triton.next_power_of_2(columns))
    _copy_columns_kernel[(triton.cdiv(rows, _COPY_ROWS), triton.cdiv(columns, block))](
        src, dst, rows, src.stride(1), dst.stride(1), COLUMNS=columns, BLOCK_R=_COPY_ROWS, BLOCK_C=block
    )


def _rows_around(dgate: torch.Tensor | None, projected: torch.Tensor) -> bool:
    """Whether ``dgate`` is the leading columns of fresh rows shaped and strided as ``projected``."""
    return (
        is_dgate_in_own_rows(dgate)
        and dgate.stride() == projected.stride()
        and dgate.storage_offset() == 0
        and dgate.untyped_storage().nbytes() >= projected.numel() * projected.element_size()
    )


def _scan_views(rows: torch.Tensor, geometry: Mamba2Geometry) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x [batch, length, heads, head_dim]``, ``B`` and ``C [batch, length, groups, state]`` over the conv's channels."""
    batch, length = rows.shape[:2]
    inner, width = geometry.inner, geometry.groups * geometry.state
    return (
        rows[..., :inner].view(batch, length, geometry.heads, geometry.head_dim),
        rows[..., inner : inner + width].view(batch, length, geometry.groups, geometry.state),
        rows[..., inner + width :].view(batch, length, geometry.groups, geometry.state),
    )


class _ConvScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        projected,
        conv_weight,
        conv_bias,
        A_log,
        D,
        dt_bias,
        output,
        states,
        time_states,
        geometry,
        discards_saved,
    ):
        batch, length, _ = projected.shape
        inner, channels = geometry.inner, geometry.conv_channels
        conv_out = torch.empty(batch, length, channels, device=projected.device, dtype=projected.dtype)
        causal_conv1d_forward(
            projected[..., inner : inner + channels], conv_weight.view(channels, -1), conv_bias, True, conv_out
        )
        x, B, C = _scan_views(conv_out, geometry)
        dt = projected[..., inner + channels :]
        y, final, saved = chunk_scan_forward(
            x, dt, A_log, B, C, D, dt_bias, None, geometry.chunk, True, geometry.dt_limit, output, log_a=True,
            discards_saved=discards_saved, states=states, time_states=time_states,
        )  # fmt: skip
        ctx.save_for_backward(projected, conv_out, conv_weight, conv_bias, A_log, D, dt_bias, *saved)
        ctx.geometry = geometry
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(saved.states, final)
        return y, projected[..., :inner], saved.states, final

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dgate, _dentering, _dfinal):
        projected, conv_out, conv_weight, conv_bias, A_log, D, dt_bias, *saved = ctx.saved_tensors
        geometry = ctx.geometry
        batch, length, _ = projected.shape
        inner, channels = geometry.inner, geometry.conv_channels
        dconv_out = torch.empty_like(conv_out)
        if _rows_around(dgate, projected):
            # The gated norm wrote the gate's gradient into rows of the projection's width (its strided dgate).
            dprojected = dgate.as_strided(projected.shape, projected.stride())
        else:
            dprojected = torch.empty_like(projected)
            if dgate is None:
                dprojected[..., :inner].zero_()
            else:
                _copy_columns(dgate if dgate.stride(-1) == 1 else dgate.contiguous(), dprojected[..., :inner])
        if dy is None:
            dy = projected.new_zeros(batch, length, geometry.heads, geometry.head_dim)
        x, B, C = _scan_views(conv_out, geometry)
        dx, dB, dC = _scan_views(dconv_out, geometry)
        # The time steps' gradient goes straight into its columns of the projection's.
        ddt = dprojected[..., inner + channels :]
        _, _, dA_log, _, _, dD, ddt_bias, _ = chunk_scan_backward(
            dy, None, x, projected[..., inner + channels :], A_log, B, C, D, dt_bias, None, SavedChunkScan(*saved),
            geometry.chunk, True, geometry.dt_limit, ScanGradients(dx, ddt, dB, dC), log_a=True,
        )  # fmt: skip
        dconv_weight, dconv_bias = causal_conv1d_backward(
            dconv_out,
            projected[..., inner : inner + channels],
            conv_weight.view(channels, -1),
            conv_bias,
            True,
            dprojected[..., inner : inner + channels],
            conv_weight.dtype if conv_bias is None or conv_bias.dtype == conv_weight.dtype else torch.float32,
        )
        dconv_weight = dconv_weight.reshape(conv_weight.shape).to(conv_weight.dtype)
        dconv_bias = None if dconv_bias is None else dconv_bias.to(conv_bias.dtype)
        return dprojected, dconv_weight, dconv_bias, dA_log, dD, ddt_bias, None, None, None, None, None


def supports_mamba2_conv_scan(
    device: torch.device, dtype: torch.dtype, geometry: Mamba2Geometry, conv_width: int
) -> bool:
    """Whether :func:`mamba2_conv_scan` takes a mixer computing in ``dtype`` on ``device``: the scan's kernels take it
    and the conv is at most :data:`MAX_WIDTH` wide."""
    return (
        supports_triton_scan(device, dtype, geometry.chunk, geometry.head_dim, geometry.state)
        and 2 <= conv_width <= MAX_WIDTH
        and geometry.heads % geometry.groups == 0
    )


def mamba2_conv_scan(
    projected: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    geometry: Mamba2Geometry,
    output: torch.Tensor | None = None,
    discards_saved: bool = False,
    states: ChunkStates | None = None,
    time_states: Callable[[], contextlib.AbstractContextManager] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, ChunkStates]:
    """From the contiguous projection ``[batch, length, gate | x | B | C | dt]``: ``silu(conv(x, B, C))``, then the
    chunked scan with softplussed, clamped time steps from no entering state and ``A = -exp(A_log)`` in fp32, as
    transformers' Mamba-2 mixers compute them. ``conv_weight [channels, 1, width]`` and ``conv_bias`` as ``nn.Conv1d``
    holds them; ``A_log``, ``D``, ``dt_bias [heads]``; each parameter is read in fp32, and its dtype selects the kernel
    variant. Returns the scan's output ``[batch, length, heads, head_dim]`` in the projection's dtype, or ``output``, a
    first pass's output of the same inputs, in its place, the gate ``[batch, length, heads * head_dim]``, a view of the
    projection whose gradient the backward writes beside the others, and the scan's chunk states, or ``states``, a
    pass's of the same inputs, which the scan then takes in place of computing them. ``discards_saved`` says this
    pass's saved state is discarded, as :func:`mamba2_chunk_scan` takes it. ``time_states`` times the chunk states'
    computation where they are computed (a recompute keep's ``timed``). Raises on a layout or geometry
    :func:`supports_mamba2_conv_scan` refuses."""
    batch, length, width = projected.shape
    channels = geometry.conv_channels
    expected = {
        "projected": (width, geometry.inner + channels + geometry.heads),
        "conv_weight": (tuple(conv_weight.shape[:2]), (channels, 1)),
        "A_log, D, dt_bias": ({tuple(value.shape) for value in (A_log, D, dt_bias)}, {(geometry.heads,)}),
    }
    mismatched = {name: pair for name, pair in expected.items() if pair[0] != pair[1]}
    if conv_bias is not None and conv_bias.shape != (channels,):
        mismatched["conv_bias"] = (tuple(conv_bias.shape), (channels,))
    scanned = (batch, length, geometry.heads, geometry.head_dim)
    if output is not None and (output.shape != scanned or output.dtype != projected.dtype):
        mismatched["output"] = ((tuple(output.shape), output.dtype), (scanned, projected.dtype))
    if mismatched:
        raise ValueError(f"mamba2_conv_scan got (shape, expected) {mismatched} for {geometry}.")
    if not projected.is_contiguous() or batch > MAX_GRID_YZ:
        raise ValueError(
            f"mamba2_conv_scan takes a contiguous projection of at most {MAX_GRID_YZ} rows, not strides "
            f"{projected.stride()} at batch {batch}: pass the projection's own output, and split a larger batch."
        )
    if not supports_mamba2_conv_scan(projected.device, projected.dtype, geometry, conv_weight.shape[-1]):
        raise ValueError(
            f"mamba2_conv_scan does not take {projected.dtype} on {projected.device} for {geometry} and a conv "
            f"{conv_weight.shape[-1]} wide: run the mixer's eager path."
        )
    parameters = [
        None if value is None else value.contiguous() for value in (conv_weight, conv_bias, A_log, D, dt_bias)
    ]
    scanned, gate, entering, final = _ConvScan.apply(
        projected, *parameters, output, states, time_states, geometry, discards_saved
    )
    return scanned, gate, ChunkStates(entering, final)


def warm_mamba2_conv_scan(
    device: torch.device, dtype: torch.dtype, geometry: Mamba2Geometry, conv_width: int, conv_bias: bool
) -> None:
    """Compile every kernel :func:`mamba2_conv_scan` launches for one mixer computing in ``dtype``, forward and
    backward, on a ragged two-chunk row and the conv backward's binaries for longer rows, so no step compiles one.
    Rank-local."""
    length = geometry.chunk + geometry.chunk // 2 + 1
    channels = geometry.conv_channels
    options = {"device": device, "requires_grad": True}
    projected = torch.randn(1, length, geometry.inner + channels + geometry.heads, dtype=dtype, **options)
    parameters = [
        torch.randn(channels, 1, conv_width, dtype=dtype, **options),
        torch.randn(channels, dtype=dtype, **options) if conv_bias else None,
        torch.randn(geometry.heads, dtype=dtype, **options),
        torch.randn(geometry.heads, dtype=dtype, **options),
        torch.randn(geometry.heads, dtype=dtype, **options),
    ]
    scanned, gate, _ = mamba2_conv_scan(projected, *parameters, geometry)
    leaves = [projected] + [parameter for parameter in parameters if parameter is not None]
    torch.autograd.grad(scanned.float().sum() + gate.float().sum(), leaves)
    warm_causal_conv1d_backward(device, dtype, channels, conv_width, conv_bias)
