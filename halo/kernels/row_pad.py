"""Rows zero-padded to a wider width in one Triton pass, as DeepEP's wire takes them: a copy into a slice of the padded
buffer is a strided ATen copy, which runs at a fraction of the bandwidth."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ROWS = 4
_BLOCK = 1024


# ``n_rows`` (the tokens a dispatch or combine carries) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _pad_rows_kernel(src_ptr, dst_ptr, n_rows, width, padded, src_stride, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row_mask = (rows < n_rows)[:, None]
    src = src_ptr + rows[:, None] * src_stride + cols[None, :]
    values = tl.load(src, mask=row_mask & (cols < width)[None, :], other=0.0)
    tl.store(dst_ptr + rows[:, None] * padded + cols[None, :], values, mask=row_mask & (cols < padded)[None, :])


def pad_rows(t: torch.Tensor, padded: int) -> torch.Tensor:
    """``t``'s last dimension zero-padded to ``padded``, contiguous; one kernel for a CUDA ``t`` whose rows are
    unit-strided."""
    width = t.shape[-1]
    out = t.new_empty((*t.shape[:-1], padded))
    rows = t.reshape(-1, width) if t.dim() != 2 else t
    if not (t.is_cuda and rows.stride(-1) == 1):
        out[..., :width].copy_(t)
        out[..., width:].zero_()
        return out
    n_rows = rows.shape[0]
    if n_rows:
        grid = (triton.cdiv(n_rows, _ROWS), triton.cdiv(padded, _BLOCK))
        _pad_rows_kernel[grid](rows, out, n_rows, width, padded, rows.stride(0), ROWS=_ROWS, BLOCK=_BLOCK)
    return out


def warm_row_pad_kernel(width: int, padded: int, device: torch.device, dtypes: tuple[torch.dtype, ...]) -> None:
    """One launch per dtype: the kernel compiles on its dtype alone, every row count included."""
    if device.type != "cuda":
        return
    for dtype in dtypes:
        pad_rows(torch.zeros((1, width), device=device, dtype=dtype), padded)
