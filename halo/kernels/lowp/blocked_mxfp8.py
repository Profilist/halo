"""MXFP8 operands for quack's block-scaled SM100 GEMMs: e4m3 values with one e8m0 scale per 32 elements of the
contraction axis, the scales written straight into quack's blocked ``(…, 32, 4, 4)`` layout, per group or as the one
M-padded buffer of a varlen-M GEMM (group ``b``'s rows from 128-row tile ``cu[b] // 128 + b``), or packed four to an
int32 per row as DeepEP carries them. Scales round up to a power of two (OCP MX ``rceil``), so a block's largest value
never saturates, as quack's ``to_mx`` and cuBLAS do."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E4M3_MAX

# Elements one e8m0 scale covers, and the rows and scale columns of one 512-byte scale atom.
MX_BLOCK = 32
_ATOM_ROWS = 128
_ATOM_COLS = 4
# Columns whose scales one packed int32 of ``quantize_rows(packed=True)`` holds.
PACKED_SCALE_COLUMNS = MX_BLOCK * _ATOM_COLS
# Rows per program of the row pass (by one 128-wide atom column), columns per program of the strided-axis pass, and
# warps per program of both.
_ROWS_PER_PROGRAM = 64
_COLS_PER_PROGRAM = 128
_NUM_WARPS = 4

# One NaN element per (device, dtype), which every carrier expands: a consumer reading a carrier's values reads NaN.
_nan_elements: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


@triton.jit
def _e8m0_biased(amax, FMAX: tl.constexpr):
    """Biased e8m0 exponent of ``2^ceil(log2(amax / FMAX))`` from the quotient's bits (no ``log2`` rounding): the
    exponent field, one more if any mantissa bit is set; 0 for an all-zero block. The divide is a multiply by the fp32
    reciprocal, as Halo's simulated mxfp8 divides."""
    bits = mul_rn(amax, tl.math.div_rn(tl.full([], 1.0, tl.float32), FMAX)).to(tl.int32, bitcast=True)
    biased = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    return tl.minimum(biased, 254)


@triton.jit
def _e4m3(x, biased, FMAX: tl.constexpr):
    """``x`` over its block scale, clamped to ``±FMAX``, rounded to e4m3. ``biased`` broadcasts over ``x``'s block
    axis; a zero block's exponent (0) scales by 2^126, as quack clamps its divisor at fp32's smallest normal."""
    scaled = mul_rn(x, pow2(tl.minimum(127 - biased, 126)))
    return tl.minimum(tl.maximum(scaled, -FMAX), FMAX).to(tl.float8e4nv)


@triton.jit
def _packed_scales(biased, k_block, K):
    """Each row's four biased exponents of atom column ``k_block`` (``biased``: ``[rows, 4]``) packed little-endian
    into int32, as the atom holds them at consecutive bytes; a scale column at or past ``K / 32`` is a K tail's pad and
    takes 127 (2^0), never a NaN code."""
    j = k_block * 4 + tl.arange(0, 4)
    return tl.sum(tl.where((j * 32 < K)[None, :], biased, 127) << (8 * tl.arange(0, 4))[None, :], axis=1)


@triton.jit
def _atom_word(tile, rk, k_block, i):
    """int32 index of row ``i``'s four scales of atom column ``k_block`` in tile ``tile`` of a ``[*, rk, 32, 4, 4]``
    blocked buffer: atom ``(tile, k_block)``, then ``(i % 32, (i % 128) // 32)``."""
    return (tile * rk + k_block) * 128 + (i % 32) * 4 + (i % 128) // 32


@triton.jit(do_not_specialize=["S", "rk", "group_rows", "group_tiles"])
def _mxfp8_rows_kernel(
    x_ptr,
    x_stride,
    rows_ptr,
    cu_ptr,
    q_ptr,
    sf_ptr,
    S,
    K,
    rk,
    group_rows,
    group_tiles,
    GROUPS: tl.constexpr,
    GROUPS_P2: tl.constexpr,
    VARLEN: tl.constexpr,
    GATHER: tl.constexpr,
    PACKED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FMAX: tl.constexpr,
):
    """One program: ``BLOCK_M`` output rows by one 128-column atom column. Output row ``s`` reads ``x[rows[s]]`` (or
    ``x[s]``) and lands in its group's tiles: varlen (``cu``) or ``group_rows`` rows a group at ``group_tiles`` tiles a
    group; or, ``PACKED``, its four scales as int32 ``rk * s + k_block`` of a row-major ``[S, rk]`` table. Varlen rows at
    or past ``cu[GROUPS]`` are padding and left unwritten."""
    pid_k = tl.program_id(1)
    s = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    limit = S
    if VARLEN:
        limit = tl.load(cu_ptr + GROUPS)
    valid = s < limit
    cols = pid_k * 128 + tl.arange(0, 128)
    col_ok = cols < K
    src = tl.load(rows_ptr + s, mask=valid, other=0).to(tl.int64) if GATHER else s
    x = tl.load(x_ptr + src[:, None] * x_stride + cols[None, :], mask=valid[:, None] & col_ok[None, :], other=0.0)
    x = x.to(tl.float32)
    blocks = tl.reshape(x, (BLOCK_M, 4, 32))
    biased = _e8m0_biased(tl.max(tl.abs(blocks), axis=2), FMAX)
    q = tl.reshape(_e4m3(blocks, biased[:, :, None], FMAX), (BLOCK_M, 128))
    tl.store(q_ptr + s[:, None] * K + cols[None, :], q, mask=valid[:, None] & col_ok[None, :])

    if PACKED:
        words = s * rk + pid_k
    elif VARLEN:
        ends = tl.load(cu_ptr + 1 + tl.arange(0, GROUPS_P2), mask=tl.arange(0, GROUPS_P2) < GROUPS, other=2**31 - 1)
        group = tl.sum((ends.to(tl.int64)[None, :] <= s[:, None]).to(tl.int64), axis=1)
        start = tl.load(cu_ptr + group, mask=valid, other=0).to(tl.int64)
        local = s - start
        words = _atom_word(start // 128 + group + local // 128, rk, pid_k, local)
    else:
        group = s // group_rows
        local = s - group * group_rows
        words = _atom_word(group * group_tiles + local // 128, rk, pid_k, local)
    tl.store(sf_ptr + words, _packed_scales(biased, pid_k, K), mask=valid)


@triton.jit(do_not_specialize=["S"])
def _mxfp8_relu_squared_rows_kernel(
    x_ptr,
    x_stride,
    act_ptr,
    q_ptr,
    sf_ptr,
    S,
    K,
    rk,
    STORE_ACT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FMAX: tl.constexpr,
):
    """One program: ``BLOCK_M`` rows by one 128-column atom column of ``relu(x)²``, squared in fp32 and rounded once to
    ``act``'s dtype as the relu² kernel rounds it, then those rounded values quantized as :func:`quantize_rows`
    quantizes one dense group's rows; ``STORE_ACT`` also writes the rounded values."""
    pid_k = tl.program_id(1)
    s = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = s < S
    cols = pid_k * 128 + tl.arange(0, 128)
    mask = valid[:, None] & (cols < K)[None, :]
    h = tl.load(x_ptr + s[:, None] * x_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    # A comparison keeps NaN, which tl.maximum would turn into 0.
    h = tl.where(h < 0, 0.0, h)
    act = (h * h).to(act_ptr.dtype.element_ty)
    if STORE_ACT:
        tl.store(act_ptr + s[:, None] * K + cols[None, :], act, mask=mask)
    blocks = tl.reshape(act.to(tl.float32), (BLOCK_M, 4, 32))
    biased = _e8m0_biased(tl.max(tl.abs(blocks), axis=2), FMAX)
    q = tl.reshape(_e4m3(blocks, biased[:, :, None], FMAX), (BLOCK_M, 128))
    tl.store(q_ptr + s[:, None] * K + cols[None, :], q, mask=mask)
    tl.store(sf_ptr + _atom_word(s // 128, rk, pid_k, s), _packed_scales(biased, pid_k, K), mask=valid)


@triton.jit(do_not_specialize=["S"])
def _mxfp8_dequant_kernel(q_ptr, packs_ptr, out_ptr, out_stride, S, K, rk, BLOCK_M: tl.constexpr):
    """One program: ``BLOCK_M`` rows by one 128-column atom column of ``out = q * 2^(e - 127)``, ``e`` the row's four
    packed scales of that column, in bf16, into rows ``out_stride`` wide whose columns past ``K`` are zero. Exact: an
    e4m3 value times a power of two is a bf16."""
    pid_k = tl.program_id(1)
    s = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = s < S
    cols = pid_k * 128 + tl.arange(0, 128)
    col_ok = cols < K
    q = tl.load(q_ptr + s[:, None] * K + cols[None, :], mask=row_ok[:, None] & col_ok[None, :], other=0.0)
    packs = tl.load(packs_ptr + s * rk + pid_k, mask=row_ok & (pid_k < rk), other=0)
    biased = (packs[:, None] >> (8 * tl.arange(0, 4))[None, :]) & 0xFF
    scales = pow2(tl.minimum(tl.maximum(biased - 127, -127), 127))
    values = tl.reshape(q.to(tl.float32), (BLOCK_M, 4, 32)) * scales[:, :, None]
    values = tl.where(col_ok[None, :], tl.reshape(values, (BLOCK_M, 128)), 0.0)
    out_mask = row_ok[:, None] & (cols < out_stride)[None, :]
    tl.store(out_ptr + s[:, None] * out_stride + cols[None, :], values.to(tl.bfloat16), mask=out_mask)


@triton.jit(do_not_specialize=["rn", "rk"])
def _mxfp8_columns_kernel(
    w_ptr, q_ptr, sf_ptr, A, B, rn, rk, BLOCK_N: tl.constexpr, TRANSPOSED: tl.constexpr, FMAX: tl.constexpr
):
    """One program: one group's 128 rows of the strided axis ``A`` by ``BLOCK_N`` columns of ``[G, A, B]`` (``B``
    contiguous), scales blocked along ``A``: scale row ``n``, scale column ``a // 32`` of a ``[G, rn, rk, …]`` buffer.
    The four 32-row blocks go one at a time, so each block's amax is a plain column reduction. ``TRANSPOSED`` stores
    the values as ``[G, B, A]``, contiguous along the quantized axis."""
    group = tl.program_id(0).to(tl.int64)
    pid_a = tl.program_id(1)
    n = tl.program_id(2).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = n < B
    packed = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for t in tl.static_range(4):
        a = pid_a * 128 + t * 32 + tl.arange(0, 32)
        mask = (a < A)[:, None] & n_ok[None, :]
        offs = group * A * B + a[:, None].to(tl.int64) * B + n[None, :]
        x = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        biased = _e8m0_biased(tl.max(tl.abs(x), axis=0), FMAX)
        q_offs = offs
        if TRANSPOSED:
            q_offs = group * A * B + n[None, :] * A + a[:, None].to(tl.int64)
        tl.store(q_ptr + q_offs, _e4m3(x, biased[None, :], FMAX), mask=mask)
        # A scale column at or past A / 32 is a K tail's pad: 127 (2^0), never a NaN code.
        packed |= tl.where(pid_a * 128 + t * 32 < A, biased, 127) << (8 * t)
    words = _atom_word(group * rn + n // 128, rk, pid_a, n)
    tl.store(sf_ptr + words, packed, mask=n_ok)


def _atoms(extent: int, per_atom: int) -> int:
    return -(-extent // per_atom)


def varlen_scale_tiles(rows: int, groups: int) -> int:
    """128-row tiles of a varlen-M scale buffer over ``rows`` rows in ``groups`` groups: enough for any split
    (quack's ``validate_blockscaled_sf`` bound)."""
    return _atoms(rows, _ATOM_ROWS) + groups - 1


def _scale_buffer(lead: int, tiles: int, k: int, device: torch.device) -> torch.Tensor:
    """Unwritten: the bytes no kernel writes (a group's M tail, a weight's N tail, the K tail of scales a GEMM epilogue
    writes) feed only output rows and columns the stores drop, or MMA instructions quack skips on an MXFP8 K tail."""
    shape = (lead, tiles, _atoms(k, MX_BLOCK * _ATOM_COLS), 32, 4, 4)
    return torch.empty(shape, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)


def varlen_scales(rows: int, groups: int, k: int, device: torch.device) -> torch.Tensor:
    """An unwritten varlen-M scale buffer for ``rows`` rows of ``k`` in ``groups`` groups, as :func:`quantize_rows`
    fills it, for a GEMM epilogue that writes the scales itself."""
    return _scale_buffer(1, varlen_scale_tiles(rows, groups), k, device)


def quantize_rows(
    x: torch.Tensor,
    *,
    rows: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    packed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 rows along ``x``'s last axis, for a GEMM operand that contracts over it: ``(q [S, K] e4m3, scales)``.
    ``rows`` (int32 ``[S]``) gathers ``x[rows]``; ``cu_seqlens`` (int32 ``[G + 1]``) lays the scales out as a varlen-M
    GEMM's one padded ``(1, tiles, rk, 32, 4, 4)`` buffer, where rows past ``cu_seqlens[-1]`` stay unwritten; without
    it, one dense group; ``packed`` instead gives each row's scales as int32 ``[S, ceil(K / 128)]``, four to a word in
    the order quack's blocked layout stores them (:func:`dequantize_rows` reads them back). ``x``: ``[R, K]``, unit last
    stride, ``K % 32 == 0``."""
    if x.stride(-1) != 1 or x.shape[-1] % MX_BLOCK:
        raise ValueError(f"quantize_rows takes [R, K] rows with a unit last stride and K % 32 == 0, got {x.shape}.")
    if packed and cu_seqlens is not None:
        raise ValueError("quantize_rows packs a row's scales or lays them out for varlen groups, not both.")
    total, width = (rows.shape[0] if rows is not None else x.shape[0]), x.shape[-1]
    groups = 1 if cu_seqlens is None else cu_seqlens.shape[0] - 1
    q = torch.empty((total, width), dtype=torch.float8_e4m3fn, device=x.device)
    if packed:
        scales = torch.empty((total, _atoms(width, MX_BLOCK * _ATOM_COLS)), dtype=torch.int32, device=x.device)
    else:
        scales = varlen_scales(total, groups, width, x.device)
    if total:
        grid = (triton.cdiv(total, _ROWS_PER_PROGRAM), triton.cdiv(width, 128))
        _mxfp8_rows_kernel[grid](
            x,
            x.stride(0),
            rows if rows is not None else x,
            cu_seqlens if cu_seqlens is not None else x,
            q,
            scales.view(torch.int32),
            total,
            width,
            scales.shape[1] if packed else scales.shape[2],
            max(total, 1),
            0,
            GROUPS=groups,
            GROUPS_P2=triton.next_power_of_2(groups),
            VARLEN=cu_seqlens is not None,
            GATHER=rows is not None,
            PACKED=packed,
            BLOCK_M=_ROWS_PER_PROGRAM,
            FMAX=E4M3_MAX,
            num_warps=_NUM_WARPS,
        )
    return q, scales


def quantize_relu_squared_rows(
    x: torch.Tensor, *, activated: bool = True
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """``relu(x)²`` in ``x``'s dtype, as :func:`halo.kernels.moe_gate_scale.relu_squared` computes it, and its MXFP8 rows
    with their dense scales, :func:`quantize_rows` of it bit for bit, from one read of ``x``: ``(activated, q,
    scales)``, ``activated`` None unless asked for (a forward whose backward never reads it). ``x``: ``[R, K]``, unit
    last stride, ``K % 32 == 0``."""
    if x.stride(-1) != 1 or x.shape[-1] % MX_BLOCK:
        raise ValueError(
            f"quantize_relu_squared_rows takes [R, K] rows with a unit last stride and K % 32 == 0, got {x.shape}."
        )
    total, width = x.shape
    act = torch.empty((total, width), dtype=x.dtype, device=x.device) if activated else None
    q = torch.empty((total, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = varlen_scales(total, 1, width, x.device)
    if total:
        grid = (triton.cdiv(total, _ROWS_PER_PROGRAM), triton.cdiv(width, 128))
        _mxfp8_relu_squared_rows_kernel[grid](
            x,
            x.stride(0),
            x if act is None else act,
            q,
            scales.view(torch.int32),
            total,
            width,
            scales.shape[2],
            STORE_ACT=activated,
            BLOCK_M=_ROWS_PER_PROGRAM,
            FMAX=E4M3_MAX,
            num_warps=_NUM_WARPS,
        )
    return act, q, scales


def dequantize_rows(
    q: torch.Tensor, packs: torch.Tensor, width: int | None = None, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """bf16 rows of ``q [R, K]`` e4m3 under ``packs [R, ceil(K / 128)]``, :func:`quantize_rows` ``packed`` scales, laid
    ``width`` columns wide (``K`` by default) with the columns past ``K`` zero; the caller views ``[:, :K]``. ``out``, a
    contiguous bf16 ``[R, width]`` tensor allocated ahead (``width`` then read off it), receives them in place."""
    total, k = q.shape
    if out is None:
        width = k if width is None else width
        out = torch.empty((total, width), dtype=torch.bfloat16, device=q.device)
    elif out.dtype != torch.bfloat16 or out.dim() != 2 or out.shape[0] != total or not out.is_contiguous():
        raise ValueError(f"dequantize_rows writes contiguous bf16 [{total}, width] rows, got {out.dtype} {out.shape}.")
    width = out.shape[1]
    if total:
        grid = (triton.cdiv(total, _ROWS_PER_PROGRAM), triton.cdiv(width, 128))
        _mxfp8_dequant_kernel[grid](
            q, packs, out, width, total, k, packs.shape[1], BLOCK_M=_ROWS_PER_PROGRAM, num_warps=_NUM_WARPS
        )
    return out


@triton.jit(do_not_specialize=["S", "rk"])
def _gather_mxfp8_rows_kernel(
    q_in_ptr,
    packs_in_ptr,
    rows_ptr,
    cu_ptr,
    q_out_ptr,
    sf_out_ptr,
    S,
    K,
    rk,
    GROUPS: tl.constexpr,
    GROUPS_P2: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Gather packed MXFP8 rows ``q_in[rows[s]]`` and swizzle their packed int32 e8m0 scales straight into quack's
    varlen blocked ``(32, 4, 4)`` atom buffer without dequantizing to bf16 or recomputing block scales."""
    pid_k = tl.program_id(1)
    s = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    limit = tl.load(cu_ptr + GROUPS)
    valid = s < limit
    cols = pid_k * 128 + tl.arange(0, 128)
    col_ok = cols < K
    src = tl.load(rows_ptr + s, mask=valid, other=0).to(tl.int64)
    q = tl.load(q_in_ptr + src[:, None] * K + cols[None, :], mask=valid[:, None] & col_ok[None, :], other=0)
    tl.store(q_out_ptr + s[:, None] * K + cols[None, :], q, mask=valid[:, None] & col_ok[None, :])
    pack = tl.load(packs_in_ptr + src * rk + pid_k, mask=valid & (pid_k < rk), other=0)
    ends = tl.load(cu_ptr + 1 + tl.arange(0, GROUPS_P2), mask=tl.arange(0, GROUPS_P2) < GROUPS, other=2**31 - 1)
    group = tl.sum((ends.to(tl.int64)[None, :] <= s[:, None]).to(tl.int64), axis=1)
    start = tl.load(cu_ptr + group, mask=valid, other=0).to(tl.int64)
    local = s - start
    words = _atom_word(start // 128 + group + local // 128, rk, pid_k, local)
    tl.store(sf_out_ptr + words, pack, mask=valid)


def gather_mxfp8_rows(
    q: torch.Tensor, packs: torch.Tensor, *, rows: torch.Tensor, cu_seqlens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather packed MXFP8 rows ``(q, packs)`` at ``rows`` into a contiguous e4m3 matrix and varlen blocked scale
    buffer matching :func:`quantize_rows` with ``rows`` and ``cu_seqlens``."""
    slots, k = rows.shape[0], q.shape[1]
    groups = cu_seqlens.shape[0] - 1
    rk = packs.shape[1]
    q_out = torch.empty((slots, k), dtype=q.dtype, device=q.device)
    sf_out = varlen_scales(slots, groups, k, q.device)
    if slots and groups:
        grid = (triton.cdiv(slots, _ROWS_PER_PROGRAM), rk)
        _gather_mxfp8_rows_kernel[grid](
            q.view(torch.uint8),
            packs,
            rows,
            cu_seqlens,
            q_out.view(torch.uint8),
            sf_out.view(torch.int32),
            slots,
            k,
            rk,
            GROUPS=groups,
            GROUPS_P2=triton.next_power_of_2(groups),
            BLOCK_M=_ROWS_PER_PROGRAM,
            num_warps=_NUM_WARPS,
        )
    return q_out, sf_out


def nan_carrier(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A stride-0 view of one NaN element shaped ``shape``: it stands in for rows a consumer must not read (a received
    MXFP8 payload kept packed, an expert output nothing reads), so a consumer that reads them anyway computes NaN, which
    the non-finite step guard refuses, instead of garbage. It holds one element of memory."""
    key = (torch.device(device), dtype)
    element = _nan_elements.get(key)
    if element is None:
        element = _nan_elements[key] = torch.full((1,), float("nan"), dtype=dtype, device=device)
    return element.expand(shape)


def quantize_weights(w: torch.Tensor, dim: int, *, transposed: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 copy of a ``[G, A, B]`` bank along ``dim`` (-1: ``B``, contiguous; -2: ``A``), in ``w``'s layout, with
    per-group blocked scales ``(G, rows, rk, 32, 4, 4)`` whose rows run over the other axis: the B operand of a GEMM
    contracting over ``dim``, ``(q, scales)`` for ``q`` as ``[G, K, N]`` with ``K`` the quantized axis (``q.mT`` for
    ``dim=-1``). ``transposed`` (``dim=-2`` only) lays ``q`` out ``[G, B, A]``, contiguous along the quantized axis, as
    cuBLASLt's block-scaled GEMMs take every operand. ``w`` contiguous; the quantized axis a multiple of 32."""
    groups, rows_a, cols_b = w.shape
    if not w.is_contiguous() or w.shape[dim] % MX_BLOCK:
        raise ValueError(f"quantize_weights takes a contiguous [G, A, B] bank with shape[{dim}] % 32 == 0.")
    if transposed and dim != -2:
        raise ValueError("quantize_weights transposes a bank it quantizes along dim -2 only.")
    shape = (groups, cols_b, rows_a) if transposed else w.shape
    q = torch.empty(shape, dtype=torch.float8_e4m3fn, device=w.device)
    if dim == -1:
        tiles = _atoms(rows_a, _ATOM_ROWS)
        scales = _scale_buffer(groups, tiles, cols_b, w.device)
        flat = w.view(groups * rows_a, cols_b)
        grid = (triton.cdiv(groups * rows_a, _ROWS_PER_PROGRAM), triton.cdiv(cols_b, 128))
        _mxfp8_rows_kernel[grid](
            flat,
            cols_b,
            flat,
            flat,
            q,
            scales.view(torch.int32),
            groups * rows_a,
            cols_b,
            scales.shape[2],
            rows_a,
            tiles,
            GROUPS=1,
            GROUPS_P2=1,
            VARLEN=False,
            GATHER=False,
            PACKED=False,
            BLOCK_M=_ROWS_PER_PROGRAM,
            FMAX=E4M3_MAX,
            num_warps=_NUM_WARPS,
        )
        return q, scales
    if dim != -2:
        raise ValueError(f"quantize_weights quantizes along dim -1 or -2, got {dim}.")
    scales = _scale_buffer(groups, _atoms(cols_b, _ATOM_ROWS), rows_a, w.device)
    grid = (groups, triton.cdiv(rows_a, 128), triton.cdiv(cols_b, _COLS_PER_PROGRAM))
    _mxfp8_columns_kernel[grid](
        w,
        q,
        scales.view(torch.int32),
        rows_a,
        cols_b,
        scales.shape[1],
        scales.shape[2],
        BLOCK_N=_COLS_PER_PROGRAM,
        TRANSPOSED=transposed,
        FMAX=E4M3_MAX,
        num_warps=_NUM_WARPS,
    )
    return q, scales
