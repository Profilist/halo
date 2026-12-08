"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 1024
# The gather-reduce of one output row per program over its live slots, on the GPUs and widths it was measured on
# (SM100/SM103, rows of at most three column blocks); elsewhere, or with the knob off, one program per row and column
# block.
_ROW_GATHER = env_flag("HALO_MOE_ROW_GATHER", True)
_ROW_GATHER_BLOCKS = 3
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    out_width,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * out_width + cols, acc, mask=col_mask)


# ``weighted`` is a runtime branch, so one binary per dtype serves both directions of the combine.
@triton.jit(do_not_specialize=["n_src", "weighted"])
def _gather_row_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    valid_rows_ptr,
    n_src,
    hidden,
    out_width,
    weighted,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCKS: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    # One output row: its slots through the last live one, each live slot's whole row as BLOCKS chunks loaded together,
    # summed in fp32 in slot order; the columns from hidden to out_width are written zero. Unweighted, the weight's load
    # is predicated off and reads 1: without that load in the slot's dependency chain ptxas reuses the first chunk's
    # registers for the next and serializes the chunks.
    row = tl.program_id(0).to(tl.int64)
    if DEVICE_ROWS:  # noqa: SIM102
        if row >= tl.load(valid_rows_ptr):
            return
    k = tl.arange(0, K_PAD)
    slots = tl.load(inv_map_ptr + row * TOP_K + k, mask=k < TOP_K, other=n_src)
    live = tl.max(tl.where(slots < n_src, k + 1, 0), axis=0)
    cols = tl.arange(0, BLOCK_H)
    acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for slot in range(live):
        src_row = tl.load(inv_map_ptr + row * TOP_K + slot)
        valid = src_row < n_src
        base = src_ptr + src_row * hidden
        vals0 = tl.load(base + cols, mask=valid & (cols < hidden), other=0.0)
        if BLOCKS > 1:
            vals1 = tl.load(base + BLOCK_H + cols, mask=valid & (BLOCK_H + cols < hidden), other=0.0)
        if BLOCKS > 2:
            vals2 = tl.load(base + 2 * BLOCK_H + cols, mask=valid & (2 * BLOCK_H + cols < hidden), other=0.0)
        weight = tl.load(weight_ptr + src_row, mask=valid & (weighted != 0), other=1.0).to(tl.float32)
        acc0 += vals0.to(tl.float32) * weight
        if BLOCKS > 1:
            acc1 += vals1.to(tl.float32) * weight
        if BLOCKS > 2:
            acc2 += vals2.to(tl.float32) * weight
    out = out_ptr + row * out_width
    tl.store(out + cols, acc0, mask=cols < out_width)
    if BLOCKS > 1:
        tl.store(out + BLOCK_H + cols, acc1, mask=BLOCK_H + cols < out_width)
    if BLOCKS > 2:
        tl.store(out + 2 * BLOCK_H + cols, acc2, mask=2 * BLOCK_H + cols < out_width)


@triton.jit
def _gather_rows_kernel(src_ptr, index_ptr, out_ptr, rows_ptr, hidden, src_stride, BLOCK_H: tl.constexpr):
    # out[j] = src[index[j]] for the sorted rows j before the count at rows_ptr; the rows past it stay unwritten.
    row = tl.program_id(0).to(tl.int64)
    live = row < tl.load(rows_ptr)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = live & (cols < hidden)
    source = tl.load(index_ptr + row, mask=live, other=0).to(tl.int64)
    tl.store(out_ptr + row * hidden + cols, tl.load(src_ptr + source * src_stride + cols, mask=mask), mask=mask)


# ``weighted`` and ``weight_grad`` are runtime branches, so the one binary the EP warm-up compiles serves every case.
@triton.jit(do_not_specialize=["grad_out_stride", "weighted", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    rows_ptr,
    hidden,
    grad_out_stride,
    weighted,
    weight_grad,
    BLOCK_H: tl.constexpr,
    DEVICE_ROWS: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>;
    # w = 1 unweighted. With DEVICE_ROWS the rows from the count at rows_ptr on are padding and stay unwritten.
    row = tl.program_id(0).to(tl.int64)
    live = True
    if DEVICE_ROWS:
        live = row < tl.load(rows_ptr)
    token = tl.load(token_idx_ptr + row, mask=live, other=0).to(tl.int64)
    weight = 1.0
    if weighted:
        weight = tl.load(weight_ptr + row, mask=live, other=0.0).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = live & (cols < hidden)
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0), mask=live)


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


@functools.cache
def _is_row_gather_gpu(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 10


def _uses_row_gather(device: torch.device, width: int) -> bool:
    return _ROW_GATHER and width <= _ROW_GATHER_BLOCKS * _BLOCK_H and _is_row_gather_gpu(device)


def _gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    out_width: int,
    valid_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight. Rows are
    ``out_width`` wide, zero past ``src``'s width. With ``valid_rows``, rows from ``valid_rows[0]`` on are skipped."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, out_width), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    weight = weight.contiguous() if weight is not None else None
    inv_map = inv_map.contiguous()
    if _uses_row_gather(src.device, out_width):
        _gather_row_reduce_kernel[(n_out,)](
            src,
            src if weight is None else weight,
            inv_map,
            out,
            inv_map if valid_rows is None else valid_rows,
            src.shape[0],
            hidden,
            out_width,
            int(weight is not None),
            TOP_K=top_k,
            K_PAD=triton.next_power_of_2(top_k),
            BLOCK_H=_BLOCK_H,
            BLOCKS=triton.cdiv(out_width, _BLOCK_H),
            DEVICE_ROWS=valid_rows is not None,
        )
        return out
    _gather_reduce_kernel[(n_out, triton.cdiv(hidden, _BLOCK_H))](
        src,
        src if weight is None else weight,
        inv_map,
        out,
        src.shape[0],
        hidden,
        out_width,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=_BLOCK_H,
    )
    if out_width > hidden:
        out[:, hidden:].zero_()
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    out_width: int | None = None,
    valid_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``. With ``out_width`` (at
    least ``src``'s width) the rows are laid out at that width with zeros past ``src``'s, and the result is a view of
    ``src``'s width over them, its row stride ``out_width``: a transport that pads its rows takes the storage as is."""
    hidden = src.shape[-1]
    width = hidden if out_width is None else out_width
    if width < hidden:
        raise ValueError(f"gather_reduce_rows: out_width {width} is narrower than the source rows' {hidden}.")
    if src.is_cuda:
        out = _gather_reduce(src, inv_map, weight, width, valid_rows)
    else:
        out = padded_gather_reduce(src, inv_map, weight)
        if width > hidden:
            out = torch.nn.functional.pad(out, (0, width - hidden))
    return out if width == hidden else out[:, :hidden]


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``. ``rows``, a
    one-element int32 CUDA tensor, counts the sorted rows to gather; those past it are padding, left unwritten."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        rows: torch.Tensor | None = None,
    ):
        ctx.save_for_backward(inv_map)
        if rows is None or not tokens.is_cuda:
            return tokens.index_select(0, sorted_token_idx)
        n_sorted, hidden = sorted_token_idx.shape[0], tokens.shape[-1]
        if tokens.stride(-1) != 1:
            tokens = tokens.contiguous()
        out = torch.empty((n_sorted, hidden), device=tokens.device, dtype=tokens.dtype)
        if n_sorted:
            grid = (n_sorted, triton.cdiv(hidden, _BLOCK_H))
            _gather_rows_kernel[grid](tokens, sorted_token_idx, out, rows, hidden, tokens.stride(0), BLOCK_H=_BLOCK_H)
        return out

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``, ``w = 1`` with ``weights`` None. Numerically
    the eager ``expert_out * w`` then padded gather-sum, without the intermediate bf16 rounding of each weighted row.
    ``expert_out`` is saved only when ``weights`` needs a gradient, the one gradient that reads it. ``output_unused``
    returns ``out`` uninitialized, for a consumer that reads only the backward. ``rows`` counts the live sorted rows on
    the device, as for :class:`MoEGatherPermute`; the backward leaves the padding's gradients unwritten."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map, output_unused=False, rows=None):
        # The backward kernel indexes both by row with unit strides.
        if weights is not None:
            weights = weights.contiguous()
        ctx.weight_grad = weights is not None and ctx.needs_input_grad[1]
        if ctx.weight_grad or not output_unused:
            expert_out = expert_out.contiguous()
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous(), rows)
        if output_unused:
            return expert_out.new_empty((inv_map.shape[0], expert_out.shape[-1]))
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx, rows = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            if weights is None:
                return gathered, None, None, None, None, None
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None, None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                # Unread unweighted; weighted, the weights arrive at expert_out's dtype, so the binary is the same.
                weights if weights is not None else grad_expert,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                # Unread without a device count.
                sorted_token_idx if rows is None else rows,
                hidden,
                grad_out.stride(0),
                int(weights is not None),
                int(ctx.weight_grad),
                BLOCK_H=_BLOCK_H,
                DEVICE_ROWS=rows is not None,
            )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone, with a device row count
    (on CUDA) and without."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    counted = [torch.full((1,), n_sorted, dtype=torch.int32, device=device)] if device.type == "cuda" else []
    for rows in (None, *counted):
        permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, rows)
        unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map, False, rows)
        # Unweighted with the output unused, as a recompute that replays its combine runs it.
        skipped = MoEWeightedUnpermute.apply(expert_out, None, sorted_token_idx, inv_map, True, rows)
        torch.autograd.grad(
            (permuted.sum() + unpermuted.sum(), skipped),
            (tokens, expert_out, weights),
            (None, torch.zeros_like(skipped)),
        )
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
