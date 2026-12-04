"""Expert selection for MoE routing: top-k over ``scores`` plus up to two selection-only biases, one Triton kernel on
CUDA, returning the indices ``torch.topk(scores + b1 + b2, k, sorted=False)`` returns, in its order."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# Plain top-k routing selects in the kernel; off, torch's bias adds and topk.
TOPK_SELECT_ENABLED = env_flag("HALO_EP_ROUTER_FUSED_TOPK", True)
# Rows of one program: a [rows, padded experts] fp32 tile in registers.
_TILE_ELEMENTS = 2048
# Widest expert count and top-k the kernel takes, past which the caller keeps torch.topk.
MAX_EXPERTS = 1024
MAX_TOP_K = 32


# ``n_rows`` (the step's tokens) changes every step, so it is never specialized on.
@triton.jit(do_not_specialize=["n_rows"])
def _topk_select_kernel(
    scores_ptr,
    first_bias_ptr,
    second_bias_ptr,
    indices_ptr,
    n_rows,
    row_stride,
    N_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_FIRST_BIAS: tl.constexpr,
    HAS_SECOND_BIAS: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, E_PAD)
    row_live = rows < n_rows
    col_live = cols < N_EXPERTS
    mask = row_live[:, None] & col_live[None, :]
    s = tl.load(scores_ptr + rows[:, None] * row_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    # One add per bias, in order, as the torch selection rounds them.
    if HAS_FIRST_BIAS:
        s = s + tl.load(first_bias_ptr + cols, mask=col_live, other=0.0).to(tl.float32)[None, :]
    if HAS_SECOND_BIAS:
        s = s + tl.load(second_bias_ptr + cols, mask=col_live, other=0.0).to(tl.float32)[None, :]
    s = tl.where(col_live[None, :], s, float("-inf"))

    # The k largest, the lowest index first among equal values, as torch.topk's radix select fills its last slots.
    work = s
    picked = cols[None, :] < 0
    kth = tl.max(work, axis=1)
    for _ in tl.static_range(TOP_K):
        kth = tl.max(work, axis=1)
        # Unpicked live columns only, so a row with fewer than k finite scores still picks k distinct experts.
        open_cols = (work == kth[:, None]) & ~picked & col_live[None, :]
        first = tl.min(tl.where(open_cols, cols[None, :], E_PAD), axis=1)
        hit = cols[None, :] == first[:, None]
        picked = picked | hit
        work = tl.where(hit, float("-inf"), work)

    # torch.topk's unsorted order: the picks above the k-th value by index, then those equal to it by index.
    above = picked & (s > kth[:, None])
    level = picked & (s <= kth[:, None])
    above_count = tl.sum(above.to(tl.int32), axis=1)
    slot = tl.where(
        above,
        tl.cumsum(above.to(tl.int32), axis=1) - 1,
        above_count[:, None] + tl.cumsum(level.to(tl.int32), axis=1) - 1,
    )
    slot = tl.where(picked, slot, -1)
    for j in tl.static_range(TOP_K):
        index = tl.sum(tl.where(slot == j, cols[None, :], 0), axis=1)
        tl.store(indices_ptr + rows * TOP_K + j, index.to(tl.int64), mask=row_live)


def supports_topk_select(scores: torch.Tensor, top_k: int) -> bool:
    """Whether :func:`topk_select` runs ``scores`` in its kernel: the knob on, a 2-D fp32 CUDA tensor of at most
    :data:`MAX_EXPERTS` columns and a ``top_k`` of at most :data:`MAX_TOP_K` within them."""
    return (
        TOPK_SELECT_ENABLED
        and scores.is_cuda
        and scores.dim() == 2
        and scores.dtype == torch.float32
        and 1 <= top_k <= min(MAX_TOP_K, scores.shape[1])
        and scores.shape[1] <= MAX_EXPERTS
    )


def topk_select(scores: torch.Tensor, top_k: int, biases: tuple[torch.Tensor | None, ...] = ()) -> torch.Tensor:
    """``torch.topk(scores + biases[0] + biases[1], top_k, dim=-1, sorted=False).indices`` as int64, the same indices in
    the same order: ``scores`` ``[T, E]`` fp32, each bias ``[E]`` or None, added in order in fp32. Two orders torch keeps
    apart are not: a NaN, which it ranks above every number, and ``-0.0``, which it ranks below ``+0.0``; neither
    arises from bounded scores plus finite biases. :func:`supports_topk_select` says where it runs."""
    if len(biases) > 2:
        raise ValueError(f"topk_select takes at most two biases, got {len(biases)}")
    first, second = (*biases, None, None)[:2]
    n_rows, n_experts = scores.shape
    indices = torch.empty((n_rows, top_k), device=scores.device, dtype=torch.long)
    if n_rows == 0:
        return indices
    if scores.stride(-1) != 1:
        scores = scores.contiguous()
    e_pad = triton.next_power_of_2(n_experts)
    rows = max(1, _TILE_ELEMENTS // e_pad)
    _topk_select_kernel[(triton.cdiv(n_rows, rows),)](
        scores,
        scores if first is None else first.contiguous(),
        scores if second is None else second.contiguous(),
        indices,
        n_rows,
        scores.stride(0),
        N_EXPERTS=n_experts,
        E_PAD=e_pad,
        TOP_K=top_k,
        HAS_FIRST_BIAS=first is not None,
        HAS_SECOND_BIAS=second is not None,
        ROWS=rows,
        num_warps=4,
    )
    return indices


def warm_topk_select(num_experts: int, top_k: int, bias_counts: tuple[int, ...], device: torch.device) -> None:
    """Compile :func:`topk_select` for ``num_experts`` and ``top_k`` with each of ``bias_counts`` fp32 biases, so no step
    compiles it; a no-op with the knob off."""
    scores = torch.zeros((1, num_experts), device=device, dtype=torch.float32)
    if not supports_topk_select(scores, top_k):
        return
    bias = torch.zeros(num_experts, device=device, dtype=torch.float32)
    for count in bias_counts:
        topk_select(scores, top_k, (bias,) * count)
