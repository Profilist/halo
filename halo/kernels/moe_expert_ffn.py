"""The routed-expert FFN ``out[t] = sum_k w * act(x[t] @ W_up[e]) @ W_down[e]`` with an ungated activation, on quack's
varlen grouped GEMMs: the received rows gathered inside the up projection, the activation in its epilogue, the down
projection's backward with the activation and routing-weight gradients in its epilogue, and each weight gradient as a
varlen-K GEMM gathering the same rows. Kernel configs are pinned per GPU, as quack's autotuner keys on every shape."""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.kernels.deferred_weight_grads import defer_weight_grad
from halo.kernels.moe_permute import gather_reduce_rows

# quack activation names, by the activation Halo detects on the experts.
EXPERT_FFN_ACTIVATIONS = ("relu_sq",)
# On where it applies; 0 keeps torch's grouped GEMMs. On 8x B200 the Lightning reference row ran 1.087x on it at
# 8192x6 (~18k rows per local expert).
EXPERT_FFN_ENABLED = env_flag("HALO_EP_QUACK_EXPERT_FFN", True)
# Below this many rows per expert on average a layer keeps torch's grouped GEMMs: quack builds a launch plan per new
# operand shape, which every routing is, ~0.5 ms of host time per layer step, more than the GPU time it saves there,
# and short rows are bound by host time. On 8x B200 the Lightning row ran 0.957x on the path at 8192x1 (~3k rows per
# expert); at ep8 and top-6 this bound is ~21.8k tokens per GPU.
EXPERT_FFN_MIN_ROWS_PER_GROUP = 8192
# Per GEMM, (tile N, whether TMA gathers the rows) on SM100/SM103 (B200, B300), every one on 256-row tiles of a 2-CTA
# cluster: measured on one B200 at Lightning's shapes (16 local experts, 2688 -> 1856 -> 2688) over eight tiles of
# quack's SM100 space, picked at ~18k rows per expert (49k tokens per GPU) and within 4% of the best at ~3k rows.
_SM100_TILES = {
    "up": (256, False),
    "down": (256, False),
    "dact": (256, True),
    "dgrad": (224, False),
    "wgrad": (192, False),
}
# Rows allocated after each B operand of a varlen-K weight-gradient GEMM: quack 0.6.4's ragged TMA load of B reads past
# the operand's end (~19 rows at one row per expert), which faults where B ends just before unmapped memory. One K tile
# (quack's default on SM100 at bf16: MMA K 16 x 4) bounds a box started inside B; the rows read there go unused.
_VARLEN_K_B_TAIL_ROWS = 64
# quack keeps a launch plan per operand shape, and the routing gives nearly every call a new one: past this many plans a
# cache is cleared rather than grown for the rest of the run (the compiled kernels sit in a cache below the plans).
_MAX_CACHED_PLANS = 4096


class _Quack(NamedTuple):
    gemm_tuned: object
    gemm_act: object
    gemm_dact: object
    config_cls: type


@functools.lru_cache(maxsize=1)
def _quack() -> _Quack | None:
    """None when quack-kernels is not installed (a bare host); an install that fails to import raises."""
    try:
        from quack.gemm_config import GemmConfig  # noqa: PLC0415
        from quack.gemm_interface import gemm_act, gemm_dact, gemm_tuned  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith(("quack", "cutlass")):
            raise
        return None
    return _Quack(gemm_tuned, gemm_act, gemm_dact, GemmConfig)


@functools.cache
def _plan_caches(activation: str) -> tuple[dict, ...]:
    """The per-shape plan caches the FFN's calls fill: the plain GEMM's, and the call and plan caches of the epilogue
    modules ``gemm_act`` and ``gemm_dact`` build for ``activation``, fetched with their exact arguments."""
    from quack import gemm as quack_gemm  # noqa: PLC0415
    from quack.epilogue.library import dact_mod, linear_act_mod  # noqa: PLC0415

    act = linear_act_mod(
        activation, gated=False, has_c=False, has_rowvec=False, has_colvec=False, sr=False, has_alpha=False
    )
    dact = dact_mod(activation, has_scale=True, has_reduce=True)
    return quack_gemm._gemm_plan_cache, act._call_cache, act._plan_cache, dact._call_cache, dact._plan_cache


def _bound_plan_caches(activation: str) -> None:
    for cache in _plan_caches(activation):
        if len(cache) > _MAX_CACHED_PLANS:
            cache.clear()


@functools.cache
def _configs(capability: tuple[int, int]) -> dict | None:
    """Each GEMM's pinned config, None off SM100/SM103. Built once: quack keys a pinned config's plans by identity."""
    if capability[0] != 10:
        return None
    config_cls = _quack().config_cls
    return {
        role: config_cls(
            tile_m=256,
            tile_n=tile_n,
            cluster_m=2,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=True,
            device_capacity=10,
            use_tma_gather=tma_gather,
        )
        for role, (tile_n, tma_gather) in _SM100_TILES.items()
    }


def supports_quack_expert_ffn(device: torch.device, activation: str | None) -> bool:
    """Whether :func:`expert_ffn` can run here: a CUDA device with pinned configs (SM100/SM103), quack installed and an
    activation it fuses."""
    if activation not in EXPERT_FFN_ACTIVATIONS or device.type != "cuda":
        return False
    return _quack() is not None and _configs(torch.cuda.get_device_capability(device)) is not None


def _gemm(a, b, out, config, *, cu_seqlens_m=None, cu_seqlens_k=None, a_idx=None) -> torch.Tensor:
    """``out = a @ b`` on a pinned config: varlen over M (``b`` per group ``[G, K, N]``) or over K (``out`` per group)."""
    _quack().gemm_tuned.fn(a, b, out, cu_seqlens_m=cu_seqlens_m, cu_seqlens_k=cu_seqlens_k, A_idx=a_idx, config=config)
    return out


def _rows_with_tail(like: torch.Tensor) -> torch.Tensor:
    """An uninitialized ``like``-shaped ``[rows, width]`` tensor with :data:`_VARLEN_K_B_TAIL_ROWS` allocated rows after
    it, for an output a varlen-K GEMM later reads as B."""
    rows, width = like.shape
    return like.new_empty((rows + _VARLEN_K_B_TAIL_ROWS, width))[:rows]


def _up_projection(x, up_w, a_idx, cu_seqlens, activation, configs, *, with_activation: bool):
    """``(preact, postact)`` of the gathered rows' up projection; postact None without the activation."""
    rows, width = a_idx.shape[0], up_w.shape[-1]
    preact = x.new_empty((rows, width))
    if not with_activation:
        return _gemm(x, up_w, preact, configs["up"], cu_seqlens_m=cu_seqlens, a_idx=a_idx), None
    postact = x.new_empty((rows, width))
    _quack().gemm_act(
        x,
        up_w,
        activation=activation,
        preact_out=preact,
        postact_out=postact,
        cu_seqlens_m=cu_seqlens,
        A_idx=a_idx,
        config=configs["up"],
    )
    return preact, postact


def _down_weight_grad(grad_out, weighted_act, down_w, a_idx, cu_seqlens, config) -> torch.Tensor:
    """Per group gᵀ @ (w * act), written transposed into W_down's [G, M, N] layout."""
    grad_down = torch.empty_like(down_w)
    _gemm(grad_out.t(), weighted_act, grad_down.transpose(-2, -1), config, cu_seqlens_k=cu_seqlens, a_idx=a_idx)
    return grad_down


def _up_weight_grad(x, grad_preact, up_w, a_idx, cu_seqlens, config) -> torch.Tensor:
    grad_up = torch.empty_like(up_w)
    _gemm(x.t(), grad_preact, grad_up, config, cu_seqlens_k=cu_seqlens, a_idx=a_idx)
    return grad_up


class _ExpertFFN(torch.autograd.Function):
    """See :func:`expert_ffn`. Saves the received rows, the up projection's pre-activation and the indices; the
    backward rebuilds the weighted activation in the down projection's ``dact`` epilogue."""

    @staticmethod
    def forward(ctx, x, weights, up_w, down_w, a_idx, cu_seqlens, inv_map, activation, output_unused):
        configs = _configs(torch.cuda.get_device_capability(x.device))
        preact, postact = _up_projection(
            x, up_w, a_idx, cu_seqlens, activation, configs, with_activation=not output_unused
        )
        ctx.save_for_backward(x, weights, up_w, down_w, a_idx, cu_seqlens, inv_map, preact)
        ctx.activation, ctx.configs = activation, configs
        if output_unused:
            return x.new_empty((inv_map.shape[0], down_w.shape[-1]))
        expert_out = _gemm(
            postact,
            down_w,
            x.new_empty((postact.shape[0], down_w.shape[-1])),
            configs["down"],
            cu_seqlens_m=cu_seqlens,
        )
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        x, weights, up_w, down_w, a_idx, cu_seqlens, inv_map, preact = ctx.saved_tensors
        configs = ctx.configs
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        # d(preact) = w * (g @ W_downᵀ) * act'(preact); the weighted activation w * act(preact), which the down
        # projection's weight gradient reads; dw = <g @ W_downᵀ, act(preact)> = <g, act(preact) @ W_down>.
        grad_preact, weighted_act, grad_weights = _quack().gemm_dact(
            grad_out,
            down_w.transpose(-2, -1),
            preact,
            activation=ctx.activation,
            dx_out=_rows_with_tail(preact),
            postact_out=_rows_with_tail(preact),
            colvec_scale=weights,
            colvec_reduce=True,
            cu_seqlens_m=cu_seqlens,
            A_idx=a_idx,
            config=configs["dact"],
        )
        down = functools.partial(
            _down_weight_grad, grad_out, weighted_act, down_w, a_idx, cu_seqlens, configs["wgrad"]
        )
        up = functools.partial(_up_weight_grad, x, grad_preact, up_w, a_idx, cu_seqlens, configs["wgrad"])
        grad_down = down() if ctx.needs_input_grad[3] and not defer_weight_grad(ctx, 3, down) else None
        grad_up = up() if ctx.needs_input_grad[2] and not defer_weight_grad(ctx, 2, up) else None
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_rows = x.new_empty((grad_preact.shape[0], up_w.shape[-2]))
            _gemm(grad_preact, up_w.transpose(-2, -1), grad_rows, configs["dgrad"], cu_seqlens_m=cu_seqlens)
            grad_x = gather_reduce_rows(grad_rows, inv_map)
        grad_w = grad_weights.to(weights.dtype) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w, grad_up, grad_down, None, None, None, None, None


def expert_ffn(
    x: torch.Tensor,
    weights: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    offs: torch.Tensor,
    inv_map: torch.Tensor,
    activation: str,
    *,
    output_unused: bool = False,
) -> torch.Tensor:
    """``out[t] = sum_j w[j] * act(x[t] @ up_w[e_j]) @ down_w[e_j]`` over the sorted slots ``j = inv_map[t, :]`` of
    received row ``t``. ``sorted_token_idx``/``weights`` are the slots' rows and routing weights sorted by expert,
    ``offs`` the int32 group ends, ``up_w``/``down_w`` ``[G, K, M]``/``[G, M, K]``. ``output_unused`` returns ``out``
    uninitialized and computes only the up projection the backward reads, for a recompute whose combine is replayed."""
    _bound_plan_caches(activation)
    a_idx = sorted_token_idx.to(torch.int32)
    cu_seqlens = F.pad(offs.to(torch.int32), (1, 0))
    return _ExpertFFN.apply(x, weights, up_w, down_w, a_idx, cu_seqlens, inv_map, activation, output_unused)


def warm_expert_ffn(
    num_groups: int, hidden: int, width: int, top_k: int, activation: str, device: torch.device
) -> None:
    """Compile and load every kernel :func:`expert_ffn` launches, forward with and without its output and backward,
    over one zero row per group; the compiled kernels serve every row count. Call with grad enabled."""
    rows = torch.zeros((num_groups, hidden + 128), device=device, dtype=torch.bfloat16)[:, :hidden]
    x = rows.requires_grad_()
    up_w = torch.zeros((num_groups, hidden, width), device=device, dtype=torch.bfloat16, requires_grad=True)
    down_w = torch.zeros((num_groups, width, hidden), device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.zeros(num_groups, device=device, dtype=torch.float32, requires_grad=True)
    sorted_token_idx = torch.arange(num_groups, device=device)
    offs = torch.arange(1, num_groups + 1, device=device, dtype=torch.int32)
    inv_map = torch.full((num_groups, top_k), num_groups, device=device, dtype=torch.long)
    inv_map[:, 0] = sorted_token_idx
    for output_unused in (False, True):
        out = expert_ffn(
            x, weights, up_w, down_w, sorted_token_idx, offs, inv_map, activation, output_unused=output_unused
        )
        torch.autograd.grad(out, (x, weights, up_w, down_w), torch.zeros_like(out))
    if not all(_plan_caches(activation)):
        raise RuntimeError(
            "The quack expert FFN's calls filled none of the plan caches _plan_caches bounds: this quack build keeps "
            "them elsewhere, and they would grow by a plan per routing for the whole run. Update _plan_caches for it, "
            "or set HALO_EP_QUACK_EXPERT_FFN=0."
        )
