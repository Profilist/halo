"""The routed-expert FFN ``out[t] = sum_k w * act(x[t] @ W_up[e]) @ W_down[e]`` with an ungated activation, on quack's
varlen grouped GEMMs: the received rows gathered inside the up projection, the activation in its epilogue, the down
projection's backward with the activation and routing-weight gradients in its epilogue, and each weight gradient as a
varlen-K GEMM gathering the same rows. Kernel configs are pinned per GPU and each launch plan is built once per operand
layout, as quack keys its autotuner and plans on every shape and the routing gives nearly every call a new one."""

from __future__ import annotations

import contextlib
import functools
import itertools
from collections.abc import Iterator
from typing import NamedTuple

import torch
import torch.nn.functional as F

from halo.env import env_flag, env_non_negative_int
from halo.fallbacks import record_fallback
from halo.kernels.deferred_weight_grads import defer_weight_grad
from halo.kernels.lowp.blocked_mxfp8 import (
    dequantize_rows,
    gather_mxfp8_rows,
    nan_carrier,
    quantize_rows,
    quantize_weights,
    varlen_scales,
)
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.quack_blockscaled_varlen import patch_quack_blockscaled_varlen_epilogues
from halo.kernels.quack_if_rewrite import scope_quack_if_rewrite

# quack activation names, by the activation Halo detects on the experts.
EXPERT_FFN_ACTIVATIONS = ("relu_sq",)
# On where it applies; 0 keeps torch's grouped GEMMs. On 8x B200 the Lightning reference row ran 1.017x on it at
# 1024x1 (~380 rows per local expert), 1.015x at 2048x1, 1.029x at 4096x1, 1.031x at 8192x1, 1.052x at 16384x1 and
# 1.087x at 8192x6 (~18k).
EXPERT_FFN_ENABLED = env_flag("HALO_EP_QUACK_EXPERT_FFN", True)
# MXFP8 operands for the up projection, the down projection and the input gradient (the activation gradient and both
# weight gradients stay bf16), where a layer receives at least EXPERT_FFN_MXFP8_MIN_ROWS rows per expert on average.
# On by default with the MXFP8 dispatch and Mamba projections: +8.41% at 8192x6 and +7.17% at 32768x1 on 8x B200.
EXPERT_FFN_MXFP8 = env_flag("HALO_EP_QUACK_EXPERT_FFN_MXFP8", True)
EXPERT_FFN_MXFP8_MIN_ROWS = env_non_negative_int("HALO_EP_QUACK_EXPERT_FFN_MXFP8_MIN_ROWS", 4096)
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
# Tile N of each MXFP8 GEMM on SM100/SM103, on 256-row tiles of a 2-CTA cluster (block-scaled 2-CTA MMAs take 256).
_SM100_MXFP8_TILES = {"mxfp8_up": 256, "mxfp8_down": 256, "mxfp8_dgrad": 256}
# Bytes allocated from the base of each B operand of a varlen-K weight-gradient GEMM, the one operand our calls load
# through quack's ragged TMA view (gathered A takes cp.async): quack 0.6.4's partial-tile load of it reads up to
# ~127.5 KiB from the base whatever the operand's size (quack#243), and faults where that runs into unmapped memory.
# The rows read past the operand go unused. 128 KiB plus a margin of 32.
_RAGGED_TMA_REACH_BYTES = 160 * 1024
# quack 0.6.4 launches its SM100 GEMMs with programmatic dependent launch, and their scheduler and A-index warps read
# cu_seqlens and A_idx before griddepcontrol_wait (quack#206); expert_ffn writes both right before its first GEMM, so
# a kernel started early could read them unwritten. Every kernel here is compiled without it.
_WITHOUT_PDL = (("use_pdl", False),)

# quack's name for the block-scaled operand format of :mod:`halo.kernels.lowp.blocked_mxfp8`.
MXFP8_FORMAT = "mxfp8_e4m3"

# quack's launch plan per operand layout (dtypes, contiguous dims, flags), built on its first call: a plan holds no
# size, as the compiled kernels take every extent at launch, so later calls replay it at any row counts.
_launch_plans: dict[tuple, object] = {}
# Holds one entry once a warm-up turned the path off.
_disabled: list[bool] = []


class _Quack(NamedTuple):
    gemm_tuned: object
    run_gemm_plan: object
    linear_act_mod: object
    dact_mod: object
    config_cls: type
    gemm_module: object
    compile_gemm_kernel: object
    jit_cache: object
    gemm_epilogue: object
    tile_store: type
    scale_store: type
    act_fn_map: dict


@functools.lru_cache(maxsize=1)
def _quack() -> _Quack | None:
    """None when quack-kernels is not installed (a bare host); an install that fails to import raises."""
    try:
        from quack import gemm as gemm_module  # noqa: PLC0415
        from quack.activation import act_fn_map  # noqa: PLC0415
        from quack.cache import jit_cache  # noqa: PLC0415
        from quack.epilogue.frontend import gemm_epilogue  # noqa: PLC0415
        from quack.epilogue.library import dact_mod, linear_act_mod  # noqa: PLC0415
        from quack.epilogue.ops import TileStore  # noqa: PLC0415
        from quack.epilogue.quantize_out import BlockScaleFactorStore  # noqa: PLC0415
        from quack.gemm import run_gemm_plan  # noqa: PLC0415
        from quack.gemm_config import GemmConfig  # noqa: PLC0415
        from quack.gemm_interface import gemm_tuned  # noqa: PLC0415
        from quack.gemm_tvm_ffi_utils import compile_gemm_kernel  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith(("quack", "cutlass")):
            raise
        record_fallback(
            "quack-missing",
            "quack-kernels does not import (%s): the EP layers take torch's grouped path, without the quack expert "
            "FFN, "
            "its MXFP8 GEMMs or the MXFP8 dispatch",
            exc,
            expected=False,
        )
        return None
    scope_quack_if_rewrite()
    return _Quack(
        gemm_tuned,
        run_gemm_plan,
        linear_act_mod,
        dact_mod,
        GemmConfig,
        gemm_module,
        compile_gemm_kernel,
        jit_cache,
        gemm_epilogue,
        TileStore,
        BlockScaleFactorStore,
        act_fn_map,
    )


@contextlib.contextmanager
def _attribute_set(owner: object, name: str, value: object) -> Iterator[None]:
    saved = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, saved)


def _without_pdl(gemm) -> None:
    for name, value in _WITHOUT_PDL:
        setattr(gemm, name, value)


@functools.cache
def _compile_gemm_without_pdl():
    """quack's plain-GEMM compile with :data:`_WITHOUT_PDL` set on the kernel object before it traces, under a compile
    cache of its own (quack's keys it by its arguments, which hold no such flag)."""
    quack = _quack()
    compile_gemm = quack.gemm_module._compile_gemm.__wrapped__

    def compile_gemm_without_pdl(*args, **kwargs):
        kernel = functools.partial(quack.compile_gemm_kernel, post_init=_without_pdl)
        with _attribute_set(quack.gemm_module, "compile_gemm_kernel", kernel):
            return compile_gemm(*args, **kwargs)

    return quack.jit_cache(compile_gemm_without_pdl)


@functools.cache
def _epilogue_mods(activation: str) -> tuple:
    """quack's epilogue modules for the up projection with ``activation`` in its epilogue and for the down projection's
    backward with the activation's and routing weight's gradients in its epilogue, as quack's gemm_act and gemm_dact
    build them."""
    quack = _quack()
    act = quack.linear_act_mod(
        activation, gated=False, has_c=False, has_rowvec=False, has_colvec=False, sr=False, has_alpha=False
    )
    return act, quack.dact_mod(activation, has_scale=True, has_reduce=True)


@functools.cache
def _mxfp8_up_mod(activation: str):
    """The MXFP8 up projection's epilogue module, on block-scaled operands (quack's mod path takes them over varlen-M
    groups once :func:`patch_quack_blockscaled_varlen_epilogues` lifts it): the pre-activation, and ``act(preact)``
    quantized from the fp32 accumulator along N for the down projection, into ``mPostRows`` and its scales
    ``mPostScales``."""
    quack = _quack()
    patch_quack_blockscaled_varlen_epilogues()
    act = quack.act_fn_map[activation]

    @quack.gemm_epilogue(
        outputs=(quack.tile_store("mPostRows", quant=quack.scale_store("mPostScales", output="mPostRows")),)
    )
    def up_mxfp8(acc):
        return {"D": acc, "mPostRows": act(acc)}

    return up_mxfp8


@functools.cache
def _configs(device: torch.device) -> dict | None:
    """Each GEMM's pinned config on ``device``, None off SM100/SM103. Built once, so the forward reads no capability per
    call and quack, which keys a pinned config's plans by identity, finds them again."""
    major, minor = torch.cuda.get_device_capability(device)
    if major != 10:
        record_fallback(
            "quack-expert-ffn-off:gpu",
            "%s is SM%d%d, and the quack expert FFN runs on SM100/SM103 only: the EP layers take torch's grouped "
            "path, without its MXFP8 GEMMs or the MXFP8 dispatch",
            device,
            major,
            minor,
            expected=True,
        )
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
        for role, (tile_n, tma_gather) in {
            **_SM100_TILES,
            **{role: (tile_n, False) for role, tile_n in _SM100_MXFP8_TILES.items()},
        }.items()
    }


def supports_quack_expert_ffn(device: torch.device, activation: str | None) -> bool:
    """Whether :func:`expert_ffn` can run here: a CUDA device with pinned configs (SM100/SM103), quack installed, an
    activation it fuses, and no warm-up that turned the path off."""
    if _disabled or activation not in EXPERT_FFN_ACTIVATIONS or device.type != "cuda":
        return False
    return _quack() is not None and _configs(device) is not None


def disable_quack_expert_ffn() -> None:
    """The path off for the rest of the process, for a GPU that cannot build its kernels."""
    _disabled.append(True)


def _layout(tensor: torch.Tensor | None) -> tuple | None:
    """What a launch plan reads off an operand besides its sizes: the dtype and which dims are contiguous."""
    return None if tensor is None else (tensor.dtype, tuple(stride == 1 for stride in tensor.stride()))


def _gemm(a, b, out, config, *, cu_seqlens_m=None, cu_seqlens_k=None, a_idx=None, scales=None) -> torch.Tensor:
    """``out = a @ b`` on a pinned config: varlen over M (``b`` per group ``[G, K, N]``) or over K (``out`` per group).
    ``scales``, ``(SFA, SFB)`` in quack's blocked layout, makes ``a`` and ``b`` MXFP8 (:mod:`blocked_mxfp8`)."""
    quack = _quack()
    key = ("gemm", id(config), cu_seqlens_k is None, a_idx is None, _layout(a), _layout(b), _layout(out))
    blockscaled = {} if scales is None else {"SFA": scales[0], "SFB": scales[1]}
    plan = _launch_plans.get(key)
    if plan is None:
        formats = {} if scales is None else {"bs_format_a": MXFP8_FORMAT, "bs_format_b": MXFP8_FORMAT}
        # quack's own path builds and launches the plan, on a cache of plans of its own and the compile above.
        with (
            _attribute_set(quack.gemm_module, "_gemm_plan_cache", {}),
            _attribute_set(quack.gemm_module, "_compile_gemm", _compile_gemm_without_pdl()),
        ):
            _launch_plans[key] = quack.gemm_tuned.fn(
                a,
                b,
                out,
                cu_seqlens_m=cu_seqlens_m,
                cu_seqlens_k=cu_seqlens_k,
                A_idx=a_idx,
                config=config,
                **blockscaled,
                **formats,
            )[-1]
    else:
        # A varlen GEMM's B crosses as (n, k): quack relabels a (k, n) B at trace time for dense GEMMs only.
        quack.run_gemm_plan(
            plan,
            a,
            b.mT,
            out,
            None,
            cu_seqlens_m=cu_seqlens_m,
            cu_seqlens_k=cu_seqlens_k,
            A_idx=a_idx,
            **blockscaled,
        )
    return out


def _epilogue_gemm(mod, a, b, c, out: dict, config, cu_seqlens, a_idx, *, scales=None, **operands) -> dict:
    """``mod``'s varlen-M GEMM gathering ``a``'s rows (or taking them in order, ``a_idx`` None) into the buffers ``out``
    names; returns its reduces, finalized. The reduce partials are sized per call, by the slot count. ``scales``,
    ``(SFA, SFB)``, makes ``a`` and ``b`` MXFP8, as in :func:`_gemm`."""
    key = ("epilogue", id(mod), id(config), a_idx is None, _layout(a), _layout(b), _layout(c))
    key += tuple(sorted((name, _layout(tensor)) for name, tensor in {**out, **operands}.items()))
    blockscaled = {} if scales is None else {"SFA": scales[0], "SFB": scales[1]}
    plan = _launch_plans.get(key)
    if plan is None:
        gemm = type(mod).gemm
        formats = {} if scales is None else {"bs_format_a": MXFP8_FORMAT, "bs_format_b": MXFP8_FORMAT}

        def gemm_without_pdl(self, *args, post_init_attrs=(), **kwargs):
            return gemm(self, *args, post_init_attrs=(*post_init_attrs, *_WITHOUT_PDL), **kwargs)

        with _attribute_set(type(mod), "gemm", gemm_without_pdl):
            plan = _launch_plans[key] = mod.plan(
                a,
                b,
                c,
                out=out,
                config=config,
                cu_seqlens_m=cu_seqlens,
                A_idx=a_idx,
                **blockscaled,
                **formats,
                **operands,
            )
    rows = a.shape[0] if a_idx is None else a_idx.shape[0]
    scratch = mod._alloc_sinks(
        {}, (rows,), b.shape[-1], config, a.device, scales is not None, num_seqs=cu_seqlens.shape[0] - 1
    )
    plan.run(a, b, c, out=out, scratch=scratch, cu_seqlens_m=cu_seqlens, A_idx=a_idx, **blockscaled, **operands)
    return {name: mod._finalize_sink(name, partials, cu_seqlens, plan.gemm_plan) for name, partials in scratch.items()}


def _rows_with_tail(like: torch.Tensor) -> torch.Tensor:
    """An uninitialized ``like``-shaped ``[rows, width]`` tensor allocated at least :data:`_RAGGED_TMA_REACH_BYTES` from
    its base, for an output a varlen-K GEMM later reads as B."""
    rows, width = like.shape
    reach_rows = -(-_RAGGED_TMA_REACH_BYTES // (width * like.element_size()))
    return like.new_empty((max(rows, reach_rows), width))[:rows]


def _up_projection(x, up_w, a_idx, cu_seqlens, activation, configs, *, with_activation: bool):
    """``(preact, postact)`` of the gathered rows' up projection; postact None without the activation."""
    rows, width = a_idx.shape[0], up_w.shape[-1]
    preact = x.new_empty((rows, width))
    if not with_activation:
        return _gemm(x, up_w, preact, configs["up"], cu_seqlens_m=cu_seqlens, a_idx=a_idx), None
    postact = x.new_empty((rows, width))
    act = _epilogue_mods(activation)[0]
    _epilogue_gemm(act, x, up_w, None, {"D": preact, "mAuxOut": postact}, configs["up"], cu_seqlens, a_idx)
    return preact, postact


def _mxfp8_up_projection(x, up_w, a_idx, cu_seqlens, activation, configs, *, with_activation: bool, mxfp8_recv=None):
    """As :func:`_up_projection` on MXFP8 operands: one pass gathers (and quantizes when bf16) the rows (quack's
    block-scaled GEMMs take no row gather), and the GEMM writes preact and, with the activation, ``act(preact)`` as the
    down projection's MXFP8 operand ``(rows, scales)`` from its epilogue."""
    if mxfp8_recv is not None:
        rows, rows_scales = gather_mxfp8_rows(*mxfp8_recv, rows=a_idx, cu_seqlens=cu_seqlens)
    else:
        rows, rows_scales = quantize_rows(x, rows=a_idx, cu_seqlens=cu_seqlens)
    weight, weight_scales = quantize_weights(up_w, dim=-2)
    slots, width = a_idx.shape[0], up_w.shape[-1]
    preact = torch.empty((slots, width), dtype=up_w.dtype, device=up_w.device)
    if not with_activation:
        scales = (rows_scales, weight_scales)
        return _gemm(rows, weight, preact, configs["mxfp8_up"], cu_seqlens_m=cu_seqlens, scales=scales), None
    post = torch.empty((slots, width), dtype=rows.dtype, device=up_w.device)
    post_scales = varlen_scales(slots, cu_seqlens.shape[0] - 1, width, up_w.device)
    _epilogue_gemm(
        _mxfp8_up_mod(activation),
        rows,
        weight,
        None,
        {"D": preact, "mPostRows": post},
        configs["mxfp8_up"],
        cu_seqlens,
        None,
        scales=(rows_scales, weight_scales),
        mPostScales=post_scales,
    )
    return preact, (post, post_scales)


def _down_projection(postact, down_w, cu_seqlens, configs, *, mxfp8: bool) -> torch.Tensor:
    """``postact @ W_down`` per group; ``postact`` is ``(rows, scales)`` under ``mxfp8``."""
    if not mxfp8:
        out = postact.new_empty((postact.shape[0], down_w.shape[-1]))
        return _gemm(postact, down_w, out, configs["down"], cu_seqlens_m=cu_seqlens)
    rows, rows_scales = postact
    weight, weight_scales = quantize_weights(down_w, dim=-2)
    out = torch.empty((rows.shape[0], down_w.shape[-1]), dtype=down_w.dtype, device=rows.device)
    return _gemm(
        rows, weight, out, configs["mxfp8_down"], cu_seqlens_m=cu_seqlens, scales=(rows_scales, weight_scales)
    )


def _input_grad_rows(grad_preact, up_w, cu_seqlens, configs, *, mxfp8: bool) -> torch.Tensor:
    """``grad_preact @ W_upᵀ`` per group, the received rows' gradient before the gather-reduce. Under ``mxfp8`` one
    pass quantizes the activation gradient: writing it from dact's epilogue instead cost that GEMM more than the pass
    (0.82 ms against 0.34 at 18k rows per expert on one B200), as dact's epilogue already bounds it."""
    out = grad_preact.new_empty((grad_preact.shape[0], up_w.shape[-2]))
    if not mxfp8:
        return _gemm(grad_preact, up_w.transpose(-2, -1), out, configs["dgrad"], cu_seqlens_m=cu_seqlens)
    rows, rows_scales = quantize_rows(grad_preact, cu_seqlens=cu_seqlens)
    weight, weight_scales = quantize_weights(up_w, dim=-1)
    return _gemm(
        rows, weight.mT, out, configs["mxfp8_dgrad"], cu_seqlens_m=cu_seqlens, scales=(rows_scales, weight_scales)
    )


def _down_weight_grad(grad_out, weighted_act, down_w, a_idx, cu_seqlens, config) -> torch.Tensor:
    """Per group gᵀ @ (w * act), written transposed into W_down's [G, M, N] layout."""
    grad_down = torch.empty_like(down_w)
    _gemm(grad_out.t(), weighted_act, grad_down.transpose(-2, -1), config, cu_seqlens_k=cu_seqlens, a_idx=a_idx)
    return grad_down


def _up_weight_grad(x, grad_preact, up_w, a_idx, cu_seqlens, config, mxfp8_recv=None) -> torch.Tensor:
    if mxfp8_recv is not None:
        x = dequantize_rows(*mxfp8_recv, width=up_w.shape[-2])
    grad_up = torch.empty_like(up_w)
    _gemm(x.t(), grad_preact, grad_up, config, cu_seqlens_k=cu_seqlens, a_idx=a_idx)
    return grad_up


class _ExpertFFN(torch.autograd.Function):
    """See :func:`expert_ffn`. Saves the received rows, the up projection's pre-activation and the indices; the
    backward rebuilds the weighted activation in the down projection's ``dact`` epilogue."""

    @staticmethod
    def forward(
        ctx,
        x,
        weights,
        up_w,
        down_w,
        a_idx,
        cu_seqlens,
        inv_map,
        activation,
        output_unused,
        out_width,
        preact,
        kept,
        mxfp8,
        valid_rows,
        mxfp8_recv,
    ):
        configs = _configs(x.device)
        if preact is None:
            if mxfp8:
                preact, postact = _mxfp8_up_projection(
                    x,
                    up_w,
                    a_idx,
                    cu_seqlens,
                    activation,
                    configs,
                    with_activation=not output_unused,
                    mxfp8_recv=mxfp8_recv,
                )
            else:
                x_bf16 = dequantize_rows(*mxfp8_recv, width=up_w.shape[-2]) if mxfp8_recv is not None else x
                preact, postact = _up_projection(
                    x_bf16, up_w, a_idx, cu_seqlens, activation, configs, with_activation=not output_unused
                )
        if kept is not None:
            kept["preact"] = preact
        saved_x = x if mxfp8_recv is None else x.new_empty(0)
        ctx.save_for_backward(saved_x, weights, up_w, down_w, a_idx, cu_seqlens, inv_map, preact)
        ctx.activation, ctx.configs, ctx.out_width, ctx.mxfp8, ctx.valid_rows, ctx.mxfp8_recv = (
            activation,
            configs,
            out_width,
            mxfp8,
            valid_rows,
            mxfp8_recv,
        )
        if output_unused:
            return nan_carrier((inv_map.shape[0], down_w.shape[-1]), down_w.dtype, down_w.device)
        expert_out = _down_projection(postact, down_w, cu_seqlens, configs, mxfp8=mxfp8)
        return gather_reduce_rows(expert_out, inv_map, weights, out_width=out_width, valid_rows=valid_rows)

    @staticmethod
    def backward(ctx, grad_out):
        x, weights, up_w, down_w, a_idx, cu_seqlens, inv_map, preact = ctx.saved_tensors
        configs = ctx.configs
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        # d(preact) = w * (g @ W_downᵀ) * act'(preact); the weighted activation w * act(preact), which the down
        # projection's weight gradient reads; dw = <g @ W_downᵀ, act(preact)> = <g, act(preact) @ W_down>.
        grad_preact, weighted_act = _rows_with_tail(preact), _rows_with_tail(preact)
        grad_weights = _epilogue_gemm(
            _epilogue_mods(ctx.activation)[1],
            grad_out,
            down_w.transpose(-2, -1),
            preact,
            {"D": grad_preact, "mAuxOut": weighted_act},
            configs["dact"],
            cu_seqlens,
            a_idx,
            mColVecBroadcast=weights,
        )["mColVecReduce"]
        down = functools.partial(
            _down_weight_grad, grad_out, weighted_act, down_w, a_idx, cu_seqlens, configs["wgrad"]
        )
        up = functools.partial(
            _up_weight_grad, x, grad_preact, up_w, a_idx, cu_seqlens, configs["wgrad"], ctx.mxfp8_recv
        )
        grad_down = down() if ctx.needs_input_grad[3] and not defer_weight_grad(ctx, 3, down) else None
        grad_up = up() if ctx.needs_input_grad[2] and not defer_weight_grad(ctx, 2, up) else None
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_rows = _input_grad_rows(grad_preact, up_w, cu_seqlens, configs, mxfp8=ctx.mxfp8)
            grad_x = gather_reduce_rows(grad_rows, inv_map, out_width=ctx.out_width, valid_rows=ctx.valid_rows)
        grad_w = grad_weights.to(weights.dtype) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w, grad_up, grad_down, None, None, None, None, None, None, None, None, None, None, None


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
    out_width: int | None = None,
    preact: torch.Tensor | None = None,
    kept: dict | None = None,
    mxfp8: bool = False,
    valid_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[t] = sum_j w[j] * act(x[t] @ up_w[e_j]) @ down_w[e_j]`` over the sorted slots ``j = inv_map[t, :]`` of
    received row ``t``. ``sorted_token_idx``/``weights`` are the slots' rows and routing weights sorted by expert,
    ``offs`` the int32 group ends, ``up_w``/``down_w`` ``[G, K, M]``/``[G, M, K]``. ``x`` may be a receive's NaN carrier
    (:func:`~halo.kernels.lowp.blocked_mxfp8.nan_carrier`) holding its packed MXFP8 rows as ``_halo_mxfp8_recv``, which
    then stand in for its rows. ``output_unused`` returns ``out`` as a NaN carrier and computes only the up projection
    the backward reads, for a recompute whose combine is replayed;
    ``preact``, a first pass's up projection of the same rows, stands in for it there. ``kept``, a dict, receives the
    up projection under ``"preact"``. ``out_width`` lays ``out`` and ``x``'s gradient at that row width, zero past
    ``x``'s, as views of ``x``'s width (see ``gather_reduce_rows``), for a transport that pads its rows. ``mxfp8`` runs
    the up and down projections and the input gradient on MXFP8 operands quantized per call from the bf16 rows and
    weights (:mod:`halo.kernels.lowp.blocked_mxfp8`); a recompute must pass what its first pass did."""
    if preact is not None and not output_unused:
        raise ValueError("expert_ffn replays a first pass's up projection only where the output goes unused.")
    a_idx = sorted_token_idx.to(torch.int32)
    cu_seqlens = F.pad(offs.to(torch.int32), (1, 0))
    mxfp8_recv = getattr(x, "_halo_mxfp8_recv", None)
    if mxfp8_recv is None and x.numel() and x.stride(0) == 0:
        raise RuntimeError(
            "expert_ffn was handed a receive's NaN carrier without its packed MXFP8 rows: an op between the dispatch "
            "and the expert compute (a slice, a cast, a copy) dropped them. Set HALO_EP_MXFP8_RECV_CACHE=0."
        )
    return _ExpertFFN.apply(
        x,
        weights,
        up_w,
        down_w,
        a_idx,
        cu_seqlens,
        inv_map,
        activation,
        output_unused,
        out_width,
        preact,
        kept,
        mxfp8,
        valid_rows,
        mxfp8_recv,
    )


def warm_expert_ffn(
    num_groups: int,
    hidden: int,
    width: int,
    top_k: int,
    activation: str,
    device: torch.device,
    out_width: int | None = None,
    mxfp8: bool = False,
    precisions: tuple[bool, ...] | None = None,
) -> None:
    """Compile and load every kernel :func:`expert_ffn` launches at ``out_width``, forward with and without its output
    and backward, over one zero row per group, and build their launch plans; both serve every row count. ``mxfp8``
    warms the MXFP8 path's kernels too, as a layer takes either by its receive; ``precisions`` picks the paths (MXFP8
    for True) instead. Call with grad enabled."""
    rows = torch.zeros((num_groups, hidden + 128), device=device, dtype=torch.bfloat16)[:, :hidden]
    x = rows.requires_grad_()
    up_w = torch.zeros((num_groups, hidden, width), device=device, dtype=torch.bfloat16, requires_grad=True)
    down_w = torch.zeros((num_groups, width, hidden), device=device, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.zeros(num_groups, device=device, dtype=torch.float32, requires_grad=True)
    sorted_token_idx = torch.arange(num_groups, device=device)
    offs = torch.arange(1, num_groups + 1, device=device, dtype=torch.int32)
    inv_map = torch.full((num_groups, top_k), num_groups, device=device, dtype=torch.long)
    inv_map[:, 0] = sorted_token_idx
    precisions = precisions if precisions is not None else ((False, True) if mxfp8 else (False,))
    if True in precisions and hidden % 128 == 0:
        with torch.no_grad():
            q_w, packs_w = quantize_rows(rows.contiguous(), packed=True)
            cu_w = F.pad(offs.to(torch.int32), (1, 0))
            gather_mxfp8_rows(q_w, packs_w, rows=sorted_token_idx.to(torch.int32), cu_seqlens=cu_w)
    for precision, output_unused in itertools.product(precisions, (False, True)):
        out = expert_ffn(
            x,
            weights,
            up_w,
            down_w,
            sorted_token_idx,
            offs,
            inv_map,
            activation,
            output_unused=output_unused,
            out_width=out_width,
            mxfp8=precision,
        )
        torch.autograd.grad(out, (x, weights, up_w, down_w), torch.zeros_like(out))
    # The gather-reduce of a sync-free receive, which skips the rows past its count: forward weighted, backward not.
    valid_rows = torch.tensor([num_groups], dtype=torch.int32, device=device)
    expert_rows = torch.zeros((num_groups, hidden), device=device, dtype=torch.bfloat16)
    gather_reduce_rows(expert_rows, inv_map, weights.detach(), out_width=out_width, valid_rows=valid_rows)
    gather_reduce_rows(expert_rows, inv_map, out_width=out_width, valid_rows=valid_rows)
