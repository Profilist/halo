"""Keeping FA4's output and log-sum-exp from a reentrant checkpoint's first pass for its recompute, where FA4's own
backward then runs on them in place of the forward kernel. Only plain softmax attention keeps, through either entry
point (the varlen one under ``HALO_FA4_VARLEN_OUTPUT_KEEP``), on the FA4 releases whose backward context the replay
lays out; any other call runs as is."""

from __future__ import annotations

import functools
import importlib.metadata
import inspect
import logging
from collections.abc import Callable
from types import SimpleNamespace

import torch

from halo.env import env_flag
from halo.models.attention.fa4_entry_points import install_fa4_entry_point_wrapper
from halo.models.gradient_checkpointing import recompute_keep
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_OUTPUT_KEEP_ATTR = "_halo_fa4_output_keep"
# The flash-attn-4 releases whose ``FlashAttnFunc`` and ``FlashAttnVarlenFunc`` save and read the context
# :class:`_ReplayedAttention` lays out.
REPLAYED_FA4_RELEASES = ("4.0.0b37",)
# Each argument's value under which FA4's backward reads only q, k, v, the output and its log-sum-exp.
_PLAIN_ARGUMENTS = {
    "qv": None,
    "gather_kv_indices": None,
    "page_table": None,
    "learnable_sink": None,
    "score_mod": None,
    "score_mod_bwd": None,
    "mask_mod": None,
    "aux_tensors": None,
    "aux_scalars": None,
    "block_sparse_tensors": None,
    "block_sparse_tensors_bwd": None,
    "gather_bwd_recompute_p": False,
    "gather_bwd_token_chunk": None,
}
# What both autograd functions' forwards put on their contexts, read by their backwards, beside the saved tensors.
_CONTEXT_ARGUMENTS = (
    "softmax_scale",
    "causal",
    "window_size",
    "softcap",
    "deterministic",
    "return_lse",
    "score_mod",
    "score_mod_bwd",
    "mask_mod",
    "aux_scalars",
    "block_sparse_tensors_bwd",
    "gather_bwd_recompute_p",
    "gather_bwd_token_chunk",
)
# Beside those, what the varlen function's forward puts on its context, and saves after the dense layout.
_VARLEN_CONTEXT_ARGUMENTS = ("max_seqlen_q", "max_seqlen_k", "min_seqlen_k")
_VARLEN_SAVED_ARGUMENTS = ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k")


class _ReplayedAttention(torch.autograd.Function):
    """FA4's backward under the output and log-sum-exp a first pass computed: ``function``, the autograd function the
    entry point applies, runs its own backward on a context laid out as its forward leaves it."""

    @staticmethod
    def forward(ctx, function, attributes, saved_after, q, k, v, out, lse):
        ctx.function, ctx.attributes, ctx.saved_after = function, attributes, saved_after
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        q, k, v, out, lse = ctx.saved_tensors
        # The forward's saved layout: q, k, v, qv, out, lse, p, row_max, o_lo, gather_kv_indices, learnable_sink, then
        # the varlen function's lengths.
        saved = (q, k, v, None, out, lse, None, None, None, None, None, *ctx.saved_after)
        gradients = ctx.function.backward(SimpleNamespace(saved_tensors=saved, **ctx.attributes), dout, dlse)
        return None, None, None, gradients[0], gradients[1], gradients[2], None, None


def _is_plain(arguments: dict) -> bool:
    q, k = arguments["q"], arguments["k"]
    return (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and k is not arguments["v"]
        and all(
            arguments.get(name, default) is None if default is None else arguments.get(name, default) == default
            for name, default in _PLAIN_ARGUMENTS.items()
        )
    )


def _keep_size(arguments: dict, varlen: bool) -> tuple[int, int]:
    """The output's and the log-sum-exp's bytes, and the forward's FLOPs: ``4·Lq·Lk·heads·dim`` per sequence, half of
    it causal, a varlen call's keys bounded by its longest sequence where the call passes it as an integer."""
    q, k, v = arguments["q"], arguments["k"], arguments["v"]
    heads, dim, value_dim = q.shape[-2], q.shape[-1], v.shape[-1]
    queries = q.numel() // (heads * dim)
    nbytes = queries * heads * (value_dim * q.element_size() + 4)
    if varlen:
        bound = arguments.get("max_seqlen_k")
        keys = bound if isinstance(bound, int) else k.shape[0]
    else:
        keys = k.shape[1]
    flops = 4 * queries * keys * heads * dim // (2 if arguments["causal"] else 1)
    return nbytes, flops


def _replay_layout(arguments: dict, varlen: bool) -> tuple[dict, tuple]:
    """The context's attributes and the saved tensors after the dense layout."""
    attributes = {name: arguments.get(name) for name in _CONTEXT_ARGUMENTS}
    attributes["shared_kv"] = False
    if not varlen:
        return attributes, ()
    attributes.update({name: arguments.get(name) for name in _VARLEN_CONTEXT_ARGUMENTS})
    return attributes, tuple(arguments.get(name) for name in _VARLEN_SAVED_ARGUMENTS)


def uses_fa4_varlen_output_keep() -> bool:
    return env_flag("HALO_FA4_VARLEN_OUTPUT_KEEP", True)


def _with_output_keep(original: Callable, varlen: bool) -> Callable:
    """The varlen entry point is returned as is under ``HALO_FA4_VARLEN_OUTPUT_KEEP=0``."""
    if varlen and not uses_fa4_varlen_output_keep():
        return original
    from flash_attn.cute import interface  # noqa: PLC0415 — optional, Blackwell-only dependency

    try:
        release = importlib.metadata.version("flash-attn-4")
    except importlib.metadata.PackageNotFoundError:
        release = "of no recorded release"
    if release not in REPLAYED_FA4_RELEASES:
        if is_global_main_process():
            logger.warning(
                f"flash-attn-4 {release} is not a release FA4's output keep lays out its backward context for "
                f"({', '.join(REPLAYED_FA4_RELEASES)}): its recompute runs the forward kernel again."
            )
        return original
    function = interface.FlashAttnVarlenFunc if varlen else interface.FlashAttnFunc
    signature = inspect.signature(original)

    @functools.wraps(original)
    def keeping(*args, **kwargs):
        keep = recompute_keep(keeping)
        if not keep.first_pass and keep.kept is None:
            with keep.timed():
                return original(*args, **kwargs)
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        arguments = call.arguments
        if not _is_plain(arguments):
            return original(*args, **kwargs)
        if keep.kept is not None:
            out, lse = keep.kept
            if out.shape[:-1] != arguments["q"].shape[:-1]:
                raise RuntimeError(
                    f"FA4's output keep: the recompute's query {tuple(arguments['q'].shape)} is not the first pass's "
                    f"(output {tuple(out.shape)}), so the recompute took another path than its first pass."
                )
            attributes, saved_after = _replay_layout(arguments, varlen)
            out, lse = _ReplayedAttention.apply(
                function, attributes, saved_after, arguments["q"], arguments["k"], arguments["v"], out, lse
            )
            # As the entry point returns: the log-sum-exp only where the caller asked for it.
            return out, (lse if arguments["return_lse"] else None)
        nbytes, flops = _keep_size(arguments, varlen)
        if not keep.holding:
            keep.hold(None, nbytes=nbytes, flops=flops)
            return original(*args, **kwargs)
        returns_lse = arguments["return_lse"]
        out, lse = original(**{**arguments, "return_lse": True})
        keep.hold((out, lse), nbytes=nbytes, flops=flops)
        return out, (lse if returns_lse else None)

    return keeping


def install_fa4_output_keep() -> bool:
    """Whether FA4 is installed, its entry points now keeping for a recompute plan that marks their layer."""
    return install_fa4_entry_point_wrapper(_OUTPUT_KEEP_ATTR, _with_output_keep, "the recompute's output keep")
