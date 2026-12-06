"""Keeping FA4's output and log-sum-exp from a reentrant checkpoint's first pass for its recompute, where FA4's own
backward then runs on them in place of the forward kernel. Only plain softmax attention through the dense entry point
keeps, on the FA4 releases whose backward context the replay lays out; any other call runs as is."""

from __future__ import annotations

import functools
import importlib.metadata
import inspect
import logging
from collections.abc import Callable
from types import SimpleNamespace

import torch

from halo.models.attention.fa4_entry_points import install_fa4_entry_point_wrapper
from halo.models.gradient_checkpointing import recompute_keep
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_OUTPUT_KEEP_ATTR = "_halo_fa4_output_keep"
# The flash-attn-4 releases whose ``FlashAttnFunc`` saves and reads the context :class:`_ReplayedAttention` lays out.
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
# What the autograd function's forward puts on its context, read by its backward, beside the saved tensors.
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


class _ReplayedAttention(torch.autograd.Function):
    """FA4's backward under the output and log-sum-exp a first pass computed: ``function``, the autograd function the
    entry point applies, runs its own backward on a context laid out as its forward leaves it."""

    @staticmethod
    def forward(ctx, function, attributes, q, k, v, out, lse):
        ctx.function, ctx.attributes = function, attributes
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        q, k, v, out, lse = ctx.saved_tensors
        # The forward's saved layout: q, k, v, qv, out, lse, p, row_max, o_lo, gather_kv_indices, learnable_sink.
        saved = (q, k, v, None, out, lse, None, None, None, None, None)
        gradients = ctx.function.backward(SimpleNamespace(saved_tensors=saved, **ctx.attributes), dout, dlse)
        return None, None, gradients[0], gradients[1], gradients[2], None, None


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


def _keep_size(arguments: dict) -> tuple[int, int]:
    """The output's and the log-sum-exp's bytes, and the forward's FLOPs: ``4·Lq·Lk·heads·dim`` per sequence, half of
    it causal."""
    q, k, v = arguments["q"], arguments["k"], arguments["v"]
    heads, dim, value_dim = q.shape[-2], q.shape[-1], v.shape[-1]
    queries = q.numel() // (heads * dim)
    nbytes = queries * heads * (value_dim * q.element_size() + 4)
    flops = 4 * queries * k.shape[1] * heads * dim // (2 if arguments["causal"] else 1)
    return nbytes, flops


def _with_output_keep(original: Callable, varlen: bool) -> Callable:
    """The dense entry point keeping for a planned layer; the varlen one, which a batch-1 row takes, as is."""
    if varlen:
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
            attributes = {name: arguments.get(name) for name in _CONTEXT_ARGUMENTS} | {"shared_kv": False}
            out, lse = _ReplayedAttention.apply(
                interface.FlashAttnFunc, attributes, arguments["q"], arguments["k"], arguments["v"], out, lse
            )
            # As the entry point returns: the log-sum-exp only where the caller asked for it.
            return out, (lse if arguments["return_lse"] else None)
        nbytes, flops = _keep_size(arguments)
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
