"""The non-expert spine of an EP run replicated on every rank instead of sharded by FSDP2, for short forwards
(``HALO_EP_REPLICATE_SPINE``, off by default).

At a few thousand tokens per device a step is bound by the host, and FSDP2's per-unit hooks, all-gather and copies cost
more than its sharding saves. Replicated, the spine's parameters stay plain tensors, and each trainable one takes the
post-accumulate hook the EP router and shared expert use: an all-reduce issued in the backward and finished as the
step's forward and backward exit. Every rank then holds the whole spine's parameters, gradients and optimizer state.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.state import GradientState

from halo.distributed.grad_reduce import reduce_grad_after_backward
from halo.env import env_flag, env_non_negative_int
from halo.runtime.collectives import nccl_safe_broadcast

logger = logging.getLogger(__name__)

# Off by default until measured; on, an eligible EP run replicates its spine.
REPLICATE_SPINE = env_flag("HALO_EP_REPLICATE_SPINE", False)
# Tokens per device per forward up to which the spine replicates: the short-forward bound FSDP2's units use.
REPLICATE_SPINE_MAX_TOKENS = env_non_negative_int("HALO_EP_REPLICATE_SPINE_MAX_TOKENS", 4096)
# Extra memory per rank the replication may take, in GiB: what the spine's FSDP2 shards would have saved.
REPLICATE_SPINE_GIB = env_non_negative_int("HALO_EP_REPLICATE_SPINE_GIB", 16)
# Per trainable parameter, the bytes a replica holds besides the weight: its gradient and two optimizer moments, each
# counted at the parameter's own size (AdamWBF16's moments are its dtype; fp32 moments of a bf16 weight count double).
_STATE_COPIES = 3


def spine_extra_bytes(spine: Sequence[nn.Parameter], dp_size: int) -> int:
    """Bytes per rank replication adds over FSDP2 sharding ``spine`` ``dp_size`` ways: each weight, and for a trainable
    one its gradient and optimizer state, held whole instead of as one shard."""
    whole = sum(p.numel() * p.element_size() * (1 + (_STATE_COPIES if p.requires_grad else 0)) for p in spine)
    return whole - whole // max(dp_size, 1)


def spine_replication_refusal(
    parallelism_config, ep_config, spine: Sequence[nn.Parameter], *, multimodal: bool, quantized_base: bool
) -> str | None:
    """Why this run keeps the spine under FSDP2, or None to replicate it. Every input is the same on every rank, so
    every rank decides alike without a collective."""
    pc = parallelism_config
    if not REPLICATE_SPINE:
        return "HALO_EP_REPLICATE_SPINE is off"
    if pc.is_pp_mode or pc.is_cp_mode or pc.is_tp_mode:
        return "pipeline, context or tensor parallelism"
    if pc.expert_tp_size > 1:
        return "expert tensor parallelism"
    if pc.experts_fsdp_managed:
        return "FSDP-managed experts"
    if pc.use_hsdp:
        return "HSDP"
    if pc.fp32_non_ep_params:
        return "fp32 non-expert masters, which FSDP2 computes in bf16 and a replica would compute in fp32"
    if quantized_base:
        return "a quantized base"
    if multimodal:
        return "a multimodal model, whose branches may leave a parameter without a gradient on some ranks"
    if not (ep_config.uses_backward_grad_hooks and ep_config.has_grad_sync_peers):
        return "a topology whose gradients the deferred sweep syncs (several EP groups or rank blocks)"
    tokens = pc.forward_token_budget
    if not 0 < tokens <= REPLICATE_SPINE_MAX_TOKENS:
        return f"{tokens or 'undeclared'} tokens per forward, over HALO_EP_REPLICATE_SPINE_MAX_TOKENS"
    extra = spine_extra_bytes(spine, pc.stage_world_size)
    if extra > REPLICATE_SPINE_GIB << 30:
        return f"{extra / 2**30:.1f} GiB of extra memory per rank, over HALO_EP_REPLICATE_SPINE_GIB"
    return None


def _dp_average_hook(ep_config):
    """The EP router's gradient hook, for a spine parameter: on the window's last microbatch, ``all_reduce(SUM)`` over
    the DP scope divided by its size, issued in the backward and finished as the step's forward and backward exit."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce

    def spine_grad_hook(param):
        if param.grad is not None and GradientState().sync_gradients:
            reduce_grad_after_backward(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)

    return spine_grad_hook


def replicate_spine(spine: Sequence[nn.Parameter], ep_config) -> list:
    """COLLECTIVE over the world. Start every replica from rank 0's weights and hook each trainable parameter's
    gradient into the DP average; returns the hook handles. Every rank must accumulate the same parameters in the same
    order each step, as the hooks reduce in that order."""
    with torch.no_grad():
        for param in spine:
            nccl_safe_broadcast(param.data, src=0)
    hook = _dp_average_hook(ep_config)
    return [param.register_post_accumulate_grad_hook(hook) for param in spine if param.requires_grad]
