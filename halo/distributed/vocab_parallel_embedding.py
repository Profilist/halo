"""The input embedding served vocab-parallel from FSDP2's dim-0 row shards (``HALO_VOCAB_PARALLEL_EMBED``): FSDP2 keeps
the sharded weight and never gathers it. Each rank looks every rank's tokens up in its own rows, then sums every rank's
gradient for those rows into its sharded gradient, over a process group of the embedding's own."""

import functools
import logging
from collections.abc import Container

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.fsdp._fully_shard._fsdp_collectives import _get_gradient_divide_factors
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.tensor import DTensor

from halo.env import env_flag, env_positive_int, nccl_timeout
from halo.fallbacks import record_fallback
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.mtp.head import find_mtp_head
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# On, a plain 1-D FSDP2 wrap serves its input embedding vocab-parallel. The forward keeps the dense lookup's bits; the
# weight gradient is one fp32 sum over every rank's tokens, rounded once, where FSDP2 rounds each rank's sum first.
VOCAB_PARALLEL_EMBED = env_flag("HALO_VOCAB_PARALLEL_EMBED", True)
# Declared tokens per device per forward up to which it serves: past it the gathered gradient rows outweigh the dense
# reduce-scatter.
VOCAB_PARALLEL_EMBED_MAX_TOKENS = env_positive_int("HALO_VOCAB_PARALLEL_EMBED_MAX_TOKENS", 8192)

# Set on the FSDP2 parameter group of a served embedding, which nothing may all-gather.
_GROUP_MARK = "halo_vocab_parallel_embedding"


class _VocabShard:
    """This rank's rows of the embedding: its FSDP2 parameter, the process group its lookups travel on, and the static
    token budget every rank pads a forward to, so each collective has one size on every rank."""

    def __init__(
        self, module: nn.Embedding, group: FSDPParamGroup, process_group: dist.ProcessGroup, budget: int
    ) -> None:
        (self.fsdp_param,) = group.fsdp_params
        self.group = group
        self.process_group = process_group
        self.world = process_group.size()
        self.rank = process_group.rank()
        self.rows, self.hidden = self.fsdp_param.sharded_size
        self.budget = budget
        self.compute_dtype = group.mp_policy.param_dtype or module.weight.dtype
        self.padding_idx = module.padding_idx
        first = self.rank * self.rows
        owned = self.padding_idx is not None and first <= self.padding_idx < first + self.rows
        # The padding row in this shard's numbering, -1 where another shard holds it, as embedding backward takes it.
        self.local_padding_idx = self.padding_idx - first if owned else -1

    def weight(self) -> torch.Tensor:
        """This rank's rows in the compute dtype, off FSDP2's sharded parameter: the module attribute is whatever a
        gather last registered."""
        return self.fsdp_param.sharded_param.to_local().to(self.compute_dtype)

    def gather_weight(self) -> torch.Tensor:
        """COLLECTIVE over the shard's process group: the whole table in the compute dtype."""
        local = self.weight().contiguous()
        table = local.new_empty(self.world * self.rows, self.hidden)
        dist.all_gather_into_tensor(table, local, group=self.process_group)
        return table

    def accumulate(self, summed: torch.Tensor) -> None:
        """``summed``, this shard's fp32 gradient summed over every rank's tokens, averaged as FSDP2's reduce would and
        set or added into the sharded gradient as its reduce does, its post-accumulate hooks run. Raises where FSDP2
        would no longer reduce this group with a plain average (a divide factor or forced sum set since the wrap)."""
        group = self.group
        factors = _get_gradient_divide_factors(
            group._reduce_scatter_process_group,
            None,
            group.mp_policy.reduce_dtype or self.compute_dtype,
            summed.device.type,
            group.gradient_divide_factor,
            group.force_sum_reduction_for_comms,
        )
        if factors[:3] != (None, None, dist.ReduceOp.AVG):
            raise RuntimeError(
                f"The vocab-parallel input embedding averages its gradient over {self.world} ranks, but its FSDP2 "
                f"group now reduces with divide factors {factors[:3]} (set_gradient_divide_factor or "
                f"set_force_sum_reduction_for_comms ran after the wrap). Unset HALO_VOCAB_PARALLEL_EMBED for this run."
            )
        sharded = self.fsdp_param.sharded_param
        grad = summed.mul_(1.0 / self.world).to(sharded.dtype)
        if sharded.grad is None:
            sharded.grad = self.fsdp_param.to_sharded_dtensor(grad)
        else:
            sharded.grad._local_tensor += grad
        for hook in (getattr(sharded, "_post_accumulate_grad_hooks", None) or {}).values():
            hook(sharded)


class _VocabParallelLookup(torch.autograd.Function):
    """``F.embedding`` over the whole table, served from every rank's rows. The weight's gradient goes into the sharded
    gradient (:meth:`_VocabShard.accumulate`) in every backward, a no-sync microstep's included, and autograd gets
    none."""

    @staticmethod
    def forward(ctx, ids: torch.Tensor, weight: DTensor, shard: _VocabShard) -> torch.Tensor:
        count = ids.numel()
        if count > shard.budget:
            raise ValueError(
                f"The vocab-parallel input embedding got {count} tokens in one forward, past the run's declared "
                f"{shard.budget} per device (rows per forward times the row-length cap), which every rank pads its "
                f"tokens to. Declare the larger budget (per_device_train_batch_size, max_length) or unset "
                f"HALO_VOCAB_PARALLEL_EMBED."
            )
        flat = ids.new_full((shard.budget,), -1)
        flat[:count] = ids.reshape(-1)
        gathered = flat.new_empty(shard.world * shard.budget)
        dist.all_gather_into_tensor(gathered, flat, group=shard.process_group)
        local = gathered - shard.rank * shard.rows
        owned = (local >= 0) & (local < shard.rows)
        rows = shard.weight().index_select(0, torch.where(owned, local, 0))
        rows.masked_fill_(~owned.unsqueeze(1), 0)
        out = rows.new_empty(shard.budget, shard.hidden)
        # Exact: each token's row is one rank's value plus zeros.
        dist.reduce_scatter_tensor(out, rows, op=dist.ReduceOp.SUM, group=shard.process_group)
        # Tokens of other shards and the padding sum into an extra row past this shard's, which the backward drops.
        ctx.save_for_backward(torch.where(owned, local, shard.rows))
        ctx.shard, ctx.count = shard, count
        return out[:count].view(*ids.shape, shard.hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        (index,) = ctx.saved_tensors
        shard = ctx.shard
        padded = grad.new_zeros(shard.budget, shard.hidden, dtype=shard.compute_dtype)
        padded[: ctx.count] = grad.reshape(ctx.count, shard.hidden)
        gathered = padded.new_empty(shard.world * shard.budget, shard.hidden)
        dist.all_gather_into_tensor(gathered, padded, group=shard.process_group)
        # Embedding backward sums each row's tokens in a fixed order, where index_add_ would race on CUDA.
        summed = torch.ops.aten.embedding_dense_backward(
            gathered.float(), index, shard.rows + 1, shard.local_padding_idx, False
        )
        shard.accumulate(summed[: shard.rows])
        return None, None, None


def _lookup(shard: _VocabShard, ids: torch.Tensor) -> torch.Tensor:
    weight = shard.fsdp_param.sharded_param
    if torch.is_grad_enabled() and weight.requires_grad:
        return _VocabParallelLookup.apply(ids, weight, shard)
    # Grad mode is alike on every rank, so every rank gathers here together, at any token count.
    return F.embedding(ids, shard.gather_weight(), shard.padding_idx)


def _refuse_gather(group: FSDPParamGroup, *unused, **unused_kwargs) -> None:
    raise RuntimeError(
        f"FSDP2 group {group!r} serves the input embedding vocab-parallel (HALO_VOCAB_PARALLEL_EMBED) from its shards "
        f"and is never all-gathered, but something asked to unshard it. Skip the groups is_vocab_parallel_group "
        f"marks, or unset HALO_VOCAB_PARALLEL_EMBED."
    )


def _skip_post_backward(*unused) -> None:
    """The group holds no unsharded gradient to reduce; FSDP2's own would read the never-gathered unsharded parameter
    on a no-sync microstep."""


def _refusal(
    model: nn.Module,
    module: nn.Module | None,
    embed_backbone: nn.Module,
    dp_mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy,
    ignored_params: Container[nn.Parameter],
    forward_tokens: int,
) -> str | None:
    """Why ``model``'s input embedding keeps FSDP2's dense path, or None. Reads only what every rank of ``dp_mesh``
    shares."""
    if not isinstance(module, nn.Embedding) or type(module).forward is not nn.Embedding.forward:
        return "the input embedding is missing or not a plain nn.Embedding"
    if isinstance(module, FSDPModule) or "forward" in vars(module):
        return "the embedding is already wrapped or its forward replaced"
    if module.sparse or module.max_norm is not None or module.scale_grad_by_freq:
        return "the embedding is sparse, renormed or frequency-scaled"
    if not module.weight.requires_grad:
        return "the embedding is frozen"
    if isinstance(module.weight, DTensor):
        return "the embedding weight is already a DTensor (tensor parallel)"
    if module is embed_backbone or not any(child is module for child in embed_backbone.modules()):
        return "the embedding sits outside the module FSDP2 shards it with"
    if sum(param is module.weight for _, param in model.named_parameters(remove_duplicate=False)) > 1:
        return "the output head shares its weight"
    if find_mtp_head(model) is not None:
        return "an MTP head embeds again"
    if config_declares_multimodality(getattr(model, "config", None)):
        return "a multimodal config"
    if module.weight in ignored_params:
        return "FSDP2 leaves the weight out"
    if dp_mesh is None:
        return "no data-parallel mesh"
    if dp_mesh.ndim != 1:
        return f"the data-parallel mesh is {dp_mesh.ndim}-D (HSDP)"
    world = dp_mesh.size()
    if world < 2:
        return "one data-parallel rank"
    if world != dist.get_world_size():
        return (
            f"the data-parallel mesh holds {world} of {dist.get_world_size()} ranks (a pipeline stage, a TP or EP "
            f"partition), and the embedding's own group would split the world's communicator on these ranks alone"
        )
    if module.num_embeddings % world:
        return f"{module.num_embeddings} rows do not split evenly over {world} ranks"
    if not 0 < forward_tokens <= VOCAB_PARALLEL_EMBED_MAX_TOKENS:
        return (
            f"the declared {forward_tokens} tokens per forward are undeclared or past "
            f"HALO_VOCAB_PARALLEL_EMBED_MAX_TOKENS ({VOCAB_PARALLEL_EMBED_MAX_TOKENS})"
        )
    ranks = dp_mesh.mesh.flatten().tolist()
    if ranks != sorted(ranks):
        return "the mesh orders its ranks other than their process group does"
    reduce_dtype = mp_policy.reduce_dtype or mp_policy.param_dtype or module.weight.dtype
    factors = _get_gradient_divide_factors(dp_mesh.get_group(), None, reduce_dtype, module.weight.device.type)
    if factors[:3] != (None, None, dist.ReduceOp.AVG):
        return f"FSDP2 would reduce with divide factors {factors[:3]}, not a plain average"
    return None


def find_vocab_parallel_embedding(
    model: nn.Module,
    embed_backbone: nn.Module,
    dp_mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy,
    ignored_params: Container[nn.Parameter],
    forward_tokens: int,
) -> nn.Embedding | None:
    """Under :data:`VOCAB_PARALLEL_EMBED`, ``model``'s input embedding where a wrap of ``embed_backbone`` over
    ``dp_mesh`` with ``mp_policy`` can serve it vocab-parallel at ``forward_tokens`` per forward, else None, with the
    reason logged as an expected fallback. Decided alike on every rank of ``dp_mesh``."""
    if not VOCAB_PARALLEL_EMBED:
        return None
    get_embeddings = getattr(model, "get_input_embeddings", None)
    module = get_embeddings() if get_embeddings is not None else None
    refusal = _refusal(model, module, embed_backbone, dp_mesh, mp_policy, ignored_params, forward_tokens)
    if refusal is not None:
        record_fallback(
            "vocab-parallel-embed", "the input embedding keeps FSDP2's dense path: %s", refusal, expected=True
        )
        return None
    return module


def is_vocab_parallel_group(group: FSDPParamGroup) -> bool:
    """Whether ``group`` holds an embedding :func:`install_vocab_parallel_embedding` serves, which is never gathered."""
    return getattr(group, _GROUP_MARK, False)


def install_vocab_parallel_embedding(module: nn.Embedding, dp_mesh: DeviceMesh, forward_tokens: int) -> None:
    """COLLECTIVE over ``dp_mesh``, which spans the world and builds the embedding's own process group, so its lookups
    never queue behind FSDP2's gathers and reduces. Serve ``module``, which ``fully_shard`` just wrapped alone and
    :func:`find_vocab_parallel_embedding` admitted, vocab-parallel from its shard at ``forward_tokens`` per forward:
    its FSDP2 forward hooks go, so nothing gathers it or registers its backward hooks, its group refuses an unshard,
    and the parameter stays FSDP2's sharded one for the optimizer, the clip and checkpoints. Idempotent."""
    if getattr(module.forward, "func", None) is _lookup:
        return
    state = module._get_fsdp_state()
    group = state._fsdp_param_group
    state._pre_forward_hook_handle.remove()
    state._post_forward_hook_handle.remove()
    setattr(group, _GROUP_MARK, True)
    group.unshard = functools.partial(_refuse_gather, group)
    group.post_backward = _skip_post_backward
    process_group = dist.new_group(dp_mesh.mesh.flatten().tolist(), timeout=nccl_timeout())
    shard = _VocabShard(module, group, process_group, forward_tokens)
    module.forward = functools.partial(_lookup, shard)
    if is_global_main_process():
        logger.info(
            f"    - Input embedding served vocab-parallel: {shard.rows} of {module.num_embeddings} rows per rank over "
            f"{shard.world} ranks, {forward_tokens} tokens per forward"
        )
