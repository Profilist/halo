"""Gradient clipping: the ``clip_grad_norm_`` each parallel mode installs, the true global L2 norm they reduce across
EP/TP/FSDP/PP shards, and the primitives every clip path shares."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten

from halo.distributed.mesh import MeshDim, dp_group, mesh_dim_names, tp_group
from halo.env import env_flag
from halo.hardware import current_device
from halo.kernels.deferred_weight_grads import has_deferred_weight_grads
from halo.models.gradient_checkpointing import current_graph_task
from halo.optimizers.adamw_bf16 import sum_of_squares
from halo.trainers.parallelism.ep_layers import require_ep_config

# The EP clip and grad sweep keep the parameters' structural facts once per wrap: the sweep's split, the FSDP norm's
# group, the optimizer's parameter ids (on). 0 builds them again every step and reads gradient presence for the
# deferring-optimizer check, as before.
EP_CLIP_HOST_CACHE = env_flag("HALO_EP_CLIP_HOST_CACHE", True)
# The clip's squared norm over CUDA gradient shards in one multi-tensor sum-of-squares pass per dtype, at the bandwidth
# AdamWBF16's step reaches, where torch's per-tensor norms run at about a third of it (on). It sums in another order
# than torch's norm of norms, so the norm moves in its last bits; it repeats bit for bit. 0 keeps torch's norms.
CLIP_SUM_OF_SQUARES = env_flag("HALO_CLIP_SUM_OF_SQUARES", True)
# The EP clip's expert squared norm summed on a side stream as the window's last backward ends, ahead of FSDP2's final
# callback, which queues the default stream behind the last reduce-scatters: the sum runs beside them, where the SMs
# idle, and the clip adds it (on). The same kernels over the same gradients. 0 sums it in the clip.
EP_CLIP_EARLY_EXPERT_NORM = env_flag("HALO_EP_CLIP_EARLY_EXPERT_NORM", True)


def require_l2(norm_type, path: str) -> None:
    """Every distributed clip sums squared L2 shard norms across ranks, so any other norm would come back silently
    wrong."""
    if norm_type != 2:
        raise ValueError(
            f"{path} gradient clipping sums squared L2 norms across shards and supports norm_type=2 only, "
            f"got {norm_type}."
        )


def trainable_clip_params(parameters) -> list[nn.Parameter]:
    """``parameters`` may be a module or a one-shot iterable. Returns empty rather than short-circuit: the distributed
    clips issue collectives, so the caller answers with a zero norm."""
    if hasattr(parameters, "parameters"):
        parameters = parameters.parameters()
    return [p for p in parameters if p.requires_grad]


def is_clipping_enabled(max_norm) -> bool:
    """``max_grad_norm <= 0`` or unset disables clipping (HF's convention), where scaling by ``0 / norm`` would zero
    every gradient. transformers' infinite threshold at ``<= 0`` clips nothing either, so it skips the pass."""
    return bool(max_norm) and 0 < max_norm < math.inf


def local_grad_shards(params) -> list[torch.Tensor]:
    """``_foreach`` ops refuse DTensors and plain tensors together."""
    return [g.to_local() if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]


def local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor:
    """This rank's summed squared L2 norms, 0-dim on ``device``, accumulated in fp32 rather than the shard's bf16. An
    empty list returns a zero, since every caller reduces the result across ranks."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)
    if CLIP_SUM_OF_SQUARES and all(shard.is_cuda and shard.is_contiguous() for shard in shards):
        dtypes = sorted({shard.dtype for shard in shards}, key=str)
        return (
            torch.stack([sum_of_squares([s for s in shards if s.dtype == dtype]) for dtype in dtypes]).sum().to(device)
        )
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)


def clip_coefficient(max_norm: float | torch.Tensor, total_norm: torch.Tensor) -> torch.Tensor:
    """``min(1, max_norm / total_norm)``, device-resident. ``nan_to_num`` before the clamp leaves gradients untouched
    on a NaN norm; the epsilon guards an all-zero step, as torch's own clip does."""
    return torch.nan_to_num(max_norm / (total_norm + 1e-6), nan=1.0).clamp(max=1.0)


def scale_shards_to_max_norm_(
    shards: list[torch.Tensor], max_norm: float | torch.Tensor, total_norm: torch.Tensor
) -> None:
    """Scale unconditionally, so no path pays a host sync to decide whether to clip; ``max_norm`` is taken as given for
    the same reason."""
    if shards:
        torch._foreach_mul_(shards, clip_coefficient(max_norm, total_norm))


def stepped_param_ids(trainer, optimizer) -> set[int]:
    """Ids of every parameter ``optimizer`` steps, memoized on ``trainer`` per optimizer object and parameter count,
    which a group added later changes: the walk is host time on every step's critical path."""
    if not EP_CLIP_HOST_CACHE:
        return {id(p) for group in optimizer.param_groups for p in group["params"]}
    count = sum(len(group["params"]) for group in optimizer.param_groups)
    cached, cached_count, ids = getattr(trainer, "_stepped_param_ids_of", (None, 0, None))
    if cached is not optimizer or cached_count != count:
        ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
        trainer._stepped_param_ids_of = (optimizer, count, ids)
    return ids


def _spans_same_ranks(first: dist.ProcessGroup, second: dist.ProcessGroup) -> bool:
    """Whether two groups hold the same ranks in the same order: FSDP2's full-world mesh takes the default group and
    the EP dispatch group a split of it, two objects over one set of ranks."""
    return first is second or dist.get_process_group_ranks(first) == dist.get_process_group_ranks(second)


def pp_clip_grad_norm(parameters, max_norm, norm_type=2) -> torch.Tensor:
    """For a stage whose every parameter is a DTensor, each sharded across exactly one stage's DP group, so the world
    sum of local squared norms is the global one."""
    require_l2(norm_type, "Pipeline-parallel")
    shards = local_grad_shards(trainable_clip_params(parameters))
    local = local_grad_norm_sq(shards, device=current_device())
    dist.all_reduce(local, op=dist.ReduceOp.SUM)
    total_norm = local.sqrt()
    if is_clipping_enabled(max_norm):
        scale_shards_to_max_norm_(shards, max_norm, total_norm)
    return total_norm


class GradientClippingMixin:
    def _install_ep_clip(self) -> None:
        """A model without EP layers here skipped EP patching and its experts would drift apart silently, so it raises
        at install, as does a missing EP config."""
        if not self._ep_layers():
            raise RuntimeError(
                "EP gradient clipping is being installed on a model with no EP-patched layers, so expert "
                "gradient synchronization will not work and experts on different ranks would silently "
                "diverge. Load the model with EP patching (via load_distributed_model), or drop "
                "expert_parallel_size for a dense model."
            )
        require_ep_config(self._ep_config)

        def sync(params: list) -> int:
            # Before the norm, so the clip runs on fully-synced grads and matches on every rank.
            expert_divisor = self._run_deferred_grad_sweep()
            # EP+TP: TP-average replicated grads first, else norms / the shared expert drift across the TP axis.
            if self.parallelism_config.is_tp_mode:
                self._sync_tp_replicated_grads(self._non_expert_params(params))
            return expert_divisor

        self.accelerator.clip_grad_norm_ = self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)
        ep_cfg = self._ep_config
        # Only where the sweep leaves the expert gradients as the backward left them, or divides them in place.
        early = ep_cfg.runs_post_backward_sweep and not ep_cfg.sweep_reduces_across_replicas
        if EP_CLIP_EARLY_EXPERT_NORM and early and is_clipping_enabled(self.args.max_grad_norm):
            # Prepended, so the outputs' hooks fire, and queue, ahead of those FSDP2's root registers after it.
            self._top_level_model().register_forward_hook(self._hook_outputs_for_expert_norm, prepend=True)

    def _install_tp_clip(self) -> None:
        """TP mixes DTensor params with plain replicated ones, which accelerate's ``torch._foreach_norm`` refuses
        together. Replicated grads are TP-averaged first, else the weights and the norm diverge across the TP group."""
        self.accelerator.clip_grad_norm_ = self._global_norm_clip(
            "Tensor-parallel", self._sync_tp_replicated_grads, defer_to_optimizer=False
        )

    def _install_qlora_clip(self) -> None:
        """Run the QLoRA DP average, a post-backward sweep, ahead of the norm, so every rank clips by the
        same coefficient instead of its own local one."""
        base_clip = self.accelerator.clip_grad_norm_

        def qlora_clip_grad_norm_(parameters, max_norm, norm_type=2):
            self._sync_qlora_grads()
            return base_clip(parameters, max_norm, norm_type)

        self.accelerator.clip_grad_norm_ = qlora_clip_grad_norm_

    def _global_norm_clip(self, path: str, sync: Callable[[list], int | None], *, defer_to_optimizer: bool):
        """A ``clip_grad_norm_`` that runs ``sync``, then clips to the global L2 norm; with ``defer_to_optimizer`` the
        coefficient goes to :meth:`_grad_scale_deferring_optimizer` instead of a pass over the grads. ``sync`` returns
        the expert divide it left to the optimizer, if any, which the norm then applies."""

        def clip_grad_norm_(parameters, max_norm, norm_type=2) -> torch.Tensor:
            require_l2(norm_type, path)
            params = trainable_clip_params(parameters)
            # Structural, never grad-presence: the sync and the norm issue collectives.
            if not params:
                return torch.tensor(0.0, device=current_device())
            expert_divisor = sync(params) or 1
            global_norm = self._compute_global_grad_norm(params, expert_divisor)
            # Device-resident: reading the norm back stalls the launch queue.
            if not is_clipping_enabled(max_norm):
                return global_norm
            deferred = self._grad_scale_deferring_optimizer(params) if defer_to_optimizer else None
            if deferred is not None:
                deferred.defer_grad_scale(clip_coefficient(float(max_norm), global_norm))
            else:
                scale_shards_to_max_norm_(local_grad_shards(params), float(max_norm), global_norm)
            return global_norm

        return clip_grad_norm_

    def _grad_scale_deferring_optimizer(self, params: list):
        """Only an optimizer exposing ``defer_grad_scale`` (AdamWBF16) whose parameters with gradients are exactly the
        clipped ones qualifies; any other set would leave a clipped parameter unclipped or scale one the clip did not
        select."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer wrapper
        if optimizer is None or not hasattr(optimizer, "defer_grad_scale"):
            return None
        # Equal parameter sets have equal subsets with gradients: only differing sets read gradient presence.
        if EP_CLIP_HOST_CACHE and {id(p) for p in params} == stepped_param_ids(self, optimizer):
            return optimizer
        clipped = {id(p) for p in params if p.grad is not None}
        stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
        return optimizer if clipped == stepped else None

    def _compute_global_grad_norm(self, params: list[nn.Parameter], expert_divisor: int = 1) -> torch.Tensor:
        """COLLECTIVE. Each bucket reduces over the group that tiles its shards once. Every reduce is gated on config,
        never on which grads exist; under PP each is stage-scoped and the chain sum adds the disjoint stages. The
        expert bucket's squared norm is divided by ``expert_divisor`` squared, a power-of-two divide its grads still
        owe the optimizer."""
        device = current_device()
        shards = self._bucket_grad_shards(params)
        # A bucket this layout does not reduce never joins the total, so it is not normed.
        total_norm_sq = local_grad_norm_sq(shards["other"], device=device)
        ep_cfg = self._ep_config
        fsdp_group = None
        fsdp_norm_sq = None
        if self._device_mesh is not None:
            total_norm_sq = total_norm_sq + self._reduce_shard_norm_buckets(
                *(local_grad_norm_sq(shards[name], device=device) for name in ("tp1d", "tp2d", "dp"))
            )
        elif self._fsdp_wrapped:
            fsdp_norm_sq = local_grad_norm_sq(shards["fsdp_full"], device=device)
            fsdp_group = (
                self._memoized_param_ids("fsdp_norm_group", self._fsdp_norm_group)
                if EP_CLIP_HOST_CACHE
                else self._fsdp_norm_group()
            )

        # The EP config holds the expert groups; a dense TP run has none and no expert bucket.
        coalesced_fsdp_ep = (
            fsdp_norm_sq is not None
            and ep_cfg is not None
            and ep_cfg.expert_tp_size <= 1
            and ep_cfg.dispatch_ep_group is not None
            and fsdp_group is not None
            and _spans_same_ranks(fsdp_group, ep_cfg.dispatch_ep_group)
        )
        if fsdp_norm_sq is not None and not coalesced_fsdp_ep:
            dist.all_reduce(fsdp_norm_sq, op=dist.ReduceOp.SUM, group=fsdp_group)
            total_norm_sq = total_norm_sq + fsdp_norm_sq

        if ep_cfg is not None:
            expert_norm_sq = self._take_early_expert_norm_sq(shards["expert"], expert_divisor)
            if expert_norm_sq is None:
                expert_norm_sq = local_grad_norm_sq(shards["expert"], device=device)
            if expert_divisor > 1:
                # A power-of-two scale is exact, so this is the squared norm of the divided grads in the normal range.
                expert_norm_sq = expert_norm_sq / expert_divisor**2
            if coalesced_fsdp_ep:
                # The same ranks tile both buckets: sum locally first to issue one all-reduce instead of two.
                combined = fsdp_norm_sq + expert_norm_sq
                dist.all_reduce(combined, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
                total_norm_sq = total_norm_sq + combined
            else:
                if ep_cfg.expert_tp_size > 1 and ep_cfg.expert_tp_group is not None:
                    dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.expert_tp_group)
                if ep_cfg.dispatch_ep_group is not None:
                    dist.all_reduce(expert_norm_sq, op=dist.ReduceOp.SUM, group=ep_cfg.dispatch_ep_group)
                total_norm_sq = total_norm_sq + expert_norm_sq

        if self._pp_chain_group is not None:
            dist.all_reduce(total_norm_sq, op=dist.ReduceOp.SUM, group=self._pp_chain_group)
        return total_norm_sq.sqrt()

    def _hook_outputs_for_expert_norm(self, module, args, output) -> None:
        if torch.is_grad_enabled():
            for tensor in tree_flatten(output)[0]:
                if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                    tensor.register_hook(self._queue_early_expert_norm)

    def _queue_early_expert_norm(self, grad: torch.Tensor) -> None:
        task = current_graph_task()
        if self.accelerator.sync_gradients and getattr(self, "_early_expert_norm_task", None) != task:
            self._early_expert_norm_task = task
            torch.autograd.Variable._execution_engine.queue_callback(self._sum_expert_squares_early)

    def _sum_expert_squares_early(self) -> None:
        """A final callback of the window's last backward: the expert bucket's squared norm, over the gradients the
        clip will read in its order, on a side stream that waits for the backward's work. None while a deferred
        weight-gradient window is open, whose own callback, queued after this one, would add into them."""
        if has_deferred_weight_grads():
            return
        expert_ids = self._get_sharded_expert_param_ids()
        params = (p for p in self._top_level_model().parameters() if p.requires_grad and id(p) in expert_ids)
        shards = [g._local_tensor if isinstance(g, DTensor) else g for g in (p.grad for p in params) if g is not None]
        stream = getattr(self, "_expert_norm_stream", None)
        if stream is None and torch.cuda.is_available():
            stream = self._expert_norm_stream = torch.cuda.Stream()
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            norm_sq = local_grad_norm_sq(shards, device=current_device())
        self._early_expert_norm = (norm_sq, [id(shard) for shard in shards], stream)

    def _take_early_expert_norm_sq(self, shards: list[torch.Tensor], expert_divisor: int) -> torch.Tensor | None:
        """The squared norm :meth:`_sum_expert_squares_early` summed, once the current stream waits for it; ``None``
        where it summed none or over other gradients than ``shards``, or where the sweep may have divided them in place
        since, which only its deferred divide (``expert_divisor`` above 1) rules out."""
        early, self._early_expert_norm = getattr(self, "_early_expert_norm", None), None
        if early is None:
            return None
        norm_sq, grad_ids, stream = early
        if stream is not None:
            torch.cuda.current_stream().wait_stream(stream)
            norm_sq.record_stream(torch.cuda.current_stream())
        return norm_sq if expert_divisor > 1 and grad_ids == [id(shard) for shard in shards] else None

    def _fsdp_norm_group(self) -> dist.ProcessGroup | None:
        """The ``fsdp_full`` bucket's group, off the first non-expert DTensor *parameter*, which exists in identical
        order on every rank (unlike the first non-None grad); without one, the stage group, never a cross-stage
        reduce."""
        expert_ids = self._get_sharded_expert_param_ids()
        sharded = next(
            (p for p in self._top_level_model().parameters() if id(p) not in expert_ids and isinstance(p, DTensor)),
            None,
        )
        return self._pp_stage_group if sharded is None else self._fsdp_shard_group(sharded.device_mesh)

    def _bucket_grad_shards(self, params: list[nn.Parameter]) -> dict[str, list[torch.Tensor]]:
        """Every bucket is declared so an empty one still joins its reduce: ``expert`` (EP/ETP-distributed shards),
        ``fsdp_full`` (EP-only / EP+CP FSDP2, no device mesh), the TP buckets, ``other`` (replicated)."""
        expert_ids = self._get_sharded_expert_param_ids()
        # Plain tensors the TP plan sharded by hand (GptOss sinks): disjoint slices, not replicas.
        tp_sharded_plain_ids = self._tp_sharded_plain_param_ids()
        shards: dict[str, list[torch.Tensor]] = {
            name: [] for name in ("expert", "fsdp_full", "tp1d", "tp2d", "dp", "other")
        }
        for param in params:
            grad = param.grad
            if grad is None:
                continue
            is_dtensor = isinstance(grad, DTensor)
            tp_disjoint = id(param) in tp_sharded_plain_ids
            if id(param) in expert_ids:
                bucket = "expert"
            elif is_dtensor and self._device_mesh is None:
                bucket = "fsdp_full"
            elif is_dtensor or tp_disjoint:
                bucket = self._sharded_grad_bucket(grad, tp_disjoint)
            else:
                bucket = "other"
            shards[bucket].append(grad._local_tensor if is_dtensor else grad)
        return shards

    @staticmethod
    def _sharded_grad_bucket(grad: torch.Tensor, tp_disjoint: bool) -> str:
        """``"tp1d"`` (1D ``tp`` mesh, or a plain TP-disjoint slice under pure TP), ``"tp2d"`` (2D ``(dp, tp)`` mesh,
        or a hand-sliced sink FSDP-sharded over ``dp``), ``"dp"`` (a 1D ``dp`` shard replicated across TP);
        ``tp_disjoint`` separates the last two."""
        dims = mesh_dim_names(getattr(grad, "device_mesh", None))
        if MeshDim.TP in dims:
            return "tp2d" if len(dims) > 1 else "tp1d"
        if tp_disjoint:
            return "tp2d" if dims else "tp1d"
        return "dp"

    def _reduce_shard_norm_buckets(
        self, tp1d_sq: torch.Tensor, tp2d_sq: torch.Tensor, dp_sq: torch.Tensor
    ) -> torch.Tensor:
        """COLLECTIVE. Each bucket summed over the ranks that tile it, and their total: ``tp1d`` over TP, ``dp`` over
        DP, ``tp2d`` over the ``(dp, tp)`` plane, which is the pipeline stage since other stages hold other layers."""
        if (group := tp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp1d_sq, op=dist.ReduceOp.SUM, group=group)
        if (group := dp_group(self._device_mesh)) is not None:
            dist.all_reduce(tp2d_sq, op=dist.ReduceOp.SUM, group=self._pp_stage_group)
            dist.all_reduce(dp_sq, op=dist.ReduceOp.SUM, group=group)
        return tp1d_sq + tp2d_sq + dp_sq

    @staticmethod
    def _fsdp_shard_group(mesh) -> dist.ProcessGroup:
        """The DP group of a 1D full-shard mesh, the ``dp_shard`` sub-group of a 2D HSDP mesh. Any other shape raises
        rather than fall back to the world group, which under PP spans every stage."""
        if mesh.ndim == 1:
            return mesh.get_group()
        dim_names = mesh_dim_names(mesh)
        if MeshDim.DP_SHARD in dim_names:
            return mesh[MeshDim.DP_SHARD].get_group()
        raise RuntimeError(
            f"Cannot pick an FSDP shard group from a {mesh.ndim}D mesh with dims {dim_names}: "
            f"expected a 1D full-shard mesh or a 2D HSDP mesh carrying {MeshDim.DP_SHARD!r}."
        )

    def _has_mixed_mesh_grads(self, model) -> bool:
        """Always ``False``: HF would send mixed DTensor/plain gradients to its own per-mesh norm, bypassing the
        EP/TP/QLoRA clips that carry the global norm and the grad sweeps."""
        return False
