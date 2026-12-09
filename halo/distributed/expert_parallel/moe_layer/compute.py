"""Expert compute for EP MoE layers: GLU combine, per-expert loop and grouped-GEMM paths, weights, kernel warm-up."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import ClassVar

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.activations import ACT2FN

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.capacity import padded_wire_hidden
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.deepep.settings import EP_BOUNDED_SYNC_FREE, EP_GATHER_AT_WIRE_WIDTH
from halo.env import env_flag
from halo.fallbacks import record_fallback
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.gpu_fallback import warm_or_fall_back
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM
from halo.kernels.histogram import warm_bincount
from halo.kernels.lowp.deepgemm import warm_fp8_wgrad
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.spec import LowpSpec
from halo.kernels.moe_expert_ffn import (
    EXPERT_FFN_ENABLED,
    EXPERT_FFN_MXFP8,
    EXPERT_FFN_MXFP8_MIN_ROWS,
    disable_quack_expert_ffn,
    expert_ffn,
    supports_quack_expert_ffn,
    warm_expert_ffn,
)
from halo.kernels.moe_gate_scale import gate_scaled
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, warm_permute_kernels
from halo.kernels.moe_route_sort import (
    RECEIVE_COUNTS_DISAGREE,
    RoutingSort,
    replay_routing_sort,
    sort_routing_by_expert,
    warm_route_sort_kernels,
)
from halo.kernels.row_sum import warm_row_sum
from halo.models.gradient_checkpointing import active_recompute_scope, recompute_keep
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.runtime.collectives import collective_device
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

# Tokens the expert-kernel warmup runs. The kernels do not specialize on their row count
# (``do_not_specialize``), so one count compiles the binary every dispatch size runs.
_WARMUP_TOKENS = 16
# Off (0) keeps a family that opts in (_RECOMPUTE_SKIPS_UNUSED_OUTPUT) computing the expert output its replayed combine
# never reads, the down projection's product and the weighted unpermute's included.
RECOMPUTE_OUTPUT_SKIP = env_flag("HALO_EP_RECOMPUTE_OUTPUT_SKIP", True)
# A reentrant recompute whose routing ids are the first pass's own reuses that pass's expert sort, re-sorting only the
# routing weights, which carry its gradient; off, it sorts again.
ROUTING_SORT_REPLAY = env_flag("HALO_EP_ROUTING_SORT_REPLAY", True)


class EPExpertComputeMixin:
    """Expert compute, mixed into :class:`EPMoELayerBase`, whose construction builds the state annotated here."""

    ep_config: EPConfig
    dispatcher: DeepEPDispatcher
    ep_size: int
    experts_per_rank: int
    expert_start: int
    expert_end: int
    expert_tp_size: int
    expert_tp_rank: int
    fp32_experts: bool
    act_fn: Callable[[torch.Tensor], torch.Tensor]
    _use_grouped_mm: bool
    _expert_kernels_warmed: bool
    _lowp: LowpSpec | None
    _lowp_weight_cacheable: bool
    _expert_lora_attrs: frozenset[str]
    _expert_adapters_enabled: bool
    expert_lora_scaling: float
    expert_lora_dropout: nn.Module

    # Fused GLU-combine kernel, derived from the resolved activation by ``_resolve_activation``; None = eager.
    _fused_glu_mul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    # Whether a reentrant recompute skips the unused expert output. A family opts in only where its FFN ends in its down
    # projection, linear in that projection's input, and its loss checks hold with the routing weight rounded into the
    # activation: without it the reentrant step keeps the no-checkpoint step's bits.
    _RECOMPUTE_SKIPS_UNUSED_OUTPUT: ClassVar[bool] = False

    # The quack name of the activation of an ungated, bias-free expert FFN ``act(x @ up_proj) @ down_proj``, set by a
    # family whose experts are that; None keeps the grouped path on torch's GEMMs.
    _expert_ffn_activation: str | None = None
    # Latched with the kernel warm-up: whether the grouped path may run on :func:`expert_ffn`, and whether a receive
    # past HALO_EP_QUACK_EXPERT_FFN_MXFP8_MIN_ROWS takes its MXFP8 operands there.
    _quack_expert_ffn: bool = False
    _quack_expert_mxfp8: bool = False
    # Whether the dispatch group agreed on those two latches (_agree_expert_kernels).
    _expert_kernels_agreed: bool = False

    def set_lowp_compute(self, lowp: LowpSpec, *, weight_cacheable: bool) -> bool:
        """Set this layer's expert-compute precision from ``lowp``; return whether it applies, False on the
        per-expert loop, where the grouped kernels and their fake-quant never run."""
        self._lowp, self._lowp_weight_cacheable = lowp, weight_cacheable
        return self._use_grouped_mm

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        """The frozen quantized banks this layer computes its experts from: none where its experts are parameters."""
        return ()

    def _resolve_activation(self, source: nn.Module, *, original_layer: nn.Module) -> None:
        """Set ``act_fn`` from ``source``, else by name off ``original_layer`` or its config, and latch the fused combine
        that activation has. Naming none raises, since a default would train another non-linearity."""
        act_fn = getattr(source, "act_fn", None)
        if act_fn is None:
            hidden_act = getattr(original_layer, "hidden_act", None)
            if hidden_act is None:
                hidden_act = getattr(getattr(original_layer, "config", None), "hidden_act", None)
            if hidden_act is None:
                raise AttributeError(
                    f"{type(self).__name__}: neither {type(source).__name__}.act_fn nor a hidden_act on "
                    f"{type(original_layer).__name__} or its config names the expert activation."
                )
            act_fn = ACT2FN[hidden_act]
        self.act_fn = act_fn
        self._fused_glu_mul = resolve_fused_glu_mul(act_fn)

    def _init_fused_glu_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """Store this rank's fused-GLU experts in matmul convention ``[E, K, N]``: ``gate_up_proj`` + ``down_proj``, or
        gate and up apart under ETP, where sharding fused halves misaligns them, or on a ``SEPARATE_GLU`` family."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)
        gate_up = experts.gate_up_proj.data[start:end]  # [E, 2M, H], dim 1 = [gate(M) | up(M)]
        down = experts.down_proj.data[start:end]  # [E, H, M]
        if self.expert_tp_size > 1 or self.FAMILY.expert_layout.kind is ExpertLayoutKind.SEPARATE_GLU:
            self._store_separate_glu_params(*gate_up.chunk(2, dim=1), down)
        else:
            self.gate_up_proj = nn.Parameter(gate_up.transpose(1, 2).contiguous())
            self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _local_expert_range(self, weights_already_sharded: bool) -> tuple[int, int]:
        """This rank's ``[start, end)`` in the HF expert container: all of it once the lazy loader sliced it."""
        return (0, self.experts_per_rank) if weights_already_sharded else (self.expert_start, self.expert_end)

    @staticmethod
    def _require_fused_experts(experts: nn.Module) -> nn.Module:
        """Raise rather than register no expert weight and train an empty expert set."""
        missing = [name for name in ("gate_up_proj", "down_proj") if not hasattr(experts, name)]
        if missing:
            raise AttributeError(
                f"Expected fused-GLU experts carrying gate_up_proj and down_proj, but "
                f"{type(experts).__name__} carries no {missing} — the family renamed its expert "
                f"tensors upstream."
            )
        return experts

    def _store_separate_glu_params(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> None:
        """Store this rank's ``F.linear``-convention ``gate``/``up`` ``[E, M, H]`` and ``down`` ``[E, H, M]`` as
        matmul-convention ``gate_proj``/``up_proj``/``down_proj``, ETP-sharded."""
        self.gate_proj = nn.Parameter(self._etp_narrow(gate, 1).transpose(1, 2).contiguous())
        self.up_proj = nn.Parameter(self._etp_narrow(up, 1).transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(self._etp_narrow(down, 2).transpose(1, 2).contiguous())

    def _etp_narrow(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """A view of this ETP rank's contiguous slice of ``tensor`` along the expert-intermediate axis ``dim``."""
        shard = self._etp_shard_size(tensor.shape[dim])
        return tensor.narrow(dim, self.expert_tp_rank * shard, shard)

    def _etp_shard_size(self, intermediate: int) -> int:
        """Per-rank size of an ETP-sharded expert intermediate dim; raises when ``expert_tp_size`` does not
        divide it, which would drop the top units of every expert."""
        if intermediate % self.expert_tp_size != 0:
            raise ValueError(
                f"Expert TP requires the expert intermediate size ({intermediate}) to be divisible by "
                f"expert_tensor_parallel_size ({self.expert_tp_size}); got remainder "
                f"{intermediate % self.expert_tp_size}. Reduce expert_tensor_parallel_size."
            )
        return intermediate // self.expert_tp_size

    def _upcast_experts_to_fp32(self) -> None:
        """Upcast the expert weights and adapters under ``fp32_experts``, keeping each ``requires_grad`` (the
        LoRA-frozen base stays frozen); skipped where FSDP2 manages the experts and casts them to bf16."""
        if not self.fp32_experts:
            return
        if self.ep_config.experts_fsdp_managed:
            logger.warning(
                f"{type(self).__name__}: fp32_experts has NO effect with fsdp_shard_ep1_experts at "
                f"ep_group_size==1 — FSDP2 manages the replicated experts and its bf16 param_dtype "
                f"policy casts them for compute, so the upcast would only mix fp32 experts into a bf16 "
                f"fully_shard group. Skipping; for fp32 master weights set fp32_non_ep_params: true "
                f"AND fsdp_shard_ep1_experts: false (the managed-experts combination is refused at "
                f"config time)."
            )
            return
        for name, param in self.expert_named_params():
            setattr(self, name, nn.Parameter(param.data.float(), requires_grad=param.requires_grad))
        if is_global_main_process():
            logger.info(f"{type(self).__name__}: FP32 experts (compute stays BF16)")

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        """Launch this layer's expert kernels, forward and backward, before its first dispatch: a kernel's first launch
        compiles (Triton) and loads (CUDA lazy loading) it, and inside the span either stalls every peer in DeepEP's
        barrier. The grouped path warms at every ``ep_size``: its GEMM tile and ``index_select`` kernel follow the
        receive, and a rank first needing one later still holds up the expert-TP reduce or FSDP's next collective."""
        grouped, dispatched = self._use_grouped_mm, self.ep_size > 1
        if self._expert_kernels_warmed or not (grouped or dispatched):
            return
        self._expert_kernels_warmed = True
        self._quack_expert_ffn = self._takes_quack_expert_ffn(device, dtype)
        self._quack_expert_mxfp8 = self._quack_expert_ffn and EXPERT_FFN_MXFP8 and self._mxfp8_widths(hidden)
        if self._quack_expert_ffn and EXPERT_FFN_MXFP8 and not self._quack_expert_mxfp8:
            record_fallback(
                "mxfp8-experts-off:widths",
                "%s keeps its expert GEMMs bf16: a width they contract over (hidden %d, expert %d, combine %s) is not "
                "a "
                "multiple of 32",
                type(self).__name__,
                hidden,
                self._expert_intermediate_width(),
                self._combine_width(),
                expected=True,
            )
        width = 2 * self._expert_intermediate_width()
        # Zeros, not a draw: the recompute restores the RNG to region entry and this latched warmup does not
        # rerun, so a draw would shift expert-LoRA dropout's sample. Grad on and inference mode off, since a
        # first forward under either still has to compile the backward kernels.
        with torch.inference_mode(False):
            # Identity saved-tensor hooks: under a non-reentrant checkpoint the backward below would unpack a
            # packed tensor, run the recompute mid-forward and replay a dispatch the original pass has not made.
            with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                if grouped:
                    self._warm_expert_gemm(device, dtype, hidden)
                    warm_route_sort_kernels(top_k, self.experts_per_rank, device, bounded=EP_BOUNDED_SYNC_FREE)
                    warm_permute_kernels(_WARMUP_TOKENS, hidden, top_k, device, dtype)
                if self._quack_expert_ffn:
                    # On a GPU that cannot build its kernels every layer takes the torch path, warmed above.
                    self._quack_expert_ffn = warm_or_fall_back(
                        lambda: warm_expert_ffn(
                            self.experts_per_rank,
                            hidden,
                            self._expert_intermediate_width(),
                            top_k,
                            self._expert_ffn_activation,
                            device,
                            self._combine_width(),
                            mxfp8=self._quack_expert_mxfp8,
                        ),
                        disable_quack_expert_ffn,
                        "the quack expert FFN",
                    )
                    self._quack_expert_mxfp8 = self._quack_expert_mxfp8 and self._quack_expert_ffn
                    if self._quack_expert_mxfp8 and is_global_main_process():
                        logger.info(
                            f"{type(self).__name__}: MXFP8 up/down projections and input gradient on the quack expert "
                            f"FFN from {EXPERT_FFN_MXFP8_MIN_ROWS} received rows per local expert "
                            "(HALO_EP_QUACK_EXPERT_FFN_MXFP8)"
                        )
                if dispatched:
                    gate_up = torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype, requires_grad=True)
                    torch.autograd.grad(self._warm_expert_activation(gate_up).sum(), gate_up)
                    # The combine's output, a view of the padded transport buffer, meets the shared expert's in
                    # output_sum.
                    warm_row_sum(device, dtype, hidden, padded_wire_hidden(hidden))
            if dispatched:
                with torch.no_grad():
                    self._warm_expert_activation(torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype))
        if device.type == "cuda":
            warm_bincount(self.num_experts, device)

    def _agree_expert_kernels(self) -> None:
        """COLLECTIVE over the dispatch group, once per layer at its first dispatch, which every rank of the group
        makes: the quack expert FFN and its MXFP8 operands stay on only where every rank kept them, as a rank sending
        bf16 rows into a dispatch its peers send MXFP8 rows into corrupts it, and the rank-local warm-up can fall back
        on one rank alone. A disagreement is an unexpected fallback naming the ranks that had the path off."""
        if self._expert_kernels_agreed or self.ep_size <= 1:
            return
        self._expert_kernels_agreed = True
        if not is_multi_rank_run():
            return
        group = self.dispatcher.dispatch_group
        local = [int(self._quack_expert_ffn), int(self._quack_expert_mxfp8)]
        reduced = rank_max([*local, *(-verdict for verdict in local)], group=group)
        most, agreed = reduced[:2], [-least for least in reduced[2:]]
        if agreed == most:
            return
        device = collective_device(group)
        gathered = torch.empty(2 * dist.get_world_size(group), dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(gathered, torch.tensor(local, dtype=torch.int64, device=device), group=group)
        ranks = dist.get_process_group_ranks(group if group is not None else dist.group.WORLD)
        off = [rank for rank, verdicts in zip(ranks, gathered.view(-1, 2).tolist(), strict=True) if verdicts != most]
        self._quack_expert_ffn, self._quack_expert_mxfp8 = bool(agreed[0]), bool(agreed[1])
        record_fallback(
            "quack-expert-ffn-disagree",
            "%s: the quack expert FFN or its MXFP8 operands are off on ranks %s alone (a warm-up that fell back, or "
            "quack off there); every rank of the dispatch group takes quack FFN=%s, MXFP8=%s, as a dispatch's rows take "
            "one format on every rank",
            type(self).__name__,
            off,
            self._quack_expert_ffn,
            self._quack_expert_mxfp8,
            expected=False,
        )

    def _mxfp8_widths(self, hidden: int) -> bool:
        """Whether every axis the MXFP8 GEMMs contract over (the hidden width, the expert width and the combine's
        width) holds whole 32-element scale blocks, as their row quantize requires."""
        widths = (hidden, self._expert_intermediate_width(), self._combine_width() or hidden)
        return all(width % 32 == 0 for width in widths)

    def _warm_expert_kernel_family(
        self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int, family: int
    ) -> None:
        """One disjoint family of the kernels :meth:`_warm_expert_kernels` compiles, for the ranks' split warm-up: 0
        the quack expert FFN, 1 its MXFP8 path, 2 the grouped GEMM, routing, permute, activation, combine-sum and load
        histogram kernels. It latches and falls back nothing: the whole warm-up still runs after it, as cache hits."""
        grouped, dispatched = self._use_grouped_mm, self.ep_size > 1
        width = 2 * self._expert_intermediate_width()
        hooks = torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)
        with torch.inference_mode(False), torch.enable_grad(), hooks:
            quack = family < 2 and (grouped or dispatched) and self._takes_quack_expert_ffn(device, dtype)
            if quack and (family == 0 or (EXPERT_FFN_MXFP8 and self._mxfp8_widths(hidden))):
                warm_expert_ffn(
                    self.experts_per_rank, hidden, self._expert_intermediate_width(), top_k,
                    self._expert_ffn_activation, device, self._combine_width(), precisions=(family == 1,),
                )  # fmt: skip
            if family == 2 and grouped:
                self._warm_expert_gemm(device, dtype, hidden)
                warm_route_sort_kernels(top_k, self.experts_per_rank, device, bounded=EP_BOUNDED_SYNC_FREE)
                warm_permute_kernels(_WARMUP_TOKENS, hidden, top_k, device, dtype)
            if family == 2 and dispatched:
                gate_up = torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype, requires_grad=True)
                torch.autograd.grad(self._warm_expert_activation(gate_up).sum(), gate_up)
                warm_row_sum(device, dtype, hidden, padded_wire_hidden(hidden))
                with torch.no_grad():
                    self._warm_expert_activation(torch.zeros((_WARMUP_TOKENS, width), device=device, dtype=dtype))
            if family == 2 and device.type == "cuda":
                warm_bincount(self.num_experts, device)

    def _takes_quack_expert_ffn(self, device: torch.device, dtype: torch.dtype) -> bool:
        """Whether the grouped path may run on :func:`expert_ffn`: bf16, the experts out of FSDP2, a GPU and activation
        it supports, and no expert tensor parallelism, whose sharded FFN no quack test covers."""
        return (
            EXPERT_FFN_ENABLED
            and self._use_grouped_mm
            and dtype == torch.bfloat16
            and self.expert_tp_size == 1
            and not self.ep_config.experts_fsdp_managed
            and supports_quack_expert_ffn(device, self._expert_ffn_activation)
        )

    def _expert_intermediate_width(self) -> int:
        """This rank's expert FFN width ``M``: ``down_proj`` is ``[E, M, H]`` on every layout, ETP included."""
        return self.down_proj.shape[1]

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        """Run :meth:`_grouped_expert_ffn`, forward and backward, over zero tokens at one row per local expert and at
        one past :data:`GROUPED_MM_SMALL_TILE_DIM`: torch's bf16 grouped GEMM picks its tile by mean rows per group,
        which change with every receive. The backward also covers the expert-bias gather, whose one-hot GEMM cuBLAS
        picks by receive length. The RNG is restored, since expert-LoRA dropout draws; adapters run even if the first
        forward has them off, as training does. Under the native fp8 backward each trainable bank's weight gradient
        also has a kernel for long groups, which these few rows per expert never reach."""
        experts, adapters_enabled = self.experts_per_rank, self._expert_adapters_enabled
        self._expert_adapters_enabled = True
        try:
            trainable = [param for _, param in self.expert_named_params() if param.requires_grad]
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                # On CUDA a last pass in the replayed recompute's form over a padded sort, as a sync-free receive.
                passes = [(1, False), (GROUPED_MM_SMALL_TILE_DIM + 1, False)] + (
                    [(1, True)] if device.type == "cuda" else []
                )
                for rows_per_expert, padded in passes:
                    rows = experts * rows_per_expert
                    tokens = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
                    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32) * rows_per_expert
                    expert_ids = torch.arange(rows, device=device) // rows_per_expert
                    # One pass in the replayed recompute's form, the routing weight scaling the activation.
                    gate_weights = None
                    if self._supports_output_skip and rows_per_expert == 1:
                        gate_weights = torch.zeros(rows, device=device, dtype=dtype, requires_grad=True)
                    elif padded:
                        continue
                    with torch.amp.autocast("cuda", dtype=dtype):
                        out = self._grouped_expert_ffn(
                            tokens,
                            offs,
                            expert_ids,
                            dtype,
                            gate_weights=gate_weights,
                            rows=offs[-1:] if padded else None,
                        )
                    torch.autograd.grad(out.sum(), [tokens, *trainable], allow_unused=True)
            if self._lowp is not None and self._lowp.native and self._lowp.backward_precision == "fp8":
                for _, bank in self._base_expert_named_params():
                    if bank.ndim == 3 and bank.requires_grad:  # [E, K, N]; a bias has no GEMM of its own
                        warm_fp8_wgrad(*bank.shape, dtype, device)
        finally:
            self._expert_adapters_enabled = adapters_enabled

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """The expert activation over a synthetic ``[T, 2M]``, in the operand layout the compute path hands
        it: Triton specializes a launch on its row strides."""
        if self._stores_fused_glu:
            return self._glu_combine_packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._glu_combine(gate.contiguous(), up.contiguous())

    def _compute_experts(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
        valid_rows: torch.Tensor | None = None,
        output_unused: bool = False,
    ) -> torch.Tensor:
        """Grouped GEMM when enabled and non-empty, else the per-expert loop. ``experts``/``weights`` are
        ``[T, top_k]`` local ids and gate weights; ``recv_counts`` counts per local expert, None at ``ep_size`` 1.
        ``valid_rows`` replaces them for a sync-free receive (grouped path only): the received row count on the
        device, the rows past it padding whose output rows hold zeros. ``output_unused``: the caller reads only the
        output's gradient path, which the grouped path may then build without computing the output. A receive kept
        as packed MXFP8 rows (a NaN carrier) runs only where the quack expert FFN gathers them, and raises anywhere else.
        """
        if getattr(tokens, "_halo_mxfp8_recv", None) is not None and not (
            tokens.shape[0] > 0 and self._takes_mxfp8_receive(tokens, output_dtype)
        ):
            raise RuntimeError(
                f"{type(self).__name__}: a receive kept as packed MXFP8 rows reached an expert path that reads bf16 "
                "rows (the loop, torch's grouped GEMMs, the adapters' path), which would compute on its NaN carrier. "
                "Set HALO_EP_MXFP8_RECV_CACHE=0."
            )
        if valid_rows is not None or (self._use_grouped_mm and tokens.shape[0] > 0):
            return self._compute_experts_grouped(
                tokens,
                experts,
                weights,
                output_dtype,
                recv_counts=recv_counts,
                valid_rows=valid_rows,
                output_unused=output_unused,
            )
        return self._compute_experts_loop(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    @property
    def _supports_output_skip(self) -> bool:
        """Whether an unused expert output is left uncomputed: for a family that opts in, unless
        ``HALO_EP_RECOMPUTE_OUTPUT_SKIP=0``, at a dispatch group, whose replayed combine ignores it, and off low
        precision, whose quantized down projection would round the routing weight into its input."""
        return (
            self._RECOMPUTE_SKIPS_UNUSED_OUTPUT
            and RECOMPUTE_OUTPUT_SKIP
            and self.ep_size > 1
            and (self._lowp is None or not self._lowp.enabled)
        )

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
        valid_rows: torch.Tensor | None = None,
        output_unused: bool = False,
    ) -> torch.Tensor:
        """Sort -> :meth:`_grouped_expert_ffn` under autocast -> weighted unpermute. ``F.grouped_mm`` does not autocast,
        so the FFN casts its weights to ``output_dtype``. With the output unused the routing weight scales the
        activation instead, as ``(w·a)·W = w·(a·W)``: the backward then reads neither the down projection's output nor
        the unpermute's, so neither is computed."""
        if self._runs_quack_expert_ffn(tokens, output_dtype):
            return self._compute_experts_quack(
                tokens,
                experts,
                weights,
                output_dtype,
                recv_counts=recv_counts,
                valid_rows=valid_rows,
                output_unused=output_unused,
            )
        sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map = (
            self._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts, valid_rows=valid_rows)
        )
        # Under a device row count the slots past offs[-1] are padding the elementwise kernels skip.
        rows = offs[-1:] if valid_rows is not None else None
        if output_unused and self._supports_output_skip:
            # The weights at the run dtype, as the unpermute applies them, so the gradients match the computed path's.
            with torch.amp.autocast("cuda", dtype=output_dtype):
                expert_out = self._grouped_expert_ffn(
                    sorted_tokens,
                    offs,
                    sorted_expert_ids,
                    output_dtype,
                    gate_weights=sorted_weights.to(output_dtype),
                    output_unused=True,
                    rows=rows,
                )
            # An fp32 expert bias (GptOss under fp32_experts) widens the output, whose dtype the combine's gradient takes.
            return MoEWeightedUnpermute.apply(expert_out.to(output_dtype), None, sorted_token_idx, inv_map, True, rows)

        with torch.amp.autocast("cuda", dtype=output_dtype):
            expert_out = self._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype, rows=rows)

        return MoEWeightedUnpermute.apply(
            expert_out.to(output_dtype).contiguous(),
            sorted_weights.to(output_dtype),
            sorted_token_idx,
            inv_map,
            False,
            rows,
        )

    def _runs_quack_expert_ffn(self, tokens: torch.Tensor, output_dtype: torch.dtype) -> bool:
        """Read per call: adapters toggle (a reference forward runs them off) and the precision is set after load.
        Ranks may differ, as both paths are local to the rank."""
        return (
            self._quack_expert_ffn
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and (self._lowp is None or not self._lowp.enabled)
            and tokens.dtype == output_dtype == torch.bfloat16
        )

    def _takes_mxfp8_receive(self, tokens: torch.Tensor, output_dtype: torch.dtype) -> bool:
        """Whether a non-empty receive of these rows reaches :func:`expert_ffn`, which can gather it as packed MXFP8
        rows: the grouped path on the quack expert FFN. The dispatch keeps a receive packed by this and the expert
        compute refuses a packed one off it, read per call in both passes alike."""
        return self._use_grouped_mm and self._runs_quack_expert_ffn(tokens, output_dtype)

    def _expert_slots(
        self, experts: torch.Tensor, recv_counts: tuple[int, ...] | None, valid_rows: torch.Tensor | None
    ) -> int:
        """The receive's expert slots, on the host: a sync-free receive's by its agreed capacity."""
        if valid_rows is not None:
            return experts.shape[0] // self.ep_size * experts.shape[1]
        return experts.numel() if recv_counts is None else sum(recv_counts)

    def _runs_mxfp8(
        self, experts: torch.Tensor, recv_counts: tuple[int, ...] | None, valid_rows: torch.Tensor | None
    ) -> bool:
        """Whether a receive on the quack expert FFN takes its MXFP8 operands: latched on, and at least
        ``EXPERT_FFN_MXFP8_MIN_ROWS`` slots per local expert. Read off the receive, so a recompute replaying it takes
        the precision its first pass took."""
        if not self._quack_expert_mxfp8:
            return False
        slots = self._expert_slots(experts, recv_counts, valid_rows)
        if slots < EXPERT_FFN_MXFP8_MIN_ROWS * self.experts_per_rank:
            record_fallback(
                "mxfp8-experts-off:rows",
                "A receive of %d expert slots, below %d per local expert (HALO_EP_QUACK_EXPERT_FFN_MXFP8_MIN_ROWS), "
                "runs "
                "its expert GEMMs bf16",
                slots,
                EXPERT_FFN_MXFP8_MIN_ROWS,
                expected=True,
            )
            return False
        return True

    def _compute_experts_quack(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
        valid_rows: torch.Tensor | None = None,
        output_unused: bool,
    ) -> torch.Tensor:
        """Sort -> :func:`expert_ffn`, which gathers the rows itself; the routing weights stay fp32 through the weighted
        combine and the down projection's backward, in the first pass and the recompute alike. Over a padded sort the
        varlen GEMMs stop at ``offs[-1]`` on the device, nothing gathers the padding back, and the gather-reduce leaves the
        rows from ``valid_rows`` on unwritten, as DeepEP reads only the received rows. A layer its recompute plan
        keeps holds the up projection from the first pass, and the recompute, whose sort lays the rows out alike, skips
        that GEMM."""
        max_slots = None
        if EP_BOUNDED_SYNC_FREE and valid_rows is not None and self.ep_size > 2:
            # Opt-in: 3x the balanced load, which a skewed routing overruns at the cost of the run.
            max_slots = min(experts.numel(), 3 * self._expert_slots(experts, recv_counts, valid_rows))
        # Every reader of a padded sort's slots (the gathers of the up projection and the MXFP8 quantize, the varlen
        # GEMMs, the gather-reduce through inv_map, the weights' gradient through the slot positions) stops at
        # offs[-1], so the slots past it are left unwritten.
        sorted_token_idx, sorted_weights, _, offs, inv_map, _ = self._sort_routing(
            experts, weights, recv_counts, valid_rows, max_slots=max_slots, zero_tail=False
        )
        output_unused = output_unused and self._supports_output_skip
        mxfp8 = self._runs_mxfp8(experts, recv_counts, valid_rows)
        keep = recompute_keep(self)
        # Only a recompute that leaves the output unused computes the up projection alone, which a kept one replaces.
        kept = {} if keep.first_pass and self._supports_output_skip else None
        with keep.timed():
            output = expert_ffn(
                tokens,
                sorted_weights,
                self.up_proj.to(output_dtype),
                self.down_proj.to(output_dtype),
                sorted_token_idx,
                offs,
                inv_map,
                self._expert_ffn_activation,
                output_unused=output_unused,
                out_width=self._combine_width(),
                preact=keep.kept if output_unused else None,
                kept=kept,
                mxfp8=mxfp8,
                valid_rows=valid_rows,
            )
        if kept:
            preact = kept["preact"]
            flops = 2 * preact.numel() * tokens.shape[-1]
            keep.hold(preact, nbytes=preact.untyped_storage().nbytes(), flops=flops)
        return output

    def _combine_width(self) -> int | None:
        """The row width the combine's transport carries, at which the quack expert FFN lays its output and the
        received rows' gradient; None at ``ep_size`` 1, where the output meets the residual instead."""
        if self.ep_size <= 1 or not EP_GATHER_AT_WIRE_WIDTH:
            return None
        return self.dispatcher.wire_width

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        gate_weights: torch.Tensor | None = None,
        output_unused: bool = False,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The expert FFN over tokens sorted by expert; ``offs`` are their int32 group ends. ``gate_weights`` scale
        each row's activation ahead of the down projection; ``output_unused`` leaves that projection's output
        uncomputed; ``rows``, ``offs[-1:]`` of a padded sort, lets the elementwise kernels skip the padding."""

        def proj(x: torch.Tensor, attr: str) -> torch.Tensor:
            return self._expert_proj(x, attr, offs, output_dtype, output_unused=output_unused and attr == "down_proj")

        return self._glu_ffn(sorted_tokens, proj, gate_weights, rows)

    def _require_recv_counts(self, recv_counts: tuple[int, ...] | None) -> tuple[int, ...]:
        """``recv_counts`` when it holds one count per local expert; at ``ep_size > 1`` it sizes the index reads."""
        if recv_counts is None or len(recv_counts) != self.experts_per_rank:
            raise RuntimeError(
                f"{type(self).__name__}: the expert compute at ep_size={self.ep_size} needs the dispatch's "
                f"per-local-expert receive counts ({self.experts_per_rank} of them), got {recv_counts!r}."
            )
        return recv_counts

    def _sort_routing(
        self,
        experts: torch.Tensor,
        weights: torch.Tensor,
        recv_counts: tuple[int, ...] | None,
        valid_rows: torch.Tensor | None = None,
        *,
        max_slots: int | None = None,
        zero_tail: bool = True,
    ) -> RoutingSort:
        """:func:`sort_routing_by_expert` over the local assignments, sized by the receive counts at ``ep_size > 1``
        or by ``valid_rows``. In a reentrant checkpoint the first pass keeps its sort, and a recompute handed the same
        ids (the replayed dispatch's, or the replayed router's at ``ep_size`` 1) re-sorts only the weights; the first
        pass's ids stay held, so the same storage is the same ids."""
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 and valid_rows is None else None
        scope = active_recompute_scope()
        if not (ROUTING_SORT_REPLAY and scope is not None and scope.is_reentrant):
            return sort_routing_by_expert(
                experts, weights, self.experts_per_rank, counts, valid_rows, max_slots=max_slots, zero_tail=zero_tail
            )
        slot = scope.slot(self, "routing_sort")
        if scope.is_recompute:
            first = slot["experts"]
            if (
                experts.data_ptr() == first.data_ptr()
                and experts.shape == first.shape
                and experts.stride() == first.stride()
            ):
                return replay_routing_sort(slot["sort"], weights)
            return sort_routing_by_expert(
                experts, weights, self.experts_per_rank, counts, valid_rows, max_slots=max_slots, zero_tail=zero_tail
            )
        sort = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts, valid_rows, max_slots=max_slots, zero_tail=zero_tail
        )
        slot.update(experts=experts, sort=sort._replace(sorted_weights=None))
        return sort

    def _sort_tokens_for_grouped_mm(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        *,
        recv_counts: tuple[int, ...] | None,
        valid_rows: torch.Tensor | None = None,
    ):
        """``(sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map)`` over the valid local
        assignments; DeepEP's -1 padding is dropped (it would misalign the groups). At ``ep_size > 1`` the host-side
        counts size the sort, or under ``valid_rows`` every slot does, the rows past ``offs[-1]`` left to padding that
        the GEMMs skip and nothing gathers back; either way it reads nothing back from the device."""
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, _ = self._sort_routing(
            experts, weights, recv_counts, valid_rows
        )
        # Atomic-free in both directions: the bf16 ``index_add_`` of the default gather backward and the
        # scatter-back is a CAS-loop atomic, ~1.5 ms per call on the gpt-oss-20b ep8 shape.
        rows = offs[-1:] if valid_rows is not None else None
        sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map, rows)
        return sorted_tokens, offs, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map

    def _expert_proj(
        self,
        x: torch.Tensor,
        weight_attr: str,
        offs: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        output_unused: bool = False,
    ) -> torch.Tensor:
        """Grouped-GEMM expert projection ``x @ W[weight_attr]``, plus the LoRA delta where it is adapted.
        ``output_unused`` skips each GEMM whose output only the sum reads; the adapter's inner one feeds a backward."""
        out = self._expert_base_proj(x, weight_attr, offs, out_dtype, output_unused=output_unused)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            # Adapters stay bf16 under lowp: block-scaling along rank r is unrepresentable (r < block size).
            lora_a = getattr(self, f"{weight_attr}_lora_A").to(out_dtype)
            lora_b = getattr(self, f"{weight_attr}_lora_B").to(out_dtype)
            hidden = self._grouped_mm(self.expert_lora_dropout(x), lora_a, offs=offs, lowp=False)
            # The scaling on the rank-r bottleneck rather than the output: an [N, r] multiply each way, not [N, out].
            if self.expert_lora_scaling != 1.0:
                hidden = hidden * self.expert_lora_scaling
            out = out + self._grouped_mm(hidden, lora_b, offs=offs, lowp=False, output_unused=output_unused)
        return out

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, *, output_unused: bool
    ) -> torch.Tensor:
        """``x @ W[weight_attr]`` over the base weight alone; a layer whose base is no parameter overrides it."""
        return self._grouped_mm(x, getattr(self, weight_attr).to(out_dtype), offs=offs, output_unused=output_unused)

    def _grouped_mm(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        offs: torch.Tensor | None = None,
        lowp: bool = True,
        output_unused: bool = False,
    ) -> torch.Tensor:
        """Grouped GEMM at this layer's quantization format; ``lowp=False`` keeps bf16 (the LoRA adapters).
        Expert biases go through ``MoEExpertBiasGather``, never a fused bias."""
        return expert_gemm(
            mat_a,
            mat_b,
            offs=offs,
            lowp=self._lowp if lowp else None,
            weight_cacheable=self._lowp_weight_cacheable,
            output_unused=output_unused,
        )

    def _compute_experts_loop(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The per-expert loop: :meth:`_expert_forward` per expert, outputs weighted and accumulated."""
        if tokens.shape[0] == 0:
            return torch.zeros((0, tokens.shape[-1]), device=tokens.device, dtype=output_dtype)

        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        output = torch.zeros(tokens.shape, device=tokens.device, dtype=output_dtype)

        with torch.amp.autocast("cuda", dtype=output_dtype, enabled=self.fp32_experts):
            for local_idx in range(self.experts_per_rank):
                slots = (experts == local_idx).t()
                if counts is None:
                    top_k_pos, token_idx = torch.where(slots)
                else:
                    # Sized off the host count, where torch.where would read the size back per expert. A
                    # wrong count would drop slots or pad with -1, which indexes the last row.
                    torch._assert_async(slots.sum() == counts[local_idx], RECEIVE_COUNTS_DISAGREE)
                    top_k_pos, token_idx = torch.nonzero_static(slots, size=counts[local_idx]).unbind(1)
                if token_idx.numel() == 0:
                    continue
                expert_weights = weights[token_idx, top_k_pos]
                out = self._expert_forward(local_idx, tokens.index_select(0, token_idx))
                expert_output = out.to(output_dtype) * expert_weights.unsqueeze(-1).to(output_dtype)
                output.index_add_(0, token_idx, expert_output)

        return output

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        return self._glu_ffn(x, lambda t, attr: self._expert_proj_single(idx, t, attr))

    @property
    def _stores_fused_glu(self) -> bool:
        """Whether the GLU halves are stored fused as ``gate_up_proj``, not apart (Qwen3, Bailing, any ETP run)."""
        return hasattr(self, "gate_up_proj")

    def _glu_ffn(
        self,
        x: torch.Tensor,
        proj: Callable[[torch.Tensor, str], torch.Tensor],
        gate_weights: torch.Tensor | None = None,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The GLU FFN through ``proj(x, weight_attr)`` on either stored layout, for the loop and grouped paths;
        ``gate_weights`` scale each row of the combine ahead of the down projection, past ``rows`` on the device left
        unwritten."""
        if self._stores_fused_glu:
            hidden = self._glu_combine_packed(proj(x, "gate_up_proj"))
        else:
            hidden = self._glu_combine(proj(x, "gate_proj"), proj(x, "up_proj"))
        return proj(hidden if gate_weights is None else gate_scaled(hidden, gate_weights, rows=rows), "down_proj")

    def _expert_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_base_proj_single(idx, x, weight_attr)
        if self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs:
            lora_a = getattr(self, f"{weight_attr}_lora_A")[idx]
            lora_b = getattr(self, f"{weight_attr}_lora_B")[idx]
            out = out + self.expert_lora_scaling * (self.expert_lora_dropout(x) @ lora_a @ lora_b)
        return out

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        """One expert's ``x @ W[weight_attr][idx]`` over the base weight alone (the per-expert loop)."""
        return x @ getattr(self, weight_attr)[idx]

    def _glu_combine(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """``act_fn(gate) * up`` through the latched fused kernel where one exists; a family with its own combine
        latches it in ``_fused_glu_mul``."""
        if self._fused_glu_mul is not None:
            return self._fused_glu_mul(gate, up)
        return self.act_fn(gate) * up

    def _glu_combine_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        """:meth:`_glu_combine` over a fused ``[gate | up]`` output, in place for a :class:`GluCombine` latch."""
        if isinstance(self._fused_glu_mul, GluCombine):
            return self._fused_glu_mul.packed(gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._glu_combine(gate, up)

    def _glu_combine_name(self) -> str:
        """The combine this layer runs, read off the latch; ``eager`` under ``HALO_FUSED_GLU=0``."""
        combine = self._fused_glu_mul
        if combine is None or not fused_glu_enabled():
            return "eager"
        if isinstance(combine, GluCombine):
            return combine.name
        combine = getattr(combine, "func", combine)
        return getattr(combine, "__name__", type(combine).__name__)
