"""``EPMoELayerBase``, the base of every family's EP layer: construction, the dispatch -> expert compute -> combine
forward and the expert-parameter views; the rest are mixins."""

from __future__ import annotations

import contextlib
import functools
import logging
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from typing import ClassVar

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.deepep.jit_precompile import start_deepep_precompile
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_PRECOMPILE,
    EP_CHECKPOINT_GRAPHS,
    EP_GRAPH_OVERLAP,
    EP_GRAPHS_NO_RECOMPUTE,
    EP_OVERLAP_MIN_TOKENS,
    EP_SYNC_FREE_BUDGETS,
    EP_SYNC_FREE_DISPATCH,
    EP_SYNC_FREE_TOKENS,
)
from halo.distributed.expert_parallel.moe_layer.balancing_bias import EPBalancingBiasMixin
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.expert_lora import EPExpertLoraMixin
from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin
from halo.distributed.expert_parallel.moe_layer.placement import EPPlacementMixin
from halo.distributed.expert_parallel.moe_layer.routing import EPRoutingMixin
from halo.distributed.grad_reduce import GRAD_HOOK_FUSED, SumAcrossGroup, SumGradAcrossGroup
from halo.env import env_flag, env_optional_flag
from halo.fallbacks import record_fallback
from halo.hardware import current_device
from halo.kernels.hook_casts import warm_hook_casts
from halo.kernels.moe_expert_ffn import EXPERT_FFN_ACTIVATIONS, EXPERT_FFN_ENABLED
from halo.model_loading.liger.cross_entropy import get_scored_rows
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.checkpoint_graphs import CollectiveGraphHooks
from halo.models.gradient_checkpointing import RecomputeScope, active_recompute_scope, output_sum
from halo.models.kernel_warmups import forward_token_budget, register_kernel_warmup
from halo.models.moe.balancing import BALANCING_BIASES_ATTR, has_expert_load_token_weights
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime.consensus import rank_consensus
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The shared-expert FFN overlapped with DeepEP: forced on or off, else (unset) on for a dispatch of at least
# HALO_EP_OVERLAP_MIN_TOKENS tokens.
_SHARED_OVERLAP = env_optional_flag("HALO_EP_SHARED_OVERLAP")
# Where an overlapped shared expert runs: on the current stream under the combine's transfer, its backward under the
# dispatch of the output gradient (on), or on a side stream beside the dispatch (0). One side stream per device.
_SHARED_UNDER_COMBINE = env_flag("HALO_EP_SHARED_UNDER_COMBINE", True)
# The share of a device the worst-case buffers of a sync-free forward may take: every EP layer's receive and slots, held
# for the step by its recompute-free graphs, plus one layer's backward temporaries (sync_free_worst_case_bytes).
SYNC_FREE_MEMORY_SHARE = 0.3
# A device below this keeps the smallest budget whatever the share says: an 80 GB card holding a model's weights and
# optimizer states (Lightning's are about 40 GiB per rank) and a 4,096-token step's activations has too little left.
SYNC_FREE_MIN_DEVICE_BYTES = 128 << 30
# Every EP layer built in this process, whose count the sync-free budget's worst case takes.
_ep_layers: weakref.WeakSet = weakref.WeakSet()
# Where the in-backward hooks would average the router and replicated parameters (one EP group per rank block),
# FSDP2 shards and reduce-scatters them with their block instead, so each rank steps an eighth of them at ep8 (on).
# The same average in another summation order. 0 keeps them whole on every rank, averaged by the hooks.
EP_FSDP_REPLICATED = env_flag("HALO_EP_FSDP_REPLICATED", True)
# The model's final MoE block routes only the rows the fused loss scores: the head alone reads that block's output, so
# at an unscored row its routed output is never read and its gradient is zero. Off routes every row.
EP_FINAL_MOE_SCORED_ROWS = env_flag("HALO_EP_FINAL_MOE_SCORED_ROWS", True)
_shared_overlap_streams: dict[int, torch.cuda.Stream] = {}
_sync_free_budget_logged: set[int] = set()


@functools.cache
def _supports_worst_case_receive() -> bool:
    """Whether this GPU holds a sync-free receive's worst case: SM100/SM103, where the quack expert FFN runs it. Torch's
    grouped path saves four activations at every slot of it, ``ep_size`` times a rank's (1.7 GiB a Lightning layer at
    2,048 tokens), which the recompute-free graphs hold for the step with no recompute plan to see them."""
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    if major != 10:
        record_fallback(
            "sync-free-off:gpu",
            "This GPU is SM%d%d, which cannot hold a sync-free receive's worst case on torch's grouped path: every EP "
            "dispatch reads its receive counts on the host, and the MoE blocks run no CUDA graphs",
            major,
            minor,
            expected=True,
        )
    return major == 10


def _perf_span(name: str) -> contextlib.AbstractContextManager:
    """Emit a PyTorch profiler record_function only when the profiler is active, avoiding per-layer C++ allocations."""
    if torch.autograd._profiler_enabled():
        return torch.profiler.record_function(name)
    return contextlib.nullcontext()


class EPMoELayerBase(
    EPExpertComputeMixin,
    EPRoutingMixin,
    EPGradSyncMixin,
    EPExpertLoraMixin,
    EPGatherMixin,
    EPPlacementMixin,
    EPBalancingBiasMixin,
    nn.Module,
    ABC,
):
    """Base class for EP MoE layers on DeepEP. A family subclasses it, fills in the declarations below, implements
    ``forward`` and overrides the ``_adopt_*`` hooks and compute kernels its expert layout needs."""

    FAMILY: ClassVar[MoEFamilySpec]

    # HF class name(s) of the MoE block this EP layer replaces; ``roster.MOE_LAYER_MAP`` claims them.
    HF_MODULE_NAMES: tuple[str, ...] = ()

    # Whether the layer adopts a container the frozen loader filled per ``FAMILY.frozen_expert_slots`` as frozen
    # quantized banks; ``roster.frozen_bank_families`` unions the families that do.
    SUPPORTS_FROZEN_BANKS: ClassVar[bool] = False

    # The family's checkpoint name, which becomes the export key in ``replicated_named_params``; resolved per instance
    # from ``FAMILY.shared_expert_attrs`` for a family that declares one.
    _shared_expert_attr: str = "shared_experts"

    # A declared shared expert is always built unless a family says otherwise, as adopting nothing after an upstream
    # rename would drop it from every output. False where the block may lack one, as a configuration and no rename.
    _SHARED_EXPERT_REQUIRED: bool = True

    # Whether nothing in this family's decoder block mixes positions after the MoE (Inkling's short convolution after
    # its MLP does), so the last block's MoE output reaches only the final norm and the head.
    _FINAL_BLOCK_ROW_LOCAL: ClassVar[bool] = False

    # Set by mark_final_moe_layer on the EP layer of the model's last decoder block.
    _is_final_moe: bool = False

    # Attribute the router hangs off, on the wrapped HF block and on this EP layer, declared once per family so the
    # probe, the fp32 upcast and the grad-sync hook cannot point at different modules. ``None``: the router is external
    # (Gemma4's sibling module), so nothing is adopted, no routing knob read, and only expert grad-sync hooks register.
    _ROUTER_ATTR: str | None = "gate"

    # Whether the family registers its block graph-safe (``register_graph_safe_layer``), so short forwards dispatch with
    # the receive counts on the device and the block replays its reentrant checkpoint as CUDA graphs.
    _CHECKPOINT_GRAPHS: ClassVar[bool] = False

    # Whether the block adds this layer's output to its residual stream as the block's output, with no op reading its
    # value in between: a reentrant recompute, whose backward reads only that output's graph, then leaves the routed +
    # shared sum unwritten.
    _OUTPUT_IS_RESIDUAL_TERM: ClassVar[bool] = False

    # Inside a recompute-free graph's forward (``_graph_forward``), where the dispatch keeps its counts on the device.
    _in_graph_forward: bool = False

    def __init__(self, original_layer: nn.Module, ep_config: EPConfig, weights_already_sharded: bool = False):
        """Wrap ``original_layer``'s MoE compute. Every family runs this order and overrides a step's hook, never the
        sequence. ``weights_already_sharded``: the lazy loader already sliced the experts to this rank's range."""
        router = self._declared_router(original_layer)
        experts = self._find_experts_container(original_layer)
        self._init_ep_state(ep_config, self._detect_hidden_dim(router, experts))
        if router is not None:
            setattr(self, self._ROUTER_ATTR, router)
        self._adopt_routing(original_layer)
        self._adopt_shared_experts(original_layer)
        self._adopt_expert_compute(original_layer, experts)
        self._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
        self._finalize_expert_init()
        self._log_init_summary(*self._init_summary_extras(original_layer))

    @classmethod
    def detect_num_experts(cls, layer: nn.Module) -> int:
        """The routed-expert count off the expert container: a per-expert ``nn.ModuleList``'s length, else its
        ``num_experts``."""
        experts = cls._find_experts_container(layer)
        return len(experts) if isinstance(experts, nn.ModuleList) else experts.num_experts

    def frozen_bank_weight_count(self) -> int:
        """Weights of this rank's experts held in frozen banks: buffers, so no parameter count includes them."""
        return 0

    def expert_named_params(self) -> list:
        """``(name, param)`` for this rank's expert weights, then its expert LoRA adapters; a family's layout is
        declared in ``FAMILY.expert_weight_roots``, not overridden here."""
        return self._base_expert_named_params() + self.expert_lora_named_params()

    def replicated_named_params(self) -> list:
        """``(name, param)`` for the fully replicated submodules the router hook DP-averages: the shared expert, empty
        when its slot is ``None``. Qwen3.5/3.6 and Nemotron-H extend it for their other replicated modules."""
        return self._submodule_named_params(
            [(self._shared_expert_attr, getattr(self, self._shared_expert_attr, None))]
        )

    @abstractmethod
    def forward(self, hidden_states: torch.Tensor, **kwargs): ...

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        for attr in cls.FAMILY.experts_container_attrs:
            if hasattr(layer, attr):
                return getattr(layer, attr)
        raise AttributeError(
            f"{cls.__name__} declares FAMILY.experts_container_attrs={cls.FAMILY.experts_container_attrs}, "
            f"but {type(layer).__name__} carries none of them — the family renamed its expert container "
            f"upstream. Update the family spec."
        )

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The router projection's input width, else the fused experts' ``gate_up_proj [E, 2M, H]``."""
        if router is not None and hasattr(router, "weight"):
            return router.weight.shape[1]
        return cls._require_fused_experts(experts).gate_up_proj.shape[2]

    def _init_ep_state(self, ep_config: EPConfig, hidden_dim: int):
        """Build the EP state every EP layer shares; callable without an HF block, as construction probes do."""
        super().__init__()
        self.ep_config = ep_config
        self.num_experts = ep_config.num_experts
        self.experts_per_rank = ep_config.experts_per_rank
        self.ep_rank = ep_config.ep_rank
        self.ep_size = ep_config.ep_size
        self.expert_start = ep_config.expert_start_idx
        self.expert_end = ep_config.expert_end_idx
        self.hidden_dim = hidden_dim

        self.expert_tp_size = ep_config.expert_tp_size
        self.expert_tp_rank = ep_config.expert_tp_rank
        self.expert_tp_group = ep_config.expert_tp_group
        if self.expert_tp_size > 1 and self.expert_tp_group is None:
            raise RuntimeError(
                f"expert_tensor_parallel_size={self.expert_tp_size} requires expert_tp_group to be created in "
                f"EPConfig process group setup. Got expert_tp_group=None."
            )

        self.fp32_router = ep_config.fp32_router
        self.fp32_experts = ep_config.fp32_experts

        self.dispatcher = DeepEPDispatcher(ep_config, self.num_experts, hidden_dim)
        self._grad_sync_hooks = []
        _ep_layers.add(self)

        self._use_grouped_mm = ep_config.grouped_gemm_enabled

        # Latched on the first forward: at init the eager loader may still hold this layer on CPU.
        self._expert_kernels_warmed = False

        # Not cacheable once experts are FSDP2-managed: the unsharded param's version counter is pinned,
        # so the per-step quant cache would serve step-0 weights forever.
        self._lowp = None
        self._lowp_weight_cacheable = True

        # Empty = no expert LoRA, so the hot path is one set-membership check.
        self._expert_lora_attrs: frozenset[str] = frozenset()
        self.expert_lora_scaling: float = 1.0
        self.expert_lora_dropout: nn.Module = nn.Identity()
        # Cleared by disable_expert_adapters: the adapters are not peft-managed.
        self._expert_adapters_enabled: bool = True

        # Routing replay (plain attrs, FSDP2-ignored, not exported): ``[T, top_k]`` global ids, -1 = natural.
        self._forced_topk_indices: torch.Tensor | None = None
        # The cursor wraps over a mask spanning chunked forwards; the total tells "never consumed" from
        # k full passes.
        self._forced_cursor: int = 0
        self._forced_consumed_total: int = 0
        self._capture_routing: bool = False
        self._captured_routing_chunks: list[torch.Tensor] = []
        # [flipped, forced] token counts, device-side; the reader syncs once per logging step.
        self._replay_flip_counts: torch.Tensor | None = None

        # Labels the dispatch / expert-compute / combine spans at no device cost; benchmark_sft_ep.py
        # --comm_profile swaps in EPSpanTimer.time_operation, which syncs per span to time it.
        self._perf: Callable[[str], contextlib.AbstractContextManager] = _perf_span

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """Read the routing knobs the forward consumes. An override calls ``super()`` first and may read the router."""
        self.top_k = self._find_top_k(original_layer)

    def _adopt_shared_experts(self, original_layer: nn.Module) -> None:
        """Adopt the shared expert under the first ``FAMILY.shared_expert_attrs`` spelling carried (its export key)."""
        if not self.FAMILY.shared_expert_attrs:
            return
        for attr in self.FAMILY.shared_expert_attrs:
            if not hasattr(original_layer, attr):
                continue
            shared = getattr(original_layer, attr)
            if shared is None and self._SHARED_EXPERT_REQUIRED:
                continue  # a later declared spelling may still carry the module; else the raise below
            self._shared_expert_attr = attr
            setattr(self, attr, shared)
            return
        if self._SHARED_EXPERT_REQUIRED:
            raise AttributeError(
                f"{type(self).__name__} declares FAMILY.shared_expert_attrs={self.FAMILY.shared_expert_attrs} as "
                f"always built, but {type(original_layer).__name__} carries no such module — the "
                f"family renamed it upstream. A tolerant fallback would silently drop the shared "
                f"expert from every output."
            )
        # Declared but absent (LFM-2 ships none): register the slot so the shared leg reads None.
        self._shared_expert_attr = self.FAMILY.shared_expert_attrs[0]
        setattr(self, self._shared_expert_attr, None)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """A family reads its extra constants here directly, so an upstream rename raises instead of defaulting."""
        self._resolve_activation(experts, original_layer=original_layer)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        self._init_fused_glu_params(experts, weights_already_sharded=weights_already_sharded)

    def _finalize_expert_init(self) -> None:
        """Device, expert LoRA, fp32 upcasts, grad-sync hooks. The upcast keeps the LoRA freeze's ``requires_grad`` and
        rebinds each tensor, so the hooks register after it."""
        self.to(self._resident_device())
        self._init_expert_lora()
        self._upcast_router_to_fp32()
        self._upcast_experts_to_fp32()
        self._install_gradient_sync_hooks()

    def _resident_device(self) -> torch.device:
        """A layer materialized on CPU stays for the trainer to move; one with no real device goes to this rank's."""
        device = next((p.device for p in self.parameters()), None)
        return current_device() if device is None or device.type == "meta" else device

    def _init_summary_extras(self, original_layer: nn.Module) -> tuple[str, ...]:
        """This family's extra fields for the construction line; an override extends ``super()``."""
        return ()

    def _log_init_summary(self, *extras: str) -> None:
        """Rank-uniform fields at INFO on the main process only (thousands of identical lines at scale otherwise), this
        rank's expert range at DEBUG."""
        logger.debug(
            f"{type(self).__name__}: EP rank {self.ep_rank} owns experts "
            f"{self.expert_start}-{self.expert_end - 1} of {self.num_experts}"
        )
        if not is_global_main_process():
            return
        fields = [f"{self.expert_end - self.expert_start}/{self.num_experts} experts per EP rank"]
        fields.append(f"wire_width={self.hidden_dim}")
        if hasattr(self, "top_k"):
            fields.append(f"top_k={self.top_k}")
        if self.FAMILY.shared_expert_attrs:
            shared = getattr(self, self._shared_expert_attr, None) is not None
            fields.append(f"{self._shared_expert_attr}={'yes' if shared else 'no'}")
        fields += [
            *extras,
            f"grouped_mm={self._use_grouped_mm}",
            f"glu_combine={self._glu_combine_name()}",
            f"fp32_router={self.fp32_router}",
            f"fp32_experts={self.fp32_experts}",
        ]
        logger.info(f"{type(self).__name__}: {', '.join(fields)}")

    def _base_expert_named_params(self) -> list:
        return [(n, getattr(self, n)) for n in self.FAMILY.expert_weight_roots if hasattr(self, n)]

    @staticmethod
    def _submodule_named_params(named_modules) -> list:
        out = []
        for prefix, mod in named_modules:
            if mod is not None:
                out += [(f"{prefix}.{n}", p) for n, p in mod.named_parameters()]
        return out

    def _dispatch_compute_combine_shared(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        orig_shape: torch.Size,
        shared_fn: Callable[[], torch.Tensor] | None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The routed output reshaped to ``orig_shape`` plus ``shared_fn()``, which reads only the layer input and so
        overlaps DeepEP (``HALO_EP_SHARED_OVERLAP``): on the current stream under the combine's transfer, its backward
        under the dispatch of the output gradient (``HALO_EP_SHARED_UNDER_COMBINE``), else on a side stream beside the
        dispatch, where its backward runs too. ``residual`` (:meth:`supports_block_residual`) is added to the sum."""
        if shared_fn is None:
            routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
            return routed if residual is None else output_sum(residual, routed)

        overlap = flat.is_cuda and self._agree_shared_overlap(flat.shape[0], experts.shape[1])
        if overlap and _SHARED_UNDER_COMBINE:
            # Built after the routed experts in every pass, so a recompute draws a live dropout's numbers in the first
            # pass's order and the gradient hooks reduce in the same order on every rank.
            routed, shared = self._dispatch_compute_combine(flat, experts, weights, input_dtype, under=shared_fn)
            return self._routed_plus_shared(routed.view(*orig_shape), shared, residual)

        if overlap:
            idx = flat.device.index if flat.device.index is not None else torch.cuda.current_device()
            if idx not in _shared_overlap_streams:
                _shared_overlap_streams[idx] = torch.cuda.Stream(device=idx)
            side = _shared_overlap_streams[idx]
            current = torch.cuda.current_stream()
            side.wait_stream(current)
            # A reentrant recompute moves no tokens and builds the graph backward walks: the shared expert built last
            # is reached first there, so its gradient GEMMs are queued on the side stream ahead of the combine's
            # backward and run beside it, and the input's gradient sums in the order of the plain path. Not where a
            # branch draws random numbers, which the recompute must draw in the first pass's order.
            scope = active_recompute_scope()
            shared_last = (
                scope is not None
                and scope.is_recompute
                and scope.is_reentrant
                and not self._draws_random_numbers(getattr(self, self._shared_expert_attr, None))
            )
            if shared_last:
                routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
            with torch.cuda.stream(side):
                shared = shared_fn()
            if not shared_last:
                routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
            current.wait_stream(side)
            shared.record_stream(current)  # keep the side-stream tensor alive for the add
            return self._routed_plus_shared(routed, shared, residual)

        routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
        return self._routed_plus_shared(routed, shared_fn(), residual)

    def _agree_shared_overlap(self, tokens: int, top_k: int) -> bool:
        """COLLECTIVE once per forward (the dispatch's agreement) unless forced: decided on the capacity every rank
        agreed on, as the order the shared expert is built in sets the order its gradient hooks reduce in. Within the
        sync-free budget, whose forwards replay as CUDA graphs, only under the combine and only with
        ``HALO_EP_GRAPH_OVERLAP`` (the combine's events capture into the graph); else on the current stream."""
        if _SHARED_OVERLAP is not None:
            return _SHARED_OVERLAP
        if self.ep_size <= 1:
            return False
        cap = self.dispatcher.agree_dispatch(tokens, top_k).capacity
        if (
            EP_SYNC_FREE_DISPATCH
            and self._dispatch_stays_on_device()
            and cap <= resolve_sync_free_tokens(self)
            and not (EP_GRAPH_OVERLAP and _SHARED_UNDER_COMBINE)
        ):
            return False
        return cap >= EP_OVERLAP_MIN_TOKENS

    def _draws_random_numbers(self, shared: nn.Module | None) -> bool:
        """Whether the routed experts' adapters or the shared expert apply a live dropout."""
        modules = [self.expert_lora_dropout] if self._expert_lora_attrs else []
        modules += list(shared.modules()) if shared is not None else []
        return any(isinstance(m, nn.modules.dropout._DropoutNd) and m.training and m.p > 0 for m in modules)

    def _combined_value_read_in_recompute(self) -> bool:
        """Whether an op between the combine and the residual sum reads the combined rows' value in a recompute (a
        projection's weight gradient), so the combine's cache must hold them."""
        return False

    def supports_block_residual(self) -> bool:
        """Whether the forward takes its block's residual (``residual=``) and returns the block's output, the residual
        summed with the routed and shared outputs in one pass: a family whose block adds this layer's output to its
        residual as the block's output (``_OUTPUT_IS_RESIDUAL_TERM``)."""
        return self._OUTPUT_IS_RESIDUAL_TERM

    def _routed_plus_shared(
        self, routed: torch.Tensor, shared: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor:
        if residual is not None:
            return output_sum(residual, routed, shared)
        return output_sum(routed, shared) if self._OUTPUT_IS_RESIDUAL_TERM else routed + shared

    def _dispatch_compute_combine(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        under: Callable[[], torch.Tensor] | None = None,
    ):
        """Dispatch -> expert compute -> combine, with the expert-TP sum in token space outside that span:
        inside it, the strided ETP all-reduce couples DeepEP dispatch groups and times out their barrier. With
        ``under`` → ``(combined, under())``, ``under`` run while the combine transfers
        (:meth:`DeepEPDispatcher.combine_under`)."""
        # Before the dispatch, not inside the span: a first-call trace between dispatch and combine
        # stalls every peer in DeepEP's barrier.
        self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
        self._agree_expert_kernels()

        self._record_expert_load(experts)

        if self._capture_routing:
            # Capture the global expert ids before dispatch localizes them; int16 (num_experts < 32768).
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))

        experts = self._count_and_place_routing(experts)

        if self.expert_tp_size > 1:
            # Both operands need the ETP backward sum; without either, the router and everything
            # upstream of it trains on a 1/expert_tp_size gradient.
            flat = SumGradAcrossGroup.apply(flat, self.expert_tp_group)
            weights = SumGradAcrossGroup.apply(weights, self.expert_tp_group)

        flat = self._rank_uniform_dispatch_input(flat, weights)

        sync_free = self._agree_sync_free(flat.shape[0], experts.shape[1])
        experts, weights = self._route_scored_rows_only(experts, weights, sync_free)
        keep_mxfp8 = self._quack_expert_mxfp8 and self._takes_mxfp8_receive(flat, input_dtype)
        if self._quack_expert_mxfp8 and not keep_mxfp8:
            record_fallback(
                "mxfp8-recv-cache-off:torch-path",
                "%s runs this call off the quack expert FFN (expert adapters, low precision or a %s input), so a "
                "receive the dispatch sends as MXFP8 widens to bf16 on arrival",
                type(self).__name__,
                flat.dtype,
                expected=True,
            )
        with self._perf("ep.dispatch"):
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = self.dispatcher.dispatch(
                flat,
                experts,
                weights,
                owner=self,
                sync_free=sync_free,
                mxfp8=self._quack_expert_mxfp8,
                keep_mxfp8=keep_mxfp8,
            )

        with self._perf("ep.expert_compute"):
            output = self._compute_experts(
                recv_x,
                recv_topk_idx,
                recv_topk_weights,
                input_dtype,
                recv_counts=recv_counts,
                # Off the dispatch's result, so the recompute replaying its cache reads the first pass's choice.
                valid_rows=self.dispatcher.valid_receive_rows(handle)
                if handle is not None and recv_counts is None
                else None,
                output_unused=self.dispatcher.is_combine_input_unused(),
            )

        drop_combined = (
            self._OUTPUT_IS_RESIDUAL_TERM and self.expert_tp_size == 1 and not self._combined_value_read_in_recompute()
        )
        with self._perf("ep.combine"):
            if under is None:
                combined = self.dispatcher.combine(
                    output, recv_topk_weights, handle, owner=self, output_unused_in_recompute=drop_combined
                )
            else:
                combined, under_result = self.dispatcher.combine_under(
                    output, recv_topk_weights, handle, under, owner=self, output_unused_in_recompute=drop_combined
                )

        if self.expert_tp_size > 1:
            # The partners' partial outputs summed in token space: exact because the combine is linear, and the
            # identity backward is right because SumGradAcrossGroup reduces the input grad before the dispatch.
            combined = SumAcrossGroup.apply(combined.clone(), self.expert_tp_group)

        return combined if under is None else (combined, under_result)

    def _route_scored_rows_only(
        self, experts: torch.Tensor, weights: torch.Tensor, sync_free: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``experts`` and ``weights`` with each row the fused loss does not score (:func:`get_scored_rows`) routed to
        no expert (-1 at weight 0, whose gradient the fill zeroes) on the final MoE layer under
        ``HALO_EP_FINAL_MOE_SCORED_ROWS``; unchanged elsewhere, and within the sync-free budget, whose forwards may
        replay as CUDA graphs holding one step's rows. The load counts already took every row. A reentrant recompute
        reads the rows its first pass took, as its dispatch replays that pass's."""
        if not (EP_FINAL_MOE_SCORED_ROWS and self._is_final_moe and self.training):
            return experts, weights
        if self._expert_lora_attrs and self._draws_random_numbers(None):
            # A live adapter dropout draws per received row, so fewer rows would give the scored ones other masks.
            return experts, weights
        scope = active_recompute_scope()
        slot = scope.slot(self, "scored_rows") if scope is not None else None
        if slot is not None and scope.is_recompute:
            rows = slot["rows"]
        else:
            rows = get_scored_rows()
            if sync_free or rows is None or rows.numel() != experts.shape[0]:
                rows = None
            if slot is not None:
                slot["rows"] = rows
        if rows is None:
            return experts, weights
        unscored = ~rows.unsqueeze(1)
        return experts.masked_fill(unscored, -1), weights.masked_fill(unscored, 0)

    def collective_graph_hooks(self) -> CollectiveGraphHooks | None:
        """How this layer's block replays its reentrant checkpoint as CUDA graphs (``HALO_EP_CHECKPOINT_GRAPHS``), or
        None where it cannot: without a sync-free dispatch, or with its experts sharded by FSDP2. The graphs read in
        place the parameters FSDP2 leaves out, whose storage stays put; the ones it shards go through its kept storage
        or a static copy, as the block's norm does."""
        if not (EP_CHECKPOINT_GRAPHS and EP_SYNC_FREE_DISPATCH and self._dispatch_stays_on_device()):
            return None
        sharded = {id(param) for _, param in self.named_dp_averaged_params()} if self._replicated_in_fsdp else set()
        return CollectiveGraphHooks(
            agree=self._agree_on_capture,
            prepare=self._agree_graph_call,
            state=self._graph_mutated_state,
            scope=RecomputeScope,
            pinned=frozenset(id(param) for param in self.parameters() if id(param) not in sharded),
            forward=self._graph_forward if EP_GRAPHS_NO_RECOMPUTE else None,
            tokens=resolve_sync_free_tokens(self),
        )

    @contextlib.contextmanager
    def _graph_forward(self) -> Iterator[None]:
        """A recompute-free graph's forward with grad, which dispatches as a short checkpoint's first pass does."""
        self._in_graph_forward = True
        try:
            yield
        finally:
            self._in_graph_forward = False

    def supports_fsdp_replicated_sync(self) -> bool:
        """Whether FSDP2 may shard and reduce the router and replicated parameters in place of the in-backward hooks
        (``HALO_EP_FSDP_REPLICATED``): where the hooks run, without expert TP or expert adapters, with a bf16 router (an
        fp32 one would take a group of its own) and the shared expert on the current stream, as FSDP2's reduce-scatter
        waits for no side stream's weight gradients."""
        cfg = self.ep_config
        side_stream = _SHARED_OVERLAP is not False and not _SHARED_UNDER_COMBINE
        return (
            EP_FSDP_REPLICATED
            and cfg.uses_backward_grad_hooks
            and cfg.expert_tp_size == 1
            and not cfg.expert_lora
            and not cfg.fp32_router
            and not side_stream
        )

    def adopt_fsdp_replicated_sync(self) -> None:
        """FSDP2 shards and reduces the router and replicated parameters from now on: their hooks go, none return,
        and the CUDA graphs stop reading them in place."""
        for handle in self._grad_sync_hooks:
            handle.remove()
        self._grad_sync_hooks.clear()
        self._replicated_in_fsdp = True

    def checkpoint_graph_refusal(self) -> str | None:
        """Why a call of this layer's block runs its eager checkpoint, or None: state a graph would bake in."""
        if self.collective_graph_hooks() is None:
            return "a dispatch that reads its receive counts on the host"
        if self._forced_topk_indices is not None:
            return "routing replay"
        if self._capture_routing:
            return "routing capture"
        if self._expert_lora_attrs:
            return "expert adapters, which a reference forward turns off"
        if has_expert_load_token_weights():
            return "expert load weighted per token"
        return None

    def _agree_on_capture(self, ok: bool) -> bool:
        """COLLECTIVE over the dispatch group: whether ``ok`` holds on every rank."""
        return rank_consensus(ok, group=self.dispatcher.dispatch_group).all_ok

    def _agree_graph_call(self, tokens: int, digest: Callable[[], int] | None) -> tuple[tuple, bool]:
        """COLLECTIVE once per forward (the dispatch's agreement, carrying the first call's ``digest()``): what a
        capture holds, a change of which drops the graphs (the transport buffer, the expert-load counter, the expert
        placement table), and whether the call can replay, the same on every rank: a sync-free forward every rank runs
        at the same length and geometry. The receive bound needs no key, as equal hidden shapes at an equal length on
        every rank fix it. A block every rank refused passes no ``digest`` and never replays."""
        if getattr(self, BALANCING_BIASES_ATTR, None) is not None and self.expert_load_counter is None:
            # Made before any capture, so the graphs and the balancing callback count into the same tensor.
            self.expert_load_counter = torch.zeros(self.num_experts, device=self._resident_device())
        agreed = self.dispatcher.agree_dispatch(tokens, self.top_k, call_digest=digest)
        short = agreed.tokens_uniform and agreed.capacity <= resolve_sync_free_tokens(self)
        if not agreed.tokens_uniform:
            record_fallback(
                f"graph-eager:{type(self).__name__}:tokens-differ-across-ranks",
                "%s blocks run their eager checkpoint on a forward whose ranks hold different token counts",
                type(self).__name__,
                expected=True,
            )
        elif not short:
            record_fallback(
                f"graph-eager:{type(self).__name__}:over-sync-free-budget",
                "%s blocks run their eager checkpoint on a forward of %d tokens per rank, past the sync-free budget "
                "of %d",
                type(self).__name__,
                agreed.capacity,
                resolve_sync_free_tokens(self),
                expected=True,
            )
        elif digest is None:
            record_fallback(
                f"graph-eager:{type(self).__name__}:refused-block",
                "A %s block every rank refused to graph runs its eager checkpoint on every forward (its refusal logs "
                "under its own graph-eager kind)",
                type(self).__name__,
                expected=True,
            )
        elif agreed.call_digest is None:
            record_fallback(
                f"graph-eager:{type(self).__name__}:ranks-disagree",
                "%s blocks run their eager checkpoint on a forward whose ranks agreed on no call: its first MoE layer "
                "ran outside a graphed checkpoint (unchecked by the recompute plan, or refused), or calls differ "
                "across ranks",
                type(self).__name__,
                expected=True,
            )
        replayable = short and digest is not None and agreed.call_digest is not None
        if replayable and agreed.call_digest != digest():
            # Only the forward's first block all-reduces its digest; a later block's own differs on this rank and
            # perhaps on no other, and agreeing on it would take a collective its peers never enter.
            raise RuntimeError(
                f"{type(self).__name__}: a block's CUDA-graph call differs from the first MoE block's of this forward "
                "(its keywords, a refusal, its parameters or its capture's state), which the ranks agreed on once per "
                "forward, so they cannot agree whether it replays. Every graphed MoE block of a forward must take the "
                "same call; set HALO_EP_CHECKPOINT_GRAPHS=0 to run them eagerly."
            )
        return (agreed.buffer, getattr(self, "expert_load_counter", None), self._expert_table), replayable

    def _graph_mutated_state(self) -> list[torch.Tensor]:
        # The placement's count while armed: a capture's warm-up passes count eagerly, and are put back.
        return [t for t in (getattr(self, "expert_load_counter", None), self._placement_counts) if t is not None]

    def _agree_sync_free(self, tokens: int, top_k: int) -> bool:
        """COLLECTIVE once per forward (the dispatch's agreement). Whether a dispatch of ``tokens`` tokens by ``top_k``
        experts leaves its receive counts on the device: the first pass of a short reentrant checkpoint, which a
        graph-replaying block captures, or the forward of its recompute-free graphs, decided on the capacity every rank
        agreed on, as every rank must size the receive alike. The reentrant scope bounds the worst-case receive's saved
        tensors to one layer at a time, the recompute-free graphs hold them for the step; a recompute replays its first
        pass's dispatch."""
        if not (EP_SYNC_FREE_DISPATCH and self._dispatch_stays_on_device()):
            return False
        scope = active_recompute_scope()
        first_pass = scope is not None and scope.is_reentrant and not scope.is_recompute
        if not (first_pass or self._in_graph_forward):
            return False
        capacity, budget = self.dispatcher.agree_dispatch(tokens, top_k).capacity, resolve_sync_free_tokens(self)
        if capacity > budget:
            record_fallback(
                "sync-free-over-budget",
                "A dispatch of %d tokens per rank, past the sync-free budget of %d, reads its receive counts on the "
                "host",
                capacity,
                budget,
                expected=True,
            )
        return capacity <= budget

    def _dispatch_stays_on_device(self) -> bool:
        """A family whose block replays as CUDA graphs, at a dispatch group within one NVLink domain, on the grouped
        bf16 path DeepEP V2 feeds with device-side counts, its experts out of FSDP2, on a GPU that holds the worst-case
        receive."""
        return (
            self._CHECKPOINT_GRAPHS
            and self.ep_size > 1
            and self.dispatcher.supports_sync_free
            and not self.dispatcher.spans_domains
            and self._use_grouped_mm
            and self.expert_tp_size == 1
            and not self.ep_config.experts_fsdp_managed
            and (self._lowp is None or not self._lowp.enabled)
            and _supports_worst_case_receive()
        )

    def _resolve_sync_free_budget(self) -> int | None:
        """None off a GPU (a layer not yet on its device); else the largest of ``EP_SYNC_FREE_BUDGETS`` tokens per rank
        whose worst-case sync-free buffers over every EP layer built fit ``SYNC_FREE_MEMORY_SHARE`` of this device,
        above the smallest only on a device of at least ``SYNC_FREE_MIN_DEVICE_BYTES`` where the quack expert FFN runs
        (an activation it fuses, bf16 experts): its kernels stop at the received count, where torch's grouped path runs
        its elementwise kernels over the whole bound. Read only where the dispatch stays on the device, which is on
        SM100/SM103 alone (``_supports_worst_case_receive``). Rank-uniform: the device's memory is the same across the
        one NVLink domain a sync-free dispatch requires, and the shapes across the ranks."""
        floor = EP_SYNC_FREE_BUDGETS[-1]
        device = self._resident_device()
        if device.type != "cuda":
            return None
        if not (
            EXPERT_FFN_ENABLED
            and self._expert_ffn_activation in EXPERT_FFN_ACTIVATIONS
            and self.down_proj.dtype == torch.bfloat16
        ):
            record_fallback(
                "sync-free-budget:no-quack-ffn",
                "%s dispatches sync-free only up to %d tokens per rank: its experts are not bf16 on an activation the "
                "quack expert FFN fuses",
                type(self).__name__,
                floor,
                expected=True,
            )
            return floor
        total = torch.cuda.get_device_properties(device).total_memory
        if total < SYNC_FREE_MIN_DEVICE_BYTES:
            record_fallback(
                "sync-free-budget:small-device",
                "%s dispatches sync-free only up to %d tokens per rank on a device of %.0f GiB, below %d GiB",
                type(self).__name__,
                floor,
                total / 2**30,
                SYNC_FREE_MIN_DEVICE_BYTES >> 30,
                expected=True,
            )
            return floor
        allowed = SYNC_FREE_MEMORY_SHARE * total
        for budget in EP_SYNC_FREE_BUDGETS:
            worst = sync_free_worst_case_bytes(
                budget,
                layers=max(len(_ep_layers), 1),
                ep_size=self.ep_size,
                top_k=self.top_k,
                wire_width=self.dispatcher.wire_width,
                intermediate=self._expert_intermediate_width(),
            )
            if budget <= floor or worst <= allowed:
                if budget < EP_SYNC_FREE_BUDGETS[0]:
                    record_fallback(
                        "sync-free-budget:memory-share",
                        "%s dispatches sync-free only up to %d tokens per rank: a larger budget's worst-case buffers "
                        "pass %.0f%% of the device",
                        type(self).__name__,
                        budget,
                        100 * SYNC_FREE_MEMORY_SHARE,
                        expected=True,
                    )
                return budget
        return floor

    def _rank_uniform_dispatch_input(self, flat: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """``flat`` as a grad-requiring leaf when the experts train but no dispatch operand needs grad, so every rank
        builds the same dispatch/combine backward nodes."""
        # Without the leaf a rank whose experts got no token joins the graph only through a constant,
        # skips DeepEP collectives its peers enter, and hangs or mispairs them; its grad is discarded.
        if flat.requires_grad or weights.requires_grad:
            return flat
        if not (self.training and torch.is_grad_enabled()) or self.ep_size <= 1:
            return flat
        if not any(param.requires_grad for _, param in self.expert_named_params()):
            return flat
        return flat.detach().requires_grad_()


def sync_free_worst_case_bytes(
    tokens: int, *, layers: int, ep_size: int, top_k: int, wire_width: int, intermediate: int, element_size: int = 2
) -> int:
    """The bytes a sync-free forward at ``tokens`` per rank takes at its worst case over ``layers`` EP layers on the
    quack expert FFN, every buffer sized for the receive's bound of ``ep_size * tokens`` rows and ``top_k`` slots each:
    held for the step per layer, as the recompute-free graphs hold them, the received rows at the wire width with their
    expert ids, weights and slot map, and per slot the up projection's pre-activation, the sort's indices and weight and
    the gathered row's index; plus one layer's backward temporaries, per slot the activation's gradient, the weighted
    activation and the input-gradient row, and the received rows' gradient."""
    rows = ep_size * tokens
    slots = rows * top_k
    held = rows * (element_size * wire_width + 20 * top_k) + slots * (element_size * intermediate + 28)
    transient = slots * element_size * (2 * intermediate + wire_width) + rows * element_size * wire_width
    return layers * held + transient


def resolve_sync_free_tokens(layer: EPMoELayerBase) -> int:
    """The agreed tokens per rank up to which ``layer`` dispatches sync-free: ``HALO_EP_SYNC_FREE_TOKENS`` where set,
    else its :meth:`~EPMoELayerBase._resolve_sync_free_budget`, resolved once on its GPU (the smallest budget before)."""
    if EP_SYNC_FREE_TOKENS is not None:
        return EP_SYNC_FREE_TOKENS
    budget = layer.__dict__.get("_sync_free_budget")
    if budget is None:
        budget = layer._resolve_sync_free_budget()
        if budget is None:
            return EP_SYNC_FREE_BUDGETS[-1]
        layer.__dict__["_sync_free_budget"] = budget
        if is_global_main_process() and budget not in _sync_free_budget_logged:
            _sync_free_budget_logged.add(budget)
            logger.info(
                f"EP layers dispatch sync-free up to {budget} tokens per rank (HALO_EP_SYNC_FREE_TOKENS unset: the "
                f"largest of {list(EP_SYNC_FREE_BUDGETS)} whose worst-case buffers fit "
                f"{SYNC_FREE_MEMORY_SHARE:.0%} of the device)."
            )
    return budget


def named_ep_layers(model: nn.Module) -> list[tuple[str, EPMoELayerBase]]:
    """This model's EP layers as ``(module path, layer)``. By ``isinstance``, since a PEFT ``modules_to_save`` wrapper
    forwards ``__getattr__`` to the layer it holds and a probe would match it too."""
    return [(name, module) for name, module in model.named_modules() if isinstance(module, EPMoELayerBase)]


def mark_final_moe_layer(model: nn.Module) -> EPMoELayerBase | None:
    """Mark and return the EP layer of ``model``'s last decoder block (the last EP layer, under the last entry of a
    ``ModuleList``) where its family declares the block row-local after the MoE (``_FINAL_BLOCK_ROW_LOCAL``), so the
    final norm and the head alone read its output; None where the last EP layer sits in an earlier block or the family
    declares nothing. A pipeline stage marks its own last block, whose rows no stage forward sets."""
    layers = named_ep_layers(model)
    if not layers or not layers[-1][1]._FINAL_BLOCK_ROW_LOCAL:
        return None
    path, layer = layers[-1]
    parts = path.split(".")
    for depth in range(len(parts) - 1, 0, -1):
        if not parts[depth].isdigit():
            continue
        stack = model.get_submodule(".".join(parts[:depth]))
        if isinstance(stack, nn.ModuleList):
            if int(parts[depth]) != len(stack) - 1:
                return None
            layer._is_final_moe = True
            return layer
    return None


# The EP layers' expert kernels (grouped GEMMs, the routing sort and permute, the quack expert FFN and its MXFP8
# quantizes) and the gradient hooks' fused take compile in the load-time warm-up rather than at step 1's first dispatch.
# 0 leaves them to the first forward.
WARM_EP_AT_LOAD = env_flag("HALO_EP_WARM_AT_LOAD", True)


def uses_fsdp_replicated_sync(model: nn.Module) -> bool:
    """Whether FSDP2 shards the EP layers' router and replicated parameters (``adopt_fsdp_replicated_sync``)."""
    return any(layer._replicated_in_fsdp for _, layer in named_ep_layers(model))


def warm_ep_layer_kernels(model: nn.Module, part: tuple[int, int] | None = None) -> None:
    """Each CUDA EP layer's expert kernels, as its first forward warms them (and latches), and the hooks' fused take.
    Rank-local, no collective. ``part`` ``(i, 6)``: only the first CUDA layer's ``i``-th kernel family (every layer
    shares them), unlatched, for the ranks' split warm-up; the hooks' take rides family 5."""
    candidates = [(layer, _half_param(layer)) for _, layer in named_ep_layers(model)] if WARM_EP_AT_LOAD else []
    layers = [(layer, param) for layer, param in candidates if param is not None]
    for layer, param in layers if part is None else layers[:1]:
        if part is None:
            layer._warm_expert_kernels(param.device, param.dtype, layer.hidden_dim, layer.top_k)
        else:
            layer._warm_expert_kernel_family(param.device, param.dtype, layer.hidden_dim, layer.top_k, part[0])
    if layers and part is None and EP_SYNC_FREE_DISPATCH:
        # Read at load, so a GPU that cannot hold the sync-free receive reports it before the first step.
        layers[0][0]._dispatch_stays_on_device()
    if layers and (part is None or part[0] == 5) and GRAD_HOOK_FUSED and torch.cuda.is_available():
        warm_hook_casts(current_device())


def warm_deepep_kernels(model: nn.Module) -> None:
    """Start compiling, beside the rest of the load, the DeepEP kernels the first elastic EP layer's forward and backward
    build at the run's declared tokens per forward (:func:`start_deepep_precompile`), deterministic ones where the run
    asks for determinism, which HF's Trainer turns on only after the load. Rank-local, no collective: every EP layer of
    a run dispatches one shape, and the compiles only fill DeepEP's cache."""
    if not (DEEPEP_PRECOMPILE and torch.cuda.is_available()):
        return
    layer = next((layer for _, layer in named_ep_layers(model) if layer.dispatcher.supports_sync_free), None)
    if layer is not None:
        deterministic = torch.are_deterministic_algorithms_enabled() or flash_attention_deterministic()
        start_deepep_precompile(layer.dispatcher, layer.top_k, forward_token_budget(), deterministic=deterministic)


def _half_param(layer: nn.Module):
    return next((p for p in layer.parameters() if p.is_cuda and p.dtype in (torch.bfloat16, torch.float16)), None)


# Cold compile seconds per family on 8x B200, read off the split's share lines; families 2-5, measured as one, share
# their ~45 s evenly.
register_kernel_warmup(warm_ep_layer_kernels, parts=6, costs=(10.0, 10.0, 12.0, 12.0, 12.0, 12.0))
