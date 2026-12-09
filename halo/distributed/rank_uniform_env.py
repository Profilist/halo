"""Job-wide settings every rank must agree on, and the COLLECTIVE check that refuses a divergence."""

import os
from datetime import timedelta

from halo.checkpoint.writing import (
    resolve_checkpoint_write_threads,
    resolve_checkpoint_writers_per_node,
    validate_checkpoint_write_threads,
    validate_checkpoint_writers_per_node,
)
from halo.distributed.expert_parallel.deepep.capacity import GIN_MAX_TOKENS_PER_RANK
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_COMBINE_GRAD_NUM_SMS,
    DEEPEP_COMBINE_NUM_SMS,
    DEEPEP_DISPATCH_NUM_SMS,
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_CAPACITY_DEDUP,
    EP_CHECKPOINT_GRAPHS,
    EP_CPU_AGREE,
    EP_GRAPH_OVERLAP,
    EP_GRAPHS_NO_RECOMPUTE,
    EP_MXFP8_BACKWARD_DISPATCH,
    EP_MXFP8_DISPATCH,
    EP_MXFP8_DISPATCH_MIN_TOKENS,
    EP_OVERLAP_MIN_TOKENS,
    EP_SYNC_FREE_DISPATCH,
    EP_SYNC_FREE_TOKENS,
    EP_UNPADDED_DISPATCH,
)
from halo.distributed.expert_parallel.moe_layer.layer import EP_FSDP_REPLICATED
from halo.distributed.expert_parallel.placement import EXPERT_PLACEMENT
from halo.distributed.grad_reduce import GRAD_BUCKET_MB, GRAD_HOOK_ASYNC, GRAD_HOOK_BUCKETS
from halo.env import fs_probe_timeout, nccl_timeout, store_timeout, weight_sync_gather_ahead
from halo.kernels.moe_expert_ffn import EXPERT_FFN_ENABLED, EXPERT_FFN_MXFP8
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.models.checkpoint_graphs import uses_recompute_free_graphs
from halo.models.recompute_plan import resolve_plan_margin, uses_recompute_plan
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.ranks import has_process_group
from halo.weight_sync.parity_probe import resolve_parity_probe_mode

# Fixed by the launch or written identically on every rank (``full_determinism``), so one join per process is enough.
_env_uniformity_verified = False


def rank_uniform_settings() -> dict[str, object]:
    """Settings every rank of a collective path must agree on, as resolved values, so a launcher exporting a default on
    the head node only still passes. ``EP_DISABLE_GIN`` is DeepEP's raw string; unset or blank, the elastic backend
    derives it from topology identically on every rank of a group."""
    return {
        "HALO_EP_CAPACITY_DEDUP": EP_CAPACITY_DEDUP,
        # Gloo against NCCL for the forward's agreement; the shared expert's order beside the combine in graphs.
        "HALO_EP_CPU_AGREE": EP_CPU_AGREE,
        "HALO_EP_GRAPH_OVERLAP": EP_GRAPH_OVERLAP,
        "HALO_DEEPEP_GPU_TIMEOUT_SECONDS": DEEPEP_GPU_TIMEOUT_S,
        "HALO_DEEPEP_NUM_SMS": DEEPEP_NUM_SMS,
        "HALO_DEEPEP_COMBINE_NUM_SMS": DEEPEP_COMBINE_NUM_SMS,
        "HALO_DEEPEP_COMBINE_GRAD_NUM_SMS": DEEPEP_COMBINE_GRAD_NUM_SMS,
        "HALO_DEEPEP_DISPATCH_NUM_SMS": DEEPEP_DISPATCH_NUM_SMS,
        "HALO_EP_UNPADDED_DISPATCH": EP_UNPADDED_DISPATCH,
        # A dispatch's row format (MXFP8 or bf16, both directions) and mode (sync-free or host-synced, graphed or not).
        "HALO_EP_MXFP8_DISPATCH": EP_MXFP8_DISPATCH,
        "HALO_EP_MXFP8_DISPATCH_MIN_TOKENS": EP_MXFP8_DISPATCH_MIN_TOKENS,
        "HALO_EP_MXFP8_BACKWARD_DISPATCH": EP_MXFP8_BACKWARD_DISPATCH,
        "HALO_EP_QUACK_EXPERT_FFN": EXPERT_FFN_ENABLED,
        "HALO_EP_QUACK_EXPERT_FFN_MXFP8": EXPERT_FFN_MXFP8,
        "HALO_EP_SYNC_FREE_DISPATCH": EP_SYNC_FREE_DISPATCH,
        "HALO_EP_SYNC_FREE_TOKENS": EP_SYNC_FREE_TOKENS,
        "HALO_EP_CHECKPOINT_GRAPHS": EP_CHECKPOINT_GRAPHS,
        # Which collectives a step runs: whether only the recompute-free graphs' first backward agrees on its capture,
        # which parameters FSDP2 shards, and the order the gradient hooks reduce in.
        "HALO_EP_GRAPHS_NO_RECOMPUTE": EP_GRAPHS_NO_RECOMPUTE,
        "HALO_GRAPHS_NO_RECOMPUTE": uses_recompute_free_graphs(),
        "HALO_EP_FSDP_REPLICATED": EP_FSDP_REPLICATED,
        "HALO_EP_OVERLAP_MIN_TOKENS": EP_OVERLAP_MIN_TOKENS,
        "HALO_DEEPEP_NUM_QPS": DEEPEP_NUM_QPS,
        "HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK": GIN_MAX_TOKENS_PER_RANK,
        # In the operator's unit, so a divergence message names a value they can grep for.
        "HALO_GRAD_BUCKET_MB": GRAD_BUCKET_MB,
        "HALO_GRAD_HOOK_BUCKETS": GRAD_HOOK_BUCKETS,
        "HALO_GRAD_HOOK_ASYNC": GRAD_HOOK_ASYNC,
        "HALO_CHECKPOINT_WRITE_THREADS": resolve_checkpoint_write_threads(),
        "HALO_CHECKPOINT_WRITERS_PER_NODE": resolve_checkpoint_writers_per_node(),
        "DIST_NCCL_TIMEOUT_MINUTES": nccl_timeout() // timedelta(minutes=1),
        "DIST_STORE_TIMEOUT_HOURS": store_timeout() // timedelta(hours=1),
        "DIST_FS_PROBE_TIMEOUT_SECONDS": fs_probe_timeout() // timedelta(seconds=1),
        "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN", "").strip() or None,
        FLASH_ATTENTION_DETERMINISTIC_ENV: flash_attention_deterministic(),
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
        "HALO_FP32_MATMUL_PRECISION": resolved_float32_matmul_precision(),
        "HALO_WEIGHT_SYNC_GATHER_AHEAD": weight_sync_gather_ahead(),
        "HALO_WEIGHT_SYNC_PARITY_PROBE": resolve_parity_probe_mode(),
        "HALO_EP_EXPERT_PLACEMENT": EXPERT_PLACEMENT,
        "HALO_RECOMPUTE_PLAN": uses_recompute_plan(),
        "HALO_RECOMPUTE_PLAN_MARGIN": resolve_plan_margin(),
    }


def agree_rank_uniform_env() -> None:
    """COLLECTIVE over the world, once per process: raise when ranks disagree on a setting, since a divergence hangs
    (with ``HALO_EP_CAPACITY_DEDUP`` off a rank runs the capacity all-reduce on every MoE layer, its peers once).
    Latches only once a process group exists. Also refuses a negative ``HALO_CHECKPOINT_WRITE_THREADS`` and a
    negative ``HALO_CHECKPOINT_WRITERS_PER_NODE``."""
    global _env_uniformity_verified
    if _env_uniformity_verified:
        return
    reject_divergent_settings(
        rank_uniform_settings(),
        "Rank-uniform toolkit environment",
        "Every rank of the job must agree on these — the check is world-wide, because "
        "HALO_EP_CAPACITY_DEDUP changes how many collectives a rank runs, HALO_GRAD_BUCKET_MB sets "
        "the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA sweeps alike), "
        "HALO_GRAD_HOOK_BUCKETS how many collectives the EP router hooks run and HALO_GRAD_HOOK_ASYNC when, "
        "HALO_CHECKPOINT_WRITE_THREADS whether a rank refuses a save its peers have entered, "
        "HALO_CHECKPOINT_WRITERS_PER_NODE which ranks retain which chunks of a gathered save, "
        "DIST_NCCL_TIMEOUT_MINUTES / DIST_STORE_TIMEOUT_HOURS decide which rank gives up on a join "
        "first, DIST_FS_PROBE_TIMEOUT_SECONDS how long every rank looks for the filesystem probe's file, "
        "FLASH_ATTENTION_DETERMINISTIC which attention backend a head_dim-256 model loads (FA4 or its "
        "fallback), HALO_FLEX_SLIDING which one an SDPA run of a sliding-window model loads, "
        "HALO_FP32_MATMUL_PRECISION whether a rank's fp32 matmuls round through TF32, "
        "HALO_WEIGHT_SYNC_GATHER_AHEAD the order in which the RL weight sync issues its expert gathers, "
        "HALO_WEIGHT_SYNC_PARITY_PROBE whether a rank runs the first push's probe forward, the EP dispatch and "
        "graph knobs every dispatch's row format, mode and agreements, and the rest are wire parameters shared by "
        "both ends of the all-to-all.",
    )
    # Agreed by now, so a refused count raises on every rank before a save's first gather.
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()
