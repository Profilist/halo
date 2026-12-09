"""Job-wide DeepEP knobs, read once from the environment. Imports no backend or process group, so the rank-uniform
check reads them without loading DeepEP, and a test reloads this module alone to re-resolve them."""

import logging

from halo.env import env_flag, env_int, env_non_negative_int, env_positive_int

logger = logging.getLogger(__name__)

# 0 restores the per-layer capacity all-reduce, for a model whose later MoE layers dispatch more
# tokens than its first.
EP_CAPACITY_DEDUP = env_flag("HALO_EP_CAPACITY_DEDUP", True)
# Run the 4-int64 forward capacity/digest agreement on a CPU Gloo sibling group instead of a CUDA all-reduce +
# .tolist(), eliminating a mid-forward GPU synchronization stall at the first MoE layer of every step (on).
EP_CPU_AGREE = env_flag("HALO_EP_CPU_AGREE", True)
# Device-side spin budget for the dispatch/combine NVLink barrier, in seconds (DeepEP's own default is 100). The clock
# starts when a rank enters the barrier, so it bounds rank skew, not idle time; save paths and teardown first align
# ranks on host-blocking collectives. Raise it only for a legitimately skewed phase that can outlast it.
DEEPEP_DEFAULT_GPU_TIMEOUT_S = 100
DEEPEP_GPU_TIMEOUT_S = env_positive_int("HALO_DEEPEP_GPU_TIMEOUT_SECONDS", DEEPEP_DEFAULT_GPU_TIMEOUT_S)
# Dispatch/combine SM count (0 = auto), honoured by both backends; set, it overrides every pass's count below.
DEEPEP_NUM_SMS = env_non_negative_int("HALO_DEEPEP_NUM_SMS", 0)
# SMs of the forward combine and its backward (the output gradient's dispatch), which no routed-expert compute runs
# beside, within one NVLink domain on the elastic backend: a transfer alone finishes sooner on more SMs than the
# automatic count the dispatch and the dispatch's backward keep, which compute shares. 0 takes the dispatch's count.
DEEPEP_COMBINE_NUM_SMS = env_non_negative_int("HALO_DEEPEP_COMBINE_NUM_SMS", 64)
DEEPEP_COMBINE_GRAD_NUM_SMS = env_non_negative_int("HALO_DEEPEP_COMBINE_GRAD_NUM_SMS", 64)
# SMs of the forward dispatch, which nothing runs beside since the shared expert moved under the combine, as above; its
# backward (the input gradient's combine, under the expert weight gradients) keeps the automatic count.
DEEPEP_DISPATCH_NUM_SMS = env_non_negative_int("HALO_DEEPEP_DISPATCH_NUM_SMS", 64)
# The forward dispatch and the output gradient's dispatch send rows at the hidden width rather than zero-padded to the
# 256-column multiple only the combine kernels assert (the dispatch kernel takes its row bytes from the tensor): no pad
# pass and fewer bytes on the wire. DeepEP takes the narrower rows: the 2-GPU dispatch-width test holds losses and
# gradients bit for bit against padded rows (on). 0 pads them to the wire.
EP_UNPADDED_DISPATCH = env_flag("HALO_EP_UNPADDED_DISPATCH", True)
# RDMA queue-pair count (0 = auto); more QPs help the latency-bound all-to-all on EFA Gin. The
# elastic backend only: V1 takes no per-call QP count, so the legacy backend warns instead.
DEEPEP_NUM_QPS = env_non_negative_int("HALO_DEEPEP_NUM_QPS", 0)
# SM count when get_theoretical_num_sms divides by zero on an inter-node Blackwell topology.
DEEPEP_DEFAULT_INTERNODE_NUM_SMS = 24
# Tokens per rank from which a MoE layer runs compute beside DeepEP by default (the shared expert beside the dispatch,
# the expert weight gradients beside the dispatch's backward). From 4,096 tokens the backward is bound by the GPU, with
# every DeepEP pass exposed, even where the forward is bound by the host; shorter forwards dispatch sync-free.
EP_OVERLAP_MIN_TOKENS = env_non_negative_int("HALO_EP_OVERLAP_MIN_TOKENS", 4096)
# The expert weight-gradient GEMMs computed while the dispatch's backward combine transfers, not before it.
EP_WGRAD_OVERLAP = env_flag("HALO_EP_WGRAD_OVERLAP", True)
# Allow shared-expert-under-combine and deferred expert weight-gradient overlap inside sync-free MoE CUDA graphs
# (4,096 and 8,192 tokens per rank), where DeepEP async stream events capture directly into the graph (on).
EP_GRAPH_OVERLAP = env_flag("HALO_EP_GRAPH_OVERLAP", True)
# A forward whose agreed capacity is at most the sync-free budget in tokens per rank dispatches with its receive counts
# kept on the device, the receive sized for the most every rank can send: no host wait per layer, and the block can
# replay as CUDA graphs. Its buffers are sized for that worst case, ep_size times the tokens a rank holds; the quack
# expert FFN's kernels stop at the received count, torch's grouped path's elementwise kernels run over the bound.
EP_SYNC_FREE_DISPATCH = env_flag("HALO_EP_SYNC_FREE_DISPATCH", True)
# The budget: set, these tokens per rank on every layer; unset (None), each EP layer takes the largest of
# EP_SYNC_FREE_BUDGETS whose worst-case buffers fit its device, above the last only on the quack expert FFN's GPUs
# (moe_layer.layer.resolve_sync_free_tokens).
EP_SYNC_FREE_TOKENS = env_int("HALO_EP_SYNC_FREE_TOKENS", None)
if EP_SYNC_FREE_TOKENS is not None and EP_SYNC_FREE_TOKENS < 0:
    logger.warning(f"Ignoring HALO_EP_SYNC_FREE_TOKENS={EP_SYNC_FREE_TOKENS} (expected a non-negative integer).")
    EP_SYNC_FREE_TOKENS = None
EP_SYNC_FREE_BUDGETS = (8192, 4096, 2048)
# Opt-in: a sync-free sort sizes its slots for 3x the balanced load instead of every slot of the receive (ep_size times
# it), and a routing that overruns that raises on the device (torch._assert_async), ending the run. Off by default, as
# skew such as identical padding tokens routed to the same experts can overrun it.
EP_BOUNDED_SYNC_FREE = env_flag("HALO_EP_BOUNDED_SYNC_FREE", False)
# The block of an EP layer that dispatches sync-free replays its reentrant checkpoint as CUDA graphs, as the Mamba and
# attention blocks do.
EP_CHECKPOINT_GRAPHS = env_flag("HALO_EP_CHECKPOINT_GRAPHS", True)
# Under HALO_GRAPHS_NO_RECOMPUTE, those graphs run the block's forward with grad and its backward, holding its activations
# and the worst-case receive for the step, instead of its first pass and its recompute (on).
EP_GRAPHS_NO_RECOMPUTE = env_flag("HALO_EP_GRAPHS_NO_RECOMPUTE", True)
# The quack expert FFN writes its combined output and the received rows' gradient at the transport's row width (zero
# past the hidden width), which the elastic backend's wire then takes without a pad pass of its own.
EP_GATHER_AT_WIRE_WIDTH = env_flag("HALO_EP_GATHER_AT_WIRE_WIDTH", True)
# An EP layer whose experts take MXFP8 operands (HALO_EP_QUACK_EXPERT_FFN_MXFP8) sends its tokens over the dispatch as
# MXFP8 rows (e4m3 and one e8m0 scale per 32, half of bf16's bytes) where its group agrees on at least
# HALO_EP_MXFP8_DISPATCH_MIN_TOKENS tokens per rank; the receiving rank widens them back to bf16 rows. Elastic backend.
EP_MXFP8_DISPATCH = env_flag("HALO_EP_MXFP8_DISPATCH", True)
EP_MXFP8_DISPATCH_MIN_TOKENS = env_non_negative_int("HALO_EP_MXFP8_DISPATCH_MIN_TOKENS", 16384)
# A receive of the MXFP8 dispatch bound for the quack expert FFN stays packed (e4m3 rows and packed scales, cached so for
# the recompute) behind a NaN carrier, gathered as the up projection's MXFP8 operand and widened only for the up weight's
# gradient, instead of widened to bf16 rows on arrival: the same bits in about half the cached bytes.
EP_MXFP8_RECV_CACHE = env_flag("HALO_EP_MXFP8_RECV_CACHE", True)
# The gradient a combine's backward dispatches to the expert ranks (the expert output's gradient) travels as MXFP8 rows
# too, where that layer's forward dispatch sent MXFP8 rows, and is widened back to bf16 rows on arrival: half of the
# backward dispatch's bytes, for an e4m3-rounded gradient in the activation gradient and down weight gradient GEMMs.
EP_MXFP8_BACKWARD_DISPATCH = env_flag("HALO_EP_MXFP8_BACKWARD_DISPATCH", False)
