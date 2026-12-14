# Disclosure: every difference from base (`db5cca3f`) at `ced0053d` / `a1771c0d`

For the writeup and the judges. Organizers: *"you should absolutely disclose all differences with base/naive approach,
otherwise we would anyway find them and lower the points"* (apsys, Discord, Dec 2).

**What was compared.**
- `git diff db5cca3f ced0053d` (the commit measured by the final 8x B200 scored run): **571 commits** (196
  first-parent), **369 files**, **+43,623 / -1,148**. That is `halo/` 115 files (+18,484 / -759), `tests/` 228 files
  (+24,187 / -292), `agent-docs/` 20 files (+719 / -55), `scripts/profiling/fallback_scan.py` (new, +133), plus
  `.github/sensitive-paths`, `competition/` (`submission.yaml`, `SUBMISSION.md`), `human-docs/configuration.md` and
  `skills/docs/docs-ownership.md`.
- `ced0053d..a1771c0d` (the branch tip of `cleanup/merged`): **4 test-only commits** (+8 / -3 across 4 files under
  `tests/`); `halo/` and `scripts/` are byte-identical between `ced0053d` and `a1771c0d`.
- **Refactors after the Dec 10 disclosure:** the `cleanup/core`, `cleanup/moe`, `cleanup/recompute` and `cleanup/mamba`
  merges (`50c76a81`, `b69bc08b`, `35e40aa1`, `668ab607`) and `352c01c4` restructure code without new switches; each
  commit message says what it leaves unchanged (same kernels, launches and bits). They were not re-checked bit for bit
  one by one here; the `final` run measured them with every kit check passing.
- **Unchanged:** `scripts/benchmarks/reference/` (the entire reference kit), `scripts/training/sft.py` (the 4 lines
  added earlier for `HALO_CUDA_MAX_CONNECTIONS` were removed in `7501a7bf`), all row configs and data, all recipes
  under `examples/`, `pyproject.toml`, and `uv.lock`. There is no re-lock, no prebuilt `.so`, and no image change. No
  training config default changed except `dataloader_persistent_workers` (section 4).

**Switches.** Every runtime optimization is behind a `HALO_*` environment variable (a few settings are DeepEP- or
library-owned). There are **91 new `HALO_*` knobs** added since `db5cca3f` (plus base's `HALO_EP_SHARED_OVERLAP`,
whose default moved from off to auto when unset). Every one of the 91 new knobs is catalogued in
`agent-docs/reference/configuration-reference.md` and matched against its `env_*` read in `halo/` at `ced0053d`.

**Measured runs cited below:**

| Tag | Tree & hardware | What |
|---|---|---|
| `final` | `ced0053d` vs `db5cca3f`, 8x B200 (Modal), Dec 11 | Final scored run via `competition/relaxed_repeats.py preview` at 1 repeat per side (51 launches: 22 measured, 2 warm-ups, 27 max-batch probes). Raw gain **4.2603x (+326.03%)** over 11/11 points, all checks passed, 0 UNEXPECTED fallbacks. |
| `fastprep` | `f500b6b7` vs `db5cca3f`, 16 pinned CPUs (Modal), Dec 11 | Reference kit CPU rows at 3 repeats per side + 1 warm-up (`data-processing-cpu16` **3.153x**, `tokenization-cpu16` **4.086x**), plus 11-tokenizer bit-exactness over the full 100k FineWeb-Edu sample. `halo/data/` and `tokenizer_backend.py` are identical between `f500b6b7` and `a1771c0d`. |
| `cold` | `ced0053d`, 8x B200 (Modal), Dec 11 | Fresh containers with every cache empty including `EP_JIT_CACHE_DIR` at `1024x1` and `8192x6`, plus 2-GPU `test_ep_deepep_precompile.py` (13/13 checks pass). |
| `h100` | `cccfcef2` vs `db5cca3f`, 8x H100 80 GB (Modal), Dec 10 | Same training code minus fast prep and cold-start trims; 1 launch per side across all 6 both-fit points (**2.28–2.52x**) plus `32768x1` head-only. |
| `run2` / `run3` | `b388a42a` / `fd18413d`, 8x B200 (Modal), Dec 10 | Single-feature ablation arms cited for per-feature attribution where noted. |

---

## 1. Default-on, bit for bit with base's path (each with its off switch)

| What | Off switch (tunable defaults) |
|---|---|
| Mamba scan outputs and chunk states kept from the first pass for the reentrant recompute. | `HALO_MAMBA2_SCAN_OUTPUT_REPLAY=0` |
| Gated-norm backward writes `dgate` directly at the projection's stride. | `HALO_GATED_NORM_DGATE_AT_GATE_STRIDE=0` |
| relu² MLP (shared expert) fused as one kernel each way. | `HALO_NEMOTRON_H_MLP_RELU2=0` |
| Fused add+norm: from 16,384 tokens, where both blocks run eagerly, a block hands its residual sum unwritten to the next block's norm, which writes it while norming it. Bitwise against sum-then-norm across 12 cases on 1x B200 (`8f60f6aa`). | `HALO_FUSED_ADD_NORM=0` |
| Block CUDA graphs: checkpointed blocks up to 4,096 tokens; recompute-free graphs for unchecked layers up to 8,192 tokens; EP block graphs. Same bits. | `HALO_CHECKPOINT_GRAPH_TOKENS=0` (4096), `HALO_GRAPHS_NO_RECOMPUTE=0`, `HALO_UNCHECKED_GRAPH_TOKENS=0` (8192), `HALO_EP_CHECKPOINT_GRAPHS=0`, `HALO_EP_GRAPHS_NO_RECOMPUTE=0` |
| Graph zero-copy: adjacent graphed layers read each other's static buffers in place, with a replay fast path. Same bits. | `HALO_GRAPH_ZERO_COPY=0` |
| Graphed MoE overlap: inside sync-free MoE graphs, the shared expert runs under the combine and expert wgrad runs under the backward transfer. Same bits. | `HALO_EP_GRAPH_OVERLAP=0` |
| Sync-free dispatch up to 8,192 tokens per rank (SM100/SM103 only): budget picked automatically from 8,192 / 4,096 / 2,048 so worst-case buffers fit 30% of the device (Lightning on B200 takes 8,192; H100 keeps base's host-synced path, `1260b276`). | `HALO_EP_SYNC_FREE_DISPATCH=0`; `HALO_EP_SYNC_FREE_TOKENS` (auto) |
| Routing sort with counted placement, replayed across recompute; combine gather with one program per row (SM100); row-strided output sum including MoE block residual + routed + shared sum in one pass (`0a009e57`). | `HALO_MOE_ROUTE_SORT_COUNTED_PLACE=0`, `HALO_EP_ROUTING_SORT_REPLAY=0`, `HALO_MOE_ROW_GATHER=0`, `HALO_ROW_SUM=0` |
| Fused top-k router (same set and order as `torch.topk`). | `HALO_EP_ROUTER_FUSED_TOPK=0` |
| Expert load count in place (one kernel). | `HALO_MOE_LOAD_COUNT_IN_PLACE=0` |
| DeepEP scheduling: dispatch, combine and combine-backward at 64 SMs in one NVLink domain; shared expert under combine; expert wgrad under backward combine; overlaps from 4,096 tokens per rank (`HALO_EP_SHARED_OVERLAP`, off in base, is now automatic when unset); combine gather at wire width; `EP_AVOID_RECORD_STREAM=1` set by backend unless exported. Base knobs `HALO_DEEPEP_NUM_SMS` / `HALO_DEEPEP_NUM_QPS` stay auto and pin every pass when set. | `HALO_DEEPEP_DISPATCH_NUM_SMS=0`, `HALO_DEEPEP_COMBINE_NUM_SMS=0`, `HALO_DEEPEP_COMBINE_GRAD_NUM_SMS=0` (64 each), `HALO_EP_SHARED_UNDER_COMBINE=0`, `HALO_EP_WGRAD_OVERLAP=0`, `HALO_EP_SHARED_OVERLAP=0`, `HALO_EP_OVERLAP_MIN_TOKENS` (4096), `HALO_EP_GATHER_AT_WIRE_WIDTH=0`, `EP_AVOID_RECORD_STREAM=0` |
| Dispatch rows sent unpadded at the hidden width. Same bits (2-GPU test). | `HALO_EP_UNPADDED_DISPATCH=0` |
| Forward combine stops sending unused top-k weights (`fbe3240f`, bitwise). | none |
| DeepEP's cached combine output dropped where only its shape is read. | `HALO_EP_DROP_DEAD_COMBINED=0` |
| MXFP8 dispatch receive kept packed for the quack FFN. Bit-identical (~13.6 GiB less at `8192x6`). | `HALO_EP_MXFP8_RECV_CACHE=0` |
| LM head on labelled rows only (fused linear cross-entropy, stays bf16). Head gradient scale runs in flat pieces (`9eb576f1`), first chunk with `beta=0` (`e0d4b155`), label count taken on device (`3d82001f`); all bit-identical. | `HALO_FUSED_LOSS_SKIP_UNLABELLED=0` |
| Unpadded batch drops its all-ones mask before the forward. | `HALO_DROP_UNPADDED_MASK=0` |
| FSDP2: forward prefetch with the LM head in its own group; LM head reduced right after fused loss; copy-in as one Triton `chunk_cat` pass. | `HALO_FSDP_FORWARD_PREFETCH=0`, `HALO_FSDP_EARLY_LM_HEAD_REDUCE=0`, `HALO_FSDP_CHUNK_CAT_KERNEL=0` |
| Next forward's FSDP2 all-gathers start inside the `AdamWBF16` step. Bit-identical; gather buffers are held from the step to the forward. | `HALO_FSDP_OPT_OVERLAP=0` |
| `AdamWBF16` one-launch step (bit-exact, SM90+ since `0d65ca24`); expert divide folded into its scale; clip host cache; clip expert norm on a side stream. | `HALO_ADAMW_FAST_KERNEL=0` (its sum of squares: section 2), `HALO_EP_FOLD_EXPERT_DIVIDE=0`, `HALO_EP_CLIP_HOST_CACHE=0`, `HALO_EP_CLIP_EARLY_EXPERT_NORM=0` |
| Balancing callback's deferred reads (same values). | `HALO_BALANCING_DEFERRED_READS=0` |
| MFU-only reductions skipped when MFU is not reported. | `HALO_STEP_HOST_TRIM=0` |
| Step metric collectives and host reads on a side stream beside the optimizer step; grad norm logged from step guard's pinned copy (`43ee01d7`). Bit-identical on 2x B200. | `HALO_STEP_TAIL_READS=0` |
| `transformers`' per-step `model.train()` returns immediately when every module already trains. | `HALO_SKIP_KEPT_TRAIN_MODE=0` |
| Load-time kernel warm-ups split across a node's ranks and parts, dealt longest-first by registered cold compile seconds, with the Mamba state walk halved (`2f258a1b`) and the EP routing family split into 4 parts (`c6cf1c77`). Cuts the longest cold warm-up part from 43–50 s to 10.3–10.5 s. Same kernels and bits. | `HALO_EP_WARM_AT_LOAD=0`, `HALO_SHARD_KERNEL_WARMUPS=0`, `HALO_KERNEL_WARMUP_PARTS=0`, `HALO_SPLIT_FA4_WARMUP=0` |
| DeepEP JIT precompile at load (`8904298d`, `ced0053d`): builds step 1's DeepEP JIT kernels in parallel `nvcc` subprocesses across ranks into `EP_JIT_CACHE_DIR`, reproducing DeepEP's cache key (skips if any DeepEP debug/dump env var is set). Same kernels and bits; 2-GPU `test_ep_deepep_precompile.py` passes bit-identical (13/13 checks); cuts cold step 1 from 40.5–42.3 s to 16.7–18.1 s. | `HALO_DEEPEP_PRECOMPILE=0` |
| Fast offline raw-text data preparation (`f500b6b7`): for `prepare_dataset.py --mode text` (no completion labels), tokenizes in one process on `gigatoken`'s Rust encoder straight from local flat-column Parquet (up to 2 GiB on disk) and packs in memory on threads with the coordinated pack's 1,000-row batches and packers (single-process only). Verifies IDs match the HF tokenizer (`add_special_tokens=False`) on `equivalence_probes`, unicode/blank/special-token texts, and the split's first and last 256 rows; declined cases report `fast-text-prep-gate` (expected), `fast-text-prep-ids` (unexpected) or `fast-text-prep-pack` (expected, multi-rank) and fall back to the HF path. Offline verified bit-identical across all 100k FineWeb-Edu rows on all 11 kit tokenizers (section 9). | `HALO_FAST_TEXT_PREP=0` |
| Router/shared-expert gradient hooks: async, bucketed (`HALO_GRAD_BUCKET_MB`, base knob, 256), fused take and write-back. **Dormant on the row:** with `HALO_EP_FSDP_REPLICATED` on (section 2), these hooks are removed; they run only with it set to `0` (where buckets at 8 ranks may reduce in another NCCL order). | `HALO_GRAD_HOOK_ASYNC=0`, `HALO_GRAD_HOOK_BUCKETS=0`, `HALO_GRAD_HOOK_FUSED=0` |

---

## 2. Default-on, not bit for bit (bf16 or fp32 rounding, not lower precision)

| What | Why the bits move | Off switch |
|---|---|---|
| Mamba-2 chunk scan, state walks, causal conv and gated norm on Triton (persistent warp-specialized Gluon on SM100/SM103), Hopper and Blackwell. Other GPUs keep base's fp32 PyTorch scan. | Base runs the scan in fp32 PyTorch; these kernels feed bf16 operands into fp32-accumulating matmuls (about 3.5e-3 against fp64, per `agent-docs/models/nemotron-h.md`), so they are not bit-identical to base. The Gluon and Triton versions match each other bit for bit, including the causal conv's packed fp32 pairs (`ab93e4c0`) and f32x2 mask packing (`5db9f297`). | `HALO_MAMBA2_KERNELS=0` |
| Expert FFN on `quack` 0.6.4 varlen grouped GEMMs (relu² experts, SM100/SM103). | Another GEMM summation order; closer to an fp32 reference. | `HALO_EP_QUACK_EXPERT_FFN=0` |
| Router's sparse backward, with dispatch and shared-expert gradients summed in it. | Input gradient summed in fp32 in another order (closer to fp64). Weight gradient and folded sums (`c47d047d`) are bit for bit. | `HALO_EP_ROUTER_SPARSE_GRAD=0`, `HALO_EP_ROUTER_DISPATCH_GRAD_SUM=0` |
| Recompute output skip (Nemotron-H only): `w·(a·W)` in place of `(w·a)·W`. | Rounding order. | `HALO_EP_RECOMPUTE_OUTPUT_SKIP=0` |
| Block pre-norm with the residual as one kernel, from 8,192 tokens and (since `0263ec94`) at 1,024–4,096 tokens on graphed blocks (covers every point). | Norm in fp32 rounded once; residual gradient summed in the same pass; weight gradient from per-program partials (output within `5e-3`, gradients within `1e-2`, `54ca3f5e`). | `HALO_NEMOTRON_H_BLOCK_NORM=0` |
| Clip norm as one sum-of-squares pass per dtype. | Relative error ~`1e-7` against `_foreach_norm`; repeatable. | `HALO_CLIP_SUM_OF_SQUARES=0`; `HALO_ADAMW_FAST_KERNEL=0` |
| FSDP2 units: wider up to 8,192 tokens per device; a unit opens at each MoE block. (The earlier 1/2-block ramp was removed in `cccfcef2`.) | At 8 ranks a regrouped parameter may reduce in another ring order. | `HALO_FSDP_SHORT_FORWARD_UNITS=0`, `HALO_FSDP_SHORT_FORWARD_TOKENS` (8192), `HALO_FSDP_MOE_UNITS=0` |
| Router and shared expert sharded by FSDP2 with their block instead of averaged by hooks. | Same average, another summation order; past 2 ranks some fp32 gradient elements move in their last bits. 2-GPU: step 1 bit-identical, later losses within `2e-6` (`a8f091fd`). | `HALO_EP_FSDP_REPLICATED=0` |
| Mamba backward's intra-chunk `d(A·dt)` by the strict-sum identity (SM100/SM103), at every point. | `dt`, `A` and `dt_bias` gradients carry `W`'s bf16 rounding (~`2e-3` relative on intra sums; within `5e-3` of fp64, `5db9f297`). | `HALO_MAMBA2_STRICT_SUM=0` |
| Experts placed across ranks by step 1's routed load, at every point. | Each token meets the same experts; combine and weight gradients sum in another order (bf16 rounding). | `HALO_EP_EXPERT_PLACEMENT=0` |
| Vocab-parallel input embedding up to 8,192 declared tokens per device (`1024x1` to `8192x1`). | Forward bitwise. Weight gradient is one fp32 sum over every rank, rounded once, where FSDP2 rounds each rank's sum first (last bits). | `HALO_VOCAB_PARALLEL_EMBED=0`; `HALO_VOCAB_PARALLEL_EMBED_MAX_TOKENS` (8192) |
| Final MoE block routes only the rows the loss scores, past the sync-free budget (`16384x1`, `32768x1`, batch-max). | Scored rows' loss and gradients equal routing every row (CPU test). On GPU the smaller receive can change the MXFP8 rows-per-expert gate, and expert wgrad sums in another order. | `HALO_EP_FINAL_MOE_SCORED_ROWS=0` |
| Nemotron-H's fp32 router GEMM and its replayed selection. | `linear_fp32` operand order. | none |

---

## 3. The MXFP8 set (default-on) and measured loss margins

The LM head stays bf16 (`HALO_FLCE_MXFP8` was dropped in `5fee85c2` for loss-margin headroom).

| Path | Engages from (Lightning `ep8` points) | Off switch |
|---|---|---|
| `quack` expert FFN: up, down and input-gradient GEMMs on MXFP8 (wgrad and dact bf16). | 4,096 received rows per local expert on average (~10,900 tokens/rank): `16384x1`, `32768x1`, batch-max. | `HALO_EP_QUACK_EXPERT_FFN_MXFP8=0`; `HALO_EP_QUACK_EXPERT_FFN_MXFP8_MIN_ROWS` (4096) |
| DeepEP forward dispatch as MXFP8 rows, widened to bf16 on arrival (or kept packed via `HALO_EP_MXFP8_RECV_CACHE`). | 16,384 tokens/rank off sync-free: `16384x1`, `32768x1`, batch-max. | `HALO_EP_MXFP8_DISPATCH=0`; `HALO_EP_MXFP8_DISPATCH_MIN_TOKENS` (16384) |
| DeepEP backward dispatch (combine's gradient) as MXFP8 rows where forward sent MXFP8 (2-GPU errors: `0.027` wire, `0.071` worst gradient, `26cfa5bb`). | Same as forward dispatch. | `HALO_EP_MXFP8_BACKWARD_DISPATCH=0` |
| Mamba in/out projections, forward and input gradient (wgrad bf16). First and last Mamba layer stay bf16. | 8,192 tokens per forward: `8192x1`, `16384x1`, `32768x1`, batch-max. | `HALO_MAMBA_MXFP8_PROJECTIONS=0`; `HALO_MAMBA_MXFP8_MIN_TOKENS` (8192); `HALO_MAMBA_MXFP8_EDGE_LAYERS` (1) |
| Shared experts' up and down projections, forward and input gradient. First and last MoE layer stay bf16. | 16,384 tokens per forward: `16384x1`, `32768x1`, batch-max. | `HALO_SHARED_EXPERT_MXFP8=0` (`dgrad`: input gradient only); `HALO_SHARED_EXPERT_MXFP8_MIN_TOKENS` (16384); `HALO_SHARED_EXPERT_MXFP8_EDGE_LAYERS` (1) |
| Attention: input gradients of stacked Q/K/V and `o_proj` on MXFP8 (forward and step-1 loss stay bf16). | 4,096 tokens per forward: `4096x1` and up. | `HALO_ATTENTION_MXFP8_PROJECTIONS=0`; `HALO_DENSE_MXFP8_MIN_TOKENS` (4096) |
| MLPs: input gradients on MXFP8 (touches only non-shared-expert MLPs while `HALO_SHARED_EXPERT_MXFP8` is set). | 4,096 tokens per forward. | `HALO_MLP_MXFP8_PROJECTIONS=0` |

Two paths (forward and backward dispatch) are transfers rather than matmuls, disclosed under the same loss-check rule.

**Final scored run (`ced0053d` vs `db5cca3f`, 8x B200, 1 repeat per side via `relaxed_repeats.py preview`, Dec 11):**
Every point passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` (0 steps outside band at
any point), and `update` (378/378). At 1 repeat the kit does not compute `loss_mean`; the table reports each launch's
own `loss_mean` shift from `recording.json` and its share of the kit's 0.5% floor.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Step-1 band share used | `loss_band` | Base `loss_mean` | Head `loss_mean` | Mean shift (share of 0.5% floor) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `1024x1` | 2,649.6 | 14,788.0 | 5.581x | 0.19 | pass | 0.94906 | 0.94895 | -0.012% (0.02) |
| `1024x32` | 11,625.4 | 52,604.4 | 4.525x | 0.03 | pass | 0.91998 | 0.92113 | +0.125% (0.25) |
| `2048x1` | 5,263.7 | 23,628.4 | 4.489x | 0.09 | pass | 0.94255 | 0.94262 | +0.007% (0.01) |
| `2048x20` | 11,729.8 | 52,673.8 | 4.491x | 0.03 | pass | 0.91047 | 0.91129 | +0.090% (0.18) |
| `4096x1` | 9,134.8 | 32,567.7 | 3.565x | 0.02 | pass | 0.92580 | 0.92585 | +0.005% (0.01) |
| `4096x11` | 11,630.9 | 51,204.3 | 4.402x | 0.02 | pass | 0.89524 | 0.89660 | +0.152% (0.30) |
| `8192x1` | 10,707.9 | 38,720.6 | 3.616x | 0.00 | pass | 0.91947 | 0.92021 | +0.080% (0.16) |
| `8192x6` | 11,339.9 | 50,227.2 | 4.429x | 0.04 | pass | 0.89102 | 0.89247 | +0.163% (0.33) |
| `16384x1` | 10,962.4 | 41,697.0 | 3.804x | 0.01 | pass | 0.90698 | 0.90909 | +0.232% (0.46) |
| `16384x3` | 11,029.7 | 47,409.1 | 4.298x | 0.02 | pass | 0.89006 | 0.89145 | +0.157% (0.31) |
| `32768x1` | 10,526.6 | 42,219.2 | 4.011x | 0.09 | pass | 0.89317 | 0.89511 | +0.217% (0.43) |
| **Geomean (11/11)** | **8,996.0** | **38,325.9** | **4.2603x** | max 0.19 | **11/11 pass** | | | **-0.012% to +0.232%** |

All 11 points stay under half of the 0.5% mean-loss floor (largest: `16384x1` at +0.232% / 0.46 and `32768x1` at
+0.217% / 0.43). In `run3` (`fd18413d`), dropping `HALO_FLCE_MXFP8` reduced `32768x1`'s mean-loss share from 0.50 to
0.41, consistent with `final`'s 0.43.

---

## 4. Organizer-approved defaults and rulings relied on

- **1-repeat `relaxed_repeats.py preview` for final submission (apsys on Discord, Dec 10, answering other
  participants):** to olety in #support, who had cited `judging.py`'s `MIN_REPEATS = 3`: *"You can use relaxed repeat
  mode in your submission"* (11:56 AM ET) and, for a row `relaxed_repeats.py` does not list, *"Yes please use 1"*
  (3:39 PM ET); to Justin Duc in #compute: *"Please use relaxed_repeat script for submission. It will count towards
  final"* (5:02 PM ET). Script
  used: `competition/relaxed_repeats.py` from `whitecircle/halo` branch `competition` tip `f46dfdbb`, file commit
  `71fadc48426797d70e9f69a90944587dd86d839a`, sha256
  `1242960dba788b1c55849dc49e384101f89d4f2a1778bba9f6553b3f949cd5d2`, saved outside the checkout.
- **Several parts in one submission (apsys, Discord #support, Dec 10):** to Sai at 7:25 PM ET: *"yep, you can optimize
  multiple parts of Nemotron and have those gains count together. the scoring formula combines the speedups based on
  how much of the reference run each part takes. that gives us one end-to-end speedup to compare across opt-nemotron."*
  To SUPREME at 8:06 PM ET: declare the SFT row as the main row and *"include the … data-processing-cpu16 result and
  repro steps in the writeup"*. So `nemotron-3.5-lightning-sft-ep8` is in `result`, and the CPU rows' results and repro
  commands are in the writeup and `SUBMISSION.md`, summarized in `notes`.
- **gigatoken (apsys, Discord #optimization, Dec 10, to another team):** *"yep, that's fine. keep the row config
  unchanged and make sure the token IDs are bit-identical across the full benchmark, not just on the probe texts.
  credit gigatoken in builds_on and the writeup"*. The row configs are unchanged, the IDs were checked over the full
  100k sample on 11 tokenizers (section 9), and gigatoken is in `builds_on`.
- **Lower-precision math (apsys, Discord, Dec 4):** *"All yes"* to "Is lower-precision math (e.g. FP8 matmuls)
  allowed during training, as long as every loss check in the kit passes?"; Discord FAQ: *"FP8 matmuls are fine"*.
- **Recompute plan and tensor reuse (Konstantin, `halo@whitecircle.ai`, by Dec 4):** fine as defaults, on the
  conditions that the reference config stays as is, the kit's checks pass, no plan is hardcoded for the benchmark
  shapes, every reference shape that fits on base still fits at the same batch, and peak memory is reported beside the
  speedup (section 8). Settings: `HALO_RECOMPUTE_PLAN`, `HALO_RECOMPUTE_PLAN_UNCHECKED`,
  `HALO_RECOMPUTE_PLAN_NET_UNCHECK` on, `HALO_RECOMPUTE_PLAN_MARGIN=0.10`, `HALO_RECOMPUTE_CHECK_INTERVAL=4`. Since
  `59ccf98c` a layer the plan unchecks captures its graph on its first unchecked call, so plan rounds settle by step 4
  and any safety drop lands by step 5, before the timed steps 6-25. Off: `HALO_RECOMPUTE_PLAN=0`.
- **Persistent loader workers (Konstantin, `halo@whitecircle.ai`, Dec 5):** `dataloader_persistent_workers` defaults to
  `True` wherever `dataloader_num_workers > 0` (the row has 2), removing ~0.3 s worker teardown on runs that exhaust
  the dataset on the last timed step. *"that's fine as a default. We will probably update it for everyone."* Off:
  `--dataloader_persistent_workers=false` (accepted by base too).
- **Launch time (apsys, Discord, Dec 5-6):** *"launch time isn't counted unless your change touches it"*. Ours
  touches it (load-time warm-ups, their split, the DeepEP precompile, lazy imports), so section 5 gives the measured
  times.

---

## 5. Process and launch settings

- **Expandable segments:** `HALO_CUDA_EXPANDABLE_SEGMENTS` (on) sets `expandable_segments:True` before CUDA
  initializes when `PYTORCH_CUDA_ALLOC_CONF` is unset. An exported `PYTORCH_CUDA_ALLOC_CONF` wins.
- **Python cyclic GC:** frozen after step 2, with a synchronized gen-1 collect every 100 steps, restored on exit. Off:
  `HALO_DISABLE_TRAINING_GC=0`.
- **Kernel caches:** `EP_JIT_CACHE_DIR` and `QUACK_HOME` default under `HF_HOME` (an exported value wins), beside the
  Triton cache base already keeps there.
- **Lazy imports:** `clearml`, `wandb`, and `bitsandbytes` are imported lazily (~1 s saved per rank at startup).
- **Launch time measurements (`ced0053d`):**
  - **Warm (`final`, 8x B200, all 11 points):**
    - Time to first step (TTFS): base **94.5–123.5 s (median 98.8 s)** vs head **71.2–91.5 s (median 79.2 s)** — head
      is faster at every point (by 7.3 to 46.1 s).
    - Time to measured window (TTW): base **96.1–132.7 s (median 112.8 s)** vs head **78.9–106.0 s (median 90.8 s)**.
  - **Truly cold (`cold`, 8x B200, `ced0053d`, every cache directory empty including `EP_JIT_CACHE_DIR`):**
    - `1024x1`: **144.4 s** cold TTFS (**72.6 s** warm); cold step 1 **16.7 s** (down from 40.5 s without precompile);
      DeepEP precompiled 14 kernels (0 missed, 0 errors); longest cold warm-up part **10.5 s** (down from 43–50 s).
    - `8192x6`: **132.3 s** cold TTFS (**75.1 s** warm); cold step 1 **18.1 s** (down from 42.3 s without precompile);
      DeepEP precompiled 11 kernels (0 missed, 0 errors); longest cold warm-up part **10.4 s**.
    - Not measured: a cold `base` (and a cold pre-change head) with the same empty caches. The cold check's
      `before` arm hung on a harness `TMPDIR` path-length bug and its budget ran out before `base`, so there is no
      measured cold base-against-head number.

---

## 6. No runtime switch, and fallbacks

Bit-for-bit or bookkeeping changes without a dedicated knob:
- DeepEP wire-pad kernel and per-forward `ForwardAgreement` record (`1fdd4a17`).
- Graph-only output projections and sums in reentrant recompute (`e4d952c9`).
- Metrics fold, balancing callback foreach batching, and world metrics on shared pinned ring (`e0d4b155`, `a7f6f40a`).
- `quack` if-rewrite scope covering FA4's modules.
- MXFP8 width gate requiring whole 128-column scale packs (`b6dbe24c`).
- FSDP2 `None`-group guard and pre-forward no-op cast skip (`7456a5ae`).
- `chunk_cat` with `evict_first` (`e0d4b155`).
- Mamba graph glue and in-place gradient views (bitwise against eager, `ebedc51f`, `eca3c6b5`).
- Shared `hardware.py` cached SM100/SM103 check (`352c01c4`).
- `quack` FFN warm-up verdict and DeepEP SM count agreed across dispatch group before latching (`2395449b`); MoE block
  refused to graph by every rank runs eagerly (`0d65ca24`).
- Hook buckets fuse only into fp32 slots; Mamba MXFP8 warm-up skipped when no forward reaches its threshold (`36037a76`).
- Expert-placement move gathers in slices of at most 256 MiB (`b6dbe24c`, `3a9fdedd`).
- Single-process `coordinated_map.logged_operation` so `HALO_FAST_TEXT_PREP` emits the exact stage log lines the
  reference kit parses (`f500b6b7`).

**Fallbacks (`HALO_KERNEL_FALLBACK=1` default on; `HALO_FALLBACK_STRICT=0` default off):**
- `halo/kernels/gpu_fallback.py`: when a load-time warm-up raises (Gluon Mamba/block-norm, quack expert FFN, MXFP8
  projections), its family disables for the process with one `[halo-fallback] UNEXPECTED kernel-off:<family>` WARNING
  and runs over Triton, PyTorch or bf16. A block whose graph capture raises without collectives keeps its eager
  checkpoint. `HALO_KERNEL_FALLBACK=0` is strict mode (fails the run); `HALO_FALLBACK_STRICT=1` raises `FallbackError`
  on any unexpected fallback.
- **Final scored run fallback scan (`ced0053d-pv1`):** `scripts/profiling/fallback_scan.py --fail_on_unexpected` over all
  12 head launches (11 measured + `1024x1/warm-up-head`) exited **0** with **zero UNEXPECTED kinds** and rank-0
  train-end summaries in every launch. Expected kinds observed: `graph-eager:EPNemotronHMoELayer:over-sync-free-budget`
  (7), `graph-eager:FSDPNemotronHBlock:over-token-limit` (8), `mxfp8-dispatch-off:sync-free` (5),
  `mxfp8-experts-off:rows` (5), `mxfp8-mamba-off:edge-layer` (12), `mxfp8-projections-off:tokens` (5),
  `recompute-plan-off:all-graphed` (4), `sync-free-over-budget` (7), `vocab-parallel-embed` (7).

---

## 7. Off by default, and removed before submission

**Off by default at `ced0053d` / `a1771c0d`:**
- Only `HALO_FALLBACK_STRICT` (default `0`, test mode) among the 91 new switches.
- Non-default modes of on-by-default switches: `HALO_KERNEL_FALLBACK=0`; `1` (full forward MXFP8) for
  `HALO_ATTENTION_MXFP8_PROJECTIONS` and `HALO_MLP_MXFP8_PROJECTIONS`; `dgrad` for `HALO_MAMBA_MXFP8_PROJECTIONS` and
  `HALO_SHARED_EXPERT_MXFP8`; `HALO_EP_SHARED_OVERLAP=1` or `0` (forces overlap at every length).

**Removed before submission (not in `ced0053d` / `a1771c0d`):**

| What | Knob | Why removed | Commit |
|---|---|---|---|
| LM-head MXFP8 input gradient (`dx`) | `HALO_FLCE_MXFP8` | Dropped for loss-margin headroom at `32768x1` (`run3` mean-loss margin 0.50 -> 0.41; negligible step-time delta). | `5fee85c2` |
| CUDA device max connections override | `HALO_CUDA_MAX_CONNECTIONS` | Opt-in knob measured neutral in `run2`; also restored `scripts/training/sft.py` to base. | `7501a7bf` |
| FSDP short-forward 1/2-block unit ramp | `HALO_FSDP_SHORT_FORWARD_UNIT_RAMP` | Removing it was +2.0% / +1.6% / +0.8% faster at 1k / 2k / 4k on B200. | `cccfcef2` |
| CPU gloo EP forward agreement | `HALO_EP_CPU_AGREE` | Audit flagged a new CPU gloo failure vector base never had; removing it was faster/neutral. | `cccfcef2` |
| Hopper routed relu² hook | `HALO_HOPPER_PLAIN_RELU2`, `HALO_HOPPER_PLAIN_RELU2_MIN_ELEMENTS` | Off; paired quack-SM90 FFN not shipped. | `0b077834` |
| Fused bf16 QKV | `HALO_ATTENTION_FUSED_QKV` | Off; moved embedding gradient in CPU replay tests. | `9e1f1a9c` |
| LM-head MXFP8 logits (`=1`) | `HALO_FLCE_MXFP8=1` | Used 30.7% of mean-loss margin before `dx` itself was later dropped. | `48004fd5` |
| bf16-wire reduce-scatter | `HALO_FSDP_BF16_WIRE_REDUCE` | Off; organizers never answered `fp32_grad_reduce: true` question. | `fe758765` |
| Bounded sync-free sort | `HALO_EP_BOUNDED_SYNC_FREE` | Off; slot overrun ended the run; unmeasured on 8 GPUs. | `cf92177e` |
| Replicated spine & unshard under log | `HALO_FSDP_UNSHARD_UNDER_LOG` | Reverted before Dec 7. | before Dec 7 |

---

## 8. Peak memory (`final`, `ced0053d` vs `db5cca3f`, 8x B200, GiB)

Peak memory above base is expected and organizer-approved (section 4): up to 8,192 tokens it comes mainly from
recompute-free CUDA graphs and sync-free receive buffers (sized to <=30% of device); from 16,384 tokens and at
batch-max the step-2 recompute plan spends remaining headroom up to its 0.10 margin.

| Point | Base alloc / reserved GiB | Head alloc / reserved GiB | Δ alloc / Δ reserved GiB | Base TTFS / TTW s | Head TTFS / TTW s |
|---|---:|---:|---:|---:|---:|
| `1024x1` | 35.9 / 41.5 | 46.2 / 51.1 | +10.3 / +9.6 | 94.5 / 96.1 | 71.2 / 78.9 |
| `1024x32` | 71.8 / 84.3 | 128.9 / 136.1 | +57.1 / +51.8 | 121.4 / 132.7 | 82.1 / 90.0 |
| `2048x1` | 35.9 / 42.6 | 53.9 / 60.8 | +18.0 / +18.2 | 95.0 / 96.6 | 80.8 / 90.8 |
| `2048x20` | 82.6 / 105.7 | 142.0 / 149.4 | +59.4 / +43.7 | 98.0 / 112.0 | 89.9 / 99.1 |
| `4096x1` | 36.3 / 46.8 | 69.5 / 79.2 | +33.2 / +32.4 | 98.6 / 100.5 | 76.2 / 91.2 |
| `4096x11` | 88.0 / 123.0 | 138.7 / 148.9 | +50.7 / +25.9 | 98.8 / 114.4 | 91.5 / 100.9 |
| `8192x1` | 39.6 / 48.0 | 101.1 / 116.3 | +61.5 / +68.3 | 123.5 / 126.6 | 77.4 / 106.0 |
| `8192x6` | 93.3 / 117.7 | 137.6 / 150.0 | +44.3 / +32.3 | 114.1 / 131.4 | 81.6 / 91.4 |
| `16384x1` | 50.3 / 63.1 | 79.0 / 84.3 | +28.7 / +21.2 | 96.9 / 102.9 | 78.3 / 83.1 |
| `16384x3` | 93.4 / 125.8 | 137.4 / 150.1 | +44.0 / +24.3 | 101.2 / 119.1 | 73.0 / 83.0 |
| `32768x1` | 71.9 / 84.9 | 129.1 / 136.0 | +57.2 / +51.1 | 100.4 / 112.8 | 79.2 / 87.7 |

---

## 9. Extra CPU rows and cross-architecture / GPU verification

- **CPU reference rows (`fastprep`, `f500b6b7` vs `db5cca3f`, 16 pinned CPUs, 3 repeats per side + 1 warm-up; data-prep
  code identical at `a1771c0d`):**
  - `nemotron-3.5-lightning-data-processing-cpu16`: `3,486.0 -> 10,990.2 rows/s`, **3.153x (+215.3%)**, launch-to-exit
    median `56.9 -> 35.8 s`, CPU-s/pinned-CPU/s `0.69 -> 0.10`. Checks: `inputs`, `batch_digests`, `cold_launches`,
    `whole_launch` all passed.
  - `nemotron-3.5-lightning-tokenization-cpu16`: `3,923,627.5 -> 16,031,735.1 text-tokens/s`, **4.086x (+308.6%)**,
    launch-to-exit median `54.1 -> 33.3 s`, CPU-s/pinned-CPU/s `0.70 -> 0.10`. Checks: all passed.
  - **Bit-exactness:** 0 mismatches across all 100,000 FineWeb-Edu sample rows on all 11 kit tokenizers (Nemotron 3.5
    Lightning, gpt-oss-20b openai & unsloth, Qwen3-0.6B, Qwen3-4B, Qwen3.6-35B, Gemma 4, Mistral Small 4, Inkling 2,
    Muse Glimmer, Muse Spark), plus a Unicode/control/special-token stress set, plus SFT-row data at 1k/8k/32k. Three
    other tokenizers (Ling 3, Ling mini, Ring) did not load in the test environment and were not checked; on a
    tokenizer gigatoken cannot load, the gate declines and the HF path runs.
- **8x H100 80 GB check (`h100`, `cccfcef2` vs `db5cca3f`, Modal, Dec 10, Halo `hopper-1.3.0`):**
  - All 6 base-fitting points passed with no OOM and all kit checks passing at **2.28–2.52x** (`8192x1` 2.28x, `4096x7`
    2.37x, `8192x3` 2.39x, `1024x16` 2.52x, `2048x12` 2.43x, `16384x1` 2.39x); `32768x1` also fit head-only.
  - Caveat: `8192x1` ran near the 80 GB edge (`64.4` GiB alloc, `77.2` of `81.6` GB `nvidia-smi`), triggering the step-8
    `recompute-plan-over` safety drop (~8% slower for steps 9–25, all checks still pass).
- **B300 (`sm_103a`) compile check (CPU, Dec 10):** all 94 Triton/Gluon kernels (166 specializations) and all 10 quack
  expert-FFN GEMMs compiled cleanly to `sm_103a` cubins (0 failures; peak shared mem 209,592 B < 232,448 B). Not run on
  B300 hardware; FA4 and DeepEP compile at runtime.

---

## Knob index (all 91 new `HALO_*` knobs at `ced0053d` / `a1771c0d`)

Every knob below is checked against `halo/` and catalogued in `agent-docs/reference/configuration-reference.md`:

- **Tunable thresholds / defaults (18 new, plus 4 base knobs):** `HALO_CHECKPOINT_GRAPH_TOKENS` (4096), `HALO_UNCHECKED_GRAPH_TOKENS` (8192),
  `HALO_EP_SYNC_FREE_TOKENS` (auto), `HALO_EP_OVERLAP_MIN_TOKENS` (4096), `HALO_DEEPEP_DISPATCH_NUM_SMS` (64),
  `HALO_DEEPEP_COMBINE_NUM_SMS` (64), `HALO_DEEPEP_COMBINE_GRAD_NUM_SMS` (64), `HALO_EP_QUACK_EXPERT_FFN_MXFP8_MIN_ROWS`
  (4096), `HALO_EP_MXFP8_DISPATCH_MIN_TOKENS` (16384), `HALO_MAMBA_MXFP8_MIN_TOKENS` (8192),
  `HALO_MAMBA_MXFP8_EDGE_LAYERS` (1), `HALO_DENSE_MXFP8_MIN_TOKENS` (4096), `HALO_SHARED_EXPERT_MXFP8_MIN_TOKENS`
  (16384), `HALO_SHARED_EXPERT_MXFP8_EDGE_LAYERS` (1), `HALO_FSDP_SHORT_FORWARD_TOKENS` (8192),
  `HALO_VOCAB_PARALLEL_EMBED_MAX_TOKENS` (8192), `HALO_RECOMPUTE_PLAN_MARGIN` (0.10), `HALO_RECOMPUTE_CHECK_INTERVAL`
  (4), plus base knobs `HALO_DEEPEP_NUM_SMS` (auto), `HALO_DEEPEP_NUM_QPS` (auto), `HALO_EP_SHARED_OVERLAP` (auto, was
  off in base), and `HALO_GRAD_BUCKET_MB` (256).
- **Default-on feature switches (72):** `HALO_ADAMW_FAST_KERNEL`, `HALO_ATTENTION_MXFP8_PROJECTIONS`,
  `HALO_BALANCING_DEFERRED_READS`, `HALO_CLIP_SUM_OF_SQUARES`, `HALO_CUDA_EXPANDABLE_SEGMENTS`,
  `HALO_DEEPEP_PRECOMPILE`, `HALO_DISABLE_TRAINING_GC`, `HALO_DROP_UNPADDED_MASK`, `HALO_EP_CHECKPOINT_GRAPHS`,
  `HALO_EP_CLIP_EARLY_EXPERT_NORM`, `HALO_EP_CLIP_HOST_CACHE`, `HALO_EP_DROP_DEAD_COMBINED`,
  `HALO_EP_EXPERT_PLACEMENT`, `HALO_EP_FINAL_MOE_SCORED_ROWS`, `HALO_EP_FOLD_EXPERT_DIVIDE`,
  `HALO_EP_FSDP_REPLICATED`, `HALO_EP_GATHER_AT_WIRE_WIDTH`, `HALO_EP_GRAPHS_NO_RECOMPUTE`, `HALO_EP_GRAPH_OVERLAP`,
  `HALO_EP_MXFP8_BACKWARD_DISPATCH`, `HALO_EP_MXFP8_DISPATCH`, `HALO_EP_MXFP8_RECV_CACHE`,
  `HALO_EP_QUACK_EXPERT_FFN`, `HALO_EP_QUACK_EXPERT_FFN_MXFP8`, `HALO_EP_RECOMPUTE_OUTPUT_SKIP`,
  `HALO_EP_ROUTER_DISPATCH_GRAD_SUM`, `HALO_EP_ROUTER_FUSED_TOPK`, `HALO_EP_ROUTER_SPARSE_GRAD`,
  `HALO_EP_ROUTING_SORT_REPLAY`, `HALO_EP_SHARED_UNDER_COMBINE`, `HALO_EP_SYNC_FREE_DISPATCH`,
  `HALO_EP_UNPADDED_DISPATCH`, `HALO_EP_WARM_AT_LOAD`, `HALO_EP_WGRAD_OVERLAP`, `HALO_FAST_TEXT_PREP`,
  `HALO_FSDP_CHUNK_CAT_KERNEL`, `HALO_FSDP_EARLY_LM_HEAD_REDUCE`, `HALO_FSDP_FORWARD_PREFETCH`, `HALO_FSDP_MOE_UNITS`,
  `HALO_FSDP_OPT_OVERLAP`, `HALO_FSDP_SHORT_FORWARD_UNITS`, `HALO_FUSED_ADD_NORM`, `HALO_FUSED_LOSS_SKIP_UNLABELLED`,
  `HALO_GATED_NORM_DGATE_AT_GATE_STRIDE`, `HALO_GRAD_HOOK_ASYNC`, `HALO_GRAD_HOOK_BUCKETS`, `HALO_GRAD_HOOK_FUSED`,
  `HALO_GRAPHS_NO_RECOMPUTE`, `HALO_GRAPH_ZERO_COPY`, `HALO_KERNEL_FALLBACK`, `HALO_KERNEL_WARMUP_PARTS`,
  `HALO_MAMBA2_KERNELS`, `HALO_MAMBA2_SCAN_OUTPUT_REPLAY`, `HALO_MAMBA2_STRICT_SUM`, `HALO_MAMBA_MXFP8_PROJECTIONS`,
  `HALO_MLP_MXFP8_PROJECTIONS`, `HALO_MOE_LOAD_COUNT_IN_PLACE`, `HALO_MOE_ROUTE_SORT_COUNTED_PLACE`,
  `HALO_MOE_ROW_GATHER`, `HALO_NEMOTRON_H_BLOCK_NORM`, `HALO_NEMOTRON_H_MLP_RELU2`, `HALO_RECOMPUTE_PLAN`,
  `HALO_RECOMPUTE_PLAN_NET_UNCHECK`, `HALO_RECOMPUTE_PLAN_UNCHECKED`, `HALO_ROW_SUM`, `HALO_SHARD_KERNEL_WARMUPS`,
  `HALO_SHARED_EXPERT_MXFP8`, `HALO_SKIP_KEPT_TRAIN_MODE`, `HALO_SPLIT_FA4_WARMUP`, `HALO_STEP_HOST_TRIM`,
  `HALO_STEP_TAIL_READS`, `HALO_VOCAB_PARALLEL_EMBED`.
- **Default-off test switch (1):** `HALO_FALLBACK_STRICT`.

*(Count check: 18 new tunable thresholds + 72 default-on switches + 1 default-off switch = **91** new `HALO_*` knobs.)*
