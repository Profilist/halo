# Expert Parallelism (EP)

EP distributes MoE experts across GPUs to cut per-GPU expert memory while keeping full data
parallelism. EP is orthogonal to DP: unlike CP, TP and ETP it never reduces `data_parallel_size`.
Every GPU loads different data and holds a different expert slice; tokens reach the right experts via
DeepEP all-to-all.

Use it when expert layers exceed single-GPU memory. Why the tokens-per-expert count sets the speed of
every expert GEMM:
[GPU Training Theory → Rows per expert in an MoE layer](../reference/gpu-training-theory.md#rows-per-expert-in-an-moe-layer).

EP requires [DeepEP](https://github.com/deepseek-ai/DeepEP) and has no NCCL fallback. FSDP2 syncs the
non-EP gradients, and the EP layers and the trainer sync the rest
([Gradient synchronization](#gradient-synchronization)). [Expert Tensor
Parallelism](expert-tensor-parallelism.md) further shards each expert's FFN inside the EP group.

Every family's EP layer subclasses `EPMoELayerBase` (`halo/distributed/expert_parallel/moe_layer/layer.py`),
which owns construction and the forward: dispatch, expert compute, combine. Expert compute, routing,
gradient-sync hooks, native expert LoRA, the balancing bias and the collective half of the checkpoint
export are one mixin each in `moe_layer/`. The export's layout half is model-side: each family's
`MoEFamilySpec.expert_layout`, applied by `to_hub_expert_tensors` (`halo/models/moe/expert_layout.py`) in
the gather and in `merge_ep_shards.py` alike. Callers reach the layers through `named_ep_layers(model)`.

![EP token routing: each rank routes its own batch's tokens by router top-k, DeepEP's dispatch all-to-all sends every token to the rank that owns its expert, a grouped GEMM runs the local experts, and the combine all-to-all returns each token to its origin rank](../assets/diagrams/ep_token_routing.png)

## Supported models

| Model | HF Class | EP Layer | Per-family page |
|---|---|---|---|
| GPT-OSS | `GptOssMLP` | `EPGptOssMoELayer` | [gpt-oss.md](../models/gpt-oss.md) |
| Qwen3 MoE | `Qwen3MoeSparseMoeBlock` | `EPQwen3MoELayer` | [qwen3.md](../models/qwen3.md#qwen3-moe) |
| Qwen3.5 / Qwen3.6 MoE | `Qwen3_5MoeSparseMoeBlock` | `EPQwen3_5MoELayer` | [qwen3_5.md](../models/qwen3_5.md) |
| Qwen3-Next | `Qwen3NextSparseMoeBlock` | `EPQwen3NextMoELayer` (subclasses `EPQwen3_5MoELayer`) | [qwen3-next.md](../models/qwen3-next.md) |
| Qwen3.8-Flash-Next | `Qwen4ExpTextSparseMoeBlock` | `EPQwen4ExpMoELayer` (subclasses `EPQwen3NextMoELayer`) | [qwen4_exp.md](../models/qwen4_exp.md) |
| GLM-4 MoE Lite | `Glm4MoeLiteMoE` | `EPGlm4MoELayer` | [glm4.md](../models/glm4.md) |
| Laguna | `LagunaSparseMoeBlock` | `EPLagunaMoELayer` (subclasses `EPGlm4MoELayer`) | [laguna.md](../models/laguna.md) |
| Inkling | `InklingMoE` | `EPInklingMoELayer` | [inkling.md](../models/inkling.md) |
| Inkling 2 | `Inkling2SparseMoeBlock` | `EPInkling2MoELayer` | [inkling2.md](../models/inkling2.md) |
| Inkling-2-Mini | `Inkling2LoopSparseMoeBlock` | `EPInkling2LoopMoELayer` | [inkling2.md](../models/inkling2.md#inkling-2-mini) |
| Bailing MoE / Ling | `BailingMoeV2SparseMoeBlock`, `BailingMoeV3SparseMoeBlock` (Ling 3.0) | `EPBailingMoELayer` | [bailing.md](../models/bailing.md) |
| LFM-2 MoE | `Lfm2MoeSparseMoeBlock` | `EPLfm2MoELayer` | [lfm2.md](../models/lfm2.md) |
| Gemma 4 MoE | `Gemma4TextExperts` | `EPGemma4MoELayer` | [gemma4.md](../models/gemma4.md) |
| Mistral4 | `Mistral4MoE` | `EPMistral4MoELayer` | [mistral4.md](../models/mistral4.md) |
| DeepSeek-V4 | `DeepseekV4SparseMoeBlock` | `EPDeepseekV4MoELayer` | [deepseek-v4.md](../models/deepseek-v4.md) |
| Zaya | `ZayaSparseMoeBlock` | `EPZayaMoELayer` | [zaya.md](../models/zaya.md) |
| Cohere2 MoE | `Cohere2MoeSparseMoeBlock` | `EPCohere2MoELayer` | [cohere2-moe.md](../models/cohere2-moe.md) |
| GLM-5 Next | `Glm5NextTextMoE` | `EPGlm5NextMoELayer` | [glm5-next.md](../models/glm5-next.md) |
| Step-3.7 Flash | `Step3p7SparseMoeBlock` | `EPStep3p7MoELayer` | [step3p7.md](../models/step3p7.md) |
| Nemotron-H | `NemotronHMoE` | `EPNemotronHMoELayer` | [nemotron-h.md](../models/nemotron-h.md) |
| Muse Spark Open | `MuseSparkMoE` | `EPMuseSparkMoELayer` | [muse-spark.md](../models/muse-spark.md) |

Source of truth: `MOE_LAYER_MAP` in `halo/distributed/expert_parallel/families/roster.py`, built from its
explicit import of every family class.

- **Bailing / Ling** need `trust_remote_code=True` and have no aux router loss; under EP they balance
  through the gate's native `expert_bias` (`moe_balancing: auto` resolves to `bias_update`), so the
  gate trains unfrozen ([Bailing → Router balancing](../models/bailing.md#router-balancing)).
- **LoRA** targets attention through PEFT and the experts through the native grouped adapters, which
  take the expert names listed in `lora_target_modules`. Attention adapters are replicated across EP
  ranks; expert adapters are rank-local and gathered on save.

    The grouped adapters honor `r` / `alpha` / `dropout` / `use_rslora`, with `r` a multiple of 8 for
    the grouped GEMM's stride. A knob with no grouped implementation (`use_dora`,
    `lora_target_parameters`) is rejected, so it never applies to the attention half alone
    ([PEFT](../optimization/peft.md#moe-models--expert-targets-and-full-trained-modules)).

### Per-family EP restrictions

A family declares ten capabilities, nine on its `MoEFamilySpec` and one on its EP layer, all on by
default; a family turning one off is the whole restriction. Every family absent from the table inherits the defaults and runs the full
EP surface. The table is pinned against the specs and classes by
`tests/cpu/parallelism/test_docs_limitation_tables.py`.

| Family | Restricted capability | Declaration |
|---|---|---|
| Bailing MoE / Ling | transient balancing bias — routing runs entirely inside the hub gate, so bias-update balancing requires the native `expert_bias` slot and raises rather than falling back to a trainer-only side-buffer ([MoE balancing modes](../training-methods/callbacks.md#moe-balancing-modes)) | `_supports_transient_balancing_bias` |
| Gemma 4 MoE | routing replay | `FAMILY.supports_routing_replay` |
| Gemma 4 MoE | `fp32_non_ep_params` — refused at load ([Precision control](#precision-control)) | `FAMILY.supports_fp32_non_ep_params` |
| Inkling | RL weight sync — no sync into either pinned engine's Inkling loader validated | `FAMILY.weight_sync_refusal` |
| Inkling 2 | RL weight sync — no sync into either pinned engine's Inkling 2 loader validated; `rollout_adapter_sync` on vLLM pushes none ([Adapter sync](../infrastructure/rollout-servers.md#adapter-sync)) | `FAMILY.weight_sync_refusal` |
| Inkling-2-Mini | RL weight sync and adapter sync — no engine run has served it, and its spec lists no adapter-sync backend | `FAMILY.weight_sync_refusal` |
| Inkling-2-Mini | routing replay — a looped layer routes once per pass, so a replayed selection would need one per pass | `FAMILY.supports_routing_replay` |
| Zaya | gradient checkpointing | `FAMILY.supports_gradient_checkpointing` |
| Zaya | routing replay | `FAMILY.supports_routing_replay` |
| Cohere2 MoE | RL weight sync — no end-to-end sync validated against either pinned server | `FAMILY.weight_sync_refusal` |
| Cohere2 MoE | lazy loading — no lazy load of the Command A+ checkpoint has been checked against `from_pretrained` | `FAMILY.supports_lazy_loading` |
| Nemotron-H | RL weight sync — both pinned engines serve the release, but no sync into either is validated | `FAMILY.weight_sync_refusal` |
| Nemotron-H | training the composite through the release's modeling file — its forward hands the text tower no `seq_idx` and reads no `image_grid_hw` | `FAMILY.remote_composite_refusal` |
| Qwen3-Next | RL weight sync — both pinned engines load the per-expert keys the gather emits, but no sync into either is validated | `FAMILY.weight_sync_refusal` |
| Muse Spark Open | expert TP — `experts.post_expert_norm` normalizes each expert's whole output before its routing weight, so the sum of the shards' partial outputs after the combine is another function; refused at load ([Muse Spark](../models/muse-spark.md#what-is-refused)) | `FAMILY.expert_tp_refusal` |
| Muse Spark Open | image rows — no row has carried `MuseSparkProcessor`'s pixel inputs to the vision tower; refused before the load ([Muse Spark](../models/muse-spark.md#what-is-refused)) | `FAMILY.image_rows_refusal` |
| Muse Spark Open | expert LoRA over the NVFP4 release's frozen banks — no merge folds a delta into the packed experts and no pinned engine serves the family's adapters; refused off `config.json`, before the process groups ([NVFP4 release](../models/muse-spark.md#nvfp4-release)) | `FAMILY.frozen_expert_lora_refusal` |

A second class of weight-sync restriction sits outside that table, keyed on the model type and
the engine. Each client declares the model types its pinned release cannot take an online update for
(`UNSERVABLE_MODEL_TYPES` in `halo/weight_sync/clients/`), and `reject_unsyncable_model`
refuses that model+backend pair at trainer construction, quoting the loader fact.

The SGLang client's list is the longer of the two: Laguna and Step-3.7 sync on vLLM only. Full roster
with each reason:
[Rollout Servers](../infrastructure/rollout-servers.md#which-families-each-engine-serves).

Each axis owns its attention-side support. Which families TP can shard is
`TP_SHARDABLE_ATTENTION_CLASSES` ([TP](tensor-parallelism.md#supported-models)), and which CP can
split is the Ulysses wrapper registry
([CP](context-parallelism.md#supported-model-architectures)). Router balancing per family:
[Callbacks](../training-methods/callbacks.md#balancingbiascallback).

## EP grouping

`ep_size` must divide `num_experts` exactly; DeepEP dispatch assumes an equal number of
experts on every rank. `reject_unsupported_model` raises off `config.json` at the top of
`load_distributed_model`, before the process groups and the meta shell.
`EPConfig.finalize_expert_assignment` re-checks it once the EP groups exist.

`ep_group_size` must divide the NVLink domain (node-local). Under `ep_scope="global"` the bound is
the world (the stage under PP), and divisibility alone is not enough: the group must also tile it as
equal contiguous per-domain blocks ([Multi-Node](multi-node.md#node-local-vs-cross-node-ep)).

On a single 8-GPU node every pure-EP job is DP=8; what changes is how many DeepEP dispatch groups
form.

![EP groups: world 4 at ep_size 2 forms two 2-rank DeepEP dispatch groups, each rank owning 16 of 32 experts while still reading its own batch (dp 4); ranks holding the same expert slice are DP replicas averaged after the backward](../assets/diagrams/ep_group_hierarchy.png)

With 32 experts, world 4 and `ep_size=2`, two EP groups of 2 GPUs form, each GPU holds 16 experts, and
DP is 4. Node-local EP assigns consecutive ranks within a domain; cross-node EP (`ep_scope="global"`)
uses the column-block layout ([Multi-Node](multi-node.md#node-local-vs-cross-node-ep)).

`ep_scope="auto"` picks node-local when `ep_group_size <= nvlink_domain_size`,
else cross-node. `"node"` forces NVLink-only groups; `"global"` spans domains over RDMA.

### Single-domain multi-group EP races and hangs

Inside one NVLink domain (not one OS node; on NVL72 the domain is the rack), `ep_size=4` on
8 GPUs (two 4-rank groups) makes the groups' DeepEP combine barriers
race FSDP2's DP-wide NCCL collectives.

Both backends fail, with different symptoms, measured on 8×B300 against a clean `ep8` control. The
`legacy` buffer (DeepEP V1) deadlocks deterministically at about step 2 (`DeepEP timeout check failed`, then
`cudaErrorLaunchFailure`); the `elastic` default (V2) faults with `CUDA error: Invalid access of peer
GPU memory over nvlink`. Gradient checkpointing on or off does not change this, and
`CUDA_DEVICE_MAX_CONNECTIONS=1` (baked into the images) does not cover it.

The predicate is `ParallelismConfig.is_racy_single_domain_multigroup_ep`: one NVLink domain,
`ep_size > 2` and `ep_group_size < nvlink_domain_size`. It keys on `ep_group_size`, not `ep_size`.
`parallelism_rules._reject_single_domain_multigroup_ep` rejects the shape at config
construction, before the model loads, hand-built configs included. Deferring the cross-replica
average does not help here. On one domain FSDP2 still shards the non-expert parameters over every
rank, as `is_deferred_dp` engages only across domains, so its reduce-scatter spans the whole domain
while each combine spans a subset.

The safe single-node pure-EP shapes form one group or 2-rank groups:

- `ep_size` equal to the job's GPU count forms a single group. `ep4` on 4 GPUs runs clean (the
  online-GRPO shape where training GPUs join EP and a separate vLLM server holds the rest); `ep4` on 8
  races.
- `ep_size == gpus_per_node` forms one group across the node (`ep8` on 8).
- `ep_size == 2` forms many 2-rank groups, clean.

The only 4-way expert split left on 8 GPUs is EP+ETP (`ep4 + etp2`). The gate accepts it because
`ep_group_size` then fills the domain, although its DeepEP dispatch groups stay 4 ranks wide.
`make bench` measures it and the GPU test matrix runs `ep2 + etp4` ([ETP validation rules](expert-tensor-parallelism.md#validation-rules)). Attention TP does not help:
it leaves `ep_group_size` untouched, so `ep4 + tp2` is rejected exactly like bare `ep4`.

### Multi-node multi-group EP is supported

Across nodes, multiple EP groups (`num_ep_groups > 1`) are data-parallel replicas: node-local
EP across domains, or a cross-node EP group replicated within a larger cluster. Halo avoids the
race there by keeping every backward-time collective inside the EP group and deferring the
cross-replica DP average to one post-backward sweep. Node-local `ep8×2` matched
single-group `ep16` on two 8-GPU machines in a run before 1.2.0
([Verified topologies](multi-node.md#verified-topologies)).

That sweep covers every shape holding more than one EP group, the single-node ones (`ep2`,
`ep2+tp2`) included. Mechanism:
[Multi-Node → deferred cross-replica sync](multi-node.md#deferred-cross-replica-sync).

## Quick start

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py \
    examples/sft/gptoss/gptoss-20b-multinode-ep.yaml \
    --expert_parallel_size=8 --use_grouped_gemm=true
```

The recipe pins the per-expert loop for its own ep16; at ep8 grouped GEMM is faster
([Grouped GEMM](../optimization/grouped-gemm.md#grouped-vs-the-loop-path)).

EP patching and gradient sync are automatic. Programmatically, pass
`parallelism_config=ParallelismConfig(ep_size=8)`; `trainer.save_model()` gathers expert slices, and
`trainer.cleanup_ep()` destroys DeepEP buffers before exit.

## Configuration

The EP flags (`expert_parallel_size`, `ep_scope`, `nvlink_domain_size`, `use_grouped_gemm`,
`ep_buffer_backend`, the `fp32_*` masters, `fp32_grad_reduce`) and their defaults:
[Configuration reference → ParallelismConfig](../reference/configuration-reference.md#parallelismconfig);
`save_sharded_ep`:
[checkpoint flags](../reference/configuration-reference.md#model-checkpoint-and-from-scratch-flags).

Training args: `bf16=True`, and `gradient_checkpointing=True` where activations do not fit: GC off is the
largest throughput lever ([Maximizing achieved TFLOPS](../optimization/throughput-benchmarks.md#maximizing-achieved-tflops)).
With GC the trainer calls `enable_scoped_gradient_checkpointing()` and sets
`args.gradient_checkpointing=False` so HF Trainer does not re-enable it.

**`fp32_grad_reduce`** upcasts the router gradient (always reduced) and the expert cross-replica
gradient (only when `num_ep_groups > 1`) to fp32 for the collective and writes back bf16. A bf16
reduction is lossy and its error grows with the rank count, so enable it for many-rank or multi-node EP.

### Precision control

| Flag | Scope | Effect |
|---|---|---|
| `fp32_router` | Router/gate weights | FP32 master. The routing matmul runs at the dtype the router weight holds at the forward: FP32 wherever no FSDP2 group casts it (`ep_group_size > 1`, `fsdp_shard_ep1_experts: false`, a frozen router whose dtype no trainable parameter shares, which the wrap leaves out of its shard groups, and any run FSDP2 does not wrap: one rank, TP at `data_parallel_size == 1`, an unwrapped copy); BF16 under FSDP2's `param_dtype` where FSDP2 wraps an `ep_group_size == 1` router under `fsdp_shard_ep1_experts`, which takes its own shard group |
| `fp32_experts` | Expert weights | FP32 master, BF16 compute. No effect when FSDP2 manages replicated experts (`fsdp_shard_ep1_experts` at `ep_group_size == 1`) — set `fsdp_shard_ep1_experts: false` for fp32 expert masters there |
| `fp32_non_ep_params` | Attention, embed, norm | FP32 master, BF16 compute |

`fp32_router` and `fp32_experts` are read only by the EP layers: a run that builds none (a dense model, a family with no EP layer, `use_grouped_gemm: false` at `ep_group_size == 1`) is refused at load.

Training checkpoints keep these masters in fp32 and exports write them bf16
([What gets saved](../reference/checkpoints.md#what-gets-saved)).

Construction restores their checkpoint values before the EP layers adopt them, through one shared
selector (`halo/model_loading/parallel/fp32_masters.py`): [Load precision](../models/README.md#load-precision).

`fp32_non_ep_params: true` unconditionally implies `fp32_router: true`: every family except Gemma 4
keeps its router inside the EP layer, which that upcast skips, so the implication keeps every
non-expert weight an FP32 master.

**Gemma 4: `fp32_non_ep_params` under EP is refused at load**, off the family spec's
`supports_fp32_non_ep_params=False` and before the model is built. Its router (`Gemma4TextRouter`)
lives in the parent decoder layer and its norms re-emit activations at weight dtype, so the upcast
would feed fp32 tokens into DeepEP's 2-byte transport.

`fp32_router` is a warned no-op there for the same reason, since the router is outside the EP layer
and stays BF16. Only `fp32_experts` applies.

AdamWBF16 is auto-enabled with `bf16=True` (6 vs 12 bytes per parameter, stochastic rounding on the
weight write) and takes precedence over the dtype-grouped optimizer, so `fp32_non_ep_params` does not
pick the optimizer. AdamWBF16 handles the mix itself: bf16 parameters take the fused
stochastic-rounding kernel, fp32 parameters the standard in-place AdamW
([BF16 Optimizer](../optimization/bf16-optimizer.md)).

## DeepEP backend

[DeepEP](../infrastructure/deepep.md) owns installation, buffer sizing, transport and fabric tuning.
What an EP run has to plan around:

- **One dispatch ceiling**, refused at config time off the declared budget and re-checked at buffer
  sizing:

    - Cross-node (Gin) dispatch caps at `HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK` (default 8192, `0`
      disables), above which an EFA proxy-GIN dispatch wedges without raising. Intra-node
      NVLink dispatch has no cap of its own, but the default `elastic` backend deadlocks ep8 from about
      64k tokens per rank; gpt-oss-20b ep8 trains at 65,536 on `ep_buffer_backend: legacy` and at 49,152 on
      either ([DeepEP → Transport backend](../infrastructure/deepep.md#transport-backend)).

    The Gin cap is the binding limit on `per_device_train_batch_size` × sequence length for any
    `ep_scope=global` run spanning more than one NVLink domain
    ([AWS EFA](../infrastructure/deepep.md#expert-parallelism-over-aws-efa)). How the config-time
    budget is derived: [DeepEP → Dispatch token ceiling](../infrastructure/deepep.md#dispatch-token-ceiling).

- **The dispatched count is `per_device_train_batch_size × tokens-per-sequence`**, doubled for DPO,
  SMPO and reward, which forward chosen and rejected together. It does not scale with
  `num_generations` or `gradient_accumulation_steps`, and the buffer is per-rank, so raising
  `ep_size` does not lower it. Bound the single-sequence length: `per_device_train_batch_size = 1`
  for long sequences, and cap SFT `max_length` or the RL rollout budget.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` composes with the `ElasticBuffer`** but costs
  throughput under EP, so set it only to fit
  ([measured](../optimization/throughput-benchmarks.md#allocator-expandable-segments)).
- **Dtype contract** (`halo/distributed/expert_parallel/deepep/dispatcher.py`): `topk_weights` must be FP32
  contiguous on the dispatch and its backward; the forward combine sends none, as DeepEP would only sum them back
  beside the rows and nothing reads that. Token tensors keep their dtype across dispatch/combine. The combines
  zero-pad the feature dimension to a multiple of 256 on the wire and slice it back (GPT-OSS pads its hidden size
  2880 to 3072), and the dispatches send the hidden width, so gradients are exact
  ([Hidden padding](../infrastructure/deepep.md#hidden-padding-hidden--256)).
- **`ep_buffer_backend: legacy`** selects the V1 CUDA-IPC `deep_ep.Buffer`: numerically identical,
  intranode only. It is rejected at config time for a cross-node group, a dispatch width above 8
  NVLink peers or above `gpus_per_node`, or a rank count DeepEP ships no tuned `Config` for.

## Gradient synchronization

Hybrid sync, with one EP group:

- **Non-EP parameters** reduce-scatter through FSDP2's `fully_shard` over the DP world; EP modules
  sit in `ignored_params`. Under `HALO_EP_FSDP_REPLICATED` (on), the router and replicated parameters join their
  block's shard group instead, where the hooks below would run. That needs one EP group in EP-only mode, no expert TP
  or expert adapters, a bf16 router, the shared expert on the current stream (FSDP2's reduce-scatter waits for no side
  stream) and an optimizer other than Muon (which orthogonalizes each rank's shard of a matrix). The optimizer
  fingerprint records the layout (`ep_replicated_sharded`), so a resume across it warm-restarts or refuses as a
  topology change does. Each rank then steps an eighth of them at ep8, and the reduce-scatter takes the hooks' all-reduce's
  place: the same average in another summation order. The trainer decides once at the wrap
  (`supports_fsdp_replicated_sync`). Each layer then drops their hooks and takes none again
  (`adopt_fsdp_replicated_sync`), and its CUDA graphs read them through FSDP2's kept storage or a static copy rather
  than in place.
- **Router and replicated parameters** (`register_post_accumulate_grad_hook`,
  `halo/distributed/expert_parallel/moe_layer/grad_sync.py`): computed on the local batch before
  all-to-all, then `all_reduce(SUM) / world_size` without blocking (`reduce_grad_after_backward`,
  `halo/distributed/grad_reduce.py`). The hook moves the gradient into a slice of a flat bucket of
  `HALO_GRAD_BUCKET_MB` (`HALO_GRAD_HOOK_BUCKETS`, on by default; off, one copy and one collective per
  gradient), whose all-reduce starts once it is full or its backward ends, and adds the average back once it is
  done, with the same sums and divides per element. From the second window on, a bucket starts once the last
  window's next gradient would not fit it: at a layer's last hook, beside the backward's compute, rather than at the
  next layer's first, beside its dispatch, with the same buckets. The start and the add-back run on the default stream, where the
  clip and the optimizer read the gradients, the start waiting for every stream a hook wrote from (a shared expert's
  side stream), so no side stream waits on the reduce. Inside the trainer's step (`deferred_grad_reductions`) a backward's end starts nothing: under reentrant checkpointing each nested
  backward fires one layer's hooks, and their buckets reduce beside the layers after it, finished as the
  step's backward returns; outside it, each nested backward reduces its layer's gradients in one collective
  as it ends. `HALO_GRAD_HOOK_ASYNC=0` has each hook block on its own all-reduce instead. The hooks skip sync
  while accelerate's `GradientState.sync_gradients` is False (accumulation
  steps). A gradient that accumulates again after its reduce reduces on its own, which the average absorbs,
  being linear in the gradient.
- **Expert parameters**: the DeepEP backward already aggregates within the EP group, so their sync is a
  divide by `world_size / expert_tp_size`, with no collective. It runs once per optimizer step in the
  trainer's post-backward sweep (`_run_deferred_grad_sweep`, from the clip or, with clipping off,
  the optimizer's step pre-hook), never on a hook: a reentrant recompute re-enters the backward once
  per segment, and a divide repeated per firing would leave the earlier segments divided K times.
  With one EP group, a power-of-two divisor and AdamWBF16, the divide moves into the optimizer step
  (`defer_grad_divide`) and the clip scales the expert bucket's squared norm by the divisor squared, both
  bit for bit what dividing first gives for gradients in the normal range.
  The sweep divides every accumulated expert gradient, so a bank that idles in the sync microbatch
  after accumulating earlier still gets it; a bank with no accumulated gradient keeps `grad=None` and the
  optimizer skips it (`EPConfig.runs_post_backward_sweep`, off only without peers or under
  `fsdp_shard_ep1_experts`).

More than one EP group registers no hooks at all. The cross-replica `all_reduce(SUM)` those
topologies need cannot ride a post-accumulate hook: it fires only where a gradient accumulated, so a
rank whose dispatch delivered no tokens for a layer would leave its replicas hanging in a collective
it never enters.

`EPConfig.sweep_reduces_across_replicas` routes every such shape, single-node included, to the
[post-backward sweep](multi-node.md#deferred-cross-replica-sync). `ep_group_size == 1` under
`fsdp_shard_ep1_experts` is the exception, since FSDP2 already owns those experts.

**Expert-only training** (native expert LoRA, or experts alone unfrozen) leaves nothing upstream of
the first MoE layer requiring a gradient. A rank whose experts received no token would then compute a
constant there, and its backward would skip the DeepEP collectives its peers enter: a barrier hang,
mispaired collectives, or no gradient on its loss at all. `_rank_uniform_dispatch_input` makes such a
dispatch input a grad-requiring leaf in a grad-enabled training forward at `ep_size > 1`, so every
rank builds the same dispatch/combine graph. The leaf's gradient is discarded; the added work is one
dispatch-backward all-to-all and the expert compute's input-gradient path, in the first such layer of
each forward.

**Gradient clipping** is custom because experts are distributed
(`_compute_global_grad_norm`, `halo/trainers/parallelism/grad_clipping.py`). Each rank takes its local
squared expert gradient norm; the TP shard norms are batch-`all_reduce(SUM)`ed via `._local_tensor`;
the expert norms are `all_reduce(SUM)`ed over the expert-TP group, then over the dispatch group; the
total is `sqrt(expert² + non_expert² + tp_shard²)`. Replicas
across EP groups need no reduce: the clip runs the deferred sweep first, which leaves them identical.
With one EP group the expert squared norm is summed as the window's last backward ends
(`HALO_EP_CLIP_EARLY_EXPERT_NORM`): a hook the clip prepends on the root's outputs queues a final callback ahead
of FSDP2's, which queues the default stream behind the last reduce-scatters, so the sum runs on a side stream beside
them, and the clip takes it where the sweep deferred its divide, over the same gradients.
The [striped checkpoint save](../reference/checkpoints.md) relies on it: its writers take layers from different EP groups, so a
change to the sweep's cadence that leaves the groups unequal at a save writes a mixed checkpoint.

## Determinism

Under `full_determinism: true` the EP path (dispatch, expert compute, combine) repeats bit for bit,
expert weight gradients included, as long as each EP group sits inside one NVLink domain. The rest of
the model needs its own deterministic kernels. The conv backward of the gated-DeltaNet families (Qwen3.5/3.6 MoE,
Qwen3-Next, Qwen3.8-Flash-Next) takes its deterministic path under torch's deterministic-algorithms flag, which
`full_determinism` turns on, unless the launch exports `CAUSAL_CONV1D_DETERMINISTIC=0`. Qwen3.8-Flash-Next's QSA
layers leave the [block-sparse kernel](../optimization/flash-attention.md#block-sparse-attention-qwen38-flash-next),
whose dK and dV do not repeat, for the tiled path.

DeepEP's default dispatch claims each receive slot with an atomic, so the order an expert's tokens
arrive in changes from step to step, and with it the summation order of the expert weight gradient
(grouped GEMM and per-expert loop alike). Attention, router, norm and embedding gradients stay
bit-identical while every expert weight drifts in its last bits, and two runs diverge within a few
steps. Under torch's deterministic-algorithms mode, which HF's `Trainer` turns on for
`full_determinism`, the dispatcher builds the `ElasticBuffer` with DeepEP's `deterministic=True`
(`halo/distributed/expert_parallel/deepep/backends.py`): a prologue kernel places each received token by
source rank and token index. The `legacy` V1 buffer places tokens by prefix sums already and needs
nothing. The rest of the EP path is deterministic as is: grouped GEMM, the fused GLU, the atomic-free
permute, the combine, the per-expert loop (`use_grouped_gemm: false`), whose every `index_add_` call
writes each row at most once, and `ep_size == 1`, which has no dispatch.

DeepEP asserts at every dispatch and combine, on both buffers, that deterministic mode does not run
beside `torch.utils.deterministic.fill_uninitialized_memory`, which defaults to on whether or not the
mode is. The dispatcher switches the fill off at the first dispatch under the mode, with one warning;
that lasts for the rest of the process and covers every op, not only EP.

The deterministic dispatch alone costs about 2% of throughput (14.9k vs 15.1k tokens/s/GPU), and the whole
`full_determinism` mode about 11% (13.4k), most of it torch's deterministic kernels. Measured on gpt-oss-20b ep2 at
4,096 tokens per rank, 2×B300, 30 steps, Halo 1.1.0 or earlier. Runs without the mode keep the default dispatch.

**Not supported across NVLink domains.** DeepEP's cross-domain (hybrid RDMA) dispatch has no
deterministic mode. `full_determinism` on an EP group spanning domains is refused while the entry
script builds its config, before the load, and again at trainer construction for a hand-built config
(`parallelism_rules.reject_cross_domain_determinism`). Keep EP node-local (`ep_scope: node`) with DP
across domains; on a multi-node NVLink fabric set `NVLINK_DOMAIN_SIZE` to the fabric's size.

`tests/gpu/parallelism/ep/test_ep_deterministic_expert_grads.py` replays a backward under
`full_determinism` and requires the loss and every gradient bit-identical: GPT-OSS on every two-rank
layout (ep2 at the model's top-k and at top-1, the per-expert loop, the `legacy` buffer, ep1, pure
ETP), and every other family on ep2.

## Gradient-checkpoint dispatch replay

A checkpointed layer runs its body twice, and the second run must not touch DeepEP: a fresh dispatch
reuses the same `ElasticBuffer` and invalidates the handle the original forward's backward node
still holds, which corrupts every gradient in the model and raises nothing.

So `DeepEPDispatcher.dispatch` / `combine` cache detached results under their `owner` layer on the first
pass, and the recompute replays them through `ReplayDispatchFunction` / `ReplayCombineFunction`. Only the expert compute is recomputed, and
backward still calls `buffer.combine()` / `buffer.dispatch()` for the gradient communication.

That cache lives on a `RecomputeScope` (`halo/models/gradient_checkpointing.py`), which each
checkpoint invocation creates and both its passes enter, so concurrent frames stay separate and a
`no_grad` reference or teacher pass cannot reach a scope it did not create. The recompute releases the cache as it exits: the reentrant checkpoint
keeps every scope until the loss is dropped, so a layer's receive buffers would otherwise stay alive through
every later layer's backward. The recompute signal is the scope's pass counter, not grad
mode, so replay works in both checkpoint modes. A reentrant recompute (`is_reentrant`, the original pass ran
without grad) builds the graph backward runs and none of its outputs' values is read, so `output_projection` gives a
layer's last projection, reaching the checkpoint's output through a residual add alone, an unwritten tensor carrying its
backward in place of its product ([Nemotron-H → Mamba layers](../models/nemotron-h.md#mamba-layers)).

EP still requires `use_reentrant=True`, and the trainer forces it outside pipeline parallelism, whose
stages run non-reentrant ([PP + EP](pipeline-parallelism.md#pp--ep-moe)). Non-reentrant triggers its
recompute lazily, when backward first needs a discarded tensor. Nothing imposes a common order across
ranks, so they desynchronize and DeepEP's barrier times out with `cudaErrorLaunchFailure`, an
unrecoverable abort that raises nothing. Measured on 2 GPUs, reentrant is gradient-exact (worst
relative gradient error 4.3e-05 vs no checkpointing, across all 155 parameters) and non-reentrant aborts. A layer with no
gradient-carrying input takes one under it where it holds a trainable parameter, which is how a tower
block behind a frozen patch embedding trains ([Data Parallelism](data-parallelism.md#tower-blocks-under-reentrant-checkpointing)).

### The recompute skips the expert output

The replayed combine returns its cached output and reads nothing of the expert output it is handed. In a
reentrant recompute, whose own graph backward walks (`RecomputeScope.is_reentrant`), the grouped path therefore
leaves that output uncomputed (`DeepEPDispatcher.is_combine_input_unused`). It moves the routing weight from the
unpermute onto the activation, `(w·a)·W = w·(a·W)`, in one kernel each way (`halo/kernels/moe_gate_scale.py`,
which also squares for Nemotron-H's relu2). The down projection's backward then needs its input and the unpermute's
backward needs nothing of its input, so neither forward runs: no down-projection GEMM (nor an adapter's outer
GEMM on it) and no weighted gather in the recompute. The routing weight's gradient comes from the activation
kernel, `⟨∂L/∂(w·a), a⟩`; on the [quack expert FFN](../optimization/grouped-gemm.md#the-quack-expert-ffn) the
recompute runs the up projection alone and the backward's epilogue reduces it. The loss is unchanged, since the original pass computes the output as before, and
gradients move only by where bf16 rounds the weight: up to 1-2e-2 relative on a tiny Qwen3 MoE model,
where the computed path's reentrant step equals the no-checkpoint step bit for bit. So only a family that declares
`_RECOMPUTE_SKIPS_UNUSED_OUTPUT` skips (Nemotron-H, whose 8-GPU loss checks hold), and only one whose FFN ends in
its down projection may: GptOss adds its expert bias past it. `HALO_EP_RECOMPUTE_OUTPUT_SKIP=0` skips on none. The per-expert loop, `ep_size` 1, low precision (whose
quantized down projection would round the moved weight into its input), a non-reentrant recompute (which
refills the original graph's saved tensors in order and must retrace it) compute the output as before.
`test_ep_recompute_skips_unused_output.py` holds the loss and every gradient to the same step without
checkpointing on Nemotron-H and on Qwen3 opted in, counts the skipped GEMMs, and drops the weight's gradient as its
negative control. On one B200, a Lightning layer's expert compute (original pass, recompute and backward) runs
1.20x faster at an ep8 rank's receive for 8,192 tokens (4.46 to 3.72 ms) and 1.17x at 49,152 (27.97 to 23.94 ms).

Under [routing replay](../training-methods/async-grpo/objective.md#routing-replay)
the recompute reads the frame's saved expert selection. Expert-load counters record only a scope's
grad-driven original pass, gated on the outer grad mode captured at invocation: the recompute
never double-counts `moe/*` metrics or bias-update balancing, and a `no_grad` forward through a
train-mode checkpointed model (offline GRPO's KL reference pass) records nothing either.

Scopes are installed automatically when `gradient_checkpointing=True` and EP is active, and they
follow every later re-enable: `enable_scoped_gradient_checkpointing` wraps the model's own
`gradient_checkpointing_enable`. Online GRPO depends on this, because TRL wraps generation in
`disable_gradient_checkpointing`, whose exit restores a bare checkpoint from the args once per step.
A layer that entered backward without a scope raises.

### The final MoE block routes only scored rows

The EP layer of a model's last decoder block (`mark_final_moe_layer`, marked when `apply_ep_layers`
patches the model: the last EP layer, under the last entry of its decoder stack) feeds only the final
norm and the head where its family declares nothing in the block mixes positions after the MoE
(`_FINAL_BLOCK_ROW_LOCAL`: Nemotron-H, whose MoE is its block's whole mixer; not Inkling, whose short
convolution follows its MLP). Under `HALO_EP_FINAL_MOE_SCORED_ROWS`, while a training causal-LM forward
on the [fused loss](../optimization/liger-kernels.md) runs its backbone, that layer routes each row whose
shifted target the loss ignores to no expert (`-1` at weight 0) after the expert-load and placement
counts, so bias-update balancing counts every row: the row's routed output is never read and its
gradient is zero. The loss moves only where the smaller receive changes a precision gate (the MXFP8
expert path's rows-per-expert threshold), and the expert weight gradients by summation order and by
which rows share an MXFP8 scale block. A reentrant recompute reads the rows its first pass took, as its
dispatch replays that pass's. Every row is routed within the sync-free budget, whose forwards may replay
as CUDA graphs; with a live expert-adapter dropout, which draws per received row; on a model carrying an
[MTP head](../optimization/mtp-heads.md); and where the forward returns hidden states.
`test_ep_final_moe_scored_rows.py` (CPU, and two GPUs over DeepEP) holds the loss, every gradient and
the load counts to routing every row.

### The recompute replays the router and leaves the layer's sum unwritten

A family whose router logits are `linear_fp32` of the tokens and the gate weight (`_LINEAR_FP32_ROUTER`, Nemotron-H)
keeps the first pass's top-k indices and selected logits, `[T, top_k]`, on the scope. Its gate weights read only the
selected logits, through elementwise scores, so the reentrant recompute gates on them through
`replayed_linear_fp32_columns`, whose backward scatters their gradient into the full logits' and runs `linear_fp32`'s
own backward: no router GEMM, score, bias add or top-k over `[T, num_experts]`, the gradients bit-identical on the
tensor cores. The expert-load counters still record the original pass only, as above. A family whose block adds the
MoE output to its residual as the block's output (`_OUTPUT_IS_RESIDUAL_TERM`) returns the routed + shared sum as an
unwritten tensor carrying the sum's backward (`output_sum`); Nemotron-H's block hands the layer its residual
(`supports_block_residual`), so every pass sums the three as one `output_sum` with the bits of the two adds, and
`install_output_projection` makes a linear an upstream
forward calls graph-only in the same recompute: Nemotron-H installs it on the attention `o_proj`, the MLP's
`down_proj` (its shared expert's) and the latent `fc2_latent_proj`. Under a LoRA adapter the base product is skipped
and the adapter's own runs. `test_ep_router_replay.py`, `test_output_projection_recompute.py` and the whole tiny
Nemotron-H under the scoped checkpoint in `test_nemotron_h_patches.py` hold every gradient to the computing path.

### Recompute keeps

A layer can hand its recompute tensors its first pass already computed. `install_recompute_scopes` gives each
checkpointed module its plan state (`layer_recompute`), which every scope of that module reads; a keep site calls
`recompute_keep(owner)` once in each pass, which takes a slot in both, holds the site's tensor in a grad-driven
reentrant first pass where the layer keeps, and returns it in the recompute, which builds the same backward on it in
place of the product. A site naming a unit (`recompute_keep(owner, unit=...)`) is planned as an entry of its own
beside its layer's other keeps (`LayerRecompute.unit`), so a site that saves less a byte takes only the memory the
others leave. A site times its rebuild in a measured recompute (`RecomputeKeep.timed`), which the plan ranks by. The
sites:

- the quack expert FFN's up projection (`expert_ffn`'s `preact`), where the recompute already
  [skips the expert output](#the-recompute-skips-the-expert-output) and so runs that GEMM alone; the routing sort the
  recompute replays lays the rows out alike;
- Nemotron-H's Mamba `in_proj` output and, as the unit `states`, its scan's chunk states
  ([Mamba layers](../models/nemotron-h.md#mamba-layers));
- as the unit `mlp_up_projection`, Nemotron-H's MLP up projection: a MoE layer's shared expert, on whichever stream
  the layer runs it;
- FA4's output and log-sum-exp (`halo/models/attention/fa4_output_keep.py`): the first pass asks FA4 for the
  log-sum-exp, and the recompute runs `FlashAttnFunc`'s own backward on the kept pair in place of the forward kernel.
  Only the dense entry point keeps: the varlen one a batch-1 row takes runs as is, as the plan unchecks every
  attention layer at the batch-1 points measured. Its context layout is FA4's, so it keeps only on flash-attn-4
  4.0.0b37, and only plain softmax attention.

The non-reentrant checkpoint, a `no_grad` forward and a CUDA-graph capture keep nothing, and a layer keeps only where
the [recompute plan](../training-methods/callbacks.md#recomputeplancallback) marked it from a measured step. The plan
can also leave a layer unchecked: its checkpointing flag goes off between steps, so it opens no scope, its EP layer
dispatches and combines as without checkpointing, and its Mamba scan keeps its graph's saved state; a layer replaying
CUDA graphs never reads a recompute and is never unchecked, and an unchecked one replays only
[without recompute](#cuda-graphs-on-short-forwards). On one
B200, a Lightning layer's recompute at 6x8192 takes 1.67 ms to rebuild the 1.0 GB `in_proj` output and 2.78 ms for
the FA4 forward, whose output and log-sum-exp take 0.41 GB. `test_nemotron_h_recompute_keeps.py` (Lightning's Mamba
and attention widths) and `test_ep_recompute_keeps.py` (EP=2, through the SFT trainer) hold the loss and every
gradient to the full recompute bit for bit and count the skipped products.

### CUDA graphs on short forwards

A forward of at most `HALO_CHECKPOINT_GRAPH_TOKENS` tokens (4,096) is bound by the host's launches. There
`install_recompute_scopes` gives a reentrant layer its family admits (`register_graph_safe_layer`: Nemotron-H's Mamba
and attention blocks) a checkpoint function that replays the layer as two CUDA graphs (`halo/models/checkpoint_graphs.py`):
the first pass, without grad, and the recompute with the gradients of the input and the trainable parameters. The
replay keeps the reentrant contract: the forward keeps only the input, the backward recomputes and hands autograd the
gradients, which it accumulates into the parameters FSDP2 reduces. The layer still runs inside its own `__call__`, so
FSDP2's unit hooks fire as before. A Nemotron-H MoE block replays too once its dispatch keeps the receive counts on the
device ([MoE blocks](#moe-blocks-as-cuda-graphs)).

- **Capture.** A layer's first eligible call runs the scoped checkpoint, which warms every kernel at the step's shapes.
  The second captures, after three passes of each function on a capture stream with host syncs raising, so a forward
  that reads the device back is refused before capture, and with `FALL_BACK` on (`halo/kernels/gpu_fallback.py`) a
  capture that raises refuses the layer, which keeps the scoped checkpoint. Python's cyclic collector is paused during the captures: a
  collection there that frees another graph (a dropped model's) destroys it mid-capture, which invalidates the capture.
  A shape first seen later, a second forward before the first's backward, and every refused call run the scoped
  checkpoint, each reason a `[halo-fallback]` line once per rank ([Debugging → Fallbacks](../reference/debugging.md#5-fallbacks)).
- **Static buffers.** The graphs read static copies of the input, of each keyword tensor and of the parameters, which
  each first pass refreshes, as FSDP2 frees the unsharded parameters after backward and may gather them elsewhere.
  Under `HALO_GRAPH_ZERO_COPY` (on) a layer without collectives whose input is the previous such layer's static output
  reads that buffer in place, any layer its output gradient from the next layer's static input gradient, and a replay
  that would overwrite such a buffer while another forward still reads it runs eagerly. An EP block keeps its own
  static input, as whether a shared buffer is busy turns on per-rank replays its ranks' agreement does not cover.
  Keyword scalars and every shape belong to the captured key. Outputs are written outside the graphs' one pool per
  device, which then holds only what each graph is done with by its end, since the backward graphs replay in the reverse
  of their capture.
- **Without recompute** (`HALO_GRAPHS_NO_RECOMPUTE`, on; +5.1-5.7% on 8x B200 at 1024x1 to 8192x1). A layer without collectives replays its forward with grad,
  whose saved activations stay in the pool, and its backward, so nothing is recomputed: where it is checkpointed within
  `HALO_CHECKPOINT_GRAPH_TOKENS`, and where the recompute plan left it unchecked within `HALO_UNCHECKED_GRAPH_TOKENS`
  (8,192), which a Nemotron-H block's forward reaches through `unchecked_graphs_forward`. One capture serves both, as
  neither recomputes; an unchecked call it refuses runs the plain forward. An unchecked layer captures at its first
  unchecked call, as its checkpoint already warmed its kernels at the run's shapes: in the step the plan's change takes
  effect, which that step's memory check then sees, so the plan's rounds and their captures settle by step 4. The activations stay allocated between
  steps, and a layer the plan checkpoints again past the checkpoint's budget drops its graphs to free them. The
  captures of one forward share a pool; a capture in a later step takes a new one, as its activations could sit in an
  earlier graph's temporaries. The forward graph's output is the layer's own, held with its activations, and the
  backward graph is captured at the layer's first backward into a second pool, in the order the backward graphs replay,
  so its gradients stay in place as its outputs and nothing is copied into a static buffer; once per backward pass a
  parameter gradient autograd took over from one in an earlier pass (accumulating micro-batches) becomes its own copy
  before the first replay. A ZeRO-2 unit holding such a layer keeps its gathered parameters at one address
  (`install_kept_unsharded_storage`, `halo/distributed/fsdp.py`): a reshard leaves their storage allocated and the
  next all-gather writes into it, and from their first gather they are pinned for the graphs, which read them in place
  with no static copy. An MoE block replays without recompute too, within its checkpoint
  ([MoE blocks](#moe-blocks-as-cuda-graphs)). `test_nemotron_h_checkpoint_graphs.py` holds each step's
  loss and gradients to the eager run's bit for bit, captured on either path and in two steps.
- **Refused.** Autocast, a hook on a submodule (a replay skips it), a dropout module (the recompute would draw anew), a
  parameter that is not a plain tensor (a sharded DTensor), a non-reentrant checkpoint, and what the family refuses: on
  Nemotron-H a cache, a row of several documents and attention dropout.

#### MoE blocks as CUDA graphs

The first pass of a reentrant checkpoint whose agreed capacity (the largest token count of the dispatch group,
`ep_dispatch_capacity`) is at most `HALO_EP_SYNC_FREE_TOKENS` (8,192, 4,096 or 2,048 by the device, below) dispatches with `do_cpu_sync=False`, on a family
that declares its block graph-safe (`_CHECKPOINT_GRAPHS`, Nemotron-H) and a dispatch group within one NVLink domain
(`HALO_EP_SYNC_FREE_DISPATCH`), on an SM100/SM103 GPU: elsewhere the quack expert FFN is off, and torch's grouped path
saves four activations at every slot of the worst case (1.7 GiB a Lightning layer at 2,048 tokens), which the
recompute-free graphs below would hold for the step on an 80 GB GPU with no recompute plan to see them. The reentrant scope keeps the worst-case receive's saved tensors to one layer at a time. The host then waits for no receive count: DeepEP sizes
the receive for the most every rank can send at that capacity, the rows past the received count
(`psum_num_recv_tokens_per_scaleup_rank[-1]`) hold garbage, and the counting sort reads that count on the device,
treats the rows past it as padding and sizes its outputs for every slot, zeros past `offs[-1]` on torch's grouped path
and left unwritten on the quack expert FFN, whose readers (the row gathers, the varlen GEMMs, the gather-reduce through
`inv_map`, the weights' gradient through the slot positions) stop at `offs[-1]`; its gather-reduce leaves the rows past
the received count unwritten too. The grouped GEMMs stop at `offs[-1]`, the unpermute and the gradients read only the
valid slots, and the combine only the received rows, so the loss and gradients equal the host-counted dispatch's. On
torch's grouped path the elementwise expert kernels run over the whole bound, `ep_size` times a rank's slots, so the
budget stays at 2,048 there and on any device below 128 GiB; on the quack expert FFN (SM100/SM103) it is the largest of 8,192, 4,096 and 2,048 whose worst-case
buffers (`sync_free_worst_case_bytes`: every EP layer's receive and slots held for the step, plus one layer's backward
temporaries) fit 30% of the device, about 24 GB for Lightning at ep8 and 4,096 tokens and 48 GB at 8,192, so B200 and B300 take 8,192. The block's checkpointed calls replay as graphs up to that budget (`CollectiveGraphHooks.tokens`), past `HALO_CHECKPOINT_GRAPH_TOKENS`: at 8192x1 the MoE blocks replay recompute-free while the recompute plan unchecks the Mamba and attention blocks, which then replay as unchecked graphs. Under `HALO_EP_GRAPH_OVERLAP` the block's shared expert runs under the combine inside its graphs, and the combine's backward opens the expert weight gradients' window inside the captured backward too: that backward runs under `torch.autograd.grad`, so the deferred gradients collect into the capture's own outputs (`capture_deferred_weight_grads`) rather than accumulate. `HALO_EP_BOUNDED_SYNC_FREE`
(off) sizes the slots for three times the balanced load instead, and a routing that overruns it raises on the device.

The block then replays as graphs through the layer's `CollectiveGraphHooks` (`HALO_EP_CHECKPOINT_GRAPHS`):

- Before every call each rank runs the dispatch's per-forward agreement, whichever path the call takes. It all-reduces
  the largest and the smallest token count and digest of what the first call's replay decision reads (its geometry,
  `call_geometry_digest`: the hidden shape and each keyword's value or tensor shape; whether a refusal keeps it eager;
  its parameters; whether the capture waits on a backward or reads other parameters), so whether a call can replay (a
  sync-free forward every rank runs at the same length and shape) is the same on every rank: all of them replay a call
  or none does, as the gradient hooks reduce what a replay returns in another order than an eager backward. The same
  tokens in another shape on one rank, or a row of several documents there, keep the call eager everywhere (logged
  once). Only the forward's first block sends its digest; a later block whose own call differs raises, as no
  collective could agree on it. A rebuilt arena or a replaced expert-load counter (held by the key, so no id is reused) drops the graphs on
  every rank alike; a call at another capacity, a no-grad one included, only runs eagerly.
  A call no rank may replay goes straight to the eager checkpoint, and the forward's later asks (the sync-free and
  overlap decisions, the dispatch) reuse the first agreement, so a block past the budget costs the host what an
  unregistered one does.
- Its ranks agree (`rank_consensus` over the dispatch group) to capture at the same replayable call, as the warm-up
  runs DeepEP's collectives. A capture that raises on any rank leaves every rank on the eager checkpoint, since a
  capture runs no collective; a warm-up that raises ends the run, as its peers wait in the warm-up's collectives.
- Under `HALO_GRAPHS_NO_RECOMPUTE` and `HALO_EP_GRAPHS_NO_RECOMPUTE` (both on) the graphs are the block's forward with grad, which dispatches with the
  receive counts on the device as the first pass would, and its backward, DeepEP's backward passes included; the
  saved activations and DeepEP's handle stay in the recompute-free pool the forward's Mamba and attention captures
  share, the worst-case receive's among them, for the step.
  The block stays checkpointed: with every block replaying, the recompute plan plans nothing. The backward computes
  the expert output, so its gradients are the no-checkpoint step's, not those of a recompute that skips it
  (`HALO_EP_RECOMPUTE_OUTPUT_SKIP`). Off, the two graphs are
  the first pass and the recompute, which share one recompute scope, so the backward graph replays the first pass's
  dispatch and combine as the eager reentrant recompute does; those results stay alive outside the pool's reuse.
- The EP layer's parameters, which FSDP2 leaves out, are read in place; the expert-load counter is put back after the
  warm-up. Routing replay or capture, expert adapters and per-token expert-load weights are refused.

`test_ep_checkpoint_graphs.py` holds six steps of fresh routings, with an optimizer step between them, to the eager
checkpoint on the same dispatch bit for bit, on either kind of graphs (the recompute-free ones against a recompute
that computes the expert output) (loss, gradients and expert-load counts) and to the host-counted dispatch,
and checks that steps whose rows differ in length across ranks run eagerly on every rank.

`test_nemotron_h_checkpoint_graphs.py` holds every step's loss and gradients to the eager checkpoint's bit for bit,
with and without FSDP2 units, and checks which calls replay. On one B200 a Lightning Mamba block's step takes 0.16 ms
of host time against 1.33 ms at 1,024 tokens, and an attention block's 0.13 ms against 0.99 ms. On Nemotron 3.5
Lightning's reference row ([Nemotron-H → Lightning](../models/nemotron-h.md#lightning)) the second step captures, in
about 1.1 s more than an eager step, and the static copies of the parameters and their gradients add about 4 GiB of
peak allocated memory.

## Kernels

Expert compute uses [Grouped GEMM](../optimization/grouped-gemm.md)
(`torch.nn.functional.grouped_mm`) on SM90+ by default; otherwise a per-expert loop accumulates with
`index_add_`. The win scales with local experts per rank (`num_experts / ep_size`): large with many,
smaller with few, and the loop is never faster in the measured grid. Keep the default; the grid is on the
[Grouped GEMM guide](../optimization/grouped-gemm.md#grouped-vs-the-loop-path).

The expert GLU combine (SiLU, tanh-GELU, and the clamped SwiGLUs of GptOss, DeepSeek-V4, GLM-5 Next
and Step-3.7) runs as a fused Triton kernel on every expert path (`halo/kernels/fused_glu.py`;
`HALO_FUSED_GLU=0` forces the eager form). Liger is the default; `torch.compile` adds nothing
measurable on top of it on EP MoE ([torch.compile](../optimization/torch-compile.md)).

Whichever kernel a family resolves, a layer with a real dispatch group (`ep_size > 1`) traces it on
its first forward, before that forward's dispatch (`_warm_expert_kernels`): one grad-enabled
pass with a backward and one under `no_grad`, outside inference mode, so a first forward under
`torch.inference_mode()` still warms the backward kernels a later training forward runs.

Every grouped-GEMM path,
at any `ep_size`, also runs the routing sort, forward and backward, at the layer's `top_k` and local expert count
(`warm_route_sort_kernels`, `halo/kernels/moe_route_sort.py`), the permute's backward and the weighted unpermute's
forward and backward (`warm_permute_kernels`, `halo/kernels/moe_permute.py`). One token count covers every dispatch
size: the kernels take their row, block and slot counts with `do_not_specialize`, so Triton compiles no separate
binary per class of them (1, a multiple of 16, neither). The routing sort is the counting sort at every `ep_size`
on CUDA, sized by the receive counts or, at `ep_size` 1, by every slot: the torch construction's argsort picks its
kernels by the slot count. The weighted unpermute's backward takes its routing-weight-gradient switch the same way, so the one warm
compile also serves routing weights that need no gradient.

A first launch also loads its kernel (CUDA lazy loading).
`index_select` takes a separate kernel for an index of up to 16 rows, so the routing sort's backward reads the
gate-weight gradient through `gather`, one kernel at every receive size. The token permute and GptOss's expert-bias
gather run `index_select`, so the permute warm-up also launches it with an index of one row and of seventeen, at the
run dtype and at fp32, the expert biases' dtype under `fp32_experts` (`_warm_index_select`).

The bf16 grouped GEMM's forward and input gradient pick one of two CUTLASS tiles by the mean rows per local expert,
which follow the routing; the small tile serves 128 rows or fewer
([Grouped GEMM](../optimization/grouped-gemm.md#tile-selection)). So the same pass runs the layer's own expert FFN, forward and backward, at one row per local expert and at 129 (`_warm_expert_gemm`), with the
expert adapters on even when that first forward has them off, the first of the two in the replayed recompute's form, whose routing-weight
kernels it compiles ([The recompute skips the expert output](#the-recompute-skips-the-expert-output)). Its backward takes the gradients of the expert
parameters as well as the tokens', so it also runs the expert-bias gather's backward, which sits off the tokens'
path: the one-hot GEMM ([Grouped GEMM](../optimization/grouped-gemm.md#the-duplicate-index-gather-trap)), at those two
receive sizes ([Limitations](#limitations)). Under `lowp_backend: native` with `lowp_backward_precision: fp8` the pass
also warms DeepGEMM's weight-gradient kernel for each trainable expert bank (`warm_fp8_wgrad`). Where the layer takes the
[quack expert FFN](../optimization/grouped-gemm.md#the-quack-expert-ffn) it also runs that, forward with and without
its output and backward, over one row per local expert (`warm_expert_ffn`): its pinned configs compile once for every
row count.

The warm-up's inputs are zeros, and its backward runs under identity saved-tensor hooks. The expert FFN's
LoRA dropout draws, so the GEMM warm-up restores the RNG after it, and its backward leaves no gradient.
The warm-up sits inside the gradient-checkpointed block, whose recompute restores the RNG to region
entry and whose non-reentrant form would otherwise recompute the whole block mid-forward.

Without the warm-up, a cold kernel compiles or loads between `dispatch` and `combine`, where every peer
of the group is already inside DeepEP's barrier, and that barrier's budget bounds rank skew, not
idle time. At `ep_size == 1` the dispatcher is a no-op and there is no barrier, but the grouped path still warms
whole: its receive is the micro-batch's tokens, whose count picks the GEMM tile and the `index_select` kernel, so a
rank first loading one in a later step holds up the expert-TP reduce or FSDP's next collective. Only the separate
activation pass is left to a dispatch group, since the GEMM warm-up's expert FFN runs the activation.

## Model loading

`ep_lazy_loading` builds the model shell with parameters on the meta device and
buffers computed for real (`accelerate.init_empty_weights(include_buffers=False)`), then streams
each rank's expert slice straight from safetensors. The loader is `load_ep_model`
(`halo/model_loading/parallel/ep.py`), with the expert-key plan in `lazy_plan.py`, the per-expert fuser in
`expert_fuser.py` and the shared materializer in `halo/model_loading/lazy_safetensors/`. The shell carries the run's dtype, not the
checkpoint config's. Float parameters stream at that dtype; a float buffer keeps its stored dtype unless the
family's fp32 pins name it (GLM-5 Next's `e_score_correction_bias`), which then loads fp32, as `from_pretrained`
loads it. Configured parameter masters are read and fused at FP32 instead
([Load precision](../models/README.md#load-precision)).

A per-expert checkpoint (a per-expert hub, or `unfuse_moe_experts.py` output) is read local-only and
fused per rank. Under `text_only_model` every key of the multimodal checkpoint drops its
`language_model.` segment, a per-expert one included, which is how the fuser finds the text-only
class's fused parameter it feeds.

The eager fallback replays only selected masters after HF construction, using the same checkpoint
mapping and expert layout. FP32-stored masters need a second read; BF16 safetensors masters
promote the already-loaded values without rereading their payload. Under `fp32_experts`, FP32 replay
materializes the full expert bank before the EP slice: twice the expert bytes of BF16, plus
conversion temporaries. Every eager EP path (EP, EP+CP, EP+TP, ETP) stages this bank on each admitted
CPU rank and slices it before the move to the GPU. That holds Qwen3-30B-A3B's eager load at `ep2 × tp2` to about
34 GiB per GPU, against about 62 GiB with the whole bank on the GPU. `max_concurrent_loading` bounds admitted ranks per
node; the lazy path reads only each rank's expert slice and avoids full-bank staging.

Buffers must be real: a config-less rotary derives `inv_freq` from constructor arguments it never stores, which a
meta build loses irrecoverably. The `from_pretrained(device_map="meta")` route strands the
non-persistent ones on meta, so it builds a config-only twin and grafts them back.

An architecture that route cannot place is built from the config alone. A failure there raises
rather than falling back, since `from_pretrained` inside a meta context still streams the whole
checkpoint into host RAM.

State the checkpoint does not carry (`score` for reward / classification on top of a base LM
checkpoint) is random-initialized through the `_init_weights` of the nearest `PreTrainedModel` above it, exactly as
`from_pretrained` dispatches them, so a composite's tower draws its own parameters; the run's identical seeding makes
every rank draw the same values.

A module only partially absent raises, as initializing it would overwrite the tensors that did load, and a tied
shadow (`lm_head.weight`) is left to the post-load `tie_weights()`. A parameter or buffer that
reaches device placement still on meta raises: filling either would train or score uninitialized
memory that differs on every rank.

The disk side is guarded symmetrically, because a ranged read is silently satisfiable by a checkpoint
whose shapes disagree with the config:

- every materialized tensor's shape is checked against the live target;
- a fused expert axis longer than the config's expert count raises before the read;
- a per-expert fusion must cover the rank's full contiguous expert range with both GLU halves;
- keys matching no model tensor are warned once;
- two disk keys claiming one tensor is refused (an error).

The per-rank reads are fenced through the same rank-consensus seam the save side uses, so a torn
shard on one rank fails the whole world with the real disk error instead of stranding peers at the
next collective.

The lazy load holds every planned tensor on the GPU until the FSDP2 wrap shards the non-expert ones. Before the
stream, `reject_oversized_load` (`halo/model_loading/lazy_safetensors/materialization.py`) sums what the load leaves
on the device: this rank's expert slices, the experts the fuser will stack from a checkpoint stored one tensor per
expert, float parameters at the run's dtype or fp32 as masters, buffers at their dtype. When that sum is above the
device's total memory (`torch.cuda.get_device_properties(...).total_memory`, which on a B300 is 267.7 GiB, where
`nvidia-smi` shows 275,040 MiB) the load raises through the same fence on every rank, with both sizes, and asks for
a larger `expert_parallel_size` (or `pipeline_parallel_size`). It refuses only a load that could not fit, so it takes
no margin, and a load just under the total can still run out of memory while it streams.

The sum leaves out heads initialized for keys the checkpoint lacks, storage a pipeline stage drops, transient read
copies, and memory already on the device: other processes' and, for an [MTP head](../optimization/mtp-heads.md)'s
lazy load, which runs the same check under EP and FSDP2 alike, the trunk loaded before it.

## Expert placement by measured load

`HALO_EP_EXPERT_PLACEMENT=1` lays each EP layer's experts across its dispatch group by the rows they route, rather
than expert `e` on rank `e // experts_per_rank`, so the busiest rank's expert GEMMs and DeepEP receive shrink
(`halo/distributed/expert_parallel/placement.py`, `moe_layer/placement.py`).

- **When.** Every EP layer counts its routed rows per expert over the run's first optimizer step (every
  microbatch, the original pass only). At that step's `on_pre_optimizer_step` one SUM all-reduce gives every rank
  the same counts, and each rank decides the same placement: longest-processing-time first at an equal expert count
  per rank, then single swaps off the busiest rank. A layer whose busiest rank would not lighten stays contiguous.
- **What moves.** Each expert weight and its gradient, all-gathered over the dispatch group's ring (an all-to-all
  would keep point-to-point buffers for the rest of the run) a slice of columns at a time, at most 256 MiB gathered,
  each rank copying in its new rows, after which the freed gather buffers go back to the device
  (`torch.cuda.empty_cache`), so the recompute plan measures step 2 from training's own reserve: parameters keep their
  storage, so the optimizer, kernel plans and CUDA graphs keep them. No optimizer state exists yet; where it does (a
  resume of an unplaced checkpoint) every layer stays contiguous, and a layer does where a rank holds no gradient for
  experts its peers hold one for.
- **What stays logical.** The router, its balancing bias and counts, routing capture and replay. The dispatch
  maps the selected ids through the layer's table (one gather), and the experts receive local physical ids as
  before. The table exists from the start of the count and changes in place, so a block captured as CUDA graphs
  before the placement replays it; a capture counts nothing, and its warm-up's counts are put back.
- **Checkpoints.** `gather_expert_tensors` reorders every gathered expert tensor in place into the model's order,
  so gathered saves, PP saves and the RL weight sync export as if contiguous. The sharded save refuses a placed model,
  at resume as at save. The optimizer shards hold expert state in placed order: `optimizer_meta.pt` keeps each layer's
  placement and its digest in the fingerprint, and a resume on the saving topology places the freshly loaded experts
  as saved before the gate.
- **Numerics.** Each token meets the same experts and weights; the combine and the weight gradients sum in another
  order, so a placed run matches an unplaced one to bf16 rounding, not bit for bit.
- **Kept contiguous**, logged once: one EP rank, expert TP, FSDP2-sharded experts, expert adapters, frozen or
  low-precision banks, pipeline parallelism, and `save_sharded_ep`.

## Checkpointing

| Mode | Writers | Output | Loading |
|---|---|---|---|
| **Gathered** (default) | one rank per node at the default, streaming | HF-standard, auto-sharded | `from_pretrained()` |
| **Sharded** (`save_sharded_ep`) | every rank, in parallel | Per-rank files | `merge_ep_shards.py` first |

**Gathered:** experts are `all_gather`ed (every rank must enter) but only a **writing rank** keeps
the tensors. On a shared FS, `HALO_CHECKPOINT_WRITERS_PER_NODE` ranks per node write
([Environment variables](../reference/configuration-reference.md#environment-variables)): at the default `1`, global
rank 0 on one node and each node's first rank on several, with the layers striped over them. On per-node storage each
node's local rank 0 writes the whole checkpoint. The RL weight sync instead delivers each
layer to the forwarding rank alone ([Rollout Servers](../infrastructure/rollout-servers.md#streaming-and-quiesce)).

`retain` reaches inside the expert gather, so a non-writing rank joins every collective and returns
`{}` without running the layout assembly (per-expert split, re-interleave, transpose + `contiguous`,
host copy) that follows it. The expert-axis gather itself receives into one preallocated buffer.
Both bound the transient memory on every rank that keeps nothing.

The save streams into a `StreamingShardWriter` one chunk at a time, the non-expert tensors first and
then one EP layer per chunk, and finalizes with `close_as_hf_checkpoint()`. Its host RAM holds the
current chunk, the part it is filling and one part per background write thread
(`save_max_shard_size`; `HALO_CHECKPOINT_WRITE_THREADS`), not the whole checkpoint. Under the stripe each writer holds its own current layer and parts
([Checkpoints](../reference/checkpoints.md)). By arithmetic, writing in line at the default `5GB` part size, that peak is about 12 GB on the writer at gpt-oss-120b
(`ep8`) and about 21 GB at Qwen3.5-397B-A17B (`ep64`); each write thread adds up to one part.

The plain FSDP2, CP and TP gathered saves stream through the same writer
(`stream_gathered_checkpoint`), one decoder layer at a time.

**Sharded exists for write bandwidth, not for memory.** N ranks write their own slice in parallel,
so the pause at each save is bounded by one rank's shard. A gathered save at the default has one
writer per node, with the EP layers round-robin over those writers. A sharded save holds more host
memory per node, as every local rank buffers its own slice.

Nothing loads the sharded result directly: `merge_ep_shards.py` must run before resume or serving.
The merge carries the optimizer shards and their meta, hard-linked when the output is on the input's
filesystem, so a resume from the merged directory is exact on the save's topology. A later training save
into either directory replaces the linked files rather than writing through them
([Checkpoints & Resume](../reference/checkpoints.md#expert-parallelism-ep-eptp-epcp)).

`save_max_shard_size` does not apply to these files; a per-rank shard is one file by design. The cap
bounds the gathered save; the merged artifact takes `merge_ep_shards.py --max_shard_size`.

**Sharded** writes `model-{rank:05d}-of-{world_size:05d}.safetensors` plus an index carrying
`ep_size`. `reject_unmergeable_ep_sharded_save()` rejects it at trainer construction (and again at
the save) whenever any of these holds:

- `ep_group_size != world_size`, `expert_tp_size > 1`, or CP;
- native expert LoRA or `merge_expert_lora_on_save`;
- a `model_type` no family spec claims, or a load that converted names the gathered save reverts
  through transformers' save-side revert (Step-3.7 Flash, a SigLIP tower, a vendor namespace; the
  merge streams key by key and cannot apply it);
- a model holding external tables (Qwen3.8-Flash-Next's n-gram tables), which the merge has no model to read from;
- experts placed by measured load, whose shards hold them in placed order (checked at the save);
- a non-shared multi-node filesystem;
- no EP layers at all (dense, or an MoE without EP layers): every save would be an ordinary
  gathered checkpoint while a planned merge waits for shards that never appear.

PP refuses `save_sharded_ep` on its own gate: the per-rank format carries no stage layer offset. The
merge raises on an incomplete shard set.

```bash
python scripts/after_training/merge_ep_shards.py --input_dir checkpoint --output_dir merged
```

On resume, EP is a **Path B** mode: the gathered HF checkpoint cannot load into the EP-fused tree,
so the trained weights load at model construction. The training scripts repoint the model source at
the checkpoint, and the checkpoint loader raises when the live model was constructed from anything
else.

The loader then restores adapters; optimizer, scheduler and balancing
biases resume from trainer state. A `merge_expert_lora_on_save` checkpoint is the exception to the
repoint: it resumes from the base plus its `resume_adapter/`
([Merge-on-save checkpoints](../reference/checkpoints.md#merge-on-save-checkpoints)). An unmerged
sharded save is refused at resume resolution and as a model source, and
`load_best_model_at_end` is refused under EP full fine-tune (export the best checkpoint instead). See
[Checkpoints & Resume](../reference/checkpoints.md).

**Non-EP parameters in EP+TP saves** take three routes: DTensor attention parameters through
`full_tensor()`, hand-sliced non-DTensor parameters (GptOss `sinks`) all-gathered over the TP group,
and replicas from rank 0. All ranks must enter the collectives even though only one writes.

## Limitations

**Trainers.** No trainer refuses EP or the `ep_size == 1` grouped-GEMM EP layers.
The families whose spec declares a
`weight_sync_refusal` narrow this: online and async GRPO raise at construction for
each of them ([Per-family EP restrictions](#per-family-ep-restrictions)). Matrix:
[Trainer Compatibility](../reference/trainer-architecture.md#trainer-compatibility).

**Models.** The wrapped families in the [table above](#supported-models), plus the per-family
restrictions. A `ep_group_size > 1` run on a dense model or a MoE with no family spec is refused at load,
before the process groups (`reject_ep_without_family`), and one that still patches zero MoE layers raises.

**Axis combinations.** EP composes with one of TP, CP, ETP or PP; the allowlist and the topology rules
on top of it: [Supported combinations](README.md#supported-combinations).

**Kernel warm-up.** GptOss's expert-bias gradient is one cuBLAS GEMM contracting over the receive, whose kernel cuBLAS
picks by the receive's length, so the [warm-up](#kernels) runs it at its own receive sizes only and a rank can still
load another kernel for it mid-step the first time its receive falls in a new size class.

**Replica start.** With more than one EP group, the copies the groups hold of a parameter (the expert shards, and
under [deferred DP](multi-node.md#deferred-cross-replica-sync) the non-expert shards too) are not broadcast at
startup, as HSDP's replicas are ([Data Parallelism → HSDP](data-parallelism.md#hsdp-hybrid-sharded-data-parallel)).
Weights read from the checkpoint load identical everywhere; a value each rank draws from its own RNG (a LoRA adapter,
native expert LoRA included, or an added embedding row) starts identical only because every rank is seeded alike, as
the training scripts seed it. A Python-API run that seeds ranks differently trains those copies apart.

**Knobs.** Everything below raises unless the verdict says otherwise.

| Knob | Under EP | Gate |
|---|---|---|
| QLoRA / `load_in_4bit` | rejected — the EP loaders materialize plain de-quantized weights, losing `Params4bit` | `model_loading/parallel/load_rules.py` |
| fp32 training (`bf16: false`) | rejected at `expert_parallel_size > 1` — DeepEP's buffer carries 2-byte tokens; FP32 storage comes from the `fp32_*` masters ([Precision control](#precision-control)) | `reject_unsupported_run` |
| `use_peft` / LoRA | attention adapters are fine; a PEFT `LoraLayer` **inside** an EP layer, or wrapped **around** one (PEFT's `target_parameters` route), is rejected — expert LoRA must go through the native grouped adapters | `reject_peft_lora_in_ep_layers` |
| expert LoRA | rejected with `expert_tp_size > 1` at config time, before the checkpoint downloads; rejected under [TP](tensor-parallelism.md#limitations), alongside `save_sharded_ep`, and beside a LoRA on either half of a [tied embedding pair](../optimization/peft.md#tied-embedding-pairs); a `merge_lora` gather under ETP raises | `_reject_expert_tp`, `reject_lora_under_tp`, `reject_unexportable_tied_embedding_lora`, `halo/checkpoint/parallel/ep.py` |
| `use_grouped_gemm: false` | drops the EP layers at `ep_group_size == 1`; peeled expert-LoRA targets then raise rather than silently vanish | `reject_unrealized_expert_lora` |
| `fsdp_reshard_after_forward` | rejected — the backward all-gather can race the DeepEP combine | `_reject_fsdp_settings` |
| `use_hsdp` | rejected — EP already shards over the EP group | `_reject_hsdp` |
| `bf16_optimizer: false` with a stock AdamW `optim` | rejected at optimizer build ([why](../optimization/bf16-optimizer.md#usage)); `fp32_non_ep_params: true`, `muon` and `flash_adamw` build | `reject_stock_adamw_on_mixed_params` |
| `ref_model` (explicit) | warned — the reference is never parallelized, so every rank holds a whole dense replica; its log-probs match the policy's up to kernel numerics | `warn_unparallelized_reference` |
| `init_from_scratch` | accepted at any `ep_size` and with ETP ([Pre-training](../training-methods/pretraining.md#random-initialization) says what each rank draws) | `model_loading/parallel/sharded_init.py` |
| `accelerate launch` | rejected — EP requires `torchrun`; the same rejection covers a grouped-GEMM MoE at `ep_size == 1` | `load_rules.py`, `reject_custom_parallelism_under_accelerate` |
| `save_sharded_ep` | needs a single EP group spanning the world; every rejection is listed under [Checkpointing](#checkpointing) | `reject_unmergeable_ep_sharded_save` |
| `gradient_checkpointing` | supported; `use_reentrant` is forced to `True`, non-reentrant under PP ([rule](../optimization/flash-attention.md#usage)). `gradient_checkpointing_kwargs.every_n_layers` selects the checkpointed decoder layers exactly as on the plain path (lifted out of the kwargs at the EP enable seam and at every re-enable). Rejected for a family whose spec declares `supports_gradient_checkpointing=False` | `_install_ep_gradient_checkpointing` |
| `ep_lazy_loading` | honored on every EP path (EP, EP+CP, EP+TP, pure ETP); PP+EP always loads stage by stage from safetensors. Falls back to `from_pretrained` + patch when no local safetensors snapshot resolves, the checkpoint is natively quantized (except gpt-oss's MXFP4 release, which the lazy loader decodes to bf16 while reading, `lazy_decodes_mxfp4` on its spec: [GPT-OSS](../models/gpt-oss.md#configs)), or its expert layout is one the lazy loader cannot read (`supports_lazy_loading=False` on its spec); under `init_from_scratch` it selects the draw of each rank's slice over the whole-model draw ([Pre-training](../training-methods/pretraining.md#random-initialization)); both draws and the fallback are the EP paths `max_concurrent_loading` throttles | `agree_lazy_load`, `load_ep_model` (`halo/model_loading/parallel/ep.py`) |
| `use_liger_kernel` | supported. `swiglu`/`geglu` default off only for an **upstream** applier, whose expert-FFN swap the EP layers replace (an explicit `liger_kernel_config` request is honored but inert there). A toolkit spec patches the dense and shared-expert MLPs, which the EP layers adopt unchanged, so its fused GLU stays on. RMSNorm, RoPE and CE/FLCE are unaffected by EP | `halo/model_loading/liger/dispatch.py` |
| `moe_balancing` | `aux_loss` is inert on families whose EP layer severs the aux path (warned); `bias_update` raises where nothing carries the bias, and also where the family has no checkpoint slot to export it (Qwen3, Qwen3.5/3.6, Qwen3-Next, Qwen3.8-Flash-Next, Mistral4, Cohere2 MoE — `bias_update_transient` is the trainer-only opt-in there, and its bias reaches no export); both bias modes are downgraded to `none` under on-policy weight-sync RL | `callbacks/balancing.py` |
| `full_determinism` | supported within one NVLink domain ([Determinism](#determinism)); rejected for an EP group spanning domains | `parallelism_rules.py` |
| `packing`, `padding_free`, `torch_compile`, `lowp_precision`, `dataset_num_proc` | not gated under EP | — |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named 'deep_ep'` | Install DeepEP ([deepep.md](../infrastructure/deepep.md)) |
| `EP group size (N) must divide world size (M)` / `… the NVLink domain (M)` | Use a size dividing `world_size` (cross-node) or `nvlink_domain_size` (node-local) |
| `DeepEP NVLink barrier timeout` then `cudaErrorLaunchFailure` abort, under GC | `use_reentrant=False` reached the EP path. The trainer forces `True` — this only appears if `enable_scoped_gradient_checkpointing` was called directly. Do not pin `false` |
| OOM | Enable GC; raise EP size (each doubling roughly halves per-GPU expert memory) |

gpt-oss-20b peak memory per EP degree on 8× B300: [EP-only table](../optimization/throughput-benchmarks.md#ep-only-batch-scaling)
(it grows with sequence length and batch).

## Adding a new model

Procedure: [Adding a Model → Add EP support](../models/adding-a-model.md#add-ep-support). The per-PR
EP correctness gate (gpt-oss-20b, EP=2 against the undistributed forward) is
`torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_modes_vs_reference.py --model gpt_oss_20b --mode ep`;
a new family's EP=2-vs-stock row in `tests/gpu/parallelism/ep/test_ep_family_vs_reference.py` comes from its
`TINY_MOE_FAMILIES` entry.
