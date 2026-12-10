# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal
- Team lead: @Profilist
- Branch of the public fork that holds the final code: work

## What changed and why

Halo trained Lightning with an fp32 PyTorch Mamba-2 scan, torch's grouped GEMMs for the experts, a full recompute of
every checkpointed layer and host syncs between steps. The Mamba-2 scan, state walks, causal conv and norms are now
Triton kernels (persistent warp-specialized Gluon on SM100/SM103) whose outputs carry across the reentrant recompute.
The relu² expert FFN runs on quack's varlen grouped GEMMs with the gather and activation in their epilogues, the router
on a fused top-k with a sparse backward, and DeepEP with its own SM count per pass, a sync-free dispatch at short
forwards, experts placed by step 1's routed load, and the shared expert and expert weight gradients under its
all-to-alls. At short forwards the Mamba, attention and MoE blocks replay forward and backward as CUDA graphs without
recompute; elsewhere a recompute plan measured at step 2 keeps forward tensors, or leaves layers unchecked, within the
memory left. Past set token counts the expert GEMMs, the dispatch, the Mamba projections and the shared experts take
MXFP8 operands, and attention's, the MLPs' and the LM head's input gradients do. FSDP2's units and gathers, the
embedding, the LM head's loss, the optimizer step and the step's host work are trimmed around all of this. Each change
is on by default behind a `HALO_*` switch that turns it off, a kernel that fails to build on another GPU falls back
with a logged warning, and the row's config, data and loss checks are unchanged.

## Result

<!-- From the final run's `compare.py report` block, unchanged in submission.yaml: the headline without and with
the change, the unit, and its conditions (8x B200, the model, every point's length and batch, seed 42, 3 repeats a
side, peak memory per point). Then one line per measured point, slowdowns included. Left empty until that run. -->

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Run it in a checkout of `base_commit` and in this one, each with its own `--root`. It needs 8 GPUs on one node, was
measured on B200, and its minutes from an empty scratch root and HF cache are filled in after the final run. The last
line of both starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256`. The whole measurement is
`python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 --base <base_commit>`.

## What it builds on

- [quack](https://github.com/Dao-AILab/quack) 0.6.4: the varlen grouped GEMMs and epilogue mods under the expert FFN,
  with two runtime rewrites of its lowering.
- [FlashAttention-4](https://github.com/Dao-AILab/flash-attention) 4.0.0b37: the attention kernels, now warmed at load
  and their output kept for the recompute.
- [DeepEP](https://github.com/deepseek-ai/DeepEP) V2: the expert-parallel dispatch and combine, run with Halo's SM
  counts, its MXFP8 rows and its sync-free dispatch.
- The hierarchy-aware segsum (Chen, Gu, Dao et al., NeurIPS 2026): the direct-sum decays of the Mamba-2 time-step
  kernels.
- The participant's own runs in Lor and Qualia, beside Claude Code: their memory, optimizer, host-time, graph and
  embedding changes were reviewed and merged here.

## Limits

- Measured for the score on 8x B200. An 8x H100 check (one launch a side, an earlier commit) passed every point both
  sides fit at 2.35-2.50x. H200 and B300 were not run; the kernels were only compiled for sm_103a.
- The Gluon kernels and every MXFP8 path need SM100 or SM103. Hopper takes the Triton kernels, other GPUs the PyTorch
  paths.
- MXFP8 engages only past its thresholds, so it moves the points from 4,096 tokens.
- The recompute plan spends the memory left after step 2, so peak memory is above base at most points.
- Not bit-identical to base: quack's GEMMs, the router's input gradient, the recompute's output skip, the block
  pre-norm kernel, the strict-sum Mamba backward, expert placement, the final MoE block's scored rows, the
  vocab-parallel embedding's gradient, the clip norm and FSDP2's regrouped reductions round differently, and MXFP8
  more, inside the kit's loss checks.
- Dense models and other MoE families were not timed under the changed FSDP2 units and DeepEP settings.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Profilist, 2026-12-01
