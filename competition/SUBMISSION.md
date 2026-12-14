# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8 (also nemotron-3.5-lightning-data-processing-cpu16
  and nemotron-3.5-lightning-tokenization-cpu16, see Result)
- Best-use tracks: modal
- Team lead: @Profilist
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

Halo trained Lightning with an fp32 PyTorch Mamba-2 scan, torch's grouped GEMMs for the experts and a full recompute
of every checkpointed layer. It also synced the host between steps, compiled kernels one by one at step 1, and
prepared text in many processes.
The Mamba-2 scan, state walks, causal conv and norms are now Triton kernels (persistent warp-specialized Gluon on
SM100/SM103) whose outputs carry across the recompute. The relu² expert FFN runs on quack's varlen grouped GEMMs and
the router on a fused top-k with a sparse backward. DeepEP runs with its own SM counts and a sync-free dispatch at
short forwards, experts are placed by step 1's load, and the shared expert and expert weight gradients run under its
all-to-alls.
Short forwards replay as CUDA graphs without recompute; longer ones follow a recompute plan measured at step 2. Past
set token counts the expert GEMMs, the dispatch, the Mamba projections and the shared experts take MXFP8 operands, and
attention's and the MLPs' input gradients do; the LM head stays bf16. At launch, kernels compile split across ranks by
cost and DeepEP's step-1 kernels are precompiled beside them; text prep tokenizes in one process on gigatoken after
checking its ids against the HF tokenizer. Each change is on by default behind a `HALO_*` switch that turns it off,
and the kit and the rows' configs, data and loss checks are unchanged. `competition/DISCLOSURE.md` lists every
difference from base and whether it is bit-identical.

## Result

8,996.0 to 38,325.9 tokens/s/GPU, geometric mean over the row's points: a raw gain of 4.2603 (+326.03%). 8x NVIDIA
B200, base `db5cca3f`, head `ced0053d`, seed 42, 25 steps, one warm-up launch and **one launch a side**, measured with
`competition/relaxed_repeats.py preview` as the organizers told participants on Dec 10 ("Please use relaxed_repeat script for
submission. It will count towards final"; "Yes please use 1"). A 1-repeat preview prints no result block, so it has no
noise margin and no `loss_mean` check; `notes` says how the block was built. Every other kit check passed at every
point. Per point, base to head tokens/s/GPU:

- seq 1k: batch 1 2,649.6 to 14,788.0; largest batch (32) 11,625.4 to 52,604.4
- seq 2k: batch 1 5,263.7 to 23,628.4; largest batch (20) 11,729.8 to 52,673.8
- seq 4k: batch 1 9,134.8 to 32,567.7; largest batch (11) 11,630.9 to 51,204.3
- seq 8k: batch 1 10,707.9 to 38,720.6; largest batch (6) 11,339.9 to 50,227.2
- seq 16k: batch 1 10,962.4 to 41,697.0; largest batch (3) 11,029.7 to 47,409.1
- seq 32k: batch 1 10,526.6 to 42,219.2 (also its largest batch, 1)

Peak memory and launch-to-step-1 seconds per point are in the conditions. Text prep, at 3 repeats a side on 16 pinned
CPUs against the same base: data-processing 3,486.0 to 10,990.2 rows/s (gain 3.1527), tokenization 3,923,627.5 to
16,031,735.1 text-tokens/s (gain 4.0859). Cold launch to step 1 with every compile cache empty: 144.4 s at seq 1k
batch 1 and 132.3 s at seq 8k batch 6.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Run it in a checkout of `base_commit` and in this one, each with its own `--root`, on 8 GPUs of one node (measured on
B200); the last line of both starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256`. Its minutes
from an empty scratch root and HF cache were not timed. The whole result is `python <scratch>/relaxed_repeats.py
preview run nemotron-3.5-lightning-sft-ep8 --base <base_commit>`, with the competition branch's script saved outside
the checkout. The text-prep rows are `compare.py run <row> --base <base_commit>`.

## What it builds on

- [quack](https://github.com/Dao-AILab/quack) 0.6.4: the varlen grouped GEMMs and epilogue mods under the expert FFN.
- [FlashAttention-4](https://github.com/Dao-AILab/flash-attention) 4.0.0b37: the attention kernels.
- [DeepEP](https://github.com/deepseek-ai/DeepEP) V2: the dispatch and combine, and the JIT build its precompile reproduces.
- [gigatoken](https://pypi.org/project/gigatoken/) 0.9.0: the Rust tokenizer the text prep encodes with.
- The hierarchy-aware segsum (Chen, Gu, Dao et al., NeurIPS 2026): the Mamba-2 time-step kernels' decays.
- The participant's own runs in Lor and Qualia, beside Claude Code, reviewed and merged here.

## Limits

- One launch a side: no noise margin. A cold base launch was not measured.
- An 8x H100 check (an earlier commit without the text prep and launch changes) passed every point base fits at
  2.28-2.52x; at seq 8k batch 1 the head nears the 80 GB limit and slows about 8% after the plan's safety check.
  H200 and B300 were not run; the kernels were only compiled for sm_103a.
- Gluon kernels and every MXFP8 path need SM100 or SM103; Hopper takes Triton, other GPUs PyTorch.
- Peak memory is above base at every point. MXFP8 moves the points from 4,096 tokens.
- Not bit-identical to base, inside the kit's loss checks: the list in `limitations` and `competition/DISCLOSURE.md`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Profilist, 2026-12-01
