#!/usr/bin/env python
"""``HALO_FSDP_BF16_WIRE_REDUCE`` trains like NCCL's fp32 reduce-scatter under the production FSDP2 wrap.

A tiny bf16 Qwen3 is wrapped by ``apply_fsdp2_for_dp`` (bf16 compute, fp32 reduce) and trained for a few AdamW steps
twice from the same weights and rows: once on NCCL's fp32 reduce-scatter, once with every group on the bf16 wire. Step
1's gradients come from identical weights, so they may differ only where the two fp32 sums of the same bf16 gradients
round apart, at most one bf16 ulp; later losses stay within a tight bound. On two GPUs each sum is a single fp32 add,
so the two runs must match bit for bit.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/test_fsdp_bf16_wire_reduce.py
"""

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM

from halo.distributed import fsdp
from halo.distributed.fsdp import apply_fsdp2_for_dp, fsdp2_param_groups, install_bf16_wire_reduce
from tests.common.harness import gpu_test_main
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.rank_log import log

SEED = 42
STEPS = 4
SEQ_LEN = 64
BATCH = 2
# A later step's loss moves only through step-to-step weight updates that differ at a bf16 ulp of some gradients.
LOSS_RTOL = 1e-3
# One bf16 ulp is 2**-8 to 2**-7 of a value's magnitude.
GRAD_RTOL = 2.0**-7


def _train(ctx, *, wire: bool) -> dict:
    torch.manual_seed(SEED)
    config = AutoConfig.for_model("qwen3", **{**TINY_QWEN3_CONFIG, "tie_word_embeddings": False})
    model = AutoModelForCausalLM.from_config(config).cuda().to(torch.bfloat16)
    apply_fsdp2_for_dp(model, dp_size=ctx.world_size, compute_dtype=torch.bfloat16, fp32_reduce=True)
    fsdp.BF16_WIRE_REDUCE = wire
    installed = install_bf16_wire_reduce(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    losses, first_grads = [], None
    for step in range(STEPS):
        generator = torch.Generator(device="cuda").manual_seed(SEED + 1000 * step + ctx.rank)
        ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (BATCH, SEQ_LEN), device="cuda", generator=generator)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        losses.append(loss.detach().float())
        if step == 0:
            first_grads = {name: param.grad.full_tensor().float() for name, param in model.named_parameters()}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {
        "installed": installed,
        "groups": len(fsdp2_param_groups(model)),
        "losses": torch.stack(losses),
        "grads": first_grads,
    }


def run(ctx):
    reference = _train(ctx, wire=False)
    wired = _train(ctx, wire=True)
    differing = total = 0
    within_ulp = True
    for name, grad in reference["grads"].items():
        other = wired["grads"][name]
        differing += int((other != grad).sum())
        total += grad.numel()
        within_ulp &= bool(torch.allclose(other, grad, rtol=GRAD_RTOL, atol=0))
    loss_gap = float(((wired["losses"] - reference["losses"]).abs() / reference["losses"].abs()).max())
    gaps = torch.tensor([loss_gap, differing / total], device="cuda")
    dist.all_reduce(gaps, op=dist.ReduceOp.MAX)
    local = {
        "the_reference_takes_no_group": reference["installed"] == 0,
        "every_group_takes_the_wire": wired["installed"] == wired["groups"] > 0,
        "the_first_loss_is_the_same": bool(wired["losses"][0] == reference["losses"][0]),
        "first_step_gradients_within_a_bf16_ulp": within_ulp,
    }
    agreed = torch.tensor([float(ok) for ok in local.values()], device="cuda")
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN)
    checks = {name: bool(ok) for name, ok in zip(local, agreed.tolist(), strict=True)}
    checks["later_losses_within_bound"] = gaps[0].item() <= LOSS_RTOL
    if ctx.world_size == 2:
        checks["two_rank_sums_are_bitwise"] = gaps.sum().item() == 0.0
    log(f"\n{'=' * 70}\nFSDP2 BF16-WIRE REDUCE-SCATTER (world_size={ctx.world_size})\n{'=' * 70}")
    log(f"  groups on the wire: {wired['installed']} of {wired['groups']}")
    log(f"  worst loss gap {gaps[0].item():.3e} (bound {LOSS_RTOL}); step-1 gradients differing: {gaps[1].item():.3e}")
    return {"checks": checks, "metrics": {"loss_gap": gaps[0].item(), "differing_gradient_fraction": gaps[1].item()}}


main = gpu_test_main(min_world_size=2, prefix="fsdp_bf16_wire_reduce", partial_state=False)(run)

if __name__ == "__main__":
    main()
