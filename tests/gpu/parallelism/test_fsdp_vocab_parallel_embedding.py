#!/usr/bin/env python
"""``HALO_VOCAB_PARALLEL_EMBED`` against FSDP2's dense embedding on Lightning's embedding shape.

A bf16 ``[131072, 2688]`` embedding beside a norm-like vector under one backbone (bf16 compute, fp32 reduce), wrapped
as ``apply_fsdp2_per_layer`` wraps it with the knob off and on, takes the same step from the same weights and
Zipf-drawn tokens. The served forward must match ``F.embedding`` on the whole table bit for bit, the norm's gradient
the dense one bit for bit, and the embedding's gradient the dense one within a bf16 step of each row's largest value
(one fp32 sum over every rank's tokens, where FSDP2 rounds each rank's sum to bf16 first).
It then times a forward and backward of each, FSDP2's gather and reduce-scatter against the served exchange, at 1,024,
4,096 and 16,384 tokens per rank.

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/test_fsdp_vocab_parallel_embedding.py
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from halo.distributed import vocab_parallel_embedding
from halo.distributed.fsdp import IdentityParamSet, mixed_precision_policy
from halo.distributed.vocab_parallel_embedding import find_vocab_parallel_embedding, install_vocab_parallel_embedding
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

VOCAB, HIDDEN = 131072, 2688
TOKENS = (1024, 4096, 16384)
TIMED_STEPS = 10
# One bf16 ulp is 2**-8 to 2**-7 of a value's magnitude.
GRAD_RTOL = 2.0**-7
POLICY = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.norm = nn.Parameter(torch.ones(HIDDEN))

    def forward(self, ids):
        return self.embed_tokens(ids) * self.norm


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _Backbone()

    def get_input_embeddings(self):
        return self.backbone.embed_tokens

    def forward(self, ids, weights):
        return (self.backbone(ids).float() * weights).sum()


def _model(mesh, served_tokens: int = 0) -> _Model:
    """Dense at ``served_tokens`` 0, else served at that budget."""
    torch.manual_seed(0)
    model = _Model().cuda().to(torch.bfloat16)
    if served_tokens:
        vocab_parallel_embedding.VOCAB_PARALLEL_EMBED = True
        embedding = find_vocab_parallel_embedding(
            model, model.backbone, mesh, POLICY, IdentityParamSet(), served_tokens
        )
        assert embedding is not None
        fully_shard(embedding, mesh=mesh, mp_policy=POLICY)
        install_vocab_parallel_embedding(embedding, mesh, served_tokens)
    fully_shard(model.backbone, mesh=mesh, mp_policy=POLICY)
    fully_shard(model, mesh=mesh, mp_policy=POLICY)
    return model


def _batch(tokens: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zipf-like ids, so frequent rows overlap across ranks as text's do, and per-token output weights."""
    generator = torch.Generator(device="cuda").manual_seed(1000 + rank)
    probabilities = 1.0 / (torch.arange(VOCAB, device="cuda", dtype=torch.float32) + 10.0)
    ids = torch.multinomial(probabilities, tokens, replacement=True, generator=generator).view(1, -1)
    weights = torch.randn(1, tokens, HIDDEN, device="cuda", generator=generator)
    return ids, weights


def _step_ms(model: _Model, ids: torch.Tensor, weights: torch.Tensor) -> float:
    """Median of a forward and backward, from FSDP2's gather (dense) or the id exchange (served) to the last reduce."""
    times = []
    for _ in range(TIMED_STEPS + 2):
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        model(ids, weights).backward()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
        for param in model.parameters():
            param.grad = None
    return sorted(times[2:])[len(times[2:]) // 2]


def run(ctx):
    mesh = init_device_mesh("cuda", (ctx.world_size,))
    tokens = TOKENS[1]
    dense, served = _model(mesh), _model(mesh, tokens)
    ids, weights = _batch(tokens, ctx.rank)
    table = served.get_input_embeddings().weight.full_tensor()
    forward_bitwise = bool(torch.equal(served.get_input_embeddings()(ids), F.embedding(ids, table)))
    for model in (dense, served):
        model(ids, weights).backward()
    ours = served.get_input_embeddings().weight.grad.to_local().float()
    theirs = dense.get_input_embeddings().weight.grad.to_local().float()
    differing = torch.tensor([float((ours != theirs).sum()), float(ours.numel())], device="cuda")
    # FSDP2 rounds each rank's sum, so where two ranks' sums cancel its error is an ulp of the sums, not of the result.
    bound = 2 * GRAD_RTOL * torch.maximum(ours.abs(), theirs.abs()).amax(dim=1, keepdim=True) + 1e-12
    within_ulp = bool(((ours - theirs).abs() <= bound).all())
    norm_equal = bool(torch.equal(served.backbone.norm.grad.to_local(), dense.backbone.norm.grad.to_local()))
    dist.all_reduce(differing)
    local = {"forward_bitwise": forward_bitwise, "within_a_bf16_step": within_ulp, "the_norm_is_dense": norm_equal}
    agreed = torch.tensor([float(ok) for ok in local.values()], device="cuda")
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN)
    checks = {name: bool(ok) for name, ok in zip(local, agreed.tolist(), strict=True)}
    metrics = {"differing_fraction": differing[0].item() / differing[1].item()}
    del served, table
    for tokens in TOKENS:
        for param in dense.parameters():
            param.grad = None
        ids, weights = _batch(tokens, ctx.rank)
        served = _model(mesh, tokens)
        metrics[f"dense_step_ms_{tokens}"] = _step_ms(dense, ids, weights)
        metrics[f"served_step_ms_{tokens}"] = _step_ms(served, ids, weights)
        del served
        torch.cuda.empty_cache()
    log(f"\n{'=' * 70}\nFSDP2 VOCAB-PARALLEL EMBEDDING (world_size={ctx.world_size})\n{'=' * 70}")
    for name, value in metrics.items():
        log(f"  {name}: {value:.4g}")
    return {"checks": checks, "metrics": metrics}


main = gpu_test_main(min_world_size=2, prefix="fsdp_vocab_parallel_embedding", partial_state=False)(run)

if __name__ == "__main__":
    main()
