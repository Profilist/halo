#!/usr/bin/env python
"""GPU test for ``HALO_FSDP_EARLY_LM_HEAD_REDUCE`` and ``HALO_CUDA_EXPANDABLE_SEGMENTS``: verifies that an FSDP2
output head reduces and reshards at the start of backward (before decoder backward completes) with bit-identical
gradients to deferred root-callback reduction, and that expandable_segments works with CUDA graphs."""

import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.entrypoints.script import _configure_cuda_allocator
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return x + self.proj(x)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyDecoderLayer(hidden) for _ in range(2)])

    def forward(self, input_ids):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 64):
        super().__init__()
        self.model = _TinyBackbone(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids):
        # Bypass lm_head.__call__ directly as Liger FLCE does, reading lm_head.weight directly!
        h = self.model(input_ids)
        return torch.nn.functional.linear(h, self.lm_head.weight)


def _run_once(device: torch.device, early: bool) -> tuple[torch.Tensor, bool]:
    torch.manual_seed(0)
    model = _TinyLM().to(device=device, dtype=torch.bfloat16)
    fsdp_mod.EARLY_LM_HEAD_REDUCE = early
    mesh = init_device_mesh("cuda", (1,))
    apply_fsdp2_per_layer(
        model,
        mesh,
        mp_policy=mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True),
        reshard_after_forward=False,
        ignored_params=IdentityParamSet(),
    )

    reduced_before_layer0_bwd = False

    def _check_on_layer0_bwd(_grad):
        nonlocal reduced_before_layer0_bwd
        # Check if lm_head already transitioned to POST_BACKWARD before layer 0 finishes backward.
        if isinstance(model.lm_head, FSDPModule):
            state = model.lm_head._get_fsdp_state()._fsdp_param_group._training_state.name
            reduced_before_layer0_bwd = state == "POST_BACKWARD"

    model.model.layers[0].proj.weight.register_post_accumulate_grad_hook(_check_on_layer0_bwd)
    ids = torch.randint(0, 256, (2, 16), device=device)
    logits = model(ids)
    logits.float().square().mean().backward()
    grad = model.lm_head.weight.grad.to_local().detach().clone()
    return grad, reduced_before_layer0_bwd


@gpu_test_main(exact_world_size=1, prefix="memory_headroom_reclaim")
def run(ctx):
    _configure_cuda_allocator()
    g_deferred, early_off = _run_once(ctx.device, early=False)
    g_early, early_on = _run_once(ctx.device, early=True)

    # Also verify CUDA graph capture works under expandable_segments.
    g = torch.cuda.CUDAGraph()
    a = torch.randn(128, 128, device=ctx.device, dtype=torch.bfloat16)
    b = torch.randn(128, 128, device=ctx.device, dtype=torch.bfloat16)
    s = torch.cuda.Stream(device=ctx.device)
    s.wait_stream(torch.cuda.current_stream(ctx.device))
    with torch.cuda.stream(s):
        _ = a @ b
    torch.cuda.current_stream(ctx.device).wait_stream(s)
    with torch.cuda.graph(g):
        c = a @ b
    g.replay()
    torch.cuda.synchronize()
    graph_ok = torch.allclose(c, a @ b)

    bit_exact = torch.equal(g_deferred, g_early)
    log(
        f"early_lm_head_reduce: early_on={early_on}, early_off={early_off}, bit_exact={bit_exact}, graph_ok={graph_ok}"
    )
    checks = {
        "reduced_early_when_on": early_on,
        "deferred_when_off": not early_off,
        "lm_head_grad_bit_exact": bit_exact,
        "expandable_segments_graph_ok": graph_ok,
    }
    return {"checks": checks}


if __name__ == "__main__":
    run()
