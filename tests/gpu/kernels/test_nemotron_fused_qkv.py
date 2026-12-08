#!/usr/bin/env python
"""Nemotron-H attention at the release's geometry (32 query heads over 2 KV heads at head_dim 128) on FA4 over packed
documents, as the SFT collator hands it ``cu_seq_lens``: with HALO_ATTENTION_FUSED_QKV, Q, K and V take one bf16 GEMM
each way and FA4 reads the stacked product's slices in place, no copy of them in the forward, within bf16 round-off of
the three products on the output and every gradient. The per-layer forward and backward times of both are metrics.
"""

import copy

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHAttention

from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import nemotron_h
from tests.common.harness import gpu_test_main, skip_unless_blackwell
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

FA4 = "flash_attention_4"
_SEED = 1234
# A 1,024-token row, a packed 8,192-token row and batch-max's 49,152-token row, in documents of about 700 tokens.
TOKENS = (1024, 8192, 49152)
_DOCUMENT = 700
# Two GEMM orders in bf16, far below a misread.
_ROUND_OFF_REL = 1e-2
_TIMED_REPEATS = 10

skip_unless_blackwell("Nemotron-H's fused Q, K and V on FA4")


def _module(device) -> torch.nn.Module:
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    apply_family_patches(config, FA4)
    torch.manual_seed(_SEED)
    module = NemotronHAttention(config, layer_idx=0).to(device=device, dtype=torch.bfloat16).train()
    module.config._attn_implementation = FA4
    return module


def _varlen(tokens: int, device) -> dict:
    """The packed row's ``cu_seq_lens`` kwargs, as the collator passes them."""
    bounds = list(range(0, tokens, _DOCUMENT)) + [tokens]
    cu = torch.tensor(bounds, device=device, dtype=torch.int32)
    longest = max(b - a for a, b in zip(bounds, bounds[1:], strict=False))
    return {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": longest, "max_length_k": longest}


def _run(module, hidden, tangent, kwargs) -> dict[str, torch.Tensor]:
    leaf = hidden.detach().clone().requires_grad_(True)
    output, _ = module(leaf, **kwargs)
    output.backward(tangent)
    results = {"output": output.detach(), "d_input": leaf.grad.detach()}
    results |= {name: param.grad.detach().clone() for name, param in module.named_parameters()}
    module.zero_grad(set_to_none=True)
    return results


def _ms_per_layer(module, hidden, tangent, kwargs) -> float:
    _run(module, hidden, tangent, kwargs)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(_TIMED_REPEATS):
        _run(module, hidden, tangent, kwargs)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / _TIMED_REPEATS


def _forward_copies_of(module, hidden, kwargs, shapes: list[list[int]]) -> list[str]:
    """The copy ops the forward runs on a tensor of one of ``shapes`` (a head-split query, batched or flattened)."""
    with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], record_shapes=True) as trace:
        module(hidden, **kwargs)
    copies = ("aten::copy_", "aten::clone", "aten::contiguous")
    return [
        event.name
        for event in trace.events()
        if event.name in copies and any(shape in event.input_shapes for shape in shapes)
    ]


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="nemotron_fused_qkv")
def run(ctx):
    checks, metrics = {}, {}
    base = _module(ctx.device)
    for tokens in TOKENS:
        generator = torch.Generator(device=ctx.device).manual_seed(_SEED + tokens)
        hidden = torch.randn(1, tokens, base.config.hidden_size, generator=generator, device=ctx.device)
        hidden = hidden.to(torch.bfloat16)
        tangent = torch.randn(hidden.shape, generator=generator, device=ctx.device, dtype=torch.bfloat16)
        kwargs = _varlen(tokens, ctx.device)
        results, times = {}, {}
        for fused in (False, True):
            nemotron_h.ATTENTION_FUSED_QKV = fused
            module = copy.deepcopy(base)
            results[fused] = _run(module, hidden, tangent, kwargs)
            times[fused] = _ms_per_layer(module, hidden, tangent, kwargs)
            if fused:
                heads = base.config.num_attention_heads
                shapes = [[1, tokens, heads, base.head_dim], [tokens, heads, base.head_dim]]
                copies = _forward_copies_of(module, hidden, kwargs, shapes)
                checks[f"{tokens}_fa4_reads_the_stacked_query_in_place"] = not copies
                metrics[f"{tokens}_query_copies"] = len(copies)
        nemotron_h.ATTENTION_FUSED_QKV = False
        errors = {key: fro_rel_err(results[True][key], results[False][key]) for key in results[False]}
        log(f"  [{tokens}] three {times[False]:.3f} ms, fused {times[True]:.3f} ms per layer; errors {errors}")
        metrics[f"{tokens}_three_products_ms"] = times[False]
        metrics[f"{tokens}_fused_ms"] = times[True]
        for key, error in errors.items():
            metrics[f"{tokens}_{key}_rel_err"] = error
            checks[f"{tokens}_{key}_within_round_off"] = error <= _ROUND_OFF_REL
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
