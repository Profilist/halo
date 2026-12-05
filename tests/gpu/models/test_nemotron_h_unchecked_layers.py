#!/usr/bin/env python
"""The recompute plan's unchecked layers in a Mamba and an FA4 attention block at Lightning's widths: with the scoped
reentrant checkpoint installed and every layer's checkpointing then off, the loss and every gradient are bit for bit
those of the model never checkpointed (the Mamba scan keeping its graph's saved state), and the activations an unchecked
step holds past the checkpointed one's stay within what a measured step's recompute scopes left allocated."""

import os

import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.models.families.nemotron_h import apply_nemotron_h_patches, warm_mamba2_kernels
from halo.models.gradient_checkpointing import (
    RecomputeReading,
    enable_scoped_gradient_checkpointing,
    layer_recompute,
)
from halo.models.gradient_checkpointing_plan import plan_layers
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

_SEED = 1234
_BATCH, _LENGTH = 1, 4096
# Lightning's Mamba and attention widths, one block each.
_CONFIG = {
    "model_type": "nemotron_h",
    "vocab_size": 2048,
    "hidden_size": 2688,
    "intermediate_size": 1024,
    "layers_block_type": ["linear_attention", "full_attention"],
    "mamba_num_heads": 64,
    "mamba_head_dim": 64,
    "ssm_state_size": 128,
    "n_groups": 8,
    "conv_kernel": 4,
    "chunk_size": 128,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "mlp_hidden_act": "relu2",
    "num_nextn_predict_layers": 0,
    "tie_word_embeddings": False,
}


def _arm(device: torch.device, *, checkpointed: bool, unchecked: bool = False, measured: bool = False) -> dict:
    """A warm step, then a recorded one: its loss, gradients, what its forward left allocated and, ``measured``, each
    layer's recompute reading."""
    config = NemotronHConfig(**_CONFIG)
    config._attn_implementation = "flash_attention_4"
    torch.manual_seed(_SEED)
    with torch.device(device):
        model = nemotron_modeling.NemotronHForCausalLM(config)
    model = model.to(dtype=torch.bfloat16).train()
    warm_mamba2_kernels(model)
    layers = plan_layers(model)
    if checkpointed:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
        for layer in layers:
            layer.gradient_checkpointing = not unchecked
    generator = torch.Generator(device=device).manual_seed(_SEED)
    ids = torch.randint(0, config.vocab_size, (_BATCH, _LENGTH), device=device, generator=generator)
    readings = []
    for recorded in (False, True):
        model.zero_grad(set_to_none=True)
        if recorded and measured:
            readings = [RecomputeReading() for _ in layers]
            for layer, reading in zip(layers, readings, strict=True):
                layer_recompute(layer).reading = reading
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        loss = model(input_ids=ids, labels=ids).loss
        held = torch.cuda.memory_allocated() - before
        loss.backward()
    torch.cuda.synchronize()
    result = {
        "loss": loss.detach(),
        "grads": {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None},
        "held": held,
        "recompute": [(r.recompute_bytes, r.recompute_microseconds()) for r in readings],
    }
    del model
    torch.cuda.empty_cache()
    return result


def _same(got: dict, want: dict) -> bool:
    return (
        torch.equal(got["loss"], want["loss"])
        and got["grads"].keys() == want["grads"].keys()
        and all(torch.equal(got["grads"][name], grad) for name, grad in want["grads"].items())
    )


@gpu_test_main(exact_world_size=1, prefix="nemotron_h_unchecked_layers")
def run(ctx):
    # FA4's deterministic backward, so two runs of one path are bitwise repeatable; graphs off for the measured arm.
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    os.environ["HALO_CHECKPOINT_GRAPH_TOKENS"] = "0"
    apply_nemotron_h_patches()
    never = _arm(ctx.device, checkpointed=False)
    unchecked = _arm(ctx.device, checkpointed=True, unchecked=True)
    full = _arm(ctx.device, checkpointed=True, measured=True)
    worst = max((unchecked["grads"][n].float() - g.float()).abs().max().item() for n, g in never["grads"].items())
    predicted = sum(nbytes for nbytes, _ in full["recompute"])
    extra = unchecked["held"] - full["held"]
    gib = 2**30
    log(
        f"loss never {never['loss'].item():.6f} unchecked {unchecked['loss'].item():.6f}, worst grad diff {worst:.3e}; "
        f"recompute readings (bytes, us) {full['recompute']}; forward held checkpointed {full['held'] / gib:.3f} "
        f"unchecked {unchecked['held'] / gib:.3f} GiB, extra {extra / gib:.3f} against {predicted / gib:.3f} read"
    )
    checks = {
        "unchecked_layers_are_bit_for_bit_the_never_checkpointed_model": _same(unchecked, never),
        "a_measured_step_reads_every_layers_recompute": all(n > 0 and us > 0 for n, us in full["recompute"]),
        # The readings count each recompute's output and its unwritten residual sum beside what the layer saves.
        "the_unchecked_extra_stays_within_the_reading": 0 < extra <= predicted,
        "the_reading_is_close_to_the_unchecked_extra": predicted <= 1.25 * extra,
    }
    return {"checks": checks, "metrics": {"worst_grad_abs_diff": worst, "extra_gib": extra / gib}}


if __name__ == "__main__":
    run()
