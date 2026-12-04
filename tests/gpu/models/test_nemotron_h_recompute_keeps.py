#!/usr/bin/env python
"""The recompute plan's keeps in a Mamba and an FA4 attention block at Lightning's widths, under the scoped reentrant
checkpoint with CUDA graphs off: a keeping layer's recompute takes the first pass's Mamba ``in_proj`` output and FA4's
output and log-sum-exp (the FA4 forward runs once a step, not twice), and the loss and every gradient are bit for bit
the full recompute's, as two full-recompute runs are of each other."""

import contextlib
import os
from unittest import mock

import torch
from flash_attn.cute import interface as fa4_interface
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.models.attention.fa4_output_keep import install_fa4_output_keep
from halo.models.families import nemotron_h as nemotron_family
from halo.models.families.nemotron_h import apply_nemotron_h_patches, warm_mamba2_kernels
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing, layer_recompute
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


@contextlib.contextmanager
def _counted():
    with (
        mock.patch.object(nemotron_family, "replayed_projection", wraps=nemotron_family.replayed_projection) as mamba,
        # The autograd function, not the kernel launcher, whose compile cache hangs off its own name.
        mock.patch.object(fa4_interface.FlashAttnFunc, "apply", wraps=fa4_interface.FlashAttnFunc.apply) as attention,
    ):
        yield {"mamba_replays": mamba, "attention_forwards": attention}


def _arm(device: torch.device, keeping: tuple[int, ...]) -> dict:
    """A warm step, then a counted one with the layers ``keeping`` keeping: its loss, gradients and counts."""
    config = NemotronHConfig(**_CONFIG)
    config._attn_implementation = "flash_attention_4"
    torch.manual_seed(_SEED)
    with torch.device(device):
        model = nemotron_modeling.NemotronHForCausalLM(config)
    model = model.to(dtype=torch.bfloat16).train()
    warm_mamba2_kernels(model)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    for index, layer in enumerate(plan_layers(model)):
        layer_recompute(layer).keeps = index in keeping
    generator = torch.Generator(device=device).manual_seed(_SEED)
    ids = torch.randint(0, config.vocab_size, (_BATCH, _LENGTH), device=device, generator=generator)
    with _counted() as counts:
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            for counter in counts.values():
                counter.reset_mock()
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
        result = {
            "loss": loss.detach(),
            "grads": {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None},
            "counts": {name: counter.call_count for name, counter in counts.items()},
        }
    del model
    torch.cuda.empty_cache()
    return result


def _worst(got: dict, want: dict) -> float:
    return max((got[name].float() - grad.float()).abs().max().item() for name, grad in want.items())


def _same(got: dict, want: dict) -> bool:
    return (
        torch.equal(got["loss"], want["loss"])
        and got["grads"].keys() == want["grads"].keys()
        and all(torch.equal(got["grads"][name], grad) for name, grad in want["grads"].items())
    )


@gpu_test_main(exact_world_size=1, prefix="nemotron_h_recompute_keeps")
def run(ctx):
    os.environ["HALO_CHECKPOINT_GRAPH_TOKENS"] = "0"
    # FA4's deterministic backward, so the full recompute is bitwise repeatable and the keeps can be held to it.
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    apply_nemotron_h_patches()
    install_fa4_output_keep()
    full = _arm(ctx.device, ())
    again = _arm(ctx.device, ())
    mamba = _arm(ctx.device, (0,))
    both = _arm(ctx.device, (0, 1))
    arms = (("again", again), ("mamba", mamba), ("both", both))
    worst = {name: _worst(arm["grads"], full["grads"]) for name, arm in arms}
    log(
        f"counts full {full['counts']} mamba {mamba['counts']} both {both['counts']}; loss full "
        f"{full['loss'].item():.6f} both {both['loss'].item():.6f}; worst grad diff against full {worst}"
    )
    checks = {
        "the_full_recompute_runs_the_forward_twice": full["counts"] == {"mamba_replays": 0, "attention_forwards": 2},
        "the_mamba_keep_replays_its_projection": mamba["counts"] == {"mamba_replays": 1, "attention_forwards": 2},
        "the_attention_keep_skips_the_fa4_forward": both["counts"] == {"mamba_replays": 1, "attention_forwards": 1},
        "the_full_recompute_is_finite_and_repeatable": bool(torch.isfinite(full["loss"])) and _same(again, full),
        "the_mamba_keep_is_bit_for_bit": _same(mamba, full),
        "both_keeps_are_bit_for_bit": _same(both, full),
    }
    return {"checks": checks, "metrics": {f"worst_{name}": value for name, value in worst.items()}}


if __name__ == "__main__":
    run()
