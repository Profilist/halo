#!/usr/bin/env python
"""The recompute plan's keeps in a Mamba and an FA4 attention block at Lightning's widths, under the scoped reentrant
checkpoint with CUDA graphs off: a keeping layer's recompute takes the first pass's Mamba ``in_proj`` output and FA4's
output and log-sum-exp through the dense entry point (the FA4 forward runs once a step, not twice), the varlen one a
batch-1 row takes running its forward again, a Mamba layer's ``states`` unit its scan's chunk states (the state walk
runs once a step), and the loss and every gradient are bit for bit the full recompute's, as two full-recompute runs
are of each other. A measured recompute times every keep's rebuild, the states unit's chunk states among them."""

import contextlib
import os
from unittest import mock

import torch
from flash_attn.cute import interface as fa4_interface
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import mamba2_scan
from halo.models.attention.fa4_output_keep import install_fa4_output_keep
from halo.models.families import nemotron_h as nemotron_family
from halo.models.families.nemotron_h import apply_nemotron_h_patches, warm_mamba2_kernels
from halo.models.gradient_checkpointing import RecomputeReading, enable_scoped_gradient_checkpointing, layer_recompute
from halo.models.gradient_checkpointing_plan import plan_layers
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

_SEED = 1234
_BATCH, _LENGTH = 1, 4096
# Lightning's Mamba and attention widths, one block each, and an MLP block at its shared expert's width: the class a
# MoE layer's shared expert runs.
_CONFIG = {
    "model_type": "nemotron_h",
    "vocab_size": 2048,
    "hidden_size": 2688,
    "intermediate_size": 3712,
    "layers_block_type": ["linear_attention", "full_attention", "mlp"],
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
        # The autograd functions, not the kernel launcher, whose compile cache hangs off its own name.
        mock.patch.object(fa4_interface.FlashAttnFunc, "apply", wraps=fa4_interface.FlashAttnFunc.apply) as dense,
        mock.patch.object(
            fa4_interface.FlashAttnVarlenFunc, "apply", wraps=fa4_interface.FlashAttnVarlenFunc.apply
        ) as varlen,
        mock.patch.object(mamba2_scan, "walk_chunk_states", wraps=mamba2_scan.walk_chunk_states) as walks,
    ):
        yield {"mamba_replays": mamba, "dense_forwards": dense, "varlen_forwards": varlen, "state_walks": walks}


def _arm(
    device: torch.device,
    keeping: tuple[int, ...],
    varlen: bool = False,
    states_keeping: tuple[int, ...] = (),
    mlp_keeping: tuple[int, ...] = (),
    measured: bool = False,
) -> dict:
    """A warm step, then a counted one with the layers ``keeping`` keeping and the ``states`` units of
    ``states_keeping`` and ``mlp_up_projection`` units of ``mlp_keeping``: its loss, gradients and counts, and where
    ``measured``, the keep sites' timed rebuilds by entry. ``varlen`` passes the one-document lengths a batch-1 row
    carries, which take FA4's varlen entry point."""
    config = NemotronHConfig(**_CONFIG)
    config._attn_implementation = "flash_attention_4"
    torch.manual_seed(_SEED)
    with torch.device(device):
        model = nemotron_modeling.NemotronHForCausalLM(config)
    model = model.to(dtype=torch.bfloat16).train()
    warm_mamba2_kernels(model)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    layers = plan_layers(model)
    for index, layer in enumerate(layers):
        layer_recompute(layer).keeps = index in keeping
        layer_recompute(layer).unit("states").keeps = index in states_keeping
        layer_recompute(layer).unit("mlp_up_projection").keeps = index in mlp_keeping
    generator = torch.Generator(device=device).manual_seed(_SEED)
    ids = torch.randint(0, config.vocab_size, (_BATCH, _LENGTH), device=device, generator=generator)
    lengths = torch.tensor([0, _LENGTH], dtype=torch.int32, device=device)
    row = {"cu_seq_lens_q": lengths, "cu_seq_lens_k": lengths, "max_length_q": _LENGTH, "max_length_k": _LENGTH}
    with _counted() as counts:
        for counted in (False, True):
            model.zero_grad(set_to_none=True)
            for counter in counts.values():
                counter.reset_mock()
            if counted and measured:
                for layer in layers:
                    state = layer_recompute(layer)
                    state.reading = RecomputeReading()
                    for unit in state.units.values():
                        unit.reading = RecomputeReading()
            loss = model(input_ids=ids, labels=ids, **(row if varlen else {})).loss
            loss.backward()
        torch.cuda.synchronize()
        timed = {}
        if measured:
            for index, layer in enumerate(layers):
                state = layer_recompute(layer)
                timed[str(index)] = state.reading.keep_microseconds()
                timed.update(
                    {f"{index}.{name}": unit.reading.keep_microseconds() for name, unit in state.units.items()}
                )
        result = {
            "loss": loss.detach(),
            "grads": {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None},
            "counts": {name: counter.call_count for name, counter in counts.items()},
            "timed": timed,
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
    full_varlen = _arm(ctx.device, (), varlen=True)
    again_varlen = _arm(ctx.device, (), varlen=True)
    both_varlen = _arm(ctx.device, (0, 1), varlen=True)
    states = _arm(ctx.device, (), states_keeping=(0,))
    every = _arm(ctx.device, (0, 1), states_keeping=(0,))
    mlp = _arm(ctx.device, (), mlp_keeping=(2,))
    measured = _arm(ctx.device, (), measured=True)
    arms = (("again", again, full), ("mamba", mamba, full), ("both", both, full))
    arms += (("again_varlen", again_varlen, full_varlen), ("both_varlen", both_varlen, full_varlen))
    arms += (("states", states, full), ("every", every, full), ("mlp", mlp, full), ("measured", measured, full))
    worst = {name: _worst(arm["grads"], reference["grads"]) for name, arm, reference in arms}
    log(
        f"counts full {full['counts']} mamba {mamba['counts']} both {both['counts']} full varlen "
        f"{full_varlen['counts']} both varlen {both_varlen['counts']} states {states['counts']} every "
        f"{every['counts']} mlp {mlp['counts']}; timed rebuilds (us) {measured['timed']}; loss full "
        f"{full['loss'].item():.6f} both "
        f"{both['loss'].item():.6f} varlen {full_varlen['loss'].item():.6f} / {both_varlen['loss'].item():.6f}; worst "
        f"grad diff against the full recompute {worst}"
    )
    dense = {"mamba_replays": 0, "dense_forwards": 2, "varlen_forwards": 0, "state_walks": 2}
    checks = {
        "the_full_recompute_runs_the_forward_twice": full["counts"] == dense,
        "the_mamba_keep_replays_its_projection": mamba["counts"] == {**dense, "mamba_replays": 1},
        "the_attention_keep_skips_the_fa4_forward": both["counts"]
        == {**dense, "mamba_replays": 1, "dense_forwards": 1},
        "the_full_recompute_is_finite_and_repeatable": bool(torch.isfinite(full["loss"])) and _same(again, full),
        "the_mamba_keep_is_bit_for_bit": _same(mamba, full),
        "both_keeps_are_bit_for_bit": _same(both, full),
        "a_batch_1_row_takes_the_varlen_entry_point": full_varlen["counts"]
        == {"mamba_replays": 0, "dense_forwards": 0, "varlen_forwards": 2, "state_walks": 2},
        "the_varlen_entry_point_keeps_nothing": both_varlen["counts"]
        == {"mamba_replays": 1, "dense_forwards": 0, "varlen_forwards": 2, "state_walks": 2},
        "the_states_unit_skips_the_recompute_walk": states["counts"] == {**dense, "state_walks": 1},
        "every_keep_at_once": every["counts"] == {**dense, "mamba_replays": 1, "dense_forwards": 1, "state_walks": 1},
        "the_states_keep_is_bit_for_bit": _same(states, full),
        "every_keep_is_bit_for_bit": _same(every, full),
        "the_varlen_full_recompute_is_repeatable": _same(again_varlen, full_varlen),
        "the_varlen_keeps_are_bit_for_bit": _same(both_varlen, full_varlen),
        "the_mlp_keep_replays_its_up_projection": mlp["counts"] == {**dense, "mamba_replays": 1},
        "the_mlp_keep_is_bit_for_bit": _same(mlp, full),
        "a_measured_recompute_times_each_timed_keep": all(
            measured["timed"][entry] > 0 for entry in ("0", "1", "0.states", "2.mlp_up_projection")
        ),
        "timing_the_rebuilds_changes_no_bit": _same(measured, full),
    }
    return {"checks": checks, "metrics": {f"worst_{name}": value for name, value in worst.items()}}


if __name__ == "__main__":
    run()
