#!/usr/bin/env python
"""Nemotron-H's Mamba and attention blocks replayed as CUDA graphs under the scoped reentrant checkpoint, on a short
model at Lightning's Mamba geometry and inside FSDP2 ZeRO-2 units (which re-gather the parameters every step): every
step's loss and gradients equal the eager checkpoint's bit for bit, the graphs replay from the second step, and each
refused call runs the eager checkpoint, and a cyclic collection due inside a capture waits for its end."""

import functools
import gc
import os
from unittest import mock

import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_param_groups,
    mixed_precision_policy,
)
from halo.kernels import gpu_fallback
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_KNOB = "HALO_CHECKPOINT_GRAPH_TOKENS"
_SEED = 1234
_STEPS = 4
_TOKENS = 1024
# Lightning's Mamba heads, groups, state and chunk at a quarter of its heads; an MLP block stands in for the MoE one.
_CONFIG = {
    "model_type": "nemotron_h",
    "vocab_size": 2048,
    "hidden_size": 1024,
    "intermediate_size": 1024,
    "layers_block_type": ["linear_attention", "mlp", "full_attention", "mlp", "linear_attention", "linear_attention"],
    "mamba_num_heads": 16,
    "mamba_head_dim": 64,
    "ssm_state_size": 128,
    "n_groups": 8,
    "conv_kernel": 4,
    "chunk_size": 128,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "mlp_hidden_act": "relu2",
    "num_nextn_predict_layers": 0,
    "tie_word_embeddings": False,
}
_GRAPHED = (nemotron_modeling.NemotronHMamba2Mixer, nemotron_modeling.NemotronHAttention)


def _model(device: torch.device, fsdp: bool) -> tuple[nemotron_modeling.NemotronHForCausalLM, list]:
    config = NemotronHConfig(**_CONFIG)
    # Eager attention's backward is deterministic, so the graphs' gradients can be held to the eager run's bits.
    config._attn_implementation = "eager"
    torch.manual_seed(_SEED)
    with torch.device(device):
        model = nemotron_modeling.NemotronHForCausalLM(config)
    model = model.to(dtype=torch.bfloat16).train()
    groups = []
    if fsdp:
        policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=False)
        apply_fsdp2_per_layer(
            model, init_device_mesh("cuda", (1,)), policy, False, IdentityParamSet(), layers_per_unit=3
        )
        groups = fsdp2_param_groups(model)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model, groups


def _full(gradient: torch.Tensor) -> torch.Tensor:
    return (gradient.full_tensor() if hasattr(gradient, "full_tensor") else gradient).clone()


def _layer_nodes(model) -> tuple[dict[int, str], list]:
    """The backward node of each layer's output in the next forward, and the hooks recording them."""
    nodes: dict[int, str] = {}

    def record(index, _module, _args, output):
        nodes[index] = type(output.grad_fn).__name__

    handles = [
        layer.register_forward_hook(functools.partial(record, index)) for index, layer in enumerate(model.model.layers)
    ]
    return nodes, handles


def _train(device: torch.device, graphs: bool, fsdp: bool) -> tuple[list, list, dict[int, str]]:
    """Losses and gradients of each step, and the layers' backward nodes in the last one."""
    if graphs:
        os.environ.pop(_KNOB, None)
    else:
        os.environ[_KNOB] = "0"
    model, groups = _model(device, fsdp)
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW([parameter for _, parameter in named], lr=1e-3, foreach=False)
    generator = torch.Generator(device=device).manual_seed(_SEED)
    boundaries = torch.tensor([0, _TOKENS], dtype=torch.int32, device=device)
    varlen = {
        "cu_seq_lens_q": boundaries,
        "cu_seq_lens_k": boundaries,
        "max_length_q": _TOKENS,
        "max_length_k": _TOKENS,
    }
    losses, gradients, nodes = [], [], {}
    for step in range(_STEPS):
        tokens = torch.randint(0, _CONFIG["vocab_size"], (1, _TOKENS + 1), generator=generator, device=device)
        hooks = []
        if step == _STEPS - 1:
            nodes, hooks = _layer_nodes(model)
        logits = model(input_ids=tokens[:, :-1], use_cache=False, **varlen).logits
        loss = F.cross_entropy(logits.float().flatten(0, 1), tokens[:, 1:].flatten())
        loss.backward()
        for hook in hooks:
            hook.remove()
        complete_fsdp2_post_backward(groups)
        losses.append(loss.detach())
        gradients.append([(name, _full(parameter.grad)) for name, parameter in named])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    os.environ.pop(_KNOB, None)
    return losses, gradients, nodes


def test_graphs_equal_eager_and_replay(device: torch.device, fsdp: bool) -> None:
    eager_losses, eager_gradients, eager_nodes = _train(device, graphs=False, fsdp=fsdp)
    losses, gradients, nodes = _train(device, graphs=True, fsdp=fsdp)
    for step in range(_STEPS):
        assert torch.equal(losses[step], eager_losses[step]), (step, losses[step], eager_losses[step])
        differing = [
            name
            for (name, a), (_, b) in zip(gradients[step], eager_gradients[step], strict=True)
            if not torch.equal(a, b)
        ]
        assert not differing, f"step {step + 1}: {differing[:6]}"
    layers = NemotronHConfig(**_CONFIG).layers_block_type
    for index, kind in enumerate(layers):
        expected = "_GraphedCheckpointBackward" if kind != "mlp" else "CheckpointFunctionBackward"
        assert nodes[index] == expected, (index, kind, nodes[index])
        assert eager_nodes[index] == "CheckpointFunctionBackward", (index, eager_nodes[index])
    log(f"  fsdp={fsdp}: {_STEPS} steps bit-identical, layers {nodes}")


def test_refused_calls_run_eager(device: torch.device) -> None:
    """A row of several documents, a call past the token budget, a hook on a submodule and a second forward before the
    first's backward each run the eager checkpoint."""
    model, _ = _model(device, fsdp=False)
    block = next(
        layer for layer in model.model.layers if isinstance(layer.mixer, nemotron_modeling.NemotronHAttention)
    )
    hidden = torch.randn(1, _TOKENS, _CONFIG["hidden_size"], device=device, dtype=torch.bfloat16, requires_grad=True)

    def node(**kwargs) -> str:
        output = block(hidden, **kwargs)
        output.float().sum().backward()
        return type(output.grad_fn).__name__

    assert node() == "CheckpointFunctionBackward", "the first call warms up eagerly"
    assert node() == "_GraphedCheckpointBackward", "the second captures and replays"
    first = block(hidden)
    second = block(hidden)
    assert type(second.grad_fn).__name__ == "CheckpointFunctionBackward", "a second forward in flight"
    (first.float().sum() + second.float().sum()).backward()
    boundaries = torch.tensor([0, _TOKENS // 2, _TOKENS], dtype=torch.int32, device=device)
    assert node(cu_seq_lens_q=boundaries, cu_seq_lens_k=boundaries) == "CheckpointFunctionBackward", "two documents"
    handle = block.mixer.o_proj.register_forward_hook(lambda *_: None)
    assert node() == "CheckpointFunctionBackward", "a submodule hook a replay would skip"
    handle.remove()
    os.environ[_KNOB] = str(_TOKENS - 1)
    try:
        assert node() == "CheckpointFunctionBackward", "past the token budget"
    finally:
        os.environ.pop(_KNOB, None)
    assert node() == "_GraphedCheckpointBackward", "back on the captured shape"


def test_collection_waits_for_the_capture(device: torch.device) -> None:
    """A cyclic collection due inside a capture, which would free a dropped model's CUDA graph there and so invalidate
    the capture, runs after it: the block still captures and replays."""
    model, _ = _model(device, fsdp=False)
    block = next(
        layer for layer in model.model.layers if isinstance(layer.mixer, nemotron_modeling.NemotronHMamba2Mixer)
    )
    hidden = torch.randn(1, _TOKENS, _CONFIG["hidden_size"], device=device, dtype=torch.bfloat16, requires_grad=True)
    dropped = torch.cuda.CUDAGraph()
    with torch.cuda.graph(dropped):
        torch.zeros(1, device=device)
    pending = [dropped]
    del dropped
    in_proj = block.mixer.in_proj.forward

    def in_proj_dropping_a_graph(states: torch.Tensor) -> torch.Tensor:
        if pending and torch.cuda.is_current_stream_capturing():
            cycle = [pending.pop()]
            cycle.append(cycle)
            del cycle
            thresholds = gc.get_threshold()
            gc.set_threshold(1)
            try:
                [[] for _ in range(10_000)]  # enough tracked allocations for an enabled collector to run here
            finally:
                gc.set_threshold(*thresholds)
        return in_proj(states)

    block.mixer.in_proj.forward = in_proj_dropping_a_graph

    def node() -> str:
        output = block(hidden)
        output.float().sum().backward()
        return type(output.grad_fn).__name__

    assert node() == "CheckpointFunctionBackward", "the first call warms up eagerly"
    assert node() == "_GraphedCheckpointBackward", "the second captures and replays"
    assert not pending, "the capture dropped the graph"
    gc.collect()
    assert node() == "_GraphedCheckpointBackward", "replays after the dropped graph is freed"


def _block_failing_under_capture(device: torch.device):
    model, _ = _model(device, fsdp=False)
    block = next(
        layer for layer in model.model.layers if isinstance(layer.mixer, nemotron_modeling.NemotronHMamba2Mixer)
    )
    in_proj = block.mixer.in_proj.forward

    def in_proj_failing_under_capture(states: torch.Tensor) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("operation not permitted when stream is capturing")
        return in_proj(states)

    block.mixer.in_proj.forward = in_proj_failing_under_capture
    return block


def test_a_capture_that_raises_keeps_the_eager_checkpoint(device: torch.device) -> None:
    """An op that fails only under capture refuses the block under ``FALL_BACK``, which keeps its eager checkpoint
    instead of failing; off, the default while kernels are tuned, the capture's error ends the step."""
    hidden = torch.randn(1, _TOKENS, _CONFIG["hidden_size"], device=device, dtype=torch.bfloat16, requires_grad=True)
    strict = _block_failing_under_capture(device)
    strict(hidden).float().sum().backward()
    try:
        strict(hidden)
    except RuntimeError as error:
        assert "stream is capturing" in str(error), error
    else:
        raise AssertionError("a strict capture that raised did not fail the call")
    block = _block_failing_under_capture(device)
    nodes = []
    with mock.patch.object(gpu_fallback, "FALL_BACK", True):
        for _ in range(3):
            output = block(hidden)
            output.float().sum().backward()
            nodes.append(type(output.grad_fn).__name__)
    assert nodes == ["CheckpointFunctionBackward"] * 3, nodes
    assert hidden.grad.isfinite().all()


@gpu_test_main(exact_world_size=1, prefix="nemotron_h_checkpoint_graphs")
def run(ctx):
    apply_nemotron_h_patches()
    checks: dict[str, bool] = {}
    for fsdp in (False, True):
        record_check(
            checks,
            f"graphs_equal_eager_and_replay[fsdp={fsdp}]",
            functools.partial(test_graphs_equal_eager_and_replay, ctx.device, fsdp),
        )
    record_check(checks, "refused_calls_run_eager", lambda: test_refused_calls_run_eager(ctx.device))
    record_check(checks, "collection_waits_for_the_capture", lambda: test_collection_waits_for_the_capture(ctx.device))
    record_check(
        checks,
        "a_capture_that_raises_keeps_the_eager_checkpoint",
        lambda: test_a_capture_that_raises_keeps_the_eager_checkpoint(ctx.device),
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
