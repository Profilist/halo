#!/usr/bin/env python
"""Nemotron-H's Mamba and attention blocks replayed as CUDA graphs under the scoped reentrant checkpoint, on a short
model at Lightning's Mamba geometry and inside FSDP2 ZeRO-2 units (which re-gather the parameters every step): every
step's loss and gradients equal the eager checkpoint's bit for bit, the graphs replay from the second step, and each
refused call runs the eager checkpoint, and a cyclic collection due inside a capture waits for its end. Under
HALO_GRAPHS_NO_RECOMPUTE the blocks replay their forward with grad and their backward instead, checkpointed or left
unchecked as the recompute plan leaves them, bit for bit the eager unchecked forward's, reading FSDP2's kept
parameters in place, at 1,024 and 4,096 tokens and over accumulated micro-batches, and copy neither their output nor
their gradients into static buffers. An eager run compared with a graphed one takes the graphed blocks' norm (the
residual kernel from 1,024 tokens)."""

import contextlib
import functools
import gc
import os
import tempfile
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
from halo.models.checkpoint_graphs import DEFAULT_GRAPH_TOKENS
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_KNOB = "HALO_CHECKPOINT_GRAPH_TOKENS"
_NO_RECOMPUTE = "HALO_GRAPHS_NO_RECOMPUTE"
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


def _graphed_norm(graphed: bool) -> contextlib.AbstractContextManager:
    """An eager run's blocks taking the norm a graphed block takes at the default budget (the residual kernel from
    1,024 tokens), so it computes what the graphed run it is compared with computes."""
    if not graphed:
        return contextlib.nullcontext()
    return mock.patch.object(nemotron_h, "graph_tokens", lambda: DEFAULT_GRAPH_TOKENS)


def _train(device: torch.device, graphs: bool, fsdp: bool) -> tuple[list, list, dict[int, str]]:
    """Losses and gradients of each step, and the layers' backward nodes in the last one."""
    with _graphed_norm(not graphs):
        return _train_steps(device, graphs, fsdp)


def _train_steps(device: torch.device, graphs: bool, fsdp: bool) -> tuple[list, list, dict[int, str]]:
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


def _train_unchecked(device: torch.device, *, graphed_norm: bool = False, **options) -> tuple[list, list, dict, list]:
    """:func:`_train_unchecked_steps`; ``graphed_norm``: the blocks take a graphed block's norm with the checkpoint's
    graphs off."""
    with _graphed_norm(graphed_norm):
        return _train_unchecked_steps(device, **options)


def _train_unchecked_steps(
    device: torch.device,
    *,
    recompute_free: bool,
    fsdp: bool,
    unchecked_from: dict[int, int],
    checkpoint_graphs: bool,
    length: int = _TOKENS,
    micro_batches: int = 1,
) -> tuple[list, list, dict[int, str], list]:
    """Losses and gradients of each step of ``micro_batches`` rows of ``length`` tokens with each Mamba and attention
    block ``i`` unchecked from step ``unchecked_from[i]`` (as the recompute plan leaves layers, between steps), the
    layers' backward nodes in the last step, and each captured layer's (recomputes, count of parameters read through a
    static copy)."""
    os.environ[_NO_RECOMPUTE] = "1" if recompute_free else "0"
    if not checkpoint_graphs:
        os.environ[_KNOB] = "0"
    try:
        model, groups = _model(device, fsdp)
        graphed = {index: layer for index, layer in enumerate(model.model.layers) if isinstance(layer.mixer, _GRAPHED)}
        named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW([parameter for _, parameter in named], lr=1e-3, foreach=False)
        generator = torch.Generator(device=device).manual_seed(_SEED)
        boundaries = torch.tensor([0, length], dtype=torch.int32, device=device)
        varlen = {
            "cu_seq_lens_q": boundaries,
            "cu_seq_lens_k": boundaries,
            "max_length_q": length,
            "max_length_k": length,
        }
        losses, gradients, nodes = [], [], {}
        for step in range(_STEPS):
            for index, layer in graphed.items():
                layer.gradient_checkpointing = step < unchecked_from[index]
            for micro_batch in range(micro_batches):
                tokens = torch.randint(0, _CONFIG["vocab_size"], (1, length + 1), generator=generator, device=device)
                hooks = []
                if step == _STEPS - 1 and micro_batch == micro_batches - 1:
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
        captures = [
            (captured.recomputes, len(captured.copied))
            for layer in graphed.values()
            if (captured := layer._checkpoint_graphs.captured) is not None
        ]
        return losses, gradients, nodes, captures
    finally:
        os.environ.pop(_NO_RECOMPUTE, None)
        os.environ.pop(_KNOB, None)


# Each Mamba and attention block's first unchecked step: from the start (captured unchecked), from step 2 (captured
# checkpointed at step 1, replayed unchecked after), never (checkpointed throughout), and staggered with the
# checkpoint's graphs off so that layer 0 captures a step after layers 2, 4 and 5, in a new pool.
_SCHEDULES = {
    "unchecked": ({0: 0, 2: 0, 4: 0, 5: 0}, True),
    "checkpointed_then_unchecked": ({0: 2, 2: 2, 4: 2, 5: 2}, True),
    "checkpointed": ({0: _STEPS, 2: _STEPS, 4: _STEPS, 5: _STEPS}, True),
    "captured_in_two_steps": ({0: 1, 2: 0, 4: 0, 5: 0}, False),
}


def test_recompute_free_graphs_equal_eager(
    device: torch.device, fsdp: bool, schedule: str, length: int = _TOKENS, micro_batches: int = 1
) -> None:
    """Under the knob a block's first eligible call runs eagerly and its second captures without recompute, on the
    checkpoint's path or the unchecked one, its backward graph at its first backward. Every step's loss and gradients
    are those of the eager run computing the same thing (no graphs, the knob off): the checkpoint where the graphed
    run's block ran it eagerly, and from the capture on the plain forward, which the recompute-free graphs replay; over
    accumulated micro-batches too, where a parameter holds a backward graph's gradient into the next pass. Under FSDP2
    no captured block copies a parameter."""
    unchecked_from, checkpoint_graphs = _SCHEDULES[schedule]
    # With the checkpoint's graphs on, every call counts and each block captures at step 1, unchecked from then on.
    eager_from = (
        {index: min(step, 1) for index, step in unchecked_from.items()} if checkpoint_graphs else unchecked_from
    )
    assert micro_batches == 1 or eager_from == unchecked_from, "a checkpointed capture between micro-batches"
    options = {"fsdp": fsdp, "length": length, "micro_batches": micro_batches}
    runs = [
        _train_unchecked(
            device,
            recompute_free=False,
            unchecked_from=eager_from,
            checkpoint_graphs=False,
            graphed_norm=checkpoint_graphs,
            **options,
        ),
        _train_unchecked(
            device, recompute_free=True, unchecked_from=unchecked_from, checkpoint_graphs=checkpoint_graphs, **options
        ),
    ]
    (eager_losses, eager_gradients, _, _), (losses, gradients, nodes, captures) = runs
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
    assert len(captures) == len(unchecked_from) and not any(recomputes for recomputes, _ in captures), captures
    if fsdp:
        assert not any(copied for _, copied in captures), (
            f"a captured block copies FSDP2's kept parameters: {captures}"
        )
    log(
        f"  recompute-free fsdp={fsdp} {schedule} {length} tokens x{micro_batches}: {_STEPS} steps bit-identical, "
        f"layers {nodes}"
    )


class _DumpedGraph(torch.cuda.CUDAGraph):
    """A CUDA graph that keeps its captured form for ``debug_dump``: torch 2.11 destroys it at instantiation unless
    built with ``keep_graph`` (an argument of the C++ object's ``__init__``; debug mode alone no longer keeps it), and a
    kept graph instantiates at its first replay."""

    def __init__(self, *args, **kwargs):
        super().__init__(True)
        self.enable_debug_mode()


def test_recompute_free_graphs_copy_nothing(device: torch.device) -> None:
    """A recompute-free Mamba block's forward graph leaves its output where it computes it and its backward graph its
    gradients, captured at its first backward, so neither graph holds a memcpy node (the forms that copied into static
    buffers held one forward, and three and a foreach copy backward)."""
    os.environ[_NO_RECOMPUTE] = "1"
    try:
        with mock.patch.object(torch.cuda, "CUDAGraph", _DumpedGraph):
            model, _ = _model(device, fsdp=False)
            mamba = [layer for layer in model.model.layers if isinstance(layer.mixer, _GRAPHED[0])]
            for layer in mamba:
                layer.gradient_checkpointing = False
            boundaries = torch.tensor([0, _TOKENS], dtype=torch.int32, device=device)
            varlen = {"cu_seq_lens_q": boundaries, "cu_seq_lens_k": boundaries, "max_length_q": _TOKENS}
            varlen["max_length_k"] = _TOKENS
            for _ in range(3):
                tokens = torch.randint(0, _CONFIG["vocab_size"], (1, _TOKENS), device=device)
                model(input_ids=tokens, use_cache=False, **varlen).logits.float().sum().backward()
        dumps = {}
        with tempfile.TemporaryDirectory() as directory:
            for index, layer in enumerate(mamba):
                captured = layer._checkpoint_graphs.captured
                assert captured is not None and not captured.recomputes, index
                for name, graph in (("forward", captured.first_graph), ("backward", captured.backward_graph)):
                    path = os.path.join(directory, f"{index}_{name}.dot")
                    graph.debug_dump(path)
                    with open(path) as dump:
                        dumps[index, name] = dump.read()
        for (index, name), text in dumps.items():
            assert "KERNEL" in text, f"block {index}'s {name} dump lists no kernel node: {text[:400]}"
            assert "MEMCPY" not in text, f"block {index}'s {name} graph copies: {text.count('MEMCPY')} memcpy mentions"
            assert "multi_tensor_apply" not in text, f"block {index}'s {name} graph holds a foreach copy"
        log(f"  recompute-free Mamba graphs copy nothing: {sorted(dumps)}")
    finally:
        os.environ.pop(_NO_RECOMPUTE, None)


def test_recompute_free_refusals_run_eager(device: torch.device) -> None:
    """Under the knob an unchecked block's call past HALO_UNCHECKED_GRAPH_TOKENS runs its plain forward, its first call
    within it captures and replays (the plan unchecks only a block its checkpoint already warmed), a second forward in
    flight and a call past the budget run the plain forward again, and a block checkpointed again past the checkpoint's
    budget drops its graphs and runs its checkpoint."""
    os.environ[_NO_RECOMPUTE] = "1"
    try:
        model, _ = _model(device, fsdp=False)
        block = next(
            layer for layer in model.model.layers if isinstance(layer.mixer, nemotron_modeling.NemotronHMamba2Mixer)
        )
        block.gradient_checkpointing = False
        hidden = torch.randn(
            1, _TOKENS, _CONFIG["hidden_size"], device=device, dtype=torch.bfloat16, requires_grad=True
        )

        def node() -> str:
            output = block(hidden)
            output.float().sum().backward()
            return type(output.grad_fn).__name__

        os.environ["HALO_UNCHECKED_GRAPH_TOKENS"] = str(_TOKENS - 1)
        try:
            plain = node()
        finally:
            os.environ.pop("HALO_UNCHECKED_GRAPH_TOKENS", None)
        assert plain not in ("_GraphedCheckpointBackward", "CheckpointFunctionBackward"), (
            "past the budget runs plainly"
        )
        assert node() == "_GraphedCheckpointBackward", "the first call within the budget captures and replays"
        assert block._checkpoint_graphs.captured.recomputes is False, "the capture recomputes"
        first, second = block(hidden), block(hidden)
        assert type(second.grad_fn).__name__ == plain, "a second forward in flight"
        (first.float().sum() + second.float().sum()).backward()
        os.environ["HALO_UNCHECKED_GRAPH_TOKENS"] = str(_TOKENS - 1)
        try:
            assert node() == plain, "past the unchecked token budget"
        finally:
            os.environ.pop("HALO_UNCHECKED_GRAPH_TOKENS", None)
        assert node() == "_GraphedCheckpointBackward", "back on the captured shape"
        block.gradient_checkpointing = True
        os.environ[_KNOB] = str(_TOKENS - 1)
        try:
            assert node() == "CheckpointFunctionBackward", "checkpointed again past the checkpoint's budget"
        finally:
            os.environ.pop(_KNOB, None)
        assert block._checkpoint_graphs.captured is None, "the dropped capture still holds its activations"
    finally:
        os.environ.pop(_NO_RECOMPUTE, None)


def test_refused_calls_run_eager(device: torch.device) -> None:
    """A row of several documents, a call past the token budget, a hook on a submodule and a second forward before the
    first's backward each run the eager checkpoint, and the capture replays again after them. With recompute: a
    recompute-free capture drops for good at a checkpointed call past the budget, which
    test_recompute_free_refusals_run_eager checks."""
    os.environ[_NO_RECOMPUTE] = "0"
    try:
        _refused_calls_run_eager(device)
    finally:
        os.environ.pop(_NO_RECOMPUTE, None)


def _refused_calls_run_eager(device: torch.device) -> None:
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
    """An op that fails only under capture refuses the block under ``FALL_BACK`` (the default), which keeps its eager
    checkpoint instead of failing; off (``HALO_KERNEL_FALLBACK=0``, the strict mode for tuning), the capture's error
    ends the step."""
    hidden = torch.randn(1, _TOKENS, _CONFIG["hidden_size"], device=device, dtype=torch.bfloat16, requires_grad=True)
    strict = _block_failing_under_capture(device)
    with mock.patch.object(gpu_fallback, "FALL_BACK", False):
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
    for fsdp in (False, True):
        for schedule in _SCHEDULES:
            record_check(
                checks,
                f"recompute_free_graphs_equal_eager[fsdp={fsdp},{schedule}]",
                functools.partial(test_recompute_free_graphs_equal_eager, ctx.device, fsdp, schedule),
            )
    for fsdp, schedule, length, micro_batches in (
        (True, "unchecked", 4096, 1),
        (False, "checkpointed", 4096, 1),
        (False, "unchecked", _TOKENS, 2),
        (True, "captured_in_two_steps", _TOKENS, 2),
    ):
        record_check(
            checks,
            f"recompute_free_graphs_equal_eager[fsdp={fsdp},{schedule},{length},x{micro_batches}]",
            functools.partial(
                test_recompute_free_graphs_equal_eager, ctx.device, fsdp, schedule, length, micro_batches
            ),
        )
    record_check(
        checks, "recompute_free_graphs_copy_nothing", lambda: test_recompute_free_graphs_copy_nothing(ctx.device)
    )
    record_check(
        checks, "recompute_free_refusals_run_eager", lambda: test_recompute_free_refusals_run_eager(ctx.device)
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
