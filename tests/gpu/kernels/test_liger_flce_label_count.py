#!/usr/bin/env python
"""The causal-LM fused loss takes the label count its forward started copying before the backbone: the host returns
from the loss while the GPU still runs the backbone, where a read of the device count would wait for it, and the
loss, token accuracy, head gradient and the gradient it hands the backbone are the device read's bit for bit, over one
chunk, two chunks and no labelled row, at Lightning's head width. Gradients past the backbone are not compared: its
attention backward accumulates in an order that varies run to run."""

import types

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from tests.common.harness import gpu_test_main, record_check

HIDDEN, VOCAB = 2688, 131072
# About a second of B200 clock: far longer than the host takes to launch the head.
SLEEP_CYCLES = 2_000_000_000
# One chunk (rows of logits within the plane budget), two chunks, and a row with nothing to score.
CASES = {"one_chunk": (2048, "prompts"), "two_chunks": (12288, "prompts"), "no_label": (2048, "none")}
RESULTS = ("loss", "token_accuracy", "backbone_gradient", "head_gradient")


def _model() -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=21,
        num_key_value_heads=3,
        head_dim=128,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).train()
    model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
    return model


def _batch(rows: int, labelled: str) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(1)
    input_ids = torch.randint(0, VOCAB, (1, rows), generator=generator, device="cuda")
    labels = input_ids.clone()
    if labelled == "prompts":
        labels[:, : rows // 3] = LABEL_IGNORE_INDEX
        labels[:, rows // 2 : rows // 2 + 77] = LABEL_IGNORE_INDEX
    else:
        labels[:] = LABEL_IGNORE_INDEX
    return input_ids, labels


def _step(model, input_ids, labels, *, pending_count: bool, stall: bool):
    """:data:`RESULTS` (the backbone gradient: the fused loss's input gradient, at the final norm's output) and whether
    the GPU was still in the stall the backbone's first layer queues when the forward returned."""
    model.zero_grad(set_to_none=True)
    num_items = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum().clamp(min=1)
    stall_done = torch.cuda.Event()

    def queue_stall(*_):
        torch.cuda._sleep(SLEEP_CYCLES)
        stall_done.record()

    hook = model.model.layers[0].register_forward_pre_hook(queue_stall) if stall else None
    backbone_gradient = []

    def capture_gradient(module, args, output) -> None:
        # Returns None, so the norm's output stays the forward's.
        output.register_hook(lambda grad: backbone_gradient.append(grad.clone()))

    capture = model.model.norm.register_forward_hook(capture_gradient)
    host_count = cross_entropy._HostLabelCount
    if not pending_count:
        cross_entropy._HostLabelCount = lambda *args: None
    try:
        out = model(
            input_ids=input_ids,
            labels=labels,
            num_items_in_batch=num_items,
            skip_logits=True,
            return_token_accuracy=True,
        )
        stalled = stall and not stall_done.query()
    finally:
        cross_entropy._HostLabelCount = host_count
        capture.remove()
        if hook is not None:
            hook.remove()
    out.loss.backward()
    torch.cuda.synchronize()
    return (out.loss.detach(), out.token_accuracy, backbone_gradient[0], model.lm_head.weight.grad.clone()), stalled


def test_the_loss_runs_ahead_of_the_backbone(name: str) -> None:
    model = _model()
    input_ids, labels = _batch(*CASES[name])
    _step(model, input_ids, labels, pending_count=True, stall=False)  # cuBLAS and Triton choose here
    _, ran_ahead = _step(model, input_ids, labels, pending_count=True, stall=True)
    _, waited = _step(model, input_ids, labels, pending_count=False, stall=True)
    assert ran_ahead, "the forward waited for the backbone with the count pending"
    # The control: the device read waits for the stall, so the check can see a drain.
    assert not waited, "the device read did not wait for the backbone"


def test_the_pending_count_is_the_device_reads_bits(name: str) -> None:
    model = _model()
    input_ids, labels = _batch(*CASES[name])
    pending, _ = _step(model, input_ids, labels, pending_count=True, stall=False)
    device_read, _ = _step(model, input_ids, labels, pending_count=False, stall=False)
    differing = [
        name for name, got, want in zip(RESULTS, pending, device_read, strict=True) if not torch.equal(got, want)
    ]
    assert not differing, f"the pending count changed {differing}"
    if CASES[name][1] == "none":
        assert pending[0].item() == 0.0 and pending[1].item() == 0.0


@gpu_test_main(exact_world_size=1, prefix="liger_flce_label_count", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for name in CASES:
        record_check(
            checks,
            f"the_loss_runs_ahead_of_the_backbone[{name}]",
            lambda: test_the_loss_runs_ahead_of_the_backbone(name),
        )
        record_check(
            checks,
            f"the_pending_count_is_the_device_reads_bits[{name}]",
            lambda: test_the_pending_count_is_the_device_reads_bits(name),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
