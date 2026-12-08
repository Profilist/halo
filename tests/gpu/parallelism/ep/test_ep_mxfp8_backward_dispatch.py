#!/usr/bin/env python
"""HALO_EP_MXFP8_BACKWARD_DISPATCH on 2 GPUs. The transport: the gradient a combine's backward dispatches as MXFP8 rows
arrives as exactly the bf16 dispatch of its MXFP8-rounded values (the plain and the overlapped dispatch), within fp8's
error of the unrounded gradient's. A tiny Nemotron-H at ep2 on the MXFP8 expert FFN, its tokens dispatched as MXFP8
rows: with the knob each layer's gradient dispatch carries MXFP8 rows too, the loss and the gradients computed before
any expert backward keep their bits, and every other gradient stays within fp8's error of the bf16 gradient dispatch's,
without checkpointing, under a reentrant one, and with the shared expert under the combine (the overlapped dispatch).

Usage:
    torchrun --nproc_per_node=2 tests/gpu/parallelism/ep/test_ep_mxfp8_backward_dispatch.py
"""

import contextlib
from unittest import mock

import torch
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.backends import deep_ep
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.lowp.blocked_mxfp8 import dequantize_rows, quantize_rows
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH, SEQ = 2, 128
# Lightning's layout (no latent projection) at widths in MX blocks, as test_ep_mxfp8_dispatch.py.
_WIDTHS = {
    "hidden_size": 256,
    "moe_intermediate_size": 128,
    "moe_shared_expert_intermediate_size": 128,
    "moe_latent_size": None,
}
# e4m3 with one power-of-two scale per 32 values rounds a gaussian row by ~2.7% (Frobenius); the transport adds nothing.
_ROUNDED_ROWS_ERROR_MAX = 0.04
# What the rounded output gradient moves downstream: dact, the down weight gradient, and all that reads them.
_GRADIENT_ERROR_MAX = 0.08
# Tokens per rank of the transport check: the model step's, within the capacity its forward agreed on.
_TOKENS = BATCH * SEQ


class _Wire:
    """The payload dtypes the elastic backend hands DeepEP's dispatch, in call order."""

    def __init__(self, buffer_dispatch):
        self.payloads: list[tuple] = []
        self._dispatch = buffer_dispatch

    def method(self):
        def dispatch(buffer, x, *args, **kwargs):
            self.payloads.append(tuple(t.dtype for t in x) if isinstance(x, tuple) else (x.dtype,))
            return self._dispatch(buffer, x, *args, **kwargs)

        return dispatch


def _step(ctx, mxfp8_gradient: bool, reentrant: bool | None, overlapped: bool):
    """The second of two steps (the first warms the kernels): its loss, gradients, the dispatch payloads, the layers."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides=_WIDTHS).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    if reentrant is not None:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    ids, labels = random_token_batch(model.get_input_embeddings().num_embeddings, BATCH, SEQ, ctx.device, SEED)
    layers = named_ep_layers(model)
    wire = None
    overlap_tokens = 0 if overlapped else 1 << 30
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(ep_layer, "EP_CHECKPOINT_GRAPHS", False))
        stack.enter_context(mock.patch.object(ep_layer, "EP_SYNC_FREE_DISPATCH", False))
        stack.enter_context(mock.patch.object(ep_layer, "EP_OVERLAP_MIN_TOKENS", overlap_tokens))
        stack.enter_context(mock.patch.object(ep_dispatcher, "EP_OVERLAP_MIN_TOKENS", overlap_tokens))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_ENABLED", True))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_MXFP8", True))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_MXFP8_MIN_ROWS", 0))
        stack.enter_context(mock.patch.object(ep_dispatcher, "EP_MXFP8_DISPATCH", True))
        stack.enter_context(mock.patch.object(ep_dispatcher, "EP_MXFP8_DISPATCH_MIN_TOKENS", 0))
        stack.enter_context(mock.patch.object(ep_dispatcher, "EP_MXFP8_BACKWARD_DISPATCH", mxfp8_gradient))
        for recorded in (False, True):
            model.zero_grad(set_to_none=True)
            with contextlib.ExitStack() as recording:
                if recorded:
                    buffer_type = type(layers[0][1].dispatcher.backend.buffer)
                    wire = _Wire(buffer_type.dispatch)
                    recording.enter_context(mock.patch.object(buffer_type, "dispatch", wire.method()))
                loss = model(input_ids=ids, labels=labels).loss
                loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, wire, layers


def _transport_checks(ctx, layer) -> tuple[dict, dict]:
    """The gradient dispatch alone, over one MXFP8 forward dispatch's handle."""
    torch.manual_seed(SEED + ctx.rank)
    dispatcher, top_k = layer.dispatcher, layer.top_k
    backend = dispatcher.backend
    tokens = torch.randn(_TOKENS, dispatcher.hidden_dim, device=ctx.device, dtype=torch.bfloat16)
    experts = torch.stack([torch.randperm(dispatcher.num_experts)[:top_k] for _ in range(_TOKENS)]).to(ctx.device)
    weights = torch.rand(_TOKENS, top_k, device=ctx.device)
    dispatcher.agree_dispatch(_TOKENS, top_k)
    handle = backend.dispatch_forward(tokens, experts.to(deep_ep().topk_idx_t), weights, mxfp8=True)[3]
    # Rows over four orders of magnitude, so blocks take scales far apart.
    grad = torch.randn_like(tokens) * torch.logspace(-2, 2, _TOKENS, device=ctx.device, dtype=torch.bfloat16)[:, None]
    rounded = dequantize_rows(*quantize_rows(grad, packed=True))
    reference = backend.combine_backward(grad, handle)
    rounded_reference = backend.combine_backward(rounded, handle)
    received = backend.combine_backward(grad, handle, mxfp8=True)
    overlapped, wait = backend.combine_backward_overlapped(grad, handle, mxfp8=True)
    wait()
    error = fro_rel_err(received, reference)
    log(f"transport: {received.shape[0]} rows received, error against the bf16 dispatch {error:.3e}")
    checks = {
        "transport_rows_are_the_rounded_rows_dispatched": torch.equal(received, rounded_reference),
        "transport_overlapped_rows_are_the_same": torch.equal(overlapped, rounded_reference),
        "transport_rows_lie_at_the_wire_width": received.stride() == rounded_reference.stride(),
        "transport_rows_are_within_fp8": 0 < error <= _ROUNDED_ROWS_ERROR_MAX,
    }
    return checks, {"transport_error": error}


@gpu_test_main(exact_world_size=2, prefix="ep_mxfp8_backward_dispatch")
def run(ctx):
    enable_full_determinism(SEED)
    checks, metrics = {}, {}
    layers = None
    for label, reentrant, overlapped in (("plain", None, False), ("reentrant", True, False), ("overlap", True, True)):
        ref_loss, ref_grads, ref_wire, layers = _step(ctx, False, reentrant, overlapped)
        loss, grads, wire, _ = _step(ctx, True, reentrant, overlapped)
        count = len(layers)
        mxfp8 = (torch.float8_e4m3fn, torch.int32)
        # The head and the final norm take their gradients before any expert backward runs.
        before = {name for name in grads if "lm_head" in name or "norm_f" in name}
        errors = {name: fro_rel_err(grads[name], ref_grads[name]) for name in grads if name not in before}
        down = {name: errors[name] for name in errors if name.endswith("down_proj") and grads[name].dim() == 3}
        worst = max(errors.values(), default=0.0)
        log(
            f"{label}: {count} EP layers, MXFP8 payloads {sum(p == mxfp8 for p in wire.payloads)} vs "
            f"{sum(p == mxfp8 for p in ref_wire.payloads)}, loss {loss.item():.6f} vs {ref_loss.item():.6f}, "
            f"down bank error {max(down.values(), default=0.0):.3e}, worst gradient error {worst:.3e}"
        )
        checks[f"{label}_layers_run_mxfp8_experts"] = count > 0 and all(
            layer._quack_expert_mxfp8 for _, layer in layers
        )
        checks[f"{label}_each_gradient_dispatch_carries_mxfp8_rows"] = (
            sum(p == mxfp8 for p in wire.payloads) == 2 * count and len(wire.payloads) == 2 * count
        )
        checks[f"{label}_without_the_knob_the_gradient_dispatch_stays_bf16"] = (
            sum(p == mxfp8 for p in ref_wire.payloads) == count and len(ref_wire.payloads) == 2 * count
        )
        checks[f"{label}_the_loss_is_the_same"] = torch.equal(loss, ref_loss)
        checks[f"{label}_gradients_before_the_experts_are_the_same"] = bool(before) and all(
            torch.equal(grads[name], ref_grads[name]) for name in before
        )
        checks[f"{label}_the_down_banks_read_the_rounded_gradient"] = bool(down) and all(
            0 < error <= _GRADIENT_ERROR_MAX for error in down.values()
        )
        checks[f"{label}_every_gradient_is_within_fp8"] = (
            grads.keys() == ref_grads.keys() and worst <= _GRADIENT_ERROR_MAX
        )
        metrics[f"{label}_worst_gradient_error"] = worst
    transport_checks, transport_metrics = _transport_checks(ctx, layers[0][1])
    checks |= transport_checks
    metrics |= transport_metrics
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
