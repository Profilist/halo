#!/usr/bin/env python
"""Nemotron-H's EP layers on the MXFP8 expert FFN, their tokens dispatched as MXFP8 rows (HALO_EP_MXFP8_DISPATCH): each
layer's forward dispatch carries e4m3 rows with packed scales instead of bf16 rows (the output gradient's dispatch stays
bf16: HALO_EP_MXFP8_BACKWARD_DISPATCH is held off here, test_ep_mxfp8_backward_dispatch covers it on), and since the up
projection quantizes the received rows alike either way, the loss and every gradient but the up projection's weight
(whose GEMM reads the rounded rows) are the same bits as with a bf16 dispatch, without checkpointing and under a
reentrant one. The up weight's gradient stays within fp8's error of the bf16 dispatch's. Widths are multiples of 128,
as the MXFP8 path quantizes in atoms of 128."""

import contextlib
from unittest import mock

import torch
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH, SEQ = 2, 128
# Lightning's layout (no latent projection: the experts and the dispatch see the hidden width) at widths in MX blocks.
_WIDTHS = {
    "hidden_size": 256,
    "moe_intermediate_size": 128,
    "moe_shared_expert_intermediate_size": 128,
    "moe_latent_size": None,
}
# The up weight's gradient reads e4m3-rounded rows under the MXFP8 dispatch: ~3% per element, ~1% on the whole.
_UP_WGRAD_ERROR_MAX = 0.05


class _Wire:
    """The payload dtypes the elastic backend hands DeepEP's dispatch, in call order."""

    def __init__(self, buffer_dispatch):
        self.payloads: list[tuple] = []
        self._dispatch = buffer_dispatch

    def method(self):
        """A stand-in for the buffer class's ``dispatch`` that records each payload and calls the stock one."""

        def dispatch(buffer, x, *args, **kwargs):
            self.payloads.append(tuple(t.dtype for t in x) if isinstance(x, tuple) else (x.dtype,))
            return self._dispatch(buffer, x, *args, **kwargs)

        return dispatch


def _step(ctx, mxfp8_dispatch: bool, reentrant: bool | None):
    """The second of two steps (the first warms the kernels): its loss, gradients and the dispatch payloads."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides=_WIDTHS).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    if reentrant is not None:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    ids, labels = random_token_batch(model.get_input_embeddings().num_embeddings, BATCH, SEQ, ctx.device, SEED)
    layers = named_ep_layers(model)
    wire = None
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(ep_layer, "EP_CHECKPOINT_GRAPHS", False))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_ENABLED", True))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_MXFP8", True))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_MXFP8_MIN_ROWS", 0))
        stack.enter_context(mock.patch.object(ep_dispatcher, "EP_MXFP8_DISPATCH", mxfp8_dispatch))
        stack.enter_context(mock.patch.object(ep_dispatcher, "EP_MXFP8_DISPATCH_MIN_TOKENS", 0))
        # On by default, it would send the output gradient as MXFP8 rows too, rounding every expert gradient.
        stack.enter_context(mock.patch.object(ep_dispatcher, "EP_MXFP8_BACKWARD_DISPATCH", False))
        # The sync-free path never takes MXFP8 rows; keep these tokens on the host-counted one.
        stack.enter_context(mock.patch.object(ep_layer, "EP_SYNC_FREE_DISPATCH", False))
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
    mxfp8_experts = all(layer._quack_expert_mxfp8 for _, layer in layers)
    return loss.detach(), grads, wire, len(layers), mxfp8_experts


@gpu_test_main(exact_world_size=2, prefix="ep_mxfp8_dispatch")
def run(ctx):
    enable_full_determinism(SEED)
    checks, metrics = {}, {}
    for label, reentrant in (("plain", None), ("reentrant", True)):
        ref_loss, ref_grads, ref_wire, layers, mxfp8_experts = _step(ctx, False, reentrant)
        loss, grads, wire, _, _ = _step(ctx, True, reentrant)
        # The routed experts' up banks, [E, H, M]; the shared expert's up_proj.weight is 2-D.
        up = {name for name, grad in grads.items() if name.endswith("up_proj") and grad.dim() == 3}
        same = [k for k in grads if k not in up and torch.equal(grads[k], ref_grads[k])]
        up_errors = {k: fro_rel_err(grads[k], ref_grads[k]) for k in up}
        log(
            f"{label}: {layers} EP layers, payloads {sorted({str(p) for p in wire.payloads})} vs "
            f"{sorted({str(p) for p in ref_wire.payloads})}, "
            f"loss {loss.item():.6f} vs {ref_loss.item():.6f}, up wgrad errors {max(up_errors.values(), default=0):.3e}"
        )
        checks[f"{label}_layers_run_mxfp8_experts"] = layers > 0 and mxfp8_experts
        # Each layer's forward dispatch carries MXFP8 rows; the output gradient's dispatch (the combine's backward)
        # stays bf16, as on the bf16 arm.
        mxfp8_rows = sum(p == (torch.float8_e4m3fn, torch.int32) for p in wire.payloads)
        checks[f"{label}_each_forward_dispatch_carries_mxfp8_rows"] = mxfp8_rows == layers and all(
            p in ((torch.float8_e4m3fn, torch.int32), (torch.bfloat16,)) for p in wire.payloads
        )
        checks[f"{label}_the_gradient_dispatch_stays_bf16"] = len(wire.payloads) - mxfp8_rows == layers
        checks[f"{label}_the_bf16_dispatch_carries_bf16"] = all(p == (torch.bfloat16,) for p in ref_wire.payloads)
        checks[f"{label}_the_loss_is_the_same"] = torch.equal(loss, ref_loss)
        checks[f"{label}_every_other_gradient_is_the_same"] = grads.keys() == ref_grads.keys() and len(same) == len(
            grads
        ) - len(up)
        checks[f"{label}_the_up_weight_gradient_is_within_fp8"] = bool(up) and all(
            0 < e <= _UP_WGRAD_ERROR_MAX for e in up_errors.values()
        )
        metrics[f"{label}_up_wgrad_error"] = max(up_errors.values(), default=0.0)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
