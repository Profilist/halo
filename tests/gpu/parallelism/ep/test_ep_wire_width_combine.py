#!/usr/bin/env python
"""Nemotron-H's EP layers on the quack expert FFN, whose combine gather writes its rows at DeepEP's padded wire width:
every tensor the wire carries, the loss and every gradient bit for bit the same as with the expert rows padded by a pass
of their own (HALO_EP_GATHER_AT_WIRE_WIDTH off), without checkpointing and under a reentrant one, and the expert side's
two pad passes per layer gone. The tiny model's hidden width pads on the wire."""

import contextlib
from unittest import mock

import torch
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.expert_parallel.deepep import backends
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH, SEQ = 2, 128


class _Wire:
    """Every tensor the elastic backend hands DeepEP, in call order, and the pad passes it ran."""

    def __init__(self):
        self.tensors: list[torch.Tensor] = []
        self.pads = 0
        self._pad, self._pad_rows = backends._ElasticBackend._pad, backends.pad_rows

    def patches(self) -> list:
        def pad(backend, t):
            out = self._pad(backend, t)
            self.tensors.append(out.detach().clone())
            return out

        def pad_rows(t, padded):
            self.pads += 1
            return self._pad_rows(t, padded)

        return [
            mock.patch.object(backends._ElasticBackend, "_pad", pad),
            mock.patch.object(backends, "pad_rows", pad_rows),
        ]


def _step(ctx, at_wire_width: bool, reentrant: bool | None):
    """The second of two steps (the first warms the kernels): its loss, gradients, wire and the layers' quack latch."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    if reentrant is not None:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    ids, labels = random_token_batch(model.get_input_embeddings().num_embeddings, BATCH, SEQ, ctx.device, SEED)
    wire = _Wire()
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(ep_layer, "EP_CHECKPOINT_GRAPHS", False))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_ENABLED", True))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_MIN_ROWS_PER_GROUP", 0))
        stack.enter_context(mock.patch.object(compute, "EP_GATHER_AT_WIRE_WIDTH", at_wire_width))
        for recorded in (False, True):
            model.zero_grad(set_to_none=True)
            with contextlib.ExitStack() as recording:
                if recorded:
                    for patch in wire.patches():
                        recording.enter_context(patch)
                loss = model(input_ids=ids, labels=labels).loss
                loss.backward()
    layers = named_ep_layers(model)
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    quack = all(layer._quack_expert_ffn for _, layer in layers)
    padded = all(layer.dispatcher.wire_width > layer.dispatcher.hidden_dim for _, layer in layers)
    return loss.detach(), grads, wire, len(layers), quack and padded


@gpu_test_main(exact_world_size=2, prefix="ep_wire_width_combine")
def run(ctx):
    enable_full_determinism(SEED)
    checks, metrics = {}, {}
    for label, reentrant in (("plain", None), ("reentrant", True)):
        ref_loss, ref_grads, ref_wire, layers, _ = _step(ctx, False, reentrant)
        loss, grads, wire, _, applies = _step(ctx, True, reentrant)
        same_grads = grads.keys() == ref_grads.keys() and all(torch.equal(grads[k], ref_grads[k]) for k in grads)
        same_wire = len(wire.tensors) == len(ref_wire.tensors) and all(
            torch.equal(a, b) for a, b in zip(wire.tensors, ref_wire.tensors, strict=True)
        )
        log(
            f"{label}: {layers} EP layers, wire tensors {len(wire.tensors)} vs {len(ref_wire.tensors)}, pad passes "
            f"{wire.pads} vs {ref_wire.pads}, loss {loss.item():.6f} vs {ref_loss.item():.6f}"
        )
        checks[f"{label}_layers_take_the_quack_ffn_on_a_padded_wire"] = layers > 0 and applies
        checks[f"{label}_the_wire_carries_the_same_bits"] = same_wire and len(wire.tensors) > 0
        checks[f"{label}_the_loss_is_the_same"] = torch.equal(loss, ref_loss)
        checks[f"{label}_every_gradient_is_the_same"] = same_grads
        # Each layer's combine and its dispatch's backward take the expert rows as they lie.
        checks[f"{label}_two_pad_passes_per_layer_fewer"] = ref_wire.pads - wire.pads == 2 * layers
        metrics[f"{label}_pad_passes"] = [ref_wire.pads, wire.pads]
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
