#!/usr/bin/env python
"""An EP layer's compute beside DeepEP: the expert weight gradients wait for the dispatch's backward and run while its
combine transfers, and the shared expert runs under the combine on the current stream, its backward between the start
of the output gradient's dispatch and the wait for it (or, with ``HALO_EP_SHARED_UNDER_COMBINE`` off, on its side
stream, built after the routed output in a reentrant recompute). The loss and every gradient match the same step with
the overlaps off bit for bit, without checkpointing and under a reentrant one. ``--quack`` forces Nemotron-H's experts
onto the quack expert FFN at any receive size.

The negative control queues the weight gradients and never accumulates them, which the gradient check must catch.
"""

import argparse
import contextlib
from unittest import mock

import torch
from transformers.trainer_utils import enable_full_determinism

from halo.distributed.expert_parallel.deepep import backends, dispatcher
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels import deferred_weight_grads, grouped_mm, moe_expert_ffn
from halo.models.gradient_checkpointing import active_recompute_scope, enable_scoped_gradient_checkpointing
from tests.common.ep_reference import random_token_batch
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SEED = 42
BATCH, SEQ = 2, 128


class _Trace:
    """What the step did: weight gradients deferred, combines started asynchronously, per pass the order of the shared
    expert and the dispatch with the stream each ran on, whether every layer latched the quack expert FFN, and how many
    expert weights train."""

    def __init__(self):
        self.deferred = 0
        self.async_combines = 0
        self.forward_combines_under = 0
        self.events: list[tuple[str, str, bool]] = []
        # The backward's order: the overlapped dispatch starts, the shared expert's backward ends, the waits.
        self.backward: list[str] = []
        self.quack = False
        self.expert_weights = 0

    def defer(self, *args, **kwargs):
        queued = deferred_weight_grads.defer_weight_grad(*args, **kwargs)
        self.deferred += queued
        return queued

    def wrap_combine(self, original):
        def dispatch_backward(backend, grad_recv_x, grad_recv_topk_weights, handle, under=None):
            self.async_combines += under is not None
            return original(backend, grad_recv_x, grad_recv_topk_weights, handle, under=under)

        return dispatch_backward

    def wrap_forward_under(self, original):
        def combine_forward_under(backend, *args, **kwargs):
            self.forward_combines_under += 1
            return original(backend, *args, **kwargs)

        return combine_forward_under

    def wrap_logged(self, name: str, original):
        def logged(*args, **kwargs):
            self.backward.append(name)
            return original(*args, **kwargs)

        return logged

    def wrap_wait(self, original):
        def finish(pending):
            if pending.wait is not None:  # the backward-end callback finds it done
                self.backward.append("wait")
            return original(pending)

        return finish

    def wrap(self, name: str, original):
        def traced(*args, **kwargs):
            scope = active_recompute_scope()
            side = torch.cuda.current_stream() != torch.cuda.default_stream()
            self.events.append((name, "recompute" if scope is not None and scope.is_recompute else "first", side))
            return original(*args, **kwargs)

        return traced


def _step(
    ctx, family: str, checkpointing: bool | None, *, overlap: bool, under_combine: bool = True, control: bool = False
):
    """``checkpointing``: None runs without, else it is ``use_reentrant``. The first step warms the kernels; the second
    is the one traced and returned."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size).ep_config())
    if checkpointing is not None:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": checkpointing})
    model.train()
    ids, labels = random_token_batch(model.get_input_embeddings().num_embeddings, BATCH, SEQ, ctx.device, SEED)
    trace = _Trace()
    layer_cls = type(named_ep_layers(model)[0][1])
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(ep_layer, "_SHARED_OVERLAP", None if overlap else False))
        stack.enter_context(mock.patch.object(ep_layer, "_SHARED_UNDER_COMBINE", under_combine))
        stack.enter_context(mock.patch.object(ep_layer, "EP_OVERLAP_MIN_TOKENS", 0))
        # The host-synced dispatch the overlaps run on from 8,192 tokens, eager: these rows are below the graphs' budget.
        stack.enter_context(mock.patch.object(ep_layer, "EP_SYNC_FREE_DISPATCH", False))
        stack.enter_context(mock.patch.object(dispatcher, "EP_WGRAD_OVERLAP", overlap))
        stack.enter_context(mock.patch.object(dispatcher, "EP_OVERLAP_MIN_TOKENS", 0))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_ENABLED", ARGS.quack))
        stack.enter_context(mock.patch.object(compute, "EXPERT_FFN_MIN_ROWS_PER_GROUP", 0))
        if control:
            stack.enter_context(mock.patch.object(deferred_weight_grads, "_accumulate", lambda weight, gradient: None))
        for traced in (False, True):
            model.zero_grad(set_to_none=True)
            with contextlib.ExitStack() as tracing:
                if traced:
                    for module in (grouped_mm, moe_expert_ffn):
                        tracing.enter_context(mock.patch.object(module, "defer_weight_grad", trace.defer))
                    elastic = backends._ElasticBackend
                    tracing.enter_context(
                        mock.patch.object(elastic, "dispatch_backward", trace.wrap_combine(elastic.dispatch_backward))
                    )
                    tracing.enter_context(
                        mock.patch.object(
                            elastic, "combine_forward_under", trace.wrap_forward_under(elastic.combine_forward_under)
                        )
                    )
                    tracing.enter_context(
                        mock.patch.object(
                            elastic,
                            "combine_backward_overlapped",
                            trace.wrap_logged("start", elastic.combine_backward_overlapped),
                        )
                    )
                    tracing.enter_context(
                        mock.patch.object(
                            dispatcher._PendingTransfer,
                            "finish",
                            trace.wrap_wait(dispatcher._PendingTransfer.finish),
                        )
                    )
                    for _, ep in named_ep_layers(model):
                        shared_module = getattr(ep, ep._shared_expert_attr, None)
                        if shared_module is not None:
                            handle = shared_module.register_full_backward_hook(
                                lambda *_: trace.backward.append("shared")
                            )
                            tracing.callback(handle.remove)
                    tracing.enter_context(
                        mock.patch.object(
                            layer_cls, "_shared_expert_output", trace.wrap("shared", layer_cls._shared_expert_output)
                        )
                    )
                    tracing.enter_context(
                        mock.patch.object(
                            dispatcher.DeepEPDispatcher,
                            "dispatch",
                            trace.wrap("dispatch", dispatcher.DeepEPDispatcher.dispatch),
                        )
                    )
                loss = model(input_ids=ids, labels=labels).loss
                loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    trace.quack = all(ep._quack_expert_ffn for _, ep in named_ep_layers(model))
    trace.expert_weights = sum(
        param.requires_grad for _, ep in named_ep_layers(model) for _, param in ep.expert_named_params()
    )
    return loss.detach(), grads, trace, len(named_ep_layers(model))


def _differing(grads: dict, reference: dict) -> list[str]:
    if grads.keys() != reference.keys():
        return sorted(grads.keys() ^ reference.keys())
    return [name for name, ref in reference.items() if not torch.equal(grads[name], ref)]


def _order(trace: _Trace, phase: str) -> list[str]:
    return [name for name, pass_, _ in trace.events if pass_ == phase]


parser = argparse.ArgumentParser()
parser.add_argument("--family", choices=sorted(TINY_MOE_FAMILIES), default="nemotron_h")
parser.add_argument("--quack", action="store_true", help="the quack expert FFN at every receive size")
ARGS = parser.parse_args()


@gpu_test_main(exact_world_size=2, prefix="ep_overlap_schedule")
def run(ctx):
    enable_full_determinism(SEED)
    checks, metrics = {}, {}
    for label, checkpointing, under_combine in (
        ("plain", None, True),
        ("reentrant", True, True),
        ("plain_side", None, False),
        ("reentrant_side", True, False),
    ):
        ref_loss, ref_grads, _, layers = _step(ctx, ARGS.family, checkpointing, overlap=False)
        loss, grads, trace, _ = _step(ctx, ARGS.family, checkpointing, overlap=True, under_combine=under_combine)
        differing = _differing(grads, ref_grads)
        log(
            f"{ARGS.family} {label}: {layers} EP layers, {trace.deferred} weight gradients deferred, "
            f"{trace.async_combines} combines async, {trace.forward_combines_under} forward combines under compute, "
            f"loss {loss.item():.6f} vs {ref_loss.item():.6f}, {len(differing)} gradients differ {differing[:4]}, "
            f"order first {_order(trace, 'first')[:4]} recompute {_order(trace, 'recompute')[:4]}, "
            f"backward {trace.backward[:6]}"
        )
        checks[f"{label}_has_ep_layers"] = layers > 0
        if ARGS.quack:
            checks[f"{label}_runs_the_quack_expert_ffn"] = trace.quack
        checks[f"{label}_defers_every_expert_weight_gradient"] = trace.deferred == trace.expert_weights > 0
        checks[f"{label}_combines_every_layer_async"] = trace.async_combines == layers
        checks[f"{label}_loss_matches_bitwise"] = torch.equal(loss, ref_loss)
        checks[f"{label}_grads_match_bitwise"] = not differing
        shared = [side for name, _, side in trace.events if name == "shared"]
        if shared and under_combine:
            checks[f"{label}_shared_expert_runs_on_the_current_stream"] = not any(shared)
            checks[f"{label}_shared_expert_runs_after_each_dispatch"] = (
                _order(trace, "first") == ["dispatch", "shared"] * layers
            )
            checks[f"{label}_forward_combines_run_under_the_shared_expert"] = trace.forward_combines_under == layers
            # Per layer, last first: the gradient's dispatch starts, the shared expert's backward ends, then the wait.
            checks[f"{label}_shared_backward_runs_under_each_gradient_dispatch"] = (
                trace.backward == ["start", "shared", "wait"] * layers
            )
            if checkpointing:
                checks[f"{label}_recompute_builds_the_shared_expert_after_the_routed_experts"] = (
                    _order(trace, "recompute") == ["dispatch", "shared"] * layers
                )
        elif shared:
            checks[f"{label}_shared_expert_runs_on_the_side_stream"] = all(shared)
            checks[f"{label}_shared_expert_launches_before_each_dispatch"] = (
                _order(trace, "first") == ["shared", "dispatch"] * layers
            )
            if checkpointing:
                checks[f"{label}_recompute_builds_the_shared_expert_last"] = (
                    _order(trace, "recompute") == ["dispatch", "shared"] * layers
                )
        metrics[f"{label}_deferred"] = trace.deferred
    ref_loss, ref_grads, _, _ = _step(ctx, ARGS.family, True, overlap=False)
    _, grads, trace, _ = _step(ctx, ARGS.family, True, overlap=True, control=True)
    differing = _differing(grads, ref_grads)
    log(f"{ARGS.family} control: {trace.deferred} deferred, {len(differing)} gradients differ")
    checks["control_without_accumulation_fails_the_gradient_check"] = bool(differing)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
