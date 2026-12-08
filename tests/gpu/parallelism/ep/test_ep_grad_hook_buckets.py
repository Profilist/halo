#!/usr/bin/env python
"""The EP router and shared-expert gradient hooks packed into flat buckets (``HALO_GRAD_HOOK_BUCKETS``): under a
reentrant checkpoint, whose nested backwards each fire one layer's hooks, every gradient and the loss match one reduce
per gradient bit for bit, with at most one all-reduce per layer, and inside ``deferred_grad_reductions`` (the trainer's step)
with one per bucket across the layers, finished as the context exits. With the shared expert on its side stream, whose
hooks then fire there, or under the combine, whose backward hooks fire while the output gradient's dispatch transfers,
and buckets small enough to start and finish inside the backward, they still match. Under fp32 reduces, the fused
Triton take and the write-back that divides in the same pass (``HALO_GRAD_HOOK_FUSED``) match torch's casting copy,
divide and add bit for bit. Where a layer's end leaves room in a bucket, the first step starts it at the next hook,
which does not fit, and a step that takes the gradients as the one before it did starts it at the last hook that fits.
bf16 buckets (fp32 reduces off) never take the fused kernels. One bucket by hand: a bf16 one and an untouched fp32 one
hold their averages, and a gradient a later microbatch accumulates into after its fused take holds that plus its
average, not the average alone.

The negative control never adds a bucket's average back, which the gradient check must catch.
"""

import argparse
import contextlib
from unittest import mock

import torch
import torch.distributed as dist
from transformers.trainer_utils import enable_full_determinism

from halo.distributed import grad_reduce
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


# About 20 ms of a B200's clock: far longer than a reduce, so work queued behind it on a side stream that nothing waits
# for lands after the gradients are read.
DELAY_CYCLES = 40_000_000


def _step(
    ctx,
    family: str,
    *,
    buckets: bool,
    deferred: bool,
    side_stream: bool = False,
    under_combine: bool = False,
    cap_bytes=None,
    control=False,
    delay_side_stream=False,
    fp32=False,
    fused=True,
    steps=2,
):
    """The loss, every gradient, and the sizes of the all-reduces the backward's hooks ran, on the last of ``steps``
    (the first warms the kernels). ``side_stream`` forces the shared expert onto its stream, ``under_combine`` under the
    combine; ``cap_bytes`` sizes the
    buckets; ``delay_side_stream`` queues a long kernel on any stream but the default one before each hook's take."""
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).to(ctx.device, torch.bfloat16)
    apply_ep_layers(model, ParallelismConfig(ep_size=ctx.world_size, fp32_grad_reduce=fp32).ep_config())
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    ids, labels = random_token_batch(model.get_input_embeddings().num_embeddings, BATCH, SEQ, ctx.device, SEED)
    reduces: list[int] = []
    real_dist = grad_reduce.dist

    class _CountingDist:
        """``torch.distributed`` as the gradient reduces see it, with their all-reduces counted."""

        def __getattr__(self, name):
            return getattr(real_dist, name)

        def all_reduce(self, tensor, *args, **kwargs):
            reduces.append(tensor.numel())
            return real_dist.all_reduce(tensor, *args, **kwargs)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(grad_reduce, "GRAD_HOOK_BUCKETS", buckets))
        stack.enter_context(mock.patch.object(grad_reduce, "GRAD_HOOK_FUSED", fused))
        stack.enter_context(mock.patch.object(grad_reduce, "take_into", counted(grad_reduce.take_into)))
        stack.enter_context(mock.patch.object(grad_reduce, "write_back", counted_write_back(grad_reduce.write_back)))
        stack.enter_context(
            mock.patch.object(ep_layer, "_SHARED_OVERLAP", True if side_stream or under_combine else None)
        )
        stack.enter_context(mock.patch.object(ep_layer, "_SHARED_UNDER_COMBINE", under_combine))
        if cap_bytes is not None:
            stack.enter_context(mock.patch.object(grad_reduce, "BUCKET_MAX_BYTES", cap_bytes))
            stack.enter_context(mock.patch.object(grad_reduce, "_last_window_takes", {}))
        if control:
            stack.enter_context(mock.patch.object(grad_reduce._HookBucket, "finish", lambda self: self.work.wait()))
        if delay_side_stream:
            take = grad_reduce._HookBucket.take

            def delayed_take(bucket, grad):
                if torch.cuda.current_stream() != torch.cuda.default_stream():
                    torch.cuda._sleep(DELAY_CYCLES)
                return take(bucket, grad)

            stack.enter_context(mock.patch.object(grad_reduce._HookBucket, "take", delayed_take))
        stack.enter_context(
            mock.patch.object(grad_reduce._HookBucket, "start", recorded(grad_reduce._HookBucket.start))
        )
        stack.enter_context(mock.patch.object(grad_reduce, "_take_into_bucket", late(grad_reduce._take_into_bucket)))
        _late_starts.clear()
        for _ in range(steps):
            model.zero_grad(set_to_none=True)
            reduces.clear()
            _started.clear()
            _late_starts.append([])
            with contextlib.ExitStack() as step:
                step.enter_context(mock.patch.object(grad_reduce, "dist", _CountingDist()))
                if deferred:
                    step.enter_context(grad_reduce.deferred_grad_reductions())
                loss = model(input_ids=ids, labels=labels).loss
                loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, list(reduces), len(named_ep_layers(model))


_fused_takes = []
_fused_write_backs = []
# Buckets started inside the backward, and per step those started at a hook whose gradient they did not take.
_started = []
_late_starts = []


def recorded(start):
    def wrapper(bucket):
        _started.append(bucket)
        return start(bucket)

    return wrapper


def late(take_into_bucket):
    def wrapper(grad, *args):
        before = len(_started)
        take_into_bucket(grad, *args)
        _late_starts[-1].extend(bucket.used for bucket in _started[before:] if bucket.grads[-1][0] is not grad)

    return wrapper


def counted(take_into):
    def wrapper(grad, slot):
        _fused_takes.append(grad.numel())
        return take_into(grad, slot)

    return wrapper


def counted_write_back(write_back):
    def wrapper(part, grad, divisor):
        _fused_write_backs.append(divisor)
        return write_back(part, grad, divisor)

    return wrapper


def _bucket_add_backs(ctx) -> dict[str, bool]:
    """Each gradient 1.0 on every rank, so its average is 1.0; the accumulated one takes 0.5 after its take."""
    found = {}
    for dtype, accumulated in ((torch.bfloat16, False), (torch.float32, False), (torch.float32, True)):
        _fused_takes.clear()
        _fused_write_backs.clear()
        grad = torch.ones(4096, device=ctx.device, dtype=torch.bfloat16)
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(grad_reduce, "GRAD_HOOK_FUSED", True))
            stack.enter_context(mock.patch.object(grad_reduce, "take_into", counted(grad_reduce.take_into)))
            stack.enter_context(
                mock.patch.object(grad_reduce, "write_back", counted_write_back(grad_reduce.write_back))
            )
            key = (None, dist.ReduceOp.SUM, float(ctx.world_size), dtype, ctx.device)
            bucket = grad_reduce._HookBucket(key, grad.numel())
            bucket.take(grad)
            if accumulated:
                grad.add_(0.5)
            bucket.start()
            bucket.finish()
        torch.cuda.synchronize()
        name = str(dtype).removeprefix("torch.") + ("_accumulated" if accumulated else "")
        fp32 = dtype == torch.float32
        found[f"bucket_{name}_holds_its_values"] = torch.equal(
            grad, torch.full_like(grad, 1.5 if accumulated else 1.0)
        )
        found[f"bucket_{name}_fuses_only_where_it_may"] = bool(_fused_takes) == fp32 and bool(_fused_write_backs) == (
            fp32 and not accumulated
        )
    return found


def _differing(grads: dict, reference: dict) -> list[str]:
    if grads.keys() != reference.keys():
        return sorted(grads.keys() ^ reference.keys())
    return [name for name, ref in reference.items() if not torch.equal(grads[name], ref)]


parser = argparse.ArgumentParser()
parser.add_argument("--family", choices=sorted(TINY_MOE_FAMILIES), default="nemotron_h")
ARGS = parser.parse_args()


@gpu_test_main(exact_world_size=2, prefix="ep_grad_hook_buckets")
def run(ctx):
    enable_full_determinism(SEED)
    checks, metrics = {}, {}
    ref_loss, ref_grads, per_gradient, layers = _step(ctx, ARGS.family, buckets=False, deferred=False)
    checks["has_ep_layers"] = layers > 0
    checks["hooks_reduce_per_gradient"] = len(per_gradient) >= layers
    checks.update(_bucket_add_backs(ctx))
    _fused_takes.clear()
    _fused_write_backs.clear()
    for label, deferred in (("per_layer", False), ("deferred", True)):
        loss, grads, reduces, _ = _step(ctx, ARGS.family, buckets=True, deferred=deferred)
        differing = _differing(grads, ref_grads)
        log(
            f"{ARGS.family} {label}: {len(reduces)} all-reduces of {sum(reduces)} elements against {len(per_gradient)} "
            f"of {sum(per_gradient)}, loss {loss.item():.6f} vs {ref_loss.item():.6f}, {len(differing)} gradients "
            f"differ {differing[:4]}"
        )
        checks[f"{label}_reduces_the_same_elements"] = sum(reduces) == sum(per_gradient)
        checks[f"{label}_loss_matches_bitwise"] = torch.equal(loss, ref_loss)
        checks[f"{label}_grads_match_bitwise"] = not differing
        metrics[f"{label}_all_reduces"] = len(reduces)
    metrics["per_gradient_all_reduces"] = len(per_gradient)
    checks["bf16_buckets_never_take_the_fused_kernels"] = not _fused_takes and not _fused_write_backs
    # At most one per layer: a block whose hooks fire in the outer backward shares the next nested backward's bucket.
    checks["per_layer_at_most_one_all_reduce_per_layer"] = metrics["per_layer_all_reduces"] <= layers
    checks["deferred_one_all_reduce_per_bucket"] = metrics["deferred_all_reduces"] < layers
    # The shared expert's hooks on its side stream fill the buckets the router's fill on the main one, and buckets of
    # at most half the hooked bytes (a quarter under fp32 reduces) start, and finish, inside the backward.
    side_loss, side_grads, _, _ = _step(ctx, ARGS.family, buckets=False, deferred=False, side_stream=True)
    cap = sum(per_gradient)  # every hooked gradient's elements: a quarter of their fp32 bytes
    loss, grads, reduces, _ = _step(ctx, ARGS.family, buckets=True, deferred=True, side_stream=True, cap_bytes=cap)
    differing = _differing(grads, side_grads)
    log(f"{ARGS.family} side stream, small buckets: {len(reduces)} all-reduces, {len(differing)} gradients differ")
    checks["side_stream_small_buckets_start_inside_the_backward"] = len(reduces) > 1
    checks["side_stream_small_buckets_loss_matches_bitwise"] = torch.equal(loss, side_loss)
    checks["side_stream_small_buckets_grads_match_bitwise"] = not differing
    # The same with a long kernel ahead of each side-stream take: the reduce waits for it, and the add-back lands on the
    # default stream, where the gradients are read.
    loss, grads, _, _ = _step(
        ctx, ARGS.family, buckets=True, deferred=True, side_stream=True, cap_bytes=cap, delay_side_stream=True
    )
    differing = _differing(grads, side_grads)
    log(f"{ARGS.family} side stream delayed: {len(differing)} gradients differ")
    checks["side_stream_delayed_loss_matches_bitwise"] = torch.equal(loss, side_loss)
    checks["side_stream_delayed_grads_match_bitwise"] = not differing
    # Under the combine the shared expert's hooks fire on the default stream while the gradient's dispatch transfers.
    loss, grads, reduces, _ = _step(ctx, ARGS.family, buckets=True, deferred=True, under_combine=True, cap_bytes=cap)
    differing = _differing(grads, side_grads)
    log(
        f"{ARGS.family} under the combine, small buckets: {len(reduces)} all-reduces, {len(differing)} gradients differ"
    )
    checks["under_combine_small_buckets_start_inside_the_backward"] = len(reduces) > 1
    checks["under_combine_small_buckets_loss_matches_bitwise"] = torch.equal(loss, side_loss)
    checks["under_combine_small_buckets_grads_match_bitwise"] = not differing
    # Buckets of a layer and a half: the first step waits for the next hook to start one, and the last, which takes
    # the gradients in the order the one before it did, does not. A graphed block captures on the second step, and its
    # replay may accumulate them in another order than its eager first step.
    loss, grads, reduces, _ = _step(
        ctx, ARGS.family, buckets=True, deferred=True, cap_bytes=3 * cap // layers, steps=3
    )
    differing = _differing(grads, ref_grads)
    log(f"{ARGS.family} layer-and-a-half buckets: {len(reduces)} all-reduces, late starts {_late_starts}")
    checks["first_step_starts_a_bucket_at_the_hook_after"] = bool(_late_starts[0])
    checks["last_step_starts_each_bucket_at_its_last_hook"] = len(reduces) > 1 and not _late_starts[-1]
    checks["layer_end_starts_loss_matches_bitwise"] = torch.equal(loss, ref_loss)
    checks["layer_end_starts_grads_match_bitwise"] = not differing
    # fp32 reduces: the fused take and add-back, and torch's, each against one fp32 reduce per gradient.
    fp32_loss, fp32_grads, _, _ = _step(ctx, ARGS.family, buckets=False, deferred=False, fp32=True)
    for fused in (True, False):
        _fused_takes.clear()
        _fused_write_backs.clear()
        loss, grads, _, _ = _step(ctx, ARGS.family, buckets=True, deferred=True, fp32=True, fused=fused)
        differing = _differing(grads, fp32_grads)
        log(f"{ARGS.family} fp32 buckets, fused={fused}: {len(_fused_takes)} fused takes, {len(differing)} differ")
        checks[f"fp32_fused_{fused}_takes_its_path"] = bool(_fused_takes) == fused
        # The divide moves into the write-back only where the hooks divide, as EP's do.
        checks[f"fp32_fused_{fused}_writes_back_dividing"] = (
            bool(_fused_write_backs) and all(d is not None for d in _fused_write_backs)
        ) == fused
        checks[f"fp32_fused_{fused}_loss_matches_bitwise"] = torch.equal(loss, fp32_loss)
        checks[f"fp32_fused_{fused}_grads_match_bitwise"] = not differing
    _, grads, _, _ = _step(ctx, ARGS.family, buckets=True, deferred=True, control=True)
    differing = _differing(grads, ref_grads)
    log(f"{ARGS.family} control: {len(differing)} gradients differ")
    checks["control_without_the_add_back_fails_the_gradient_check"] = bool(differing)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
