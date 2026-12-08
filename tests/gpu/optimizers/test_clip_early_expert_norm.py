#!/usr/bin/env python
"""``HALO_EP_CLIP_EARLY_EXPERT_NORM`` on one GPU under real FSDP2: the EP clip's expert squared norm is summed on a side
stream from a final callback queued ahead of FSDP2's root callback, so it finishes while the default stream still
waits inside that callback (here on a 20 ms kernel standing in for the last reduce-scatters), and it equals the
clip's own sum bit for bit. With the knob off nothing is summed early.

Usage:
    torchrun --nproc_per_node=1 tests/gpu/optimizers/test_clip_early_expert_norm.py
"""

from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, local_grad_norm_sq
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

# About 20 ms of a B200's clock, far longer than the expert sum.
DELAY_CYCLES = 40_000_000
# Lightning's per-rank expert banks of four MoE layers: 16 experts' up and down projections each.
BANKS = [(16, 2688, 1856), (16, 1856, 2688)] * 4


class _Model(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.block = nn.Linear(2688, 2688, device=device)
        self.banks = nn.ParameterList(
            nn.Parameter(torch.randn(shape, device=device).mul_(1e-2).bfloat16()) for shape in BANKS
        )

    def forward(self, x):
        h = self.block(x).bfloat16()
        for up, down in zip(self.banks[::2], self.banks[1::2], strict=True):
            h = h + torch.einsum("ti,eio,eoj->tj", h, up, down) / 16
        logits = h.float()
        return {"loss": logits.square().mean(), "logits": logits}


class _Clip(GradientClippingMixin):
    def __init__(self, model):
        self.model = model
        self.accelerator = SimpleNamespace(sync_gradients=True)
        self.args = SimpleNamespace(max_grad_norm=1.0)
        self._ep_config = SimpleNamespace(runs_post_backward_sweep=True, sweep_reduces_across_replicas=False)

    def _ep_layers(self):
        return [self.model]

    def _get_sharded_expert_param_ids(self):
        return {id(p) for p in self.model.banks}

    def _top_level_model(self):
        return self.model


def _step(ctx, early: bool):
    """The early sum (or None), the expert gradients, when the early sum and the default stream's wait ended (ms from
    the backward's start), and whether the sum existed as FSDP2's root callback began."""
    torch.manual_seed(0)
    model = _Model(ctx.device)
    mesh = init_device_mesh("cuda", (1,))
    fully_shard(model.block, mesh=mesh)
    fully_shard(model, mesh=mesh, ignored_params=set(model.banks))
    clip = _Clip(model)
    with mock.patch.object(grad_clipping, "EP_CLIP_EARLY_EXPERT_NORM", early):
        clip._install_ep_clip()
    start, early_done, waited = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    summed = clip._sum_expert_squares_early

    def timed_sum():
        # Marked on the side stream right after the sum is enqueued, so it times the sum, not the host.
        summed()
        early_done.record(clip._early_expert_norm[2])

    clip._sum_expert_squares_early = timed_sum
    seen = []
    real_callback = FSDPState._root_post_backward_final_callback
    slow = torch.cuda.Stream()

    def waiting_callback(state):
        seen.append("_early_expert_norm" in clip.__dict__)
        slow.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(slow):
            torch.cuda._sleep(DELAY_CYCLES)
        torch.cuda.current_stream().wait_stream(slow)
        real_callback(state)

    x = torch.randn(4096, 2688, device=ctx.device)
    with mock.patch.object(FSDPState, "_root_post_backward_final_callback", waiting_callback):
        loss = model(x)["loss"]
        start.record()
        loss.backward()
    waited.record()
    result = clip.__dict__.get("_early_expert_norm")
    torch.cuda.synchronize()
    grads = [p.grad for p in model.banks]
    early_ms = start.elapsed_time(early_done) if result is not None else None
    return result, grads, clip, early_ms, start.elapsed_time(waited), seen


@gpu_test_main(exact_world_size=1, prefix="clip_early_expert_norm")
def run(ctx):
    _step(ctx, early=True)  # compiles the kernels, whose host time would otherwise set both clocks
    result, grads, clip, early_ms, waited_ms, seen = _step(ctx, early=True)
    reference = local_grad_norm_sq(grads, device=ctx.device)
    log(f"early sum done at {early_ms:.2f} ms, the default stream past FSDP2's callback at {waited_ms:.2f} ms")
    checks = {
        "summed_early": result is not None,
        "queued_ahead_of_fsdp_root_callback": seen == [True],
        "finished_while_the_default_stream_waited": early_ms is not None and early_ms + 5 < waited_ms,
        "matches_the_clips_sum_bit_for_bit": result is not None and torch.equal(result[0], reference),
        "the_clip_takes_it": result is not None and clip._take_early_expert_norm_sq(grads, 8) is result[0],
    }
    off, _, _, _, _, seen_off = _step(ctx, early=False)
    checks["off_sums_nothing_early"] = off is None and seen_off == [False]
    return {"checks": checks, "metrics": {"early_ms": early_ms, "waited_ms": waited_ms}}


if __name__ == "__main__":
    run()
