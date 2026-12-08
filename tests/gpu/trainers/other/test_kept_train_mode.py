#!/usr/bin/env python
"""transformers' per-step ``model.train()`` skipped where every module already trains, on CUDA: two training steps of
a tiny Nemotron-H give the same loss and gradients bit for bit as with the walk, and the skip reads nothing back from
the device. Also logs the walk's and the check's host time on a Lightning-deep model."""

import time

import torch

from halo.trainers.distributed_trainer import kept_train_mode
from tests.common.harness import cuda_syncs_are_errors, gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_BLOCKS
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Nemotron 3.5 Lightning's 52 blocks: Mamba, MoE (Expert), Attention.
LIGHTNING_LAYOUT = "MEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMEMAEMEMEMEME"


def _steps(skip: bool) -> tuple[list[float], list[torch.Tensor]]:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).cuda().train()
    ids = torch.randint(0, model.config.vocab_size, (1, 64), device="cuda")
    losses = []
    for _ in range(2):
        model.zero_grad(set_to_none=False)
        if skip:
            with cuda_syncs_are_errors(), kept_train_mode(model):
                assert "train" in vars(model), "premise: every module trains, so train() returns at once"
                model.train()
        else:
            model.train()
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        losses.append(loss.item())
    return losses, [param.grad.clone() for param in model.parameters() if param.grad is not None]


def check_the_skip_trains_bit_for_bit():
    walked, walked_grads = _steps(skip=False)
    skipped, skipped_grads = _steps(skip=True)
    assert walked == skipped, f"losses {walked} against {skipped}"
    assert all(torch.equal(a, b) for a, b in zip(walked_grads, skipped_grads, strict=True)), "a gradient moved"


def check_lightning_deep_walk_and_check_times():
    overrides = {"layers_block_type": [NEMOTRON_H_RELEASE_BLOCKS[b] for b in LIGHTNING_LAYOUT]}
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides=overrides).cuda().train()

    def skipped():
        with kept_train_mode(model):
            model.train()

    timed = {}
    for name, call in (("walk", model.train), ("check", skipped)):
        start = time.perf_counter()
        for _ in range(100):
            call()
        timed[name] = (time.perf_counter() - start) * 10
    log(f"{sum(1 for _ in model.modules())} modules: walk {timed['walk']:.3f} ms, check {timed['check']:.3f} ms")
    assert timed["check"] < timed["walk"], timed


@gpu_test_main(exact_world_size=1, prefix="test_kept_train_mode", partial_state=False)
def run(ctx) -> dict:
    torch.cuda.set_device(ctx.device)
    checks: dict[str, bool] = {}
    record_check(checks, "the_skip_trains_bit_for_bit", check_the_skip_trains_bit_for_bit)
    record_check(checks, "lightning_deep_walk_and_check_times", check_lightning_deep_walk_and_check_times)
    return {"checks": checks}


if __name__ == "__main__":
    run()
