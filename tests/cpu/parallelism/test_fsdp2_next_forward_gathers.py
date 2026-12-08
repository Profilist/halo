#!/usr/bin/env python
"""``install_next_forward_gathers`` (``HALO_FSDP_OPT_OVERLAP``) on two gloo ranks: each optimizer step steps the
parameters of every group the root gathers first, leaves each group's all-gather in flight, and the next forward
consumes them, training the same bits as a twin without it; parameters FSDP2 leaves out step after the gathered ones.
A gloo all-gather reads its shards as it is issued, so a gather issued before its parameters' update would train on
stale weights here."""

import copy

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from transformers import Qwen3Config, Qwen3ForCausalLM

import halo.distributed.fsdp as fsdp
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, install_next_forward_gathers
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_CONFIG

WORLD = 2
STEPS = 3
POLICY = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)


def _models() -> tuple[Qwen3ForCausalLM, Qwen3ForCausalLM]:
    """Twins, each sharded per layer with ZeRO-2 and the root's forward prefetch, the last layer's MLP left out of
    FSDP2 as an EP layer's experts are."""
    torch.manual_seed(0)
    config = Qwen3Config(**{**TINY_QWEN3_CONFIG, "num_hidden_layers": 3})
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).train()
    twin = copy.deepcopy(model)
    mesh = init_device_mesh("cpu", (WORLD,))
    for m in (model, twin):
        left_out = IdentityParamSet(m.model.layers[-1].mlp.parameters())
        apply_fsdp2_per_layer(m, mesh, POLICY, False, left_out, layers_per_unit=1)
    return model, twin


def _optimizer(model) -> AdamWBF16:
    named = list(model.named_parameters())
    groups = [{"params": [p for _, p in named], "param_names": [n for n, _ in named], "weight_decay": 0.01}]
    return AdamWBF16(groups, lr=1e-2)


def _batch(step: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(step)
    ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (1, 24), generator=generator)
    return {"input_ids": ids, "labels": ids.clone()}


def _in_flight(groups) -> list[bool]:
    return [group._all_gather_result is not None for group in groups]


def _gathers_worker(rank: int) -> None:
    fsdp.OPT_OVERLAP = True
    model, twin = _models()
    optimizer, twin_optimizer = _optimizer(model), _optimizer(twin)
    active = [True]
    groups = fsdp._next_forward_groups(model)
    assert groups and fsdp._next_forward_groups(twin), "premise: the root prefetches its groups"
    assert install_next_forward_gathers(model, optimizer, lambda: active[0]) == len(groups)
    assert install_next_forward_gathers(model, optimizer, lambda: active[0]) == 0, "a second install hooked again"
    gathered = {id(param.sharded_param) for group in groups for param in group.fsdp_params}
    left_out = {id(p) for p in model.model.layers[-1].mlp.parameters()}
    assert gathered.isdisjoint(left_out) and gathered | left_out == {id(p) for p in model.parameters()}

    order: list[int] = []
    eager_step = adamw_bf16._eager_adam_bf16_step

    def recorded(p, *args, **kwargs):
        order.append(id(p))
        return eager_step(p, *args, **kwargs)

    adamw_bf16._eager_adam_bf16_step = recorded
    try:
        for step in range(STEPS):
            batch = _batch(step)
            loss, twin_loss = model(**batch).loss, twin(**batch).loss
            assert not any(_in_flight(groups)), "the forward left a gather unconsumed"
            assert torch.equal(loss, twin_loss), f"step {step}: the forward read other weights than the twin's"
            loss.backward()
            twin_loss.backward()
            order.clear()
            optimizer.step()
            twin_optimizer.step()
            stepped = order[: len(order) // 2]
            assert set(stepped[: len(gathered)]) == gathered and set(stepped[len(gathered) :]) == left_out
            assert all(_in_flight(groups)), "the step left a group's next gather unissued"
            optimizer.zero_grad()
            twin_optimizer.zero_grad()
    finally:
        adamw_bf16._eager_adam_bf16_step = eager_step
    # A state-dict call drops the gathers in flight, and the next forward gathers afresh.
    fsdp.reshard_fsdp2_modules(model)
    assert not any(_in_flight(groups)), "a gather outlived the reshard a state-dict call takes first"
    batch = _batch(STEPS)
    assert torch.equal(model(**batch).loss, twin(**batch).loss)
    fsdp.reshard_fsdp2_modules(model)
    fsdp.reshard_fsdp2_modules(twin)
    for (name, p), q in zip(model.named_parameters(), twin.parameters(), strict=True):
        full = p.full_tensor() if hasattr(p, "full_tensor") else p
        assert torch.equal(full, q.full_tensor() if hasattr(q, "full_tensor") else q), name

    # A step the trainer marks inactive (a zero-LR state restore) issues nothing.
    active[0] = False
    model(**_batch(0)).loss.backward()
    optimizer.step()
    assert not any(_in_flight(groups))
    dist.barrier()


def test_gathers_start_under_the_step_and_train_the_twins_bits():
    run_gloo_ranks(_gathers_worker, WORLD)


def test_off_installs_nothing(monkeypatch):
    monkeypatch.setattr(fsdp, "OPT_OVERLAP", False)
    optimizer = AdamWBF16([{"params": [torch.nn.Parameter(torch.zeros(4))], "param_names": ["p"]}])
    assert install_next_forward_gathers(torch.nn.Linear(4, 4), optimizer, lambda: True) == 0
    assert optimizer._lead is None and not optimizer._optimizer_step_post_hooks


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
