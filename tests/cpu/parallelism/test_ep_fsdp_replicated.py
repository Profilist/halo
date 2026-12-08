"""``HALO_EP_FSDP_REPLICATED``: where one EP group's in-backward hooks would average the router and the replicated
parameters, FSDP2 shards and reduces them instead. The trainer leaves them in the shard groups and the experts out;
the layer drops their hooks and takes none again (PEFT's re-attach included); its CUDA graphs read in place only what
FSDP2 leaves out. The gate refuses expert TP, expert adapters, an fp32 router, a shared expert on a side stream and
the knob off."""

import contextlib
from types import SimpleNamespace

import pytest

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer import layer as ep_layer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.parallelism import stubbed_process_groups
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


@contextlib.contextmanager
def _hooked_model():
    """A tiny MoE model whose EP layers hook their router and replicated parameters (one group, two ranks)."""
    with stubbed_process_groups(2, 0):
        config = EPConfig(
            ep_size=1, expert_tp_size=2, stage_world_size=2, nvlink_domain_size=2, experts_fsdp_managed=False
        )
        model = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"])
        apply_ep_layers(model, config)
        yield model, [layer for _, layer in named_ep_layers(model)]


def _ids(params) -> set[int]:
    return {id(p) for p in params}


def test_the_trainer_shards_the_replicated_parameters_and_leaves_the_experts_out():
    with _hooked_model() as (model, layers):
        trainer = SimpleNamespace(
            model=model, parallelism_config=SimpleNamespace(experts_fsdp_managed=False), _ep_layers=lambda: layers
        )
        trainer._dtype_excluded_params = list
        whole = _ids(DistributedTrainerMixin._fsdp_excluded_params(trainer))
        trainer._replicated_ep_params_in_fsdp = True
        sharded = _ids(DistributedTrainerMixin._fsdp_excluded_params(trainer))
    replicated = {id(p) for layer in layers for _, p in layer.named_dp_averaged_params()}
    experts = {id(p) for layer in layers for _, p in layer.expert_named_params()}
    assert replicated and experts <= sharded and not replicated & sharded
    assert whole == sharded | replicated


def test_an_adopting_layer_drops_its_hooks_and_takes_none_again():
    with _hooked_model() as (_, layers):
        assert all(layer._grad_sync_hooks for layer in layers)
        for layer in layers:
            layer.adopt_fsdp_replicated_sync()
            assert not layer._grad_sync_hooks
            assert layer.reattach_dp_average_grad_hooks() == 0 and not layer._grad_sync_hooks


def test_its_graphs_read_in_place_only_what_fsdp_leaves_out(monkeypatch):
    with _hooked_model() as (_, layers):
        layer = layers[0]
        monkeypatch.setattr(layer, "_dispatch_stays_on_device", lambda: True)
        replicated = {id(p) for _, p in layer.named_dp_averaged_params()}
        assert replicated <= layer.collective_graph_hooks().pinned
        layer.adopt_fsdp_replicated_sync()
        pinned = layer.collective_graph_hooks().pinned
    assert pinned and not replicated & pinned
    assert pinned == {id(p) for p in layer.parameters()} - replicated


def _gated(**changes) -> bool:
    cfg = {
        "uses_backward_grad_hooks": True,
        "expert_tp_size": 1,
        "expert_lora": False,
        "fp32_router": False,
    }
    cfg.update(changes)
    return ep_layer.EPMoELayerBase.supports_fsdp_replicated_sync(SimpleNamespace(ep_config=SimpleNamespace(**cfg)))


@pytest.mark.parametrize(
    ("changes", "knobs", "supported"),
    [
        ({}, {}, True),
        ({"uses_backward_grad_hooks": False}, {}, False),
        ({"expert_tp_size": 2}, {}, False),
        ({"expert_lora": True}, {}, False),
        ({"fp32_router": True}, {}, False),
        ({}, {"_SHARED_UNDER_COMBINE": False}, False),
        ({}, {"_SHARED_UNDER_COMBINE": False, "_SHARED_OVERLAP": False}, True),
        ({}, {"EP_FSDP_REPLICATED": False}, False),
    ],
    ids=[
        "one-group",
        "deferred",
        "expert-tp",
        "expert-lora",
        "fp32-router",
        "side-stream",
        "overlap-off",
        "knob-off",
    ],
)
def test_the_gate(monkeypatch, changes, knobs, supported):
    for name, value in knobs.items():
        monkeypatch.setattr(ep_layer, name, value)
    assert _gated(**changes) is supported


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
