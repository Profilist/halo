"""FSDP2 shards something for every backbone shape. Zero ``fully_shard`` calls still set ``_fsdp_wrapped``,
suppressing the DDP fallback, so replicas diverge (``SentenceTransformer`` reaches this)."""

import math
from unittest.mock import patch

import pytest
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel

import halo.distributed.fsdp as fsdp
from halo.distributed.fsdp import IdentityParamSet
from halo.models.introspection.module_tree import DECODER_LAYER_LIST_ATTRS
from tests.common.nemotron_h import nemotron_h_lightning_config


class _ProbeConfig(PretrainedConfig):
    model_type = "fsdp_probe"


class _SentenceTransformerLike(nn.Sequential):
    """The shape that sharded nothing."""

    def __init__(self):
        super().__init__(nn.Linear(8, 8), nn.Linear(8, 8))


class _UnreachableLayerListDecoder(PreTrainedModel, GenerationMixin):
    """Spells its layer list ``.blocks``, invisible to the probe."""

    config_class = _ProbeConfig

    def __init__(self):
        super().__init__(_ProbeConfig())
        self.blocks = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])


class _BertLikeClassifier(PreTrainedModel):
    """``encoder.layer`` is out of reach by design."""

    config_class = _ProbeConfig

    def __init__(self):
        super().__init__(_ProbeConfig())
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([nn.Linear(8, 8)])
        self.classifier = nn.Linear(8, 2)


class _PipelineStageLike(nn.Module):
    """Mirrors ``can_generate`` but is no ``PreTrainedModel``; its slice may hold no layer."""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(8, 8)

    def can_generate(self) -> bool:
        return True


class _Gpt2Like(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])


class _CausalLmLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])


def _shard_calls(
    model, *, forward_tokens: int = 0, ignored_params: IdentityParamSet | None = None, moe_layers: tuple = ()
):
    calls = []
    with (
        patch.object(fsdp, "fully_shard", side_effect=lambda mod, **kw: calls.append(mod)),
        patch.object(fsdp, "_install_unit_hooks"),
    ):
        count = fsdp.apply_fsdp2_per_layer(
            model,
            dp_mesh=None,
            mp_policy=MixedPrecisionPolicy(),
            reshard_after_forward=False,
            ignored_params=ignored_params or IdentityParamSet(),
            forward_tokens=forward_tokens,
            moe_layers=moe_layers,
        )
    return count, calls


@pytest.mark.parametrize(
    "factory,label",
    [
        (_SentenceTransformerLike, "SentenceTransformer-like (no layer list)"),
        (_Gpt2Like, "GPT-2-like (.h)"),
        (_CausalLmLike, "CausalLM-like (.layers)"),
        (_BertLikeClassifier, "BERT-family classification backbone"),
        (_PipelineStageLike, "PP stage holding no decoder layer"),
    ],
)
def test_every_backbone_shape_gets_at_least_one_shard_group(factory, label):
    count, calls = _shard_calls(factory())
    assert count >= 1, f"{label}: sharded nothing — replicas would never sync gradients"
    assert len(calls) == count, f"{label}: reported {count} groups but issued {len(calls)} fully_shard calls"


def test_layer_list_backbones_shard_in_layer_units_not_monolithically():
    """One root group all-gathers the whole model."""
    for factory, attr in ((_CausalLmLike, ".layers"), (_Gpt2Like, ".h")):
        model = factory()
        count, calls = _shard_calls(model)
        layer_list = getattr(model, "model", None) or model.transformer
        layers = getattr(layer_list, "layers", None)
        if layers is None:
            layers = layer_list.h
        units = math.ceil(len(layers) / fsdp.layers_per_shard_group(reshard_after_forward=False))
        assert count == units + 2, f"{attr}: expected {units} layer unit(s) + backbone + root, got {count}"
        wrapped = [module for call in calls for module in (call if isinstance(call, list) else [call])]
        for layer in layers:
            assert any(module is layer for module in wrapped), f"{attr}: decoder layer never sharded in a unit"


class _ShortForwardDecoder(nn.Module):
    """Twenty-four 1 MiB fp32 layers, each beside a 4 MiB block the wrap leaves out (an EP expert bank's role)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(nn.Linear(512, 512, bias=False) for _ in range(24))
        for layer in self.model.layers:
            layer.experts = nn.Linear(1024, 1024, bias=False)


@pytest.mark.parametrize(
    "forward_tokens,unit_bytes,uniform,ramped",
    [
        # The byte cap binds; ramped, the first units take 1, 2 and 4 layers.
        (fsdp.SHORT_FORWARD_TOKENS, 4 * 2**20, [4] * 6, [1, 2, 4, 4, 4, 4, 4, 1]),
        (1, 4 * 2**20, [4] * 6, [1, 2, 4, 4, 4, 4, 4, 1]),
        (1, 2**40, [6] * 4, [1, 2, 4, 6, 6, 5]),  # the minimum unit count binds
        # A long or undeclared forward keeps the default width, which no ramp narrows.
        (fsdp.SHORT_FORWARD_TOKENS + 1, 4 * 2**20, [2] * 12, [2] * 12),
        (0, 4 * 2**20, [2] * 12, [2] * 12),
    ],
)
@pytest.mark.parametrize("ramp", [False, True], ids=["uniform", "ramped"])
def test_short_forwards_shard_in_wider_units(monkeypatch, forward_tokens, unit_bytes, uniform, ramped, ramp):
    monkeypatch.setattr(fsdp, "SHORT_FORWARD_UNIT_BYTES", unit_bytes)
    monkeypatch.setattr(fsdp, "SHORT_FORWARD_UNIT_RAMP", ramp)
    expected = ramped if ramp else uniform
    model = _ShortForwardDecoder()
    experts = IdentityParamSet(layer.experts.weight for layer in model.model.layers)
    count, calls = _shard_calls(model, forward_tokens=forward_tokens, ignored_params=experts)
    units = [len(call) if isinstance(call, list) else 1 for call in calls[:-2]]
    assert units == expected, f"forward of {forward_tokens} tokens: units {units}, expected {expected}"
    assert count == len(expected) + 2


def test_unit_sizing_rule():
    mib = 2**20
    assert fsdp.layers_per_shard_group(True, 1, mib, 52) == 1
    assert fsdp.layers_per_shard_group(False) == fsdp.LAYERS_PER_UNIT
    # Nemotron 3.5 Lightning under EP: 52 layers, the largest (Mamba) 77 MB of bf16 parameters.
    assert fsdp.layers_per_shard_group(False, fsdp.SHORT_FORWARD_TOKENS, 77 * 10**6, 52) == 13
    # Its 8192x1 forward takes them too, the next length does not.
    assert fsdp.layers_per_shard_group(False, 8192, 77 * 10**6, 52) == 13
    assert fsdp.layers_per_shard_group(False, 8193, 77 * 10**6, 52) == fsdp.LAYERS_PER_UNIT
    # A layer over the budget keeps the ZeRO-2 default rather than a unit of one.
    assert fsdp.layers_per_shard_group(False, 1, 2 * fsdp.SHORT_FORWARD_UNIT_BYTES, 52) == fsdp.LAYERS_PER_UNIT


def test_the_short_forward_units_turn_off(monkeypatch):
    """``HALO_FSDP_SHORT_FORWARD_UNITS=0``: a short forward keeps the ZeRO-2 default, as a long one does."""
    monkeypatch.setattr(fsdp, "SHORT_FORWARD_UNITS", False)
    assert fsdp.layers_per_shard_group(False, fsdp.SHORT_FORWARD_TOKENS, 77 * 10**6, 52) == fsdp.LAYERS_PER_UNIT
    assert fsdp.layers_per_shard_group(True, 1, 2**20, 52) == 1


def _moe_units(moe: list[bool], width: int) -> list[list[int]]:
    layers = [nn.Linear(2, 2) for _ in moe]
    return fsdp._layer_units(layers, [[] for _ in layers], [IdentityParamSet() for _ in layers], width, None, moe)


@pytest.mark.parametrize(
    "moe,width,expected",
    [
        # Nemotron-H's tiny pattern (Mamba, MoE, attention, MoE, Mamba, MoE): a unit opens at each MoE block.
        ([False, True, False, True, False, True], 2, [[0], [1, 2], [3, 4], [5]]),
        # Wider units end one short instead of on an MoE block; the trunk's last unit may still end on one.
        ([False, True, False, True, False, True], 3, [[0, 1, 2], [3, 4], [5]]),
        # An all-MoE model groups as before: no unit could end on another kind of layer.
        ([True, True, True, True], 2, [[0, 1], [2, 3]]),
        # One layer per unit (ZeRO-3) is unchanged.
        ([False, True, False, True], 1, [[0], [1], [2], [3]]),
    ],
)
def test_no_unit_ends_on_an_moe_block_it_could_end_before(moe, width, expected):
    assert _moe_units(moe, width) == expected
    plain = fsdp._layer_units(
        [nn.Linear(2, 2) for _ in moe], [[] for _ in moe], [IdentityParamSet() for _ in moe], width
    )
    assert plain == [list(range(i, min(i + width, len(moe)))) for i in range(0, len(moe), width)]


def test_lightning_short_forward_units_widen_from_one_layer():
    """Lightning's 52 layers at its short-forward width of 13: the first unit's gather is all the forward waits for and
    its reduce-scatter all the step ends on, so it holds one layer, and each later unit at most twice the layers
    before it, an MoE block still never closing a unit it could open."""
    moe = [kind == "moe" for kind in nemotron_h_lightning_config()["layers_block_type"]]
    layers = [nn.Linear(2, 2) for _ in moe]
    units = fsdp._layer_units(layers, [[] for _ in layers], [IdentityParamSet() for _ in layers], 13, None, moe, True)
    assert [unit[0] for unit in units] == [0, 1, 3, 6, 13, 26, 38, 51]
    assert [len(unit) for unit in units] == [1, 2, 3, 7, 13, 12, 13, 1]
    assert sum(units, []) == list(range(len(moe)))
    assert fsdp._layer_units(layers, [[] for _ in layers], [IdentityParamSet() for _ in layers], 13, None, moe) == [
        list(range(0, 13)),
        list(range(13, 26)),
        list(range(26, 38)),
        list(range(38, 51)),
        [51],
    ]


class _HybridMoEDecoder(nn.Module):
    """Six layers in Nemotron-H's tiny pattern; the MoE blocks' ``mixer`` stands in for the EP layer."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(nn.Module() for _ in range(6))
        for layer in self.model.layers:
            layer.mixer = nn.Linear(8, 8, bias=False)
        self.moe = tuple(self.model.layers[index].mixer for index in (1, 3, 5))


@pytest.mark.parametrize("on,expected", [(True, [1, 2, 2, 1]), (False, [2, 2, 2])])
def test_the_wrap_groups_by_moe_blocks_under_its_knob(monkeypatch, on, expected):
    """``HALO_FSDP_MOE_UNITS=0`` keeps the plain grouping."""
    monkeypatch.setattr(fsdp, "MOE_UNITS", on)
    model = _HybridMoEDecoder()
    _, calls = _shard_calls(model, moe_layers=model.moe)
    assert [len(call) if isinstance(call, list) else 1 for call in calls[:-2]] == expected


def test_a_model_with_no_layers_shards_its_root():
    """Anti-vacuity: pins which module the fallback shards."""
    model = _SentenceTransformerLike()
    _, calls = _shard_calls(model)
    assert calls == [model], f"expected the root itself to be the shard group, got {calls}"


def test_a_decoder_whose_layer_list_is_unreachable_is_refused():
    """The message names the class and probed attributes, since the fix is adding this spelling to
    ``DECODER_LAYER_LIST_ATTRS``."""
    model = _UnreachableLayerListDecoder()
    with pytest.raises(RuntimeError) as excinfo:
        _shard_calls(model)
    message = str(excinfo.value)
    assert "_UnreachableLayerListDecoder" in message
    assert "DECODER_LAYER_LIST_ATTRS" in message
    for attr in DECODER_LAYER_LIST_ATTRS:
        assert repr(attr) in message or attr in message


def test_the_refusal_fires_before_anything_is_wrapped():
    """No fully_shard call may have run."""
    calls = []
    with patch.object(fsdp, "fully_shard", side_effect=lambda mod, **kw: calls.append(mod)):
        with pytest.raises(RuntimeError):
            fsdp.apply_fsdp2_per_layer(
                _UnreachableLayerListDecoder(),
                dp_mesh=None,
                mp_policy=MixedPrecisionPolicy(),
                reshard_after_forward=False,
                ignored_params=IdentityParamSet(),
            )
    assert calls == [], f"wrapped {len(calls)} module(s) before refusing"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
