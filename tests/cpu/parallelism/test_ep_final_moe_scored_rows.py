#!/usr/bin/env python
"""``HALO_EP_FINAL_MOE_SCORED_ROWS``: the EP layer of a model's last decoder block routes only the rows the fused loss
scores, as only the head reads that block's output. The loss, every gradient and the balancing load counts equal
routing every row, unchecked and under a reentrant recompute; the layer of an earlier block, a model carrying a
multi-token head, a forward returning hidden states and a family whose block mixes positions after its MoE route every
row."""

import functools

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.distributed.expert_parallel.moe_layer import layer as moe_layer
from halo.distributed.expert_parallel.moe_layer.layer import mark_final_moe_layer, named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import fill_release_scale_bias

SEQ = 16


def _torch_fused_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
    """``LigerForCausalLMLoss``'s contraction on any device: an ignored target's row gets a zero gradient."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _model(monkeypatch) -> NemotronHForCausalLM:
    torch.manual_seed(0)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).float()
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.2)
    fill_release_scale_bias(model)
    apply_ep_layers(model, single_process_ep_config())
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "nemotron_h" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model.train()


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, TINY_NEMOTRON_H_CONFIG["vocab_size"], (2, SEQ), generator=generator)
    labels = ids.clone()
    labels[0, :5] = -100
    labels[1, 3:9] = -100
    return ids, labels


def _routed_rows(layer) -> list[int]:
    """Records how many rows reach an expert at each dispatch of ``layer``."""
    seen: list[int] = []
    dispatch = layer.dispatcher.dispatch

    def spy(x, topk_idx, topk_weights, **kwargs):
        seen.append(int((topk_idx >= 0).any(1).sum()))
        return dispatch(x, topk_idx, topk_weights, **kwargs)

    layer.dispatcher.dispatch = spy
    return seen


def _train_step(model, recompute: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    ids, labels = _batch()
    if recompute:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        for block in model.model.layers:
            block._gradient_checkpointing_func = scoped_checkpoint_func(
                functools.partial(checkpoint, use_reentrant=True)
            )
    loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return loss.detach(), grads


def test_only_the_last_blocks_layer_is_marked(monkeypatch):
    model = _model(monkeypatch)
    layers = named_ep_layers(model)
    assert [layer._is_final_moe for _, layer in layers] == [False] * (len(layers) - 1) + [True]
    assert layers[-1][0].startswith(f"model.layers.{len(model.model.layers) - 1}.")


def test_an_earlier_blocks_last_layer_is_not_marked(monkeypatch):
    model = _model(monkeypatch)
    for _, layer in named_ep_layers(model):
        layer._is_final_moe = False
    model.model.layers.append(nn.Identity())
    assert mark_final_moe_layer(model) is None
    assert not any(layer._is_final_moe for _, layer in named_ep_layers(model))


@pytest.mark.parametrize("recompute", [False, True], ids=["unchecked", "recomputed"])
def test_routing_only_scored_rows_keeps_the_loss_and_every_gradient(monkeypatch, recompute):
    model = _model(monkeypatch)
    final = named_ep_layers(model)[-1][1]
    assert final.enable_bias_balancing()
    seen = _routed_rows(final)
    monkeypatch.setattr(moe_layer, "EP_FINAL_MOE_SCORED_ROWS", False)
    want_loss, want = _train_step(model, recompute)
    routed_all = seen[0]
    loads_all = final.expert_load_counter.clone()
    final.expert_load_counter = None
    seen.clear()

    monkeypatch.setattr(moe_layer, "EP_FINAL_MOE_SCORED_ROWS", True)
    got_loss, got = _train_step(model, recompute)
    _, labels = _batch()
    scored = int((labels[:, 1:] != -100).sum())
    assert routed_all == 2 * SEQ, "the knob off did not route every row"
    assert seen == [scored] * (2 if recompute else 1), "a pass of the final layer still routed the unscored rows"
    assert torch.equal(final.expert_load_counter, loads_all), "the balancing load counts changed"
    torch.testing.assert_close(got_loss, want_loss, rtol=0, atol=1e-6)
    assert got.keys() == want.keys()
    for name, gradient in got.items():
        torch.testing.assert_close(gradient, want[name], rtol=1e-5, atol=1e-6, msg=f"{name}'s gradient moved")


def test_an_mtp_head_or_returned_hidden_states_route_every_row(monkeypatch):
    model = _model(monkeypatch)
    final = named_ep_layers(model)[-1][1]
    seen = _routed_rows(final)
    monkeypatch.setattr(moe_layer, "EP_FINAL_MOE_SCORED_ROWS", True)
    ids, labels = _batch()
    scored = int((labels[:, 1:] != -100).sum())
    model(input_ids=ids, labels=labels, use_cache=False)
    assert seen[-1] == scored, "the plain forward did not route only the scored rows"
    model(input_ids=ids, labels=labels, use_cache=False, output_hidden_states=True)
    assert seen[-1] == 2 * SEQ, "a forward returning hidden states routed only the scored rows"
    monkeypatch.setattr(model.config, "output_hidden_states", True)
    model(input_ids=ids, labels=labels, use_cache=False)
    assert seen[-1] == 2 * SEQ, "a config returning hidden states routed only the scored rows"
    monkeypatch.setattr(model.config, "output_hidden_states", False)
    monkeypatch.setattr(cross_entropy, "find_mtp_head", lambda module: module)
    cross_entropy._carries_mtp_head.pop(model, None)
    model(input_ids=ids, labels=labels, use_cache=False)
    assert seen[-1] == 2 * SEQ, "a model carrying an MTP head routed only the scored rows"
    assert cross_entropy.get_scored_rows() is None, "the rows outlived the forward"


def test_a_family_not_declaring_its_block_row_local_is_not_marked(monkeypatch):
    model = _model(monkeypatch)
    final = named_ep_layers(model)[-1][1]
    final._is_final_moe = False
    monkeypatch.setattr(type(final), "_FINAL_BLOCK_ROW_LOCAL", False)
    assert mark_final_moe_layer(model) is None
    assert not final._is_final_moe


def test_scored_rows_follow_the_shifted_targets():
    labels = torch.tensor([[-100, 5, 6, -100], [7, -100, 8, 9]])
    want = torch.tensor([True, True, False, False, False, True, True, False])
    assert torch.equal(cross_entropy._resolve_scored_rows(labels, None, -100), want)
    shift = torch.tensor([[5, -100], [-100, 9]])
    assert torch.equal(cross_entropy._resolve_scored_rows(None, shift, -100), torch.tensor([True, False, False, True]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
