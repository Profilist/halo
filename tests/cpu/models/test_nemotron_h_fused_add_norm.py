#!/usr/bin/env python
"""``HALO_FUSED_ADD_NORM`` on a tiny Nemotron-H stack on the CPU: each block hands its output sum unwritten to the next
block's norm, which writes it, and the step's logits and every gradient stay bit for bit the plain stack's, with no
checkpoint, every layer under the scoped reentrant checkpoint, or some unchecked. A next block that cannot fuse writes
the sum first; graphs, a hook reading the output and the last block keep the plain sum; a sum reaching another tensor
raises. The kernels are torch stand-ins with the kernels' contract (the CPU has none), so this pins the hand-off."""

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.models import residual_handoff
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing, output_sum
from tests.common.models import TINY_NEMOTRON_H_CONFIG

_LENGTH = 24
_SEED = 7


def _norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The residual norm's contract: the norm in fp32 rounded once, and ``x`` itself as the residual."""
    normed = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)
    return normed, x


@pytest.fixture
def kernels(monkeypatch):
    """CPU stand-ins for the kernels, the block norm from a few tokens, and graphs off; the fused norm's calls."""
    apply_nemotron_h_patches()
    fused = []

    def add_norm(x, terms, weight, eps):
        fused.append(len(terms))
        residual_handoff.write_sum(x, terms)
        return _norm(x, weight, eps)

    def supports_add(terms, weight=None):
        return len(terms) in (2, 3) and all(t.dtype == torch.bfloat16 for t in terms)

    monkeypatch.setattr(nemotron_h, "_RESIDUAL_NORM_MIN_TOKENS", 8)
    monkeypatch.setattr(nemotron_h, "supports_residual_rms_norm", lambda x, w: x.dtype == w.dtype == torch.bfloat16)
    monkeypatch.setattr(nemotron_h, "residual_rms_norm", _norm)
    monkeypatch.setattr(nemotron_h, "add_residual_rms_norm", add_norm)
    monkeypatch.setattr(nemotron_h, "supports_add_residual_rms_norm", supports_add)
    monkeypatch.setattr(residual_handoff, "supports_add_residual_rms_norm", supports_add)
    monkeypatch.setenv("HALO_NEMOTRON_H_BLOCK_NORM", "1")
    monkeypatch.setenv("HALO_CHECKPOINT_GRAPH_TOKENS", "0")
    monkeypatch.setenv("HALO_UNCHECKED_GRAPH_TOKENS", "0")
    return fused


def _model(checkpointed: str) -> NemotronHForCausalLM:
    torch.manual_seed(_SEED)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).to(torch.bfloat16).train()
    model.config._attn_implementation = "eager"
    if checkpointed == "unscoped":
        # transformers' own reentrant checkpoint, with no recompute scope (no EP layer): the recompute must still
        # hand nothing over.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    elif checkpointed != "none":
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    if checkpointed == "some":
        for block in model.model.layers[1::2]:
            block.gradient_checkpointing = False
    return model


def _step(model: NemotronHForCausalLM, monkeypatch, knob: str) -> list[torch.Tensor]:
    monkeypatch.setenv("HALO_FUSED_ADD_NORM", knob)
    ids = torch.randint(
        0, TINY_NEMOTRON_H_CONFIG["vocab_size"], (2, _LENGTH), generator=torch.Generator().manual_seed(0)
    )
    model.zero_grad(set_to_none=True)
    output = model(input_ids=ids, labels=ids, use_cache=False)
    output.loss.backward()
    assert not residual_handoff._pending, "a handed-over sum was left unwritten"
    return [output.logits.detach()] + [p.grad for p in model.parameters()]


def _same(ours: list[torch.Tensor], plain: list[torch.Tensor]) -> bool:
    return all((a is None and b is None) or torch.equal(a, b) for a, b in zip(ours, plain, strict=True))


@pytest.mark.parametrize("checkpointed", ["none", "every", "some", "unscoped"])
def test_the_handed_over_sums_keep_every_bit(kernels, monkeypatch, checkpointed):
    plain = _step(_model(checkpointed), monkeypatch, "0")
    assert kernels == []
    ours = _step(_model(checkpointed), monkeypatch, "1")
    # Every block but the last passes its sum on, once a step: a reentrant recompute, scoped or not, passes nothing.
    assert kernels == [2] * (len(TINY_NEMOTRON_H_CONFIG["layers_block_type"]) - 1)
    assert _same(ours, plain)


def test_a_next_block_that_cannot_fuse_writes_the_sum(kernels, monkeypatch):
    plain = _step(_model("some"), monkeypatch, "0")
    monkeypatch.setattr(nemotron_h, "supports_add_residual_rms_norm", lambda terms, weight: False)
    written = []
    real = residual_handoff.write_sum
    monkeypatch.setattr(nemotron_h, "write_sum", lambda out, terms: written.append(1) or real(out, terms))
    ours = _step(_model("some"), monkeypatch, "1")
    assert kernels == [] and len(written) == len(TINY_NEMOTRON_H_CONFIG["layers_block_type"]) - 1
    assert _same(ours, plain)


@pytest.mark.parametrize("blocker", ["graphs", "hook"])
def test_graphs_or_a_hook_reading_the_output_keep_the_plain_sum(kernels, monkeypatch, blocker):
    model = _model("every")
    plain = _step(_model("every"), monkeypatch, "0")
    if blocker == "graphs":
        monkeypatch.setattr(nemotron_h, "may_replay_graphs", lambda layer, tokens: True)
    else:
        for block in model.model.layers:
            block.register_forward_hook(lambda module, args, output: None)
    ours = _step(model, monkeypatch, "1")
    assert kernels == []
    assert _same(ours, plain)


def _terms(strided: bool) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(_SEED)
    first, third = (torch.randn(5, 16, generator=generator).to(torch.bfloat16) for _ in range(2))
    second = torch.randn(5, 24, generator=generator).to(torch.bfloat16)[:, :16] if strided else torch.randn_like(first)
    return first, second, third


@pytest.mark.parametrize("count", [2, 3])
def test_a_written_sum_has_output_sums_bits(kernels, count):
    """The EP MoE block's three-term sum (a row-strided routed view among them) hands over as the two-term one does."""
    terms = _terms(strided=True)[:count]
    residual_handoff.hand_over(terms[0])
    unwritten = output_sum(*terms)
    assert residual_handoff.take_unwritten_sum(unwritten, first_block=False) is not None
    residual_handoff.write_sum(unwritten, terms)
    assert torch.equal(unwritten, output_sum(*terms))


def test_only_the_named_residual_hands_over(kernels):
    first, second, third = _terms(strided=False)
    residual_handoff.hand_over(first)
    inner = output_sum(second, third)
    handed = output_sum(first, inner)
    after = output_sum(first, second)
    assert list(residual_handoff._pending) == [handed.data_ptr()]
    assert torch.equal(inner, second + third) and torch.equal(after, first + second)
    residual_handoff._pending.clear()


def test_a_sum_reaching_another_tensor_raises(kernels):
    first, second, _ = _terms(strided=False)
    for first_block in (False, True):
        residual_handoff.hand_over(first)
        unwritten = output_sum(first, second)
        if first_block:
            assert residual_handoff.take_unwritten_sum(unwritten.clone(), first_block=True) is None
        else:
            with pytest.raises(RuntimeError, match="read it unwritten"):
                residual_handoff.take_unwritten_sum(unwritten.clone(), first_block=False)
        assert not residual_handoff._pending
        assert torch.equal(unwritten, first + second), "the leftover sum was not written"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
