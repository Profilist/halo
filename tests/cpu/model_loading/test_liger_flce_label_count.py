#!/usr/bin/env python
"""The label count the labelled-rows fused loss compacts and divides by reaches it from the causal-LM forward, which
starts it before the backbone runs, on the SFT trainer's own path (``DistributedSFTTrainer.compute_loss``), so the loss
reads no count off the device (``halo/model_loading/liger/cross_entropy.py``). The cross-entropy kernel is Triton-only,
so torch computes its contract here."""

from types import SimpleNamespace

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.models import TINY_NEMOTRON_H_CONFIG

# A granule below the row count, so the loss compacts the labelled rows as it does at Lightning's widths.
GRANULE = 4


class _TorchCrossEntropyKernel:
    """Liger's cross-entropy kernel as the labelled-rows forward launches it: each row's loss and token accuracy, and
    the logits' gradient written over them, zero on an unlabelled row."""

    def __getitem__(self, grid):
        def launch(*, X_ptr, Y_ptr, loss_ptr, token_accuracy_ptr, ignore_index, reduction, n_non_ignore, **meta):
            logits = X_ptr.float()
            labelled = Y_ptr != ignore_index
            picked = torch.where(labelled, Y_ptr, 0)
            loss = (torch.logsumexp(logits, -1) - logits.gather(1, picked[:, None]).squeeze(1)) * labelled
            grad = torch.softmax(logits, -1)
            grad[torch.arange(grid[0]), picked] -= 1.0
            grad = grad * labelled[:, None]
            if reduction == "mean":
                loss, grad = loss / n_non_ignore, grad / n_non_ignore
            loss_ptr.copy_(loss)
            if meta["RETURN_TOKEN_ACCURACY"]:
                token_accuracy_ptr.copy_(((logits.argmax(-1) == Y_ptr) & labelled).float())
            if meta["HAS_GRADIENTS"]:
                X_ptr.copy_(grad)

        return launch


def _host_read(*_args, **_kwargs):
    raise AssertionError("the labelled-rows forward read a tensor back to the host")


@pytest.fixture
def events(monkeypatch):
    """The order the count starts, the backbone runs and the loss reads the count, with every read the count returned,
    over a loss whose labelled-rows forward takes CPU operands and reads nothing off a tensor."""
    order: list[str] = []
    counts: list[int] = []

    class Recorded(cross_entropy._HostLabelCount):
        def __init__(self, *args, **kwargs):
            order.append("count")
            super().__init__(*args, **kwargs)

        def count_for(self, target):
            order.append("read")
            counts.append(super().count_for(target))
            return counts[-1]

    labelled_rows_forward = cross_entropy._labelled_rows_forward

    def without_host_reads(*args, **kwargs):
        with pytest.MonkeyPatch.context() as reads:
            for name in ("item", "tolist", "__int__", "__float__", "__bool__", "__index__"):
                reads.setattr(torch.Tensor, name, _host_read)
            return labelled_rows_forward(*args, **kwargs)

    monkeypatch.setattr(cross_entropy, "_HostLabelCount", Recorded)
    monkeypatch.setattr(cross_entropy, "_labelled_rows_forward", without_host_reads)
    monkeypatch.setattr(cross_entropy, "_takes_labelled_rows", lambda options: True)
    monkeypatch.setattr(cross_entropy, "_CROSS_ENTROPY_KERNEL", _TorchCrossEntropyKernel())
    monkeypatch.setattr(cross_entropy, "LABELLED_ROW_GRANULE", GRANULE)
    return SimpleNamespace(order=order, counts=counts)


def _tiny_nemotron(order: list[str]) -> NemotronHForCausalLM:
    apply_nemotron_h_patches()
    torch.manual_seed(0)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).to(torch.bfloat16).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "nemotron_h" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    model.model.register_forward_pre_hook(lambda *_: order.append("backbone"))
    return model


def _sft_trainer(model) -> DistributedSFTTrainer:
    """What ``compute_loss`` reads on an EP-only SFT run: Liger on, no CP, no router aux loss, HF's own loss scaling."""
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = model
    trainer.args = SimpleNamespace(use_liger_kernel=True, loss_type="nll", average_tokens_across_devices=False)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.accelerator = SimpleNamespace(parallelism_config=None)
    trainer.aux_loss_enabled = False
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer.model_accepts_loss_kwargs = True
    trainer._warned_empty_labels = True
    trainer._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    return trainer


def _packed_row(vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One packed row of two conversations, each with its prompt masked."""
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, vocab, (1, 40), generator=generator)
    labels = input_ids.clone()
    labels[:, :9] = LABEL_IGNORE_INDEX
    labels[:, 20:26] = LABEL_IGNORE_INDEX
    return input_ids, labels


def test_the_sft_loss_takes_the_forwards_count_and_reads_nothing_back(events):
    model = _tiny_nemotron(events.order)
    input_ids, labels = _packed_row(model.config.vocab_size)
    scored = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())
    assert scored % GRANULE, "every labelled row would fill whole granules: the compaction pads nothing"
    num_items = torch.tensor(scored)

    loss, outputs = _sft_trainer(model).compute_loss(
        model, {"input_ids": input_ids, "labels": labels}, return_outputs=True, num_items_in_batch=num_items
    )

    assert events.order == ["count", "backbone", "read"]
    assert events.counts == [scored]
    assert cross_entropy._pending_label_count.get() is None, "the count outlived its loss"
    assert outputs.logits is None, "the forward did not take the fused path"
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, num_items_in_batch=num_items)
    torch.testing.assert_close(loss.detach(), native.loss, rtol=1e-4, atol=1e-4)
    shifted, predicted = labels[:, 1:], native.logits[:, :-1].argmax(-1)
    accuracy = ((predicted == shifted) & (shifted != LABEL_IGNORE_INDEX)).sum() / scored
    torch.testing.assert_close(outputs.token_accuracy, accuracy.float())


def test_shift_labels_are_counted_as_they_stand(events):
    model = _tiny_nemotron(events.order)
    input_ids, labels = _packed_row(model.config.vocab_size)
    shift_labels = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=LABEL_IGNORE_INDEX)
    shift_labels[:, 5] = LABEL_IGNORE_INDEX
    model(input_ids=input_ids, shift_labels=shift_labels, num_items_in_batch=torch.tensor(1))
    assert events.counts == [int((shift_labels != LABEL_IGNORE_INDEX).sum())]


def test_another_loss_inside_the_scope_is_refused():
    count = cross_entropy._HostLabelCount(torch.zeros(1, 8, dtype=torch.long), None, LABEL_IGNORE_INDEX)
    assert count.count_for(torch.zeros(8, dtype=torch.long)) == 7
    with pytest.raises(RuntimeError, match="covers 8"):
        count.count_for(torch.zeros(6, dtype=torch.long))


class _ReachedLiger(Exception):
    pass


def _liger_forward(**options):
    raise _ReachedLiger


def test_with_the_knob_off_no_count_starts(events, monkeypatch):
    monkeypatch.setattr(cross_entropy, "SKIP_UNLABELLED_ROWS", False)
    monkeypatch.setattr(cross_entropy, "_takes_labelled_rows", lambda options: cross_entropy.SKIP_UNLABELLED_ROWS)
    monkeypatch.setattr(cross_entropy, "_LIGER_FLCE_FORWARD", _liger_forward)
    model = _tiny_nemotron(events.order)
    input_ids, labels = _packed_row(model.config.vocab_size)
    with pytest.raises(_ReachedLiger):
        model(input_ids=input_ids, labels=labels, num_items_in_batch=torch.tensor(1))
    assert events.order == ["backbone"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
