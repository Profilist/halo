#!/usr/bin/env python
"""The work between two steps that read nothing it needs back from the device: a batch its padded collator found
unpadded reaches the forward without its mask, so transformers' mask builders read no all-ones flag, to the same
logits; and the next step's FSDP2 root all-gather is issued under the trainer's log, never ahead of a save, an
evaluation or the end of training."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.data.collators.padded import DataCollatorForCompletionOnlyLM, DataCollatorForLanguageModelingWithVarlen
from halo.distributed import fsdp
from halo.models.segment_markers import UNPADDED_MARKER
from halo.trainers import distributed_trainer
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop import step_guard
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from tests.common.packed_flash_varlen import PAD_ID, padding_tokenizer
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

RESPONSE_TEMPLATE = [30]
COMPLETION = [5, 6, RESPONSE_TEMPLATE[0], 8, 9]


class _Prepared:
    def _prepare_inputs(self, inputs):
        return dict(inputs)


class _Trainer(DistributedTrainerMixin, _Prepared):
    """The mixin's own hooks over stand-ins for the trainer state they read."""


def _trainer(*, pp: bool = False, cp: bool = False) -> _Trainer:
    trainer = object.__new__(_Trainer)
    trainer._pp_runner = object() if pp else None
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=cp)
    return trainer


@pytest.mark.cpu
@pytest.mark.parametrize("completion_only", [False, True], ids=("trl", "completion_only"))
def test_a_padded_collator_marks_only_an_unpadded_batch(completion_only):
    collator = (
        DataCollatorForCompletionOnlyLM(RESPONSE_TEMPLATE, tokenizer=padding_tokenizer())
        if completion_only
        else DataCollatorForLanguageModelingWithVarlen(pad_token_id=PAD_ID)
    )
    equal = collator([{"input_ids": COMPLETION}, {"input_ids": COMPLETION}])
    padded = collator([{"input_ids": COMPLETION}, {"input_ids": COMPLETION[:3]}])
    assert equal[UNPADDED_MARKER] is True and equal["attention_mask"].all()
    assert UNPADDED_MARKER not in padded and not padded["attention_mask"].all()


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("marked", "drop", "pp", "cp", "keeps_mask"),
    [
        (True, True, False, False, False),
        (False, True, False, False, True),
        (True, False, False, False, True),
        (True, True, True, False, True),
        (True, True, False, True, True),
    ],
    ids=("marked", "unmarked", "switched_off", "pipeline", "context_parallel"),
)
def test_the_trainer_drops_a_marked_mask_and_never_hands_the_marker_on(monkeypatch, marked, drop, pp, cp, keeps_mask):
    monkeypatch.setattr(distributed_trainer, "DROP_UNPADDED_MASK", drop)
    batch = {"input_ids": torch.ones(2, 4, dtype=torch.long), "attention_mask": torch.ones(2, 4, dtype=torch.long)}
    if marked:
        batch[UNPADDED_MARKER] = True
    prepared = _trainer(pp=pp, cp=cp)._prepare_inputs(batch)
    assert UNPADDED_MARKER not in prepared
    assert ("attention_mask" in prepared) is keeps_mask


@pytest.mark.cpu
def test_a_forward_without_the_all_ones_mask_gives_the_same_logits():
    """Nemotron-H builds its attention and its Mamba masks from the 2-D mask; an all-ones one and none are the same."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).eval()
    ids = torch.randint(0, model.config.vocab_size, (2, 12))
    with torch.no_grad():
        masked = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        unmasked = model(input_ids=ids).logits
    assert torch.equal(masked, unmasked)


class _Log:
    def _maybe_log_save_evaluate(self, *args, **kwargs):
        self.logged.append(args)


class _Logged(NonFiniteStepGuardMixin, _Log):
    """The step guard's log hook over a stand-in for the Trainer's."""


class _Root(nn.Module):
    def __init__(self):
        super().__init__()
        self.issued: list[bool] = []

    def unshard(self, async_op: bool = False):
        self.issued.append(async_op)


@pytest.mark.cpu
def test_the_early_gather_reaches_only_an_fsdp2_root(monkeypatch):
    monkeypatch.setattr(fsdp, "FSDPModule", _Root)
    root = _Root()
    fsdp.unshard_ahead(root)
    fsdp.unshard_ahead(nn.Linear(1, 1))
    monkeypatch.setattr(fsdp, "UNSHARD_UNDER_LOG", False)
    fsdp.unshard_ahead(root)
    assert root.issued == [True]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("save", "evaluate", "stop", "issues"),
    [
        (False, False, False, True),
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
    ],
    ids=("logged_step", "save", "evaluation", "last_step"),
)
def test_the_log_issues_the_next_forwards_gather_only_where_it_comes_next(monkeypatch, save, evaluate, stop, issues):
    issued, logged = [], []
    monkeypatch.setattr(step_guard, "unshard_ahead", issued.append)
    trainer = object.__new__(_Logged)
    trainer.model, trainer.logged = object(), logged
    trainer.control = SimpleNamespace(
        should_log=False, should_save=save, should_evaluate=evaluate, should_training_stop=stop
    )
    trainer.state = SimpleNamespace(global_step=3)
    trainer._globalstep_last_logged, trainer._window_steps_skipped = 2, 0
    trainer._settle_device_verdict = lambda: None
    trainer._maybe_log_save_evaluate("tr_loss")
    assert issued == ([trainer.model] if issues else [])
    assert logged == [("tr_loss",)], "the log itself must still run"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
