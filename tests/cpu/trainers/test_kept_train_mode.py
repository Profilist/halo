#!/usr/bin/env python
"""transformers' per-step ``model.train()`` returns at once where every module already trains, leaving every flag as
the walk leaves it; a module in eval mode, ``train(False)``, a module's own ``train`` or the switch off take the walk."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.trainers import distributed_trainer
from halo.trainers.distributed_trainer import DistributedTrainerMixin, kept_train_mode
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


@pytest.fixture
def model():
    return tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).train()


@pytest.fixture
def flag_writes(monkeypatch):
    """The ``training`` flags set through ``nn.Module.__setattr__``, as the walk sets each module's."""
    writes = []
    setattr_ = nn.Module.__setattr__

    def counting(module, name, value):
        if name == "training":
            writes.append(module)
        setattr_(module, name, value)

    monkeypatch.setattr(nn.Module, "__setattr__", counting)
    return writes


def _flags(model: nn.Module) -> list[bool]:
    return [module.training for module in model.modules()]


def test_train_returns_at_once_where_every_module_trains(model, flag_writes):
    with kept_train_mode(model):
        assert model.train() is model
    assert flag_writes == [], "the walk ran although every module trains"
    assert all(_flags(model)) and "train" not in vars(model)
    model.train()
    assert len(flag_writes) == sum(1 for _ in model.modules()), "outside, train() walks every module as before"


def test_a_module_in_eval_mode_takes_the_walk(model):
    model.model.layers[1].eval()
    with kept_train_mode(model):
        assert "train" not in vars(model)
        model.train()
    assert all(_flags(model))


def test_train_false_takes_the_walk(model):
    with kept_train_mode(model):
        model.train(False)
        assert not any(_flags(model))
        model.eval()
    assert not any(_flags(model))


def test_a_module_with_its_own_train_takes_the_walk(model):
    class OwnTrain(nn.Identity):
        def train(self, mode: bool = True):
            self.calls = getattr(self, "calls", 0) + 1
            return super().train(mode)

    model.model.own = OwnTrain()
    with kept_train_mode(model):
        model.train()
    assert model.model.own.calls == 1


def test_switched_off_takes_the_walk(model, flag_writes, monkeypatch):
    monkeypatch.setattr(distributed_trainer, "SKIP_KEPT_TRAIN_MODE", False)
    with kept_train_mode(model):
        model.train()
    assert len(flag_writes) == sum(1 for _ in model.modules())


def test_the_method_comes_back_when_the_step_raises(model):
    with pytest.raises(RuntimeError), kept_train_mode(model):
        raise RuntimeError("step failed")
    assert "train" not in vars(model) and model.train() is model


class _Base:
    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()  # what transformers' training_step does first, every step
        self.trained_with = dict(vars(model)).get("train")
        return torch.zeros(())


class _Trainer(DistributedTrainerMixin, _Base):
    """The mixin's step over stand-ins for the trainer state it reads."""


def test_the_trainer_step_runs_transformers_step_inside(model, flag_writes, monkeypatch):
    trainer = object.__new__(_Trainer)
    trainer._pp_runner = None
    trainer.accelerator = SimpleNamespace(sync_gradients=False)
    for name in ("_accumulate_unmasked_output_tokens", "_accumulate_attention_flops", "_warn_once_on_thin_memory_margin",
                 "_set_window_end", "_finish_fsdp2_backward"):  # fmt: skip
        monkeypatch.setattr(trainer, name, lambda *args: None, raising=False)
    monkeypatch.setattr(trainer, "_extract_output_token_count", lambda inputs: 0, raising=False)
    trainer.training_step(model, {})
    assert trainer.trained_with is not None and flag_writes == []
    assert "train" not in vars(model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
