#!/usr/bin/env python
"""A step's logged gradient norm reads the non-finite guard's pinned copy of it, which lands behind the clip, rather
than the device norm, whose ``.item()`` would also wait for the queued update; elsewhere it reads as transformers does."""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers.metrics.step_tail import StepTailReadsMixin


class _NoRead(torch.Tensor):
    """A norm whose host read fails the test: the staged copy must stand in for it."""

    def item(self):
        raise AssertionError("read the device norm, not the guard's pinned copy")


class _Event:
    def __init__(self):
        self.waited = 0

    def synchronize(self):
        self.waited += 1


def _trainer(step: int, unread_step: int | None, event: _Event | None, staged: float) -> StepTailReadsMixin:
    trainer = StepTailReadsMixin()
    trainer.state = SimpleNamespace(global_step=step)
    trainer._unread_verdict = None if unread_step is None else (unread_step, object())
    trainer._verdict_copied = event
    trainer._verdict_norm = torch.tensor(staged, dtype=torch.float32)
    return trainer


def test_the_logged_norm_is_the_guards_pinned_copy_of_the_step():
    event = _Event()
    norm = torch.tensor(1.75).as_subclass(_NoRead)
    assert _trainer(5, 5, event, 1.75)._logged_grad_norm(norm) == 1.75
    assert event.waited == 1


@pytest.mark.parametrize(
    ("unread_step", "event"),
    [(None, _Event()), (4, _Event()), (5, None)],
    ids=["no-verdict", "another-step", "no-event"],
)
def test_without_the_steps_staged_copy_the_device_norm_is_read(unread_step, event):
    trainer = _trainer(5, unread_step, event, 9.0)
    assert trainer._logged_grad_norm(torch.tensor(2.5)) == 2.5
    assert event is None or event.waited == 0


def test_a_host_norm_passes_through():
    trainer = StepTailReadsMixin()
    assert trainer._logged_grad_norm(3.0) == 3.0
    assert trainer._logged_grad_norm(None) is None


def test_a_bf16_norm_logs_the_same_number_from_either_copy():
    norm = torch.tensor(0.123456789, dtype=torch.bfloat16)
    staged = _trainer(5, 5, _Event(), norm.float().item())
    assert staged._logged_grad_norm(norm.as_subclass(_NoRead)) == norm.item()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
