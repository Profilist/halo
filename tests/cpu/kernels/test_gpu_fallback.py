#!/usr/bin/env python
"""A warm-up that raises, as a kernel a GPU cannot build does, turns its family off with one warning and reports it
where ``FALL_BACK`` is on (the default), and raises with the family left on where it is off (``HALO_KERNEL_FALLBACK=0``,
the strict mode for tuning); the Gluon switch and the quack expert FFN's gate then refuse every device."""

import importlib
import logging

import pytest
import torch

from halo import fallbacks
from halo.kernels import gpu_fallback, moe_expert_ffn
from halo.kernels.gpu_fallback import disable_gluon_kernels, supports_gluon, warm_or_fall_back
from halo.kernels.moe_expert_ffn import disable_quack_expert_ffn, supports_quack_expert_ffn


def _fails():
    raise RuntimeError("ptxas fatal: Feature 'tcgen05' is not supported on sm_103a")


@pytest.mark.cpu
def test_a_warm_up_that_raises_turns_its_kernels_off_with_one_warning(monkeypatch, caplog):
    monkeypatch.setattr(gpu_fallback, "FALL_BACK", True)
    monkeypatch.setattr(fallbacks, "_tallies", {})
    disabled = []
    with caplog.at_level(logging.WARNING, logger=gpu_fallback.__name__):
        assert warm_or_fall_back(lambda: None, lambda: disabled.append(True), "the passing kernels")
        assert not disabled and not caplog.records, "a warm-up that passed fell back"
        assert not warm_or_fall_back(_fails, lambda: disabled.append(True), "the Gluon kernels")
    assert disabled == [True]
    assert len(caplog.records) == 1 and "the Gluon kernels" in caplog.text and "sm_103a" in caplog.text
    assert caplog.records[0].getMessage().startswith(f"{fallbacks.PREFIX} UNEXPECTED kernel-off:the-Gluon-kernels")


@pytest.mark.cpu
def test_strict_mode_raises_and_leaves_the_kernels_on(monkeypatch):
    monkeypatch.setattr(gpu_fallback, "FALL_BACK", False)
    disabled = []
    with pytest.raises(RuntimeError, match="sm_103a"):
        warm_or_fall_back(_fails, lambda: disabled.append(True), "the Gluon kernels")
    assert not disabled, "strict mode turned the kernels off"


@pytest.mark.cpu
def test_turned_off_paths_refuse_every_device(monkeypatch):
    monkeypatch.setattr(gpu_fallback, "_gluon_disabled", [])
    monkeypatch.setattr(moe_expert_ffn, "_disabled", [])
    # Off a CUDA device both refuse before reading one, so the switch is all the rest of the test reads.
    assert not supports_gluon(torch.device("cpu"))
    disable_gluon_kernels()
    disable_quack_expert_ffn()
    assert not supports_gluon(torch.device("cuda", 0)), "the Gluon switch stayed on"
    assert not supports_quack_expert_ffn(torch.device("cuda", 0), "relu_sq"), "the quack gate stayed on"


def test_the_fallback_is_on_unless_the_knob_asks_for_strict_mode(monkeypatch):
    try:
        monkeypatch.delenv("HALO_KERNEL_FALLBACK", raising=False)
        assert importlib.reload(gpu_fallback).FALL_BACK, "a failing warm-up would stop the run by default"
        monkeypatch.setenv("HALO_KERNEL_FALLBACK", "0")
        assert not importlib.reload(gpu_fallback).FALL_BACK, "HALO_KERNEL_FALLBACK=0 left the fallback on"
    finally:
        monkeypatch.undo()
        importlib.reload(gpu_fallback)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
