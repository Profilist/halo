#!/usr/bin/env python
"""The load-time warm-ups: one that raises takes its family's fallback and runs again over the kernels left on; one
that raises again, or has no fallback, fails the load."""

import pytest
from torch import nn

from halo.kernels import gpu_fallback
from halo.models import kernel_warmups
from halo.models.kernel_warmups import register_kernel_warmup, warm_registered_kernels


class _Warmup:
    """Raises on its first ``failures`` calls, as a kernel this GPU cannot build does while it is on."""

    def __init__(self, failures: int):
        self.failures, self.calls = failures, 0
        self.__name__ = f"warm_failing_{failures}"

    def __call__(self, _model: nn.Module) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("Gluon kernel failed to compile")


@pytest.mark.cpu
def test_a_failing_warm_up_falls_back_once_and_warms_again(monkeypatch):
    monkeypatch.setattr(gpu_fallback, "FALL_BACK", True)
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    passing, flaky, fallbacks = _Warmup(0), _Warmup(1), []
    register_kernel_warmup(passing)
    register_kernel_warmup(flaky, fallback=lambda: fallbacks.append("off"))
    register_kernel_warmup(flaky, fallback=lambda: fallbacks.append("twice"))  # idempotent: the first stays
    warm_registered_kernels(nn.Linear(1, 1))
    assert (passing.calls, flaky.calls, fallbacks) == (1, 2, ["off"])


@pytest.mark.cpu
@pytest.mark.parametrize("fallback", [None, lambda: None], ids=["no_fallback", "failing_again"])
def test_a_warm_up_it_cannot_recover_fails_the_load(monkeypatch, fallback):
    monkeypatch.setattr(gpu_fallback, "FALL_BACK", True)
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    register_kernel_warmup(_Warmup(2), fallback=fallback)
    with pytest.raises(RuntimeError, match="failed to compile"):
        warm_registered_kernels(nn.Linear(1, 1))


@pytest.mark.cpu
def test_each_warm_up_logs_its_time(monkeypatch, caplog):
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    register_kernel_warmup(_Warmup(0))
    with caplog.at_level("INFO", logger="halo.models.kernel_warmups"):
        warm_registered_kernels(nn.Linear(1, 1))
    assert [r.getMessage().rsplit(":", 1)[0] for r in caplog.records] == ["Kernel warm-up warm_failing_0"]


def test_a_share_logs_what_it_built_and_the_wait(monkeypatch, caplog):
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    register_kernel_warmup(_Warmup(0))
    met = []
    with caplog.at_level("INFO", logger="halo.models.kernel_warmups"):
        warm_registered_kernels(nn.Linear(1, 1), share=(0, 1, lambda: met.append(True)))
    first = caplog.records[0].getMessage()
    assert met == [True] and first.startswith("Kernel warm-up share 0/1: warm_failing_0 ") and "; waited " in first


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
