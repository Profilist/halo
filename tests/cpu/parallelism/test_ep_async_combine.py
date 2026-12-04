#!/usr/bin/env python
"""The elastic backend's dispatch backward with compute under its combine: the current stream waits for the combine
after that compute, and still waits when the compute raises, as the combine keeps reading and writing its buffers on
DeepEP's stream."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend

HIDDEN = 256


class _Event:
    def __init__(self, log: list):
        self._log = log

    def current_stream_wait(self) -> None:
        self._log.append("wait")


class _Buffer:
    def __init__(self, log: list):
        self._log = log

    def combine(self, x, *, handle, topk_weights, num_qps, async_with_compute_stream):
        self._log.append(("combine", async_with_compute_stream))
        return x, topk_weights, _Event(self._log)


def _backend(log: list) -> _ElasticBackend:
    dispatcher = SimpleNamespace(hidden_dim=HIDDEN, ep_config=SimpleNamespace(expert_tp_size=1))
    backend = _ElasticBackend(dispatcher)
    backend._arena = SimpleNamespace(buffer=_Buffer(log))
    return backend


@pytest.mark.cpu
def test_the_stream_waits_for_the_combine_after_the_compute_under_it():
    log = []
    _backend(log).dispatch_backward(torch.ones(2, HIDDEN), None, "handle", under=lambda: log.append("under"))
    assert log == [("combine", True), "under", "wait"]


@pytest.mark.cpu
def test_a_raise_under_the_combine_still_waits_for_it():
    log = []

    def under():
        log.append("under")
        raise RuntimeError("weight gradient")

    with pytest.raises(RuntimeError, match="weight gradient"):
        _backend(log).dispatch_backward(torch.ones(2, HIDDEN), None, "handle", under=under)
    assert log == [("combine", True), "under", "wait"], "the stream went on without waiting for the combine"


@pytest.mark.cpu
def test_without_compute_the_combine_runs_on_the_stream():
    log = []
    _backend(log).dispatch_backward(torch.ones(2, HIDDEN), None, "handle")
    assert log == [("combine", False)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
