#!/usr/bin/env python
"""The elastic backend's combines with compute under them: the dispatch backward's and the forward combine's current
stream waits for the combine after that compute, and still waits when the compute raises, as the combine keeps reading
and writing its buffers on DeepEP's stream; the overlapped combine backward leaves its transfer running and hands the
wait to its caller. The forward combine sends no top-k weights, which nothing reads back; the dispatch's backward sends
the weights' gradient."""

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
        # The top-k weights each combine was handed.
        self.weights: list = []

    def combine(self, x, *, handle, num_qps, topk_weights=None, async_with_compute_stream=False, num_sms=0):
        self._log.append(("combine", async_with_compute_stream))
        self.weights.append(topk_weights)
        return x, topk_weights, _Event(self._log)

    def dispatch(self, x, *, handle, num_sms, num_qps, async_with_compute_stream):
        self._log.append(("dispatch", async_with_compute_stream))
        return x, None, None, handle, _Event(self._log)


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


@pytest.mark.cpu
def test_the_forward_combine_waits_after_the_compute_under_it():
    log = []
    _backend(log).combine_forward_under(torch.ones(2, HIDDEN), "handle", lambda: log.append("under"))
    assert log == [("combine", True), "under", "wait"]


@pytest.mark.cpu
def test_a_raise_under_the_forward_combine_still_waits_for_it():
    log = []

    def under():
        log.append("under")
        raise RuntimeError("shared expert")

    with pytest.raises(RuntimeError, match="shared expert"):
        _backend(log).combine_forward_under(torch.ones(2, HIDDEN), "handle", under)
    assert log == [("combine", True), "under", "wait"], "the stream went on without waiting for the combine"


@pytest.mark.cpu
def test_the_overlapped_gradient_dispatch_leaves_the_wait_to_its_caller():
    log = []
    _, wait = _backend(log).combine_backward_overlapped(torch.ones(2, HIDDEN), "handle")
    assert log == [("dispatch", True)], "the overlapped dispatch waited before its caller asked"
    wait()
    assert log == [("dispatch", True), "wait"]


@pytest.mark.cpu
def test_the_plain_gradient_dispatch_runs_on_the_stream():
    log = []
    _backend(log).combine_backward(torch.ones(2, HIDDEN), "handle")
    assert log == [("dispatch", False)]


@pytest.mark.cpu
@pytest.mark.parametrize("under", [False, True], ids=["plain", "under"])
def test_the_forward_combine_sends_no_topk_weights(under):
    log = []
    backend = _backend(log)
    x = torch.ones(2, HIDDEN)
    if under:
        backend.combine_forward_under(x, "handle", lambda: None)
    else:
        backend.combine_forward(x, "handle")
    assert backend.buffer.weights == [None], "the forward combine shipped top-k weights nothing reads back"


@pytest.mark.cpu
def test_the_dispatch_backward_sends_the_weights_gradient():
    log = []
    backend = _backend(log)
    grad_weights = torch.ones(2, 2)
    _, sent = backend.dispatch_backward(torch.ones(2, HIDDEN), grad_weights, "handle")
    assert backend.buffer.weights == [grad_weights] and sent is grad_weights


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
