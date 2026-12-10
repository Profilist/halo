#!/usr/bin/env python
"""Which combine backwards dispatch the gradient as MXFP8 rows (HALO_EP_MXFP8_BACKWARD_DISPATCH): only under the knob,
only after that layer's forward dispatch sent MXFP8 rows, once per combine, and a recompute's replay takes its first
pass's choice; the elastic backend quantizes the gradient, carries the e4m3 rows with their packed scales, and widens
them into a wire-width bf16 buffer, after the stream waits for the transfer where the caller overlaps it."""

import os
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import backends, settings
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.kernels.lowp.blocked_mxfp8 import dequantize_rows, nan_carrier

HIDDEN = 2688
WIRE = 2816


class _Backend:
    """A transport that records the format each gradient dispatch was asked for."""

    def __init__(self):
        self.gradient_formats: list[bool] = []

    def wire_rows(self, t):
        return t.contiguous()

    def combine_forward(self, x, handle):
        return x.clone()

    def combine_forward_under(self, x, handle, under):
        under()
        return x.clone()

    def combine_backward(self, grad_combined_x, handle, *, mxfp8=False):
        self.gradient_formats.append(mxfp8)
        return grad_combined_x

    def combine_backward_overlapped(self, grad_combined_x, handle, *, mxfp8=False):
        self.gradient_formats.append(mxfp8)
        return grad_combined_x, None


class _Scope:
    """A reentrant recompute scope over slots shared by a first pass and its recompute."""

    def __init__(self, slots: dict, *, is_recompute: bool):
        self.slots, self.is_recompute, self.is_reentrant = slots, is_recompute, True

    def slot(self, owner, name):
        return self.slots.setdefault((id(owner), name), {})


def _dispatcher(monkeypatch, *, forward_mxfp8: bool) -> DeepEPDispatcher:
    dispatcher = object.__new__(DeepEPDispatcher)
    dispatcher._noop, dispatcher._live, dispatcher._agreed = False, False, None
    dispatcher._mxfp8_gradient_handle = None
    dispatcher.backend = _Backend()
    dispatcher.agree_dispatch = lambda tokens, top_k: None
    dispatcher.dispatches_mxfp8 = lambda agreed, *, sync_free: forward_mxfp8

    def dispatch_apply(x, topk_idx, topk_weights, owner_dispatcher, sync_free, mxfp8, keep_mxfp8=False):
        if not (mxfp8 and keep_mxfp8):
            return x, topk_idx, topk_weights, SimpleNamespace(), (x.shape[0],)
        # As the elastic backend keeps a receive packed: the rows on the side, a NaN carrier in their place.
        owner_dispatcher._last_mxfp8_recv = (
            x.to(torch.uint8),
            torch.zeros(x.shape[0], WIRE // 128, dtype=torch.int32),
        )
        return nan_carrier(x.shape, x.dtype, x.device), topk_idx, topk_weights, SimpleNamespace(), (x.shape[0],)

    monkeypatch.setattr(ep_dispatcher.DeepEPDispatchFunction, "apply", dispatch_apply)
    return dispatcher


def _dispatch(dispatcher, owner) -> object:
    x, topk_idx, topk_weights = torch.ones(2, HIDDEN), torch.zeros(2, 6, dtype=torch.long), torch.ones(2, 6)
    return dispatcher.dispatch(x, topk_idx, topk_weights, owner=owner, mxfp8=True)[3]


def _combine_and_backward(dispatcher, handle, owner, *, under: bool, grad: bool = True) -> torch.Tensor:
    x = torch.ones(2, HIDDEN, requires_grad=grad)
    if under:
        combined, _ = dispatcher.combine_under(x, torch.ones(2, 6), handle, lambda: torch.zeros(1), owner=owner)
    else:
        combined = dispatcher.combine(x, torch.ones(2, 6), handle, owner=owner)
    if grad:
        combined.sum().backward()
    return combined


def test_the_knob_is_on_by_default():
    """On since run2 (+0.3% at 8192x6, +0.7% at 32768x1 on 8x B200); 0 sends the gradient as bf16 rows."""
    if "HALO_EP_MXFP8_BACKWARD_DISPATCH" in os.environ:
        pytest.skip("HALO_EP_MXFP8_BACKWARD_DISPATCH is set in this environment")
    assert settings.EP_MXFP8_BACKWARD_DISPATCH is True


@pytest.mark.parametrize("under", [False, True])
@pytest.mark.parametrize(
    ("knob", "forward_mxfp8", "sends"),
    [(True, True, True), (False, True, False), (True, False, False), (False, False, False)],
)
def test_the_gradient_dispatch_follows_the_forward_dispatch(monkeypatch, under, knob, forward_mxfp8, sends):
    monkeypatch.setattr(ep_dispatcher, "EP_MXFP8_BACKWARD_DISPATCH", knob)
    monkeypatch.setattr(ep_dispatcher, "active_recompute_scope", lambda: None)
    dispatcher = _dispatcher(monkeypatch, forward_mxfp8=forward_mxfp8)
    owner = SimpleNamespace(training=False)
    _combine_and_backward(dispatcher, _dispatch(dispatcher, owner), owner, under=under)
    assert dispatcher.backend.gradient_formats == [sends]


@pytest.mark.parametrize("under", [False, True])
def test_a_receive_kept_packed_still_sends_an_mxfp8_gradient(monkeypatch, under):
    """The receive cache (HALO_EP_MXFP8_RECV_CACHE) hands back a NaN carrier holding the packed rows; the gradient's
    format keys on the forward dispatch's MXFP8 decision and its handle, which the carrier leaves alone, in the first
    pass and in a recompute's replay."""
    monkeypatch.setattr(ep_dispatcher, "EP_MXFP8_BACKWARD_DISPATCH", True)
    slots = {}
    owner = SimpleNamespace(training=False)
    dispatcher = _dispatcher(monkeypatch, forward_mxfp8=True)
    x, topk_idx, topk_weights = torch.ones(2, HIDDEN), torch.zeros(2, 6, dtype=torch.long), torch.ones(2, 6)
    for is_recompute in (False, True):
        monkeypatch.setattr(
            ep_dispatcher, "active_recompute_scope", lambda r=is_recompute: _Scope(slots, is_recompute=r)
        )
        recv_x, _, _, handle, _ = dispatcher.dispatch(
            x, topk_idx, topk_weights, owner=owner, mxfp8=True, keep_mxfp8=True
        )
        assert recv_x.stride() == (0, 0) and getattr(recv_x, "_halo_mxfp8_recv", None) is not None
        _combine_and_backward(dispatcher, handle, owner, under=under)
    assert dispatcher.backend.gradient_formats == [True, True]


def test_a_combine_takes_the_choice_once(monkeypatch):
    monkeypatch.setattr(ep_dispatcher, "EP_MXFP8_BACKWARD_DISPATCH", True)
    monkeypatch.setattr(ep_dispatcher, "active_recompute_scope", lambda: None)
    dispatcher = _dispatcher(monkeypatch, forward_mxfp8=True)
    owner = SimpleNamespace(training=False)
    handle = _dispatch(dispatcher, owner)
    _combine_and_backward(dispatcher, handle, owner, under=False)
    # A second combine over the handle, with no MXFP8 dispatch of its own before it, sends bf16.
    _combine_and_backward(dispatcher, handle, owner, under=False)
    _combine_and_backward(dispatcher, SimpleNamespace(), owner, under=False)
    assert dispatcher.backend.gradient_formats == [True, False, False]


def test_the_first_mxfp8_gradient_dispatch_is_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(ep_dispatcher, "EP_MXFP8_BACKWARD_DISPATCH", True)
    monkeypatch.setattr(ep_dispatcher, "active_recompute_scope", lambda: None)
    monkeypatch.setattr(ep_dispatcher, "_mxfp8_gradient_logged", set())
    monkeypatch.setattr(ep_dispatcher, "is_global_main_process", lambda: True)
    owner = SimpleNamespace(training=False)
    bf16 = _dispatcher(monkeypatch, forward_mxfp8=False)
    with caplog.at_level("INFO", logger=ep_dispatcher.__name__):
        _combine_and_backward(bf16, _dispatch(bf16, owner), owner, under=False)
        assert "MXFP8 rows" not in caplog.text, "a bf16 gradient dispatch logged the MXFP8 line"
        mxfp8 = _dispatcher(monkeypatch, forward_mxfp8=True)
        for _ in range(3):
            _combine_and_backward(mxfp8, _dispatch(mxfp8, owner), owner, under=False)
    assert caplog.text.count("sends its gradient as MXFP8 rows") == 1


@pytest.mark.parametrize("under", [False, True])
@pytest.mark.parametrize("forward_mxfp8", [False, True])
def test_the_recompute_replays_its_first_pass_choice(monkeypatch, under, forward_mxfp8):
    monkeypatch.setattr(ep_dispatcher, "EP_MXFP8_BACKWARD_DISPATCH", True)
    dispatcher = _dispatcher(monkeypatch, forward_mxfp8=forward_mxfp8)
    owner, slots = SimpleNamespace(training=True), {}
    monkeypatch.setattr(ep_dispatcher, "active_recompute_scope", lambda: _Scope(slots, is_recompute=False))
    with torch.no_grad():
        handle = _dispatch(dispatcher, owner)
        _combine_and_backward(dispatcher, handle, owner, under=under, grad=False)
    assert dispatcher._mxfp8_gradient_handle is None, "the first pass's combine left the handle behind"
    monkeypatch.setattr(ep_dispatcher, "active_recompute_scope", lambda: _Scope(slots, is_recompute=True))
    _combine_and_backward(dispatcher, handle, owner, under=under)
    assert dispatcher.backend.gradient_formats == [forward_mxfp8]


class _Event:
    def __init__(self, log: list):
        self._log = log

    def current_stream_wait(self) -> None:
        self._log.append("wait")


class _Buffer:
    """DeepEP's buffer: a handle-reuse dispatch hands back what it was given."""

    def __init__(self, log: list):
        self._log = log

    def dispatch(self, x, *, handle, num_sms, num_qps, async_with_compute_stream):
        dtypes = tuple(t.dtype for t in x) if isinstance(x, tuple) else (x.dtype, x.shape[-1])
        self._log.append(("dispatch", dtypes, async_with_compute_stream))
        return x, None, None, handle, _Event(self._log)


def _backend(log: list, monkeypatch) -> backends._ElasticBackend:
    def quantize_rows(x, *, packed):
        assert packed and x.is_contiguous()
        log.append(("quantize", tuple(x.shape)))
        rows = x.shape[0]
        return torch.zeros(rows, x.shape[1], dtype=torch.float8_e4m3fn), torch.zeros(rows, 21, dtype=torch.int32)

    def dequantize(q, packs, *, out):
        log.append(("widen", tuple(out.shape)))
        return out.fill_(1.0)

    monkeypatch.setattr(backends, "quantize_rows", quantize_rows)
    monkeypatch.setattr(backends, "dequantize_rows", dequantize)
    dispatcher = SimpleNamespace(hidden_dim=HIDDEN, ep_config=SimpleNamespace(expert_tp_size=1))
    backend = backends._ElasticBackend(dispatcher)
    backend._arena = SimpleNamespace(buffer=_Buffer(log))
    return backend


@pytest.mark.parametrize(("unpadded", "width"), [(True, HIDDEN), (False, WIRE)])
def test_a_bf16_gradient_dispatch_carries_bf16_rows_at_the_dispatch_width(monkeypatch, unpadded, width):
    monkeypatch.setattr(backends, "EP_UNPADDED_DISPATCH", unpadded)
    log = []
    grad = _backend(log, monkeypatch).combine_backward(torch.ones(2, HIDDEN, dtype=torch.bfloat16), "handle")
    assert log == [("dispatch", (torch.bfloat16, width), False)]
    assert grad.shape == (2, HIDDEN)


def test_an_mxfp8_gradient_dispatch_carries_e4m3_rows_and_widens_them(monkeypatch):
    log = []
    grad = torch.ones(2, HIDDEN, dtype=torch.bfloat16)
    received = _backend(log, monkeypatch).combine_backward(grad, "handle", mxfp8=True)
    assert log == [
        ("quantize", (2, HIDDEN)),
        ("dispatch", (torch.float8_e4m3fn, torch.int32), False),
        ("widen", (2, WIRE)),
    ]
    # Laid out as a bf16 receive: the hidden width viewed out of wire-width rows.
    assert received.dtype == torch.bfloat16 and received.shape == (2, HIDDEN) and received.stride() == (WIRE, 1)
    assert torch.equal(received, torch.ones(2, HIDDEN, dtype=torch.bfloat16))


def test_an_overlapped_mxfp8_gradient_dispatch_widens_after_the_wait(monkeypatch):
    log = []
    grad = torch.ones(2, HIDDEN, dtype=torch.bfloat16)
    received, wait = _backend(log, monkeypatch).combine_backward_overlapped(grad, "handle", mxfp8=True)
    assert log == [("quantize", (2, HIDDEN)), ("dispatch", (torch.float8_e4m3fn, torch.int32), True)], (
        "the rows were widened before the stream waited for their transfer"
    )
    wait()
    assert log[2:] == ["wait", ("widen", (2, WIRE))]
    assert torch.equal(received, torch.ones(2, HIDDEN, dtype=torch.bfloat16)), "the wait did not fill grad_x"


def test_the_legacy_backend_refuses_an_mxfp8_gradient_dispatch():
    legacy = object.__new__(backends._LegacyBackend)
    with pytest.raises(NotImplementedError, match="MXFP8"):
        legacy.combine_backward(None, None, mxfp8=True)


@pytest.mark.parametrize(
    "out",
    [
        torch.empty(2, WIRE, dtype=torch.float32),
        torch.empty(3, WIRE, dtype=torch.bfloat16),
        torch.empty(WIRE, 2, dtype=torch.bfloat16).t(),
    ],
)
def test_widening_into_a_buffer_takes_only_contiguous_bf16_rows(out):
    q, packs = torch.zeros(2, HIDDEN, dtype=torch.float8_e4m3fn), torch.zeros(2, 21, dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous bf16"):
        dequantize_rows(q, packs, out=out)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
