#!/usr/bin/env python
"""``EPBufferBackend`` is the one vocabulary of DeepEP backends, since a name one side refuses fails only after a
model loaded on every rank."""

from types import SimpleNamespace
from typing import get_args

import pytest
import torch

from halo.distributed.expert_parallel.config import EPBufferBackend
from halo.distributed.expert_parallel.deepep import backends as backends_mod

# "auto" is the elastic default.
_SELECTED = {
    "auto": backends_mod._ElasticBackend,
    "elastic": backends_mod._ElasticBackend,
    "legacy": backends_mod._LegacyBackend,
}


class _Dispatcher:
    """A node-local ep2 dispatch group."""

    hidden_dim = 256
    ep_size = 2
    spans_domains = False
    num_experts = 4


@pytest.mark.parametrize("name", get_args(EPBufferBackend))
def test_the_factory_builds_every_name_in_the_vocabulary(monkeypatch, name):
    monkeypatch.setattr(backends_mod, "get_local_world_size", lambda: 8)
    assert type(backends_mod.build_ep_backend(_Dispatcher(), name)) is _SELECTED[name]


def test_an_unknown_name_is_refused_with_the_vocabulary():
    with pytest.raises(ValueError, match="expected one of 'auto', 'elastic', 'legacy'"):
        backends_mod.build_ep_backend(_Dispatcher(), "nvshmem")


class _LegacyBuffer:
    """A V1 buffer whose dispatch hands its inputs back as the receive."""

    def get_dispatch_layout(self, topk_idx, num_experts):
        return None, None, None, None, None

    def dispatch(self, x, *, topk_idx, topk_weights, **_layout):
        return x, topk_idx, topk_weights, [x.shape[0]], "handle", None


def test_the_legacy_backend_ignores_a_kept_mxfp8_receive_its_bf16_dispatch_cannot_hold(monkeypatch):
    """An MXFP8 expert layer asks every dispatch to keep its receive packed (``keep_mxfp8``), and the gate sends bf16
    rows on a backend without an MXFP8 dispatch: the legacy backend takes the keyword and dispatches bf16 rows."""
    monkeypatch.setattr(backends_mod, "get_local_world_size", lambda: 8)
    backend = backends_mod.build_ep_backend(_Dispatcher(), "legacy")
    backend._arena = SimpleNamespace(buffer=_LegacyBuffer())
    x, topk_idx, topk_weights = torch.ones(3, 256), torch.zeros(3, 2, dtype=torch.int64), torch.ones(3, 2)
    recv_x, _, _, handle, recv_counts = backend.dispatch_forward(
        x, topk_idx, topk_weights, sync_free=False, mxfp8=False, keep_mxfp8=True
    )
    assert recv_x is x and handle == "handle" and recv_counts == (3,)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
