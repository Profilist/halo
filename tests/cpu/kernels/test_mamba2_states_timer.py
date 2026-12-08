#!/usr/bin/env python
"""The Mamba-2 scan's ``time_states`` (a recompute keep's timer, ``halo/kernels/mamba2_scan.py``) wraps the chunk
states' computation and nothing else, and is never entered where the scan is handed a pass's states. The time-step
kernel is stubbed and the run stops at the states' first reader, so no GPU kernel runs."""

import collections
import contextlib

import pytest
import torch

from halo.kernels import mamba2_scan
from halo.kernels.mamba2_scan import ChunkStates

_BATCH, _LENGTH, _HEADS, _HEAD_DIM, _STATE, _CHUNK = 1, 256, 4, 64, 128, 128


class _Stop(Exception):
    pass


@pytest.fixture
def events(monkeypatch):
    seen = []

    def walk(*args):
        seen.append("walk")
        return torch.zeros(_BATCH, 2, _HEADS, _HEAD_DIM, _STATE), torch.zeros(_BATCH, _HEADS, _HEAD_DIM, _STATE)

    def first_reader(*args):
        seen.append("read")
        raise _Stop

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(mamba2_scan, "uses_gluon_time_step", lambda *args: False)
    monkeypatch.setattr(mamba2_scan, "_time_step_fwd_kernel", collections.defaultdict(lambda: lambda *a, **k: None))
    monkeypatch.setattr(mamba2_scan, "uses_state_walk", lambda *args: True)
    monkeypatch.setattr(mamba2_scan, "walk_chunk_states", walk)
    monkeypatch.setattr(mamba2_scan, "uses_chunk_group_states", first_reader)
    return seen


def _scan(time_states, states=None):
    x = torch.zeros(_BATCH, _LENGTH, _HEADS, _HEAD_DIM)
    dt, heads = torch.zeros(_BATCH, _LENGTH, _HEADS), torch.zeros(_HEADS)
    B = torch.zeros(_BATCH, _LENGTH, 1, _STATE)
    with pytest.raises(_Stop):
        mamba2_scan.chunk_scan_forward(
            x, dt, heads, B, B, heads, heads, None, _CHUNK, True, (0.0, float("inf")), None, log_a=True,
            states=states, time_states=time_states,
        )  # fmt: skip


def _timer(seen):
    @contextlib.contextmanager
    def timed():
        seen.append("start")
        try:
            yield
        finally:
            seen.append("end")

    return timed


def test_the_timer_wraps_the_computed_states_alone(events):
    _scan(_timer(events))
    assert events == ["start", "walk", "end", "read"]


def test_handed_states_are_never_timed(events):
    kept = ChunkStates(
        torch.zeros(_BATCH, 2, _HEADS, _HEAD_DIM, _STATE), torch.zeros(_BATCH, _HEADS, _HEAD_DIM, _STATE)
    )
    _scan(_timer(events), kept)
    assert events == ["read"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
