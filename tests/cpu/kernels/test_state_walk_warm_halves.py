#!/usr/bin/env python
"""``warm_state_walk``'s halves for the ranks' split: ``with_entering`` False and True each launch only the walks
without and with an entering state, and together launch exactly what the whole warm-up does."""

import pytest
import torch

from halo.kernels import mamba2_state_walk


@pytest.fixture
def launches(monkeypatch):
    launches: list = []
    monkeypatch.setattr(mamba2_state_walk, "supports_state_walk", lambda *_a: True)
    monkeypatch.setattr(mamba2_state_walk, "_slice_counts", lambda _head_dim: (1, 2))

    def forward(_x, _B, _scale, _cumsum, initial, _chunk, parts):
        launches.append(("forward", initial is not None, parts))

    def backward(_x, _B, _vectors, _states, dfinal, has_initial, _chunk, chunk_decay, parts):
        launches.append(("backward", has_initial, dfinal is not None, chunk_decay, parts))

    monkeypatch.setattr(mamba2_state_walk, "walk_chunk_states", forward)
    monkeypatch.setattr(mamba2_state_walk, "walk_state_gradients", backward)
    return launches


def _warm(launches: list, with_entering: bool | None) -> list:
    launches.clear()
    mamba2_state_walk.warm_state_walk(torch.device("cpu"), torch.bfloat16, 2, 64, 1, 128, 16, with_entering)
    return list(launches)


@pytest.mark.parametrize("with_entering", [False, True])
def test_a_half_launches_only_its_entering_option(launches, with_entering):
    half = _warm(launches, with_entering)
    assert half and all(launch[1] is with_entering for launch in half)


def test_the_halves_launch_what_the_whole_warm_up_does(launches):
    whole = _warm(launches, None)
    assert len(whole) == 20
    assert sorted(_warm(launches, False) + _warm(launches, True)) == sorted(whole)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
