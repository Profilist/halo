#!/usr/bin/env python
"""Which Mamba mixers multiply their projections on MXFP8: only under HALO_MAMBA_MXFP8_PROJECTIONS, on forwards of at
least HALO_MAMBA_MXFP8_MIN_TOKENS tokens, off the model's first and last HALO_MAMBA_MXFP8_EDGE_LAYERS Mamba layers, and
where both projections are plain ones the kernels take."""

from types import SimpleNamespace

import pytest
import torch

from halo.models.families import nemotron_h

_TYPES = ["mamba", "moe", "mamba", "attention", "mamba", "moe", "mamba", "mamba"]  # Mamba at 0, 2, 4, 6, 7


def _mixer(layer_idx):
    linear = SimpleNamespace(weight=torch.zeros(64, 32))
    return SimpleNamespace(
        config=SimpleNamespace(layers_block_type=_TYPES), layer_idx=layer_idx, in_proj=linear, out_proj=linear
    )


@pytest.mark.parametrize(
    ("knob", "tokens", "layer_idx", "edges", "takes", "multiplies"),
    [
        (True, 8192, 4, 1, True, True),  # a middle Mamba layer at the threshold
        (True, 8176, 4, 1, True, False),  # under the threshold
        (False, 8192, 4, 1, True, False),  # the knob off
        (True, 8192, 0, 1, True, False),  # the first Mamba layer
        (True, 8192, 7, 1, True, False),  # the last
        (True, 8192, 6, 2, True, False),  # the second from last under two edge layers
        (True, 8192, 0, 0, True, True),  # no edge layers
        (True, 8192, 4, 1, False, False),  # a projection the kernels do not take
    ],
)
def test_mxfp8_projections_gate(monkeypatch, knob, tokens, layer_idx, edges, takes, multiplies):
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_PROJECTIONS", knob)
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_MIN_TOKENS", 8192)
    monkeypatch.setattr(nemotron_h, "MAMBA_MXFP8_EDGE_LAYERS", edges)
    monkeypatch.setattr(nemotron_h, "is_plain_projection", lambda linear, x: True)
    monkeypatch.setattr(nemotron_h, "supports_mxfp8_linear", lambda x, weight: takes)
    hidden = torch.zeros(1, tokens, 32)
    kernels = nemotron_h._projection_kernels(_mixer(layer_idx), hidden)
    assert (kernels is nemotron_h.MXFP8_LINEAR) is multiplies


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
