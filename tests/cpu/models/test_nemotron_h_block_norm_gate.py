#!/usr/bin/env python
"""Which Nemotron-H block forwards take the residual norm kernel: a plain block from 8,192 tokens, where its host cost
pays off, and a block with CUDA graphs from 1,024 tokens up to the length its checkpoint graphs replay at, where a
replay pays none. The choice reads only the call's length and whether the block has graphs, never its capture's state,
so a refused or dropped capture, whose calls run eagerly from then on, keeps the norm its forward and recompute share.
The tensors report CUDA so the kernel's own input check passes on the CPU."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.models.checkpoint_graphs import _LayerGraphs, graph_tokens
from halo.models.families import nemotron_h
from tests.common.fake_cuda import CudaLike

_HIDDEN = 8


def _block(graphed: bool) -> SimpleNamespace:
    block = SimpleNamespace(norm=nemotron_modeling.NemotronHRMSNorm(_HIDDEN).to(torch.bfloat16))
    if graphed:
        block._checkpoint_graphs = object()
    return block


def _takes(block: SimpleNamespace, tokens: int) -> bool:
    hidden = torch.zeros(1, tokens, _HIDDEN, dtype=torch.bfloat16).as_subclass(CudaLike)
    return nemotron_h._takes_residual_norm(block, hidden, {})


@pytest.mark.parametrize("graphed", [False, True], ids=["plain", "graphed"])
def test_the_kernel_takes_long_forwards_and_graphed_ones(monkeypatch, graphed):
    monkeypatch.setenv("HALO_NEMOTRON_H_BLOCK_NORM", "1")
    block = _block(graphed)
    replayed = graph_tokens()
    lengths = (1023, 1024, replayed, replayed + 1, 8191, 8192)
    taken = [length for length in lengths if _takes(block, length)]
    expected = [1024, replayed, 8192] if graphed else [8192]
    assert taken == expected, f"{'graphed' if graphed else 'plain'} block took the kernel at {taken}"


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nemotron_modeling.NemotronHRMSNorm(_HIDDEN).to(torch.bfloat16)


def test_a_refused_or_dropped_capture_keeps_the_blocks_norm(monkeypatch):
    """Every way a graphed block's calls turn eager (a refused capture, a recompute-free capture dropped past the budget,
    a capture waiting on a backward) leaves its graphs installed, so each call's forward and recompute take one norm."""
    monkeypatch.setenv("HALO_NEMOTRON_H_BLOCK_NORM", "1")
    block = _Block()
    block._checkpoint_graphs = _LayerGraphs(block)
    lengths = (1023, 1024, graph_tokens(), graph_tokens() + 1, 8192)
    live = [_takes(block, length) for length in lengths]
    graphs = block._checkpoint_graphs
    for refused, captured in ((True, None), (False, object()), (True, object())):
        graphs.refused, graphs.captured = refused, captured
        assert [_takes(block, length) for length in lengths] == live, (refused, captured)


def test_the_knob_off_keeps_torchs_norm_on_a_graphed_block(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_H_BLOCK_NORM", "0")
    assert not _takes(_block(graphed=True), 2048)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
