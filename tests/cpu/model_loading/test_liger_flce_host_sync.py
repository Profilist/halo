"""Liger's fused linear cross-entropy without its host sync and chunk loop on short rows
(``halo/model_loading/liger/cross_entropy.py``): the backward scales its gradients unconditionally with Liger's own
kernel, never building a device tensor from a host scalar, and the loss runs in as few chunks as the logits budget
allows, one on a short row."""

import inspect

import liger_kernel.ops.fused_linear_cross_entropy as liger_flce_ops
import pytest
import torch
import triton

from halo.model_loading.liger.cross_entropy import (
    FUSED_LOSS_CHUNK_LOGITS,
    fused_loss_chunk_budget,
    patch_liger_flce_backward,
)


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(
        liger_flce_ops, "fused_linear_cross_entropy_backward", liger_flce_ops.fused_linear_cross_entropy_backward
    )
    patch_liger_flce_backward()


class _RecordingMul:
    """Stands in for Liger's Triton ``element_mul_kernel``: records each launch and scales its rows."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(x, stride, scale, n_cols, **meta):
            self.launches.append((grid[0], stride, n_cols, meta["BLOCK_SIZE"], meta["num_warps"]))
            x.mul_(scale)

        return launch


def _host_scalar(*_args, **_kwargs):
    raise AssertionError("the fused-loss backward built a device tensor from a host scalar or compared on the host")


@pytest.mark.parametrize("grad_output", [1.0, 0.25])
def test_backward_scales_with_liger_kernel_and_no_host_tensor(patched, monkeypatch, grad_output):
    mul = _RecordingMul()
    monkeypatch.setattr(liger_flce_ops, "element_mul_kernel", mul)
    scale = torch.tensor(grad_output)
    monkeypatch.setattr(torch, "tensor", _host_scalar)
    monkeypatch.setattr(torch, "equal", _host_scalar)
    grad_input, grad_weight, grad_bias = torch.full((3, 4), 0.5), torch.full((5, 4), 0.25), torch.full((5,), 2.0)
    out = liger_flce_ops.fused_linear_cross_entropy_backward(scale, grad_input, grad_weight, grad_bias)
    # Liger's own launches: rows per gradient, its row stride, the input's width, one block over it, 32 warps.
    assert mul.launches == [(3, 4, 4, 4, 32), (5, 4, 4, 4, 32), (5, 1, 1, 4, 32)]
    assert (out[0] == 0.5 * grad_output).all() and (out[1] == 0.25 * grad_output).all()
    assert (out[2] == 2.0 * grad_output).all()


def test_liger_backward_reaches_the_replacement(patched):
    # The autograd Function reads the module global, which the patch replaces.
    source = inspect.getsource(liger_flce_ops.LigerFusedLinearCrossEntropyFunction.backward)
    assert "fused_linear_cross_entropy_backward(" in source
    assert liger_flce_ops.fused_linear_cross_entropy_backward.__module__ == "halo.model_loading.liger.cross_entropy"


def _liger_chunk_size(rows: int, vocab: int, hidden: int, chunk_mem_const: int) -> int:
    """The rows per chunk Liger 0.8.4's forward takes (``fused_linear_cross_entropy_forward``)."""
    inc_factor = triton.cdiv(vocab, chunk_mem_const * hidden)
    return min(triton.next_power_of_2(triton.cdiv(rows, inc_factor)), rows)


def _liger_chunks(rows: int, vocab: int, hidden: int, chunk_mem_const: int) -> int:
    return triton.cdiv(rows, _liger_chunk_size(rows, vocab, hidden, chunk_mem_const))


@pytest.mark.parametrize("rows", [1, 1000, 1024, 2048, 4096, 8192])
def test_short_rows_take_one_chunk(rows):
    vocab, hidden = 131072, 2688
    weight = torch.empty(vocab, hidden, device="meta")
    assert rows * vocab <= FUSED_LOSS_CHUNK_LOGITS
    assert _liger_chunks(rows, vocab, hidden, fused_loss_chunk_budget(rows, weight)) == 1


@pytest.mark.parametrize(("rows", "chunks"), [(8193, 2), (16384, 2), (32768, 4), (45056, 6), (49152, 6)])
def test_long_rows_take_the_fewest_chunks_within_the_budget(rows, chunks):
    vocab, hidden = 131072, 2688
    weight = torch.empty(vocab, hidden, device="meta")
    budget = fused_loss_chunk_budget(rows, weight)
    assert _liger_chunk_size(rows, vocab, hidden, budget) * vocab <= FUSED_LOSS_CHUNK_LOGITS
    assert _liger_chunks(rows, vocab, hidden, budget) == chunks
    # One more unit of budget would hold a plane over it.
    assert _liger_chunk_size(rows, vocab, hidden, budget + 1) * vocab > FUSED_LOSS_CHUNK_LOGITS


def test_a_budget_no_chunk_fits_keeps_liger_default():
    # 2^31 vocabulary entries: one row's logits alone fill the plane twice.
    weight = torch.empty(2**31, 8, device="meta")
    assert fused_loss_chunk_budget(4, weight) == 1


def test_token_scaling_keeps_liger_chunks():
    weight = torch.empty(131072, 2688, device="meta")
    assert fused_loss_chunk_budget(1024, weight, token_scaling=True) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
