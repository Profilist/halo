"""Liger's fused linear cross-entropy without its host sync and chunk loop on short rows
(``halo/model_loading/liger/cross_entropy.py``): the backward scales its gradients unconditionally with Liger's own
kernel, never building a device tensor from a host scalar, and the loss runs in as few chunks as the logits budget
allows, one on a short row. The forward Liger's autograd function reaches is Halo's, which leaves every call it does not
run to Liger's, and the cross-entropy kernel Liger launches never specializes on the label count."""

import inspect

import liger_kernel.ops.cross_entropy as liger_ce_ops
import liger_kernel.ops.fused_linear_cross_entropy as liger_flce_ops
import pytest
import torch
import triton

from halo import fallbacks
from halo.kernels import gpu_fallback
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import (
    FUSED_LOSS_CHUNK_LOGITS,
    fused_loss_chunk_budget,
    patch_liger_flce,
)
from halo.models import kernel_warmups


@pytest.fixture
def patched(monkeypatch):
    for owner, name in (
        (liger_flce_ops, "fused_linear_cross_entropy_backward"),
        (liger_flce_ops, "fused_linear_cross_entropy_forward"),
        (liger_flce_ops, "liger_cross_entropy_kernel"),
        (liger_ce_ops, "liger_cross_entropy_kernel"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    patch_liger_flce()


class _RecordingMul:
    """Stands in for Liger's Triton ``element_mul_kernel``: records each launch and scales what it covers, ``n_cols``
    elements from ``x`` at each program's row stride."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(x, stride, scale, n_cols, **meta):
            self.launches.append((grid[0], stride, n_cols, meta["BLOCK_SIZE"], meta["num_warps"]))
            x.as_strided((grid[0], n_cols), (stride, 1)).mul_(scale)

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


def test_large_contiguous_gradients_scale_as_flat_runs(patched, monkeypatch):
    # Whole runs of _FLAT_SCALE_COLUMNS elements, then the remainder in one program, at the widest block Liger allows;
    # a row-strided gradient keeps the launch over its own rows.
    mul = _RecordingMul()
    monkeypatch.setattr(liger_flce_ops, "element_mul_kernel", mul)
    columns = cross_entropy._FLAT_SCALE_COLUMNS
    block = min(liger_flce_ops.MAX_FUSED_SIZE, columns)
    grad_input = torch.full((2 * columns // 64 + 1, 64), 0.5)
    grad_weight = torch.full((columns // 32, 128), 0.25)[:, :64]
    out = liger_flce_ops.fused_linear_cross_entropy_backward(torch.tensor(0.5), grad_input, grad_weight, None)
    assert mul.launches == [
        (2, columns, columns, block, 32),
        (1, 64, 64, block, 32),
        (columns // 32, 128, 64, 64, 32),
    ]
    assert (out[0] == 0.25).all() and (out[1] == 0.125).all()


def test_liger_backward_reaches_the_replacement(patched):
    # The autograd Function reads the module global, which the patch replaces.
    source = inspect.getsource(liger_flce_ops.LigerFusedLinearCrossEntropyFunction.backward)
    assert "fused_linear_cross_entropy_backward(" in source
    assert liger_flce_ops.fused_linear_cross_entropy_backward.__module__ == "halo.model_loading.liger.cross_entropy"


def test_liger_forward_and_kernel_reach_the_replacements(patched):
    source = inspect.getsource(liger_flce_ops.LigerFusedLinearCrossEntropyFunction.forward)
    assert "fused_linear_cross_entropy_forward(" in source
    assert liger_flce_ops.fused_linear_cross_entropy_forward is cross_entropy._fused_loss_forward
    assert liger_flce_ops.liger_cross_entropy_kernel is cross_entropy._CROSS_ENTROPY_KERNEL
    assert liger_ce_ops.liger_cross_entropy_kernel is cross_entropy._CROSS_ENTROPY_KERNEL


def test_the_kernel_never_specializes_on_the_label_count():
    kernel = cross_entropy._CROSS_ENTROPY_KERNEL
    assert (
        kernel.fn.__module__ == "liger_kernel.ops.cross_entropy" and kernel.fn.__name__ == "liger_cross_entropy_kernel"
    )
    assert [p.name for p in kernel.params if p.do_not_specialize] == ["n_non_ignore", "sum_non_ignore_weight"]


class _CudaOperand:
    """What the forward's gate reads off a CUDA operand."""

    is_cuda = True
    dtype = torch.bfloat16
    device = torch.device("cuda")

    def dim(self) -> int:
        return 2


_RUNS_ITSELF = {"_input": _CudaOperand(), "weight": _CudaOperand(), "reduction": "sum", "accum_dtype": None}


def test_a_plain_cuda_loss_runs_on_the_labelled_rows():
    assert cross_entropy._takes_labelled_rows(dict(_RUNS_ITSELF))


@pytest.mark.parametrize(
    "override",
    [
        {"reduction": "none"},
        {"ce_weight": torch.ones(5)},
        {"return_z_loss": True},
        {"use_token_scaling": True},
        {"bias": torch.zeros(5)},
        {"token_grad_output": torch.ones(3)},
        {"compute_gradients": False},
        {"_input": torch.zeros(3, 4), "weight": torch.zeros(5, 4)},
    ],
    ids=["reduction_none", "ce_weight", "z_loss", "token_scaling", "bias", "token_grad", "deferred", "cpu"],
)
def test_calls_halo_does_not_run_go_to_liger(monkeypatch, override):
    options = {**_RUNS_ITSELF, **override}
    assert not cross_entropy._takes_labelled_rows(options)
    seen = []
    monkeypatch.setattr(cross_entropy, "_LIGER_FLCE_FORWARD", lambda **kwargs: seen.append(kwargs) or "liger")
    assert cross_entropy._fused_loss_forward(**options) == "liger" and seen == [options]


def test_the_knob_sends_every_call_to_liger(monkeypatch):
    monkeypatch.setattr(cross_entropy, "SKIP_UNLABELLED_ROWS", False)
    assert not cross_entropy._takes_labelled_rows(dict(_RUNS_ITSELF))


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


def test_a_head_warm_up_that_cannot_build_turns_the_mxfp8_input_gradient_off_loudly(monkeypatch):
    """The labelled-rows warm-up registers the MXFP8 input gradient's off switch as its fallback: under the kernel
    fallback a raising warm-up turns it off, logs one unexpected kernel-off line and warms the bf16 GEMMs again."""
    monkeypatch.setattr(fallbacks, "_tallies", {})
    monkeypatch.setattr(kernel_warmups, "_warmups", {})
    monkeypatch.setattr(gpu_fallback, "FALL_BACK", True)
    monkeypatch.setattr(cross_entropy, "FLCE_MXFP8", "dx")
    modes = []

    def warm(_model):
        modes.append(cross_entropy.FLCE_MXFP8)
        if cross_entropy.FLCE_MXFP8 != "0":
            raise RuntimeError("cuBLASLt refused the block-scaled GEMM")

    monkeypatch.setattr(cross_entropy, "warm_labelled_rows_loss", warm)
    monkeypatch.setattr(
        cross_entropy, "register_kernel_warmup", lambda warmup, fallback=None: registered.append(fallback)
    )
    registered = []
    for owner, name in (
        (liger_flce_ops, "fused_linear_cross_entropy_backward"),
        (liger_flce_ops, "fused_linear_cross_entropy_forward"),
        (liger_flce_ops, "liger_cross_entropy_kernel"),
        (liger_ce_ops, "liger_cross_entropy_kernel"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    patch_liger_flce()
    assert registered == [cross_entropy.disable_flce_mxfp8]
    kernel_warmups.register_kernel_warmup(warm, fallback=cross_entropy.disable_flce_mxfp8)
    kernel_warmups.warm_registered_kernels(torch.nn.Linear(1, 1))
    assert modes == ["dx", "0"], modes
    assert not fallbacks.taken_fallbacks()["kernel-off:warm"].expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
