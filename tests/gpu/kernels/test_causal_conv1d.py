#!/usr/bin/env python
"""The causal conv's Gluon kernels against its Triton kernels: output, input gradient and the weight and bias
gradients bit for bit across widths, bias, SiLU, rows shorter than the taps, strip edges, several rows, channel counts
off a block, half precision and the projection's strided columns, Lightning's among them; the input gradient written
only into its columns; one binary per layout across row counts; the Gluon kernels taken on SM100/SM103 and the Triton
kernels where a row is off 16 bytes."""

import functools
from unittest.mock import patch

import torch

from halo.kernels import causal_conv1d
from tests.common.harness import gpu_test_main, record_check

# (width, bias, silu, batch, length, channels): Lightning's 6,144 channels on rows shorter than the taps, across a
# strip edge, over several rows and on a long row; narrower convs, and channel counts off the 256-channel block.
CASES = (
    (4, True, True, 2, 3, 6144),
    (4, True, True, 1, 129, 6144),
    (4, True, True, 3, 517, 6144),
    (4, True, True, 1, 8192, 6144),
    (4, False, True, 2, 300, 1088),
    (3, True, False, 1, 260, 2048),
    (2, True, True, 2, 131, 528),
)
# Columns of the projection around the conv's: its rows are strided, as the mixer hands them over.
_LEFT, _RIGHT = 64, 64
# (width, bias, silu, batch, length, channels, left, right, dtype): Lightning's projection rows (the gate's 4,096
# columns, the conv's 6,144, dt's 64) at its batch-max shape and on a long ragged row, a half-precision row, and
# narrow convs over channels off a block on grids just wide enough for the Gluon backward's 8 channels a thread (the
# cases above take its 2-channel kernel).
LAYOUT_CASES = (
    (4, True, True, 6, 8192, 6144, 4096, 64, torch.bfloat16),
    (4, True, True, 1, 32767, 6144, 4096, 64, torch.bfloat16),
    (4, True, True, 2, 300, 1088, _LEFT, _RIGHT, torch.float16),
    (2, True, True, 86, 512, 528, _LEFT, _RIGHT, torch.bfloat16),
    (3, False, False, 41, 640, 1088, _LEFT, _RIGHT, torch.float16),
)


def _projection(batch, length, channels, generator, left=_LEFT, right=_RIGHT, dtype=torch.bfloat16):
    return torch.randn(batch, length, left + channels + right, generator=generator, device="cuda").to(dtype)


def _conv(gluon: bool, x, weight, bias, silu, dout, left=_LEFT, right=_RIGHT):
    """Forward and backward through the path ``gluon`` selects; the input gradient lands in a projection-wide buffer
    of NaNs."""
    with patch.object(causal_conv1d, "_uses_gluon", lambda *rows: gluon):
        out = torch.empty(x.shape, device="cuda", dtype=x.dtype)
        causal_conv1d.causal_conv1d_forward(x, weight, bias, silu, out)
        dprojected = torch.full((*x.shape[:2], left + x.shape[2] + right), float("nan"), device="cuda").to(x.dtype)
        dx = dprojected[..., left : left + x.shape[2]]
        dweight, dbias = causal_conv1d.causal_conv1d_backward(dout, x, weight, bias, silu, dx)
    return out, dprojected, dweight, dbias


def test_gluon_matches_triton(
    width, has_bias, silu, batch, length, channels, left=_LEFT, right=_RIGHT, dtype=torch.bfloat16
):
    generator = torch.Generator(device="cuda").manual_seed(width * 10_000 + length)
    x = _projection(batch, length, channels, generator, left, right, dtype)[..., left : left + channels]
    weight = (torch.randn(channels, width, generator=generator, device="cuda") * 0.5).to(dtype)
    bias = (torch.randn(channels, generator=generator, device="cuda") * 0.1).to(dtype) if has_bias else None
    dout = torch.randn(batch, length, channels, generator=generator, device="cuda").to(dtype)
    gluon = _conv(True, x, weight, bias, silu, dout, left, right)
    triton_ = _conv(False, x, weight, bias, silu, dout, left, right)
    for name, ours, theirs in zip(("out", "dx", "dweight", "dbias"), gluon, triton_, strict=True):
        if theirs is None:
            assert ours is None, name
            continue
        # The projection-wide gradients compare as bits, the NaNs outside the conv's columns included.
        if name == "dx":
            ours, theirs = ours.view(torch.int16), theirs.view(torch.int16)
        assert torch.equal(ours, theirs), name
    columns = gluon[1][..., left : left + channels]
    assert not columns.isnan().any() and gluon[1][..., :left].isnan().all() and gluon[1][..., -right:].isnan().all()


def test_one_binary_serves_every_row_count():
    """The row count changes every step: past the warm-up, no length or strip count may select a new binary."""
    kernels = (causal_conv1d._gluon_conv_fwd_kernel, causal_conv1d._gluon_conv_bwd_kernel)
    generator = torch.Generator(device="cuda").manual_seed(1)
    weight = torch.randn(6144, 4, generator=generator, device="cuda").bfloat16()
    bias = torch.randn(6144, generator=generator, device="cuda").bfloat16()

    def run(batch, length):
        x = _projection(batch, length, 6144, generator)[..., _LEFT : _LEFT + 6144]
        _conv(True, x, weight, bias, True, torch.randn(x.shape, generator=generator, device="cuda").bfloat16())

    for kernel in kernels:
        kernel.device_caches.clear()
    run(1, 193)
    causal_conv1d.warm_causal_conv1d_backward(torch.device("cuda"), torch.bfloat16, 6144, 4, True)
    warm = [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels]
    for batch, length in ((1, 1), (2, 3), (1, 128), (1, 8192), (6, 4096), (1, 517)):
        run(batch, length)
    assert [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels] == warm


def test_the_gluon_kernels_take_aligned_rows_on_sm100():
    """On SM100/SM103 a projection's aligned columns take the Gluon kernels; a row starting off 16 bytes, a stride or
    channel count off 16, or an fp32 row keeps the Triton kernels."""
    projected = torch.zeros(1, 4, 6144 + 128, device="cuda", dtype=torch.bfloat16)
    aligned = projected[..., 64 : 64 + 6144]
    on_sm100 = torch.cuda.get_device_capability()[0] == 10
    assert causal_conv1d._uses_gluon(aligned, aligned) == on_sm100
    assert not causal_conv1d._uses_gluon(projected[..., 1 : 1 + 6144], aligned)
    assert not causal_conv1d._uses_gluon(projected[..., 64 : 64 + 6136], aligned)
    off_stride = torch.zeros(1, 4, 6144 + 136, device="cuda", dtype=torch.bfloat16)[..., 64 : 64 + 6144]
    assert not causal_conv1d._uses_gluon(off_stride, aligned)
    assert not causal_conv1d._uses_gluon(aligned.float(), aligned.float())


@gpu_test_main(exact_world_size=1, prefix="causal_conv1d")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for case in CASES + LAYOUT_CASES:
        width, has_bias, silu, batch, length, channels = case[:6]
        layout = "".join(f"-{str(value).removeprefix('torch.')}" for value in case[6:])
        record_check(
            checks,
            f"gluon_matches_triton[w{width}-bias{int(has_bias)}-silu{int(silu)}-{batch}x{length}x{channels}{layout}]",
            functools.partial(test_gluon_matches_triton, *case),
        )
    record_check(checks, "one_binary_serves_every_row_count", test_one_binary_serves_every_row_count)
    record_check(
        checks, "the_gluon_kernels_take_aligned_rows_on_sm100", test_the_gluon_kernels_take_aligned_rows_on_sm100
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
