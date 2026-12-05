#!/usr/bin/env python
"""blocked_mxfp8's operands against quack's own: values as quack's ``to_mx`` (rceil) rounds them, and every
scale a block-scaled GEMM reads at the place quack's builders put it, gathered or not, at Lightning's widths
(K 2688, and 1856 with a padded atom column) over groups that are empty, short and longer than a tile; a padded receive
reads none of the rows past its count; rows with packed scales (DeepEP's layout) widen back to the same values, which
quantize to themselves again; both weight orientations. Then the quack expert FFN on those operands against fp64
within fp8's error and further off than bf16 (its up projection quantizing relu² in its epilogue), the same gradients
without its output, the same bits with every scale buffer allocated as NaN (the bytes no kernel writes are never read
into a kept output), and the controls: a scale layout off by one tile, and one read scale set to NaN, fail."""

import functools
import sys
from unittest.mock import patch

import torch
from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig, to_mx

from halo.kernels import moe_expert_ffn
from halo.kernels.lowp import blocked_mxfp8
from halo.kernels.lowp.blocked_mxfp8 import quantize_rows, quantize_weights
from halo.kernels.moe_expert_ffn import expert_ffn, supports_quack_expert_ffn, warm_expert_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 0
_TOP_K = 6
# Group sizes in rows: empty groups, one row, a tile and one past it, several tiles with a ragged end.
_GROUPS = (0, 1, 128, 129, 0, 700, 33, 1000)
# The FFN on MXFP8 operands against fp64: inside fp8's error (e4m3 rounds each operand to ~3.8%, and relu² doubles the
# pre-activation's on its way into the down projection), and further off than the bf16 path, which shows the operands
# were quantized.
_MXFP8_ERROR_MAX = 0.15
# Bytes that may differ from to_mx: one block in ~25M took the other exponent on one B200 (a value at a power-of-two
# boundary of amax / 448); a wrong layout or rounding moves most of them.
_MISMATCH_MAX = 1e-5


def _cu(groups, device):
    return torch.tensor([0, *torch.tensor(groups).cumsum(0).tolist()], dtype=torch.int32, device=device)


def _differ(ours: torch.Tensor, ref: torch.Tensor) -> float:
    return (ours.view(torch.uint8) != ref.view(torch.uint8)).float().mean().item()


def _reference_scales(scales_2d, cu, groups, valid_cols):
    """quack's varlen-M scale buffer built as its operand builders build it, the bytes a GEMM reads, and the pad
    columns of the rows written (a K tail's atom column past ``valid_cols``)."""
    total, sf_k = scales_2d.shape
    tiles = blocked_mxfp8.varlen_scale_tiles(total, len(groups))
    width = -(-sf_k // 4) * 4
    padded = torch.zeros(tiles * 128, width, dtype=torch.uint8, device=scales_2d.device)
    written = torch.zeros_like(padded)
    for b, (start, rows) in enumerate(zip(cu.tolist(), groups, strict=False)):
        off = (start // 128 + b) * 128
        padded[off : off + rows, :sf_k] = scales_2d[start : start + rows].view(torch.uint8)
        written[off : off + rows] = 1
    read = written.clone()
    read[:, valid_cols:] = 0
    blocked = [pack_scale_2d_to_blocked_contig(t.view(1, -1, width)) for t in (padded, read, written - read)]
    return blocked[0], blocked[1].bool(), blocked[2].bool()


def test_rows_match_quack(device, width: int, gather: bool) -> None:
    generator = torch.Generator(device=device).manual_seed(_SEED + width)
    total = sum(_GROUPS)
    cu = _cu(_GROUPS, device)
    source = torch.randn(total + 50, width + 128, generator=generator, device=device)[:, :width]
    source[:, :8] *= 64  # outlier channels, as the residual stream has
    source = source.to(torch.bfloat16)
    rows = torch.randperm(total + 50, generator=generator, device=device)[:total].to(torch.int32) if gather else None
    q, scales = quantize_rows(source if gather else source[:total], rows=rows, cu_seqlens=cu)
    picked = (source[rows.long()] if gather else source[:total]).float()
    q_ref, s_ref = to_mx(picked.contiguous(), 32, "rceil")
    assert _differ(q, q_ref) <= _MISMATCH_MAX, f"values differ from to_mx: {_differ(q, q_ref):.2e}"
    ref, read, pad = _reference_scales(s_ref, cu, _GROUPS, width // 32)
    differ = _differ(scales.view(torch.uint8)[read], ref.view(torch.uint8)[read])
    assert differ <= _MISMATCH_MAX, f"scales differ where a GEMM reads: {differ:.2e}"
    assert bool((scales.view(torch.uint8)[pad] == 127).all()), "a K tail's pad scale columns are not 2^0"


def test_a_padded_receive_reads_no_padding(device) -> None:
    """Rows past ``cu_seqlens[-1]`` (a sync-free receive's padding) hold indices that may point anywhere: they are
    neither read nor quantized, and the rows before them come out as without the padding."""
    cu = _cu(_GROUPS, device)
    total = sum(_GROUPS)
    source = torch.randn(total, 2688, device=device, dtype=torch.bfloat16)
    rows = torch.arange(total, device=device, dtype=torch.int32)
    padded = torch.cat([rows, torch.full((300,), 1 << 30, device=device, dtype=torch.int32)])
    plain, laid = quantize_rows(source, rows=rows, cu_seqlens=cu), quantize_rows(source, rows=padded, cu_seqlens=cu)
    torch.cuda.synchronize()
    assert torch.equal(laid[0][:total].view(torch.uint8), plain[0].view(torch.uint8)), "the rows moved with padding"


def test_packed_rows_widen_back_exactly(device) -> None:
    """Rows quantized with packed scales (DeepEP's layout) and widened back are the to_mx values of the rows, at a wider
    row width with zeros past the rows', and quantizing those values again gives them back unchanged."""
    generator = torch.Generator(device=device).manual_seed(_SEED)
    x = (torch.randn(1000, 2688, generator=generator, device=device) * 4).to(torch.bfloat16)
    q, packs = quantize_rows(x, packed=True)
    assert packs.dtype == torch.int32 and packs.shape == (1000, 21), f"packs {packs.dtype} {tuple(packs.shape)}"
    wide = blocked_mxfp8.dequantize_rows(q, packs, width=2816)
    q_ref, s_ref = to_mx(x.float(), 32, "rceil")
    values = q_ref.float().view(1000, -1, 32) * torch.exp2(s_ref.view(torch.uint8).float() - 127)[..., None]
    assert _differ(wide[:, :2688], values.view(1000, 2688).to(torch.bfloat16)) <= _MISMATCH_MAX, "values differ"
    assert not wide[:, 2688:].any(), "the columns past the rows are not zero"
    again = blocked_mxfp8.dequantize_rows(*quantize_rows(wide[:, :2688], packed=True))
    assert torch.equal(again, wide[:, :2688]), "quantizing the widened rows again moved them"


def test_weights_match_quack(device, dim: int, shape: tuple[int, int, int]) -> None:
    w = (torch.randn(*shape, device=device) * shape[1] ** -0.5).to(torch.bfloat16)
    q, scales = quantize_weights(w, dim)
    along_last = w.transpose(-2, -1).contiguous() if dim == -2 else w
    q_ref, s_ref = to_mx(along_last.reshape(-1, along_last.shape[-1]), 32, "rceil")
    ours = (q.transpose(-2, -1) if dim == -2 else q).reshape(-1, along_last.shape[-1])
    assert _differ(ours, q_ref) <= _MISMATCH_MAX, f"values differ from to_mx: {_differ(ours, q_ref):.2e}"
    groups, rows, sf_k = along_last.shape[0], along_last.shape[1], along_last.shape[2] // 32
    ref = pack_scale_2d_to_blocked_contig(s_ref.view(groups, rows, sf_k))
    read = torch.zeros(groups, rows, sf_k, dtype=torch.uint8, device=device)
    read = pack_scale_2d_to_blocked_contig(read + 1).bool()
    differ = _differ(scales.view(torch.uint8)[read], ref.view(torch.uint8)[read])
    assert differ <= _MISMATCH_MAX, f"scales differ: {differ:.2e}"


def _ffn_operands(device, rows=1500, groups=16, hidden=2688, width=1856):
    generator = torch.Generator(device=device).manual_seed(_SEED + rows)
    picks = torch.rand(rows, _TOP_K, generator=generator, device=device).argsort(dim=1)[:, :_TOP_K] % groups
    experts = torch.stack([picks[:, 0], *[(picks[:, 0] + k) % groups for k in range(1, _TOP_K)]], dim=1)
    weights = torch.rand(rows, _TOP_K, generator=generator, device=device)
    counts = tuple(int((experts == e).sum()) for e in range(groups))
    wire = torch.randn(rows, hidden + 128, generator=generator, device=device)
    up_w = torch.randn(groups, hidden, width, generator=generator, device=device) / hidden**0.5
    down_w = torch.randn(groups, width, hidden, generator=generator, device=device) / width**0.5
    dout = torch.randn(rows, hidden, generator=generator, device=device, dtype=torch.float64)
    return wire, weights, experts, up_w, down_w, counts, dout


def _ffn_run(device, *, dtype=torch.bfloat16, mxfp8=False, output_unused=False, fp64=False):
    wire, weights, experts, up_w, down_w, counts, dout = _ffn_operands(device)
    hidden = up_w.shape[1]
    x = wire.to(dtype)[:, :hidden].requires_grad_(True)
    w = weights.clone().requires_grad_(True)
    banks = [b.to(dtype).requires_grad_(True) for b in (up_w, down_w)]
    if fp64:
        out = torch.zeros(x.shape[0], hidden, device=device, dtype=dtype)
        for e in range(up_w.shape[0]):
            r, slot = torch.where(experts == e)
            y = torch.square(torch.relu(x[r] @ banks[0][e])) @ banks[1][e]
            out = out.index_add(0, r, y * w.double()[r, slot, None])
    else:
        sorted_idx, sorted_w, _, offs, inv_map, _ = sort_routing_by_expert(experts, w, up_w.shape[0], counts)
        out = expert_ffn(
            x, sorted_w, *banks, sorted_idx, offs, inv_map, "relu_sq", output_unused=output_unused, mxfp8=mxfp8
        )
    out.backward(dout.to(out.dtype))
    return [out.detach(), x.grad, w.grad, banks[0].grad, banks[1].grad]


def test_the_mxfp8_ffn_matches_fp64(device) -> None:
    fp64 = _ffn_run(device, dtype=torch.float64, fp64=True)
    bf16 = _ffn_run(device)
    mxfp8 = _ffn_run(device, mxfp8=True)
    for index, name in enumerate(("out", "dx", "dweights", "dup", "ddown")):
        ours, theirs = fro_rel_err(mxfp8[index], fp64[index]), fro_rel_err(bf16[index], fp64[index])
        log(f"  {name}: mxfp8 {ours:.2e}, bf16 {theirs:.2e}")
        assert theirs < ours <= _MXFP8_ERROR_MAX, f"{name}: mxfp8 {ours:.3e}, bf16 {theirs:.3e}"


def test_without_its_output_the_mxfp8_gradients_are_the_same(device) -> None:
    computed, unused = (_ffn_run(device, mxfp8=True, output_unused=o) for o in (False, True))
    for name, a, b in zip(("dx", "dweights", "dup", "ddown"), computed[1:], unused[1:], strict=True):
        assert torch.equal(a, b), f"{name} differs without the output: {fro_rel_err(b, a):.3e}"


def _poisoned_scale_buffers(lead, tiles, k, device):
    """Every scale buffer blocked_mxfp8 allocates, every byte 0xFF (e8m0's NaN), as unwritten memory may hold."""
    shape = (lead, tiles, -(-k // 128), 32, 4, 4)
    return torch.full(shape, 0xFF, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)


def test_unwritten_scale_bytes_never_reach_an_output(device) -> None:
    """The bytes no kernel writes (the M tail of a group's last tile, the N tail of a weight's last tile, and in the
    up projection's epilogue-written scales the K tail the down projection contracts over, 1856 = 58 blocks) are read
    only for output rows and columns the stores drop, or by MMA instructions quack skips on an MXFP8 K tail: with every
    scale buffer allocated as NaN, the output and every gradient are finite and the same bits."""
    clean = _ffn_run(device, mxfp8=True)
    with patch.object(blocked_mxfp8, "_scale_buffer", _poisoned_scale_buffers):
        poisoned = _ffn_run(device, mxfp8=True)
    for name, a, b in zip(("out", "dx", "dweights", "dup", "ddown"), clean, poisoned, strict=True):
        assert bool(torch.isfinite(b).all()), f"{name}: a NaN scale byte reached it"
        assert torch.equal(a, b), f"{name} moved with the unwritten scale bytes poisoned: {fro_rel_err(b, a):.3e}"


def test_the_control_with_one_read_scale_poisoned_fails(device) -> None:
    """A scale byte the up projection does read, set to NaN, must show in the output: the finiteness check sees it."""
    stock = blocked_mxfp8.quantize_rows

    def one_poisoned(*args, **kwargs):
        q, scales = stock(*args, **kwargs)
        scales.view(torch.uint8).view(-1)[0] = 0xFF  # row 0's first block, which group 0's first tile reads
        return q, scales

    with patch.object(moe_expert_ffn, "quantize_rows", one_poisoned):
        out = _ffn_run(device, mxfp8=True)[0]
    assert not bool(torch.isfinite(out).all()), "a NaN in a read scale did not reach the output"


def test_the_control_with_scales_one_tile_off_fails(device) -> None:
    """Rows' scales read from the next tile (the varlen offset without its per-group pad) must fail the fp64 check."""
    stock = blocked_mxfp8.quantize_rows

    def shifted(*args, **kwargs):
        q, scales = stock(*args, **kwargs)
        return q, torch.roll(scales.view(torch.uint8), 1, dims=1).view(scales.dtype)

    with patch.object(moe_expert_ffn, "quantize_rows", shifted):
        try:
            test_the_mxfp8_ffn_matches_fp64(device)
        except AssertionError:
            return
    raise AssertionError("the check passed with every scale read one tile off")


@gpu_test_main(exact_world_size=1, prefix="blocked_mxfp8")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for width in (2688, 1856):
        for gather in (True, False):
            record_check(
                checks,
                f"rows_match_quack[{width},gather={gather}]",
                functools.partial(test_rows_match_quack, device, width, gather),
            )
    record_check(
        checks, "a_padded_receive_reads_no_padding", functools.partial(test_a_padded_receive_reads_no_padding, device)
    )
    record_check(
        checks, "packed_rows_widen_back_exactly", functools.partial(test_packed_rows_widen_back_exactly, device)
    )
    for dim, shape in ((-2, (16, 2688, 1856)), (-2, (16, 1856, 2688)), (-1, (16, 2688, 1856)), (-1, (3, 200, 96))):
        record_check(
            checks,
            f"weights_match_quack[dim={dim},{'x'.join(map(str, shape))}]",
            functools.partial(test_weights_match_quack, device, dim, shape),
        )
    warm_expert_ffn(16, 2688, 1856, _TOP_K, "relu_sq", device, mxfp8=True)
    record_check(checks, "the_mxfp8_ffn_matches_fp64", functools.partial(test_the_mxfp8_ffn_matches_fp64, device))
    record_check(
        checks,
        "without_its_output_the_mxfp8_gradients_are_the_same",
        functools.partial(test_without_its_output_the_mxfp8_gradients_are_the_same, device),
    )
    record_check(
        checks,
        "unwritten_scale_bytes_never_reach_an_output",
        functools.partial(test_unwritten_scale_bytes_never_reach_an_output, device),
    )
    record_check(
        checks,
        "the_control_with_one_read_scale_poisoned_fails",
        functools.partial(test_the_control_with_one_read_scale_poisoned_fails, device),
    )
    record_check(
        checks,
        "the_control_with_scales_one_tile_off_fails",
        functools.partial(test_the_control_with_scales_one_tile_off_fails, device),
    )
    return {"checks": checks}


if __name__ == "__main__":
    if not supports_quack_expert_ffn(torch.device("cuda"), "relu_sq"):
        log("SKIP: quack's block-scaled grouped GEMMs and the expert FFN's configs are SM100/SM103 (B200, B300) only")
        sys.exit(0)
    run()
