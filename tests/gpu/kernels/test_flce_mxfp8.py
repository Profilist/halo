#!/usr/bin/env python
"""The fused loss's MXFP8 head GEMMs (HALO_FLCE_MXFP8) at Lightning's head, with a quarter of the rows unlabelled and
with every row labelled: under ``dx`` the loss is bf16's bit for bit and the input gradient within fp8's error; under
``1`` the loss moves by fp8's logits error too; both leave the unlabelled rows' gradient zero and the head gradient on
bf16 products of bf16's own operands. Each mode's time against bf16 is logged."""

import functools
from unittest.mock import patch

import torch

from halo.model_loading.liger import cross_entropy
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

ROWS, HIDDEN, VOCAB = 36864, 2688, 131072
# e4m3 rounds each operand to ~3%, ~4% on a product.
_FP8_TOL = 0.1
# The logits' fp8 error on the mean loss over random rows.
_LOSS_TOL = 5e-3


def _case(unlabelled: int):
    generator = torch.Generator(device="cuda").manual_seed(0)
    hidden = torch.randn(ROWS, HIDDEN, generator=generator, device="cuda").bfloat16().requires_grad_(True)
    weight = (torch.randn(VOCAB, HIDDEN, generator=generator, device="cuda") * HIDDEN**-0.5).bfloat16()
    target = torch.randint(0, VOCAB, (ROWS,), generator=generator, device="cuda")
    target[:unlabelled] = -100
    return hidden, weight.requires_grad_(True), target


def _forward(mode, hidden, weight, target):
    """``(loss, input grad, head grad)`` and the ms one call takes under ``mode``."""

    def call():
        with patch.object(cross_entropy, "FLCE_MXFP8", mode), torch.no_grad():
            return cross_entropy._labelled_rows_forward(
                hidden,
                weight,
                target,
                ignore_index=-100,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="mean",
                softcap=None,
                accum_dtype=torch.float32,
                return_token_accuracy=False,
                return_predicted_tokens=False,
                chunk_mem_const=cross_entropy.fused_loss_chunk_budget(ROWS, weight),
            )

    loss, _, _, _, grad_input, grad_weight, _ = call()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(3):
        call()
    end.record()
    torch.cuda.synchronize()
    return (loss, grad_input, grad_weight), start.elapsed_time(end) / 3


def test_a_mode_against_bf16(mode, unlabelled) -> None:
    case = _case(unlabelled)
    (loss, grad_input, grad_weight), bf16_ms = _forward("0", *case)
    (mx_loss, mx_input, mx_weight), mx_ms = _forward(mode, *case)
    loss_shift = abs(mx_loss.item() - loss.item()) / loss.item()
    errors = {"input": fro_rel_err(mx_input, grad_input), "head": fro_rel_err(mx_weight, grad_weight)}
    log(f"  {mode} unlabelled {unlabelled}: {mx_ms:.2f} vs bf16 {bf16_ms:.2f} ms, loss {loss_shift:.2e}, {errors}")
    assert torch.equal(mx_loss, loss) if mode == "dx" else 0 < loss_shift <= _LOSS_TOL, f"loss moved {loss_shift:.2e}"
    assert 0 < errors["input"] <= _FP8_TOL, f"input gradient rel-L2 {errors['input']:.3e}"
    # The head gradient reads the logits' gradient, which moves only with the logits.
    assert errors["head"] == 0 if mode == "dx" else errors["head"] <= _FP8_TOL, f"head rel-L2 {errors['head']:.3e}"
    assert not mx_input[:unlabelled].any(), "an unlabelled row took a gradient"


@gpu_test_main(exact_world_size=1, prefix="flce_mxfp8")
def run(ctx):
    checks: dict[str, bool] = {}
    for mode in ("dx", "1"):
        for unlabelled in (ROWS // 4, 0):
            name = f"{mode}_against_bf16[unlabelled={unlabelled}]"
            record_check(checks, name, functools.partial(test_a_mode_against_bf16, mode, unlabelled))
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        log("SKIP: cuBLASLt's MXFP8 GEMMs are SM100/SM103 (B200, B300) only")
        raise SystemExit(0)
    run()
