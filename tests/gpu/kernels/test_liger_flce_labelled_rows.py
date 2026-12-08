#!/usr/bin/env python
"""Halo's fused-loss forward over the labelled rows alone gives Liger's loss, token accuracy and predicted tokens, an
input gradient zero on the unlabelled rows and Liger's bits on the rest, and a head gradient as close to fp64 as
Liger's, in sum and mean, with an fp32 accumulator, a softcap, a frozen head or no input gradient; with every row
labelled it is Liger's bit for bit, its head gradient written whole over an uninitialized buffer. It reads the device
once, and its cross-entropy kernel compiles one binary for every label count, where Liger's compiles one per
divisibility class."""

import warnings

import liger_kernel.ops.cross_entropy as liger_ce_ops
import liger_kernel.ops.fused_linear_cross_entropy as liger_flce_ops
import torch
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import fused_loss_chunk_budget, patch_liger_flce, warm_labelled_rows_loss
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

LIGER_FORWARD = liger_flce_ops.fused_linear_cross_entropy_forward
LIGER_KERNEL = liger_ce_ops.liger_cross_entropy_kernel
# Lightning's head; two documents per row, each with a masked prompt prefix, the shifted last token unlabelled: 671
# labelled rows, which the default granule pads to 1,024 of the 2,048.
ROWS, HIDDEN, VOCAB = 2048, 2688, 131072
# Each labelled row alone, and the default granule.
GRANULES = (1, cross_entropy.LABELLED_ROW_GRANULE)


def _case(labelled: str = "prompts"):
    generator = torch.Generator(device="cuda").manual_seed(0)
    hidden = torch.randn(ROWS, HIDDEN, generator=generator, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(VOCAB, HIDDEN, generator=generator, device="cuda") * 0.02).to(torch.bfloat16)
    target = torch.randint(0, VOCAB, (ROWS,), generator=generator, device="cuda")
    if labelled == "prompts":
        target[:700] = -100
        target[1024:1700] = -100
        target[-1] = -100
    elif labelled == "none":
        target[:] = -100
    return hidden, weight, target


def _run(
    hidden, weight, target, *, halo_forward: bool, frozen_head=False, input_grad=True, granule=GRANULES[-1], **options
):
    """``(loss, token accuracy, predicted tokens, input grad, head grad)`` and whether Halo's forward ran; Liger's run
    takes Liger's own forward and kernel."""
    calls = []
    labelled_rows_forward = cross_entropy._labelled_rows_forward

    def counted(*args, **kwargs):
        calls.append(args[0].shape)
        return labelled_rows_forward(*args, **kwargs)

    patch_liger_flce()
    if not halo_forward:
        liger_flce_ops.fused_linear_cross_entropy_forward = LIGER_FORWARD
        liger_flce_ops.liger_cross_entropy_kernel = LIGER_KERNEL
    cross_entropy._labelled_rows_forward = counted
    default_granule, cross_entropy.LABELLED_ROW_GRANULE = cross_entropy.LABELLED_ROW_GRANULE, granule
    try:
        hidden = hidden.detach().clone().requires_grad_(input_grad)
        weight = weight.detach().clone().requires_grad_(not frozen_head)
        result = liger_fused_linear_cross_entropy(
            hidden,
            weight,
            target,
            chunk_mem_const=fused_loss_chunk_budget(ROWS, weight),
            return_token_accuracy=True,
            return_predicted_tokens=True,
            **{"reduction": "sum", **options},
        )
        if input_grad or not frozen_head:
            result.loss.backward()
    finally:
        cross_entropy._labelled_rows_forward = labelled_rows_forward
        cross_entropy.LABELLED_ROW_GRANULE = default_granule
        patch_liger_flce()
    outputs = (result.loss.detach(), result.token_accuracy, result.predicted_tokens, hidden.grad, weight.grad)
    return outputs, bool(calls)


# (reduction, accum_dtype, softcap, frozen head, input needs grad): the causal-LM loss in sum and mean,
# fused_head_ce_sum's fp32 accumulator, softcap and frozen head, a frozen backbone under a trained head, and no grad.
OPTIONS = (
    ("sum", None, None, False, True),
    ("mean", None, None, False, True),
    ("sum", torch.float32, None, False, True),
    ("sum", torch.float32, 30.0, True, True),
    ("mean", None, None, False, False),
    ("sum", None, None, True, False),
)


def test_labelled_rows_give_liger_loss_and_gradients(
    reduction, accum_dtype, softcap, frozen_head, input_grad, granule
) -> None:
    hidden, weight, target = _case()
    options = {"reduction": reduction, "accum_dtype": accum_dtype, "softcap": softcap}
    shape = {"frozen_head": frozen_head, "input_grad": input_grad, "granule": granule}
    liger, liger_ran_halo = _run(hidden, weight, target, halo_forward=False, **shape, **options)
    halo, halo_ran_halo = _run(hidden, weight, target, halo_forward=True, **shape, **options)
    assert halo_ran_halo and not liger_ran_halo, "the forward under test is not the one that ran"
    assert fro_rel_err(halo[0], liger[0]) < 1e-6, (halo[0], liger[0])
    assert torch.equal(halo[1], liger[1]) and torch.equal(halo[2], liger[2])
    unlabelled = target == -100
    if not input_grad:
        assert halo[3] is None and liger[3] is None
        if not frozen_head:
            # Liger gives a frozen backbone no head gradient; Halo gives the one a trained backbone's step takes.
            trained = _run(hidden, weight, target, halo_forward=True, granule=granule, **options)[0]
            assert liger[4] is None and torch.equal(halo[4], trained[4])
        return
    assert torch.count_nonzero(halo[3][unlabelled]) == 0
    assert torch.equal(halo[3][~unlabelled], liger[3][~unlabelled]), "a labelled row's input gradient moved"
    if frozen_head:
        assert halo[4] is None and liger[4] is None
        return
    probs = torch.softmax(hidden.double() @ weight.double().t(), dim=-1)
    probs[~unlabelled, target[~unlabelled]] -= 1
    probs[unlabelled] = 0
    exact_head = (probs.t() @ hidden.double()) / ((~unlabelled).sum() if reduction == "mean" else 1)
    assert fro_rel_err(halo[4], exact_head) <= 1.01 * fro_rel_err(liger[4], exact_head)


def test_every_row_labelled_is_liger_bit_for_bit() -> None:
    hidden, weight, target = _case("all")
    halo, ran = _run(hidden, weight, target, halo_forward=True)
    assert ran
    for got, want in zip(halo, _run(hidden, weight, target, halo_forward=False)[0], strict=True):
        assert torch.equal(got, want)


def test_no_row_labelled_gives_zero() -> None:
    hidden, weight, target = _case("none")
    (loss, accuracy, predicted, grad_input, grad_weight), ran = _run(hidden, weight, target, halo_forward=True)
    assert ran
    # Liger divides the accuracy by the zero count; a rank with no labelled row reports zero instead.
    assert loss.item() == 0.0 and accuracy.item() == 0.0 and (predicted == -1).all()
    assert torch.count_nonzero(grad_input) == 0 and torch.count_nonzero(grad_weight) == 0


def test_the_head_gradient_overwrites_its_uninitialized_buffer() -> None:
    """The head gradient's buffer starts uninitialized and the first chunk's GEMM (beta 0) writes it whole: with NaN
    left where it is allocated, in the bf16 and the fp32 accumulator alike, it is the gradient of a clean allocation."""
    hidden, weight, target = _case()
    for accum_dtype in (None, torch.float32):
        clean = _run(hidden, weight, target, halo_forward=True, accum_dtype=accum_dtype)[0][4]
        for dtype in (torch.bfloat16, torch.float32):
            poison = torch.full((VOCAB, HIDDEN), float("nan"), dtype=dtype, device="cuda")
            del poison
        poisoned = _run(hidden, weight, target, halo_forward=True, accum_dtype=accum_dtype)[0][4]
        assert bool(poisoned.isfinite().all()) and torch.equal(poisoned, clean), accum_dtype


def test_reads_the_device_once() -> None:
    hidden, weight, target = _case()
    patch_liger_flce()
    hidden = hidden.detach().requires_grad_(True)
    torch.cuda.synchronize()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            liger_fused_linear_cross_entropy(hidden, weight, target, reduction="sum")
        finally:
            torch.cuda.set_sync_debug_mode("default")
    syncs = [str(warning.message) for warning in caught if "called a synchronizing" in str(warning.message)]
    assert len(syncs) == 1, syncs


class _Head(torch.nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias=False, device="cuda", dtype=torch.bfloat16)
        self.lm_head.weight.data.copy_(weight)

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.lm_head


def test_the_warm_up_compiles_what_a_step_runs() -> None:
    """After the load-time warm-up, a causal-LM loss over padded labelled rows compiles no cross-entropy kernel."""
    hidden, weight, target = _case()
    kernel = cross_entropy._CROSS_ENTROPY_KERNEL
    kernel.device_caches.clear()
    warm_labelled_rows_loss(_Head(weight))
    device = torch.cuda.current_device()
    warm = len(kernel.device_caches[device][0])
    patch_liger_flce()
    leaf = hidden.detach().requires_grad_(True)
    liger_fused_linear_cross_entropy(
        leaf, weight.detach().requires_grad_(True), target, reduction="sum", return_token_accuracy=True
    ).loss.backward()
    assert warm >= 1 and len(kernel.device_caches[device][0]) == warm, "a step compiled a kernel the warm-up left cold"


def _launch(kernel, count: int) -> None:
    logits = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
    kernel[(4,)](
        X_ptr=logits,
        X_stride=4096,
        Y_ptr=torch.randint(0, 4096, (4,), device="cuda"),
        Y_stride=1,
        weight_ptr=None,
        loss_ptr=torch.zeros(4, device="cuda"),
        z_loss_ptr=None,
        loss_stride=1,
        token_accuracy_ptr=None,
        token_accuracy_stride=0,
        predicted_tokens_ptr=None,
        predicted_tokens_stride=0,
        n_cols=4096,
        n_non_ignore=count,
        sum_non_ignore_weight=count,
        weight_sum=0.0,
        ignore_index=-100,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="sum",
        softcap=None,
        RETURN_Z_LOSS=False,
        RETURN_TOKEN_ACCURACY=False,
        RETURN_PREDICTED_TOKENS=False,
        BLOCK_SIZE=4096,
        HAS_WEIGHT=False,
        HAS_SOFTCAPPING=False,
        HAS_GRADIENTS=True,
    )


def test_no_label_count_compiles_a_second_binary() -> None:
    """Counts of each class Triton tells apart (divisible by 16, 1, neither) after a warm-up on one of them."""
    device = torch.cuda.current_device()
    compiled = {}
    for name, kernel in (("liger", LIGER_KERNEL), ("halo", cross_entropy._CROSS_ENTROPY_KERNEL)):
        kernel.device_caches.clear()
        _launch(kernel, 26767)
        warm = len(kernel.device_caches[device][0])
        for count in (26768, 1, 33, 4096):
            _launch(kernel, count)
        compiled[name] = len(kernel.device_caches[device][0]) - warm
    # The control: Liger's own kernel compiles mid-run, so the check can see it.
    assert compiled["liger"] > 0, compiled
    assert compiled["halo"] == 0, compiled


@gpu_test_main(exact_world_size=1, prefix="liger_flce_labelled_rows", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for reduction, accum_dtype, softcap, frozen_head, input_grad in OPTIONS:
        for granule in GRANULES:
            record_check(
                checks,
                f"labelled_rows_give_liger_loss_and_gradients[{reduction},{accum_dtype},{softcap},{frozen_head},"
                f"{input_grad},{granule}]",
                lambda: test_labelled_rows_give_liger_loss_and_gradients(
                    reduction, accum_dtype, softcap, frozen_head, input_grad, granule
                ),
            )
    record_check(checks, "every_row_labelled_is_liger_bit_for_bit", test_every_row_labelled_is_liger_bit_for_bit)
    record_check(checks, "no_row_labelled_gives_zero", test_no_row_labelled_gives_zero)
    record_check(
        checks,
        "the_head_gradient_overwrites_its_uninitialized_buffer",
        test_the_head_gradient_overwrites_its_uninitialized_buffer,
    )
    record_check(checks, "reads_the_device_once", test_reads_the_device_once)
    record_check(checks, "the_warm_up_compiles_what_a_step_runs", test_the_warm_up_compiles_what_a_step_runs)
    record_check(checks, "no_label_count_compiles_a_second_binary", test_no_label_count_compiles_a_second_binary)
    return {"checks": checks}


if __name__ == "__main__":
    run()
