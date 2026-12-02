#!/usr/bin/env python
"""Halo's Liger fused linear cross-entropy on short rows: the replaced backward scales the gradients bit for bit as
Liger's own does and asks the device nothing (``torch.cuda.set_sync_debug_mode("error")`` would raise on a sync),
and one chunk gives Liger's loss with a head gradient within bf16 rounding of the chunked one, closer to fp64."""

import liger_kernel.ops.fused_linear_cross_entropy as liger_flce_ops
import torch
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.model_loading.liger.cross_entropy import fused_loss_chunk_budget, patch_liger_flce_backward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

LIGER_BACKWARD = liger_flce_ops.fused_linear_cross_entropy_backward
# Lightning's head at a 1,024-token row, its last token unlabelled as a shifted row's is.
ROWS, HIDDEN, VOCAB = 1024, 2688, 131072


def _case():
    generator = torch.Generator(device="cuda").manual_seed(0)
    hidden = torch.randn(ROWS, HIDDEN, generator=generator, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(VOCAB, HIDDEN, generator=generator, device="cuda") * 0.02).to(torch.bfloat16)
    target = torch.randint(0, VOCAB, (ROWS,), generator=generator, device="cuda")
    target[-1] = -100
    return hidden, weight, target


def _loss_and_grads(hidden, weight, target, chunk_mem_const: int, grad_scale: float, *, sync_free_backward=False):
    """The forward reads its label count on the host, so only the backward runs under the sync check."""
    hidden, weight = hidden.detach().clone().requires_grad_(True), weight.detach().clone().requires_grad_(True)
    loss = liger_fused_linear_cross_entropy(hidden, weight, target, reduction="sum", chunk_mem_const=chunk_mem_const)
    scaled = loss * grad_scale
    torch.cuda.synchronize()
    if sync_free_backward:
        torch.cuda.set_sync_debug_mode("error")
    try:
        scaled.backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    return loss.detach(), hidden.grad, weight.grad


def test_backward_matches_liger_without_a_sync() -> None:
    hidden, weight, target = _case()
    # The control: Liger's own backward syncs, so the check below can see one.
    liger_flce_ops.fused_linear_cross_entropy_backward = LIGER_BACKWARD
    try:
        _loss_and_grads(hidden, weight, target, 1, 1.0, sync_free_backward=True)
    except RuntimeError as error:
        assert "synchroniz" in str(error), error
    else:
        raise AssertionError("Liger's own backward ran with no sync, so the check proves nothing")
    for grad_scale in (1.0, 1 / 977):
        liger_flce_ops.fused_linear_cross_entropy_backward = LIGER_BACKWARD
        expected = _loss_and_grads(hidden, weight, target, 1, grad_scale)
        patch_liger_flce_backward()
        got = _loss_and_grads(hidden, weight, target, 1, grad_scale, sync_free_backward=True)
        for a, b in zip(expected, got, strict=True):
            assert torch.equal(a, b), f"grad_output {grad_scale}: the replaced backward scaled differently"


def test_one_chunk_keeps_the_loss_and_tightens_the_head_gradient() -> None:
    hidden, weight, target = _case()
    budget = fused_loss_chunk_budget(ROWS, weight)
    assert budget > 1
    chunked = _loss_and_grads(hidden, weight, target, 1, 1.0)
    one = _loss_and_grads(hidden, weight, target, budget, 1.0)
    assert fro_rel_err(one[0], chunked[0]) < 1e-6, fro_rel_err(one[0], chunked[0])
    assert fro_rel_err(one[1], chunked[1]) < 1e-2, fro_rel_err(one[1], chunked[1])
    logits = hidden.double() @ weight.double().t()
    probs = torch.softmax(logits, dim=-1)
    labelled = target != -100
    probs[labelled, target[labelled]] -= 1
    probs[~labelled] = 0
    exact_head = probs.t() @ hidden.double()
    assert fro_rel_err(one[2], exact_head) <= fro_rel_err(chunked[2], exact_head)


@gpu_test_main(exact_world_size=1, prefix="liger_flce_short_rows", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "backward_matches_liger_without_a_sync", test_backward_matches_liger_without_a_sync)
    record_check(
        checks,
        "one_chunk_keeps_the_loss_and_tightens_the_head_gradient",
        test_one_chunk_keeps_the_loss_and_tightens_the_head_gradient,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
