#!/usr/bin/env python
"""A receive kept as packed MXFP8 rows (``HALO_EP_MXFP8_RECV_CACHE``): the quack expert FFN handed its NaN carrier gathers
the packed rows into the up projection (``gather_mxfp8_rows``) and dequantizes them only for the up weight's gradient, and
gives the output, input gradient, routing-weight gradient and both expert weight gradients of the widened bf16 rows bit
for bit, on the MXFP8 operands and on bf16 ones."""

import torch

from halo.kernels.lowp.blocked_mxfp8 import dequantize_rows, nan_carrier, quantize_rows
from halo.kernels.moe_expert_ffn import expert_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

# Lightning at ep8: 16 local experts, hidden 2688 on DeepEP's 2816-wide wire, expert width 1856, top-6.
G, ROWS, H, WIRE, M, K = 16, 6144, 2688, 2816, 1856, 6


def _run(rows: torch.Tensor, packed, weights, up_w, down_w, experts, grad_out, *, mxfp8: bool):
    """``(out, dx, dw, du, dd)`` of the expert FFN over ``rows``, carrying ``packed`` when given."""
    x = rows.detach().requires_grad_(True)
    if packed is not None:
        x._halo_mxfp8_recv = packed
    w, u, d = (t.detach().clone().requires_grad_(True) for t in (weights, up_w, down_w))
    counts = tuple(torch.bincount(experts[experts >= 0], minlength=G).tolist())
    sort = sort_routing_by_expert(experts, w, G, counts)
    out = expert_ffn(
        x, sort.sorted_weights, u, d, sort.sorted_token_idx, sort.offs, sort.inv_map, "relu_sq", mxfp8=mxfp8
    )
    out.backward(grad_out)
    return out, x.grad, w.grad, u.grad, d.grad


@gpu_test_main(exact_world_size=1, prefix="moe_mxfp8_receive")
def run(ctx):
    torch.manual_seed(0)
    device = ctx.device
    q, packs = quantize_rows(torch.randn(ROWS, H, device=device, dtype=torch.bfloat16), packed=True)
    # As the dispatch widens a received MXFP8 payload: at the wire width, sliced back to the hidden width.
    widened = dequantize_rows(q, packs, width=WIRE)[:, :H]
    carrier = nan_carrier((ROWS, H), torch.bfloat16, device)
    up_w = (torch.randn(G, H, M, device=device) * H**-0.5).bfloat16()
    down_w = (torch.randn(G, M, H, device=device) * M**-0.5).bfloat16()
    weights = torch.rand(ROWS, K, device=device, dtype=torch.float32)
    experts = torch.randint(-G, G, (ROWS, K), device=device).clamp(min=-1)
    grad_out = torch.randn(ROWS, H, device=device, dtype=torch.bfloat16)

    checks = {"carrier_holds_one_element": carrier.untyped_storage().nbytes() == 2 and carrier.stride() == (0, 0)}
    for mxfp8 in (True, False):
        reference = _run(widened, None, weights, up_w, down_w, experts, grad_out, mxfp8=mxfp8)
        kept = _run(carrier, (q, packs), weights, up_w, down_w, experts, grad_out, mxfp8=mxfp8)
        same = {
            name: torch.equal(a, b)
            for name, a, b in zip(("out", "dx", "dw", "du", "dd"), kept, reference, strict=True)
        }
        finite = all(bool(t.isfinite().all()) for t in kept)
        log(f"mxfp8={mxfp8}: " + " ".join(f"{name}={value}" for name, value in same.items()) + f" finite={finite}")
        checks[f"{'mxfp8' if mxfp8 else 'bf16'}_operands_bitwise"] = all(same.values()) and finite
    return {"checks": checks}


if __name__ == "__main__":
    run()
