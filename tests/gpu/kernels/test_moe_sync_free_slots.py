#!/usr/bin/env python
"""A sync-free receive on the quack expert FFN: its sort's slots past ``offs[-1]`` left unwritten and its gather-reduce
skipping the rows from ``valid_rows`` on give the zero-filled sort's output, input gradient, routing-weight gradient and
expert weight gradients bit for bit on the received rows, with the unwritten memory poisoned (out-of-range indices, NaN
weights), eagerly and inside a CUDA graph, on the worst-case slots and on the opt-in bounded ones."""

import torch

from halo.kernels.moe_expert_ffn import expert_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

# Lightning at ep8: 16 local experts, hidden 2688, expert width 1856, top-6; a receive bound of 4096 rows (512 tokens
# per rank) of which 2280 arrived.
G, ROWS, VALID, H, M, K, EP = 16, 4096, 2280, 2688, 1856, 6, 8


def _poison(n_slots: int, device: torch.device) -> None:
    """Fill and free blocks of the sort's output sizes, so its uninitialized outputs read them back."""
    blocks = [
        torch.full((n_slots,), 2**40, dtype=torch.long, device=device),
        torch.full((n_slots,), float("nan"), dtype=torch.float32, device=device),
        torch.full((n_slots,), 2**40, dtype=torch.long, device=device),
        torch.full((ROWS, H), float("nan"), dtype=torch.bfloat16, device=device),
    ]
    del blocks  # stream-ordered: the next allocations of these sizes on this stream take these blocks back


def _run(inputs, experts, valid_rows, grad_out, *, padded: bool, max_slots: int | None = None):
    """``(out, dx, dw, du, dd, slots)``: the zero-filled sort and ungated gather-reduce (``padded`` off) or the
    unwritten tail and gated gather-reduce."""
    x, weights, up_w, down_w = (t.detach().clone().requires_grad_(True) for t in inputs)
    sort = sort_routing_by_expert(experts, weights, G, None, valid_rows, max_slots=max_slots, zero_tail=not padded)
    out = expert_ffn(
        x,
        sort.sorted_weights,
        up_w,
        down_w,
        sort.sorted_token_idx,
        sort.offs,
        sort.inv_map,
        "relu_sq",
        valid_rows=valid_rows if padded else None,
    )
    out.backward(grad_out)
    return out, x.grad, weights.grad, up_w.grad, down_w.grad, sort.sorted_token_idx.shape[0]


def _matches(name: str, got, reference) -> bool:
    out, dx, dw, du, dd, _ = got
    ref_out, ref_dx, ref_dw, ref_du, ref_dd, _ = reference
    same = {
        "out": torch.equal(out[:VALID], ref_out[:VALID]),
        "dx": torch.equal(dx[:VALID], ref_dx[:VALID]),
        "dw": torch.equal(dw[:VALID], ref_dw[:VALID]),
        "du": torch.equal(du, ref_du),
        "dd": torch.equal(dd, ref_dd),
    }
    log(f"{name}: slots {got[5]} | " + " ".join(f"{key}={value}" for key, value in same.items()))
    return all(same.values())


@gpu_test_main(exact_world_size=1, prefix="moe_sync_free_slots")
def run(ctx):
    torch.manual_seed(0)
    device = ctx.device
    x = torch.randn(ROWS, H, device=device, dtype=torch.bfloat16)
    up_w = (torch.randn(G, H, M, device=device) * H**-0.5).bfloat16()
    down_w = (torch.randn(G, M, H, device=device) * M**-0.5).bfloat16()
    weights = torch.rand(ROWS, K, device=device, dtype=torch.float32)
    # A quarter of the received slots local, the rest DeepEP's -1; the rows past the received count hold garbage ids.
    experts = torch.randint(-(3 * G), G, (ROWS, K), device=device).clamp(min=-1)
    experts[VALID:] = torch.randint(0, G, (ROWS - VALID, K), device=device)
    valid_rows = torch.tensor([VALID], dtype=torch.int32, device=device)
    grad_out = torch.randn(ROWS, H, device=device, dtype=torch.bfloat16)
    inputs = (x, weights, up_w, down_w)

    reference = _run(inputs, experts, valid_rows, grad_out, padded=False)
    _poison(ROWS * K, device)
    worst = _run(inputs, experts, valid_rows, grad_out, padded=True)
    bound = 3 * (ROWS // EP) * K
    _poison(bound, device)
    bounded = _run(inputs, experts, valid_rows, grad_out, padded=True, max_slots=bound)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        _run(inputs, experts, valid_rows, grad_out, padded=True)
    torch.cuda.current_stream(device).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _poison(ROWS * K, device)
        graphed = _run(inputs, experts, valid_rows, grad_out, padded=True)
    graph.replay()
    torch.cuda.synchronize(device)

    checks = {
        "worst_case_slots_bitwise": _matches("worst case", worst, reference) and worst[5] == ROWS * K,
        "bounded_slots_bitwise": _matches("bounded", bounded, reference) and bounded[5] == bound,
        "graphed_bitwise": _matches("graphed", graphed, reference),
    }
    return {"checks": checks}


if __name__ == "__main__":
    run()
