"""Weight gradients a GEMM's backward leaves for later: the dX/dW split of a backward, so a transfer that needs only
the input gradients starts before the weight GEMMs and runs beside them. One window at a time collects them, opened
and taken inside a backward."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch

# The open window's queued computations; None while no backward collects.
_window: list[Callable[[], None]] | None = None


def _run(queued: list[Callable[[], None]]) -> None:
    while queued:
        queued.pop(0)()


def _close_at_backward_end(queued: list[Callable[[], None]]) -> None:
    global _window
    if _window is queued:
        _window = None
    _run(queued)


def open_weight_grad_window() -> None:
    """Collect the weight gradients GEMM backwards defer until :func:`take_deferred_weight_grads`; call from inside a
    backward. A window nothing takes closes when that backward ends, computing what it holds, so no gradient is lost."""
    global _window
    if _window is not None:
        _run(_window)
    _window = []
    torch.autograd.Variable._execution_engine.queue_callback(partial(_close_at_backward_end, _window))


def has_deferred_weight_grads() -> bool:
    """Whether an open window holds weight gradients not yet computed, which its backward's end would accumulate."""
    return bool(_window)


def take_deferred_weight_grads() -> Callable[[], None] | None:
    """Close the window: one callable computing what it deferred in queue order, each gradient accumulated into its
    weight, or None when nothing was deferred."""
    global _window
    queued, _window = _window, None
    return partial(_run, queued) if queued else None


def _accumulate(weight: torch.Tensor, compute: Callable[[], torch.Tensor]) -> None:
    """``weight.grad += compute()`` as autograd's accumulation does it, in the weight's layout."""
    grad = compute()
    if grad.stride() != weight.stride():
        grad = torch.empty_like(weight).copy_(grad)
    if weight.grad is None:
        weight.grad = grad
    else:
        weight.grad.add_(grad)


def defer_weight_grad(node, input_index: int, compute: Callable[[], torch.Tensor]) -> bool:
    """Queue ``compute``, the gradient of input ``input_index`` of the running backward ``node``, to accumulate into
    that input when the window is taken. False, leaving it to the caller, unless a window is open and the input is a
    hook-free leaf this backward accumulates into (not under ``torch.autograd.grad`` or a double backward)."""
    if _window is None or torch.is_grad_enabled():
        return False
    accumulate = node.next_functions[input_index][0]
    if not isinstance(accumulate, torch._C._functions.AccumulateGrad):
        return False
    try:
        accumulates = torch._C._will_engine_execute_node(accumulate)
    except RuntimeError:
        # torch.autograd.grad differentiating this leaf: the engine captures its gradient, and refuses to say so.
        return False
    if not accumulates:
        return False
    weight = accumulate.variable
    if weight._backward_hooks or weight._post_accumulate_grad_hooks:
        return False
    _window.append(partial(_accumulate, weight, compute))
    return True
