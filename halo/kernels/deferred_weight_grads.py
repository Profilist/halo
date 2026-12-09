"""Weight gradients a GEMM's backward leaves for later: the dX/dW split of a backward, so a transfer that needs only
the input gradients starts before the weight GEMMs and runs beside them. One window at a time collects them, opened
and taken inside a backward."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from functools import partial

import torch

# The open window's queued computations; None while no backward collects.
_window: list[Callable[[], None]] | None = None
# Active capture target set under torch.autograd.grad (CUDA graph backward): maps param id -> captured gradient.
_captured_grads: dict[int, torch.Tensor | None] | None = None


def _run(queued: list[Callable[[], None]]) -> None:
    while queued:
        queued.pop(0)()


def _close_at_backward_end(queued: list[Callable[[], None]]) -> None:
    global _window
    if _window is queued:
        _window = None
    _run(queued)


@contextlib.contextmanager
def capture_deferred_weight_grads(targets: list[torch.Tensor]) -> Iterator[dict[int, torch.Tensor | None]]:
    """Collect deferred weight gradients for ``targets`` inside a ``torch.autograd.grad`` call (such as a CUDA graph
    backward capture) where autograd captures leaf gradients instead of running ``AccumulateGrad``. A window opened
    inside is computed by the scope's end, or dropped where the scope raises, as its layer's backward then runs again
    eagerly; one open outside it is set aside meanwhile, so neither takes the other's gradients."""
    global _captured_grads, _window
    prev_grads, outer = _captured_grads, _window
    captured: dict[int, torch.Tensor | None] = {id(t): None for t in targets}
    _captured_grads, _window = captured, None
    try:
        yield captured
    except BaseException:
        _captured_grads, _window = prev_grads, outer
        raise
    queued, _window, _captured_grads = _window, outer, prev_grads
    if queued:
        _run(queued)


def is_capturing_deferred_weight_grads() -> bool:
    """Whether a :func:`capture_deferred_weight_grads` scope is active."""
    return _captured_grads is not None


def open_weight_grad_window(*, queue_callback: bool = True) -> None:
    """Collect the weight gradients GEMM backwards defer until :func:`take_deferred_weight_grads`; call from inside a
    backward. A window nothing takes closes when that backward ends, computing what it holds, so no gradient is lost."""
    global _window
    if _window is not None:
        _run(_window)
    _window = []
    if queue_callback and _captured_grads is None:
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


def _capture_grad(
    captured: dict[int, torch.Tensor | None], weight: torch.Tensor, compute: Callable[[], torch.Tensor]
) -> None:
    grad = compute()
    if grad.stride() != weight.stride():
        grad = torch.empty_like(weight).copy_(grad)
    prev = captured.get(id(weight))
    captured[id(weight)] = grad if prev is None else prev + grad


def defer_weight_grad(node, input_index: int, compute: Callable[[], torch.Tensor]) -> bool:
    """Queue ``compute``, the gradient of input ``input_index`` of the running backward ``node``, to accumulate into
    that input when the window is taken. False, leaving it to the caller, unless a window is open and the input is a
    hook-free leaf this backward accumulates into (or a target of :func:`capture_deferred_weight_grads`)."""
    if _window is None or torch.is_grad_enabled():
        return False
    accumulate = node.next_functions[input_index][0]
    if not isinstance(accumulate, torch._C._functions.AccumulateGrad):
        return False
    weight = accumulate.variable
    if _captured_grads is not None:
        if id(weight) not in _captured_grads:
            return False
        if weight._backward_hooks or weight._post_accumulate_grad_hooks:
            return False
        _window.append(partial(_capture_grad, _captured_grads, weight, compute))
        return True
    try:
        accumulates = torch._C._will_engine_execute_node(accumulate)
    except RuntimeError:
        # torch.autograd.grad differentiating this leaf: the engine captures its gradient, and refuses to say so.
        return False
    if not accumulates:
        return False
    if weight._backward_hooks or weight._post_accumulate_grad_hooks:
        return False
    _window.append(partial(_accumulate, weight, compute))
    return True
