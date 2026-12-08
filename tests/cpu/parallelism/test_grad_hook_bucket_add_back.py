#!/usr/bin/env python
"""A hook bucket's take and add-back (``halo/distributed/grad_reduce.py``) on a host tensor it reads as CUDA, with
stand-ins for the Triton kernels: a bf16 bucket (fp32 reduces off) takes and writes back through torch; an fp32 one
fuses where nothing wrote the gradient since its take, and a gradient a later microbatch accumulated into after it, or
one taken twice, is added to rather than overwritten."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed import grad_reduce


class _OnCuda(torch.Tensor):
    """A host tensor the bucket reads as a CUDA one, so its fused paths run on the stand-in kernels."""

    @property
    def is_cuda(self):
        return True


@pytest.fixture
def kernels(monkeypatch):
    calls = {"takes": 0, "write_backs": 0}

    def take_into(grad, slot):
        calls["takes"] += 1
        slot.copy_(grad.view(-1))
        grad.zero_()

    def write_back(part, grad, divisor):
        calls["write_backs"] += 1
        grad.copy_(part if divisor is None else part / divisor)

    monkeypatch.setattr(grad_reduce, "GRAD_HOOK_FUSED", True)
    monkeypatch.setattr(grad_reduce, "take_into", take_into)
    monkeypatch.setattr(grad_reduce, "write_back", write_back)
    monkeypatch.setattr(grad_reduce, "_zeroed", {})
    return calls


def _bucket(dtype, numel):
    bucket = grad_reduce._HookBucket((None, None, 2.0, dtype, torch.device("cpu")), numel)
    bucket.flat = bucket.flat.as_subclass(_OnCuda)
    bucket.work = SimpleNamespace(wait=lambda: None)  # the reduce of one rank: the sum is the slot
    return bucket


def _grad(value):
    return torch.full((8,), value, dtype=torch.bfloat16)


def test_a_bf16_bucket_never_takes_the_fused_kernels(kernels):
    grad, bucket = _grad(3.0), _bucket(torch.bfloat16, 8)
    bucket.take(grad)
    bucket.finish()
    assert kernels == {"takes": 0, "write_backs": 0}
    assert torch.equal(grad, _grad(1.5))


def test_an_untouched_gradient_is_written_back_by_the_fused_pass(kernels):
    grad, bucket = _grad(3.0), _bucket(torch.float32, 8)
    bucket.take(grad)
    bucket.finish()
    assert kernels == {"takes": 1, "write_backs": 1}
    assert torch.equal(grad, _grad(1.5)) and not grad_reduce._zeroed


def test_a_gradient_accumulated_into_after_its_take_is_added_to(kernels):
    grad, bucket = _grad(3.0), _bucket(torch.float32, 8)
    bucket.take(grad)
    grad.add_(0.5)  # a later microbatch, before the deferred reduce finishes
    bucket.finish()
    assert kernels == {"takes": 1, "write_backs": 0}
    assert torch.equal(grad, _grad(2.0)) and not grad_reduce._zeroed


def test_a_gradient_taken_twice_into_one_bucket_keeps_both_takes(kernels):
    grad, bucket = _grad(3.0), _bucket(torch.float32, 16)
    bucket.take(grad)
    grad.add_(5.0)
    bucket.take(grad)
    bucket.finish()
    assert kernels == {"takes": 2, "write_backs": 0}
    assert torch.equal(grad, _grad(4.0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
