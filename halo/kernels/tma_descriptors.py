"""TMA access to ``[batch, length, a, b]`` rows for Halo's Gluon kernels on Blackwell: a descriptor over ``[batch,
length, a * b]`` whose batch rows bound their own reads and writes, the NVMMA shared layout its 16-bit boxes land in,
and the copy a view TMA cannot read takes."""

import functools

import torch
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# TMA's alignment of a tensor's base and of its strides, in bytes.
_TMA_ALIGN = 16


@functools.cache
def shared_layout(shape: tuple[int, ...], dtype: torch.dtype) -> gl.NVMMASharedLayout:
    """The NVMMA shared layout of a bf16 or fp16 box of ``shape``."""
    return gl.NVMMASharedLayout.get_default_for(list(shape), gl.bfloat16 if dtype == torch.bfloat16 else gl.float16)


def tma_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor [batch, length, a, b]`` itself where TMA reads it as ``[batch, length, a * b]``: contiguous inner axes,
    and base and strides on TMA's 16 bytes; else a contiguous copy."""
    size = tensor.element_size()
    if (
        tensor.stride(3) == 1
        and tensor.stride(2) == tensor.shape[3]
        and tensor.data_ptr() % _TMA_ALIGN == 0
        and (tensor.stride(1) * size) % _TMA_ALIGN == 0
        and (tensor.shape[0] == 1 or (tensor.stride(0) * size) % _TMA_ALIGN == 0)
    ):
        return tensor
    return tensor.contiguous()


def build_row_descriptor(tensor: torch.Tensor, rows: int, columns: int | None = None) -> TensorDescriptor:
    """The ``[batch, length, a * b]`` descriptor of a :func:`tma_rows` tensor with a ``[1, rows, columns]`` box, ``b``
    wide by default: each batch row bounds its own reads and writes, so the rows past it arrive as zeros and are not
    written."""
    batch, length, a, b = tensor.shape
    # A batch of one takes any batch stride; TMA wants a multiple of 16 bytes even there.
    batch_stride = tensor.stride(0) if batch > 1 else length * tensor.stride(1)
    block = (1, rows, columns or b)
    return TensorDescriptor(
        tensor, [batch, length, a * b], [batch_stride, tensor.stride(1), 1], list(block),
        shared_layout(block, tensor.dtype),
    )  # fmt: skip
