"""Matmuls with an fp32 (or wider) result that keep half-precision CUDA inputs on the tensor cores, and the gradient of
a few columns of one, which two Triton kernels take from those columns alone."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

# Dtypes whose CUDA GEMM runs on the tensor cores and can return an fp32 result.
_TENSOR_CORE_DTYPES = (torch.float16, torch.bfloat16)
# A bf16 GEMM runs 4-9x slower when either dimension of its second operand is off a multiple of this; fp32 is flat.
GEMM_ALIGNMENT = 8
# The replayed columns' backward from the columns alone: their split for the weight gradient's GEMMs written in one
# kernel, the input gradient as a gather of the selected weight rows; off, the scatter into the full product's gradient
# and its four GEMMs.
SPARSE_COLUMN_GRAD = env_flag("HALO_EP_ROUTER_SPARSE_GRAD", True)
# The router's input gradient and the gradient of the same input's other reader (the EP dispatch, whose combine hands
# it back as a strided view of the wire buffer) summed in the gather's kernel, not by an unvectorized autograd add.
DISPATCH_GRAD_SUM = env_flag("HALO_EP_ROUTER_DISPATCH_GRAD_SUM", True)
# Rows and width of one program of the input-gradient gather.
_GATHER_ROWS = 32
_GATHER_WIDTH = 128
# Elements of one program's [rows, padded columns] tile of the split.
_SPLIT_TILE_ELEMENTS = 4096


def gemm_dtype(t: torch.Tensor) -> torch.dtype:
    """``t``'s half dtype on CUDA, where the tensor cores accumulate in fp32, and fp32 otherwise. Half operands are
    never upcast there, as under the pinned ``highest`` fp32 matmul precision they would run on the CUDA cores."""
    return t.dtype if t.is_cuda and t.dtype in _TENSOR_CORE_DTYPES else torch.float32


def wide_dtype(dtype: torch.dtype) -> torch.dtype:
    """What an fp32-result matmul of ``dtype`` operands returns."""
    return torch.promote_types(dtype, torch.float32)


def to_autocast_dtype(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Autocast casts SDPA's inputs, fp64 excepted; a kernel calling ``out_dtype`` matmuls or running with autocast off
    is outside its reach."""
    device_type = tensors[0].device.type
    if not torch.is_autocast_enabled(device_type):
        return tensors
    dtype = torch.get_autocast_dtype(device_type)
    return tuple(t if t.dtype == torch.float64 else t.to(dtype) for t in tensors)


def bmm_fp32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``a @ b`` per batch entry at a width of at least fp32, or ``out += a @ b`` into such an ``out``, which a half CUDA
    GEMM accumulates itself. ``out_dtype`` has no derivative and no CPU kernel; a caller needing gradients wraps this
    itself."""
    wide = wide_dtype(a.dtype)
    if gemm_dtype(a) != torch.float32:
        if out is None:
            return torch.bmm(a, b, out_dtype=wide)
        return torch.baddbmm(out, a, b, out_dtype=wide, out=out)
    product = torch.bmm(a.to(wide), b.to(wide))
    return product if out is None else out.add_(product)


def mm_fp32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``a @ b`` as fp32, or ``out += a @ b`` into an fp32 ``out``. With a half-precision CUDA ``b`` both operands take
    its dtype and the tensor-core GEMM accumulates in fp32, so neither product nor sum rounds to half precision."""
    dtype = gemm_dtype(b)
    if dtype != torch.float32:
        a = a.to(dtype)
        if out is None:
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.addmm(out, a, b, out_dtype=torch.float32, out=out)
    product = a.float() @ b.float()
    return product if out is None else out.add_(product)


def _takes_tensor_cores(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether :func:`linear_fp32` runs ``x`` and ``weight`` on the tensor cores rather than in fp32."""
    return (
        x.is_cuda
        and x.dim() == 2
        and x.dtype == weight.dtype
        and x.dtype in _TENSOR_CORE_DTYPES
        and x.shape[1] % GEMM_ALIGNMENT == 0
        and weight.shape[0] % GEMM_ALIGNMENT == 0
    )


def _split_weight_grad(high: torch.Tensor, low: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The tensor-core :func:`linear_fp32`'s weight gradient from its output gradient's split."""
    return mm_fp32(low.t(), x, out=mm_fp32(high.t(), x)).to(weight.dtype)


def _linear_fp32_grads(
    grad: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, needs_x: bool, needs_weight: bool
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The tensor-core :func:`linear_fp32`'s input and weight gradients from its fp32 output gradient: the gradient
    split into its half-precision rounding and the rounded remainder, two GEMMs each way that keep about 16 more bits
    than one rounding would."""
    high = grad.to(x.dtype)
    low = (grad - high.float()).to(x.dtype)
    grad_x = grad_weight = None
    if needs_x:
        grad_x = mm_fp32(low, weight, out=mm_fp32(high, weight)).to(x.dtype)
    if needs_weight:
        grad_weight = _split_weight_grad(high, low, x, weight)
    return grad_x, grad_weight


class _LinearFp32(torch.autograd.Function):
    """``x @ weight.T`` as fp32 from half-precision operands on the tensor cores, whose products are exact in fp32 and
    whose sums accumulate in fp32."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        return torch.mm(x, weight.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, weight = ctx.saved_tensors
        return _linear_fp32_grads(grad, x, weight, *ctx.needs_input_grad)


def linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(x.float(), weight.float())`` for a 2-D ``x``: on the tensor cores where both are the same half dtype
    on CUDA with widths on :data:`GEMM_ALIGNMENT`, else in fp32."""
    if not _takes_tensor_cores(x, weight):
        return F.linear(x.float(), weight.float())
    if not torch.is_grad_enabled():
        # The function's apply records nothing here (a router's selection) and costs the host more than the launch.
        return torch.mm(x, weight.t(), out_dtype=torch.float32)
    return _LinearFp32.apply(x, weight)


# ``n_rows`` (the step's tokens) changes every step, so neither kernel specializes on it.
@triton.jit(do_not_specialize=["n_rows"])
def _split_columns_kernel(
    grad_ptr,
    columns_ptr,
    high_ptr,
    low_ptr,
    n_rows,
    N_COLS: tl.constexpr,
    C_PAD: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
):
    # The full [n_rows, N_COLS] gradient, zero off each row's K columns, as its half rounding and the rounded remainder.
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, C_PAD)
    row_live = rows < n_rows
    full = tl.zeros((ROWS, C_PAD), dtype=tl.float32)
    for j in tl.static_range(K):
        column = tl.load(columns_ptr + rows * K + j, mask=row_live, other=-1)
        g = tl.load(grad_ptr + rows * K + j, mask=row_live, other=0.0)
        full += tl.where(cols[None, :] == column[:, None], g[:, None], 0.0)
    high = full.to(high_ptr.dtype.element_ty)
    low = (full - high.to(tl.float32)).to(low_ptr.dtype.element_ty)
    offsets = rows[:, None] * N_COLS + cols[None, :]
    mask = row_live[:, None] & (cols < N_COLS)[None, :]
    tl.store(high_ptr + offsets, high, mask=mask)
    tl.store(low_ptr + offsets, low, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _column_rows_grad_kernel(
    grad_ptr,
    columns_ptr,
    weight_ptr,
    add_ptr,
    out_ptr,
    n_rows,
    width,
    weight_stride,
    add_stride,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    HAS_ADD: tl.constexpr,
):
    # out[t] = sum_j grad[t, j] * weight[columns[t, j]], products and sum in fp32, rounded once; plus add[t] as
    # autograd adds two gradients of the out dtype (in fp32, rounded once more).
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    row_live = rows < n_rows
    mask = row_live[:, None] & (cols < width)[None, :]
    acc = tl.zeros((ROWS, BLOCK_W), dtype=tl.float32)
    for j in tl.static_range(K):
        column = tl.load(columns_ptr + rows * K + j, mask=row_live, other=0)
        g = tl.load(grad_ptr + rows * K + j, mask=row_live, other=0.0)
        w = tl.load(weight_ptr + column[:, None] * weight_stride + cols[None, :], mask=mask, other=0.0)
        acc += g[:, None] * w.to(tl.float32)
    out = acc.to(out_ptr.dtype.element_ty)
    if HAS_ADD:
        other = tl.load(add_ptr + rows[:, None] * add_stride + cols[None, :], mask=mask, other=0.0)
        out = (other.to(tl.float32) + out.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + rows[:, None] * width + cols[None, :], out, mask=mask)


def _split_columns(grad: torch.Tensor, columns: torch.Tensor, n_cols: int, dtype: torch.dtype):
    """``(high, low)``: the ``[T, n_cols]`` gradient that is ``grad`` at ``columns`` and zero elsewhere, split as
    :func:`_linear_fp32_grads` splits it."""
    n_rows, k = grad.shape
    high = torch.empty((n_rows, n_cols), device=grad.device, dtype=dtype)
    low = torch.empty_like(high)
    if n_rows:
        c_pad = triton.next_power_of_2(n_cols)
        rows = max(1, _SPLIT_TILE_ELEMENTS // c_pad)
        _split_columns_kernel[(triton.cdiv(n_rows, rows),)](
            grad, columns, high, low, n_rows, N_COLS=n_cols, C_PAD=c_pad, K=k, ROWS=rows
        )
    return high, low


def _column_rows_grad(
    grad: torch.Tensor,
    columns: torch.Tensor,
    weight: torch.Tensor,
    dtype: torch.dtype,
    add: torch.Tensor | None = None,
):
    """``sum_j grad[:, j, None] * weight[columns[:, j]]`` as ``dtype``, accumulated in fp32, plus ``add``, the bits of
    autograd's sum of the two: in the kernel where ``add`` is ``dtype`` rows of unit column stride."""
    n_rows, k = grad.shape
    width = weight.shape[1]
    out = torch.empty((n_rows, width), device=grad.device, dtype=dtype)
    fused = add is not None and add.dtype == dtype and add.stride(-1) == 1
    if n_rows:
        grid = (triton.cdiv(n_rows, _GATHER_ROWS), triton.cdiv(width, _GATHER_WIDTH))
        _column_rows_grad_kernel[grid](
            grad,
            columns,
            weight,
            add if fused else out,
            out,
            n_rows,
            width,
            weight.stride(0),
            add.stride(0) if fused else 0,
            K=k,
            ROWS=_GATHER_ROWS,
            BLOCK_W=_GATHER_WIDTH,
            HAS_ADD=fused,
        )
    return out if add is None or fused else add + out


class _ReplayedLinearFp32Columns(torch.autograd.Function):
    """Columns of :func:`linear_fp32`'s output given their values. On the tensor cores the backward reads the selected
    columns' gradient alone (:data:`SPARSE_COLUMN_GRAD`): the weight gradient takes the same split GEMMs as the full
    product's, the input gradient sums the selected weight rows in fp32. Otherwise it scatters the gradient into the
    full output's and runs that product's backward. With ``through`` it also returns ``x`` as a view whose gradient its
    backward adds to the input gradient."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, columns: torch.Tensor, values: torch.Tensor, through: bool
    ):
        ctx.save_for_backward(x, weight, columns)
        ctx.through = through
        if not through:
            return values
        ctx.set_materialize_grads(False)
        return x.view_as(x), values

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads: torch.Tensor | None):
        grad_through, grad = grads if ctx.through else (None, grads[0])
        x, weight, columns = ctx.saved_tensors
        needs_x, needs_weight = ctx.needs_input_grad[:2]
        if grad is None:
            return grad_through, None, None, None, None
        if SPARSE_COLUMN_GRAD and _takes_tensor_cores(x, weight) and weight.stride(-1) == 1:
            grad, columns = grad.float().contiguous(), columns.contiguous()
            grad_x = _column_rows_grad(grad, columns, weight, x.dtype, grad_through) if needs_x else None
            grad_weight = None
            if needs_weight:
                grad_weight = _split_weight_grad(*_split_columns(grad, columns, weight.shape[0], x.dtype), x, weight)
            return grad_x, grad_weight, None, None, None
        full = grad.new_zeros(x.shape[0], weight.shape[0]).scatter_add_(1, columns, grad)
        if _takes_tensor_cores(x, weight):
            grad_x, grad_weight = _linear_fp32_grads(full, x, weight, needs_x, needs_weight)
        else:
            # In the operand order of the fp32 ``F.linear``'s own backward, whose weight is column-major as transposed.
            grad_x = full.mm(weight.float()).to(x.dtype) if needs_x else None
            grad_weight = full.t().mm(x.float()).to(weight.dtype) if needs_weight else None
        if grad_through is not None and grad_x is not None:
            grad_x = grad_through + grad_x
        return grad_x, grad_weight, None, None, None


def replayed_linear_fp32_columns(
    x: torch.Tensor, weight: torch.Tensor, columns: torch.Tensor, values: torch.Tensor, through: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``linear_fp32(x, weight).gather(1, columns)`` handed back as the ``values`` an earlier pass computed, with no
    product: the gradient reaches ``x`` and ``weight`` as the full product's would, zero off ``columns``, whose entries
    in a row are distinct. ``through`` returns ``(x's view, values)``: a reader of the view hands its gradient to this
    backward, which adds it to the input gradient (:data:`DISPATCH_GRAD_SUM`), the bits of autograd's sum."""
    return _ReplayedLinearFp32Columns.apply(x, weight, columns, values, through)


def warm_replayed_linear_fp32_columns(
    width: int, n_cols: int, k: int, device: torch.device, dtype: torch.dtype
) -> None:
    """Compile the kernels :func:`replayed_linear_fp32_columns`' backward runs for ``k`` of ``n_cols`` columns of a
    ``width``-wide ``dtype`` product, so no step compiles them."""
    x = torch.zeros((1, width), device=device, dtype=dtype, requires_grad=True)
    weight = torch.zeros((n_cols, width), device=device, dtype=dtype, requires_grad=True)
    columns = torch.arange(k, device=device).unsqueeze(0)
    values = replayed_linear_fp32_columns(x, weight, columns, torch.zeros((1, k), device=device))
    torch.autograd.grad(values.sum(), (x, weight))
    through, values = replayed_linear_fp32_columns(x, weight, columns, torch.zeros((1, k), device=device), True)
    torch.autograd.grad((values, through), (x, weight), (torch.ones_like(values), torch.zeros_like(through)))
