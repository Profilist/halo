"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import weakref
from collections.abc import Callable
from contextvars import ContextVar

import liger_kernel.ops.cross_entropy as liger_ce_ops
import liger_kernel.ops.fused_linear_cross_entropy as liger_flce_ops
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
from liger_kernel.ops.utils import is_hip
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.env import env_flag, env_str
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.kernels.lowp.mxfp8_linear import input_grad_operand, mxfp8_mm, product_operand, supports_mxfp8_linear
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.mtp.head import find_mtp_head
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
# Liger's own fused-loss forward, for the options :func:`_fused_loss_forward` leaves to it.
_LIGER_FLCE_FORWARD = liger_flce_ops.fused_linear_cross_entropy_forward
# Liger's cross-entropy kernel takes each rank's label count as an int, which Triton specializes on divisibility by 16:
# the first step whose count turns divisible compiles a second binary mid-run. This copy never specializes on it.
_CROSS_ENTROPY_KERNEL = triton.jit(do_not_specialize=["n_non_ignore", "sum_non_ignore_weight"])(
    liger_ce_ops.liger_cross_entropy_kernel.fn
)
# The fused loss runs its head GEMMs and cross-entropy over the labelled rows only, its gradient zero elsewhere as the
# kernel writes it; off, over every row as Liger does.
SKIP_UNLABELLED_ROWS = env_flag("HALO_FUSED_LOSS_SKIP_UNLABELLED", True)
# MXFP8 operands for the fused loss's head GEMMs at >= 4,096 scored rows, each weight operand quantized once a call:
# "dx" the input gradient only, so the loss reads bf16 logits; "1" the logits too; "0" neither. The weight gradient
# stays bf16.
FLCE_MXFP8 = env_str("HALO_FLCE_MXFP8", "dx")
if FLCE_MXFP8 not in ("0", "dx", "1"):
    raise ValueError(f"HALO_FLCE_MXFP8={FLCE_MXFP8!r} is not one of '0', 'dx', '1'")
_FLCE_MXFP8_MIN_ROWS = 4096
# The labelled rows round up to a multiple of this many, unlabelled rows filling the rest, so the head GEMMs take one of
# the few row counts the load-time warm-up ran: a new count each step makes cuBLAS choose, and at some counts load
# (~0.35 s once on one B200), a kernel mid-run.
LABELLED_ROW_GRANULE = 512
# The fused loss's chunks of rows each hold at most this logits plane (elements; 2 GiB in bf16), which 80 GB GPUs keep
# beside the largest batches. Each extra chunk re-reads and re-writes the whole head gradient and adds three GEMMs and
# kernel launches.
FUSED_LOSS_CHUNK_LOGITS = 2**30
# Elements per program where the backward scales a contiguous gradient as one flat run, one 16-element stretch a thread:
# Liger's launch, one program per row of the head's 2,688 columns, masks a third of each 4,096-lane block and moves the
# head gradient at under half of the bandwidth. The arithmetic per element is the kernel's own either way.
_FLAT_SCALE_COLUMNS = 16384

# The label count of the fused loss in flight, which the causal-LM forward starts copying to the host before its backbone
# runs and the labelled-rows forward reads, as Liger's autograd function calls that forward with a fixed signature.
_pending_label_count: ContextVar[_HostLabelCount | None] = ContextVar("pending_label_count", default=None)
# The targets of the training causal-LM forward in flight while its backbone runs, read through get_scored_rows.
_scored_targets: ContextVar[_ScoredTargets | None] = ContextVar("scored_targets", default=None)
# Whether each model seen carries a multi-token head, whose drafts read the final hidden state at every row.
_carries_mtp_head: weakref.WeakKeyDictionary[nn.Module, bool] = weakref.WeakKeyDictionary()


def _resolve_scored_rows(
    labels: torch.Tensor | None, shift_labels: torch.Tensor | None, ignore_index: int
) -> torch.Tensor:
    """The ``[rows]`` bool mask of the backbone's flattened rows whose target is not ``ignore_index``: ``shift_labels``,
    else ``labels`` shifted left with its last position unscored, the targets Liger flattens."""
    if shift_labels is not None:
        return (shift_labels != ignore_index).reshape(-1)
    scored = torch.zeros_like(labels, dtype=torch.bool)
    scored[..., :-1] = labels[..., 1:] != ignore_index
    return scored.reshape(-1)


class _HostLabelCount:
    """A rank's count of the targets its fused loss scores, taken behind the work queued so far and copied to pinned
    host memory, so the loss reads it once that copy lands rather than once the stream drains."""

    def __init__(self, labels: torch.Tensor | None, shift_labels: torch.Tensor | None, ignore_index: int):
        self.rows = (shift_labels if shift_labels is not None else labels).numel()
        count = _resolve_scored_rows(labels, shift_labels, ignore_index).sum()
        self._landed = None
        if count.is_cuda:
            self._host = torch.empty((), dtype=count.dtype, pin_memory=True)
            self._host.copy_(count, non_blocking=True)
            self._landed = torch.cuda.Event()
            self._landed.record()
        else:
            self._host = count

    def count_for(self, target: torch.Tensor) -> int:
        """The count, once its copy lands; raises where ``target`` is not the flattened targets it counted."""
        if target.numel() != self.rows:
            raise RuntimeError(
                f"The fused loss scores {target.numel()} targets, but the label count it was handed covers "
                f"{self.rows}: _fused_causal_lm_loss scopes the count to its one Liger call, so another fused loss "
                f"ran inside that scope."
            )
        if self._landed is not None:
            self._landed.synchronize()
        return int(self._host)


class _ScoredTargets:
    """A forward's targets, whose scored-row mask is built on its first read, so a forward nothing asks builds none."""

    def __init__(self, labels: torch.Tensor | None, shift_labels: torch.Tensor | None, ignore_index: int):
        self._targets = (labels, shift_labels, ignore_index)
        self._rows: torch.Tensor | None = None

    def rows(self) -> torch.Tensor:
        if self._rows is None:
            self._rows = _resolve_scored_rows(*self._targets)
        return self._rows


def get_scored_rows() -> torch.Tensor | None:
    """The ``[rows]`` bool mask of the rows the fused loss scores, flattened as the backbone flattens its tokens, while
    the backbone of a training causal-LM forward that returns no logits and no hidden states runs: only the head reads
    the final hidden state, and at an unscored row its value is never read and its gradient is zero. None elsewhere,
    and on a model carrying a multi-token head."""
    targets = _scored_targets.get()
    return None if targets is None else targets.rows()


def _has_no_mtp_head(model: nn.Module) -> bool:
    """Whether ``model`` carries no multi-token head; the module walk runs once per model."""
    if model not in _carries_mtp_head:
        _carries_mtp_head[model] = find_mtp_head(model) is not None
    return not _carries_mtp_head[model]


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _scale_flat(grad: torch.Tensor, grad_output: torch.Tensor, num_warps: int) -> None:
    """``grad *= grad_output`` in place for a contiguous ``grad``, by Liger's kernel over its elements as rows of
    :data:`_FLAT_SCALE_COLUMNS`, the remainder in one more program: the same per-element product and rounding as its
    launch over the gradient's own rows."""
    flat = grad.view(-1)
    rows, tail = divmod(flat.numel(), _FLAT_SCALE_COLUMNS)
    block = min(liger_flce_ops.MAX_FUSED_SIZE, _FLAT_SCALE_COLUMNS)
    if rows:
        liger_flce_ops.element_mul_kernel[(rows,)](
            flat, _FLAT_SCALE_COLUMNS, grad_output, _FLAT_SCALE_COLUMNS, BLOCK_SIZE=block, num_warps=num_warps
        )
    if tail:
        liger_flce_ops.element_mul_kernel[(1,)](
            flat[rows * _FLAT_SCALE_COLUMNS :], tail, grad_output, tail, BLOCK_SIZE=block, num_warps=num_warps
        )


def _scale_flce_gradients(
    grad_output: torch.Tensor,
    grad_input: torch.Tensor,
    grad_weight: torch.Tensor | None,
    grad_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Liger's ``fused_linear_cross_entropy_backward``, scaling the gradients its forward computed by ``grad_output``
    with its own kernel and launch settings, unconditionally. Liger first tests ``grad_output`` against a one it builds
    from a host scalar, a pageable copy that waits for the stream to drain at the start of every backward; the scale
    by one it would skip is exact."""
    block = min(liger_flce_ops.MAX_FUSED_SIZE, triton.next_power_of_2(grad_input.shape[-1]))
    num_warps = 16 if is_hip() else 32
    for grad, stride, columns in (
        (grad_input, grad_input.stride(-2), grad_input.shape[-1]),
        (grad_weight, None if grad_weight is None else grad_weight.stride(-2), grad_input.shape[-1]),
        (grad_bias, None if grad_bias is None else grad_bias.stride(-1), 1),
    ):
        if grad is not None and grad.is_contiguous() and grad.numel() >= _FLAT_SCALE_COLUMNS:
            _scale_flat(grad, grad_output, num_warps)
        elif grad is not None:
            liger_flce_ops.element_mul_kernel[(grad.shape[0],)](
                grad, stride, grad_output, columns, BLOCK_SIZE=block, num_warps=num_warps
            )
    return grad_input, grad_weight, grad_bias


def _takes_labelled_rows(options: dict) -> bool:
    """Whether :func:`_fused_loss_forward` runs the call itself: a CUDA, bias-free, unweighted mean or sum loss of
    same-dtype operands with autocast off, an fp32 or the weight's accumulator, a valid chunk budget and none of Liger's
    z-loss, token scaling or deferred gradients."""
    hidden, weight = options["_input"], options["weight"]
    chunk_mem_const = options.get("chunk_mem_const", 1)
    return (
        SKIP_UNLABELLED_ROWS
        and hidden.is_cuda
        and hidden.dim() == 2
        and hidden.dtype == weight.dtype
        and hidden.dtype in (torch.float16, torch.bfloat16)
        and not torch.is_autocast_enabled(hidden.device.type)
        and options.get("reduction", "mean") in ("mean", "sum")
        and options.get("bias") is None
        and options.get("ce_weight") is None
        and not options.get("return_z_loss", False)
        and not options.get("use_token_scaling", False)
        and options.get("ce_impl") is None
        and options.get("token_grad_output") is None
        and options.get("compute_gradients") is None
        and options.get("weight_requires_grad") is None
        and options.get("accum_dtype") in (None, torch.float32, weight.dtype)
        and type(chunk_mem_const) is int
        and chunk_mem_const >= 1
    )


def _fused_loss_forward(**options):
    """Liger's ``fused_linear_cross_entropy_forward`` over the labelled rows alone where :func:`_takes_labelled_rows`:
    an unlabelled row adds nothing to the loss and its gradient is zero, so its share of the head GEMMs and the
    cross-entropy kernel is skipped. The label count is the causal-LM forward's pending copy where one is in scope, else
    one host read, as Liger's own; Liger runs every other call."""
    if not _takes_labelled_rows(options):
        return _LIGER_FLCE_FORWARD(**options)
    pending = _pending_label_count.get()
    return _labelled_rows_forward(
        options["_input"],
        options["weight"],
        options["target"],
        ignore_index=options.get("ignore_index", LABEL_IGNORE_INDEX),
        lse_square_scale=options.get("lse_square_scale", 0.0),
        label_smoothing=options.get("label_smoothing", 0.0),
        reduction=options.get("reduction", "mean"),
        softcap=options.get("softcap"),
        accum_dtype=options.get("accum_dtype"),
        return_token_accuracy=options.get("return_token_accuracy", False),
        return_predicted_tokens=options.get("return_predicted_tokens", False),
        chunk_mem_const=options.get("chunk_mem_const", 1),
        labelled_count=None if pending is None else pending.count_for(options["target"]),
    )


def _labelled_rows_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    *,
    ignore_index: int,
    lse_square_scale: float,
    label_smoothing: float,
    reduction: str,
    softcap: float | None,
    accum_dtype: torch.dtype | None,
    return_token_accuracy: bool,
    return_predicted_tokens: bool,
    chunk_mem_const: int,
    labelled_count: int | None = None,
):
    """Liger's forward contract, ``(loss, z_loss, token_accuracy, predicted_tokens, grad_input, grad_weight,
    grad_bias)``, over the rows of ``hidden`` whose ``target`` is not ``ignore_index``, chunked as Liger chunks that
    many rows. Each operand that needs a gradient gets one: the head's under a frozen ``hidden`` too, which Liger
    leaves None. ``labelled_count``, the count of those rows already on the host, spares reading it off the device."""
    device = hidden.device
    rows, width = hidden.shape
    vocab = weight.shape[0]
    input_needs_grad, weight_needs_grad = hidden.requires_grad, weight.requires_grad
    needs_grads = input_needs_grad or weight_needs_grad
    labelled = target != ignore_index
    count = int(labelled.sum()) if labelled_count is None else labelled_count
    # Written whole by the first chunk's GEMM (beta 0, which reads nothing of it) where a row is labelled, so it starts
    # uninitialized there instead of zeroed.
    head_grad_buffer = torch.zeros_like if count == 0 else torch.empty_like
    grad_weight = head_grad_buffer(weight, dtype=accum_dtype or weight.dtype) if weight_needs_grad else None
    if count == 0:
        # Nothing to score: a zero loss and accuracy, where Liger's count division gives NaN accuracy.
        grad_input = torch.zeros_like(hidden)
        accuracy = torch.zeros((), dtype=torch.float32, device=device) if return_token_accuracy else None
        predicted = torch.full_like(target, -1) if return_predicted_tokens else None
        loss = torch.zeros((), dtype=torch.float32, device=device)
        return (
            loss,
            None,
            accuracy,
            predicted,
            grad_input,
            None if grad_weight is None else grad_weight.to(weight.dtype),
            None,
        )
    # The labelled rows first, then unlabelled ones up to a multiple of the granule, so the head GEMMs see a few row
    # counts a run repeats rather than a new one every step.
    padded = min(rows, triton.cdiv(count, LABELLED_ROW_GRANULE) * LABELLED_ROW_GRANULE)
    kept = None if padded == rows else torch.argsort(labelled.logical_not().to(torch.uint8), stable=True)[:padded]
    kept_hidden = hidden if kept is None else hidden.index_select(0, kept)
    kept_target = target.contiguous() if kept is None else target.index_select(0, kept)
    scored = rows if kept is None else padded
    # Every row's gradient is written below when every row is scored.
    grad_input = torch.empty_like(hidden) if kept is None and input_needs_grad else torch.zeros_like(hidden)
    mxfp8 = FLCE_MXFP8 != "0" and scored >= _FLCE_MXFP8_MIN_ROWS and supports_mxfp8_linear(kept_hidden, weight)
    logits_operand = product_operand(weight) if mxfp8 and FLCE_MXFP8 == "1" else None
    grad_operand = input_grad_operand(weight) if mxfp8 and input_needs_grad else None

    inc_factor = triton.cdiv(vocab, chunk_mem_const * width)
    chunk_size = min(triton.next_power_of_2(triton.cdiv(scored, inc_factor)), scored)
    loss_1d = torch.zeros(scored, dtype=torch.float32, device=device)
    accuracy_1d = torch.zeros(scored, dtype=torch.float32, device=device) if return_token_accuracy else None
    predicted_1d = torch.full((scored,), -1, dtype=torch.int64, device=device) if return_predicted_tokens else None
    logits_storage = torch.empty((chunk_size, vocab), dtype=hidden.dtype, device=device)
    grad_rows = torch.empty((chunk_size, width), dtype=hidden.dtype, device=device)
    block_size = min(liger_flce_ops.MAX_FUSED_SIZE, triton.next_power_of_2(vocab))
    for start in range(0, scored, chunk_size):
        end = min(start + chunk_size, scored)
        hidden_chunk = kept_hidden[start:end]
        logits_chunk = logits_storage[: end - start]
        if logits_operand is None:
            torch.mm(hidden_chunk, weight.t(), out=logits_chunk)
        else:
            mxfp8_mm(hidden_chunk, logits_operand, out=logits_chunk)
        loss_slice = loss_1d[start:end]
        _CROSS_ENTROPY_KERNEL[(end - start,)](
            X_ptr=logits_chunk,
            X_stride=logits_chunk.stride(-2),
            Y_ptr=kept_target[start:end],
            Y_stride=1,
            weight_ptr=None,
            loss_ptr=loss_slice,
            z_loss_ptr=None,
            loss_stride=loss_slice.stride(-1),
            token_accuracy_ptr=None if accuracy_1d is None else accuracy_1d[start:end],
            token_accuracy_stride=1 if return_token_accuracy else 0,
            predicted_tokens_ptr=None if predicted_1d is None else predicted_1d[start:end],
            predicted_tokens_stride=1 if return_predicted_tokens else 0,
            n_cols=vocab,
            n_non_ignore=count,
            sum_non_ignore_weight=count,
            weight_sum=0.0,
            ignore_index=ignore_index,
            lse_square_scale=lse_square_scale,
            label_smoothing=label_smoothing,
            reduction=reduction,
            softcap=softcap,
            RETURN_Z_LOSS=False,
            RETURN_TOKEN_ACCURACY=return_token_accuracy,
            RETURN_PREDICTED_TOKENS=return_predicted_tokens,
            HAS_WEIGHT=False,
            HAS_SOFTCAPPING=softcap is not None,
            HAS_GRADIENTS=needs_grads,
            BLOCK_SIZE=block_size,
            num_warps=16 if is_hip() else 32,
        )
        # The kernel wrote the logits' gradient over them.
        rows_grad = grad_input[start:end] if kept is None else grad_rows[: end - start]
        if grad_operand is not None:
            mxfp8_mm(logits_chunk, grad_operand, out=rows_grad)
        elif input_needs_grad:
            torch.mm(logits_chunk, weight, out=rows_grad)
        if input_needs_grad and kept is not None:
            grad_input.index_copy_(0, kept[start:end], rows_grad)
        # The first chunk (start 0, never empty: scored >= count > 0) overwrites the uninitialized buffer.
        beta = 0.0 if start == 0 else 1.0
        if grad_weight is not None and grad_weight.dtype == torch.float32:
            torch.addmm(
                grad_weight, logits_chunk.t(), hidden_chunk, beta=beta, out_dtype=torch.float32, out=grad_weight
            )
        elif grad_weight is not None:
            torch.addmm(grad_weight, logits_chunk.t(), hidden_chunk, beta=beta, out=grad_weight)

    loss = loss_1d.sum()
    token_accuracy = accuracy_1d.sum() / count if return_token_accuracy else None
    predicted_tokens = None
    if return_predicted_tokens:
        predicted_tokens = (
            predicted_1d if kept is None else torch.full_like(target, -1).index_copy_(0, kept, predicted_1d)
        )
    if grad_weight is not None:
        grad_weight = grad_weight.to(weight.dtype)
    return loss, None, token_accuracy, predicted_tokens, grad_input, grad_weight, None


def _warm_head_gemms(weight: torch.Tensor) -> None:
    """Launch the head GEMMs :func:`_labelled_rows_forward` runs, logits, input gradient (MXFP8 ones too under
    ``HALO_FLCE_MXFP8``) and both weight-gradient accumulators, at every row count a chunk of padded labelled rows can
    take, then the forward itself once, and the backward's flat gradient scale over a whole run and a remainder."""
    vocab, width = weight.shape
    widest = FUSED_LOSS_CHUNK_LOGITS // vocab
    if widest < LABELLED_ROW_GRANULE:
        return
    hidden = torch.zeros((widest, width), device=weight.device, dtype=weight.dtype)
    logits = torch.zeros((widest, vocab), device=weight.device, dtype=weight.dtype)
    grad_rows = torch.empty_like(hidden)
    grad_weight, grad_weight_fp32 = torch.zeros_like(weight), torch.zeros_like(weight, dtype=torch.float32)
    mxfp8 = FLCE_MXFP8 != "0" and supports_mxfp8_linear(hidden, weight)
    logits_operand = product_operand(weight) if mxfp8 and FLCE_MXFP8 == "1" else None
    grad_operand = input_grad_operand(weight) if mxfp8 else None
    with torch.no_grad():
        for rows in range(LABELLED_ROW_GRANULE, widest + 1, LABELLED_ROW_GRANULE):
            torch.mm(hidden[:rows], weight.t(), out=logits[:rows])
            torch.mm(logits[:rows], weight, out=grad_rows[:rows])
            if logits_operand is not None:
                mxfp8_mm(hidden[:rows], logits_operand, out=logits[:rows])
            if grad_operand is not None:
                mxfp8_mm(logits[:rows], grad_operand, out=grad_rows[:rows])
            torch.addmm(grad_weight, logits[:rows].t(), hidden[:rows], out=grad_weight)
            torch.addmm(
                grad_weight_fp32, logits[:rows].t(), hidden[:rows], out_dtype=torch.float32, out=grad_weight_fp32
            )
    # The compaction's own kernels, the sort, the gathers and the scatter back, and the cross-entropy kernel: once, over
    # rows half of which carry a label.
    rows = 2 * LABELLED_ROW_GRANULE
    target = torch.full((rows,), LABEL_IGNORE_INDEX, device=weight.device, dtype=torch.long)
    target[::2] = 0
    # Under no_grad, as Liger's autograd forward runs it; the operands still ask for their gradients.
    with torch.no_grad():
        _labelled_rows_forward(
            hidden[:rows].clone().requires_grad_(True),
            weight.detach().requires_grad_(True),
            target,
            ignore_index=LABEL_IGNORE_INDEX,
            lse_square_scale=0.0,
            label_smoothing=0.0,
            reduction="sum",
            softcap=None,
            accum_dtype=None,
            return_token_accuracy=True,
            return_predicted_tokens=False,
            chunk_mem_const=fused_loss_chunk_budget(rows, weight),
        )
    unit = torch.ones((), device=weight.device, dtype=torch.float32)
    _scale_flce_gradients(unit, hidden[: _FLAT_SCALE_COLUMNS // width + 1], None, None)


def warm_labelled_rows_loss(model: nn.Module) -> None:
    """Load the kernels the labelled-rows fused loss can launch, its head GEMMs at every padded row count, the
    compaction, the cross-entropy kernel and the backward's gradient scale, so no step loads or compiles one mid-run.
    Rank-local, no collective; a no-op with the knob off or a head that is not a plain CUDA ``nn.Linear`` in a half
    dtype."""
    head = base_transformers_model(model).get_output_embeddings()
    if not (SKIP_UNLABELLED_ROWS and isinstance(head, nn.Linear)):
        return
    weight = head.weight
    if (
        weight.device.type == "cuda"
        and type(weight.data) is torch.Tensor
        and weight.dtype in (torch.bfloat16, torch.float16)
    ):
        _warm_head_gemms(weight.detach())


def patch_liger_flce() -> None:
    """Replace Liger's fused linear cross-entropy backward with :func:`_scale_flce_gradients`, its forward with
    :func:`_fused_loss_forward`, and its cross-entropy kernel with one that never specializes on the label count, and
    register :func:`warm_labelled_rows_loss`. Idempotent."""
    liger_flce_ops.fused_linear_cross_entropy_backward = _scale_flce_gradients
    liger_flce_ops.fused_linear_cross_entropy_forward = _fused_loss_forward
    liger_flce_ops.liger_cross_entropy_kernel = _CROSS_ENTROPY_KERNEL
    liger_ce_ops.liger_cross_entropy_kernel = _CROSS_ENTROPY_KERNEL
    register_kernel_warmup(warm_labelled_rows_loss)


def fused_loss_chunk_budget(rows: int, weight: torch.Tensor, *, token_scaling: bool = False) -> int:
    """Liger's ``chunk_mem_const`` for ``rows`` hidden states against a ``[V, H]`` head: the largest whose chunks keep
    their ``[chunk, V]`` logits within :data:`FUSED_LOSS_CHUNK_LOGITS`, one chunk where every row fits, else Liger's
    default of 1, chunks of about ``rows x H``. ``token_scaling`` keeps the default: Liger then copies each chunk's
    logits for a softmax, several planes alive."""
    vocab, hidden = weight.shape
    widest = FUSED_LOSS_CHUNK_LOGITS // vocab
    if token_scaling or widest == 0:
        return 1
    if rows <= widest:
        return triton.cdiv(vocab, hidden)
    # Liger 0.8.4 takes chunks of next_power_of_2(cdiv(rows, cdiv(V, c·H))) rows: within the plane once cdiv(V, c·H)
    # reaches ``splits``, the most c taking it.
    splits = triton.cdiv(rows, 1 << (widest.bit_length() - 1))
    return max(1, (vocab - 1) // ((splits - 1) * hidden))


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module,
    transform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    label_count: _HostLabelCount | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them; the
    labelled-rows forward reads ``label_count`` in place of the device's."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    weight = model.lm_head.weight
    scope = _pending_label_count.set(label_count)
    try:
        result = LigerForCausalLMLoss(
            hidden_states=fused_hidden_states,
            lm_head_weight=weight,
            labels=labels,
            shift_labels=shift_labels,
            # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
            hidden_size=weight.shape[-1],
            chunk_mem_const=fused_loss_chunk_budget(
                fused_hidden_states.numel() // weight.shape[-1],
                weight,
                token_scaling=bool(kwargs.get("use_token_scaling")),
            ),
            **kwargs,
        )
    finally:
        _pending_label_count.reset(scope)
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""
    patch_liger_flce()

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag
        # Started before the backbone, whose forward its copy then runs beside.
        label_count = (
            _HostLabelCount(labels, shift_labels, kwargs.get("ignore_index", LABEL_IGNORE_INDEX))
            if skip_logits and SKIP_UNLABELLED_ROWS
            else None
        )

        returns_hidden_states = kwargs.get("output_hidden_states", getattr(self.config, "output_hidden_states", False))
        scored_targets = (
            _ScoredTargets(labels, shift_labels, kwargs.get("ignore_index", LABEL_IGNORE_INDEX))
            if skip_logits and self.training and not returns_hidden_states and _has_no_mtp_head(self)
            else None
        )

        cache_name = resolve_cache_name(self.model.forward)
        scope = _scored_targets.set(scored_targets)
        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **{cache_name: cache},
                **kwargs,
            )
        finally:
            _scored_targets.reset(scope)

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs, label_count
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
        chunk_mem_const=fused_loss_chunk_budget(fused_hidden.shape[0], weight),
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    patch_liger_flce()
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
