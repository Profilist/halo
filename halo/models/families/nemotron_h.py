"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba mixer between its projections on Halo's
Triton kernels, else its scan on them (or per group in fp32) and per document, and the two values no serving engine
reads the way upstream's trainer does. Idempotent; a moved upstream signature fails loud. The composite's head
accessors, which change no forward, are set at import."""

import functools
import logging
import weakref
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn

from halo.env import env_flag, env_non_negative_int, env_str, parse_flag
from halo.fallbacks import record_fallback
from halo.kernels.fp32_matmul import warm_replayed_linear_fp32_columns
from halo.kernels.fused_glu import is_relu_squared_activation
from halo.kernels.gated_rms_norm import gated_rms_norm
from halo.kernels.gpu_fallback import disable_gluon_kernels
from halo.kernels.lowp.mxfp8_linear import (
    MXFP8_INPUT_GRAD_LINEAR,
    MXFP8_LINEAR,
    LinearKernels,
    relu_squared_mxfp8_linear,
    supports_mxfp8_gemms,
    supports_mxfp8_linear,
    warm_mxfp8_linear,
    warm_relu_squared_mxfp8_linear,
)
from halo.kernels.mamba2_mixer import (
    Mamba2Geometry,
    mamba2_conv_scan,
    supports_mamba2_conv_scan,
    warm_mamba2_conv_scan,
)
from halo.kernels.mamba2_scan import mamba2_chunk_scan, supports_triton_chunk_scan, warm_mamba2_scan_kernels
from halo.kernels.mamba2_state_walk import warm_state_walk
from halo.kernels.moe_gate_scale import relu_squared, warm_relu_squared
from halo.kernels.moe_topk_select import warm_topk_select
from halo.kernels.residual_rms_norm import (
    add_residual_rms_norm,
    residual_rms_norm,
    supports_add_residual_rms_norm,
    supports_residual_rms_norm,
    warm_add_residual_rms_norm,
    warm_residual_rms_norm,
)
from halo.log import warn_once
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.checkpoint_graphs import (
    CollectiveGraphHooks,
    graph_tokens,
    may_replay_graphs,
    register_graph_safe_layer,
    unchecked_graphs_forward,
)
from halo.models.gradient_checkpointing import (
    active_recompute_scope,
    in_backward_pass,
    install_output_projection,
    is_plain_projection,
    output_projection,
    output_sum,
    patch_layer_forward,
    plain_product,
    projects_graph_only,
    recompute_keep,
    replayed_projection,
)
from halo.models.kernel_warmups import forward_token_budget, register_kernel_warmup
from halo.models.residual_handoff import hand_over, take_unwritten_sum, uses_fused_add_norm, write_sum
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Tokens a block's forward must reach for its norm to take the residual kernel: at fewer the host cost of its launches
# and autograd function outweighs the GPU time it saves, and the step is bound by the host. A block whose calls replay
# as CUDA graphs (at most HALO_CHECKPOINT_GRAPH_TOKENS) pays no host cost per replay, so it takes the kernel from
# _RESIDUAL_NORM_GRAPH_MIN_TOKENS, below which torch's norm is too short to cost more.
_RESIDUAL_NORM_MIN_TOKENS = 8192
_RESIDUAL_NORM_GRAPH_MIN_TOKENS = 1024
# The modules whose forward hooks only gather, cast or reshard a block's input and output, never reading their values:
# a block's sum may pass them unwritten.
_VALUE_BLIND_HOOK_MODULES = ("torch.distributed.fsdp", "halo.distributed.fsdp")
# Warnings already logged in this process.
_warned: set[str] = set()


def _projection_kernels_knob(name: str, default: str) -> LinearKernels | None:
    """The kernels a projections knob selects: on, MXFP8 for the product and the input gradient (the weight gradient
    stays bf16); ``dgrad``, the input gradient alone, so the forward and the loss keep bf16's bits; off, none."""
    value = env_str(name, default)
    if value.strip().lower() == "dgrad":
        return MXFP8_INPUT_GRAD_LINEAR
    flag = parse_flag(value)
    if flag is None:
        raise ValueError(f"{name}={value!r} is not one of 0, 1 or dgrad.")
    return MXFP8_LINEAR if flag else None


# MXFP8 operands for the Mamba mixers' in and out projections on forwards of at least HALO_MAMBA_MXFP8_MIN_TOKENS
# tokens, in every Mamba layer but the first and last HALO_MAMBA_MXFP8_EDGE_LAYERS of the model, where low precision
# costs the most. The threshold is 8,192: on 8x B200 Lightning gained 2.4% at 8192x1 and 2.8% at 16384x1 with them on
# (run2, Dec 10; the Dec 7 loss of 1.66% at 8192x1 came with the MXFP8 experts and dispatch on too).
MAMBA_MXFP8_PROJECTIONS = _projection_kernels_knob("HALO_MAMBA_MXFP8_PROJECTIONS", "1")
MAMBA_MXFP8_MIN_TOKENS = env_non_negative_int("HALO_MAMBA_MXFP8_MIN_TOKENS", 8192)
MAMBA_MXFP8_EDGE_LAYERS = env_non_negative_int("HALO_MAMBA_MXFP8_EDGE_LAYERS", 1)
# The same for each MLP's up and down projections (a MoE's shared expert, or a block's own MLP) and for attention's Q, K
# and V (one product over their stacked weights) and output projection, on forwards of at least
# HALO_DENSE_MXFP8_MIN_TOKENS tokens.
MLP_MXFP8_PROJECTIONS = _projection_kernels_knob("HALO_MLP_MXFP8_PROJECTIONS", "dgrad")
ATTENTION_MXFP8_PROJECTIONS = _projection_kernels_knob("HALO_ATTENTION_MXFP8_PROJECTIONS", "dgrad")
DENSE_MXFP8_MIN_TOKENS = env_non_negative_int("HALO_DENSE_MXFP8_MIN_TOKENS", 4096)
# A MoE's shared expert under its own knob, which where set decides it in place of HALO_MLP_MXFP8_PROJECTIONS: on
# forwards of at least HALO_SHARED_EXPERT_MXFP8_MIN_TOKENS tokens, off the model's first and last
# HALO_SHARED_EXPERT_MXFP8_EDGE_LAYERS MoE layers.
SHARED_EXPERT_MXFP8 = _projection_kernels_knob("HALO_SHARED_EXPERT_MXFP8", "1")
SHARED_EXPERT_MXFP8_MIN_TOKENS = env_non_negative_int("HALO_SHARED_EXPERT_MXFP8_MIN_TOKENS", 16384)
SHARED_EXPERT_MXFP8_EDGE_LAYERS = env_non_negative_int("HALO_SHARED_EXPERT_MXFP8_EDGE_LAYERS", 1)
# Attention's Q, K and V as one bf16 product over their stacked weights where they are not on MXFP8: K and V, 256
# columns each at Lightning's two KV heads, fill few of the GPU's SMs alone, and their input gradients sum into Q's in
# two more passes. Not bit for bit with three products, so off by default; 1 turns it on.
ATTENTION_FUSED_QKV = env_flag("HALO_ATTENTION_FUSED_QKV", False)
# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25

# Holds an entry once a shared expert first multiplied on MXFP8 under HALO_SHARED_EXPERT_MXFP8, which logs it once.
_shared_expert_mxfp8_logged: set[str] = set()


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def uses_mamba2_kernels() -> bool:
    return env_flag("HALO_MAMBA2_KERNELS", True)


def replays_scan_output() -> bool:
    return env_flag("HALO_MAMBA2_SCAN_OUTPUT_REPLAY", True)


def uses_block_norm_kernel() -> bool:
    return env_flag("HALO_NEMOTRON_H_BLOCK_NORM", True)


def uses_mlp_relu_squared_kernel() -> bool:
    return env_flag("HALO_NEMOTRON_H_MLP_RELU2", True)


def _replay_slot(owner: object) -> tuple[dict | None, torch.Tensor | None]:
    """Inside a gradient-driven checkpoint the first pass keeps the scan's output and the recompute replays it instead
    of running the output kernel again: returns the slot a first pass fills, or the output a recompute replays. The
    kept outputs are in the input's dtype, 2 bytes a value at bf16, which keeps every layer's held at once under the
    transient the kernel saves against the fp32 body in each recompute."""
    scope = active_recompute_scope()
    if scope is None or not scope.grad_enabled or not replays_scan_output():
        return None, None
    cache = scope.slot(owner, "output")
    if not scope.is_recompute:
        return cache, None
    output = cache.pop("output", None)
    if output is None:
        raise RuntimeError(
            "Nemotron-H's Mamba scan: the checkpoint recompute found no first-pass output to replay, so the first "
            "pass took another path (the fp32 body, or HALO_MAMBA2_KERNELS changed between the passes)."
        )
    return None, output


def _is_saved_state_discarded(*values) -> bool:
    """Whether autograd records no graph for a call on ``values``, so no backward reads what it saves: grad off (a
    reentrant checkpoint's first pass, a no_grad forward) or no tensor among them taking a gradient."""
    return not (
        torch.is_grad_enabled() and any(isinstance(value, torch.Tensor) and value.requires_grad for value in values)
    )


def _triton_scan(*arguments):
    cache, output = _replay_slot(_triton_scan)
    scanned, final_state = mamba2_chunk_scan(
        *arguments, output=output, discards_saved=_is_saved_state_discarded(*arguments)
    )
    if cache is not None:
        # Detached: the first pass's output becomes the checkpoint's own, and a replay linked to its graph would run
        # the checkpoint's backward again from inside itself.
        cache["output"] = scanned.detach()
    return scanned, final_state


def _chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """The Triton scan where it takes the layer, returning the input's dtype; the fp32 body otherwise, with autocast
    off, as it would run that body's state contractions in bf16."""
    if uses_mamba2_kernels():
        if supports_triton_chunk_scan(hidden_states, B, chunk_size):
            return _triton_scan(
                hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit
            )
        record_fallback(
            "mamba-scan-torch",
            "The Mamba scan runs its fp32 torch body: the Triton scan does not take %s %s with chunk %d on this GPU",
            tuple(hidden_states.shape),
            hidden_states.dtype,
            chunk_size,
            expected=True,
        )
    with torch.autocast(hidden_states.device.type, enabled=False):
        return _grouped_chunk_scan(
            hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit
        )


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    layout = None if seq_idx is None else _row_layout(seq_idx)
    if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
        if initial_states is not None or return_final_states:
            raise ValueError(
                "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                "training rows, which take none."
            )
        return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
    output, final_state = _chunk_scan(hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments)
    return (output, final_state) if return_final_states else output


def _geometry(mixer: nn.Module) -> Mamba2Geometry:
    return Mamba2Geometry(
        mixer.num_heads, mixer.head_dim, mixer.n_groups, mixer.ssm_state_size, mixer.chunk_size, mixer.time_step_limit
    )


def _hook_free(module: nn.Module) -> bool:
    """No hook waits on a call the fused path skips by reading the module's weights directly: FSDP2's unshard of a
    nested group, accelerate's placement."""
    return not (module._forward_pre_hooks or module._forward_hooks or getattr(module, "_hf_hook", None))


def _takes_fused_path(mixer: nn.Module, hidden_states: torch.Tensor, cache, attention_mask, kwargs: dict) -> bool:
    """A forward with no cache, no padding mask and one document per row, computing in a dtype the kernels take outside
    autocast, its parameters in that dtype; any other runs upstream's forward, whose scan and norm still take the
    kernels."""
    return (
        cache is None
        and kwargs.get("cache_params") is None
        and attention_mask is None
        and kwargs.get("seq_idx") is None
        and mixer.activation in ("silu", "swish")
        and _hook_free(mixer.conv1d)
        # The parameters the kernels read take the variant the load-time warm-up compiles in the compute dtype.
        and all(
            parameter.dtype == hidden_states.dtype
            for parameter in (mixer.conv1d.weight, mixer.A_log, mixer.D, mixer.dt_bias)
        )
        and uses_mamba2_kernels()
        and not torch.is_autocast_enabled(hidden_states.device.type)
        and supports_mamba2_conv_scan(
            hidden_states.device, hidden_states.dtype, _geometry(mixer), mixer.conv_kernel_size
        )
    )


def _kept_projection(
    owner: object,
    linear: nn.Module,
    hidden_states: torch.Tensor,
    unit: str | None = None,
    kernels: LinearKernels | None = None,
):
    """``linear(hidden_states)``, which a planned layer (or its ``unit``) holds from the first pass for the recompute,
    where a plain projection's backward takes it in place of the product; a measured recompute times the product.
    ``kernels`` multiply a plain projection, both ways."""
    keep = recompute_keep(owner, unit)
    # Checked only where kernels, a replay or a hold read it: outside a planned checkpoint the product alone runs.
    plain = (kernels is not None or keep.kept is not None or keep.first_pass) and is_plain_projection(
        linear, hidden_states
    )
    kernels = kernels if plain else None
    if keep.kept is not None and plain:
        return replayed_projection(linear, hidden_states, keep.kept, kernels)
    with keep.timed():
        projected = plain_product(linear, hidden_states, kernels)
    if plain:
        flops = 2 * projected.numel() * hidden_states.shape[-1]
        keep.hold(projected, nbytes=projected.untyped_storage().nbytes(), flops=flops)
    return projected


def _mxfp8_kernels(
    kernels: LinearKernels | None, hidden_states: torch.Tensor, min_tokens: int, *linears: nn.Module
) -> LinearKernels | None:
    """``kernels``, a knob's MXFP8 kernels, on a forward of at least ``min_tokens`` tokens where every one of ``linears``
    is a plain projection of ``hidden_states``'s dtype they take; None keeps them bf16. It reads only the layer and the
    input's shape, so a recompute multiplies as its first pass did."""
    if kernels is None:
        return None
    if hidden_states.numel() < min_tokens * hidden_states.shape[-1]:
        record_fallback(
            "mxfp8-projections-off:tokens",
            "A forward of %d tokens, below %d, keeps its MXFP8 projections bf16",
            hidden_states.numel() // max(hidden_states.shape[-1], 1),
            min_tokens,
            expected=True,
        )
        return None
    takes = all(
        is_plain_projection(linear, hidden_states) and supports_mxfp8_linear(hidden_states, linear.weight)
        for linear in linears
    )
    if not takes:
        record_fallback(
            "mxfp8-projections-off:shape",
            "A projection keeps bf16: not a plain projection of the input's dtype, or a shape or GPU the MXFP8 GEMM "
            "does not take (hidden state %s on %s)",
            tuple(hidden_states.shape),
            hidden_states.device,
            expected=True,
        )
    return kernels if takes else None


def _is_inner_layer(config, layer_idx: int | None, edge_layers: int) -> bool:
    """Whether layer ``layer_idx`` sits off the model's first and last ``edge_layers`` layers of its own block type,
    where low precision costs a hybrid most; False where the config lists no block types or the layer is unknown."""
    types = getattr(config, "layers_block_type", None)
    if types is None or layer_idx is None:
        return False
    positions = [index for index, block in enumerate(types) if block == types[layer_idx]]
    return edge_layers <= positions.index(layer_idx) < len(positions) - edge_layers


def _projection_kernels(mixer: nn.Module, hidden_states: torch.Tensor) -> LinearKernels | None:
    """:func:`_mxfp8_kernels` for both of ``mixer``'s projections under ``HALO_MAMBA_MXFP8_PROJECTIONS``, off the model's
    first and last ``HALO_MAMBA_MXFP8_EDGE_LAYERS`` Mamba layers."""
    if MAMBA_MXFP8_PROJECTIONS is None:
        return None
    if not _is_inner_layer(mixer.config, mixer.layer_idx, MAMBA_MXFP8_EDGE_LAYERS):
        if getattr(mixer.config, "layers_block_type", None) is not None and mixer.layer_idx is not None:
            record_fallback(
                "mxfp8-mamba-off:edge-layer",
                "The first and last %d Mamba layers keep their projections bf16 (HALO_MAMBA_MXFP8_EDGE_LAYERS)",
                MAMBA_MXFP8_EDGE_LAYERS,
                expected=True,
            )
        return None
    return _mxfp8_kernels(
        MAMBA_MXFP8_PROJECTIONS, hidden_states, MAMBA_MXFP8_MIN_TOKENS, mixer.in_proj, mixer.out_proj
    )


def _is_shared_expert(mlp: nn.Module) -> bool:
    """Whether ``mlp`` is a MoE's shared expert: the layer index it latched (:func:`_patch_moe`) is a MoE block's."""
    types, own = getattr(mlp.config, "layers_block_type", None), getattr(mlp, "layer_idx", None)
    return types is not None and own is not None and types[own] == "moe"


def _takes_shared_expert_knob(mlp: nn.Module) -> bool:
    """Whether ``HALO_SHARED_EXPERT_MXFP8`` decides ``mlp`` in place of ``HALO_MLP_MXFP8_PROJECTIONS``: it is set and
    ``mlp`` is a MoE's shared expert."""
    return SHARED_EXPERT_MXFP8 is not None and _is_shared_expert(mlp)


def _mlp_kernels(mlp: nn.Module, hidden_states: torch.Tensor) -> LinearKernels | None:
    """:func:`_mxfp8_kernels` for both of ``mlp``'s projections: a MoE's shared expert's under
    ``HALO_SHARED_EXPERT_MXFP8`` where set, off the model's first and last ``HALO_SHARED_EXPERT_MXFP8_EDGE_LAYERS`` MoE
    layers; else under ``HALO_MLP_MXFP8_PROJECTIONS``."""
    if _takes_shared_expert_knob(mlp):
        if not _is_inner_layer(mlp.config, mlp.layer_idx, SHARED_EXPERT_MXFP8_EDGE_LAYERS):
            return None
        kernels = _mxfp8_kernels(
            SHARED_EXPERT_MXFP8, hidden_states, SHARED_EXPERT_MXFP8_MIN_TOKENS, mlp.up_proj, mlp.down_proj
        )
        if kernels is not None and not _shared_expert_mxfp8_logged:
            _shared_expert_mxfp8_logged.add("multiplied")
            if is_global_main_process():
                logger.info("A shared expert multiplies its projections on MXFP8 (HALO_SHARED_EXPERT_MXFP8).")
        return kernels
    return _mxfp8_kernels(MLP_MXFP8_PROJECTIONS, hidden_states, DENSE_MXFP8_MIN_TOKENS, mlp.up_proj, mlp.down_proj)


def _fused_forward(mixer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """The mixer with its conv and scan as one function, whose backward writes the projection's gradient in place; the
    projections and the norm run as modules, so their adapters and hooks apply. The recompute replays the scan's output
    and skips the output projection's product, the input projection's where the layer keeps it, and the scan's state
    walk where the layer's ``states`` unit keeps the chunk states (planned apart, as they save few FLOPs a byte)."""
    batch, length, _ = hidden_states.shape
    kernels = _projection_kernels(mixer, hidden_states)
    projected = _kept_projection(_fused_forward, mixer.in_proj, hidden_states, kernels=kernels)
    cache, output = _replay_slot(_fused_forward)
    keep = recompute_keep(mamba2_conv_scan, unit="states")
    parameters = (mixer.conv1d.weight, mixer.conv1d.bias, mixer.A_log, mixer.D, mixer.dt_bias)
    scanned, gate, states = mamba2_conv_scan(
        projected,
        *parameters,
        _geometry(mixer),
        output,
        discards_saved=_is_saved_state_discarded(projected, *parameters),
        states=keep.kept,
        time_states=keep.timed,
    )
    if keep.kept is None:
        # The walk's MMAs: per chunk and head, the state's head_dim x state values over the chunk's steps.
        flops = 2 * states.entering.numel() * mixer.chunk_size
        nbytes = states.entering.untyped_storage().nbytes() + states.final.untyped_storage().nbytes()
        keep.hold(states, nbytes=nbytes, flops=flops)
    if cache is not None:
        # Detached: the first pass's output becomes the checkpoint's own, and a replay linked to its graph would run
        # the checkpoint's backward again from inside itself.
        cache["output"] = scanned.detach()
    normed = mixer.norm(scanned.reshape(batch, length, -1), gate)
    return output_projection(mixer.out_proj, normed.to(hidden_states.dtype), kernels)


def _mamba_layouts(model: nn.Module) -> set[tuple]:
    """``(device, parameter dtype, norm weight dtype, geometry, conv width, conv bias, norm group, norm eps)`` of each
    CUDA Mamba mixer of ``model``."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer) and module.D.device.type == "cuda":
            conv = (module.conv_kernel_size, module.conv1d.bias is not None)
            norm = (module.norm.group_size, module.norm.variance_epsilon)
            layouts.add((module.D.device, module.D.dtype, module.norm.weight.dtype, _geometry(module), *conv, *norm))
    return layouts


def _compute_dtypes(parameter_dtype: torch.dtype) -> tuple[torch.dtype, ...]:
    """The dtypes a mixer can compute in: its parameters', and over fp32 ones bf16 or fp16, which mixed precision or
    autocast cast to after load."""
    if parameter_dtype == torch.float32:
        return (torch.float32, torch.bfloat16, torch.float16)
    return (parameter_dtype,)


def warm_mamba2_kernels(model: nn.Module, part: tuple[int, int] | None = None) -> None:
    """Compile the kernels each CUDA Mamba mixer of ``model`` can run (the fused conv and scan, the scan alone, the gated
    norm), forward and backward, in every dtype it can compute in and with its norm weight stored or cast, so no step
    compiles one. Rank-local, no collective; a no-op with the knob off. ``part`` ``(i, 4)``: only the ``i``-th family,
    the fused conv and scan, the chunk scan, its state walk or the gated norm, for the ranks' split warm-up."""
    if not uses_mamba2_kernels():
        return
    family = None if part is None else part[0]
    for device, parameter_dtype, weight_dtype, geometry, conv_width, conv_bias, group, eps in sorted(
        _mamba_layouts(model), key=str
    ):
        heads, head_dim, groups, state, chunk = geometry[:5]
        for dtype in _compute_dtypes(parameter_dtype):
            if family in (None, 0) and supports_mamba2_conv_scan(device, dtype, geometry, conv_width):
                warm_mamba2_conv_scan(device, dtype, geometry, conv_width, conv_bias)
            probe = torch.empty(1, 1, heads, head_dim, device=device, dtype=dtype)
            scanned = supports_triton_chunk_scan(probe, probe.new_empty(1, 1, groups, state), chunk)
            if scanned and family in (None, 1):
                warm_mamba2_scan_kernels(
                    device, dtype, heads, head_dim, groups, state, chunk, state_walk=family is None
                )
            if scanned and family == 2:
                warm_state_walk(device, dtype, heads, head_dim, groups, state, chunk)
            if family not in (None, 3):
                continue
            # The fp32 body hands the norm fp32; the gate is a slice of the projection, in the compute dtype.
            x = torch.zeros(1, 2, heads * head_dim, device=device, dtype=dtype if scanned else torch.float32)
            projection = geometry.inner + geometry.conv_channels + heads
            gate = torch.zeros(1, 2, projection, device=device, dtype=dtype, requires_grad=True)[..., : geometry.inner]
            for norm_dtype in {weight_dtype, dtype}:
                weight = torch.ones(heads * head_dim, device=device, dtype=norm_dtype, requires_grad=True)
                leaves = (x.requires_grad_(True), gate, weight)
                torch.autograd.grad(gated_rms_norm(x, gate, weight, eps, group).float().sum(), leaves)


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if _takes_fused_path(self, hidden_states, cache, attention_mask, kwargs):
            return _fused_forward(self, hidden_states)
        return original_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_gated_norm() -> None:
    """The gated norm on its kernel where it takes a gate on CUDA: the eager form keeps four fp32 copies of the
    scan's output for its backward and launches about nine kernels a pass."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if gate is None or not hidden_states.is_cuda or not uses_mamba2_kernels():
            return original_forward(self, hidden_states, gate)
        return gated_rms_norm(hidden_states, gate, self.weight, self.variance_epsilon, self.group_size)

    patch_layer_forward(norm_cls, forward)


def _norm_takes_kernel(block: nn.Module, hidden_states: torch.Tensor, kwargs: dict) -> bool:
    """:func:`_takes_residual_norm` but for the weight's dtype, which a block whose FSDP2 unit is not gathered yet does
    not hold."""
    tokens = hidden_states.numel() // hidden_states.shape[-1]
    graphed = (
        getattr(block, "_checkpoint_graphs", None) is not None
        and _RESIDUAL_NORM_GRAPH_MIN_TOKENS <= tokens <= graph_tokens()
    )
    return (
        "past_key_values" not in kwargs
        and (tokens >= _RESIDUAL_NORM_MIN_TOKENS or graphed)
        and uses_block_norm_kernel()
        and isinstance(block.norm, nemotron_modeling.NemotronHRMSNorm)
        and _hook_free(block.norm)
    )


def _takes_residual_norm(block: nn.Module, hidden_states: torch.Tensor, kwargs: dict) -> bool:
    """A long forward, or a graphed block's forward, through a hook-free norm whose weight the hidden state already
    matches in dtype, so upstream's cast is a no-op."""
    return _norm_takes_kernel(block, hidden_states, kwargs) and supports_residual_rms_norm(
        hidden_states, block.norm.weight
    )


def _sums_residual_in_mixer(block: nn.Module) -> bool:
    """An MoE block whose EP layer takes the residual and returns the block's output, the residual, routed and shared
    outputs summed in one pass."""
    supports = getattr(block.mixer, "supports_block_residual", None)
    return supports is not None and supports()


def _value_blind(hooks: dict) -> bool:
    return all(getattr(hook, "__module__", "").startswith(_VALUE_BLIND_HOOK_MODULES) for hook in hooks.values())


def _hands_off(block: nn.Module, hidden_states: torch.Tensor, kwargs: dict) -> bool:
    """Whether ``block``'s forward passes its output sum unwritten to the next block (``HALO_FUSED_ADD_NORM``): a
    training forward, not a recompute, both blocks running their forwards eagerly at this length (no graph copies the
    sum in), no hook between them that could read it, and the next block's norm on the kernel whose fused variant
    writes it (which re-checks its gathered weight, else writes the sum first)."""
    following = getattr(block, "_next_block", None)
    following = following() if following is not None else None
    if following is None or not block.training or in_backward_pass() or not uses_fused_add_norm():
        return False
    tokens = hidden_states.numel() // hidden_states.shape[-1]
    if may_replay_graphs(block, tokens) or may_replay_graphs(following, tokens):
        return False
    if (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or not (_value_blind(block._forward_hooks) and _value_blind(following._forward_pre_hooks))
    ):
        warn_once(
            logger,
            _warned,
            "handoff-hooks",
            "HALO_FUSED_ADD_NORM: a forward hook other than FSDP's sits "
            "between two blocks, so their output sum is written and read back as without the knob.",
        )
        return False
    return _norm_takes_kernel(following, hidden_states, kwargs)


def _link_blocks(model: nn.Module) -> None:
    """Each decoder block of ``model``'s forward knows the block after it, relinked when the layer list changes."""
    layers = tuple(model.layers)
    if getattr(model, "_linked_layers", None) == layers:
        return
    for index, block in enumerate(layers):
        block._next_block = weakref.ref(layers[index + 1]) if index + 1 < len(layers) else None
        block._follows_block = index > 0
    model._linked_layers = layers


def _patch_model_forward() -> None:
    model_cls = nemotron_modeling.NemotronHModel
    original_forward = model_cls.forward

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if uses_fused_add_norm():
            _link_blocks(self)
        return original_forward(self, *args, **kwargs)

    patch_layer_forward(model_cls, forward)


def _patch_block() -> None:
    """Each block's pre-norm on its kernel, which takes the residual's gradient into its own backward pass, and the
    residual add as an output sum: the block's output is its checkpoint's, so a reentrant recompute leaves it
    unwritten. An EP MoE block's residual add joins its routed + shared sum on every forward. Under
    ``HALO_FUSED_ADD_NORM`` a block may hand that sum unwritten to the next block's norm, which writes it."""
    block_cls = nemotron_modeling.NemotronHBlock
    original_forward = block_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, position_ids=None, use_cache=False, **kwargs):
        terms = take_unwritten_sum(hidden_states, first_block=not getattr(self, "_follows_block", False))
        residual_norm = _takes_residual_norm(self, hidden_states, kwargs)
        if terms is not None and not (residual_norm and supports_add_residual_rms_norm(terms, self.norm.weight)):
            write_sum(hidden_states, terms)
            terms = None
        if not (residual_norm or _sums_residual_in_mixer(self)):
            return original_forward(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        if terms is not None:
            normed, residual = add_residual_rms_norm(
                hidden_states, terms, self.norm.weight, self.norm.variance_epsilon
            )
        elif residual_norm:
            normed, residual = residual_rms_norm(hidden_states, self.norm.weight, self.norm.variance_epsilon)
        else:
            # Upstream's norm, as its forward runs it.
            residual, normed = hidden_states, self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
        if cache is None and not use_cache and _hands_off(self, hidden_states, kwargs):
            hand_over(residual)
        if self.block_type == "linear_attention":
            mixed = self.mixer(normed, cache=cache, attention_mask=attention_mask, **kwargs)
        elif self.block_type == "full_attention":
            mixed, _ = self.mixer(
                hidden_states=normed,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        elif _sums_residual_in_mixer(self):
            return self.mixer(normed, residual=residual)
        else:
            mixed = self.mixer(normed)
        return output_sum(residual, mixed)

    patch_layer_forward(block_cls, unchecked_graphs_forward(forward))


def _mlp_knob(mlp: nn.Module) -> LinearKernels | None:
    """The kernels the knob deciding ``mlp`` selects, whatever its gates: ``HALO_SHARED_EXPERT_MXFP8``'s for a MoE's
    shared expert where set, else ``HALO_MLP_MXFP8_PROJECTIONS``'s."""
    return SHARED_EXPERT_MXFP8 if _takes_shared_expert_knob(mlp) else MLP_MXFP8_PROJECTIONS


def _mxfp8_products(module: nn.Module) -> tuple[tuple[nn.Linear, ...], ...]:
    """The products ``module`` multiplies on MXFP8 under its knob, each a tuple of the projections whose weights it
    stacks; none with the knob off."""
    if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer) and MAMBA_MXFP8_PROJECTIONS is not None:
        return (module.in_proj,), (module.out_proj,)
    if isinstance(module, nemotron_modeling.NemotronHMLP) and _mlp_knob(module) is not None:
        return (module.up_proj,), (module.down_proj,)
    if isinstance(module, nemotron_modeling.NemotronHAttention) and ATTENTION_MXFP8_PROJECTIONS is not None:
        return (module.q_proj, module.k_proj, module.v_proj), (module.o_proj,)
    return ()


def _takes_no_mxfp8_forward(module: nn.Module) -> bool:
    """Whether the run declares fewer tokens per forward than a Mamba mixer's or a shared expert's MXFP8 threshold, so
    no forward of ``module`` takes its MXFP8 products (a Mamba mixer at every shape below 32k tokens)."""
    budget = forward_token_budget()
    if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
        return 0 < budget < MAMBA_MXFP8_MIN_TOKENS
    shared = isinstance(module, nemotron_modeling.NemotronHMLP) and _takes_shared_expert_knob(module)
    return shared and 0 < budget < SHARED_EXPERT_MXFP8_MIN_TOKENS


def warm_mxfp8_projections(model: nn.Module) -> None:
    """Compile and load what each CUDA Mamba mixer's, MLP's and attention's projections run on MXFP8 under their knobs
    (:func:`warm_mxfp8_linear`), forward and backward, and a relu2 MLP's down projection with relu2 in its quantize
    (:func:`warm_relu_squared_mxfp8_linear`), so no step does. Rank-local, no collective; a no-op with the knobs off. A
    Mamba mixer's and a shared expert's are skipped where the run declares fewer tokens per forward than their
    threshold, as no forward of them then takes them."""
    shapes: dict[torch.device, set[tuple[int, int]]] = {}
    relu_squared_shapes: dict[torch.device, set[tuple[int, int]]] = {}
    for module in model.modules():
        unreachable = _takes_no_mxfp8_forward(module)
        for linears in _mxfp8_products(module):
            weight = linears[0].weight
            # Read before the token skip, so a GPU without the GEMMs says so at load whatever the run's length.
            if not (weight.is_cuda and supports_mxfp8_gemms(weight.device)):
                continue
            if unreachable:
                continue
            if weight.dtype == torch.bfloat16:
                rows = sum(linear.weight.shape[0] for linear in linears)
                shapes.setdefault(weight.device, set()).add((rows, weight.shape[1]))
        if not unreachable and _fuses_relu_squared(module):
            weight = module.down_proj.weight
            if weight.is_cuda and weight.dtype == torch.bfloat16:
                relu_squared_shapes.setdefault(weight.device, set()).add(tuple(weight.shape))
    for device, device_shapes in shapes.items():
        warm_mxfp8_linear(device, device_shapes)
    for device, device_shapes in relu_squared_shapes.items():
        warm_relu_squared_mxfp8_linear(device, device_shapes)


def warm_block_norm_kernels(model: nn.Module) -> None:
    """Compile the block norm's kernels for each CUDA block of ``model`` in every dtype it can compute in that they
    take, so no step compiles one. Rank-local, no collective; a no-op with the knob off."""
    if not uses_block_norm_kernel():
        return
    layouts = {
        (module.norm.weight.device, module.norm.weight.dtype, module.norm.weight.shape[0])
        for module in model.modules()
        if isinstance(module, nemotron_modeling.NemotronHBlock) and module.norm.weight.device.type == "cuda"
    }
    for device, weight_dtype, hidden in sorted(layouts, key=str):
        for dtype in _compute_dtypes(weight_dtype):
            if dtype in (torch.bfloat16, torch.float16):
                warm_residual_rms_norm(device, dtype, hidden)
                if uses_fused_add_norm():
                    warm_add_residual_rms_norm(device, dtype, hidden)


def _is_relu_squared_mlp(mlp: nn.Module) -> bool:
    """Whether ``mlp`` runs relu2, latched at its init; one built before the patch, as a composite's tower can be,
    latches it at its first call."""
    latched = getattr(mlp, "_relu_squared", None)
    if latched is None:
        latched = mlp._relu_squared = is_relu_squared_activation(mlp.act_fn)
    return latched


def _takes_relu_squared_kernel(mlp: nn.Module, hidden: torch.Tensor) -> bool:
    """A relu2 MLP's CUDA up projection with autocast off, whose torch relu2 returns the input's dtype."""
    return (
        _is_relu_squared_mlp(mlp)
        and hidden.is_cuda
        and uses_mlp_relu_squared_kernel()
        and not torch.is_autocast_enabled(hidden.device.type)
    )


def _fuses_relu_squared(module: nn.Module) -> bool:
    """Whether a relu2 MLP's down projection, multiplied on MXFP8 under its knob, takes relu2 into its row quantize."""
    return (
        isinstance(module, nemotron_modeling.NemotronHMLP)
        and _mlp_knob(module) is MXFP8_LINEAR
        and _is_relu_squared_mlp(module)
        and uses_mlp_relu_squared_kernel()
    )


def _patch_mlp() -> None:
    """The MLP's relu2 (a block's own and a MoE's shared expert) in one kernel each way with torch's bits, where the eager
    form launches two forward and three backward kernels over the ``[tokens, intermediate]`` plane, and its up
    projection a keep of the recompute plan."""
    mlp_cls = nemotron_modeling.NemotronHMLP
    original_init = mlp_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._relu_squared = is_relu_squared_activation(self.act_fn)
        # A block's own MLP gets its layer index from the block; a MoE's shared expert from the MoE (_patch_moe).
        self.layer_idx = kwargs.get("layer_idx")

    @functools.wraps(mlp_cls.forward)
    def forward(self, x):
        kernels = _mlp_kernels(self, x)
        # Its own keep unit: the up projection saves less recompute a byte than the layer's other keeps.
        hidden = _kept_projection(forward, self.up_proj, x, unit="mlp_up_projection", kernels=kernels)
        if _takes_relu_squared_kernel(self, hidden):
            if kernels is MXFP8_LINEAR and not projects_graph_only(self.down_proj, hidden):
                # relu2 squared in the down product's row quantize, one pass over the up projection's output.
                return relu_squared_mxfp8_linear(hidden, self.down_proj.weight)
            hidden = relu_squared(hidden.reshape(-1, hidden.shape[-1])).view(hidden.shape)
        else:
            hidden = self.act_fn(hidden)
        return output_projection(self.down_proj, hidden, kernels)

    mlp_cls.__init__ = __init__
    patch_layer_forward(mlp_cls, forward)


def _patch_moe() -> None:
    """A MoE's shared expert latches the MoE block's layer index, which upstream hands the MoE alone."""
    moe_cls = nemotron_modeling.NemotronHMoE
    original_init = moe_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config, layer_idx=None):
        original_init(self, config, layer_idx=layer_idx)
        self.shared_experts.layer_idx = layer_idx

    moe_cls.__init__ = __init__


def _takes_fused_qkv(qkv: tuple[nn.Module, ...], hidden_states: torch.Tensor) -> bool:
    """Whether attention's Q, K and V take one bf16 product under ``HALO_ATTENTION_FUSED_QKV``: plain projections of
    plain weights (a tensor subclass such as a TP shard's DTensor keeps three). It reads only the layer and the input,
    so a recompute multiplies as its first pass did."""
    return ATTENTION_FUSED_QKV and all(
        is_plain_projection(linear, hidden_states) and type(linear.weight) in (nn.Parameter, torch.Tensor)
        for linear in qkv
    )


def _patch_attention() -> None:
    """Attention's Q, K and V as one product over their stacked weights, on MXFP8 with its output projection under
    ``HALO_ATTENTION_MXFP8_PROJECTIONS``, else in bf16 under ``HALO_ATTENTION_FUSED_QKV``; the parameters stay three,
    each taking its slice of the stacked gradient."""
    attention_cls = nemotron_modeling.NemotronHAttention
    stock = attention_cls.forward

    @functools.wraps(stock)
    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        qkv = (self.q_proj, self.k_proj, self.v_proj)
        # Training only: a cache, under either name, takes upstream's forward.
        cacheless = cache is None and kwargs.get("past_key_values") is None
        selected = ATTENTION_MXFP8_PROJECTIONS if cacheless else None
        kernels = _mxfp8_kernels(selected, hidden_states, DENSE_MXFP8_MIN_TOKENS, *qkv, self.o_proj)
        if kernels is None and not (cacheless and _takes_fused_qkv(qkv, hidden_states)):
            return stock(self, hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)
        product = F.linear if kernels is None else kernels.product
        stacked = product(hidden_states, torch.cat([linear.weight for linear in qkv]))
        heads = (*hidden_states.shape[:-1], -1, self.head_dim)
        query, key, value = (
            part.view(heads).transpose(1, 2) for part in stacked.split([linear.out_features for linear in qkv], -1)
        )
        interface = nemotron_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, nemotron_modeling.eager_attention_forward
        )
        dropout = self.attention_dropout if self.training else 0.0
        output, weights = interface(
            self, query, key, value, attention_mask, dropout=dropout, scaling=self.scaling, **kwargs
        )
        output = output.reshape(*hidden_states.shape[:-1], -1).contiguous()
        return output_projection(self.o_proj, output, kernels), weights

    patch_layer_forward(attention_cls, forward)


def warm_moe_kernels(model: nn.Module) -> None:
    """Compile the kernels of each CUDA MoE of ``model`` the EP layer runs (its router's top-k selection and the sparse
    backward of its replayed logits) and of each relu2 MLP, in every dtype it can compute in, so no step compiles one.
    Rank-local, no collective."""
    for module in model.modules():
        if isinstance(module, nemotron_modeling.NemotronHTopkRouter) and module.weight.device.type == "cuda":
            device = module.weight.device
            warm_topk_select(module.num_experts, module.top_k, (1, 2), device)
            for dtype in _compute_dtypes(module.weight.dtype):
                warm_replayed_linear_fp32_columns(module.hidden_dim, module.num_experts, module.top_k, device, dtype)
        if (
            isinstance(module, nemotron_modeling.NemotronHMLP)
            and _is_relu_squared_mlp(module)
            and module.up_proj.weight.device.type == "cuda"
            and uses_mlp_relu_squared_kernel()
        ):
            for dtype in _compute_dtypes(module.up_proj.weight.dtype):
                warm_relu_squared(module.intermediate_size, module.up_proj.weight.device, dtype)


def _install_output_projection_at_init(owner: type, attr: str) -> None:
    original_init = owner.__init__

    @functools.wraps(original_init)
    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        projection = getattr(self, attr)
        if isinstance(projection, nn.Linear):
            install_output_projection(projection)

    owner.__init__ = __init__


def _patch_output_projections() -> None:
    """The last projection of the attention mixer, of an MLP (a block's own or a MoE's shared expert) and of the MoE's
    latent output reaches its block's output through the MoE's sum and the residual add only, so it is graph-only in a
    reentrant recompute."""
    _install_output_projection_at_init(nemotron_modeling.NemotronHAttention, "o_proj")
    _install_output_projection_at_init(nemotron_modeling.NemotronHMLP, "down_proj")
    _install_output_projection_at_init(nemotron_modeling.NemotronHMoE, "fc2_latent_proj")


def _collective_graph_hooks(block: nn.Module) -> CollectiveGraphHooks | None:
    """An MoE block's EP layer's hooks, None where its dispatch reads receive counts on the host or there is none."""
    hooks = getattr(block.mixer, "collective_graph_hooks", None)
    return hooks() if hooks is not None else None


def _graph_admits(block: nn.Module) -> bool:
    """The Mamba and attention blocks, and an MoE block whose EP layer dispatches with its receive counts on the
    device."""
    return isinstance(block.mixer, (nemotron_modeling.NemotronHMamba2Mixer, nemotron_modeling.NemotronHAttention)) or (
        _collective_graph_hooks(block) is not None
    )


def _graph_refusal(block: nn.Module, kwargs: dict) -> str | None:
    """A cache and a row of several documents take paths that read the device back, and dropout draws."""
    if kwargs.get("cache") is not None or kwargs.get("cache_params") is not None or kwargs.get("use_cache"):
        return "a cache"
    boundaries = kwargs.get("cu_seq_lens_q")
    if kwargs.get("seq_idx") is not None or (boundaries is not None and boundaries.numel() > 2):
        return "a row of several documents"
    if getattr(block.mixer, "attention_dropout", 0.0):
        return "attention dropout"
    refusal = getattr(block.mixer, "checkpoint_graph_refusal", None)
    return refusal() if refusal is not None else None


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    verify_upstream_parameters(nemotron_modeling.NemotronHAttention.__init__, ("self", "config", "layer_idx"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHAttention.forward,
        ("self", "hidden_states", "attention_mask", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHMLP.__init__, ("self", "config", "intermediate_size", "kwargs"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHMLP.forward, ("self", "x"), patch)
    verify_upstream_parameters(nemotron_modeling.NemotronHMoE.__init__, ("self", "config", "layer_idx"), patch)
    verify_upstream_parameters(
        nemotron_modeling.NemotronHBlock.forward,
        ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
        patch,
    )
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_gated_norm()
    _patch_output_projections()
    _patch_mlp()
    _patch_moe()
    _patch_attention()
    _patch_block()
    _patch_model_forward()
    register_graph_safe_layer(nemotron_modeling.NemotronHBlock, _graph_admits, _graph_refusal, _collective_graph_hooks)
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(warm_mamba2_kernels, fallback=disable_gluon_kernels, parts=4)
    register_kernel_warmup(warm_mxfp8_projections)
    register_kernel_warmup(warm_block_norm_kernels, fallback=disable_gluon_kernels)
    register_kernel_warmup(warm_moe_kernels)
    if is_global_main_process():
        scan = "on the Triton kernels" if uses_mamba2_kernels() else "per group in fp32"
        logger.info(
            f"Patched Nemotron-H's Mamba scan and gated norm ({scan} where they take the layer), the block norm with "
            "its residual, the scan per document, its time-step limit, Radio's lambda1, and PEFT's Mamba target check "
            "to admit out_proj"
        )
