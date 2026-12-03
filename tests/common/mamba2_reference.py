"""fp64 references for Mamba-2's chunked scan and for its mixer between the projections (conv, scan, gated norm), as
transformers computes them, and the interpreted checks of the conv kernels against them."""

from math import inf

import torch
import torch.nn.functional as F

from halo.kernels import causal_conv1d
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys


def _segment_sums(increments):
    """``[batch, steps, heads]`` -> ``[batch, steps, steps, heads]``: at ``(t, s)`` the increments summed over ``(s,
    t]`` for ``s <= t``, ``-inf`` above. Summed directly, not as a difference of prefix sums: autograd through that
    difference leaves rounding residue on a step outside every segment, which its time step then multiplies."""
    size = increments.shape[1]
    upto = torch.ones(size, size, dtype=torch.bool, device=increments.device).tril()[None, :, :, None]
    rows = increments[:, None].expand(-1, size, -1, -1).masked_fill(~upto, 0.0)
    from_step = rows.flip(2).cumsum(2).flip(2)
    after = torch.cat([from_step[:, :, 1:], torch.zeros_like(from_step[:, :, :1])], 2)
    return after.masked_fill(~upto, float("-inf"))


def mamba2_scan_reference(
    hidden_states, dt, A, B, C, D, dt_bias, initial_states, chunk, softplus=True, dt_limit=(0.0, inf)
):
    """The quadratic form within each chunk and the state recurrence across chunks, B and C per head, every decay from
    direct segment sums."""
    x, dt, A, B, C = (t.double() for t in (hidden_states, dt, A, B, C))
    batch, length, heads, head_dim = x.shape
    per_group = heads // B.shape[2]
    B, C = B.repeat_interleave(per_group, 2), C.repeat_interleave(per_group, 2)
    dt = dt if dt_bias is None else dt + dt_bias.double()
    dt = (F.softplus(dt) if softplus else dt).clamp(*dt_limit)
    state = x.new_zeros(batch, heads, head_dim, B.shape[-1]) if initial_states is None else initial_states.double()
    outputs = []
    for start in range(0, length, chunk):
        rows = slice(start, start + chunk)
        increments = dt[:, rows] * A
        cumsum = increments.cumsum(1)
        gaps = _segment_sums(increments)
        scores = torch.einsum("bthn,bshn->btsh", C[:, rows], B[:, rows]) * gaps.exp()
        xdt = x[:, rows] * dt[:, rows, :, None]
        y = torch.einsum("btsh,bshp->bthp", scores, xdt)
        y = y + torch.einsum("bthn,bhpn->bthp", C[:, rows], state) * cumsum.exp()[..., None]
        outputs.append(y if D is None else y + D.double()[:, None] * x[:, rows])
        tail = gaps[:, -1].exp()
        state = state * cumsum[:, -1].exp()[..., None, None] + torch.einsum(
            "bshn,bshp->bhpn", B[:, rows] * tail[..., None], xdt
        )
    return torch.cat(outputs, 1), state


def causal_conv1d_reference(x, weight, bias, silu: bool):
    """``x [batch, length, channels]``, ``weight [channels, width]``: the depthwise causal conv as ``nn.Conv1d`` with
    ``width - 1`` padding computes it, cut to the input's length."""
    length, channels = x.shape[1:]
    out = F.conv1d(
        x.double().transpose(1, 2),
        weight.double().unsqueeze(1),
        None if bias is None else bias.double(),
        padding=weight.shape[1] - 1,
        groups=channels,
    )[..., :length].transpose(1, 2)
    return F.silu(out) if silu else out


def mamba2_mixer_reference(projected, conv_weight, conv_bias, A, D, dt_bias, norm_weight, geometry, norm_group, eps):
    """transformers' Mamba-2 mixer from its projection ``gate | x | B | C | dt`` to its gated norm's output, normalized
    over groups of ``norm_group`` features."""
    batch, length, _ = projected.shape
    inner, width = geometry.heads * geometry.head_dim, geometry.groups * geometry.state
    gate, conv_input, dt = projected.double().split([inner, inner + 2 * width, geometry.heads], -1)
    conv = causal_conv1d_reference(conv_input, conv_weight.reshape(conv_weight.shape[0], -1), conv_bias, True)
    x, B, C = conv.split([inner, width, width], -1)
    y, _ = mamba2_scan_reference(
        x.reshape(batch, length, geometry.heads, geometry.head_dim),
        dt,
        A,
        B.reshape(batch, length, geometry.groups, geometry.state),
        C.reshape(batch, length, geometry.groups, geometry.state),
        D,
        dt_bias,
        None,
        geometry.chunk,
        dt_limit=geometry.dt_limit,
    )
    gated = (y.reshape(batch, length, inner) * F.silu(gate)).reshape(batch, length, -1, norm_group)
    normed = gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + eps)
    return norm_weight.double() * normed.reshape(batch, length, inner)


# (width, bias, silu, batch, length): every width, both bias and SiLU settings, rows shorter than the taps, ragged
# strips over several programs.
CONV_CASES = (
    (4, True, True, 2, 1),
    (4, True, True, 2, 3),
    (4, True, True, 1, 70),
    (4, False, True, 2, 130),
    (3, True, False, 2, 67),
    (2, True, True, 1, 65),
)
# Channels short of one program's block, read from and written to column slices of wider rows.
_CONV_CHANNELS, _CONV_PAD = 40, 8
# (batch, length) each launch-key check runs against the warm-up's ragged two-chunk row.
_KEY_SHAPES = ((1, 1), (2, 64), (3, 65), (1, 300))
_WARM_LENGTH = 193


def _conv_rows(batch, length, generator, scale=1.0):
    """A column slice of wider rows, as the conv reads its input from the projection."""
    wide = torch.randn(batch, length, _CONV_CHANNELS + 2 * _CONV_PAD, generator=generator) * scale
    return wide[..., _CONV_PAD : _CONV_PAD + _CONV_CHANNELS]


def conv_mismatches() -> list[str]:
    """Each case where the conv kernels' output, input gradient, weight gradient or bias gradient moves past fp32
    rounding from the fp64 reference. fp32 on CPU, under ``TRITON_INTERPRET=1``."""
    findings = []
    for width, has_bias, silu, batch, length in CONV_CASES:
        generator = torch.Generator().manual_seed(width * 1000 + length)
        x = _conv_rows(batch, length, generator)
        weight = torch.randn(_CONV_CHANNELS, width, generator=generator) * 0.5
        bias = torch.randn(_CONV_CHANNELS, generator=generator) * 0.1 if has_bias else None
        dout = _conv_rows(batch, length, generator)
        out, dx = _conv_rows(batch, length, generator), _conv_rows(batch, length, generator)
        causal_conv1d.causal_conv1d_forward(x, weight, bias, silu, out)
        dweight, dbias = causal_conv1d.causal_conv1d_backward(dout, x, weight, bias, silu, dx)
        leaves = [t.double().requires_grad_(True) for t in (x, weight) + ((bias,) if has_bias else ())]
        reference = causal_conv1d_reference(leaves[0], leaves[1], leaves[2] if has_bias else None, silu)
        grads = torch.autograd.grad(reference, leaves, dout.double())
        pairs = {"out": (out, reference), "dx": (dx, grads[0]), "dweight": (dweight, grads[1])}
        if has_bias:
            pairs["dbias"] = (dbias, grads[2])
        case = f"width {width} bias {has_bias} silu {silu} {batch}x{length}"
        for name, (ours, theirs) in pairs.items():
            error = ((ours.double() - theirs).norm() / theirs.norm().clamp_min(1e-30)).item()
            if not error <= 1e-5:
                findings.append(f"{case}: {name} rel-L2 {error:.2e}")
    return findings


def conv_launch_key_findings() -> list[str]:
    """Each conv launch at a row shape whose Triton specialization differs from the warm-up row's, which would compile
    mid-step. Under ``TRITON_INTERPRET=1``."""
    kernels = [causal_conv1d._causal_conv1d_fwd_kernel, causal_conv1d._causal_conv1d_bwd_kernel]
    generator = torch.Generator().manual_seed(0)
    weight, bias = (
        torch.randn(_CONV_CHANNELS, 4, generator=generator),
        torch.randn(_CONV_CHANNELS, generator=generator),
    )
    findings = []
    with recorded_launch_keys(kernels) as launches:
        keys = {}
        for batch, length in ((1, _WARM_LENGTH),) + _KEY_SHAPES:
            launches.clear()
            x, out = _conv_rows(batch, length, generator), _conv_rows(batch, length, generator)
            causal_conv1d.causal_conv1d_forward(x, weight, bias, True, out)
            causal_conv1d.causal_conv1d_backward(out, x, weight, bias, True, _conv_rows(batch, length, generator))
            for name, names, key in launches:
                warm = keys.setdefault(name, key)
                moved = moved_arguments(names, key, warm)
                if moved:
                    findings.append(f"{name} at {batch}x{length}: specialized apart from the warm-up on {moved}")
    return findings
