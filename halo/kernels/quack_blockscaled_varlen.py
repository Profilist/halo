"""quack 0.6.4 runs block-scaled GEMMs over varlen-M groups on its plain kernel but not through an epilogue mod: the mod
path refuses them, validates their scales as dense ones and fakes the scale buffer with the groups' batch extent.
:func:`patch_quack_blockscaled_varlen_epilogues` lifts the three as quack's plain path handles them (one M-padded
``(1, tiles, rk, 32, 4, 4)`` scale buffer, group ``b`` at tile ``cu[b] // 128 + b``), leaving every other call as it
was."""

from __future__ import annotations

import inspect
import textwrap

# (quack 0.6.4's text, its replacement) per rewrite, each matched exactly once.
_GUARD = (
    'if varlen_m or gather_A:\nraise ValueError("blockscaled GEMM does not support varlen/gather yet")',
    'if gather_A:\nraise ValueError("blockscaled GEMM does not support gather yet")',
)
# The varlen branch of quack's validation reads B as (L, N, K), as its plain path hands it over.
_VALIDATION = (
    "A, B, SFA, SFB, device_capacity, b_kn=b_kn, fmt_a=fmt_a, fmt_b=fmt_b\n",
    "A, B.mT if b_kn and varlen_m else B, SFA, SFB, device_capacity, b_kn=b_kn and not varlen_m, fmt_a=fmt_a,\n"
    "fmt_b=fmt_b, num_batches=cu_seqlens_m.shape[0] - 1 if varlen_m else None,\n",
)
_FAKE_SCALES = (
    "mSFA = make_fake_sf_tensor(sf_dtype, l if sf_batched else None) if sf_dtype else None",
    "mSFA = make_fake_sf_tensor(sf_dtype, 1 if varlen_m else (l if sf_batched else None)) if sf_dtype else None",
)


def _rewritten(function, edits: tuple[tuple[str, str], ...], name: str):
    """``function``, unwrapped, compiled from its own source in its module's globals under ``name``, decorators
    dropped, with each edit applied once; raises where quack's source no longer holds an edit's text exactly once.
    Matching runs on the dedented source with each line's leading indent removed, so an edit spans lines whatever their
    nesting."""
    original = inspect.unwrap(function)
    source = textwrap.dedent(inspect.getsource(original))
    lines = source.splitlines(keepends=True)
    while lines[0].lstrip().startswith("@"):
        lines.pop(0)
    flat = "".join(line.lstrip(" ") for line in lines)
    indents = [len(line) - len(line.lstrip(" ")) for line in lines]
    for old, new in edits:
        if flat.count(old) != 1:
            raise RuntimeError(
                f"quack's {function.__qualname__} no longer holds {old.splitlines()[0]!r} once: the installed quack is "
                "not the 0.6.4 that patch_quack_blockscaled_varlen_epilogues rewrites"
            )
        start = flat[: flat.index(old)].count("\n")
        flat = flat.replace(old, new)
        # The replacement's extra lines take the indent of its first line.
        extra = new.count("\n") - old.count("\n")
        indents[start + 1 : start + 1] = [indents[start]] * extra
    body = "".join(" " * indent + line for indent, line in zip(indents, flat.splitlines(keepends=True), strict=True))
    body = body.replace(f"def {function.__name__}(", f"def {name}(", 1)
    namespace: dict = {}
    exec(compile(body, f"<halo rewrite of {function.__qualname__}>", "exec"), original.__globals__, namespace)
    rewritten = namespace[name]
    rewritten.__qualname__ = name
    return rewritten


def patch_quack_blockscaled_varlen_epilogues() -> None:
    """Let a quack epilogue mod run block-scaled (MXFP8) operands over varlen-M groups without a row gather: the mod
    GEMM takes them, validates the scales as quack's plain varlen path does, and compiles them under a cache name of
    their own, so every kernel compiled before keeps its cache entry. Idempotent; raises on a quack it does not know."""
    from quack.epilogue.frontend import EpiMod  # noqa: PLC0415 — optional dependency, imported by the caller
    from quack.gemm_runtime import host  # noqa: PLC0415 — optional dependency, imported by the caller

    if getattr(EpiMod, "_halo_blockscaled_varlen", False):
        return
    EpiMod.gemm = _rewritten(EpiMod.gemm, (_GUARD, _VALIDATION), "gemm")
    stock = host._compile_gemm_epi
    varlen_scales = host.jit_cache(_rewritten(stock, (_FAKE_SCALES,), "_compile_gemm_epi_varlen_scales"))
    signature = inspect.signature(inspect.unwrap(stock))

    def compile_gemm_epi(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        varlen_blockscaled = bound.get("varlen_m") and bound.get("sf_dtype") is not None
        return (varlen_scales if varlen_blockscaled else stock)(*args, **kwargs)

    host._compile_gemm_epi = compile_gemm_epi
    EpiMod._halo_blockscaled_varlen = True
