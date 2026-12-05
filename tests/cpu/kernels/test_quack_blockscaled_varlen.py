#!/usr/bin/env python
"""The rewrite that lets quack's epilogue mods take block-scaled varlen-M operands: each edit lands once at its line's
indent, a replacement's extra lines take that indent, decorators drop and the function takes its new name, a source
without an edit's text raises; on the installed quack 0.6.4 the patch applies, drops the varlen refusal, keeps the
gather one, and runs once. Source only, no GPU."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from halo.kernels import quack_blockscaled_varlen as qbv

_TOY = '''
import functools


def tag(fn):
    return fn


@tag
def toy(a, b, flag):
    """Doc line one.
       an indented doc line"""
    if flag:
        if a or b:
            raise ValueError("refused")
    return check(
        a, b
    )


def check(a, b, extra=None):
    return (a, b, extra)
'''


def _toy_module(tmp_path, monkeypatch):
    path = tmp_path / "toy_blockscaled.py"
    path.write_text(_TOY)
    spec = importlib.util.spec_from_file_location("toy_blockscaled", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "toy_blockscaled", module)
    spec.loader.exec_module(module)
    return module


def test_edits_land_at_their_indent(tmp_path, monkeypatch) -> None:
    toy = _toy_module(tmp_path, monkeypatch)
    edits = (
        ('if a or b:\nraise ValueError("refused")', 'if b:\nraise ValueError("refused b")'),
        ("a, b\n", "a, b,\nextra=flag,\n"),
    )
    rewritten = qbv._rewritten(toy.toy, edits, "toy_rewritten")
    assert rewritten.__name__ == rewritten.__qualname__ == "toy_rewritten"
    assert rewritten.__doc__ == toy.toy.__doc__
    assert rewritten(1, 0, False) == (1, 0, False)
    assert rewritten(1, 0, True) == (1, 0, True), "the narrowed refusal still refused"
    with pytest.raises(ValueError, match="refused b"):
        rewritten(0, 1, True)


def test_a_missing_edit_raises(tmp_path, monkeypatch) -> None:
    toy = _toy_module(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="no longer holds"):
        qbv._rewritten(toy.toy, (("if a and b:\n", "if b:\n"),), "toy_rewritten")


def test_the_patch_applies_to_the_installed_quack_once(monkeypatch) -> None:
    frontend = pytest.importorskip("quack.epilogue.frontend")
    from quack.gemm_runtime import host  # noqa: PLC0415 — after the importorskip

    monkeypatch.setattr(frontend.EpiMod, "gemm", frontend.EpiMod.gemm)
    monkeypatch.setattr(host, "_compile_gemm_epi", host._compile_gemm_epi)
    monkeypatch.delattr(frontend.EpiMod, "_halo_blockscaled_varlen", raising=False)
    stock_gemm, stock_compile = frontend.EpiMod.gemm, host._compile_gemm_epi
    qbv.patch_quack_blockscaled_varlen_epilogues()
    patched_gemm, patched_compile = frontend.EpiMod.gemm, host._compile_gemm_epi
    assert patched_gemm is not stock_gemm and patched_compile is not stock_compile
    messages = [c for c in patched_gemm.__code__.co_consts if isinstance(c, str) and "does not support" in c]
    assert "blockscaled GEMM does not support gather yet" in messages, messages
    assert "blockscaled GEMM does not support varlen/gather yet" not in messages, messages
    qbv.patch_quack_blockscaled_varlen_epilogues()
    assert frontend.EpiMod.gemm is patched_gemm and host._compile_gemm_epi is patched_compile, "patched twice"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
