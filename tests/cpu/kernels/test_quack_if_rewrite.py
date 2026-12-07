#!/usr/bin/env python
"""quack's mixed ``const_expr`` ``if`` rewrite, scoped back to quack's and FlashAttention 4's kernels: a function of a
``quack`` or ``flash_attn.cute`` module still takes it (FA4 is written against it), one of any other module the stock
DSL's ``visit_If``. Preprocessing only, no GPU."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from unittest import mock

import pytest

from halo.kernels.quack_if_rewrite import scope_quack_if_rewrite

_KERNEL = """
import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr


@cute.jit
def kernel(out: cute.Tensor, d: Int32, flag: cutlass.Constexpr[bool]):
    val = Int32(2)
    if const_expr(flag) and d == 1:
        val = Int32(1)
    out[0] = val
"""


def _kernel_in(module_name: str, tmp_path, monkeypatch):
    """``kernel`` from a real file imported as ``module_name``, as the DSL reads a function's source and module."""
    path = tmp_path / f"{module_name.replace('.', '_')}.py"
    path.write_text(_KERNEL)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return inspect.unwrap(module.kernel)


def _rewritten(function, rewrite_module, preprocessor_cls) -> bool:
    """Whether preprocessing ``function`` as the DSL does, with its module's globals, ran quack's rewrite."""
    calls = []
    stock = rewrite_module._rewrite_elif_chain

    def counted(node):
        calls.append(node)
        return stock(node)

    preprocessor = preprocessor_cls(["cutlass"])
    with mock.patch.object(rewrite_module, "_rewrite_elif_chain", counted), preprocessor.get_session() as session:
        session.transform(function, dict(function.__globals__))
    return bool(calls)


def test_only_quacks_kernels_take_the_rewrite(tmp_path, monkeypatch):
    rewrite_module = pytest.importorskip("quack.dsl.mixed_constexpr_if")
    preprocessor_cls = pytest.importorskip("cutlass.base_dsl.ast_preprocessor").DSLPreprocessor
    third_party = _kernel_in("other_kernels._halo_probe", tmp_path, monkeypatch)
    if not getattr(preprocessor_cls, "_halo_scoped_quack_if_rewrite", False):
        assert _rewritten(third_party, rewrite_module, preprocessor_cls), "premise: quack's import rewrites everyone's"
    scope_quack_if_rewrite()
    assert _rewritten(_kernel_in("quack._halo_probe", tmp_path, monkeypatch), rewrite_module, preprocessor_cls)
    fa4 = _kernel_in("flash_attn.cute._halo_probe", tmp_path, monkeypatch)
    assert _rewritten(fa4, rewrite_module, preprocessor_cls), "FA4's kernels lost the rewrite they are written against"
    assert not _rewritten(third_party, rewrite_module, preprocessor_cls), "a kernel outside quack and FA4 took it"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
