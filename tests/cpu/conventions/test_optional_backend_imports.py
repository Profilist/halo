#!/usr/bin/env python
"""Backends only some runs use stay out of every module's top level. In a training rank's import chain ClearML alone
cost 20-30 s (its jsonschema and rfc3987 grammars), bitsandbytes about 1 s, and the reference runs use neither."""

import ast
import subprocess
import sys

import pytest

from tests.common.repo import REPO_ROOT

_LAZY = ("clearml",)


def _top_level_imports(tree: ast.Module) -> set[str]:
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names


def test_no_module_imports_an_optional_backend_at_top_level():
    offending = [
        str(path.relative_to(REPO_ROOT))
        for path in sorted((REPO_ROOT / "halo").rglob("*.py"))
        if _top_level_imports(ast.parse(path.read_text())) & set(_LAZY)
    ]
    assert not offending, f"import {', '.join(_LAZY)} inside the code that uses it, not at the top of: {offending}"


def test_the_examples_callback_and_the_lazy_loader_import_neither_backend():
    probe = (
        "import sys, halo.callbacks.generate_examples, halo.model_loading.lazy_safetensors.conversion_selection; "
        "print(sorted({'clearml', 'bitsandbytes'} & set(sys.modules)))"
    )
    result = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip().splitlines()[-1] == "[]"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
