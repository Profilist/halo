"""quack's ``import`` rewrites the CuTe DSL's mixed ``const_expr`` ``if`` tests for every kernel in the process
(quack#217), FlashAttention 4's included, which can change the names a later dynamic region carries;
:func:`scope_quack_if_rewrite` keeps it to kernels defined in quack's own modules."""

from __future__ import annotations

import os

# The module-level flag with which a module outside quack opts into the rewrite, as upstream's scoped patch reads it.
_OPT_IN_FLAG = "__quack_mixed_constexpr_if__"


def _rewrites(preprocessor, quack_dir: str) -> bool:
    """Whether the function being preprocessed is quack's: by its module, else by its source file."""
    try:
        session = preprocessor.session_data
    except (AssertionError, AttributeError):
        return False
    function_globals = getattr(session, "function_globals", None)
    if function_globals is not None:
        module = function_globals.get("__name__") or ""
        return module == "quack" or module.startswith("quack.") or function_globals.get(_OPT_IN_FLAG) is True
    file_name = os.path.abspath(getattr(session, "file_name", "") or "")
    return os.path.commonpath([file_name, quack_dir]) == quack_dir


def scope_quack_if_rewrite() -> None:
    """After ``import quack``: the patched ``visit_If`` rewrites quack's functions only and hands every other one to the
    stock DSL's. Idempotent; a no-op on a quack build that patches nothing or already scopes it."""
    import quack  # noqa: PLC0415 — optional dependency, imported by the caller
    from cutlass.base_dsl.ast_preprocessor import DSLPreprocessor  # noqa: PLC0415 — optional, ships with quack

    stock = getattr(DSLPreprocessor, "_quack_original_visit_If", None)
    if stock is None or getattr(DSLPreprocessor, "_halo_scoped_quack_if_rewrite", False):
        return
    rewriting = DSLPreprocessor.visit_If
    quack_dir = os.path.dirname(os.path.abspath(quack.__file__))

    def visit_if(self, node):
        return rewriting(self, node) if _rewrites(self, quack_dir) else stock(self, node)

    DSLPreprocessor.visit_If = visit_if
    DSLPreprocessor._halo_scoped_quack_if_rewrite = True
