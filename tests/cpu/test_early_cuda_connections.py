#!/usr/bin/env python
"""CPU test verifying ``HALO_CUDA_MAX_CONNECTIONS`` applies in ``halo/__init__.py`` ahead of ``trl`` in ``sft.py``."""

import pathlib
import sys

import pytest


def test_sft_imports_halo_before_trl():
    src = pathlib.Path("scripts/training/sft.py").read_text(encoding="utf-8")
    assert src.index("import halo") < src.index("from trl import SFTConfig")


def test_init_reads_halo_cuda_max_connections():
    src = pathlib.Path("halo/__init__.py").read_text(encoding="utf-8")
    assert src.index("HALO_CUDA_MAX_CONNECTIONS") < src.index("import torch")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
