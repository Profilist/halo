#!/usr/bin/env python
"""The causal conv kernels Mamba-2's fused mixer runs (``halo/kernels/causal_conv1d.py``) against the fp64 conv, and
their launches at every row shape against the warm-up row's specialization, under Triton's interpreter in a fresh
process."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "CAUSAL_CONV1D_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.mamba2_reference import {check}
print({marker!r} + "|".join({check}()))
"""


def test_the_conv_matches_the_fp64_conv_forward_and_backward():
    assert probe_findings(_PROBE.format(check="conv_mismatches", marker=_MARKER), _MARKER) == []


def test_every_row_shape_launches_the_warm_up_binaries():
    assert probe_findings(_PROBE.format(check="conv_launch_key_findings", marker=_MARKER), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
