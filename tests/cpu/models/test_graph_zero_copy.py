#!/usr/bin/env python
"""CPU tests for ``HALO_GRAPH_ZERO_COPY`` and ``HALO_EP_CPU_AGREE``."""

import sys

import pytest

from halo.distributed.expert_parallel.deepep import settings as deepep_settings
from halo.models import checkpoint_graphs


def test_graph_zero_copy_knob_and_toggle(monkeypatch):
    assert checkpoint_graphs.uses_graph_zero_copy() is True
    monkeypatch.setenv("HALO_GRAPH_ZERO_COPY", "0")
    assert checkpoint_graphs.uses_graph_zero_copy() is False


def test_ep_cpu_agree_default():
    assert deepep_settings.EP_CPU_AGREE is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
