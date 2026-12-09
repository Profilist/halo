#!/usr/bin/env python
"""FA4's warm-up as units (``HALO_SPLIT_FA4_WARMUP``): every call geometry and backward packing choice is one unit, a
``part`` runs a disjoint slice of them, a unit that raises costs only itself, and the attention warm-up first runs each
rank's share where a node's ranks share FA4's kernel cache, then the whole warm-up."""

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
from torch import nn

from halo import fallbacks
from halo.model_loading.parallel import whole_model
from halo.models.attention import backend_setup
from halo.models.attention.layout import AttentionCall
from tests.common.gloo import run_gloo_ranks


class _Config:
    pass


def _model() -> nn.Module:
    model = nn.Linear(1, 1)
    model.config = _Config()
    return model


@pytest.fixture
def fa4(monkeypatch):
    calls: list = []

    def kernel(_name, varlen=True):
        def call(q, k, v, **kwargs):
            if kwargs.get("fail"):
                raise RuntimeError("cold compile")
            grad = torch.is_grad_enabled() and q.requires_grad
            calls.append((varlen, q.shape[-3], os.environ.get(backend_setup.FA4_BWD_PACK_GQA_ENV), grad))
            return q * 1.0

        return call

    geometry = AttentionCall(heads=4, kv_heads=2, head_dim=8, v_head_dim=8, window=None, scaling=None, softcap=None)
    monkeypatch.setattr(backend_setup, "effective_attn_implementation", lambda _config: "flash_attention_4")
    monkeypatch.setattr(backend_setup, "attention_calls", lambda _model: {geometry})
    monkeypatch.setattr(backend_setup, "non_causal_attention_calls", lambda *_a: [])
    monkeypatch.setattr(backend_setup, "flash_kernel", kernel)
    monkeypatch.setattr(backend_setup, "uses_gpt_oss_sinks", lambda _config: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: None)
    monkeypatch.delenv(backend_setup.FA4_BWD_PACK_GQA_ENV, raising=False)
    return calls


def test_the_parts_split_the_units_and_cover_them(fa4):
    backend_setup.warm_fa4_kernels(_model(), dtype=torch.float32, device=torch.device("cpu"))
    whole = list(fa4)
    fa4.clear()
    for index in range(3):
        backend_setup.warm_fa4_kernels(_model(), dtype=torch.float32, device=torch.device("cpu"), part=(index, 3))
    assert sorted(fa4, key=str) == sorted(whole, key=str)
    # Four calls (dense and varlen at two lengths), each a no-grad forward and both packing choices with gradients.
    assert len([c for c in whole if not c[3]]) == 4 and {c[2] for c in whole if c[3]} == {"0", "1"}
    assert len(whole) == 12


def test_a_failing_unit_costs_only_itself(fa4, monkeypatch, caplog):
    monkeypatch.setattr(fallbacks, "_tallies", {})
    original = backend_setup.flash_kernel

    def flaky(name, varlen=True):
        call = original(name, varlen)
        return (lambda q, k, v, **kw: call(q, k, v, fail=True, **kw)) if not varlen else call

    monkeypatch.setattr(backend_setup, "flash_kernel", flaky)
    with caplog.at_level("WARNING", logger=backend_setup.__name__):
        backend_setup.warm_fa4_kernels(_model(), dtype=torch.float32, device=torch.device("cpu"))
    assert len(fa4) == 6 and all(call[0] for call in fa4)
    # Each failed unit counts, and the process warns once under the fallback prefix.
    assert fallbacks.taken_fallbacks()["fa4-warmup-unit-failed"].count == 4
    assert sum("FA4 warm-up unit failed" in record.getMessage() for record in caplog.records) == 1


def _worker(rank: int, out: str, shared: bool, enabled: bool, knob: bool) -> None:
    os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"] = str(Path(out) / ("cache" if shared else f"cache{rank}"))
    os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] = "1" if enabled else "0"
    whole_model.SPLIT_FA4_WARMUP = knob
    calls: list = []
    whole_model.warm_fa4_kernels = lambda _model, *, dtype, part=None: calls.append(part)
    for name in ("warm_flex_sliding_kernels", "warm_inkling2_relative_flex_kernels", "warm_masked_matmul_kernels"):
        setattr(whole_model, name, lambda *_a, **_k: None)
    whole_model._warm_frozen_bank_kernels = lambda _model: None
    whole_model.warm_attention_kernels(nn.Linear(1, 1), dtype=torch.bfloat16)
    Path(out, f"{rank}.json").write_text(json.dumps(calls))


@pytest.mark.parametrize(
    ("shared", "enabled", "knob", "expected"),
    [
        (True, True, True, [[[0, 2], None], [[1, 2], None]]),
        (False, True, True, [[None]] * 2),
        (True, False, True, [[None]] * 2),
        (True, True, False, [[None]] * 2),
    ],
    ids=["shared", "own_caches", "cache_off", "knob_off"],
)
def test_ranks_split_fa4_only_over_a_shared_cache(tmp_path, shared, enabled, knob, expected):
    run_gloo_ranks(_worker, 2, str(tmp_path), shared, enabled, knob, pg_timeout=timedelta(seconds=60))
    assert [json.loads(Path(tmp_path, f"{rank}.json").read_text()) for rank in range(2)] == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
