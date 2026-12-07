#!/usr/bin/env python
"""``HALO_SHARD_KERNEL_WARMUPS`` on two gloo ranks: with the EP loader's share, ranks sharing one Triton cache directory
split the warm-ups, meet at a barrier and then run every warm-up on every rank; ranks whose cache directories differ,
a load without a share, and the knob off all keep every rank running each warm-up once."""

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
from torch import nn

from halo.model_loading.parallel import ep
from halo.models import kernel_warmups
from tests.common.gloo import run_gloo_ranks


class _Recorded:
    def __init__(self, name: str, calls: list):
        self.__name__, self.calls = name, calls

    def __call__(self, _model: nn.Module) -> None:
        self.calls.append(self.__name__)


def _worker(rank: int, out: str, shared: bool, collective: bool, knob: bool) -> None:
    os.environ["TRITON_CACHE_DIR"] = str(Path(out) / ("cache" if shared else f"cache{rank}"))
    ep.SHARD_KERNEL_WARMUPS = knob
    calls: list = []
    kernel_warmups._warmups = {_Recorded(name, calls): None for name in ("a", "b", "c")}
    kernel_warmups.warm_registered_kernels(nn.Linear(1, 1), ep.kernel_warmup_share() if collective else None)
    Path(out, f"{rank}.json").write_text(json.dumps(calls))


@pytest.mark.parametrize(
    ("shared", "collective", "knob", "expected"),
    [
        (True, True, True, [["a", "c", "a", "b", "c"], ["b", "a", "b", "c"]]),
        (False, True, True, [["a", "b", "c"]] * 2),
        (True, False, True, [["a", "b", "c"]] * 2),
        (True, True, False, [["a", "b", "c"]] * 2),
    ],
    ids=["shared", "own_caches", "not_collective", "knob_off"],
)
def test_the_ranks_split_the_warm_ups_only_over_a_shared_cache(tmp_path, shared, collective, knob, expected):
    run_gloo_ranks(_worker, 2, str(tmp_path), shared, collective, knob, pg_timeout=timedelta(seconds=60))
    assert [json.loads(Path(tmp_path, f"{rank}.json").read_text()) for rank in range(2)] == expected


def test_a_single_process_runs_each_warm_up_once(monkeypatch):
    calls: list = []
    monkeypatch.setattr(kernel_warmups, "_warmups", {_Recorded(name, calls): None for name in ("a", "b")})
    share = ep.kernel_warmup_share()
    kernel_warmups.warm_registered_kernels(nn.Linear(1, 1), share)
    assert share is None and calls == ["a", "b"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
