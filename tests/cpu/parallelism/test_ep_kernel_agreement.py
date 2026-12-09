#!/usr/bin/env python
"""A per-rank kernel fallback that would change what a dispatch sends is agreed across the dispatch group: a quack
expert FFN warm-up that raised on one rank alone turns the FFN and its MXFP8 rows off on every rank, and a DeepEP SM
count one rank picked alone gives way to the fewest any rank picked; both are unexpected fallbacks naming the ranks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from halo import fallbacks
from halo.distributed.expert_parallel.deepep import backends as ep_backends
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels import gpu_fallback, moe_expert_ffn
from tests.common.gloo import run_gloo_ranks

WORLD = 2


def _fail(error: BaseException):
    raise error


def _warmed_layer(fails: bool) -> SimpleNamespace:
    """An EP layer's latches as ``_warm_expert_kernels`` leaves them: the quack FFN's warm-up through
    ``warm_or_fall_back``, raising where this rank ``fails``, as a cold cache or an OOM can on one rank."""
    ffn = gpu_fallback.warm_or_fall_back(
        (lambda: _fail(RuntimeError("cuLaunchKernel: out of memory"))) if fails else (lambda: None),
        moe_expert_ffn.disable_quack_expert_ffn,
        "the quack expert FFN",
    )
    return SimpleNamespace(
        ep_size=WORLD,
        dispatcher=SimpleNamespace(dispatch_group=None),
        _quack_expert_ffn=ffn,
        _quack_expert_mxfp8=ffn,
        _expert_kernels_agreed=False,
    )


def _worker(rank: int, out: str, failing: list[int]) -> None:
    gpu_fallback.FALL_BACK = True
    # Strict mode would raise in the failing rank's warm-up while its peer waits in the agreement.
    fallbacks.STRICT = False
    layer = _warmed_layer(rank in failing)
    EPExpertComputeMixin._agree_expert_kernels(layer)
    # Latched: a second dispatch runs no collective, which a peer's lone first dispatch would otherwise wait on.
    EPExpertComputeMixin._agree_expert_kernels(layer)
    ep_backends.DEEPEP_NUM_SMS = 0
    picks = SimpleNamespace(get_theoretical_num_sms=lambda *args: _fail(ZeroDivisionError()) if rank == 1 else 32)
    backend = SimpleNamespace(buffer=picks, _d=SimpleNamespace(num_experts=128, dispatch_group=None))
    num_sms = ep_backends._ElasticBackend._agree_num_sms(backend, 6)
    result = {
        "latches": [layer._quack_expert_ffn, layer._quack_expert_mxfp8],
        "num_sms": num_sms,
        "taken": {kind: [tally.expected, tally.reason] for kind, tally in fallbacks.taken_fallbacks().items()},
    }
    Path(out, f"rank{rank}.json").write_text(json.dumps(result))


def _run(tmp_path, failing: list[int]) -> list[dict]:
    run_gloo_ranks(_worker, WORLD, str(tmp_path), failing)
    return [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(WORLD)]


def test_a_warm_up_that_raised_on_one_rank_turns_the_quack_path_off_on_every_rank(tmp_path):
    results = _run(tmp_path, failing=[1])
    assert [result["latches"] for result in results] == [[False, False]] * WORLD, (
        "a rank kept the quack FFN or its MXFP8 rows while its peer sends bf16 rows"
    )
    for rank, result in enumerate(results):
        expected, reason = result["taken"]["quack-expert-ffn-disagree"]
        assert not expected and "on ranks [1] alone" in reason, (rank, reason)
    assert "kernel-off:the-quack-expert-FFN" in results[1]["taken"]
    assert "kernel-off:the-quack-expert-FFN" not in results[0]["taken"]


def test_ranks_whose_warm_ups_agree_keep_their_path_and_log_nothing(tmp_path):
    results = _run(tmp_path, failing=[])
    assert [result["latches"] for result in results] == [[True, True]] * WORLD
    assert all("quack-expert-ffn-disagree" not in result["taken"] for result in results)


def test_one_ranks_deepep_sm_count_gives_way_to_the_fewest(tmp_path):
    """Rank 1's DeepEP divides by zero and falls back to 24 SMs; rank 0 picked 32: both launch 24 channels' worth."""
    results = _run(tmp_path, failing=[])
    assert [result["num_sms"] for result in results] == [ep_backends.DEEPEP_DEFAULT_INTERNODE_NUM_SMS] * WORLD
    for result in results:
        expected, reason = result["taken"]["deepep-num-sms-disagree"]
        assert not expected and "every rank takes 24" in reason
    assert "deepep-num-sms-default" in results[1]["taken"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
