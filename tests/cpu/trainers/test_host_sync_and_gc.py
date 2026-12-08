#!/usr/bin/env python
"""CPU tests for ``HALO_DISABLE_TRAINING_GC``,
``HALO_RECOMPUTE_CHECK_INTERVAL``, ``HALO_STEP_HOST_TRIM``, and fast ``single_row_varlen_kwargs``."""

import gc
from types import SimpleNamespace

import pytest
import torch

from halo.callbacks import efficiency as eff_mod
from halo.callbacks import recompute_plan as rp_mod
from halo.callbacks.efficiency import EfficiencyCallback
from halo.callbacks.training_gc import TrainingGCCallback
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.segment_markers import single_row_varlen_kwargs
from tests.common.repo import probe_findings


def test_training_gc_callback_disables_after_warmup_and_restores():
    was = gc.isenabled()
    gc.enable()
    try:
        cb = TrainingGCCallback(freeze_step=2, collect_interval=100)
        cb.on_step_end(None, SimpleNamespace(global_step=1), None)
        assert gc.isenabled()
        cb.on_step_end(None, SimpleNamespace(global_step=2), None)
        assert not gc.isenabled()
        cb.on_train_end(None, SimpleNamespace(global_step=3), None)
        assert gc.isenabled()
    finally:
        gc.unfreeze()
        if was:
            gc.enable()
        else:
            gc.disable()


def test_efficiency_callback_skips_attention_layout_when_mfu_off():
    cb = EfficiencyCallback(parallelism_config=ParallelismConfig(), report_mfu_diagnostics=False)
    cb.flops_model = SimpleNamespace(attention_layout="dummy-layout")

    class _Dummy:
        pass

    src = _Dummy()
    eff_mod.STEP_HOST_TRIM = True
    assert cb.bind_attention_work_source(src) is None
    eff_mod.STEP_HOST_TRIM = False
    assert cb.bind_attention_work_source(src) == "dummy-layout"
    eff_mod.STEP_HOST_TRIM = True


def test_recompute_check_interval_skips_steady_state_steps():
    calls = []

    class _FakeReader:
        def reserved_peak(self):
            calls.append("read")
            return 100

        def non_torch(self):
            return 10

        def peak(self):
            return 80

    cb = rp_mod.RecomputePlanCallback(
        expected_tokens=1024, total_device_bytes=10**10, margin=0.2, reader=_FakeReader()
    )
    cb._checked = True
    cb._first_round = None
    rp_mod.RECOMPUTE_CHECK_INTERVAL = 8
    cb._check(6)
    cb._check(7)
    assert len(calls) == 0
    cb._check(8)
    assert len(calls) == 1


def test_the_check_interval_defaults_to_every_fourth_step():
    """Unset, the settled plan checks world memory every fourth step: the OOM guard's window outweighs the ~0.1 ms a
    skipped check saves."""
    probe = (
        "import os; os.environ.pop('HALO_RECOMPUTE_CHECK_INTERVAL', None); "
        "from halo.callbacks import recompute_plan; print('INTERVAL:' + str(recompute_plan.RECOMPUTE_CHECK_INTERVAL))"
    )
    assert probe_findings(probe, "INTERVAL:") == ["4"]


def test_single_row_varlen_kwargs_matches_shape():
    batch = {"input_ids": torch.zeros((1, 1024), dtype=torch.long)}
    out = single_row_varlen_kwargs(batch)
    assert out["max_length_q"] == 1024
    assert out["max_length_k"] == 1024
    assert torch.equal(out["cu_seq_lens_q"], torch.tensor([0, 1024], dtype=torch.int32))


def test_a_skipped_check_leaves_its_steps_peak_to_the_next_check():
    """The plan resets the peak memory statistics only after a step whose peak a check read, so the kill switch sees
    the steps between checks too."""
    resets = []

    class _Reader:
        def reserved_peak(self):
            return 100

        def non_torch(self):
            return 10

        def peak(self):
            return 80

        def reset_peak(self):
            resets.append(True)

    cb = rp_mod.RecomputePlanCallback(expected_tokens=1024, total_device_bytes=10**10, margin=0.2, reader=_Reader())
    cb._checked, cb._first_round, cb.kept, cb._steps_begun = True, None, [0], 10
    rp_mod.RECOMPUTE_CHECK_INTERVAL = 8
    cb.on_step_begin(None, None, None)
    assert len(resets) == 1
    cb._check(9)
    cb.on_step_begin(None, None, None)
    assert len(resets) == 1, "a skipped check's step had its peak reset before any check read it"
    cb._check(16)
    cb.on_step_begin(None, None, None)
    assert len(resets) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
