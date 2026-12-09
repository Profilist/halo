#!/usr/bin/env python
"""The fallback scanner reads the lines ``halo/fallbacks.py`` writes: each kind's verdict, ranks, train-end count and
first reason, whether the summary was found, a directory as one run, and an exit of 1 on an unexpected kind."""

import json
import logging

import pytest

from halo import fallbacks
from halo.fallbacks import log_fallback_summary, record_fallback
from tests.common.repo import load_script_module

fallback_scan = load_script_module("scripts/profiling/fallback_scan.py", register=True)


def _write_run(path, monkeypatch, *, summary: bool) -> None:
    """A two-rank run's log as the training processes write it: the rank-0 process's lines, a torchrun-style prefix on
    the second rank's (its rank faked through the reader), noise, and rank 0's summary of both."""
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s"))
    fallbacks.logger.addHandler(handler)
    try:
        per_rank = []
        for rank in (0, 1):
            monkeypatch.setattr(fallbacks, "_tallies", {})
            monkeypatch.setattr(fallbacks, "_rank", lambda rank=rank: rank)
            for rows in (1024, 2048):
                record_fallback(
                    "mxfp8-experts-off:rows", "A receive of %d expert slots runs bf16", rows, expected=True
                )
            if rank == 1:
                record_fallback(
                    "kernel-off:the-quack-expert-FFN", "Warming the quack expert FFN raised: boom", expected=False
                )
            per_rank.append(fallbacks.taken_fallbacks())
        if summary:
            log_fallback_summary(per_rank)
    finally:
        fallbacks.logger.removeHandler(handler)
        handler.close()
    with open(path, "a") as log:
        log.write("12/08/2026 19:00:00 - INFO - halo.trainers - step 3 loss 1.25\n")


def test_the_scanner_holds_the_package_prefix():
    assert fallback_scan.PREFIX == fallbacks.PREFIX


def test_a_finished_run_reads_back_every_kind_with_its_count(tmp_path, monkeypatch):
    log = tmp_path / "run.log"
    _write_run(log, monkeypatch, summary=True)
    run = fallback_scan.scan_run(log)
    assert run["summary"] == {"ranks": 2, "kinds": 2, "unexpected": 1}
    assert run["unexpected"] == 1
    assert run["kinds"] == [
        {
            "kind": "kernel-off:the-quack-expert-FFN",
            "verdict": "UNEXPECTED",
            "ranks": [1],
            "took": 1,
            "count": 1,
            "reason": "Warming the quack expert FFN raised: boom",
        },
        {
            "kind": "mxfp8-experts-off:rows",
            "verdict": "expected",
            "ranks": [0, 1],
            "took": 2,
            "count": 4,
            "reason": "A receive of 1024 expert slots runs bf16",
        },
    ]


def test_a_run_that_stopped_before_its_summary_still_lists_the_ranks_lines(tmp_path, monkeypatch, capsys):
    (tmp_path / "entry").mkdir()
    _write_run(tmp_path / "entry" / "train.log", monkeypatch, summary=False)
    (tmp_path / "entry" / "other.log").write_text("no fallback lines here\n")
    run = fallback_scan.scan_run(tmp_path / "entry")
    assert run["summary"] is None
    assert [(row["kind"], row["ranks"], row["count"]) for row in run["kinds"]] == [
        ("kernel-off:the-quack-expert-FFN", [1], None),
        ("mxfp8-experts-off:rows", [0, 1], None),
    ]


def test_the_command_line_prints_json_and_fails_on_an_unexpected_kind(tmp_path, monkeypatch, capsys):
    log = tmp_path / "run.log"
    _write_run(log, monkeypatch, summary=True)
    clean = tmp_path / "clean.log"
    clean.write_text(f"x - INFO - halo.fallbacks - {fallbacks.PREFIX} summary: none on 8 ranks\n")
    monkeypatch.setattr("sys.argv", ["fallback_scan.py", "--json", str(clean), str(log)])
    assert fallback_scan.main() == 0
    runs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(run["summary"], run["unexpected"]) for run in runs] == [
        ({"ranks": 8, "kinds": 0, "unexpected": 0}, 0),
        ({"ranks": 2, "kinds": 2, "unexpected": 1}, 1),
    ]
    monkeypatch.setattr("sys.argv", ["fallback_scan.py", "--fail_on_unexpected", str(clean)])
    assert fallback_scan.main() == 0
    monkeypatch.setattr("sys.argv", ["fallback_scan.py", "--fail_on_unexpected", str(clean), str(log)])
    assert fallback_scan.main() == 1
    table = capsys.readouterr().out
    assert "kernel-off:the-quack-expert-FFN" in table and "1/2" in table and "train-end summary over 2 ranks" in table


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
