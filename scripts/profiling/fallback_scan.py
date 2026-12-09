#!/usr/bin/env python
"""Fallback table of a training run, from the ``[halo-fallback]`` lines its logs hold.

Each rank logs its first fallback of a kind once (``expected`` at INFO for a deliberate shape or hardware gate,
``UNEXPECTED`` at WARNING for a build failure, a refused capture or a plan turned off), and rank 0 logs a summary of
every rank's counts at the train end. This prints one table per run: each kind, its verdict, the ranks that took it,
its count from the summary and its first reason, and whether the summary was found (a run that never reached its
train end logs none).

    python scripts/profiling/fallback_scan.py run.log                # one run's log
    python scripts/profiling/fallback_scan.py results/7_point_head/  # a directory: its *.log files, as one run
    python scripts/profiling/fallback_scan.py --json a.log b/        # one JSON object per run, one per line
    python scripts/profiling/fallback_scan.py --fail_on_unexpected run.log   # exit 1 on any UNEXPECTED kind

Imports no ``halo`` module and no torch, so it runs on the bare host.
"""

import argparse
import json
import re
import sys
from pathlib import Path

PREFIX = "[halo-fallback]"
_RANK_LINE = re.compile(re.escape(PREFIX) + r" (UNEXPECTED|expected) (\S+) on rank (\d+): (.*)")
_SUMMARY_HEAD = re.compile(
    re.escape(PREFIX) + r" summary: (?:none on (\d+) ranks|(\d+) kinds, (\d+) unexpected, on (\d+) ranks)"
)
_SUMMARY_ROW = re.compile(
    re.escape(PREFIX) + r" summary (UNEXPECTED|expected) (\S+): (\d+) times on (\d+)/(\d+) ranks; (.*)"
)


def _log_files(path: Path) -> list[Path]:
    return sorted(path.rglob("*.log")) if path.is_dir() else [path]


def scan_run(path: Path) -> dict:
    """The fallbacks of the run whose logs are ``path`` (a file, or a directory of ``*.log`` files)."""
    kinds: dict[str, dict] = {}
    summary = None
    for log in _log_files(path):
        for line in log.read_text(errors="replace").splitlines():
            if PREFIX not in line:
                continue
            if match := _RANK_LINE.search(line):
                verdict, kind, rank, reason = match.groups()
                row = kinds.setdefault(kind, {"verdict": verdict, "ranks": set(), "count": None, "reason": reason})
                row["ranks"].add(int(rank))
            elif match := _SUMMARY_HEAD.search(line):
                none_ranks, kind_count, unexpected, ranks = match.groups()
                summary = {
                    "ranks": int(none_ranks or ranks),
                    "kinds": int(kind_count or 0),
                    "unexpected": int(unexpected or 0),
                }
            elif match := _SUMMARY_ROW.search(line):
                verdict, kind, count, took, _world, reason = match.groups()
                row = kinds.setdefault(kind, {"verdict": verdict, "ranks": set(), "count": None, "reason": reason})
                row["count"] = int(count)
                row["took"] = int(took)
    rows = [
        {
            "kind": kind,
            "verdict": row["verdict"],
            "ranks": sorted(row["ranks"]),
            "took": row.get("took", len(row["ranks"])),
            "count": row["count"],
            "reason": row["reason"],
        }
        for kind, row in sorted(kinds.items(), key=lambda item: (item[1]["verdict"] != "UNEXPECTED", item[0]))
    ]
    return {
        "path": str(path),
        "summary": summary,
        "unexpected": sum(row["verdict"] == "UNEXPECTED" for row in rows),
        "kinds": rows,
    }


def _ranks_label(row: dict, summary: dict | None) -> str:
    world = summary["ranks"] if summary else None
    took = f"{row['took']}/{world}" if world else str(row["took"])
    listed = row["ranks"]
    if not listed or (world and len(listed) == world):
        return took
    return f"{took} ({','.join(map(str, listed))})"


def _print_table(run: dict, width: int) -> None:
    summary = run["summary"]
    if summary is None:
        state = "no train-end summary (the run stopped before it, or predates the summary)"
    else:
        state = f"train-end summary over {summary['ranks']} ranks"
    print(f"== {run['path']}: {len(run['kinds'])} kinds, {run['unexpected']} unexpected; {state}")
    if not run["kinds"]:
        return
    header = ("verdict", "kind", "ranks", "count", "reason")
    cells = [
        (
            row["verdict"],
            row["kind"],
            _ranks_label(row, summary),
            "-" if row["count"] is None else str(row["count"]),
            row["reason"],
        )
        for row in run["kinds"]
    ]
    widths = [max(len(header[i]), *(len(cell[i]) for cell in cells)) for i in range(4)]
    for cell in (header, *cells):
        fixed = "  ".join(text.ljust(widths[i]) for i, text in enumerate(cell[:4]))
        print(f"  {fixed}  {cell[4][: max(width - len(fixed) - 4, 40)]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="a run's log file, or a directory of its *.log files")
    parser.add_argument("--json", action="store_true", help="one JSON object per run, one per line")
    parser.add_argument("--fail_on_unexpected", action="store_true", help="exit 1 when any run has an UNEXPECTED kind")
    parser.add_argument("--width", type=int, default=160, help="line width the reason column is cut to (160)")
    args = parser.parse_args()
    runs = [scan_run(path) for path in args.paths]
    for run in runs:
        if args.json:
            print(json.dumps(run))
        else:
            _print_table(run, args.width)
    return 1 if args.fail_on_unexpected and any(run["unexpected"] for run in runs) else 0


if __name__ == "__main__":
    sys.exit(main())
