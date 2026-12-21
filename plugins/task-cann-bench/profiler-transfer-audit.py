#!/usr/bin/env python3
"""Observe-only host-transfer audit CLI over archived CANN profiler data.

Thin CLI wrapper; the typed implementation lives in
``python/memrl/tasks/cann_redline_audit.py``. The evaluator already archives
``api_statistic.csv`` (and ``kernel_details.csv``) inside every evaluation
report directory (``archive_prof=True``); this tool is the deterministic
analysis of that data — baseline vocabulary versus the declared red-line
host-API families. Findings are audit observations only.

Usage:
    python3 profiler-transfer-audit.py RUN_OR_WORKSPACE_DIR \
        [--kernel-rows] [--json OUT.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from memrl.tasks.cann_redline_audit import audit_transfers  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="episode-run dir or campaign workspace root")
    parser.add_argument(
        "--kernel-rows",
        action="store_true",
        help="also scan kernel_details.csv rows for Memcpy/aclrt event names",
    )
    parser.add_argument("--json", type=Path, default=None, help="write the full report here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.path.resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    report = audit_transfers(root, kernel_rows=args.kernel_rows)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    summary = report["summary"]
    print(
        f"api_statistic files: {report['api_statistic_files']}; "
        f"red-line API findings: {summary['red_line_api_findings']} "
        f"({len(summary['red_line_operators'])} operators); "
        f"unknown APIs: {summary['unknown_api_findings']}; "
        f"kernel transfer rows: {summary['kernel_transfer_rows']}"
    )
    for item in report["red_line_findings"][:20]:
        print(
            f"  {item['episode']} {item['operator']}: {item['api']} "
            f"count={item['count']} ({item['family']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
