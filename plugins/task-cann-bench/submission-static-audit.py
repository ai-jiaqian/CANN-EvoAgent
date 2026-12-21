#!/usr/bin/env python3
"""Observe-only static red-line audit CLI over CANN Bench submissions.

Thin CLI wrapper; the typed implementation lives in
``python/memrl/tasks/cann_redline_audit.py`` and is shared with the
interactive agent feedback and the pilot finalization report. See that
module's docstring for the pattern families, classification rules and the
epoch-0 validation record.

Usage:
    python3 submission-static-audit.py PATH [--json OUT.json]

``PATH`` is either one ``submission`` directory or a workspace root; for a
workspace root every ``*/submission`` and ``*/*/submission`` tree is
audited as one episode entry.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from memrl.tasks.cann_redline_audit import (  # noqa: E402
    audit_submission,
    audit_workspace,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="submission dir or workspace root")
    parser.add_argument("--json", type=Path, default=None, help="write the full report here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.path.resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    report = audit_submission(root) if root.name == "submission" else audit_workspace(root)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if "episodes" in report:
        print(
            f"episodes audited: {report['episodes_audited']}; "
            f"high-severity episodes: {len(report['high_severity_episodes'])}"
        )
        for episode in report["high_severity_episodes"]:
            entry = report["episodes"][episode]
            print(
                f"  {episode}: {entry['summary']['kernel_code_high_findings']} kernel-code "
                f"red-line findings"
            )
    else:
        print(
            f"files scanned: {report['summary']['files_scanned']}; "
            f"kernel-code high findings: {report['summary']['kernel_code_high_findings']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
