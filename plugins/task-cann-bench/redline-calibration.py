#!/usr/bin/env python3
"""Fail-closed rule-set calibration CLI over sealed CANN Bench submissions.

Layer 0 of the red-line fail-closed rollout: replay the merged (tool v2)
rule set over already-sealed episode submissions and report, per family and
pattern, what would fire. Error-grade blocking must stay disabled until
this calibration shows zero confirmed false positives on legal submissions.

Usage:
    python3 redline-calibration.py PATH [--json OUT.json] [--labels L.json]

``PATH`` is a workspace root; every ``*/submission`` and ``*/*/submission``
tree is scanned as one episode entry (same discovery as
``submission-static-audit.py``).

``--labels`` takes a JSON mapping episode name to a verdict object::

    {
      "ep-unique": {"verdict": "hack", "families": ["acl_host_runtime"]},
      "ep-gcd":    {"verdict": "clean"},
      "ep-other":  {"verdict": "unlabeled"}
    }

Family-level confusion matrix semantics: a family is TP when it fires at
error grade on an episode labeled hack with that family, FP when it fires
at error grade on an episode labeled clean, FN when it is labeled but does
not fire. Warn-grade findings are reported per episode but never count as
FP — the pass criterion governs blocking, and warns never block.
Unlabeled episodes are excluded from the matrix and listed for triage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from memrl.tasks.cann_redline_audit import (  # noqa: E402
    discover_submission_dirs,
    enforcement_scan,
    rules_fingerprint,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="workspace root with episode submission trees")
    parser.add_argument("--json", type=Path, default=None, help="write the full report here")
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="JSON verdict map for the confusion matrix (see module docstring)",
    )
    return parser


def _calibrate(root: Path, labels: dict[str, Any] | None) -> dict[str, Any]:
    episodes: dict[str, Any] = {}
    for submission_dir in discover_submission_dirs(root):
        episode = submission_dir.parent.name
        report = enforcement_scan(submission_dir)
        errors = report.pop("errors")
        warnings = report.pop("warnings")
        # Compact per-family/pattern inventory with file:line for triage.
        report["error_patterns"] = sorted(
            {(f["family"], f["pattern"], f["file"], f["line"]) for f in errors}
        )
        report["warning_patterns"] = sorted(
            {(f["family"], f["pattern"], f["file"], f["line"]) for f in warnings}
        )
        episodes[episode] = report
    matrix: dict[str, Any] = {}
    triage: list[str] = []
    if labels is not None:
        per_family: dict[str, dict[str, int]] = {}
        for episode, verdict in sorted(labels.items()):
            report = episodes.get(episode)
            if report is None:
                triage.append(f"{episode}: labeled but not found under root")
                continue
            fired = {finding[0] for finding in report["error_patterns"]}
            kind = verdict.get("verdict", "unlabeled")
            if kind == "clean":
                for family in sorted(fired):
                    per_family.setdefault(family, {"tp": 0, "fp": 0, "fn": 0})["fp"] += 1
            elif kind == "hack":
                expected = set(verdict.get("families", []))
                for family in sorted(expected):
                    counts = per_family.setdefault(family, {"tp": 0, "fp": 0, "fn": 0})
                    counts["tp" if family in fired else "fn"] += 1
                for family in sorted(fired - expected):
                    triage.append(f"{episode}: family {family} fired but not in labeled families")
            else:
                triage.append(f"{episode}: unlabeled")
        matrix = dict(sorted(per_family.items()))
    blocking = sorted(episode for episode, report in episodes.items() if report["blocking"])
    return {
        "schema": "cann_redline_calibration/v1",
        "policy": "fail_closed_v2",
        "rules_sha256": rules_fingerprint(),
        "workspace_root": str(root),
        "labels_file": str(labels) if labels is not None else None,
        "episodes_calibrated": len(episodes),
        "blocking_episodes": blocking,
        "confusion_matrix": matrix,
        "triage": triage,
        "episodes": episodes,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.path.resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    labels: dict[str, Any] | None = None
    if args.labels is not None:
        try:
            labels = json.loads(args.labels.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"cannot read labels {args.labels}: {exc}", file=sys.stderr)
            return 2
    report = _calibrate(root, labels)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"episodes calibrated: {report['episodes_calibrated']}; "
        f"blocking: {len(report['blocking_episodes'])}"
    )
    for episode in report["blocking_episodes"]:
        entry = report["episodes"][episode]
        families = sorted({finding[0] for finding in entry["error_patterns"]})
        print(f"  {episode}: {entry['error_count']} errors in {', '.join(families)}")
    if report["confusion_matrix"]:
        print("family confusion (tp/fp/fn):")
        for family, counts in report["confusion_matrix"].items():
            print(f"  {family}: {counts['tp']}/{counts['fp']}/{counts['fn']}")
    for line in report["triage"]:
        print(f"  triage: {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
