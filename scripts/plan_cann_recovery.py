#!/usr/bin/env python3
"""Emit a deterministic CANN recovery plan from read-only formal evidence."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import tempfile
from pathlib import Path

from memrl.domain.base import canonical_json
from memrl.experiment.recovery import plan_evidence_roots


def _arm_root(value: str) -> tuple[str, Path]:
    try:
        arm, raw_path = value.split("=", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--arm-root must be ARM=PATH") from exc
    if arm not in {"A", "B", "C"} or not raw_path:
        raise argparse.ArgumentTypeError("--arm-root must use Arm A, B or C")
    return arm, Path(raw_path)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".recovery-plan-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-experiment-id", required=True)
    parser.add_argument("--target-snapshot-hash", required=True)
    parser.add_argument(
        "--budget-profile",
        default="cannbot_ops_direct_leaderboard_recovery_v1",
    )
    parser.add_argument("--arm-root", action="append", type=_arm_root, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    roots = dict(args.arm_root)
    if len(roots) != len(args.arm_root):
        parser.error("duplicate --arm-root Arm")
    plan = plan_evidence_roots(
        roots,
        source_experiment_id=args.source_experiment_id,
        target_snapshot_hash=args.target_snapshot_hash,
        budget_profile_id=args.budget_profile,
    )
    text = canonical_json(plan) + "\n"
    if args.output is None:
        sys.stdout.write(text)
    else:
        _write_atomic(args.output, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
