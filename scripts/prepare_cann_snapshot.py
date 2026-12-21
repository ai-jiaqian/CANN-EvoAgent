#!/usr/bin/env python3
"""Freeze a local CANN Bench Git commit and print a validated Task snapshot receipt."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "task-cann-bench"
sys.path[:0] = [str(PLUGIN), str(ROOT / "python")]

import build_reference_visible_snapshot as builder  # noqa: E402

from memrl.tasks.cann_bench import CANNBenchConfig, CANNBenchSuite  # noqa: E402


def prepare_snapshot(
    checkout: Path, commit: str, destination: Path, template: Path | None = None
) -> dict[str, object]:
    checkout = checkout.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")
    if destination.is_relative_to(checkout) or (
        template is not None and destination.is_relative_to(template.resolve())
    ):
        raise ValueError("destination must be outside the checkout and template")

    git = ["git", "-C", str(checkout)]
    sha = subprocess.check_output(
        [*git, "rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}"], text=True
    ).strip()
    with tempfile.TemporaryDirectory() as temp:
        scratch = Path(temp)
        base = scratch / "base"
        archive = scratch / "source.zip"
        # Only committed files belong in the evaluator, even for a dirty checkout.
        subprocess.run([*git, "archive", "--format=zip", "--output", str(archive), sha], check=True)
        source = base / "source"
        with zipfile.ZipFile(archive) as frozen:
            frozen.extractall(source)
        if not (source / "src/kernel_eval/cli.py").is_file():
            raise ValueError("missing CANN Bench evaluator in the selected commit")

        # The Task plugin uses this historical directory name for every operator.
        scaffold = base / "templates/direct-launch-sigmoid-v1"
        if template is None:
            shutil.copytree(source / "examples/direct_launch_example", scaffold)
            for directory in ("csrc/ops/sqrt", "tests/sqrt"):
                shutil.rmtree(scaffold / directory)
        else:
            shutil.copytree(template, scaffold, symlinks=True)
        if not (scaffold / "build.sh").is_file():
            raise ValueError("submission template requires build.sh")

        (base / "FROZEN_COMMIT").write_text(sha + "\n", encoding="utf-8")
        manifest = {
            "cann_bench_commit": sha,
            "static_knowledge": "empty",
            "submission_template": scaffold.relative_to(base).as_posix(),
        }
        (base / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
        # The existing builder verifies all three input ledgers, then fills the
        # public directory from the complete catalog and seals the destination.
        (base / "public-tasks").mkdir()
        builder._ledger(source, base / "SOURCE.SHA256SUMS")
        builder._ledger(base / "templates", base / "TEMPLATES.SHA256SUMS")
        (base / "PUBLIC_TASKS.SHA256SUMS").touch()
        result = builder.build_snapshot(base, destination, builder.discover_task_selectors(base))

        # Validate through the same suite the pilot uses. No launcher is executed.
        knowledge = scratch / "knowledge"
        knowledge.mkdir()
        sandbox = PLUGIN / "sandbox-build.sh"
        evaluator = PLUGIN / "run-evaluator.sh"
        config = CANNBenchConfig(
            snapshot_root=destination,
            workspace_root=scratch / "workspace",
            static_knowledge_root=knowledge,
            task_reference_policy=builder.REFERENCE_POLICY,
            instances=result["instances"],
            expected_commit=sha,
            expected_source_ledger_sha256=result["source_ledger_sha256"],
            expected_public_ledger_sha256=result["public_ledger_sha256"],
            expected_template_ledger_sha256=result["template_ledger_sha256"],
            build_command=[str(sandbox)],
            build_sandbox_sha256=builder._sha256(sandbox),
            evaluation_command=[str(evaluator)],
            evaluation_launcher_sha256=builder._sha256(evaluator),
        )
        snapshot = CANNBenchSuite().snapshot(config.model_dump(mode="json"))
        return {**result, "commit": sha, "snapshot_hash": snapshot.snapshot_hash}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True, help="local CANN Bench Git root")
    parser.add_argument("--commit", required=True, help="commit to archive from the local checkout")
    parser.add_argument("--destination", type=Path, required=True, help="new snapshot directory")
    parser.add_argument("--template", type=Path, help="override the generic add-only scaffold")
    args = parser.parse_args()
    result = prepare_snapshot(args.checkout, args.commit, args.destination, args.template)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
