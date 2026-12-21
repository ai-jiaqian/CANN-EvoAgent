"""Exercise the public preparation command with a synthetic local Git repository."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_cann_snapshot.py"


def test_prepare_frozen_catalog_from_commit_without_changing_checkout(tmp_path: Path) -> None:
    checkout = tmp_path / "bench"
    checkout.mkdir()
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "init", "-q"], check=True)
    files = {
        "src/kernel_eval/cli.py": "# evaluator fixture",
        "examples/direct_launch_example/build.sh": "#!/bin/sh",
        "examples/direct_launch_example/csrc/ops/add/example": "generic",
        "examples/direct_launch_example/csrc/ops/sqrt/example": "exclude",
        "examples/direct_launch_example/tests/sqrt/example": "exclude",
    }
    for task in ("level1/exp", "level4/lstm"):
        for name in ("cases.yaml", "proto.yaml", "desc.md", "golden.py"):
            files[f"tasks/{task}/{name}"] = f"# {task} {name}"
    for relative, content in files.items():
        path = checkout / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run([*git, "add", "."], check=True)
    tree = subprocess.check_output([*git, "write-tree"], text=True).strip()
    commit = subprocess.check_output(
        [
            *git,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.com",
            "commit-tree",
            tree,
            "-m",
            "fixture",
        ],
        text=True,
    ).strip()
    dirty = checkout / "tasks/level1/exp/golden.py"
    dirty.write_text("# local changes", encoding="utf-8")
    (checkout / "untracked").touch()
    target = tmp_path / "snapshot"
    command = [
        sys.executable,
        str(SCRIPT),
        "--checkout",
        str(checkout),
        "--commit",
        commit,
        "--destination",
        str(target),
    ]
    receipt = json.loads(subprocess.check_output(command, text=True))
    assert receipt["commit"] == commit
    assert receipt["instances"] == ["l1__exp", "l4__lstm"]
    assert len(receipt["snapshot_hash"]) == 64
    assert dirty.read_text() == "# local changes"
    assert not (target / "source/untracked").exists()
    assert not (target / "source/.git").exists()
    public = target / "public-tasks/l1__exp"
    assert (public / "reference.py").read_text() == "# level1/exp golden.py"
    assert not (public / "golden.py").exists()
    template = target / "templates/direct-launch-sigmoid-v1"
    assert (template / "csrc/ops/add/example").read_text() == "generic"
    assert not (template / "csrc/ops/sqrt").exists()
    assert not (template / "tests/sqrt").exists()
    assert (target / "source/examples/direct_launch_example/csrc/ops/sqrt/example").is_file()
    assert (target / "MANIFEST.json").stat().st_mode & 0o222 == 0

    again = subprocess.run(command, text=True, capture_output=True, check=False)
    assert again.returncode != 0 and "destination already exists" in again.stderr
