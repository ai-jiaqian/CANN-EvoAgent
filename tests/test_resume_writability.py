"""Root writability restoration for resumes over sealed trees."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from memrl.experiment.resume import restore_root_writability


def _seal(root: Path) -> None:
    """Mirror launcher finalization: drop every write bit tree-wide."""
    for path in [*root.rglob("*"), root]:
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def test_restores_user_write_bit_over_sealed_tree_and_probes(tmp_path: Path) -> None:
    root = tmp_path / "roots" / "run"
    nested = root / "engine" / "runs" / "deep"
    nested.mkdir(parents=True)
    (nested / "events.sqlite").write_text("{}", encoding="utf-8")
    (root / "summary.json").write_text("{}", encoding="utf-8")
    _seal(root)
    assert not root.stat().st_mode & stat.S_IWUSR

    record = restore_root_writability(root, nonce="test-1")

    for path in [*root.rglob("*"), root]:
        assert path.stat().st_mode & stat.S_IWUSR
    assert (nested / "events.sqlite").read_text(encoding="utf-8") == "{}"
    assert (root / "summary.json").read_text(encoding="utf-8") == "{}"
    # 5 rglob paths (engine, runs, deep, events.sqlite, summary.json) plus
    # the root itself needed restoration.
    assert record["restored_paths"] == 6
    # Root plus the deepest directory were probed and cleaned up.
    assert len(record["probe_files"]) == 2
    assert not list(root.rglob(".writability-probe-*"))


def test_writable_tree_is_a_no_op_but_still_probes(tmp_path: Path) -> None:
    root = tmp_path / "run"
    (root / "workspace").mkdir(parents=True)
    (root / "workspace" / "file.txt").write_text("data", encoding="utf-8")

    record = restore_root_writability(root, nonce="test-2")

    assert record["restored_paths"] == 0
    assert len(record["probe_files"]) == 2
    assert not list(root.rglob(".writability-probe-*"))


def test_missing_root_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        restore_root_writability(tmp_path / "absent", nonce="test-3")


def test_symlinks_are_never_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "shared.txt").write_text("x", encoding="utf-8")
    outside.chmod(0o555)
    root = tmp_path / "run"
    root.mkdir()
    (root / "linked-dir").symlink_to(outside)
    (root / "broken").symlink_to(tmp_path / "nonexistent-target")

    record = restore_root_writability(root, nonce="test-4")

    # The link target outside the root keeps its sealed mode; the broken
    # link does not abort the restore.
    assert outside.stat().st_mode & stat.S_IWUSR == 0
    assert (outside / "shared.txt").exists()
    assert record["restored_paths"] == 0
    outside.chmod(0o755)
