"""Immutable experiment-plan binding and non-overwriting report seals."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from memrl.domain.base import canonical_json


def prepare_evidence_dir(
    evidence_dir: Path,
    *,
    plan: Mapping[str, Any],
    resume: bool,
) -> None:
    """Create a new evidence root or verify its exact immutable run plan."""
    plan_path = evidence_dir / "run-plan.json"
    encoded = canonical_json(dict(plan)) + "\n"
    if resume:
        if not evidence_dir.is_dir():
            raise ValueError(f"resume evidence directory does not exist: {evidence_dir}")
        if not plan_path.is_file():
            raise ValueError(f"resume plan is missing: {plan_path}")
        if plan_path.read_text(encoding="utf-8") != encoded:
            raise ValueError(
                "resume plan does not match run-plan.json; experiment settings, "
                "including the predeclared Epoch count, must remain identical"
            )
        return

    try:
        evidence_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(
            f"evidence directory already exists; pass --resume only for an exact plan: "
            f"{evidence_dir}"
        ) from exc
    plan_path.write_text(encoded, encoding="utf-8")


def seal_report(evidence_dir: Path, report: Mapping[str, Any], *, resume: bool) -> str:
    """Write a new report or verify an existing resumed report byte-for-byte."""
    report_path = evidence_dir / "report.json"
    encoded = canonical_json(dict(report)) + "\n"
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    digest_text = f"{digest}  report.json\n"
    digest_path = evidence_dir / "report.sha256"
    if resume and report_path.exists():
        if report_path.read_text(encoding="utf-8") != encoded:
            raise ValueError("resumed terminal report differs from the existing report.json")
        if not digest_path.is_file() or digest_path.read_text(encoding="utf-8") != digest_text:
            raise ValueError("existing report.sha256 is missing or inconsistent")
        return digest
    if report_path.exists() or digest_path.exists():
        raise ValueError("refusing to overwrite an existing report seal")
    report_path.write_text(encoded, encoding="utf-8")
    digest_path.write_text(digest_text, encoding="utf-8")
    return digest


def restore_root_writability(root: Path, *, nonce: str) -> dict[str, Any]:
    """Undo seal-mode permission damage so a resumed run can write again.

    Launcher finalization recursively drops the user-write bit (directories
    ``0o500``, files ``0o400``) over the evidence and workspace roots on
    every exit, including operator boundary stops. A later ``--resume`` over
    the same roots must restore writability before any episode reuses its
    workspace: the engine writes as root and ignores those bits, but the
    capability-dropped build sandbox does not, and every ``mkdir`` under a
    sealed ``submission/`` fails with a filesystem-level error the agent
    cannot recover from.

    Every non-symlink path whose user-write bit is missing is counted and
    restored (symlinks are never followed: their targets may live outside
    this root). The root plus one deepest regular directory are then
    write-probed through a nonce file that is created and removed, so an
    unrestorable mount fails loudly at resume time instead of burning
    episode budget later. The return value is an audit record; ``OSError``
    propagates to the caller.
    """
    if not root.is_dir():
        raise ValueError(f"writability root does not exist: {root}")
    restored = 0
    deepest: Path | None = None
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_symlink():
            # Never follow links: chmod would hit the link target, which may
            # live outside this root (shared bundles, caches), and a broken
            # link would abort the restore with FileNotFoundError.
            continue
        mode = path.stat().st_mode
        if not mode & stat.S_IWUSR:
            os.chmod(path, mode | stat.S_IWUSR)
            restored += 1
        if path.is_dir() and (deepest is None or len(path.parts) > len(deepest.parts)):
            deepest = path
    root_mode = root.stat().st_mode
    if not root_mode & stat.S_IWUSR:
        os.chmod(root, root_mode | stat.S_IWUSR)
        restored += 1
    probes: list[str] = []
    for target in [root, *([deepest] if deepest is not None else [])]:
        probe = target / f".writability-probe-{nonce}"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        probes.append(probe.name)
    return {"restored_paths": restored, "probe_files": probes}
