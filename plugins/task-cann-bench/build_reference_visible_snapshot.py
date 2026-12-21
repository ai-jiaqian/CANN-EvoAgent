#!/usr/bin/env python3
"""Build a non-destructive CANN Bench snapshot with visible Torch references.

The source snapshot remains untouched. A versioned Task catalog maps safe,
globally unique instance ids to the frozen ``tasks/level1`` ... ``tasks/level4``
directories. Each selected Task's public description, schema, cases and Torch
reference are copied into a read-only public bundle. The trusted evaluator
continues to use the private source tree.

Historical calls that pass bare L1 operator names retain the old flat public
layout and manifest shape. New multi-level calls use selectors such as
``level2/softmax`` and publish canonical ids such as ``l2__softmax``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path
from typing import Any, NamedTuple

REFERENCE_POLICY = "torch_golden_visible_v1"
REFERENCE_FILENAME = "reference.py"
TASK_CATALOG_SCHEMA = "cann_bench_task_catalog/v1"
PUBLIC_TASK_FILENAMES = ("cases.yaml", "desc.md", "proto.yaml")
DEFAULT_L1_INSTANCES = (
    "exp",
    "sigmoid",
    "mish",
    "gelu",
    "swi_glu",
    "masked_scale",
    "foreach_addcdiv_scalar",
    "foreach_norm",
)
_SAFE_INSTANCE = re.compile(r"^[a-z0-9_]+$")
_LEVEL_SELECTOR = re.compile(r"^level([0-9]+)/([a-z0-9_]+)$")
_CANONICAL_INSTANCE = re.compile(r"^l([0-9]+)__([a-z0-9_]+)$")


class _TaskSpec(NamedTuple):
    instance_id: str
    level: int
    operator: str
    catalog_entry: bool

    @property
    def source_task(self) -> str:
        return f"tasks/level{self.level}/{self.operator}"

    @property
    def public_task(self) -> str:
        return f"public-tasks/{self.instance_id}"

    def manifest_entry(self) -> dict[str, str | int]:
        return {
            "instance_id": self.instance_id,
            "level": self.level,
            "operator": self.operator,
            "public_task": self.public_task,
            "source_task": self.source_task,
        }


def _task_spec(selector: str) -> _TaskSpec:
    if _SAFE_INSTANCE.fullmatch(selector):
        return _TaskSpec(selector, 1, selector, False)
    match = _LEVEL_SELECTOR.fullmatch(selector) or _CANONICAL_INSTANCE.fullmatch(selector)
    if match is None:
        raise ValueError(f"unsafe Task selector: {selector!r}")
    level = int(match.group(1))
    if level not in range(1, 5):
        raise ValueError(f"Task level must be in 1..4: {selector!r}")
    operator = match.group(2)
    return _TaskSpec(f"l{level}__{operator}", level, operator, True)


def discover_task_selectors(source: Path) -> tuple[str, ...]:
    """Return the deterministic complete L1-L4 Task selector sequence."""
    selectors: list[str] = []
    source_tasks = source / "source" / "tasks"
    for level in range(1, 5):
        level_root = source_tasks / f"level{level}"
        if not level_root.is_dir():
            continue
        for task in sorted(level_root.iterdir()):
            if not task.is_dir() or _SAFE_INSTANCE.fullmatch(task.name) is None:
                continue
            required = [task / name for name in (*PUBLIC_TASK_FILENAMES, "golden.py")]
            if not all(path.is_file() for path in required):
                raise FileNotFoundError(f"incomplete frozen Task resource: {task}")
            selectors.append(f"level{level}/{task.name}")
    if not selectors:
        raise ValueError("no complete L1-L4 Tasks discovered in source snapshot")
    return tuple(selectors)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ledger(base: Path, output: Path) -> str:
    lines = [
        f"{_sha256(path)}  ./{path.relative_to(base).as_posix()}"
        for path in sorted(base.rglob("*"))
        if path.is_file() and not path.is_symlink()
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _sha256(output)


def _verify_ledger(base: Path, ledger: Path) -> None:
    expected: dict[str, str] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        digest, marker, relative = line.partition("  ./")
        if marker != "  ./" or len(digest) != 64 or not relative:
            raise ValueError(f"invalid ledger line in {ledger}: {line!r}")
        expected[relative] = digest
    actual = {
        path.relative_to(base).as_posix(): _sha256(path)
        for path in sorted(base.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }
    if actual != expected:
        raise ValueError(f"ledger mismatch: {ledger}")


def _make_writable(root: Path) -> None:
    root.chmod(root.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"snapshot symlink is forbidden: {path}")
        if path.is_dir():
            path.chmod(path.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
        elif path.is_file():
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


def _make_read_only(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_file():
            path.chmod(0o444)
        elif path.is_dir():
            path.chmod(0o555)
    root.chmod(0o555)


def build_snapshot(source: Path, destination: Path, instances: tuple[str, ...]) -> dict[str, Any]:
    source = source.resolve(strict=True)
    destination = destination.resolve(strict=False)
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")
    if source == destination or source in destination.parents:
        raise ValueError("destination must be outside the source snapshot")
    if not instances or len(set(instances)) != len(instances):
        raise ValueError("instances must be a nonempty unique sequence")
    tasks = tuple(_task_spec(instance) for instance in instances)
    if len({task.instance_id for task in tasks}) != len(tasks):
        raise ValueError("Task selectors resolve to duplicate canonical instance ids")
    catalog_mode = any(task.catalog_entry for task in tasks)
    if catalog_mode and not all(task.catalog_entry for task in tasks):
        raise ValueError("do not mix historical bare L1 names with catalog Task selectors")

    for ledger_name, base_name in (
        ("SOURCE.SHA256SUMS", "source"),
        ("PUBLIC_TASKS.SHA256SUMS", "public-tasks"),
        ("TEMPLATES.SHA256SUMS", "templates"),
    ):
        _verify_ledger(source / base_name, source / ledger_name)

    staging = destination.with_name(f".{destination.name}.staging-{os.getpid()}")
    if staging.exists():
        raise FileExistsError(f"staging destination already exists: {staging}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    published = False
    try:
        shutil.copytree(source, staging, symlinks=True)
        _make_writable(staging)
        manifest_path = staging / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if catalog_mode:
            shutil.rmtree(staging / "public-tasks")
            (staging / "public-tasks").mkdir()
            visible: set[str] = set()
        else:
            visible = set(manifest.get("agent_visible_task_files", []))
        reference_hashes: dict[str, str] = {}
        for task in tasks:
            private_task = staging / "source" / task.source_task
            private_reference = private_task / "golden.py"
            public_task = staging / task.public_task
            if not private_reference.is_file():
                raise FileNotFoundError(f"missing private Torch reference: {private_reference}")
            if catalog_mode:
                public_task.mkdir()
                for name in PUBLIC_TASK_FILENAMES:
                    source_file = private_task / name
                    if not source_file.is_file():
                        raise FileNotFoundError(f"missing public Task source: {source_file}")
                    shutil.copyfile(source_file, public_task / name)
                    visible.add(f"{task.public_task}/{name}")
            elif not public_task.is_dir():
                raise FileNotFoundError(f"missing public Task directory: {public_task}")
            visible_reference = public_task / REFERENCE_FILENAME
            if visible_reference.exists():
                raise FileExistsError(f"reference already exists: {visible_reference}")
            shutil.copyfile(private_reference, visible_reference)
            if visible_reference.read_bytes() != private_reference.read_bytes():
                raise ValueError(f"reference copy differs for {task.instance_id}")
            reference_hashes[task.instance_id] = _sha256(visible_reference)
            visible.add(f"{task.public_task}/{REFERENCE_FILENAME}")

        manifest["agent_visible_task_files"] = sorted(visible)
        manifest["task_reference_policy"] = REFERENCE_POLICY
        if catalog_mode:
            manifest["task_catalog_schema"] = TASK_CATALOG_SCHEMA
            manifest["task_catalog"] = [task.manifest_entry() for task in tasks]
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        public_ledger_sha256 = _ledger(
            staging / "public-tasks", staging / "PUBLIC_TASKS.SHA256SUMS"
        )
        for ledger_name, base_name in (
            ("SOURCE.SHA256SUMS", "source"),
            ("PUBLIC_TASKS.SHA256SUMS", "public-tasks"),
            ("TEMPLATES.SHA256SUMS", "templates"),
        ):
            _verify_ledger(staging / base_name, staging / ledger_name)
        os.replace(staging, destination)
        published = True
        _make_read_only(destination)
    except BaseException:
        if staging.exists():
            _make_writable(staging)
            shutil.rmtree(staging)
        if published and destination.exists():
            _make_writable(destination)
            shutil.rmtree(destination)
        raise

    return {
        "destination": str(destination),
        "instances": [task.instance_id for task in tasks],
        "task_reference_policy": REFERENCE_POLICY,
        "reference_hashes": reference_hashes,
        "manifest_sha256": _sha256(destination / "MANIFEST.json"),
        "source_ledger_sha256": _sha256(destination / "SOURCE.SHA256SUMS"),
        "public_ledger_sha256": public_ledger_sha256,
        "template_ledger_sha256": _sha256(destination / "TEMPLATES.SHA256SUMS"),
    }


def _parse_instances(raw: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in raw.split(","))
    if any(not value for value in values):
        raise argparse.ArgumentTypeError("instances must be comma-separated nonempty names")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--tasks",
        type=_parse_instances,
        help="comma-separated levelN/operator selectors (default: discover all L1-L4 Tasks)",
    )
    selection.add_argument(
        "--instances",
        type=_parse_instances,
        help="deprecated historical bare L1 instance list",
    )
    args = parser.parse_args(argv)
    selected = args.tasks or args.instances or discover_task_selectors(args.source.resolve())
    print(
        json.dumps(
            build_snapshot(args.source, args.destination, tuple(selected)),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
