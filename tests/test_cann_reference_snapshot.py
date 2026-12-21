from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest


def _load_builder() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[1]
        / "plugins"
        / "task-cann-bench"
        / "build_reference_visible_snapshot.py"
    )
    spec = importlib.util.spec_from_file_location("build_reference_visible_snapshot_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ledger(base: Path, output: Path) -> None:
    output.write_text(
        "".join(
            f"{_sha(path)}  ./{path.relative_to(base).as_posix()}\n"
            for path in sorted(base.rglob("*"))
            if path.is_file()
        ),
        encoding="utf-8",
    )


def _hidden_snapshot(root: Path) -> Path:
    private = root / "source" / "tasks" / "level1" / "sigmoid" / "golden.py"
    public = root / "public-tasks" / "sigmoid"
    template = root / "templates" / "direct-launch-sigmoid-v1"
    private.parent.mkdir(parents=True)
    public.mkdir(parents=True)
    template.mkdir(parents=True)
    private.write_text(
        "import torch\n\ndef sigmoid(x):\n    return torch.sigmoid(x)\n", encoding="utf-8"
    )
    for name, content in (
        ("cases.yaml", "cases:\n  - case_id: one\n"),
        ("desc.md", "Implement sigmoid\n"),
        (
            "proto.yaml",
            "operator:\n"
            "  name: Sigmoid\n"
            "  formula: y = 1 / (1 + exp(-x))\n"
            "  schema: sigmoid(Tensor x) -> Tensor y\n",
        ),
    ):
        (public / name).write_text(content, encoding="utf-8")
    (template / "build.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (root / "FROZEN_COMMIT").write_text("0" * 40 + "\n", encoding="utf-8")
    (root / "MANIFEST.json").write_text(
        json.dumps(
            {
                "cann_bench_commit": "0" * 40,
                "agent_visible_task_files": [
                    f"public-tasks/sigmoid/{name}"
                    for name in ("cases.yaml", "desc.md", "proto.yaml")
                ],
                "static_knowledge": "empty",
                "submission_template": "templates/direct-launch-sigmoid-v1",
            }
        ),
        encoding="utf-8",
    )
    _ledger(root / "source", root / "SOURCE.SHA256SUMS")
    _ledger(root / "public-tasks", root / "PUBLIC_TASKS.SHA256SUMS")
    _ledger(root / "templates", root / "TEMPLATES.SHA256SUMS")
    return root


def test_builder_preserves_source_and_freezes_exact_public_reference(tmp_path: Path) -> None:
    builder = _load_builder()
    source = _hidden_snapshot(tmp_path / "hidden")
    destination = tmp_path / "visible"
    private = source / "source" / "tasks" / "level1" / "sigmoid" / "golden.py"
    source_manifest = (source / "MANIFEST.json").read_bytes()

    result = builder.build_snapshot(source, destination, ("sigmoid",))

    visible = destination / "public-tasks" / "sigmoid" / "reference.py"
    assert visible.read_bytes() == private.read_bytes()
    assert visible.stat().st_mode & 0o222 == 0
    assert (source / "public-tasks" / "sigmoid" / "reference.py").exists() is False
    assert (source / "MANIFEST.json").read_bytes() == source_manifest
    manifest = json.loads((destination / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["task_reference_policy"] == "torch_golden_visible_v1"
    assert "public-tasks/sigmoid/reference.py" in manifest["agent_visible_task_files"]
    assert result["reference_hashes"] == {"sigmoid": _sha(private)}
    assert result["public_ledger_sha256"] == _sha(destination / "PUBLIC_TASKS.SHA256SUMS")
    builder._verify_ledger(destination / "source", destination / "SOURCE.SHA256SUMS")
    builder._verify_ledger(destination / "public-tasks", destination / "PUBLIC_TASKS.SHA256SUMS")
    builder._verify_ledger(destination / "templates", destination / "TEMPLATES.SHA256SUMS")

    with pytest.raises(FileExistsError, match="destination already exists"):
        builder.build_snapshot(source, destination, ("sigmoid",))


def test_builder_discovers_and_publishes_declared_tasks_across_l1_l4(tmp_path: Path) -> None:
    builder = _load_builder()
    source = _hidden_snapshot(tmp_path / "hidden")
    source_l1 = source / "source" / "tasks" / "level1" / "sigmoid"
    for name in ("cases.yaml", "desc.md", "proto.yaml"):
        (source_l1 / name).write_bytes((source / "public-tasks" / "sigmoid" / name).read_bytes())
    for level, operator in ((2, "softmax"), (3, "top_k"), (4, "mha")):
        task = source / "source" / "tasks" / f"level{level}" / operator
        task.mkdir(parents=True)
        for name, content in (
            ("cases.yaml", "cases:\n  - case_id: one\n"),
            ("desc.md", f"Implement {operator}\n"),
            ("proto.yaml", f"name: {operator}\n"),
            ("golden.py", f"def {operator}(*args):\n    return args\n"),
        ):
            (task / name).write_text(content, encoding="utf-8")
    _ledger(source / "source", source / "SOURCE.SHA256SUMS")

    destination = tmp_path / "visible"
    result = builder.build_snapshot(
        source,
        destination,
        ("level1/sigmoid", "level2/softmax", "level3/top_k", "level4/mha"),
    )

    assert result["instances"] == ["l1__sigmoid", "l2__softmax", "l3__top_k", "l4__mha"]
    manifest = json.loads((destination / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["task_catalog_schema"] == "cann_bench_task_catalog/v1"
    assert [item["instance_id"] for item in manifest["task_catalog"]] == result["instances"]
    for level, operator in ((1, "sigmoid"), (2, "softmax"), (3, "top_k"), (4, "mha")):
        instance = f"l{level}__{operator}"
        public = destination / "public-tasks" / instance
        private = destination / "source" / "tasks" / f"level{level}" / operator
        assert sorted(path.name for path in public.iterdir()) == [
            "cases.yaml",
            "desc.md",
            "proto.yaml",
            "reference.py",
        ]
        assert (public / "reference.py").read_bytes() == (private / "golden.py").read_bytes()


def test_builder_rejects_task_levels_outside_l1_l4(tmp_path: Path) -> None:
    builder = _load_builder()
    source = _hidden_snapshot(tmp_path / "hidden")
    with pytest.raises(ValueError, match=r"level must be in 1\.\.4"):
        builder.build_snapshot(source, tmp_path / "visible", ("level5/nope",))
