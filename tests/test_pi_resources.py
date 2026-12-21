from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from memrl.runtimes.pi_resources import (
    GitSourceSpec,
    PiResourceError,
    PiResourceProfile,
    PiResourceRuntimeSpec,
    bundle_reference_violations,
    load_pi_resource_profile,
    materialize_pi_resource_bundle,
    verify_pi_resource_bundle,
)


def _run(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _repo(path: Path, remote: str, files: dict[str, str]) -> tuple[Path, str]:
    path.mkdir()
    _run(path, "init")
    _run(path, "config", "user.email", "tests@example.invalid")
    _run(path, "config", "user.name", "Tests")
    _run(path, "remote", "add", "origin", remote)
    for relative, content in files.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _run(path, "add", ".")
    _run(path, "commit", "-m", "fixture")
    return path, _run(path, "rev-parse", "HEAD")


def _fixtures(tmp_path: Path) -> tuple[Path, Path, PiResourceProfile]:
    cannbot, cannbot_commit = _repo(
        tmp_path / "cannbot",
        "https://gitcode.com/cann/cannbot-skills.git",
        {
            "plugins-official/ops-direct-invoke/AGENTS.md": (
                "---\nname: cannbot\nskills:\n  - keep\n  - excluded\n---\n# Agent\n"
            ),
            "plugins-official/ops-direct-invoke/workflows/development-guide.md": "workflow\n",
            "plugins-official/ops-direct-invoke/evals/evals.json": "{}\n",
            "ops/keep/SKILL.md": "---\nname: keep\ndescription: Keep\n---\n# Keep\n",
            "ops/keep/references/common.md": "common\n",
            "ops/keep/evals/evals.json": '{"answer": "secret"}\n',
            "ops/keep/references/kirin_vector_guide.md": "incompatible\n",
        },
    )
    devkit, devkit_commit = _repo(
        tmp_path / "devkit",
        "https://gitcode.com/cann/asc-devkit.git",
        {"LICENSE": "license\n", "docs/zh/api/Add.md": "add docs\n"},
    )
    profile = PiResourceProfile.model_validate(
        {
            "profile_id": "fixture_v1",
            "resource_ref": f"cannbot-skill://fixture/{cannbot_commit}",
            "target": {"hardware": "A2", "npu_arch": "DAV_2201"},
            "sources": {
                "cannbot": {
                    "repository": "https://gitcode.com/cann/cannbot-skills.git",
                    "commit": cannbot_commit,
                },
                "asc_devkit": {
                    "repository": "https://gitcode.com/cann/asc-devkit.git",
                    "commit": devkit_commit,
                },
            },
            "plugin_files": [
                "plugins-official/ops-direct-invoke/AGENTS.md",
                "plugins-official/ops-direct-invoke/workflows",
            ],
            "skills": ["keep"],
            "asc_devkit_files": ["LICENSE", "docs/zh/api"],
            "excluded_globs": ["**/evals/**", "**/kirin_vector_guide.md"],
            "forbidden_path_tokens": ["/evals/", "/kirin_"],
            "frontmatter_excluded_skills": ["excluded"],
        }
    )
    return cannbot, devkit, profile


def test_materializer_is_deterministic_allowlisted_and_a2_guarded(tmp_path: Path) -> None:
    cannbot, devkit, profile = _fixtures(tmp_path)
    first = materialize_pi_resource_bundle(
        profile,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "first",
    )
    second = materialize_pi_resource_bundle(
        profile,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "second",
    )
    assert first.tree_sha256 == second.tree_sha256
    assert [item.model_dump() for item in first.files] == [
        item.model_dump() for item in second.files
    ]
    assert not any("evals" in item.path or "kirin" in item.path for item in first.files)
    agent = (tmp_path / "first/plugin/plugins-official/ops-direct-invoke/AGENTS.md").read_text()
    assert "MemRL A2 profile guard" in agent
    assert "MemRL Flash harness overlay v1" not in agent
    assert "  - excluded" not in agent
    assert (
        verify_pi_resource_bundle(tmp_path / "first", expected_tree_sha256=first.tree_sha256)
        == first
    )


def test_materializer_emits_manifest_driven_flash_runtime(tmp_path: Path) -> None:
    cannbot, devkit, profile = _fixtures(tmp_path)
    flash_root = cannbot / "plugins-official/ops-direct-invoke-flash"
    (flash_root / "agents").mkdir(parents=True)
    (flash_root / "skills/ops-direct-invoke-flash").mkdir(parents=True)
    (flash_root / "AGENTS.md").write_text("# Flash\n", encoding="utf-8")
    (flash_root / "agents/reviewer.md").write_text("# Reviewer\n", encoding="utf-8")
    (flash_root / "skills/ops-direct-invoke-flash/SKILL.md").write_text(
        "---\nname: ops-direct-invoke-flash\ndescription: Flash\n---\n# Flash\n",
        encoding="utf-8",
    )
    _run(cannbot, "add", ".")
    _run(cannbot, "commit", "-m", "flash fixture")
    cannbot_commit = _run(cannbot, "rev-parse", "HEAD")
    flash = PiResourceProfile.model_validate(
        {
            **profile.model_dump(mode="json"),
            "profile_id": "flash_fixture_v1",
            "resource_ref": f"cannbot-skill://flash/{cannbot_commit}",
            "sources": {
                **profile.sources.model_dump(mode="json"),
                "cannbot": {
                    "repository": profile.sources.cannbot.repository,
                    "commit": cannbot_commit,
                },
            },
            "plugin_files": ["plugins-official/ops-direct-invoke-flash"],
            "skills": [],
            "asc_devkit_files": [],
            "runtime": {
                "orchestration_mode": "primary_with_review",
                "plugin_root": "plugin/plugins-official/ops-direct-invoke-flash",
                "root_prompt_path": ("plugin/plugins-official/ops-direct-invoke-flash/AGENTS.md"),
                "entry_skill_path": (
                    "plugin/plugins-official/ops-direct-invoke-flash/skills/"
                    "ops-direct-invoke-flash/SKILL.md"
                ),
                "skill_roots": ["plugin/plugins-official/ops-direct-invoke-flash/skills"],
                "main_native_file_access": "read_write",
                "main_task_tools": ["list_workspace", "run_build", "submit"],
                "roles": [
                    {
                        "name": "reviewer",
                        "prompt_path": (
                            "plugin/plugins-official/ops-direct-invoke-flash/agents/reviewer.md"
                        ),
                        "native_file_access": "read_only",
                        "task_tools": ["list_workspace", "run_build"],
                        "repeatable": True,
                    }
                ],
                "required_role_sequence": ["reviewer"],
            },
        }
    )

    manifest = materialize_pi_resource_bundle(
        flash,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "flash",
    )

    assert manifest.runtime == flash.runtime
    assert manifest.runtime is not None
    assert manifest.runtime.orchestration_mode == "primary_with_review"
    assert [role.name for role in manifest.runtime.roles] == ["reviewer"]
    assert not any(item.path.startswith("skills/") for item in manifest.files)
    assert verify_pi_resource_bundle(tmp_path / "flash") == manifest


def test_materializer_rewrites_flash_workflow_onto_harness_tools(tmp_path: Path) -> None:
    cannbot, devkit, profile = _fixtures(tmp_path)
    flash_root = cannbot / "plugins-official/ops-direct-invoke-flash"
    skill_dir = flash_root / "skills/ops-direct-invoke-flash"
    skill_dir.mkdir(parents=True)
    (flash_root / "agents").mkdir(parents=True)
    (flash_root / "AGENTS.md").write_text(
        "---\nskills:\n  - ops-direct-invoke-flash\n  - gitcode-toolkit\n---\n"
        "# CANNBot\n默认在 `operators/` 目录下开发。\n",
        encoding="utf-8",
    )
    (flash_root / "agents/ops-direct-invoke-flash-reviewer.md").write_text(
        "# Upstream reviewer\nUse Bash and pytest.\n",
        encoding="utf-8",
    )
    (skill_dir / "SKILL.md").write_text(
        "---\nname: ops-direct-invoke-flash\n"
        "allowed-tools: Read, Edit, Write, Bash, TaskCreate\n---\n"
        "# Upstream Flash\n"
        "如果`$ARGUMENTS`为空，停下并请用户提供算子来源。\n"  # noqa: RUF001
        "运行 `mkdir -p build && cd build && cmake`，然后 git commit。\n"  # noqa: RUF001
        "对 Ascend950 / `dav-3510` 默认生成 `AscendC::Reg`。\n"
        "阶段 8 向用户报告：`{OP}` Ascend C 实现完成。\n",  # noqa: RUF001
        encoding="utf-8",
    )
    _run(cannbot, "add", ".")
    _run(cannbot, "commit", "-m", "conflicting flash")
    cannbot_commit = _run(cannbot, "rev-parse", "HEAD")
    flash = PiResourceProfile.model_validate(
        {
            **profile.model_dump(mode="json"),
            "profile_id": "flash_harness_v1",
            "resource_ref": f"cannbot-skill://flash/{cannbot_commit}",
            "sources": {
                **profile.sources.model_dump(mode="json"),
                "cannbot": {
                    "repository": profile.sources.cannbot.repository,
                    "commit": cannbot_commit,
                },
            },
            "plugin_files": ["plugins-official/ops-direct-invoke-flash"],
            "skills": [],
            "asc_devkit_files": [],
            "frontmatter_excluded_skills": ["gitcode-toolkit"],
            "runtime": {
                "orchestration_mode": "primary_with_review",
                "plugin_root": "plugin/plugins-official/ops-direct-invoke-flash",
                "root_prompt_path": "plugin/plugins-official/ops-direct-invoke-flash/AGENTS.md",
                "entry_skill_path": (
                    "plugin/plugins-official/ops-direct-invoke-flash/skills/"
                    "ops-direct-invoke-flash/SKILL.md"
                ),
                "skill_roots": ["plugin/plugins-official/ops-direct-invoke-flash/skills"],
                "main_native_file_access": "read_write",
                "main_task_tools": ["list_workspace", "run_build", "submit"],
                "roles": [
                    {
                        "name": "reviewer",
                        "prompt_path": (
                            "plugin/plugins-official/ops-direct-invoke-flash/agents/"
                            "ops-direct-invoke-flash-reviewer.md"
                        ),
                        "native_file_access": "read_only",
                        "task_tools": ["list_workspace", "run_build"],
                        "repeatable": True,
                    }
                ],
                "required_role_sequence": ["reviewer"],
            },
        }
    )

    destination = tmp_path / "flash-overlay"
    materialize_pi_resource_bundle(
        flash,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=destination,
    )
    plugin = destination / "plugin/plugins-official/ops-direct-invoke-flash"
    skill = (plugin / "skills/ops-direct-invoke-flash/SKILL.md").read_text(encoding="utf-8")
    agents = (plugin / "AGENTS.md").read_text(encoding="utf-8")
    reviewer = (plugin / "agents/ops-direct-invoke-flash-reviewer.md").read_text(encoding="utf-8")

    assert "MemRL Flash harness overlay v1" in skill
    assert "MemRL Flash harness overlay v1" in agents
    assert "MemRL Flash harness overlay v1" in reviewer
    assert "MemRL A2 profile guard" in skill
    for forbidden in (
        "TaskCreate",
        "如果`$ARGUMENTS`为空",
        "mkdir -p build && cd build && cmake",
        "向用户报告",
        "gitcode-toolkit",
        "默认生成 `AscendC::Reg`",
    ):
        assert forbidden not in skill
        assert forbidden not in agents
        assert forbidden not in reviewer
    for required in (
        "`submission/`",
        "`run_build`",
        "`run_correctness`",
        "`run_performance`",
        "`subagent`",
        "`submit`",
        "`read`",
        "`write`",
        "`edit`",
    ):
        assert required in skill


def test_materializer_rejects_runtime_paths_absent_from_bundle(tmp_path: Path) -> None:
    cannbot, devkit, profile = _fixtures(tmp_path)
    raw = profile.model_dump(mode="json")
    raw["runtime"] = {
        "orchestration_mode": "primary_with_review",
        "plugin_root": "plugin/plugins-official/ops-direct-invoke",
        "root_prompt_path": "plugin/plugins-official/ops-direct-invoke/missing.md",
        "skill_roots": ["skills"],
        "main_native_file_access": "read_write",
        "main_task_tools": ["submit"],
        "roles": [
            {
                "name": "reviewer",
                "prompt_path": "plugin/plugins-official/ops-direct-invoke/agents/missing.md",
                "native_file_access": "read_only",
                "task_tools": ["list_workspace"],
            }
        ],
        "required_role_sequence": ["reviewer"],
    }
    invalid = PiResourceProfile.model_validate(raw)

    with pytest.raises(PiResourceError, match="root prompt is absent"):
        materialize_pi_resource_bundle(
            invalid,
            cannbot_checkout=cannbot,
            asc_devkit_checkout=devkit,
            destination=tmp_path / "invalid-runtime",
        )


def test_materializer_rejects_wrong_commit_dirty_checkout_and_symlink(tmp_path: Path) -> None:
    cannbot, devkit, profile = _fixtures(tmp_path)
    wrong = profile.model_copy(
        update={
            "sources": profile.sources.model_copy(
                update={
                    "cannbot": GitSourceSpec(
                        repository=profile.sources.cannbot.repository,
                        commit="0" * 40,
                    )
                }
            )
        }
    )
    with pytest.raises(PiResourceError, match="commit mismatch"):
        materialize_pi_resource_bundle(
            wrong,
            cannbot_checkout=cannbot,
            asc_devkit_checkout=devkit,
            destination=tmp_path / "wrong",
        )
    (cannbot / "ops/keep/SKILL.md").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(PiResourceError, match="dirty"):
        materialize_pi_resource_bundle(
            profile,
            cannbot_checkout=cannbot,
            asc_devkit_checkout=devkit,
            destination=tmp_path / "dirty",
        )
    _run(cannbot, "checkout", "--", "ops/keep/SKILL.md")
    link = cannbot / "ops/keep/references/link.md"
    os.symlink(cannbot / "ops/keep/references/common.md", link)
    with pytest.raises(PiResourceError, match="symlink"):
        materialize_pi_resource_bundle(
            profile,
            cannbot_checkout=cannbot,
            asc_devkit_checkout=devkit,
            destination=tmp_path / "link",
        )


def test_verifier_rejects_tamper_extra_and_manifest_traversal(tmp_path: Path) -> None:
    cannbot, devkit, profile = _fixtures(tmp_path)
    manifest = materialize_pi_resource_bundle(
        profile,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "bundle",
    )
    target = tmp_path / "bundle/skills/keep/references/common.md"
    target.chmod(0o644)
    target.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(PiResourceError, match="hash mismatch"):
        verify_pi_resource_bundle(tmp_path / "bundle")

    target.write_text("common\n", encoding="utf-8")
    assert hashlib.sha256(target.read_bytes()).hexdigest() == next(
        item.sha256 for item in manifest.files if item.path.endswith("common.md")
    )
    (tmp_path / "bundle").chmod(0o755)
    extra = tmp_path / "bundle/extra.txt"
    extra.write_text("extra", encoding="utf-8")
    with pytest.raises(PiResourceError, match="missing or extra"):
        verify_pi_resource_bundle(tmp_path / "bundle")
    extra.unlink()

    manifest_path = tmp_path / "bundle/manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["files"][0]["path"] = "../escape"
    manifest_path.chmod(0o644)
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(PiResourceError, match="invalid resource manifest"):
        verify_pi_resource_bundle(tmp_path / "bundle")


def test_verifier_binds_manifest_driven_runtime_into_tree_hash(tmp_path: Path) -> None:
    cannbot, devkit, profile = _fixtures(tmp_path)
    raw = profile.model_dump(mode="json")
    raw["runtime"] = {
        "orchestration_mode": "primary_with_review",
        "plugin_root": "plugin/plugins-official/ops-direct-invoke",
        "root_prompt_path": "plugin/plugins-official/ops-direct-invoke/AGENTS.md",
        "skill_roots": ["skills"],
        "main_native_file_access": "read_write",
        "main_task_tools": ["list_workspace", "submit"],
        "roles": [
            {
                "name": "reviewer",
                "prompt_path": (
                    "plugin/plugins-official/ops-direct-invoke/workflows/development-guide.md"
                ),
                "native_file_access": "read_only",
                "task_tools": ["list_workspace"],
                "repeatable": True,
            }
        ],
        "required_role_sequence": ["reviewer"],
    }
    runtime_profile = PiResourceProfile.model_validate(raw)
    materialize_pi_resource_bundle(
        runtime_profile,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "runtime-bundle",
    )
    manifest_path = tmp_path / "runtime-bundle/manifest.json"
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["runtime"]["main_task_tools"] = ["submit"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(PiResourceError, match="tree hash mismatch"):
        verify_pi_resource_bundle(tmp_path / "runtime-bundle")


_UPSTREAM_AGENTS = """---
name: cannbot
description: upstream orchestrator
skills:
  - ascendc-docs-search
---
# CANNBot

运行 `bash workflows/scripts/init_operator_project.sh {op}` 初始化工程。
按 Step 1-7 调度 Subagent 并产出 DESIGN.md / PLAN.md / WALKTHROUGH.md / REVIEW.md。
"""

_UPSTREAM_ROLE = """---
name: ascendc-kernel-{name}
description: upstream role
permission:
  bash: allow
  webfetch: allow
---
# 上游角色

在 `operators/{{op}}/` 下工作并使用 cmake/make 构建与自跑 pytest。
"""

_UPSTREAM_TASK_PROMPTS = "# Subagent 调用参数详情\n读取本文件后用 bash 与 git 执行各 Step。\n"


def _full_plugin_fixtures(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    """Upstream-flavored Full plugin plus a v2-class (runtime) profile."""

    plugin = "plugins-official/ops-direct-invoke"
    files: dict[str, str] = {
        f"{plugin}/AGENTS.md": _UPSTREAM_AGENTS,
        f"{plugin}/quickstart.md": "git clone 并运行 init.sh 安装。\n",
        f"{plugin}/agents/ascendc-kernel-architect.md": _UPSTREAM_ROLE.format(name="architect"),
        f"{plugin}/agents/ascendc-kernel-design-reviewer.md": _UPSTREAM_ROLE.format(
            name="design-reviewer"
        ),
        f"{plugin}/agents/ascendc-kernel-developer.md": _UPSTREAM_ROLE.format(name="developer"),
        f"{plugin}/agents/ascendc-kernel-reviewer.md": _UPSTREAM_ROLE.format(name="reviewer"),
        f"{plugin}/workflows/task-prompts.md": _UPSTREAM_TASK_PROMPTS,
        f"{plugin}/workflows/development-guide.md": "development guide\n",
        f"{plugin}/workflows/references/review-checklist.md": "review checklist\n",
        f"{plugin}/workflows/references/review-final-round.md": "final round\n",
        f"{plugin}/workflows/templates/design-template.md": "design template\n",
        f"{plugin}/workflows/templates/plan-template.md": "plan template\n",
        "ops/keep/SKILL.md": "---\nname: keep\ndescription: Keep\n---\n# Keep\n",
    }
    cannbot, cannbot_commit = _repo(
        tmp_path / "cannbot",
        "https://gitcode.com/cann/cannbot-skills.git",
        files,
    )
    devkit, devkit_commit = _repo(
        tmp_path / "devkit",
        "https://gitcode.com/cann/asc-devkit.git",
        {"LICENSE": "license\n"},
    )
    base = {
        "profile_id": "full_fixture_v2",
        "resource_ref": f"cannbot-skill://full/{cannbot_commit}",
        "target": {"hardware": "A2", "npu_arch": "DAV_2201"},
        "sources": {
            "cannbot": {
                "repository": "https://gitcode.com/cann/cannbot-skills.git",
                "commit": cannbot_commit,
            },
            "asc_devkit": {
                "repository": "https://gitcode.com/cann/asc-devkit.git",
                "commit": devkit_commit,
            },
        },
        "plugin_files": [
            f"{plugin}/AGENTS.md",
            f"{plugin}/agents",
            f"{plugin}/workflows/task-prompts.md",
            f"{plugin}/workflows/development-guide.md",
            f"{plugin}/workflows/references",
            f"{plugin}/workflows/templates/design-template.md",
            f"{plugin}/workflows/templates/plan-template.md",
        ],
        "skills": ["keep"],
        "asc_devkit_files": ["LICENSE"],
    }
    return cannbot, devkit, base


def _full_runtime_block() -> dict[str, object]:
    plugin = "plugin/plugins-official/ops-direct-invoke"

    def role(
        name: str, file: str, access: str, tools: list[str], repeatable: bool
    ) -> dict[str, object]:
        return {
            "name": name,
            "prompt_path": f"{plugin}/agents/{file}",
            "native_file_access": access,
            "task_tools": tools,
            "repeatable": repeatable,
        }

    return {
        "orchestration_mode": "ordered_delegation",
        "plugin_root": plugin,
        "root_prompt_path": f"{plugin}/AGENTS.md",
        "skill_roots": ["skills"],
        "main_native_file_access": "read_only",
        "main_task_tools": ["list_workspace", "submit"],
        "roles": [
            role(
                "architect", "ascendc-kernel-architect.md", "read_only", ["list_workspace"], False
            ),
            role(
                "design_reviewer",
                "ascendc-kernel-design-reviewer.md",
                "read_only",
                ["list_workspace"],
                False,
            ),
            role(
                "developer",
                "ascendc-kernel-developer.md",
                "read_write",
                ["list_workspace", "run_build", "run_correctness", "run_performance"],
                True,
            ),
            role(
                "reviewer",
                "ascendc-kernel-reviewer.md",
                "read_only",
                ["list_workspace", "run_build", "run_correctness", "run_performance"],
                True,
            ),
        ],
        "required_role_sequence": ["architect", "design_reviewer", "developer", "reviewer"],
    }


def test_full_v2_runtime_rewrites_workflow_onto_harness_overlay(tmp_path: Path) -> None:
    cannbot, devkit, base = _full_plugin_fixtures(tmp_path)
    profile = PiResourceProfile.model_validate({**base, "runtime": _full_runtime_block()})
    destination = tmp_path / "full-v2"
    manifest = materialize_pi_resource_bundle(
        profile,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=destination,
    )

    plugin = destination / "plugin/plugins-official/ops-direct-invoke"
    replaced = [
        plugin / "AGENTS.md",
        plugin / "workflows/task-prompts.md",
        plugin / "agents/ascendc-kernel-architect.md",
        plugin / "agents/ascendc-kernel-design-reviewer.md",
        plugin / "agents/ascendc-kernel-developer.md",
        plugin / "agents/ascendc-kernel-reviewer.md",
    ]
    for path in replaced:
        text = path.read_text(encoding="utf-8")
        assert "MemRL Full harness overlay v2" in text, path
        assert "MemRL A2 profile guard" in text, path
        assert "Ascend 910B / DAV_2201" in text, path
        for forbidden in (
            "init_operator_project",
            "cmake/make",
            "webfetch",
            "git clone",
            "bash: allow",
            "bash 与 git",
        ):
            assert forbidden not in text, (path, forbidden)
    upstream_root = cannbot / "plugins-official/ops-direct-invoke"
    passthrough = (
        plugin / "workflows/development-guide.md",
        plugin / "workflows/references/review-checklist.md",
        plugin / "workflows/references/review-final-round.md",
        plugin / "workflows/templates/design-template.md",
        plugin / "workflows/templates/plan-template.md",
    )
    for path in passthrough:
        source = upstream_root / path.relative_to(plugin)
        assert path.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")
    assert not (plugin / "quickstart.md").exists()
    assert manifest.runtime is not None
    assert [role.repeatable for role in manifest.runtime.roles] == [False, False, True, True]
    assert verify_pi_resource_bundle(destination) == manifest

    duplicate = materialize_pi_resource_bundle(
        profile,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "full-v2-again",
    )
    assert duplicate.tree_sha256 == manifest.tree_sha256


def test_full_v2_rejects_plugin_files_outside_overlay_and_passthrough(tmp_path: Path) -> None:
    cannbot, devkit, base = _full_plugin_fixtures(tmp_path)
    plugin_files = [
        *cast(list[str], base["plugin_files"]),
        "plugins-official/ops-direct-invoke/quickstart.md",
    ]
    profile = PiResourceProfile.model_validate(
        {**base, "plugin_files": plugin_files, "runtime": _full_runtime_block()}
    )
    with pytest.raises(PiResourceError, match="neither overlaid nor passthrough-allowlisted"):
        materialize_pi_resource_bundle(
            profile,
            cannbot_checkout=cannbot,
            asc_devkit_checkout=devkit,
            destination=tmp_path / "invalid",
        )


def test_full_overlay_is_gated_on_the_runtime_block(tmp_path: Path) -> None:
    cannbot, devkit, base = _full_plugin_fixtures(tmp_path)
    plugin_files = [
        *cast(list[str], base["plugin_files"]),
        "plugins-official/ops-direct-invoke/quickstart.md",
    ]
    legacy = PiResourceProfile.model_validate(
        {**base, "profile_id": "full_fixture_v1", "plugin_files": plugin_files}
    )
    destination = tmp_path / "full-v1"
    materialize_pi_resource_bundle(
        legacy,
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=destination,
    )
    plugin = destination / "plugin/plugins-official/ops-direct-invoke"
    agents_md = (plugin / "AGENTS.md").read_text(encoding="utf-8")
    assert "MemRL Full harness overlay v2" not in agents_md
    assert "bash workflows/scripts/init_operator_project.sh" in agents_md
    assert "MemRL A2 profile guard" in agents_md
    architect = (plugin / "agents/ascendc-kernel-architect.md").read_text(encoding="utf-8")
    assert "cmake/make" in architect
    assert (plugin / "quickstart.md").read_text(encoding="utf-8").startswith("git clone")
    manifest_raw = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert "runtime" not in manifest_raw


def test_ordered_delegation_repeatable_roles_must_join_the_required_sequence() -> None:
    runtime = _full_runtime_block()
    PiResourceRuntimeSpec.model_validate(runtime)
    orphaned = dict(runtime)
    orphaned["required_role_sequence"] = ["architect", "design_reviewer", "developer"]
    with pytest.raises(ValidationError, match="repeatable ordered-delegation roles"):
        PiResourceRuntimeSpec.model_validate(orphaned)


def test_shipped_full_and_flash_profiles_parse() -> None:
    configs = Path(__file__).resolve().parent.parent / "configs"
    v1 = load_pi_resource_profile(configs / "cannbot-pi-a2-v1.json")
    assert v1.profile_id == "cannbot_ops_direct_a2_v1"
    assert v1.runtime is None
    v2 = load_pi_resource_profile(configs / "cannbot-pi-a2-v2.json")
    assert v2.profile_id == "cannbot_ops_direct_a2_v2"
    assert v2.runtime is not None
    assert v2.runtime.orchestration_mode == "ordered_delegation"
    assert [role.name for role in v2.runtime.roles] == [
        "architect",
        "design_reviewer",
        "developer",
        "reviewer",
    ]
    assert [role.repeatable for role in v2.runtime.roles] == [False, False, True, True]
    assert v2.skills == v1.skills
    flash = load_pi_resource_profile(configs / "cannbot-pi-flash-a2-v1.json")
    assert flash.runtime is not None
    assert flash.runtime.orchestration_mode == "primary_with_review"


def test_bundle_reference_violations_resolution_rules() -> None:
    md_texts = {
        "skills/keep/SKILL.md": (
            "see [index](references/common.md), `docs/zh/api/Add.md`, "
            "`.pi-resources/fixture_v1/asc-devkit/docs/zh/api`, "
            "`references/memcheck/`, [web](https://example.invalid/a/b.md), "
            "`task/desc.md`, `knowledge/README.md`, "
            "`ASCEND_HOME_PATH/lib64/libascendc_runtime.a`, "
            "`op_kernel/xxx_kernel.asc`, `img/logo.png`, dtype/layout prose, "
            "`workflows/development-guide.md`, and finally `docs/zh/api/Missing.md`."
        ),
        "skills/keep/references/common.md": "see `../SKILL.md` for the entry.\n",
        # Upstream reference pages are data, not instructions: their internal
        # links are outside the fail-closed guard.
        "asc-devkit/docs/zh/api/Stale.md": "broken `docs/zh/api/AlsoMissing.md` link\n",
    }
    paths = {
        "skills/keep/SKILL.md",
        "skills/keep/references/common.md",
        "skills/keep/references/memcheck/README.md",
        "asc-devkit/LICENSE",
        "asc-devkit/docs/zh/api/Add.md",
        "plugin/plugins-official/ops-direct-invoke/workflows/development-guide.md",
    }
    assert bundle_reference_violations(md_texts, paths, profile_id="fixture_v1") == [
        "skills/keep/SKILL.md: docs/zh/api/Missing.md"
    ]
    assert (
        bundle_reference_violations(
            md_texts, paths, profile_id="fixture_v1", allowlist=["docs/zh/api/Missing.md"]
        )
        == []
    )


def _docs_search_profile(
    tmp_path: Path, *, broken_reference: bool
) -> tuple[Path, Path, dict[str, object]]:
    cannbot, devkit, base = _full_plugin_fixtures(tmp_path)
    skill = "ops/ascendc-docs-search"
    files: dict[str, str] = {
        f"{skill}/SKILL.md": (
            "---\nname: ascendc-docs-search\ndescription: upstream\n---\n"
            '# 上游检索\n\n运行 find "$ASC_DEVKIT_DIR/docs/zh/api/" 定位文档。\n'
        ),
        f"{skill}/references/api-index.md": "index\n",
        f"{skill}/references/example-catalog.md": "catalog\n",
        f"{skill}/references/compatibility.md": "compat\n",
    }
    if broken_reference:
        files["ops/keep/references/broken.md"] = "see `docs/zh/api/Missing.md`\n"
    for relative, content in files.items():
        target = cannbot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _run(cannbot, "add", ".")
    _run(cannbot, "commit", "-m", "docs-search fixture")
    cannbot_commit = _run(cannbot, "rev-parse", "HEAD")
    for relative in (
        "docs/zh/api/Add.md",
        "examples/00_introduction/01_add/README.md",
        "impl/adv_api/README.md",
        "include/kernel_operator.h",
    ):
        target = devkit / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fixture\n", encoding="utf-8")
    _run(devkit, "add", ".")
    _run(devkit, "commit", "-m", "devkit trees")
    devkit_commit = _run(devkit, "rev-parse", "HEAD")
    sources = {
        "cannbot": {
            "repository": "https://gitcode.com/cann/cannbot-skills.git",
            "commit": cannbot_commit,
        },
        "asc_devkit": {
            "repository": "https://gitcode.com/cann/asc-devkit.git",
            "commit": devkit_commit,
        },
    }
    profile: dict[str, object] = {
        **base,
        "profile_id": "cannbot_ops_direct_a2_v2",
        "resource_ref": f"cannbot-skill://fixture/{cannbot_commit}",
        "sources": sources,
        "skills": ["keep", "ascendc-docs-search"],
        "asc_devkit_files": ["LICENSE", "docs/zh/api", "examples", "impl", "include"],
        "runtime": _full_runtime_block(),
    }
    return cannbot, devkit, profile


def test_skill_harness_overlay_replaces_docs_search_skill(tmp_path: Path) -> None:
    cannbot, devkit, spec = _docs_search_profile(tmp_path, broken_reference=False)

    manifest = materialize_pi_resource_bundle(
        PiResourceProfile.model_validate(spec),
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "overlaid",
    )

    overlay = (
        Path(__file__).resolve().parent.parent
        / "python/memrl/runtimes/overlays/skills/ascendc-docs-search.md"
    )
    bundled = tmp_path / "overlaid/skills/ascendc-docs-search/SKILL.md"
    assert bundled.read_bytes() == overlay.read_bytes()
    materialized = {item.path for item in manifest.files}
    assert {
        "asc-devkit/include/kernel_operator.h",
        "asc-devkit/examples/00_introduction/01_add/README.md",
        "asc-devkit/impl/adv_api/README.md",
        "asc-devkit/docs/zh/api/Add.md",
    } <= materialized

    legacy = {key: value for key, value in spec.items() if key != "runtime"}
    materialize_pi_resource_bundle(
        PiResourceProfile.model_validate(legacy),
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "legacy",
    )
    legacy_text = (tmp_path / "legacy/skills/ascendc-docs-search/SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "MemRL A2 profile guard" in legacy_text
    assert "# 上游检索" in legacy_text


def test_materialize_fails_closed_on_unresolved_references(tmp_path: Path) -> None:
    cannbot, devkit, spec = _docs_search_profile(tmp_path, broken_reference=True)

    with pytest.raises(PiResourceError, match="references failed validation") as info:
        materialize_pi_resource_bundle(
            PiResourceProfile.model_validate(spec),
            cannbot_checkout=cannbot,
            asc_devkit_checkout=devkit,
            destination=tmp_path / "rejected",
        )
    assert "docs/zh/api/Missing.md" in str(info.value)
    assert not (tmp_path / "rejected").exists()

    allowed = {**spec, "reference_allowlist": ["docs/zh/api/Missing.md"]}
    materialize_pi_resource_bundle(
        PiResourceProfile.model_validate(allowed),
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "allowed",
    )
    assert (tmp_path / "allowed/manifest.json").is_file()


def test_flash_v2_materializes_new_workflow_without_changing_legacy_overlay(tmp_path: Path) -> None:
    cannbot, devkit, fixture = _fixtures(tmp_path)
    plugin = "plugins-official/ops-direct-invoke-flash"
    for name in (
        "AGENTS.md",
        "agents/ops-direct-invoke-flash-reviewer.md",
        "skills/ops-direct-invoke-flash/SKILL.md",
    ):
        path = cannbot / plugin / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# upstream workflow\n", encoding="utf-8")
    for name in ("review-prompts.md", "common-failure-modes.md", "implementation-patterns.md"):
        path = cannbot / plugin / "skills/ops-direct-invoke-flash/references" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# reference\n", encoding="utf-8")
    _run(cannbot, "add", ".")
    _run(cannbot, "commit", "-m", "flash fixture")
    shipped = load_pi_resource_profile(
        Path(__file__).resolve().parents[1] / "configs/cannbot-pi-flash-a2-v2.json"
    )
    data = shipped.model_dump(mode="json")
    data["sources"] = fixture.sources.model_dump(mode="json")
    data["sources"]["cannbot"]["commit"] = _run(cannbot, "rev-parse", "HEAD")
    profile = PiResourceProfile.model_validate(data)
    materialize_pi_resource_bundle(
        profile, cannbot_checkout=cannbot, asc_devkit_checkout=devkit, destination=tmp_path / "v2"
    )
    skill_path = Path("plugin") / plugin / "skills/ops-direct-invoke-flash/SKILL.md"
    v2 = (tmp_path / "v2" / skill_path).read_text()
    assert "harness.review=auto" in v2
    assert "max_performance_calls=2" in v2
    assert "write the complete" in v2
    data["profile_id"] = "cannbot_ops_direct_flash_a2_v1"
    materialize_pi_resource_bundle(
        PiResourceProfile.model_validate(data),
        cannbot_checkout=cannbot,
        asc_devkit_checkout=devkit,
        destination=tmp_path / "v1",
    )
    legacy = (
        Path(__file__).resolve().parents[1]
        / "python/memrl/runtimes/overlays/ops-direct-invoke-flash/SKILL.md"
    )
    assert (tmp_path / "v1" / skill_path).read_bytes() == legacy.read_bytes()
    assert "MemRL Flash harness overlay v1" in legacy.read_text()
