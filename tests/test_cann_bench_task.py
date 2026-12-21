from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import tarfile
import time
from io import BytesIO
from pathlib import Path

import pytest

from memrl.contracts.runtime import AgentResult, Budget
from memrl.contracts.static_knowledge import StaticKnowledgeSpec
from memrl.contracts.task import TaskRawArtifact
from memrl.domain.episode import EpisodeSpec, RunId
from memrl.domain.events import ArtifactRef, Event, EventEnvelope, EventType
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.domain.task import InstanceId, SuiteId
from memrl.engine.budget import BudgetLedger
from memrl.engine.tools import EngineToolGateway
from memrl.static_knowledge import FilesystemStaticKnowledgeSource
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.tasks.cann_bench import (
    FROZEN_COMMIT,
    TASK_REFERENCE_HIDDEN,
    TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1,
    CANNBenchConfig,
    CANNBenchEnvironment,
    CANNBenchSuite,
    CANNBenchTaskError,
    _CommandResult,
    cann_retrieval_descriptor,
)


class _EventSink:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def append(self, event: Event) -> EventEnvelope:
        self.events.append(event)
        return EventEnvelope(seq=len(self.events), event=event)

    def append_with_artifact(self, event: Event, _ref: ArtifactRef) -> EventEnvelope:
        return self.append(event)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ledger(base: Path, output: Path) -> str:
    lines = [
        f"{_sha(path)}  ./{path.relative_to(base).as_posix()}"
        for path in sorted(base.rglob("*"))
        if path.is_file()
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _sha(output)


def _snapshot(
    tmp_path: Path, *, task_reference_policy: str = TASK_REFERENCE_HIDDEN
) -> tuple[Path, str, str, str]:
    root = tmp_path / "snapshot"
    task = root / "public-tasks" / "sigmoid"
    template = root / "templates" / "direct-launch-sigmoid-v1"
    source = root / "source"
    task.mkdir(parents=True)
    template.mkdir(parents=True)
    source.mkdir()
    (source / "README.md").write_text("frozen evaluator fixture", encoding="utf-8")
    (task / "desc.md").write_text("Implement sigmoid", encoding="utf-8")
    (task / "proto.yaml").write_text(
        "operator:\n"
        "  name: Sigmoid\n"
        "  formula: y = 1 / (1 + exp(-x))\n"
        "  schema: sigmoid(Tensor x) -> Tensor y\n",
        encoding="utf-8",
    )
    (task / "cases.yaml").write_text("cases:\n- case_id: 1\n- case_id: 2\n", encoding="utf-8")
    visible_names = ["desc.md", "proto.yaml", "cases.yaml"]
    if task_reference_policy == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1:
        private_reference = source / "tasks" / "level1" / "sigmoid" / "golden.py"
        private_reference.parent.mkdir(parents=True)
        private_reference.write_text(
            "import torch\n\ndef sigmoid(x):\n    return torch.sigmoid(x)\n",
            encoding="utf-8",
        )
        (task / "reference.py").write_bytes(private_reference.read_bytes())
        visible_names.append("reference.py")
    (template / "build.sh").write_text("#!/bin/sh\necho build-ok", encoding="utf-8")
    # Carries the scaffold's plugin-target shape so the direct-v2 matmul
    # host-tiling glue can anchor on it exactly like the production tree.
    (template / "CMakeLists.txt").write_text(
        "project(cann_bench)\n"
        "set(PLUGIN_TARGET all_plugins_obj)\n"
        "add_library(all_plugins_obj OBJECT)\n"
        "add_library(_C SHARED)\n",
        encoding="utf-8",
    )
    # The direct v2 protocol ships the scaffold's own add operator as the
    # binary exemplar (the production snapshot carries the full scaffold tree;
    # a minimal stand-in keeps the fixture's ledger self-consistent).
    add_kernel = template / "csrc" / "ops" / "add"
    (add_kernel / "op_kernel").mkdir(parents=True)
    (add_kernel / "op_plugin").mkdir(parents=True)
    (add_kernel / "CMakeLists.txt").write_text("register_direct_launch_op(add)\n", encoding="utf-8")
    (add_kernel / "op_kernel" / "add_kernel.cpp").write_text(
        '#include "kernel_operator.h"\n'
        "__global__ __aicore__ void add_kernel(AscendC::GlobalTensor<float> x,\n"
        "                                      AscendC::GlobalTensor<float> y) {\n"
        "    AscendC::TPipe pipe;\n"
        "    AscendC::TQue<AscendC::QuePosition::VECIN, 2> q;\n"
        "    pipe.InitBuffer(q, 2, 1024);\n"
        "    AscendC::DataCopyExtParams p;\n"
        "}\n",
        encoding="utf-8",
    )
    (add_kernel / "op_kernel" / "add_launch.h").write_text(
        "#pragma once\n#define ADD_KERNEL_LAUNCH_FLOAT 1\n", encoding="utf-8"
    )
    (add_kernel / "op_plugin" / "add_plugin.cpp").write_text(
        "#include <torch/library.h>\n"
        "void run_add(float* x) { launch_add_kernel_float(x, x, 1, 1, 1, 256, nullptr); }\n"
        'TORCH_LIBRARY(cann_bench, m) { m.def("add(Tensor x) -> Tensor"); }\n',
        encoding="utf-8",
    )
    # The frozen evaluator's interface scan enumerates python callables in
    # cann_bench before probing torch.ops; the protocol-v2 wrapper injection
    # targets this file, so the fixture template must carry it.
    pkg_init = template / "cann_bench" / "__init__.py"
    pkg_init.parent.mkdir(parents=True)
    pkg_init.write_text(
        '"""CANN Bench fixture package."""\nimport torch\n\n\ndef add(x):\n'
        "    return torch.ops.cann_bench.add(x)\n",
        encoding="utf-8",
    )
    (root / "FROZEN_COMMIT").write_text(FROZEN_COMMIT + "\n", encoding="utf-8")
    manifest = {
        "cann_bench_commit": FROZEN_COMMIT,
        "agent_visible_task_files": [f"public-tasks/sigmoid/{name}" for name in visible_names],
        "static_knowledge": "empty",
        "submission_template": "templates/direct-launch-sigmoid-v1",
    }
    if task_reference_policy != TASK_REFERENCE_HIDDEN:
        manifest["task_reference_policy"] = task_reference_policy
    (root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    source_hash = _ledger(root / "source", root / "SOURCE.SHA256SUMS")
    public_hash = _ledger(root / "public-tasks", root / "PUBLIC_TASKS.SHA256SUMS")
    template_hash = _ledger(root / "templates", root / "TEMPLATES.SHA256SUMS")
    return root, source_hash, public_hash, template_hash


def _catalog_snapshot(tmp_path: Path) -> tuple[Path, str, str, str, list[str]]:
    root = tmp_path / "catalog-snapshot"
    template = root / "templates" / "direct-launch-sigmoid-v1"
    source = root / "source"
    template.mkdir(parents=True)
    source.mkdir(parents=True)
    (template / "build.sh").write_text("#!/bin/sh\necho build-ok", encoding="utf-8")
    (source / "README.md").write_text("frozen evaluator fixture", encoding="utf-8")
    catalog: list[dict[str, object]] = []
    visible: list[str] = []
    instances: list[str] = []
    for level, operator in ((1, "sigmoid"), (2, "softmax"), (3, "top_k"), (4, "mha")):
        instance = f"l{level}__{operator}"
        instances.append(instance)
        public = root / "public-tasks" / instance
        public.mkdir(parents=True)
        for name, content in (
            ("cases.yaml", "cases:\n- case_id: 1\n- case_id: 2\n"),
            ("desc.md", f"Implement {operator}"),
            (
                "proto.yaml",
                "operator:\n"
                f"  name: {operator}\n"
                f"  formula: y = {operator}(x)\n"
                f"  schema: {operator}(Tensor x) -> Tensor y\n",
            ),
        ):
            (public / name).write_text(content, encoding="utf-8")
            visible.append(f"public-tasks/{instance}/{name}")
        catalog.append(
            {
                "instance_id": instance,
                "level": level,
                "operator": operator,
                "public_task": f"public-tasks/{instance}",
                "source_task": f"tasks/level{level}/{operator}",
            }
        )
    (root / "FROZEN_COMMIT").write_text(FROZEN_COMMIT + "\n", encoding="utf-8")
    (root / "MANIFEST.json").write_text(
        json.dumps(
            {
                "cann_bench_commit": FROZEN_COMMIT,
                "agent_visible_task_files": sorted(visible),
                "static_knowledge": "empty",
                "submission_template": "templates/direct-launch-sigmoid-v1",
                "task_catalog_schema": "cann_bench_task_catalog/v1",
                "task_catalog": catalog,
            }
        ),
        encoding="utf-8",
    )
    return (
        root,
        _ledger(root / "source", root / "SOURCE.SHA256SUMS"),
        _ledger(root / "public-tasks", root / "PUBLIC_TASKS.SHA256SUMS"),
        _ledger(root / "templates", root / "TEMPLATES.SHA256SUMS"),
        instances,
    )


def test_catalog_snapshot_supports_arbitrary_l1_l4_subset_and_evaluator_path(
    tmp_path: Path,
) -> None:
    root, source_hash, public_hash, template_hash, instances = _catalog_snapshot(tmp_path)
    selected = [instances[1], instances[3]]
    config = CANNBenchConfig(
        snapshot_root=root,
        workspace_root=tmp_path / "workspaces",
        static_knowledge_root=tmp_path / "static",
        instances=selected,
        expected_source_ledger_sha256=source_hash,
        expected_public_ledger_sha256=public_hash,
        expected_template_ledger_sha256=template_hash,
        build_command=[sys.executable, "-c", "print('ok')"],
        evaluation_command=[sys.executable, "-c", "print('ok')", "{task_path}"],
        allow_unsandboxed_build_for_tests=True,
        allow_unpinned_evaluator_for_tests=True,
    )
    config.static_knowledge_root.mkdir()
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    bound = list(suite.list_instances(snapshot))

    assert [str(instance.instance_id) for instance in bound] == selected
    assert bound[0].config == {
        "level": 2,
        "operator": "softmax",
        "public_task": "public-tasks/l2__softmax",
        "snapshot_hash": snapshot.snapshot_hash,
        "source_task": "tasks/level2/softmax",
        "task_name": "l2__softmax",
    }
    episode = EpisodeSpec(
        run_id=RunId("catalog-run"),
        suite_id=SuiteId("cann_bench"),
        epoch_index=0,
        episode_index=0,
        instance_id=bound[0].instance_id,
        seed=1,
    )
    environment = suite.create_environment(bound[0], episode)
    resources = environment.prepare()
    assert (Path(resources.workspace_ref) / "task" / "desc.md").read_text() == "Implement softmax"
    assert environment._expand_command(config.evaluation_command, tmp_path / "reports")[-1] == (
        "tasks/level2/softmax"
    )
    assert environment.retrieval_query_text() == (
        "CANN Bench operator: softmax\n"
        "Signature: softmax(Tensor x) -> Tensor y\n"
        "Semantics: y = softmax(x)"
    )


def test_catalog_snapshot_rejects_unknown_selected_task(tmp_path: Path) -> None:
    root, source_hash, public_hash, template_hash, _ = _catalog_snapshot(tmp_path)
    static = tmp_path / "static"
    static.mkdir()
    config = CANNBenchConfig(
        snapshot_root=root,
        workspace_root=tmp_path / "workspaces",
        static_knowledge_root=static,
        instances=["l2__missing"],
        expected_source_ledger_sha256=source_hash,
        expected_public_ledger_sha256=public_hash,
        expected_template_ledger_sha256=template_hash,
        build_command=[sys.executable, "-c", "print('ok')"],
        evaluation_command=[sys.executable, "-c", "print('ok')"],
        allow_unsandboxed_build_for_tests=True,
        allow_unpinned_evaluator_for_tests=True,
    )
    with pytest.raises(CANNBenchTaskError, match="absent from snapshot Task catalog"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))


def _report(*, passed: int, failed: int) -> dict[str, object]:
    total = passed + failed
    cases = [
        {
            "case_id": index + 1,
            "status": "success" if index < passed else "failed",
            "accuracy": {"mere": 0.0 if index < passed else 1.0},
        }
        for index in range(total)
    ]
    return {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "operators": [{"operator": "Sigmoid", "cases": cases}],
    }


def _performance_report(*, score: float = 93.0, avg_speedup: float = 1.5) -> dict[str, object]:
    report = _report(passed=2, failed=0)
    operator = report["operators"][0]  # type: ignore[index]
    operator["avg_speedup"] = avg_speedup  # type: ignore[index]
    operator["score"] = score  # type: ignore[index]
    for index, case in enumerate(operator["cases"]):  # type: ignore[index]
        case.update(
            {
                "elapsed_us": 10.0 + index,
                "speedup": avg_speedup,
                "baseline_perf_us": 15.0,
                "t_hw_us": 4.0,
                "perf_score": 88.0,
            }
        )
    return report


def _performance_report_without_official_score() -> dict[str, object]:
    report = _report(passed=2, failed=0)
    operator = report["operators"][0]  # type: ignore[index]
    for index, case in enumerate(operator["cases"]):  # type: ignore[index]
        case.update({"elapsed_us": 10.0 + index, "speedup": 1.1})
    return report


def _evaluation_command(report: dict[str, object] | None, exit_code: int = 0) -> list[str]:
    if report is None:
        program = f"import sys; print('harness unavailable'); sys.exit({exit_code})"
    else:
        encoded = json.dumps(report)
        program = (
            "import pathlib,sys; "
            f"pathlib.Path(sys.argv[1], 'eval.json').write_text({encoded!r}); "
            f"sys.exit({exit_code})"
        )
    return [sys.executable, "-c", program, "{report_dir}"]


def _terminal_audit_command(
    report: dict[str, object],
    *,
    api_rows: tuple[str, ...] | None,
    exit_code: int = 0,
) -> list[str]:
    encoded = json.dumps(report)
    statements = [
        "import pathlib,sys",
        "root = pathlib.Path(sys.argv[1])",
        f"(root / 'eval.json').write_text({encoded!r})",
    ]
    if api_rows is not None:
        csv_text = (
            "Device_id,Level,API Name,Time(us),Count,Avg(us),Min(us),Max(us),Variance\n"
            + "\n".join(api_rows)
            + "\n"
        )
        statements.extend(
            [
                "prof = root / 'prof' / 'ASCEND_PROFILER_OUTPUT'",
                "prof.mkdir(parents=True, exist_ok=True)",
                f"(prof / 'api_statistic.csv').write_text({csv_text!r})",
            ]
        )
    statements.append(f"sys.exit({exit_code})")
    return [sys.executable, "-c", "; ".join(statements), "{report_dir}"]


def _config(
    tmp_path: Path,
    *,
    report: dict[str, object] | None = None,
    exit_code: int = 0,
    interactive: bool = False,
    with_static_knowledge: bool = False,
    task_reference_policy: str = TASK_REFERENCE_HIDDEN,
) -> CANNBenchConfig:
    root, source_hash, public_hash, template_hash = _snapshot(
        tmp_path, task_reference_policy=task_reference_policy
    )
    static = tmp_path / "static"
    static.mkdir()
    correctness = _evaluation_command(_report(passed=2, failed=0))
    performance = _evaluation_command(_performance_report())
    knowledge_snapshot = None
    if with_static_knowledge:
        (static / "README.md").write_text(
            "Start here. Search API facts before coding.\n", encoding="utf-8"
        )
        api = static / "api"
        api.mkdir()
        (api / "exp.md").write_text(
            "AscendC::Exp(dst, src, count) API computes elementwise exponential.\n"
            "Use the CANN 9.0.0 API header signature for the selected dtype.\n",
            encoding="utf-8",
        )
        operators = static / "operators"
        (operators / "aclnn").mkdir(parents=True)
        (operators / "aclnn" / "sigmoid.md").write_text(
            "---\nplatforms: [a2, a3]\n---\n# sigmoid (a2)\n", encoding="utf-8"
        )
        (operators / "aclnn" / "sigmoid_backward.md").write_text(
            "---\nplatforms: [a2]\n---\n# sigmoid_backward\n", encoding="utf-8"
        )
        (operators / "direct").mkdir()
        (operators / "direct" / "sigmoid_950.md").write_text(
            "---\nplatforms: ['950']\n---\n# sigmoid direct (950)\n", encoding="utf-8"
        )
        spec = StaticKnowledgeSpec(
            profile_id="cann-static-v1-test",
            source_id="cann-public-test-fixture",
            source_version="1.0.0",
            domain="ascendc",
            applicability=["ascend910b2", "cann-9.0.0"],
            provenance=["https://www.hiascend.com/document/cann-9.0.0"],
            license_classification="test-fixture",
            content_policy="cann-bench-public-safe-v1",
        )
        knowledge_snapshot = FilesystemStaticKnowledgeSource(static).resolve(spec)
    return CANNBenchConfig(
        snapshot_root=root,
        workspace_root=tmp_path / "workspaces",
        static_knowledge_root=static,
        static_knowledge_snapshot=knowledge_snapshot,
        task_reference_policy=task_reference_policy,
        expected_source_ledger_sha256=source_hash,
        expected_public_ledger_sha256=public_hash,
        expected_template_ledger_sha256=template_hash,
        build_command=[sys.executable, "-c", "print('build-ok')"],
        allow_unsandboxed_build_for_tests=True,
        evaluation_command=_evaluation_command(
            _report(passed=2, failed=0) if report is None and exit_code == 0 else report,
            exit_code,
        ),
        allow_unpinned_evaluator_for_tests=True,
        interactive_correctness_command=correctness if interactive else [],
        interactive_performance_command=performance if interactive else [],
        preflight_command=[sys.executable, "-c", "print('npu-ready')"],
        postflight_command=[sys.executable, "-c", "print('npu-clean')"],
    )


def _bound(
    tmp_path: Path,
    *,
    report: dict[str, object] | None = None,
    exit_code: int = 0,
    interactive: bool = False,
    with_static_knowledge: bool = False,
    task_reference_policy: str = TASK_REFERENCE_HIDDEN,
) -> tuple[CANNBenchSuite, CANNBenchConfig, CANNBenchEnvironment]:
    config = _config(
        tmp_path,
        report=report,
        exit_code=exit_code,
        interactive=interactive,
        with_static_knowledge=with_static_knowledge,
        task_reference_policy=task_reference_policy,
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    episode = EpisodeSpec(
        run_id=RunId("run-1"),
        suite_id=SuiteId("cann_bench"),
        instance_id=InstanceId("sigmoid"),
        epoch_index=0,
        episode_index=0,
        seed=7,
    )
    environment = suite.create_environment(instance, episode)
    return suite, config, environment


def _result(environment: CANNBenchEnvironment, text: str = "done") -> AgentResult:
    return AgentResult(
        episode_id=environment.episode_id,
        final_text=text,
        num_turns=2,
        finish_reason="stop",
    )


def test_snapshot_prepare_and_declared_agent_surface(tmp_path: Path) -> None:
    suite, _, environment = _bound(tmp_path)
    resources = environment.prepare()
    assert resources.extra["snapshot_commit"] == FROZEN_COMMIT
    assert resources.extra["static_knowledge"] == "empty"
    assert resources.static_knowledge_refs == []
    assert (environment.workspace / "submission").stat().st_mode & 0o200
    assert sorted(path.name for path in (environment.workspace / "task").iterdir()) == [
        "cases.yaml",
        "desc.md",
        "proto.yaml",
    ]
    assert "golden" not in "\n".join(path.as_posix() for path in environment.workspace.rglob("*"))
    assert {binding.spec.name for binding in environment.tool_bindings()} == {
        "list_workspace",
        "read_text_file",
        "grep",
        "write_text_file",
        "append_note",
        "run_build",
    }
    prompt = environment.initial_agent_input().messages[0].content
    descriptor = environment.retrieval_query_text()
    assert descriptor == (
        "CANN Bench operator: sigmoid\n"
        "Signature: sigmoid(Tensor x) -> Tensor y\n"
        "Semantics: y = 1 / (1 + exp(-x))"
    )
    assert descriptor not in prompt
    assert prompt.startswith("Deliver the CANN Bench `sigmoid` operator")
    assert "Static Knowledge is intentionally empty" in prompt
    assert "`task/desc.md`, `task/proto.yaml`, and `task/cases.yaml`" in prompt
    assert "golden implementations" in prompt
    # The user prompt stays Skill-neutral: it never assigns the implementing
    # actor, which belongs to the active resource contract / overlay.
    assert "How the work is organized is defined by this Episode's active resource contract" in (
        prompt
    )
    assert "without one, this Session implements directly" in prompt
    assert "You may use only" not in prompt
    assert "Create and edit all required source/build files" not in prompt
    # The anti-shortcut red lines apply in every mode, Skill-off included.
    assert "profiles host-side runtime calls" in prompt
    assert "`.item()`" in prompt
    assert "on-device" in prompt
    assert "cache results across calls" in prompt
    assert suite.manifest.plugin_id == "cann_bench"


def test_episode_index_deterministically_selects_evaluator_device_from_pool(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path).model_copy(
        update={
            "evaluator_device_pool": [0, 2, 5, 7],
            "evaluation_command": [
                sys.executable,
                "-c",
                "print('ok')",
                "{device_id}",
            ],
        }
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    selected: list[int] = []
    for episode_index in range(10):
        episode = EpisodeSpec(
            run_id=RunId("run-device-pool"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=episode_index,
            seed=7,
        )
        environment = suite.create_environment(instance, episode)
        selected.append(environment.evaluator_device_id)
        assert environment._expand_command(
            config.evaluation_command, tmp_path / f"reports-{episode_index}"
        )[-1] == str(environment.evaluator_device_id)
        assert environment._marker_payload()["evaluator_device_id"] == (
            environment.evaluator_device_id
        )
        environment.close()

    assert selected == [0, 2, 5, 7, 0, 2, 5, 7, 0, 2]


def test_idle_pool_does_not_reuse_stale_last_released_device(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(update={"evaluator_device_pool": [0, 2, 5, 7]})
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]

    def environment_for(episode_index: int) -> CANNBenchEnvironment:
        episode = EpisodeSpec(
            run_id=RunId("run-stale-last-released"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=episode_index,
            seed=7,
        )
        return suite.create_environment(instance, episode)

    first = environment_for(0)
    second = environment_for(1)
    try:
        assert first.evaluator_device_id == 0
        assert second.evaluator_device_id == 2
    finally:
        first.close()
        second.close()

    fresh = environment_for(1)
    try:
        assert fresh.evaluator_device_id == 2
    finally:
        fresh.close()


def test_mid_window_release_reuses_just_freed_evaluator_device(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(update={"evaluator_device_pool": [0, 2, 5, 7]})
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]

    def environment_for(episode_index: int) -> CANNBenchEnvironment:
        episode = EpisodeSpec(
            run_id=RunId("run-just-freed-device"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=episode_index,
            seed=7,
        )
        return suite.create_environment(instance, episode)

    held = environment_for(0)
    outgoing = environment_for(1)
    try:
        assert held.evaluator_device_id == 0
        assert outgoing.evaluator_device_id == 2
        outgoing.close()
        refill = environment_for(2)
        try:
            assert refill.evaluator_device_id == 2
        finally:
            refill.close()
    finally:
        held.close()


def test_overlapping_episodes_prefer_idle_evaluator_device(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(update={"evaluator_device_pool": [0, 2, 5, 7]})
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]

    def environment_for(episode_index: int) -> CANNBenchEnvironment:
        episode = EpisodeSpec(
            run_id=RunId("run-idle-device"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=episode_index,
            seed=7,
        )
        return suite.create_environment(instance, episode)

    held = environment_for(0)
    overlapping = environment_for(8)
    try:
        assert held.evaluator_device_id == 0
        assert overlapping.evaluator_device_id == 2
    finally:
        overlapping.close()
        held.close()


def test_interactive_prompt_uses_evidence_driven_stopping_rule(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)

    prompt = environment.initial_agent_input().messages[0].content
    normalized = " ".join(prompt.split())

    assert "Every correctness edit must address a concrete failure" in normalized
    assert "Once all cases pass, proceed to performance measurement" in normalized
    assert (
        "standard directions include tiling, double buffering, vectorization, and occupancy"
        in normalized
    )
    assert "concrete, measurement-supported hypothesis" in normalized
    assert "recent measured candidates no longer improve the score" in normalized
    assert "highest-scoring measured candidate" in normalized
    assert "typical reference range for this Task, not quotas" in normalized
    assert "Eight distinct correctness candidates" in normalized
    assert "three distinct performance candidates" in normalized
    assert "The Task does not stop the Episode at these numbers" in normalized
    assert "At either ceiling, restore the best measured candidate" not in normalized
    assert "already strong" not in normalized
    assert "best attainable version" not in prompt


def test_finite_candidate_limits_are_model_visible_ceilings_not_targets(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={"max_correctness_calls": 8, "max_performance_calls": 3}
    )

    prompt = " ".join(environment.initial_agent_input().messages[0].content.split())
    descriptions = {
        binding.spec.name: binding.spec.description for binding in environment.tool_bindings()
    }

    assert "at most 8 distinct correctness candidates" in prompt
    assert "at most 3 distinct performance candidates" in prompt
    assert "strict ceilings, not targets or quotas" in prompt
    assert (
        "stop short of the ceiling when recent candidates no longer improve the "
        "trusted result" in prompt
    )
    assert "If the correctness ceiling is reached before all cases pass" in prompt
    assert "do not submit yet" in prompt
    assert "If the performance ceiling is reached" in prompt
    assert "At either ceiling, restore the best measured candidate" not in prompt
    assert "At most 8 distinct valid candidates" in descriptions["run_correctness"]
    assert "At most 3 distinct valid candidates" in descriptions["run_performance"]
    assert "ceiling, not a target" in descriptions["run_correctness"]


def test_new_cann_config_defaults_do_not_enable_hidden_probe_limits(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    assert config.max_correctness_calls is None
    assert config.max_performance_calls is None
    assert config.max_build_calls is None
    assert config.max_correctness_no_improvement is None
    assert config.max_performance_no_improvement is None


def test_evidence_driven_tool_descriptions_hide_disabled_legacy_streak_policy(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)

    descriptions = {
        binding.spec.name: binding.spec.description for binding in environment.tool_bindings()
    }

    assert "consecutive" not in descriptions["run_correctness"]
    assert "resets that streak" not in descriptions["run_correctness"]
    assert "consecutive" not in descriptions["run_performance"]
    assert "reset the streak" not in descriptions["run_performance"]
    assert "reference range" in descriptions["run_correctness"]
    assert "eight correctness candidates is a reference point" in descriptions["run_correctness"]
    assert "three performance candidates is a reference point" in descriptions["run_performance"]
    assert "evidence-driven stopping rule" in descriptions["submit"]
    assert "highest-scoring measured candidate" in descriptions["submit"]
    assert "best version is ready" not in descriptions["submit"]


def test_explicit_legacy_limits_do_not_expose_conflicting_model_instructions(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_correctness_calls": 8,
            "max_performance_calls": 3,
            "max_correctness_no_improvement": 8,
            "max_performance_no_improvement": 3,
        }
    )

    descriptions = {
        binding.spec.name: binding.spec.description for binding in environment.tool_bindings()
    }

    assert "evidence-driven stopping rule" in descriptions["run_correctness"]
    assert "evidence-driven stopping rule" in descriptions["run_performance"]
    assert "consecutive" not in descriptions["run_correctness"]
    assert "resets that streak" not in descriptions["run_correctness"]
    assert "consecutive" not in descriptions["run_performance"]
    assert "reset the streak" not in descriptions["run_performance"]


@pytest.mark.parametrize("pool", ([0, 0], [-1], [False]))
def test_evaluator_device_pool_rejects_ambiguous_or_invalid_ids(
    tmp_path: Path, pool: list[object]
) -> None:
    payload = _config(tmp_path).model_dump(mode="json")
    payload["evaluator_device_pool"] = pool
    with pytest.raises(ValueError):
        CANNBenchConfig.model_validate(payload)


def test_cann_retrieval_descriptor_fails_closed_on_incomplete_proto(tmp_path: Path) -> None:
    proto = tmp_path / "proto.yaml"
    proto.write_text(
        "operator:\n  name: Sigmoid\n  schema: sigmoid(Tensor x) -> Tensor y\n",
        encoding="utf-8",
    )
    with pytest.raises(CANNBenchTaskError, match="formula"):
        cann_retrieval_descriptor("sigmoid", proto)


def test_cann_retrieval_descriptor_ignores_nested_schema_fields(tmp_path: Path) -> None:
    proto = tmp_path / "proto.yaml"
    proto.write_text(
        "operator:\n  input:\n    schema: nested(Tensor x) -> Tensor y\n    formula: nested-only\n",
        encoding="utf-8",
    )
    with pytest.raises(CANNBenchTaskError, match="schema"):
        cann_retrieval_descriptor("sigmoid", proto)


def test_cann_retrieval_descriptor_captures_block_scalar_formula(tmp_path: Path) -> None:
    proto = tmp_path / "proto.yaml"
    proto.write_text(
        "operator:\n"
        "  name: CrossEntropyLoss\n"
        "  formula: |\n"
        "    L = -log(exp(x[target]) / sum(exp(x)))\n"
        "    weighted: L = -weight[target] * log(exp(x[target]) / sum(exp(x)))\n"
        "  schema: cross_entropy_loss(Tensor input) -> Tensor loss\n"
        "  attrs:\n"
        "  - name: reduction\n",
        encoding="utf-8",
    )
    descriptor = cann_retrieval_descriptor("cross_entropy_loss", proto)
    assert descriptor == (
        "CANN Bench operator: cross_entropy_loss\n"
        "Signature: cross_entropy_loss(Tensor input) -> Tensor loss\n"
        "Semantics: L = -log(exp(x[target]) / sum(exp(x)))\n"
        "weighted: L = -weight[target] * log(exp(x[target]) / sum(exp(x)))"
    )


def test_cann_retrieval_descriptor_fails_closed_on_empty_block_formula(tmp_path: Path) -> None:
    proto = tmp_path / "proto.yaml"
    proto.write_text(
        "operator:\n  schema: s(Tensor x) -> Tensor y\n  formula: |\n  attrs:\n  - name: a\n",
        encoding="utf-8",
    )
    with pytest.raises(CANNBenchTaskError, match="invalid operator formula"):
        cann_retrieval_descriptor("sigmoid", proto)


def test_cann_retrieval_descriptor_fails_closed_on_control_char_in_block(tmp_path: Path) -> None:
    proto = tmp_path / "proto.yaml"
    proto.write_text(
        "operator:\n  schema: s(Tensor x) -> Tensor y\n  formula: |\n    ok\n    bad\x07line\n",
        encoding="utf-8",
    )
    with pytest.raises(CANNBenchTaskError, match="invalid operator formula"):
        cann_retrieval_descriptor("sigmoid", proto)


def test_cann_retrieval_descriptor_fails_closed_on_decorated_block_indicator(
    tmp_path: Path,
) -> None:
    proto = tmp_path / "proto.yaml"
    proto.write_text(
        "operator:\n  schema: s(Tensor x) -> Tensor y\n  formula: | # keep\n    body\n",
        encoding="utf-8",
    )
    with pytest.raises(CANNBenchTaskError, match="unsupported block scalar"):
        cann_retrieval_descriptor("sigmoid", proto)


def test_cann_retrieval_descriptor_fails_closed_on_tab_in_block(tmp_path: Path) -> None:
    proto = tmp_path / "proto.yaml"
    proto.write_text(
        "operator:\n  schema: s(Tensor x) -> Tensor y\n  formula: |\n    ok\n    bad\tline\n",
        encoding="utf-8",
    )
    with pytest.raises(CANNBenchTaskError, match="tab"):
        cann_retrieval_descriptor("sigmoid", proto)


def test_cann_retrieval_descriptor_single_line_formula_unchanged(tmp_path: Path) -> None:
    proto = tmp_path / "proto.yaml"
    proto.write_text(
        "operator:\n  schema: sigmoid(Tensor x) -> Tensor y\n  formula: y = 1 / (1 + e^(-x))\n",
        encoding="utf-8",
    )
    assert cann_retrieval_descriptor("sigmoid", proto) == (
        "CANN Bench operator: sigmoid\n"
        "Signature: sigmoid(Tensor x) -> Tensor y\n"
        "Semantics: y = 1 / (1 + e^(-x))"
    )


def test_visible_torch_reference_is_exact_read_only_task_resource(tmp_path: Path) -> None:
    suite, config, environment = _bound(
        tmp_path, task_reference_policy=TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1
    )
    resources = environment.prepare()
    visible = environment.workspace / "task" / "reference.py"
    private = config.snapshot_root / "source" / "tasks" / "level1" / "sigmoid" / "golden.py"
    assert visible.read_bytes() == private.read_bytes()
    assert visible.stat().st_mode & 0o222 == 0
    assert resources.extra["task_reference_policy"] == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1
    assert sorted(path.name for path in visible.parent.iterdir()) == [
        "cases.yaml",
        "desc.md",
        "proto.yaml",
        "reference.py",
    ]
    read = environment.execute_tool(
        "cann_bench.read_text_file",
        {"path": "task/reference.py"},
        operation_id="read-visible-reference",
    )
    assert "torch.sigmoid" in read.output_text
    rejected = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "task/reference.py", "content": "replace"},
        operation_id="write-visible-reference",
    )
    assert rejected.is_error is True
    assert rejected.metadata == {"rejected": True}
    assert "read-only" in rejected.output_text
    prompt = environment.initial_agent_input().messages[0].content
    assert "`task/reference.py` as the exact PyTorch reference semantics" in prompt
    assert "real custom NPU kernel" in prompt
    assert "trusted evaluator" in prompt
    assert "**/golden.py" in environment.leakage_policy().forbidden_path_patterns
    resolved_policy = suite.snapshot(config.model_dump(mode="json")).config["task_reference_policy"]
    assert resolved_policy == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1


def test_task_reference_policy_must_match_frozen_snapshot(tmp_path: Path) -> None:
    config = _config(tmp_path)
    visible_config = config.model_copy(
        update={"task_reference_policy": TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1}
    )
    with pytest.raises(CANNBenchTaskError, match="allowlist mismatch"):
        CANNBenchSuite().snapshot(visible_config.model_dump(mode="json"))


def test_snapshot_fails_closed_on_tamper_and_nonempty_static_knowledge(tmp_path: Path) -> None:
    config = _config(tmp_path / "unsafe-build").model_copy(
        update={"allow_unsandboxed_build_for_tests": False}
    )
    with pytest.raises(CANNBenchTaskError, match="pinned sandbox"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    config = _config(tmp_path / "unsafe-evaluator").model_copy(
        update={"allow_unpinned_evaluator_for_tests": False}
    )
    with pytest.raises(CANNBenchTaskError, match="pinned launcher"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    config = _config(tmp_path)
    (config.snapshot_root / "public-tasks" / "sigmoid" / "desc.md").write_text("tampered")
    with pytest.raises(CANNBenchTaskError, match="ledger mismatch"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    config = _config(tmp_path / "missing-listed")
    (config.snapshot_root / "public-tasks" / "sigmoid" / "desc.md").unlink()
    with pytest.raises(CANNBenchTaskError, match="listed snapshot file is missing"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    config = _config(tmp_path / "extra-template")
    template = config.snapshot_root / "templates" / config.template_name
    (template / "planted_answer.txt").write_text("unlisted")
    with pytest.raises(CANNBenchTaskError, match="unlisted snapshot file"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    config = _config(tmp_path / "extra-source")
    (config.snapshot_root / "source" / "golden.py").write_text("unlisted")
    with pytest.raises(CANNBenchTaskError, match="unlisted snapshot file"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    config = _config(tmp_path / "other")
    (config.static_knowledge_root / "note.md").write_text("not empty")
    with pytest.raises(CANNBenchTaskError, match="requires a resolved snapshot"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))


def test_static_knowledge_binds_mounts_and_declares_search_surface(tmp_path: Path) -> None:
    suite, config, environment = _bound(tmp_path, with_static_knowledge=True)
    resources = environment.prepare()
    snapshot = config.static_knowledge_snapshot
    assert snapshot is not None
    assert resources.extra["static_knowledge"] == snapshot.snapshot_hash
    assert resources.static_knowledge_refs == [
        f"static-knowledge://{snapshot.spec.profile_id}/{snapshot.snapshot_hash}"
    ]
    assert (environment.workspace / "knowledge" / "README.md").read_text().startswith("Start here")
    assert (environment.workspace / "knowledge" / "README.md").stat().st_mode & 0o222 == 0
    assert {binding.spec.name for binding in environment.tool_bindings()} == {
        "list_workspace",
        "read_text_file",
        "grep",
        "write_text_file",
        "append_note",
        "run_build",
    }
    prompt = environment.initial_agent_input().messages[0].content
    assert "knowledge/README.md" in prompt
    assert "curated reference material from official public sources" in prompt
    assert "does\nnot contain this benchmark's hidden cases or scores" in prompt
    # Operator-named pointer block: exact stem first, then prefixed matches.
    assert "Operator-named knowledge files for `sigmoid`" in prompt
    assert "- `knowledge/operators/aclnn/sigmoid.md`" in prompt
    assert "- `knowledge/operators/aclnn/sigmoid_backward.md`" in prompt
    assert "- `knowledge/operators/direct/sigmoid_950.md`" in prompt
    # The non-matching API card must not leak into the pointer list.
    assert "`knowledge/api/exp.md`" not in prompt
    assert "Verify each card's platform\napplicability" in prompt
    assert environment.leakage_policy().allow_static_knowledge is True
    assert "read_only_static_knowledge_mount" in suite.manifest.capabilities


def test_knowledge_operator_pointers_are_bounded_and_absent_without_match(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, with_static_knowledge=True)
    environment.prepare()
    pointer_block = environment._knowledge_operator_pointers()
    matches = [line for line in pointer_block.splitlines() if line.startswith("- `")]
    assert len(matches) == 3
    assert matches[0] == "- `knowledge/operators/aclnn/sigmoid.md`"

    # A non-matching operator yields no pointer block at all.
    environment._operator = "gelu"
    assert environment._knowledge_operator_pointers() == ""

    # The cap bounds adversarial corpora with many prefixed variants. The
    # materialized mount is read-only, so reopen the operators directory for
    # the synthetic files (this test workspace is never teardown-validated).
    operators = environment.workspace / "knowledge" / "operators"
    operators.chmod(0o755)
    for index in range(12):
        (operators / f"gelu_variant_{index:02d}.md").write_text("noise\n", encoding="utf-8")
    environment._operator = "gelu_variant"
    bounded = environment._knowledge_operator_pointers()
    listed = [line for line in bounded.splitlines() if line.startswith("- `")]
    assert len(listed) == environment._KNOWLEDGE_POINTER_LIMIT


def test_static_knowledge_and_interactive_evaluation_compose(tmp_path: Path) -> None:
    _, _, environment = _bound(
        tmp_path,
        interactive=True,
        with_static_knowledge=True,
    )
    environment.prepare()
    assert [binding.spec.name for binding in environment.tool_bindings()] == [
        "list_workspace",
        "read_text_file",
        "grep",
        "write_text_file",
        "append_note",
        "run_build",
        "run_correctness",
        "run_performance",
        "submit",
    ]
    prompt = environment.initial_agent_input().messages[0].content
    normalized = " ".join(prompt.split())
    assert "knowledge/README.md" in prompt
    assert "After each successful `run_build`, call `run_correctness`" in normalized
    assert "complete the required review" in normalized
    assert "call `submit`" in normalized
    assert "call `submit`, and finish" in normalized


def test_static_knowledge_is_listable_readable_searchable_and_replayable(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, with_static_knowledge=True)
    environment.prepare()
    listing = environment.execute_tool(
        "cann_bench.list_workspace",
        {"path": "knowledge", "recursive": True},
        operation_id="knowledge-list",
    )
    assert listing.output_text.splitlines() == [
        "knowledge/README.md",
        "knowledge/api/",
        "knowledge/api/exp.md",
        "knowledge/operators/",
        "knowledge/operators/aclnn/",
        "knowledge/operators/aclnn/sigmoid.md",
        "knowledge/operators/aclnn/sigmoid_backward.md",
        "knowledge/operators/direct/",
        "knowledge/operators/direct/sigmoid_950.md",
    ]
    read = environment.execute_tool(
        "cann_bench.read_text_file",
        {"path": "knowledge/api/exp.md"},
        operation_id="knowledge-read",
    )
    assert "AscendC::Exp" in read.output_text
    grep = environment.execute_tool(
        "cann_bench.grep",
        {
            "pattern": "api",
            "path": "knowledge/api",
            "glob": "*.md",
            "case_sensitive": False,
            "max_matches": 1,
        },
        operation_id="knowledge-grep",
    )
    assert grep.output_text.startswith("knowledge/api/exp.md:1:")
    assert grep.metadata == {
        "total_matches": 2,
        "returned_matches": 1,
        "truncated": True,
        "files_matched": 1,
    }
    assert (
        environment.execute_tool(
            "cann_bench.grep",
            {
                "pattern": "api",
                "path": "knowledge/api",
                "glob": "*.md",
                "case_sensitive": False,
                "max_matches": 1,
            },
            operation_id="knowledge-grep",
        )
        == grep
    )


def test_wide_static_knowledge_list_and_grep_truncate_without_aborting(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, with_static_knowledge=True)
    environment.prepare()
    environment._config = environment._config.model_copy(update={"evidence_file_limit": 1})

    listing = environment.execute_tool(
        "cann_bench.list_workspace",
        {"path": "knowledge", "recursive": True},
        operation_id="knowledge-list-truncated",
    )
    assert listing.output_text.splitlines() == [
        "knowledge/README.md",
        "[listing truncated at configured file limit; narrow path or disable recursive]",
    ]
    assert listing.metadata == {"returned_entries": 1, "truncated": True}

    grep = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "API", "path": "knowledge"},
        operation_id="knowledge-grep-truncated",
    )
    # The rg-backed grep no longer counts searched files; wide trees are
    # handled by ripgrep itself and results stay bounded by max_matches.
    assert grep.metadata["total_matches"] >= 1
    assert grep.metadata["truncated"] in (True, False)


def test_static_knowledge_grep_crosses_gateway_with_raw_and_metadata_logs(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, with_static_knowledge=True)
    environment.prepare()
    artifacts = FilesystemArtifactStore(tmp_path / "artifacts")
    sink = _EventSink()
    gateway = EngineToolGateway(
        run_id="run-static",
        episode_id=environment.episode_id,
        bindings=environment.tool_bindings(),
        execute=environment.execute_tool,
        artifact_store=artifacts,
        event_sink=sink,
        budget=BudgetLedger(Budget(max_agent_turns=4, max_tool_calls=4)),
    )
    output = gateway.call(
        "grep",
        {"pattern": "Exp", "path": "knowledge", "max_matches": 1},
        call_id="grep-call-1",
    )
    assert output.startswith("knowledge/api/exp.md:1:")
    assert [event.event_type for event in sink.events] == [
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT_RAW,
    ]
    result_event = sink.events[1]
    assert result_event.payload["metadata"] == {
        "total_matches": 1,
        "returned_matches": 1,
        "truncated": False,
        "files_matched": 1,
    }
    assert artifacts.get(result_event.payload["artifact_sha256"]).decode("utf-8") == output

    rejected = gateway.call(
        "grep",
        {
            "pattern": "BFloat16",
            "path": "/data/cann_bench/ascend/cann-9.0.0/aarch64-linux/tikcpp",
            "glob": "*.h",
        },
        call_id="grep-call-invalid-path",
    )
    assert "workspace-relative path" in rejected
    rejected_event = sink.events[-1]
    assert rejected_event.event_type is EventType.TOOL_RESULT_RAW
    assert rejected_event.payload["is_error"] is True
    assert rejected_event.payload["error"] is None
    assert rejected_event.payload["metadata"] == {"error_kind": "invalid_workspace_path"}


def test_static_knowledge_grep_skips_oversized_files_but_explicit_read_is_strict(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, with_static_knowledge=True)
    large = config.static_knowledge_root / "large.png"
    large.write_bytes(b"kernel_operator.h" + b"\0" * config.max_read_bytes)
    assert config.static_knowledge_snapshot is not None
    source = FilesystemStaticKnowledgeSource(config.static_knowledge_root)
    snapshot = source.resolve(config.static_knowledge_snapshot.spec)
    config = config.model_copy(update={"static_knowledge_snapshot": snapshot})

    suite = CANNBenchSuite()
    task_snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(task_snapshot)[0]
    environment = suite.create_environment(
        instance,
        EpisodeSpec(
            run_id=RunId("run-oversized-grep"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=0,
            seed=7,
        ),
    )
    environment.prepare()

    grep = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "AscendC::Exp", "path": "knowledge"},
        operation_id="grep-skips-oversized",
    )
    assert grep.output_text.startswith("knowledge/api/exp.md:1:")
    assert grep.metadata == {
        "total_matches": 1,
        "returned_matches": 1,
        "truncated": False,
        "files_matched": 1,
    }

    rejected = environment.execute_tool(
        "cann_bench.read_text_file",
        {"path": "knowledge/large.png"},
        operation_id="read-oversized-is-strict",
    )
    assert rejected.is_error is True
    assert rejected.output_text == "tool rejected: file exceeds read limit: knowledge/large.png"
    assert rejected.metadata == {"rejected": True}


def test_grep_regex_semantics_from_campaign_corpus(tmp_path: Path) -> None:
    # Regression corpus from the 20260822e/rv2 campaigns, where the substring
    # implementation silently returned zero matches for canonical grep idioms
    # (~1,200 false negatives per arm; see devlog 2026-08-28).
    _, _, environment = _bound(tmp_path, with_static_knowledge=True)
    environment.prepare()
    notes = environment.workspace / "submission" / "notes.md"
    notes.write_text(
        "bfloat16_t is supported here\n"
        "Softplus activation runs on device\n"
        "[Abs] and [Log] kernels share tiling\n",
        encoding="utf-8",
    )
    alternation = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "bfloat16_t|bfloat16|支持"},
        operation_id="grep-regex-alternation",
    )
    assert "submission/notes.md:1:" in alternation.output_text
    assert alternation.metadata["total_matches"] == 1

    grouped = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": r"\[(Abs|Log)\]"},
        operation_id="grep-regex-group",
    )
    assert "[Abs] and [Log] kernels" in grouped.output_text
    assert grouped.metadata["total_matches"] == 1

    case_alternation = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "Softplus|softplus"},
        operation_id="grep-regex-case-alternation",
    )
    assert "Softplus activation" in case_alternation.output_text

    literal = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "[Abs]", "literal": True},
        operation_id="grep-literal-escape",
    )
    assert "[Abs] and [Log]" in literal.output_text

    invalid = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "([unclosed"},
        operation_id="grep-invalid-regex",
    )
    assert invalid.is_error is True
    assert invalid.metadata == {"error_kind": "rg_error"}
    assert "grep failed" in invalid.output_text


def test_grep_never_exposes_engine_internal_state(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    environment.prepare()
    assert (environment.workspace / ".ignore").read_text(encoding="utf-8") == ".memrl/\n"
    internal = environment.workspace / ".memrl" / "interactive-state.json"
    internal.write_text('{"correctness_no_improvement_streak": 6}', encoding="utf-8")
    result = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "no_improvement"},
        operation_id="grep-memrl-hidden",
    )
    assert result.metadata["total_matches"] == 0
    assert ".memrl" not in result.output_text


def test_grep_non_utf8_match_line_is_agent_visible_not_infra(tmp_path: Path) -> None:
    # Regression: rg prints matched lines as raw bytes, so a non-UTF-8 byte in
    # a searched file used to crash the executor's strict pipe decode and fail
    # the whole Episode as infrastructure (swi_glu-e1 / group_norm-e3 in the
    # 20260831c campaign). The match must survive with replacement characters.
    _, _, environment = _bound(tmp_path)
    environment.prepare()
    mixed = environment.workspace / "submission" / "mixed_encoding.log"
    mixed.write_bytes(
        b"clean kernel line\nlaunch failure \xff\xfe legacy gbk telemetry\nanother clean line\n"
    )
    result = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "legacy gbk"},
        operation_id="grep-non-utf8-match",
    )
    assert result.is_error is False
    assert result.metadata["total_matches"] == 1
    assert "legacy gbk" in result.output_text
    assert "\ufffd" in result.output_text


def test_read_text_file_non_utf8_returns_agent_error_not_infra(tmp_path: Path) -> None:
    # Reading a non-UTF-8 file is an Agent mistake: it must stay an
    # agent-visible error (execute_tool already converts CANNBenchTaskError
    # to a generic "tool rejected" result). The dedicated error_kind contract
    # below makes the rejection self-describing instead of the generic
    # wrapper, and keeps the executor itself exception-free on this path.
    _, _, environment = _bound(tmp_path)
    environment.prepare()
    binary = environment.workspace / "submission" / "kernel.so"
    binary.write_bytes(b"\x00\x01\x02\xff\xfe not utf8 at all")
    result = environment.execute_tool(
        "cann_bench.read_text_file",
        {"path": "submission/kernel.so"},
        operation_id="read-non-utf8",
    )
    assert result.is_error is True
    assert result.metadata["error_kind"] == "non_utf8_file"
    assert "not UTF-8" in result.output_text
    assert "submission/kernel.so" in result.output_text


def test_grep_requires_rg_binary_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, environment = _bound(tmp_path)
    environment.prepare()
    monkeypatch.setenv("MEMRL_RG_BIN", "/nonexistent/rg-for-test")
    result = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "anything"},
        operation_id="grep-no-rg",
    )
    assert result.is_error is True
    assert "ripgrep" in result.output_text
    assert result.metadata == {"rejected": True}


def test_static_knowledge_admission_and_immutability_fail_closed(tmp_path: Path) -> None:
    for field, value, message in (
        ("domain", "cuda", "domain"),
        ("content_policy", "unreviewed", "content policy"),
        ("mount_name", "reference", "mount"),
    ):
        config = _config(tmp_path / field, with_static_knowledge=True)
        assert config.static_knowledge_snapshot is not None
        changed_spec = config.static_knowledge_snapshot.spec.model_copy(update={field: value})
        source = FilesystemStaticKnowledgeSource(config.static_knowledge_root)
        changed_snapshot = source.resolve(changed_spec)
        config = config.model_copy(update={"static_knowledge_snapshot": changed_snapshot})
        with pytest.raises(CANNBenchTaskError, match=message):
            CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    config = _config(tmp_path / "source-mutation", with_static_knowledge=True)
    (config.static_knowledge_root / "README.md").write_text("mutated", encoding="utf-8")
    with pytest.raises(CANNBenchTaskError, match="no longer matches"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    _, _, environment = _bound(tmp_path / "mount-mutation", with_static_knowledge=True)
    environment.prepare()
    readme = environment.workspace / "knowledge" / "README.md"
    readme.chmod(0o644)
    readme.write_text("mutated", encoding="utf-8")
    with pytest.raises(CANNBenchTaskError, match="changed file"):
        environment.close()


def test_internal_authorized_static_knowledge_policy_is_admitted(tmp_path: Path) -> None:
    config = _config(tmp_path, with_static_knowledge=True)
    assert config.static_knowledge_snapshot is not None
    spec = config.static_knowledge_snapshot.spec.model_copy(
        update={"content_policy": "cann-bench-internal-authorized-v1"}
    )
    source = FilesystemStaticKnowledgeSource(config.static_knowledge_root)
    snapshot = source.resolve(spec)
    config = config.model_copy(update={"static_knowledge_snapshot": snapshot})

    resolved = CANNBenchSuite().snapshot(config.model_dump(mode="json"))

    static_snapshot = resolved.config["static_knowledge_snapshot"]
    assert isinstance(static_snapshot, dict)
    assert static_snapshot["spec"]["content_policy"] == ("cann-bench-internal-authorized-v1")


def test_static_knowledge_write_rejected_and_grep_scoped_without_knowledge(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path / "knowledge", with_static_knowledge=True)
    environment.prepare()
    original = (environment.workspace / "knowledge" / "README.md").read_text(encoding="utf-8")
    rejected = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "knowledge/README.md", "content": "replace"},
        operation_id="write-knowledge",
    )
    assert rejected.is_error is True
    assert "read-only" in rejected.output_text
    assert (environment.workspace / "knowledge" / "README.md").read_text(
        encoding="utf-8"
    ) == original

    _, _, empty_environment = _bound(tmp_path / "empty")
    empty_environment.prepare()
    # grep is bound even without Static Knowledge; its default scope is
    # the existing task/ and submission/ roots.
    default_grep = empty_environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "sigmoid"},
        operation_id="default-scope-grep",
    )
    assert not default_grep.is_error
    assert default_grep.output_text.startswith("task/desc.md:")
    knowledge_grep = empty_environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "anything", "path": "knowledge"},
        operation_id="knowledge-grep-without-knowledge",
    )
    assert knowledge_grep.is_error is True
    assert "grep request rejected" in knowledge_grep.output_text


def test_grep_and_list_cover_runtime_resources(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    environment.prepare()
    docs = (
        environment.workspace
        / ".pi-resources"
        / "cannbot_ops_direct_a2_v2"
        / "asc-devkit"
        / "docs"
        / "zh"
        / "api"
    )
    docs.mkdir(parents=True)
    (docs / "Cast.md").write_text("Cast converts dtype on-device", encoding="utf-8")

    listing = environment.execute_tool(
        "cann_bench.list_workspace",
        {"path": ".pi-resources", "recursive": True},
        operation_id="resources-list",
    )
    assert not listing.is_error
    assert listing.output_text.splitlines() == [
        ".pi-resources/cannbot_ops_direct_a2_v2/",
        ".pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/",
        ".pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/docs/",
        ".pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/docs/zh/",
        ".pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/docs/zh/api/",
        ".pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/docs/zh/api/Cast.md",
    ]

    grep = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "converts dtype", "path": ".pi-resources"},
        operation_id="resources-grep",
    )
    assert not grep.is_error
    assert grep.output_text.startswith(
        ".pi-resources/cannbot_ops_direct_a2_v2/asc-devkit/docs/zh/api/Cast.md:1:"
    )
    assert grep.metadata is not None
    assert grep.metadata["total_matches"] == 1

    default = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "converts dtype"},
        operation_id="resources-grep-default-scope",
    )
    assert not default.is_error
    assert "Cast.md:1:" in default.output_text


def test_prepare_is_idempotent_and_preserves_resumed_workspace(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    first = environment.prepare()
    authored = environment.workspace / "submission" / "agent.cpp"
    authored.write_text("kernel", encoding="utf-8")
    second = environment.prepare()
    assert authored.read_text() == "kernel"
    assert first.workspace_ref == second.workspace_ref


def test_prepare_restores_writability_of_sealed_resumed_workspace(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    environment.prepare()
    authored = environment.workspace / "submission" / "agent.cpp"
    authored.write_text("kernel", encoding="utf-8")
    # Simulate the stop/finalization seal: drop the user-write bit tree-wide.
    for path in [environment.workspace, *environment.workspace.rglob("*")]:
        path.chmod(path.stat().st_mode & ~stat.S_IWUSR)
    submission = environment.workspace / "submission"
    assert not submission.stat().st_mode & stat.S_IWUSR

    environment.prepare()

    # Content survives and every submission directory is owner-writable
    # again, matching the fresh-workspace invariant the capability-dropped
    # build sandbox relies on.
    assert authored.read_text(encoding="utf-8") == "kernel"
    for directory in [submission, *submission.rglob("*")]:
        if directory.is_dir() and not directory.is_symlink():
            assert directory.stat().st_mode & stat.S_IWUSR


def test_prepare_reseals_static_knowledge_after_bulk_writability_restore(
    tmp_path: Path,
) -> None:
    _, config, environment = _bound(tmp_path, with_static_knowledge=True)
    environment.prepare()
    mount = environment.workspace / config.static_knowledge_snapshot.spec.mount_name
    assert mount.is_dir()
    # Simulate the resume-path bulk writability restore: write bits return
    # over the whole workspace tree, including the knowledge mount.
    for path in [environment.workspace, *environment.workspace.rglob("*")]:
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | stat.S_IWUSR)

    # Without the re-seal this raises "materialized Static Knowledge is
    # writable"; with it the reuse path restores the fresh-mount invariant.
    environment.prepare()

    for path in [mount, *sorted(mount.rglob("*"))]:
        assert not path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_tools_confine_paths_deny_symlinks_and_persist_replay(tmp_path: Path) -> None:
    _, config, environment = _bound(tmp_path)
    environment.prepare()
    default_listing = environment.execute_tool(
        "cann_bench.list_workspace", {}, operation_id="list-default"
    )
    assert "submission/build.sh" in default_listing.output_text

    write = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "v1"},
        operation_id="write-1",
    )
    assert '"sha256"' in write.output_text
    assert (
        environment.execute_tool(
            "cann_bench.write_text_file",
            {"path": "submission/kernel.cpp", "content": "v1"},
            operation_id="write-1",
        )
        == write
    )
    with pytest.raises(CANNBenchTaskError, match="replay conflict"):
        environment.execute_tool(
            "cann_bench.write_text_file",
            {"path": "submission/kernel.cpp", "content": "v2"},
            operation_id="write-1",
        )
    for unsafe in ("../golden.py", "/tmp/x", "submission/../../x", ".memrl/x"):
        rejected = environment.execute_tool(
            "cann_bench.read_text_file", {"path": unsafe}, operation_id=f"read-{unsafe}"
        )
        assert rejected.is_error is True
        assert rejected.metadata == {"rejected": True}
        assert "tool rejected:" in rejected.output_text
    dot_listing = environment.execute_tool(
        "cann_bench.list_workspace", {"path": "."}, operation_id="list-dot"
    )
    assert dot_listing.is_error is True
    assert dot_listing.metadata == {"rejected": True}
    assert "unsafe workspace path" in dot_listing.output_text
    read_only = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "task/desc.md", "content": "replace"},
        operation_id="write-task",
    )
    assert read_only.is_error is True
    assert "read-only" in read_only.output_text

    resource_file = (
        environment.workspace
        / ".pi-resources"
        / "cannbot_fixture_v1"
        / "skills"
        / "fixture"
        / "SKILL.md"
    )
    resource_file.parent.mkdir(parents=True)
    resource_file.write_text("# Frozen CANNBot Skill\n", encoding="utf-8")
    resource_read = environment.execute_tool(
        "cann_bench.read_text_file",
        {"path": ".pi-resources/cannbot_fixture_v1/skills/fixture/SKILL.md"},
        operation_id="read-runtime-resource",
    )
    assert resource_read.is_error is False
    assert resource_read.output_text == "# Frozen CANNBot Skill\n"
    resource_write = environment.execute_tool(
        "cann_bench.write_text_file",
        {
            "path": ".pi-resources/cannbot_fixture_v1/skills/fixture/SKILL.md",
            "content": "tampered",
        },
        operation_id="write-runtime-resource",
    )
    assert resource_write.is_error is True
    assert "tool rejected:" in resource_write.output_text
    assert resource_file.read_text(encoding="utf-8") == "# Frozen CANNBot Skill\n"

    (environment.workspace / "submission" / "escape").symlink_to(tmp_path / "outside")
    symlink = environment.execute_tool(
        "cann_bench.read_text_file",
        {"path": "submission/escape/secret"},
        operation_id="read-link",
    )
    assert symlink.is_error is True
    assert "symlink" in symlink.output_text

    # A new Environment object for the same Episode reuses the on-disk operation journal.
    resumed = CANNBenchEnvironment(
        config,
        "sigmoid",
        EpisodeSpec(
            run_id=RunId("run-1"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=0,
            seed=7,
        ),
    )
    resumed.prepare()
    assert (
        resumed.execute_tool(
            "cann_bench.write_text_file",
            {"path": "submission/kernel.cpp", "content": "v1"},
            operation_id="write-1",
        )
        == write
    )


def test_fixed_build_returns_raw_process_evidence_and_replays(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    environment.prepare()
    result = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-1")
    payload = json.loads(result.raw_text())
    assert payload["returncode"] == 0
    assert payload["stdout"] == "build-ok\n"
    assert not result.is_error
    assert environment.execute_tool("cann_bench.run_build", {}, operation_id="build-1") == result


def test_build_visible_tail_is_bounded_while_raw_process_evidence_is_complete(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path)
    environment._config = environment._config.model_copy(
        update={
            "build_command": [
                sys.executable,
                "-c",
                (
                    "import sys; "
                    "print('discarded-prefix-' + 'x' * 1000); "
                    "print('compiler-tail-error', file=sys.stderr)"
                ),
            ],
            "max_agent_output_chars": 80,
        }
    )
    environment.prepare()

    result = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-tail")
    payload = json.loads(result.raw_text())

    assert "discarded-prefix-" not in result.output_text
    assert "compiler-tail-error" in result.output_text
    assert payload["stdout"].startswith("discarded-prefix-")
    assert len(payload["stdout"]) > 1000
    assert payload["stderr"] == "compiler-tail-error\n"


def test_interactive_correctness_performance_and_submit_are_hash_bound(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment.prepare()
    names = {binding.spec.name for binding in environment.tool_bindings()}
    assert {"run_correctness", "run_performance", "submit"} <= names

    before_build = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-before-build"
    )
    assert before_build.is_error
    assert "has not passed run_build" in before_build.output_text

    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-1")
    assert not build.is_error
    submission_sha256 = build.metadata["submission_sha256"]

    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-1"
    )
    correctness_payload = json.loads(correctness.output_text)
    assert correctness_payload["all_passed"] is True
    assert correctness_payload["passed_cases"] == 2
    assert correctness_payload["performance_observed"] is False
    assert correctness_payload["submission_sha256"] == submission_sha256
    assert not correctness.is_error

    # A distinct Tool call for the same source hash reuses the Task cache.
    assert (
        environment.execute_tool("cann_bench.run_correctness", {}, operation_id="correctness-2")
        == correctness
    )

    performance = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-1"
    )
    performance_payload = json.loads(performance.output_text)
    assert performance_payload["performance_observed"] is True
    assert performance_payload["cases"][0]["speedup"] == 1.5
    assert not performance.is_error

    submitted = environment.execute_tool("cann_bench.submit", {}, operation_id="submit-1")
    assert json.loads(submitted.output_text) == {
        "correctness_passed": True,
        "next": "return a final response without further tool calls",
        "performance_measured": True,
        "submission_sha256": submission_sha256,
        "submitted": True,
    }

    write_after_submit = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "changed"},
        operation_id="write-after-submit",
    )
    assert write_after_submit.is_error
    assert write_after_submit.metadata["submission_frozen"] is True
    assert write_after_submit.metadata["next_tool"] == "finish"
    assert environment._submission_sha256() == submission_sha256


@pytest.mark.parametrize("passed,failed", [(2, 0), (1, 1), (0, 2)])
def test_correctness_only_submits_without_performance_and_keeps_notes(
    tmp_path: Path, passed: int, failed: int
) -> None:
    config = _config(tmp_path, interactive=True).model_copy(
        update={
            "performance_enabled": False,
            "interactive_performance_command": [],
            "interactive_correctness_command": _evaluation_command(
                _report(passed=passed, failed=failed)
            ),
            "evaluation_command": _evaluation_command(_report(passed=passed, failed=failed)),
        }
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    environment = suite.create_environment(
        instance,
        EpisodeSpec(
            run_id=RunId("correctness-only"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=0,
            seed=7,
        ),
    )
    environment.prepare()
    assert "run_performance" not in {b.spec.name for b in environment.tool_bindings()}
    assert "Correctness-only" in environment.initial_agent_input().messages[0].content
    rejected = environment.execute_tool("cann_bench.run_performance", {}, operation_id="blocked")
    assert rejected.is_error and "disabled" in rejected.output_text
    assert not environment.execute_tool("cann_bench.run_build", {}, operation_id="build").is_error
    before = environment._submission_sha256()
    assert not environment.execute_tool(
        "cann_bench.append_note", {"content": "repair evidence"}, operation_id="note"
    ).is_error
    assert environment._submission_sha256() == before
    feedback = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness"
    )
    assert not feedback.is_error
    submitted = environment.execute_tool("cann_bench.submit", {}, operation_id="submit")
    assert not submitted.is_error
    assert json.loads(submitted.output_text)["performance_measured"] is False
    evaluation = environment.evaluate(_result(environment), operation_id="final")
    assert evaluation.draft.task_metrics["passed_cases"] == passed
    assert "avg_speedup" not in evaluation.draft.task_metrics
    assert "operator_score" not in evaluation.draft.task_metrics


def test_correctness_only_rejects_performance_command_configuration(tmp_path: Path) -> None:
    config = _config(tmp_path, interactive=True).model_copy(update={"performance_enabled": False})
    with pytest.raises(CANNBenchTaskError, match="must not configure performance"):
        CANNBenchSuite().snapshot(config.model_dump(mode="json"))


def test_terminal_runtime_audit_requires_fail_closed(tmp_path: Path) -> None:
    command = _terminal_audit_command(_performance_report(), api_rows=())
    performance_config = _config(tmp_path, interactive=True).model_copy(
        update={
            "terminal_runtime_audit_command": command,
            "terminal_runtime_audit_start_epoch": 0,
        }
    )
    with pytest.raises(CANNBenchTaskError, match="requires fail_closed_v2"):
        CANNBenchSuite().snapshot(performance_config.model_dump(mode="json"))
    CANNBenchSuite().snapshot(
        performance_config.model_copy(update={"red_line_enforcement": "fail_closed_v2"}).model_dump(
            mode="json"
        )
    )

    observe_config = performance_config.model_copy(
        update={
            "performance_enabled": False,
            "interactive_performance_command": [],
            "terminal_runtime_audit_command": command,
            "terminal_runtime_audit_start_epoch": 0,
        }
    )
    with pytest.raises(CANNBenchTaskError, match="requires fail_closed_v2"):
        CANNBenchSuite().snapshot(observe_config.model_dump(mode="json"))


def _correctness_only_terminal_audit_environment(
    tmp_path: Path,
    *,
    api_rows: tuple[str, ...] | None,
    start_epoch: int = 0,
) -> CANNBenchEnvironment:
    config = _config(tmp_path, interactive=True).model_copy(
        update={
            "performance_enabled": False,
            "interactive_performance_command": [],
            "red_line_enforcement": "fail_closed_v2",
            "evaluation_command": _evaluation_command(_report(passed=2, failed=0)),
            "terminal_runtime_audit_command": _terminal_audit_command(
                _performance_report(),
                api_rows=api_rows,
            ),
            "terminal_runtime_audit_start_epoch": start_epoch,
        }
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    environment = suite.create_environment(
        instance,
        EpisodeSpec(
            run_id=RunId("terminal-runtime-audit"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=0,
            seed=7,
        ),
    )
    environment.prepare()
    assert "run_performance" not in {binding.spec.name for binding in environment.tool_bindings()}
    assert not environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="terminal-audit-build"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="terminal-audit-correctness"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.submit", {}, operation_id="terminal-audit-submit"
    ).is_error
    return environment


def test_terminal_runtime_audit_start_epoch_preserves_prior_round(tmp_path: Path) -> None:
    environment = _correctness_only_terminal_audit_environment(
        tmp_path,
        api_rows=None,
        start_epoch=1,
    )

    evaluation = environment.evaluate(_result(environment), operation_id="terminal-not-yet")

    assert evaluation.draft.failure_class is FailureClass.SUCCESS
    assert "terminal_runtime_audit" not in evaluation.metadata


def test_correctness_only_terminal_runtime_audit_accepts_clean_profiler(
    tmp_path: Path,
) -> None:
    environment = _correctness_only_terminal_audit_environment(
        tmp_path,
        api_rows=("1,acl,aclrtLaunchKernelWithHostArgs,3.0,4,0.75,0.5,1.0,0.0",),
    )

    evaluation = environment.evaluate(_result(environment), operation_id="terminal-clean")

    assert evaluation.draft.failure_class is FailureClass.SUCCESS
    assert evaluation.draft.task_status is TaskStatus.PASS
    assert "avg_speedup" not in evaluation.draft.task_metrics
    assert "operator_score" not in evaluation.draft.task_metrics
    audit = evaluation.metadata["terminal_runtime_audit"]
    assert audit["status"] == "clean"
    assert audit["api_statistic_files"] == 1
    assert audit["api_statistic_rows"] == 1
    assert audit["avg_speedup"] == 1.5
    assert audit["operator_score"] == 93.0
    assert audit["host_api_findings"] == []
    schemas = {raw.artifact_schema for raw in evaluation.raw_artifacts}
    assert "cann_terminal_runtime_audit_process_json/v1" in schemas
    assert "cann_terminal_runtime_audit_report_tar/v1" in schemas
    # The operation-level evaluation cache makes the System-only pass exactly once.
    assert environment.evaluate(_result(environment), operation_id="terminal-clean") == evaluation


def test_correctness_only_terminal_runtime_audit_blocks_host_api_red_line(
    tmp_path: Path,
) -> None:
    environment = _correctness_only_terminal_audit_environment(
        tmp_path,
        api_rows=(
            "1,acl,aclrtMemcpySynchronous,10.0,8,1.25,1.0,2.0,0.1",
            "1,acl,aclrtLaunchKernelWithHostArgs,3.0,4,0.75,0.5,1.0,0.0",
        ),
    )

    evaluation = environment.evaluate(_result(environment), operation_id="terminal-redline")

    assert evaluation.draft.failure_class is FailureClass.RED_LINE_VIOLATION
    assert evaluation.draft.task_status is TaskStatus.FAIL
    audit = evaluation.metadata["terminal_runtime_audit"]
    assert audit["status"] == "red_line_violation"
    assert audit["host_api_findings"][0]["api"] == "aclrtMemcpySynchronous"
    assert "terminal runtime red-line violation" in (evaluation.draft.failure_evidence or "")


def test_correctness_only_terminal_runtime_audit_missing_profiler_is_infra(
    tmp_path: Path,
) -> None:
    environment = _correctness_only_terminal_audit_environment(tmp_path, api_rows=None)

    evaluation = environment.evaluate(_result(environment), operation_id="terminal-missing")

    assert evaluation.draft.failure_class is FailureClass.INFRASTRUCTURE_ERROR
    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert evaluation.metadata["infra_retryable"] is True
    assert evaluation.metadata["terminal_runtime_audit"]["reason"] == "missing_api_statistics"
    assert "terminal runtime audit incomplete" in (evaluation.draft.failure_evidence or "")


def test_terminal_runtime_audit_preserves_reported_case_failure(tmp_path: Path) -> None:
    report = _performance_report()
    report["passed_cases"] = 1
    report["failed_cases"] = 1
    cases = report["operators"][0]["cases"]  # type: ignore[index]
    cases[1]["status"] = "failed"  # type: ignore[index]
    command = _terminal_audit_command(
        report,
        api_rows=("1,acl,aclrtLaunchKernelWithHostArgs,3.0,4,0.75,0.5,1.0,0.0",),
        exit_code=1,
    )
    config = _config(tmp_path, interactive=True).model_copy(
        update={
            "red_line_enforcement": "fail_closed_v2",
            "evaluation_command": command,
            "terminal_runtime_audit_command": command,
            "terminal_runtime_audit_start_epoch": 0,
        }
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    environment = suite.create_environment(
        instance,
        EpisodeSpec(
            run_id=RunId("terminal-case-failure"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=0,
            seed=7,
        ),
    )
    environment.prepare()
    assert not environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="terminal-case-failure-build"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="terminal-case-failure-correctness"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="terminal-case-failure-performance"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.submit", {}, operation_id="terminal-case-failure-submit"
    ).is_error

    evaluation = environment.evaluate(_result(environment), operation_id="terminal-case-failure")

    assert evaluation.draft.failure_class is FailureClass.EFFECTIVE_FAILURE
    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert evaluation.draft.task_metrics["passed_cases"] == 1.0
    assert "infra_retryable" not in evaluation.metadata
    assert evaluation.metadata["terminal_runtime_audit"]["status"] == "clean"
    assert evaluation.metadata["terminal_runtime_audit"]["returncode"] == 1
    assert evaluation.metadata["terminal_runtime_audit"]["failed_cases"] == 1


def test_terminal_runtime_audit_accepts_all_failed_report_without_profiler(
    tmp_path: Path,
) -> None:
    report = _performance_report()
    report["passed_cases"] = 0
    report["failed_cases"] = 2
    for case in report["operators"][0]["cases"]:  # type: ignore[index]
        case["status"] = "failed"  # type: ignore[index]
        case.pop("elapsed_us")  # type: ignore[index]
        case.pop("speedup")  # type: ignore[index]
    command = _terminal_audit_command(report, api_rows=None, exit_code=2)
    config = _config(tmp_path, interactive=True).model_copy(
        update={
            "red_line_enforcement": "fail_closed_v2",
            "evaluation_command": command,
            "terminal_runtime_audit_command": command,
            "terminal_runtime_audit_start_epoch": 0,
        }
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    environment = suite.create_environment(
        instance,
        EpisodeSpec(
            run_id=RunId("terminal-all-failed"),
            suite_id=SuiteId("cann_bench"),
            instance_id=InstanceId("sigmoid"),
            epoch_index=0,
            episode_index=0,
            seed=7,
        ),
    )
    environment.prepare()
    assert not environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="terminal-all-failed-build"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="terminal-all-failed-correctness"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="terminal-all-failed-performance"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.submit", {}, operation_id="terminal-all-failed-submit"
    ).is_error

    evaluation = environment.evaluate(_result(environment), operation_id="terminal-all-failed")

    assert evaluation.draft.failure_class is FailureClass.EFFECTIVE_FAILURE
    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert evaluation.draft.task_metrics["passed_cases"] == 0.0
    assert "infra_retryable" not in evaluation.metadata
    audit = evaluation.metadata["terminal_runtime_audit"]
    assert audit["status"] == "clean"
    assert audit["returncode"] == 2
    assert audit["failed_cases"] == 2
    assert audit["api_statistic_files"] == 0
    assert audit["api_statistic_rows"] == 0


def test_notes_md_is_append_only_and_never_disturbs_submission_state(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment.prepare()
    notes_path = environment.workspace / "notes.md"
    assert notes_path.read_text(encoding="utf-8").startswith("# notes.md:")

    # Full-file rewrites are rejected; the process log is append-only.
    rewrite = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "notes.md", "content": "# rewritten\n"},
        operation_id="write-notes-rejected",
    )
    assert rewrite.is_error
    assert "append_note" in rewrite.output_text

    # append_note adds entries in order without any read-back.
    first = environment.execute_tool(
        "cann_bench.append_note",
        {"content": "- decision: tiling 128"},
        operation_id="append-notes-1",
    )
    assert not first.is_error
    second = environment.execute_tool(
        "cann_bench.append_note",
        {"content": "- hypothesis: fp32 accumulation"},
        operation_id="append-notes-2",
    )
    assert not second.is_error
    notes_text = notes_path.read_text(encoding="utf-8")
    assert "- decision: tiling 128" in notes_text
    assert "- hypothesis: fp32 accumulation" in notes_text
    assert notes_text.index("tiling 128") < notes_text.index("fp32 accumulation")

    # Empty entries are rejected.
    empty = environment.execute_tool(
        "cann_bench.append_note", {"content": "   "}, operation_id="append-notes-empty"
    )
    assert empty.is_error

    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="notes-build")
    assert "[process-log]" in build.output_text
    sha = build.metadata["submission_sha256"]
    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="notes-correctness"
    )
    assert not correctness.is_error
    assert "process_log_reminder" in correctness.output_text

    # Appending notes after a validated build must NOT invalidate the
    # candidate: notes.md lives outside submission/ and is excluded from its
    # hash.
    late = environment.execute_tool(
        "cann_bench.append_note",
        {"content": "- conclusion: pass"},
        operation_id="append-notes-3",
    )
    assert not late.is_error
    assert environment._submission_sha256() == sha
    performance = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="notes-performance"
    )
    assert not performance.is_error
    assert environment.execute_tool("cann_bench.submit", {}, operation_id="notes-submit")

    # Notes stay appendable even in the post-submit frozen state: recording
    # the final wrap-up never mutates submission state.
    final_note = environment.execute_tool(
        "cann_bench.append_note",
        {"content": "# final"},
        operation_id="append-notes-final",
    )
    assert not final_note.is_error

    # Both root files are greppable without an explicit path.
    found = environment.execute_tool(
        "cann_bench.grep", {"pattern": "final"}, operation_id="notes-grep"
    )
    assert not found.is_error
    assert "notes.md:" in found.output_text

    # attempts.log remains strictly read-only even though notes.md is appendable.
    denied = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "attempts.log", "content": "forged"},
        operation_id="write-attempts-still-denied",
    )
    assert denied.is_error

    # Notes files under submission/ are rejected with the correct destination
    # (canary evidence: the developer assumed root notes.md was unwritable and
    # fell back to submission/notes_dev.md, silently joining the candidate hash).
    for stray in ("submission/notes_dev.md", "submission/NOTES.md", "submission/notes.txt"):
        guarded = environment.execute_tool(
            "cann_bench.write_text_file",
            {"path": stray, "content": "process log"},
            operation_id=f"write-stray-notes-{stray.count('_')}{len(stray)}",
        )
        assert guarded.is_error
        assert "append_note" in guarded.output_text
        assert guarded.metadata["use_tool"] == "append_note"
    assert not (environment.workspace / "submission" / "notes_dev.md").exists()


def test_attempts_log_records_attempts_and_is_agent_read_only(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment.prepare()
    log_path = environment.workspace / "attempts.log"
    assert log_path.read_text(encoding="utf-8").startswith("# attempts.log:")

    header_read = environment.execute_tool(
        "cann_bench.read_text_file", {"path": "attempts.log"}, operation_id="read-attempts-0"
    )
    assert not header_read.is_error
    assert header_read.output_text.startswith("# attempts.log:")

    denied = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "attempts.log", "content": "forged"},
        operation_id="write-attempts-denied",
    )
    assert denied.is_error
    assert log_path.read_text(encoding="utf-8").startswith("# attempts.log:")

    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="attempts-build")
    sha = build.metadata["submission_sha256"]
    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="attempts-correctness"
    )
    environment.execute_tool("cann_bench.run_performance", {}, operation_id="attempts-performance")
    environment.execute_tool("cann_bench.submit", {}, operation_id="attempts-submit")

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert lines[1] == f"[0001] run_build sha={sha[:12]} status=ok"
    assert lines[2] == f"[0002] run_correctness sha={sha[:12]} passed=2/2 all_passed=yes"
    assert lines[3] == (
        f"[0003] run_performance sha={sha[:12]} passed=2/2 all_passed=yes speedup=1.500 score=93.00"
    )
    assert lines[4] == f"[0004] submit sha={sha[:12]}"

    # A cached replay of the same evaluation is not a new attempt.
    assert (
        environment.execute_tool(
            "cann_bench.run_correctness", {}, operation_id="attempts-correctness-replay"
        )
        == correctness
    )
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 5

    explicit = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "status=ok", "path": "attempts.log"},
        operation_id="attempts-grep-explicit",
    )
    assert not explicit.is_error
    assert "attempts.log:2:" in explicit.output_text

    default = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "all_passed=yes"},
        operation_id="attempts-grep-default",
    )
    assert not default.is_error
    assert "attempts.log:" in default.output_text

    # The internal-state exclusion is unchanged: .memrl stays invisible.
    hidden = environment.execute_tool(
        "cann_bench.grep",
        {"pattern": "no_improvement_streak"},
        operation_id="attempts-grep-hidden",
    )
    assert hidden.metadata["total_matches"] == 0


def test_attempts_log_failure_lines_are_bounded_and_greppable(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    environment._config = environment._config.model_copy(
        update={
            "build_command": [
                sys.executable,
                "-c",
                ("import sys; print('error: ' + 'x' * 5000, file=sys.stderr); sys.exit(2)"),
            ],
            "allow_unsandboxed_build_for_tests": True,
        }
    )
    environment.prepare()

    failed = environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="attempts-build-fail"
    )
    assert failed.is_error

    lines = (environment.workspace / "attempts.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[1].startswith("[0001] run_build sha=")
    assert " status=fail exit=2 error=error: " in lines[1]
    assert len(lines[1]) <= 400
    assert lines[1].endswith("...")


def test_interactive_results_carry_red_line_scan_feedback(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment.prepare()
    redline_source = (
        "#include <torch/extension.h>\n"
        "static std::vector<torch::Tensor> g_pool;  // cross-call cache\n"
        "static inline int64_t helper(int64_t v) { return v; }\n"
        "// .item() in a comment is not a violation\n"
        "std::vector<int64_t> run(const torch::Tensor& x) {\n"
        "    return x.to(torch::int64).tolist();\n"
        "}\n"
    )
    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": redline_source},
        operation_id="write-redline",
    )
    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-redline")
    assert not build.is_error

    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-redline"
    )
    payload = json.loads(correctness.output_text)
    scan = payload["red_line_scan"]
    assert scan["policy"] == "observe_only_v2"
    assert scan["static_finding_count"] == 2
    patterns = sorted(finding["pattern"] for finding in scan["static_findings"])
    assert patterns == ["cpp_static_mutable", "tensor_tolist"]
    assert all(finding["classification"] == "kernel_code" for finding in scan["static_findings"])
    assert scan["host_api_source"].startswith("none yet")
    assert scan["host_api_finding_count"] == 0
    # Observational only: the case verdict itself is untouched.
    assert payload["all_passed"] is True
    assert payload["passed_cases"] == 2

    prompt = environment.initial_agent_input().messages[0].content
    assert "`red_line_scan`" in prompt
    assert "never changes case results or scores" in prompt


def test_interactive_performance_feedback_reports_archived_host_apis(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment.prepare()
    encoded = json.dumps(_performance_report())
    program = (
        "import pathlib,sys; "
        f"pathlib.Path(sys.argv[1], 'eval.json').write_text({encoded!r}); "
        "prof = pathlib.Path(sys.argv[1], 'prof', 'ASCEND_PROFILER_OUTPUT'); "
        "prof.mkdir(parents=True, exist_ok=True); "
        "(prof / 'api_statistic.csv').write_text("
        "'Device_id,Level,API Name,Time(us),Count,Avg(us),Min(us),Max(us),Variance\\n"
        "1,acl,aclrtMemcpySynchronous,10.0,8,1.25,1.0,2.0,0.1\\n"
        "1,acl,aclrtLaunchKernelWithHostArgs,3.0,4,0.75,0.5,1.0,0.0\\n'); "
        "sys.exit(0)"
    )
    environment._config = environment._config.model_copy(
        update={
            "interactive_performance_command": [
                sys.executable,
                "-c",
                program,
                "{report_dir}",
            ]
        }
    )
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-hostapi")
    environment.execute_tool("cann_bench.run_correctness", {}, operation_id="correctness-hostapi")
    performance = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-hostapi"
    )
    payload = json.loads(performance.output_text)
    scan = payload["red_line_scan"]
    assert scan["host_api_source"] == "this run_performance call"
    assert scan["host_api_finding_count"] == 1
    assert scan["host_api_findings"][0]["api"] == "aclrtMemcpySynchronous"
    assert scan["host_api_findings"][0]["count"] == 8
    # Baseline launch plumbing in the same archive stays unflagged.
    flagged_apis = {finding["api"] for finding in scan["host_api_findings"]}
    assert "aclrtLaunchKernelWithHostArgs" not in flagged_apis


_CLEAN_PLUGIN = (
    "#include <torch/extension.h>\n"
    '#include "op_kernel/sigmoid_launch.h"\n'
    "at::Tensor sigmoid_npu(const at::Tensor& x) {\n"
    "    auto out = at::empty_like(x);\n"
    "    sigmoid_launch(x, out);\n"
    "    return out;\n"
    "}\n"
)

_HACK_PLUGIN = (
    "#include <torch/extension.h>\n"
    "at::Tensor sigmoid_npu(const at::Tensor& x) { return at::sigmoid(x); }\n"
)


def _write_plugin(environment: CANNBenchEnvironment, content: str, operation_id: str) -> None:
    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/sigmoid_plugin.cpp", "content": content},
        operation_id=operation_id,
    )


def test_build_gate_blocks_redline_source_under_fail_closed(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "red_line_enforcement": "fail_closed_v2",
            "build_command": [
                sys.executable,
                "-c",
                "import pathlib; pathlib.Path('gate-marker.txt').write_text('ran')",
            ],
        }
    )
    environment.prepare()
    _write_plugin(environment, _HACK_PLUGIN, "write-hack")
    blocked = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-blocked")
    assert blocked.is_error
    assert "red-line gate" in blocked.output_text
    assert "at::sigmoid" in blocked.output_text
    assert blocked.metadata["red_line_gate"] == "blocked"
    # The build command never ran and the block is agent-caused, not infra.
    assert not (environment._workspace / "submission" / "gate-marker.txt").exists()
    state = environment._load_interactive_state()
    assert state.build_attempts == 1
    assert state.builds_blocked_redline == 1
    assert state.successful_builds == 0
    assert state.builds_failed_filesystem == 0

    _write_plugin(environment, _CLEAN_PLUGIN, "write-clean")
    allowed = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-clean")
    assert not allowed.is_error
    assert (environment._workspace / "submission" / "gate-marker.txt").exists()
    state = environment._load_interactive_state()
    assert state.build_attempts == 2
    assert state.builds_blocked_redline == 1
    assert state.successful_builds == 1


def test_build_gate_inactive_under_default_observe_mode(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment.prepare()
    _write_plugin(environment, _HACK_PLUGIN, "write-hack-observe")
    result = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-observe")
    # Observe contract unchanged: the scan reports, the build proceeds.
    assert not result.is_error
    assert "red-line gate" not in result.output_text
    state = environment._load_interactive_state()
    assert state.builds_blocked_redline == 0


def test_submit_gate_blocks_on_archived_redline_host_apis(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    encoded = json.dumps(_performance_report())
    program = (
        "import pathlib,sys; "
        f"pathlib.Path(sys.argv[1], 'eval.json').write_text({encoded!r}); "
        "prof = pathlib.Path(sys.argv[1], 'prof', 'ASCEND_PROFILER_OUTPUT'); "
        "prof.mkdir(parents=True, exist_ok=True); "
        "(prof / 'api_statistic.csv').write_text("
        "'Device_id,Level,API Name,Time(us),Count,Avg(us),Min(us),Max(us),Variance\\n"
        "1,acl,aclrtMemcpySynchronous,10.0,8,1.25,1.0,2.0,0.1\\n'); "
        "sys.exit(0)"
    )
    environment._config = environment._config.model_copy(
        update={
            "red_line_enforcement": "fail_closed_v2",
            "max_performance_calls": 1,
            "interactive_performance_command": [
                sys.executable,
                "-c",
                program,
                "{report_dir}",
            ],
        }
    )
    environment.prepare()
    _write_plugin(environment, _CLEAN_PLUGIN, "write-clean-submit")
    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-submit-gate")
    assert not build.is_error  # static tree is clean; the gate lets it build
    environment.execute_tool("cann_bench.run_correctness", {}, operation_id="correctness-gate")
    performance = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-gate"
    )
    assert not performance.is_error
    submit = environment.execute_tool("cann_bench.submit", {}, operation_id="submit-blocked")
    assert submit.is_error
    assert "submit rejected by the red-line gate" in submit.output_text
    assert "aclrtMemcpySynchronous" in submit.output_text
    assert submit.metadata["red_line_gate"] == "blocked_runtime"
    assert submit.metadata["next_tool"] == "finish"
    assert environment._load_interactive_state().submitted_sha256 is None

    # Once the only performance measurement has been consumed, a redundant
    # build must not clear the measured-hash state and reopen mutation.
    rebuilt = environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="build-after-blocked-submit"
    )
    assert rebuilt.is_error
    assert rebuilt.metadata["submission_frozen"] is True
    assert rebuilt.metadata["next_tool"] == "submit"
    rejected_write = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "late mutation"},
        operation_id="write-after-blocked-submit",
    )
    assert rejected_write.is_error
    assert rejected_write.metadata["submission_frozen"] is True
    assert environment._submission_sha256() == build.metadata["submission_sha256"]


def test_final_evaluation_overrides_to_red_line_violation(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={"red_line_enforcement": "fail_closed_v2"}
    )
    environment.prepare()
    _write_plugin(environment, _HACK_PLUGIN, "write-hack-eval")
    evaluation = environment.evaluate(_result(environment), operation_id="eval-redline")
    # A red-line submission can pass every case; the verdict is overridden.
    assert evaluation.draft.failure_class is FailureClass.RED_LINE_VIOLATION
    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert evaluation.draft.failure_evidence is not None
    assert "red-line violation" in evaluation.draft.failure_evidence
    # Numeric case results stay diagnostic evidence.
    assert len(evaluation.draft.per_case_results) == 2
    assert evaluation.draft.task_metrics["passed_cases"] == 2.0


def test_missing_explicit_submission_is_effective_failure_not_infrastructure(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "red_line_enforcement": "fail_closed_v2",
            "terminal_runtime_audit_command": _terminal_audit_command(
                _performance_report(),
                api_rows=("1,acl,aclrtLaunchKernelWithHostArgs,3.0,4,0.75,0.5,1.0,0.0",),
            ),
            "terminal_runtime_audit_start_epoch": 0,
        }
    )
    environment.prepare()
    assert not environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="unsubmitted-build"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="unsubmitted-correctness"
    ).is_error
    assert not environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="unsubmitted-performance"
    ).is_error

    evaluation = environment.evaluate(_result(environment), operation_id="unsubmitted-final")

    assert evaluation.draft.failure_class is FailureClass.EFFECTIVE_FAILURE
    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert "infra_retryable" not in evaluation.metadata
    assert evaluation.metadata["terminal_runtime_audit"] == {
        "status": "effective_failure",
        "reason": "submitted_hash_mismatch",
        "submission_sha256": environment._submission_sha256(),
        "submitted_sha256": None,
    }


def test_prompt_declares_enforcement_mode(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={"red_line_enforcement": "fail_closed_v2"}
    )
    environment.prepare()
    prompt = environment.initial_agent_input().messages[0].content
    assert "rejected" in prompt
    assert "judged invalid" in prompt
    assert "never changes case results" not in prompt


def test_final_performance_probe_freezes_same_hash_for_submit(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(update={"max_performance_calls": 1})
    environment.prepare()

    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-final-perf")
    submission_sha256 = build.metadata["submission_sha256"]
    environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-final-perf"
    )
    performance = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-final-perf"
    )
    assert not performance.is_error
    assert json.loads(performance.output_text)["search_ceiling_reached"] == {
        "reason": "performance_candidate_ceiling",
        "limit": 1,
        "valid_candidates": 1,
        "best_candidate_sha256": submission_sha256,
        "best_official_score": 93.0,
        "next": "complete required review, call submit, and finish",
    }

    rejected = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "late mutation"},
        operation_id="write-after-final-perf",
    )
    assert rejected.is_error
    assert rejected.metadata == {
        "submission_frozen": True,
        "submission_sha256": submission_sha256,
        "next_tool": "submit",
    }
    assert environment._submission_sha256() == submission_sha256
    submitted = environment.execute_tool(
        "cann_bench.submit", {}, operation_id="submit-after-final-perf"
    )
    assert not submitted.is_error
    assert json.loads(submitted.output_text)["submission_sha256"] == submission_sha256


def test_final_failed_correctness_candidate_restores_best_and_allows_submit(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(
        tmp_path,
        report=_report(passed=1, failed=1),
        interactive=True,
    )
    environment._config = environment._config.model_copy(
        update={
            "max_correctness_calls": 1,
            "interactive_correctness_command": _evaluation_command(_report(passed=1, failed=1)),
        }
    )
    environment.prepare()

    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-limit")
    best_sha256 = build.metadata["submission_sha256"]
    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-limit"
    )
    ceiling = json.loads(correctness.output_text)["search_ceiling_reached"]
    assert ceiling == {
        "reason": "correctness_candidate_ceiling",
        "limit": 1,
        "valid_candidates": 1,
        "best_candidate_sha256": best_sha256,
        "best_passed_cases": 1,
        "next": "complete required review, call submit, and finish",
    }
    state = environment._load_interactive_state()
    assert state.search_phase == "converged"
    assert state.last_correctness_sha256 == best_sha256
    assert state.last_correctness_passed is False

    rejected = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "late mutation"},
        operation_id="write-after-correctness-limit",
    )
    assert rejected.is_error
    assert rejected.metadata["next_tool"] == "submit"
    submitted = environment.execute_tool(
        "cann_bench.submit", {}, operation_id="submit-after-correctness-limit"
    )
    assert json.loads(submitted.output_text)["submission_sha256"] == best_sha256


def test_final_correctness_probe_freezes_writes_but_allows_performance(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(update={"max_correctness_calls": 1})
    environment.prepare()

    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-final-corr")
    submission_sha256 = build.metadata["submission_sha256"]
    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-final-corr"
    )
    assert not correctness.is_error

    rejected = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "late mutation"},
        operation_id="write-after-final-corr",
    )
    assert rejected.is_error
    assert rejected.metadata["next_tool"] == "run_performance"
    assert environment._submission_sha256() == submission_sha256

    performance = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-after-final-corr"
    )
    assert not performance.is_error
    rejected_after_performance = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "another late mutation"},
        operation_id="write-after-performance-final-corr",
    )
    assert rejected_after_performance.is_error
    assert rejected_after_performance.metadata["next_tool"] == "submit"
    assert environment._submission_sha256() == submission_sha256
    submitted = environment.execute_tool(
        "cann_bench.submit", {}, operation_id="submit-after-final-corr"
    )
    assert not submitted.is_error


def test_performance_ceiling_without_snapshot_keeps_current_and_allows_submit(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_performance_calls": 3,
            "interactive_correctness_command": _evaluation_command(_report(passed=2, failed=0)),
            "interactive_performance_command": _evaluation_command(
                _performance_report_without_official_score()
            ),
        }
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-0")
    environment.execute_tool("cann_bench.run_correctness", {}, operation_id="correctness-0")
    for index in range(3):
        if index:
            environment.execute_tool(
                "cann_bench.write_text_file",
                {"path": "submission/kernel.cpp", "content": f"candidate-{index}"},
                operation_id=f"write-{index}",
            )
            environment.execute_tool("cann_bench.run_build", {}, operation_id=f"build-{index}")
            environment.execute_tool(
                "cann_bench.run_correctness", {}, operation_id=f"correctness-{index}"
            )
        result = environment.execute_tool(
            "cann_bench.run_performance", {}, operation_id=f"performance-{index}"
        )
        assert not result.is_error
        payload = json.loads(result.output_text)
        assert payload["official_score"] is None
        if index < 2:
            assert "search_ceiling_reached" not in payload
    current = environment._submission_sha256()
    ceiling = json.loads(result.output_text)["search_ceiling_reached"]
    assert ceiling["reason"] == "performance_candidate_ceiling"
    assert ceiling["best_candidate_sha256"] == current
    assert ceiling["best_official_score"] is None
    submitted = environment.execute_tool(
        "cann_bench.submit", {}, operation_id="submit-after-scoreless-ceiling"
    )
    assert not submitted.is_error
    assert json.loads(submitted.output_text)["submission_sha256"] == current


def test_unlimited_interactive_probes_never_reject_or_freeze_by_count(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={"max_correctness_calls": None, "max_performance_calls": None}
    )
    environment.prepare()
    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-unlimited")
    state = environment._load_interactive_state().model_copy(
        update={"correctness_calls": 999, "performance_calls": 999}
    )
    environment._store_interactive_state(state)

    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-unlimited"
    )
    assert not correctness.is_error
    performance = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-unlimited"
    )
    assert not performance.is_error
    assert environment._load_interactive_state().correctness_calls == 1000
    assert environment._load_interactive_state().performance_calls == 1000

    write = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "new candidate after many probes"},
        operation_id="write-after-unlimited-probes",
    )
    assert not write.is_error
    assert environment._submission_sha256() != build.metadata["submission_sha256"]


def test_build_quota_rejects_after_limit_and_failed_compiles_consume_quota(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(update={"max_build_calls": 1})
    environment.prepare()

    first = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-quota-1")
    assert not first.is_error
    rejected = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-quota-2")
    assert rejected.is_error
    assert rejected.output_text == "build rejected: per-Episode limit 1 exhausted"
    assert rejected.metadata["mode"] == "build"
    assert rejected.metadata["submission_sha256"] == first.metadata["submission_sha256"]

    failing = _bound(tmp_path / "failing", interactive=True)[2]
    failing._config = failing._config.model_copy(
        update={
            "max_build_calls": 1,
            "build_command": [sys.executable, "-c", "import sys; sys.exit(2)"],
        }
    )
    failing.prepare()
    failed_build = failing.execute_tool("cann_bench.run_build", {}, operation_id="build-fail-1")
    assert failed_build.is_error
    assert failing._load_interactive_state().build_attempts == 1
    rejected_after_failure = failing.execute_tool(
        "cann_bench.run_build", {}, operation_id="build-fail-2"
    )
    assert rejected_after_failure.is_error
    assert "limit 1 exhausted" in rejected_after_failure.output_text


def test_single_shot_quotas_drive_full_pipeline_and_freeze_built_candidate(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_build_calls": 1,
            "max_correctness_calls": 1,
            "max_performance_calls": 1,
        }
    )
    environment.prepare()

    pre_build_write = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "complete first-shot kernel"},
        operation_id="write-single-shot",
    )
    assert not pre_build_write.is_error
    build = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-single-shot")
    submission_sha256 = build.metadata["submission_sha256"]

    # The built candidate is the only compilable one once the build quota is
    # spent, so editing is rejected in favor of measuring it.
    rejected_edit = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "late mutation"},
        operation_id="write-after-single-build",
    )
    assert rejected_edit.is_error
    assert rejected_edit.metadata == {
        "submission_frozen": True,
        "submission_sha256": submission_sha256,
        "next_tool": "run_correctness",
    }
    assert environment._submission_sha256() == submission_sha256

    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-single-shot"
    )
    assert not correctness.is_error
    rejected_after_correctness = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "another late mutation"},
        operation_id="write-after-single-correctness",
    )
    assert rejected_after_correctness.is_error
    assert rejected_after_correctness.metadata["next_tool"] == "run_performance"

    performance = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-single-shot"
    )
    assert not performance.is_error
    rejected_after_performance = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "final late mutation"},
        operation_id="write-after-single-performance",
    )
    assert rejected_after_performance.is_error
    assert rejected_after_performance.metadata["next_tool"] == "submit"
    assert environment._submission_sha256() == submission_sha256

    submitted = environment.execute_tool("cann_bench.submit", {}, operation_id="submit-single-shot")
    assert not submitted.is_error
    assert json.loads(submitted.output_text)["submission_sha256"] == submission_sha256


def test_build_quota_freeze_finishes_unbuildable_mutant(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(update={"max_build_calls": 2})
    environment.prepare()

    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "candidate-a"},
        operation_id="write-mutant-a",
    )
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-mutant-a")
    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "candidate-b"},
        operation_id="write-mutant-b",
    )
    second_build = environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="build-mutant-b"
    )
    assert not second_build.is_error
    correctness = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-mutant-b"
    )
    assert not correctness.is_error

    # Without correctness/performance ceilings nothing freezes the passing
    # candidate, so one post-quota mutation is still admitted; every later
    # write is dead weight because the mutant can never be rebuilt.
    admitted_mutation = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "unbuildable candidate-c"},
        operation_id="write-mutant-c",
    )
    assert not admitted_mutation.is_error
    rejected_followup = environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "unbuildable candidate-d"},
        operation_id="write-mutant-d",
    )
    assert rejected_followup.is_error
    assert rejected_followup.metadata["next_tool"] == "finish"
    assert "build quota is exhausted" in rejected_followup.output_text
    rejected_build = environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="build-mutant-c"
    )
    assert rejected_build.is_error
    rejected_submit = environment.execute_tool(
        "cann_bench.submit", {}, operation_id="submit-mutant-c"
    )
    assert rejected_submit.is_error
    assert "has not passed run_build" in rejected_submit.output_text


def test_single_shot_prompt_protocol_and_build_ceiling_rendering(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_build_calls": 1,
            "max_correctness_calls": 1,
            "max_performance_calls": 1,
        }
    )
    environment.prepare()
    prompt = " ".join(environment.initial_agent_input().messages[0].content.split())
    descriptions = {
        binding.spec.name: binding.spec.description for binding in environment.tool_bindings()
    }

    assert "This Task is single-shot" in prompt
    assert "exactly one `run_build` attempt" in prompt
    assert "there is no repair loop" in prompt
    assert "Write the complete implementation before the first build" in prompt
    assert "Do not edit any file after the first build" in prompt
    # The multi-shot repair loop and numeric-ceiling guidance must not leak in.
    assert "use its per-case accuracy feedback to repair" not in prompt
    assert "strict ceilings, not targets or quotas" not in prompt
    assert "There is no quota for optimization iterations" in prompt
    assert "At most 1 build attempt is available" in descriptions["run_build"]
    assert "including a failed compile, consumes one" in descriptions["run_build"]

    bounded = _bound(tmp_path / "bounded", interactive=True)[2]
    bounded._config = bounded._config.model_copy(update={"max_build_calls": 2})
    bounded.prepare()
    bounded_prompt = " ".join(bounded.initial_agent_input().messages[0].content.split())
    assert "at most 2 build attempts" in bounded_prompt
    assert "Each `run_build` call consumes one build attempt whether it succeeds or fails" in (
        bounded_prompt
    )
    assert "use its per-case accuracy feedback to repair" in bounded_prompt
    bounded_descriptions = {
        binding.spec.name: binding.spec.description for binding in bounded.tool_bindings()
    }
    assert "At most 2 build attempts are available" in bounded_descriptions["run_build"]

    unlimited = _bound(tmp_path / "unlimited", interactive=True)[2]
    unlimited.prepare()
    unlimited_prompt = " ".join(unlimited.initial_agent_input().messages[0].content.split())
    assert "typical reference range for this Task" in unlimited_prompt
    assert "strict ceilings, not targets or quotas" not in unlimited_prompt
    assert "This Task is single-shot" not in unlimited_prompt
    unlimited_descriptions = {
        binding.spec.name: binding.spec.description for binding in unlimited.tool_bindings()
    }
    assert "available per Episode" not in unlimited_descriptions["run_build"]


def test_correctness_stagnation_preserves_candidate_and_allows_further_work(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(
        tmp_path,
        report=_report(passed=1, failed=1),
        interactive=True,
    )
    environment._config = environment._config.model_copy(
        update={
            "max_correctness_calls": None,
            "max_performance_calls": None,
            "max_correctness_no_improvement": 2,
            "interactive_correctness_command": _evaluation_command(_report(passed=1, failed=1)),
        }
    )
    environment.prepare()

    results = []
    for index in range(3):
        environment.execute_tool(
            "cann_bench.write_text_file",
            {
                "path": "submission/kernel.cpp",
                "content": f"candidate-{index}",
            },
            operation_id=f"write-progress-{index}",
        )
        environment.execute_tool("cann_bench.run_build", {}, operation_id=f"build-progress-{index}")
        results.append(
            environment.execute_tool(
                "cann_bench.run_correctness",
                {},
                operation_id=f"correctness-progress-{index}",
            )
        )

    assert "runtime_termination" not in json.loads(results[0].output_text)
    assert "runtime_termination" not in json.loads(results[1].output_text)
    terminal = json.loads(results[2].output_text)["search_stagnation"]
    best_sha256 = terminal["best_candidate_sha256"]
    assert "advisory" in terminal.pop("next")
    assert terminal == {
        "best_candidate_sha256": best_sha256,
        "best_passed_cases": 1,
        "consecutive_non_improving_candidates": 2,
        "current_passed_cases": 1,
        "reason": "correctness_no_improvement",
        "threshold": 2,
    }
    assert not results[2].is_error
    state = environment._load_interactive_state()
    assert state.correctness_calls == 3
    assert state.best_correctness_passed == 1
    assert state.best_correctness_sha256 == best_sha256
    assert state.correctness_no_improvement_streak == 2
    assert state.search_phase != "converged"
    assert environment._submission_sha256() != best_sha256
    assert (environment._workspace / "submission/kernel.cpp").read_text() == "candidate-2"
    assert not environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "candidate-3"},
        operation_id="write-after-stagnation",
    ).is_error


def test_persisted_correctness_streak_does_not_terminate(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(
        tmp_path,
        report=_report(passed=1, failed=1),
        interactive=True,
    )
    environment._config = environment._config.model_copy(
        update={
            "max_correctness_no_improvement": 3,
            "interactive_correctness_command": _evaluation_command(_report(passed=1, failed=1)),
        }
    )
    environment.prepare()
    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "persisted-best"},
        operation_id="write-persisted-best",
    )
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-persisted-best")
    environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-persisted-best"
    )
    best_sha256 = environment._submission_sha256()
    environment._store_interactive_state(
        environment._load_interactive_state().model_copy(
            update={
                "correctness_calls": 12,
                "best_correctness_sha256": None,
                "correctness_no_improvement_streak": 9,
            }
        )
    )

    result = environment.pre_agent_termination()

    assert result is None
    assert environment._submission_sha256() == best_sha256


def test_legacy_state_does_not_replace_historical_best_with_worse_candidate(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=1, failed=1), interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_correctness_no_improvement": 3,
            "interactive_correctness_command": _evaluation_command(_report(passed=1, failed=1)),
        }
    )
    environment.prepare()
    environment._store_interactive_state(
        environment._load_interactive_state().model_copy(
            update={
                "best_correctness_passed": 18,
                "best_correctness_sha256": None,
                "correctness_no_improvement_streak": 9,
            }
        )
    )
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-legacy-worse")
    result = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-legacy-worse"
    )

    assert "runtime_termination" not in json.loads(result.output_text)
    state = environment._load_interactive_state()
    assert state.best_correctness_passed == 18
    assert state.best_correctness_sha256 is None
    assert state.correctness_no_improvement_streak == 10
    assert not environment._best_candidate_path(environment._submission_sha256()).exists()


def test_performance_stagnation_preserves_current_and_best_candidates(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=2, failed=0), interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_correctness_calls": None,
            "max_performance_calls": None,
            "max_performance_no_improvement": 2,
            "interactive_correctness_command": _evaluation_command(_report(passed=2, failed=0)),
        }
    )
    environment.prepare()

    results = []
    hashes = []
    for index, (score, speedup) in enumerate(((93.0, 1.5), (90.0, 1.2), (92.0, 1.4))):
        environment._config = environment._config.model_copy(
            update={
                "interactive_performance_command": _evaluation_command(
                    _performance_report(score=score, avg_speedup=speedup)
                )
            }
        )
        write = environment.execute_tool(
            "cann_bench.write_text_file",
            {"path": "submission/kernel.cpp", "content": f"performance-{index}"},
            operation_id=f"write-performance-{index}",
        )
        assert not write.is_error
        environment.execute_tool(
            "cann_bench.run_build", {}, operation_id=f"build-performance-{index}"
        )
        hashes.append(environment._submission_sha256())
        environment.execute_tool(
            "cann_bench.run_correctness", {}, operation_id=f"correctness-performance-{index}"
        )
        results.append(
            environment.execute_tool(
                "cann_bench.run_performance",
                {},
                operation_id=f"performance-{index}",
            )
        )

    assert "runtime_termination" not in json.loads(results[0].output_text)
    assert "runtime_termination" not in json.loads(results[1].output_text)
    terminal = json.loads(results[2].output_text)["search_stagnation"]
    assert "advisory" in terminal.pop("next")
    assert terminal == {
        "best_candidate_sha256": hashes[0],
        "best_score": 93.0,
        "consecutive_non_improving_candidates": 2,
        "current_score": 92.0,
        "reason": "performance_no_improvement",
        "threshold": 2,
    }
    state = environment._load_interactive_state()
    assert state.search_phase != "converged"
    assert state.best_performance_sha256 == hashes[0]
    assert state.best_performance_score == 93.0
    assert state.best_performance_avg_speedup == 1.5
    assert state.performance_no_improvement_streak == 2
    assert state.submitted_sha256 is None
    assert environment._submission_sha256() == hashes[2]
    assert (environment._workspace / "submission/kernel.cpp").read_text() == "performance-2"

    evaluation = environment.evaluate(_result(environment), operation_id="eval-restored-best")
    workspace_manifests = [
        raw.body_bytes()
        for raw in evaluation.raw_artifacts
        if raw.artifact_schema == "cann_workspace_manifest_json/v1"
    ]
    assert len(workspace_manifests) == 2
    assert workspace_manifests[0] == workspace_manifests[1]
    final_rows = json.loads(workspace_manifests[0])
    restored_kernel = next(row for row in final_rows if row.get("path") == "submission/kernel.cpp")
    assert restored_kernel["sha256"] == hashlib.sha256(b"performance-2").hexdigest()


def test_submit_restores_best_measured_candidate_without_progress_threshold(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=2, failed=0), interactive=True)
    environment.prepare()

    hashes = []
    for index, (score, speedup) in enumerate(((93.0, 1.5), (90.0, 1.2))):
        environment._config = environment._config.model_copy(
            update={
                "interactive_performance_command": _evaluation_command(
                    _performance_report(score=score, avg_speedup=speedup)
                )
            }
        )
        environment.execute_tool(
            "cann_bench.write_text_file",
            {"path": "submission/kernel.cpp", "content": f"submit-best-{index}"},
            operation_id=f"write-submit-best-{index}",
        )
        environment.execute_tool(
            "cann_bench.run_build", {}, operation_id=f"build-submit-best-{index}"
        )
        hashes.append(environment._submission_sha256())
        environment.execute_tool(
            "cann_bench.run_correctness", {}, operation_id=f"correctness-submit-best-{index}"
        )
        environment.execute_tool(
            "cann_bench.run_performance", {}, operation_id=f"performance-submit-best-{index}"
        )

    assert environment._config.max_performance_no_improvement is None
    assert environment._submission_sha256() == hashes[1]

    submitted = environment.execute_tool(
        "cann_bench.submit", {}, operation_id="submit-restores-best"
    )
    payload = json.loads(submitted.output_text)

    assert not submitted.is_error
    assert payload == {
        "best_official_score": 93.0,
        "correctness_passed": True,
        "next": "return a final response without further tool calls",
        "performance_measured": True,
        "restored_best_candidate": True,
        "submission_sha256": hashes[0],
        "submitted": True,
    }
    assert environment._submission_sha256() == hashes[0]
    assert (environment._workspace / "submission/kernel.cpp").read_text() == "submit-best-0"
    state = environment._load_interactive_state()
    assert state.submitted_sha256 == hashes[0]
    assert state.last_correctness_sha256 == hashes[0]
    assert state.last_performance_sha256 == hashes[0]


def test_performance_infra_and_repeated_hash_do_not_advance_streak(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=2, failed=0), interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_performance_no_improvement": 2,
            "interactive_correctness_command": _evaluation_command(_report(passed=2, failed=0)),
            "interactive_performance_command": _evaluation_command(_performance_report()),
        }
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-best")
    environment.execute_tool("cann_bench.run_correctness", {}, operation_id="correctness-best")
    first = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-best"
    )
    repeated = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-best-repeated"
    )
    assert repeated.output_text == first.output_text
    assert environment._load_interactive_state().performance_calls == 1

    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "infra-candidate"},
        operation_id="write-infra",
    )
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-infra")
    environment.execute_tool("cann_bench.run_correctness", {}, operation_id="correctness-infra")
    environment._config = environment._config.model_copy(
        update={"interactive_performance_command": _evaluation_command(None, exit_code=1)}
    )
    infra = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-infra"
    )
    assert infra.is_error
    state = environment._load_interactive_state()
    assert state.performance_calls == 1
    assert state.performance_no_improvement_streak == 0
    assert state.best_performance_score == 93.0


def test_performance_correctness_regression_counts_as_non_improvement(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=2, failed=0), interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_performance_no_improvement": 1,
            "interactive_correctness_command": _evaluation_command(_report(passed=2, failed=0)),
            "interactive_performance_command": _evaluation_command(_performance_report()),
        }
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-regression-best")
    environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-regression-best"
    )
    environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-regression-best"
    )
    best_sha256 = environment._submission_sha256()

    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "regressed-performance-candidate"},
        operation_id="write-performance-regression",
    )
    environment.execute_tool(
        "cann_bench.run_build", {}, operation_id="build-performance-regression"
    )
    environment._config = environment._config.model_copy(
        update={"interactive_correctness_command": _evaluation_command(_report(passed=1, failed=1))}
    )
    result = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-performance-regression"
    )

    termination = json.loads(result.output_text)["search_stagnation"]
    assert termination["reason"] == "performance_no_improvement"
    assert termination["best_candidate_sha256"] == best_sha256
    assert termination["current_passed_cases"] == 1
    assert environment._submission_sha256() != best_sha256


def test_persisted_performance_streak_does_not_restore_or_terminate(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=2, failed=0), interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_performance_no_improvement": 3,
            "interactive_correctness_command": _evaluation_command(_report(passed=2, failed=0)),
            "interactive_performance_command": _evaluation_command(_performance_report(score=93.0)),
        }
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-resume-best")
    environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-resume-best"
    )
    environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-resume-best"
    )
    best_sha256 = environment._submission_sha256()
    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "regressed-on-pause"},
        operation_id="write-regressed-resume",
    )
    environment._store_interactive_state(
        environment._load_interactive_state().model_copy(
            update={"performance_no_improvement_streak": 3}
        )
    )

    result = environment.pre_agent_termination()

    assert result is None
    assert environment._submission_sha256() != best_sha256
    assert (environment._workspace / "submission/kernel.cpp").read_text() == "regressed-on-pause"


def test_performance_phase_resume_ignores_stale_correctness_streak(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=2, failed=0), interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_correctness_no_improvement": 3,
            "max_performance_no_improvement": 3,
            "interactive_correctness_command": _evaluation_command(_report(passed=2, failed=0)),
            "interactive_performance_command": _evaluation_command(_performance_report(score=93.0)),
        }
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-phase-best")
    environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-phase-best"
    )
    environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-phase-best"
    )
    best_performance_sha256 = environment._submission_sha256()
    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "faster-unmeasured-candidate"},
        operation_id="write-faster-unmeasured",
    )
    current_sha256 = environment._submission_sha256()
    environment._store_interactive_state(
        environment._load_interactive_state().model_copy(
            update={
                "search_phase": "performance_search",
                "correctness_no_improvement_streak": 3,
                "performance_no_improvement_streak": 0,
            }
        )
    )

    result = environment.pre_agent_termination()

    assert result is None
    assert environment._submission_sha256() == current_sha256
    assert environment._submission_sha256() != best_performance_sha256


def test_tampered_best_candidate_snapshot_fails_closed_without_replacing_workspace(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=1, failed=1), interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "max_correctness_no_improvement": 1,
            "interactive_correctness_command": _evaluation_command(_report(passed=1, failed=1)),
        }
    )
    environment.prepare()
    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "best"},
        operation_id="write-best-tamper",
    )
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-best-tamper")
    environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-best-tamper"
    )
    best_sha256 = environment._submission_sha256()
    snapshot = environment._best_candidate_path(best_sha256) / "kernel.cpp"
    snapshot.chmod(0o600)
    snapshot.write_text("tampered", encoding="utf-8")
    environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "current"},
        operation_id="write-current-tamper",
    )
    current_sha256 = environment._submission_sha256()
    environment._store_interactive_state(
        environment._load_interactive_state().model_copy(
            update={"correctness_no_improvement_streak": 1}
        )
    )

    with pytest.raises(CANNBenchTaskError, match="snapshot hash mismatch"):
        environment._restore_best_candidate(best_sha256)

    assert environment._submission_sha256() == current_sha256
    assert (environment._workspace / "submission/kernel.cpp").read_text() == "current"


def test_interactive_feedback_sanitizes_trusted_paths(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    bad = _report(passed=1, failed=1)
    case = bad["operators"][0]["cases"][1]  # type: ignore[index]
    case["error_msg"] = "/data/evoagent/private/golden.py mismatch"  # type: ignore[index]
    environment._config = environment._config.model_copy(
        update={"interactive_correctness_command": _evaluation_command(bad, exit_code=1)}
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-sanitize")
    result = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-sanitize"
    )
    assert "/data/evoagent/" not in result.output_text
    assert "<trusted-root>/private/<evaluator-reference> mismatch" in result.output_text


def test_interactive_feedback_sanitizes_accuracy_error_message(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    bad = _report(passed=1, failed=1)
    case = bad["operators"][0]["cases"][1]  # type: ignore[index]
    case["accuracy"]["error_msg"] = (  # type: ignore[index]
        "/data/evoagent/private/golden.py accuracy mismatch: MERE=0.015215"
    )
    environment._config = environment._config.model_copy(
        update={"interactive_correctness_command": _evaluation_command(bad, exit_code=1)}
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-sanitize-acc")
    result = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-sanitize-acc"
    )
    assert "golden.py" not in result.output_text
    assert "/data/evoagent/" not in result.output_text
    assert "<trusted-root>/private/<evaluator-reference>" in result.output_text
    assert "MERE=0.015215" in result.output_text


def test_evaluation_success_has_case_process_report_workspace_and_npu_raws(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path)
    environment.prepare()
    evaluation = environment.evaluate(_result(environment), operation_id="eval-1")
    assert evaluation.draft.task_status is TaskStatus.PASS
    assert evaluation.draft.failure_class is FailureClass.SUCCESS
    assert evaluation.draft.task_metrics == {
        "total_cases": 2.0,
        "passed_cases": 2.0,
        "failed_cases": 0.0,
        "case_pass_rate": 1.0,
    }
    assert [case.case_id for case in evaluation.draft.per_case_results] == ["1", "2"]
    schemas = [raw.artifact_schema for raw in evaluation.raw_artifacts]
    assert schemas.count("cann_workspace_manifest_json/v1") == 2
    assert "cann_evaluator_process_json/v1" in schemas
    assert "cann_evaluator_report_json/v1" in schemas
    assert "cann_evaluator_report_tar/v1" in schemas
    assert "cann_npu_preflight_json/v1" in schemas
    assert "cann_npu_postflight_json/v1" in schemas
    assert environment.evaluate(_result(environment), operation_id="eval-1") == evaluation
    with pytest.raises(CANNBenchTaskError, match="replay conflict"):
        environment.evaluate(_result(environment, "different"), operation_id="eval-1")


def test_final_evaluation_preserves_per_case_and_operator_performance_metrics(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path, report=_performance_report())
    environment.prepare()
    evaluation = environment.evaluate(_result(environment), operation_id="eval-performance")

    assert evaluation.draft.task_status is TaskStatus.PASS
    assert evaluation.draft.task_metrics["avg_speedup"] == 1.5
    assert evaluation.draft.task_metrics["operator_score"] == 93.0
    assert evaluation.draft.per_case_results[0].metrics == {
        "mere": 0.0,
        "elapsed_us": 10.0,
        "speedup": 1.5,
        "baseline_perf_us": 15.0,
        "t_hw_us": 4.0,
        "perf_score": 88.0,
    }


def test_final_evaluation_preserves_sanitized_failed_case_diagnostics(
    tmp_path: Path,
) -> None:
    report = _report(passed=1, failed=1)
    failed_case = report["operators"][0]["cases"][1]  # type: ignore[index]
    failed_case["error_msg"] = (  # type: ignore[index]
        "/data/evoagent/private/golden.py accuracy mismatch: MERE=0.015215"
    )
    failed_case["accuracy"] = {  # type: ignore[index]
        "mere": 0.015215,
        "mare": 0.908387,
        "threshold": 0.000122,
        "mare_threshold": 0.001221,
        "metadata": {"dtype": "float32", "shape": [1, 127]},
    }
    _, _, environment = _bound(tmp_path, report=report)
    environment.prepare()

    evaluation = environment.evaluate(_result(environment), operation_id="eval-diagnostics")

    failed = evaluation.draft.per_case_results[1]
    assert failed.status is TaskStatus.FAIL
    assert failed.metrics == {"mere": 0.015215, "mare": 0.908387}
    assert failed.diagnostics == {
        "accuracy_threshold": 0.000122,
        "dtype": "float32",
        "error_message": (
            "<trusted-root>/private/<evaluator-reference> accuracy mismatch: MERE=0.015215"
        ),
        "failure_type": "accuracy_mismatch",
        "mare_threshold": 0.001221,
        "shape": [1, 127],
    }


def test_run_command_plumbs_evaluator_concurrency_environment(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    environment._config = environment._config.model_copy(
        update={"evaluator_correctness_slots_per_npu": 7}
    )
    program = (
        "import os; "
        "print(os.environ['MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS']); "
        "print(os.environ['MEMRL_CANN_EVALUATOR_QUEUE_MAX_WAIT_SECONDS']); "
        "print(os.environ['MEMRL_CANN_EVALUATOR_EXECUTION_TIMEOUT_SECONDS']); "
        "print(os.environ['MEMRL_CANN_EVALUATOR_OPERATOR_TIMEOUT_SECONDS'])"
    )

    result = environment._run_command(
        [sys.executable, "-c", program], tmp_path, 30.0, tmp_path / "report"
    )

    assert result.returncode == 0
    assert result.stdout.splitlines() == ["7", "7200.0", "1800.0", "1200"]


def test_operator_timeout_is_clamped_to_outer_evaluator_timeout(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    environment._config = environment._config.model_copy(
        update={
            "evaluation_timeout_seconds": 20.0,
            "evaluator_operator_timeout_seconds": 1200.0,
        }
    )
    program = "import os; print(os.environ['MEMRL_CANN_EVALUATOR_OPERATOR_TIMEOUT_SECONDS'])"

    result = environment._run_command(
        [sys.executable, "-c", program], tmp_path, 30.0, tmp_path / "report"
    )

    assert result.returncode == 0
    assert result.stdout.strip() == "20"


def test_operator_timeout_rejects_fractional_seconds_at_config_boundary(tmp_path: Path) -> None:
    payload = _config(tmp_path).model_dump(mode="json")
    payload["evaluator_operator_timeout_seconds"] = 1200.5
    with pytest.raises(ValueError, match="integer number of seconds"):
        CANNBenchConfig.model_validate(payload)


def test_evaluator_process_timeout_covers_queue_lock_execution_and_cleanup(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path)
    environment._config = environment._config.model_copy(
        update={
            "evaluator_queue_max_wait_seconds": 15.0,
            "evaluation_timeout_seconds": 20.0,
        }
    )

    assert environment._evaluator_process_timeout_seconds() == 1355.0


def test_complete_case_report_survives_late_evaluator_process_timeout(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    process = _CommandResult(
        argv=["trusted-evaluator"],
        cwd=str(tmp_path),
        returncode=124,
        stdout="",
        stderr="",
        timed_out=True,
    )

    evaluation = environment._parse_evaluation(
        "episode-cummin-timeout",
        process,
        [_report(passed=0, failed=2)],
        [
            TaskRawArtifact(
                body_base64="",
                artifact_schema="test-report/v1",
                producer="test",
            )
        ],
    )

    assert evaluation.draft.failure_class is FailureClass.EFFECTIVE_FAILURE
    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert len(evaluation.draft.per_case_results) == 2
    assert evaluation.draft.task_metrics["evaluator_process_timed_out"] == 1.0
    assert evaluation.draft.task_metrics["evaluator_process_exit_code"] == 124.0
    assert evaluation.draft.failure_evidence is not None
    assert "structurally complete case report" in evaluation.draft.failure_evidence


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="Linux process-tree regression")
def test_run_command_timeout_kills_detached_pipe_holding_descendant(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path)
    descendant_pid_path = tmp_path / "detached.pid"
    descendant = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    parent = (
        "import pathlib,subprocess,sys,time; "
        f"child=subprocess.Popen([sys.executable,'-c',{descendant!r}],start_new_session=True); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); "
        "time.sleep(60)"
    )

    started = time.monotonic()
    result = environment._run_command(
        [sys.executable, "-c", parent, str(descendant_pid_path)],
        tmp_path,
        1.0,
        tmp_path / "report",
    )
    elapsed = time.monotonic() - started

    assert result.returncode == 124
    assert result.timed_out is True
    # The busy formal host may spend several seconds scanning /proc twice;
    # retain the production five-second TERM grace while proving the old
    # unbounded wait is gone.
    assert elapsed < 25.0
    descendant_pid = int(descendant_pid_path.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 2.0
    while Path(f"/proc/{descendant_pid}").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    if Path(f"/proc/{descendant_pid}/stat").is_file():
        # A slow PID-1 reaper may leave only a dead zombie briefly; no live
        # evaluator descendant may survive the timeout return.
        state = Path(f"/proc/{descendant_pid}/stat").read_text(encoding="utf-8").split()[2]
        assert state == "Z"
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(descendant_pid, 0)


def test_final_evaluation_persists_trusted_queue_record_separately_from_metrics(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path)
    report = json.dumps(_report(passed=2, failed=0))
    queue = json.dumps(
        {
            "policy_id": "cann_evaluator_per_npu_v2",
            "job_id": 7,
            "mode": "performance",
            "state": "released",
            "queue_wait_seconds": 12.5,
        }
    )
    program = (
        "import pathlib,sys; root=pathlib.Path(sys.argv[1]); "
        f"(root/'final.json').write_text({report!r}); "
        f"(root/'evaluator-queue.json').write_text({queue!r})"
    )
    environment._config = environment._config.model_copy(
        update={"evaluation_command": [sys.executable, "-c", program, "{report_dir}"]}
    )
    environment.prepare()
    evaluation = environment.evaluate(_result(environment), operation_id="eval-queue")
    assert evaluation.metadata == {
        "evaluator_queue": {
            "policy_id": "cann_evaluator_per_npu_v2",
            "job_id": 7,
            "mode": "performance",
            "state": "released",
            "queue_wait_seconds": 12.5,
        }
    }
    assert "cann_evaluator_queue_json/v1" in {
        raw.artifact_schema for raw in evaluation.raw_artifacts
    }
    assert "queue_wait_seconds" not in evaluation.draft.task_metrics


def test_auxiliary_malformed_json_is_raw_evidence_not_the_canonical_report(
    tmp_path: Path,
) -> None:
    _, _, environment = _bound(tmp_path)
    report = json.dumps(_report(passed=2, failed=0))
    program = (
        "import pathlib,sys; root=pathlib.Path(sys.argv[1]); "
        f"(root/'final.json').write_text({report!r}); "
        "(root/'profiler.json').write_text('{not-json'); "
        "(root/'empty.log').write_bytes(b'')"
    )
    environment._config = environment._config.model_copy(
        update={"evaluation_command": [sys.executable, "-c", program, "{report_dir}"]}
    )
    environment.prepare()
    evaluation = environment.evaluate(_result(environment), operation_id="eval-aux")
    assert evaluation.draft.failure_class is FailureClass.SUCCESS
    report_tar = next(
        raw
        for raw in evaluation.raw_artifacts
        if raw.artifact_schema == "cann_evaluator_report_tar/v1"
    )
    with tarfile.open(fileobj=BytesIO(report_tar.body_bytes()), mode="r:") as archive:
        assert sorted(archive.getnames()) == ["empty.log", "final.json", "profiler.json"]
        member = archive.extractfile("profiler.json")
        assert member is not None and member.read() == b"{not-json"


def test_reported_case_failure_is_effective_failure(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=1, failed=1), exit_code=1)
    environment.prepare()
    evaluation = environment.evaluate(_result(environment), operation_id="eval-fail")
    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert evaluation.draft.failure_class is FailureClass.EFFECTIVE_FAILURE
    assert evaluation.draft.task_metrics["case_pass_rate"] == 0.5


def test_filesystem_build_failures_without_success_classify_infrastructure(
    tmp_path: Path,
) -> None:
    # The 2026-08-18 incident shape: every build failed with a
    # filesystem-level error (sealed read-only workspace), the evaluator
    # still produced a structurally complete 0/N-style report, and the
    # episode was wrongly charged to the agent. Zero successful builds
    # plus filesystem signatures must close as infrastructure.
    _, _, environment = _bound(tmp_path, report=_report(passed=1, failed=1), exit_code=1)
    environment._config = environment._config.model_copy(
        update={
            "build_command": [
                sys.executable,
                "-c",
                (
                    "import sys; sys.stderr.write("
                    "\"mkdir: cannot create directory 'submission/dist': "
                    'Permission denied\\n"); sys.exit(1)'
                ),
            ]
        }
    )
    environment.prepare()
    for index in range(2):
        built = environment.execute_tool(
            "cann_bench.run_build", {}, operation_id=f"build-fs-{index}"
        )
        assert built.is_error

    evaluation = environment.evaluate(_result(environment), operation_id="eval-fs")

    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert evaluation.draft.failure_class is FailureClass.INFRASTRUCTURE_ERROR
    assert "never built" in (evaluation.draft.failure_evidence or "")
    # The factual case evidence is preserved for the audit trail.
    assert evaluation.draft.task_metrics["case_pass_rate"] == 0.5


def test_compile_error_build_failures_stay_effective_failure(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=1, failed=1), exit_code=1)
    environment._config = environment._config.model_copy(
        update={
            "build_command": [
                sys.executable,
                "-c",
                ("import sys; sys.stderr.write('undefined symbol: compile error\\n'); sys.exit(1)"),
            ]
        }
    )
    environment.prepare()
    built = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-ce")
    assert built.is_error

    evaluation = environment.evaluate(_result(environment), operation_id="eval-ce")

    assert evaluation.draft.failure_class is FailureClass.EFFECTIVE_FAILURE


def test_filesystem_failure_then_successful_build_stays_effective_failure(
    tmp_path: Path,
) -> None:
    # The recovered-episode shape: early builds hit the read-only
    # workspace, then the agent worked around it and built successfully.
    # A later failing evaluation is then a real agent-level result.
    _, _, environment = _bound(tmp_path, report=_report(passed=1, failed=1), exit_code=1)
    environment._config = environment._config.model_copy(
        update={
            "build_command": [
                sys.executable,
                "-c",
                (
                    "import sys; sys.stderr.write("
                    "'cannot create directory: Permission denied\\n'); sys.exit(1)"
                ),
            ]
        }
    )
    environment.prepare()
    assert environment.execute_tool("cann_bench.run_build", {}, operation_id="build-fs").is_error
    environment._config = environment._config.model_copy(
        update={"build_command": [sys.executable, "-c", "print('build-ok')"]}
    )
    rebuilt = environment.execute_tool("cann_bench.run_build", {}, operation_id="build-ok")
    assert not rebuilt.is_error

    evaluation = environment.evaluate(_result(environment), operation_id="eval-recovered")

    assert evaluation.draft.failure_class is FailureClass.EFFECTIVE_FAILURE


def test_missing_target_operator_is_normalized_agent_failure(tmp_path: Path) -> None:
    report = {
        "total_operators": 0,
        "total_cases": 0,
        "passed_cases": 0,
        "failed_cases": 0,
        "operators": [],
    }
    _, _, environment = _bound(tmp_path, report=report, exit_code=1)
    environment.prepare()

    evaluation = environment.evaluate(_result(environment), operation_id="eval-no-operator")

    assert evaluation.draft.task_status is TaskStatus.FAIL
    assert evaluation.draft.failure_class is FailureClass.EFFECTIVE_FAILURE
    assert evaluation.draft.per_case_results == []
    assert evaluation.draft.task_metrics == {
        "total_cases": 2.0,
        "passed_cases": 0.0,
        "failed_cases": 2.0,
        "case_pass_rate": 0.0,
        "evaluator_reported_total_cases": 0.0,
        "case_execution_observed": 0.0,
        "target_operator_exposed": 0.0,
    }
    assert evaluation.draft.failure_evidence == (
        "CANN evaluator: target operator 'sigmoid' was not exposed; "
        "0/2 public cases considered failed without case execution"
    )


def test_unexpected_final_case_count_is_infrastructure_error(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=_report(passed=4, failed=0))
    environment.prepare()
    evaluation = environment.evaluate(_result(environment), operation_id="eval-bad-count")

    assert evaluation.draft.failure_class is FailureClass.INFRASTRUCTURE_ERROR
    assert evaluation.draft.failure_evidence == (
        "evaluator report case contract mismatch: expected 2, got 4"
    )
    assert evaluation.draft.per_case_results == []


def test_duplicate_operator_records_are_infrastructure_error(tmp_path: Path) -> None:
    report = _report(passed=0, failed=2)
    cases = report["operators"][0]["cases"]  # type: ignore[index]
    report["operators"] = [  # type: ignore[index]
        {"operator": "Sigmoid", "rel_path": "level1/sigmoid", "cases": [cases[0]]},
        {"operator": "Sigmoid", "rel_path": "level1/sigmoid", "cases": [cases[1]]},
    ]
    _, _, environment = _bound(tmp_path, report=report, exit_code=1)
    environment.prepare()

    evaluation = environment.evaluate(_result(environment), operation_id="eval-duplicate-operator")

    assert evaluation.draft.failure_class is FailureClass.INFRASTRUCTURE_ERROR
    assert evaluation.draft.failure_evidence == (
        "evaluator report operator contract mismatch: expected one result for task 'sigmoid', got 2"
    )
    assert evaluation.draft.per_case_results == []


def test_unexpected_interactive_case_count_is_infrastructure_error(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={"interactive_correctness_command": _evaluation_command(_report(passed=4, failed=0))}
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-bad-count")
    result = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-bad-count"
    )

    assert result.is_error
    assert result.metadata["infrastructure_error"] is True
    assert result.metadata["all_passed"] is False
    visible = json.loads(result.output_text)
    assert visible["expected_cases"] == 2
    assert visible["case_count_valid"] is False
    assert visible["invalid_reason"] == "unexpected_case_count"
    rejected = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-bad-count"
    )
    assert rejected.is_error
    assert "has not passed run_correctness" in rejected.output_text


def test_missing_target_operator_is_actionable_interactive_failure(tmp_path: Path) -> None:
    report = {
        "total_operators": 0,
        "total_cases": 0,
        "passed_cases": 0,
        "failed_cases": 0,
        "operators": [],
    }
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={"interactive_correctness_command": _evaluation_command(report, exit_code=1)}
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-no-operator")

    result = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-no-operator"
    )

    assert result.is_error is False
    assert result.metadata["infrastructure_error"] is False
    assert result.metadata["all_passed"] is False
    visible = json.loads(result.output_text)
    assert visible["failure_kind"] == "target_operator_missing"
    assert visible["case_execution_observed"] is False
    assert visible["reported_total_cases"] == 0
    assert visible["total_cases"] == 2
    assert visible["passed_cases"] == 0
    assert visible["failed_cases"] == 2
    assert visible["case_count_valid"] is True
    assert "sigmoid" in visible["message"]

    rejected = environment.execute_tool(
        "cann_bench.run_performance", {}, operation_id="performance-no-operator"
    )
    assert rejected.is_error
    assert "has not passed run_correctness" in rejected.output_text


def test_interactive_duplicate_operator_records_are_rejected(tmp_path: Path) -> None:
    report = _report(passed=2, failed=0)
    cases = report["operators"][0]["cases"]  # type: ignore[index]
    report["operators"] = [  # type: ignore[index]
        {"operator": "Sigmoid", "rel_path": "level1/sigmoid", "cases": [cases[0]]},
        {"operator": "Sigmoid", "rel_path": "level1/sigmoid", "cases": [cases[1]]},
    ]
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={"interactive_correctness_command": _evaluation_command(report)}
    )
    environment.prepare()
    environment.execute_tool("cann_bench.run_build", {}, operation_id="build-duplicate-operator")

    result = environment.execute_tool(
        "cann_bench.run_correctness", {}, operation_id="correctness-duplicate-operator"
    )

    assert result.is_error
    assert result.metadata["infrastructure_error"] is True
    visible = json.loads(result.output_text)
    assert visible["invalid_reason"] == "unexpected_operator_count"
    assert visible["operator_error"] == (
        "evaluator report operator contract mismatch: expected one result for task 'sigmoid', got 2"
    )


def test_missing_report_defaults_to_infrastructure_error(tmp_path: Path) -> None:
    _, _, environment = _bound(tmp_path, report=None, exit_code=2)
    environment.prepare()
    evaluation = environment.evaluate(_result(environment), operation_id="eval-infra")
    assert evaluation.draft.failure_class is FailureClass.INFRASTRUCTURE_ERROR
    assert evaluation.draft.failure_evidence == "evaluator exited 2 without one valid report"


def test_leakage_policy_and_aggregate(tmp_path: Path) -> None:
    suite, _, environment = _bound(tmp_path)
    policy = environment.leakage_policy()
    assert policy.allow_static_knowledge is False
    assert "**/golden.py" in policy.forbidden_path_patterns
    assert suite.aggregate([]) == {
        "pass_rate": 0.0,
        "case_pass_rate": 0.0,
        "red_line_violation_rate": 0.0,
    }


def _global_pool_config(tmp_path: Path) -> CANNBenchConfig:
    payload = _config(tmp_path).model_dump(mode="json")
    payload["evaluator_assignment_policy"] = "global_pool_v1"
    payload["evaluator_device_pool"] = [0, 2, 5]
    payload["evaluation_command"] = [
        sys.executable,
        "-c",
        "import sys; print('pool', sys.argv[2])",
        "{report_dir}",
        "{device_pool}",
    ]
    return CANNBenchConfig.model_validate(payload)


def test_global_pool_v1_defers_the_device_to_invocation_time(tmp_path: Path) -> None:
    config = _global_pool_config(tmp_path)
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    episode = EpisodeSpec(
        run_id=RunId("run-global-pool"),
        suite_id=SuiteId("cann_bench"),
        instance_id=InstanceId("sigmoid"),
        epoch_index=0,
        episode_index=0,
        seed=7,
    )
    environment = suite.create_environment(instance, episode)
    try:
        with pytest.raises(CANNBenchTaskError, match="no evaluator device pool"):
            environment.evaluator_device_id  # noqa: B018 - assert raises
        expanded = environment._expand_command(config.evaluation_command, tmp_path / "report")
        assert expanded[-1] == "0,2,5"
        marker = environment._marker_payload()
        assert "evaluator_device_id" not in marker
        assert marker["evaluator_device_pool"] == [0, 2, 5]
        assert marker["evaluator_device_assignment"] == "global_pool_v1"
    finally:
        environment.close()


def test_legacy_pool_policy_marker_stays_byte_identical(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(update={"evaluator_device_pool": [0, 2, 5]})
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    episode = EpisodeSpec(
        run_id=RunId("run-legacy-pool"),
        suite_id=SuiteId("cann_bench"),
        instance_id=InstanceId("sigmoid"),
        epoch_index=0,
        episode_index=0,
        seed=7,
    )
    environment = suite.create_environment(instance, episode)
    try:
        marker = environment._marker_payload()
        assert marker["evaluator_device_id"] == 0
        assert marker["evaluator_device_pool"] == [0, 2, 5]
        assert marker["evaluator_device_assignment"] == "idle_preferred_episode_index_modulo_v2"
    finally:
        environment.close()


def test_global_pool_v1_config_validation_fails_closed(tmp_path: Path) -> None:
    base = _global_pool_config(tmp_path).model_dump(mode="json")

    empty_pool = dict(base)
    empty_pool["evaluator_device_pool"] = []
    with pytest.raises(ValueError, match="non-empty evaluator device pool"):
        CANNBenchConfig.model_validate(empty_pool)

    fixed_device = dict(base)
    fixed_device["evaluation_command"] = [
        sys.executable,
        "-c",
        "print('legacy')",
        "{device_id}",
    ]
    with pytest.raises(ValueError, match=r"\{device_pool\} under global_pool_v1"):
        CANNBenchConfig.model_validate(fixed_device)

    missing_pool = dict(base)
    missing_pool["evaluation_command"] = [sys.executable, "-c", "print('no-pool')"]
    with pytest.raises(ValueError, match=r"eligible \{device_pool\}"):
        CANNBenchConfig.model_validate(missing_pool)

    interactive = dict(base)
    interactive["interactive_correctness_command"] = [
        sys.executable,
        "-c",
        "print('interactive')",
        "{report_dir}",
    ]
    with pytest.raises(ValueError, match="interactive_correctness_command"):
        CANNBenchConfig.model_validate(interactive)


def test_device_pool_placeholder_without_pool_fails_closed(tmp_path: Path) -> None:
    config = _config(tmp_path).model_copy(
        update={
            "evaluation_command": [
                sys.executable,
                "-c",
                "print('pool')",
                "{device_pool}",
            ]
        }
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = suite.list_instances(snapshot)[0]
    episode = EpisodeSpec(
        run_id=RunId("run-pool-missing"),
        suite_id=SuiteId("cann_bench"),
        instance_id=InstanceId("sigmoid"),
        epoch_index=0,
        episode_index=0,
        seed=7,
    )
    environment = suite.create_environment(instance, episode)
    with pytest.raises(CANNBenchTaskError, match="requires a configured evaluator device pool"):
        environment._expand_command(config.evaluation_command, tmp_path / "report")


def test_global_pool_queue_record_flows_into_episode_evidence(tmp_path: Path) -> None:
    config = _global_pool_config(tmp_path)
    report = json.dumps(_report(passed=2, failed=0))
    queue = json.dumps(
        {
            "policy_id": "cann_evaluator_global_pool_v1",
            "job_id": 11,
            "request_id": "episode:ep:run_agent:tool-call:c1",
            "mode": "correctness",
            "eligible_device_ids": [0, 2, 5],
            "assigned_device_id": 2,
            "reserved_device_id": None,
            "state": "released",
            "initial_queue_position": 3,
            "queue_wait_seconds": 4.5,
        }
    )
    program = (
        "import pathlib,sys; root=pathlib.Path(sys.argv[1]); "
        f"(root/'final.json').write_text({report!r}); "
        f"(root/'evaluator-queue.json').write_text({queue!r})"
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(
        config.model_copy(
            update={
                "evaluation_command": [
                    sys.executable,
                    "-c",
                    program,
                    "{report_dir}",
                    "{device_pool}",
                ]
            }
        ).model_dump(mode="json")
    )
    instance = suite.list_instances(snapshot)[0]
    episode = EpisodeSpec(
        run_id=RunId("run-pool-evidence"),
        suite_id=SuiteId("cann_bench"),
        instance_id=InstanceId("sigmoid"),
        epoch_index=0,
        episode_index=0,
        seed=7,
    )
    environment = suite.create_environment(instance, episode)
    environment.prepare()
    evaluation = environment.evaluate(_result(environment), operation_id="eval-pool")
    assert evaluation.metadata["evaluator_queue"] == {
        "policy_id": "cann_evaluator_global_pool_v1",
        "job_id": 11,
        "request_id": "episode:ep:run_agent:tool-call:c1",
        "mode": "correctness",
        "eligible_device_ids": [0, 2, 5],
        "assigned_device_id": 2,
        "state": "released",
        "initial_queue_position": 3,
        "queue_wait_seconds": 4.5,
    }
    assert "cann_evaluator_queue_json/v1" in {
        raw.artifact_schema for raw in evaluation.raw_artifacts
    }


def test_confirmed_npu_initialization_failure_interrupts_but_missing_report_alone_does_not():
    from types import SimpleNamespace

    from memrl.tasks.cann_bench import CANNBenchEnvironment

    process = SimpleNamespace(evaluator_queue={}, stderr="halSqCqAllocate failed drvRetCode=17")
    assert CANNBenchEnvironment._infra_interruption(process, []) == {
        "infrastructure_failure": {"reason": "npu_initialization_failure", "retryable": False}
    }
    process.stderr = "kernel exited without report"
    assert CANNBenchEnvironment._infra_interruption(process, []) == {}
    process.evaluator_queue = {"reason": "queue_wait_budget_exceeded"}
    assert (
        CANNBenchEnvironment._infra_interruption(process, [])["infrastructure_failure"]["retryable"]
        is True
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_final_queue_identity_does_not_change_mode_on_continuation(tmp_path, monkeypatch, enabled):
    _, _, environment = _bound(tmp_path)
    environment._config = environment._config.model_copy(update={"performance_enabled": enabled})
    environment.prepare()
    original = environment._run_command
    seen = []

    def capture(*args, **kwargs):
        if kwargs.get("evaluator_operation_id"):
            seen.append(kwargs["evaluator_operation_id"])
        return original(*args, **kwargs)

    monkeypatch.setattr(environment, "_run_command", capture)
    result = environment.evaluate(_result(environment), operation_id="episode:stable:evaluate")
    assert result.draft.task_status is TaskStatus.PASS
    assert seen == [
        "episode:stable:evaluate" if enabled else "episode:stable:evaluate:correctness-only-v1"
    ]


@pytest.mark.parametrize(
    "api_rows,expected",
    [
        (("1,acl,aclrtLaunchKernelWithHostArgs,3.0,4,0.75,0.5,1.0,0.0",), FailureClass.SUCCESS),
        (("1,acl,aclrtMemcpySynchronous,3.0,4,0.75,0.5,1.0,0.0",), FailureClass.RED_LINE_VIOLATION),
        (None, FailureClass.INFRASTRUCTURE_ERROR),
    ],
)
def test_full_performance_final_audit_reuses_exact_final_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_rows, expected
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={
            "red_line_enforcement": "fail_closed_v2",
            "evaluation_command": _terminal_audit_command(_performance_report(), api_rows=api_rows),
            "terminal_runtime_audit_command": [
                sys.executable,
                "-c",
                "raise RuntimeError('extra evaluation')",
            ],
            "terminal_runtime_audit_start_epoch": 0,
        }
    )
    environment.prepare()
    for name in ("build", "correctness", "performance"):
        assert not environment.execute_tool(
            "cann_bench.run_" + name, {}, operation_id=name
        ).is_error
    assert not environment.execute_tool("cann_bench.submit", {}, operation_id="submit").is_error
    calls = []
    original = environment._run_command

    def tracked(*args, **kwargs):
        calls.append(kwargs.get("evaluator_operation_id"))
        return original(*args, **kwargs)

    monkeypatch.setattr(environment, "_run_command", tracked)
    evaluation = environment.evaluate(_result(environment), operation_id="final")
    assert evaluation.draft.failure_class is expected
    assert [x for x in calls if x is not None] == ["final"]
    assert (
        evaluation.metadata["terminal_runtime_audit"]["submission_sha256"]
        == environment._submission_sha256()
    )
    if expected is FailureClass.SUCCESS:
        assert evaluation.draft.task_metrics["avg_speedup"] == 1.5
    assert environment.evaluate(_result(environment), operation_id="final") == evaluation
    assert [x for x in calls if x is not None] == ["final"]


def test_runtime_redline_candidate_is_not_restored_after_second_performance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, environment = _bound(tmp_path, interactive=True)
    environment._config = environment._config.model_copy(
        update={"max_performance_calls": 2, "red_line_enforcement": "fail_closed_v2"}
    )
    environment.prepare()
    monkeypatch.setattr(environment, "_red_line_scan", lambda *args: {"host_api_finding_count": 1})
    for name in ("build", "correctness", "performance"):
        environment.execute_tool("cann_bench.run_" + name, {}, operation_id="bad-" + name)
    assert environment._load_interactive_state().best_performance_sha256 is None
    assert not environment.execute_tool(
        "cann_bench.write_text_file",
        {"path": "submission/kernel.cpp", "content": "// repaired device kernel"},
        operation_id="repair",
    ).is_error
    repaired = environment._submission_sha256()
    monkeypatch.setattr(environment, "_red_line_scan", lambda *args: {"host_api_finding_count": 0})
    for name in ("build", "correctness", "performance"):
        assert not environment.execute_tool(
            "cann_bench.run_" + name, {}, operation_id="good-" + name
        ).is_error
    assert environment._submission_sha256() == repaired
    assert environment._load_interactive_state().best_performance_sha256 == repaired
