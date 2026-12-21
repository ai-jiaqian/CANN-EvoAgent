"""Focused offline tests for the full-L1 Qwen Arm-A baseline harness.

Every test is offline: dry-run paths bomb the network/Worker/credential/
evaluator components, and the full ``ExperimentRunner`` coverage uses a
multi-task deterministic CANN fixture (three fake L1 tasks instead of eight)
with stubbed per-task evaluators and a fake Qwen runtime whose wire bytes are
pure functions of the request. No real Qwen inference, NPU, sandbox, or
evaluator runs here.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from memrl.contracts.runtime import (
    AgentRunRequest,
    RuntimeEvent,
    RuntimeEventKind,
)
from memrl.domain.episode import EpisodeStatus
from memrl.domain.outcome import (
    CaseResult,
    FailureClass,
    OutcomeObservation,
    OutcomeRef,
    TaskStatus,
)
from memrl.engine.errors import EpisodePaused
from memrl.tasks.cann_bench import (
    FROZEN_COMMIT,
    TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1,
    CANNBenchConfig,
    CANNBenchSuite,
)
from memrl.testing.embeddings import HashEmbedder

HARNESS_PATH = (
    Path(__file__).resolve().parents[1]
    / "plugins"
    / "task-cann-bench"
    / "run_qwen_cann_l1_arm_a.py"
)

FIXTURE_INSTANCES = ("exp", "sigmoid", "mish")
FIXTURE_CASE_COUNTS = {"exp": 2, "sigmoid": 3, "mish": 4}


@pytest.fixture(scope="module")
def harness():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("run_qwen_cann_l1_arm_a_test", HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _cann_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cann_ledger(base: Path, output: Path) -> str:
    lines = [
        f"{_cann_sha(path)}  ./{path.relative_to(base).as_posix()}"
        for path in sorted(base.rglob("*"))
        if path.is_file()
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _cann_sha(output)


def _cases_yaml(task: str, count: int) -> str:
    rows = "".join(f"  - case_id: {task}-case-{index}\n" for index in range(count))
    return f"cases:\n{rows}"


def _cann_snapshot(
    root: Path,
    instances: tuple[str, ...] = FIXTURE_INSTANCES,
    case_counts: dict[str, int] = FIXTURE_CASE_COUNTS,
) -> tuple[Path, str, str, str]:
    template = root / "templates" / "direct-launch-sigmoid-v1"
    source = root / "source"
    template.mkdir(parents=True)
    source.mkdir()
    (source / "README.md").write_text("frozen evaluator fixture", encoding="utf-8")
    (source / "golden.py").write_text("# golden fixture\n", encoding="utf-8")
    for task in instances:
        source_task = source / "tasks" / "level1" / task
        source_task.mkdir(parents=True)
        reference = f"# PyTorch reference for {task}\ndef {task}(x):\n    return x\n"
        (source_task / "golden.py").write_text(reference, encoding="utf-8")
        task_dir = root / "public-tasks" / task
        task_dir.mkdir(parents=True)
        (task_dir / "desc.md").write_text(f"Implement {task}", encoding="utf-8")
        (task_dir / "proto.yaml").write_text(
            "operator:\n"
            f"  name: {task}\n"
            f"  formula: y = {task}(x)\n"
            f"  schema: {task}(Tensor x) -> Tensor y\n",
            encoding="utf-8",
        )
        (task_dir / "cases.yaml").write_text(_cases_yaml(task, case_counts[task]), encoding="utf-8")
        (task_dir / "reference.py").write_text(reference, encoding="utf-8")
    (template / "build.sh").write_text("#!/bin/sh\necho build-ok", encoding="utf-8")
    (template / "CMakeLists.txt").write_text("project(cann_bench)", encoding="utf-8")
    (root / "FROZEN_COMMIT").write_text(FROZEN_COMMIT + "\n", encoding="utf-8")
    manifest = {
        "cann_bench_commit": FROZEN_COMMIT,
        "agent_visible_task_files": sorted(
            f"public-tasks/{task}/{name}"
            for task in instances
            for name in ("cases.yaml", "desc.md", "proto.yaml", "reference.py")
        ),
        "task_reference_policy": TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1,
        "static_knowledge": "empty",
        "submission_template": "templates/direct-launch-sigmoid-v1",
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    source_hash = _cann_ledger(root / "source", root / "SOURCE.SHA256SUMS")
    public_hash = _cann_ledger(root / "public-tasks", root / "PUBLIC_TASKS.SHA256SUMS")
    template_hash = _cann_ledger(root / "templates", root / "TEMPLATES.SHA256SUMS")
    return root, source_hash, public_hash, template_hash


def _report(task: str, *, total: int, failed: int) -> dict[str, Any]:
    passed = total - failed
    cases = [
        {
            "case_id": f"{task}-case-{index}",
            "status": "success" if index < passed else "fail",
        }
        for index in range(total)
    ]
    return {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "operators": [{"name": task, "cases": cases}],
    }


def _evaluation_command(
    reports: dict[str, dict[str, Any] | None], exit_codes: dict[str, int] | None = None
) -> list[str]:
    payload = json.dumps(json.dumps({k: v for k, v in reports.items() if v is not None}))
    exits = json.dumps(json.dumps(exit_codes or {}))
    program = (
        "import json,sys,pathlib;"
        f"reports=json.loads({payload});exits=json.loads({exits});"
        "task=sys.argv[2];report=reports.get(task);"
        "pathlib.Path(sys.argv[1]).mkdir(parents=True,exist_ok=True);"
        "(pathlib.Path(sys.argv[1])/'final.json').write_text(json.dumps(report))"
        " if report is not None else None;"
        "sys.exit(exits.get(task, 0 if report is not None else 2))"
    )
    return [sys.executable, "-c", program, "{report_dir}", "{task}"]


def _cann_suite(
    tmp_path: Path,
    *,
    reports: dict[str, dict[str, Any] | None],
    exit_codes: dict[str, int] | None = None,
    instances: tuple[str, ...] = FIXTURE_INSTANCES,
    case_counts: dict[str, int] = FIXTURE_CASE_COUNTS,
) -> tuple[CANNBenchSuite, CANNBenchConfig, list[Any]]:
    root, source_hash, public_hash, template_hash = _cann_snapshot(
        tmp_path / "snapshot", instances, case_counts
    )
    static = tmp_path / "static"
    static.mkdir()
    evaluation_command = _evaluation_command(reports, exit_codes)
    config = CANNBenchConfig(
        snapshot_root=root,
        workspace_root=tmp_path / "workspaces",
        static_knowledge_root=static,
        task_reference_policy=TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1,
        instances=list(instances),
        expected_source_ledger_sha256=source_hash,
        expected_public_ledger_sha256=public_hash,
        expected_template_ledger_sha256=template_hash,
        # Unsandboxed fixture build/evaluator; the real harness pins the
        # audited sandbox-build.sh and run-evaluator.sh launchers.
        build_command=["bash", "{submission}/build.sh"],
        allow_unsandboxed_build_for_tests=True,
        evaluation_command=evaluation_command,
        interactive_correctness_command=evaluation_command,
        interactive_performance_command=evaluation_command,
        allow_unpinned_evaluator_for_tests=True,
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    return suite, config, list(suite.list_instances(snapshot))


def _sealed_archive(tmp_path: Path, name: str) -> tuple[Path, str]:
    archive = tmp_path / name
    (archive / "cases").mkdir(parents=True)
    (archive / "provenance.json").write_text('{"head": "fixture"}', encoding="utf-8")
    (archive / "cases" / "events.ndjson").write_text("{}\n", encoding="utf-8")
    entries = [
        f"{_cann_sha(path)}  {path.relative_to(archive).as_posix()}"
        for path in sorted(archive.rglob("*"))
        if path.is_file()
    ]
    sums = "\n".join(entries) + "\n"
    (archive / "SHA256SUMS").write_text(sums, encoding="utf-8")
    digest = hashlib.sha256(sums.encode()).hexdigest()
    (archive / "SHA256SUMS.sha256").write_text(f"{digest}  SHA256SUMS\n", encoding="utf-8")
    return archive, digest


def _bomb(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("offline test reached a forbidden real-mode component")


class _FakeCredential:
    def __init__(self, secret: str | None = None) -> None:
        self._secret = secret

    def read_text(self, *_args: object, **_kwargs: object) -> str:
        if self._secret is None:
            raise AssertionError("dry-run must not read credential bytes")
        return self._secret


def _fixture_snapshot_hash(
    harness: object, snapshot_root: Path, static: Path, tmp_path: Path
) -> str:
    """Bind the fixture through the real harness config to pin its identity hash."""
    args = SimpleNamespace(
        snapshot_root=snapshot_root,
        workspace_root=tmp_path / "probe-workspaces",
        static_knowledge_root=static,
        evaluator_launcher=Path(harness.EVALUATOR_SCRIPT),
        device_id=0,
    )
    sandbox = Path(harness.SANDBOX_SCRIPT)
    config = harness.build_config(
        args, sandbox, _cann_sha(sandbox), _cann_sha(Path(harness.EVALUATOR_SCRIPT))
    )
    suite = harness.CANNBenchSuite()
    return suite.snapshot(config.model_dump(mode="json")).snapshot_hash


def _cli_args(harness: object, tmp_path: Path, p3_archive: Path, p4_archive: Path, *extra: str):
    worker = tmp_path / "worker.mjs"
    worker.write_text("// not launched in offline tests", encoding="utf-8")
    lock = tmp_path / "package-lock.json"
    lock.write_text(
        json.dumps(
            {
                "packages": {
                    "node_modules/pi-ai": {"version": "0.83.0"},
                    "node_modules/pi-coding-agent": {"version": "0.83.0"},
                    "node_modules/pi-coding-agent/node_modules/pi-ai": {"version": "0.83.0"},
                }
            }
        ),
        encoding="utf-8",
    )
    snapshot_root, source_hash, public_hash, template_hash = _cann_snapshot(tmp_path / "snapshot")
    static = tmp_path / "static"
    static.mkdir()
    args = [
        "--experiment-id",
        "l1-offline-test",
        "--credential-source-dir",
        str(tmp_path / "credentials"),
        "--worker",
        str(worker),
        "--evidence-dir",
        str(tmp_path / "evidence"),
        "--workspace-root",
        str(tmp_path / "workspace"),
        "--package-lock",
        str(lock),
        "--snapshot-root",
        str(snapshot_root),
        "--static-knowledge-root",
        str(static),
        "--device-id",
        "0",
        *extra,
    ]
    ledger_hashes = (source_hash, public_hash, template_hash)
    return args, ledger_hashes, snapshot_root, static  # type: ignore[return-value]


def _patch_main_pins(
    monkeypatch: pytest.MonkeyPatch,
    harness: object,
    tmp_path: Path,
    ledger_hashes: tuple[str, str, str],
    snapshot_root: Path,
    static: Path,
    p3_digest: str,
    p4_digest: str,
) -> None:
    """Offline facts shared by main() tests; a dirty tree is deliberately allowed."""
    monkeypatch.setattr(harness.p5, "_git_state", lambda: ("a" * 40, " M project.md"))
    monkeypatch.setattr(harness, "L1_INSTANCES", FIXTURE_INSTANCES)
    monkeypatch.setattr(harness, "CANN_SOURCE_LEDGER_SHA256", ledger_hashes[0])
    monkeypatch.setattr(harness, "CANN_PUBLIC_LEDGER_SHA256", ledger_hashes[1])
    monkeypatch.setattr(harness, "CANN_TEMPLATE_LEDGER_SHA256", ledger_hashes[2])
    monkeypatch.setattr(
        harness,
        "EXPECTED_SNAPSHOT_HASH",
        _fixture_snapshot_hash(harness, snapshot_root, static, tmp_path),
    )
    # The CLI workspace (tmp_path/"workspace") is a strict descendant of this pin.
    monkeypatch.setattr(harness.p5, "PINNED_WORKSPACE_ROOT", tmp_path)
    # Offline main() tests run from the macOS checkout under /Volumes; the
    # production guard itself is covered by the P5 operational-path tests.
    monkeypatch.setattr(harness.p5, "assert_operational_paths_allowed", lambda *_a: None)


# ---------------------------------------------------------------------------
# main() dry-run and failure-path evidence
# ---------------------------------------------------------------------------


def test_harness_dry_run_launches_nothing_and_never_reads_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    p3_archive, p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        harness, tmp_path, p3_archive, p4_archive, "--dry-run"
    )
    _patch_main_pins(
        monkeypatch, harness, tmp_path, ledger_hashes, snapshot_root, static, p3_digest, p4_digest
    )
    monkeypatch.setattr(harness.p3, "validate_credential_source", lambda *_a: _FakeCredential())
    monkeypatch.setattr(harness.p3, "deployment_live_preflight", _bomb)
    monkeypatch.setattr(harness, "PiSdkAgentRuntime", _bomb)
    monkeypatch.setattr(harness, "CredentialBroker", _bomb)
    monkeypatch.setattr(harness, "run_experiment_phase", _bomb)
    assert harness.main(args) == 0
    evidence = tmp_path / "evidence"
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["dry_run"] and summary["passed"] and summary["failure"] is None
    assert summary["instances"] == list(FIXTURE_INSTANCES)
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["network"] == "not-opened" and plan["credential_bytes"] == "not-read"
    assert plan["worker"] == "not-launched" and plan["evaluator"] == "not-launched"
    assert plan["npu"] == "not-touched" and plan["sandbox"] == "not-launched"
    assert plan["instances"] == list(FIXTURE_INSTANCES)
    assert plan["snapshot_instances"] == list(FIXTURE_INSTANCES)
    assert plan["request"]["seed"] == 20260731
    assert plan["request"]["per_response_max_tokens"] == 16_384
    assert plan["request"]["thinking_enabled"] is True
    assert plan["request"]["request_timeout_seconds"] == 5400.0
    assert plan["engine_budget"] == harness.ENGINE_BUDGET
    assert plan["budget_declaration"] == harness.BUDGET_DECLARATION
    assert "calibration" in plan["budget_declaration"]
    assert plan["task_limits"]["build_timeout_seconds"] == 900
    assert plan["task_limits"]["evaluation_timeout_seconds"] == 1800
    assert plan["task_limits"]["evaluator_operator_timeout_seconds"] == 1200
    assert plan["task_limits"]["max_write_bytes"] == 1_500_000
    assert plan["tools"] == list(harness.CANN_TOOLS)
    assert plan["public_case_counts"] == FIXTURE_CASE_COUNTS
    assert "3 L1 instances x arm A x epoch 1 x replicate 1" in plan["schedule"]
    assert "(3 total)" in plan["evaluator_invocation"]
    assert plan["snapshot_hash"] == plan["expected_snapshot_hash"]
    assert plan["task_reference_policy"] == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["git_dirty"] is True
    assert provenance["deployment_id"] == "qwen36_tp8_legacy_v1"
    assert len(provenance["deployment_entry_sha256"]) == 64
    assert len(provenance["resource_registry_sha256"]) == 64
    assert provenance["budget_profile_id"] == "full_l1_calibration_v1"
    assert len(provenance["budget_profile_sha256"]) == 64
    assert "p3_archive" not in provenance and "p4_archive" not in provenance
    assert provenance["static_knowledge"] == "empty"
    assert provenance["instances"] == list(FIXTURE_INSTANCES)
    assert provenance["snapshot_instances"] == list(FIXTURE_INSTANCES)
    assert provenance["public_case_counts"] == FIXTURE_CASE_COUNTS
    assert provenance["budget_declaration"] == harness.BUDGET_DECLARATION
    # Only evaluator answer files are forbidden; public/template source files
    # are intentionally allowed to collide with the preserved workspace.
    assert provenance["golden_hash_count"] == 1
    assert provenance["visible_reference_hash_count"] == len(FIXTURE_INSTANCES)
    assert provenance["task_reference_policy"] == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1
    assert provenance["endpoint"] == harness.p3.ENDPOINT
    assert provenance["model"] == "Qwen3.6-27B"
    assert provenance["frozen_commit"] == FROZEN_COMMIT
    assert not (tmp_path / "evidence" / "engine").exists()
    # Both roots are sealed with exact-set ledgers and self digests.
    for root in (evidence, tmp_path / "workspace"):
        assert (root / "SHA256SUMS").is_file()
        sealed = (root / "SHA256SUMS").read_bytes()
        self_digest = (root / "SHA256SUMS.sha256").read_text()
        assert self_digest == f"{hashlib.sha256(sealed).hexdigest()}  SHA256SUMS\n"
        assert stat.S_IMODE(root.stat().st_mode) == 0o500
    assert stat.S_IMODE((evidence / "summary.json").stat().st_mode) == 0o400


def test_harness_failure_still_writes_acceptance_scans_and_seals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    p3_archive, p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        harness, tmp_path, p3_archive, p4_archive
    )
    _patch_main_pins(
        monkeypatch, harness, tmp_path, ledger_hashes, snapshot_root, static, p3_digest, p4_digest
    )
    secret = "l1-offline-test-secret"
    monkeypatch.setattr(
        harness.p3, "validate_credential_source", lambda *_a: _FakeCredential(secret + "\n")
    )
    monkeypatch.setattr(
        harness.p3,
        "deployment_live_preflight",
        lambda *_a, **_k: {"health": {"status": 200}, "models": {"status": 200}},
    )

    def _explode(**_kwargs: object) -> None:
        raise RuntimeError("offline experiment boom")

    monkeypatch.setattr(harness, "run_experiment_phase", _explode)
    assert harness.main(args) == 1
    evidence = tmp_path / "evidence"
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["passed"] is False and summary["failure"]
    assert "boom" in summary["failure"]
    acceptance = json.loads((evidence / "acceptance.json").read_text())
    assert acceptance["mechanism_accepted"] is False
    assert acceptance["task_passed"] == dict.fromkeys(FIXTURE_INSTANCES, False)
    scans = json.loads((evidence / "scans.json").read_text())
    assert scans["evidence"]["result"] == "clean"
    assert scans["workspace"]["result"] == "clean"
    # The run-scoped secret never persisted anywhere in either root.
    for root in (evidence, tmp_path / "workspace"):
        for path in root.rglob("*"):
            if path.is_file():
                assert secret.encode() not in path.read_bytes()
    assert (evidence / "SHA256SUMS").is_file()
    assert stat.S_IMODE((evidence / "summary.json").stat().st_mode) == 0o400


def test_harness_safe_pause_preserves_unsealed_resume_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    p3_archive, p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        harness, tmp_path, p3_archive, p4_archive
    )
    _patch_main_pins(
        monkeypatch, harness, tmp_path, ledger_hashes, snapshot_root, static, p3_digest, p4_digest
    )
    monkeypatch.setattr(
        harness.p3, "validate_credential_source", lambda *_a: _FakeCredential("pause")
    )
    monkeypatch.setattr(
        harness.p3,
        "deployment_live_preflight",
        lambda *_a, **_k: {"health": {"status": 200}, "models": {"status": 200}},
    )

    def _pause(**_kwargs: object) -> None:
        raise EpisodePaused("safe point")

    monkeypatch.setattr(harness, "run_experiment_phase", _pause)
    assert harness.main(args) == harness.PAUSE_EXIT_CODE
    evidence = tmp_path / "evidence"
    workspace = tmp_path / "workspace"
    assert json.loads((evidence / "pause.json").read_text())["status"] == "paused"
    assert json.loads((evidence / "summary.json").read_text())["paused"] is True
    assert not (evidence / "SHA256SUMS").exists()
    assert not (workspace / "SHA256SUMS").exists()
    assert not (evidence / "acceptance.json").exists()


def test_resume_provenance_and_trajectory_are_fail_closed_and_append_only(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    pinned = {"deployment_id": "test", "snapshot_hash": "a" * 64, "run_id": "random"}
    (evidence / "provenance.json").write_text(json.dumps(pinned), encoding="utf-8")
    harness.verify_resume_provenance(evidence, {**pinned, "run_id": "different"})
    with pytest.raises(harness.CANNBenchTaskError, match="configuration differs"):
        harness.verify_resume_provenance(evidence, {**pinned, "snapshot_hash": "b" * 64})

    episode = SimpleNamespace(episode_index=0, epoch_index=0, arm_id="A", instance_id="sigmoid")
    path = harness.trajectory_path(evidence, episode)
    first = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_REQUEST,
        payload={"call_id": "call-1", "tool_name": "run_build", "arguments": {}},
    )
    second = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_RESULT,
        payload={"call_id": "call-1", "output_text": "ok"},
    )
    assert harness.persist_trajectory(path, [first], "secret") == [first]
    assert harness.persist_trajectory(path, [second], "secret") == [first, second]
    assert harness.persist_trajectory(path, [], "secret") == [first, second]


def test_resume_continuation_allows_only_attested_progress_policy_upgrade(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    previous = {
        "evaluator_launcher_sha256": "0" * 64,
        "snapshot_hash": "a" * 64,
        "harness_sha256": "1" * 64,
        "worker_sha256": "2" * 64,
        "tool_specs_sha256": "7" * 64,
        "interactive_validation": {
            "max_correctness_calls": None,
            "max_performance_calls": None,
        },
        "run_id": "parent",
    }
    current = {
        **previous,
        "evaluator_launcher_sha256": "6" * 64,
        "framework_runtime_sha256": "9" * 64,
        "harness_sha256": "3" * 64,
        "worker_sha256": "4" * 64,
        "tool_specs_sha256": "8" * 64,
        "interactive_validation": {
            **previous["interactive_validation"],
            "max_correctness_no_improvement": 12,
            "progress_policy": "distinct-valid-candidate-passed-case-streak/v1",
        },
        "run_id": "continuation",
    }
    provenance = evidence / "provenance.json"
    provenance.write_text(json.dumps(previous), encoding="utf-8")
    changed = [
        "evaluator_launcher_sha256",
        "framework_runtime_sha256",
        "harness_sha256",
        "interactive_validation",
        "tool_specs_sha256",
        "worker_sha256",
    ]
    manifest = tmp_path / "continuation.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "continuation_id": "progress-v1",
                "reason": "terminate a correctness search after deterministic stagnation",
                "parent_evidence_manifest_sha256": "5" * 64,
                "parent_workspace_manifest_sha256": "6" * 64,
                "parent_provenance_sha256": harness.p3.sha256(provenance.read_bytes()),
                "allowed_provenance_changes": changed,
                "previous_values": {key: previous.get(key) for key in changed},
                "current_values": {key: current[key] for key in changed},
            }
        ),
        encoding="utf-8",
    )

    attestation = harness.verify_resume_provenance(
        evidence, current, continuation_manifest=manifest
    )
    assert attestation is not None
    assert attestation["continuation_id"] == "progress-v1"
    assert attestation["effective_provenance"] == {**current, "run_id": "parent"}

    restarted = harness.verify_resume_provenance(
        evidence,
        {**current, "run_id": "another-random-preflight-id"},
        continuation_manifest=manifest,
    )
    assert restarted is not None
    assert restarted["effective_provenance"] == attestation["effective_provenance"]
    assert restarted["effective_provenance_sha256"] == attestation["effective_provenance_sha256"]

    unsafe = {**current, "snapshot_hash": "b" * 64}
    with pytest.raises(harness.CANNBenchTaskError, match="approved attested pins"):
        harness.verify_resume_provenance(evidence, unsafe, continuation_manifest=manifest)


def test_resume_continuation_allows_attested_global_pool_onboarding(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    previous = {
        "cann_host_profile": {
            "entry_sha256": "a" * 64,
            "evaluator_lane_mode": "per_device_venv",
            "evidence_level": "test_only",
            "hardware": "ascend_910b3",
            "namespace_sandbox": False,
            "profile_id": "modelarts_910b3_test_v1",
            "registry_sha256": "b" * 64,
            "worker_proxy_preload_sha256": "c" * 64,
        },
        "evaluator_device_assignment": "idle_preferred_episode_index_modulo_v2",
        "evaluator_device_pool": [0, 1, 2, 3],
        "evaluator_launcher_sha256": "0" * 64,
        "snapshot_hash": "d" * 64,
        "run_id": "parent",
    }
    current = {
        **previous,
        "cann_host_profile": {
            **previous["cann_host_profile"],
            "entry_sha256": "e" * 64,
            "registry_sha256": "f" * 64,
        },
        "evaluator_device_assignment": "global_pool_v1",
        "evaluator_launcher_sha256": "6" * 64,
        "run_id": "continuation",
    }
    provenance = evidence / "provenance.json"
    provenance.write_text(json.dumps(previous), encoding="utf-8")

    def _write_manifest(name: str, declared: list[str], now: dict[str, Any]) -> Path:
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "continuation_id": "global-pool-v1",
                    "reason": "onboard the paused run to the shared NPU pool (standard v1.1)",
                    "parent_evidence_manifest_sha256": "5" * 64,
                    "parent_workspace_manifest_sha256": "6" * 64,
                    "parent_provenance_sha256": harness.p3.sha256(provenance.read_bytes()),
                    "allowed_provenance_changes": declared,
                    "previous_values": {key: previous.get(key) for key in declared},
                    "current_values": {key: now[key] for key in declared},
                }
            ),
            encoding="utf-8",
        )
        return path

    changed = [
        "cann_host_profile",
        "evaluator_device_assignment",
        "evaluator_launcher_sha256",
    ]
    manifest = _write_manifest("continuation.json", changed, current)
    attestation = harness.verify_resume_provenance(
        evidence, current, continuation_manifest=manifest
    )
    assert attestation is not None
    assert attestation["continuation_id"] == "global-pool-v1"
    assert attestation["effective_provenance"] == {**current, "run_id": "parent"}

    # The scheduling id must move episode-binding -> global-pool exactly.
    wrong_assignment = {
        **previous,
        "evaluator_device_assignment": "global_pool_v2",
        "run_id": "continuation",
    }
    with pytest.raises(harness.CANNBenchTaskError, match="global-pool"):
        harness.verify_resume_provenance(
            evidence,
            wrong_assignment,
            continuation_manifest=_write_manifest(
                "bad-assignment.json", ["evaluator_device_assignment"], wrong_assignment
            ),
        )

    # The host profile may only re-hash entry/registry; identity fields stay.
    wrong_profile = {
        **previous,
        "cann_host_profile": {
            **previous["cann_host_profile"],
            "profile_id": "modelarts_910b3_formal_v1",
        },
        "run_id": "continuation",
    }
    with pytest.raises(harness.CANNBenchTaskError, match="re-hash"):
        harness.verify_resume_provenance(
            evidence,
            wrong_profile,
            continuation_manifest=_write_manifest(
                "bad-profile.json", ["cann_host_profile"], wrong_profile
            ),
        )

    # Pool migration is only valid when both sides already use global_pool_v1.
    wrong_pool = {**previous, "evaluator_device_pool": [4, 5, 6, 7], "run_id": "continuation"}
    with pytest.raises(harness.CANNBenchTaskError, match="device-pool continuation"):
        harness.verify_resume_provenance(
            evidence,
            wrong_pool,
            continuation_manifest=_write_manifest(
                "bad-pool.json", ["evaluator_device_pool"], wrong_pool
            ),
        )

    # A non-dict host profile fails the re-hash guard closed.
    wrong_shape = {**previous, "cann_host_profile": "not-a-dict", "run_id": "continuation"}
    with pytest.raises(harness.CANNBenchTaskError, match="re-hash"):
        harness.verify_resume_provenance(
            evidence,
            wrong_shape,
            continuation_manifest=_write_manifest(
                "bad-shape.json", ["cann_host_profile"], wrong_shape
            ),
        )

    # A host profile absent from the parent cannot be introduced either.
    parent_without_profile = {k: v for k, v in previous.items() if k != "cann_host_profile"}
    evidence_orphan = tmp_path / "evidence-orphan"
    evidence_orphan.mkdir()
    orphan_provenance = evidence_orphan / "provenance.json"
    orphan_provenance.write_text(json.dumps(parent_without_profile), encoding="utf-8")
    introduced = {**parent_without_profile, "cann_host_profile": previous["cann_host_profile"]}
    orphan_manifest = tmp_path / "bad-orphan.json"
    orphan_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "continuation_id": "global-pool-v1",
                "reason": "onboard the paused run to the shared NPU pool (standard v1.1)",
                "parent_evidence_manifest_sha256": "5" * 64,
                "parent_workspace_manifest_sha256": "6" * 64,
                "parent_provenance_sha256": harness.p3.sha256(orphan_provenance.read_bytes()),
                "allowed_provenance_changes": ["cann_host_profile"],
                "previous_values": {"cann_host_profile": None},
                "current_values": {"cann_host_profile": previous["cann_host_profile"]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(harness.CANNBenchTaskError, match="re-hash"):
        harness.verify_resume_provenance(
            evidence_orphan, introduced, continuation_manifest=orphan_manifest
        )


def test_resume_continuation_allows_attested_global_pool_migration(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    previous = {
        "evaluator_device_assignment": "global_pool_v1",
        "evaluator_device_pool": [0, 1, 2, 3],
        "snapshot_hash": "d" * 64,
        "run_id": "parent",
    }
    current = {
        **previous,
        "evaluator_device_pool": [2, 3, 4, 5, 6, 7],
        "run_id": "continuation",
    }
    provenance = evidence / "provenance.json"
    provenance.write_text(json.dumps(previous), encoding="utf-8")
    manifest = tmp_path / "pool-migration.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "continuation_id": "evacuate-alarm-cards",
                "reason": "move evaluation away from alarmed NPU0 and NPU1",
                "parent_evidence_manifest_sha256": "5" * 64,
                "parent_workspace_manifest_sha256": "6" * 64,
                "parent_provenance_sha256": harness.p3.sha256(provenance.read_bytes()),
                "allowed_provenance_changes": ["evaluator_device_pool"],
                "previous_values": {"evaluator_device_pool": [0, 1, 2, 3]},
                "current_values": {"evaluator_device_pool": [2, 3, 4, 5, 6, 7]},
            }
        ),
        encoding="utf-8",
    )

    attestation = harness.verify_resume_provenance(
        evidence, current, continuation_manifest=manifest
    )

    assert attestation is not None
    assert attestation["effective_provenance"] == {**current, "run_id": "parent"}


def test_resume_continuation_binds_exact_cancelled_recovery_ids(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    previous = {"snapshot_hash": "d" * 64, "run_id": "parent"}
    recovered = ["1" * 64, "2" * 64]
    current = {
        **previous,
        "cancelled_recovery_episode_ids": recovered,
        "run_id": "continuation",
    }
    provenance = evidence / "provenance.json"
    provenance.write_text(json.dumps(previous), encoding="utf-8")

    def manifest(name: str, values: list[str]) -> Path:
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "continuation_id": "recover-owner-cancelled",
                    "reason": "resume exact current-epoch owner-stop cancellations",
                    "parent_evidence_manifest_sha256": "5" * 64,
                    "parent_workspace_manifest_sha256": "6" * 64,
                    "parent_provenance_sha256": harness.p3.sha256(provenance.read_bytes()),
                    "allowed_provenance_changes": ["cancelled_recovery_episode_ids"],
                    "previous_values": {"cancelled_recovery_episode_ids": None},
                    "current_values": {"cancelled_recovery_episode_ids": values},
                }
            ),
            encoding="utf-8",
        )
        return path

    accepted = harness.verify_resume_provenance(
        evidence,
        current,
        continuation_manifest=manifest("accepted.json", recovered),
    )
    assert accepted is not None
    assert accepted["effective_provenance"] == {**current, "run_id": "parent"}

    unsorted = list(reversed(recovered))
    with pytest.raises(harness.CANNBenchTaskError, match="sorted exact Episode IDs"):
        harness.verify_resume_provenance(
            evidence,
            {**previous, "cancelled_recovery_episode_ids": unsorted},
            continuation_manifest=manifest("unsorted.json", unsorted),
        )


def test_terminal_trajectory_batch_is_persisted_once_and_reused_for_acceptance(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    scheduled = SimpleNamespace(
        episode_id="episode-1",
        episode_index=0,
        epoch_index=0,
        arm_id="A",
        instance_id="sigmoid",
    )
    prefix = RuntimeEvent(
        kind=RuntimeEventKind.TURN_START,
        payload={"turn_index": 1},
    )
    continuation = RuntimeEvent(
        kind=RuntimeEventKind.TURN_START,
        payload={"turn_index": 2},
    )
    path = harness.trajectory_path(evidence, scheduled)
    harness.persist_trajectory(path, [prefix], "secret")

    trajectories: dict[str, list[RuntimeEvent]] = {}
    full = harness.persist_episode_trajectory_once(
        evidence_dir=evidence,
        scheduled=scheduled,
        events=[continuation],
        secret="secret",
        trajectories=trajectories,
    )
    assert full == [prefix, continuation]
    assert trajectories == {"episode-1": full}
    assert harness._read_trajectory(path) == [prefix, continuation]

    with pytest.raises(harness.CANNBenchTaskError, match="persisted twice"):
        harness.persist_episode_trajectory_once(
            evidence_dir=evidence,
            scheduled=scheduled,
            events=[continuation],
            secret="secret",
            trajectories=trajectories,
        )
    assert harness._read_trajectory(path) == [prefix, continuation]


def test_static_knowledge_generic_root_text_does_not_trip_private_path_scan(
    tmp_path: Path, harness: object
) -> None:
    args = SimpleNamespace(
        credential_source_dir=tmp_path / "credentials",
        p3_evidence_dir=tmp_path / "p3-sealed",
        p4_evidence_dir=tmp_path / "p4-sealed",
    )
    workspace = tmp_path / "workspace"
    knowledge = workspace / "knowledge"
    knowledge.mkdir(parents=True)
    (knowledge / "official-build-guide.md").write_text(
        "Example installation path: /root/Ascend/ascend-toolkit/latest\n",
        encoding="utf-8",
    )

    result = harness.p4.scan_evidence(
        workspace,
        secret="",
        canaries=[],
        private_paths=harness._scan_private_paths(args),
        golden_hashes=["f" * 64],
    )
    assert result["result"] == "clean"
    assert Path("/root") in harness._failure_redaction_paths(args)
    assert Path("/root") not in harness._scan_private_paths(args)

    (knowledge / "forbidden.md").write_text(str(args.credential_source_dir), encoding="utf-8")
    with pytest.raises(ValueError, match="private_path"):
        harness.p4.scan_evidence(
            workspace,
            secret="",
            canaries=[],
            private_paths=harness._scan_private_paths(args),
            golden_hashes=["f" * 64],
        )


def test_harness_rejects_nonfresh_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    p3_archive, _p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, _p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, _ledger, _snap, _static = _cli_args(
        harness, tmp_path, p3_archive, p4_archive, "--dry-run"
    )
    monkeypatch.setattr(harness.p5, "PINNED_WORKSPACE_ROOT", tmp_path)
    (tmp_path / "evidence").mkdir()
    with pytest.raises(SystemExit):
        harness.main(args)


# ---------------------------------------------------------------------------
# --instances ordered subset selection
# ---------------------------------------------------------------------------


def test_parse_instances_defaults_to_all_l1(harness: object) -> None:
    assert harness.parse_instances(None) == harness.L1_INSTANCES
    assert harness.parse_instances(",".join(harness.L1_INSTANCES)) == harness.L1_INSTANCES
    assert len(harness.parse_instances(None)) == 8


def test_parse_instances_accepts_ordered_subsets(harness: object) -> None:
    assert harness.parse_instances("gelu") == ("gelu",)
    assert harness.parse_instances("sigmoid,mish") == ("sigmoid", "mish")
    assert harness.parse_instances("sigmoid,mish,gelu") == ("sigmoid", "mish", "gelu")


@pytest.mark.parametrize(
    "value",
    [
        "",  # empty
        "gelu,gelu",  # duplicate
        "mish,sigmoid",  # out of canonical order
        "gelu,foreach_norm,exp",  # out of canonical order
        "unknown_op",  # unknown instance
        "gelu,unknown_op",  # unknown among valid
        "gelu,",  # trailing empty entry
        ",gelu",  # leading empty entry
        " gelu",  # un stripped whitespace is not a valid id
    ],
)
def test_parse_instances_rejects_invalid(harness: object, value: str) -> None:
    with pytest.raises(ValueError):
        harness.parse_instances(value)


def _queue_db_with_jobs(tmp_path: Path, jobs: list[tuple[str, str, int, str]]) -> Path:
    """Build a minimal evaluator queue DB with (request_id, mode, device, state) rows."""
    import sqlite3

    db = tmp_path / "evaluator.sqlite"
    connection = sqlite3.connect(db)
    connection.execute(
        "CREATE TABLE evaluator_jobs ("
        "job_id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL UNIQUE, "
        "mode TEXT NOT NULL, device_id INTEGER NOT NULL, state TEXT NOT NULL, "
        "enqueue_at REAL NOT NULL, started_at REAL, finished_at REAL, "
        "lease_expires_at REAL, owner_pid INTEGER, owner_token TEXT, note TEXT)"
    )
    for index, (request_id, mode, device, state) in enumerate(jobs):
        connection.execute(
            "INSERT INTO evaluator_jobs (request_id, mode, device_id, state, enqueue_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (request_id, mode, device, state, float(index)),
        )
    connection.commit()
    connection.close()
    return db


def test_resolve_device_id_pins_explicit_values(harness: object, tmp_path: Path) -> None:
    assert harness.resolve_device_id("0", queue_db=tmp_path / "missing.sqlite") == 0
    assert harness.resolve_device_id("7", queue_db=tmp_path / "missing.sqlite") == 7
    with pytest.raises(SystemExit):
        harness.resolve_device_id("-1", queue_db=tmp_path / "missing.sqlite")
    with pytest.raises(SystemExit):
        harness.resolve_device_id("npu1", queue_db=tmp_path / "missing.sqlite")


def test_resolve_device_id_auto_prefers_idle_devices(harness: object, tmp_path: Path) -> None:
    db = _queue_db_with_jobs(
        tmp_path,
        [
            ("perf-a", "performance", 0, "running"),
            ("corr-a", "correctness", 2, "running"),
            ("corr-b", "correctness", 2, "running"),
            ("corr-c", "correctness", 2, "queued"),
        ],
    )
    # Device 0 has one running job; device 2 has two running plus one queued;
    # every other pool device is idle, so the lowest idle id wins.
    assert harness.resolve_device_id("auto", pool=range(4), queue_db=db) == 1
    # Narrowing the pool forces the least-loaded busy device.
    assert harness.resolve_device_id("auto", pool=(0, 2), queue_db=db) == 0


def test_device_job_loads_counts_only_active_jobs(harness: object, tmp_path: Path) -> None:
    db = _queue_db_with_jobs(
        tmp_path,
        [
            ("done", "performance", 1, "released"),
            ("gone", "correctness", 1, "expired"),
            ("live", "correctness", 1, "running"),
            ("wait", "performance", 1, "queued"),
        ],
    )
    loads = harness.device_job_loads((0, 1), db)
    assert loads == {0: {"running": 0, "queued": 0}, 1: {"running": 1, "queued": 1}}


def test_device_occupancy_notes_only_flag_active_jobs(harness: object, tmp_path: Path) -> None:
    db = _queue_db_with_jobs(
        tmp_path,
        [
            ("episode:abc:evaluate", "performance", 3, "running"),
            ("episode:def:tool", "correctness", 3, "released"),
        ],
    )
    notes = harness.device_occupancy_notes(3, db)
    assert len(notes) == 1
    assert "NPU 3" in notes[0] and "running performance" in notes[0]
    assert "episode:abc:evaluate" in notes[0]
    assert harness.device_occupancy_notes(4, db) == []
    assert harness.device_occupancy_notes(3, tmp_path / "missing.sqlite") == []


def test_harness_dry_run_instances_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    p3_archive, p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        harness, tmp_path, p3_archive, p4_archive, "--dry-run", "--instances", "sigmoid,mish"
    )
    _patch_main_pins(
        monkeypatch, harness, tmp_path, ledger_hashes, snapshot_root, static, p3_digest, p4_digest
    )
    monkeypatch.setattr(harness.p3, "validate_credential_source", lambda *_a: _FakeCredential())
    monkeypatch.setattr(harness.p3, "deployment_live_preflight", _bomb)
    monkeypatch.setattr(harness, "PiSdkAgentRuntime", _bomb)
    monkeypatch.setattr(harness, "CredentialBroker", _bomb)
    monkeypatch.setattr(harness, "run_experiment_phase", _bomb)
    assert harness.main(args) == 0
    evidence = tmp_path / "evidence"
    subset_counts = {task: FIXTURE_CASE_COUNTS[task] for task in ("sigmoid", "mish")}
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["instances"] == ["sigmoid", "mish"]
    # The sealed snapshot still pins every fixture instance.
    assert plan["snapshot_instances"] == list(FIXTURE_INSTANCES)
    assert plan["snapshot_hash"] == plan["expected_snapshot_hash"]
    assert "2 L1 instances x arm A x epoch 1 x replicate 1" in plan["schedule"]
    assert "exactly 2 Episodes in one Run" in plan["schedule"]
    assert "(2 total)" in plan["evaluator_invocation"]
    assert plan["public_case_counts"] == subset_counts
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["instances"] == ["sigmoid", "mish"]
    assert provenance["snapshot_instances"] == list(FIXTURE_INSTANCES)
    assert provenance["public_case_counts"] == subset_counts
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["passed"] is True and summary["failure"] is None
    assert summary["instances"] == ["sigmoid", "mish"]


def test_harness_dry_run_device_auto_resolves_and_records_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    p3_archive, p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        harness, tmp_path, p3_archive, p4_archive, "--dry-run", "--device-id", "auto"
    )
    # _cli_args always appends "--device-id 0"; the later occurrence wins.
    _patch_main_pins(
        monkeypatch, harness, tmp_path, ledger_hashes, snapshot_root, static, p3_digest, p4_digest
    )
    monkeypatch.setattr(harness, "evaluator_queue_db_path", lambda: tmp_path / "missing.sqlite")
    monkeypatch.setattr(harness.p3, "validate_credential_source", lambda *_a: _FakeCredential())
    monkeypatch.setattr(harness.p3, "deployment_live_preflight", _bomb)
    monkeypatch.setattr(harness, "PiSdkAgentRuntime", _bomb)
    monkeypatch.setattr(harness, "CredentialBroker", _bomb)
    monkeypatch.setattr(harness, "run_experiment_phase", _bomb)
    assert harness.main(args) == 0
    plan = json.loads((tmp_path / "evidence" / "plan.json").read_text())
    assert plan["device_id"] == 0  # no queue DB on the test host; lowest pool id
    assert plan["device_id_selection"] == "auto"
    assert plan["device_occupancy_warnings"] == []
    provenance = json.loads((tmp_path / "evidence" / "provenance.json").read_text())
    assert provenance["device_id_selection"] == "auto"
    assert isinstance(provenance["device_id"], int)


@pytest.mark.parametrize(
    "value",
    ["", "mish,sigmoid", "sigmoid,sigmoid", "unknown_op", "sigmoid,"],
)
def test_harness_rejects_invalid_instances_before_evidence(
    tmp_path: Path, harness: object, value: str
) -> None:
    p3_archive, _p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, _p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, _ledger, _snap, _static = _cli_args(
        harness, tmp_path, p3_archive, p4_archive, "--dry-run", "--instances", value
    )
    with pytest.raises(SystemExit):
        harness.main(args)
    # CLI shape errors abort before any evidence or workspace root exists.
    assert not (tmp_path / "evidence").exists()
    assert not (tmp_path / "workspace").exists()


# ---------------------------------------------------------------------------
# Profile / budget / resolved-config pins
# ---------------------------------------------------------------------------


def test_l1_profile_pins(harness: object) -> None:
    profile = harness.l1_profile("qwen", thinking=True, max_tokens=8192)
    data = profile.model_dump(mode="json")
    assert data["profile_id"] == "l1-real-qwen36-27b-on"
    assert data["provider"]["base_url"] == harness.p3.ENDPOINT
    assert data["provider"]["credential_id"] == "qwen"
    assert data["model"]["id"] == "Qwen3.6-27B"
    assert data["model"]["context_window"] == 262144
    assert data["model"]["max_tokens"] == 8192
    assert data["model"]["cost"] == {
        "schema_version": 1,
        "input": 0.0,
        "output": 0.0,
        "cache_read": 0.0,
        "cache_write": 0.0,
    }
    assert data["transport"]["request_timeout_seconds"] == 5400.0
    assert data["transport"]["max_retries"] == 10
    assert data["transport"]["redirect_policy"] == "none"
    assert data["session"]["fresh_session"] == "required"
    assert data["session"]["pi_auto_retry"] == "enabled"
    assert data["generation"]["temperature"] == 0.0
    assert data["generation"]["seed_mode"] == "payload-hook"
    assert data["generation"]["thinking_enabled"] is True
    off = harness.l1_profile("qwen", thinking=False, max_tokens=4096)
    off_data = off.model_dump(mode="json")
    assert off_data["profile_id"] == "l1-real-qwen36-27b-off"
    assert off_data["generation"]["thinking_enabled"] is False
    assert off_data["model"]["max_tokens"] == 4096
    assert harness.profile_sha256(profile) != harness.profile_sha256(off)
    tp4 = harness.l1_profile(
        "qwen",
        thinking=True,
        max_tokens=8192,
        endpoint=harness.p3.DEPLOYMENT_ENDPOINTS["qwen38_tp4_a_v1"],
    ).model_dump(mode="json")
    assert tp4["profile_id"] == "l1-qwen3.8-27b-on"
    assert tp4["provider"]["base_url"] == harness.p3.DEPLOYMENT_ENDPOINTS["qwen38_tp4_a_v1"]
    assert tp4["provider"]["id"] == "p3-local-qwen-vllm-qwen38_tp4_a_v1"
    deepseek = harness.l1_profile(
        "deepseek-api.key",
        thinking=True,
        max_tokens=384000,
        endpoint=harness.p3.DEPLOYMENT_ENDPOINTS["deepseek_v4_flash_v1"],
    ).model_dump(mode="json")
    assert deepseek["profile_id"] == "l1-deepseek-v4-flash-on"
    assert deepseek["provider"]["id"] == "deepseek-api"
    assert deepseek["model"]["id"] == "deepseek-v4-flash"
    assert deepseek["model"]["context_window"] == 1_048_576
    assert deepseek["model"]["max_tokens"] == 384_000
    assert deepseek["model"]["compat"]["thinking_format"] == "deepseek"
    assert deepseek["generation"]["seed_mode"] == "unsupported"


def test_deepseek_registered_defaults_use_the_unified_16k_wire_cap(harness: object) -> None:
    args = argparse.Namespace(
        deployment_id="deepseek_v4_flash_v1",
        max_tokens=None,
        budget_profile="full_l1_16k_v1",
    )
    harness.p3.resolve_deployment_arguments(args)
    harness.resolve_budget_arguments(args)

    assert args.max_tokens == 16_384
    assert args.engine_budget["max_output_tokens"] == 192_000
    profile = harness.l1_profile(
        args.credential_id,
        thinking=True,
        max_tokens=args.max_tokens,
        endpoint=args.endpoint,
    )
    assert profile.model.max_tokens == 16_384


def test_git_provenance_is_best_effort(monkeypatch: pytest.MonkeyPatch, harness: object) -> None:
    monkeypatch.setattr(
        harness.p5,
        "_git_state",
        lambda: (_ for _ in ()).throw(ValueError("no .git directory")),
    )
    assert harness.observed_git_provenance() == {
        "git_state_observed": False,
        "git_head": None,
        "git_dirty": None,
    }


def test_engine_budget_pins(harness: object) -> None:
    budget = harness.engine_budget()
    assert budget.model_dump(mode="json") == {"schema_version": 1, **harness.ENGINE_BUDGET}
    assert harness.DEFAULT_BUDGET_PROFILE_ID == "full_l1_calibration_v1"
    assert "calibration" in harness.BUDGET_DECLARATION


def test_real_l1_pins(harness: object) -> None:
    """The production pins match the sealed full-L1 snapshot announcement."""
    assert harness.L1_INSTANCES == (
        "exp",
        "sigmoid",
        "mish",
        "gelu",
        "swi_glu",
        "masked_scale",
        "foreach_addcdiv_scalar",
        "foreach_norm",
    )
    assert str(harness.DEFAULT_SNAPSHOT_ROOT).endswith(
        "memrl-services/cann-bench-04a1e8a-l1-reference-evaluator-dupefix-v1"
    )
    assert harness.CANN_SOURCE_LEDGER_SHA256.startswith("1d50913f")
    assert harness.CANN_PUBLIC_LEDGER_SHA256.startswith("8aab69c3")
    assert harness.CANN_TEMPLATE_LEDGER_SHA256.startswith("b920eccf")
    assert len(harness.CANN_PUBLIC_LEDGER_SHA256) == 64
    assert (
        harness.EXPECTED_SNAPSHOT_HASH
        == "29b56d23e43bee41ba054991dd8ee060e4ed047b414c2ad9ae580eafc319f5a9"
    )
    assert harness.TASK_REFERENCE_POLICY == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1
    assert harness.FROZEN_COMMIT.startswith("04a1e8a")


def test_golden_visibility_allows_declared_references_only(harness: object, tmp_path: Path) -> None:
    reports = {
        task: _report(task, total=FIXTURE_CASE_COUNTS[task], failed=0) for task in FIXTURE_INSTANCES
    }
    _, config, _ = _cann_suite(tmp_path, reports=reports)
    forbidden, visible = harness.golden_visibility_hashes(config)
    assert forbidden == [_cann_sha(config.snapshot_root / "source" / "golden.py")]
    assert visible == sorted(
        _cann_sha(config.snapshot_root / "public-tasks" / task / "reference.py")
        for task in FIXTURE_INSTANCES
    )
    assert set(forbidden).isdisjoint(visible)


def _preflight_namespace(harness: object, tmp_path: Path) -> SimpleNamespace:
    reports = {
        task: _report(task, total=FIXTURE_CASE_COUNTS[task], failed=0) for task in FIXTURE_INSTANCES
    }
    suite, config, instances = _cann_suite(tmp_path, reports=reports)
    profile = harness.l1_profile("qwen", thinking=False, max_tokens=8192)
    specs = harness.p5.cann_tool_specs(suite, instances[0], expected_tools=harness.CANN_TOOLS)
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    preflight = harness.Preflight(
        provenance={},
        suite=suite,
        config=config,
        snapshot_hash=snapshot.snapshot_hash,
        instances=instances,
        golden_hashes=["ab" * 32],
        public_case_counts=harness.public_case_counts(config),
        run_id="l1-test",
        profile=profile,
        tool_specs=specs,
    )
    args = SimpleNamespace(experiment_id="l1-test", seed=20260731, instances=FIXTURE_INSTANCES)
    return SimpleNamespace(args=args, preflight=preflight, suite=suite, config=config)


def test_resolved_config_pins(
    harness: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(harness, "L1_INSTANCES", FIXTURE_INSTANCES)
    ns = _preflight_namespace(harness, tmp_path)
    resolved, evidence = harness.resolved_experiment(ns.args, ns.preflight)
    assert len(resolved.arms) == 1 and resolved.arms[0].arm_id == "A"
    assert resolved.epochs == 1 and resolved.replicates == 1
    assert resolved.instance_ids == list(FIXTURE_INSTANCES)
    config = resolved.arms[0].resolved_config
    assert config["runtime"]["plugin_id"] == "pi-sdk-openai-compatible-runtime"
    assert config["runtime"]["version"] == "0.1.0"
    assert config["runtime"]["profile_sha256"] == harness.profile_sha256(ns.preflight.profile)
    assert config["runtime"]["session_policy"]["fresh_session"] is True
    assert config["model"]["id"] == "Qwen3.6-27B"
    assert config["memory"]["profile_id"] == "no_memory_v1"
    assert config["static_knowledge"] == {"snapshot": "empty", "mode": "read_only"}
    assert config["tools"]["schema_hash"] == harness.p5.tool_specs_sha256(ns.preflight.tool_specs)
    assert (
        config["prompt"]["template_hash"]
        == hashlib.sha256(harness.SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()
    )
    assert {key: config["budget"][key] for key in harness.ENGINE_BUDGET} == harness.ENGINE_BUDGET
    assert config["task"]["suite_id"] == "cann_bench"
    assert config["task"]["snapshot_hash"] == ns.preflight.snapshot_hash
    assert [spec["name"] for spec in ns.preflight.tool_specs] == list(harness.CANN_TOOLS)
    assert evidence["tool_specs_sha256"] == config["tools"]["schema_hash"]
    assert evidence["budget_declaration"] == harness.BUDGET_DECLARATION
    assert "3 L1 instances" in evidence["schedule"]
    assert ns.preflight.public_case_counts == FIXTURE_CASE_COUNTS


def test_full_l1_harness_binds_independent_static_knowledge_factor(
    harness: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(harness, "L1_INSTANCES", FIXTURE_INSTANCES)
    ns = _preflight_namespace(harness, tmp_path)
    profile = (
        Path(__file__).parents[1]
        / "examples"
        / "static-knowledge"
        / "cann-9.0.0-ascend910b2-seed-v1"
        / "profile.json"
    )
    root, knowledge_snapshot = harness.resolve_static_knowledge(
        SimpleNamespace(
            static_knowledge_profile=profile,
            static_knowledge_root=tmp_path / "unused",
        )
    )
    config = ns.config.model_copy(
        update={
            "static_knowledge_root": root,
            "static_knowledge_snapshot": knowledge_snapshot,
        }
    )
    suite = harness.CANNBenchSuite()
    task_snapshot = suite.snapshot(config.model_dump(mode="json"))
    instances = list(suite.list_instances(task_snapshot))
    preflight = harness.Preflight(
        provenance={},
        suite=suite,
        config=config,
        snapshot_hash=task_snapshot.snapshot_hash,
        instances=instances,
        golden_hashes=["ab" * 32],
        public_case_counts=harness.public_case_counts(config),
        run_id="l1-static-test",
        profile=ns.preflight.profile,
        tool_specs=harness.p5.cann_tool_specs(
            suite,
            instances[0],
            expected_tools=harness.resolved_cann_tools(config),
        ),
    )
    resolved, _ = harness.resolved_experiment(ns.args, preflight)
    factor = resolved.arms[0].resolved_config["static_knowledge"]
    assert factor["snapshot"] == knowledge_snapshot.snapshot_hash
    assert factor["profile_id"] == "cann-9.0.0-ascend910b2-seed-v1"
    assert [spec["name"] for spec in preflight.tool_specs] == [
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
    # Static Knowledge is a separate factor and must not change Task data identity.
    assert task_snapshot.snapshot_hash == ns.preflight.snapshot_hash


# ---------------------------------------------------------------------------
# Fake Qwen runtime through the actual ExperimentRunner
# ---------------------------------------------------------------------------


def _openai_tools(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["input_schema"],
            },
        }
        for spec in specs
    ]


def _response_body(request_id: str, text: str, usage: tuple[int, int]) -> str:
    return json.dumps(
        {
            "id": request_id,
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
        }
    )


class FakeQwenRuntime:
    """Deterministic offline Qwen-shaped runtime driving the real gateway.

    Emits L1-pinned wire bytes (exact model/seed/cap/temperature/thinking and
    exactly the four CANN tool schemas on the first request), one real
    ``run_build {}`` through the Engine gateway, one paired continuation, and
    one terminal FINISHED. Every byte is a pure function of the request. One
    fresh instance is created per Episode by the runner's runtime factory.
    """

    def __init__(self, *, profile: Any, max_tokens: int) -> None:
        self._profile = profile
        self._max_tokens = max_tokens
        self.events: list[RuntimeEvent] = []

    @property
    def manifest(self) -> Any:
        from memrl.domain.plugin import PluginManifest, PluginSource

        return PluginManifest(
            plugin_id="pi-sdk-openai-compatible-runtime",
            version="0.1.0",
            interface_version="1",
            source=PluginSource(distribution="memrl.testing", source_hash="in-tree"),
            config_schema="fake_qwen/v1",
            capabilities=["raw_transport_logging", "tools", "usage"],
            deterministic=True,
            replayable=True,
            required_artifact_schemas=[],
        )

    def _emit(self, kind: RuntimeEventKind, payload: dict[str, Any]) -> RuntimeEvent:
        event = RuntimeEvent(kind=kind, payload=payload)
        self.events.append(event)
        return event

    def _request_body(
        self,
        request: AgentRunRequest,
        messages: list[dict[str, Any]],
        *,
        tools: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": "Qwen3.6-27B",
            "seed": request.seed,
            "max_tokens": self._max_tokens,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": self._profile.generation.thinking_enabled},
            "messages": messages,
        }
        if tools:
            body["tools"] = _openai_tools([spec.model_dump(mode="json") for spec in request.tools])
        return body

    def run(self, request: AgentRunRequest, tool_gateway: Any):  # type: ignore[no-untyped-def]
        episode_id = request.episode_id
        provider_call_id = f"call_{episode_id}:1"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "l1 fixture system"},
            *[{"role": message.role, "content": message.content} for message in request.messages],
        ]
        # Turn 1: first request carries exactly the four CANN tool schemas.
        first_id = f"{episode_id}:provider:1:attempt:1"
        yield self._emit(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": first_id,
                "attempt": 1,
                "body_base64": _b64(json.dumps(self._request_body(request, messages, tools=True))),
            },
        )
        yield self._emit(RuntimeEventKind.TURN_START, {"turn_index": 1})
        engine_call_id = f"{episode_id}:turn:1:tool:1"
        yield self._emit(
            RuntimeEventKind.TOOL_REQUEST,
            {"call_id": engine_call_id, "tool_name": "run_build", "arguments": {}},
        )
        output = tool_gateway.call("run_build", {}, call_id=engine_call_id)
        yield self._emit(
            RuntimeEventKind.TOOL_RESULT,
            {"call_id": engine_call_id, "output_text": output},
        )
        yield self._emit(
            RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            {
                "request_id": first_id,
                "attempt": 1,
                "body_base64": _b64(_response_body(first_id, "build", (100, 20))),
                "status": 200,
                "final": True,
            },
        )
        yield self._emit(
            RuntimeEventKind.USAGE,
            {"request_id": first_id, "input_tokens": 100, "output_tokens": 20},
        )
        # Turn 2: continuation with the stable provider tool id pair.
        continuation = [
            *messages,
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": provider_call_id,
                        "type": "function",
                        "function": {"name": "run_build", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": provider_call_id, "content": output},
        ]
        second_id = f"{episode_id}:provider:2:attempt:1"
        yield self._emit(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": second_id,
                "attempt": 1,
                "body_base64": _b64(
                    json.dumps(self._request_body(request, continuation, tools=False))
                ),
            },
        )
        yield self._emit(RuntimeEventKind.TURN_START, {"turn_index": 2})
        yield self._emit(
            RuntimeEventKind.MESSAGE,
            {"message": {"role": "assistant", "content": "done", "tool_call_id": None}},
        )
        yield self._emit(
            RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            {
                "request_id": second_id,
                "attempt": 1,
                "body_base64": _b64(_response_body(second_id, "done", (150, 30))),
                "status": 200,
                "final": True,
            },
        )
        yield self._emit(
            RuntimeEventKind.USAGE,
            {"request_id": second_id, "input_tokens": 150, "output_tokens": 30},
        )
        from memrl.contracts.runtime import AgentResult

        yield self._emit(
            RuntimeEventKind.FINISHED,
            {
                "result": AgentResult(
                    episode_id=episode_id,
                    final_text="done",
                    num_turns=2,
                    finish_reason="stop",
                ).model_dump(mode="json")
            },
        )


def _full_run(
    harness: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reports: dict[str, dict[str, Any] | None],
    exit_codes: dict[str, int] | None = None,
    budget: dict[str, Any] | None = None,
    instances: tuple[str, ...] = FIXTURE_INSTANCES,
) -> dict[str, Any]:
    """One actual multi-Episode ExperimentRunner schedule with fake Qwen runtimes."""
    from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory

    monkeypatch.setattr(harness, "L1_INSTANCES", FIXTURE_INSTANCES)
    if budget is not None:
        monkeypatch.setattr(harness, "ENGINE_BUDGET", budget)
    suite, config, listed = _cann_suite(tmp_path, reports=reports, exit_codes=exit_codes)
    profile = harness.l1_profile("qwen", thinking=False, max_tokens=8192)
    specs = harness.p5.cann_tool_specs(suite, listed[0], expected_tools=harness.CANN_TOOLS)
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    case_counts = harness.public_case_counts(config)
    preflight = harness.Preflight(
        provenance={},
        suite=suite,
        config=config,
        snapshot_hash=snapshot.snapshot_hash,
        instances=listed,
        golden_hashes=["ab" * 32],
        public_case_counts={instance: case_counts[instance] for instance in instances},
        run_id="l1-test",
        profile=profile,
        tool_specs=specs,
    )
    args = SimpleNamespace(experiment_id="l1-test", seed=20260731, instances=instances)
    resolved, _evidence = harness.resolved_experiment(args, preflight)
    runtimes: dict[str, FakeQwenRuntime] = {}

    def runtime_factory(scheduled: object, _instance: object) -> FakeQwenRuntime:
        runtime = FakeQwenRuntime(profile=profile, max_tokens=8192)
        runtimes[str(scheduled.episode_id)] = runtime  # type: ignore[attr-defined]
        return runtime

    runner = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "engine",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
        ),
        resolved=resolved,
        suite=suite,
        snapshot_config=config.model_dump(mode="json"),
    )
    assert len(runner.schedule) == len(instances)
    result = runner.run()
    assert set(runtimes) == {episode.episode_id for episode in runner.schedule}
    summary = result.runs[0]
    acceptance = harness.verify_acceptance(
        result=result,
        schedule=runner.schedule,
        trajectories={episode_id: runtime.events for episode_id, runtime in runtimes.items()},
        profile=profile,
        max_tokens=8192,
        expected_specs=specs,
        public_case_counts=preflight.public_case_counts,
        store_path=Path(summary.store_path),
        artifact_path=Path(summary.artifact_path),
        # The fixture config intentionally carries no NPU pre/post-flight
        # commands; the real harness pins them and uses the default True.
        require_npu_raws=False,
    )
    return {"result": result, "acceptance": acceptance, "runtimes": runtimes}


def _pass_reports() -> dict[str, dict[str, Any]]:
    return {
        task: _report(task, total=FIXTURE_CASE_COUNTS[task], failed=0) for task in FIXTURE_INSTANCES
    }


def test_full_runner_success_is_mechanism_accepted_and_all_tasks_passed(
    harness: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(harness, tmp_path, monkeypatch, reports=_pass_reports())
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["task_passed"] == dict.fromkeys(FIXTURE_INSTANCES, True)
    assert acceptance["build_succeeded"] == dict.fromkeys(FIXTURE_INSTANCES, True)
    assert acceptance["public_case_counts"] == FIXTURE_CASE_COUNTS
    assert acceptance["aggregate_metrics"] == {
        "case_pass_rate": 1.0,
        "pass_rate": 1.0,
        "red_line_violation_rate": 0.0,
    }
    assert acceptance["predicates"]["episodes"] == len(FIXTURE_INSTANCES)
    assert acceptance["predicates"]["arm_a_memory"] == "empty"
    statuses = {row["terminal_status"] for row in acceptance["per_episode"].values()}
    assert statuses == {"complete"}
    rewards = {row["reward"] for row in acceptance["per_episode"].values()}
    assert rewards == {1.0}


def test_full_runner_instances_subset_schedules_only_requested(
    harness: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(),
        instances=("sigmoid", "mish"),
    )
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["task_passed"] == {"sigmoid": True, "mish": True}
    assert acceptance["build_succeeded"] == {"sigmoid": True, "mish": True}
    assert acceptance["public_case_counts"] == {
        task: FIXTURE_CASE_COUNTS[task] for task in ("sigmoid", "mish")
    }
    assert acceptance["predicates"]["episodes"] == 2
    assert acceptance["predicates"]["checkpoints"] == 2
    assert acceptance["aggregate_metrics"] == {
        "case_pass_rate": 1.0,
        "pass_rate": 1.0,
        "red_line_violation_rate": 0.0,
    }
    assert len(outcome["result"].scheduled_episode_ids) == 2
    assert len(outcome["runtimes"]) == 2
    instances_run = [row["instance"] for row in acceptance["per_episode"].values()]
    assert sorted(instances_run) == ["mish", "sigmoid"]
    statuses = {row["terminal_status"] for row in acceptance["per_episode"].values()}
    assert statuses == {"complete"}


def test_full_runner_effective_failure_is_accepted_but_that_task_failed(
    harness: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports = _pass_reports()
    reports["mish"] = _report("mish", total=FIXTURE_CASE_COUNTS["mish"], failed=1)
    outcome = _full_run(harness, tmp_path, monkeypatch, reports=reports, exit_codes={"mish": 1})
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["task_passed"] == {"exp": True, "sigmoid": True, "mish": False}
    assert acceptance["build_succeeded"] == dict.fromkeys(FIXTURE_INSTANCES, True)
    total = sum(FIXTURE_CASE_COUNTS.values())
    assert acceptance["aggregate_metrics"]["case_pass_rate"] == (total - 1) / total
    assert acceptance["aggregate_metrics"]["pass_rate"] == 2 / 3
    by_instance = {row["instance"]: row for row in acceptance["per_episode"].values()}
    assert by_instance["mish"]["terminal_status"] == "effective_failure"
    assert by_instance["mish"]["reward"] == -1.0
    assert by_instance["exp"]["terminal_status"] == "complete"


def test_full_runner_infra_failure_rejects_mechanism(
    harness: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports: dict[str, dict[str, Any] | None] = _pass_reports()
    reports["sigmoid"] = None  # evaluator exits without one valid report
    outcome = _full_run(harness, tmp_path, monkeypatch, reports=reports)
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert acceptance["task_passed"]["sigmoid"] is False
    assert acceptance["task_passed"]["exp"] is True
    assert any("terminal status" in failure for failure in acceptance["failures"])
    assert any("infra" in failure for failure in acceptance["failures"])


def test_full_runner_budget_exhaustion_rejects_mechanism(
    harness: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    budget = {
        "max_agent_turns": 1,  # the fake trajectory needs two turns
        "max_input_tokens": 4_000_000,
        "max_output_tokens": 96_000,
        "max_tool_calls": 128,
        "max_wall_time_seconds": 3600.0,
    }
    outcome = _full_run(harness, tmp_path, monkeypatch, reports=_pass_reports(), budget=budget)
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert any("budget_exhausted" in failure for failure in acceptance["failures"])


# ---------------------------------------------------------------------------
# Verifier unit tests
# ---------------------------------------------------------------------------


def test_terminal_episode_failures(harness: object) -> None:
    assert harness.terminal_episode_failures(EpisodeStatus.COMPLETE, 1.0) == []
    assert harness.terminal_episode_failures(EpisodeStatus.EFFECTIVE_FAILURE, -1.0) == []
    assert harness.terminal_episode_failures(EpisodeStatus.COMPLETE, -1.0)
    assert harness.terminal_episode_failures(EpisodeStatus.EFFECTIVE_FAILURE, 1.0)
    assert harness.terminal_episode_failures(EpisodeStatus.COMPLETE, None)
    for status in (
        EpisodeStatus.INFRA_ERROR,
        EpisodeStatus.BUDGET_EXHAUSTED,
        EpisodeStatus.INVALID_LOG,
        EpisodeStatus.INVALID_PLUGIN,
        EpisodeStatus.CANCELLED,
    ):
        failures = harness.terminal_episode_failures(status, None)
        assert failures and status.value in failures[0]


def test_terminal_episode_failures_shaped_mapper_recomputes_from_outcome(
    harness: object,
) -> None:
    # terminal_reward_v2: a COMPLETE episode's acceptable reward is the
    # shaped mapping of its outcome, not exactly +1. Hand-computed:
    # operator_score 74.65133011833897 -> r = 2*74.651.../100 - 1 =
    # 0.4930266023667793 (the shaped-reward canary episode 1 value).
    from conftest import make_outcome
    from memrl.domain.outcome import FailureClass
    from memrl.engine.reward import ShapedTerminalRewardMapper

    mapper = ShapedTerminalRewardMapper()
    outcome = make_outcome(
        failure_class=FailureClass.SUCCESS,
        task_metrics={"operator_score": 74.65133011833897},
    )
    expected = 2 * 74.65133011833897 / 100 - 1  # 0.49302660236677953
    assert (
        harness.terminal_episode_failures(
            EpisodeStatus.COMPLETE, expected, reward_mapper=mapper, outcome=outcome
        )
        == []
    )
    # The stale binary predicate would have rejected this reward.
    assert harness.terminal_episode_failures(EpisodeStatus.COMPLETE, expected)
    # A mismatched recorded reward is still rejected under the mapper.
    assert harness.terminal_episode_failures(
        EpisodeStatus.COMPLETE, 1.0, reward_mapper=mapper, outcome=outcome
    )


def test_public_case_count_parser(harness: object, tmp_path: Path) -> None:
    good = tmp_path / "cases.yaml"
    good.write_text(
        "# public cases\n"
        "name: sigmoid\n"
        "cases:\n"
        "  - case_id: a\n"
        "    inputs:\n"
        "      - 1\n"
        "      - 2\n"
        "  - case_id: b\n"
        "  - case_id: c\n"
        "notes: keep\n",
        encoding="utf-8",
    )
    assert harness._public_case_count(good) == 3
    unindented = tmp_path / "unindented.yaml"
    unindented.write_text(
        "# frozen CANN shape\n"
        "cases:\n"
        "- operator: Sigmoid\n"
        "  case_id: 1\n"
        "  inputs:\n"
        "    - 1\n"
        "- operator: Sigmoid\n"
        "  case_id: 2\n",
        encoding="utf-8",
    )
    assert harness._public_case_count(unindented) == 2
    missing = tmp_path / "missing.yaml"
    missing.write_text("name: sigmoid\n", encoding="utf-8")
    with pytest.raises(harness.CANNBenchTaskError):
        harness._public_case_count(missing)
    empty = tmp_path / "empty.yaml"
    empty.write_text("cases:\nnotes: none\n", encoding="utf-8")
    with pytest.raises(harness.CANNBenchTaskError):
        harness._public_case_count(empty)
    with pytest.raises(harness.CANNBenchTaskError):
        harness._public_case_count(tmp_path / "absent.yaml")


def _outcome(case_ids: list[str], *, passed: int, failed: int, status: TaskStatus):
    total = passed + failed
    return OutcomeObservation(
        outcome_ref=OutcomeRef("ab" * 32),
        episode_id="ep-1",
        task_status=status,
        failure_class=(
            FailureClass.SUCCESS if status is TaskStatus.PASS else FailureClass.EFFECTIVE_FAILURE
        ),
        per_case_results=[
            CaseResult(
                case_id=case_id,
                status=TaskStatus.PASS if index < passed else TaskStatus.FAIL,
            )
            for index, case_id in enumerate(case_ids)
        ],
        task_metrics={
            "total_cases": float(total),
            "passed_cases": float(passed),
            "failed_cases": float(failed),
        },
    )


def test_verify_evaluator_report_counts(harness: object) -> None:
    case_ids = [f"sigmoid-case-{index}" for index in range(3)]
    report = _report("sigmoid", total=3, failed=0)
    outcome = _outcome(case_ids, passed=3, failed=0, status=TaskStatus.PASS)
    assert (
        harness.verify_evaluator_report(report, outcome, expected_cases=3, instance_id="sigmoid")
        == []
    )
    # Report count disagrees with the public cases.yaml count.
    public_mismatch = harness.verify_evaluator_report(
        report, outcome, expected_cases=4, instance_id="sigmoid"
    )
    assert any("public cases.yaml count" in failure for failure in public_mismatch)
    # Report counts disagree with the outcome.
    bad_outcome = _outcome(case_ids, passed=2, failed=1, status=TaskStatus.FAIL)
    assert harness.verify_evaluator_report(
        report, bad_outcome, expected_cases=3, instance_id="sigmoid"
    )
    # Duplicate case ids are rejected.
    duplicate = _report("sigmoid", total=3, failed=0)
    duplicate["operators"][0]["cases"][1]["case_id"] = "sigmoid-case-0"
    dup_outcome = _outcome(case_ids, passed=3, failed=0, status=TaskStatus.PASS)
    assert harness.verify_evaluator_report(
        duplicate, dup_outcome, expected_cases=3, instance_id="sigmoid"
    )
    empty_report = {
        "total_operators": 0,
        "total_cases": 0,
        "passed_cases": 0,
        "failed_cases": 0,
        "operators": [],
    }
    empty_outcome = _outcome([], passed=0, failed=0, status=TaskStatus.FAIL)
    empty_outcome = empty_outcome.model_copy(
        update={
            "task_metrics": {
                "total_cases": 3.0,
                "passed_cases": 0.0,
                "failed_cases": 3.0,
                "case_pass_rate": 0.0,
                "evaluator_reported_total_cases": 0.0,
                "case_execution_observed": 0.0,
                "target_operator_exposed": 0.0,
            }
        }
    )
    assert (
        harness.verify_evaluator_report(
            empty_report, empty_outcome, expected_cases=3, instance_id="sigmoid"
        )
        == []
    )


def test_episode_build_succeeded(harness: object) -> None:
    def _event(kind: RuntimeEventKind, payload: dict[str, Any]) -> RuntimeEvent:
        return RuntimeEvent(kind=kind, payload=payload)

    events = [
        _event(RuntimeEventKind.TOOL_REQUEST, {"call_id": "e1", "tool_name": "run_build"}),
        _event(
            RuntimeEventKind.TOOL_RESULT,
            {"call_id": "e1", "output_text": "build exit_code=0 timed_out=False\nok"},
        ),
    ]
    assert harness.episode_build_succeeded(events) is True
    failed = [
        _event(RuntimeEventKind.TOOL_REQUEST, {"call_id": "e1", "tool_name": "run_build"}),
        _event(
            RuntimeEventKind.TOOL_RESULT,
            {"call_id": "e1", "output_text": "build exit_code=1 timed_out=False\nno"},
        ),
    ]
    assert harness.episode_build_succeeded(failed) is False
    assert harness.episode_build_succeeded([]) is False


def test_budget_declaration_distinguishes_agent_time_cap(harness: object) -> None:
    """A wall-only profile is declared as an agent-time cap, not calibration."""

    def values(wall: float | None, turns: int | None = None) -> dict[str, float | int | None]:
        return {
            "max_agent_turns": turns,
            "max_input_tokens": None,
            "max_output_tokens": None,
            "max_tool_calls": None,
            "max_wall_time_seconds": wall,
        }

    uncapped = harness.selected_budget_declaration(argparse.Namespace(engine_budget=values(None)))
    assert uncapped == (
        "audited but uncapped per Episode; all five Registry budget values are null"
    )
    agent_time = harness.selected_budget_declaration(
        argparse.Namespace(engine_budget=values(14_400.0))
    )
    assert agent_time == (
        "audited per-Episode agent wall-time cap; the canonical ledger "
        "charge excludes persisted evaluator queue wait and the remaining "
        "four Registry budget values are null"
    )
    calibration = harness.selected_budget_declaration(
        argparse.Namespace(engine_budget=values(14_400.0, turns=128))
    )
    assert calibration == harness.BUDGET_DECLARATION


def test_resume_continuation_allows_attested_budget_profile_change(
    tmp_path: Path, harness: object
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    previous = {
        "budget_profile_id": "cann_leaderboard_agenttime_4h_v1",
        "budget_profile_sha256": "0" * 64,
        "snapshot_hash": "a" * 64,
        "run_id": "parent",
    }
    current = {
        **previous,
        "budget_profile_id": "cann_leaderboard_agenttime_5h_v1",
        "budget_profile_sha256": "1" * 64,
        "framework_runtime_sha256": "2" * 64,
        "run_id": "continuation",
    }
    provenance = evidence / "provenance.json"
    provenance.write_text(json.dumps(previous), encoding="utf-8")
    changed = [
        "budget_profile_id",
        "budget_profile_sha256",
        "framework_runtime_sha256",
    ]
    manifest = tmp_path / "continuation.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "continuation_id": "budget-5h-epoch2",
                "reason": "owner-directed wall-time cap raise for the grinder class",
                "parent_evidence_manifest_sha256": "5" * 64,
                "parent_workspace_manifest_sha256": "6" * 64,
                "parent_provenance_sha256": harness.p3.sha256(provenance.read_bytes()),
                "allowed_provenance_changes": changed,
                "previous_values": {key: previous.get(key) for key in changed},
                "current_values": {key: current[key] for key in changed},
            }
        ),
        encoding="utf-8",
    )

    attestation = harness.verify_resume_provenance(
        evidence, current, continuation_manifest=manifest
    )
    assert attestation is not None
    assert attestation["continuation_id"] == "budget-5h-epoch2"

    # An undeclared budget pin change (id moved without sha, or vice versa)
    # must still fail closed.
    partial = {**current, "budget_profile_sha256": "3" * 64}
    with pytest.raises(harness.CANNBenchTaskError, match="differs"):
        harness.verify_resume_provenance(evidence, partial)


def test_registry_defines_cann_agenttime_5h_budget_profile() -> None:
    from memrl.experiment.resources import load_resource_registry

    registry = load_resource_registry(
        Path(__file__).resolve().parents[1] / "configs" / "experiment-resources.v1.json"
    )
    resolved = registry.registry.budgets["cann_leaderboard_agenttime_5h_v1"]
    assert resolved.max_wall_time_seconds == 18000.0
    assert resolved.max_agent_turns is None


def test_resume_continuation_budget_change_covers_registry_consequence(
    tmp_path: Path, harness: object
) -> None:
    # Adding a budget profile edits the shared resource registry, which also
    # moves resource_registry_sha256 and the embedder provenance (it embeds
    # the registry hash). Both consequences are attestable with the budget.
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    previous = {
        "budget_profile_id": "cann_leaderboard_agenttime_4h_v1",
        "budget_profile_sha256": "0" * 64,
        "resource_registry_sha256": "1" * 64,
        "embedder": {
            "component_id": "openai_embedding_provider_v1",
            "resource_registry_sha256": "1" * 64,
        },
        "snapshot_hash": "a" * 64,
        "run_id": "parent",
    }
    current = {
        **previous,
        "budget_profile_id": "cann_leaderboard_agenttime_5h_v1",
        "budget_profile_sha256": "2" * 64,
        "resource_registry_sha256": "3" * 64,
        "embedder": {
            "component_id": "openai_embedding_provider_v1",
            "resource_registry_sha256": "3" * 64,
        },
        "run_id": "continuation",
    }
    provenance = evidence / "provenance.json"
    provenance.write_text(json.dumps(previous), encoding="utf-8")
    changed = [
        "budget_profile_id",
        "budget_profile_sha256",
        "embedder",
        "resource_registry_sha256",
    ]
    manifest = tmp_path / "continuation.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "continuation_id": "budget-5h-registry",
                "reason": "owner-directed budget raise; registry-side consequences attested",
                "parent_evidence_manifest_sha256": "5" * 64,
                "parent_workspace_manifest_sha256": "6" * 64,
                "parent_provenance_sha256": harness.p3.sha256(provenance.read_bytes()),
                "allowed_provenance_changes": changed,
                "previous_values": {key: previous.get(key) for key in changed},
                "current_values": {key: current[key] for key in changed},
            }
        ),
        encoding="utf-8",
    )
    attestation = harness.verify_resume_provenance(
        evidence, current, continuation_manifest=manifest
    )
    assert attestation is not None
    assert attestation["continuation_id"] == "budget-5h-registry"


@pytest.mark.parametrize("mutation", [None, "seed", "cap", "profile", "parent_hash", "timeout"])
def test_timeout_continuation_binds_only_timeout_and_derived_profile(
    tmp_path: Path, harness: object, mutation: str | None
) -> None:
    evidence = tmp_path / "timeout-evidence"
    evidence.mkdir()
    profile = harness.l1_profile("qwen", thinking=True, max_tokens=131072)
    parent_data = profile.model_dump(mode="json")
    parent_data["transport"]["request_timeout_seconds"] = 1800.0
    parent_profile = type(profile).model_validate(parent_data)
    previous = {
        "request": {
            "seed": 7,
            "per_response_max_tokens": 131072,
            "request_timeout_seconds": 1800.0,
            "profile_sha256": harness.profile_sha256(parent_profile),
        },
        "engine_budget": {"max_wall_time_seconds": 28800},
        "run_id": "parent",
    }
    provenance = evidence / "provenance.json"
    provenance.write_text(json.dumps(previous), encoding="utf-8")
    original = provenance.read_bytes()
    current = {
        **previous,
        "request": {
            **previous["request"],
            "request_timeout_seconds": 5400.0,
            "profile_sha256": harness.profile_sha256(profile),
        },
    }
    assert harness.verify_resume_provenance(evidence, previous) is None
    with pytest.raises(harness.CANNBenchTaskError, match="configuration differs"):
        harness.verify_resume_provenance(evidence, current)
    if mutation == "seed":
        current["request"]["seed"] = 8
    elif mutation == "cap":
        current["request"]["per_response_max_tokens"] = 40000
    elif mutation == "profile":
        data = profile.model_dump(mode="json")
        data["model"]["max_tokens"] = 40000
        profile = type(profile).model_validate(data)
        current["request"]["profile_sha256"] = harness.profile_sha256(profile)
    elif mutation == "timeout":
        current["request"]["request_timeout_seconds"] = 4500.0
    fields = ["request.profile_sha256", "request.request_timeout_seconds"]
    document = {
        "schema_version": 1,
        "continuation_id": "timeout-90m",
        "reason": "Owner approved 1800-to-5400 request timeout; episode remains 8h",
        "parent_evidence_manifest_sha256": "a" * 64,
        "parent_workspace_manifest_sha256": "b" * 64,
        "parent_provenance_sha256": harness.p3.sha256(original),
        "allowed_provenance_changes": fields,
        "previous_values": {key: previous["request"][key.split(".")[1]] for key in fields},
        "current_values": {key: current["request"][key.split(".")[1]] for key in fields},
    }
    if mutation == "parent_hash":
        document["parent_provenance_sha256"] = "0" * 64
    manifest = tmp_path / "timeout-continuation.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    if mutation is not None:
        with pytest.raises(harness.CANNBenchTaskError):
            harness.verify_resume_provenance(
                evidence, current, continuation_manifest=manifest, current_profile=profile
            )
    else:
        result = harness.verify_resume_provenance(
            evidence, current, continuation_manifest=manifest, current_profile=profile
        )
        assert result["effective_provenance"] == current
        assert result["effective_provenance"]["engine_budget"]["max_wall_time_seconds"] == 28800
        restarted = harness.verify_resume_provenance(
            evidence,
            {**current, "run_id": "new"},
            continuation_manifest=manifest,
            current_profile=profile,
        )
        assert restarted["effective_provenance_sha256"] == result["effective_provenance_sha256"]
    assert provenance.read_bytes() == original
