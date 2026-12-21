"""Focused offline tests for the P5 Qwen sigmoid Arm-A mechanism smoke.

Every test is offline: dry-run paths bomb the network/Worker/credential/
evaluator components, and the full ``ExperimentRunner`` coverage uses the
deterministic CANN fixture with a stubbed 20-case evaluator and a fake Qwen
runtime whose wire bytes are pure functions of the request. No real Qwen
inference, NPU, sandbox, or evaluator runs here.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import stat
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from memrl.contracts.runtime import (
    AgentMessage,
    AgentRunRequest,
    Budget,
    RuntimeEvent,
    RuntimeEventKind,
    ToolSpec,
)
from memrl.domain.outcome import (
    CaseResult,
    FailureClass,
    OutcomeObservation,
    OutcomeRef,
    TaskStatus,
)
from memrl.tasks.cann_bench import FROZEN_COMMIT, CANNBenchConfig, CANNBenchSuite
from memrl.testing.embeddings import HashEmbedder

HARNESS_PATH = (
    Path(__file__).resolve().parents[1]
    / "plugins"
    / "task-cann-bench"
    / "run_qwen_sigmoid_arm_a.py"
)


@pytest.fixture(scope="module")
def harness():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("run_qwen_sigmoid_arm_a_test", HARNESS_PATH)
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


def _cann_snapshot(root: Path) -> tuple[Path, str, str, str]:
    task = root / "public-tasks" / "sigmoid"
    template = root / "templates" / "direct-launch-sigmoid-v1"
    source = root / "source"
    task.mkdir(parents=True)
    template.mkdir(parents=True)
    source.mkdir()
    (source / "README.md").write_text("frozen evaluator fixture", encoding="utf-8")
    (source / "golden.py").write_text("# golden fixture\n", encoding="utf-8")
    (task / "desc.md").write_text("Implement sigmoid", encoding="utf-8")
    (task / "proto.yaml").write_text(
        "operator:\n"
        "  name: Sigmoid\n"
        "  formula: y = 1 / (1 + exp(-x))\n"
        "  schema: sigmoid(Tensor x) -> Tensor y\n",
        encoding="utf-8",
    )
    (task / "cases.yaml").write_text(
        "cases:\n" + "".join(f"- case_id: {case_id}\n" for case_id in range(1, 21)),
        encoding="utf-8",
    )
    (template / "build.sh").write_text("#!/bin/sh\necho build-ok", encoding="utf-8")
    (template / "CMakeLists.txt").write_text("project(cann_bench)", encoding="utf-8")
    (root / "FROZEN_COMMIT").write_text(FROZEN_COMMIT + "\n", encoding="utf-8")
    manifest = {
        "cann_bench_commit": FROZEN_COMMIT,
        "agent_visible_task_files": [
            "public-tasks/sigmoid/cases.yaml",
            "public-tasks/sigmoid/desc.md",
            "public-tasks/sigmoid/proto.yaml",
        ],
        "static_knowledge": "empty",
        "submission_template": "templates/direct-launch-sigmoid-v1",
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    source_hash = _cann_ledger(root / "source", root / "SOURCE.SHA256SUMS")
    public_hash = _cann_ledger(root / "public-tasks", root / "PUBLIC_TASKS.SHA256SUMS")
    template_hash = _cann_ledger(root / "templates", root / "TEMPLATES.SHA256SUMS")
    return root, source_hash, public_hash, template_hash


def _report(*, passed: int, failed: int) -> dict[str, Any]:
    total = passed + failed
    cases = [
        {
            "case_id": f"case-{index}",
            "status": "success" if index < passed else "fail",
        }
        for index in range(total)
    ]
    return {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "operators": [{"name": "sigmoid", "cases": cases}],
    }


def _evaluation_command(report: dict[str, Any] | None, exit_code: int = 0) -> list[str]:
    if report is None:
        program = f"import sys; sys.exit({exit_code})"
    else:
        encoded = json.dumps(report)
        program = (
            "import json,sys,pathlib; "
            f"(pathlib.Path(sys.argv[1])/'final.json').write_text({encoded!r}); "
            f"sys.exit({exit_code})"
        )
    return [sys.executable, "-c", program, "{report_dir}"]


def _cann_suite(
    tmp_path: Path, *, report: dict[str, Any] | None, exit_code: int = 0
) -> tuple[CANNBenchSuite, CANNBenchConfig, Any]:
    root, source_hash, public_hash, template_hash = _cann_snapshot(tmp_path / "snapshot")
    static = tmp_path / "static"
    static.mkdir()
    config = CANNBenchConfig(
        snapshot_root=root,
        workspace_root=tmp_path / "workspaces",
        static_knowledge_root=static,
        expected_source_ledger_sha256=source_hash,
        expected_public_ledger_sha256=public_hash,
        expected_template_ledger_sha256=template_hash,
        # Unsandboxed fixture build/evaluator; the real harness pins the
        # audited sandbox-build.sh and run-evaluator.sh launchers.
        build_command=["bash", "{submission}/build.sh"],
        allow_unsandboxed_build_for_tests=True,
        evaluation_command=_evaluation_command(report, exit_code),
        allow_unpinned_evaluator_for_tests=True,
    )
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = next(iter(suite.list_instances(snapshot)))
    return suite, config, instance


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
    monkey_targets = (source_hash, public_hash, template_hash)
    args = [
        "--experiment-id",
        "p5-offline-test",
        "--credential-source-dir",
        str(tmp_path / "credentials"),
        "--worker",
        str(worker),
        "--evidence-dir",
        str(tmp_path / "evidence"),
        "--workspace-root",
        str(tmp_path / "workspace"),
        "--expected-head",
        "a" * 40,
        "--package-lock",
        str(lock),
        "--p3-evidence-dir",
        str(p3_archive),
        "--p4-evidence-dir",
        str(p4_archive),
        "--snapshot-root",
        str(snapshot_root),
        "--static-knowledge-root",
        str(static),
        "--device-id",
        "0",
        *extra,
    ]
    return args, monkey_targets  # type: ignore[return-value]


def _patch_main_pins(
    monkeypatch: pytest.MonkeyPatch,
    harness: object,
    tmp_path: Path,
    ledger_hashes: tuple[str, str, str],
    p3_digest: str,
    p4_digest: str,
) -> None:
    """Offline pins shared by main() tests: git, ledger digests, workspace pin."""
    monkeypatch.setattr(harness, "_git_state", lambda: ("a" * 40, ""))
    monkeypatch.setattr(harness, "_is_ancestor", lambda commit: True)
    monkeypatch.setattr(harness, "CANN_SOURCE_LEDGER_SHA256", ledger_hashes[0])
    monkeypatch.setattr(harness, "CANN_PUBLIC_LEDGER_SHA256", ledger_hashes[1])
    monkeypatch.setattr(harness, "CANN_TEMPLATE_LEDGER_SHA256", ledger_hashes[2])
    monkeypatch.setattr(harness, "ACCEPTED_P3_LEDGER_SHA256", p3_digest)
    monkeypatch.setattr(harness, "ACCEPTED_P4_LEDGER_SHA256", p4_digest)
    # The CLI workspace (tmp_path/"workspace") is a strict descendant of this pin.
    monkeypatch.setattr(harness, "PINNED_WORKSPACE_ROOT", tmp_path)
    # Offline main() tests run from the macOS checkout under /Volumes; the
    # production guard itself is covered directly by test_operational_path_guard.
    monkeypatch.setattr(harness, "assert_operational_paths_allowed", lambda *_a: None)


# ---------------------------------------------------------------------------
# main() dry-run and failure-path evidence
# ---------------------------------------------------------------------------


def test_harness_dry_run_launches_nothing_and_never_reads_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    p3_archive, p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes = _cli_args(harness, tmp_path, p3_archive, p4_archive, "--dry-run")
    _patch_main_pins(monkeypatch, harness, tmp_path, ledger_hashes, p3_digest, p4_digest)
    monkeypatch.setattr(harness.p3, "validate_credential_source", lambda *_a: _FakeCredential())
    monkeypatch.setattr(harness.p3, "deployment_live_preflight", _bomb)
    monkeypatch.setattr(harness, "PiSdkAgentRuntime", _bomb)
    monkeypatch.setattr(harness, "CredentialBroker", _bomb)
    monkeypatch.setattr(harness, "run_experiment_phase", _bomb)
    assert harness.main(args) == 0
    evidence = tmp_path / "evidence"
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["dry_run"] and summary["passed"] and summary["failure"] is None
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["network"] == "not-opened" and plan["credential_bytes"] == "not-read"
    assert plan["worker"] == "not-launched" and plan["evaluator"] == "not-launched"
    assert plan["npu"] == "not-touched" and plan["sandbox"] == "not-launched"
    assert plan["request"]["seed"] == 20260731
    assert plan["request"]["per_response_max_tokens"] == 8192
    assert plan["request"]["thinking_enabled"] is True
    assert plan["request"]["request_timeout_seconds"] == 1800.0
    assert plan["engine_budget"] == {
        "max_agent_turns": 64,
        "max_input_tokens": 8000000,
        "max_output_tokens": 128000,
        "max_tool_calls": 160,
        "max_wall_time_seconds": 3600.0,
    }
    assert plan["task_limits"]["build_timeout_seconds"] == 900
    assert plan["task_limits"]["evaluation_timeout_seconds"] == 1800
    assert plan["task_limits"]["evaluator_operator_timeout_seconds"] == 1200
    assert plan["task_limits"]["max_write_bytes"] == 1_500_000
    assert plan["tools"] == list(harness.CANN_TOOLS)
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["accepted_p3_head_is_ancestor"] is True
    assert provenance["accepted_p4_head_is_ancestor"] is True
    assert provenance["p3_archive"]["archive_sha256sums_sha256"] == p3_digest
    assert provenance["p4_archive"]["archive_sha256sums_sha256"] == p4_digest
    assert provenance["static_knowledge"] == "empty"
    # Only evaluator answer files are forbidden; public/template source files
    # are intentionally allowed to collide with the preserved workspace.
    assert provenance["golden_hash_count"] == 1
    assert provenance["endpoint"] == harness.p3.ENDPOINT
    assert provenance["model"] == "Qwen3.6-27B"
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
    args, ledger_hashes = _cli_args(harness, tmp_path, p3_archive, p4_archive)
    _patch_main_pins(monkeypatch, harness, tmp_path, ledger_hashes, p3_digest, p4_digest)
    secret = "p5-offline-test-secret"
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
    assert acceptance["task_passed"] is False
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


def test_harness_rejects_nonfresh_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: object
) -> None:
    p3_archive, _p3_digest = _sealed_archive(tmp_path, "p3-archive")
    p4_archive, _p4_digest = _sealed_archive(tmp_path, "p4-archive")
    args, _ledger_hashes = _cli_args(harness, tmp_path, p3_archive, p4_archive, "--dry-run")
    monkeypatch.setattr(harness, "PINNED_WORKSPACE_ROOT", tmp_path)
    (tmp_path / "evidence").mkdir()
    with pytest.raises(SystemExit):
        harness.main(args)


# ---------------------------------------------------------------------------
# Profile / budget / resolved-config pins
# ---------------------------------------------------------------------------


def test_p5_profile_pins(harness: object) -> None:
    profile = harness.p5_profile("qwen", thinking=True, max_tokens=8192)
    data = profile.model_dump(mode="json")
    assert data["profile_id"] == "p5-real-qwen36-27b-on"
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
    assert data["transport"]["request_timeout_seconds"] == 1800.0
    assert data["transport"]["max_retries"] == 10
    assert data["transport"]["redirect_policy"] == "none"
    assert data["session"]["fresh_session"] == "required"
    assert data["session"]["pi_auto_retry"] == "enabled"
    assert data["generation"]["temperature"] == 0.0
    assert data["generation"]["seed_mode"] == "payload-hook"
    assert data["generation"]["thinking_enabled"] is True
    off = harness.p5_profile("qwen", thinking=False, max_tokens=4096)
    off_data = off.model_dump(mode="json")
    assert off_data["profile_id"] == "p5-real-qwen36-27b-off"
    assert off_data["generation"]["thinking_enabled"] is False
    assert off_data["model"]["max_tokens"] == 4096
    assert harness.profile_sha256(profile) != harness.profile_sha256(off)


def test_engine_budget_pins(harness: object) -> None:
    budget = harness.engine_budget()
    assert budget.max_agent_turns == 64
    assert budget.max_input_tokens == 8_000_000
    assert budget.max_output_tokens == 128_000
    assert budget.max_tool_calls == 160
    assert budget.max_wall_time_seconds == 3600.0


def test_operational_path_guard(harness: object, tmp_path: Path) -> None:
    private_root = tmp_path / "private"
    allowed = tmp_path / "data" / "tool.sh"
    allowed.parent.mkdir(parents=True)
    allowed.write_text("#!/bin/sh\n", encoding="utf-8")
    harness.assert_operational_paths_allowed([allowed], [private_root])
    forbidden = private_root / "checkout" / "tool.sh"
    forbidden.parent.mkdir(parents=True)
    forbidden.write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(ValueError, match="globally forbidden private prefix"):
        harness.assert_operational_paths_allowed([forbidden], [private_root])


def _preflight_namespace(harness: object, tmp_path: Path) -> SimpleNamespace:
    suite, config, instance = _cann_suite(tmp_path, report=_report(passed=20, failed=0))
    profile = harness.p5_profile("qwen", thinking=False, max_tokens=8192)
    specs = harness.cann_tool_specs(suite, instance)
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    preflight = harness.Preflight(
        provenance={},
        suite=suite,
        config=config,
        snapshot_hash=snapshot.snapshot_hash,
        instance=instance,
        golden_hashes=["ab" * 32],
        run_id="p5-test",
        profile=profile,
        tool_specs=specs,
    )
    args = SimpleNamespace(experiment_id="p5-test", seed=20260731)
    return SimpleNamespace(args=args, preflight=preflight, suite=suite, config=config)


def test_resolved_config_pins(harness: object, tmp_path: Path) -> None:
    ns = _preflight_namespace(harness, tmp_path)
    resolved, evidence = harness.resolved_experiment(ns.args, ns.preflight)
    assert len(resolved.arms) == 1 and resolved.arms[0].arm_id == "A"
    assert resolved.epochs == 1 and resolved.replicates == 1
    assert resolved.instance_ids == ["sigmoid"]
    config = resolved.arms[0].resolved_config
    assert config["runtime"]["plugin_id"] == "pi-sdk-openai-compatible-runtime"
    assert config["runtime"]["version"] == "0.1.0"
    assert config["runtime"]["profile_sha256"] == harness.profile_sha256(ns.preflight.profile)
    assert config["runtime"]["session_policy"]["fresh_session"] is True
    assert config["model"]["id"] == "Qwen3.6-27B"
    assert config["memory"]["profile_id"] == "no_memory_v1"
    assert config["static_knowledge"] == {"snapshot": "empty", "mode": "read_only"}
    assert config["tools"]["schema_hash"] == harness.tool_specs_sha256(ns.preflight.tool_specs)
    assert (
        config["prompt"]["template_hash"]
        == hashlib.sha256(harness.SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()
    )
    assert config["budget"]["max_agent_turns"] == 64
    assert config["task"]["suite_id"] == "cann_bench"
    assert config["task"]["snapshot_hash"] == ns.preflight.snapshot_hash
    # Exact four ToolSpecs are pinned, not the sandbox launcher hash.
    assert [spec["name"] for spec in ns.preflight.tool_specs] == list(harness.CANN_TOOLS)
    assert evidence["tool_specs_sha256"] == config["tools"]["schema_hash"]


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

    Emits P5-pinned wire bytes (exact model/seed/cap/temperature/thinking and
    exactly the four CANN tool schemas on the first request), one real
    ``run_build {}`` through the Engine gateway, one paired continuation, and
    one terminal FINISHED. Every byte is a pure function of the request.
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
        turn: int,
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
            {"role": "system", "content": "p5 fixture system"},
            *[{"role": message.role, "content": message.content} for message in request.messages],
        ]
        # Turn 1: first request carries exactly the four CANN tool schemas.
        first_id = f"{episode_id}:provider:1:attempt:1"
        yield self._emit(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": first_id,
                "attempt": 1,
                "body_base64": _b64(
                    json.dumps(self._request_body(request, 1, messages, tools=True))
                ),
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
                    json.dumps(self._request_body(request, 2, continuation, tools=False))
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
    harness: object, tmp_path: Path, *, report: dict[str, Any] | None, exit_code: int = 0
) -> dict[str, Any]:
    """One actual ExperimentRunner schedule with the fake Qwen runtime."""
    from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory

    suite, config, instance = _cann_suite(tmp_path, report=report, exit_code=exit_code)
    profile = harness.p5_profile("qwen", thinking=False, max_tokens=8192)
    specs = harness.cann_tool_specs(suite, instance)
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    preflight = harness.Preflight(
        provenance={},
        suite=suite,
        config=config,
        snapshot_hash=snapshot.snapshot_hash,
        instance=instance,
        golden_hashes=["ab" * 32],
        run_id="p5-test",
        profile=profile,
        tool_specs=specs,
    )
    args = SimpleNamespace(experiment_id="p5-test", seed=20260731)
    resolved, _evidence = harness.resolved_experiment(args, preflight)
    runtimes: list[FakeQwenRuntime] = []

    def runtime_factory(_scheduled: object, _instance: object) -> FakeQwenRuntime:
        runtime = FakeQwenRuntime(profile=profile, max_tokens=8192)
        runtimes.append(runtime)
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
    result = runner.run()
    assert len(runtimes) == 1
    summary = result.runs[0]
    acceptance = harness.verify_acceptance(
        result=result,
        trajectory=runtimes[0].events,
        profile=profile,
        max_tokens=8192,
        expected_specs=specs,
        store_path=Path(summary.store_path),
        artifact_path=Path(summary.artifact_path),
        # The fixture config intentionally carries no NPU pre/post-flight
        # commands; the real harness pins them and uses the default True.
        require_npu_raws=False,
    )
    return {"result": result, "acceptance": acceptance, "events": runtimes[0].events}


def test_full_runner_success_is_mechanism_accepted_and_task_passed(
    harness: object, tmp_path: Path
) -> None:
    outcome = _full_run(harness, tmp_path, report=_report(passed=20, failed=0))
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["task_passed"] is True
    assert acceptance["terminal_status"] == "complete"
    assert acceptance["reward"] == 1.0


def test_full_runner_effective_failure_is_mechanism_accepted_but_task_failed(
    harness: object, tmp_path: Path
) -> None:
    outcome = _full_run(harness, tmp_path, report=_report(passed=19, failed=1), exit_code=1)
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["task_passed"] is False
    assert acceptance["terminal_status"] == "effective_failure"
    assert acceptance["reward"] == -1.0


def test_full_runner_infra_failure_rejects_mechanism(harness: object, tmp_path: Path) -> None:
    outcome = _full_run(harness, tmp_path, report=None, exit_code=2)
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert acceptance["task_passed"] is False
    assert acceptance["terminal_status"] == "infra_error"
    assert any("terminal status" in failure for failure in acceptance["failures"])
    assert any("infra" in failure for failure in acceptance["failures"])


# ---------------------------------------------------------------------------
# Verifier unit tests
# ---------------------------------------------------------------------------


def _event(kind: RuntimeEventKind, payload: dict[str, Any]) -> RuntimeEvent:
    return RuntimeEvent(kind=kind, payload=payload)


def _wire_events(harness: object, *, max_tokens: int = 8192, attempt: int = 1):
    profile = harness.p5_profile("qwen", thinking=False, max_tokens=max_tokens)
    request = AgentRunRequest(
        episode_id="ep-1",
        messages=[AgentMessage(role="user", content="implement")],
        tools=[ToolSpec(name="run_build", description="build", input_schema={"type": "object"})],
        budget=Budget(max_agent_turns=32),
        seed=20260731,
    )
    body = {
        "model": "Qwen3.6-27B",
        "seed": 20260731,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "implement"}],
    }
    response = _response_body("ep-1:provider:1:attempt:1", "done", (10, 5))
    events = [
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {"request_id": "r1", "attempt": attempt, "body_base64": _b64(json.dumps(body))},
        ),
        _event(RuntimeEventKind.TURN_START, {"turn_index": 1}),
        _event(
            RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            {
                "request_id": "r1",
                "attempt": attempt,
                "body_base64": _b64(response),
                "status": 200,
                "final": True,
            },
        ),
        _event(
            RuntimeEventKind.USAGE, {"request_id": "r1", "input_tokens": 10, "output_tokens": 5}
        ),
        _event(
            RuntimeEventKind.FINISHED,
            {
                "result": {
                    "schema_version": 1,
                    "episode_id": "ep-1",
                    "final_text": "done",
                    "num_turns": 1,
                    "finish_reason": "stop",
                    "tool_calls": [],
                }
            },
        ),
    ]
    return profile, request, events


def test_verify_wire_accepts_pinned_shape(harness: object) -> None:
    profile, request, events = _wire_events(harness)
    assert harness.verify_wire(events, profile, request, max_tokens=8192) == []


def test_verify_wire_accepts_openai_reasoning_and_completion_token_fields(
    harness: object,
) -> None:
    profile, request, events = _wire_events(harness)
    document = profile.model_dump(mode="json")
    document["model"]["id"] = "example-reasoner"
    document["model"]["thinking_level"] = "max"
    document["model"]["compat"]["max_tokens_field"] = "max_completion_tokens"
    document["model"]["compat"]["thinking_format"] = "openai"
    document["generation"]["thinking_enabled"] = True
    document["generation"]["seed_mode"] = "unsupported"
    profile = harness.OpenAiCompatibleProfile.model_validate(document)
    body = {
        "model": "example-reasoner",
        "max_completion_tokens": 8192,
        "reasoning_effort": "max",
        "messages": [{"role": "user", "content": "implement"}],
    }
    events[0] = _event(
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        {"request_id": "r1", "attempt": 1, "body_base64": _b64(json.dumps(body))},
    )
    assert harness.verify_wire(events, profile, request, max_tokens=8192) == []


def test_verify_wire_rejects_noncontiguous_attempt_and_cap_overflow(harness: object) -> None:
    profile, request, events = _wire_events(harness, attempt=2)
    failures = harness.verify_wire(events, profile, request, max_tokens=8192)
    assert any("attempt" in failure for failure in failures)
    profile, request, events = _wire_events(harness)
    body = {
        "model": "Qwen3.6-27B",
        "seed": 20260731,
        "max_tokens": 8193,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "implement"}],
    }
    events[0] = _event(
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        {"request_id": "r1", "attempt": 1, "body_base64": _b64(json.dumps(body))},
    )
    failures = harness.verify_wire(events, profile, request, max_tokens=8192)
    assert any("max_tokens" in failure for failure in failures)


def test_verify_wire_accepts_bounded_retry_with_complete_evidence(harness: object) -> None:
    profile, request, events = _wire_events(harness)
    document = profile.model_dump(mode="json")
    document["transport"]["max_retries"] = 2
    profile = harness.OpenAiCompatibleProfile.model_validate(document)
    request_body = events[0].payload["body_base64"]
    success_body = events[2].payload["body_base64"]
    events = [
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "ep-1:provider:1:attempt:1",
                "attempt": 1,
                "body_base64": request_body,
            },
        ),
        _event(RuntimeEventKind.TURN_START, {"turn_index": 1}),
        _event(
            RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            {
                "request_id": "ep-1:provider:1:attempt:1",
                "attempt": 1,
                "body_base64": _b64(json.dumps({"error": {"type": "rate_limit"}})),
                "status": 429,
                "final": True,
            },
        ),
        _event(
            RuntimeEventKind.USAGE,
            {
                "request_id": "ep-1:provider:1:attempt:1",
                "input_tokens": 0,
                "output_tokens": 0,
            },
        ),
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "ep-1:provider:1:attempt:2",
                "attempt": 2,
                "body_base64": request_body,
            },
        ),
        _event(
            RuntimeEventKind.PROVIDER_RAW_RESPONSE,
            {
                "request_id": "ep-1:provider:1:attempt:2",
                "attempt": 2,
                "body_base64": success_body,
                "status": 200,
                "final": True,
            },
        ),
        _event(
            RuntimeEventKind.USAGE,
            {
                "request_id": "ep-1:provider:1:attempt:2",
                "input_tokens": 10,
                "output_tokens": 5,
            },
        ),
        events[-1],
    ]
    assert harness.verify_wire(events, profile, request, max_tokens=8192) == []


def test_verify_wire_rejects_usage_drift(harness: object) -> None:
    profile, request, events = _wire_events(harness)
    events[-1] = _event(
        RuntimeEventKind.USAGE, {"request_id": "r1", "input_tokens": 11, "output_tokens": 5}
    )
    failures = harness.verify_wire(events, profile, request, max_tokens=8192)
    assert any("Usage" in failure for failure in failures)


def test_verify_first_request_tools(harness: object, tmp_path: Path) -> None:
    suite, _config, instance = _cann_suite(tmp_path, report=None, exit_code=2)
    specs = harness.cann_tool_specs(suite, instance)
    good = _event(
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        {
            "request_id": "r1",
            "attempt": 1,
            "body_base64": _b64(json.dumps({"tools": _openai_tools(specs)})),
        },
    )
    assert harness.verify_first_request_tools([good], specs) == []
    bad_body = {"tools": _openai_tools(specs)[:3]}
    bad = _event(
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        {"request_id": "r1", "attempt": 1, "body_base64": _b64(json.dumps(bad_body))},
    )
    assert harness.verify_first_request_tools([bad], specs)
    tampered = _openai_tools(specs)
    tampered[0]["function"]["parameters"] = {"type": "object", "additionalProperties": True}
    drift = _event(
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        {"request_id": "r1", "attempt": 1, "body_base64": _b64(json.dumps({"tools": tampered}))},
    )
    assert any("schema mismatch" in f for f in harness.verify_first_request_tools([drift], specs))

    # Static Knowledge adds one resolved Task tool. Acceptance must validate
    # the supplied surface, not retain the legacy four-tool cardinality.
    static_specs = [
        *specs[:2],
        {
            "name": "grep",
            "description": "search ordinary text files",
            "input_schema": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
        *specs[2:],
    ]
    static_request = _event(
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        {
            "request_id": "r1",
            "attempt": 1,
            "body_base64": _b64(json.dumps({"tools": _openai_tools(static_specs)})),
        },
    )
    assert harness.verify_first_request_tools([static_request], static_specs) == []


def test_verify_tool_identity_pairs(harness: object) -> None:
    main_session = "ep-1:provider-session:main"
    child_session = "ep-1:provider-session:subagent:p1"
    events = [
        _event(RuntimeEventKind.TOOL_REQUEST, {"call_id": "e1", "tool_name": "run_build"}),
        _event(RuntimeEventKind.TOOL_RESULT, {"call_id": "e1", "output_text": "ok"}),
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "r1",
                "attempt": 1,
                "provider_session_id": main_session,
                "provider_session_kind": "main",
                "body_base64": _b64(json.dumps({"messages": []})),
            },
        ),
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "r2",
                "attempt": 1,
                "provider_session_id": main_session,
                "provider_session_kind": "main",
                "body_base64": _b64(
                    json.dumps(
                        {
                            "messages": [
                                {
                                    "role": "assistant",
                                    "tool_calls": [{"id": "p1", "function": {"name": "subagent"}}],
                                },
                                {"role": "tool", "tool_call_id": "p1", "content": "ok"},
                            ]
                        }
                    )
                ),
            },
        ),
        # This is the exact false-rejection shape from the CANNBot canary: a
        # fresh child Pi Session starts with system/user messages and therefore
        # has no inherited assistant tool call or tool-result message.
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "r3",
                "attempt": 1,
                "provider_session_id": child_session,
                "provider_session_kind": "subagent",
                "body_base64": _b64(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "system", "content": "role"},
                                {"role": "user", "content": "task"},
                            ]
                        }
                    )
                ),
            },
        ),
    ]
    assert harness.verify_tool_identity(events) == []
    locally_rejected_extra_role = [
        *events,
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "r4",
                "attempt": 1,
                "provider_session_id": main_session,
                "provider_session_kind": "main",
                "body_base64": _b64(
                    json.dumps(
                        {
                            "messages": [
                                {
                                    "role": "assistant",
                                    "tool_calls": [{"id": "p2", "function": {"name": "subagent"}}],
                                },
                                {
                                    "role": "tool",
                                    "tool_call_id": "p2",
                                    "content": (
                                        "workflow: expected CANNBot role none, received developer"
                                    ),
                                },
                            ]
                        }
                    )
                ),
            },
        ),
    ]
    assert harness.verify_tool_identity(locally_rejected_extra_role) == []
    final_child_without_later_main_history = [
        *events,
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "r4",
                "attempt": 1,
                "provider_session_id": "ep-1:provider-session:subagent:p-final",
                "provider_session_kind": "subagent",
                "body_base64": _b64(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "system", "content": "final reviewer"},
                                {"role": "user", "content": "task"},
                            ]
                        }
                    )
                ),
            },
        ),
    ]
    assert harness.verify_tool_identity(final_child_without_later_main_history) == []
    orphan = [
        *events[:2],
        events[2],
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "r2",
                "attempt": 1,
                "provider_session_id": main_session,
                "provider_session_kind": "main",
                "body_base64": _b64(
                    json.dumps(
                        {
                            "messages": [
                                {
                                    "role": "assistant",
                                    "tool_calls": [{"id": "p1", "function": {"name": "subagent"}}],
                                },
                                {"role": "tool", "tool_call_id": "other", "content": "ok"},
                            ]
                        }
                    )
                ),
            },
        ),
    ]
    assert harness.verify_tool_identity(orphan)

    partial_session_identity = [
        *events[:-1],
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "r3",
                "attempt": 1,
                "provider_session_id": child_session,
                "body_base64": _b64(json.dumps({"messages": []})),
            },
        ),
    ]
    assert any(
        "session" in failure.casefold()
        for failure in harness.verify_tool_identity(partial_session_identity)
    )
    legacy_subagent = [
        *events[:2],
        *[
            _event(
                RuntimeEventKind.PROVIDER_RAW_REQUEST,
                {
                    "request_id": str(event.payload["request_id"]),
                    "attempt": 1,
                    "body_base64": str(event.payload["body_base64"]),
                },
            )
            for event in events[2:]
        ],
    ]
    assert any(
        "no complete provider session" in failure.casefold()
        for failure in harness.verify_tool_identity(legacy_subagent)
    )
    wrong_session_mapping = [
        *events[:-1],
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                **events[-1].payload,
                "provider_session_id": "ep-1:provider-session:subagent:other",
            },
        ),
    ]
    assert any(
        "do not map one-to-one" in failure
        for failure in harness.verify_tool_identity(wrong_session_mapping)
    )

    duplicated_provider_ids = [
        *events[:3],
        _event(
            RuntimeEventKind.PROVIDER_RAW_REQUEST,
            {
                "request_id": "r2",
                "attempt": 1,
                "provider_session_id": main_session,
                "provider_session_kind": "main",
                "body_base64": _b64(
                    json.dumps(
                        {
                            "messages": [
                                {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {"id": "p1", "function": {"name": "subagent"}},
                                        {"id": "p1", "function": {"name": "subagent"}},
                                    ],
                                },
                                {"role": "tool", "tool_call_id": "p1", "content": "a"},
                                {"role": "tool", "tool_call_id": "p1", "content": "b"},
                            ]
                        }
                    )
                ),
            },
        ),
        events[-1],
    ]
    assert any(
        "do not pair exactly" in failure
        for failure in harness.verify_tool_identity(duplicated_provider_ids)
    )


def test_verify_build_success(harness: object) -> None:
    events = [
        _event(RuntimeEventKind.TOOL_REQUEST, {"call_id": "e1", "tool_name": "run_build"}),
        _event(
            RuntimeEventKind.TOOL_RESULT,
            {"call_id": "e1", "output_text": "build exit_code=0 timed_out=False\nok"},
        ),
    ]
    assert harness.verify_build_success(events) == []
    failed = [
        _event(RuntimeEventKind.TOOL_REQUEST, {"call_id": "e1", "tool_name": "run_build"}),
        _event(
            RuntimeEventKind.TOOL_RESULT,
            {"call_id": "e1", "output_text": "build exit_code=1 timed_out=False\nno"},
        ),
    ]
    assert harness.verify_build_success(failed)
    assert harness.verify_build_success([])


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


def test_verify_evaluator_report(harness: object) -> None:
    report = _report(passed=20, failed=0)
    case_ids = [f"case-{index}" for index in range(20)]
    outcome = _outcome(case_ids, passed=20, failed=0, status=TaskStatus.PASS)
    assert harness.verify_evaluator_report(report, outcome) == []
    short = _report(passed=19, failed=0)
    short_outcome = _outcome(case_ids[:19], passed=19, failed=0, status=TaskStatus.PASS)
    assert harness.verify_evaluator_report(short, short_outcome)
    mismatch = _report(passed=19, failed=1)
    bad_outcome = _outcome(case_ids, passed=20, failed=0, status=TaskStatus.PASS)
    assert harness.verify_evaluator_report(mismatch, bad_outcome)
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
                "total_cases": 20.0,
                "passed_cases": 0.0,
                "failed_cases": 20.0,
                "case_pass_rate": 0.0,
                "evaluator_reported_total_cases": 0.0,
                "case_execution_observed": 0.0,
                "target_operator_exposed": 0.0,
            }
        }
    )
    assert harness.verify_evaluator_report(empty_report, empty_outcome) == []


def _tar_blob(members: list[tuple[str, bytes, str]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data, kind in members:
            if kind == "file":
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            else:
                info = tarfile.TarInfo(name)
                info.type = tarfile.SYMTYPE
                info.linkname = "target"
                archive.addfile(info)
    return buffer.getvalue()


def test_tar_member_safety(harness: object) -> None:
    clean = _tar_blob([("final/report.json", b"{}", "file")])
    assert harness._tar_member_failures(clean, "report") == []
    traversal = _tar_blob([("../evil", b"x", "file")])
    assert harness._tar_member_failures(traversal, "report")
    symlink = _tar_blob([("link", b"", "symlink")])
    assert harness._tar_member_failures(symlink, "report")
    duplicate = _tar_blob([("a.txt", b"1", "file"), ("a.txt", b"2", "file")])
    assert harness._tar_member_failures(duplicate, "report")
