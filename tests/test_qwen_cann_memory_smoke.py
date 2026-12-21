"""Focused offline tests for the two-Episode Qwen CANN Memory mechanism smoke.

Every test is offline: dry-run paths bomb the network/Worker/credential/
evaluator components, and the full ``ExperimentRunner`` coverage reuses the
L1 multi-task deterministic CANN fixture (two fake L1 tasks: sigmoid, mish)
with stubbed per-task evaluators and a fake Qwen runtime whose wire bytes are
pure functions of the request and which injects the rendered memory context
into the first-turn system prompt. No real Qwen inference, NPU, sandbox, or
evaluator runs here.
"""

from __future__ import annotations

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
from memrl.domain.events import EventType

HARNESS_PATH = (
    Path(__file__).resolve().parents[1]
    / "plugins"
    / "task-cann-bench"
    / "run_qwen_cann_memory_smoke.py"
)
L1_TEST_PATH = Path(__file__).resolve().parent / "test_qwen_cann_l1_arm_a.py"

FIXTURE_INSTANCES = ("sigmoid", "mish")
FIXTURE_CASE_COUNTS = {"sigmoid": 3, "mish": 4}


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def harness() -> Any:
    return _load(HARNESS_PATH, "run_qwen_cann_memory_smoke_test")


@pytest.fixture(scope="module")
def l1test() -> Any:
    return _load(L1_TEST_PATH, "test_qwen_cann_l1_arm_a_fixtures")


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _cann_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cli_args(
    l1test: Any, tmp_path: Path, p3_archive: Path, p4_archive: Path, *extra: str
) -> tuple[list[str], tuple[str, str, str], Path, Path]:
    """L1 CLI shape plus the two-instance fixture snapshot; extras appended."""
    args, _ledger_hashes, _snapshot_root, static = l1test._cli_args(
        SimpleNamespace(), tmp_path, p3_archive, p4_archive, "--dry-run"
    )
    # l1test._cli_args binds its own 3-instance fixture; rebuild a 2-instance
    # snapshot for this harness instead.
    snapshot_root, source_hash, public_hash, template_hash = l1test._cann_snapshot(
        tmp_path / "snapshot2", FIXTURE_INSTANCES, FIXTURE_CASE_COUNTS
    )
    replaced: list[str] = []
    skip_next = False
    for token in args:
        if skip_next:
            skip_next = False
            continue
        if token == "--snapshot-root":
            replaced.extend([token, str(snapshot_root)])
            skip_next = True
            continue
        replaced.append(token)
    # drop the trailing --dry-run unless re-supplied in extra
    if "--dry-run" in replaced and "--dry-run" not in extra:
        replaced.remove("--dry-run")
    return replaced + list(extra), (source_hash, public_hash, template_hash), snapshot_root, static


def _patch_main_pins(
    monkeypatch: pytest.MonkeyPatch,
    harness: Any,
    l1test: Any,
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
        l1test._fixture_snapshot_hash(harness, snapshot_root, static, tmp_path),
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test, tmp_path, p3_archive, p4_archive, "--dry-run"
    )
    _patch_main_pins(
        monkeypatch,
        harness,
        l1test,
        tmp_path,
        ledger_hashes,
        snapshot_root,
        static,
        p3_digest,
        p4_digest,
    )
    monkeypatch.setattr(
        harness.p3, "validate_credential_source", lambda *_a: l1test._FakeCredential()
    )
    monkeypatch.setattr(harness.p3, "deployment_live_preflight", l1test._bomb)
    monkeypatch.setattr(harness, "PiSdkAgentRuntime", l1test._bomb)
    monkeypatch.setattr(harness, "CredentialBroker", l1test._bomb)
    monkeypatch.setattr(harness, "run_experiment_phase", l1test._bomb)
    assert harness.main(args) == 0
    evidence = tmp_path / "evidence"
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["dry_run"] and summary["passed"] and summary["failure"] is None
    assert summary["acceptance"] == {"mechanism_accepted": None}
    assert summary["scanner_passed"] is True
    assert summary["scanner_status"] == "clean"
    assert summary["scanner_blocking"] is False
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["network"] == "not-opened" and plan["credential_bytes"] == "not-read"
    assert plan["worker"] == "not-launched" and plan["evaluator"] == "not-launched"
    assert plan["npu"] == "not-touched" and plan["sandbox"] == "not-launched"
    assert plan["arm"] == "C"
    assert plan["memory_profile_id"] == "memrl_value_v1"
    assert plan["memory_former_component_id"] == "cann_evidence_capsule_v1"
    assert plan["monte_carlo_alpha"] == 0.1 and plan["q_init"] == 0.5
    assert plan["instances"] == list(FIXTURE_INSTANCES)
    assert plan["snapshot_instances"] == list(FIXTURE_INSTANCES)
    assert plan["embedder"]["model_id"] == "smoke-overlap-embedder"
    assert plan["request"]["seed"] == 20260731
    assert plan["request"]["per_response_max_tokens"] == 8192
    assert plan["request"]["thinking_enabled"] is True
    assert plan["request"]["request_timeout_seconds"] == 5400.0
    assert plan["engine_budget"] == harness.l1.ENGINE_BUDGET
    assert plan["budget_declaration"] == harness.BUDGET_DECLARATION
    assert "calibration" in plan["budget_declaration"]
    assert plan["task_limits"]["build_timeout_seconds"] == 900
    assert plan["task_limits"]["evaluation_timeout_seconds"] == 1800
    assert plan["task_limits"]["evaluator_operator_timeout_seconds"] == 1200
    assert plan["tools"] == list(harness.CANN_TOOLS)
    assert plan["public_case_counts"] == FIXTURE_CASE_COUNTS
    assert "2 L1 instances x arm C x epoch 1 x replicate 1" in plan["schedule"]
    assert "(2 total)" in plan["evaluator_invocation"]
    assert "null retrieval" in plan["memory_invariants"]["episode_1"]
    assert "Monte Carlo" in plan["memory_invariants"]["arm_c"]
    assert plan["snapshot_hash"] == plan["expected_snapshot_hash"]
    assert plan["task_reference_policy"] == harness.l1.TASK_REFERENCE_POLICY
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["git_dirty"] is True
    assert provenance["deployment_id"] == "qwen36_tp8_legacy_v1"
    assert provenance["budget_profile_id"] == "full_l1_calibration_v1"
    assert "p3_archive" not in provenance and "p4_archive" not in provenance
    assert provenance["static_knowledge"] == "empty"
    assert provenance["arm"] == "C"
    assert provenance["memory_profile_id"] == "memrl_value_v1"
    assert provenance["memory_former_component_id"] == "cann_evidence_capsule_v1"
    assert provenance["monte_carlo_alpha"] == 0.1 and provenance["q_init"] == 0.5
    assert provenance["scheduled_instances"] == list(FIXTURE_INSTANCES)
    assert provenance["public_case_counts"] == FIXTURE_CASE_COUNTS
    assert provenance["golden_hash_count"] == 1
    assert provenance["visible_reference_hash_count"] == len(FIXTURE_INSTANCES)
    assert provenance["task_reference_policy"] == harness.l1.TASK_REFERENCE_POLICY
    assert provenance["endpoint"] == harness.p3.ENDPOINT
    assert provenance["model"] == "Qwen3.6-27B"
    assert provenance["frozen_commit"] == harness.FROZEN_COMMIT
    assert not (tmp_path / "evidence" / "engine").exists()
    # Both roots are sealed with exact-set ledgers and self digests.
    for root in (evidence, tmp_path / "workspace"):
        assert (root / "SHA256SUMS").is_file()
        sealed = (root / "SHA256SUMS").read_bytes()
        self_digest = (root / "SHA256SUMS.sha256").read_text()
        assert self_digest == f"{hashlib.sha256(sealed).hexdigest()}  SHA256SUMS\n"
        assert stat.S_IMODE(root.stat().st_mode) == 0o500
    assert stat.S_IMODE((evidence / "summary.json").stat().st_mode) == 0o400


def test_harness_dry_run_arm_b_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test, tmp_path, p3_archive, p4_archive, "--dry-run", "--arm", "B"
    )
    _patch_main_pins(
        monkeypatch,
        harness,
        l1test,
        tmp_path,
        ledger_hashes,
        snapshot_root,
        static,
        p3_digest,
        p4_digest,
    )
    monkeypatch.setattr(
        harness.p3, "validate_credential_source", lambda *_a: l1test._FakeCredential()
    )
    monkeypatch.setattr(harness.p3, "deployment_live_preflight", l1test._bomb)
    monkeypatch.setattr(harness, "run_experiment_phase", l1test._bomb)
    assert harness.main(args) == 0
    plan = json.loads((tmp_path / "evidence" / "plan.json").read_text())
    assert plan["arm"] == "B"
    assert plan["memory_profile_id"] == "similarity_memory_v1"
    assert plan["memory_former_component_id"] == "cann_evidence_capsule_v1"
    assert "2 L1 instances x arm B x epoch 1 x replicate 1" in plan["schedule"]
    assert "no credit" in plan["memory_invariants"]["arm_b"]


def test_harness_failure_still_writes_acceptance_scans_and_seals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(l1test, tmp_path, p3_archive, p4_archive)
    _patch_main_pins(
        monkeypatch,
        harness,
        l1test,
        tmp_path,
        ledger_hashes,
        snapshot_root,
        static,
        p3_digest,
        p4_digest,
    )
    secret = "memory-smoke-offline-test-secret"
    monkeypatch.setattr(
        harness.p3,
        "validate_credential_source",
        lambda *_a: l1test._FakeCredential(secret + "\n"),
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


def test_harness_rejects_nonfresh_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, _p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, _p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, _ledger, _snap, _static = _cli_args(l1test, tmp_path, p3_archive, p4_archive, "--dry-run")
    monkeypatch.setattr(harness.p5, "PINNED_WORKSPACE_ROOT", tmp_path)
    (tmp_path / "evidence").mkdir()
    with pytest.raises(SystemExit):
        harness.main(args)


def test_harness_rejects_bad_instances(harness: Any) -> None:
    for bad in ("sigmoid", "sigmoid,sigmoid", "mish,sigmoid", "sigmoid,unknown", "sigmoid,"):
        with pytest.raises(ValueError):
            harness.parse_instances(bad)
    assert harness.parse_instances("sigmoid,mish") == ["sigmoid", "mish"]
    assert harness.parse_instances(" sigmoid , mish ") == ["sigmoid", "mish"]


# ---------------------------------------------------------------------------
# Profile / budget / resolved-config pins
# ---------------------------------------------------------------------------


def test_smoke_profile_pins(harness: Any) -> None:
    profile = harness.smoke_profile("qwen", thinking=True, max_tokens=8192)
    data = profile.model_dump(mode="json")
    assert data["profile_id"] == "cann-memory-smoke-qwen36-27b-on"
    assert data["provider"]["base_url"] == harness.p3.ENDPOINT
    assert data["provider"]["credential_id"] == "qwen"
    assert data["model"]["id"] == "Qwen3.6-27B"
    assert data["model"]["context_window"] == 262144
    assert data["model"]["max_tokens"] == 8192
    assert data["transport"]["request_timeout_seconds"] == 5400.0
    assert data["transport"]["max_retries"] == 10
    assert data["session"]["fresh_session"] == "required"
    assert data["generation"]["temperature"] == 0.0
    assert data["generation"]["seed_mode"] == "payload-hook"
    assert data["generation"]["thinking_enabled"] is True
    off = harness.smoke_profile("qwen", thinking=False, max_tokens=4096)
    off_data = off.model_dump(mode="json")
    assert off_data["profile_id"] == "cann-memory-smoke-qwen36-27b-off"
    assert off_data["generation"]["thinking_enabled"] is False
    assert off_data["model"]["max_tokens"] == 4096
    assert harness.profile_sha256(profile) != harness.profile_sha256(off)


def test_engine_budget_and_arm_pins(harness: Any) -> None:
    budget = harness.engine_budget()
    assert budget.model_dump(mode="json") == {"schema_version": 1, **harness.l1.ENGINE_BUDGET}
    assert harness.l1.DEFAULT_BUDGET_PROFILE_ID == "full_l1_calibration_v1"
    assert "calibration" in harness.BUDGET_DECLARATION
    assert harness.DEFAULT_ARM == "C"
    assert harness.DEFAULT_INSTANCES == ("sigmoid", "mish")
    assert harness.ARM_PROFILE_IDS == {"B": "similarity_memory_v1", "C": "memrl_value_v1"}
    assert harness.FORMER_COMPONENT_ID == "cann_evidence_capsule_v1"
    assert harness.FORMER_PAYLOAD_SCHEMA == "cann_evidence_capsule/v2"
    assert harness.MONTE_CARLO_ALPHA == 0.1
    assert harness.Q_INIT == 0.5
    # Full-L1 snapshot defaults/pins are inherited from the L1 harness.
    assert harness.EXPECTED_SNAPSHOT_HASH == harness.l1.EXPECTED_SNAPSHOT_HASH
    assert harness.DEFAULT_SNAPSHOT_ROOT == harness.l1.DEFAULT_SNAPSHOT_ROOT
    assert harness.L1_INSTANCES == harness.l1.L1_INSTANCES
    assert harness.ENGINE_BUDGET == harness.l1.ENGINE_BUDGET
    embedder = harness.SmokeEmbedder()
    assert embedder.dimension == 1 and embedder.normalized is True
    assert embedder.embed("any non empty text") == [1.0]
    assert embedder.embed("") == [0.0]


def _preflight_namespace(harness: Any, l1test: Any, tmp_path: Path) -> SimpleNamespace:
    reports = {
        task: l1test._report(task, total=FIXTURE_CASE_COUNTS[task], failed=0)
        for task in FIXTURE_INSTANCES
    }
    suite, config, instances = l1test._cann_suite(
        tmp_path, reports=reports, instances=FIXTURE_INSTANCES, case_counts=FIXTURE_CASE_COUNTS
    )
    profile = harness.smoke_profile("qwen", thinking=False, max_tokens=8192)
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
        run_id="mem-smoke-test",
        profile=profile,
        tool_specs=specs,
    )
    args = SimpleNamespace(
        experiment_id="mem-smoke-test", seed=20260731, arm="C", instances=list(FIXTURE_INSTANCES)
    )
    return SimpleNamespace(args=args, preflight=preflight, suite=suite, config=config)


@pytest.mark.parametrize("arm,profile_id", [("B", "similarity_memory_v1"), ("C", "memrl_value_v1")])
def test_resolved_config_declares_former_and_arm(
    harness: Any,
    l1test: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: str,
    profile_id: str,
) -> None:
    monkeypatch.setattr(harness, "L1_INSTANCES", FIXTURE_INSTANCES)
    ns = _preflight_namespace(harness, l1test, tmp_path)
    ns.args.arm = arm
    resolved, evidence = harness.resolved_experiment(ns.args, ns.preflight)
    assert len(resolved.arms) == 1 and resolved.arms[0].arm_id == arm
    assert resolved.epochs == 1 and resolved.replicates == 1
    assert resolved.instance_ids == list(FIXTURE_INSTANCES)
    config = resolved.arms[0].resolved_config
    assert config["runtime"]["plugin_id"] == "pi-sdk-openai-compatible-runtime"
    assert config["runtime"]["version"] == "0.1.0"
    assert config["runtime"]["profile_sha256"] == harness.profile_sha256(ns.preflight.profile)
    assert config["runtime"]["session_policy"]["fresh_session"] is True
    assert config["model"]["id"] == "Qwen3.6-27B"
    assert config["memory"]["profile_id"] == profile_id
    assert config["memory"]["former"] == {
        "component_id": "cann_evidence_capsule_v1",
        "reflection": {
            "mode": "llm",
            "model_source": "experiment_model",
            "prompt_id": "cann_post_verifier_reflection_v2",
        },
    }
    assert config["static_knowledge"] == {"snapshot": "empty", "mode": "read_only"}
    assert config["budget"]["max_agent_turns"] == 96
    assert config["task"]["snapshot_hash"] == ns.preflight.snapshot_hash
    assert evidence["memory_former_component_id"] == "cann_evidence_capsule_v1"
    assert evidence["arm"] == arm
    assert "2 L1 instances" in evidence["schedule"]
    # The declared Former leaf resolves to the real CANNEvidenceCapsuleFormer
    # through the same gate the runner uses (A/B/C comparability wiring).
    from memrl.experiment.runner import _resolve_former
    from memrl.memory.formers import CANNEvidenceCapsuleFormer

    former = _resolve_former(resolved.arms[0], config["memory"])
    assert isinstance(former, CANNEvidenceCapsuleFormer)
    assert former.component_id == "cann_evidence_capsule_v1"


# ---------------------------------------------------------------------------
# Fake Qwen runtime through the actual ExperimentRunner
# ---------------------------------------------------------------------------


REFLECTION_TEXT = json.dumps(
    {
        "outcome_assessment": "partial_success",
        "summary": "The build path worked, while the final verifier result controls acceptance.",
        "what_worked": ["The submission reached a successful build."],
        "what_failed": ["Any failed verifier cases remain unresolved."],
        "root_causes": ["The remaining issue is likely in operator semantics or edge cases."],
        "error_fix_lessons": ["Use each build result to validate the immediately preceding edit."],
        "reusable_strategy": ["Iterate from build correctness to verifier edge cases."],
        "avoid": ["Do not equate a successful build with verifier success."],
        "next_attempt": ["Inspect failed case shapes and revise the smallest relevant code path."],
    },
    sort_keys=True,
)


class MemoryFakeQwenRuntime:
    """Deterministic offline Qwen-shaped runtime that injects memory context.

    Same wire behavior as the L1 fixture runtime (L1-pinned wire bytes, one
    real ``run_build {}``, one paired continuation, one terminal FINISHED),
    plus the real Runtime's memory behavior: the explicitly delimited
    ``memory_context.injected_text`` is merged into the first-turn system
    prompt. ``inject_memory=False`` models a broken runtime that drops the
    injection and must be rejected by acceptance.
    """

    def __init__(self, *, profile: Any, max_tokens: int, inject_memory: bool = True) -> None:
        self._profile = profile
        self._max_tokens = max_tokens
        self._inject_memory = inject_memory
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
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": spec["name"],
                        "description": spec["description"],
                        "parameters": spec["input_schema"],
                    },
                }
                for spec in [spec.model_dump(mode="json") for spec in request.tools]
            ]
        return body

    def run(self, request: AgentRunRequest, tool_gateway: Any):  # type: ignore[no-untyped-def]
        episode_id = request.episode_id
        if not request.tools:
            messages = [
                {"role": message.role, "content": message.content} for message in request.messages
            ]
            request_id = f"{episode_id}:provider:reflection:attempt:1"
            yield self._emit(
                RuntimeEventKind.PROVIDER_RAW_REQUEST,
                {
                    "request_id": request_id,
                    "attempt": 1,
                    "body_base64": _b64(
                        json.dumps(self._request_body(request, messages, tools=False))
                    ),
                },
            )
            yield self._emit(RuntimeEventKind.TURN_START, {"turn_index": 1})
            yield self._emit(
                RuntimeEventKind.MESSAGE,
                {
                    "message": {
                        "role": "assistant",
                        "content": REFLECTION_TEXT,
                        "tool_call_id": None,
                    }
                },
            )
            yield self._emit(
                RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                {
                    "request_id": request_id,
                    "attempt": 1,
                    "body_base64": _b64(_response_body(request_id, REFLECTION_TEXT, (200, 80))),
                    "status": 200,
                    "final": True,
                },
            )
            yield self._emit(
                RuntimeEventKind.USAGE,
                {"request_id": request_id, "input_tokens": 200, "output_tokens": 80},
            )
            from memrl.contracts.runtime import AgentResult

            yield self._emit(
                RuntimeEventKind.FINISHED,
                {
                    "result": AgentResult(
                        episode_id=episode_id,
                        final_text=REFLECTION_TEXT,
                        num_turns=1,
                        finish_reason="stop",
                    ).model_dump(mode="json")
                },
            )
            return
        provider_call_id = f"call_{episode_id}:1"
        system_text = "memory smoke fixture system"
        if (
            self._inject_memory
            and request.memory_context is not None
            and request.memory_context.injected_text
        ):
            system_text = f"{system_text}\n\n{request.memory_context.injected_text}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_text},
            *[{"role": message.role, "content": message.content} for message in request.messages],
        ]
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


def _response_body(request_id: str, text: str, usage: tuple[int, int]) -> str:
    return json.dumps(
        {
            "id": request_id,
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
        }
    )


def _full_run(
    harness: Any,
    l1test: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    arm: str,
    reports: dict[str, dict[str, Any] | None] | dict[str, dict[str, Any]],
    exit_codes: dict[str, int] | None = None,
    inject_memory: bool = True,
) -> dict[str, Any]:
    """One actual two-Episode ExperimentRunner schedule with fake Qwen runtimes."""
    from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory

    monkeypatch.setattr(harness, "L1_INSTANCES", FIXTURE_INSTANCES)
    suite, config, instances = l1test._cann_suite(
        tmp_path,
        reports=reports,
        exit_codes=exit_codes,
        instances=FIXTURE_INSTANCES,
        case_counts=FIXTURE_CASE_COUNTS,
    )
    profile = harness.smoke_profile("qwen", thinking=False, max_tokens=8192)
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
        run_id="mem-smoke-test",
        profile=profile,
        tool_specs=specs,
    )
    args = SimpleNamespace(
        experiment_id="mem-smoke-test", seed=20260731, arm=arm, instances=list(FIXTURE_INSTANCES)
    )
    resolved, _evidence = harness.resolved_experiment(args, preflight)
    runtimes: dict[str, MemoryFakeQwenRuntime] = {}
    reflection_runtimes: dict[str, MemoryFakeQwenRuntime] = {}

    def runtime_factory(scheduled: object, _instance: object) -> MemoryFakeQwenRuntime:
        runtime = MemoryFakeQwenRuntime(
            profile=profile, max_tokens=8192, inject_memory=inject_memory
        )
        runtimes[str(scheduled.episode_id)] = runtime  # type: ignore[attr-defined]
        return runtime

    def reflection_runtime_factory(scheduled: object, _instance: object) -> MemoryFakeQwenRuntime:
        runtime = MemoryFakeQwenRuntime(profile=profile, max_tokens=8192)
        reflection_runtimes[str(scheduled.episode_id)] = runtime  # type: ignore[attr-defined]
        return runtime

    runner = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "engine",
            embedder_factory=lambda run: harness.SmokeEmbedder(),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
            reflection_runtime_factory=reflection_runtime_factory,
        ),
        resolved=resolved,
        suite=suite,
        snapshot_config=config.model_dump(mode="json"),
    )
    assert len(runner.schedule) == len(FIXTURE_INSTANCES)
    result = runner.run()
    assert set(runtimes) == {episode.episode_id for episode in runner.schedule}
    assert set(reflection_runtimes) == {episode.episode_id for episode in runner.schedule}
    summary = result.runs[0]
    from pathlib import Path as _Path

    acceptance = harness.verify_acceptance(
        result=result,
        schedule=runner.schedule,
        trajectories={episode_id: runtime.events for episode_id, runtime in runtimes.items()},
        profile=profile,
        max_tokens=8192,
        expected_specs=specs,
        public_case_counts=preflight.public_case_counts,
        store_path=_Path(summary.store_path),
        artifact_path=_Path(summary.artifact_path),
        arm=arm,
        # The fixture config intentionally carries no NPU pre/post-flight
        # commands; the real harness pins them and uses the default True.
        require_npu_raws=False,
    )
    return {
        "result": result,
        "acceptance": acceptance,
        "runtimes": runtimes,
        "reflection_runtimes": reflection_runtimes,
        "schedule": runner.schedule,
    }


def _pass_reports() -> dict[str, dict[str, Any] | None]:
    return {
        task: l1test_report(task, total=FIXTURE_CASE_COUNTS[task], failed=0)
        for task in FIXTURE_INSTANCES
    }


def l1test_report(task: str, *, total: int, failed: int) -> dict[str, Any]:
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


def test_full_runner_arm_b_injects_episode1_memory_without_credit_or_q(
    harness: Any, l1test: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(harness, l1test, tmp_path, monkeypatch, arm="B", reports=_pass_reports())
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["task_passed"] == dict.fromkeys(FIXTURE_INSTANCES, True)
    assert acceptance["build_succeeded"] == dict.fromkeys(FIXTURE_INSTANCES, True)
    statuses = {row["terminal_status"] for row in acceptance["per_episode"].values()}
    assert statuses == {"complete"}
    memory = acceptance["memory"]
    assert memory["arm"] == "B"
    ep1 = memory["episode_one"]
    assert ep1["null_retrieval"] is True
    memory_id = ep1["committed_memory_id"]
    assert isinstance(memory_id, str) and memory_id
    ep2 = memory["episode_two"]
    assert ep2["recalled_ids"] == [memory_id]
    assert ep2["selected_ids"] == [memory_id]
    assert ep2["injected_ids"] == [memory_id]
    assert ep2["token_count"] > 0
    assert ep2["injection_in_first_request"] is True
    assert ep2["own_memory_id"] != memory_id
    assert memory["arm_b"] == {"credits": "none", "utilities": "none"}

    # Reflection is a distinct logged no-tool model call grounded in the final
    # Verifier result, not a fixed-template field inside deterministic extraction.
    reflection_runtime = next(iter(outcome["reflection_runtimes"].values()))
    raw_request = next(
        event
        for event in reflection_runtime.events
        if event.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST
    )
    request_body = json.loads(base64.b64decode(raw_request.payload["body_base64"]))
    assert request_body.get("tools") is None
    assert "final_evaluation:" in json.dumps(request_body["messages"])

    from memrl.storage.sqlite_store import SQLiteEventStore

    store = SQLiteEventStore(Path(outcome["result"].runs[0].store_path))
    try:
        event_types = [event.event_type for event in store.iter_events()]
    finally:
        store.close()
    assert event_types.count(EventType.MEMORY_REFLECTION_FINISHED) == len(FIXTURE_INSTANCES)
    assert event_types.count(EventType.MEMORY_REFLECTION_REQUEST_RAW) >= 2 * len(FIXTURE_INSTANCES)
    assert event_types.count(EventType.MEMORY_REFLECTION_RESPONSE_RAW) >= len(FIXTURE_INSTANCES)


def test_full_runner_arm_c_pass_updates_q_from_half_to_055(
    harness: Any, l1test: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(harness, l1test, tmp_path, monkeypatch, arm="C", reports=_pass_reports())
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["task_passed"] == dict.fromkeys(FIXTURE_INSTANCES, True)
    memory = acceptance["memory"]
    memory_id = memory["episode_one"]["committed_memory_id"]
    ep2 = memory["episode_two"]
    assert ep2["injected_ids"] == [memory_id]
    assert ep2["injection_in_first_request"] is True
    arm_c = memory["arm_c"]
    assert arm_c["reward"] == 1.0
    assert arm_c["credit"]["memory_id"] == memory_id
    assert arm_c["credit"]["credit_weight"] == 1.0
    assert arm_c["credit"]["reward_component"] == 1.0
    utility = arm_c["utility"]
    assert utility["memory_id"] == memory_id
    assert utility["learner_id"] == "monte_carlo"
    assert utility["learner_version"] == "v1"
    assert utility["context_key"] == "global"
    assert utility["visits"] == 1
    assert utility["value"] == 0.5 + 0.1 * (1.0 - 0.5) == 0.55
    assert utility["expected_q"] == 0.55


def test_full_runner_arm_c_effective_failure_updates_q_down_to_045(
    harness: Any, l1test: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports = _pass_reports()
    reports["mish"] = l1test_report("mish", total=FIXTURE_CASE_COUNTS["mish"], failed=1)
    outcome = _full_run(
        harness, l1test, tmp_path, monkeypatch, arm="C", reports=reports, exit_codes={"mish": 1}
    )
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["task_passed"] == {"sigmoid": True, "mish": False}
    by_instance = {row["instance"]: row for row in acceptance["per_episode"].values()}
    assert by_instance["mish"]["terminal_status"] == "effective_failure"
    assert by_instance["mish"]["reward"] == -1.0
    memory = acceptance["memory"]
    memory_id = memory["episode_one"]["committed_memory_id"]
    assert memory["episode_two"]["injected_ids"] == [memory_id]
    arm_c = memory["arm_c"]
    assert arm_c["reward"] == -1.0
    assert arm_c["credit"]["reward_component"] == -1.0
    utility = arm_c["utility"]
    assert utility["visits"] == 1
    assert utility["value"] == 0.5 + 0.1 * (-1.0 - 0.5) == 0.35
    assert utility["expected_q"] == 0.35


def test_full_runner_missing_first_request_injection_rejects_mechanism(
    harness: Any, l1test: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        l1test,
        tmp_path,
        monkeypatch,
        arm="B",
        reports=_pass_reports(),
        inject_memory=False,
    )
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert any(
        "injected memory text missing from the first provider request" in failure
        for failure in acceptance["failures"]
    )


def test_full_runner_infra_failure_rejects_mechanism(
    harness: Any, l1test: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports: dict[str, dict[str, Any] | None] = _pass_reports()
    reports["mish"] = None  # evaluator exits without one valid report
    outcome = _full_run(harness, l1test, tmp_path, monkeypatch, arm="C", reports=reports)
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert acceptance["task_passed"]["mish"] is False
    assert acceptance["task_passed"]["sigmoid"] is True
    assert any("terminal status" in failure for failure in acceptance["failures"])
    assert any("infra" in failure for failure in acceptance["failures"])


# ---------------------------------------------------------------------------
# Memory-invariant rejection unit tests (synthetic envelopes)
# ---------------------------------------------------------------------------


class _FakeEnvelope:
    def __init__(self, seq: int, event_type: EventType, payload: dict[str, Any]) -> None:
        self.seq = seq
        self.event_type = event_type
        self.event = SimpleNamespace(payload=payload)


class _FakeArtifacts:
    def __init__(self, blobs: dict[str, bytes]) -> None:
        self._blobs = blobs

    def get(self, sha256: str) -> bytes:
        return self._blobs[sha256]


def _capsule_blob(episode_id: str, instance: str, cases: int) -> dict[str, Any]:
    return {
        "schema": "cann_evidence_capsule/v2",
        "episode_id": episode_id,
        "instance": instance,
        "task_status": "pass",
        "failure_class": "success",
        "task_metrics": {"total_cases": float(cases)},
        "failure_evidence": None,
        "case_count": cases,
        "per_case_truncated": False,
        "per_case": [
            {"case_id": f"{instance}-case-{index}", "status": "pass", "metrics": {}}
            for index in range(cases)
        ],
        "build": {"attempts": 1, "successful_exit_code": 0, "error_signature": None},
        "file_write_events": 0,
        "files_written": [],
        "code": {
            "final_files": [],
            "final_file_count": 0,
            "omitted_file_count": 0,
            "write_count": 0,
        },
        "cann_apis": [],
        "compiler_errors": [],
        "modifications": [],
        "verifier": {
            "task_status": "pass",
            "failure_class": "success",
            "cases_passed": cases,
            "cases_total": cases,
            "task_metrics": {"total_cases": float(cases)},
            "failure_evidence": None,
            "per_case": [
                {"case_id": f"{instance}-case-{index}", "status": "pass", "metrics": {}}
                for index in range(cases)
            ],
            "per_case_truncated": False,
        },
        "error_fix_links": [],
        "reflection": {
            "status": "complete",
            "source": "llm_reflection",
            "outcome_assessment": "success",
            "summary": "synthetic reflected experience",
            "what_worked": ["build and verifier passed"],
            "what_failed": [],
            "root_causes": [],
            "error_fix_lessons": [],
            "reusable_strategy": ["retain the verified implementation pattern"],
            "avoid": ["do not change verified semantics without evidence"],
            "next_attempt": ["reuse only when the operator contract matches"],
            "runtime_plugin_id": "pi-sdk-openai-compatible-runtime",
            "runtime_plugin_version": "0.1.0",
            "artifacts": {
                "assembled_request": "cd" * 32,
                "raw_requests": ["cd" * 32],
                "raw_responses": ["cd" * 32],
                "result": "cd" * 32,
            },
        },
        "successful_experience": {
            "source": "llm_reflection",
            "verified": True,
            "summary": "synthetic verified experience",
            "what_worked": ["build and verifier passed"],
            "reusable_strategy": ["retain the verified implementation pattern"],
        },
        "avoid": ["do not change verified semantics without evidence"],
        "evidence_refs": ["ab" * 32],
    }


def _memory_entry(
    memory_id: str, episode_id: str, instance: str
) -> tuple[dict[str, Any], dict[str, bytes]]:
    capsule = json.dumps(_capsule_blob(episode_id, instance, 3), sort_keys=True).encode()
    payload_sha = hashlib.sha256(capsule).hexdigest()
    searchable = f"instance:{instance} task_status:pass".encode()
    searchable_sha = hashlib.sha256(searchable).hexdigest()
    renderable = f"[cann_evidence_capsule/v2] episode {episode_id}".encode()
    renderable_sha = hashlib.sha256(renderable).hexdigest()
    entry = {
        "memory_id": memory_id,
        "payload_ref": payload_sha,
        "searchable_view_ref": searchable_sha,
        "renderable_view_ref": renderable_sha,
        "provenance": {"episode_id": episode_id, "instance_id": instance},
    }
    blobs = {
        payload_sha: capsule,
        searchable_sha: searchable,
        renderable_sha: renderable,
        "cd" * 32: b"synthetic reflection evidence",
    }
    return entry, blobs


def _synthetic_memory_envs(
    harness: Any,
    *,
    arm: str,
    reward2: float = 1.0,
    selected_id: str = "mem-1",
    q_value: float | None = None,
    credit_id: str = "mem-1",
) -> tuple[dict[str, list[_FakeEnvelope]], _FakeArtifacts]:
    """Well-formed synthetic two-Episode event streams (overridable factors)."""
    entry1, blobs = _memory_entry("mem-1", "ep-1", "sigmoid")
    entry2, blobs2 = _memory_entry("mem-2", "ep-2", "mish")
    blobs.update(blobs2)
    injected = "Relevant past experience:\n\n[memory 1]\ncapsule\n\nEnd of past experience."
    injected_bytes = injected.encode()
    injected_sha = hashlib.sha256(injected_bytes).hexdigest()
    blobs[injected_sha] = injected_bytes
    env1 = [
        _FakeEnvelope(1, EventType.MEMORY_QUERY_BUILT, {"query_text": "q"}),
        _FakeEnvelope(2, EventType.CANDIDATES_RECALLED, {"record": {"candidates": []}}),
        _FakeEnvelope(
            3, EventType.MEMORIES_SELECTED, {"record": {"selected": [], "null_action": True}}
        ),
        _FakeEnvelope(
            4,
            EventType.MEMORY_CONTEXT_RENDERED,
            {"record": {"artifact_sha256": injected_sha, "memory_ids": [], "token_count": 0}},
        ),
        _FakeEnvelope(5, EventType.CREDITS_ASSIGNED, {"credits": [], "reward": 1.0}),
        _FakeEnvelope(6, EventType.MEMORY_DRAFTED, {"drafts": [{"kind": "episode"}]}),
        _FakeEnvelope(7, EventType.MEMORIES_COMMITTED, {"entries": [entry1]}),
    ]
    credits2: list[dict[str, Any]] = []
    estimates2: list[dict[str, Any]] = []
    if arm == "C":
        credits2 = [
            {
                "memory_id": credit_id,
                "credit_weight": 1.0,
                "reward_component": reward2,
                "reason": "injected_uniform",
            }
        ]
        estimates2 = [
            {
                "memory_id": credit_id,
                "learner_id": "monte_carlo",
                "learner_version": "v1",
                "context_key": "global",
                "value": q_value if q_value is not None else 0.5 + 0.1 * (reward2 - 0.5),
                "visits": 1,
            }
        ]
    env2 = [
        _FakeEnvelope(8, EventType.MEMORY_QUERY_BUILT, {"query_text": "q2"}),
        _FakeEnvelope(
            9,
            EventType.CANDIDATES_RECALLED,
            {"record": {"candidates": [{"memory_id": "mem-1", "similarity": 1.0}]}},
        ),
        _FakeEnvelope(
            10,
            EventType.MEMORIES_SELECTED,
            {"record": {"selected": [selected_id], "null_action": False}},
        ),
        _FakeEnvelope(
            11,
            EventType.MEMORY_CONTEXT_RENDERED,
            {
                "record": {
                    "artifact_sha256": injected_sha,
                    "memory_ids": ["mem-1"],
                    "token_count": 9,
                }
            },
        ),
        _FakeEnvelope(12, EventType.CREDITS_ASSIGNED, {"credits": credits2, "reward": reward2}),
    ]
    if estimates2:
        env2.append(_FakeEnvelope(13, EventType.UTILITIES_UPDATED, {"estimates": estimates2}))
    env2.extend(
        [
            _FakeEnvelope(14, EventType.MEMORY_DRAFTED, {"drafts": [{"kind": "episode"}]}),
            _FakeEnvelope(15, EventType.MEMORIES_COMMITTED, {"entries": [entry2]}),
        ]
    )
    return {"ep-1": env1, "ep-2": env2}, _FakeArtifacts(blobs)


def _invariant_kwargs(harness: Any, envs: Any, artifacts: Any, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "arm": "C",
        "episode_ids": ["ep-1", "ep-2"],
        "instance_by_episode": {"ep-1": "sigmoid", "ep-2": "mish"},
        "envelopes_by_episode": envs,
        "artifacts": artifacts,
        "ep2_first_request_system": (
            "system\n\nRelevant past experience:\n\n[memory 1]\ncapsule\n\nEnd of past experience."
        ),
        "expected_rewards": {"ep-1": 1.0, "ep-2": 1.0},
        "public_case_counts": {"sigmoid": 3, "mish": 3},
    }
    kwargs.update(overrides)
    return kwargs


def test_verify_memory_invariants_accepts_well_formed_arm_b_and_c(harness: Any) -> None:
    for arm in ("B", "C"):
        envs, artifacts = _synthetic_memory_envs(harness, arm=arm)
        failures, report = harness.verify_memory_invariants(
            **_invariant_kwargs(harness, envs, artifacts, arm=arm)
        )
        assert failures == []
        assert report["episode_one"]["committed_memory_id"] == "mem-1"
        assert report["episode_two"]["injected_ids"] == ["mem-1"]
        if arm == "C":
            assert report["arm_c"]["utility"]["value"] == 0.55


def test_verify_memory_invariants_rejects_wrong_memory_id(harness: Any) -> None:
    envs, artifacts = _synthetic_memory_envs(harness, arm="C", selected_id="mem-other")
    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert any("wrong memory ID" in failure for failure in failures)


def test_verify_memory_invariants_rejects_q_drift(harness: Any) -> None:
    envs, artifacts = _synthetic_memory_envs(harness, arm="C", q_value=0.6)
    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert any("Q value" in failure and "0.55" in failure for failure in failures)
    # Arm B must not carry any Q update at all.
    envs_b, artifacts_b = _synthetic_memory_envs(harness, arm="B")
    envs_b["ep-2"].append(
        _FakeEnvelope(
            16,
            EventType.UTILITIES_UPDATED,
            {"estimates": [{"memory_id": "mem-1", "value": 0.6, "visits": 1}]},
        )
    )
    failures_b, _ = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs_b, artifacts_b, arm="B")
    )
    assert any("Q update (C-only factor)" in failure for failure in failures_b)


def test_verify_memory_invariants_rejects_nonnull_episode1_retrieval(harness: Any) -> None:
    envs, artifacts = _synthetic_memory_envs(harness, arm="C")
    envs["ep-1"][1] = _FakeEnvelope(
        2,
        EventType.CANDIDATES_RECALLED,
        {"record": {"candidates": [{"memory_id": "mem-0", "similarity": 1.0}]}},
    )
    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert any("retrieval is not null" in failure for failure in failures)


def test_verify_memory_invariants_rejects_missing_injection(harness: Any) -> None:
    # token_count zero rejects the injection outright.
    envs, artifacts = _synthetic_memory_envs(harness, arm="C")
    record = envs["ep-2"][3].event.payload["record"]
    record["token_count"] = 0
    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert any("missing injection" in failure for failure in failures)
    # A well-formed injection artifact that never reaches the first provider
    # request is rejected as a missing first-request injection.
    envs2, artifacts2 = _synthetic_memory_envs(harness, arm="C")
    failures2, _ = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs2, artifacts2, ep2_first_request_system=None)
    )
    assert any(
        "injected memory text missing from the first provider request" in failure
        for failure in failures2
    )


def test_verify_memory_invariants_rejects_malformed_former_payload(harness: Any) -> None:
    envs, artifacts = _synthetic_memory_envs(harness, arm="C")
    bad = json.dumps({"schema": "episode_capsule/v1"}).encode()
    bad_sha = hashlib.sha256(bad).hexdigest()
    artifacts._blobs[bad_sha] = bad
    envs["ep-1"][-1].event.payload["entries"][0]["payload_ref"] = bad_sha
    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert any("malformed Former payload" in failure for failure in failures)


def test_verify_memory_invariants_rejects_record_only_capsule(harness: Any) -> None:
    envs, artifacts = _synthetic_memory_envs(harness, arm="C")
    entry = envs["ep-1"][-1].event.payload["entries"][0]
    capsule = json.loads(artifacts.get(entry["payload_ref"]).decode())
    for field in (
        "code",
        "cann_apis",
        "compiler_errors",
        "modifications",
        "verifier",
        "error_fix_links",
        "successful_experience",
        "avoid",
    ):
        capsule.pop(field)
    bad = json.dumps(capsule, sort_keys=True).encode()
    bad_sha = hashlib.sha256(bad).hexdigest()
    artifacts._blobs[bad_sha] = bad
    entry["payload_ref"] = bad_sha

    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert any("substantive code section" in failure for failure in failures)
    assert any("successful experience" in failure for failure in failures)


def test_verify_memory_invariants_accepts_no_operator_capsule(harness: Any) -> None:
    envs, artifacts = _synthetic_memory_envs(harness, arm="C")
    capsule = _capsule_blob("ep-1", "sigmoid", 0)
    capsule.update(
        {
            "task_status": "fail",
            "failure_class": "effective_failure",
            "task_metrics": {
                "total_cases": 3.0,
                "passed_cases": 0.0,
                "failed_cases": 3.0,
                "case_pass_rate": 0.0,
                "evaluator_reported_total_cases": 0.0,
                "case_execution_observed": 0.0,
                "target_operator_exposed": 0.0,
            },
            "failure_evidence": (
                "CANN evaluator: target operator 'sigmoid' was not exposed; "
                "0/3 public cases considered failed without case execution"
            ),
            "per_case": [],
            "verifier": {
                "task_status": "fail",
                "failure_class": "effective_failure",
                "cases_passed": 0,
                "cases_total": 3,
                "case_execution_observed": False,
                "task_metrics": {
                    "total_cases": 3.0,
                    "passed_cases": 0.0,
                    "failed_cases": 3.0,
                    "case_pass_rate": 0.0,
                    "evaluator_reported_total_cases": 0.0,
                    "case_execution_observed": 0.0,
                    "target_operator_exposed": 0.0,
                },
                "failure_evidence": (
                    "CANN evaluator: target operator 'sigmoid' was not exposed; "
                    "0/3 public cases considered failed without case execution"
                ),
                "per_case": [],
                "per_case_truncated": False,
            },
            "successful_experience": {
                "source": "llm_reflection",
                "verified": False,
                "summary": "The operator never reached verifier cases.",
                "what_worked": [],
                "reusable_strategy": ["restore operator registration before semantic tuning"],
            },
        }
    )
    blob = json.dumps(capsule, sort_keys=True).encode()
    digest = hashlib.sha256(blob).hexdigest()
    artifacts._blobs[digest] = blob
    envs["ep-1"][-1].event.payload["entries"][0]["payload_ref"] = digest
    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert failures == []


def test_verify_memory_invariants_rejects_forbidden_view_content(harness: Any) -> None:
    envs, artifacts = _synthetic_memory_envs(harness, arm="C")
    leaked = b"see source/golden.py for the answer"
    leaked_sha = hashlib.sha256(leaked).hexdigest()
    artifacts._blobs[leaked_sha] = leaked
    envs["ep-1"][-1].event.payload["entries"][0]["renderable_view_ref"] = leaked_sha
    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert any("forbidden golden/report" in failure for failure in failures)


def test_verify_memory_invariants_rejects_self_credit_and_bad_ordering(harness: Any) -> None:
    envs, artifacts = _synthetic_memory_envs(harness, arm="C")
    # Episode 1 self-credit on the newly formed memory.
    envs["ep-1"][4] = _FakeEnvelope(
        5,
        EventType.CREDITS_ASSIGNED,
        {
            "credits": [
                {
                    "memory_id": "mem-1",
                    "credit_weight": 1.0,
                    "reward_component": 1.0,
                    "reason": "injected_uniform",
                }
            ],
            "reward": 1.0,
        },
    )
    failures, _report = harness.verify_memory_invariants(
        **_invariant_kwargs(harness, envs, artifacts)
    )
    assert any("self-credit" in failure for failure in failures)
    # Formation ordered before injection is rejected.
    envs2, artifacts2 = _synthetic_memory_envs(harness, arm="C")
    envs2["ep-2"][3].seq = 20  # MEMORY_CONTEXT_RENDERED after commit seq 15
    failures2, _ = harness.verify_memory_invariants(**_invariant_kwargs(harness, envs2, artifacts2))
    assert any("not ordered after its injection" in failure for failure in failures2)
