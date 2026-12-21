"""Focused offline tests for the Qwen CANN A/B/C one-replicate mechanism pilot.

Every test is offline: dry-run paths bomb the network/Worker/credential/
evaluator components, and the full ``ExperimentRunner`` coverage reuses the
L1 multi-task deterministic CANN fixture (three fake L1 tasks: exp, sigmoid,
mish) with stubbed per-task evaluators and the memory-injecting fake Qwen
runtime from the two-Episode smoke tests, driven through all three arms
(A/B/C) in one interleaved schedule. No real Qwen inference, NPU, sandbox,
or evaluator runs here.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import math
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from memrl.domain.events import EventType
from memrl.storage.vectors import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_PATH = REPO_ROOT / "plugins" / "task-cann-bench" / "run_qwen_cann_abc_pilot.py"
L1_TEST_PATH = Path(__file__).resolve().parent / "test_qwen_cann_l1_arm_a.py"
SMOKE_TEST_PATH = Path(__file__).resolve().parent / "test_qwen_cann_memory_smoke.py"

FIXTURE_INSTANCES = ("exp", "sigmoid", "mish")
FIXTURE_CASE_COUNTS = {"exp": 2, "sigmoid": 3, "mish": 4}


def _concurrency(batch_size: int, scheduling: str = "rolling") -> dict[str, object]:
    return {
        "max_active_runs": 1,
        "episode_batch_size": batch_size,
        "episode_scheduling": scheduling,
    }


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def harness() -> Any:
    return _load(HARNESS_PATH, "run_qwen_cann_abc_pilot_test")


@pytest.fixture(scope="module")
def l1test() -> Any:
    return _load(L1_TEST_PATH, "test_qwen_cann_l1_arm_a_fixtures_abc")


@pytest.fixture(scope="module")
def smoketest() -> Any:
    return _load(SMOKE_TEST_PATH, "test_qwen_cann_memory_smoke_fixtures_abc")


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def test_latest_snapshot_commit_is_explicitly_threaded_into_config(harness: Any) -> None:
    source = HARNESS_PATH.read_text()
    assert '"--expected-cann-bench-commit"' in source
    assert 'getattr(args, "expected_cann_bench_commit", FROZEN_COMMIT)' in source
    assert '"frozen_commit": config.expected_commit' in source


def test_performance_instruction_requires_measured_optimization_only_when_enabled(
    harness: Any,
) -> None:
    performance = harness.system_instruction_of(SimpleNamespace(correctness_only=False))
    correctness_only = harness.system_instruction_of(SimpleNamespace(correctness_only=True))

    assert "keep testing distinct, evidence-backed repairs" in performance
    assert "treat the first performance measurement as a baseline" in performance
    assert "submit the highest-scoring fully correct measured candidate" in performance
    assert "performance measurement as a baseline" not in correctness_only
    assert "no performance measurement or speed optimization" in correctness_only


def _cli_args(
    l1test: Any, tmp_path: Path, p3_archive: Path, p4_archive: Path, *extra: str
) -> tuple[list[str], tuple[str, str, str], Path, Path]:
    """L1 CLI shape; the pilot consumes the same 3-instance fixture snapshot."""
    args, ledger_hashes, snapshot_root, static = l1test._cli_args(
        SimpleNamespace(), tmp_path, p3_archive, p4_archive, *extra
    )
    set_env = tmp_path / "set_env.sh"
    set_env.write_text("#!/usr/bin/env bash\n")
    registry = tmp_path / "cann-host-profiles.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "profiles": {
                    "test_host_v1": {
                        "schema_version": 1,
                        "hardware": "ascend_910b2",
                        "evidence_level": "formal",
                        "namespace_sandbox": True,
                        "evaluator_operator_isolation": "subprocess_per_op",
                        "trusted_operational_root": str(tmp_path),
                        "workspace_parent": str(tmp_path),
                        "snapshot_root": str(snapshot_root),
                        "static_knowledge_root": str(static),
                        "cann_set_env_script": str(set_env),
                        "evaluator_python": str(Path(sys.executable).resolve()),
                        "tmp_root": str(tmp_path),
                        "sandbox_build_launcher": ("plugins/task-cann-bench/sandbox-build.sh"),
                        "evaluator_launcher": ("plugins/task-cann-bench/run-evaluator.sh"),
                        "extra_ld_library_path": None,
                        "worker_proxy": None,
                    }
                },
            }
        )
    )
    args.extend(
        [
            "--cann-host-profile-registry",
            str(registry),
            "--cann-host-profile-id",
            "test_host_v1",
        ]
    )
    return args, ledger_hashes, snapshot_root, static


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
    monkeypatch.setattr(harness, "assert_host_operational_paths", lambda *_a: None)


def test_host_operational_paths_require_the_profile_root(tmp_path: Path, harness: Any) -> None:
    profile = SimpleNamespace(spec=SimpleNamespace(trusted_operational_root=tmp_path))
    allowed = tmp_path / "source" / "worker.js"
    allowed.parent.mkdir()
    allowed.write_text("worker")
    harness.assert_host_operational_paths(profile, [allowed])

    outside = tmp_path.parent / "outside-worker.js"
    with pytest.raises(ValueError, match="outside the CANN host profile root"):
        harness.assert_host_operational_paths(profile, [outside])


# ---------------------------------------------------------------------------
# main() dry-run and failure-path evidence
# ---------------------------------------------------------------------------


def test_correctness_only_cli_is_pinned_and_preserves_memory_reward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--arms",
        "C",
        "--epochs",
        "3",
        "--episode-batch-size",
        "8",
        "--episode-scheduling",
        "rolling",
        "--checkpoint-policy",
        "epoch",
        "--correctness-only",
        "--terminal-runtime-red-line-audit",
        "--terminal-runtime-red-line-audit-start-epoch",
        "1",
        "--red-line-enforcement",
        "fail_closed_v2",
        "--stop-after-perfect-epoch",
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
    captured = []
    original = harness.run_preflight

    def capture(parsed):
        preflight = original(parsed)
        captured.append(preflight)
        return preflight

    monkeypatch.setattr(harness, "run_preflight", capture)
    assert harness.main(args) == 0
    preflight = captured[0]
    assert preflight.config.performance_enabled is False
    assert preflight.config.evaluation_command[-1] == "correctness"
    assert preflight.config.interactive_performance_command == []
    assert preflight.config.terminal_runtime_audit_command[-1] == "performance"
    assert "run_performance" not in {tool["name"] for tool in preflight.tool_specs}
    validation = preflight.provenance["interactive_validation"]
    assert validation["correctness_only"] is True
    assert validation["terminal_runtime_red_line_audit"] == {
        "agent_visible": False,
        "classification_policy": "fail_closed_v1",
        "enabled": True,
        "mode": "performance",
        "start_epoch": 1,
    }
    assert preflight.config.terminal_runtime_audit_start_epoch == 1
    assert validation["stop_after_perfect_epoch"] is True
    plan = json.loads((tmp_path / "evidence" / "plan.json").read_text())
    assert plan["reward_mapper"] == "terminal_reward_v1"


def test_harness_dry_run_launches_nothing_and_never_reads_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test, tmp_path, p3_archive, p4_archive, "--dry-run", "--epochs", "2"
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
    assert "2-epoch" in summary["scope"]
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["network"] == "not-opened" and plan["credential_bytes"] == "not-read"
    assert plan["worker"] == "not-launched" and plan["evaluator"] == "not-launched"
    assert plan["npu"] == "not-touched" and plan["sandbox"] == "not-launched"
    assert plan["report_label"] == harness.report_label(2)
    assert plan["report_label"] == (
        "[1-replicate,2-epoch,neural-embedder,mechanism-pilot,no causal/formal claim]"
    )
    assert plan["arms"] == {
        "A": "no_memory_v1",
        "B": "similarity_memory_v1",
        "C": "memrl_value_v1",
    }
    assert plan["allowed_arm_differences"] == [
        "memory.profile_id",
        "memory.recall.*",
        "memory.selection.*",
        "memory.injector.*",
        "memory.credit.*",
        "memory.utility.*",
    ]
    assert plan["memory_former_component_id"] == "cann_evidence_capsule_v1"
    leaves = plan["frozen_memory_leaves"]
    assert leaves["recall"] == {"component_id": "similarity_recall_v1", "top_k": 5}
    assert leaves["selection_b"] == {
        "component_id": "similarity_topk_selection_v1",
        "top_k": 3,
    }
    assert leaves["selection_c"]["top_k1"] == 5
    assert leaves["selection_c"]["top_k2"] == 3
    assert leaves["selection_c"]["lambda"] == 0.5
    assert leaves["selection_c"]["default_utility"] == 0.5
    assert leaves["utility_c"]["alpha"] == 0.1
    assert leaves["utility_c"]["initial_value"] == 0.5
    assert leaves["q_init"] == 0.5
    assert "default" in leaves["injection_budget"]
    assert plan["monte_carlo_alpha"] == 0.1 and plan["q_init"] == 0.5
    assert plan["epochs"] == 2 and plan["replicates"] == 1
    assert plan["schedule_mode"] == "interleaved"
    assert plan["concurrency"] == _concurrency(1)
    assert plan["instances"] == list(FIXTURE_INSTANCES)
    assert plan["snapshot_instances"] == list(FIXTURE_INSTANCES)
    assert plan["embedder"]["component_id"] == "openai_embedding_provider_v1"
    assert plan["embedder"]["embedding_deployment_id"] == ("openai_text_embedding_3_large_v1")
    assert plan["embedder"]["model_id"] == "text-embedding-3-large"
    assert plan["embedder"]["dimension"] == 3072
    assert "neural" in plan["embedder"]["purpose"]
    assert plan["request"]["seed"] == 20260731
    registered_max_tokens = json.loads((evidence / "provenance.json").read_text())["deployment"][
        "default_max_tokens"
    ]
    assert plan["request"]["per_response_max_tokens"] == registered_max_tokens
    assert plan["request"]["thinking_enabled"] is True
    assert plan["request"]["request_timeout_seconds"] == 5400.0
    assert plan["engine_budget"] == harness.l1.ENGINE_BUDGET
    assert plan["budget_declaration"] == harness.BUDGET_DECLARATION
    assert "calibration" in plan["budget_declaration"]
    assert plan["task_limits"]["build_timeout_seconds"] == 1800
    assert plan["task_limits"]["evaluation_timeout_seconds"] == 7200
    assert plan["task_limits"]["evaluator_operator_timeout_seconds"] == 7200
    assert plan["task_limits"]["max_correctness_calls"] is None
    assert plan["task_limits"]["max_performance_calls"] is None
    assert plan["task_limits"]["candidate_write_policy"] == ("unbounded-probes-no-count-freeze-v1")
    assert plan["tools"] == list(harness.CANN_TOOLS)
    assert plan["public_case_counts"] == FIXTURE_CASE_COUNTS
    assert "3 L1 instances x arms A/B/C x epochs 2 x replicate 1" in plan["schedule"]
    assert "(18 total)" in plan["evaluator_invocation"]
    assert "no commits" in plan["memory_invariants"]["arm_a"]
    assert "at least one injection" in plan["memory_invariants"]["arm_b"]
    assert "Monte Carlo" in plan["memory_invariants"]["arm_c"]
    assert "not rejected" in plan["memory_invariants"]["zero_injection_episodes"]
    assert any("no causal" in nonclaim for nonclaim in plan["nonclaims"])
    assert any("retrieval-quality" in nonclaim for nonclaim in plan["nonclaims"])
    assert plan["snapshot_hash"] == plan["expected_snapshot_hash"]
    assert plan["task_reference_policy"] == harness.l1.TASK_REFERENCE_POLICY
    overlays = plan["arm_overlays"]
    assert overlays["A"]["memory"]["recall"] is None
    assert overlays["B"]["memory"]["selection"] == {
        "component_id": "similarity_topk_selection_v1",
        "top_k": 3,
    }
    assert overlays["C"]["memory"]["utility"] == {
        "component_id": "monte_carlo_utility_v1",
        "alpha": 0.1,
        "initial_value": 0.5,
    }
    assert overlays["C"]["memory"]["credit"] == {"component_id": "uniform_injected_credit_v1"}
    assert plan["reward_mapper"] == "terminal_reward_v1"
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["git_dirty"] is True
    assert provenance["deployment_id"] == "qwen36_tp8_legacy_v1"
    assert provenance["budget_profile_id"] == "full_l1_calibration_v1"
    assert "p3_archive" not in provenance and "p4_archive" not in provenance
    assert provenance["static_knowledge"] == "empty"
    assert provenance["report_label"] == plan["report_label"]
    assert provenance["arms"] == ["A", "B", "C"]
    assert provenance["arm_profile_ids"]["C"] == "memrl_value_v1"
    assert provenance["epochs"] == 2 and provenance["replicates"] == 1
    assert provenance["schedule_mode"] == "interleaved"
    assert provenance["concurrency"] == _concurrency(1)
    assert provenance["embedder"]["dimension"] == 3072
    assert provenance["memory_former_component_id"] == "cann_evidence_capsule_v1"
    assert provenance["frozen_memory_leaves"]["selection_c"]["lambda"] == 0.5
    assert provenance["allowed_arm_differences"] == list(harness.ALLOWED_ARM_DIFFERENCES)
    assert provenance["monte_carlo_alpha"] == 0.1 and provenance["q_init"] == 0.5
    assert provenance["scheduled_instances"] == list(FIXTURE_INSTANCES)
    assert provenance["public_case_counts"] == FIXTURE_CASE_COUNTS
    assert provenance["golden_hash_count"] == 1
    assert provenance["visible_reference_hash_count"] == len(FIXTURE_INSTANCES)
    assert provenance["task_reference_policy"] == harness.l1.TASK_REFERENCE_POLICY
    assert provenance["endpoint"] == harness.p3.ENDPOINT
    assert provenance["model"] == "Qwen3.6-27B"
    assert provenance["frozen_commit"] == harness.FROZEN_COMMIT
    assert provenance["interactive_validation"] == {
        "max_correctness_calls": None,
        "max_performance_calls": None,
        "max_build_calls": None,
        "max_correctness_no_improvement": None,
        "max_performance_no_improvement": None,
        "performance_objective": "official_score_v1",
        "progress_policy": "hash-snapshotted-correctness-performance-streak/v2",
        "task_plugin_sha256": provenance["interactive_validation"]["task_plugin_sha256"],
        "candidate_write_policy": "unbounded-probes-no-count-freeze-v1",
    }
    assert not (tmp_path / "evidence" / "engine").exists()
    # Both roots are sealed with exact-set ledgers and self digests.
    for root in (evidence, tmp_path / "workspace"):
        assert (root / "SHA256SUMS").is_file()
        sealed = (root / "SHA256SUMS").read_bytes()
        self_digest = (root / "SHA256SUMS.sha256").read_text()
        assert self_digest == f"{hashlib.sha256(sealed).hexdigest()}  SHA256SUMS\n"
        assert stat.S_IMODE(root.stat().st_mode) == 0o500
    assert stat.S_IMODE((evidence / "summary.json").stat().st_mode) == 0o400


def test_harness_dry_run_shaped_reward_mapper_binds_shaped_credit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--reward-mapper",
        "terminal_reward_v2",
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
    plan = json.loads((tmp_path / "evidence" / "plan.json").read_text())
    assert plan["reward_mapper"] == "terminal_reward_v2"
    assert plan["arm_overlays"]["C"]["memory"]["credit"] == {
        "component_id": "shaped_injected_credit_v1"
    }
    # The binary default stays the historical uniform credit component.
    assert plan["arm_overlays"]["B"]["memory"]["credit"] == {"component_id": "noop_credit_v1"}


@pytest.mark.parametrize("batch_size", (2, 3, 6, 17))
def test_harness_dry_run_freezes_arbitrary_positive_shared_bank_episode_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Any,
    l1test: Any,
    batch_size: int,
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--epochs",
        "2",
        "--episode-batch-size",
        str(batch_size),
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
    plan = json.loads((evidence / "plan.json").read_text())
    provenance = json.loads((evidence / "provenance.json").read_text())
    expected = _concurrency(batch_size)
    assert plan["concurrency"] == expected
    assert provenance["concurrency"] == expected
    assert f"shared-Bank rolling window of {batch_size}" in plan["schedule"]


def test_harness_dry_run_freezes_eight_device_episode_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test, tmp_path, p3_archive, p4_archive, "--dry-run", "--episode-batch-size", "6"
    )
    device_index = args.index("--device-id")
    args[device_index : device_index + 2] = ["--device-pool", "0,1,2,3,4,5,6,7"]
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
    plan = json.loads((evidence / "plan.json").read_text())
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert plan["evaluator_device_pool"] == list(range(8))
    assert plan["evaluator_device_assignment"] == "idle_preferred_episode_index_modulo_v2"
    assert provenance["device_id"] is None
    assert provenance["device_id_selection"] == "explicit_pool"
    assert provenance["evaluator_device_pool"] == list(range(8))
    assert provenance["evaluator_device_assignment"] == "idle_preferred_episode_index_modulo_v2"


def test_harness_defaults_to_rolling_without_enforced_eight_three_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--episode-batch-size",
        "8",
    )
    device_index = args.index("--device-id")
    args[device_index : device_index + 2] = ["--device-pool", "0,1,2,3,4,5,6,7"]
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
    plan = json.loads((tmp_path / "evidence" / "plan.json").read_text())
    assert plan["concurrency"] == _concurrency(8)
    assert plan["evaluator_device_pool"] == list(range(8))
    assert plan["task_limits"]["max_correctness_calls"] is None
    assert plan["task_limits"]["max_performance_calls"] is None
    assert plan["task_limits"]["candidate_write_policy"] == ("unbounded-probes-no-count-freeze-v1")


def test_harness_dry_run_freezes_c_only_five_epoch_unlimited_score_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--arms",
        "C",
        "--epochs",
        "5",
        "--episode-batch-size",
        "6",
        "--budget-profile",
        "cann_leaderboard_unlimited_v1",
        "--max-correctness-calls",
        "unlimited",
        "--max-performance-calls",
        "unlimited",
        "--max-correctness-no-improvement",
        "12",
        "--max-performance-no-improvement",
        "3",
        "--max-compactions-per-episode",
        "unlimited",
        "--max-tokens",
        "65536",
    )
    device_index = args.index("--device-id")
    args[device_index : device_index + 2] = ["--device-pool", "0,1,2,3,4,5"]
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
    plan = json.loads((tmp_path / "evidence" / "plan.json").read_text())
    provenance = json.loads((tmp_path / "evidence" / "provenance.json").read_text())
    assert plan["arms"] == {"C": "memrl_value_v1"}
    assert plan["epochs"] == 5
    assert plan["concurrency"] == _concurrency(6)
    assert plan["evaluator_device_pool"] == [0, 1, 2, 3, 4, 5]
    assert plan["engine_budget"] == {
        "max_agent_turns": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "max_wall_time_seconds": None,
    }
    assert "uncapped" in plan["budget_declaration"]
    assert plan["request"]["per_response_max_tokens"] == 65536
    assert plan["task_limits"]["max_correctness_calls"] is None
    assert plan["task_limits"]["max_performance_calls"] is None
    assert plan["task_limits"]["max_build_calls"] is None
    assert provenance["compaction"]["max_compactions_per_episode"] is None
    assert provenance["budget_profile_id"] == "cann_leaderboard_unlimited_v1"
    assert provenance["interactive_validation"] == {
        "max_correctness_calls": None,
        "max_performance_calls": None,
        "max_build_calls": None,
        "max_correctness_no_improvement": 12,
        "max_performance_no_improvement": 3,
        "performance_objective": "official_score_v1",
        "progress_policy": "hash-snapshotted-correctness-performance-streak/v2",
        "task_plugin_sha256": provenance["interactive_validation"]["task_plugin_sha256"],
        "candidate_write_policy": ("hash-snapshotted-best-restore-and-performance-convergence/v2"),
    }
    assert "exactly 15 Episodes in 1 Runs" in plan["schedule"]


def test_harness_rejects_nonpositive_epoch_or_non_unit_replicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, _p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, _p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    for index, extra in enumerate((("--replicates", "2"), ("--epochs", "0"))):
        case_dir = tmp_path / f"case-{index}"
        case_dir.mkdir()
        args, _ledger, _snap, _static = _cli_args(l1test, case_dir, p3_archive, p4_archive, *extra)
        with pytest.raises(SystemExit):
            harness.main(args)
        # The schedule-shape rejection happens before any evidence root exists.
        assert not (case_dir / "evidence").exists()
        assert not (case_dir / "workspace").exists()


@pytest.mark.parametrize("batch_size", ("0", "-1"))
def test_harness_rejects_nonpositive_episode_batch_size(
    tmp_path: Path, harness: Any, l1test: Any, batch_size: str
) -> None:
    p3_archive, _p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, _p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, _ledger, _snap, _static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--episode-batch-size",
        batch_size,
    )
    with pytest.raises(SystemExit):
        harness.main(args)
    assert not (tmp_path / "evidence").exists()
    assert not (tmp_path / "workspace").exists()


def test_resume_rejects_episode_batch_size_drift(tmp_path: Path, harness: Any) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    pinned = {
        "deployment_id": "test",
        "run_id": "original",
        "concurrency": {"max_active_runs": 1, "episode_batch_size": 2},
    }
    (evidence / "provenance.json").write_text(json.dumps(pinned), encoding="utf-8")
    harness.l1.verify_resume_provenance(evidence, {**pinned, "run_id": "replacement"})
    with pytest.raises(harness.CANNBenchTaskError, match="concurrency"):
        harness.l1.verify_resume_provenance(
            evidence,
            {**pinned, "concurrency": {"max_active_runs": 1, "episode_batch_size": 1}},
        )


def test_harness_runtime_hash_binds_continuation_helper(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[Path] = []
    original = harness.p3.sha256

    def record(data: bytes) -> str:
        return original(data)

    monkeypatch.setattr(harness.p3, "sha256", record)
    first = harness.harness_runtime_sha256()
    assert len(first) == 64
    helper = REPO_ROOT / "plugins" / "task-cann-bench" / "run_qwen_cann_l1_arm_a.py"
    entrypoint = REPO_ROOT / "plugins" / "task-cann-bench" / "run_qwen_cann_abc_pilot.py"
    reads.extend((entrypoint, helper))
    expected = {
        "plugins/task-cann-bench/run_qwen_cann_abc_pilot.py": original(entrypoint.read_bytes()),
        "plugins/task-cann-bench/run_qwen_cann_l1_arm_a.py": original(helper.read_bytes()),
    }
    assert first == original(harness.canonical_json(expected).encode("utf-8"))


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


def test_harness_parse_instances(harness: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness, "L1_INSTANCES", FIXTURE_INSTANCES)
    for bad in ("unknown", "mish,exp", "exp,exp", "", "exp,"):
        with pytest.raises(ValueError):
            harness.parse_instances(bad)
    assert harness.parse_instances("exp") == ["exp"]
    assert harness.parse_instances(" exp , mish ") == ["exp", "mish"]
    assert harness.parse_instances("exp,sigmoid,mish") == list(FIXTURE_INSTANCES)


def test_harness_parse_multilevel_catalog_instances(harness: Any) -> None:
    declared = ("l1__exp", "l2__softmax", "l3__top_k", "l4__mha")
    assert harness.parse_instances("l2__softmax,l4__mha", declared) == [
        "l2__softmax",
        "l4__mha",
    ]
    with pytest.raises(ValueError, match="catalog order"):
        harness.parse_instances("l4__mha,l2__softmax", declared)


def test_harness_parse_arms(harness: Any) -> None:
    # Default (all three) and every valid canonical-order subset.
    assert harness.parse_arms("A,B,C") == ["A", "B", "C"]
    assert harness.parse_arms("A") == ["A"]
    assert harness.parse_arms("B") == ["B"]
    assert harness.parse_arms("C") == ["C"]
    assert harness.parse_arms("B,C") == ["B", "C"]
    assert harness.parse_arms("A,C") == ["A", "C"]
    assert harness.parse_arms(" B , C ") == ["B", "C"]
    # Unknown, duplicate, out-of-order and empty selections fail closed.
    for bad in ("D", "A,D", "a", "A,A", "B,B", "B,A", "C,B", "C,A", "", "A,", ",A", " "):
        with pytest.raises(ValueError):
            harness.parse_arms(bad)


def test_harness_dry_run_arms_subset_bc_labels_and_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test, tmp_path, p3_archive, p4_archive, "--dry-run", "--arms", "B,C"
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
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["arms"] == {"B": "similarity_memory_v1", "C": "memrl_value_v1"}
    assert sorted(plan["arm_overlays"]) == ["B", "C"]
    assert "3 L1 instances x arms B/C x epochs 1 x replicate 1" in plan["schedule"]
    assert "6 Episodes in 2 Runs" in plan["schedule"]
    assert "(6 total)" in plan["evaluator_invocation"]
    assert "arm_a" not in plan["memory_invariants"]
    assert "at least one injection" in plan["memory_invariants"]["arm_b"]
    assert "Monte Carlo" in plan["memory_invariants"]["arm_c"]
    assert "not rejected" in plan["memory_invariants"]["zero_injection_episodes"]
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["arms"] == ["B", "C"]
    assert provenance["arm_profile_ids"] == {
        "B": "similarity_memory_v1",
        "C": "memrl_value_v1",
    }


def test_harness_dry_run_group_aware_c_three_epochs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--memory-profile-family",
        "group-aware-v2",
        "--arms",
        "C",
        "--instances",
        "sigmoid",
        "--epochs",
        "3",
        "--budget-profile",
        "cannbot_ops_direct_calibration_v1",
        "--max-correctness-calls",
        "12",
        "--max-performance-calls",
        "6",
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
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["memory_profile_family"] == "group-aware-v2"
    assert plan["arms"] == {"C": "group_aware_memrl_value_v2"}
    assert plan["epochs"] == 3 and plan["instances"] == ["sigmoid"]
    assert plan["engine_budget"] == {
        "max_agent_turns": 128,
        "max_input_tokens": 24_000_000,
        "max_output_tokens": 384_000,
        "max_tool_calls": 384,
        "max_wall_time_seconds": 7200.0,
    }
    assert plan["task_limits"]["max_correctness_calls"] == 12
    assert plan["task_limits"]["max_performance_calls"] == 6
    # The historical 12/6 calibration profile keeps builds unlimited.
    assert plan["task_limits"]["max_build_calls"] is None
    assert "exactly 3 Episodes in 1 Runs" in plan["schedule"]
    assert plan["frozen_memory_leaves"]["recall"] == {
        "component_id": "group_aware_similarity_recall_v2",
        "top_k_groups": 5,
        "group_key": "canonical-json([suite_id,instance_id])",
        "group_score": "max-member-cosine",
        "expansion": "all-active-members",
    }
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["memory_profile_family"] == "group-aware-v2"
    assert provenance["arm_profile_ids"] == {"C": "group_aware_memrl_value_v2"}
    assert provenance["budget_profile_id"] == "cannbot_ops_direct_calibration_v1"
    assert provenance["interactive_validation"]["max_correctness_calls"] == 12
    assert provenance["interactive_validation"]["max_performance_calls"] == 6
    assert provenance["interactive_validation"]["max_build_calls"] is None


def test_harness_dry_run_single_shot_probe_quota_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--memory-profile-family",
        "group-aware-v2",
        "--arms",
        "C",
        "--instances",
        "sigmoid",
        "--epochs",
        "1",
        "--max-build-calls",
        "1",
        "--max-correctness-calls",
        "1",
        "--max-performance-calls",
        "1",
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
    plan = json.loads((evidence / "plan.json").read_text())
    assert plan["task_limits"]["max_build_calls"] == 1
    assert plan["task_limits"]["max_correctness_calls"] == 1
    assert plan["task_limits"]["max_performance_calls"] == 1
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert provenance["interactive_validation"]["max_build_calls"] == 1
    assert provenance["interactive_validation"]["max_correctness_calls"] == 1
    assert provenance["interactive_validation"]["max_performance_calls"] == 1
    assert (
        provenance["interactive_validation"]["candidate_write_policy"]
        == "hash-snapshotted-build-ceiling-freeze/v1"
    )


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
    secret = "abc-pilot-offline-test-secret"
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
    monkeypatch.setattr(
        harness,
        "embedding_live_preflight",
        lambda *_a, **_k: {
            "component_id": "openai_embedding_provider_v1",
            "model_id": "text-embedding-3-large",
            "dimension": 3072,
        },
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
    assert acceptance["report_label"] == harness.REPORT_LABEL
    assert sorted(acceptance["arms"]) == ["A", "B", "C"]
    for arm in ("A", "B", "C"):
        assert acceptance["arms"][arm]["task_passed"] == dict.fromkeys(FIXTURE_INSTANCES, False)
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


@pytest.mark.parametrize(
    ("exception_type", "expected_status"),
    [(ValueError, "finding"), (RuntimeError, "error")],
)
def test_scanner_finding_or_error_is_observe_only_after_true_mechanism_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Any,
    l1test: Any,
    exception_type: type[Exception],
    expected_status: str,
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
    monkeypatch.setattr(
        harness.p3,
        "validate_credential_source",
        lambda *_a: l1test._FakeCredential("scanner-boundary-secret\n"),
    )
    monkeypatch.setattr(
        harness.p3,
        "deployment_live_preflight",
        lambda *_a, **_k: {"health": {"status": 200}, "models": {"status": 200}},
    )
    monkeypatch.setattr(
        harness,
        "embedding_live_preflight",
        lambda *_a, **_k: {
            "component_id": "openai_embedding_provider_v1",
            "model_id": "text-embedding-3-large",
            "dimension": 3072,
        },
    )
    monkeypatch.setattr(
        harness,
        "run_experiment_phase",
        lambda **_k: {"result": object(), "schedule": [], "trajectories": {}, "executed_epochs": 1},
    )
    monkeypatch.setattr(
        harness,
        "verify_acceptance",
        lambda **_k: {"mechanism_accepted": True, "failures": []},
    )
    scans = 0
    observed_private_paths: list[list[Path]] = []

    def scan_once_then_fail(*_a: object, **_k: object) -> dict[str, str]:
        nonlocal scans
        scans += 1
        observed_private_paths.append(list(_k["private_paths"]))
        if scans == 2:
            raise exception_type("scanner boundary fixture")
        return {"result": "clean"}

    monkeypatch.setattr(harness.p4, "scan_evidence", scan_once_then_fail)
    assert harness.main(args) == 0
    evidence = tmp_path / "evidence"
    acceptance = json.loads((evidence / "acceptance.json").read_text())
    summary = json.loads((evidence / "summary.json").read_text())
    assert acceptance["mechanism_accepted"] is True
    assert summary["acceptance"] == {"mechanism_accepted": True}
    scans_report = json.loads((evidence / "scans.json").read_text())
    assert summary["scanner_passed"] is False
    assert summary["scanner_clean"] is False
    assert summary["scanner_status"] == expected_status
    assert summary["scanner_blocking"] is False
    assert summary["scanner_policy"] == "observe_only_v1"
    assert summary["passed"] is True
    assert summary["failure"] is None
    assert scans_report == {
        "blocking": False,
        "error_type": exception_type.__name__,
        "policy": "observe_only_v1",
        "result": f"observed_{expected_status}",
    }
    assert observed_private_paths == [
        [tmp_path / "credentials"],
        [tmp_path / "credentials"],
    ]


def test_skip_evidence_scan_records_skipped_audit_and_never_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test, tmp_path, p3_archive, p4_archive, "--skip-evidence-scan"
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
        harness.p3,
        "validate_credential_source",
        lambda *_a: l1test._FakeCredential("skip-scan-offline-secret\n"),
    )
    monkeypatch.setattr(
        harness.p3,
        "deployment_live_preflight",
        lambda *_a, **_k: {"health": {"status": 200}, "models": {"status": 200}},
    )
    monkeypatch.setattr(
        harness,
        "embedding_live_preflight",
        lambda *_a, **_k: {
            "component_id": "openai_embedding_provider_v1",
            "model_id": "text-embedding-3-large",
            "dimension": 3072,
        },
    )

    def _explode(**_kwargs: object) -> None:
        raise RuntimeError("offline experiment boom")

    def _scan_must_not_run(*_a: object, **_k: object) -> None:
        raise AssertionError("scan_evidence must not run under --skip-evidence-scan")

    monkeypatch.setattr(harness, "run_experiment_phase", _explode)
    monkeypatch.setattr(harness.p4, "scan_evidence", _scan_must_not_run)
    assert harness.main(args) == 1
    evidence = tmp_path / "evidence"
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["passed"] is False and "boom" in summary["failure"]
    assert summary["scanner_passed"] is None
    assert summary["scanner_clean"] is None
    assert summary["scanner_status"] == "skipped"
    assert summary["scanner_blocking"] is False
    assert summary["scanner_policy"] == "observe_only_v1"
    scans = json.loads((evidence / "scans.json").read_text())
    assert scans == {
        "skipped": {
            "reason": "--skip-evidence-scan",
            "policy": "observe_only_v1",
            "blocking": False,
        }
    }
    # The evidence seal still runs even with the scanner skipped.
    assert (evidence / "SHA256SUMS").is_file()


# ---------------------------------------------------------------------------
# Profile / budget / resolved-config pins
# ---------------------------------------------------------------------------


def test_pilot_profile_and_budget_pins(harness: Any) -> None:
    profile = harness.pilot_profile("qwen", thinking=True, max_tokens=8192)
    data = profile.model_dump(mode="json")
    assert data["profile_id"] == "cann-abc-pilot-qwen36-27b-on"
    assert data["provider"]["base_url"] == harness.p3.ENDPOINT
    assert data["model"]["id"] == "Qwen3.6-27B"
    assert data["model"]["max_tokens"] == 8192
    assert data["transport"]["request_timeout_seconds"] == 5400.0
    assert data["transport"]["max_retries"] == 10
    assert data["session"]["fresh_session"] == "required"
    assert data["generation"]["temperature"] == 0.0
    assert data["generation"]["thinking_enabled"] is True
    budget = harness.engine_budget()
    assert budget.model_dump(mode="json") == {"schema_version": 1, **harness.l1.ENGINE_BUDGET}
    assert harness.l1.DEFAULT_BUDGET_PROFILE_ID == "full_l1_calibration_v1"
    assert "calibration" in harness.BUDGET_DECLARATION
    assert harness.ARMS == ("A", "B", "C")
    assert harness.ARM_PROFILE_IDS == {
        "A": "no_memory_v1",
        "B": "similarity_memory_v1",
        "C": "memrl_value_v1",
    }
    assert harness.PILOT_EPOCHS == 1 and harness.PILOT_REPLICATES == 1
    assert harness.TOP_K1 == 5 and harness.TOP_K2 == 3
    assert harness.LAMBDA == 0.5 and harness.Q_INIT == 0.5
    assert harness.MONTE_CARLO_ALPHA == 0.1
    assert harness.FORMER_COMPONENT_ID == "cann_evidence_capsule_v1"
    # Full-L1 snapshot defaults/pins are inherited from the L1 harness.
    assert harness.EXPECTED_SNAPSHOT_HASH == harness.l1.EXPECTED_SNAPSHOT_HASH
    assert harness.DEFAULT_SNAPSHOT_ROOT == harness.l1.DEFAULT_SNAPSHOT_ROOT
    assert harness.L1_INSTANCES == harness.l1.L1_INSTANCES
    assert harness.ENGINE_BUDGET == harness.l1.ENGINE_BUDGET


def test_embedding_provenance_is_resolved_from_real_registry(harness: Any) -> None:
    resolved = harness.resolve_embedding_deployment(
        harness.p3._DEFAULT_LOADED_REGISTRY,
        "openai_text_embedding_3_large_v1",
    )
    provenance = harness.embedding_deployment_provenance(resolved)
    assert provenance["component_id"] == "openai_embedding_provider_v1"
    assert provenance["embedding_deployment_id"] == resolved.embedding_deployment_id
    assert provenance["model_id"] == "text-embedding-3-large"
    assert provenance["model_version"] == resolved.entry_sha256
    assert provenance["dimension"] == 3072
    assert provenance["normalized"] is True


@pytest.mark.parametrize(
    ("deployment_id", "credential_id", "max_tokens", "model_id", "profile_id", "extension"),
    [
        (
            "deepseek_v4_flash_v1",
            "deepseek-api.key",
            384000,
            "deepseek-v4-flash",
            "cann-abc-pilot-deepseek-v4-flash-on-deepseek_v4_flash_v1",
            None,
        ),
    ],
)
def test_external_model_profile_and_resolved_identity_are_not_qwen_hardcoded(
    harness: Any,
    l1test: Any,
    tmp_path: Path,
    deployment_id: str,
    credential_id: str,
    max_tokens: int,
    model_id: str,
    profile_id: str,
    extension: dict[str, Any] | None,
) -> None:
    endpoint = harness.p3.DEPLOYMENT_ENDPOINTS[deployment_id]
    profile = harness.pilot_profile(
        credential_id,
        thinking=True,
        max_tokens=max_tokens,
        endpoint=endpoint,
        deployment_id=deployment_id,
    )
    assert profile.profile_id == profile_id
    assert profile.model.id == model_id
    assert profile.provider.request_body_extension == extension

    ns = _preflight_namespace(harness, l1test, tmp_path)
    ns.preflight.profile = profile
    resolved, _evidence = harness.resolved_experiment(ns.args, ns.preflight)
    for arm in resolved.arms:
        assert arm.resolved_config["model"] == {
            "provider": profile.provider.id,
            "id": model_id,
        }


# ---------------------------------------------------------------------------
# CANNTechnicalEmbedder fixture
# ---------------------------------------------------------------------------

_SIGMOID_QUERY = (
    "Implement the CANN Bench `sigmoid` operator in the fresh workspace. "
    "First read the exact public task files; then call `run_build`. "
    "The evaluator and NPU correctness run occur after your final response."
)
_MISH_QUERY = _SIGMOID_QUERY.replace("sigmoid", "mish")


def _capsule_searchable(instance: str, *, failed: bool = False) -> str:
    status = "fail" if failed else "pass"
    signature = "error[E001]_type_mismatch" if failed else "none"
    build = "no" if failed else "yes"
    return (
        f"cann_evidence_capsule_v1 instance:{instance} task_status:{status} "
        f"failure_class:{'effective_failure' if failed else 'success'} "
        f"build_attempts:1 build_success:{build} error_signature:{signature} "
        f"case:{instance}-case-0={status}"
    )


def test_technical_embedder_metadata_determinism_and_normalization(harness: Any) -> None:
    embedder = harness.CANNTechnicalEmbedder()
    assert embedder.component_id == "cann_technical_embedder_v1"
    assert embedder.model_id == "cann-technical-embedder"
    assert embedder.model_version == "v1"
    assert embedder.dimension == 1 + 8 + 10 == 19
    assert embedder.dtype == "f4"
    assert embedder.normalized is True
    first = embedder.embed(_SIGMOID_QUERY)
    assert first == embedder.embed(_SIGMOID_QUERY)
    assert len(first) == 19
    assert math.isclose(sum(value * value for value in first), 1.0, rel_tol=1e-9)
    # Featureless text embeds to the zero vector (cosine 0.0 by convention).
    assert embedder.embed("zzz qqq 123") == [0.0] * 19
    # The embedder is a pure lexical fixture: no I/O, no clock, no RNG.
    provenance = harness.technical_embedder_provenance()
    assert provenance["dimension"] == 19
    assert "no semantic/retrieval-quality claim" in provenance["purpose"]


def test_technical_embedder_positive_cross_task_and_operator_discrimination(
    harness: Any,
) -> None:
    embedder = harness.CANNTechnicalEmbedder()
    sigmoid_query = embedder.embed(_SIGMOID_QUERY)
    mish_query = embedder.embed(_MISH_QUERY)
    sigmoid_capsule = embedder.embed(_capsule_searchable("sigmoid"))
    mish_capsule = embedder.embed(_capsule_searchable("mish"))
    # Cross-task similarity is strictly positive via the shared CANN dimension.
    assert cosine_similarity(sigmoid_query, mish_capsule) > 0.0
    assert cosine_similarity(mish_query, sigmoid_capsule) > 0.0
    # Same-operator structure still dominates the shared dimension.
    assert cosine_similarity(sigmoid_query, sigmoid_capsule) > cosine_similarity(
        sigmoid_query, mish_capsule
    )
    assert cosine_similarity(mish_query, mish_capsule) > cosine_similarity(
        mish_query, sigmoid_capsule
    )
    # Status/error tags discriminate outcomes of the same operator: the
    # failure capsule carries fail/failure/error structure the pass capsule
    # lacks, and error-flavored technical text embeds closer to it.
    failed_capsule = embedder.embed(_capsule_searchable("sigmoid", failed=True))
    assert failed_capsule != sigmoid_capsule
    error_text = embedder.embed(
        "CANN sigmoid operator fail with compiler error signature type mismatch"
    )
    assert cosine_similarity(error_text, failed_capsule) > cosine_similarity(
        error_text, sigmoid_capsule
    )


def test_technical_embedder_operator_boundaries_and_tags(harness: Any) -> None:
    embedder = harness.CANNTechnicalEmbedder()
    operators = embedder.OPERATORS
    assert tuple(operators) == tuple(harness.l1.L1_INSTANCES)
    # `exp` never fires inside `explain`/`experience` (underscore-aware boundary).
    vector = embedder.embed("explain the concrete blocking compiler error from experience")
    operator_dims = vector[1 : 1 + len(operators)]
    assert operator_dims == [0.0] * len(operators)
    # Multi-underscore operators match as one operator, never as fragments.
    vector = embedder.embed("Implement the CANN Bench `foreach_addcdiv_scalar` operator")
    operator_dims = vector[1 : 1 + len(operators)]
    assert operator_dims[operators.index("foreach_addcdiv_scalar")] > 0.0
    assert operator_dims[operators.index("foreach_norm")] == 0.0
    # API tags fire on the declared tool names only.
    base = 1 + len(operators)
    tags = embedder.TAGS
    with_build = embedder.embed("call `run_build` after write_text_file edits")
    assert with_build[base + tags.index("run_build")] > 0.0
    assert with_build[base + tags.index("write_text_file")] > 0.0
    assert with_build[base + tags.index("list_workspace")] == 0.0


# ---------------------------------------------------------------------------
# Resolved A/B/C config and profile binding
# ---------------------------------------------------------------------------


def _preflight_namespace(harness: Any, l1test: Any, tmp_path: Path) -> SimpleNamespace:
    reports = {
        task: l1test._report(task, total=FIXTURE_CASE_COUNTS[task], failed=0)
        for task in FIXTURE_INSTANCES
    }
    suite, config, instances = l1test._cann_suite(tmp_path, reports=reports)
    profile = harness.pilot_profile("qwen", thinking=False, max_tokens=8192)
    specs = harness.p5.cann_tool_specs(suite, instances[0], expected_tools=harness.CANN_TOOLS)
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    preflight = harness.Preflight(
        provenance={
            "embedder": harness.technical_embedder_provenance(),
            "evaluator_launcher_sha256": "cd" * 32,
            "interactive_validation": {"task_plugin_sha256": "ef" * 32},
            "harness_sha256": "01" * 32,
        },
        suite=suite,
        config=config,
        snapshot_hash=snapshot.snapshot_hash,
        instances=instances,
        golden_hashes=["ab" * 32],
        public_case_counts=harness.public_case_counts(config),
        run_id="abc-pilot-test",
        profile=profile,
        tool_specs=specs,
    )
    args = SimpleNamespace(
        experiment_id="abc-pilot-test",
        seed=20260731,
        instances=list(FIXTURE_INSTANCES),
        arms=list(harness.ARMS),
        episode_batch_size=1,
    )
    return SimpleNamespace(args=args, preflight=preflight, suite=suite, config=config)


def test_resolved_config_abc_allowed_differences_and_leaves(
    harness: Any, l1test: Any, tmp_path: Path
) -> None:
    ns = _preflight_namespace(harness, l1test, tmp_path)
    resolved, evidence = harness.resolved_experiment(ns.args, ns.preflight)
    assert [arm.arm_id for arm in resolved.arms] == ["A", "B", "C"]
    assert resolved.epochs == 1 and resolved.replicates == 1
    assert resolved.schedule_mode.value == "interleaved"
    assert resolved.instance_ids == list(FIXTURE_INSTANCES)
    by_arm = {arm.arm_id: arm.resolved_config for arm in resolved.arms}
    # Every non-memory factor is byte-identical across arms (gate-enforced).
    assert {key for config in by_arm.values() for key in config} == {
        "model",
        "runtime",
        "task",
        "static_knowledge",
        "tools",
        "prompt",
        "budget",
        "memory",
        "concurrency",
        "episode_retry",
    }
    non_memory = [{k: v for k, v in config.items() if k != "memory"} for config in by_arm.values()]
    assert non_memory[0] == non_memory[1] == non_memory[2]
    for config in by_arm.values():
        assert config["concurrency"] == _concurrency(1, "synchronous")
        assert config["runtime"]["profile_sha256"] == harness.profile_sha256(ns.preflight.profile)
        assert config["memory"]["former"] == {
            "component_id": "cann_evidence_capsule_v1",
            "reflection": {
                "mode": "llm",
                "model_source": "experiment_model",
                "prompt_id": "cann_post_verifier_reflection_v2",
            },
        }
        assert config["budget"]["max_agent_turns"] == 96
        assert config["task"]["snapshot_hash"] == ns.preflight.snapshot_hash
        # The evaluator launcher identity is a treatment input: it selects the
        # evaluator patch level, so it must ride the resolved config (a launcher
        # change then moves resolved_hash and code-upgrade continuation has a
        # real diff to bind).
        assert (
            config["task"]["evaluator_launcher_sha256"]
            == ns.preflight.provenance["evaluator_launcher_sha256"]
        )
        # The task plugin identity is equally a treatment input: its code
        # generates the agent-facing Task prompt and interactive feedback, so a
        # plugin change must move resolved_hash for continuation binding.
        assert (
            config["task"]["task_plugin_sha256"]
            == ns.preflight.provenance["interactive_validation"]["task_plugin_sha256"]
        )
        # The harness entrypoint identity rides the resolved config for the
        # same reason: a harness-only fix must move resolved_hash so the
        # attested code-upgrade continuation has a real diff to bind.
        assert config["task"]["harness_sha256"] == ns.preflight.provenance["harness_sha256"]
    # Arm A: every activation leaf explicitly null.
    memory_a = by_arm["A"]["memory"]
    assert memory_a["profile_id"] == "no_memory_v1"
    assert memory_a["recall"] is None and memory_a["injector"] is None
    assert "selection" not in memory_a and "credit" not in memory_a and "utility" not in memory_a
    # Arm B: shared recall top_k1=5 + injector defaults; similarity top_k2=3;
    # no-op credit/utility.
    memory_b = by_arm["B"]["memory"]
    assert memory_b["profile_id"] == "similarity_memory_v1"
    assert memory_b["recall"] == {"component_id": "similarity_recall_v1", "top_k": 5}
    assert memory_b["injector"] == {"component_id": "fixed_template_injector_v1"}
    assert memory_b["selection"] == {"component_id": "similarity_topk_selection_v1", "top_k": 3}
    assert memory_b["credit"] == {"component_id": "noop_credit_v1"}
    assert memory_b["utility"] == {"component_id": "noop_utility_v1"}
    # Arm C: identical recall/injector to B; MemRL value selection
    # top_k1=5/top_k2=3/lambda=0.5/Q_init=0.5; uniform credit; MC alpha=0.1.
    memory_c = by_arm["C"]["memory"]
    assert memory_c["profile_id"] == "memrl_value_v1"
    assert memory_c["recall"] == memory_b["recall"]
    assert memory_c["injector"] == memory_b["injector"]
    assert memory_c["selection"] == {
        "component_id": "memrl_value_selection_v1",
        "delta": 0.0,
        "top_k1": 5,
        "top_k2": 3,
        "lambda_": 0.5,
        "default_utility": 0.5,
    }
    assert memory_c["credit"] == {"component_id": "uniform_injected_credit_v1"}
    assert memory_c["utility"] == {
        "component_id": "monte_carlo_utility_v1",
        "alpha": 0.1,
        "initial_value": 0.5,
    }
    # Every arm difference path is covered by the exact allowed entries, and
    # memory.former never appears as a difference.
    allowed = set(harness.ALLOWED_ARM_DIFFERENCES)
    for arm in resolved.arms:
        assert arm.differences, "each arm must declare its factor drift"
        for difference in arm.differences:
            assert difference.path != "memory.former"
            assert harness.l1 is not None  # keep harness import obvious
            assert any(
                difference.path == entry[: -len(".*")]
                or difference.path.startswith(entry[: -len(".*")] + ".")
                if entry.endswith(".*")
                else difference.path == entry
                for entry in allowed
            )
    assert evidence["report_label"] == harness.REPORT_LABEL
    assert evidence["allowed_arm_differences"] == list(harness.ALLOWED_ARM_DIFFERENCES)
    assert evidence["frozen_memory_leaves"]["selection_c"]["top_k1"] == 5
    assert evidence["embedder"]["component_id"] == "cann_technical_embedder_v1"
    assert evidence["concurrency"] == _concurrency(1, "synchronous")
    assert "3 L1 instances x arms A/B/C" in evidence["schedule"]


def test_explicit_batch_two_is_a_shared_non_arm_treatment(
    harness: Any, l1test: Any, tmp_path: Path
) -> None:
    ns = _preflight_namespace(harness, l1test, tmp_path)
    ns.args.episode_batch_size = 2
    resolved, evidence = harness.resolved_experiment(ns.args, ns.preflight)
    expected = _concurrency(2, "synchronous")
    assert evidence["concurrency"] == expected
    assert all(arm.resolved_config["concurrency"] == expected for arm in resolved.arms)
    assert "shared-Bank synchronous window of 2" in evidence["schedule"]
    assert harness.experiment_concurrency(ns.args).model_dump(mode="json") == {
        "schema_version": 1,
        **expected,
        "failure_policy": "drain_active_then_stop",
    }


def test_group_aware_v2_is_explicit_and_preserves_v1_default(
    harness: Any, l1test: Any, tmp_path: Path
) -> None:
    ns = _preflight_namespace(harness, l1test, tmp_path)

    legacy, legacy_evidence = harness.resolved_experiment(ns.args, ns.preflight)
    legacy_by_arm = {arm.arm_id: arm.resolved_config["memory"] for arm in legacy.arms}
    assert legacy_evidence["memory_profile_family"] == "v1"
    assert legacy_by_arm["C"]["profile_id"] == "memrl_value_v1"
    assert legacy_by_arm["C"]["recall"] == {
        "component_id": "similarity_recall_v1",
        "top_k": 5,
    }

    ns.args.memory_profile_family = "group-aware-v2"
    grouped, grouped_evidence = harness.resolved_experiment(ns.args, ns.preflight)
    grouped_by_arm = {arm.arm_id: arm.resolved_config["memory"] for arm in grouped.arms}
    assert grouped_evidence["memory_profile_family"] == "group-aware-v2"
    assert grouped_evidence["arm_profile_ids"] == {
        "A": "no_memory_v1",
        "B": "group_aware_similarity_memory_v2",
        "C": "group_aware_memrl_value_v2",
    }
    assert (
        grouped_by_arm["B"]["recall"]
        == grouped_by_arm["C"]["recall"]
        == {
            "component_id": "group_aware_similarity_recall_v2",
            "top_k_groups": 5,
        }
    )
    assert grouped_by_arm["C"]["selection"]["component_id"] == (
        "group_aware_memrl_value_selection_v2"
    )
    assert grouped_by_arm["C"]["selection"]["top_k1"] == 5
    assert grouped_by_arm["C"]["selection"]["top_k2"] == 3
    assert grouped_evidence["frozen_memory_leaves"]["recall"]["expansion"] == ("all-active-members")


def test_resolved_config_combines_l2_multi_epoch_with_exact_pi_resource_identity(
    harness: Any, l1test: Any, tmp_path: Path
) -> None:
    ns = _preflight_namespace(harness, l1test, tmp_path)
    ns.args.instances = ("add_custom__shape_001",)
    ns.args.epochs = 2
    ns.args.max_tokens = 8192
    ns.args.thinking = False
    ns.preflight.provenance["expected_snapshot_hash"] = ns.preflight.snapshot_hash
    ns.args.pi_resource_bundle_config = harness.PiResourceBundleConfig(
        profile_id="cannbot_ops_direct_a2_v1",
        resource_ref="cannbot-skill://ops-direct-invoke/a2/commit",
        source_path=tmp_path,
        tree_sha256="a" * 64,
    )
    resolved, evidence = harness.resolved_experiment(ns.args, ns.preflight)
    assert resolved.epochs == 2
    assert "1 CANN Task instances x arms A/B/C x epochs 2" in evidence["schedule"]
    plan = harness.dry_run_plan(ns.args, ns.preflight)
    assert plan["epochs"] == 2
    assert "1 CANN Task instances x arms A/B/C x epochs 2" in plan["schedule"]
    assert plan["pi_resource_bundle"] == {
        "profile_id": "cannbot_ops_direct_a2_v1",
        "resource_ref": "cannbot-skill://ops-direct-invoke/a2/commit",
        "tree_sha256": "a" * 64,
    }
    for arm in resolved.arms:
        runtime = arm.resolved_config["runtime"]
        assert runtime["resource_refs"] == ["cannbot-skill://ops-direct-invoke/a2/commit"]
        assert runtime["resource_bundle"] == {
            "profile_id": "cannbot_ops_direct_a2_v1",
            "resource_ref": "cannbot-skill://ops-direct-invoke/a2/commit",
            "tree_sha256": "a" * 64,
        }


def _provider_request_event(tools: list[dict[str, Any]]) -> Any:
    return SimpleNamespace(
        kind=SimpleNamespace(value="provider_raw_request"),
        payload={"body_base64": _b64(json.dumps({"tools": tools}))},
    )


def _wire_tool(name: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


def test_cannbot_first_request_tool_gate_accepts_exact_native_surface(harness: Any) -> None:
    specs = [
        {"name": "read_text_file", "input_schema": {"type": "object"}},
        {"name": "write_text_file", "input_schema": {"type": "object"}},
        {"name": "list_workspace", "input_schema": {"type": "object", "properties": {}}},
        {"name": "run_build", "input_schema": {"type": "object", "properties": {}}},
        {"name": "submit", "input_schema": {"type": "object", "properties": {}}},
    ]
    tools = [
        _wire_tool("list_workspace", specs[2]["input_schema"]),
        _wire_tool("submit", specs[4]["input_schema"]),
        _wire_tool(
            "read",
            {
                "type": "object",
                "properties": {"path": {}, "offset": {}, "limit": {}},
                "required": ["path"],
            },
        ),
        _wire_tool(
            "subagent",
            {
                "type": "object",
                "properties": {
                    "role": {
                        "anyOf": [
                            {"const": role}
                            for role in ("architect", "design_reviewer", "developer", "reviewer")
                        ]
                    },
                    "prompt": {},
                },
                "required": ["role", "prompt"],
            },
        ),
    ]
    assert harness.verify_cannbot_first_request_tools([_provider_request_event(tools)], specs) == []


def test_cannbot_first_request_tool_gate_accepts_manifest_driven_flash_surface(
    harness: Any,
) -> None:
    specs = [
        {"name": "read_text_file", "input_schema": {"type": "object"}},
        {"name": "write_text_file", "input_schema": {"type": "object"}},
        {"name": "list_workspace", "input_schema": {"type": "object", "properties": {}}},
        {"name": "run_build", "input_schema": {"type": "object", "properties": {}}},
        {"name": "run_correctness", "input_schema": {"type": "object", "properties": {}}},
        {"name": "run_performance", "input_schema": {"type": "object", "properties": {}}},
        {"name": "submit", "input_schema": {"type": "object", "properties": {}}},
    ]
    runtime = harness.PiResourceRuntimeSpec.model_validate(
        {
            "orchestration_mode": "primary_with_review",
            "plugin_root": "plugin/plugins-official/ops-direct-invoke-flash",
            "root_prompt_path": "plugin/plugins-official/ops-direct-invoke-flash/AGENTS.md",
            "entry_skill_path": (
                "plugin/plugins-official/ops-direct-invoke-flash/skills/"
                "ops-direct-invoke-flash/SKILL.md"
            ),
            "skill_roots": ["plugin/plugins-official/ops-direct-invoke-flash/skills"],
            "main_native_file_access": "read_write",
            "main_task_tools": [
                "list_workspace",
                "run_build",
                "run_correctness",
                "run_performance",
                "submit",
            ],
            "roles": [
                {
                    "name": "reviewer",
                    "prompt_path": (
                        "plugin/plugins-official/ops-direct-invoke-flash/agents/reviewer.md"
                    ),
                    "native_file_access": "read_only",
                    "task_tools": [
                        "list_workspace",
                        "run_build",
                        "run_correctness",
                        "run_performance",
                    ],
                    "repeatable": True,
                }
            ],
            "required_role_sequence": ["reviewer"],
        }
    )
    tools = [
        *[_wire_tool(str(spec["name"]), spec["input_schema"]) for spec in specs[2:]],
        _wire_tool(
            "read",
            {
                "type": "object",
                "properties": {"path": {}, "offset": {}, "limit": {}},
                "required": ["path"],
            },
        ),
        _wire_tool(
            "write",
            {
                "type": "object",
                "properties": {"path": {}, "content": {}},
                "required": ["path", "content"],
            },
        ),
        _wire_tool(
            "edit",
            {
                "type": "object",
                "properties": {
                    "path": {},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"oldText": {}, "newText": {}},
                            "required": ["oldText", "newText"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        ),
        _wire_tool(
            "subagent",
            {
                "type": "object",
                "properties": {
                    "role": {"anyOf": [{"const": "reviewer"}]},
                    "prompt": {},
                },
                "required": ["role", "prompt"],
            },
        ),
    ]
    assert (
        harness.verify_cannbot_first_request_tools([_provider_request_event(tools)], specs, runtime)
        == []
    )


def test_cannbot_first_request_tool_gate_rejects_hidden_backend_or_shell(harness: Any) -> None:
    specs = [
        {"name": "read_text_file", "input_schema": {"type": "object"}},
        {"name": "write_text_file", "input_schema": {"type": "object"}},
    ]
    event = _provider_request_event(
        [
            _wire_tool("read_text_file", {"type": "object"}),
            _wire_tool("shell", {"type": "object"}),
        ]
    )
    assert harness.verify_cannbot_first_request_tools([event], specs) == [
        "first request does not expose exactly the configured CANNBot/Pi tools"
    ]


def test_active_wire_window_handles_resume_and_zero_turn_pretermination(harness: Any) -> None:
    def request_event(purpose: str, sha: str) -> Any:
        return SimpleNamespace(payload={"purpose": purpose, "artifact_sha256": sha})

    def request_json(offset: int) -> str:
        return harness.AgentRunRequest(
            episode_id="ep", budget=harness.Budget(), seed=1, resume_turn_offset=offset
        ).model_dump_json()

    artifacts = {"a" * 64: request_json(0), "b" * 64: request_json(3)}
    trajectory = [
        harness.RuntimeEvent(
            kind=harness.RuntimeEventKind.TURN_START, payload={"turn_index": index}
        )
        for index in (1, 2, 3, 4)
    ]
    assembled = request_event("assembled_request", "a" * 64)
    resumed = request_event("resume_request", "b" * 64)

    # A fresh Episode verifies its full trajectory against the assembled request.
    request, window, failure = harness.active_wire_window(
        trajectory, [assembled], artifacts.get, zero_turn_preterminated=False
    )
    assert failure is None
    assert request is not None and request.resume_turn_offset == 0
    assert window == trajectory

    # A continued Episode is verified on its resumed segment only.
    request, window, failure = harness.active_wire_window(
        trajectory, [assembled, resumed], artifacts.get, zero_turn_preterminated=False
    )
    assert failure is None
    assert request is not None and request.resume_turn_offset == 3
    assert [event.payload["turn_index"] for event in window] == [4]

    # A continued Episode without its first resumed turn still fails closed.
    request, _window, failure = harness.active_wire_window(
        trajectory[:3], [assembled, resumed], artifacts.get, zero_turn_preterminated=False
    )
    assert request is not None
    assert failure == "continuation trajectory lacks its first resumed turn"

    # A zero-new-turn preterminated Episode has no resumed turn to slice for:
    # verify the complete pre-pause trajectory against the assembled request.
    request, window, failure = harness.active_wire_window(
        trajectory, [assembled, resumed], artifacts.get, zero_turn_preterminated=True
    )
    assert failure is None
    assert request is not None and request.resume_turn_offset == 0
    assert window == trajectory

    # Ambiguous request identity still fails closed.
    _request, _window, failure = harness.active_wire_window(
        trajectory, [assembled, assembled], artifacts.get, zero_turn_preterminated=False
    )
    assert failure == "expected one assembled request and optional resume requests"


def test_cannbot_injected_memory_is_visible_to_main_and_all_children(harness: Any) -> None:
    injected_text = "Relevant past experience:\n\n[memory 1]\nlesson\n\nEnd."
    block = f"<memory_context>\n{injected_text}\n</memory_context>"

    def request(session_id: str, kind: str) -> Any:
        return SimpleNamespace(
            kind=SimpleNamespace(value="provider_raw_request"),
            payload={
                "provider_session_id": session_id,
                "provider_session_kind": kind,
                "body_base64": _b64(
                    json.dumps({"messages": [{"role": "system", "content": f"runtime\n{block}"}]})
                ),
            },
        )

    context = SimpleNamespace(injected_text=injected_text, memory_ids=["mem-1"])
    events = [request("ep:main", "main")] + [
        request(f"ep:child:{index}", "subagent") for index in range(4)
    ]
    assert harness.verify_cannbot_memory_visibility(events, context) == []
    assert any(
        "exactly one main and four child" in failure
        for failure in harness.verify_cannbot_memory_visibility(events[:-1], context)
    )


def test_resolved_config_gate_rejects_undeclared_drift(
    harness: Any, l1test: Any, tmp_path: Path
) -> None:
    from memrl.experiment.config import ArmSpec, ExperimentPlan, ScheduleMode, resolve_experiment
    from memrl.experiment.errors import ConfigGateError

    ns = _preflight_namespace(harness, l1test, tmp_path)
    base = {
        "model": {"provider": "local-vllm-qwen", "id": harness.MODEL},
        "runtime": {"plugin_id": harness.RUNTIME_PLUGIN_ID},
        "task": {"suite_id": "cann_bench", "snapshot_hash": ns.preflight.snapshot_hash},
        "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
        "tools": {"schema_hash": "0" * 64},
        "prompt": {"template_hash": "0" * 64},
        "budget": dict(harness.ENGINE_BUDGET),
        "memory": harness._memory_base(),
    }

    def plan(*, allowed: list[str], overlays: dict[str, Any]) -> ExperimentPlan:
        return ExperimentPlan(
            experiment_id="gate-test",
            seed=1,
            epochs=1,
            replicates=1,
            instance_ids=list(FIXTURE_INSTANCES),
            base_config=base,
            arms=[
                ArmSpec(arm_id=arm, overlay=overlays.get(arm, harness.arm_overlay(arm)))
                for arm in harness.ARMS
            ],
            allowed_arm_differences=allowed,
            schedule_mode=ScheduleMode.INTERLEAVED,
        )

    # Dropping one exact entry rejects the drift it legitimately allowed.
    with pytest.raises(ConfigGateError):
        resolve_experiment(
            plan(
                allowed=[a for a in harness.ALLOWED_ARM_DIFFERENCES if a != "memory.credit.*"],
                overlays={},
            )
        )
    # Drift outside the declared factors (budget) is rejected outright.
    with pytest.raises(ConfigGateError):
        resolve_experiment(
            plan(
                allowed=list(harness.ALLOWED_ARM_DIFFERENCES),
                overlays={"B": {"budget": {"max_agent_turns": 47}}},
            )
        )
    # A former mismatch is never an allowed difference.
    with pytest.raises(ConfigGateError):
        resolve_experiment(
            plan(
                allowed=list(harness.ALLOWED_ARM_DIFFERENCES),
                overlays={"C": {"memory": {"former": {"component_id": "episode_capsule_v1"}}}},
            )
        )


def test_abc_profile_factory_binds_frozen_leaves(harness: Any, tmp_path: Path) -> None:
    from memrl.experiment.runner import abc_profile_factory
    from memrl.memory.formers import CANNEvidenceCapsuleFormer
    from memrl.memory.index import ExactIndexConfig
    from memrl.memory.learner import (
        MonteCarloUtilityConfig,
        MonteCarloUtilityUpdater,
        NoOpCreditPolicy,
        NoOpUtilityUpdater,
        UniformInjectedCreditPolicy,
    )
    from memrl.memory.recall import SimilarityRecallConfig
    from memrl.memory.selection import (
        MemRLValueSelectionConfig,
        MemRLValueSelectionPolicy,
        NullSelectionPolicy,
        SimilarityTopKSelectionConfig,
        SimilarityTopKSelectionPolicy,
    )
    from memrl.storage.artifact_store import FilesystemArtifactStore
    from memrl.storage.sqlite_store import SQLiteEventStore

    ns_args = SimpleNamespace(
        experiment_id="abc-bind-test",
        seed=1,
        instances=list(FIXTURE_INSTANCES),
        arms=list(harness.ARMS),
    )
    base_preflight = SimpleNamespace(
        profile=harness.pilot_profile("qwen", thinking=False, max_tokens=8192),
        snapshot_hash="ab" * 32,
        tool_specs=[],
        provenance={
            "embedder": harness.technical_embedder_provenance(),
            "evaluator_launcher_sha256": "cd" * 32,
            "interactive_validation": {"task_plugin_sha256": "ef" * 32},
            "harness_sha256": "01" * 32,
        },
    )
    resolved, _evidence = harness.resolved_experiment(ns_args, base_preflight)
    embedder = harness.CANNTechnicalEmbedder()
    for arm in resolved.arms:
        store = SQLiteEventStore(tmp_path / f"{arm.arm_id}.sqlite")
        try:
            index_config = ExactIndexConfig(
                namespace=f"ns-{arm.arm_id}",
                index_version="exact_v1",
                model_id=embedder.model_id,
                model_version=embedder.model_version,
                dimension=embedder.dimension,
                dtype=embedder.dtype,
            )
            profile = abc_profile_factory(
                arm,
                store,
                FilesystemArtifactStore(tmp_path / f"art-{arm.arm_id}"),
                embedder,
                index_config,
            )
            assert isinstance(profile.former, CANNEvidenceCapsuleFormer)
            if arm.arm_id == "A":
                assert profile.profile_id == "no_memory_v1"
                assert isinstance(profile.retriever.selection, NullSelectionPolicy)
            elif arm.arm_id == "B":
                assert profile.profile_id == "similarity_memory_v1"
                recall = profile.retriever.recall.config
                assert isinstance(recall, SimilarityRecallConfig)
                assert recall.top_k == 5 and recall.min_similarity is None
                assert recall.utility_learner_id is None
                selection = profile.retriever.selection
                assert isinstance(selection, SimilarityTopKSelectionPolicy)
                assert isinstance(selection.config, SimilarityTopKSelectionConfig)
                assert selection.config.top_k == 3
                assert profile.injector.config.max_tokens is None
                assert isinstance(profile.credit, NoOpCreditPolicy)
                assert isinstance(profile.utility, NoOpUtilityUpdater)
            else:
                assert profile.profile_id == "memrl_value_v1"
                recall = profile.retriever.recall.config
                assert isinstance(recall, SimilarityRecallConfig)
                assert recall.top_k == 5
                # The utility binding is derived from memory.utility.
                assert recall.utility_learner_id == "monte_carlo"
                assert recall.utility_learner_version == "v1"
                assert recall.utility_context_key == "global"
                selection = profile.retriever.selection
                assert isinstance(selection, MemRLValueSelectionPolicy)
                assert isinstance(selection.config, MemRLValueSelectionConfig)
                assert selection.config.top_k1 == 5 and selection.config.top_k2 == 3
                assert selection.config.lambda_ == 0.5
                assert selection.config.default_utility == 0.5
                assert isinstance(profile.credit, UniformInjectedCreditPolicy)
                utility = profile.utility
                assert isinstance(utility, MonteCarloUtilityUpdater)
                assert isinstance(utility.config, MonteCarloUtilityConfig)
                assert utility.config.alpha == 0.1
                assert utility.config.initial_value == 0.5
                # selection.default_utility == utility.initial_value (Q_init).
                assert selection.config.default_utility == utility.config.initial_value
        finally:
            store.close()


# ---------------------------------------------------------------------------
# Fake Qwen runtime through the actual ExperimentRunner (all three arms)
# ---------------------------------------------------------------------------


def _pass_reports(l1test: Any) -> dict[str, dict[str, Any] | None]:
    return {
        task: l1test._report(task, total=FIXTURE_CASE_COUNTS[task], failed=0)
        for task in FIXTURE_INSTANCES
    }


def _full_run(
    harness: Any,
    l1test: Any,
    smoketest: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reports: dict[str, dict[str, Any] | None],
    exit_codes: dict[str, int] | None = None,
    inject_memory: bool = True,
    instances: tuple[str, ...] = FIXTURE_INSTANCES,
    arms: tuple[str, ...] = ("A", "B", "C"),
    epochs: int = 1,
    profile_family: str = "v1",
    episode_batch_size: int = 1,
    case_counts: dict[str, int] | None = None,
    retry_policy: Any = None,
    fail_first_transport: bool = False,
) -> dict[str, Any]:
    """One actual interleaved ExperimentRunner schedule with fake runtimes."""
    from memrl.experiment.concurrency import RunConcurrencyConfig
    from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory

    monkeypatch.setattr(harness, "L1_INSTANCES", instances)
    case_counts = case_counts or {task: FIXTURE_CASE_COUNTS[task] for task in instances}
    suite, config, instance_objs = l1test._cann_suite(
        tmp_path,
        reports=reports,
        exit_codes=exit_codes,
        instances=instances,
        case_counts=case_counts,
    )
    profile = harness.pilot_profile("qwen", thinking=False, max_tokens=8192)
    specs = harness.p5.cann_tool_specs(suite, instance_objs[0], expected_tools=harness.CANN_TOOLS)
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    preflight = harness.Preflight(
        provenance={
            "embedder": harness.technical_embedder_provenance(),
            "evaluator_launcher_sha256": "cd" * 32,
            "interactive_validation": {"task_plugin_sha256": "ef" * 32},
            "harness_sha256": "01" * 32,
        },
        suite=suite,
        config=config,
        snapshot_hash=snapshot.snapshot_hash,
        instances=instance_objs,
        golden_hashes=["ab" * 32],
        public_case_counts=harness.public_case_counts(config),
        run_id="abc-pilot-test",
        profile=profile,
        tool_specs=specs,
    )
    args = SimpleNamespace(
        experiment_id="abc-pilot-test",
        seed=20260731,
        instances=list(instances),
        arms=list(arms),
        epochs=epochs,
        memory_profile_family=profile_family,
        episode_batch_size=episode_batch_size,
    )
    resolved, _evidence = harness.resolved_experiment(args, preflight)
    runtimes: dict[str, Any] = {}
    reflection_runtimes: dict[str, Any] = {}

    def runtime_factory(scheduled: object, _instance: object) -> Any:
        runtime = smoketest.MemoryFakeQwenRuntime(
            profile=profile, max_tokens=8192, inject_memory=inject_memory
        )
        if fail_first_transport and scheduled.episode_index == 0:
            from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind

            def fail(request, gateway):
                del request, gateway
                event = RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={"stage": "provider_transport", "message": "gateway 503"},
                )
                runtime.events.append(event)
                yield event

            runtime.run = fail
        runtimes[str(scheduled.episode_id)] = runtime  # type: ignore[attr-defined]
        return runtime

    def reflection_runtime_factory(scheduled: object, _instance: object) -> Any:
        runtime = smoketest.MemoryFakeQwenRuntime(profile=profile, max_tokens=8192)
        reflection_runtimes[str(scheduled.episode_id)] = runtime  # type: ignore[attr-defined]
        return runtime

    runner = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "engine",
            episode_retry=retry_policy,
            checkpoint_policy="epoch" if retry_policy is not None else "episode",
            embedder_factory=lambda run: harness.CANNTechnicalEmbedder(),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
            reflection_runtime_factory=reflection_runtime_factory,
            concurrency=RunConcurrencyConfig(episode_batch_size=episode_batch_size),
        ),
        resolved=resolved,
        suite=suite,
        snapshot_config=config.model_dump(mode="json"),
    )
    assert len(runner.schedule) == len(arms) * len(instances) * epochs
    assert {episode.arm_id for episode in runner.schedule} == set(arms)
    result = runner.run()
    assert set(runtimes) == {episode.episode_id for episode in runner.attempt_schedule}
    assert set(reflection_runtimes) == {episode.episode_id for episode in runner.attempt_schedule}
    assert {summary.arm_id for summary in result.runs} == set(arms)
    acceptance = harness.verify_acceptance(
        result=result,
        schedule=runner.schedule,
        instances=list(instances),
        trajectories={episode_id: runtime.events for episode_id, runtime in runtimes.items()},
        profile=profile,
        max_tokens=8192,
        expected_specs=specs,
        public_case_counts=preflight.public_case_counts,
        embedder_metadata=harness.technical_embedder_provenance(),
        arms=list(arms),
        epochs=epochs,
        profile_family=profile_family,
        episode_batch_size=episode_batch_size,
        # The fixture config intentionally carries no NPU pre/post-flight
        # commands; the real harness pins them and uses the default True.
        require_npu_raws=False,
    )
    return {
        "result": result,
        "acceptance": acceptance,
        "runtimes": runtimes,
        "schedule": runner.schedule,
    }


def test_full_runner_batch_two_uses_one_snapshot_then_ordered_visibility(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(l1test),
        arms=("B", "C"),
        epochs=2,
        episode_batch_size=2,
    )
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is True, acceptance["failures"]
    assert acceptance["schedule"]["concurrency"] == _concurrency(2, "synchronous")
    for arm in ("B", "C"):
        per_episode = acceptance["arms"][arm]["memory"]["episodes"]
        scheduled = [episode for episode in outcome["schedule"] if episode.arm_id == arm]
        assert per_episode[scheduled[0].episode_id]["recalled_candidates"] == 0
        assert per_episode[scheduled[1].episode_id]["recalled_candidates"] == 0
        assert per_episode[scheduled[2].episode_id]["recalled_candidates"] >= 2


def test_full_runner_batch_six_uses_one_snapshot_then_ordered_visibility(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances = tuple(f"task_{index}" for index in range(7))
    case_counts = dict.fromkeys(instances, 2)
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports={
            task: l1test._report(task, total=case_counts[task], failed=0) for task in instances
        },
        instances=instances,
        arms=("C",),
        epochs=1,
        episode_batch_size=6,
        case_counts=case_counts,
    )

    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is True, acceptance["failures"]
    assert acceptance["schedule"]["concurrency"] == _concurrency(6, "synchronous")
    scheduled = [episode for episode in outcome["schedule"] if episode.arm_id == "C"]
    per_episode = acceptance["arms"]["C"]["memory"]["episodes"]
    assert all(
        per_episode[episode.episode_id]["recalled_candidates"] == 0 for episode in scheduled[:6]
    )
    # Recall is capped at top-k 5; reaching that cap proves the seventh
    # Episode sees the six commits from the preceding batch.
    assert per_episode[scheduled[6].episode_id]["recalled_candidates"] == 5


def _replay_q(
    credited_ids_by_episode: list[tuple[float, list[str]]],
) -> dict[str, tuple[float, int]]:
    """Independent Monte Carlo replay: q <- q + 0.1 * (reward - q) from 0.5."""
    state: dict[str, tuple[float, int]] = {}
    for reward, credited_ids in credited_ids_by_episode:
        for memory_id in credited_ids:
            old_value, old_visits = state.get(memory_id, (0.5, 0))
            state[memory_id] = (old_value + 0.1 * (reward - old_value), old_visits + 1)
    return state


def test_full_runner_abc_all_pass_mechanism_accepted(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness, l1test, smoketest, tmp_path, monkeypatch, reports=_pass_reports(l1test)
    )
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["report_label"] == harness.REPORT_LABEL
    assert acceptance["embedder"]["component_id"] == "cann_technical_embedder_v1"
    assert acceptance["embedder"]["dimension"] == 19
    assert acceptance["memory_former_component_id"] == "cann_evidence_capsule_v1"
    assert acceptance["frozen_memory_leaves"]["selection_c"]["lambda"] == 0.5
    assert acceptance["schedule"]["episodes"] == 9
    assert acceptance["schedule"]["mode"] == "interleaved"
    # The interleaved scheduler visits instances in declared order, each block
    # a permutation of the three arms.
    interleave = acceptance["schedule"]["interleave"]
    assert [block["instance"] for block in interleave] == list(FIXTURE_INSTANCES)
    for block in interleave:
        assert sorted(block["arm_order"]) == ["A", "B", "C"]
    assert acceptance["schedule"]["instances"] == list(FIXTURE_INSTANCES)
    assert any("no causal" in nonclaim for nonclaim in acceptance["nonclaims"])

    arms = acceptance["arms"]
    assert sorted(arms) == ["A", "B", "C"]
    for arm in ("A", "B", "C"):
        assert arms[arm]["episodes"] == 3
        assert arms[arm]["task_passed"] == dict.fromkeys(FIXTURE_INSTANCES, True)
        assert arms[arm]["build_succeeded"] == dict.fromkeys(FIXTURE_INSTANCES, True)
        assert arms[arm]["failures"] == []
        statuses = {row["terminal_status"] for row in arms[arm]["per_episode"].values()}
        assert statuses == {"complete"}
        assert arms[arm]["aggregate_metrics"]["pass_rate"] == 1.0
        assert arms[arm]["aggregate_metrics"]["case_pass_rate"] == 1.0

    # Arm A: memory pipeline entirely empty.
    memory_a = arms["A"]["memory"]
    assert memory_a["profile_id"] == "no_memory_v1"
    assert memory_a.get("injection_count") is None or memory_a.get("injection_count") == 0

    # Arm B: one capsule commit per Episode, >=1 injection, no credit/Q.
    memory_b = arms["B"]["memory"]
    assert memory_b["profile_id"] == "similarity_memory_v1"
    assert len(memory_b["committed_memory_ids"]) == 3
    assert memory_b["injection_count"] >= 1
    assert "q_final" not in memory_b
    b_episodes = memory_b["episodes"]
    first_b = min(b_episodes.values(), key=lambda row: FIXTURE_INSTANCES.index(row["instance"]))
    assert first_b["candidates"] == [] and first_b["injected_ids"] == []
    injected_b = [row for row in b_episodes.values() if row["injected_ids"]]
    assert injected_b, "arm B must exercise at least one injection"
    for row in injected_b:
        assert row["token_count"] > 0
        assert row["credited_ids"] == []
        assert set(row["injected_ids"]) <= set(row["selected_ids"])

    # Arm C: same visibility plus exact Q replay over the injected IDs.
    memory_c = arms["C"]["memory"]
    assert memory_c["profile_id"] == "memrl_value_v1"
    assert len(memory_c["committed_memory_ids"]) == 3
    assert memory_c["injection_count"] >= 1
    assert memory_c["alpha"] == 0.1 and memory_c["q_init"] == 0.5
    c_episodes = memory_c["episodes"]
    ordered_c = sorted(
        c_episodes.values(), key=lambda row: FIXTURE_INSTANCES.index(row["instance"])
    )
    replay = _replay_q([(1.0, list(row["credited_ids"])) for row in ordered_c])
    assert {
        mid: (row["value"], row["visits"]) for mid, row in memory_c["q_final"].items()
    } == replay
    assert replay, "arm C must update at least one Q estimate"
    # Injected memories were always committed in an earlier Episode.
    committed_so_far: set[str] = set()
    for row in ordered_c:
        assert set(row["injected_ids"]) <= committed_so_far
        assert set(row["credited_ids"]) <= set(row["injected_ids"])
        committed_so_far.add(row["committed_memory_id"])


def test_full_runner_group_aware_c_three_epochs_expands_prior_task_memories(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports={"sigmoid": _pass_reports(l1test)["sigmoid"]},
        instances=("sigmoid",),
        arms=("C",),
        epochs=3,
        profile_family="group-aware-v2",
    )
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["failures"] == []
    assert acceptance["memory_profile_family"] == "group-aware-v2"
    arm = acceptance["arms"]["C"]
    assert arm["profile_id"] == "group_aware_memrl_value_v2"
    episodes = sorted(
        arm["memory"]["episodes"].items(),
        key=lambda item: next(
            scheduled.epoch_index
            for scheduled in outcome["schedule"]
            if scheduled.episode_id == item[0]
        ),
    )
    rows = [row for _episode_id, row in episodes]
    assert [len(row["candidates"]) for row in rows] == [0, 1, 2]
    assert [len(row["injected_ids"]) for row in rows] == [0, 1, 2]
    assert rows[0]["selected_group_ids"] == []
    assert rows[1]["selected_group_ids"] == rows[2]["selected_group_ids"]
    assert len(rows[2]["selected_group_ids"]) == 1
    assert rows[2]["selected_group_ids"][0] == '["cann_bench","sigmoid"]'


def test_full_runner_arm_c_exact_q_updates_with_effective_failure(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports = _pass_reports(l1test)
    reports["mish"] = l1test._report("mish", total=FIXTURE_CASE_COUNTS["mish"], failed=1)
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=reports,
        exit_codes={"mish": 1},
    )
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    expected_task_passed = {"exp": True, "sigmoid": True, "mish": False}
    for arm in ("A", "B", "C"):
        assert acceptance["arms"][arm]["task_passed"] == expected_task_passed
        by_instance = {
            row["instance"]: row for row in acceptance["arms"][arm]["per_episode"].values()
        }
        assert by_instance["mish"]["terminal_status"] == "effective_failure"
        assert by_instance["mish"]["reward"] == -1.0
        metrics = acceptance["arms"][arm]["aggregate_metrics"]
        assert metrics["pass_rate"] == 2 / 3
        total_cases = sum(FIXTURE_CASE_COUNTS.values())
        assert metrics["case_pass_rate"] == (total_cases - 1) / total_cases

    memory_c = acceptance["arms"]["C"]["memory"]
    ordered_c = sorted(
        memory_c["episodes"].values(), key=lambda row: FIXTURE_INSTANCES.index(row["instance"])
    )
    rewards = {"exp": 1.0, "sigmoid": 1.0, "mish": -1.0}
    replay = _replay_q([(rewards[row["instance"]], list(row["credited_ids"])) for row in ordered_c])
    assert {
        mid: (row["value"], row["visits"]) for mid, row in memory_c["q_final"].items()
    } == replay
    # Closed-form expectation for the fixture schedule: the Episode-1 memory is
    # credited at reward +1 (Q 0.5 -> 0.55) and again at reward -1; the
    # Episode-2 memory is credited once at reward -1 (Q 0.5 -> 0.35).
    up_from_fresh = 0.5 + 0.1 * (1.0 - 0.5)
    down_from_fresh = 0.5 + 0.1 * (-1.0 - 0.5)
    down_from_up = up_from_fresh + 0.1 * (-1.0 - up_from_fresh)
    expected_values = {down_from_fresh, down_from_up}
    assert {row["value"] for row in memory_c["q_final"].values()} == expected_values
    visits = sorted(row["visits"] for row in memory_c["q_final"].values())
    assert visits == [1, 2]


def test_full_runner_single_instance_fails_injection_floor(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One instance => one Episode per arm => B/C can never inject (the first
    # Episode always sees an empty memory view). The pilot must reject this:
    # the mechanism was never exercised, even though nothing else failed.
    reports = {"exp": l1test._report("exp", total=FIXTURE_CASE_COUNTS["exp"], failed=0)}
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=reports,
        instances=("exp",),
    )
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert any(
        "arm B: no memory injection in any Episode" in failure for failure in acceptance["failures"]
    )
    assert any(
        "arm C: no memory injection in any Episode" in failure for failure in acceptance["failures"]
    )
    # Arm A and all non-memory gates stayed clean.
    assert acceptance["arms"]["A"]["failures"] == []
    assert all("no memory injection" in failure for failure in acceptance["arms"]["B"]["failures"])


def test_full_runner_missing_first_request_injection_rejects_mechanism(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(l1test),
        inject_memory=False,
    )
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert any(
        "injected memory text missing from the first provider request" in failure
        for failure in acceptance["failures"]
    )
    # Arm A never injects, so the wire-level drop only fails B and C.
    assert acceptance["arms"]["A"]["failures"] == []


def test_full_runner_infra_failure_rejects_mechanism(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports: dict[str, dict[str, Any] | None] = _pass_reports(l1test)
    reports["mish"] = None  # evaluator exits without one valid report
    outcome = _full_run(harness, l1test, smoketest, tmp_path, monkeypatch, reports=reports)
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    for arm in ("A", "B", "C"):
        assert acceptance["arms"][arm]["task_passed"]["mish"] is False
    assert any("terminal status" in failure for failure in acceptance["failures"])
    assert any("infra" in failure for failure in acceptance["failures"])


# ---------------------------------------------------------------------------
# Ordered --arms subsets: isolated arm shards
# ---------------------------------------------------------------------------


def test_full_runner_arm_subset_bc_mechanism_accepted(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(l1test),
        arms=("B", "C"),
    )
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    # Only the selected arms are scheduled, verified and reported; arm A is
    # never required.
    assert sorted(acceptance["arms"]) == ["B", "C"]
    assert acceptance["schedule"]["arms"] == ["B", "C"]
    assert acceptance["schedule"]["episodes"] == 6
    for block in acceptance["schedule"]["interleave"]:
        assert sorted(block["arm_order"]) == ["B", "C"]
    for arm in ("B", "C"):
        assert acceptance["arms"][arm]["episodes"] == 3
        assert acceptance["arms"][arm]["task_passed"] == dict.fromkeys(FIXTURE_INSTANCES, True)
        assert acceptance["arms"][arm]["failures"] == []
    # Arm B: injection exercised, one capsule per Episode, no credit/Q.
    memory_b = acceptance["arms"]["B"]["memory"]
    assert memory_b["injection_count"] >= 1
    assert len(memory_b["committed_memory_ids"]) == 3
    assert "q_final" not in memory_b
    for row in memory_b["episodes"].values():
        assert row["credited_ids"] == []
        if row["injected_ids"]:
            assert row["token_count"] > 0
    # Arm C: exact Monte Carlo Q replay over the injected IDs is retained.
    memory_c = acceptance["arms"]["C"]["memory"]
    assert memory_c["injection_count"] >= 1
    ordered_c = sorted(
        memory_c["episodes"].values(), key=lambda row: FIXTURE_INSTANCES.index(row["instance"])
    )
    replay = _replay_q([(1.0, list(row["credited_ids"])) for row in ordered_c])
    assert replay
    assert {
        mid: (row["value"], row["visits"]) for mid, row in memory_c["q_final"].items()
    } == replay


def test_full_runner_single_arm_a_mechanism_accepted(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(l1test),
        arms=("A",),
    )
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert sorted(acceptance["arms"]) == ["A"]
    assert acceptance["schedule"]["arms"] == ["A"]
    assert acceptance["schedule"]["episodes"] == 3
    for block in acceptance["schedule"]["interleave"]:
        assert block["arm_order"] == ["A"]
    arm_a = acceptance["arms"]["A"]
    assert arm_a["task_passed"] == dict.fromkeys(FIXTURE_INSTANCES, True)
    # Arm A's own memory invariant holds across all selected instances: the
    # memory context is empty in every Episode and no injection floor applies.
    memory_a = arm_a["memory"]
    assert memory_a["profile_id"] == "no_memory_v1"
    assert memory_a.get("injection_count") in (None, 0)


def test_full_runner_single_arm_b_mechanism_accepted(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(l1test),
        arms=("B",),
    )
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert sorted(acceptance["arms"]) == ["B"]
    assert acceptance["schedule"]["episodes"] == 3
    memory_b = acceptance["arms"]["B"]["memory"]
    assert memory_b["profile_id"] == "similarity_memory_v1"
    assert len(memory_b["committed_memory_ids"]) == 3
    assert memory_b["injection_count"] >= 1
    assert "q_final" not in memory_b
    injected_b = [row for row in memory_b["episodes"].values() if row["injected_ids"]]
    assert injected_b, "an isolated arm-B run must still exercise the injection mechanism"
    for row in injected_b:
        assert row["token_count"] > 0
        assert row["credited_ids"] == []
        assert set(row["injected_ids"]) <= set(row["selected_ids"])


def test_full_runner_single_arm_b_dropped_injection_rejects_mechanism(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An isolated arm-B shard retains the wire-level injection check: when the
    # runtime drops the injected memory text from the first provider request
    # the mechanism is rejected even with no other arms present.
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(l1test),
        inject_memory=False,
        arms=("B",),
    )
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert sorted(acceptance["arms"]) == ["B"]
    assert any(
        "injected memory text missing from the first provider request" in failure
        for failure in acceptance["failures"]
    )


def test_full_runner_single_arm_c_mechanism_accepted_exact_q(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(l1test),
        arms=("C",),
    )
    acceptance = outcome["acceptance"]
    assert acceptance["failures"] == []
    assert acceptance["mechanism_accepted"] is True
    assert sorted(acceptance["arms"]) == ["C"]
    memory_c = acceptance["arms"]["C"]["memory"]
    assert memory_c["profile_id"] == "memrl_value_v1"
    assert memory_c["injection_count"] >= 1
    assert memory_c["alpha"] == 0.1 and memory_c["q_init"] == 0.5
    ordered_c = sorted(
        memory_c["episodes"].values(), key=lambda row: FIXTURE_INSTANCES.index(row["instance"])
    )
    replay = _replay_q([(1.0, list(row["credited_ids"])) for row in ordered_c])
    assert replay, "an isolated arm-C run must still update at least one Q estimate"
    assert {
        mid: (row["value"], row["visits"]) for mid, row in memory_c["q_final"].items()
    } == replay
    committed_so_far: set[str] = set()
    for row in ordered_c:
        assert set(row["injected_ids"]) <= committed_so_far
        assert set(row["credited_ids"]) <= set(row["injected_ids"])
        committed_so_far.add(row["committed_memory_id"])


def test_full_runner_single_task_two_epochs_reuses_prior_memory(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = FIXTURE_INSTANCES[-1]
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports={task: _pass_reports(l1test)[task]},
        instances=(task,),
        arms=("C",),
        epochs=2,
    )
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is True
    assert acceptance["failures"] == []
    assert acceptance["schedule"]["epochs"] == 2
    assert acceptance["schedule"]["episodes"] == 2
    scheduled = outcome["schedule"]
    assert [episode.epoch_index for episode in scheduled] == [0, 1]
    assert [episode.episode_index for episode in scheduled] == [0, 1]
    memory = acceptance["arms"]["C"]["memory"]
    ordered = [memory["episodes"][episode.episode_id] for episode in scheduled]
    assert ordered[0]["injected_ids"] == []
    assert ordered[0]["committed_memory_id"] is not None
    assert ordered[1]["injected_ids"] == [ordered[0]["committed_memory_id"]]
    assert ordered[1]["credited_ids"] == ordered[1]["injected_ids"]


def test_full_runner_single_arm_c_injection_floor_rejects_mechanism(
    harness: Any, l1test: Any, smoketest: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One instance => one Episode => an isolated arm-C shard can never inject.
    # The arm's own injection floor still rejects the run; absent arms A/B are
    # never required.
    reports = {"exp": l1test._report("exp", total=FIXTURE_CASE_COUNTS["exp"], failed=0)}
    outcome = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=reports,
        instances=("exp",),
        arms=("C",),
    )
    acceptance = outcome["acceptance"]
    assert acceptance["mechanism_accepted"] is False
    assert sorted(acceptance["arms"]) == ["C"]
    assert any(
        "arm C: no memory injection in any Episode" in failure for failure in acceptance["failures"]
    )
    assert all("no memory injection" in f for f in acceptance["arms"]["C"]["failures"])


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


_INJECTED = "Relevant past experience:\n\n[memory 1]\ncapsule\n\nEnd of past experience."


def _synthetic_arm_envs(
    *,
    arm: str,
    reward2: float = 1.0,
    q_value: float | None = None,
    inject: bool = True,
) -> tuple[dict[str, list[_FakeEnvelope]], _FakeArtifacts]:
    """Well-formed synthetic two-Episode arm-Run event streams (overridable)."""
    entry1, blobs = _memory_entry("mem-1", "ep-1", "exp")
    entry2, blobs2 = _memory_entry("mem-2", "ep-2", "sigmoid")
    blobs.update(blobs2)
    injected_bytes = _INJECTED.encode()
    injected_sha = hashlib.sha256(injected_bytes).hexdigest()
    blobs[injected_sha] = injected_bytes
    env1 = [
        _FakeEnvelope(1, EventType.CANDIDATES_RECALLED, {"record": {"candidates": []}}),
        _FakeEnvelope(
            2, EventType.MEMORIES_SELECTED, {"record": {"selected": [], "null_action": True}}
        ),
        _FakeEnvelope(
            3,
            EventType.MEMORY_CONTEXT_RENDERED,
            {"record": {"artifact_sha256": injected_sha, "memory_ids": [], "token_count": 0}},
        ),
        _FakeEnvelope(4, EventType.CREDITS_ASSIGNED, {"credits": [], "reward": 1.0}),
        _FakeEnvelope(5, EventType.MEMORY_DRAFTED, {"drafts": [{"kind": "episode"}]}),
        _FakeEnvelope(6, EventType.MEMORIES_COMMITTED, {"entries": [entry1]}),
    ]
    candidates2: list[dict[str, Any]] = []
    selected2: list[str] = []
    injected2: list[str] = []
    token_count2 = 0
    credits2: list[dict[str, Any]] = []
    estimates2: list[dict[str, Any]] = []
    if inject:
        candidates2 = [{"memory_id": "mem-1", "similarity": 0.4, "utility": None, "rank": 0}]
        selected2 = ["mem-1"]
        injected2 = ["mem-1"]
        token_count2 = 9
        if arm == "C":
            credits2 = [
                {
                    "memory_id": "mem-1",
                    "credit_weight": 1.0,
                    "reward_component": reward2,
                    "reason": "injected_uniform",
                }
            ]
            estimates2 = [
                {
                    "memory_id": "mem-1",
                    "learner_id": "monte_carlo",
                    "learner_version": "v1",
                    "context_key": "global",
                    "value": q_value if q_value is not None else 0.5 + 0.1 * (reward2 - 0.5),
                    "visits": 1,
                }
            ]
    env2 = [
        _FakeEnvelope(7, EventType.CANDIDATES_RECALLED, {"record": {"candidates": candidates2}}),
        _FakeEnvelope(
            8,
            EventType.MEMORIES_SELECTED,
            {"record": {"selected": selected2, "null_action": not selected2}},
        ),
        _FakeEnvelope(
            9,
            EventType.MEMORY_CONTEXT_RENDERED,
            {
                "record": {
                    "artifact_sha256": injected_sha,
                    "memory_ids": injected2,
                    "token_count": token_count2,
                }
            },
        ),
        _FakeEnvelope(10, EventType.CREDITS_ASSIGNED, {"credits": credits2, "reward": reward2}),
    ]
    if estimates2:
        env2.append(_FakeEnvelope(11, EventType.UTILITIES_UPDATED, {"estimates": estimates2}))
    env2.extend(
        [
            _FakeEnvelope(12, EventType.MEMORY_DRAFTED, {"drafts": [{"kind": "episode"}]}),
            _FakeEnvelope(13, EventType.MEMORIES_COMMITTED, {"entries": [entry2]}),
        ]
    )
    return {"ep-1": env1, "ep-2": env2}, _FakeArtifacts(blobs)


def _invariant_kwargs(envs: Any, artifacts: Any, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "arm": "C",
        "episode_ids": ["ep-1", "ep-2"],
        "instance_by_episode": {"ep-1": "exp", "ep-2": "sigmoid"},
        "envelopes_by_episode": envs,
        "artifacts": artifacts,
        "first_request_system": {"ep-1": "system", "ep-2": f"system\n\n{_INJECTED}"},
        "expected_rewards": {"ep-1": 1.0, "ep-2": 1.0},
        "public_case_counts": {"exp": 3, "sigmoid": 3},
    }
    kwargs.update(overrides)
    return kwargs


def test_verify_arm_memory_invariants_accepts_well_formed_b_and_c(harness: Any) -> None:
    for arm in ("B", "C"):
        envs, artifacts = _synthetic_arm_envs(arm=arm)
        failures, report = harness.verify_arm_memory_invariants(
            **_invariant_kwargs(envs, artifacts, arm=arm)
        )
        assert failures == []
        assert report["injection_count"] == 1
        assert report["committed_memory_ids"] == ["mem-1", "mem-2"]
        if arm == "C":
            assert report["q_final"] == {"mem-1": {"value": 0.55, "visits": 1}}
        else:
            assert "q_final" not in report


def test_verify_arm_memory_invariants_accepts_seeded_first_episode_injection(
    harness: Any,
) -> None:
    envs, artifacts = _synthetic_arm_envs(arm="B")
    injected_sha = hashlib.sha256(_INJECTED.encode()).hexdigest()
    envs["ep-1"][0] = _FakeEnvelope(
        1,
        EventType.CANDIDATES_RECALLED,
        {"record": {"candidates": [{"memory_id": "seed-1", "similarity": 0.8}]}},
    )
    envs["ep-1"][1] = _FakeEnvelope(
        2,
        EventType.MEMORIES_SELECTED,
        {"record": {"selected": ["seed-1"], "null_action": False}},
    )
    envs["ep-1"][2] = _FakeEnvelope(
        3,
        EventType.MEMORY_CONTEXT_RENDERED,
        {
            "record": {
                "artifact_sha256": injected_sha,
                "memory_ids": ["seed-1"],
                "token_count": 9,
            }
        },
    )
    failures, report = harness.verify_arm_memory_invariants(
        **_invariant_kwargs(
            envs,
            artifacts,
            arm="B",
            first_request_system={
                "ep-1": f"system\n\n{_INJECTED}",
                "ep-2": f"system\n\n{_INJECTED}",
            },
            initial_memory_ids={"seed-1"},
        )
    )
    assert failures == []
    assert report["seeded_memory_ids"] == ["seed-1"]
    assert report["episodes"]["ep-1"]["injected_ids"] == ["seed-1"]


def test_resolve_memory_seed_rejects_arm_a_before_touching_source(harness: Any) -> None:
    args = SimpleNamespace(
        memory_seed_checkpoint=Path("/does/not/exist"),
        memory_seed_artifacts=Path("/does/not/exist"),
        expected_memory_seed_manifest_hash="0" * 64,
        arms=["A"],
    )
    with pytest.raises(ValueError, match="exactly one selected Arm B or C"):
        harness.resolve_memory_seed(args)


def test_resolve_memory_seed_absent_is_explicit_none(harness: Any) -> None:
    args = SimpleNamespace(
        memory_seed_checkpoint=None,
        memory_seed_artifacts=None,
        expected_memory_seed_manifest_hash=None,
        arms=["B"],
    )
    harness.resolve_memory_seed(args)
    assert args.memory_seed_config is None
    assert args.memory_seed_provenance is None


def test_resolve_memory_rebase_rejects_non_c_arm_before_touching_source(
    harness: Any,
) -> None:
    args = SimpleNamespace(
        memory_seed_checkpoint=Path("/does/not/exist"),
        memory_seed_artifacts=Path("/does/not/exist"),
        expected_memory_seed_manifest_hash="0" * 64,
        memory_rebase_delta=[("/also/missing", "/also/missing", "1" * 64)],
        arms=["B"],
    )
    with pytest.raises(ValueError, match="supported only for Arm C"):
        harness.resolve_memory_seed(args)


def test_resolve_memory_rebase_binds_ordered_delta_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any
) -> None:
    def checkpoint(name: str, run_id: str, up_to_seq: int) -> tuple[Path, Path, str]:
        root = tmp_path / name
        artifacts = tmp_path / f"{name}-artifacts"
        root.mkdir()
        artifacts.mkdir()
        manifest = {
            "run_id": run_id,
            "checkpoint_id": f"{name}-checkpoint",
            "up_to_seq": up_to_seq,
        }
        raw = json.dumps(manifest, sort_keys=True).encode()
        (root / harness.MANIFEST_FILE).write_bytes(raw)
        return root, artifacts, hashlib.sha256(raw).hexdigest()

    formal = checkpoint("formal", "formal-c", 10)
    first = checkpoint("recovery-1", "recovery-c-1", 20)
    second = checkpoint("recovery-2", "recovery-c-2", 30)
    first_evidence = tmp_path / "recovery-1-evidence"
    second_evidence = tmp_path / "recovery-2-evidence"
    first_evidence.mkdir()
    second_evidence.mkdir()
    first_attestation = tmp_path / "recovery-1-attestation.json"
    second_attestation = tmp_path / "recovery-2-attestation.json"
    first_attestation.write_text("{}", encoding="utf-8")
    second_attestation.write_text("{}", encoding="utf-8")
    first_attestation_hash = hashlib.sha256(first_attestation.read_bytes()).hexdigest()
    second_attestation_hash = hashlib.sha256(second_attestation.read_bytes()).hexdigest()
    monkeypatch.setattr(
        harness,
        "replay_export",
        lambda path: SimpleNamespace(
            memory_entries={
                str(path): SimpleNamespace(
                    namespace=json.loads((path / harness.MANIFEST_FILE).read_bytes())["run_id"],
                    memory_id=f"memory-{path.name}",
                )
            },
            utilities={},
        ),
    )
    args = SimpleNamespace(
        memory_seed_checkpoint=formal[0],
        memory_seed_artifacts=formal[1],
        expected_memory_seed_manifest_hash=formal[2],
        memory_rebase_delta=[
            (
                str(first[0]),
                str(first[1]),
                first[2],
                str(first_evidence),
                "a" * 64,
                str(first_attestation),
                first_attestation_hash,
            ),
            (
                str(second[0]),
                str(second[1]),
                second[2],
                str(second_evidence),
                "b" * 64,
                str(second_attestation),
                second_attestation_hash,
            ),
        ],
        arms=["C"],
    )

    harness.resolve_memory_seed(args)

    assert args.memory_seed_provenance["component_id"] == "checkpoint_memory_rebase_v3"
    assert args.memory_seed_provenance["seed_contract_hash"] == (
        args.memory_seed_config.contract_hash
    )
    assert [item["source_run_id"] for item in args.memory_seed_provenance["recovery_deltas"]] == [
        "recovery-c-1",
        "recovery-c-2",
    ]
    assert [item.expected_manifest_hash for item in args.memory_seed_config.recovery_deltas] == [
        first[2],
        second[2],
    ]
    assert [
        item["acceptance_attestation_hash"]
        for item in args.memory_seed_provenance["recovery_deltas"]
    ] == [first_attestation_hash, second_attestation_hash]


def test_verify_arm_memory_invariants_rejects_q_drift_and_arm_b_credit(harness: Any) -> None:
    envs, artifacts = _synthetic_arm_envs(arm="C", q_value=0.6)
    failures, _report = harness.verify_arm_memory_invariants(**_invariant_kwargs(envs, artifacts))
    assert any("differs from the Monte Carlo update 0.55" in failure for failure in failures)
    envs_b, artifacts_b = _synthetic_arm_envs(arm="B")
    envs_b["ep-2"][3] = _FakeEnvelope(
        10,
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
    failures_b, _ = harness.verify_arm_memory_invariants(
        **_invariant_kwargs(envs_b, artifacts_b, arm="B")
    )
    assert any("Arm B emitted credit (C-only factor)" in failure for failure in failures_b)


def test_verify_arm_memory_invariants_zero_injection_episode_not_rejected_but_floor(
    harness: Any,
) -> None:
    # A zero-candidate Episode is mechanism-legal (early schedule position): the
    # well-formed two-Episode Run passes with ep-1 injecting nothing.
    envs, artifacts = _synthetic_arm_envs(arm="B")
    failures, report = harness.verify_arm_memory_invariants(
        **_invariant_kwargs(envs, artifacts, arm="B")
    )
    assert failures == []
    assert report["episodes"]["ep-1"]["injected_ids"] == []
    assert report["episodes"]["ep-1"]["candidates"] == []
    assert report["injection_count"] == 1
    # ...but a whole Run with zero injections proves nothing and is rejected.
    envs2, artifacts2 = _synthetic_arm_envs(arm="B", inject=False)
    failures2, _report2 = harness.verify_arm_memory_invariants(
        **_invariant_kwargs(envs2, artifacts2, arm="B")
    )
    assert any("no memory injection in any Episode" in failure for failure in failures2)


def test_verify_arm_memory_invariants_rejects_arm_a_mutations(harness: Any) -> None:
    envs, artifacts = _synthetic_arm_envs(arm="B", inject=False)
    failures, _report = harness.verify_arm_memory_invariants(
        **_invariant_kwargs(envs, artifacts, arm="A")
    )
    assert any("Arm A emitted MEMORIES_COMMITTED" in failure for failure in failures)


def test_verify_arm_memory_invariants_rejects_foreign_injection_and_self_credit(
    harness: Any,
) -> None:
    # Injecting a memory that was never committed in an earlier Episode.
    envs, artifacts = _synthetic_arm_envs(arm="C")
    envs["ep-1"][-1] = _FakeEnvelope(6, EventType.MEMORIES_COMMITTED, {"entries": []})
    failures, _report = harness.verify_arm_memory_invariants(**_invariant_kwargs(envs, artifacts))
    assert any("did not commit exactly one memory entry" in failure for failure in failures)
    # Crediting a memory that was not injected in that Episode.
    envs2, artifacts2 = _synthetic_arm_envs(arm="C")
    envs2["ep-2"][3] = _FakeEnvelope(
        10,
        EventType.CREDITS_ASSIGNED,
        {
            "credits": [
                {
                    "memory_id": "mem-2",
                    "credit_weight": 1.0,
                    "reward_component": 1.0,
                    "reason": "injected_uniform",
                }
            ],
            "reward": 1.0,
        },
    )
    failures2, _ = harness.verify_arm_memory_invariants(**_invariant_kwargs(envs2, artifacts2))
    assert any("targets memories that were not injected" in failure for failure in failures2)
    assert any("self-credit" in failure for failure in failures2)


@pytest.mark.parametrize("modelarts", [False, True])
def test_harness_dry_run_launches_global_pool_assignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any, modelarts: bool
) -> None:
    """--evaluator-assignment-policy global_pool_v1 activates the pool path.

    The pool policy must switch the default launcher to run-evaluator-pool.sh,
    pass {device_pool} in every evaluator command (the config validator fails
    closed otherwise, so a successful preflight proves the contract), and
    stamp the global_pool_v1 assignment marker into plan and provenance.
    """
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--evaluator-assignment-policy",
        "global_pool_v1",
        "--episode-batch-size",
        "6",
    )
    if modelarts:
        registry_path = Path(args[args.index("--cann-host-profile-registry") + 1])
        registry = json.loads(registry_path.read_text())
        spec = registry["profiles"].pop("test_host_v1")
        lanes = tmp_path / "lanes"
        lanes.mkdir()
        spec.update(
            hardware="ascend_910b3",
            evidence_level="test_only",
            namespace_sandbox=False,
            evaluator_lane_root=str(lanes),
            evaluator_launcher="plugins/task-cann-bench/modelarts-run-evaluator.sh",
        )
        registry["profiles"]["modelarts_910b3_test_v1"] = spec
        registry_path.write_text(json.dumps(registry))
        args[args.index("--cann-host-profile-id") + 1] = "modelarts_910b3_test_v1"
        original_build = harness.build_config
        configs = []

        def capture_config(*a: Any, **kw: Any) -> Any:
            config = original_build(*a, **kw)
            configs.append(config)
            return config

        monkeypatch.setattr(harness, "build_config", capture_config)
    device_index = args.index("--device-id")
    args[device_index : device_index + 2] = ["--device-pool", "0,1,2,3"]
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
    # The pool config changes the resolved snapshot identity; the frozen-pin
    # comparison is a separate concern from this launch-path plumbing.
    monkeypatch.setattr(harness, "EXPECTED_SNAPSHOT_HASH", None)
    monkeypatch.setattr(
        harness.p3, "validate_credential_source", lambda *_a: l1test._FakeCredential()
    )
    monkeypatch.setattr(harness.p3, "deployment_live_preflight", l1test._bomb)
    monkeypatch.setattr(harness, "PiSdkAgentRuntime", l1test._bomb)
    monkeypatch.setattr(harness, "CredentialBroker", l1test._bomb)
    monkeypatch.setattr(harness, "run_experiment_phase", l1test._bomb)

    assert harness.main(args) == 0
    evidence = tmp_path / "evidence"
    plan = json.loads((evidence / "plan.json").read_text())
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert plan["evaluator_device_pool"] == [0, 1, 2, 3]
    assert plan["evaluator_device_assignment"] == "global_pool_v1"
    assert provenance["evaluator_device_pool"] == [0, 1, 2, 3]
    assert provenance["evaluator_device_assignment"] == "global_pool_v1"
    pool_launcher = Path(
        harness.MODELARTS_POOL_SCRIPT if modelarts else harness.EVALUATOR_POOL_SCRIPT
    )
    assert (
        provenance["evaluator_launcher_sha256"]
        == hashlib.sha256(pool_launcher.read_bytes()).hexdigest()
    )

    if modelarts:
        assert configs
        config = configs[-1]
        assert config.evaluator_correctness_slots_per_npu == 4
        for command in (
            config.evaluation_command,
            config.interactive_correctness_command,
            config.interactive_performance_command,
        ):
            assert "{device_pool}" in command
            assert "{device_id}" not in command
            assert str(pool_launcher) in command
            assert (
                f"MEMRL_CANN_EVALUATOR_QUEUE_DB={tmp_path}/memrl-services/cann-evaluator-pool.sqlite"
                in command
            )
        assert provenance["cann_host_profile"]["namespace_sandbox"] is False


def test_checkpoint_policy_resolver_keeps_legacy_default(harness: Any) -> None:
    """The resolver defaults to the historical per-Episode policy."""
    assert harness.checkpoint_policy_of(SimpleNamespace()) == "episode"
    assert harness.checkpoint_policy_of(SimpleNamespace(checkpoint_policy="epoch")) == "epoch"
    with pytest.raises(harness.CANNBenchTaskError, match="unsupported checkpoint policy"):
        harness.checkpoint_policy_of(SimpleNamespace(checkpoint_policy="daily"))


def test_harness_dry_run_records_epoch_checkpoint_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: Any, l1test: Any
) -> None:
    """--checkpoint-policy epoch is bound into plan and provenance.

    The launcher must hand the policy to the Engine (the resume contract
    rejects a policy change), and the resolved configuration must record it
    per the 2026-08-15 decision, not only the default per-Episode exports.
    """
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    args, ledger_hashes, snapshot_root, static = _cli_args(
        l1test,
        tmp_path,
        p3_archive,
        p4_archive,
        "--dry-run",
        "--checkpoint-policy",
        "epoch",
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
    plan = json.loads((evidence / "plan.json").read_text())
    provenance = json.loads((evidence / "provenance.json").read_text())
    assert plan["checkpoint_policy"] == "epoch"
    assert provenance["checkpoint_policy"] == "epoch"


@pytest.mark.parametrize("mutate_profile", [False, True])
def test_timeout_continuation_uses_real_pilot_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Any,
    l1test: Any,
    mutate_profile: bool,
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    argv, ledger_hashes, snapshot_root, static = _cli_args(
        l1test, tmp_path, p3_archive, p4_archive, "--dry-run", "--epochs", "2"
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
    captured = []
    original_preflight = harness.run_preflight

    def capture(args: Any) -> Any:
        captured.append(args)
        return original_preflight(args)

    monkeypatch.setattr(harness, "run_preflight", capture)
    monkeypatch.setattr(harness, "REQUEST_TIMEOUT_SECONDS", 1800.0)
    assert harness.main(argv) == 0
    evidence = tmp_path / "evidence"
    parent_bytes = (evidence / "provenance.json").read_bytes()
    previous = json.loads(parent_bytes)
    assert "request" not in previous
    assert "request_timeout_seconds" not in previous
    assert "profile_sha256" in previous
    monkeypatch.setattr(harness, "REQUEST_TIMEOUT_SECONDS", 5400.0)
    monkeypatch.setattr(harness, "harness_runtime_sha256", lambda: "f" * 64)
    if mutate_profile:
        original_profile = harness.pilot_profile

        def changed_profile(*args: Any, **kwargs: Any) -> Any:
            profile = original_profile(*args, **kwargs)
            data = profile.model_dump(mode="json")
            data["transport"]["max_retries"] = 9
            return type(profile).model_validate(data)

        monkeypatch.setattr(harness, "pilot_profile", changed_profile)
    preflight = original_preflight(captured[0])
    current = preflight.provenance
    ignored = {"run_id", "git_head", "git_dirty", "git_state_observed"}
    changed = sorted(
        k
        for k in set(previous) | set(current)
        if k not in ignored and previous.get(k) != current.get(k)
    )
    assert changed == ["harness_sha256", "profile_sha256"]
    manifest = tmp_path / "flat-continuation.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "continuation_id": "timeout90m-flat",
                "reason": "Owner-approved request timeout 1800 to 5400",
                "parent_evidence_manifest_sha256": "a" * 64,
                "parent_workspace_manifest_sha256": "b" * 64,
                "parent_provenance_sha256": harness.p3.sha256(parent_bytes),
                "allowed_provenance_changes": changed,
                "previous_values": {k: previous[k] for k in changed},
                "current_values": {k: current[k] for k in changed},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(harness.l1.CANNBenchTaskError, match="configuration differs"):
        harness.l1.verify_resume_provenance(evidence, current)
    if mutate_profile:
        with pytest.raises(harness.l1.CANNBenchTaskError, match="beyond request timeout"):
            harness.l1.verify_resume_provenance(
                evidence, current, continuation_manifest=manifest, current_profile=preflight.profile
            )
    else:
        result = harness.l1.verify_resume_provenance(
            evidence, current, continuation_manifest=manifest, current_profile=preflight.profile
        )
        assert result["effective_provenance"]["profile_sha256"] == harness.profile_sha256(
            preflight.profile
        )
        restarted = harness.l1.verify_resume_provenance(
            evidence,
            {**current, "run_id": "restarted"},
            continuation_manifest=manifest,
            current_profile=preflight.profile,
        )
        assert restarted["effective_provenance_sha256"] == result["effective_provenance_sha256"]
    assert (evidence / "provenance.json").read_bytes() == parent_bytes


def test_deployment_migration_continuation_binds_same_model_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Any,
    l1test: Any,
) -> None:
    p3_archive, p3_digest = l1test._sealed_archive(tmp_path, "p3-archive")
    p4_archive, p4_digest = l1test._sealed_archive(tmp_path, "p4-archive")
    argv, ledger_hashes, snapshot_root, static = _cli_args(
        l1test, tmp_path, p3_archive, p4_archive, "--dry-run", "--epochs", "2"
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
    captured = []
    original_preflight = harness.run_preflight

    def capture(args: Any) -> Any:
        captured.append(args)
        return original_preflight(args)

    monkeypatch.setattr(harness, "run_preflight", capture)
    assert harness.main(argv) == 0
    evidence = tmp_path / "evidence"
    parent_bytes = (evidence / "provenance.json").read_bytes()
    previous = json.loads(parent_bytes)
    preflight = original_preflight(captured[0])
    migrated_endpoint = "http://127.0.0.1:18000/v1"
    profile_data = preflight.profile.model_dump(mode="json")
    extension = dict(profile_data["provider"].get("request_body_extension") or {})
    extension["stream_options"] = {"include_usage": True}
    profile_data["provider"]["base_url"] = migrated_endpoint
    profile_data["provider"]["request_body_extension"] = extension
    migrated_profile = harness.OpenAiCompatibleProfile.model_validate(profile_data)
    current = json.loads(parent_bytes)
    current["deployment"]["endpoint"] = migrated_endpoint
    current["deployment"]["request_body_extension"] = extension
    current["deployment_entry_sha256"] = "d" * 64
    if "endpoint" in current:
        current["endpoint"] = migrated_endpoint
    current["profile_sha256"] = harness.profile_sha256(migrated_profile)
    current["resource_registry_sha256"] = "e" * 64
    current["embedder"]["resource_registry_sha256"] = "e" * 64
    ignored = {"run_id", "git_head", "git_dirty", "git_state_observed"}
    changed = sorted(
        k
        for k in set(previous) | set(current)
        if k not in ignored and previous.get(k) != current.get(k)
    )
    assert "deployment" in changed and "deployment_entry_sha256" in changed

    def write_manifest(name: str, cur: dict[str, Any]) -> Path:
        manifest = tmp_path / name
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "continuation_id": "deploy-migration-18001-to-18000",
                    "reason": "Owner-directed same-model serving-instance migration",
                    "parent_evidence_manifest_sha256": "a" * 64,
                    "parent_workspace_manifest_sha256": "b" * 64,
                    "parent_provenance_sha256": harness.p3.sha256(parent_bytes),
                    "allowed_provenance_changes": changed,
                    "previous_values": {k: previous.get(k) for k in changed},
                    "current_values": {k: cur.get(k) for k in changed},
                }
            ),
            encoding="utf-8",
        )
        return manifest

    with pytest.raises(harness.l1.CANNBenchTaskError, match="configuration differs"):
        harness.l1.verify_resume_provenance(evidence, current)
    result = harness.l1.verify_resume_provenance(
        evidence,
        current,
        continuation_manifest=write_manifest("deploy-continuation.json", current),
        current_profile=migrated_profile,
    )
    assert result["effective_provenance"]["deployment"]["endpoint"] == "http://127.0.0.1:18000/v1"
    foreign = json.loads(json.dumps(current))
    foreign["deployment"]["model_id"] = "Not-The-Same-Model"
    with pytest.raises(harness.l1.CANNBenchTaskError, match="serving-instance migration"):
        harness.l1.verify_resume_provenance(
            evidence,
            foreign,
            continuation_manifest=write_manifest("foreign-continuation.json", foreign),
            current_profile=migrated_profile,
        )

    previous_context = previous["deployment"]["context_length"]
    corrected_context = previous_context - 1
    corrected_profile_data = preflight.profile.model_dump(mode="json")
    corrected_profile_data["model"]["context_window"] = corrected_context
    corrected_profile = harness.OpenAiCompatibleProfile.model_validate(corrected_profile_data)
    context_current = json.loads(parent_bytes)
    context_current["deployment"]["context_length"] = corrected_context
    context_current["deployment_entry_sha256"] = "f" * 64
    context_current["profile_sha256"] = harness.profile_sha256(corrected_profile)
    changed = sorted(
        k
        for k in set(previous) | set(context_current)
        if k not in ignored and previous.get(k) != context_current.get(k)
    )
    context_result = harness.l1.verify_resume_provenance(
        evidence,
        context_current,
        continuation_manifest=write_manifest("context-continuation.json", context_current),
        current_profile=corrected_profile,
    )
    assert context_result["effective_provenance"]["deployment"]["context_length"] == (
        corrected_context
    )

    wrong_endpoint = json.loads(json.dumps(context_current))
    wrong_endpoint["deployment"]["endpoint"] = "http://127.0.0.1:18001/v1"
    wrong_profile_data = corrected_profile.model_dump(mode="json")
    wrong_profile_data["provider"]["base_url"] = wrong_endpoint["deployment"]["endpoint"]
    wrong_profile = harness.OpenAiCompatibleProfile.model_validate(wrong_profile_data)
    wrong_endpoint["profile_sha256"] = harness.profile_sha256(wrong_profile)
    with pytest.raises(harness.l1.CANNBenchTaskError, match="context correction"):
        harness.l1.verify_resume_provenance(
            evidence,
            wrong_endpoint,
            continuation_manifest=write_manifest("context-wrong-endpoint.json", wrong_endpoint),
            current_profile=wrong_profile,
        )
    assert (evidence / "provenance.json").read_bytes() == parent_bytes


@pytest.mark.parametrize("policy", ["episode_idle_preferred_v2", "global_pool_v1"])
def test_modelarts_pool_requires_lanes_without_changing_fixed_mode(
    tmp_path: Path, harness: Any, policy: str
) -> None:
    registry = json.loads(harness.DEFAULT_HOST_PROFILE_REGISTRY.read_text())
    registry["profiles"]["modelarts_910b3_test_v1"]["evaluator_lane_root"] = None
    path = tmp_path / "hosts.json"
    path.write_text(json.dumps(registry))
    args = SimpleNamespace(
        cann_host_profile_registry=path,
        cann_host_profile_id="modelarts_910b3_test_v1",
        evaluator_assignment_policy=policy,
        evaluator_launcher=None,
        sandbox_build=None,
        snapshot_root=None,
        static_knowledge_root=None,
    )
    if policy == "global_pool_v1":
        with pytest.raises(harness.CANNHostProfileError, match="device lanes"):
            harness.resolve_host_profile_arguments(args)
    else:
        harness.resolve_host_profile_arguments(args)
        assert args.evaluator_launcher.name == "modelarts-run-evaluator.sh"


def test_full_cann_retry_retains_infra_and_accepts_one_result_per_task(
    harness, l1test, smoketest, tmp_path, monkeypatch
):
    from memrl.experiment.retry import EpisodeRetryPolicy

    policy = EpisodeRetryPolicy(backoff_seconds=(0.0, 0.0))
    monkeypatch.setattr(harness, "EpisodeRetryPolicy", lambda: policy)
    run = _full_run(
        harness,
        l1test,
        smoketest,
        tmp_path,
        monkeypatch,
        reports=_pass_reports(l1test),
        arms=("C",),
        retry_policy=policy,
        fail_first_transport=True,
        episode_batch_size=2,
    )
    assert run["acceptance"]["mechanism_accepted"], run["acceptance"]["failures"]
    report = run["acceptance"]["arms"]["C"]
    assert report["episodes"] == 3
    assert report["attempts"] == 4
    assert report["infra_attempts"] == 1
    assert all(row["resolution"] == "resolved" for row in report["logical_task_results"])


def test_cancelled_recovery_ids_are_canonical_and_policy_bound(harness):
    ids = ("1" * 64, "2" * 64)
    parsed = harness.parse_cancelled_episode_ids(",".join(reversed(ids)))
    assert parsed == ids
    policy = harness.episode_retry_policy(SimpleNamespace(recover_cancelled_episode_ids=parsed))
    assert policy.recover_cancelled_episode_ids == ids
    with pytest.raises(harness.argparse.ArgumentTypeError, match="lowercase sha256"):
        harness.parse_cancelled_episode_ids("not-an-episode")
    with pytest.raises(harness.argparse.ArgumentTypeError, match="unique"):
        harness.parse_cancelled_episode_ids(f"{ids[0]},{ids[0]}")
