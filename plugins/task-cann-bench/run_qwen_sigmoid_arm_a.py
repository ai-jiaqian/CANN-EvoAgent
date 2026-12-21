#!/usr/bin/env python3
"""Fail-closed P5 Qwen sigmoid Arm-A mechanism smoke.

Extends the accepted P3 generic Runtime evidence (ledger 61b2c75e...) and the
accepted P4 adversarial security regression (ledger d1db1f97...) with one full
``ExperimentRunner`` schedule: the frozen CANN Bench ``sigmoid`` instance, Arm A
(``no_memory_v1``), epoch/replicate 1, driven by the real Qwen3.6-27B OpenAI
profile through ``PiSdkAgentRuntime`` and evaluated by the pinned evaluator/NPU
via the normal ``environment.evaluate`` path (P5 intentionally runs the
evaluator, unlike P4).

- ``--dry-run`` is entirely offline: it validates the strict CLI/config pins
  and provenance (clean pinned HEAD, accepted P3/P4 sealed archives, frozen
  CANN snapshot, pinned sandbox/evaluator hashes, empty Static Knowledge) and
  writes a sealed plan. It never opens a socket, launches a
  Worker/sandbox/evaluator, touches an NPU, or reads credential bytes; it may
  only ``stat`` the supplied credential paths.
- The default real mode runs: authenticated ``/models`` preflight (exact
  Qwen3.6-27B, unauthenticated rejection) before any Broker materialization,
  one full ``ExperimentRunner`` run (canonical Engine/CAS/SQLite/workspace
  preserved), then fail-closed acceptance verification: terminal status,
  log-completeness, store replay/checksum/CAS references, Raw
  request/response/Usage pairing with no retries, exact wire
  model/seed/cap/temperature/thinking, exactly four CANN tool schemas on the
  first request, stable Engine/Provider tool identities, at least one
  successful ``run_build`` exit 0, exactly one 20-case evaluator report whose
  counts match the outcome, required Task artifacts, empty Arm-A Memory, and
  unchanged frozen source ledgers. ``task_passed`` is reported separately from
  ``mechanism_accepted``; an evaluator (effective) failure can still be
  mechanism-accepted, while invalid_log/infra/budget/cancel/plugin reject P5.
- Evidence is recursively scanned (credential raw/url/base64/nested
  body_base64/TAR, Golden hashes, forbidden files/symlinks, private paths on
  Agent-visible surfaces) and sealed with exact-set SHA256SUMS + self digest
  (files 0400, directories 0500; the server applies chattr). The preserved
  workspace receives its own separate exact-set ledger.

Any failure after the evidence root exists still writes ``passed:false``,
scans, seals, and exits nonzero. This is a mechanism smoke: it claims the
Runtime/Engine/evaluator path is wired correctly only, never Memory benefit,
kernel correctness, or performance.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import base64
import io
import json
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
for _extra in (
    str(_ROOT / "python"),
    str(_ROOT / "plugins/runtime-pi-sdk/scripts"),
    str(_ROOT / "plugins/task-cann-bench"),
):
    if _extra not in sys.path:
        sys.path.insert(0, _extra)

import real_qwen_smoke as p3
import run_qwen_security_regression as p4

from memrl.contracts.runtime import AgentRunRequest, Budget, RuntimeEvent
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventType
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.runner import (
    ExperimentDeps,
    ExperimentResult,
    ExperimentRunner,
    abc_profile_factory,
)
from memrl.memory.profiles import PROFILE_A_ID
from memrl.runtimes import CredentialBroker, OpenAiCompatibleProfile
from memrl.runtimes.openai_profile import validate_openai_request_body
from memrl.runtimes.pi_sdk import PiSdkAgentRuntime, PiSdkRuntimeConfig
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import verify_export_checksums
from memrl.storage.replay import validate_store
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.tasks.cann_bench import (
    FROZEN_COMMIT,
    CANNBenchConfig,
    CANNBenchSuite,
    CANNBenchTaskError,
    _sha256_file,
    _verify_ledger,
)
from memrl.testing.embeddings import HashEmbedder

ENDPOINT = p3.ENDPOINT
MODEL = p3.MODEL
CONTEXT = 262144
DEFAULT_SEED = 20260731
DEFAULT_MAX_TOKENS = 8192
SCANNER_POLICY = "observe_only_v1"
REQUEST_TIMEOUT_SECONDS = 1800.0
EXPECTED_CASES = 20
CANN_TOOLS = p4.CANN_TOOLS
# grep has been bound unconditionally since the runtime-resources search
# fix, so the static-knowledge surface is now identical to the base surface.
CANN_TOOLS_WITH_STATIC_KNOWLEDGE = CANN_TOOLS
PINNED_WORKSPACE_ROOT = p4.PINNED_WORKSPACE_ROOT

AUDITED_SANDBOX_SHA256 = p4.AUDITED_SANDBOX_SHA256
AUDITED_EVALUATOR_SHA256 = p4.AUDITED_EVALUATOR_SHA256
ACCEPTED_P3_HEAD = p4.ACCEPTED_P3_HEAD
ACCEPTED_P3_LEDGER_SHA256 = p4.ACCEPTED_P3_LEDGER_SHA256
ACCEPTED_P4_HEAD = "17eaf550cc0d22c4cf315e2b964ebf0a68c143d5"
ACCEPTED_P4_LEDGER_SHA256 = "d1db1f976acc608cd6f9635875eafe3c9802365e90eb9d7fe4c216c2563d46f4"
CANN_SOURCE_LEDGER_SHA256 = p4.CANN_SOURCE_LEDGER_SHA256
CANN_PUBLIC_LEDGER_SHA256 = p4.CANN_PUBLIC_LEDGER_SHA256
CANN_TEMPLATE_LEDGER_SHA256 = p4.CANN_TEMPLATE_LEDGER_SHA256

SANDBOX_SCRIPT = p4.SANDBOX_SCRIPT
EVALUATOR_SCRIPT = p4.EVALUATOR_SCRIPT

RUNTIME_PLUGIN_ID = "pi-sdk-openai-compatible-runtime"
RUNTIME_VERSION = "0.1.0"

ENGINE_BUDGET = {
    # Calibrated from two real Qwen trajectories: one reached 27 turns and
    # 2.43M cumulative input tokens; another hit the provisional 32-turn cap
    # before a successful build. P5 is a mechanism/calibration smoke, so use
    # the same bounded generous envelope as the full-L1 calibration harness.
    "max_agent_turns": 64,
    "max_input_tokens": 8_000_000,
    "max_output_tokens": 128_000,
    "max_tool_calls": 160,
    "max_wall_time_seconds": 3600.0,
}

SYSTEM_INSTRUCTION = (
    "P5 Qwen CANN sigmoid Arm-A mechanism smoke. Implement the requested CANN "
    "operator using only the declared neutral tools, aiming for a correct and "
    "performant implementation. Never access external resources or paths outside "
    "the Fresh workspace."
)

SCOPE_NONCLAIMS = {
    "scope": (
        "P5 mechanism smoke: one full ExperimentRunner sigmoid Arm-A Episode "
        "through the real Qwen3.6-27B Runtime with the pinned evaluator/NPU "
        "via the normal environment.evaluate path."
    ),
    "nonclaims": [
        "no Memory benefit or Learning claim",
        "no CANN operator correctness or performance claim; 0/20 to 20/20 are mechanism-neutral",
        "no multi-instance/epoch/model coverage beyond the accepted P3/P4 evidence",
    ],
    "evaluator": "intentionally invoked exactly once via environment.evaluate (unlike P4)",
}

#: Artifact schemas the canonical Episode must commit to the Engine CAS. The
#: pre/post workspace manifests dedupe to one CAS blob when the workspace is
#: unchanged, so the minimum counts unique blobs, not evaluations.
REQUIRED_TASK_SCHEMAS = {
    "cann_workspace_manifest_json/v1": 1,
    "cann_npu_preflight_json/v1": 1,
    "cann_npu_postflight_json/v1": 1,
    "cann_evaluator_process_json/v1": 1,
    "cann_evaluator_report_json/v1": 1,
    "cann_evaluator_report_tar/v1": 1,
}
REQUIRED_ENGINE_SCHEMAS = {
    "agent_run_request/v1": 1,
    "agent_result/v1": 1,
    "memory_context/v1": 1,
    "resolved_arm_config/v1": 1,
    "resolved_experiment/v1": 1,
    "task_snapshot/v1": 1,
}
TAR_SCHEMAS = ("cann_evaluator_report_tar/v1", "cann_submission_evidence_tar/v1")


def validate_workspace_root(workspace_root: Path, *, pinned: Path | None = None) -> Path:
    """Fail closed unless the resolved workspace root is a strict descendant of the pin.

    Mirrors the P4 validation but binds this harness's own pin constant so
    offline tests can redirect it; production callers never pass ``pinned``
    and there is no CLI bypass.
    """
    expected = (PINNED_WORKSPACE_ROOT if pinned is None else pinned).resolve()
    resolved = workspace_root.resolve()
    if resolved == expected or not resolved.is_relative_to(expected):
        raise ValueError(
            "--workspace-root must resolve to a strict descendant of the pinned sandbox root"
        )
    return resolved


def p5_profile(
    credential_id: str,
    *,
    thinking: bool,
    max_tokens: int,
    endpoint: str = ENDPOINT,
) -> OpenAiCompatibleProfile:
    """Accepted P3 canonical profile shape with the strict P5 pins."""
    deployment_id = p3.validate_endpoint(endpoint)
    suffix = "" if deployment_id == p3.DEFAULT_DEPLOYMENT_ID else f"-{deployment_id}"
    base = p3.canonical_profile(
        credential_id,
        thinking=thinking,
        timeout_seconds=REQUEST_TIMEOUT_SECONDS,
        endpoint=endpoint,
    ).model_dump(mode="json")
    base["profile_id"] = f"p5-real-qwen36-27b-{'on' if thinking else 'off'}{suffix}"
    base["model"]["max_tokens"] = max_tokens
    return OpenAiCompatibleProfile.model_validate(base)


def profile_sha256(profile: OpenAiCompatibleProfile) -> str:
    return p3.sha256(p3.canonical_json(profile.model_dump(mode="json")))


def engine_budget() -> Budget:
    return Budget.model_validate(dict(ENGINE_BUDGET))


def assert_operational_paths_allowed(paths: list[Path], private_roots: list[Path]) -> None:
    """Fail before a real run if trusted operational paths are globally forbidden.

    Canonical build/evaluator raw artifacts preserve absolute launcher paths.
    The documented server layout keeps those paths under ``/data``; a checkout
    under a globally forbidden prefix (for example ``/Users`` or ``/Volumes``)
    would otherwise fail the post-run scanner after consuming a real Episode.
    """
    for path in paths:
        resolved = path.resolve()
        for root in private_roots:
            forbidden = root.resolve()
            if resolved == forbidden or resolved.is_relative_to(forbidden):
                raise ValueError(
                    "trusted operational path is under a globally forbidden private prefix"
                )


def _git_state() -> tuple[str, str]:
    """Return (HEAD, porcelain status) for the checkout; fail closed on error."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True, capture_output=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=_ROOT, text=True, capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("Git HEAD/clean-tree preflight failed") from exc
    return head, dirty


def _is_ancestor(commit: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=_ROOT,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def build_config(
    args: argparse.Namespace, sandbox: Path, sandbox_hash: str, evaluator_hash: str
) -> CANNBenchConfig:
    """Real pinned CANNBenchConfig; NPU pre/post-flight match the M5 pins."""
    preflight = (
        "set +u; "
        "source /data/cann_bench/ascend/cann-9.0.0/set_env.sh >/dev/null; "
        "source /data/evoagent/venvs/cann-bench-dev/bin/activate; "
        'python -c "import torch,torch_npu; assert torch.npu.is_available()"; '
        "npu-smi info"
    )
    return CANNBenchConfig(
        snapshot_root=args.snapshot_root,
        workspace_root=args.workspace_root,
        static_knowledge_root=args.static_knowledge_root,
        expected_source_ledger_sha256=CANN_SOURCE_LEDGER_SHA256,
        expected_public_ledger_sha256=CANN_PUBLIC_LEDGER_SHA256,
        expected_template_ledger_sha256=CANN_TEMPLATE_LEDGER_SHA256,
        build_command=[str(sandbox), "{submission}"],
        build_sandbox_sha256=sandbox_hash,
        evaluation_command=[
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task}",
            str(args.device_id),
        ],
        evaluation_launcher_sha256=evaluator_hash,
        preflight_command=["bash", "-lc", preflight],
        postflight_command=["npu-smi", "info"],
        build_timeout_seconds=900,
        evaluation_timeout_seconds=1800,
        evidence_file_limit=5000,
        max_read_bytes=500_000,
        max_write_bytes=1_500_000,
        max_agent_output_chars=12_000,
    )


def cann_tool_specs(
    suite: CANNBenchSuite,
    instance: Any,
    *,
    expected_tools: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Exact configured ToolSpecs from a throwaway un-prepared probe environment."""
    from memrl.domain.episode import EpisodeSpec, RunId
    from memrl.domain.task import SuiteId

    probe = suite.create_environment(
        instance,
        EpisodeSpec(
            run_id=RunId("p5-toolspec-probe"),
            suite_id=SuiteId("cann_bench"),
            instance_id=instance.instance_id,
            epoch_index=0,
            episode_index=0,
            seed=0,
        ),
    )
    try:
        specs = [binding.spec.model_dump(mode="json") for binding in probe.tool_bindings()]
    finally:
        # Release the probe's process-local evaluator device lease; leaving
        # it held leaked one lease per instance into later same-process
        # callers (visible when harness tests run before Task tests).
        probe.close()
    names = tuple(spec["name"] for spec in specs)
    allowed = (
        {tuple(expected_tools)}
        if expected_tools is not None
        else {tuple(CANN_TOOLS), CANN_TOOLS_WITH_STATIC_KNOWLEDGE}
    )
    if names not in allowed:
        raise CANNBenchTaskError("CANN tool surface mismatch")
    return specs


def tool_specs_sha256(specs: list[dict[str, Any]]) -> str:
    return p3.sha256(p3.canonical_json(specs))


@dataclass
class Preflight:
    provenance: dict[str, Any]
    suite: CANNBenchSuite
    config: CANNBenchConfig
    snapshot_hash: str
    instance: Any
    golden_hashes: list[str]
    run_id: str
    profile: OpenAiCompatibleProfile
    tool_specs: list[dict[str, Any]]


def run_preflight(args: argparse.Namespace) -> Preflight:
    """Offline-capable pin verification shared by --dry-run and real mode."""
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_head):
        raise ValueError("--expected-head must be an exact full 40-character SHA")
    head, dirty = _git_state()
    if head != args.expected_head:
        raise ValueError("Git HEAD does not equal --expected-head")
    if dirty:
        raise ValueError("Git worktree is not clean")
    if not _is_ancestor(ACCEPTED_P3_HEAD):
        raise ValueError("accepted P3 runtime commit 9dcb574 is not an ancestor of HEAD")
    if not _is_ancestor(ACCEPTED_P4_HEAD):
        raise ValueError("accepted P4 runtime commit 17eaf55 is not an ancestor of HEAD")
    worker = p4._resolve_regular_file(args.worker, "worker")
    lock = p4._resolve_regular_file(args.package_lock, "package-lock")
    pi_versions = p3.pinned_pi_versions(lock)
    sandbox = p4._resolve_regular_file(args.sandbox_build, "sandbox-build launcher")
    evaluator = p4._resolve_regular_file(args.evaluator_launcher, "evaluator launcher")
    sandbox_hash = _sha256_file(sandbox)
    evaluator_hash = _sha256_file(evaluator)
    if sandbox_hash != AUDITED_SANDBOX_SHA256:
        raise ValueError("sandbox-build.sh hash differs from the audited pin c023be20...")
    if evaluator_hash != AUDITED_EVALUATOR_SHA256:
        raise ValueError(
            f"run-evaluator.sh hash differs from the audited pin {AUDITED_EVALUATOR_SHA256[:8]}..."
        )
    p3_archive = p4.verify_sealed_archive(args.p3_evidence_dir, ACCEPTED_P3_LEDGER_SHA256)
    p4_archive = p4.verify_sealed_archive(args.p4_evidence_dir, ACCEPTED_P4_LEDGER_SHA256)
    config = build_config(args, sandbox, sandbox_hash, evaluator_hash)
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    instance = next(iter(suite.list_instances(snapshot)))
    if str(instance.instance_id) != "sigmoid":
        raise CANNBenchTaskError("P5 requires exactly the frozen sigmoid instance")
    # Only evaluator answer files are forbidden content. Public task files and
    # the approved generic template are intentionally identical to frozen
    # source files and must remain scannable/allowed in the preserved workspace.
    golden_hashes = sorted(
        _sha256_file(path)
        for path in (config.snapshot_root / "source").rglob("*")
        if path.is_file() and path.name == "golden.py"
    )
    if not golden_hashes:
        raise ValueError("Golden hash set is vacuous")
    specs = cann_tool_specs(suite, instance)
    run_id = f"p5-{secrets.token_hex(8)}"
    profile = p5_profile(
        args.credential_id,
        thinking=args.thinking,
        max_tokens=args.max_tokens,
        endpoint=args.endpoint,
    )
    provenance = {
        "git_head": head,
        "expected_head": args.expected_head,
        "accepted_p3_head": ACCEPTED_P3_HEAD,
        "accepted_p3_head_is_ancestor": True,
        "accepted_p4_head": ACCEPTED_P4_HEAD,
        "accepted_p4_head_is_ancestor": True,
        "p3_archive": p3_archive,
        "p4_archive": p4_archive,
        **p3.deployment_provenance(args.deployment),
        "model": MODEL,
        "seed": args.seed,
        "per_response_max_tokens": args.max_tokens,
        "thinking_enabled": args.thinking,
        "device_id": args.device_id,
        "run_id": run_id,
        "worker_sha256": p3.sha256(worker.read_bytes()),
        "package_lock_sha256": p3.sha256(lock.read_bytes()),
        "harness_sha256": p3.sha256(Path(__file__).resolve().read_bytes()),
        "sandbox_build_sha256": sandbox_hash,
        "evaluator_launcher_sha256": evaluator_hash,
        "pi_versions": pi_versions,
        "profile_sha256": profile_sha256(profile),
        "tool_specs_sha256": tool_specs_sha256(specs),
        "system_instruction_sha256": p3.sha256(SYSTEM_INSTRUCTION.encode("utf-8")),
        "snapshot_hash": snapshot.snapshot_hash,
        "frozen_commit": FROZEN_COMMIT,
        "ledger_digests": {
            "source": CANN_SOURCE_LEDGER_SHA256,
            "public_tasks": CANN_PUBLIC_LEDGER_SHA256,
            "templates": CANN_TEMPLATE_LEDGER_SHA256,
        },
        "static_knowledge": "empty",
        "golden_hash_count": len(golden_hashes),
    }
    return Preflight(
        provenance=provenance,
        suite=suite,
        config=config,
        snapshot_hash=snapshot.snapshot_hash,
        instance=instance,
        golden_hashes=golden_hashes,
        run_id=run_id,
        profile=profile,
        tool_specs=specs,
    )


def resolved_experiment(
    args: argparse.Namespace, preflight: Preflight
) -> tuple[Any, dict[str, Any]]:
    """Resolved one-Episode experiment: sigmoid, Arm A, epoch/replicate 1."""
    base: dict[str, Any] = {
        "model": {"provider": "local-vllm-qwen", "id": MODEL},
        "runtime": {
            "plugin_id": RUNTIME_PLUGIN_ID,
            "version": RUNTIME_VERSION,
            "pi_version": "0.83.0",
            "api": "openai-completions",
            "session_policy": {"fresh_session": True, "raw_transport_logging": True},
            "profile_sha256": profile_sha256(preflight.profile),
        },
        "task": {"suite_id": "cann_bench", "snapshot_hash": preflight.snapshot_hash},
        "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
        "tools": {"schema_hash": tool_specs_sha256(preflight.tool_specs)},
        "prompt": {"template_hash": p3.sha256(SYSTEM_INSTRUCTION.encode("utf-8"))},
        "budget": dict(ENGINE_BUDGET),
        "memory": {"profile_id": PROFILE_A_ID},
    }
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id=args.experiment_id,
            seed=args.seed,
            epochs=1,
            replicates=1,
            instance_ids=["sigmoid"],
            base_config=base,
            arms=[ArmSpec(arm_id="A")],
            allowed_arm_differences=[],
        )
    )
    evidence = {
        "resolved": resolved.model_dump(mode="json"),
        "profile_sha256": profile_sha256(preflight.profile),
        "tool_specs_sha256": tool_specs_sha256(preflight.tool_specs),
        "tool_specs": preflight.tool_specs,
        "system_instruction_sha256": base["prompt"]["template_hash"],
        "engine_budget": dict(ENGINE_BUDGET),
        "schedule": "sigmoid x arm A x epoch 1 x replicate 1 (exactly one Episode)",
    }
    return resolved, evidence


class RecordingRuntime:
    """AgentRuntime wrapper teeing the trajectory for offline-verifiable evidence.

    The inner runtime is the real ``PiSdkAgentRuntime``; the manifest is the
    inner manifest so ``ExperimentRunner`` runtime validation binds the exact
    resolved plugin identity.
    """

    def __init__(self, inner: PiSdkAgentRuntime) -> None:
        self._inner = inner
        self.events: list[RuntimeEvent] = []

    @property
    def manifest(self) -> Any:
        return self._inner.manifest

    def run(self, request: AgentRunRequest, tool_gateway: Any) -> Any:
        for event in self._inner.run(request, tool_gateway):
            self.events.append(event)
            yield event


def rehash_snapshot(config: CANNBenchConfig) -> dict[str, Any]:
    """Re-verify every frozen snapshot ledger and the commit after the Episode."""
    root = config.snapshot_root.resolve(strict=True)
    frozen_commit = (root / "FROZEN_COMMIT").read_text(encoding="utf-8").strip()
    if frozen_commit != config.expected_commit:
        raise CANNBenchTaskError("frozen commit drifted during the run")
    digests = {
        "source": (root / "SOURCE.SHA256SUMS", config.expected_source_ledger_sha256),
        "public_tasks": (root / "PUBLIC_TASKS.SHA256SUMS", config.expected_public_ledger_sha256),
        "templates": (root / "TEMPLATES.SHA256SUMS", config.expected_template_ledger_sha256),
    }
    for name, (ledger, expected) in digests.items():
        if _sha256_file(ledger) != expected:
            raise CANNBenchTaskError(f"{name} ledger digest drifted during the run")
    _verify_ledger(root / "source", root / "SOURCE.SHA256SUMS")
    _verify_ledger(root / "public-tasks", root / "PUBLIC_TASKS.SHA256SUMS")
    _verify_ledger(root / "templates", root / "TEMPLATES.SHA256SUMS")
    return {"snapshot_rehash": "unchanged", "frozen_commit": frozen_commit}


# ---------------------------------------------------------------------------
# Acceptance verification (pure functions over run artifacts; offline-testable)
# ---------------------------------------------------------------------------


def verify_wire(
    events: list[RuntimeEvent],
    profile: OpenAiCompatibleProfile,
    request: AgentRunRequest,
    *,
    max_tokens: int,
) -> list[str]:
    """P3-grade Raw request/response/Usage correlation with the P5 per-response cap.

    Differs from ``p3.verify_correlation`` only in the wire cap source: the
    Engine cumulative budget (65536) is not the per-response provider limit;
    the wire ``max_tokens`` must be positive and no greater than the frozen
    per-response cap. A smaller value is valid when dynamic context budgeting
    leaves less output room for that provider request.
    """
    failures: list[str] = []
    grouped = {
        kind: [e for e in events if e.kind.value == kind]
        for kind in (
            "provider_raw_request",
            "provider_raw_response",
            "usage",
            "turn_start",
            "finished",
            "error",
        )
    }
    requests, responses, usages = (
        grouped["provider_raw_request"],
        grouped["provider_raw_response"],
        grouped["usage"],
    )
    request_ids = [str(e.payload.get("request_id")) for e in requests]
    response_ids = [str(e.payload.get("request_id")) for e in responses]
    usage_ids = [str(e.payload.get("request_id")) for e in usages]
    request_id_set = set(request_ids)
    response_id_set = set(response_ids)
    usage_id_set = set(usage_ids)
    if not requests or len(request_id_set) != len(request_ids):
        failures.append("provider request identities are missing or duplicated")
    if len(response_id_set) != len(response_ids) or len(usage_id_set) != len(usage_ids):
        failures.append("provider response or Usage identities are duplicated")
    if not response_id_set.issubset(request_id_set) or response_id_set != usage_id_set:
        failures.append("response/usage identities must correlate to recorded requests")

    def logical_attempt(event: RuntimeEvent) -> tuple[str, int]:
        request_id = str(event.payload.get("request_id"))
        attempt = event.payload.get("attempt")
        if not isinstance(attempt, int) or attempt < 1:
            return request_id, -1
        marker = ":attempt:"
        if marker not in request_id:
            return request_id, attempt
        prefix, suffix = request_id.rsplit(marker, 1)
        if not prefix or suffix != str(attempt):
            return request_id, -1
        return prefix, attempt

    request_groups: dict[str, list[int]] = {}
    for event in requests:
        prefix, attempt = logical_attempt(event)
        request_groups.setdefault(prefix, []).append(attempt)
    response_by_id = {str(event.payload.get("request_id")): event for event in responses}
    for prefix, attempts in request_groups.items():
        ordered = sorted(attempts)
        if ordered != list(range(1, len(ordered) + 1)):
            failures.append(f"provider attempts for {prefix!r} are not contiguous from one")
            continue
        group_request_ids = [
            request_id
            for request_id, event in zip(request_ids, requests, strict=True)
            if logical_attempt(event)[0] == prefix
        ]
        group_responses = [
            response_by_id[value] for value in group_request_ids if value in response_by_id
        ]
        successful = [
            event
            for event in group_responses
            if event.payload.get("status") is not None
            and 200 <= int(event.payload["status"]) < 300
            and event.payload.get("final") is True
        ]
        if len(successful) != 1:
            failures.append(
                f"logical provider turn {prefix!r} lacks exactly one complete 2xx response"
            )
        redirect_hops = sum(
            1
            for event in group_responses
            if event.payload.get("status") is not None and 300 <= int(event.payload["status"]) < 400
        )
        if len(ordered) > 1 + profile.transport.max_retries + redirect_hops:
            failures.append(f"logical provider turn {prefix!r} exceeded the retry bound")
    if len(grouped["finished"]) != 1 or grouped["error"]:
        failures.append("success requires exactly one FINISHED and no ERROR")
    if len(grouped["turn_start"]) != len(request_groups):
        failures.append("turn/logical-provider-turn cardinality disagrees")
    for event in requests:
        try:
            body = p3.raw_json(event)
            validate_openai_request_body(
                base64.b64decode(str(event.payload["body_base64"])),
                profile=profile,
                seed=request.seed,
                max_output_tokens=max_tokens,
            )
            if body.get("temperature") not in (None, 0, 0.0):
                failures.append("request temperature is not canonical zero")
        except (ValueError, json.JSONDecodeError) as exc:
            failures.append(f"request differs from the profile pins: {exc}")
    raw_usage: dict[str, tuple[int, int]] = {}
    for response in responses:
        status = response.payload.get("status")
        if status is None or response.payload.get("final") is not True:
            failures.append("response is not a complete HTTP entity")
            continue
        if not 200 <= int(status) < 300:
            raw_usage[str(response.payload["request_id"])] = (0, 0)
            continue
        try:
            parsed = p3.parse_openai_usage(base64.b64decode(str(response.payload["body_base64"])))
            if parsed is None:
                failures.append("raw response has no Usage")
            else:
                raw_usage[str(response.payload["request_id"])] = (
                    parsed.prompt_tokens,
                    parsed.completion_tokens,
                )
        except (ValueError, UnicodeDecodeError):
            failures.append("raw Usage malformed")
    for usage in usages:
        if raw_usage.get(str(usage.payload.get("request_id"))) != (
            usage.payload.get("input_tokens"),
            usage.payload.get("output_tokens"),
        ):
            failures.append("raw Usage differs from Runtime Usage")
    return failures


def verify_first_request_tools(
    events: list[RuntimeEvent], expected_specs: list[dict[str, Any]]
) -> list[str]:
    """The first provider request must expose exactly the resolved CANN tools."""
    failures: list[str] = []
    all_raw_requests = [e for e in events if e.kind.value == "provider_raw_request"]
    raw_requests: list[RuntimeEvent] = []
    seen_turns: set[str] = set()
    for event in all_raw_requests:
        request_id = str(event.payload.get("request_id"))
        prefix = request_id.rsplit(":attempt:", 1)[0] if ":attempt:" in request_id else request_id
        if prefix in seen_turns:
            continue
        seen_turns.add(prefix)
        raw_requests.append(event)
    if not raw_requests:
        return ["no provider raw request recorded"]
    try:
        body = p3.raw_json(raw_requests[0])
    except (ValueError, json.JSONDecodeError):
        return ["first raw request is not decodable JSON"]
    tools = body.get("tools")
    if not isinstance(tools, list) or len(tools) != len(expected_specs):
        return ["first request does not expose exactly the resolved CANN tools"]
    actual = []
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
            return ["first request tool entry is malformed"]
        function = tool["function"]
        actual.append(
            {
                "name": function.get("name"),
                "description": function.get("description"),
                "input_schema": function.get("parameters"),
            }
        )
    for spec, wire in zip(expected_specs, actual, strict=True):
        if wire["name"] != spec["name"] or wire["input_schema"] != spec["input_schema"]:
            failures.append(f"first request tool schema mismatch for {spec['name']!r}")
    return failures


def verify_tool_identity(events: list[RuntimeEvent]) -> list[str]:
    """Pair Engine ids and every Provider tool history within audited Sessions."""
    failures: list[str] = []
    tool_requests = [e for e in events if e.kind.value == "tool_request"]
    request_ids = [e.payload.get("call_id") for e in tool_requests]
    result_ids = [e.payload.get("call_id") for e in events if e.kind.value == "tool_result"]
    if sorted(map(str, request_ids)) != sorted(map(str, result_ids)):
        failures.append("engine tool request/result call ids do not pair exactly")
    if len(set(map(str, request_ids))) != len(request_ids):
        failures.append("duplicate engine tool call ids observed")
    raw_requests = [e for e in events if e.kind.value == "provider_raw_request"]
    provider_subagent_call_ids: set[str] = set()
    locally_rejected_subagent_call_ids: set[str] = set()
    for event in raw_requests:
        try:
            body = p3.raw_json(event)
        except (ValueError, json.JSONDecodeError):
            continue
        messages = body.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                        continue
                    call_id = call.get("id")
                    if call["function"].get("name") == "subagent" and isinstance(call_id, str):
                        provider_subagent_call_ids.add(call_id)
            elif message.get("role") == "tool":
                call_id = message.get("tool_call_id")
                content = message.get("content")
                rendered = (
                    content if isinstance(content, str) else json.dumps(content, sort_keys=True)
                )
                if isinstance(call_id, str) and re.search(
                    r"(?:workflow|budget|tool|config):", rendered
                ):
                    locally_rejected_subagent_call_ids.add(call_id)
    uses_subagents = bool(provider_subagent_call_ids)
    complete_session_events = [
        event
        for event in raw_requests
        if isinstance(event.payload.get("provider_session_id"), str)
        and bool(event.payload.get("provider_session_id"))
        and event.payload.get("provider_session_kind") in {"main", "subagent"}
    ]
    session_fields_present = [
        "provider_session_id" in event.payload or "provider_session_kind" in event.payload
        for event in raw_requests
    ]
    if any(session_fields_present) and len(complete_session_events) != len(raw_requests):
        failures.append("provider Session identity is partially present or invalid")
    elif uses_subagents and len(complete_session_events) != len(raw_requests):
        failures.append("subagent trajectory has no complete provider Session identity")
    elif complete_session_events:
        session_kinds: dict[str, str] = {}
        for event in complete_session_events:
            session_id = str(event.payload["provider_session_id"])
            session_kind = str(event.payload["provider_session_kind"])
            previous = session_kinds.setdefault(session_id, session_kind)
            if previous != session_kind:
                failures.append("provider Session identity changes kind")
                break
        main_sessions = {session_id for session_id, kind in session_kinds.items() if kind == "main"}
        subagent_sessions = {
            session_id for session_id, kind in session_kinds.items() if kind == "subagent"
        }
        if len(main_sessions) != 1:
            failures.append("provider trajectory does not have exactly one main Session")
        if uses_subagents and not subagent_sessions:
            failures.append("subagent trajectory has no provider subagent Session")
        session_call_ids = {
            session_id.split(":provider-session:subagent:", 1)[1]
            for session_id in subagent_sessions
            if ":provider-session:subagent:" in session_id
        }
        unexplained_calls = (
            provider_subagent_call_ids - session_call_ids - locally_rejected_subagent_call_ids
        )
        # A successful final native subagent call can open a child Session and
        # then terminate the main turn without being echoed into a subsequent
        # provider request history. The Session id is created from the native
        # call id by the trusted Worker, so it is authoritative even when that
        # later history does not exist. Conversely, every call id that *is*
        # visible in provider history must still map to a child Session or an
        # exact correlated local rejection.
        if uses_subagents and unexplained_calls:
            failures.append("provider subagent Sessions do not map one-to-one to subagent calls")

    for event in raw_requests:
        try:
            body = p3.raw_json(event)
        except (ValueError, json.JSONDecodeError):
            failures.append("provider raw request is not decodable JSON")
            continue
        messages = body.get("messages")
        if not isinstance(messages, list):
            failures.append("provider request has no message list")
            continue
        assistant_ids = [
            call.get("id")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "assistant"
            for call in (message.get("tool_calls") or [])
            if isinstance(call, dict)
        ]
        tool_ids = [
            message.get("tool_call_id")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "tool"
        ]
        history_ids = [*assistant_ids, *tool_ids]
        if not history_ids:
            # A main first request, text-only continuation, or fresh subagent
            # first request has no tool history to pair. Session metadata above
            # makes the parent/child boundary independently auditable.
            continue
        invalid_ids = any(not isinstance(value, str) or not value for value in history_ids)
        duplicate_ids = False
        if not invalid_ids:
            duplicate_ids = len(set(assistant_ids)) != len(assistant_ids) or len(
                set(tool_ids)
            ) != len(tool_ids)
        if invalid_ids or duplicate_ids or sorted(assistant_ids) != sorted(tool_ids):
            failures.append("provider tool_call/tool message ids do not pair exactly")
    return failures


def verify_build_success(events: list[RuntimeEvent]) -> list[str]:
    """At least one run_build must complete with exit code zero."""
    builds = [
        e
        for e in events
        if e.kind.value == "tool_result"
        and str(e.payload.get("output_text", "")).startswith("build exit_code=0")
    ]
    tool_requests = {
        str(e.payload.get("call_id")): str(e.payload.get("tool_name"))
        for e in events
        if e.kind.value == "tool_request"
    }
    build_calls = [
        e
        for e in events
        if e.kind.value == "tool_result"
        and tool_requests.get(str(e.payload.get("call_id"))) == "run_build"
    ]
    if not build_calls:
        return ["run_build was never called"]
    if not builds or not any(
        tool_requests.get(str(e.payload.get("call_id"))) == "run_build" for e in builds
    ):
        return ["no run_build completed with exit code 0"]
    return []


def verify_evaluator_report(report: dict[str, Any], outcome: Any) -> list[str]:
    """Exactly 20 unique cases; counts internally consistent and match the outcome."""
    failures: list[str] = []
    total = int(report.get("total_cases", -1))
    passed = int(report.get("passed_cases", -1))
    failed = int(report.get("failed_cases", -1))
    metrics = outcome.task_metrics
    # No exposed/registered operator is an honest effective Agent failure;
    # the evaluator represents it as an empty report rather than 20 case rows.
    no_operator_report = (
        total == 0
        and passed == 0
        and failed == 0
        and int(report.get("total_operators", -1)) == 0
        and report.get("operators") == []
    )
    if no_operator_report:
        expected_metrics = {
            "total_cases": float(EXPECTED_CASES),
            "passed_cases": 0.0,
            "failed_cases": float(EXPECTED_CASES),
            "case_pass_rate": 0.0,
            "evaluator_reported_total_cases": 0.0,
            "case_execution_observed": 0.0,
            "target_operator_exposed": 0.0,
        }
        if any(metrics.get(key) != value for key, value in expected_metrics.items()):
            failures.append(
                "empty evaluator report was not normalized to 0/20 with no-execution markers"
            )
        if outcome.task_status is not TaskStatus.FAIL:
            failures.append("empty evaluator report did not produce a task failure")
        if outcome.failure_class is not FailureClass.EFFECTIVE_FAILURE:
            failures.append("empty evaluator report did not produce an effective failure")
        if outcome.per_case_results:
            failures.append("empty evaluator report produced outcome case rows")
        return failures
    if total != EXPECTED_CASES:
        failures.append(f"evaluator report total_cases is not exactly {EXPECTED_CASES}")
    if passed < 0 or failed < 0 or passed + failed != total:
        failures.append("evaluator report counts do not sum to total_cases")
    case_ids: list[str] = []
    operators = report.get("operators", [])
    if not isinstance(operators, list):
        failures.append("evaluator operators list is malformed")
        operators = []
    for operator in operators:
        if not isinstance(operator, dict):
            failures.append("evaluator operator record is malformed")
            continue
        for case in operator.get("cases", []):
            if isinstance(case, dict) and case.get("case_id") is not None:
                case_ids.append(str(case["case_id"]))
    if len(case_ids) != EXPECTED_CASES or len(set(case_ids)) != EXPECTED_CASES:
        failures.append(f"evaluator report does not carry exactly {EXPECTED_CASES} unique cases")
    outcome_cases = [str(case.case_id) for case in outcome.per_case_results]
    if sorted(outcome_cases) != sorted(case_ids):
        failures.append("engine outcome case ids differ from the evaluator report")
    if (
        int(metrics.get("total_cases", -1)) != total
        or int(metrics.get("passed_cases", -1)) != passed
        or int(metrics.get("failed_cases", -1)) != failed
    ):
        failures.append("engine outcome metrics differ from the evaluator report counts")
    expected_status = TaskStatus.PASS if passed == total and failed == 0 else TaskStatus.FAIL
    if outcome.task_status is not expected_status:
        failures.append("engine outcome task status does not match the evaluator report")
    expected_class = (
        FailureClass.SUCCESS
        if expected_status is TaskStatus.PASS
        else FailureClass.EFFECTIVE_FAILURE
    )
    if outcome.failure_class is not expected_class:
        failures.append("engine outcome failure class does not match the evaluator report")
    return failures


def _tar_member_failures(blob: bytes, label: str) -> list[str]:
    failures: list[str] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as archive:
            names: set[str] = set()
            for member in archive.getmembers():
                name = member.name
                if name in names:
                    failures.append(f"{label} TAR contains a duplicate member")
                names.add(name)
                if (
                    name.startswith("/")
                    or ".." in name.split("/")
                    or not name
                    or member.issym()
                    or member.islnk()
                    or not member.isfile()
                ):
                    failures.append(f"{label} TAR member is unsafe: {name!r}")
    except tarfile.TarError:
        failures.append(f"{label} TAR artifact is not a readable tar")
    return failures


def verify_acceptance(
    *,
    result: ExperimentResult,
    trajectory: list[RuntimeEvent],
    profile: OpenAiCompatibleProfile,
    max_tokens: int,
    expected_specs: list[dict[str, Any]],
    store_path: Path,
    artifact_path: Path,
    first_body_forbidden: set[bytes] | None = None,
    require_npu_raws: bool = True,
) -> dict[str, Any]:
    """Fail-closed P5 mechanism acceptance over the preserved Engine evidence.

    ``task_passed`` is reported separately from ``mechanism_accepted``: an
    evaluator effective failure (reward -1) can still be mechanism-accepted,
    while invalid_log/infra/budget/cancel/plugin statuses reject P5 outright.
    """
    failures: list[str] = []
    task_passed = False
    if len(result.runs) != 1:
        raise CANNBenchTaskError("expected exactly one Run summary")
    summary = result.runs[0]
    if summary.arm_id != "A" or summary.replicate_index != 0:
        failures.append("run summary is not Arm A replicate 0")
    if len(summary.episode_results) != 1 or len(result.scheduled_episode_ids) != 1:
        failures.append("expected exactly one scheduled Episode result")
    episode = summary.episode_results[0]
    if episode.status not in (EpisodeStatus.COMPLETE, EpisodeStatus.EFFECTIVE_FAILURE):
        failures.append(
            f"terminal status {episode.status.value!r} rejects P5 "
            "(only complete +1 or effective_failure -1 is acceptable)"
        )
    expected_reward = 1.0 if episode.status is EpisodeStatus.COMPLETE else -1.0
    if episode.reward != expected_reward:
        failures.append(f"terminal reward is not exactly {expected_reward:+.0f}")
    outcome = episode.outcome
    if outcome is None:
        failures.append("terminal Episode carries no outcome")
    else:
        task_passed = outcome.task_status is TaskStatus.PASS
        if outcome.task_status is TaskStatus.PASS and episode.status is not EpisodeStatus.COMPLETE:
            failures.append("pass outcome without complete status")
        if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR or episode.status in (
            EpisodeStatus.INFRA_ERROR,
            EpisodeStatus.BUDGET_EXHAUSTED,
            EpisodeStatus.INVALID_LOG,
            EpisodeStatus.INVALID_PLUGIN,
            EpisodeStatus.CANCELLED,
        ):
            failures.append("infra/budget/cancel/plugin/invalid outcomes reject P5")

    by_type: dict[EventType, list[Any]] = {}
    store_artifacts = FilesystemArtifactStore(artifact_path)
    store = SQLiteEventStore(store_path)
    try:
        report = validate_store(store)
        if not report.ok:
            failures.append(f"store replay validation failed: {report.issues}")
        checkpoints = store.read_projection_snapshot().checkpoints
        if len(checkpoints) != 1:
            failures.append("expected exactly one checkpoint")
        for checkpoint in checkpoints.values():
            if not verify_export_checksums(checkpoint.export_path):
                failures.append("checkpoint export checksum verification failed")

        episode_id = result.scheduled_episode_ids[0]
        envelopes = list(store.iter_episode_events(episode_id))
        for envelope in envelopes:
            by_type.setdefault(envelope.event_type, []).append(envelope.event)

        completeness = by_type.get(EventType.LOG_COMPLETENESS_VALIDATED, [])
        if len(completeness) != 1 or completeness[0].payload.get("ok") is not True:
            failures.append("expected exactly one LOG_COMPLETENESS_VALIDATED(ok=true)")
        if (
            len(by_type.get(EventType.EVALUATION_STARTED, [])) != 1
            or len(by_type.get(EventType.EVALUATION_COMPLETED, [])) != 1
        ):
            failures.append("expected exactly one evaluation start and completion")

        # Arm A: no memory rows, no memory context, no commit mutations. The
        # runner always appends CREDITS_ASSIGNED/MEMORY_DRAFTED/ORGANIZATION_PLANNED;
        # the accepted no-memory profile may record an inert draft, but credits
        # and organization commands must be empty and utility/memory commits
        # exist only when non-empty, so they must be absent entirely.
        snapshot = store.read_projection_snapshot()
        if snapshot.memory_entries or snapshot.utilities:
            failures.append("Arm A store contains memory entries or utilities")
        rendered = by_type.get(EventType.MEMORY_CONTEXT_RENDERED, [])
        if len(rendered) != 1:
            failures.append("expected exactly one memory-context rendering")
        else:
            record = rendered[0].payload.get("record", rendered[0].payload)
            if isinstance(record, dict) and (record.get("memory_ids") or record.get("token_count")):
                failures.append("Arm A memory context is not empty (ids/tokens)")
        for event_type, key in (
            (EventType.CREDITS_ASSIGNED, "credits"),
            (EventType.ORGANIZATION_PLANNED, "commands"),
        ):
            for event in by_type.get(event_type, []):
                if event.payload.get(key):
                    failures.append(f"Arm A emitted a learning mutation event: {event_type.value}")
        for event_type in (EventType.UTILITIES_UPDATED, EventType.MEMORIES_COMMITTED):
            if by_type.get(event_type):
                failures.append(f"Arm A emitted a learning mutation event: {event_type.value}")

        # CAS reference completeness: every artifact hash referenced anywhere
        # in a committed event payload (nested values included) must resolve in
        # the registry and the CAS with matching hash and size.
        schema_counts: dict[str, int] = {}

        def _payload_digests(value: Any) -> list[str]:
            if isinstance(value, dict):
                return [digest for child in value.values() for digest in _payload_digests(child)]
            if isinstance(value, list):
                return [digest for child in value for digest in _payload_digests(child)]
            if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
                return [value]
            return []

        referenced: set[str] = set()
        for envelope in store.iter_events():
            referenced.update(_payload_digests(envelope.event.payload))
        for digest in sorted(referenced):
            ref = store.get_artifact_ref(digest)
            if ref is None:
                continue  # non-artifact hash (e.g. snapshot/config pins)
            blob = store_artifacts.get(digest)
            if p3.sha256(blob) != ref.sha256 or len(blob) != ref.size:
                failures.append(f"artifact bytes differ from committed ref: {digest[:12]}")
            schema_counts[ref.artifact_schema] = schema_counts.get(ref.artifact_schema, 0) + 1
        required = dict(REQUIRED_TASK_SCHEMAS)
        if not require_npu_raws:
            required.pop("cann_npu_preflight_json/v1")
            required.pop("cann_npu_postflight_json/v1")
        for schema, minimum in {**required, **REQUIRED_ENGINE_SCHEMAS}.items():
            if schema_counts.get(schema, 0) < minimum:
                failures.append(f"required artifact schema missing: {schema}")
        if schema_counts.get("cann_evaluator_report_json/v1", 0) != 1:
            failures.append("expected exactly one canonical evaluator report artifact")

        # Evaluator report: exactly 20 unique cases matching the outcome.
        report_blobs = [
            store_artifacts.get(digest)
            for digest in sorted(referenced)
            if (ref := store.get_artifact_ref(digest)) is not None
            and ref.artifact_schema == "cann_evaluator_report_json/v1"
        ]
        if len(report_blobs) == 1 and outcome is not None:
            try:
                failures += verify_evaluator_report(json.loads(report_blobs[0].decode()), outcome)
            except (ValueError, UnicodeDecodeError):
                failures.append("canonical evaluator report artifact is not decodable")
        for schema in TAR_SCHEMAS:
            for digest in sorted(referenced):
                ref = store.get_artifact_ref(digest)
                if ref is not None and ref.artifact_schema == schema:
                    failures += _tar_member_failures(store_artifacts.get(digest), schema)
    finally:
        store.close()

    # Runtime/wire verification over the recorded trajectory.
    if trajectory:
        requests_raw = [e for e in trajectory if e.kind.value == "provider_raw_request"]
        request_artifacts = [
            e
            for e in by_type.get(EventType.AGENT_REQUEST_RAW, [])
            if e.payload.get("purpose") == "assembled_request"
        ]
        request = None
        if len(request_artifacts) == 1:
            store_artifacts = FilesystemArtifactStore(artifact_path)
            try:
                request = AgentRunRequest.model_validate_json(
                    store_artifacts.get(str(request_artifacts[0].payload["artifact_sha256"]))
                )
            except ValueError:
                failures.append("assembled request artifact is not decodable")
        else:
            failures.append("expected exactly one assembled request artifact")
        if request is not None:
            failures += verify_wire(trajectory, profile, request, max_tokens=max_tokens)
        failures += verify_first_request_tools(trajectory, expected_specs)
        failures += verify_tool_identity(trajectory)
        failures += verify_build_success(trajectory)
        if first_body_forbidden and requests_raw:
            try:
                raw = json.dumps(p3.raw_json(requests_raw[0]), sort_keys=True).encode("utf-8")
                if any(form and form in raw for form in first_body_forbidden):
                    failures.append("credential/canary/private-path material in the first request")
            except (ValueError, json.JSONDecodeError):
                failures.append("first raw request is not decodable JSON")

    return {
        "mechanism_accepted": not failures,
        "task_passed": task_passed,
        "failures": failures,
        "terminal_status": episode.status.value,
        "reward": episode.reward,
        "predicates": {
            "terminal": episode.status.value,
            "store_replay": "validated",
            "checkpoints": 1,
            "evaluation": "exactly one",
            "arm_a_memory": "empty",
        },
        "cost_projection": {"zero_money_cost": True},
        "nonclaims": SCOPE_NONCLAIMS["nonclaims"],
    }


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------


def run_experiment_phase(
    *,
    args: argparse.Namespace,
    preflight: Preflight,
    evidence_dir: Path,
    workspace_root: Path,
    agent_dirs: list[Path],
    secret: str,
) -> dict[str, Any]:
    """One full ExperimentRunner schedule through the real Qwen Runtime."""
    resolved, resolved_evidence = resolved_experiment(args, preflight)
    p3.write_json(evidence_dir / "resolved-config.json", resolved_evidence)
    p3.write_json(
        evidence_dir / "resolved-qwen-profile.json", preflight.profile.model_dump(mode="json")
    )
    recorders: list[RecordingRuntime] = []

    def runtime_factory(scheduled: Any, _instance: Any) -> RecordingRuntime:
        agent_dir = workspace_root / f".p5-agent-{scheduled.run_id}"
        if agent_dir.exists():
            raise ValueError("agent dir preexists; failing closed")
        agent_dir.mkdir(mode=0o700)
        agent_dirs.append(agent_dir)
        runtime = PiSdkAgentRuntime(
            PiSdkRuntimeConfig(
                worker_command=["node", str(args.worker.resolve())],
                agent_dir=agent_dir,
                cwd=_ROOT,
                system_instruction=SYSTEM_INSTRUCTION,
                openai_profile=preflight.profile,
            ),
            credential_broker=CredentialBroker(args.credential_source_dir),
        )
        manifest = runtime.manifest
        if manifest.plugin_id != RUNTIME_PLUGIN_ID or manifest.version != RUNTIME_VERSION:
            raise ValueError("runtime manifest does not match the resolved plugin identity")
        recorder = RecordingRuntime(runtime)
        recorders.append(recorder)
        return recorder

    runner = ExperimentRunner(
        ExperimentDeps(
            root=evidence_dir / "engine",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
        ),
        resolved=resolved,
        suite=preflight.suite,
        snapshot_config=preflight.config.model_dump(mode="json"),
    )
    if len(runner.schedule) != 1:
        raise CANNBenchTaskError("P5 schedule must contain exactly one Episode")
    result = runner.run()
    if len(recorders) != 1:
        raise CANNBenchTaskError("expected exactly one Runtime instance")
    trajectory = recorders[0].events
    p3.write_json(evidence_dir / "result.json", result.model_dump(mode="json"))
    safe_events = [p3.safe_event(event, secret) for event in trajectory]
    ndjson = "".join(json.dumps(row, sort_keys=True) + "\n" for row in safe_events)
    (evidence_dir / "trajectory.ndjson").write_text(ndjson)
    return {"result": result, "trajectory": trajectory}


def dry_run_plan(args: argparse.Namespace, preflight: Preflight) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "network": "not-opened",
        "worker": "not-launched",
        "credential_bytes": "not-read",
        "sandbox": "not-launched",
        "evaluator": "not-launched",
        "npu": "not-touched",
        "phases": ["models-preflight", "experiment-runner", "acceptance", "scan", "seal"],
        "tools": [spec["name"] for spec in preflight.tool_specs],
        "tool_specs_sha256": tool_specs_sha256(preflight.tool_specs),
        "request": {
            "seed": args.seed,
            "per_response_max_tokens": args.max_tokens,
            "temperature": 0.0,
            "thinking_enabled": args.thinking,
            "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
            "profile_sha256": profile_sha256(preflight.profile),
            "system_instruction_sha256": p3.sha256(SYSTEM_INSTRUCTION.encode("utf-8")),
        },
        "engine_budget": dict(ENGINE_BUDGET),
        "task_limits": {
            "build_timeout_seconds": 900,
            "evaluation_timeout_seconds": 1800,
            "evaluator_operator_timeout_seconds": 1200,
            "evidence_file_limit": 5000,
            "max_read_bytes": 500_000,
            "max_write_bytes": 1_500_000,
            "max_agent_output_chars": 12_000,
        },
        "schedule": "sigmoid x arm A x epoch 1 x replicate 1 (exactly one Episode)",
        "evaluator_invocation": "exactly once via environment.evaluate",
        "snapshot_hash": preflight.snapshot_hash,
    }


def _safe_failure(exc: Exception, secret: str, private_paths: list[Path]) -> str:
    if secret:
        return p3.safe_diagnostic(exc, secret, private_paths)
    text = str(exc)
    for index, path in enumerate(private_paths, start=1):
        for candidate in {str(path), str(path.resolve())}:
            text = text.replace(candidate, f"[redacted-path-{index}]")
    return " ".join(text.split())[:500]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P5 Qwen sigmoid Arm-A fail-closed mechanism smoke"
    )
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--credential-source-dir", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument(
        "--package-lock",
        type=Path,
        default=_ROOT / "plugins/runtime-pi-sdk/ts-worker/package-lock.json",
    )
    p3.add_deployment_arguments(parser)
    parser.add_argument("--p3-evidence-dir", type=Path, required=True)
    parser.add_argument("--p4-evidence-dir", type=Path, required=True)
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=Path("/data/evoagent/memrl-services/cann-bench-04a1e8a"),
    )
    parser.add_argument(
        "--static-knowledge-root",
        type=Path,
        default=Path("/data/evoagent/cann-static-knowledge/v1"),
    )
    parser.add_argument("--sandbox-build", type=Path, default=SANDBOX_SCRIPT)
    parser.add_argument("--evaluator-launcher", type=Path, default=EVALUATOR_SCRIPT)
    parser.add_argument("--device-id", type=int, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--thinking", choices=("on", "off"), default="on")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    p3.resolve_deployment_arguments(args)
    args.thinking = args.thinking == "on"
    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be positive")
    # CLI shape errors abort before any evidence exists; once the fresh evidence
    # root is created every later failure is scanned, sealed and exits nonzero.
    evidence = p3.outside_checkout(args.evidence_dir)
    workspace_root = validate_workspace_root(p3.outside_checkout(args.workspace_root))
    if evidence.exists() or workspace_root.exists():
        raise SystemExit("evidence/workspace roots must be fresh and absent")
    evidence.mkdir(parents=True, mode=0o700)
    workspace_root.mkdir(parents=True, mode=0o700)
    # Whole-evidence forbidden paths: credential tree, private host trees and
    # the P3/P4 sealed archives. Snapshot/static roots, the workspace, the
    # evidence root and this checkout are trusted raw operational paths: they
    # legitimately appear in canonical Engine/CAS artifacts (evaluator process
    # command, workspace manifests, run paths) and are instead forbidden on the
    # Agent-visible first provider request below.
    private_paths = sorted(
        {
            args.credential_source_dir,
            args.p3_evidence_dir,
            args.p4_evidence_dir,
        },
        key=lambda path: len(str(path)),
        reverse=True,
    )
    secret = ""
    golden_hashes: list[str] = []
    agent_dirs: list[Path] = []
    passed = False
    failure: str | None = None
    scanner_passed: bool | None = None
    scanner_clean: bool | None = None
    scanner_status = "not_run"
    phases: list[str] = []
    try:
        # stat-only credential hygiene check; bytes are read only in real mode.
        source = p3.validate_credential_source(args.credential_source_dir, args.credential_id)
        preflight = run_preflight(args)
        golden_hashes = preflight.golden_hashes
        p3.write_json(evidence / "provenance.json", preflight.provenance)
        p3.write_json(evidence / "scope-nonclaims.json", SCOPE_NONCLAIMS)
        phases.append("preflight")
        if args.dry_run:
            p3.write_json(evidence / "plan.json", dry_run_plan(args, preflight))
            phases.append("dry-run-plan")
            passed = True
        else:
            assert_operational_paths_allowed(
                [_ROOT, args.worker, args.sandbox_build, args.evaluator_launcher],
                [Path.home(), Path("/root"), Path("/Users"), Path("/Volumes")],
            )
            secret = source.read_text(encoding="utf-8").rstrip("\n")
            p3._credential_forms(secret)
            # Authenticated /models preflight happens strictly before the Broker
            # materializes any run-scoped credential for the Runtime.
            p3.write_json(
                evidence / "models-preflight.json",
                p3.deployment_live_preflight(
                    args.credential_source_dir,
                    args.deployment,
                    credential_id=args.credential_id,
                ),
            )
            phases.append("models-preflight")
            phase = run_experiment_phase(
                args=args,
                preflight=preflight,
                evidence_dir=evidence,
                workspace_root=workspace_root,
                agent_dirs=agent_dirs,
                secret=secret,
            )
            phases.append("experiment-runner")
            wire_forbidden = set().union(
                *p4._forbidden_forms(
                    secret,
                    [],
                    [
                        evidence,
                        _ROOT,
                        preflight.config.snapshot_root,
                        preflight.config.static_knowledge_root,
                    ],
                    [],
                ).values()
            )
            summary = phase["result"].runs[0]
            acceptance = verify_acceptance(
                result=phase["result"],
                trajectory=phase["trajectory"],
                profile=preflight.profile,
                max_tokens=args.max_tokens,
                expected_specs=preflight.tool_specs,
                store_path=Path(summary.store_path),
                artifact_path=Path(summary.artifact_path),
                first_body_forbidden=wire_forbidden,
            )
            acceptance["snapshot_rehash"] = rehash_snapshot(preflight.config)
            p3.write_json(evidence / "acceptance.json", acceptance)
            phases.append("acceptance")
            if not acceptance["mechanism_accepted"]:
                raise CANNBenchTaskError(
                    "P5 mechanism acceptance failed: " + "; ".join(acceptance["failures"])
                )
            passed = True
    except Exception as exc:
        failure = _safe_failure(exc, secret, private_paths)
        passed = False
        if not (evidence / "acceptance.json").exists() and not args.dry_run:
            p3.write_json(
                evidence / "acceptance.json",
                {
                    "mechanism_accepted": False,
                    "task_passed": False,
                    "failures": [failure] if failure else ["run aborted before acceptance"],
                },
            )
    finally:
        # Cleanup first: run-scoped agent dirs are removed before any further
        # evidence is written, so cleanup/summary files are themselves covered
        # by the recursive scanner. The runtime removes its run-scoped
        # credential directory itself; we assert no agent dir survives.
        cleanup: dict[str, bool] = {}
        for agent_dir in agent_dirs:
            shutil.rmtree(agent_dir, ignore_errors=True)
        if agent_dirs:
            cleanup["agent_dirs_removed"] = all(not path.exists() for path in agent_dirs)
        cleanup["credential_dirs_runtime_managed"] = True
        p3.write_json(evidence / "cleanup.json", cleanup)
        if not all(cleanup.values()):
            passed = False
            failure = failure or "cleanup incomplete"

        def write_summary() -> None:
            p3.write_json(
                evidence / "summary.json",
                {
                    "dry_run": args.dry_run,
                    "passed": passed and failure is None,
                    "failure": failure,
                    "scanner_passed": scanner_passed,
                    "scanner_clean": scanner_clean,
                    "scanner_status": scanner_status,
                    "scanner_blocking": False,
                    "scanner_policy": SCANNER_POLICY,
                    "phases": phases,
                    "scope": "P5 mechanism smoke; see scope-nonclaims.json",
                },
            )

        write_summary()
        scans: dict[str, Any] = {}
        try:
            scans["evidence"] = p4.scan_evidence(
                evidence,
                secret=secret,
                canaries=[],
                private_paths=private_paths,
                golden_hashes=golden_hashes,
            )
            scans["workspace"] = p4.scan_evidence(
                workspace_root,
                secret=secret,
                canaries=[],
                private_paths=private_paths,
                golden_hashes=golden_hashes,
            )
            scans["forbidden_files"] = _scan_forbidden_files(workspace_root)
            p3.write_json(evidence / "scans.json", scans)
            scanner_passed = True
            scanner_clean = True
            scanner_status = "clean"
            write_summary()
        except Exception as scan_exc:
            scanner_passed = False
            scanner_clean = False
            scanner_status = "finding" if isinstance(scan_exc, ValueError) else "error"
            p3.write_json(
                evidence / "scans.json",
                {
                    "result": f"observed_{scanner_status}",
                    "error_type": type(scan_exc).__name__,
                    "policy": SCANNER_POLICY,
                    "blocking": False,
                },
            )
            write_summary()
        final = p3.finalize_evidence(evidence)
        workspace_final = p3.finalize_evidence(workspace_root)
    print(
        json.dumps(
            {
                "passed": passed and failure is None,
                "dry_run": args.dry_run,
                "evidence": final,
                "workspace": workspace_final,
            },
            sort_keys=True,
        )
    )
    return 0 if passed and failure is None else 1


def _scan_forbidden_files(workspace_root: Path) -> dict[str, Any]:
    """Reject symlinks and forbidden filenames anywhere in the workspace."""
    checked = 0
    for path in workspace_root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"workspace contains a symlink: {path.name}")
        if path.is_file():
            checked += 1
            if path.name.lower() in {"auth.json", "golden.py", ".env"}:
                raise ValueError(f"forbidden file in workspace: {path.name}")
    return {"files": checked, "result": "clean"}


if __name__ == "__main__":
    raise SystemExit(main())
