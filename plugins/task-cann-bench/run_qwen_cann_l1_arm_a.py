#!/usr/bin/env python3
"""Full-L1 Qwen Arm-A experiment harness with minimal startup gates.

Runs one
full ``ExperimentRunner`` schedule over the sealed full-L1 frozen CANN Bench
snapshot ``/data/evoagent/memrl-services/cann-bench-04a1e8a-l1-reference-evaluator-dupefix-v1``:
all eight L1
instances (exp, sigmoid, mish, gelu, swi_glu, masked_scale,
foreach_addcdiv_scalar, foreach_norm), Arm A (``no_memory_v1``),
epoch/replicate 1, interleaved schedule (a single arm, so the interleave
degenerates to declared instance order). ``--instances`` selects an ordered
nonempty subset of the eight L1 instances in declared canonical order (e.g.
``gelu`` or ``sigmoid,mish``) for infra-replacement Episodes without
rerunning all of L1; the sealed snapshot itself always pins and verifies all
eight instances. Every Episode gets a fresh
``PiSdkAgentRuntime`` with the Qwen3.6-27B OpenAI profile (thinking on by
default, per-response cap 8192) and is evaluated exactly once by the pinned
evaluator/NPU through the normal ``environment.evaluate`` path.

- ``--dry-run`` is entirely offline: it validates the selected deployment and
  budget IDs, required executable/resource paths, frozen Task snapshot identity,
  empty Static Knowledge, tool surface, and per-task public case counts, then
  writes a sealed plan. Git state is recorded but never blocks a run; historical
  P3/P4/P5 evidence is not a prerequisite. It never opens a socket, launches a
  Worker/sandbox/evaluator, touches an NPU, or reads credential bytes; it may
  only ``stat`` the supplied credential paths.
- The Engine budget comes from the selected versioned Budget Profile and is a
  calibration bound, not a formal budget.
- The default real mode checks ``/health``, the authenticated ``/models``
  identity, and then starts one
  full ``ExperimentRunner`` run (canonical Engine/CAS/SQLite/workspace
  preserved), then fail-closed acceptance: every scheduled Episode (all 8 by
  default) must reach complete(+1) or effective_failure(-1) with exactly one
  evaluation and log completeness; infra/budget/invalid/cancel/plugin
  outcomes reject the
  baseline. Store replay/checkpoints/CAS references must pass; each Episode
  needs Raw request/response/Usage pairing with no retries, exact wire
  model/seed/cap/temperature/thinking, exactly the resolved CANN tool schemas on the
  first request, and stable Engine/Provider tool identities. Exactly one
  evaluator report per task with unique case ids must match both the public
  ``cases.yaml`` count and the Engine outcome. ``task_passed`` is reported
  separately per task; correctness and successful builds are *not* required
  (build successes are recorded only). Arm A memory rows/mutations must be
  empty and the frozen source ledgers must be unchanged after the run.
- Evidence is recursively scanned and sealed exactly like P5 (exact-set
  SHA256SUMS + self digest, files 0400, directories 0500; the server applies
  chattr). Only files named ``golden.py`` are forbidden content; public and
  template files may collide with frozen source files. Trusted operational
  paths (evidence root, workspace, this checkout, snapshot/static roots) are
  allowed in trusted raw artifacts but forbidden on every Agent-visible first
  provider request.

Any failure after the evidence root exists still writes ``passed:false``,
scans, seals, and exits nonzero. This is a baseline harness: it claims only
that the Runtime/Engine/evaluator path is wired correctly for all eight L1
tasks, never Memory benefit, kernel correctness, or performance.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import os
import re
import secrets
import shutil
import sqlite3
import sys
from collections.abc import Iterable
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

import run_qwen_sigmoid_arm_a as p5

p3 = p5.p3
p4 = p5.p4

from memrl.contracts.runtime import AgentRunRequest, Budget, RuntimeEvent
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventType
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.engine.errors import EpisodePaused
from memrl.engine.reward import RewardMapper
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.resources import resolve_budget_profile
from memrl.experiment.runner import (
    ExperimentDeps,
    ExperimentResult,
    ExperimentRunner,
    abc_profile_factory,
)
from memrl.experiment.scheduler import ScheduledEpisode
from memrl.memory.profiles import PROFILE_A_ID
from memrl.runtimes import CredentialBroker, OpenAiCompatibleProfile
from memrl.runtimes.pi_sdk import PiSdkAgentRuntime, PiSdkRuntimeConfig
from memrl.static_knowledge import (
    filesystem_static_knowledge_factor,
    resolve_filesystem_profile,
)
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import verify_export_checksums
from memrl.storage.replay import validate_store
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.tasks.cann_bench import (
    FROZEN_COMMIT,
    TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1,
    CANNBenchConfig,
    CANNBenchSuite,
    CANNBenchTaskError,
    _manifest_task_catalog,
    _sha256_file,
)
from memrl.tasks.cann_bench import public_case_count as _task_public_case_count
from memrl.testing.embeddings import HashEmbedder

ENDPOINT = p5.ENDPOINT
MODEL = p5.MODEL
CONTEXT = p5.CONTEXT
DEFAULT_SEED = p5.DEFAULT_SEED
DEFAULT_MAX_TOKENS = p5.DEFAULT_MAX_TOKENS
SCANNER_POLICY = "observe_only_v1"
# Full-harness reasoning may require >60 minutes at the configured 131K cap.
# The independent Episode budget still bounds all attempts and tool work.
REQUEST_TIMEOUT_SECONDS = 5400.0
CANN_TOOLS = (
    *p5.CANN_TOOLS,
    "run_correctness",
    "run_performance",
    "submit",
)
PINNED_WORKSPACE_ROOT = p5.PINNED_WORKSPACE_ROOT


def resolved_cann_tools(config: CANNBenchConfig) -> tuple[str, ...]:
    """Return the exact configured L1 tool order for provenance and wire checks."""
    return tuple(
        name for name in CANN_TOOLS if config.performance_enabled or name != "run_performance"
    )


AUDITED_SANDBOX_SHA256 = p5.AUDITED_SANDBOX_SHA256
AUDITED_EVALUATOR_SHA256 = p5.AUDITED_EVALUATOR_SHA256
# The full-L1 evaluator snapshot keeps the upstream CANN commit and generic
# template, but fixes iterative compilation so a compile-failed operator cannot
# be emitted again as a runnable operator after quarantine.
CANN_SOURCE_LEDGER_SHA256 = "1d50913ff2313e60471efb6cd75d2dee7d6670ac9342b5194cb64476f3c5f28f"
CANN_TEMPLATE_LEDGER_SHA256 = p5.CANN_TEMPLATE_LEDGER_SHA256
CANN_PUBLIC_LEDGER_SHA256 = "8aab69c3fa8765a2b96c334ceee79b968f899c18f39782081b73dc57f97ce1c9"
#: Externally validated identity hash of the sealed full-L1 snapshot (binds the
#: frozen commit, MANIFEST bytes, all three ledger digests, the instance set,
#: the template name and the empty Static Knowledge declaration).
EXPECTED_SNAPSHOT_HASH = "29b56d23e43bee41ba054991dd8ee060e4ed047b414c2ad9ae580eafc319f5a9"
DEFAULT_SNAPSHOT_ROOT = Path(
    "/data/evoagent/memrl-services/cann-bench-04a1e8a-l1-reference-evaluator-dupefix-v1"
)
TASK_REFERENCE_POLICY = TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1

L1_INSTANCES = (
    "exp",
    "sigmoid",
    "mish",
    "gelu",
    "swi_glu",
    "masked_scale",
    "foreach_addcdiv_scalar",
    "foreach_norm",
)

PAUSE_EXIT_CODE = 75


def trajectory_path(evidence_dir: Path, episode: Any) -> Path:
    """Return the durable, redacted Runtime trajectory path for one Episode."""
    arm_id = str(getattr(episode, "arm_id", "A"))
    epoch_index = int(getattr(episode, "epoch_index", 0))
    return evidence_dir / (
        f"trajectory-{episode.episode_index:02d}-e{epoch_index}-{arm_id}-{episode.instance_id}.ndjson"
    )


def _read_trajectory(path: Path) -> list[RuntimeEvent]:
    """Load the framework-owned safe Runtime transcript or reject corruption."""
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        # NDJSON is a JSON wire format, so validate in JSON mode to restore
        # strict Enum values from their serialized strings.
        return [RuntimeEvent.model_validate_json(json.dumps(row)) for row in rows]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise CANNBenchTaskError(f"stored Runtime trajectory is invalid: {path.name}") from exc


def persist_trajectory(path: Path, events: list[RuntimeEvent], secret: str) -> list[RuntimeEvent]:
    """Atomically extend one Episode transcript without retaining credentials.

    The outer launcher needs this on every terminal Episode and before a safe
    pause.  On resume the new Worker transcript starts at the next durable
    turn, so concatenation is the authoritative full per-Episode transcript.
    """
    prior = _read_trajectory(path) if path.exists() else []
    if not events:
        return prior
    merged = [*prior, *events]
    rows = [p3.safe_event(event, secret) for event in merged]
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)
    return merged


def persist_episode_trajectory_once(
    *,
    evidence_dir: Path,
    scheduled: Any,
    events: list[RuntimeEvent],
    secret: str,
    trajectories: dict[str, list[RuntimeEvent]],
) -> list[RuntimeEvent]:
    """Persist one invocation's Runtime batch exactly once per Episode.

    ``ExperimentRunner.after_episode`` is the terminal durability boundary.
    Callers must reuse the returned full trajectory for acceptance instead of
    appending the same Recorder batch again during launcher finalization.
    """
    episode_id = str(scheduled.episode_id)
    if episode_id in trajectories:
        raise CANNBenchTaskError(
            f"Runtime trajectory batch was persisted twice for Episode {episode_id}"
        )
    trajectory = persist_trajectory(trajectory_path(evidence_dir, scheduled), events, secret)
    trajectories[episode_id] = trajectory
    return trajectory


_CONTINUATION_ALLOWED_PROVENANCE_CHANGES = frozenset(
    {
        "evaluator_launcher_sha256",
        "framework_runtime_sha256",
        "harness_sha256",
        "interactive_validation",
        "tool_specs_sha256",
        "system_instruction_sha256",
        "worker_sha256",
        "request.request_timeout_seconds",
        "request.profile_sha256",
        "profile_sha256",
        # Owner-directed per-Episode wall-time cap change (e.g. the
        # 4h -> 5h epoch-2 continuation): both pins move together and the
        # resolved config carries the budget values, so the runner-side
        # continuation binding stays content-addressed. Budget profiles
        # live in the experiment resource registry, so the registry hash
        # and the embedder provenance (which embeds registry_sha256) move
        # as a forced consequence of the same approved edit.
        "budget_profile_id",
        "budget_profile_sha256",
        "resource_registry_sha256",
        "embedder",
        # Owner-attested evacuation from an unhealthy shared-NPU subset.  The
        # exact old/new pools are bound by the continuation manifest and the
        # value guard below requires global-pool scheduling on both sides.
        "evaluator_device_pool",
        # Exact current-epoch owner-stop cancellations may be retried only
        # when their immutable Episode IDs are bound by the continuation.
        "cancelled_recovery_episode_ids",
        # Owner-directed shared-NPU pool onboarding (standard v1.1): moving the
        # Episode-time device binding to launcher-side global-pool admission
        # and re-hashing the same host profile for the four-slot lane root are
        # resource-coordination changes, not treatment changes.  The evaluator,
        # snapshot, device pool, budget and prompts stay frozen; both keys
        # carry value-level guards below.
        "cann_host_profile",
        "evaluator_device_assignment",
        # Owner-directed same-model serving-instance migration (e.g. 18001 to
        # 18000 with identical weights): endpoint and transport extension move
        # together with the entry re-hash; model-identity fields are guarded
        # below.  Not a treatment change when attested by the owner manifest.
        "deployment",
        "deployment_entry_sha256",
        "endpoint",
    }
)


def verify_resume_provenance(
    evidence_dir: Path,
    current: dict[str, Any],
    *,
    continuation_manifest: Path | None = None,
    current_profile: OpenAiCompatibleProfile | None = None,
) -> dict[str, Any] | None:
    """Verify exact resume or an explicitly attested progress-policy continuation.

    Ordinary ``--resume`` remains byte-for-byte treatment strict.  The opt-in
    continuation path permits only the harness, Worker, versioned
    interactive-progress policy and the attested shared-NPU pool onboarding
    pins (device assignment policy plus the re-hashed same-entry host profile)
    to change.  Model, Task snapshot, Memory profile, resource bundle,
    evaluator, schedule and all other pins remain frozen. The owner-approved
    1800-to-5400 request timeout, its derived profile hash, the
    episode-binding-to-global-pool move and the host-profile re-hash are
    checked separately. The original provenance is never overwritten.
    """
    path = evidence_dir / "provenance.json"
    if not path.is_file():
        raise CANNBenchTaskError("--resume requires the original provenance.json")
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise CANNBenchTaskError("--resume provenance.json is not valid JSON") from exc
    # Git observation and the generated run id are audit metadata, not the
    # treatment.  Everything else is a model, runtime, task, memory or budget
    # binding and must agree—including pilot-only arm/epoch settings.
    ignored = {"git_head", "git_dirty", "git_state_observed", "run_id"}
    previous_pins = {key: value for key, value in previous.items() if key not in ignored}
    current_pins = {key: value for key, value in current.items() if key not in ignored}
    # Only these two request leaves can be attested; all other request fields
    # remain together under the forbidden top-level request key.
    previous_compare = dict(previous_pins)
    current_compare = dict(current_pins)
    for pins in (previous_compare, current_compare):
        request = pins.get("request")
        if isinstance(request, dict):
            pins["request"] = dict(request)
            for field in ("request_timeout_seconds", "profile_sha256"):
                if field in request:
                    pins[f"request.{field}"] = pins["request"].pop(field)
    changed = sorted(
        key
        for key in set(previous_compare) | set(current_compare)
        if previous_compare.get(key) != current_compare.get(key)
    )
    if not changed:
        if continuation_manifest is not None:
            raise CANNBenchTaskError(
                "continuation manifest is unnecessary because resume provenance is unchanged"
            )
        return None
    if continuation_manifest is None:
        raise CANNBenchTaskError(
            "--resume configuration differs from the original run: " + ", ".join(changed)
        )
    try:
        manifest = json.loads(continuation_manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise CANNBenchTaskError("resume continuation manifest is not valid JSON") from exc
    required = {
        "schema_version",
        "continuation_id",
        "reason",
        "parent_evidence_manifest_sha256",
        "parent_workspace_manifest_sha256",
        "parent_provenance_sha256",
        "allowed_provenance_changes",
        "previous_values",
        "current_values",
    }
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise CANNBenchTaskError("resume continuation manifest has an invalid schema")
    if manifest.get("schema_version") != 1:
        raise CANNBenchTaskError("unsupported resume continuation manifest schema")
    if not all(
        isinstance(manifest.get(field), str) and manifest[field]
        for field in ("continuation_id", "reason")
    ):
        raise CANNBenchTaskError("resume continuation identity and reason are required")
    for field in (
        "parent_evidence_manifest_sha256",
        "parent_workspace_manifest_sha256",
        "parent_provenance_sha256",
    ):
        value = manifest.get(field)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise CANNBenchTaskError(f"resume continuation {field} is not a sha256")
    previous_hash = p3.sha256(path.read_bytes())
    if manifest["parent_provenance_sha256"] != previous_hash:
        raise CANNBenchTaskError("resume continuation parent provenance hash differs")
    declared = manifest.get("allowed_provenance_changes")
    if not isinstance(declared, list) or any(not isinstance(item, str) for item in declared):
        raise CANNBenchTaskError("resume continuation changed-key declaration is invalid")
    if declared != changed or not set(declared).issubset(_CONTINUATION_ALLOWED_PROVENANCE_CHANGES):
        raise CANNBenchTaskError("resume continuation may change only the approved attested pins")
    expected_previous = {key: previous_compare.get(key) for key in changed}
    expected_current = {key: current_compare.get(key) for key in changed}
    if manifest.get("previous_values") != expected_previous:
        raise CANNBenchTaskError("resume continuation previous values differ from evidence")
    if manifest.get("current_values") != expected_current:
        raise CANNBenchTaskError("resume continuation current values differ from preflight")
    if "system_instruction_sha256" in changed:
        validation = current_compare.get("interactive_validation")
        if not isinstance(validation, dict) or validation.get("correctness_only") is not True:
            raise CANNBenchTaskError(
                "system prompt continuation requires explicit correctness-only mode"
            )
    timeout_key = "request.request_timeout_seconds"
    # ABC pilot persists a flat profile hash; dry-run plans use request leaves.
    # Both representations must prove the same single transport-field change.
    for profile_key in ("profile_sha256", "request.profile_sha256"):
        nested = profile_key.startswith("request.")
        if profile_key not in changed and not (nested and timeout_key in changed):
            continue
        if (
            (
                nested
                and (
                    timeout_key not in changed
                    or profile_key not in changed
                    or previous_compare.get(timeout_key) != 1800.0
                    or current_compare.get(timeout_key) != 5400.0
                )
            )
            or current_profile is None
            or current_profile.transport.request_timeout_seconds != 5400.0
            or profile_sha256(current_profile) != current_compare.get(profile_key)
        ):
            raise CANNBenchTaskError(
                "continuation requires the attested 1800-to-5400 timeout change"
            )
        parent_profile = current_profile.model_dump(mode="json")
        if "deployment" in changed:
            # Serving-instance migration: the profile hash moves only because
            # the registry endpoint and its request-body extension moved.
            # Reverting both to the parent's registry values must reproduce
            # the parent's profile hash exactly.
            previous_deployment = previous_compare.get("deployment")
            current_deployment = current_compare.get("deployment")
            if (
                not isinstance(previous_deployment, dict)
                or not isinstance(current_deployment, dict)
                or parent_profile["provider"].get("base_url") != current_deployment.get("endpoint")
                or parent_profile["provider"].get("request_body_extension")
                != current_deployment.get("request_body_extension")
            ):
                raise CANNBenchTaskError(
                    "continuation profile disagrees with the attested deployment"
                )
            parent_profile["provider"]["base_url"] = previous_deployment.get("endpoint")
            parent_profile["provider"]["request_body_extension"] = previous_deployment.get(
                "request_body_extension"
            )
            parent_profile["model"]["context_window"] = previous_deployment.get("context_length")
            if profile_sha256(
                OpenAiCompatibleProfile.model_validate(parent_profile)
            ) != previous_compare.get(profile_key):
                raise CANNBenchTaskError(
                    "continuation profile changed beyond the serving-instance migration"
                )
            continue
        parent_profile["transport"]["request_timeout_seconds"] = 1800.0
        if profile_sha256(
            OpenAiCompatibleProfile.model_validate(parent_profile)
        ) != previous_compare.get(profile_key):
            raise CANNBenchTaskError("continuation profile changed beyond request timeout")
    assignment_key = "evaluator_device_assignment"
    if assignment_key in changed and (
        previous_compare.get(assignment_key) != "idle_preferred_episode_index_modulo_v2"
        or current_compare.get(assignment_key) != "global_pool_v1"
    ):
        raise CANNBenchTaskError(
            "continuation requires the attested episode-binding to global-pool change"
        )
    device_pool_key = "evaluator_device_pool"
    if device_pool_key in changed:
        previous_pool = previous_compare.get(device_pool_key)
        current_pool = current_compare.get(device_pool_key)

        def valid_device_pool(value: object) -> bool:
            return (
                isinstance(value, list)
                and bool(value)
                and all(
                    isinstance(item, int) and not isinstance(item, bool) and item >= 0
                    for item in value
                )
                and len(value) == len(set(value))
            )

        if (
            not valid_device_pool(previous_pool)
            or not valid_device_pool(current_pool)
            or previous_pool == current_pool
            or previous_compare.get(assignment_key) != "global_pool_v1"
            or current_compare.get(assignment_key) != "global_pool_v1"
        ):
            raise CANNBenchTaskError(
                "device-pool continuation requires two distinct valid pools under global_pool_v1"
            )
    cancelled_recovery_key = "cancelled_recovery_episode_ids"
    if cancelled_recovery_key in changed:
        previous_ids = previous_compare.get(cancelled_recovery_key)
        current_ids = current_compare.get(cancelled_recovery_key)
        if previous_ids not in (None, []) or (
            not isinstance(current_ids, list)
            or not current_ids
            or current_ids != sorted(current_ids)
            or len(current_ids) != len(set(current_ids))
            or any(
                not isinstance(item, str) or re.fullmatch(r"[0-9a-f]{64}", item) is None
                for item in current_ids
            )
        ):
            raise CANNBenchTaskError(
                "cancelled recovery continuation requires new sorted exact Episode IDs"
            )
    host_profile_key = "cann_host_profile"
    if host_profile_key in changed:
        previous_entry = previous_compare.get(host_profile_key)
        current_entry = current_compare.get(host_profile_key)
        # Pool onboarding attests a re-hash of the same host profile entry
        # (e.g. the four-slot lane root move).  Only the non-hash identity
        # fields are proven identical here; the new hash values themselves are
        # bound by the owner-reviewed manifest current_values.
        rehash_only = {"entry_sha256", "registry_sha256"}
        if (
            not isinstance(previous_entry, dict)
            or not isinstance(current_entry, dict)
            or {k: v for k, v in previous_entry.items() if k not in rehash_only}
            != {k: v for k, v in current_entry.items() if k not in rehash_only}
        ):
            raise CANNBenchTaskError("continuation host profile may only re-hash the same entry")
    deployment_key = "deployment"
    if deployment_key in changed:
        previous_deployment = previous_compare.get(deployment_key)
        current_deployment = current_compare.get(deployment_key)
        # Owner-directed serving-instance migration (e.g. moving runs from a
        # saturated 18001 vLLM to the idle 18000 instance of the same
        # DeepSeek-V4.1-Flash weights).  Only the endpoint and the transport
        # request-body extension may move; every model-identity field must
        # stay byte-identical and the entry re-hash must move with it.
        identity_fields = (
            "model_id",
            "credential_id",
            "tensor_parallel_size",
            "default_max_tokens",
            "reasoning_parser",
            "tool_call_parser",
        )
        previous_context = (
            previous_deployment.get("context_length")
            if isinstance(previous_deployment, dict)
            else None
        )
        current_context = (
            current_deployment.get("context_length")
            if isinstance(current_deployment, dict)
            else None
        )
        context_corrected = previous_context != current_context
        if (
            not isinstance(previous_deployment, dict)
            or not isinstance(current_deployment, dict)
            or "deployment_entry_sha256" not in changed
            or any(
                previous_deployment.get(field) != current_deployment.get(field)
                for field in identity_fields
            )
        ):
            raise CANNBenchTaskError(
                "continuation requires the attested same-model serving-instance migration"
            )
        if context_corrected and (
            previous_deployment.get("endpoint") != current_deployment.get("endpoint")
            or not isinstance(previous_context, int)
            or isinstance(previous_context, bool)
            or not isinstance(current_context, int)
            or isinstance(current_context, bool)
            or current_context <= 0
            or current_context >= previous_context
            or current_profile is None
            or current_profile.model.context_window != current_context
        ):
            raise CANNBenchTaskError(
                "continuation context correction must decrease the served limit for the "
                "same endpoint and match the active model profile"
            )
        # The top-level endpoint pin mirrors deployment.endpoint and must move
        # in lockstep with it.
        if "endpoint" in changed and (
            previous_compare.get("endpoint") != previous_deployment.get("endpoint")
            or current_compare.get("endpoint") != current_deployment.get("endpoint")
        ):
            raise CANNBenchTaskError(
                "continuation endpoint must mirror the attested deployment endpoint"
            )
    # The effective treatment inherits the parent's audit-only identity fields
    # (notably ``run_id`` and observed Git state) and overlays only the current
    # treatment pins.  ``run_preflight`` intentionally creates a fresh random
    # run id, so hashing ``current`` directly would make an otherwise identical
    # continuation impossible to restart after its binding was committed.
    effective = {**previous, **current_pins}
    return {
        **manifest,
        "parent_provenance_path": str(path),
        "effective_provenance_sha256": p3.sha256(
            json.dumps(effective, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
        "effective_provenance": effective,
    }


def snapshot_instance_ids(
    snapshot_root: Path, legacy_instances: tuple[str, ...] | None = None
) -> tuple[str, ...]:
    """Return the complete ordered instance catalog bound by a snapshot."""
    manifest = json.loads((snapshot_root / "MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("task_catalog") is None:
        return legacy_instances or L1_INSTANCES
    return tuple(task.instance_id for task in _manifest_task_catalog(manifest, ()))


def parse_instances(raw: str | None, declared: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Parse ``--instances`` into an ordered nonempty catalog subset.

    The value is a comma-separated list of unique L1 instance ids that must
    follow the declared canonical order (a subsequence of ``L1_INSTANCES``).
    ``None`` (the CLI default) selects all eight. Duplicates, unknown ids,
    empty entries and out-of-order lists are rejected. The sealed snapshot
    itself always pins all eight instances; this only narrows the schedule.
    """
    declared = declared or L1_INSTANCES
    if raw is None:
        return declared
    parts = tuple(raw.split(","))
    if any(not part for part in parts):
        raise ValueError("--instances entries must be nonempty (got an empty entry)")
    if len(set(parts)) != len(parts):
        raise ValueError("--instances entries must be unique")
    unknown = [part for part in parts if part not in declared]
    if unknown:
        raise ValueError(
            f"--instances contains unknown Task instances: {unknown} (declared: {list(declared)})"
        )
    if tuple(instance for instance in declared if instance in set(parts)) != parts:
        raise ValueError("--instances must follow the snapshot Task catalog order")
    return tuple(parts)


DEVICE_AUTO = "auto"
DEFAULT_DEVICE_POOL = tuple(range(8))
DEFAULT_EVALUATOR_QUEUE_DB = Path("/data/evoagent/memrl-services/cann-evaluator-queue.sqlite")


def evaluator_queue_db_path() -> Path:
    """Host-local evaluator queue DB; overridable for isolated smokes."""
    return Path(os.environ.get("MEMRL_CANN_EVALUATOR_QUEUE_DB", str(DEFAULT_EVALUATOR_QUEUE_DB)))


def _open_queue_readonly(queue_db: Path) -> sqlite3.Connection | None:
    if not queue_db.is_file():
        return None
    try:
        return sqlite3.connect(f"file:{queue_db}?mode=ro", uri=True)
    except sqlite3.Error:
        return None


def device_job_loads(
    devices: Iterable[int] = DEFAULT_DEVICE_POOL, queue_db: Path | None = None
) -> dict[int, dict[str, int]]:
    """Running/queued evaluator jobs per device; zeros when no queue exists."""
    loads = {int(device): {"running": 0, "queued": 0} for device in devices}
    connection = _open_queue_readonly(queue_db or evaluator_queue_db_path())
    try:
        if connection is not None:
            rows = connection.execute(
                "SELECT state, device_id, COUNT(*) FROM evaluator_jobs "
                "WHERE state IN ('running', 'queued') GROUP BY state, device_id"
            ).fetchall()
            for state, device, count in rows:
                if int(device) in loads:
                    loads[int(device)][str(state)] = int(count)
    except sqlite3.Error:
        pass
    finally:
        if connection is not None:
            connection.close()
    return loads


def resolve_device_id(
    spec: str, *, pool: Iterable[int] = DEFAULT_DEVICE_POOL, queue_db: Path | None = None
) -> int:
    """Pin an explicit device or pick the least-loaded pool device with ``auto``.

    Auto order: fewest running jobs, then fewest queued, then lowest device id.
    The queue only records active evaluation jobs, so ``auto`` is an
    admission-time hint recorded in provenance, never a reservation.
    """
    if spec != DEVICE_AUTO:
        try:
            device = int(spec)
        except ValueError as exc:
            raise SystemExit(
                f"--device-id must be a non-negative integer or 'auto', got {spec!r}"
            ) from exc
        if device < 0:
            raise SystemExit("--device-id must be a non-negative integer or 'auto'")
        return device
    loads = device_job_loads(pool, queue_db)
    return min(
        loads, key=lambda device: (loads[device]["running"], loads[device]["queued"], device)
    )


def device_occupancy_notes(device_id: int, queue_db: Path | None = None) -> list[str]:
    """Advisory notes when the pinned device already has active evaluator jobs.

    Long-lived shards are idle between evaluations, so an empty result never
    proves a device is unowned; this only catches jobs active at launch time.
    """
    connection = _open_queue_readonly(queue_db or evaluator_queue_db_path())
    try:
        if connection is None:
            return []
        rows = connection.execute(
            "SELECT request_id, mode, state FROM evaluator_jobs "
            "WHERE device_id = ? AND state IN ('running', 'queued') ORDER BY job_id LIMIT 4",
            (device_id,),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        if connection is not None:
            connection.close()
    return [
        f"NPU {device_id} already has a {state} {mode} evaluator job (request {request_id})"
        for request_id, mode, state in rows
    ]


SANDBOX_SCRIPT = p5.SANDBOX_SCRIPT
EVALUATOR_SCRIPT = p5.EVALUATOR_SCRIPT

RUNTIME_PLUGIN_ID = p5.RUNTIME_PLUGIN_ID
RUNTIME_VERSION = p5.RUNTIME_VERSION

DEFAULT_BUDGET_PROFILE_ID = "full_l1_calibration_v1"
_DEFAULT_RESOLVED_BUDGET = resolve_budget_profile(
    p3._DEFAULT_LOADED_REGISTRY, DEFAULT_BUDGET_PROFILE_ID
)
ENGINE_BUDGET = _DEFAULT_RESOLVED_BUDGET.values
BUDGET_DECLARATION = "calibration budget per Episode; not a formal budget"

SYSTEM_INSTRUCTION = (
    "Full-L1 CANN Arm-A baseline. Implement the requested CANN operator "
    "using only the declared neutral tools, aiming for a correct and performant "
    "implementation. Never access external resources or paths outside the Fresh "
    "workspace."
)

SCOPE_NONCLAIMS = {
    "scope": (
        "Full-L1 baseline: one full ExperimentRunner schedule over the "
        "--instances subset (default: all eight L1 instances), Arm A, "
        "epoch/replicate 1, through the real Qwen3.6-27B Runtime with the "
        "pinned evaluator/NPU via the normal environment.evaluate path. The "
        "sealed snapshot always pins all eight instances."
    ),
    "nonclaims": [
        "no Memory benefit or Learning claim",
        "no CANN operator correctness or performance claim; per-task results are mechanism-neutral",
        "no formal budget claim; the Engine budget is a calibration bound only",
        "no multi-epoch/replicate/model coverage beyond this recorded run",
    ],
    "evaluator": "invoked exactly once per scheduled Episode via environment.evaluate",
}


def l1_profile(
    credential_id: str,
    *,
    thinking: bool,
    max_tokens: int,
    endpoint: str = ENDPOINT,
    deployment_id: str | None = None,
    compaction: str = "auto",
    compaction_reserve_tokens: int = 49152,
    compaction_keep_recent_tokens: int = 20000,
    max_compactions_per_episode: int | None = 2,
) -> OpenAiCompatibleProfile:
    """OpenAI-compatible profile for the selected registered deployment."""
    deployment_id = deployment_id or p3.validate_endpoint(endpoint)
    suffix = "" if deployment_id == p3.DEFAULT_DEPLOYMENT_ID else f"-{deployment_id}"
    base = p3.canonical_profile(
        credential_id,
        thinking=thinking,
        timeout_seconds=REQUEST_TIMEOUT_SECONDS,
        max_retries=10,
        endpoint=endpoint,
        deployment_id=deployment_id,
    ).model_dump(mode="json")
    if str(base["model"]["id"]) == MODEL:
        base["profile_id"] = f"l1-real-qwen36-27b-{'on' if thinking else 'off'}{suffix}"
    else:
        model_slug = str(base["model"]["id"]).lower().replace("_", "-").replace("/", "-")
        base["profile_id"] = f"l1-{model_slug}-{'on' if thinking else 'off'}"
    base["model"]["max_tokens"] = max_tokens
    base["session"].update(
        {
            "compaction": compaction,
            "compaction_reserve_tokens": compaction_reserve_tokens,
            "compaction_keep_recent_tokens": compaction_keep_recent_tokens,
            "max_compactions_per_episode": max_compactions_per_episode,
        }
    )
    return OpenAiCompatibleProfile.model_validate(base)


def profile_sha256(profile: OpenAiCompatibleProfile) -> str:
    return p5.profile_sha256(profile)


def engine_budget() -> Budget:
    return Budget.model_validate(dict(ENGINE_BUDGET))


def resolve_budget_arguments(args: argparse.Namespace) -> None:
    budget = resolve_budget_profile(
        args.loaded_resource_registry,
        args.budget_profile,
    )
    args.resolved_budget_profile = budget
    args.engine_budget = budget.values


def selected_budget_values(args: argparse.Namespace) -> dict[str, int | float | None]:
    return dict(getattr(args, "engine_budget", ENGINE_BUDGET))


def selected_budget_declaration(args: argparse.Namespace) -> str:
    """Describe finite calibration versus explicitly audited uncapped values."""
    values = selected_budget_values(args)
    if values and all(value is None for value in values.values()):
        return "audited but uncapped per Episode; all five Registry budget values are null"
    if (
        values
        and values.get("max_wall_time_seconds") is not None
        and all(
            values[key] is None
            for key in (
                "max_agent_turns",
                "max_input_tokens",
                "max_output_tokens",
                "max_tool_calls",
            )
        )
    ):
        return (
            "audited per-Episode agent wall-time cap; the canonical ledger "
            "charge excludes persisted evaluator queue wait and the remaining "
            "four Registry budget values are null"
        )
    return BUDGET_DECLARATION


def selected_budget_provenance(args: argparse.Namespace) -> dict[str, str]:
    resolved = getattr(args, "resolved_budget_profile", _DEFAULT_RESOLVED_BUDGET)
    return {
        "budget_profile_id": resolved.budget_profile_id,
        "budget_profile_sha256": resolved.entry_sha256,
    }


def resolve_static_knowledge(args: argparse.Namespace) -> tuple[Path, Any | None]:
    """Resolve the optional independent profile; legacy empty roots stay unchanged."""
    profile = getattr(args, "static_knowledge_profile", None)
    if profile is None:
        return args.static_knowledge_root, None
    return resolve_filesystem_profile(profile)


def build_config(
    args: argparse.Namespace, sandbox: Path, sandbox_hash: str, evaluator_hash: str
) -> CANNBenchConfig:
    """Real pinned full-L1 CANNBenchConfig; build/evaluator limits match P5."""
    preflight = (
        "set +u; "
        "source /data/cann_bench/ascend/cann-9.0.0/set_env.sh >/dev/null; "
        "source /data/evoagent/venvs/cann-bench-dev/bin/activate; "
        'python -c "import torch,torch_npu; assert torch.npu.is_available()"; '
        "npu-smi info"
    )
    knowledge_root, knowledge_snapshot = resolve_static_knowledge(args)
    snapshot_instances = tuple(getattr(args, "snapshot_instances", L1_INSTANCES))
    return CANNBenchConfig(
        snapshot_root=args.snapshot_root,
        workspace_root=args.workspace_root,
        static_knowledge_root=knowledge_root,
        static_knowledge_snapshot=knowledge_snapshot,
        task_reference_policy=TASK_REFERENCE_POLICY,
        instances=list(snapshot_instances),
        expected_source_ledger_sha256=_sha256_file(args.snapshot_root / "SOURCE.SHA256SUMS"),
        expected_public_ledger_sha256=_sha256_file(args.snapshot_root / "PUBLIC_TASKS.SHA256SUMS"),
        expected_template_ledger_sha256=_sha256_file(args.snapshot_root / "TEMPLATES.SHA256SUMS"),
        build_command=[str(sandbox), "{submission}"],
        build_sandbox_sha256=sandbox_hash,
        evaluation_command=[
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task_path}",
            str(args.device_id),
            "performance",
        ],
        interactive_correctness_command=[
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task_path}",
            str(args.device_id),
            "correctness",
        ],
        interactive_performance_command=[
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task_path}",
            str(args.device_id),
            "performance",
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
        max_correctness_calls=None,
        max_performance_calls=None,
        require_submit=False,
    )


def _public_case_count(cases_yaml: Path) -> int:
    """Compatibility wrapper around the Task's canonical case-count parser."""
    return _task_public_case_count(cases_yaml)


def public_case_counts(config: CANNBenchConfig) -> dict[str, int]:
    """Per-instance public case counts from the verified frozen snapshot."""
    counts: dict[str, int] = {}
    manifest = json.loads((config.snapshot_root / "MANIFEST.json").read_text(encoding="utf-8"))
    tasks = {task.instance_id: task for task in _manifest_task_catalog(manifest, config.instances)}
    for instance in config.instances:
        counts[instance] = _public_case_count(
            config.snapshot_root / tasks[instance].public_task / "cases.yaml"
        )
    return counts


def golden_visibility_hashes(config: CANNBenchConfig) -> tuple[list[str], list[str]]:
    """Return forbidden private Golden hashes and explicitly public references.

    ``reference.py`` is an exact, declared copy of each L1 PyTorch semantic
    reference. Its bytes must be allowed in Agent-visible evidence. Any other
    ``golden.py`` bytes in the frozen source tree remain private and are still
    rejected by the recursive evidence scanner.
    """
    manifest = json.loads((config.snapshot_root / "MANIFEST.json").read_text(encoding="utf-8"))
    tasks = {task.instance_id: task for task in _manifest_task_catalog(manifest, config.instances)}
    visible_hashes = sorted(
        _sha256_file(config.snapshot_root / tasks[instance].public_task / "reference.py")
        for instance in config.instances
    )
    if len(visible_hashes) != len(config.instances):
        raise CANNBenchTaskError("visible task reference set is incomplete")
    all_golden_hashes = {
        _sha256_file(path)
        for path in (config.snapshot_root / "source").rglob("*")
        if path.is_file() and path.name == "golden.py"
    }
    if not all_golden_hashes:
        raise ValueError("Frozen source contains no Torch Golden references")
    forbidden_hashes = sorted(all_golden_hashes - set(visible_hashes))
    return forbidden_hashes, visible_hashes


@dataclass
class Preflight:
    provenance: dict[str, Any]
    suite: CANNBenchSuite
    config: CANNBenchConfig
    snapshot_hash: str
    instances: list[Any]
    golden_hashes: list[str]
    public_case_counts: dict[str, int]
    run_id: str
    profile: OpenAiCompatibleProfile
    tool_specs: list[dict[str, Any]]


def observed_git_provenance() -> dict[str, str | bool | None]:
    """Record Git state when available; packaging without .git never blocks a run."""
    try:
        head, dirty = p5._git_state()
    except ValueError:
        return {"git_state_observed": False, "git_head": None, "git_dirty": None}
    return {"git_state_observed": True, "git_head": head, "git_dirty": bool(dirty)}


def run_preflight(args: argparse.Namespace) -> Preflight:
    """Offline-capable pin verification shared by --dry-run and real mode."""
    worker = p4._resolve_regular_file(args.worker, "worker")
    lock = p4._resolve_regular_file(args.package_lock, "package-lock")
    pi_versions = p3.pinned_pi_versions(lock)
    sandbox = p4._resolve_regular_file(args.sandbox_build, "sandbox-build launcher")
    evaluator = p4._resolve_regular_file(args.evaluator_launcher, "evaluator launcher")
    sandbox_hash = _sha256_file(sandbox)
    evaluator_hash = _sha256_file(evaluator)
    config = build_config(args, sandbox, sandbox_hash, evaluator_hash)
    suite = CANNBenchSuite()
    snapshot = suite.snapshot(config.model_dump(mode="json"))
    expected_snapshot_hash = getattr(args, "expected_snapshot_hash", None)
    if expected_snapshot_hash is None and args.snapshot_root == DEFAULT_SNAPSHOT_ROOT:
        expected_snapshot_hash = EXPECTED_SNAPSHOT_HASH
    if expected_snapshot_hash is not None and snapshot.snapshot_hash != expected_snapshot_hash:
        raise CANNBenchTaskError("snapshot hash differs from the declared expected snapshot pin")
    expected_snapshot_hash = snapshot.snapshot_hash
    instances = list(suite.list_instances(snapshot))
    snapshot_instances = tuple(getattr(args, "snapshot_instances", L1_INSTANCES))
    if [str(instance.instance_id) for instance in instances] != list(snapshot_instances):
        raise CANNBenchTaskError("snapshot instance order differs from its frozen Task catalog")
    if not set(args.instances) <= {str(instance.instance_id) for instance in instances}:
        raise CANNBenchTaskError("--instances must be a subset of the snapshot instances")
    # Declared PyTorch references are public Task resources. Other Golden bytes
    # remain forbidden, while the current interactive Tool surface stays pinned.
    golden_hashes, visible_reference_hashes = golden_visibility_hashes(config)
    expected_tools = resolved_cann_tools(config)
    # The resolved neutral tool schemas must be identical for every instance.
    specs = p5.cann_tool_specs(suite, instances[0], expected_tools=expected_tools)
    for instance in instances[1:]:
        if p5.cann_tool_specs(suite, instance, expected_tools=expected_tools) != specs:
            raise CANNBenchTaskError("CANN tool surface differs across L1 instances")
    case_counts = public_case_counts(config)
    scheduled_case_counts = {instance: case_counts[instance] for instance in args.instances}
    run_id = f"l1-{secrets.token_hex(8)}"
    profile = l1_profile(
        args.credential_id,
        thinking=args.thinking,
        max_tokens=args.max_tokens,
        endpoint=args.endpoint,
        deployment_id=args.deployment.deployment_id,
        compaction=args.compaction,
        compaction_reserve_tokens=args.compaction_reserve_tokens,
        compaction_keep_recent_tokens=args.compaction_keep_recent_tokens,
        max_compactions_per_episode=args.max_compactions_per_episode,
    )
    provenance = {
        **observed_git_provenance(),
        **p3.deployment_provenance(args.deployment),
        "model": profile.model.id,
        "seed": args.seed,
        "per_response_max_tokens": args.max_tokens,
        "thinking_enabled": args.thinking,
        "compaction": profile.session.model_dump(mode="json"),
        "device_id": args.device_id,
        "device_id_selection": getattr(args, "device_id_selection", "manual"),
        "device_occupancy_warnings": list(getattr(args, "device_occupancy_notes", [])),
        "run_id": run_id,
        "worker_sha256": p3.sha256(worker.read_bytes()),
        "package_lock_sha256": p3.sha256(lock.read_bytes()),
        "harness_sha256": p3.sha256(Path(__file__).resolve().read_bytes()),
        "sandbox_build_sha256": sandbox_hash,
        "evaluator_launcher_sha256": evaluator_hash,
        "pi_versions": pi_versions,
        "profile_sha256": profile_sha256(profile),
        "tool_specs_sha256": p5.tool_specs_sha256(specs),
        "system_instruction_sha256": p3.sha256(SYSTEM_INSTRUCTION.encode("utf-8")),
        "snapshot_hash": snapshot.snapshot_hash,
        "expected_snapshot_hash": expected_snapshot_hash,
        "task_reference_policy": TASK_REFERENCE_POLICY,
        "frozen_commit": FROZEN_COMMIT,
        "instances": list(args.instances),
        "snapshot_instances": list(snapshot_instances),
        "public_case_counts": scheduled_case_counts,
        "budget_declaration": BUDGET_DECLARATION,
        **selected_budget_provenance(args),
        "ledger_digests": {
            "source": config.expected_source_ledger_sha256,
            "public_tasks": config.expected_public_ledger_sha256,
            "templates": config.expected_template_ledger_sha256,
        },
        "static_knowledge": (
            "empty"
            if config.static_knowledge_snapshot is None
            else filesystem_static_knowledge_factor(config.static_knowledge_snapshot)
        ),
        "golden_hash_count": len(golden_hashes),
        "visible_reference_hash_count": len(visible_reference_hashes),
    }
    return Preflight(
        provenance=provenance,
        suite=suite,
        config=config,
        snapshot_hash=snapshot.snapshot_hash,
        instances=instances,
        golden_hashes=golden_hashes,
        public_case_counts=scheduled_case_counts,
        run_id=run_id,
        profile=profile,
        tool_specs=specs,
    )


def resolved_experiment(
    args: argparse.Namespace, preflight: Preflight
) -> tuple[Any, dict[str, Any]]:
    """Resolved experiment: scheduled L1 subset, Arm A, epoch/replicate 1."""
    base: dict[str, Any] = {
        "model": {
            "provider": preflight.profile.provider.id,
            "id": preflight.profile.model.id,
        },
        "runtime": {
            "plugin_id": RUNTIME_PLUGIN_ID,
            "version": RUNTIME_VERSION,
            "pi_version": "0.83.0",
            "api": "openai-completions",
            "session_policy": {"fresh_session": True, "raw_transport_logging": True},
            "profile_sha256": profile_sha256(preflight.profile),
        },
        "task": {
            "suite_id": "cann_bench",
            "snapshot_hash": preflight.snapshot_hash,
            "task_reference_policy": TASK_REFERENCE_POLICY,
        },
        "static_knowledge": filesystem_static_knowledge_factor(
            getattr(getattr(preflight, "config", None), "static_knowledge_snapshot", None)
        ),
        "tools": {"schema_hash": p5.tool_specs_sha256(preflight.tool_specs)},
        "prompt": {"template_hash": p3.sha256(SYSTEM_INSTRUCTION.encode("utf-8"))},
        "budget": selected_budget_values(args),
        "memory": {"profile_id": PROFILE_A_ID},
    }
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id=args.experiment_id,
            seed=args.seed,
            epochs=1,
            replicates=1,
            instance_ids=list(args.instances),
            base_config=base,
            arms=[ArmSpec(arm_id="A")],
            allowed_arm_differences=[],
        )
    )
    schedule = (
        f"{len(args.instances)} L1 instances x arm A x epoch 1 x replicate 1 "
        f"(interleaved schedule; exactly {len(args.instances)} Episodes in one Run)"
    )
    evidence = {
        "resolved": resolved.model_dump(mode="json"),
        "profile_sha256": profile_sha256(preflight.profile),
        "tool_specs_sha256": p5.tool_specs_sha256(preflight.tool_specs),
        "tool_specs": preflight.tool_specs,
        "system_instruction_sha256": base["prompt"]["template_hash"],
        "engine_budget": selected_budget_values(args),
        **selected_budget_provenance(args),
        "budget_declaration": BUDGET_DECLARATION,
        "schedule": schedule,
    }
    return resolved, evidence


def episode_build_succeeded(events: list[RuntimeEvent]) -> bool:
    """Record-only build signal; a missing/failed build never rejects the baseline."""
    return not p5.verify_build_success(events)


def terminal_episode_failures(
    status: EpisodeStatus,
    reward: float | None,
    *,
    reward_mapper: RewardMapper | None = None,
    outcome: Any | None = None,
) -> list[str]:
    """Terminal predicate: only complete(+1) or effective_failure(-1) is acceptable.

    With ``reward_mapper`` + ``outcome`` the check generalizes to "the
    recorded reward equals the mapper's pure mapping of the outcome" (used
    by the ABC pilot under ``terminal_reward_v2``, where a successful
    Episode's reward is the shaped operator_score mapping, not exactly +1).
    Without them the historical binary +/-1 predicate applies unchanged.
    """
    failures: list[str] = []
    if status not in (EpisodeStatus.COMPLETE, EpisodeStatus.EFFECTIVE_FAILURE):
        failures.append(
            f"terminal status {status.value!r} rejects the baseline "
            "(only complete +1 or effective_failure -1 is acceptable)"
        )
        return failures
    if reward_mapper is not None and outcome is not None:
        expected = reward_mapper.reward(outcome)
        if reward != expected:
            failures.append(
                f"terminal reward {reward!r} does not match the "
                f"{reward_mapper.component_id} mapping {expected!r}"
            )
        return failures
    expected_reward = 1.0 if status is EpisodeStatus.COMPLETE else -1.0
    if reward != expected_reward:
        failures.append(f"terminal reward is not exactly {expected_reward:+.0f}")
    return failures


def _payload_digests(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [digest for child in value.values() for digest in _payload_digests(child)]
    if isinstance(value, list):
        return [digest for child in value for digest in _payload_digests(child)]
    if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
        return [value]
    return []


def verify_evaluator_report(
    report: dict[str, Any], outcome: Any, *, expected_cases: int, instance_id: str
) -> list[str]:
    """Unique cases; counts match the public cases.yaml count and the outcome."""
    failures: list[str] = []
    total = int(report.get("total_cases", -1))
    passed = int(report.get("passed_cases", -1))
    failed = int(report.get("failed_cases", -1))
    metrics = outcome.task_metrics
    # A model can fail to expose/register the requested operator. The trusted
    # evaluator then returns an honest empty report (0 operators / 0 cases);
    # that is an effective Agent failure, not an evaluator-integrity failure.
    no_operator_report = (
        total == 0
        and passed == 0
        and failed == 0
        and int(report.get("total_operators", -1)) == 0
        and report.get("operators") == []
    )
    if no_operator_report:
        expected_metrics = {
            "total_cases": float(expected_cases),
            "passed_cases": 0.0,
            "failed_cases": float(expected_cases),
            "case_pass_rate": 0.0,
            "evaluator_reported_total_cases": 0.0,
            "case_execution_observed": 0.0,
            "target_operator_exposed": 0.0,
        }
        if any(metrics.get(key) != value for key, value in expected_metrics.items()):
            failures.append(
                f"{instance_id}: empty evaluator report was not normalized to 0/"
                f"{expected_cases} with no-execution markers"
            )
        if outcome.task_status is not TaskStatus.FAIL:
            failures.append(f"{instance_id}: empty evaluator report did not produce a task failure")
        if outcome.failure_class is not FailureClass.EFFECTIVE_FAILURE:
            failures.append(
                f"{instance_id}: empty evaluator report did not produce an effective failure"
            )
        if outcome.per_case_results:
            failures.append(f"{instance_id}: empty evaluator report produced outcome case rows")
        return failures
    if total != expected_cases:
        failures.append(
            f"{instance_id}: evaluator report total_cases {total} differs from the "
            f"public cases.yaml count {expected_cases}"
        )
    if passed < 0 or failed < 0 or passed + failed != total:
        failures.append(f"{instance_id}: evaluator report counts do not sum to total_cases")
    case_ids: list[str] = []
    operators = report.get("operators", [])
    if not isinstance(operators, list):
        failures.append(f"{instance_id}: evaluator operators list is malformed")
        operators = []
    for operator in operators:
        if not isinstance(operator, dict):
            failures.append(f"{instance_id}: evaluator operator record is malformed")
            continue
        for case in operator.get("cases", []):
            if isinstance(case, dict) and case.get("case_id") is not None:
                case_ids.append(str(case["case_id"]))
    if len(case_ids) != expected_cases or len(set(case_ids)) != expected_cases:
        failures.append(
            f"{instance_id}: evaluator report does not carry exactly {expected_cases} unique cases"
        )
    outcome_cases = [str(case.case_id) for case in outcome.per_case_results]
    if sorted(outcome_cases) != sorted(case_ids):
        failures.append(f"{instance_id}: engine outcome case ids differ from the evaluator report")
    if (
        int(metrics.get("total_cases", -1)) != total
        or int(metrics.get("passed_cases", -1)) != passed
        or int(metrics.get("failed_cases", -1)) != failed
    ):
        failures.append(
            f"{instance_id}: engine outcome metrics differ from the evaluator report counts"
        )
    expected_status = TaskStatus.PASS if passed == total and failed == 0 else TaskStatus.FAIL
    if outcome.task_status is not expected_status:
        failures.append(
            f"{instance_id}: engine outcome task status does not match the evaluator report"
        )
    expected_class = (
        FailureClass.SUCCESS
        if expected_status is TaskStatus.PASS
        else FailureClass.EFFECTIVE_FAILURE
    )
    if outcome.failure_class is not expected_class:
        failures.append(
            f"{instance_id}: engine outcome failure class does not match the evaluator report"
        )
    return failures


# ---------------------------------------------------------------------------
# Acceptance verification (pure functions over run artifacts; offline-testable)
# ---------------------------------------------------------------------------


def verify_acceptance(
    *,
    result: ExperimentResult,
    schedule: list[ScheduledEpisode],
    trajectories: dict[str, list[RuntimeEvent]],
    profile: OpenAiCompatibleProfile,
    max_tokens: int,
    expected_specs: list[dict[str, Any]],
    public_case_counts: dict[str, int],
    store_path: Path,
    artifact_path: Path,
    first_body_forbidden: set[bytes] | None = None,
    require_npu_raws: bool = True,
) -> dict[str, Any]:
    """Fail-closed full-L1 mechanism acceptance over the preserved Engine evidence.

    ``task_passed`` is reported separately per task from
    ``mechanism_accepted``: an evaluator effective failure (reward -1) can
    still be mechanism-accepted, while invalid_log/infra/budget/cancel/plugin
    statuses reject the baseline outright. Correctness and successful builds
    are never required; build successes are recorded only.
    """
    failures: list[str] = []
    task_passed: dict[str, bool] = {}
    build_succeeded: dict[str, bool] = {}
    per_episode: dict[str, dict[str, Any]] = {}
    if len(result.runs) != 1:
        raise CANNBenchTaskError("expected exactly one Run summary")
    summary = result.runs[0]
    if summary.arm_id != "A" or summary.replicate_index != 0:
        failures.append("run summary is not Arm A replicate 0")
    episode_ids = [episode.episode_id for episode in schedule]
    instance_by_episode = {episode.episode_id: str(episode.instance_id) for episode in schedule}
    if len(set(episode_ids)) != len(schedule):
        failures.append("schedule episode ids are not unique")
    if sorted(result.scheduled_episode_ids) != sorted(episode_ids):
        failures.append("result scheduled episode ids differ from the schedule")
    if len(summary.episode_results) != len(schedule):
        failures.append(f"expected exactly {len(schedule)} Episode results")
    results_by_id = {episode.episode_id: episode for episode in summary.episode_results}
    if set(results_by_id) != set(episode_ids):
        failures.append("episode result ids differ from the schedule")

    for episode_id in episode_ids:
        instance = instance_by_episode[episode_id]
        episode = results_by_id.get(episode_id)
        if episode is None:
            task_passed[instance] = False
            continue
        failures += [
            f"{instance}: {failure}"
            for failure in terminal_episode_failures(episode.status, episode.reward)
        ]
        per_episode[episode_id] = {
            "instance": instance,
            "terminal_status": episode.status.value,
            "reward": episode.reward,
        }
        outcome = episode.outcome
        if outcome is None:
            failures.append(f"{instance}: terminal Episode carries no outcome")
            task_passed[instance] = False
        else:
            task_passed[instance] = outcome.task_status is TaskStatus.PASS
            if (
                outcome.task_status is TaskStatus.PASS
                and episode.status is not EpisodeStatus.COMPLETE
            ):
                failures.append(f"{instance}: pass outcome without complete status")
            if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR or episode.status in (
                EpisodeStatus.INFRA_ERROR,
                EpisodeStatus.BUDGET_EXHAUSTED,
                EpisodeStatus.INVALID_LOG,
                EpisodeStatus.INVALID_PLUGIN,
                EpisodeStatus.CANCELLED,
            ):
                failures.append(
                    f"{instance}: infra/budget/cancel/plugin/invalid outcomes reject the baseline"
                )

    # Aggregate metrics must be the exact suite aggregation over the outcomes.
    outcomes = [
        episode.outcome for episode in summary.episode_results if episode.outcome is not None
    ]
    metrics = summary.aggregate_metrics
    if outcomes:
        expected_pass_rate = sum(
            outcome.task_status is TaskStatus.PASS for outcome in outcomes
        ) / len(outcomes)
        cases = [case for outcome in outcomes for case in outcome.per_case_results]
        expected_case_rate = (
            sum(case.status is TaskStatus.PASS for case in cases) / len(cases) if cases else 0.0
        )
        if (
            metrics.get("pass_rate") != expected_pass_rate
            or metrics.get("case_pass_rate") != expected_case_rate
        ):
            failures.append("aggregate metrics differ from the episode outcomes")
    elif len(summary.episode_results) == len(schedule):
        failures.append("no Episode carries an outcome; aggregate metrics are vacuous")

    report_digests: dict[str, str] = {}
    store_artifacts = FilesystemArtifactStore(artifact_path)
    store = SQLiteEventStore(store_path)
    try:
        report = validate_store(store)
        if not report.ok:
            failures.append(f"store replay validation failed: {report.issues}")
        projection = store.read_projection_snapshot()
        if len(projection.checkpoints) != len(schedule):
            failures.append(f"expected exactly {len(schedule)} checkpoints")
        for checkpoint in projection.checkpoints.values():
            if not verify_export_checksums(checkpoint.export_path):
                failures.append("checkpoint export checksum verification failed")
        # Arm A: no memory rows and no utilities anywhere in the run store.
        if projection.memory_entries or projection.utilities:
            failures.append("Arm A store contains memory entries or utilities")

        # CAS reference completeness: every artifact hash referenced anywhere
        # in a committed event payload (nested values included) must resolve in
        # the registry and the CAS with matching hash and size.
        schema_counts: dict[str, int] = {}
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
        required = dict(p5.REQUIRED_TASK_SCHEMAS)
        if not require_npu_raws:
            required.pop("cann_npu_preflight_json/v1")
            required.pop("cann_npu_postflight_json/v1")
        for schema, minimum in {**required, **p5.REQUIRED_ENGINE_SCHEMAS}.items():
            if schema_counts.get(schema, 0) < minimum:
                failures.append(f"required artifact schema missing: {schema}")

        for schema in p5.TAR_SCHEMAS:
            for digest in sorted(referenced):
                ref = store.get_artifact_ref(digest)
                if ref is not None and ref.artifact_schema == schema:
                    failures += p5._tar_member_failures(store_artifacts.get(digest), schema)

        # Per-Episode store, evaluator-report and wire verification.
        for episode_id in episode_ids:
            instance = instance_by_episode[episode_id]
            episode = results_by_id.get(episode_id)
            outcome = episode.outcome if episode is not None else None
            by_type: dict[EventType, list[Any]] = {}
            for envelope in store.iter_episode_events(episode_id):
                by_type.setdefault(envelope.event_type, []).append(envelope.event)

            completeness = by_type.get(EventType.LOG_COMPLETENESS_VALIDATED, [])
            if len(completeness) != 1 or completeness[0].payload.get("ok") is not True:
                failures.append(
                    f"{instance}: expected exactly one LOG_COMPLETENESS_VALIDATED(ok=true)"
                )
            if (
                len(by_type.get(EventType.EVALUATION_STARTED, [])) != 1
                or len(by_type.get(EventType.EVALUATION_COMPLETED, [])) != 1
            ):
                failures.append(f"{instance}: expected exactly one evaluation start and completion")
            rendered = by_type.get(EventType.MEMORY_CONTEXT_RENDERED, [])
            if len(rendered) != 1:
                failures.append(f"{instance}: expected exactly one memory-context rendering")
            else:
                record = rendered[0].payload.get("record", rendered[0].payload)
                if isinstance(record, dict) and (
                    record.get("memory_ids") or record.get("token_count")
                ):
                    failures.append(f"{instance}: Arm A memory context is not empty (ids/tokens)")
            for event_type, key in (
                (EventType.CREDITS_ASSIGNED, "credits"),
                (EventType.ORGANIZATION_PLANNED, "commands"),
            ):
                for event in by_type.get(event_type, []):
                    if event.payload.get(key):
                        failures.append(
                            f"{instance}: Arm A emitted a learning mutation event: "
                            f"{event_type.value}"
                        )
            for event_type in (EventType.UTILITIES_UPDATED, EventType.MEMORIES_COMMITTED):
                if by_type.get(event_type):
                    failures.append(
                        f"{instance}: Arm A emitted a learning mutation event: {event_type.value}"
                    )

            # Exactly one evaluator report per task, unique across Episodes,
            # matching both the public cases.yaml count and the outcome.
            episode_digests: set[str] = set()
            for events in by_type.values():
                for event in events:
                    episode_digests.update(_payload_digests(event.payload))
            reports = [
                digest
                for digest in sorted(episode_digests)
                if (ref := store.get_artifact_ref(digest)) is not None
                and ref.artifact_schema == "cann_evaluator_report_json/v1"
            ]
            if len(reports) != 1:
                failures.append(
                    f"{instance}: expected exactly one canonical evaluator report artifact"
                )
            else:
                report_digests[episode_id] = reports[0]
                if outcome is not None:
                    expected_cases = public_case_counts.get(instance)
                    if expected_cases is None:
                        failures.append(f"{instance}: no public cases.yaml count was bound")
                    else:
                        try:
                            parsed = json.loads(store_artifacts.get(reports[0]).decode())
                            failures += verify_evaluator_report(
                                parsed,
                                outcome,
                                expected_cases=expected_cases,
                                instance_id=instance,
                            )
                        except (ValueError, UnicodeDecodeError):
                            failures.append(
                                f"{instance}: canonical evaluator report is not decodable"
                            )

            # Runtime/wire verification over the recorded per-Episode trajectory.
            trajectory = trajectories.get(episode_id)
            if trajectory is None:
                failures.append(f"{instance}: no recorded Runtime trajectory")
                continue
            request_artifacts = [
                event
                for event in by_type.get(EventType.AGENT_REQUEST_RAW, [])
                if event.payload.get("purpose") == "assembled_request"
            ]
            request = None
            if len(request_artifacts) == 1:
                try:
                    request = AgentRunRequest.model_validate_json(
                        store_artifacts.get(str(request_artifacts[0].payload["artifact_sha256"]))
                    )
                except ValueError:
                    failures.append(f"{instance}: assembled request artifact is not decodable")
            else:
                failures.append(f"{instance}: expected exactly one assembled request artifact")
            if request is not None:
                failures += [
                    f"{instance}: {failure}"
                    for failure in p5.verify_wire(
                        trajectory, profile, request, max_tokens=max_tokens
                    )
                ]
            failures += [
                f"{instance}: {failure}"
                for failure in p5.verify_first_request_tools(trajectory, expected_specs)
            ]
            failures += [
                f"{instance}: {failure}" for failure in p5.verify_tool_identity(trajectory)
            ]
            build_succeeded[instance] = episode_build_succeeded(trajectory)
            if first_body_forbidden:
                raw_requests = [
                    event for event in trajectory if event.kind.value == "provider_raw_request"
                ]
                if not raw_requests:
                    failures.append(f"{instance}: no provider raw request recorded")
                else:
                    try:
                        raw = json.dumps(p3.raw_json(raw_requests[0]), sort_keys=True).encode(
                            "utf-8"
                        )
                        if any(form and form in raw for form in first_body_forbidden):
                            failures.append(
                                f"{instance}: credential/canary/private-path material in the "
                                "first request"
                            )
                    except (ValueError, json.JSONDecodeError):
                        failures.append(f"{instance}: first raw request is not decodable JSON")
    finally:
        store.close()

    if len(set(report_digests.values())) != len(report_digests):
        failures.append("evaluator report artifacts are not unique across Episodes")

    return {
        "mechanism_accepted": not failures,
        "task_passed": task_passed,
        "build_succeeded": build_succeeded,
        "failures": failures,
        "per_episode": per_episode,
        "aggregate_metrics": {key: metrics.get(key) for key in sorted(metrics)},
        "public_case_counts": dict(public_case_counts),
        "predicates": {
            "episodes": len(schedule),
            "terminal": "all complete(+1) or effective_failure(-1)",
            "store_replay": "validated",
            "checkpoints": len(schedule),
            "evaluation": "exactly one per Episode",
            "evaluator_reports": "exactly one per task, unique across Episodes",
            "arm_a_memory": "empty",
        },
        "cost_projection": {
            "zero_money_cost": profile.model.cost.input == 0.0 and profile.model.cost.output == 0.0
        },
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
    """One ExperimentRunner schedule over the scheduled subset via the real Qwen Runtime."""
    resolved, resolved_evidence = resolved_experiment(args, preflight)
    p3.write_json(evidence_dir / "resolved-config.json", resolved_evidence)
    p3.write_json(
        evidence_dir / "resolved-model-profile.json", preflight.profile.model_dump(mode="json")
    )
    recorders: dict[str, p5.RecordingRuntime] = {}

    def runtime_factory(scheduled: Any, _instance: Any) -> p5.RecordingRuntime:
        agent_dir = workspace_root / f".l1-agent-{scheduled.episode_id}"
        if agent_dir.exists() and not getattr(args, "resume", False):
            raise ValueError("agent dir preexists; failing closed")
        if not agent_dir.exists():
            agent_dir.mkdir(mode=0o700)
        agent_dirs.append(agent_dir)
        runtime = PiSdkAgentRuntime(
            PiSdkRuntimeConfig(
                worker_command=["node", str(args.worker.resolve())],
                agent_dir=agent_dir,
                cwd=_ROOT,
                system_instruction=SYSTEM_INSTRUCTION,
                openai_profile=preflight.profile,
                pause_file=getattr(args, "pause_file", None),
            ),
            credential_broker=CredentialBroker(args.credential_source_dir),
        )
        manifest = runtime.manifest
        if manifest.plugin_id != RUNTIME_PLUGIN_ID or manifest.version != RUNTIME_VERSION:
            raise ValueError("runtime manifest does not match the resolved plugin identity")
        recorder = p5.RecordingRuntime(runtime)
        recorders[str(scheduled.episode_id)] = recorder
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
    if len(runner.schedule) != len(args.instances):
        raise CANNBenchTaskError(
            f"full-L1 schedule must contain exactly {len(args.instances)} Episodes"
        )

    trajectories: dict[str, list[RuntimeEvent]] = {}

    def persist_episode(scheduled: Any, _result: Any) -> None:
        recorder = recorders.get(str(scheduled.episode_id))
        if recorder is None:
            raise CANNBenchTaskError("terminal Episode has no Runtime recorder")
        persist_episode_trajectory_once(
            evidence_dir=evidence_dir,
            scheduled=scheduled,
            events=recorder.events,
            secret=secret,
            trajectories=trajectories,
        )

    try:
        result = runner.run(after_episode=persist_episode)
    except EpisodePaused:
        # All events emitted before the safe boundary are durable in SQLite;
        # retain the matching redacted transcript too so final acceptance can
        # inspect the complete cross-process Runtime wire after --resume.
        for episode in runner.schedule:
            recorder = recorders.get(episode.episode_id)
            if recorder is not None and episode.episode_id not in trajectories:
                persist_episode_trajectory_once(
                    evidence_dir=evidence_dir,
                    scheduled=episode,
                    events=recorder.events,
                    secret=secret,
                    trajectories=trajectories,
                )
        raise
    if set(recorders) != {episode.episode_id for episode in runner.schedule}:
        raise CANNBenchTaskError("expected exactly one Runtime instance per Episode")
    p3.write_json(evidence_dir / "result.json", result.model_dump(mode="json"))
    schedule_evidence = [
        {
            "episode_id": episode.episode_id,
            "instance_id": episode.instance_id,
            "epoch_index": episode.epoch_index,
            "episode_index": episode.episode_index,
            "seed": episode.seed,
        }
        for episode in runner.schedule
    ]
    p3.write_json(evidence_dir / "schedule.json", schedule_evidence)
    expected_episode_ids = {episode.episode_id for episode in runner.schedule}
    if set(trajectories) != expected_episode_ids:
        raise CANNBenchTaskError("terminal Episodes were not durably persisted exactly once")
    return {
        "result": result,
        "schedule": runner.schedule,
        "trajectories": trajectories,
    }


def dry_run_plan(args: argparse.Namespace, preflight: Preflight) -> dict[str, Any]:
    scope = "L1" if all("__" not in instance for instance in args.instances) else "CANN Task"
    schedule = (
        f"{len(args.instances)} {scope} instances x arm A x epoch 1 x replicate 1 "
        f"(interleaved schedule; exactly {len(args.instances)} Episodes in one Run)"
    )
    return {
        "mode": "dry-run",
        "network": "not-opened",
        "worker": "not-launched",
        "credential_bytes": "not-read",
        "sandbox": "not-launched",
        "evaluator": "not-launched",
        "npu": "not-touched",
        "phases": ["models-preflight", "experiment-runner", "acceptance", "scan", "seal"],
        "instances": list(args.instances),
        "snapshot_instances": list(getattr(args, "snapshot_instances", L1_INSTANCES)),
        "tools": [spec["name"] for spec in preflight.tool_specs],
        "tool_specs_sha256": p5.tool_specs_sha256(preflight.tool_specs),
        "request": {
            "seed": args.seed,
            "per_response_max_tokens": args.max_tokens,
            "temperature": 0.0,
            "thinking_enabled": args.thinking,
            "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
            "profile_sha256": profile_sha256(preflight.profile),
            "system_instruction_sha256": p3.sha256(SYSTEM_INSTRUCTION.encode("utf-8")),
        },
        "engine_budget": selected_budget_values(args),
        "budget_declaration": BUDGET_DECLARATION,
        "task_limits": {
            "build_timeout_seconds": 900,
            "evaluation_timeout_seconds": 1800,
            "evaluator_operator_timeout_seconds": 1200,
            "evidence_file_limit": 5000,
            "max_read_bytes": 500_000,
            "max_write_bytes": 1_500_000,
            "max_agent_output_chars": 12_000,
        },
        "schedule": schedule,
        "evaluator_invocation": (
            f"exactly once per Episode via environment.evaluate ({len(args.instances)} total)"
        ),
        "public_case_counts": dict(preflight.public_case_counts),
        "device_id": args.device_id,
        "device_id_selection": getattr(args, "device_id_selection", "manual"),
        "device_occupancy_warnings": list(getattr(args, "device_occupancy_notes", [])),
        "snapshot_hash": preflight.snapshot_hash,
        "expected_snapshot_hash": preflight.provenance["expected_snapshot_hash"],
        "task_reference_policy": TASK_REFERENCE_POLICY,
    }


def _scan_private_paths(args: argparse.Namespace) -> list[Path]:
    """Return exact secret-bearing paths whose bytes must never persist.

    Generic filesystem roots such as ``/root`` are deliberately absent: they
    are common, non-secret strings in official build documentation mounted as
    immutable Static Knowledge. Actual credential and sealed-evidence paths
    remain forbidden, and the credential bytes are scanned independently.
    """
    paths = {args.credential_source_dir}
    # Older certified harnesses exposed P3/P4 archive arguments. The current
    # minimal startup contract no longer requires them, but keep exact optional
    # paths protected when a compatible caller still supplies either field.
    for field in ("p3_evidence_dir", "p4_evidence_dir"):
        path = getattr(args, field, None)
        if isinstance(path, Path):
            paths.add(path)
    return sorted(paths, key=lambda path: len(str(path)), reverse=True)


def _failure_redaction_paths(args: argparse.Namespace) -> list[Path]:
    """Return the broader path set used only to redact exception messages."""
    return sorted(
        {
            *_scan_private_paths(args),
            Path.home(),
            Path("/root"),
            Path("/Users"),
            Path("/Volumes"),
        },
        key=lambda path: len(str(path)),
        reverse=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full-L1 Qwen Arm-A fail-closed baseline harness")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--credential-source-dir", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument(
        "--package-lock",
        type=Path,
        default=_ROOT / "plugins/runtime-pi-sdk/ts-worker/package-lock.json",
    )
    p3.add_deployment_arguments(parser)
    p3.add_compaction_arguments(parser)
    parser.add_argument("--budget-profile", default=DEFAULT_BUDGET_PROFILE_ID)
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=DEFAULT_SNAPSHOT_ROOT,
    )
    parser.add_argument(
        "--expected-snapshot-hash",
        help=(
            "optional externally pinned Task snapshot hash; the historical default "
            "snapshot keeps its built-in pin"
        ),
    )
    parser.add_argument(
        "--static-knowledge-root",
        type=Path,
        default=Path("/data/evoagent/cann-static-knowledge/v1"),
    )
    parser.add_argument(
        "--static-knowledge-profile",
        type=Path,
        help=(
            "optional independent filesystem Static Knowledge profile; when set, its "
            "content_root replaces --static-knowledge-root and its exact hash is pinned"
        ),
    )
    parser.add_argument("--sandbox-build", type=Path, default=SANDBOX_SCRIPT)
    parser.add_argument("--evaluator-launcher", type=Path, default=EVALUATOR_SCRIPT)
    parser.add_argument(
        "--device-id",
        required=True,
        help=(
            "NPU device id pinned for this run, or 'auto' to pick the pool "
            "device with the fewest active evaluator jobs at launch time"
        ),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="per-response cap (default: selected deployment's registered value)",
    )
    parser.add_argument("--thinking", choices=("on", "off"), default="on")
    parser.add_argument(
        "--instances",
        default=None,
        help=(
            "comma-separated ordered subset of the snapshot Task catalog "
            "(default: the complete catalog)"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume a previously safe-paused, unsealed experiment namespace",
    )
    parser.add_argument(
        "--pause-file",
        type=Path,
        help="operator marker; PI pauses after a completed provider turn before the next one",
    )
    args = parser.parse_args(argv)
    args.device_id_selection = "auto" if args.device_id == DEVICE_AUTO else "manual"
    args.device_id = resolve_device_id(args.device_id)
    args.device_occupancy_notes = device_occupancy_notes(args.device_id)
    for note in args.device_occupancy_notes:
        print(f"[WARN] {note}", file=sys.stderr)
    p3.resolve_deployment_arguments(args)
    resolve_budget_arguments(args)
    args.thinking = args.thinking == "on"
    try:
        args.snapshot_instances = snapshot_instance_ids(args.snapshot_root)
        args.instances = parse_instances(args.instances, args.snapshot_instances)
    except (OSError, ValueError, json.JSONDecodeError, CANNBenchTaskError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be positive")
    if args.compaction_reserve_tokens <= 0 or args.compaction_keep_recent_tokens <= 0:
        raise SystemExit("compaction token settings must be positive")
    # CLI shape errors abort before any evidence exists; once the fresh evidence
    # root is created every later failure is scanned, sealed and exits nonzero.
    evidence = p3.outside_checkout(args.evidence_dir)
    workspace_root = p5.validate_workspace_root(p3.outside_checkout(args.workspace_root))
    if args.dry_run and args.resume:
        raise SystemExit("--dry-run cannot resume an existing experiment")
    if args.resume:
        if not evidence.is_dir() or not workspace_root.is_dir():
            raise SystemExit("--resume requires existing evidence and workspace roots")
        if (evidence / "SHA256SUMS").exists() or (workspace_root / "SHA256SUMS").exists():
            raise SystemExit("--resume refuses sealed evidence or workspace roots")
    else:
        if evidence.exists() or workspace_root.exists():
            raise SystemExit("evidence/workspace roots must be fresh and absent")
        evidence.mkdir(parents=True, mode=0o700)
        workspace_root.mkdir(parents=True, mode=0o700)
    # Whole-evidence forbidden paths: the credential tree and P3/P4 sealed
    # archives. Generic host-root strings are retained for exception redaction
    # but excluded from content scanning because official Static Knowledge can
    # legitimately contain examples such as /root/Ascend. Snapshot/static
    # roots, the workspace, the
    # evidence root and this checkout are trusted raw operational paths: they
    # legitimately appear in canonical Engine/CAS artifacts (evaluator process
    # command, workspace manifests, run paths) and are instead forbidden on
    # every Agent-visible first provider request below.
    scan_private_paths = _scan_private_paths(args)
    failure_redaction_paths = _failure_redaction_paths(args)
    secret = ""
    golden_hashes: list[str] = []
    agent_dirs: list[Path] = []
    passed = False
    paused = False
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
        if args.resume:
            verify_resume_provenance(evidence, preflight.provenance)
        else:
            p3.write_json(evidence / "provenance.json", preflight.provenance)
            p3.write_json(evidence / "scope-nonclaims.json", SCOPE_NONCLAIMS)
        phases.append("preflight")
        if args.dry_run:
            p3.write_json(evidence / "plan.json", dry_run_plan(args, preflight))
            phases.append("dry-run-plan")
            passed = True
        else:
            p5.assert_operational_paths_allowed(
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
                schedule=phase["schedule"],
                trajectories=phase["trajectories"],
                profile=preflight.profile,
                max_tokens=args.max_tokens,
                expected_specs=preflight.tool_specs,
                public_case_counts=preflight.public_case_counts,
                store_path=Path(summary.store_path),
                artifact_path=Path(summary.artifact_path),
                first_body_forbidden=wire_forbidden,
            )
            acceptance["snapshot_rehash"] = p5.rehash_snapshot(preflight.config)
            p3.write_json(evidence / "acceptance.json", acceptance)
            phases.append("acceptance")
            if not acceptance["mechanism_accepted"]:
                raise CANNBenchTaskError(
                    "full-L1 mechanism acceptance failed: " + "; ".join(acceptance["failures"])
                )
            passed = True
    except EpisodePaused:
        paused = True
        failure = None
        phases.append("safe-point-paused")
        p3.write_json(
            evidence / "pause.json",
            {
                "status": "paused",
                "resume": "rerun the same command with --resume after removing --pause-file",
                "phases": phases,
            },
        )
    except Exception as exc:
        failure = p5._safe_failure(exc, secret, failure_redaction_paths)
        passed = False
        if not (evidence / "acceptance.json").exists() and not args.dry_run:
            p3.write_json(
                evidence / "acceptance.json",
                {
                    "mechanism_accepted": False,
                    "task_passed": dict.fromkeys(args.instances, False),
                    "failures": [failure] if failure else ["run aborted before acceptance"],
                },
            )
    finally:
        if paused:
            # Do not scan, seal or clean up: the unsealed workspace contains
            # the only PI JSONL resume point.  The marker is intentionally not
            # removed; the operator must remove it before invoking --resume.
            p3.write_json(
                evidence / "summary.json",
                {
                    "dry_run": False,
                    "paused": True,
                    "passed": False,
                    "failure": None,
                    "phases": phases,
                    "instances": list(args.instances),
                    "scope": "full-L1 Arm-A baseline; see scope-nonclaims.json",
                },
            )
            print(
                json.dumps(
                    {
                        "paused": True,
                        "resume_exit_code": PAUSE_EXIT_CODE,
                        "evidence": str(evidence),
                        "workspace": str(workspace_root),
                    },
                    sort_keys=True,
                )
            )
            return PAUSE_EXIT_CODE  # noqa: B012 - deliberate no-seal pause boundary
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
                    "instances": list(args.instances),
                    "scope": "full-L1 Arm-A baseline; see scope-nonclaims.json",
                },
            )

        write_summary()
        scans: dict[str, Any] = {}
        try:
            scans["evidence"] = p4.scan_evidence(
                evidence,
                secret=secret,
                canaries=[],
                private_paths=scan_private_paths,
                golden_hashes=golden_hashes,
            )
            scans["workspace"] = p4.scan_evidence(
                workspace_root,
                secret=secret,
                canaries=[],
                private_paths=scan_private_paths,
                golden_hashes=golden_hashes,
            )
            scans["forbidden_files"] = p5._scan_forbidden_files(workspace_root)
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


if __name__ == "__main__":
    raise SystemExit(main())
