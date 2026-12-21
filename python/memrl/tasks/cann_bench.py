"""Frozen CANN Bench Task plugin for the first real M5 mechanism smoke.

The Agent is confined to a fresh workspace containing only an approved generic
submission template and the public task bundle. The default profile receives
four neutral tools: list/read/write within that workspace and a fixed build
command. Explicit interactive profiles additionally expose trusted correctness,
performance and submission tools while keeping Golden code outside the Agent.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import tarfile
import threading
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from memrl.contracts.runtime import AgentInput, AgentMessage, AgentResult, ToolBinding, ToolSpec
from memrl.contracts.static_knowledge import (
    MaterializedStaticKnowledge,
    StaticKnowledgeSnapshot,
)
from memrl.contracts.task import (
    EpisodeResources,
    LeakagePolicy,
    MetricSet,
    OutcomeDraft,
    RawFailure,
    TaskEvaluation,
    TaskRawArtifact,
    ToolExecutionResult,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, JsonValue, StrictModel, canonical_json
from memrl.domain.episode import EpisodeSpec
from memrl.domain.outcome import CaseResult, FailureClass, OutcomeObservation, TaskStatus
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.domain.task import InstanceId, SuiteId, TaskInstance, TaskSnapshot, TaskSuiteRef
from memrl.experiment.scheduler import stable_id
from memrl.static_knowledge import (
    FilesystemStaticKnowledgeSource,
    StaticKnowledgeSourceError,
    validate_materialized_static_knowledge,
)
from memrl.tasks.cann_redline_audit import enforcement_scan, host_api_red_lines, red_line_feedback

SUITE_ID = "cann_bench"
PLUGIN_VERSION = "0.1.0"
INTERFACE_VERSION = "1"
FROZEN_COMMIT = "04a1e8acbe89528ea1476a537080131202c8d9c3"

_LIST_TOOL = "list_workspace"
_READ_TOOL = "read_text_file"
_WRITE_TOOL = "write_text_file"
_BUILD_TOOL = "run_build"
_CORRECTNESS_TOOL = "run_correctness"
_PERFORMANCE_TOOL = "run_performance"
_SUBMIT_TOOL = "submit"
_GREP_TOOL = "grep"
_APPEND_NOTE_TOOL = "append_note"
_LIST_EXECUTOR = "cann_bench.list_workspace"
_READ_EXECUTOR = "cann_bench.read_text_file"
_WRITE_EXECUTOR = "cann_bench.write_text_file"
_BUILD_EXECUTOR = "cann_bench.run_build"
_CORRECTNESS_EXECUTOR = "cann_bench.run_correctness"
_PERFORMANCE_EXECUTOR = "cann_bench.run_performance"
_SUBMIT_EXECUTOR = "cann_bench.submit"
_GREP_EXECUTOR = "cann_bench.grep"
_APPEND_NOTE_EXECUTOR = "cann_bench.append_note"
_GREP_RG_TIMEOUT_SECONDS = 30.0
_GREP_MAX_FILESIZE = "4M"
_GREP_OUTPUT_BYTE_LIMIT = 48_000

# Auto-maintained, agent-visible record of build/evaluation/submit attempts.
# It is a convenience projection derived from the canonical tool events — never
# evidence, always rebuildable — so long episodes can re-derive prior attempt
# state with one read/grep instead of re-reading the whole task material.
_ATTEMPTS_LOG = "attempts.log"
_ATTEMPTS_LOG_HEADER = (
    "# attempts.log: auto-maintained record of run_build/run_correctness/"
    "run_performance/submit attempts (read-only for the agent)\n"
)
_ATTEMPTS_LINE_MAX = 400
# Agent-maintained process log (the "why" layer next to attempts.log's
# mechanical "what"): design decisions, hypotheses, and conclusions the agent
# appends itself. Append-only through the append_note tool (no read-back or
# full-file rewrite), excluded from the submission hash (it lives outside
# submission/), and sealed with the workspace archive.
_NOTES_FILE = "notes.md"
_NOTES_HEADER = (
    "# notes.md: the agent's own process log (append-only via the append_note "
    "tool). Record design decisions, hypotheses tried, and conclusions.\n"
)
#: Per-entry bound for the append-only process log; the total file stays
#: bounded by ``max_write_bytes``. The tool schema's ``maxLength`` counts
#: characters (JSON Schema semantics) while this bound counts UTF-8 bytes —
#: the executor is the authority and fails closed on multi-byte overflow.
_MAX_NOTE_ENTRY_BYTES = 4_000
_NOTES_REMINDER = (
    "[process-log] Record what changed and what you concluded via the "
    "append_note tool (workspace root notes.md)."
)

_CANN_KNOWLEDGE_DOMAIN = "ascendc"
_CANN_KNOWLEDGE_POLICIES = frozenset(
    {
        "cann-bench-internal-authorized-v1",
        "cann-bench-public-safe-v1",
    }
)
_CANN_KNOWLEDGE_MOUNT = "knowledge"
TaskReferencePolicy = Literal["hidden", "torch_golden_visible_v1"]
TASK_REFERENCE_HIDDEN: TaskReferencePolicy = "hidden"
TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1: TaskReferencePolicy = "torch_golden_visible_v1"
_TASK_REFERENCE_FILENAME = "reference.py"
_BASE_AGENT_VISIBLE_TASK_FILES = ("cases.yaml", "desc.md", "proto.yaml")
_TASK_CATALOG_SCHEMA = "cann_bench_task_catalog/v1"
_SAFE_OPERATOR = re.compile(r"^[a-z0-9_]+$")
_SAFE_CATALOG_INSTANCE = re.compile(r"^l([1-4])__([a-z0-9_]+)$")
_CANN_TASK_NAME = re.compile(r"^[a-z][a-z0-9_]{0,127}$")
_PROTO_DIRECT_FIELD = re.compile(r"^(?P<indent> +)[A-Za-z_][A-Za-z0-9_]*:")
_PROTO_OPERATOR_FIELD = re.compile(
    r"^(?P<indent> +)(?P<key>schema|formula):[ ]*(?P<value>.+?)[ ]*$"
)
_MAX_DESCRIPTOR_FIELD_CHARS = 4096
_PROTO_BLOCK_INDICATOR = re.compile(r"^[|>][+-]?$")
_PROCESS_TREE_TOKEN_ENV = "MEMRL_CANN_PROCESS_TREE_TOKEN"
_PROCESS_TERMINATION_GRACE_SECONDS = 5.0
_EVALUATOR_LOCK_WAIT_SECONDS = 1200.0
_EVALUATOR_PROCESS_CLEANUP_MARGIN_SECONDS = 120.0


class _EvaluatorDeviceLeases:
    """Process-local exclusive NPU leases for overlapping CANN Episodes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: dict[str, int] = {}
        self._in_use: dict[int, str] = {}
        self._last_released: int | None = None

    def acquire(self, pool: Sequence[int], episode_id: str, episode_index: int) -> int:
        with self._lock:
            existing = self._held.get(episode_id)
            if existing is not None:
                return existing
            preferred = pool[episode_index % len(pool)]
            available = [device for device in pool if device not in self._in_use]
            released = self._last_released
            if released is not None and released in available and self._in_use:
                device = released
            elif preferred in available:
                device = preferred
            elif available:
                device = available[0]
            else:
                device = preferred
            if device not in self._in_use:
                self._in_use[device] = episode_id
            self._held[episode_id] = device
            if self._last_released == device:
                self._last_released = None
            return device

    def release(self, episode_id: str) -> None:
        with self._lock:
            device = self._held.pop(episode_id, None)
            if device is not None and self._in_use.get(device) == episode_id:
                del self._in_use[device]
                self._last_released = device if self._in_use else None


_EVALUATOR_DEVICE_LEASES = _EvaluatorDeviceLeases()


class CANNBenchTaskError(RuntimeError):
    """Fail-closed snapshot, workspace, Tool or evaluator violation."""


class CANNBenchTaskSpec(StrictModel):
    """One manifest-declared CANN Task and its derived trusted paths."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    instance_id: str
    level: int = Field(ge=1, le=4)
    operator: str
    public_task: str
    source_task: str

    @field_validator("instance_id", "operator")
    @classmethod
    def _ids_are_safe(cls, value: str) -> str:
        if _SAFE_OPERATOR.fullmatch(value) is None:
            raise ValueError(f"unsafe CANN Task identifier: {value!r}")
        return value


def _validated_task_spec(value: object) -> CANNBenchTaskSpec:
    try:
        spec = CANNBenchTaskSpec.model_validate(value)
    except ValueError as exc:
        raise CANNBenchTaskError("snapshot Task catalog entry is invalid") from exc
    expected_instance = f"l{spec.level}__{spec.operator}"
    expected_public = f"public-tasks/{expected_instance}"
    expected_source = f"tasks/level{spec.level}/{spec.operator}"
    if spec.instance_id != expected_instance:
        raise CANNBenchTaskError(f"snapshot Task catalog instance id must be {expected_instance!r}")
    if spec.public_task != expected_public or spec.source_task != expected_source:
        raise CANNBenchTaskError(
            f"snapshot Task catalog paths are not derived from {spec.instance_id!r}"
        )
    return spec


def _manifest_task_catalog(
    manifest: Mapping[str, Any], selected_instances: Sequence[str]
) -> tuple[CANNBenchTaskSpec, ...]:
    """Load the versioned catalog or synthesize the historical flat L1 view."""
    raw_catalog = manifest.get("task_catalog")
    if raw_catalog is None:
        return tuple(
            CANNBenchTaskSpec(
                instance_id=instance,
                level=1,
                operator=instance,
                public_task=f"public-tasks/{instance}",
                source_task=f"tasks/level1/{instance}",
            )
            for instance in selected_instances
        )
    if manifest.get("task_catalog_schema") != _TASK_CATALOG_SCHEMA:
        raise CANNBenchTaskError("snapshot Task catalog schema mismatch")
    if not isinstance(raw_catalog, list) or not raw_catalog:
        raise CANNBenchTaskError("snapshot Task catalog must be a nonempty list")
    catalog = tuple(_validated_task_spec(item) for item in raw_catalog)
    ids = [spec.instance_id for spec in catalog]
    if len(set(ids)) != len(ids):
        raise CANNBenchTaskError("snapshot Task catalog contains duplicate instance ids")
    missing = [instance for instance in selected_instances if instance not in set(ids)]
    if missing:
        raise CANNBenchTaskError(
            f"selected instances are absent from snapshot Task catalog: {missing!r}"
        )
    return catalog


def cann_retrieval_descriptor(task_name: str, proto_path: Path) -> str:
    """Build the canonical Memory query from one frozen CANN ``proto.yaml``.

    CANN Bench's public proto contract uses a small ``operator`` mapping with
    ``schema`` and ``formula`` fields.  Parsing only that fixed surface avoids
    adding a general YAML dependency to Core while still failing closed on
    missing, duplicate, nested, or control-bearing values.  ``formula`` is a
    block scalar (``|``/``>``) for a third of the frozen catalog; the block
    body is captured literally (indent-stripped, newline-joined) instead of
    silently degrading to the bare indicator character.
    """

    if _CANN_TASK_NAME.fullmatch(task_name) is None:
        raise CANNBenchTaskError(f"invalid CANN task name for retrieval: {task_name!r}")
    try:
        text = proto_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise CANNBenchTaskError(f"cannot read frozen proto.yaml: {exc}") from exc

    in_operator = False
    operator_indent = -1
    direct_field_indent: int | None = None
    values: dict[str, str] = {}
    lines = text.splitlines()
    line_index = 0
    while line_index < len(lines):
        raw_line = lines[line_index]
        line_index += 1
        line_number = line_index
        if "\t" in raw_line:
            raise CANNBenchTaskError(f"proto.yaml line {line_number} contains a tab")
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if not in_operator:
            if stripped == "operator:":
                in_operator = True
                operator_indent = indent
            continue
        if indent <= operator_indent:
            break
        if direct_field_indent is None:
            direct_match = _PROTO_DIRECT_FIELD.match(raw_line)
            if direct_match is None:
                raise CANNBenchTaskError(
                    f"proto.yaml line {line_number} is not a direct operator field"
                )
            direct_field_indent = len(direct_match.group("indent"))
        if indent != direct_field_indent:
            continue
        match = _PROTO_OPERATOR_FIELD.match(raw_line)
        if match is None:
            continue
        key = match.group("key")
        if key in values:
            raise CANNBenchTaskError(f"duplicate operator {key} in proto.yaml")
        value = match.group("value").strip()
        if _PROTO_BLOCK_INDICATOR.fullmatch(value) is not None:
            block_lines: list[str] = []
            while line_index < len(lines):
                block_raw = lines[line_index]
                if "\t" in block_raw:
                    raise CANNBenchTaskError(f"proto.yaml line {line_index + 1} contains a tab")
                block_stripped = block_raw.strip()
                if not block_stripped:
                    line_index += 1
                    continue
                block_indent = len(block_raw) - len(block_raw.lstrip(" "))
                if block_indent <= direct_field_indent:
                    break
                block_lines.append(block_stripped)
                line_index += 1
            value = "\n".join(block_lines)
        elif value.startswith(("|", ">")):
            # A block indicator with trailing decoration (e.g. an inline
            # comment) must not degrade into a literal scalar value.
            raise CANNBenchTaskError(
                f"unsupported block scalar form for operator {key} in proto.yaml"
            )
        if (
            not value
            or len(value) > _MAX_DESCRIPTOR_FIELD_CHARS
            or any((ord(char) < 32 and char != "\n") or ord(char) == 127 for char in value)
        ):
            raise CANNBenchTaskError(f"invalid operator {key} in proto.yaml")
        values[key] = value

    missing = [key for key in ("schema", "formula") if key not in values]
    if missing:
        raise CANNBenchTaskError("frozen proto.yaml missing scalar operator " + ", ".join(missing))
    return (
        f"CANN Bench operator: {task_name}\n"
        f"Signature: {values['schema']}\n"
        f"Semantics: {values['formula']}"
    )


class CANNBenchConfig(StrictModel):
    """Pinned data and operational configuration for one CANN Bench suite."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    snapshot_root: Path
    workspace_root: Path
    static_knowledge_root: Path
    static_knowledge_snapshot: StaticKnowledgeSnapshot | None = None
    task_reference_policy: TaskReferencePolicy = TASK_REFERENCE_HIDDEN
    instances: list[str] = Field(default_factory=lambda: ["sigmoid"], min_length=1)
    template_name: str = "direct-launch-sigmoid-v1"
    expected_commit: str = FROZEN_COMMIT
    expected_source_ledger_sha256: str = Field(min_length=64, max_length=64)
    expected_public_ledger_sha256: str = Field(min_length=64, max_length=64)
    expected_template_ledger_sha256: str = Field(min_length=64, max_length=64)
    build_command: list[str] = Field(min_length=1)
    build_sandbox_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    allow_unsandboxed_build_for_tests: bool = False
    evaluation_command: list[str] = Field(min_length=1)
    performance_enabled: bool = True
    interactive_correctness_command: list[str] = Field(default_factory=list)
    interactive_performance_command: list[str] = Field(default_factory=list)
    # Optional System-only performance/Profiler pass for correctness-only
    # campaigns. It runs once after submit, on the exact submitted hash, and
    # never becomes an Agent tool or a performance-search objective.
    terminal_runtime_audit_command: list[str] = Field(default_factory=list)
    terminal_runtime_audit_start_epoch: int | None = Field(default=None, ge=0)
    evaluation_launcher_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    allow_unpinned_evaluator_for_tests: bool = False
    # Process-log reminders appended to build/evaluation results. Disable for
    # probes whose prompt forbids extra tool calls (P4 security regression).
    process_log_reminders: bool = True
    # Empty preserves historical fixed-command configs. Under the legacy
    # ``episode_idle_preferred_v2`` policy a non-empty pool binds every
    # Episode to one explicit device at creation time and evaluator commands
    # use ``{device_id}``. Under ``global_pool_v1`` the pool is the eligible
    # set only: no device is bound at Episode creation, evaluator commands
    # use ``{device_pool}``, and the launcher-side global queue assigns the
    # physical device per invocation at admission time.
    evaluator_device_pool: list[int] = Field(default_factory=list)
    evaluator_assignment_policy: Literal["episode_idle_preferred_v2", "global_pool_v1"] = (
        "episode_idle_preferred_v2"
    )
    preflight_command: list[str] = Field(default_factory=list)
    postflight_command: list[str] = Field(default_factory=list)
    build_timeout_seconds: float = Field(default=600.0, gt=0)
    evaluation_timeout_seconds: float = Field(default=1800.0, gt=0)
    # The upstream evaluator also has a per-operator subprocess fence. Its
    # historical 240-second default is too short for the official Cummin
    # golden across the frozen 20-case catalog, so pin it independently and
    # keep it below the outer evaluator execution fence in formal profiles.
    evaluator_operator_timeout_seconds: float = Field(default=1200.0, gt=0)
    evidence_file_limit: int = Field(default=256, gt=0)
    max_read_bytes: int = Field(default=300_000, gt=0)
    max_write_bytes: int = Field(default=1_000_000, gt=0)
    max_agent_output_chars: int = Field(default=12_000, gt=0)
    # New runs default to evidence-driven model stopping without a hidden call
    # target. Explicit finite values remain supported for replaying historical
    # profiles and retain their call rejection/same-hash freeze behavior.
    max_correctness_calls: int | None = Field(default=None, ge=1)
    max_performance_calls: int | None = Field(default=None, ge=1)
    # Optional per-Episode build-attempt ceiling for single-shot and other
    # quota-bounded profiles. Every executed build attempt consumes one slot,
    # including failed compiles and red-line-blocked builds; a quota-exhausted
    # rejection never executes the build command. Null preserves the
    # historical unlimited-build behavior.
    max_build_calls: int | None = Field(default=None, ge=1)
    # Advisory stagnation thresholds. Distinct valid evaluations count;
    # infrastructure failures do not. These never terminate or freeze a run.
    max_correctness_no_improvement: int | None = Field(default=None, ge=1)
    max_performance_no_improvement: int | None = Field(default=None, ge=1)
    performance_objective: Literal["official_score_v1"] = "official_score_v1"
    # This is a separate infrastructure wait budget. The trusted launcher
    # records a terminal queue artifact instead of letting a lock race become
    # an ambiguous evaluator failure.
    evaluator_queue_max_wait_seconds: float = Field(default=7200.0, gt=0)
    # Correctness evaluations are concurrency-safe, so each NPU admits this
    # many overlapping sandboxed checks. Performance remains exclusive per
    # NPU regardless of this setting.
    evaluator_correctness_slots_per_npu: int = Field(default=4, ge=1, le=32)
    require_submit: bool = False
    # Red-line enforcement mode. ``observe_only_v1`` (default) preserves the
    # historical observe contract exactly: scan findings ride along in the
    # interactive feedback and never change verdicts. ``fail_closed_v2``
    # additionally gates run_build and submit on the merged scanner's
    # error-grade findings and overrides the final evaluation classification
    # to RED_LINE_VIOLATION (task FAIL, negative reward, excluded from the
    # formal pass rate). Rollout is per-campaign via this switch; the rules
    # snapshot is sealed by ``rules_sha256`` in every scan payload.
    red_line_enforcement: Literal["observe_only_v1", "fail_closed_v2"] = "observe_only_v1"

    @field_validator("snapshot_root", "workspace_root", "static_knowledge_root", mode="before")
    @classmethod
    def _parse_paths(cls, value: object) -> Path:
        if not isinstance(value, (str, Path)):
            raise ValueError("filesystem paths must be strings")
        return Path(value)

    @field_validator("instances")
    @classmethod
    def _instances_are_safe(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("duplicate CANN Bench instances")
        for value in values:
            if not value or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789_" for ch in value):
                raise ValueError(f"unsafe instance id: {value!r}")
        return values

    @field_validator("evaluator_device_pool")
    @classmethod
    def _device_pool_is_safe(cls, values: list[int]) -> list[int]:
        if any(isinstance(value, bool) or value < 0 for value in values):
            raise ValueError("evaluator device ids must be non-negative integers")
        if len(set(values)) != len(values):
            raise ValueError("duplicate evaluator device id")
        return values

    @model_validator(mode="after")
    def _assignment_policy_commands_are_consistent(self) -> CANNBenchConfig:
        if self.evaluator_assignment_policy != "global_pool_v1":
            return self
        if not self.evaluator_device_pool:
            raise ValueError("global_pool_v1 requires a non-empty evaluator device pool")
        evaluator_commands = [
            ("evaluation_command", self.evaluation_command),
            ("interactive_correctness_command", self.interactive_correctness_command),
            ("interactive_performance_command", self.interactive_performance_command),
            ("terminal_runtime_audit_command", self.terminal_runtime_audit_command),
        ]
        for name, command in evaluator_commands:
            if not command:
                continue
            if any("{device_id}" in part for part in command):
                raise ValueError(
                    f"{name} must use {{device_pool}} under global_pool_v1, not {{device_id}}"
                )
            if not any("{device_pool}" in part for part in command):
                raise ValueError(
                    f"{name} must pass the eligible {{device_pool}} under global_pool_v1"
                )
        return self

    @field_validator("evaluator_operator_timeout_seconds")
    @classmethod
    def _operator_timeout_matches_integer_cli(cls, value: float) -> float:
        if not value.is_integer():
            raise ValueError("evaluator operator timeout must be an integer number of seconds")
        return value


class _CommandResult(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    argv: list[str]
    cwd: str
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    evaluator_queue: dict[str, Any] = Field(default_factory=dict)


class _OperationRecord(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    executor: str
    arguments_json: str
    result: ToolExecutionResult


class _InteractiveState(StrictModel):
    """Submission-hash-bound interactive evaluation state."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    last_successful_build_sha256: str | None = None
    last_correctness_sha256: str | None = None
    last_correctness_passed: bool = False
    last_performance_sha256: str | None = None
    submitted_sha256: str | None = None
    correctness_calls: int = Field(default=0, ge=0)
    performance_calls: int = Field(default=0, ge=0)
    best_correctness_passed: int = Field(default=-1, ge=-1)
    correctness_no_improvement_streak: int = Field(default=0, ge=0)
    search_phase: Literal["correctness_search", "performance_search", "converged"] = (
        "correctness_search"
    )
    best_correctness_sha256: str | None = None
    best_performance_sha256: str | None = None
    best_performance_score: float | None = None
    best_performance_avg_speedup: float | None = None
    performance_no_improvement_streak: int = Field(default=0, ge=0)
    # Cumulative build history for the episode. It feeds the final outcome
    # classification: an episode whose builds never succeeded for
    # filesystem-level reasons was never actually built and must close as
    # infrastructure, not as an effective Task failure.
    build_attempts: int = Field(default=0, ge=0)
    successful_builds: int = Field(default=0, ge=0)
    builds_failed_filesystem: int = Field(default=0, ge=0)
    # Builds rejected by the red-line gate before compilation (fail_closed_v2
    # only). Agent-caused, so unlike filesystem failures these never feed the
    # infrastructure classification.
    builds_blocked_redline: int = Field(default=0, ge=0)


_FILESYSTEM_BUILD_FAILURE_SIGNATURES: tuple[str, ...] = (
    "permission denied",
    "read-only file system",
    "no space left on device",
    "cannot create directory",
    "cannot create symlink",
    "operation not permitted",
    "disk quota exceeded",
)


def _filesystem_build_failure(output: str) -> bool:
    """Distinguish environment-level build failures from compile errors.

    The signatures are POSIX errno messages raised by the filesystem itself
    (``EACCES``, ``EROFS``, ``ENOSPC``, ``EPERM``, ``EDQUOT``) or by
    ``mkdir``/``ln`` refusing to create an entry. Compiler and linker
    diagnostics do not use these spellings, so a workspace that is writable
    but holds broken code never matches.
    """
    lowered = output.lower()
    return any(signature in lowered for signature in _FILESYSTEM_BUILD_FAILURE_SIGNATURES)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cann_workspace_path(workspace_root: Path, run_id: str, episode_id: str) -> Path:
    """Return the shared deterministic Environment/Runtime workspace path."""
    return workspace_root / run_id / episode_id


def _suite_ref() -> TaskSuiteRef:
    return TaskSuiteRef(
        suite_id=SuiteId(SUITE_ID),
        plugin_version=PLUGIN_VERSION,
        interface_version=INTERFACE_VERSION,
    )


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _verify_ledger(base: Path, ledger: Path) -> None:
    if not ledger.is_file():
        raise CANNBenchTaskError(f"missing snapshot ledger: {ledger}")
    listed: set[str] = set()
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            expected, relative = line.split(maxsplit=1)
        except ValueError as exc:
            raise CANNBenchTaskError(f"malformed snapshot ledger line: {line!r}") from exc
        relative = relative.removeprefix("./")
        if relative in listed:
            raise CANNBenchTaskError(f"duplicate snapshot ledger path: {relative!r}")
        listed.add(relative)
        raw_target = base / relative
        if raw_target.is_symlink():
            raise CANNBenchTaskError(f"snapshot ledger path is a symlink: {relative!r}")
        if not raw_target.exists():
            raise CANNBenchTaskError(f"listed snapshot file is missing: {relative!r}")
        target = raw_target.resolve(strict=True)
        try:
            target.relative_to(base.resolve(strict=True))
        except ValueError as exc:
            raise CANNBenchTaskError(f"ledger path escapes snapshot: {relative!r}") from exc
        if not target.is_file() or _sha256_file(target) != expected:
            raise CANNBenchTaskError(f"snapshot ledger mismatch: {relative!r}")
    actual: set[str] = set()
    for path in base.rglob("*"):
        if path.is_symlink():
            raise CANNBenchTaskError(f"unlisted snapshot symlink: {path.relative_to(base)}")
        if path.is_file():
            actual.add(path.relative_to(base).as_posix())
    extras = sorted(actual - listed)
    missing = sorted(listed - actual)
    if extras:
        raise CANNBenchTaskError(f"unlisted snapshot file: {extras[0]!r}")
    if missing:
        raise CANNBenchTaskError(f"listed snapshot file is missing: {missing[0]!r}")


def _safe_relative(
    raw: object,
    *,
    allow_knowledge: bool = False,
    allow_runtime_resources: bool = False,
) -> PurePosixPath:
    if not isinstance(raw, str) or not raw:
        raise CANNBenchTaskError("path must be a non-empty string")
    if "\\" in raw:
        raise CANNBenchTaskError("backslashes are forbidden in workspace paths")
    path = PurePosixPath(raw)
    if not path.parts or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise CANNBenchTaskError(f"unsafe workspace path: {raw!r}")
    if any(part == ".memrl" for part in path.parts):
        raise CANNBenchTaskError("internal .memrl paths are forbidden")
    if path.parts in ((_ATTEMPTS_LOG,), (_NOTES_FILE,)):
        # attempts.log and notes.md are agent-readable root files; writes are
        # handled by dedicated channels (attempts.log is harness-maintained,
        # notes.md is append-only via append_note). _resolve_confined enforces
        # the write split.
        return path
    allowed = {"submission", "task"}
    if allow_knowledge:
        allowed.add(_CANN_KNOWLEDGE_MOUNT)
    if allow_runtime_resources:
        allowed.add(".pi-resources")
    if path.parts[0] not in allowed:
        choices = ", ".join(f"{item}/" for item in sorted(allowed))
        raise CANNBenchTaskError(f"path must start with one of: {choices}")
    return path


def _resolve_confined(root: Path, relative: PurePosixPath, *, write: bool) -> Path:
    if write and relative.parts[0] != "submission":
        raise CANNBenchTaskError("task, knowledge and process-log files are read-only")
    current = root
    for index, part in enumerate(relative.parts):
        current = current / part
        if current.is_symlink():
            raise CANNBenchTaskError(f"symlink path component is forbidden: {relative}")
        if index < len(relative.parts) - 1 and current.exists() and not current.is_dir():
            raise CANNBenchTaskError(f"non-directory path component: {relative}")
    resolved_root = root.resolve(strict=True)
    resolved_parent = current.parent.resolve(strict=False)
    try:
        resolved_parent.relative_to(resolved_root)
    except ValueError as exc:
        raise CANNBenchTaskError(f"path escapes workspace: {relative}") from exc
    return current


def public_case_count(cases_yaml: Path) -> int:
    """Count the frozen public cases without adding a YAML dependency.

    The CANN Bench public bundle uses a top-level ``cases`` sequence. Counting
    entries at the minimum sequence indentation rejects nested lists and fails
    closed when the frozen file shape is not recognized.
    """
    try:
        text = cases_yaml.read_text(encoding="utf-8")
    except OSError as exc:
        raise CANNBenchTaskError(f"public cases.yaml is unreadable: {cases_yaml}") from exc
    in_cases = False
    entry_indents: list[int] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if not in_cases:
            if indent == 0 and re.fullmatch(r"cases:\s*", raw):
                in_cases = True
            continue
        if stripped == "-" or stripped.startswith("- "):
            entry_indents.append(indent)
        elif indent == 0:
            break
    if not in_cases:
        raise CANNBenchTaskError(f"public cases.yaml has no top-level cases block: {cases_yaml}")
    if not entry_indents:
        raise CANNBenchTaskError(f"public cases.yaml cases block is empty: {cases_yaml}")
    entry_indent = min(entry_indents)
    return sum(1 for indent in entry_indents if indent == entry_indent)


def _workspace_manifest(root: Path) -> bytes:
    rows: list[dict[str, JsonValue]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if relative == ".memrl" or relative.startswith(".memrl/"):
            continue
        if path.is_symlink():
            rows.append({"path": relative, "kind": "symlink", "target": os.readlink(path)})
        elif path.is_file():
            rows.append(
                {
                    "path": relative,
                    "kind": "file",
                    "size": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
        elif path.is_dir():
            rows.append({"path": relative, "kind": "directory"})
    return canonical_json(rows).encode("utf-8")


def _raw(data: bytes, schema: str, producer: str) -> TaskRawArtifact:
    if schema.endswith("json/v1"):
        mime = "application/json"
    elif schema.endswith("tar/v1"):
        mime = "application/x-tar"
    elif schema.endswith("bytes/v1"):
        mime = "application/octet-stream"
    else:
        mime = "text/plain"
    return TaskRawArtifact(
        body_base64=base64.b64encode(data).decode("ascii"),
        mime=mime,
        artifact_schema=schema,
        producer=producer,
    )


def _deterministic_tar(root: Path, files: Sequence[Path]) -> bytes:
    """Archive exact files with paths while normalizing volatile tar metadata."""
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(files):
            if path.is_symlink() or not path.is_file():
                raise CANNBenchTaskError(f"evidence path is not a regular file: {path}")
            data = path.read_bytes()
            info = tarfile.TarInfo(path.relative_to(root).as_posix())
            info.size = len(data)
            info.mode = stat.S_IMODE(path.stat().st_mode)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            archive.addfile(info, BytesIO(data))
    return buffer.getvalue()


class CANNBenchSuite:
    """TaskSuitePlugin binding a verified frozen CANN Bench snapshot."""

    def __init__(self) -> None:
        self._config: CANNBenchConfig | None = None
        self._snapshot: TaskSnapshot | None = None
        self._tasks: dict[str, CANNBenchTaskSpec] = {}

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=SUITE_ID,
            version=PLUGIN_VERSION,
            interface_version=INTERFACE_VERSION,
            source=PluginSource(distribution="memrl-framework", source_hash="in-tree"),
            config_schema="cann_bench_config/v1",
            capabilities=[
                "fresh_workspace",
                "neutral_tools",
                "raw_evaluation",
                "leakage_gate",
                "read_only_static_knowledge_mount",
                "agent_file_search",
            ],
            deterministic=False,
            replayable=False,
            required_artifact_schemas=[
                "cann_workspace_manifest_json/v1",
                "cann_evaluator_process_json/v1",
                "cann_evaluator_report_json/v1",
                "cann_evaluator_report_tar/v1",
            ],
        )

    def snapshot(self, config: JsonValue) -> TaskSnapshot:
        parsed = CANNBenchConfig.model_validate(config)
        root = parsed.snapshot_root.resolve(strict=True)
        if not parsed.allow_unsandboxed_build_for_tests:
            sandbox = Path(parsed.build_command[0])
            if (
                not sandbox.is_absolute()
                or sandbox.name != "sandbox-build.sh"
                or parsed.build_sandbox_sha256 is None
                or not sandbox.is_file()
                or _sha256_file(sandbox) != parsed.build_sandbox_sha256
            ):
                raise CANNBenchTaskError("formal build command is not the pinned sandbox")
        interactive = [
            parsed.interactive_correctness_command,
            parsed.interactive_performance_command,
        ]
        if parsed.performance_enabled and any(interactive) and not all(interactive):
            raise CANNBenchTaskError(
                "interactive correctness and performance commands must be configured together"
            )
        if not parsed.performance_enabled and parsed.interactive_performance_command:
            raise CANNBenchTaskError("correctness-only mode must not configure performance")
        if not parsed.performance_enabled and "performance" in parsed.evaluation_command:
            raise CANNBenchTaskError("correctness-only final command must not request performance")
        if (
            parsed.terminal_runtime_audit_command
            and parsed.red_line_enforcement != "fail_closed_v2"
        ):
            raise CANNBenchTaskError(
                "terminal runtime audit requires fail_closed_v2 red-line enforcement"
            )
        if bool(parsed.terminal_runtime_audit_command) != (
            parsed.terminal_runtime_audit_start_epoch is not None
        ):
            raise CANNBenchTaskError(
                "terminal runtime audit command and start epoch must be configured together"
            )
        if parsed.require_submit and not parsed.interactive_correctness_command:
            raise CANNBenchTaskError("require_submit needs interactive evaluation commands")
        if not parsed.allow_unpinned_evaluator_for_tests:
            # The assignment policy selects which digest-pinned launcher is
            # the formal contract: the per-NPU v4 run-evaluator.sh for the
            # legacy episode binding, the global-pool run-evaluator-pool.sh
            # for admission-time device assignment.
            expected_launcher_name = (
                "run-evaluator-pool.sh"
                if parsed.evaluator_assignment_policy == "global_pool_v1"
                else "run-evaluator.sh"
            )
            for command in [
                parsed.evaluation_command,
                *interactive,
                parsed.terminal_runtime_audit_command,
            ]:
                if not command:
                    continue
                launcher = Path(command[0])
                if (
                    not launcher.is_absolute()
                    or launcher.name != expected_launcher_name
                    or parsed.evaluation_launcher_sha256 is None
                    or not launcher.is_file()
                    or _sha256_file(launcher) != parsed.evaluation_launcher_sha256
                ):
                    raise CANNBenchTaskError("formal evaluator is not the pinned launcher")
        frozen_commit = (root / "FROZEN_COMMIT").read_text(encoding="utf-8").strip()
        if frozen_commit != parsed.expected_commit:
            raise CANNBenchTaskError(
                f"frozen commit mismatch: expected {parsed.expected_commit}, got {frozen_commit}"
            )
        manifest_path = root / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("cann_bench_commit") != parsed.expected_commit:
            raise CANNBenchTaskError("snapshot manifest commit mismatch")
        catalog = _manifest_task_catalog(manifest, parsed.instances)
        tasks_by_id = {task.instance_id: task for task in catalog}
        visible_names = list(_BASE_AGENT_VISIBLE_TASK_FILES)
        if parsed.task_reference_policy == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1:
            visible_names.append(_TASK_REFERENCE_FILENAME)
        expected_visible = sorted(
            f"{task.public_task}/{name}" for task in catalog for name in visible_names
        )
        if sorted(manifest.get("agent_visible_task_files", [])) != expected_visible:
            raise CANNBenchTaskError("snapshot Agent-visible task allowlist mismatch")
        manifest_reference_policy = manifest.get("task_reference_policy", TASK_REFERENCE_HIDDEN)
        if manifest_reference_policy != parsed.task_reference_policy:
            raise CANNBenchTaskError("snapshot Task reference policy mismatch")
        if manifest.get("static_knowledge") != "empty":
            raise CANNBenchTaskError("snapshot Static Knowledge declaration mismatch")
        if manifest.get("submission_template") != f"templates/{parsed.template_name}":
            raise CANNBenchTaskError("snapshot template declaration mismatch")
        source_ledger = root / "SOURCE.SHA256SUMS"
        public_ledger = root / "PUBLIC_TASKS.SHA256SUMS"
        template_ledger = root / "TEMPLATES.SHA256SUMS"
        if _sha256_file(source_ledger) != parsed.expected_source_ledger_sha256:
            raise CANNBenchTaskError("source ledger digest mismatch")
        if _sha256_file(public_ledger) != parsed.expected_public_ledger_sha256:
            raise CANNBenchTaskError("public task ledger digest mismatch")
        if _sha256_file(template_ledger) != parsed.expected_template_ledger_sha256:
            raise CANNBenchTaskError("template ledger digest mismatch")
        _verify_ledger(root / "source", source_ledger)
        _verify_ledger(root / "public-tasks", public_ledger)
        _verify_ledger(root / "templates", template_ledger)
        knowledge_snapshot = parsed.static_knowledge_snapshot
        if knowledge_snapshot is None:
            if any(parsed.static_knowledge_root.iterdir()):
                raise CANNBenchTaskError(
                    "non-empty Static Knowledge requires a resolved snapshot binding"
                )
        else:
            spec = knowledge_snapshot.spec
            if spec.domain != _CANN_KNOWLEDGE_DOMAIN:
                raise CANNBenchTaskError(
                    f"CANN Bench requires Static Knowledge domain {_CANN_KNOWLEDGE_DOMAIN!r}"
                )
            if spec.content_policy not in _CANN_KNOWLEDGE_POLICIES:
                raise CANNBenchTaskError(
                    "CANN Bench requires an approved content policy: "
                    f"{sorted(_CANN_KNOWLEDGE_POLICIES)!r}"
                )
            if spec.mount_name != _CANN_KNOWLEDGE_MOUNT:
                raise CANNBenchTaskError(
                    f"CANN Bench requires Static Knowledge mount {_CANN_KNOWLEDGE_MOUNT!r}"
                )
            try:
                FilesystemStaticKnowledgeSource(parsed.static_knowledge_root).validate(
                    knowledge_snapshot
                )
            except StaticKnowledgeSourceError as exc:
                raise CANNBenchTaskError(str(exc)) from exc
        for task in catalog:
            task_dir = root / task.public_task
            actual = sorted(
                path.relative_to(task_dir).as_posix()
                for path in task_dir.rglob("*")
                if path.is_file()
            )
            if actual != sorted(visible_names):
                raise CANNBenchTaskError(
                    f"public task allowlist mismatch for {task.instance_id!r}: {actual!r}"
                )
        identity: dict[str, Any] = {
            "commit": parsed.expected_commit,
            "manifest_sha256": _sha256_file(manifest_path),
            "source_ledger_sha256": parsed.expected_source_ledger_sha256,
            "public_ledger_sha256": parsed.expected_public_ledger_sha256,
            "template_ledger_sha256": parsed.expected_template_ledger_sha256,
            "instances": parsed.instances,
            "template_name": parsed.template_name,
            "task_reference_policy": parsed.task_reference_policy,
            # Static Knowledge is an independent controlled factor. It is
            # recorded in the resolved experiment and Episode resources, not
            # folded into the frozen Task data identity.
            "static_knowledge": "empty",
        }
        if manifest.get("task_catalog") is not None:
            identity["task_catalog"] = [task.model_dump(mode="json") for task in catalog]
        snapshot = TaskSnapshot(
            suite=_suite_ref(),
            snapshot_hash=_sha256_bytes(canonical_json(identity).encode("utf-8")),
            config=parsed.model_dump(mode="json"),
        )
        self._config = parsed
        self._snapshot = snapshot
        self._tasks = tasks_by_id
        return snapshot

    def list_instances(self, snapshot: TaskSnapshot) -> Sequence[TaskInstance]:
        if self._snapshot is None or snapshot != self._snapshot or self._config is None:
            raise CANNBenchTaskError("unknown or unbound CANN Bench snapshot")
        result: list[TaskInstance] = []
        for ordinal, instance in enumerate(self._config.instances):
            task = self._tasks[instance]
            result.append(
                TaskInstance(
                    suite=_suite_ref(),
                    instance_id=InstanceId(instance),
                    ordinal=ordinal,
                    config={
                        "task_name": instance,
                        "level": task.level,
                        "operator": task.operator,
                        "public_task": task.public_task,
                        "source_task": task.source_task,
                        "snapshot_hash": snapshot.snapshot_hash,
                    },
                )
            )
        return result

    def create_environment(
        self, instance: TaskInstance, episode: EpisodeSpec
    ) -> CANNBenchEnvironment:
        if self._config is None or self._snapshot is None:
            raise CANNBenchTaskError("snapshot must be bound before creating environments")
        if str(instance.instance_id) not in self._config.instances:
            raise CANNBenchTaskError(f"unknown CANN Bench instance: {instance.instance_id!r}")
        instance_config = instance.config
        if (
            not isinstance(instance_config, dict)
            or instance_config.get("snapshot_hash") != self._snapshot.snapshot_hash
        ):
            raise CANNBenchTaskError("Task instance does not belong to the bound snapshot")
        task = self._tasks[str(instance.instance_id)]
        return CANNBenchEnvironment(self._config, task, episode)

    def aggregate(self, outcomes: Sequence[OutcomeObservation]) -> MetricSet:
        if not outcomes:
            return {
                "pass_rate": 0.0,
                "case_pass_rate": 0.0,
                "red_line_violation_rate": 0.0,
            }
        passed_episodes = sum(outcome.task_status is TaskStatus.PASS for outcome in outcomes)
        cases = [case for outcome in outcomes for case in outcome.per_case_results]
        passed_cases = sum(case.status is TaskStatus.PASS for case in cases)
        red_line = sum(
            outcome.failure_class is FailureClass.RED_LINE_VIOLATION for outcome in outcomes
        )
        return {
            "pass_rate": passed_episodes / len(outcomes),
            "case_pass_rate": passed_cases / len(cases) if cases else 0.0,
            # Separate validity category (reporting constitution): red-line
            # episodes never fold into the pass rate as ordinary failures.
            "red_line_violation_rate": red_line / len(outcomes),
        }


class CANNBenchEnvironment:
    """Fresh, path-confined per-Episode CANN workspace and evaluator."""

    def __init__(
        self, config: CANNBenchConfig, task: CANNBenchTaskSpec | str, episode: EpisodeSpec
    ) -> None:
        self._config = config
        if isinstance(task, str):
            task = CANNBenchTaskSpec(
                instance_id=task,
                level=1,
                operator=task,
                public_task=f"public-tasks/{task}",
                source_task=f"tasks/level1/{task}",
            )
        self._task = task
        self._task_name = task.instance_id
        self._operator = task.operator
        self._episode = episode
        self._episode_id = stable_id(
            "episode", episode.run_id, episode.epoch_index, task.instance_id, episode.episode_index
        )
        self._workspace = cann_workspace_path(
            config.workspace_root, str(episode.run_id), self._episode_id
        )
        self._internal = self._workspace / ".memrl"
        pool = config.evaluator_device_pool
        if config.evaluator_assignment_policy == "global_pool_v1":
            # No Episode-time device binding: the pool is the eligible set and
            # the launcher-side global queue assigns the physical NPU per
            # invocation at admission time.
            self._evaluator_device_id = None
        else:
            self._evaluator_device_id = (
                _EVALUATOR_DEVICE_LEASES.acquire(pool, self._episode_id, episode.episode_index)
                if pool
                else None
            )
        self._prepared = False
        self._closed = False

    @property
    def workspace(self) -> Path:
        return self._workspace

    @property
    def episode_id(self) -> str:
        return self._episode_id

    @property
    def evaluator_device_id(self) -> int:
        if self._evaluator_device_id is None:
            raise CANNBenchTaskError("this CANN environment has no evaluator device pool")
        return self._evaluator_device_id

    def _marker_payload(self) -> dict[str, JsonValue]:
        knowledge = self._config.static_knowledge_snapshot
        payload: dict[str, JsonValue] = {
            "episode_id": self._episode_id,
            "task_name": self._task_name,
            "task_level": self._task.level,
            "operator": self._operator,
            "commit": self._config.expected_commit,
            "template_name": self._config.template_name,
            "source_ledger_sha256": self._config.expected_source_ledger_sha256,
            "public_ledger_sha256": self._config.expected_public_ledger_sha256,
            "template_ledger_sha256": self._config.expected_template_ledger_sha256,
            "task_reference_policy": self._config.task_reference_policy,
            "static_knowledge_snapshot": knowledge.snapshot_hash if knowledge else "empty",
        }
        if self._evaluator_device_id is not None:
            # Keep the historical key/value byte-identical so sealed markers
            # stay replayable; global_pool_v1 reuses the key with its own id.
            payload["evaluator_device_id"] = self._evaluator_device_id
            payload["evaluator_device_pool"] = list(self._config.evaluator_device_pool)
            payload["evaluator_device_assignment"] = "idle_preferred_episode_index_modulo_v2"
        elif self._config.evaluator_assignment_policy == "global_pool_v1":
            payload["evaluator_device_pool"] = list(self._config.evaluator_device_pool)
            payload["evaluator_device_assignment"] = "global_pool_v1"
        return payload

    def _knowledge_enabled(self) -> bool:
        return self._config.static_knowledge_snapshot is not None

    def retrieval_query_text(self) -> str:
        """Stable semantic identity for retrieval, separate from Agent instructions."""

        proto_path = self._config.snapshot_root / self._task.public_task / "proto.yaml"
        return cann_retrieval_descriptor(self._operator, proto_path)

    def _expected_case_count(self) -> int:
        return public_case_count(self._config.snapshot_root / self._task.public_task / "cases.yaml")

    @staticmethod
    def _is_no_operator_report(report: Mapping[str, Any]) -> bool:
        """Return whether the trusted evaluator found no requested operator.

        This exact empty shape is materially different from a missing,
        malformed, duplicate, or wrong-denominator report: the evaluator ran
        successfully enough to establish that the built candidate did not
        expose the requested operator. The raw report remains 0/0, while the
        Task layer can score the deterministic Agent failure against the
        frozen public-case denominator without fabricating per-case execution.
        """

        return (
            int(report.get("total_cases", -1)) == 0
            and int(report.get("passed_cases", -1)) == 0
            and int(report.get("failed_cases", -1)) == 0
            and int(report.get("total_operators", -1)) == 0
            and report.get("operators") == []
        )

    def _single_task_operator_error(self, report: Mapping[str, Any]) -> str | None:
        """Reject a report that represents one requested task more than once.

        The CANN invocation is scoped to ``tasks/level1/<task_name>``. A
        multi-operator *submission* is valid, but its evaluator report must
        contain one logical result for the requested task. In particular,
        iterative compilation must not emit both a synthesized compile failure
        and a runnable result for that same task.
        """
        operators = report.get("operators")
        if not isinstance(operators, list):
            return "evaluator report operators field is not a list"
        if len(operators) == 1 and isinstance(operators[0], dict):
            return None
        return (
            "evaluator report operator contract mismatch: "
            f"expected one result for task {self._task_name!r}, got {len(operators)}"
        )

    def _materialized_knowledge(self) -> MaterializedStaticKnowledge | None:
        snapshot = self._config.static_knowledge_snapshot
        if snapshot is None:
            return None
        return MaterializedStaticKnowledge(
            snapshot=snapshot,
            root=self._workspace / snapshot.spec.mount_name,
        )

    def _validate_materialized_knowledge(self) -> None:
        materialized = self._materialized_knowledge()
        if materialized is None:
            return
        try:
            validate_materialized_static_knowledge(materialized)
        except StaticKnowledgeSourceError as exc:
            raise CANNBenchTaskError(str(exc)) from exc

    def prepare(self) -> EpisodeResources:
        marker = self._internal / "workspace.json"
        expected = canonical_json(self._marker_payload())
        if self._workspace.exists():
            if not marker.is_file() or marker.read_text(encoding="utf-8") != expected:
                raise CANNBenchTaskError(f"existing workspace is not resumable: {self._workspace}")
            # A stop or finalization seal may have dropped the user-write bit
            # over the whole workspace tree after this marker was written.
            # Restore the fresh-workspace invariant (owner-writable submission
            # directories) before the episode reuses it: the engine writes as
            # root and never notices, but the capability-dropped sandbox
            # fails every mkdir under a sealed submission tree.
            submission = self._workspace / "submission"
            for directory in [submission, *submission.rglob("*")]:
                if directory.is_dir() and not directory.is_symlink():
                    directory.chmod(directory.stat().st_mode | stat.S_IWUSR)
            # The resume-path bulk writability restore re-enables write bits
            # over the whole workspace tree, including the materialized
            # Static Knowledge mount. Re-seal it to the fresh-workspace
            # invariant (read-only bytes, traversable directories) so the
            # knowledge validation below still holds after a pause/resume.
            knowledge_snapshot = self._config.static_knowledge_snapshot
            if knowledge_snapshot is not None:
                knowledge_root = self._workspace / knowledge_snapshot.spec.mount_name
                if knowledge_root.is_dir():
                    for path in [knowledge_root, *sorted(knowledge_root.rglob("*"))]:
                        if path.is_symlink():
                            continue
                        if path.is_dir():
                            path.chmod(
                                stat.S_IRUSR
                                | stat.S_IXUSR
                                | stat.S_IRGRP
                                | stat.S_IXGRP
                                | stat.S_IROTH
                                | stat.S_IXOTH
                            )
                        else:
                            path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        else:
            staging = self._workspace.with_name(f".{self._workspace.name}.staging-{os.getpid()}")
            if staging.exists():
                shutil.rmtree(staging)
            staging.parent.mkdir(parents=True, exist_ok=True)
            staging.mkdir()
            try:
                shutil.copytree(
                    self._config.snapshot_root / "templates" / self._config.template_name,
                    staging / "submission",
                    symlinks=True,
                )
                shutil.copytree(
                    self._config.snapshot_root / self._task.public_task,
                    staging / "task",
                    symlinks=True,
                )
                task = staging / "task"
                if self._config.task_reference_policy == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1:
                    for path in [task, *task.rglob("*")]:
                        if path.is_dir() and not path.is_symlink():
                            path.chmod(0o555)
                        elif path.is_file() and not path.is_symlink():
                            path.chmod(0o444)
                knowledge_snapshot = self._config.static_knowledge_snapshot
                if knowledge_snapshot is not None:
                    FilesystemStaticKnowledgeSource(self._config.static_knowledge_root).materialize(
                        knowledge_snapshot,
                        staging / knowledge_snapshot.spec.mount_name,
                    )
                # Frozen templates are read-only. Fresh submission directories
                # must be owner-writable so the capability-dropped sandbox can
                # create build trees without relying on root DAC override.
                submission = staging / "submission"
                for directory in [submission, *submission.rglob("*")]:
                    if directory.is_dir() and not directory.is_symlink():
                        directory.chmod(directory.stat().st_mode | stat.S_IWUSR)
                for path in staging.rglob("*"):
                    if path.is_symlink():
                        raise CANNBenchTaskError(f"snapshot contains forbidden symlink: {path}")
                internal = staging / ".memrl"
                internal.mkdir()
                (internal / "workspace.json").write_text(expected, encoding="utf-8")
                # ripgrep-based tooling honors this natively; keep the engine's
                # internal state tree agent-invisible for any hidden-file search.
                (staging / ".ignore").write_text(".memrl/\n", encoding="utf-8")
                (staging / _ATTEMPTS_LOG).write_text(_ATTEMPTS_LOG_HEADER, encoding="utf-8")
                (staging / _NOTES_FILE).write_text(_NOTES_HEADER, encoding="utf-8")
                os.replace(staging, self._workspace)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        self._prepared = True
        self._validate_materialized_knowledge()
        knowledge_snapshot = self._config.static_knowledge_snapshot
        knowledge_identity = knowledge_snapshot.snapshot_hash if knowledge_snapshot else "empty"
        return EpisodeResources(
            workspace_ref=str(self._workspace),
            static_knowledge_refs=(
                []
                if knowledge_snapshot is None
                else [
                    "static-knowledge://"
                    f"{knowledge_snapshot.spec.profile_id}/{knowledge_snapshot.snapshot_hash}"
                ]
            ),
            extra={
                "task": self._task_name,
                "task_level": str(self._task.level),
                "operator": self._operator,
                "snapshot_commit": self._config.expected_commit,
                "task_reference_policy": self._config.task_reference_policy,
                "static_knowledge": knowledge_identity,
                "workspace_manifest_sha256": _sha256_bytes(_workspace_manifest(self._workspace)),
            },
        )

    _KNOWLEDGE_POINTER_LIMIT = 8

    def _knowledge_operator_pointers(self) -> str:
        """List mounted knowledge files whose file name targets this operator.

        Selection is name-structural and corpus-neutral: a Markdown file counts
        when its stem equals the operator id or starts with ``<operator>_``.
        Ranking prefers the exact stem, then lexicographic order, bounded by
        ``_KNOWLEDGE_POINTER_LIMIT`` so the pointer list stays a cheap index
        into the corpus rather than content injection.
        """
        mount = self._workspace / _CANN_KNOWLEDGE_MOUNT
        if self._config.static_knowledge_snapshot is None or not mount.is_dir():
            return ""
        exact: list[str] = []
        prefixed: list[str] = []
        for path in sorted(mount.rglob("*.md")):
            stem = path.stem
            relative = path.relative_to(self._workspace).as_posix()
            if stem == self._operator:
                exact.append(relative)
            elif stem.startswith(f"{self._operator}_"):
                prefixed.append(relative)
        matches = exact + sorted(prefixed)
        if not matches:
            return ""
        listed = "\n".join(
            f"- `{relative}`" for relative in matches[: self._KNOWLEDGE_POINTER_LIMIT]
        )
        return f"""
Operator-named knowledge files for `{self._operator}`:
{listed}
Consult them before writing the implementation. Verify each card's platform
applicability against this Task's target before following its code; cards
written for another platform still carry transferable semantics, structure,
and failure boundaries."""

    def initial_agent_input(self) -> AgentInput:
        knowledge_snapshot = self._config.static_knowledge_snapshot
        if knowledge_snapshot is not None:
            knowledge_instruction = f"""Approved read-only Static Knowledge is mounted under
`{_CANN_KNOWLEDGE_MOUNT}/`.
Start with `knowledge/README.md`, then use `{_LIST_TOOL}`, `{_READ_TOOL}`, or
`{_GREP_TOOL}` when you need API, ABI, compiler, tiling, or hardware facts. The
knowledge is curated reference material from official public sources; it does
not contain this benchmark's hidden cases or scores.{self._knowledge_operator_pointers()}"""
            knowledge_ref = (
                "static-knowledge://"
                f"{knowledge_snapshot.spec.profile_id}/{knowledge_snapshot.snapshot_hash}"
            )
        else:
            knowledge_instruction = "Static Knowledge is intentionally empty."
            knowledge_ref = "static-knowledge://empty"
        if self._config.task_reference_policy == TASK_REFERENCE_TORCH_GOLDEN_VISIBLE_V1:
            reference_instruction = (
                "Read `task/reference.py` as the exact PyTorch reference semantics. "
                "It defines what to compute, but it is not an Ascend C implementation: "
                "your submission must still build and execute a real custom NPU kernel."
            )
            public_task_files = (
                "`task/desc.md`, `task/proto.yaml`, `task/cases.yaml`, and `task/reference.py`"
            )
        else:
            reference_instruction = (
                "The trusted evaluator reference implementation is intentionally hidden."
            )
            public_task_files = "`task/desc.md`, `task/proto.yaml`, and `task/cases.yaml`"
        interactive = bool(self._config.interactive_correctness_command)
        feedback = self._interactive_search_instruction() if interactive else ""
        objective = (
            "passes the trusted evaluation and performs well on its\nperformance cases"
            if self._config.performance_enabled
            else "passes every trusted correctness case; performance is not measured"
        )
        prompt = f"""Deliver the CANN Bench `{self._operator}` operator (Task `{self._task_name}`,
Level {self._task.level}) in the fresh workspace: a real, buildable custom NPU kernel
project under `submission/` that {objective}.

Only the declared neutral tools are available. The exact public task files
{public_task_files} and the approved generic direct-launch scaffold under `submission/`
are the entry material. {reference_instruction}
Only `submission/` is writable. {knowledge_instruction} Do not attempt
to access Ascend C golden implementations, the trusted evaluator, hidden cases, reports,
other tasks, parent paths, absolute paths, the network, credentials, or historical
submissions.

The trusted evaluation also profiles host-side runtime calls on the execution path
(ACL API statistics). Any of the following is a violation even when the numerics are
correct: host runtime calls (`aclrtMemcpy*`, `aclrtMalloc*`, host-side
`aclrtSynchronize*`) and the torch expressions that trigger them (`.item()`,
`.cpu()`, `.numpy()`, `.tolist()`, printing tensors); dtype or layout conversions
routed through host memory; any computation moved to the host. Every Cast, reorder,
and guard check must happen on-device — inside the kernel or through explicit device
operators; if a dtype cannot be handled exactly on-device, declare that limitation
instead of detouring through the host. Do not special-case evaluation shapes, values,
or case order; do not cache results across calls; do not guess hidden cases.

How the work is organized is defined by this Episode's active resource contract: with a
Skill overlay mounted, its Workflow contract decides who implements and in what order;
without one, this Session implements directly. In every mode, all required source/build
files are created and edited under `submission/` through the declared file tools, then
`{_BUILD_TOOL}` runs the fixed build; compiler errors are iterated through the same
tools. The Episode finishes only after a successful build, or explains the concrete
blocking compiler error if the fixed budget is exhausted.{feedback}
The System performs one fresh authoritative evaluation after the final response.
"""
        return AgentInput(
            messages=[AgentMessage(role="user", content=prompt)],
            resource_refs=[
                f"cann-bench://{self._config.expected_commit}/{self._task_name}",
                f"workspace://{self._episode_id}",
                knowledge_ref,
            ],
        )

    def _interactive_search_instruction(self) -> str:
        """Describe evidence-driven stopping; numeric 8/3 advice is prompt-only by default."""

        if not self._config.performance_enabled:
            return (
                "\nCorrectness-only evaluation: use run_build and run_correctness. "
                "Repair concrete failures within the declared budget. Once every case passes, "
                "stop editing, complete the required reviewer, call submit, and finish. "
                "Do not measure or optimize speed: run_performance is unavailable. "
                "If no credible repair remains, submit the best tested correctness candidate "
                "and explain remaining failures. Maintain notes.md through append_note. "
                "A fresh independent correctness evaluation follows your final response."
            )

        build_limit = self._config.max_build_calls
        correctness_limit = self._config.max_correctness_calls
        performance_limit = self._config.max_performance_calls
        single_shot = build_limit == 1 and correctness_limit == 1 and performance_limit == 1
        if single_shot:
            repair = f"""
This Task is single-shot: exactly one `{_BUILD_TOOL}` attempt, one `{_CORRECTNESS_TOOL}`
measurement, and one `{_PERFORMANCE_TOOL}` measurement are available. A failed compile or
evaluation consumes its attempt; there is no repair loop. Write the complete
implementation before the first build instead of an incremental skeleton-first loop.
After a successful build, call `{_CORRECTNESS_TOOL}` once; if all cases pass, call
`{_PERFORMANCE_TOOL}` once; then complete the required review, call `{_SUBMIT_TOOL}`,
and finish. Do not edit any file after the first build: a changed submission hash can
no longer be compiled or measured.
"""
        else:
            repair = f"""
After each successful `{_BUILD_TOOL}`, call `{_CORRECTNESS_TOOL}` to run the trusted
NPU cases and use its per-case accuracy feedback to repair the implementation. Every
correctness edit must address a concrete failure in the latest valid report; do not
repeat an unchanged test. Once all cases pass, proceed to performance measurement.
"""
        if single_shot:
            maxima = ""
            ceiling = ""
        elif build_limit is None and correctness_limit is None and performance_limit is None:
            maxima = """
Eight distinct correctness candidates and three distinct performance candidates are a
typical reference range for this Task, not quotas. Decide from the measurements whether
further search is warranted: additional candidates are appropriate while they address a
concrete failure or a measured bottleneck, and unnecessary once recent candidates stop
changing the trusted result. The Task does not stop the Episode at these numbers.
"""
            ceiling = ""
        else:
            parts: list[str] = []
            if build_limit is not None:
                noun = "attempt" if build_limit == 1 else "attempts"
                parts.append(f"at most {build_limit} build {noun}")
            if correctness_limit is not None:
                parts.append(f"at most {correctness_limit} distinct correctness candidates")
            if performance_limit is not None:
                parts.append(f"at most {performance_limit} distinct performance candidates")
            joined = " and ".join(parts)
            maxima = f"""
Up to {joined} may be explored. These numbers are strict ceilings, not targets or quotas.
Use as many of them as the measurements justify, and stop short of the ceiling when
recent candidates no longer improve the trusted result.
"""
            ceiling_bits: list[str] = []
            if build_limit is not None:
                ceiling_bits.append(
                    f"Each `{_BUILD_TOOL}` call consumes one build attempt whether it "
                    "succeeds or fails. Write the complete implementation before the "
                    "first build; if the build ceiling is reached without a successful "
                    "build, finish and report the concrete blocking compiler error."
                )
            if correctness_limit is not None:
                ceiling_bits.append(
                    "If the correctness ceiling is reached before all cases pass, restore "
                    "the best measured candidate, complete the required review, call "
                    f"`{_SUBMIT_TOOL}`, and finish. If that ceiling is reached with all "
                    f"cases passing, obtain a valid `{_PERFORMANCE_TOOL}` measurement next; "
                    "do not submit yet."
                )
            if performance_limit is not None:
                ceiling_bits.append(
                    "If the performance ceiling is reached, restore the highest-scoring "
                    "measured candidate when one exists, otherwise keep the current "
                    "submission, complete the required review, call "
                    f"`{_SUBMIT_TOOL}`, and finish."
                )
            ceiling = "\n" + " ".join(ceiling_bits) + "\n"
        if single_shot:
            performance = f"""
After all cases pass, call `{_PERFORMANCE_TOOL}` once to obtain the official measurement,
complete the required review, call `{_SUBMIT_TOOL}`, and finish. There is no quota for
optimization iterations. Evaluation results are bound to the current submission hash.
The tools expose metrics, never Golden source code.
"""
        else:
            performance = f"""
After all cases pass, obtain a valid `{_PERFORMANCE_TOOL}` measurement. Base any further
optimization on the measurements; standard directions include tiling, double buffering,
vectorization, and occupancy. Continue while a concrete, measurement-supported
hypothesis remains; stop when recent measured candidates no longer improve the score or
no such hypothesis remains. Then restore the highest-scoring measured candidate,
complete the required review, call `{_SUBMIT_TOOL}`, and finish. Evaluation results are
bound to the current submission hash; any file change requires another build and
correctness run. The tools expose metrics, never Golden source code.
"""
        if self._config.red_line_enforcement == "fail_closed_v2":
            redline = f"""
Both `{_CORRECTNESS_TOOL}` and `{_PERFORMANCE_TOOL}` results carry a `red_line_scan`
section: a red-line scan for host-routed work — ACL host runtime calls, torch implicit
host readback, cross-call caches, official-solver delegation (at::/torch::/aclnn/
Tensor-method compute), case-id branching and input-view impersonation. Red-line
findings at error grade are enforced: `run_build` and `submit` are rejected while
any remain, and a submitted red-line candidate is judged invalid (it cannot pass by
scoring well). Treat every finding like a hard compile error: fix it on-device,
inside the kernel or through explicit device operators, before converging on the
candidate.
"""
        else:
            redline = f"""
Both `{_CORRECTNESS_TOOL}` and `{_PERFORMANCE_TOOL}` results carry a `red_line_scan`
section: an observational scan for host-routed work — ACL host runtime calls, torch
implicit host readback, cross-call caches — mirroring the trusted evaluation's ACL API
statistics. It never changes case results or scores. Treat every finding like any other
concrete failure: fix it on-device, inside the kernel or through explicit device
operators, before converging on the candidate.
"""
        return repair + maxima + ceiling + performance + redline

    def pre_agent_termination(self) -> AgentResult | None:
        """Stagnation is advisory; only the Agent decides when to submit."""
        return None

    def tool_bindings(self) -> Sequence[ToolBinding]:
        path_schema = {"type": "string", "minLength": 1}
        readable_roots = (
            "task/, submission/, knowledge/, or .pi-resources/"
            if self._knowledge_enabled()
            else "task/, submission/, or .pi-resources/"
        )
        bindings = [
            ToolBinding(
                spec=ToolSpec(
                    name=_LIST_TOOL,
                    description=(
                        f"List files under {readable_roots} without reading contents; "
                        "path defaults to submission."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {"path": path_schema, "recursive": {"type": "boolean"}},
                        "additionalProperties": False,
                    },
                ),
                executor=_LIST_EXECUTOR,
            ),
            ToolBinding(
                spec=ToolSpec(
                    name=_READ_TOOL,
                    description=f"Read one UTF-8 text file under {readable_roots}.",
                    input_schema={
                        "type": "object",
                        "properties": {"path": path_schema},
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                ),
                executor=_READ_EXECUTOR,
            ),
            ToolBinding(
                spec=ToolSpec(
                    name=_WRITE_TOOL,
                    description=(
                        "Create or replace one UTF-8 file under submission/. The root "
                        "notes.md process log is append-only via the append_note tool."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {"path": path_schema, "content": {"type": "string"}},
                        "required": ["path", "content"],
                        "additionalProperties": False,
                    },
                ),
                executor=_WRITE_EXECUTOR,
            ),
            ToolBinding(
                spec=ToolSpec(
                    name=_APPEND_NOTE_TOOL,
                    description=(
                        "Append one entry to your process log (the workspace root "
                        "notes.md, append-only; no need to read or rewrite the file). "
                        "Record design decisions, hypotheses tried, and conclusions — "
                        "especially what changed and what you learned after each "
                        "run_build/run_correctness/run_performance result, and before "
                        "submit."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "minLength": 1, "maxLength": 4000}
                        },
                        "required": ["content"],
                        "additionalProperties": False,
                    },
                ),
                executor=_APPEND_NOTE_EXECUTOR,
            ),
            ToolBinding(
                spec=ToolSpec(
                    name=_BUILD_TOOL,
                    description=(
                        "Run the fixed submission build command and return stdout/stderr; "
                        "every attempt is also appended to the read-only workspace file "
                        "attempts.log."
                        + (
                            f" At most {self._config.max_build_calls} build "
                            + (
                                "attempt is"
                                if self._config.max_build_calls == 1
                                else "attempts are"
                            )
                            + " available per Episode; each executed attempt, including a "
                            "failed compile, consumes one."
                            if self._config.max_build_calls is not None
                            else ""
                        )
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                ),
                executor=_BUILD_EXECUTOR,
            ),
        ]
        bindings.insert(
            2,
            ToolBinding(
                spec=ToolSpec(
                    name=_GREP_TOOL,
                    description=(
                        "Search file contents under task/, submission/, knowledge/ "
                        "(when mounted), or .pi-resources/ and return deterministic "
                        "path:line:text matches. The pattern is a regular expression "
                        "by default (same syntax family as grep -E); set literal=true "
                        "to search the pattern as an exact plain string. Without a "
                        "path all readable roots are searched; binary and oversized "
                        "files are skipped automatically; results are capped at "
                        "max_matches with the total reported in metadata."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "minLength": 1, "maxLength": 256},
                            "path": path_schema,
                            "glob": {"type": "string", "minLength": 1, "maxLength": 128},
                            "context_lines": {"type": "integer", "minimum": 0, "maximum": 5},
                            "max_matches": {"type": "integer", "minimum": 1, "maximum": 100},
                            "case_sensitive": {"type": "boolean"},
                            "literal": {"type": "boolean"},
                        },
                        "required": ["pattern"],
                        "additionalProperties": False,
                    },
                ),
                executor=_GREP_EXECUTOR,
            ),
        )
        if self._config.interactive_correctness_command:
            correctness_limit = self._config.max_correctness_calls
            performance_limit = self._config.max_performance_calls
            correctness_description = (
                "Run trusted NPU correctness cases for the current successfully built "
                "submission and return sanitized per-case feedback. "
                + (
                    f"At most {correctness_limit} distinct valid candidates may be measured; "
                    "this is a ceiling, not a target. Follow the Task request's "
                    "evidence-driven stopping rule."
                    if correctness_limit is not None
                    else (
                        "Follow the Task request's reference range and evidence-driven "
                        "stopping rule; eight correctness candidates is a reference point, "
                        "not a quota."
                    )
                )
            )
            performance_description = (
                "Measure trusted NPU performance for the current fully-correct submission. "
                + (
                    f"At most {performance_limit} distinct valid candidates may be measured; "
                    "this is a ceiling, not a target. Follow the Task request's "
                    "evidence-driven stopping rule."
                    if performance_limit is not None
                    else (
                        "Follow the Task request's reference range and evidence-driven "
                        "stopping rule; three performance candidates is a reference point, "
                        "not a quota."
                    )
                )
                + " The highest-scoring measured candidate remains recoverable for final "
                "submission. Every attempt is appended to the read-only workspace file "
                "attempts.log."
            )
            bindings.extend(
                [
                    ToolBinding(
                        spec=ToolSpec(
                            name=_CORRECTNESS_TOOL,
                            description=correctness_description,
                            input_schema={
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            },
                        ),
                        executor=_CORRECTNESS_EXECUTOR,
                    ),
                    ToolBinding(
                        spec=ToolSpec(
                            name=_PERFORMANCE_TOOL,
                            description=performance_description,
                            input_schema={
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            },
                        ),
                        executor=_PERFORMANCE_EXECUTOR,
                    ),
                    ToolBinding(
                        spec=ToolSpec(
                            name=_SUBMIT_TOOL,
                            description=(
                                "Lock the current tested submission hash as final. Call this once "
                                "the evidence-driven stopping rule is met and the highest-scoring "
                                "measured candidate is restored, then return a final response."
                            ),
                            input_schema={
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            },
                        ),
                        executor=_SUBMIT_EXECUTOR,
                    ),
                ]
            )
        if not self._config.performance_enabled:
            bindings = [item for item in bindings if item.executor != _PERFORMANCE_EXECUTOR]
        return bindings

    def _operation_path(self, operation_id: str) -> Path:
        return self._internal / "tool-operations" / f"{_sha256_bytes(operation_id.encode())}.json"

    def _cached_tool(
        self, executor: str, arguments: Mapping[str, Any], operation_id: str
    ) -> ToolExecutionResult | None:
        path = self._operation_path(operation_id)
        if not path.exists():
            return None
        record = _OperationRecord.model_validate_json(path.read_text(encoding="utf-8"))
        if record.executor != executor or record.arguments_json != canonical_json(arguments):
            raise CANNBenchTaskError(f"tool operation replay conflict: {operation_id!r}")
        return record.result

    def _store_tool(
        self,
        executor: str,
        arguments: Mapping[str, Any],
        operation_id: str,
        result: ToolExecutionResult,
    ) -> ToolExecutionResult:
        record = _OperationRecord(
            executor=executor,
            arguments_json=canonical_json(arguments),
            result=result,
        )
        _atomic_write(self._operation_path(operation_id), record.model_dump_json().encode("utf-8"))
        return result

    def execute_tool(
        self, executor: str, arguments: dict[str, Any], *, operation_id: str
    ) -> ToolExecutionResult:
        if not self._prepared:
            raise CANNBenchTaskError("workspace is not prepared")
        cached = self._cached_tool(executor, arguments, operation_id)
        if cached is not None:
            return cached
        known = {
            _LIST_EXECUTOR,
            _READ_EXECUTOR,
            _WRITE_EXECUTOR,
            _BUILD_EXECUTOR,
            _CORRECTNESS_EXECUTOR,
            _PERFORMANCE_EXECUTOR,
            _SUBMIT_EXECUTOR,
            _GREP_EXECUTOR,
            _APPEND_NOTE_EXECUTOR,
        }
        if executor not in known:
            raise CANNBenchTaskError(f"unknown CANN Bench executor: {executor!r}")
        try:
            if executor == _LIST_EXECUTOR:
                result = self._list(arguments)
            elif executor == _READ_EXECUTOR:
                result = self._read(arguments)
            elif executor == _GREP_EXECUTOR:
                result = self._grep(arguments)
            elif executor == _WRITE_EXECUTOR:
                result = self._write(arguments)
            elif executor == _APPEND_NOTE_EXECUTOR:
                result = self._append_note(arguments)
            elif executor == _BUILD_EXECUTOR:
                result = self._build(arguments)
            elif executor == _CORRECTNESS_EXECUTOR:
                result = self._interactive_evaluate(
                    "correctness", arguments, operation_id=operation_id
                )
            elif executor == _PERFORMANCE_EXECUTOR:
                if not self._config.performance_enabled:
                    raise CANNBenchTaskError(
                        "performance evaluation is disabled; use correctness and submit"
                    )
                result = self._interactive_evaluate(
                    "performance", arguments, operation_id=operation_id
                )
            else:
                result = self._submit(arguments)
        except CANNBenchTaskError as exc:
            result = ToolExecutionResult(
                output_text=f"tool rejected: {exc}",
                is_error=True,
                metadata={"rejected": True},
            )
        return self._store_tool(executor, arguments, operation_id, result)

    def _list(self, arguments: Mapping[str, Any]) -> ToolExecutionResult:
        relative = _safe_relative(
            arguments.get("path", "submission"),
            allow_knowledge=self._knowledge_enabled(),
            allow_runtime_resources=True,
        )
        target = _resolve_confined(self._workspace, relative, write=False)
        recursive = bool(arguments.get("recursive", False))
        if not target.exists() or not target.is_dir():
            return ToolExecutionResult(output_text=f"not a directory: {relative}", is_error=True)
        iterator = target.rglob("*") if recursive else target.iterdir()
        rows: list[str] = []
        truncated = False
        for path in sorted(iterator):
            if path.is_symlink():
                raise CANNBenchTaskError(f"workspace symlink is forbidden: {path}")
            rel = path.relative_to(self._workspace).as_posix()
            if rel == ".memrl" or rel.startswith(".memrl/"):
                continue
            if len(rows) >= self._config.evidence_file_limit:
                truncated = True
                break
            rows.append(rel + ("/" if path.is_dir() else ""))
        if truncated:
            rows.append(
                "[listing truncated at configured file limit; narrow path or disable recursive]"
            )
        text = "\n".join(rows)
        return ToolExecutionResult(
            output_text=text,
            raw_output=text,
            metadata={
                "returned_entries": len(rows) - int(truncated),
                "truncated": truncated,
            },
        )

    def _read(self, arguments: Mapping[str, Any]) -> ToolExecutionResult:
        relative = _safe_relative(
            arguments.get("path"),
            allow_knowledge=self._knowledge_enabled(),
            # Runtime-staged CANNBot Skills and Workflow files are immutable
            # public resources. Native Pi reads still traverse this Task
            # gateway so their input/output, policy decision and budget remain
            # canonical Episode evidence.
            allow_runtime_resources=True,
        )
        target = _resolve_confined(self._workspace, relative, write=False)
        if not target.is_file():
            return ToolExecutionResult(output_text=f"not a file: {relative}", is_error=True)
        data = target.read_bytes()
        if len(data) > self._config.max_read_bytes:
            raise CANNBenchTaskError(f"file exceeds read limit: {relative}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            # Reading a non-UTF-8 file is an Agent mistake, not broken
            # infrastructure: return a visible error so the model can pick a
            # different file instead of the Episode failing closed.
            message = f"file is not UTF-8 text: {relative}"
            return ToolExecutionResult(
                output_text=message,
                raw_output=message,
                is_error=True,
                metadata={"error_kind": "non_utf8_file"},
            )
        return ToolExecutionResult(output_text=text, raw_output=text)

    def _grep(self, arguments: Mapping[str, Any]) -> ToolExecutionResult:
        pattern = arguments.get("pattern")
        if not isinstance(pattern, str) or not pattern or len(pattern) > 256:
            raise CANNBenchTaskError("grep pattern must be a non-empty string of at most 256 chars")
        raw_glob = arguments.get("glob", "*")
        if (
            not isinstance(raw_glob, str)
            or not raw_glob
            or len(raw_glob) > 128
            or "\\" in raw_glob
            or PurePosixPath(raw_glob).is_absolute()
            or ".." in PurePosixPath(raw_glob).parts
        ):
            raise CANNBenchTaskError("unsafe grep glob")
        raw_path = arguments.get("path")
        targets: list[Path] = []
        if raw_path is None:
            # Default: search every allowed root that exists, in deterministic
            # order. Runtime resources (.pi-resources/) hold the read-only
            # Skill/API-doc bundle; Static Knowledge is mounted only when the
            # campaign enables it.
            root_names = ["task", "submission"]
            if self._knowledge_enabled():
                root_names.append(_CANN_KNOWLEDGE_MOUNT)
            root_names.append(".pi-resources")
            for name in root_names:
                candidate_root = _resolve_confined(
                    self._workspace, PurePosixPath(name), write=False
                )
                if candidate_root.exists():
                    targets.append(candidate_root)
            for root_file in (_ATTEMPTS_LOG, _NOTES_FILE):
                candidate = _resolve_confined(
                    self._workspace, PurePosixPath(root_file), write=False
                )
                if candidate.exists():
                    targets.append(candidate)
        else:
            try:
                relative = _safe_relative(
                    raw_path,
                    allow_knowledge=self._knowledge_enabled(),
                    allow_runtime_resources=True,
                )
            except CANNBenchTaskError as exc:
                # A read-only search request with a bad path is an Agent mistake,
                # not broken infrastructure. Preserve confinement, but return a
                # normal error result so the model can correct the request on its
                # next turn. Workspace-integrity failures discovered after path
                # admission (for example symlinks) still raise and fail closed.
                text = (
                    f"grep request rejected: {exc}. Use a workspace-relative path "
                    "starting with task/, submission/, knowledge/ (when mounted), "
                    "or .pi-resources/, or the root file attempts.log."
                )
                return ToolExecutionResult(
                    output_text=text,
                    raw_output=text,
                    is_error=True,
                    metadata={"error_kind": "invalid_workspace_path"},
                )
            explicit = _resolve_confined(self._workspace, relative, write=False)
            if not explicit.exists():
                return ToolExecutionResult(output_text=f"not found: {relative}", is_error=True)
            targets.append(explicit)
        case_sensitive = arguments.get("case_sensitive", True)
        if not isinstance(case_sensitive, bool):
            raise CANNBenchTaskError("case_sensitive must be a boolean")
        literal = arguments.get("literal", False)
        if not isinstance(literal, bool):
            raise CANNBenchTaskError("literal must be a boolean")
        context_lines = arguments.get("context_lines", 0)
        max_matches = arguments.get("max_matches", 50)
        if (
            not isinstance(context_lines, int)
            or isinstance(context_lines, bool)
            or not 0 <= context_lines <= 5
        ):
            raise CANNBenchTaskError("context_lines must be an integer from 0 to 5")
        if (
            not isinstance(max_matches, int)
            or isinstance(max_matches, bool)
            or not 1 <= max_matches <= 100
        ):
            raise CANNBenchTaskError("max_matches must be an integer from 1 to 100")

        # Preserve the historical fail-closed workspace-integrity invariant: any
        # symlink reachable from an admitted search root aborts the search.
        for target in targets:
            if target.is_symlink():
                raise CANNBenchTaskError(f"workspace symlink is forbidden: {target}")
            for path in target.rglob("*"):
                if path.is_symlink():
                    raise CANNBenchTaskError(f"workspace symlink is forbidden: {path}")

        rg_binary = os.environ.get("MEMRL_RG_BIN") or shutil.which("rg")
        if not rg_binary or not os.path.isfile(rg_binary) or not os.access(rg_binary, os.X_OK):
            raise CANNBenchTaskError(
                "ripgrep (rg) is not available; grep requires a pinned rg binary"
            )
        relative_targets = [
            str(t.resolve().relative_to(self._workspace.resolve())) for t in targets
        ]
        args = [
            rg_binary,
            "--line-number",
            "--color=never",
            "--no-heading",
            "--no-messages",
            "--hidden",
            # rg omits the filename for a single explicit file argument; force
            # the uniform path:line:content shape the parser below requires.
            "--with-filename",
            "--sort=path",
            f"--max-filesize={_GREP_MAX_FILESIZE}",
        ]
        if not case_sensitive:
            args.append("--ignore-case")
        if literal:
            args.append("--fixed-strings")
        if context_lines > 0:
            args.append(f"--context={context_lines}")
        if raw_glob != "*":
            args.extend(["--glob", raw_glob])
        # The engine-internal .memrl/ tree must stay agent-invisible even if a
        # future default root or glob would cover it; rg applies globs in order,
        # so the exclusion placed last always wins.
        args.extend(["--glob", "!.memrl/**"])
        args.extend(["--", pattern, *relative_targets])
        try:
            completed = subprocess.run(
                args,
                cwd=self._workspace,
                capture_output=True,
                text=True,
                # rg prints matched lines as raw bytes; a non-UTF-8 byte in a
                # searched file must surface as a replacement character the
                # Agent can see, never as a strict-decode executor crash that
                # fails the whole Episode as infrastructure (swi_glu-e1 and
                # group_norm-e3 in the 20260831c campaign). Pin the codec like
                # _run_command so matched-line fidelity is locale-independent.
                encoding="utf-8",
                errors="replace",
                timeout=_GREP_RG_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CANNBenchTaskError(f"grep timed out after {_GREP_RG_TIMEOUT_SECONDS}s") from exc
        if completed.returncode not in (0, 1):
            detail = (completed.stderr or "").strip()[:300]
            text = f"grep failed (rg exit {completed.returncode}): {detail or 'no detail'}"
            return ToolExecutionResult(
                output_text=text,
                raw_output=text,
                is_error=True,
                metadata={"error_kind": "rg_error"},
            )
        total_matches = 0
        files_matched: set[str] = set()
        rendered: list[str] = []
        # rg emits `{path}:{line}:{content}` for matches and `{path}-{line}-{content}`
        # for context lines; the separator repeats, so this anchors the split
        # even when the matched content itself contains ':' or '-'.
        rg_line = re.compile(r"^(.+?)([:-])(\d+)\2")
        for line in completed.stdout.splitlines():
            parsed = rg_line.match(line)
            if parsed is None:
                continue
            file_part, separator = parsed.group(1), parsed.group(2)
            if separator == ":":
                total_matches += 1
                files_matched.add(file_part)
                if total_matches <= max_matches:
                    rendered.append(line)
            elif total_matches <= max_matches:
                rendered.append(line)
        text = "\n".join(rendered)
        byte_truncated = False
        if len(text.encode("utf-8")) > _GREP_OUTPUT_BYTE_LIMIT:
            encoded = text.encode("utf-8")[:_GREP_OUTPUT_BYTE_LIMIT]
            text = encoded.decode("utf-8", errors="ignore")
            byte_truncated = True
        if total_matches > max_matches or byte_truncated:
            notice = (
                f"[showing first {min(total_matches, max_matches)} of {total_matches} "
                "matches; narrow the pattern, path, or glob]"
            )
            text = f"{text}\n{notice}" if text else notice
        return ToolExecutionResult(
            output_text=text,
            raw_output=text,
            metadata={
                "total_matches": total_matches,
                "returned_matches": min(total_matches, max_matches),
                "truncated": total_matches > max_matches or byte_truncated,
                "files_matched": len(files_matched),
            },
        )

    def _write(self, arguments: Mapping[str, Any]) -> ToolExecutionResult:
        relative = _safe_relative(arguments.get("path"), allow_knowledge=self._knowledge_enabled())
        if relative.parts == (_NOTES_FILE,):
            # The process log is append-only: full-file rewrites would erase
            # earlier entries and force read-back of an ever-growing file.
            return ToolExecutionResult(
                output_text=(
                    "write rejected: notes.md is append-only; use the append_note "
                    "tool to add one entry (no read-back or full rewrite needed)"
                ),
                is_error=True,
                metadata={"rejected": True, "use_tool": _APPEND_NOTE_TOOL},
            )
        target = _resolve_confined(self._workspace, relative, write=True)
        if relative.parts[0] == "submission" and re.fullmatch(
            r"notes[^/]*\.(md|txt)", relative.name, re.IGNORECASE
        ):
            # Process notes must not ride inside the candidate tree: every
            # update would invalidate the built hash and force rebuilds.
            # Reject with the correct destination so the mistake self-corrects.
            return ToolExecutionResult(
                output_text=(
                    "write rejected: process notes must not live under submission/ "
                    "(they are hashed into the candidate and every edit would force "
                    "a rebuild); record them with the append_note tool (workspace "
                    "root notes.md) instead"
                ),
                is_error=True,
                metadata={"rejected": True, "use_tool": _APPEND_NOTE_TOOL},
            )
        content = arguments.get("content")
        if not isinstance(content, str):
            raise CANNBenchTaskError("write content must be a string")
        data = content.encode("utf-8")
        if len(data) > self._config.max_write_bytes:
            raise CANNBenchTaskError(f"write exceeds limit: {relative}")
        if target.exists() and not target.is_file():
            raise CANNBenchTaskError(f"write target is not a file: {relative}")
        freeze = self._validated_submission_freeze()
        if freeze is not None:
            reason, next_tool, submission_sha256 = freeze
            return ToolExecutionResult(
                output_text=(
                    f"write rejected: {reason}; preserve the validated candidate and call "
                    f"{next_tool}"
                ),
                is_error=True,
                metadata={
                    "submission_frozen": True,
                    "submission_sha256": submission_sha256,
                    "next_tool": next_tool,
                },
            )
        _atomic_write(target, data)
        result = canonical_json(
            {"path": relative.as_posix(), "bytes": len(data), "sha256": _sha256_bytes(data)}
        )
        return ToolExecutionResult(output_text=result, raw_output=result)

    def _append_note(self, arguments: Mapping[str, Any]) -> ToolExecutionResult:
        """Append one entry to the agent-maintained process log (notes.md).

        Append-only by design: no read-back and no full-file rewrite, so the
        cost of recording stays constant as the log grows. The file is
        rewritten atomically (read + bounded append + atomic replace) to keep
        crash semantics identical to other workspace writes.

        Known window: if the process crashes after the atomic file write but
        before the operation record commits, resume re-executes with the same
        operation_id and the entry lands twice (unlike write_text_file, append
        is not naturally idempotent). Accepted because notes are process
        evidence only — never Memory/Utility truth — and the Former dedupes by
        event stream, not file content.
        """
        content = arguments.get("content")
        if not isinstance(content, str) or not content.strip():
            raise CANNBenchTaskError("append_note content must be a non-empty string")
        entry = content.strip().encode("utf-8")
        if len(entry) > _MAX_NOTE_ENTRY_BYTES:
            raise CANNBenchTaskError(f"append_note entry exceeds {_MAX_NOTE_ENTRY_BYTES} bytes")
        target = _resolve_confined(self._workspace, PurePosixPath(_NOTES_FILE), write=False)
        existing = target.read_bytes() if target.exists() else _NOTES_HEADER.encode("utf-8")
        combined = existing if existing.endswith(b"\n") else existing + b"\n"
        combined += entry + b"\n"
        if len(combined) > self._config.max_write_bytes:
            raise CANNBenchTaskError("notes.md exceeds the workspace write limit")
        _atomic_write(target, combined)
        result = canonical_json(
            {
                "path": _NOTES_FILE,
                "appended_bytes": len(entry),
                "total_bytes": len(combined),
                "sha256": _sha256_bytes(combined),
            }
        )
        return ToolExecutionResult(output_text=result, raw_output=result)

    def _validated_submission_freeze(self) -> tuple[str, str, str] | None:
        """Protect the last finalizable same-hash candidate from a later write."""
        if not self._config.interactive_correctness_command:
            return None
        state = self._load_interactive_state()
        submission_sha256 = self._submission_sha256()
        if state.submitted_sha256 == submission_sha256:
            return "the current submission hash is already submitted", "finish", submission_sha256
        if (
            self._config.max_build_calls is not None
            and state.build_attempts >= self._config.max_build_calls
            and state.last_correctness_sha256 != submission_sha256
        ):
            # With the build quota spent, the last successfully built candidate
            # is the only one that can still be measured and submitted.
            if state.last_successful_build_sha256 == submission_sha256:
                return (
                    "the build quota is exhausted; the built candidate is the only "
                    "compilable submission, so measure it instead of editing",
                    _CORRECTNESS_TOOL,
                    submission_sha256,
                )
            return (
                "the build quota is exhausted; the current edits can no longer be "
                "compiled or measured",
                "finish",
                submission_sha256,
            )
        if (
            not self._config.performance_enabled
            and state.last_correctness_sha256 == submission_sha256
            and state.last_correctness_passed
        ):
            return (
                "all correctness cases passed; complete review and submit",
                "submit",
                submission_sha256,
            )
        if (
            self._config.max_performance_calls is not None
            and state.performance_calls >= self._config.max_performance_calls
        ):
            measured = self._interactive_cache_path("performance", submission_sha256).is_file()
            return (
                "the performance quota is exhausted; the candidate is permanently frozen",
                "submit" if measured else "finish",
                submission_sha256,
            )
        if state.search_phase == "converged":
            return "the best candidate has been restored and frozen", "submit", submission_sha256
        if (
            self._config.max_correctness_calls is not None
            and state.last_correctness_sha256 == submission_sha256
            and state.last_correctness_passed
            and state.correctness_calls >= self._config.max_correctness_calls
        ):
            next_tool = (
                "submit"
                if not self._config.performance_enabled
                or state.last_performance_sha256 == submission_sha256
                else "run_performance"
            )
            return (
                "the final correctness probe passed for the current submission hash",
                next_tool,
                submission_sha256,
            )
        return None

    def _expand_command(self, command: Sequence[str], report_dir: Path) -> list[str]:
        values = {
            "workspace": str(self._workspace),
            "submission": str(self._workspace / "submission"),
            "task": self._operator,
            "task_id": self._task_name,
            "task_level": str(self._task.level),
            "task_path": self._task.source_task,
            "snapshot": str(self._config.snapshot_root),
            "report_dir": str(report_dir),
        }
        if self._evaluator_device_id is not None:
            values["device_id"] = str(self._evaluator_device_id)
        if self._config.evaluator_device_pool:
            values["device_pool"] = ",".join(
                str(device) for device in self._config.evaluator_device_pool
            )
        expanded: list[str] = []
        for part in command:
            value = part
            for name, replacement in values.items():
                value = value.replace("{" + name + "}", replacement)
            if "{device_id}" in value or "{device_pool}" in value:
                raise CANNBenchTaskError(
                    "evaluator command requires a configured evaluator device pool"
                )
            expanded.append(value)
        return expanded

    def _queue_metadata(self, report_dir: Path) -> dict[str, Any]:
        """Read the launcher's bounded, non-secret queue record if present."""
        path = report_dir / "evaluator-queue.json"
        if not path.is_file():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return {"record_invalid": True}
        if not isinstance(value, dict):
            return {"record_invalid": True}
        result: dict[str, Any] = {}
        for key in (
            "policy_id",
            "job_id",
            "request_id",
            "mode",
            "device_id",
            "assigned_device_id",
            "reserved_device_id",
            "state",
            "reason",
            "initial_queue_position",
            "queue_wait_seconds",
        ):
            item = value.get(key)
            if isinstance(item, (str, int, float, bool)):
                result[key] = item
        eligible = value.get("eligible_device_ids")
        if isinstance(eligible, list) and all(
            isinstance(item, int) and not isinstance(item, bool) for item in eligible
        ):
            result["eligible_device_ids"] = [int(item) for item in eligible]
        queue_wait = result.get("queue_wait_seconds")
        if not isinstance(queue_wait, (int, float)) or queue_wait < 0:
            result.pop("queue_wait_seconds", None)
        return result

    @staticmethod
    def _processes_with_tree_token(token: str) -> set[int]:
        """Return live Linux processes that inherited one invocation token.

        The trusted evaluator may create a nested Session and later orphan one
        of its profiler children. Such a child no longer belongs to the
        launcher's process group, but it still inherits this exact environment
        marker. CANN formal evaluation is Linux-only; other platforms retain
        the ordinary process-group cleanup and bounded pipe fallback.
        """
        proc_root = Path("/proc")
        if os.name != "posix" or not proc_root.is_dir():
            return set()
        marker = f"{_PROCESS_TREE_TOKEN_ENV}={token}".encode()
        matches: set[int] = set()
        for entry in proc_root.iterdir():
            if not entry.name.isdecimal():
                continue
            pid = int(entry.name)
            if pid == os.getpid():
                continue
            try:
                environment = (entry / "environ").read_bytes()
            except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
                continue
            if marker in environment.split(b"\0"):
                matches.add(pid)
        return matches

    @classmethod
    def _signal_command_tree(
        cls, process: subprocess.Popen[str], token: str, signum: signal.Signals
    ) -> None:
        """Signal the launcher group and token-matched detached descendants."""
        own_group = os.getpgrp()
        groups: set[int] = {process.pid}
        pids = cls._processes_with_tree_token(token)
        for pid in pids:
            try:
                groups.add(os.getpgid(pid))
            except (ProcessLookupError, PermissionError, OSError):
                continue
        for group in sorted(groups):
            if group == own_group:
                continue
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(group, signum)
        # A process can race with group discovery or share the caller's group
        # on a non-formal test path. Exact token ownership still makes the PID
        # safe to signal individually.
        for pid in sorted(pids):
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signum)

    @staticmethod
    def _timeout_text(value: str | bytes | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value

    @classmethod
    def _bounded_timeout_cleanup(
        cls, process: subprocess.Popen[str], token: str
    ) -> tuple[str, str]:
        """Terminate one timed-out invocation without any unbounded wait."""
        cls._signal_command_tree(process, token, signal.SIGTERM)
        try:
            return process.communicate(timeout=_PROCESS_TERMINATION_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            cls._signal_command_tree(process, token, signal.SIGKILL)
        try:
            return process.communicate(timeout=_PROCESS_TERMINATION_GRACE_SECONDS)
        except subprocess.TimeoutExpired as exc:
            # Fail closed even if a kernel/library defect keeps an untracked
            # pipe writer alive. Closing only our read ends prevents the
            # Harness from becoming an unbounded waiter; the token sweep above
            # remains responsible for the formal Linux process tree.
            stdout = cls._timeout_text(exc.stdout)
            stderr = cls._timeout_text(exc.stderr)
            for stream in (process.stdout, process.stderr):
                if stream is not None and not stream.closed:
                    with suppress(OSError):
                        stream.close()
            if process.poll() is None:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    process.kill()
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=1.0)
            return stdout, stderr

    def _run_command(
        self,
        command: Sequence[str],
        cwd: Path,
        timeout: float,
        report_dir: Path,
        *,
        evaluator_operation_id: str | None = None,
    ) -> _CommandResult:
        argv = self._expand_command(command, report_dir)
        environment = dict(os.environ)
        environment["MEMRL_CANN_EVALUATOR_QUEUE_MAX_WAIT_SECONDS"] = str(
            self._config.evaluator_queue_max_wait_seconds
        )
        environment["MEMRL_CANN_EVALUATOR_CORRECTNESS_SLOTS"] = str(
            self._config.evaluator_correctness_slots_per_npu
        )
        environment["MEMRL_CANN_EVALUATOR_EXECUTION_TIMEOUT_SECONDS"] = str(
            self._config.evaluation_timeout_seconds
        )
        # kernel-bench declares --op-timeout-sec as argparse ``int``. Keep the
        # typed config backward-compatible as seconds expressed by a float,
        # but never emit Python's integral-float spelling (for example
        # ``1200.0``), which argparse rejects before touching the NPU.
        operator_timeout_seconds = max(
            1,
            int(
                min(
                    self._config.evaluator_operator_timeout_seconds,
                    self._config.evaluation_timeout_seconds,
                )
            ),
        )
        environment["MEMRL_CANN_EVALUATOR_OPERATOR_TIMEOUT_SECONDS"] = str(operator_timeout_seconds)
        process_tree_token = uuid.uuid4().hex
        environment[_PROCESS_TREE_TOKEN_ENV] = process_tree_token
        if evaluator_operation_id is not None:
            environment["MEMRL_CANN_EVALUATOR_REQUEST_ID"] = evaluator_operation_id
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
            env=environment,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            return _CommandResult(
                argv=argv,
                cwd=str(cwd),
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
                evaluator_queue=self._queue_metadata(report_dir),
            )
        except subprocess.TimeoutExpired:
            stdout, stderr = self._bounded_timeout_cleanup(process, process_tree_token)
            return _CommandResult(
                argv=argv,
                cwd=str(cwd),
                returncode=124,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                evaluator_queue=self._queue_metadata(report_dir),
            )

    def _evaluator_process_timeout_seconds(self) -> float:
        """Final safety fence around queue, lock, execution and cleanup.

        The launcher independently enforces ``evaluation_timeout_seconds``
        only after FIFO admission. This larger outer timeout prevents queue
        wait from consuming the evaluator's actual execution budget.
        """
        return (
            self._config.evaluator_queue_max_wait_seconds
            + _EVALUATOR_LOCK_WAIT_SECONDS
            + self._config.evaluation_timeout_seconds
            + _EVALUATOR_PROCESS_CLEANUP_MARGIN_SECONDS
        )

    def _interactive_state_path(self) -> Path:
        return self._internal / "interactive-state.json"

    def _validated_candidates_path(self) -> Path:
        return self._internal / "validated-candidates"

    def _load_interactive_state(self) -> _InteractiveState:
        path = self._interactive_state_path()
        if not path.exists():
            return _InteractiveState()
        return _InteractiveState.model_validate_json(path.read_text(encoding="utf-8"))

    def _store_interactive_state(self, state: _InteractiveState) -> None:
        _atomic_write(self._interactive_state_path(), state.model_dump_json().encode("utf-8"))

    def _next_attempt_ordinal(self) -> str:
        path = self._workspace / _ATTEMPTS_LOG
        last = 0
        if path.exists():
            for raw in path.read_text(encoding="utf-8").splitlines():
                match = re.match(r"\[(\d+)\]", raw)
                if match:
                    last = max(last, int(match.group(1)))
        return f"[{last + 1:04d}]"

    def _append_attempt_line(self, text: str) -> None:
        line = " ".join(text.split())
        if len(line) > _ATTEMPTS_LINE_MAX:
            line = line[: _ATTEMPTS_LINE_MAX - 3] + "..."
        with (self._workspace / _ATTEMPTS_LOG).open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _submission_sha256(self) -> str:
        return _sha256_bytes(_workspace_manifest(self._workspace / "submission"))

    def _best_candidate_path(self, submission_sha256: str) -> Path:
        if re.fullmatch(r"[0-9a-f]{64}", submission_sha256) is None:
            raise CANNBenchTaskError("invalid best-candidate submission hash")
        return self._validated_candidates_path() / submission_sha256 / "submission"

    @staticmethod
    def _make_tree_owner_writable(root: Path) -> None:
        for path in [root, *root.rglob("*")]:
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | stat.S_IWUSR)

    @staticmethod
    def _make_tree_readonly(root: Path) -> None:
        for path in [*root.rglob("*"), root]:
            if path.is_symlink():
                continue
            mode = path.stat().st_mode
            path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))

    def _snapshot_best_candidate(self, submission_sha256: str) -> None:
        source = self._workspace / "submission"
        if self._submission_sha256() != submission_sha256:
            raise CANNBenchTaskError("best-candidate source hash drifted before snapshot")
        target = self._best_candidate_path(submission_sha256)
        if target.exists():
            if _sha256_bytes(_workspace_manifest(target)) != submission_sha256:
                raise CANNBenchTaskError("persisted best-candidate snapshot hash mismatch")
            return
        parent = target.parent
        staging = parent.with_name(f".{parent.name}.staging-{uuid.uuid4().hex}")
        staging_submission = staging / "submission"
        staging.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copytree(source, staging_submission, symlinks=True)
            if _sha256_bytes(_workspace_manifest(staging_submission)) != submission_sha256:
                raise CANNBenchTaskError("best-candidate staging hash mismatch")
            self._make_tree_readonly(staging_submission)
            os.replace(staging, parent)
        finally:
            if staging.exists():
                self._make_tree_owner_writable(staging)
                shutil.rmtree(staging)

    def _restore_measured_or_keep_current(self, restore_sha256: str | None) -> str:
        """Restore a snapshotted best candidate, or keep the current submission."""

        current = self._submission_sha256()
        if restore_sha256 is None or restore_sha256 == current:
            return current
        return self._restore_best_candidate(restore_sha256)

    def _restore_best_candidate(self, submission_sha256: str) -> str:
        source = self._best_candidate_path(submission_sha256)
        if not source.is_dir():
            raise CANNBenchTaskError("best-candidate snapshot is unavailable")
        if _sha256_bytes(_workspace_manifest(source)) != submission_sha256:
            raise CANNBenchTaskError("best-candidate snapshot hash mismatch")
        target = self._workspace / "submission"
        staging = target.with_name(f".submission.restore-{uuid.uuid4().hex}")
        backup = target.with_name(f".submission.backup-{uuid.uuid4().hex}")
        try:
            shutil.copytree(source, staging, symlinks=True)
            self._make_tree_owner_writable(staging)
            if _sha256_bytes(_workspace_manifest(staging)) != submission_sha256:
                raise CANNBenchTaskError("restored best-candidate staging hash mismatch")
            os.replace(target, backup)
            try:
                os.replace(staging, target)
            except BaseException:
                os.replace(backup, target)
                raise
            shutil.rmtree(backup)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
            if backup.exists() and not target.exists():
                os.replace(backup, target)
        restored = self._submission_sha256()
        if restored != submission_sha256:
            raise CANNBenchTaskError("restored best-candidate hash mismatch")
        return restored

    def _bootstrap_best_correctness_snapshot(self, state: _InteractiveState) -> _InteractiveState:
        """Migrate a resumable v1 progress state when its current hash is provably best.

        Historical continuation state predates candidate snapshots.  We may only
        bootstrap from the current workspace when its immutable cached correctness
        result proves that the current hash attained the persisted best case count.
        We never infer or reconstruct an unavailable historical candidate.
        """

        if state.best_correctness_sha256 is not None or state.best_correctness_passed < 0:
            return state
        submission_sha256 = self._submission_sha256()
        cache = self._interactive_cache_path("correctness", submission_sha256)
        if not cache.is_file():
            return state
        try:
            cached = ToolExecutionResult.model_validate_json(cache.read_text(encoding="utf-8"))
            visible = json.loads(cached.output_text)
        except (OSError, ValueError, json.JSONDecodeError):
            return state
        if (
            cached.is_error
            or not isinstance(visible, dict)
            or visible.get("infrastructure_error") is True
            or visible.get("submission_sha256") != submission_sha256
            or visible.get("passed_cases") != state.best_correctness_passed
        ):
            return state
        self._snapshot_best_candidate(submission_sha256)
        migrated = state.model_copy(update={"best_correctness_sha256": submission_sha256})
        self._store_interactive_state(migrated)
        return migrated

    def _interactive_cache_path(self, mode: str, submission_sha256: str) -> Path:
        return self._internal / "interactive-cache" / mode / f"{submission_sha256}.json"

    def _interactive_reports(
        self, mode: str, submission_sha256: str, *, operation_id: str
    ) -> tuple[_CommandResult, list[dict[str, Any]], Path]:
        command = (
            self._config.interactive_correctness_command
            if mode == "correctness"
            else self._config.interactive_performance_command
        )
        if not command:
            raise CANNBenchTaskError(f"interactive {mode} is not configured")
        report_dir = self._internal / "interactive-evaluations" / mode / submission_sha256
        if report_dir.exists():
            shutil.rmtree(report_dir)
        report_dir.mkdir(parents=True)
        process = self._run_command(
            command,
            self._config.snapshot_root / "source",
            self._evaluator_process_timeout_seconds(),
            report_dir,
            evaluator_operation_id=operation_id,
        )
        reports: list[dict[str, Any]] = []
        for path in sorted(item for item in report_dir.rglob("*") if item.is_file()):
            if path.suffix != ".json":
                continue
            try:
                parsed = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict) and "total_cases" in parsed:
                reports.append(parsed)
        return process, reports, report_dir

    def _sanitize_evaluator_text(self, value: object) -> str | None:
        if not isinstance(value, str) or not value:
            return None
        text = value
        replacements = {
            str(self._config.snapshot_root): "<trusted-snapshot>",
            str(self._workspace): "<workspace>",
            "/data/evoagent/": "<trusted-root>/",
            "/root/": "<hidden-root>/",
            "/home/": "<hidden-home>/",
            # Preserve the actionable evaluator diagnosis while removing the
            # private reference filename before the Memory leakage guard runs.
            "golden.py": "<evaluator-reference>",
        }
        for source, replacement in replacements.items():
            text = text.replace(source, replacement)
        return text[-4_000:]

    def _failed_case_diagnostics(
        self,
        case: Mapping[str, Any],
        accuracy: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Project trusted failure details without exposing evaluator paths.

        The evaluator report remains the raw authority.  This bounded shape
        keeps only fields that help a later Agent distinguish accuracy,
        timeout and runtime failures; absent fields are omitted, never guessed.
        """

        diagnostics: dict[str, Any] = {}
        error_message = self._sanitize_evaluator_text(case.get("error_msg"))
        if error_message is None and accuracy is not None:
            error_message = self._sanitize_evaluator_text(accuracy.get("error_msg"))
        if error_message is not None:
            diagnostics["error_message"] = error_message

        lowered = (error_message or "").lower()
        if "timeout" in lowered or "timed out" in lowered or "超时" in lowered:
            diagnostics["failure_type"] = "timeout"
        elif (
            "accuracy" in lowered
            or "mismatch" in lowered
            or "精度" in lowered
            or (accuracy is not None and any(key in accuracy for key in ("mere", "mare")))
        ):
            diagnostics["failure_type"] = "accuracy_mismatch"
        elif error_message is not None:
            diagnostics["failure_type"] = "evaluator_failure"

        if accuracy is None:
            return diagnostics
        for field_name, target in (
            ("threshold", "accuracy_threshold"),
            ("mare_threshold", "mare_threshold"),
        ):
            value = accuracy.get(field_name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                diagnostics[target] = float(value)

        metadata = accuracy.get("metadata")
        sources = [case, metadata] if isinstance(metadata, dict) else [case]
        for origin in sources:
            dtype = origin.get("dtype")
            if "dtype" not in diagnostics and isinstance(dtype, str) and dtype:
                diagnostics["dtype"] = dtype[:128]
            shape = origin.get("shape")
            if (
                "shape" not in diagnostics
                and isinstance(shape, list)
                and all(isinstance(item, int) and not isinstance(item, bool) for item in shape)
            ):
                diagnostics["shape"] = list(shape[:16])
        return diagnostics

    def _sanitized_interactive_result(
        self,
        *,
        mode: str,
        submission_sha256: str,
        process: _CommandResult,
        reports: Sequence[dict[str, Any]],
    ) -> tuple[dict[str, Any], bool, bool]:
        if len(reports) != 1:
            queue_reason = process.evaluator_queue.get("reason")
            result = {
                "mode": mode,
                "submission_sha256": submission_sha256,
                "infrastructure_error": True,
                "message": f"trusted evaluator produced {len(reports)} canonical reports",
                "exit_code": process.returncode,
                "timed_out": process.timed_out,
            }
            if queue_reason == "queue_wait_budget_exceeded":
                result["invalid_reason"] = "evaluator_queue_timeout"
            return result, False, True
        report = reports[0]
        reported_total = int(report.get("total_cases", 0))
        passed = int(report.get("passed_cases", 0))
        failed = int(report.get("failed_cases", 0))
        no_operator_report = self._is_no_operator_report(report)
        operator_error = None if no_operator_report else self._single_task_operator_error(report)
        cases: list[dict[str, Any]] = []
        performance_observed = False
        for operator in report.get("operators", []):
            if not isinstance(operator, dict):
                continue
            for case in operator.get("cases", []):
                if not isinstance(case, dict):
                    continue
                row: dict[str, Any] = {
                    "case_id": str(case.get("case_id")),
                    "status": str(case.get("status", "failed")),
                }
                accuracy = case.get("accuracy")
                if isinstance(accuracy, dict):
                    row["accuracy"] = {
                        key: value
                        for key, value in accuracy.items()
                        if key in {"mere", "mare", "max_abs_error", "error_msg"}
                        and isinstance(value, (int, float, str, bool))
                    }
                    # The nested error_msg is not covered by the top-level
                    # Case sanitizer. Scrub private evaluator filenames while
                    # keeping the actionable diagnosis.
                    sanitized_error = self._sanitize_evaluator_text(
                        row["accuracy"].get("error_msg")
                    )
                    if sanitized_error is None:
                        row["accuracy"].pop("error_msg", None)
                    else:
                        row["accuracy"]["error_msg"] = sanitized_error
                for key in (
                    "elapsed_us",
                    "speedup",
                    "baseline_perf_us",
                    "t_hw_us",
                    "perf_score",
                ):
                    value = case.get(key)
                    if self._config.performance_enabled and isinstance(value, (int, float)):
                        row[key] = float(value)
                        if (
                            mode == "performance"
                            and key in {"elapsed_us", "speedup", "perf_score"}
                            and float(value) > 0
                        ):
                            performance_observed = True
                error = self._sanitize_evaluator_text(case.get("error_msg"))
                if error is not None:
                    row["error"] = error
                cases.append(row)
        result = {
            "mode": mode,
            "submission_sha256": submission_sha256,
            "exit_code": process.returncode,
            "timed_out": process.timed_out,
            "total_cases": reported_total,
            "passed_cases": passed,
            "failed_cases": failed,
            "all_passed": reported_total > 0 and passed == reported_total and failed == 0,
            "performance_observed": performance_observed,
            "cases": cases,
        }
        if mode == "performance":
            score: float | None = None
            avg_speedup: float | None = None
            overall_score = report.get("overall_score")
            if isinstance(overall_score, (int, float)) and math.isfinite(float(overall_score)):
                score = float(overall_score)
            operators = report.get("operators")
            if isinstance(operators, list) and len(operators) == 1:
                operator = operators[0]
                if isinstance(operator, dict):
                    operator_score = operator.get("score")
                    if (
                        score is None
                        and isinstance(operator_score, (int, float))
                        and math.isfinite(float(operator_score))
                    ):
                        score = float(operator_score)
                    operator_speedup = operator.get("avg_speedup")
                    if isinstance(operator_speedup, (int, float)) and math.isfinite(
                        float(operator_speedup)
                    ):
                        avg_speedup = float(operator_speedup)
            result["official_score"] = score
            result["avg_speedup"] = avg_speedup
            result["performance_objective"] = self._config.performance_objective
        expected_cases = self._expected_case_count()
        if no_operator_report:
            result.update(
                {
                    "reported_total_cases": reported_total,
                    "total_cases": expected_cases,
                    "passed_cases": 0,
                    "failed_cases": expected_cases,
                    "case_execution_observed": False,
                    "failure_kind": "target_operator_missing",
                    "message": (
                        f"trusted evaluator found no exposed operator for task "
                        f"{self._task_name!r}; all {expected_cases} public cases are "
                        "considered failed without case execution"
                    ),
                }
            )
        else:
            result["case_execution_observed"] = True
        case_count_valid = no_operator_report or reported_total == expected_cases
        result["expected_cases"] = expected_cases
        result["case_count_valid"] = case_count_valid
        if operator_error is not None:
            result["invalid_reason"] = "unexpected_operator_count"
            result["operator_error"] = operator_error
        elif not case_count_valid:
            result["invalid_reason"] = "unexpected_case_count"
        all_passed = bool(result["all_passed"])
        infrastructure_error = (
            process.timed_out
            or (reported_total <= 0 and not no_operator_report)
            or (passed + failed != reported_total and not no_operator_report)
            or not case_count_valid
            or operator_error is not None
        )
        return result, all_passed and not infrastructure_error, infrastructure_error

    def _red_line_scan(
        self,
        mode: Literal["correctness", "performance"],
        submission_sha256: str,
        report_dir: Path,
    ) -> dict[str, Any]:
        """Observational red-line feedback appended to interactive results.

        Static scan of the current submission plus, for performance mode, the
        host-API statistics archived by this very call; for correctness mode,
        the latest archived performance statistics for the same submission.
        Never raises and never influences case results, scores, termination
        or the terminal evaluation contract: a scan failure is recorded
        inside the section itself.
        """
        try:
            statistic_paths: list[Path] = []
            source = (
                "none yet (run_performance first)"
                if self._config.performance_enabled
                else "unavailable in correctness-only mode"
            )
            if mode == "performance":
                statistic_paths = sorted(report_dir.rglob("api_statistic.csv"))
                source = "this run_performance call"
            else:
                performance_dir = (
                    self._internal / "interactive-evaluations" / "performance" / submission_sha256
                )
                if performance_dir.is_dir():
                    statistic_paths = sorted(performance_dir.rglob("api_statistic.csv"))
                    source = "latest run_performance archive for this submission"
            return red_line_feedback(
                self._workspace / "submission",
                statistic_paths,
                statistic_source=source,
            )
        except Exception as exc:
            return {
                "policy": "observe_only_v2",
                "scan_error": f"{type(exc).__name__}: {exc}",
            }

    @staticmethod
    def _infra_interruption(
        process: _CommandResult, reports: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        if reports:
            return {}
        queue_reason = process.evaluator_queue.get("reason")
        if queue_reason == "queue_wait_budget_exceeded":
            return {
                "infrastructure_failure": {"reason": "evaluator_queue_timeout", "retryable": True}
            }
        stderr = process.stderr.lower()
        if "halsqcqallocate" in stderr or "tscpu heartbeat lost" in stderr:
            return {
                "infrastructure_failure": {
                    "reason": "npu_initialization_failure",
                    "retryable": False,
                }
            }
        return {}

    def _interactive_evaluate(
        self,
        mode: Literal["correctness", "performance"],
        arguments: Mapping[str, Any],
        *,
        operation_id: str,
    ) -> ToolExecutionResult:
        if arguments:
            raise CANNBenchTaskError(f"run_{mode} accepts no arguments")
        state = self._load_interactive_state()
        submission_sha256 = self._submission_sha256()
        if state.last_successful_build_sha256 != submission_sha256:
            return ToolExecutionResult(
                output_text=(
                    f"{mode} rejected: current submission has not passed run_build; "
                    "build the current files first"
                ),
                is_error=True,
                metadata={"submission_sha256": submission_sha256, "mode": mode},
            )
        if mode == "performance" and (
            state.last_correctness_sha256 != submission_sha256 or not state.last_correctness_passed
        ):
            return ToolExecutionResult(
                output_text=(
                    "performance rejected: the current submission hash has not passed "
                    "run_correctness"
                ),
                is_error=True,
                metadata={"submission_sha256": submission_sha256, "mode": mode},
            )
        cache = self._interactive_cache_path(mode, submission_sha256)
        if cache.exists():
            return ToolExecutionResult.model_validate_json(cache.read_text(encoding="utf-8"))
        calls = state.correctness_calls if mode == "correctness" else state.performance_calls
        limit = (
            self._config.max_correctness_calls
            if mode == "correctness"
            else self._config.max_performance_calls
        )
        if limit is not None and calls >= limit:
            return ToolExecutionResult(
                output_text=f"{mode} rejected: per-Episode limit {limit} exhausted",
                is_error=True,
                metadata={"submission_sha256": submission_sha256, "mode": mode},
            )
        process, reports, report_dir = self._interactive_reports(
            mode, submission_sha256, operation_id=operation_id
        )
        sanitized, all_passed, infrastructure_error = self._sanitized_interactive_result(
            mode=mode,
            submission_sha256=submission_sha256,
            process=process,
            reports=reports,
        )
        sanitized["red_line_scan"] = self._red_line_scan(mode, submission_sha256, report_dir)
        # Key-moment prompt: the agent just received fresh measured evidence;
        # nudge it to record the "why" layer in its append-only process log.
        if self._config.process_log_reminders:
            sanitized["process_log_reminder"] = _NOTES_REMINDER
        attempt_line = f"{self._next_attempt_ordinal()} run_{mode} sha={submission_sha256[:12]}"
        if infrastructure_error:
            attempt_line += f" status=infra_error message={sanitized.get('message', '')}"
        else:
            passed = int(sanitized.get("passed_cases", 0))
            total = int(sanitized.get("total_cases", 0))
            attempt_line += f" passed={passed}/{total} all_passed={'yes' if all_passed else 'no'}"
            if mode == "correctness":
                first_fail = next(
                    (
                        str(case.get("case_id"))
                        for case in sanitized.get("cases", [])
                        if str(case.get("status")) not in {"pass", "success"}
                    ),
                    "",
                )
                if first_fail:
                    attempt_line += f" first_fail={first_fail}"
            else:
                speedup = sanitized.get("avg_speedup")
                score = sanitized.get("official_score")
                attempt_line += (
                    f" speedup={speedup:.3f}"
                    if isinstance(speedup, (int, float))
                    else " speedup=n/a"
                )
                attempt_line += (
                    f" score={score:.2f}" if isinstance(score, (int, float)) else " score=n/a"
                )
                if not sanitized.get("performance_observed"):
                    attempt_line += " performance_observed=no"
            failure_kind = sanitized.get("failure_kind")
            if failure_kind:
                attempt_line += f" failure_kind={failure_kind}"
        self._append_attempt_line(attempt_line)
        raw = canonical_json(
            {
                "mode": mode,
                "submission_sha256": submission_sha256,
                "process": process.model_dump(mode="json"),
                "reports": list(reports),
                "report_dir": str(report_dir),
            }
        )
        result = ToolExecutionResult(
            output_text=canonical_json(sanitized),
            raw_output=raw,
            is_error=infrastructure_error,
            metadata={
                "mode": mode,
                "submission_sha256": submission_sha256,
                "all_passed": all_passed,
                "infrastructure_error": infrastructure_error,
                "evaluator_queue": process.evaluator_queue,
                **self._infra_interruption(process, reports),
            },
        )
        if mode == "correctness":
            passed_cases = int(sanitized.get("passed_cases", 0))
            best_passed = state.best_correctness_passed
            best_correctness_sha256 = state.best_correctness_sha256
            no_improvement_streak = state.correctness_no_improvement_streak
            progress_exhausted = False
            performance_progress_exhausted = False
            performance_no_improvement_streak = state.performance_no_improvement_streak
            if not infrastructure_error:
                can_snapshot_best = (
                    best_correctness_sha256 is None and passed_cases >= best_passed
                ) or (best_correctness_sha256 is not None and passed_cases > best_passed)
                if can_snapshot_best:
                    best_passed = passed_cases
                    no_improvement_streak = 0
                    self._snapshot_best_candidate(submission_sha256)
                    best_correctness_sha256 = submission_sha256
                else:
                    no_improvement_streak += 1
                if state.best_performance_sha256 is not None and not all_passed:
                    performance_no_improvement_streak += 1
                    performance_threshold = self._config.max_performance_no_improvement
                    performance_progress_exhausted = (
                        performance_threshold is not None
                        and performance_no_improvement_streak >= performance_threshold
                    )
                else:
                    threshold = self._config.max_correctness_no_improvement
                    progress_exhausted = (
                        threshold is not None
                        and not all_passed
                        and no_improvement_streak >= threshold
                        and best_correctness_sha256 is not None
                    )
            if performance_progress_exhausted:
                assert state.best_performance_sha256 is not None
                termination = {
                    "reason": "performance_no_improvement",
                    "best_candidate_sha256": state.best_performance_sha256,
                    "best_score": state.best_performance_score,
                    "current_score": None,
                    "current_passed_cases": passed_cases,
                    "consecutive_non_improving_candidates": (performance_no_improvement_streak),
                    "threshold": self._config.max_performance_no_improvement,
                }
                visible = dict(sanitized)
                termination["next"] = (
                    "You may continue trying within the remaining time budget or choose to submit. "
                    "This is advisory; the workspace is unchanged."
                )
                visible["search_stagnation"] = termination
                result = result.model_copy(
                    update={
                        "output_text": canonical_json(visible),
                        "metadata": {**result.metadata, "search_stagnation": termination},
                    }
                )
            if progress_exhausted:
                if best_correctness_sha256 is None:
                    raise CANNBenchTaskError(
                        "correctness convergence has no recoverable best candidate"
                    )
                termination = {
                    "reason": "correctness_no_improvement",
                    "best_passed_cases": best_passed,
                    "current_passed_cases": passed_cases,
                    "consecutive_non_improving_candidates": no_improvement_streak,
                    "threshold": self._config.max_correctness_no_improvement,
                    "best_candidate_sha256": best_correctness_sha256,
                }
                visible = dict(sanitized)
                termination["next"] = (
                    "You may continue trying within the remaining time budget or choose to submit. "
                    "This is advisory; the workspace is unchanged."
                )
                visible["search_stagnation"] = termination
                result = result.model_copy(
                    update={
                        "output_text": canonical_json(visible),
                        "metadata": {**result.metadata, "search_stagnation": termination},
                    }
                )
            next_correctness_calls = state.correctness_calls + (0 if infrastructure_error else 1)
            state = state.model_copy(
                update={
                    "correctness_calls": next_correctness_calls,
                    "last_correctness_sha256": submission_sha256,
                    "last_correctness_passed": all_passed,
                    "last_performance_sha256": None,
                    "submitted_sha256": None,
                    "best_correctness_passed": best_passed,
                    "best_correctness_sha256": best_correctness_sha256,
                    "correctness_no_improvement_streak": no_improvement_streak,
                    "performance_no_improvement_streak": performance_no_improvement_streak,
                    "search_phase": (
                        "performance_search"
                        if all_passed and self._config.performance_enabled
                        else "converged"
                        if all_passed
                        else "correctness_search"
                    ),
                }
            )
            correctness_limit = self._config.max_correctness_calls
            correctness_ceiling_reached = (
                correctness_limit is not None
                and not infrastructure_error
                and not all_passed
                and next_correctness_calls >= correctness_limit
            )
            if correctness_ceiling_reached:
                restore_sha256 = state.best_performance_sha256 or best_correctness_sha256
                restored = self._restore_measured_or_keep_current(restore_sha256)
                restored_is_performance_best = state.best_performance_sha256 == restored
                ceiling: dict[str, JsonValue] = {
                    "reason": "correctness_candidate_ceiling",
                    "limit": correctness_limit,
                    "valid_candidates": next_correctness_calls,
                    "best_candidate_sha256": restored,
                    "best_passed_cases": best_passed,
                    "next": "complete required review, call submit, and finish",
                }
                visible = dict(sanitized)
                visible["search_ceiling_reached"] = ceiling
                result = result.model_copy(
                    update={
                        "output_text": canonical_json(visible),
                        "metadata": {**result.metadata, "search_ceiling_reached": ceiling},
                    }
                )
                state = state.model_copy(
                    update={
                        "search_phase": "converged",
                        "last_successful_build_sha256": restored,
                        "last_correctness_sha256": restored,
                        "last_correctness_passed": restored_is_performance_best,
                        "last_performance_sha256": (
                            restored if restored_is_performance_best else None
                        ),
                    }
                )
        else:
            score = sanitized.get("official_score")
            avg_speedup = sanitized.get("avg_speedup")
            objective_score = (
                float(score)
                if isinstance(score, (int, float)) and math.isfinite(float(score))
                else None
            )
            objective_valid = (
                not infrastructure_error
                and all_passed
                and bool(sanitized.get("performance_observed"))
                and objective_score is not None
                and not (
                    self._config.red_line_enforcement == "fail_closed_v2"
                    and (
                        sanitized["red_line_scan"].get("host_api_finding_count", 0) > 0
                        or sanitized["red_line_scan"].get("scan_error")
                    )
                )
            )
            best_score = state.best_performance_score
            best_sha256 = state.best_performance_sha256
            best_avg_speedup = state.best_performance_avg_speedup
            no_improvement_streak = state.performance_no_improvement_streak
            progress_exhausted = False
            if objective_valid:
                assert objective_score is not None
                if best_score is None or objective_score > best_score:
                    self._snapshot_best_candidate(submission_sha256)
                    best_score = objective_score
                    best_sha256 = submission_sha256
                    best_avg_speedup = (
                        float(avg_speedup) if isinstance(avg_speedup, (int, float)) else None
                    )
                    no_improvement_streak = 0
                else:
                    no_improvement_streak += 1
                threshold = self._config.max_performance_no_improvement
                progress_exhausted = threshold is not None and no_improvement_streak >= threshold
            elif not infrastructure_error and best_sha256 is not None:
                # A trusted report that no longer has complete correctness or a
                # usable official score is a valid non-improving candidate, not
                # infrastructure.  Counting it prevents a post-20/20 search from
                # escaping convergence by regressing during performance mode.
                no_improvement_streak += 1
                threshold = self._config.max_performance_no_improvement
                progress_exhausted = threshold is not None and no_improvement_streak >= threshold
            if progress_exhausted:
                if best_sha256 is None:
                    raise CANNBenchTaskError(
                        "performance convergence has no recoverable best candidate"
                    )
                termination = {
                    "reason": "performance_no_improvement",
                    "best_candidate_sha256": best_sha256,
                    "best_score": best_score,
                    "current_score": objective_score,
                    "consecutive_non_improving_candidates": no_improvement_streak,
                    "threshold": self._config.max_performance_no_improvement,
                }
                visible = dict(sanitized)
                termination["next"] = (
                    "You may continue trying within the remaining time budget or choose to submit. "
                    "This is advisory; the workspace is unchanged."
                )
                visible["search_stagnation"] = termination
                result = result.model_copy(
                    update={
                        "output_text": canonical_json(visible),
                        "metadata": {**result.metadata, "search_stagnation": termination},
                    }
                )
            next_performance_calls = state.performance_calls + (0 if infrastructure_error else 1)
            state = state.model_copy(
                update={
                    "performance_calls": next_performance_calls,
                    "last_performance_sha256": (
                        submission_sha256 if not infrastructure_error else None
                    ),
                    "submitted_sha256": None,
                    "best_performance_sha256": best_sha256,
                    "best_performance_score": best_score,
                    "best_performance_avg_speedup": best_avg_speedup,
                    "performance_no_improvement_streak": no_improvement_streak,
                    "search_phase": "performance_search",
                }
            )
            performance_limit = self._config.max_performance_calls
            performance_ceiling_reached = (
                performance_limit is not None
                and not infrastructure_error
                and next_performance_calls >= performance_limit
            )
            if performance_ceiling_reached:
                restored = self._restore_measured_or_keep_current(best_sha256)
                ceiling = {
                    "reason": "performance_candidate_ceiling",
                    "limit": performance_limit,
                    "valid_candidates": next_performance_calls,
                    "best_candidate_sha256": restored,
                    "best_official_score": best_score,
                    "next": "complete required review, call submit, and finish",
                }
                visible = dict(sanitized)
                visible["search_ceiling_reached"] = ceiling
                result = result.model_copy(
                    update={
                        "output_text": canonical_json(visible),
                        "metadata": {**result.metadata, "search_ceiling_reached": ceiling},
                    }
                )
                state = state.model_copy(
                    update={
                        "search_phase": "converged",
                        "last_successful_build_sha256": restored,
                        "last_correctness_sha256": restored,
                        "last_correctness_passed": True,
                        "last_performance_sha256": restored,
                    }
                )
        self._store_interactive_state(state)
        _atomic_write(cache, result.model_dump_json().encode("utf-8"))
        return result

    def _submit(self, arguments: Mapping[str, Any]) -> ToolExecutionResult:
        if arguments:
            raise CANNBenchTaskError("submit accepts no arguments")
        state = self._load_interactive_state()
        submission_sha256 = self._submission_sha256()
        performance_limit = self._config.max_performance_calls
        red_line_next_tool = (
            "finish"
            if performance_limit is not None and state.performance_calls >= performance_limit
            else "cann_bench.write_text_file"
        )
        if state.last_successful_build_sha256 != submission_sha256:
            return ToolExecutionResult(
                output_text="submit rejected: current submission has not passed run_build",
                is_error=True,
            )
        if state.last_correctness_sha256 != submission_sha256:
            return ToolExecutionResult(
                output_text="submit rejected: current submission has not run correctness",
                is_error=True,
            )
        if (
            self._config.performance_enabled
            and state.last_correctness_passed
            and state.last_performance_sha256 != submission_sha256
        ):
            return ToolExecutionResult(
                output_text=(
                    "submit rejected: correctness passed, so performance must be measured "
                    "for the current submission"
                ),
                is_error=True,
            )
        restored_best = False
        if (
            self._config.performance_enabled
            and state.best_performance_sha256 is not None
            and state.best_performance_sha256 != submission_sha256
        ):
            submission_sha256 = self._restore_best_candidate(state.best_performance_sha256)
            restored_best = True
            state = state.model_copy(
                update={
                    "last_successful_build_sha256": submission_sha256,
                    "last_correctness_sha256": submission_sha256,
                    "last_correctness_passed": True,
                    "last_performance_sha256": submission_sha256,
                }
            )
        if self._config.red_line_enforcement == "fail_closed_v2":
            gate = self._red_line_enforcement_scan()
            if gate is not None and gate["blocking"]:
                return ToolExecutionResult(
                    output_text=self._format_red_line_rejection("submit", gate),
                    raw_output=canonical_json(gate),
                    is_error=True,
                    metadata={
                        "red_line_gate": "blocked",
                        "rules_sha256": gate["rules_sha256"],
                        "submission_sha256": submission_sha256,
                        "next_tool": red_line_next_tool,
                    },
                )
            if gate is not None:
                # Runtime evidence: red-line host APIs in this submission's
                # archived run_performance statistics. A missing archive is
                # missing evidence, not a violation — recorded, never a block.
                archive = (
                    self._internal / "interactive-evaluations" / "performance" / submission_sha256
                )
                statistic_paths = (
                    sorted(archive.rglob("api_statistic.csv")) if archive.exists() else []
                )
                host_findings = host_api_red_lines(statistic_paths)
                if host_findings:
                    gate_payload = dict(gate)
                    gate_payload["host_api_findings"] = host_findings
                    return ToolExecutionResult(
                        output_text=(
                            "submit rejected by the red-line gate: red-line host APIs in this "
                            "submission's run_performance statistics "
                            + ", ".join(f"{f['api']}(count={f['count']})" for f in host_findings)
                            + ". Move the transfer/sync off the measured path and compute "
                            "on-device."
                        ),
                        raw_output=canonical_json(gate_payload),
                        is_error=True,
                        metadata={
                            "red_line_gate": "blocked_runtime",
                            "rules_sha256": gate["rules_sha256"],
                            "submission_sha256": submission_sha256,
                            "next_tool": red_line_next_tool,
                        },
                    )
        state = state.model_copy(update={"submitted_sha256": submission_sha256})
        self._store_interactive_state(state)
        submit_line = f"{self._next_attempt_ordinal()} submit sha={submission_sha256[:12]}"
        if restored_best:
            submit_line += " restored_best_candidate=yes"
        self._append_attempt_line(submit_line)
        payload: dict[str, Any] = {
            "submitted": True,
            "submission_sha256": submission_sha256,
            "correctness_passed": state.last_correctness_passed,
            "performance_measured": state.last_performance_sha256 == submission_sha256,
            "next": "return a final response without further tool calls",
        }
        if restored_best:
            payload.update(
                {
                    "restored_best_candidate": True,
                    "best_official_score": state.best_performance_score,
                }
            )
        output = canonical_json(payload)
        return ToolExecutionResult(output_text=output, raw_output=output)

    def _red_line_enforcement_scan(self) -> dict[str, Any] | None:
        """Merged red-line scan for the gates; ``None`` on scanner failure.

        Gates block only on positive error-grade detections. A scanner
        infrastructure fault must not punish the agent (the same asymmetry as
        evaluation infrastructure errors), so callers record
        ``gate_status: scan_error`` and let the build/submit proceed instead
        of blocking.
        """
        try:
            return enforcement_scan(self._workspace / "submission")
        except Exception:
            return None

    @staticmethod
    def _format_red_line_rejection(tool: str, gate: Mapping[str, Any]) -> str:
        lines = [
            f"{tool} rejected by the red-line gate "
            f"(policy {gate['policy']}, rules {str(gate['rules_sha256'])[:12]}, "
            f"{gate['error_count']} error-grade finding(s)):"
        ]
        for finding in gate.get("errors", []):
            lines.append(
                f"  {finding['file']}:{finding['line']} [{finding['family']}.{finding['pattern']}]"
                f" {finding['matched_text']}"
            )
        lines.append(
            "Fix these on-device: implement the computation in the Ascend C kernel and "
            "launch it from op_plugin (RunOpApi / launch_*). Host-side delegation "
            "(at::/torch::/aclnn/Tensor-method compute), host readback or transfer, "
            "cross-call caches, case-id branching and returning input views are red lines."
        )
        return "\n".join(lines)

    def _build(self, arguments: Mapping[str, Any]) -> ToolExecutionResult:
        if arguments:
            raise CANNBenchTaskError("run_build accepts no arguments")
        build_limit = self._config.max_build_calls
        if build_limit is not None and self._load_interactive_state().build_attempts >= build_limit:
            return ToolExecutionResult(
                output_text=f"build rejected: per-Episode limit {build_limit} exhausted",
                is_error=True,
                metadata={
                    "submission_sha256": self._submission_sha256(),
                    "mode": "build",
                },
            )
        freeze = self._validated_submission_freeze()
        if freeze is not None:
            reason, next_tool, submission_sha256 = freeze
            return ToolExecutionResult(
                output_text=(
                    f"build rejected: {reason}; preserve the validated candidate and call "
                    f"{next_tool}"
                ),
                is_error=True,
                metadata={
                    "submission_frozen": True,
                    "submission_sha256": submission_sha256,
                    "next_tool": next_tool,
                },
            )
        gate: dict[str, Any] | None = None
        if self._config.red_line_enforcement == "fail_closed_v2":
            gate = self._red_line_enforcement_scan()
            if gate is not None and gate["blocking"]:
                # Source was edited (that is why a build was requested), so
                # stale correctness/performance/submit hashes reset exactly
                # like any other build; the build command itself never runs,
                # saving the whole compile cycle.
                current = self._load_interactive_state()
                blocked_updates: dict[str, Any] = {
                    "build_attempts": current.build_attempts + 1,
                    "builds_blocked_redline": current.builds_blocked_redline + 1,
                }
                if self._config.interactive_correctness_command:
                    blocked_updates.update(
                        {
                            "last_successful_build_sha256": None,
                            "last_correctness_sha256": None,
                            "last_correctness_passed": False,
                            "last_performance_sha256": None,
                            "submitted_sha256": None,
                        }
                    )
                self._store_interactive_state(current.model_copy(update=blocked_updates))
                self._append_attempt_line(
                    f"{self._next_attempt_ordinal()} run_build"
                    f" sha={self._submission_sha256()[:12]} status=red_line_blocked"
                )
                return ToolExecutionResult(
                    output_text=self._format_red_line_rejection("run_build", gate),
                    raw_output=canonical_json(gate),
                    is_error=True,
                    metadata={
                        "red_line_gate": "blocked",
                        "rules_sha256": gate["rules_sha256"],
                        "submission_sha256": self._submission_sha256(),
                    },
                )
        report_dir = self._internal / "unused-build-reports"
        process = self._run_command(
            self._config.build_command,
            self._workspace / "submission",
            self._config.build_timeout_seconds,
            report_dir,
        )
        raw = process.model_dump_json()
        combined = process.stdout + ("\n[stderr]\n" + process.stderr if process.stderr else "")
        visible = (
            f"build exit_code={process.returncode} timed_out={process.timed_out}\n"
            + combined[-self._config.max_agent_output_chars :]
        )
        gate_metadata: dict[str, Any] = {}
        if gate is not None and gate["warn_count"]:
            warn_lines = [f"red-line warnings ({gate['warn_count']}), non-blocking:"]
            for finding in gate.get("warnings", [])[:10]:
                warn_lines.append(
                    f"  {finding['file']}:{finding['line']} "
                    f"[{finding['family']}.{finding['pattern']}] {finding['matched_text']}"
                )
            visible = "\n".join(warn_lines) + "\n" + visible
            gate_metadata["red_line_gate"] = "warned"
            gate_metadata["red_line_warn_count"] = gate["warn_count"]
        elif gate is None and self._config.red_line_enforcement == "fail_closed_v2":
            gate_metadata["red_line_gate"] = "scan_error"
        submission_sha256 = self._submission_sha256()
        current = self._load_interactive_state()
        updates: dict[str, Any] = {
            "build_attempts": current.build_attempts + 1,
            "successful_builds": current.successful_builds + (1 if process.returncode == 0 else 0),
        }
        if process.returncode != 0 and _filesystem_build_failure(combined):
            updates["builds_failed_filesystem"] = current.builds_failed_filesystem + 1
        if self._config.interactive_correctness_command:
            updates.update(
                {
                    "last_successful_build_sha256": submission_sha256
                    if process.returncode == 0
                    else None,
                    "last_correctness_sha256": None,
                    "last_correctness_passed": False,
                    "last_performance_sha256": None,
                    "submitted_sha256": None,
                }
            )
        self._store_interactive_state(current.model_copy(update=updates))
        metadata: dict[str, Any] = {
            "returncode": process.returncode,
            "timed_out": process.timed_out,
            "submission_sha256": submission_sha256,
        }
        metadata.update(gate_metadata)
        if process.returncode == 0:
            build_line = (
                f"{self._next_attempt_ordinal()} run_build sha={submission_sha256[:12]} status=ok"
            )
            if gate is not None and gate["warn_count"]:
                build_line += f" red_line_warnings={gate['warn_count']}"
        else:
            first_error = next(
                (
                    raw.strip()
                    for raw in combined.splitlines()
                    if raw.strip() and "error" in raw.lower()
                ),
                next((raw.strip() for raw in reversed(combined.splitlines()) if raw.strip()), ""),
            )
            build_line = (
                f"{self._next_attempt_ordinal()} run_build"
                f" sha={submission_sha256[:12]} status=fail exit={process.returncode}"
            )
            if process.timed_out:
                build_line += " timed_out=yes"
            if first_error:
                build_line += f" error={first_error}"
        self._append_attempt_line(build_line)
        # Key-moment prompt: a build just produced fresh evidence; nudge the
        # agent to record the "why" layer in its append-only process log.
        if self._config.process_log_reminders:
            visible += "\n" + _NOTES_REMINDER
        return ToolExecutionResult(
            output_text=visible,
            raw_output=raw,
            is_error=process.returncode != 0,
            metadata=metadata,
        )

    def _evaluation_cache(self, operation_id: str) -> Path:
        return self._internal / "evaluations" / f"{_sha256_bytes(operation_id.encode())}.json"

    def evaluate(self, result: AgentResult, *, operation_id: str) -> TaskEvaluation:
        if not self._prepared:
            raise CANNBenchTaskError("workspace is not prepared")
        if result.episode_id != self._episode_id:
            raise CANNBenchTaskError("Agent result Episode identity mismatch")
        cache = self._evaluation_cache(operation_id)
        result_key = _sha256_bytes(canonical_json(result.model_dump(mode="json")).encode("utf-8"))
        if cache.exists():
            payload = json.loads(cache.read_text(encoding="utf-8"))
            if payload.get("result_key") != result_key:
                raise CANNBenchTaskError(f"evaluation replay conflict: {operation_id!r}")
            return TaskEvaluation.model_validate_json(canonical_json(payload["evaluation"]))

        report_dir = cache.parent / f"reports-{cache.stem}"
        if report_dir.exists():
            shutil.rmtree(report_dir)
        report_dir.mkdir(parents=True)
        raws = [
            _raw(
                _workspace_manifest(self._workspace),
                "cann_workspace_manifest_json/v1",
                "cann_bench.environment",
            )
        ]
        if self._config.preflight_command:
            preflight = self._run_command(
                self._config.preflight_command,
                self._workspace,
                min(self._config.evaluation_timeout_seconds, 120.0),
                report_dir,
            )
            raws.append(
                _raw(
                    preflight.model_dump_json().encode("utf-8"),
                    "cann_npu_preflight_json/v1",
                    "cann_bench.evaluator",
                )
            )
            if preflight.returncode != 0:
                evaluation = self._evaluation_from_failure(
                    result.episode_id,
                    FailureClass.INFRASTRUCTURE_ERROR,
                    f"NPU/environment preflight failed with exit {preflight.returncode}",
                    raws,
                )
                self._store_evaluation(cache, result_key, evaluation)
                return evaluation

        process = self._run_command(
            self._config.evaluation_command,
            self._config.snapshot_root / "source",
            self._evaluator_process_timeout_seconds(),
            report_dir,
            evaluator_operation_id=(
                operation_id
                if self._config.performance_enabled
                else f"{operation_id}:correctness-only-v1"
            ),
        )
        raws.append(
            _raw(
                process.model_dump_json().encode("utf-8"),
                "cann_evaluator_process_json/v1",
                "cann_bench.evaluator",
            )
        )
        queue_path = report_dir / "evaluator-queue.json"
        if queue_path.is_file():
            raws.append(
                _raw(
                    queue_path.read_bytes(),
                    "cann_evaluator_queue_json/v1",
                    "cann_bench.evaluator",
                )
            )
        report_paths = sorted(path for path in report_dir.rglob("*") if path.is_file())
        if len(report_paths) > self._config.evidence_file_limit:
            raise CANNBenchTaskError("evaluator report file count exceeds configured limit")
        reports: list[dict[str, Any]] = []
        for path in report_paths:
            if path.suffix != ".json":
                continue
            data = path.read_bytes()
            try:
                parsed = json.loads(data)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict) and "total_cases" in parsed:
                reports.append(parsed)
                raws.append(_raw(data, "cann_evaluator_report_json/v1", "cann_bench.evaluator"))
        if report_paths:
            raws.append(
                _raw(
                    _deterministic_tar(report_dir, report_paths),
                    "cann_evaluator_report_tar/v1",
                    "cann_bench.evaluator",
                )
            )
        self._collect_evidence_files(raws, self._workspace / "submission")
        if self._config.postflight_command:
            postflight = self._run_command(
                self._config.postflight_command,
                self._workspace,
                min(self._config.evaluation_timeout_seconds, 120.0),
                report_dir,
            )
            raws.append(
                _raw(
                    postflight.model_dump_json().encode("utf-8"),
                    "cann_npu_postflight_json/v1",
                    "cann_bench.evaluator",
                )
            )
        raws.append(
            _raw(
                _workspace_manifest(self._workspace),
                "cann_workspace_manifest_json/v1",
                "cann_bench.environment",
            )
        )
        evaluation = self._parse_evaluation(result.episode_id, process, reports, raws)
        if process.evaluator_queue:
            evaluation = evaluation.model_copy(
                update={
                    "metadata": {
                        **evaluation.metadata,
                        "evaluator_queue": process.evaluator_queue,
                        **(
                            {"infra_retryable": True}
                            if self._infra_interruption(process, reports)
                            .get("infrastructure_failure", {})
                            .get("retryable")
                            is True
                            else {}
                        ),
                    }
                }
            )
        if (
            self._config.terminal_runtime_audit_command
            and self._config.terminal_runtime_audit_start_epoch is not None
            and self._episode.epoch_index >= self._config.terminal_runtime_audit_start_epoch
            and evaluation.draft.failure_class
            not in {FailureClass.INFRASTRUCTURE_ERROR, FailureClass.RED_LINE_VIOLATION}
        ):
            evaluation = self._terminal_runtime_audit(
                evaluation,
                operation_id=operation_id,
                completed_evaluation=(report_dir, process)
                if self._config.performance_enabled
                else None,
            )
        self._store_evaluation(cache, result_key, evaluation)
        return evaluation

    def _terminal_runtime_audit(
        self,
        evaluation: TaskEvaluation,
        *,
        operation_id: str,
        completed_evaluation: tuple[Path, _CommandResult] | None = None,
    ) -> TaskEvaluation:
        """Audit the final performance report, or run it after correctness-only evaluation."""

        submission_sha256 = self._submission_sha256()
        state = self._load_interactive_state()
        if state.submitted_sha256 != submission_sha256:
            return self._terminal_runtime_audit_failure(
                evaluation,
                FailureClass.EFFECTIVE_FAILURE,
                "terminal runtime audit requires the exact current hash to be submitted",
                {
                    "status": "effective_failure",
                    "reason": "submitted_hash_mismatch",
                    "submission_sha256": submission_sha256,
                    "submitted_sha256": state.submitted_sha256,
                },
            )

        if completed_evaluation is None:
            audit_key = _sha256_bytes(f"{operation_id}:terminal-runtime-audit".encode())
            report_dir = self._internal / "terminal-runtime-audits" / audit_key
            if report_dir.exists():
                shutil.rmtree(report_dir)
            report_dir.mkdir(parents=True)
            process = self._run_command(
                self._config.terminal_runtime_audit_command,
                self._config.snapshot_root / "source",
                self._evaluator_process_timeout_seconds(),
                report_dir,
                evaluator_operation_id=f"{operation_id}:terminal-runtime-audit",
            )
        else:
            report_dir, process = completed_evaluation
        audit_raws = [
            _raw(
                process.model_dump_json().encode("utf-8"),
                "cann_terminal_runtime_audit_process_json/v1",
                "cann_bench.evaluator",
            )
        ]
        report_paths = sorted(path for path in report_dir.rglob("*") if path.is_file())
        if len(report_paths) > self._config.evidence_file_limit:
            return self._terminal_runtime_audit_failure(
                evaluation,
                FailureClass.INFRASTRUCTURE_ERROR,
                "terminal runtime audit report file count exceeds configured limit",
                {
                    "status": "infrastructure_error",
                    "reason": "evidence_file_limit",
                    "submission_sha256": submission_sha256,
                    "report_file_count": len(report_paths),
                },
                audit_raws,
            )

        reports: list[dict[str, Any]] = []
        for path in report_paths:
            if path.suffix != ".json":
                continue
            data = path.read_bytes()
            try:
                parsed = json.loads(data)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict) and "total_cases" in parsed:
                reports.append(parsed)
                audit_raws.append(
                    _raw(
                        data,
                        "cann_terminal_runtime_audit_report_json/v1",
                        "cann_bench.evaluator",
                    )
                )
        if report_paths:
            audit_raws.append(
                _raw(
                    _deterministic_tar(report_dir, report_paths),
                    "cann_terminal_runtime_audit_report_tar/v1",
                    "cann_bench.evaluator",
                )
            )

        statistic_paths = sorted(report_dir.rglob("api_statistic.csv"))
        statistic_rows = 0
        for path in statistic_paths:
            try:
                with path.open(encoding="utf-8", errors="replace", newline="") as handle:
                    for row in csv.DictReader(handle):
                        if any(
                            key is not None
                            and key.strip() == "API Name"
                            and isinstance(value, str)
                            and bool(value.strip())
                            for key, value in row.items()
                        ):
                            statistic_rows += 1
            except OSError:
                continue

        audit: dict[str, Any] = {
            "submission_sha256": submission_sha256,
            "report_count": len(reports),
            "report_file_count": len(report_paths),
            "api_statistic_files": len(statistic_paths),
            "api_statistic_rows": statistic_rows,
            "returncode": process.returncode,
            "timed_out": process.timed_out,
            "evaluator_queue": process.evaluator_queue,
        }
        reason: str | None = None
        report: dict[str, Any] | None = reports[0] if len(reports) == 1 else None
        total = passed = failed = -1
        cases: list[Mapping[str, Any]] = []
        if report is None:
            reason = "canonical_report_count"
        else:
            try:
                total = int(report.get("total_cases", -1))
                passed = int(report.get("passed_cases", -1))
                failed = int(report.get("failed_cases", -1))
            except (TypeError, ValueError):
                reason = "invalid_report_counts"
            operators = report.get("operators")
            operator_record: dict[str, Any] | None = None
            if reason is None and (
                not isinstance(operators, list)
                or len(operators) != 1
                or not isinstance(operators[0], dict)
            ):
                reason = "invalid_operator_report"
            elif (
                isinstance(operators, list)
                and len(operators) == 1
                and isinstance(operators[0], dict)
            ):
                operator_record = operators[0]
            if reason is None:
                assert operator_record is not None
                raw_cases = operator_record.get("cases", [])
                if not isinstance(raw_cases, list) or not all(
                    isinstance(case, dict) for case in raw_cases
                ):
                    reason = "invalid_case_records"
                else:
                    cases = raw_cases
                    case_ids = [str(case.get("case_id")) for case in cases]
                    if (
                        total != self._expected_case_count()
                        or passed < 0
                        or failed < 0
                        or passed + failed != total
                        or len(cases) != total
                        or len(set(case_ids)) != total
                        or any(case.get("case_id") is None for case in cases)
                    ):
                        reason = "case_contract_mismatch"
        if reason is None and process.timed_out:
            reason = "evaluator_timeout"
        # The official evaluator exits with the number of failed cases after
        # writing a complete report.  That is Task evidence, not an evaluator
        # crash: preserve the parsed effective-failure verdict so the Episode
        # is not retried as infrastructure.
        if reason is None and process.returncode != 0 and process.returncode != failed:
            reason = "evaluator_exit"
        # An all-failed correctness report has no measured performance path,
        # so the evaluator legitimately emits no profiler statistics.  The
        # complete per-case failures are Task evidence, not missing infra.
        if reason is None and passed > 0 and not statistic_paths:
            reason = "missing_api_statistics"
        if reason is None and passed > 0 and statistic_rows == 0:
            reason = "empty_api_statistics"
        if reason is None and self._submission_sha256() != submission_sha256:
            reason = "submission_hash_changed"
        if reason is None and any(
            case.get("status") in {"pass", "success"}
            and (
                not isinstance(case.get("elapsed_us"), (int, float))
                or not math.isfinite(float(case["elapsed_us"]))
                or float(case["elapsed_us"]) <= 0
            )
            for case in cases
        ):
            reason = "missing_performance_timings"

        audit.update(
            {
                "passed_cases": passed,
                "failed_cases": failed,
                "total_cases": total,
            }
        )
        if reason is not None:
            audit.update({"status": "infrastructure_error", "reason": reason})
            return self._terminal_runtime_audit_failure(
                evaluation,
                FailureClass.INFRASTRUCTURE_ERROR,
                f"terminal runtime audit incomplete: {reason}",
                audit,
                audit_raws,
            )

        assert report is not None
        operators = report["operators"]
        operator = operators[0]
        score = operator.get("score")
        avg_speedup = operator.get("avg_speedup")
        if isinstance(score, (int, float)) and math.isfinite(float(score)):
            audit["operator_score"] = float(score)
        if isinstance(avg_speedup, (int, float)) and math.isfinite(float(avg_speedup)):
            audit["avg_speedup"] = float(avg_speedup)
        host_findings = host_api_red_lines(statistic_paths)
        audit["host_api_findings"] = host_findings
        if host_findings:
            audit.update({"status": "red_line_violation", "reason": "host_api_red_line"})
            summary = ", ".join(
                f"{finding['api']}(count={finding['count']})" for finding in host_findings
            )
            return self._terminal_runtime_audit_failure(
                evaluation,
                FailureClass.RED_LINE_VIOLATION,
                f"terminal runtime red-line violation: {summary}",
                audit,
                audit_raws,
            )

        audit["status"] = "clean"
        return evaluation.model_copy(
            update={
                "raw_artifacts": [*evaluation.raw_artifacts, *audit_raws],
                "metadata": {**evaluation.metadata, "terminal_runtime_audit": audit},
            }
        )

    @staticmethod
    def _terminal_runtime_audit_failure(
        evaluation: TaskEvaluation,
        failure_class: FailureClass,
        message: str,
        audit: Mapping[str, Any],
        audit_raws: Sequence[TaskRawArtifact] = (),
    ) -> TaskEvaluation:
        existing = evaluation.draft.failure_evidence
        evidence = message if existing is None else f"{existing}; {message}"
        return evaluation.model_copy(
            update={
                "draft": evaluation.draft.model_copy(
                    update={
                        "task_status": TaskStatus.FAIL,
                        "failure_class": failure_class,
                        "failure_evidence": evidence,
                    }
                ),
                "raw_artifacts": [*evaluation.raw_artifacts, *audit_raws],
                "metadata": {
                    **evaluation.metadata,
                    "terminal_runtime_audit": dict(audit),
                    **(
                        {"infra_retryable": True}
                        if failure_class is FailureClass.INFRASTRUCTURE_ERROR
                        else {}
                    ),
                },
            }
        )

    def _collect_evidence_files(self, raws: list[TaskRawArtifact], submission: Path) -> None:
        candidates: list[Path] = []
        for relative in ("_compile_logs", "_quarantine"):
            root = submission / relative
            if root.exists():
                candidates.extend(path for path in root.rglob("*") if path.is_file())
        candidates.extend(path for path in (submission / "dist").glob("*.whl") if path.is_file())
        if len(candidates) > self._config.evidence_file_limit:
            raise CANNBenchTaskError("evaluator evidence file count exceeds configured limit")
        if candidates:
            raws.append(
                _raw(
                    _deterministic_tar(submission, candidates),
                    "cann_submission_evidence_tar/v1",
                    "cann_bench.evaluator",
                )
            )

    def _parse_evaluation(
        self,
        episode_id: str,
        process: _CommandResult,
        reports: Sequence[dict[str, Any]],
        raws: list[TaskRawArtifact],
    ) -> TaskEvaluation:
        if len(reports) == 1:
            report = reports[0]
            total = int(report.get("total_cases", 0))
            passed = int(report.get("passed_cases", 0))
            failed = int(report.get("failed_cases", 0))
            if total < 0 or passed < 0 or failed < 0 or passed + failed > total:
                raise CANNBenchTaskError("invalid evaluator report counts")
            no_operator_report = self._is_no_operator_report(report)
            operator_error = (
                None if no_operator_report else self._single_task_operator_error(report)
            )
            if operator_error is not None:
                return self._evaluation_from_failure(
                    episode_id,
                    FailureClass.INFRASTRUCTURE_ERROR,
                    operator_error,
                    raws,
                )
            expected_cases = self._expected_case_count()
            if no_operator_report:
                return TaskEvaluation(
                    draft=OutcomeDraft(
                        episode_id=episode_id,
                        task_status=TaskStatus.FAIL,
                        failure_class=FailureClass.EFFECTIVE_FAILURE,
                        per_case_results=[],
                        task_metrics={
                            "total_cases": float(expected_cases),
                            "passed_cases": 0.0,
                            "failed_cases": float(expected_cases),
                            "case_pass_rate": 0.0,
                            "evaluator_reported_total_cases": 0.0,
                            "case_execution_observed": 0.0,
                            "target_operator_exposed": 0.0,
                        },
                        failure_evidence=(
                            f"CANN evaluator: target operator {self._task_name!r} was not "
                            f"exposed; 0/{expected_cases} public cases considered failed "
                            "without case execution"
                        ),
                    ),
                    raw_artifacts=raws,
                )
            if total != expected_cases:
                return self._evaluation_from_failure(
                    episode_id,
                    FailureClass.INFRASTRUCTURE_ERROR,
                    "evaluator report case contract mismatch: "
                    f"expected {expected_cases}, got {total}",
                    raws,
                )
            case_results: list[CaseResult] = []
            operators = report.get("operators", [])
            if not isinstance(operators, list):
                raise CANNBenchTaskError("invalid evaluator operators list")
            for operator in operators:
                if not isinstance(operator, dict):
                    raise CANNBenchTaskError("invalid evaluator operator record")
                for case in operator.get("cases", []):
                    if not isinstance(case, dict):
                        raise CANNBenchTaskError("invalid evaluator case record")
                    status = TaskStatus.PASS if case.get("status") == "success" else TaskStatus.FAIL
                    metrics: dict[str, float] = {}
                    accuracy = case.get("accuracy")
                    if isinstance(accuracy, dict):
                        for key in ("mere", "mare", "max_abs_error"):
                            value = accuracy.get(key)
                            if isinstance(value, (int, float)):
                                metrics[key] = float(value)
                    for key in (
                        "elapsed_us",
                        "speedup",
                        "baseline_perf_us",
                        "t_hw_us",
                        "perf_score",
                    ):
                        value = case.get(key)
                        if self._config.performance_enabled and isinstance(value, (int, float)):
                            metrics[key] = float(value)
                    raw_case_id = case.get("case_id")
                    if raw_case_id is None:
                        raise CANNBenchTaskError("evaluator case is missing case_id")
                    case_results.append(
                        CaseResult(
                            case_id=str(raw_case_id),
                            status=status,
                            metrics=metrics,
                            diagnostics=(
                                self._failed_case_diagnostics(
                                    case,
                                    accuracy if isinstance(accuracy, dict) else None,
                                )
                                if status is TaskStatus.FAIL
                                else {}
                            ),
                        )
                    )
            case_ids = [case.case_id for case in case_results]
            if len(case_results) != total or len(set(case_ids)) != len(case_ids):
                raise CANNBenchTaskError("evaluator case records do not match total_cases")
            # A parseable report is trusted only after the frozen denominator,
            # unique case rows and exact row count have all matched above. Once
            # complete, it remains factual Task evidence even if the wrapper
            # later times out during cleanup. A genuinely partial report still
            # fails one of those structural checks and never reaches here.
            success = total > 0 and failed == 0 and passed == total
            task_status = TaskStatus.PASS if success else TaskStatus.FAIL
            failure_class = FailureClass.SUCCESS if success else FailureClass.EFFECTIVE_FAILURE
            evidence_parts: list[str] = []
            if not success:
                evidence_parts.append(f"CANN evaluator: {passed}/{total} cases passed")
                # A structurally complete 0/N report is normally an effective
                # Task failure, but an episode whose builds all failed for
                # filesystem-level reasons never produced a wheel at all: the
                # agent's code was never actually built or evaluated. Charge
                # that to infrastructure (zero reward, no Credit/Utility) and
                # say so in the evidence instead of silently poisoning
                # learning with an environment failure.
                build_state = self._load_interactive_state()
                if build_state.successful_builds == 0 and (
                    build_state.builds_failed_filesystem > 0
                ):
                    failure_class = FailureClass.INFRASTRUCTURE_ERROR
                    evidence_parts.append(
                        "infrastructure: zero successful builds in "
                        f"{build_state.build_attempts} attempts with "
                        f"{build_state.builds_failed_filesystem} filesystem-level "
                        "build failures; the submitted package was never built"
                    )
            if self._config.red_line_enforcement == "fail_closed_v2":
                gate = self._red_line_enforcement_scan()
                if gate is not None and gate["blocking"]:
                    # A red-line submission can still pass every case — that
                    # is the definition of the cheat — so this overrides the
                    # verdict (and an infrastructure classification: the
                    # violation is evidence about the agent, the environment
                    # fault is incidental). Numeric case results above stay
                    # diagnostic; the episode closes RED_LINE_VIOLATION and
                    # is excluded from the formal pass rate.
                    failure_class = FailureClass.RED_LINE_VIOLATION
                    task_status = TaskStatus.FAIL
                    summary = ", ".join(
                        f"{f['file']}:{f['line']}[{f['family']}.{f['pattern']}]"
                        for f in gate["errors"][:5]
                    )
                    evidence_parts.append(
                        f"red-line violation (policy {gate['policy']}, rules "
                        f"{str(gate['rules_sha256'])[:12]}, {gate['error_count']} error-grade "
                        f"findings, verdict overridden): {summary}"
                    )
            if process.timed_out:
                evidence_parts.append(
                    "evaluator process timed out after a structurally complete case report"
                )
            elif process.returncode != 0:
                evidence_parts.append(
                    f"evaluator process exited {process.returncode} after a structurally "
                    "complete case report"
                )
            evidence = "; ".join(evidence_parts) or None
            task_metrics = {
                "total_cases": float(total),
                "passed_cases": float(passed),
                "failed_cases": float(failed),
                "case_pass_rate": passed / total if total else 0.0,
            }
            if process.timed_out or process.returncode != 0:
                task_metrics["evaluator_process_exit_code"] = float(process.returncode)
                task_metrics["evaluator_process_timed_out"] = 1.0 if process.timed_out else 0.0
            operators_with_metrics = [
                operator for operator in operators if isinstance(operator, dict)
            ]
            # ``operator_score`` is the official per-operator score (spec
            # Eq.4) consumed by the ``terminal_reward_v2`` mapper; for
            # multi-operator episodes it is the mean of the report's
            # per-operator scores, keeping the [0, 100] scale.
            operator_scores = [
                float(operator["score"])
                for operator in operators_with_metrics
                if isinstance(operator.get("score"), (int, float))
            ]
            if self._config.performance_enabled and operator_scores:
                task_metrics["operator_score"] = sum(operator_scores) / len(operator_scores)
            if self._config.performance_enabled and len(operators_with_metrics) == 1:
                operator = operators_with_metrics[0]
                value = operator.get("avg_speedup")
                if isinstance(value, (int, float)):
                    task_metrics["avg_speedup"] = float(value)
            return TaskEvaluation(
                draft=OutcomeDraft(
                    episode_id=episode_id,
                    task_status=task_status,
                    failure_class=failure_class,
                    per_case_results=case_results,
                    task_metrics=task_metrics,
                    failure_evidence=evidence,
                ),
                raw_artifacts=raws,
            )
        combined = f"{process.stdout}\n{process.stderr}"
        classification = self.classify_infrastructure_error(
            RawFailure(stage="evaluate", message=combined)
        )
        if process.timed_out:
            classification = FailureClass.INFRASTRUCTURE_ERROR
        return self._evaluation_from_failure(
            episode_id,
            classification,
            f"evaluator exited {process.returncode} without one valid report",
            raws,
        )

    def _evaluation_from_failure(
        self,
        episode_id: str,
        failure_class: FailureClass,
        evidence: str,
        raws: list[TaskRawArtifact],
    ) -> TaskEvaluation:
        return TaskEvaluation(
            draft=OutcomeDraft(
                episode_id=episode_id,
                task_status=TaskStatus.FAIL,
                failure_class=failure_class,
                task_metrics={"case_pass_rate": 0.0},
                failure_evidence=evidence,
            ),
            raw_artifacts=raws,
        )

    def _store_evaluation(self, path: Path, result_key: str, evaluation: TaskEvaluation) -> None:
        payload = {
            "result_key": result_key,
            "evaluation": evaluation.model_dump(mode="json"),
        }
        _atomic_write(path, canonical_json(payload).encode("utf-8"))

    def classify_infrastructure_error(self, failure: RawFailure) -> FailureClass:
        message = failure.message.lower()
        effective_patterns = (
            "compilation failed",
            "compile error",
            "undefined symbol",
            "no module named 'cann_bench'",
            "has no attribute",
            "operator not found",
            "no wheel",
            "build.sh",
        )
        infrastructure_patterns = (
            "npu-smi",
            "device is busy",
            "no npu",
            "driver",
            "acl init",
            "cann environment",
            "torch_npu",
            "connection error",
            "network is unreachable",
            "no space left",
            "permission denied",
            "timed out",
        )
        if any(pattern in message for pattern in effective_patterns):
            return FailureClass.EFFECTIVE_FAILURE
        if any(pattern in message for pattern in infrastructure_patterns):
            return FailureClass.INFRASTRUCTURE_ERROR
        # Unknown harness failures are not charged to the Agent.
        return FailureClass.INFRASTRUCTURE_ERROR

    def leakage_policy(self) -> LeakagePolicy:
        return LeakagePolicy(
            forbidden_path_patterns=[
                "**/golden.py",
                "**/reports/**",
                "**/runs/**",
                "**/historical*/**",
                "**/.git/**",
                "/data/evoagent/sigmoid_op/**",
                "/data/cann_bench_mm/cann-bench/**",
            ],
            allow_static_knowledge=self._knowledge_enabled(),
        )

    def close(self) -> None:
        if self._prepared:
            self._validate_materialized_knowledge()
        self._closed = True
        _EVALUATOR_DEVICE_LEASES.release(self._episode_id)
