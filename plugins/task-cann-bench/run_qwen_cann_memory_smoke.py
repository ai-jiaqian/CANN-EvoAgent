#!/usr/bin/env python3
"""Two-Episode Qwen CANN Memory mechanism smoke (Arms B/C).

Uses the shared L1 Task/runtime configuration for one
full ``ExperimentRunner`` schedule over exactly two sealed full-L1 instances
(default ``sigmoid`` then ``mish``) and one chosen Memory arm — B
(``similarity_memory_v1``) or C (``memrl_value_v1``, default) — epoch/replicate
1, Fresh Runtime per Episode, Qwen3.6-27B OpenAI profile (thinking on by
default, per-response cap 8192) and the selected versioned calibration Budget
Profile (explicitly not a formal budget). The resolved base config declares
``memory.former.component_id="cann_evidence_capsule_v1"`` so A/B/C
comparability and the actual Former wiring are attested from the committed
``cann_evidence_capsule/v2`` capsule payloads.

- ``--dry-run`` is entirely offline and sealed exactly like the L1 harness:
  it validates the deployment/budget IDs, required resources, frozen Task
  snapshot identity, empty Static Knowledge and task counts, then writes a
  sealed plan. Git state is provenance only; historical stage evidence is not
  a startup prerequisite. It
  never opens a socket, launches a Worker/sandbox/evaluator, touches an NPU,
  or reads credential bytes; it may only ``stat`` the supplied credential
  paths.
- The default real mode checks ``/health`` and authenticated ``/models``, then runs
  one full ``ExperimentRunner`` run (canonical Engine/CAS/SQLite/workspace
  preserved), then fail-closed mechanism acceptance: both Episodes must reach
  complete(+1) or effective_failure(-1) with exactly one evaluation and log
  completeness; infra/budget/invalid/cancel/plugin outcomes reject the smoke.
  Raw/Usage/tool identity/wire pins and evaluator-report matching are
  identical to the L1 harness.
- Memory invariants (mechanism only, never Memory benefit):
  * Arm B: Episode 1 retrieval is null (no candidates/selection/injection);
    Episode 1 commits exactly one memory entry, emits no self-credit and no
    utility update; Episode 2 recalls/selects/injects exactly that memory ID
    with injected artifact token_count > 0 and the exact injected text in the
    first provider request; no credit or Q updates anywhere.
  * Arm C: the same visibility/injection invariants, plus Episode 2 emits
    exactly one uniform credit for the injected ID and exactly one terminal
    Monte Carlo Q update from the declared initial Q (0.5) with the
    configured alpha (0.1) and the terminal reward (+1 or -1); the new
    Episode-1 memory receives no self-credit and the Episode-2 memory is
    committed only after the Episode-2 injection (event-order checked).
  * Both arms: every committed capsule parses as ``cann_evidence_capsule/v2``
    with evidence refs, per-case metrics, build summary and write evidence,
    and no forbidden golden/report content in the renderable/searchable
    views; the memory-context artifact hash matches its event and the first
    provider request.
- Evidence is recursively scanned and sealed exactly like the L1 harness.

This is a mechanism smoke: it claims only that the Memory pipeline is wired
correctly across two Episodes. It never claims Memory benefit, kernel
correctness, or performance.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import re
import secrets
import shutil
import sys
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

import run_qwen_cann_l1_arm_a as l1

p3 = l1.p3
p4 = l1.p4
p5 = l1.p5

from memrl.contracts.runtime import AgentRunRequest, Budget, RuntimeEvent
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventType
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.engine.errors import EpisodePaused
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.runner import (
    ExperimentDeps,
    ExperimentResult,
    ExperimentRunner,
    abc_profile_factory,
)
from memrl.experiment.scheduler import ScheduledEpisode
from memrl.memory import formers as memory_formers
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.formers import CANNEvidenceCapsuleFormer
from memrl.memory.learner import MonteCarloUtilityConfig
from memrl.memory.profiles import PROFILE_B_ID, PROFILE_C_ID
from memrl.runtimes import CredentialBroker, OpenAiCompatibleProfile
from memrl.runtimes.pi_sdk import PiSdkAgentRuntime, PiSdkRuntimeConfig
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import verify_export_checksums
from memrl.storage.replay import validate_store
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.storage.vectors import VectorDtype
from memrl.tasks.cann_bench import (
    FROZEN_COMMIT,
    CANNBenchConfig,
    CANNBenchSuite,
    CANNBenchTaskError,
    _sha256_file,
)

ENDPOINT = l1.ENDPOINT
MODEL = l1.MODEL
DEFAULT_SEED = l1.DEFAULT_SEED
DEFAULT_MAX_TOKENS = l1.DEFAULT_MAX_TOKENS
SCANNER_POLICY = "observe_only_v1"
REQUEST_TIMEOUT_SECONDS = l1.REQUEST_TIMEOUT_SECONDS
CANN_TOOLS = l1.CANN_TOOLS

AUDITED_SANDBOX_SHA256 = l1.AUDITED_SANDBOX_SHA256
AUDITED_EVALUATOR_SHA256 = l1.AUDITED_EVALUATOR_SHA256
# Full-L1 snapshot defaults/pins are inherited verbatim from the L1 harness.
CANN_SOURCE_LEDGER_SHA256 = l1.CANN_SOURCE_LEDGER_SHA256
CANN_PUBLIC_LEDGER_SHA256 = l1.CANN_PUBLIC_LEDGER_SHA256
CANN_TEMPLATE_LEDGER_SHA256 = l1.CANN_TEMPLATE_LEDGER_SHA256
EXPECTED_SNAPSHOT_HASH = l1.EXPECTED_SNAPSHOT_HASH
DEFAULT_SNAPSHOT_ROOT = l1.DEFAULT_SNAPSHOT_ROOT
L1_INSTANCES = l1.L1_INSTANCES

SANDBOX_SCRIPT = l1.SANDBOX_SCRIPT
EVALUATOR_SCRIPT = l1.EVALUATOR_SCRIPT

RUNTIME_PLUGIN_ID = l1.RUNTIME_PLUGIN_ID
RUNTIME_VERSION = l1.RUNTIME_VERSION

#: Per-Episode calibration budget, identical to the L1 harness (not a formal
#: budget; it only bounds the run so a wedged Agent terminates).
# Reuse the full-L1 mapping directly so a later calibration change cannot make
# Memory treatment differ through an accidental non-Memory resource budget.
ENGINE_BUDGET = dict(l1.ENGINE_BUDGET)
BUDGET_DECLARATION = l1.BUDGET_DECLARATION

#: Exactly two Episodes in declared L1 order; the default exercises the two
#: accepted smoke instances.
DEFAULT_INSTANCES = ("sigmoid", "mish")
DEFAULT_ARM = "C"
ARM_PROFILE_IDS = {"B": PROFILE_B_ID, "C": PROFILE_C_ID}

#: Resolved base config must declare the accepted evidence-preserving Former
#: so A/B/C differ only in the declared experimental factors.
FORMER_COMPONENT_ID = CANNEvidenceCapsuleFormer.component_id
FORMER_PAYLOAD_SCHEMA = "cann_evidence_capsule/v2"

#: Declared Monte Carlo utility defaults (profile C): Q <- Q + alpha*(r - Q)
#: from the declared initial Q. Verified exactly against the committed
#: UTILITIES_UPDATED estimate and the store projection.
MONTE_CARLO = MonteCarloUtilityConfig()
MONTE_CARLO_ALPHA = MONTE_CARLO.alpha
Q_INIT = DEFAULT_Q_INIT

SYSTEM_INSTRUCTION = (
    "Two-Episode Qwen CANN Memory mechanism smoke (Arm B/C). Implement the "
    "requested CANN operator using only the declared neutral tools, aiming for a "
    "correct and performant implementation. Never access external resources or "
    "paths outside the Fresh workspace."
)

REFLECTION_RUNTIME_INSTRUCTION = (
    "Post-Verifier CANN memory reflection. Use no tools. Follow the supplied "
    "reflection schema and ground every lesson in the supplied episode evidence."
)


class SmokeEmbedder:
    """Harness-local dimension-1 embedder for the two-Episode mechanism smoke.

    Every non-empty text embeds to the same unit vector ``[1.0]`` (empty text
    to ``[0.0]``), so cosine similarity between any two non-empty texts is
    exactly 1.0. This is deliberate: the smoke attests the *wiring* of the
    recall/select/inject/credit/Q pipeline across two Episodes, and Arm C's
    value selection gates candidates on strictly positive similarity
    (``similarity > delta``, delta = 0.0). A signed hash embedder makes that
    gate a coin flip for the fixed sigmoid/mish text pair; the constant
    embedder keeps the mechanism path deterministic without claiming any
    retrieval quality. Declared model metadata is recorded in the index
    config and embedding refs like any other embedder.
    """

    component_id = "smoke_overlap_embedder_v1"

    @property
    def model_id(self) -> str:
        return "smoke-overlap-embedder"

    @property
    def model_version(self) -> str:
        return "v1"

    @property
    def dimension(self) -> int:
        return 1

    @property
    def dtype(self) -> VectorDtype:
        return "f4"

    @property
    def normalized(self) -> bool:
        return True

    def embed(self, text: str) -> list[float]:
        """Deterministic unit vector for any non-empty text."""
        return [1.0] if text.split() else [0.0]


SCOPE_NONCLAIMS = {
    "scope": (
        "Two-Episode Memory mechanism smoke: one full ExperimentRunner "
        "schedule over two sealed full-L1 instances, one Memory arm (B or C), "
        "epoch/replicate 1, through the real Qwen3.6-27B Runtime with the "
        "pinned evaluator/NPU via the normal environment.evaluate path."
    ),
    "nonclaims": [
        "no Memory benefit or Learning claim; acceptance is mechanism-only",
        "no CANN operator correctness or performance claim; per-task results are mechanism-neutral",
        "no formal budget claim; the Engine budget is a calibration bound only",
        "no multi-epoch/replicate/model coverage beyond this recorded run",
        "no retrieval-quality claim; the harness embedder is a declared "
        "constant-similarity fixture",
    ],
    "evaluator": "invoked exactly once per Episode via environment.evaluate (2 total)",
}


def smoke_profile(
    credential_id: str,
    *,
    thinking: bool,
    max_tokens: int,
    endpoint: str = ENDPOINT,
    deployment_id: str | None = None,
) -> OpenAiCompatibleProfile:
    """Accepted P3 canonical profile shape with the strict full-L1 pins."""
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
    base["profile_id"] = f"cann-memory-smoke-qwen36-27b-{'on' if thinking else 'off'}{suffix}"
    base["model"]["max_tokens"] = max_tokens
    return OpenAiCompatibleProfile.model_validate(base)


def profile_sha256(profile: OpenAiCompatibleProfile) -> str:
    return l1.profile_sha256(profile)


def engine_budget() -> Budget:
    return Budget.model_validate(dict(ENGINE_BUDGET))


def parse_instances(raw: str) -> list[str]:
    """Exactly two distinct L1 instances in declared L1 order (fail-closed)."""
    instances = [part.strip() for part in raw.split(",") if part.strip()]
    if len(instances) != 2 or len(set(instances)) != 2:
        raise ValueError("--instances must name exactly two distinct L1 instances")
    unknown = [instance for instance in instances if instance not in L1_INSTANCES]
    if unknown:
        raise ValueError(f"--instances names non-L1 instances: {unknown}")
    ordered = [instance for instance in L1_INSTANCES if instance in instances]
    if instances != ordered:
        raise ValueError("--instances must follow the declared L1 instance order")
    return instances


def build_config(
    args: argparse.Namespace, sandbox: Path, sandbox_hash: str, evaluator_hash: str
) -> CANNBenchConfig:
    """Real pinned full-L1 CANNBenchConfig; build/evaluator limits match P5/L1.

    The config declares all eight L1 instances so the sealed full-L1 snapshot
    identity hash verifies against the externally validated pin; the
    two-Episode schedule is bound by the ExperimentPlan, not the snapshot.
    """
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
        task_reference_policy=l1.TASK_REFERENCE_POLICY,
        instances=list(L1_INSTANCES),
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
            "performance",
        ],
        interactive_correctness_command=[
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task}",
            str(args.device_id),
            "correctness",
        ],
        interactive_performance_command=[
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task}",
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


def public_case_counts(config: CANNBenchConfig) -> dict[str, int]:
    return l1.public_case_counts(config)


Preflight = l1.Preflight


def run_preflight(args: argparse.Namespace) -> Any:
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
    if snapshot.snapshot_hash != EXPECTED_SNAPSHOT_HASH:
        raise CANNBenchTaskError(
            "full-L1 snapshot hash differs from the externally validated pin 8f7fd87e..."
        )
    instances = list(suite.list_instances(snapshot))
    if [str(instance.instance_id) for instance in instances] != list(L1_INSTANCES):
        raise CANNBenchTaskError("the smoke requires the pinned full-L1 instance set")
    if any(instance not in L1_INSTANCES for instance in args.instances):
        raise CANNBenchTaskError("scheduled instances are absent from the pinned snapshot")
    golden_hashes, visible_reference_hashes = l1.golden_visibility_hashes(config)
    specs = p5.cann_tool_specs(suite, instances[0], expected_tools=CANN_TOOLS)
    for instance in instances[1:]:
        if p5.cann_tool_specs(suite, instance, expected_tools=CANN_TOOLS) != specs:
            raise CANNBenchTaskError("CANN tool surface differs across L1 instances")
    case_counts = public_case_counts(config)
    run_id = f"cann-mem-{secrets.token_hex(8)}"
    profile = smoke_profile(
        args.credential_id,
        thinking=args.thinking,
        max_tokens=args.max_tokens,
        endpoint=args.endpoint,
        deployment_id=args.deployment.deployment_id,
    )
    provenance = {
        **l1.observed_git_provenance(),
        **p3.deployment_provenance(args.deployment),
        "model": MODEL,
        "seed": args.seed,
        "per_response_max_tokens": args.max_tokens,
        "thinking_enabled": args.thinking,
        "device_id": args.device_id,
        "run_id": run_id,
        "arm": args.arm,
        "embedder": {
            "model_id": SmokeEmbedder().model_id,
            "model_version": SmokeEmbedder().model_version,
            "dimension": SmokeEmbedder().dimension,
        },
        "memory_profile_id": ARM_PROFILE_IDS[args.arm],
        "memory_former_component_id": FORMER_COMPONENT_ID,
        "monte_carlo_alpha": MONTE_CARLO_ALPHA,
        "q_init": Q_INIT,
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
        "expected_snapshot_hash": EXPECTED_SNAPSHOT_HASH,
        "task_reference_policy": l1.TASK_REFERENCE_POLICY,
        "frozen_commit": FROZEN_COMMIT,
        "snapshot_instances": list(L1_INSTANCES),
        "scheduled_instances": list(args.instances),
        "public_case_counts": case_counts,
        "budget_declaration": BUDGET_DECLARATION,
        **l1.selected_budget_provenance(args),
        "ledger_digests": {
            "source": CANN_SOURCE_LEDGER_SHA256,
            "public_tasks": CANN_PUBLIC_LEDGER_SHA256,
            "templates": CANN_TEMPLATE_LEDGER_SHA256,
        },
        "static_knowledge": "empty",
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
        public_case_counts=case_counts,
        run_id=run_id,
        profile=profile,
        tool_specs=specs,
    )


def resolved_experiment(args: argparse.Namespace, preflight: Any) -> tuple[Any, dict[str, Any]]:
    """Resolved 2-Episode experiment: chosen instances, one Memory arm, epoch/replicate 1."""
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
        "task": {
            "suite_id": "cann_bench",
            "snapshot_hash": preflight.snapshot_hash,
            "task_reference_policy": l1.TASK_REFERENCE_POLICY,
        },
        "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
        "tools": {"schema_hash": p5.tool_specs_sha256(preflight.tool_specs)},
        "prompt": {"template_hash": p3.sha256(SYSTEM_INSTRUCTION.encode("utf-8"))},
        "budget": l1.selected_budget_values(args),
        "memory": {
            "profile_id": ARM_PROFILE_IDS[args.arm],
            "former": {
                "component_id": FORMER_COMPONENT_ID,
                "reflection": {
                    "mode": "llm",
                    "model_source": CANNEvidenceCapsuleFormer.reflection_model_source,
                    "prompt_id": CANNEvidenceCapsuleFormer.reflection_prompt_id,
                },
            },
        },
    }
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id=args.experiment_id,
            seed=args.seed,
            epochs=1,
            replicates=1,
            instance_ids=list(args.instances),
            base_config=base,
            arms=[ArmSpec(arm_id=args.arm)],
            allowed_arm_differences=[],
        )
    )
    schedule = (
        f"{len(args.instances)} L1 instances x arm {args.arm} x epoch 1 x replicate 1 "
        f"(interleaved schedule; exactly {len(args.instances)} Episodes in one Run)"
    )
    evidence = {
        "resolved": resolved.model_dump(mode="json"),
        "arm": args.arm,
        "memory_profile_id": ARM_PROFILE_IDS[args.arm],
        "memory_former_component_id": FORMER_COMPONENT_ID,
        "monte_carlo_alpha": MONTE_CARLO_ALPHA,
        "q_init": Q_INIT,
        "profile_sha256": profile_sha256(preflight.profile),
        "tool_specs_sha256": p5.tool_specs_sha256(preflight.tool_specs),
        "tool_specs": preflight.tool_specs,
        "system_instruction_sha256": base["prompt"]["template_hash"],
        "engine_budget": l1.selected_budget_values(args),
        **l1.selected_budget_provenance(args),
        "budget_declaration": BUDGET_DECLARATION,
        "schedule": schedule,
    }
    return resolved, evidence


# ---------------------------------------------------------------------------
# Memory invariant verification (pure functions over run artifacts)
# ---------------------------------------------------------------------------


def _record(envelope: Any) -> dict[str, Any]:
    """Unwrap a retrieval-decision payload ({"record": ...}); plain events pass through."""
    payload = envelope.event.payload
    record = payload.get("record")
    return record if isinstance(record, dict) else payload


def _typed(envelopes: list[Any], event_type: EventType) -> list[Any]:
    return [envelope for envelope in envelopes if envelope.event_type is event_type]


def _verify_capsule_entry(
    entry: dict[str, Any],
    *,
    episode_id: str,
    instance_id: str,
    expected_cases: int | None,
    artifacts: Any,
    label: str,
) -> list[str]:
    """One committed entry must be a well-formed leakage-safe CANN capsule."""
    failures: list[str] = []
    for key in ("payload_ref", "searchable_view_ref", "renderable_view_ref"):
        ref = entry.get(key)
        if not isinstance(ref, str) or not re.fullmatch(r"[0-9a-f]{64}", ref):
            failures.append(f"{label}: memory entry {key} is not a sha256 ref")
            return failures
    try:
        capsule = json.loads(artifacts.get(str(entry["payload_ref"])).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, KeyError, FileNotFoundError):
        failures.append(f"{label}: malformed Former payload (not decodable JSON)")
        return failures
    if not isinstance(capsule, dict) or capsule.get("schema") != FORMER_PAYLOAD_SCHEMA:
        failures.append(
            f"{label}: malformed Former payload (schema is not {FORMER_PAYLOAD_SCHEMA})"
        )
        return failures
    if capsule.get("episode_id") != episode_id:
        failures.append(f"{label}: capsule episode_id differs from its Episode")
    if capsule.get("instance") != instance_id:
        failures.append(f"{label}: capsule instance differs from its task instance")
    task_metrics = capsule.get("task_metrics")
    if not isinstance(task_metrics, dict):
        failures.append(f"{label}: capsule task_metrics is missing")
        task_metrics = {}
    no_operator_failure = (
        capsule.get("case_count") == 0
        and expected_cases is not None
        and task_metrics.get("total_cases") == float(expected_cases)
        and task_metrics.get("passed_cases") == 0.0
        and task_metrics.get("failed_cases") == float(expected_cases)
        and task_metrics.get("evaluator_reported_total_cases") == 0.0
        and task_metrics.get("case_execution_observed") == 0.0
        and task_metrics.get("target_operator_exposed") == 0.0
        and capsule.get("failure_class") == FailureClass.EFFECTIVE_FAILURE.value
    )
    if (
        expected_cases is not None
        and not no_operator_failure
        and capsule.get("case_count") != expected_cases
    ):
        failures.append(
            f"{label}: capsule case_count {capsule.get('case_count')} differs from the "
            f"public cases.yaml count {expected_cases}"
        )
    per_case = capsule.get("per_case")
    if no_operator_failure and per_case == []:
        per_case = []
    elif not isinstance(per_case, list) or not per_case:
        failures.append(f"{label}: capsule per_case metrics are missing")
        per_case = []
    else:
        valid_status = {status.value for status in TaskStatus}
        for case in per_case:
            if not isinstance(case, dict) or not isinstance(case.get("case_id"), str):
                failures.append(f"{label}: capsule per_case entry is malformed")
                continue
            if case.get("status") not in valid_status or not isinstance(case.get("metrics"), dict):
                failures.append(f"{label}: capsule per_case status/metrics are malformed")
    build = capsule.get("build")
    if (
        not isinstance(build, dict)
        or not isinstance(build.get("attempts"), int)
        or build["attempts"] < 1
        or "successful_exit_code" not in build
        or "error_signature" not in build
    ):
        failures.append(f"{label}: capsule build summary is missing or malformed")
    files = capsule.get("files_written")
    if not isinstance(files, list):
        failures.append(f"{label}: capsule files_written is missing")
        files = []
    for entry_file in files:
        if (
            not isinstance(entry_file, dict)
            or not isinstance(entry_file.get("path"), str)
            or not isinstance(entry_file.get("bytes"), int)
            or isinstance(entry_file.get("bytes"), bool)
            or not isinstance(entry_file.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry_file["sha256"])
        ):
            failures.append(f"{label}: capsule write evidence entry is malformed")
    code = capsule.get("code")
    if not isinstance(code, dict) or not isinstance(code.get("final_files"), list):
        failures.append(f"{label}: capsule substantive code section is missing or malformed")
        code = {"final_files": []}
    elif not isinstance(code.get("write_count"), int):
        failures.append(f"{label}: capsule substantive code write_count is malformed")
    for code_file in code["final_files"]:
        if (
            not isinstance(code_file, dict)
            or not isinstance(code_file.get("path"), str)
            or not isinstance(code_file.get("language"), str)
            or not isinstance(code_file.get("content_truncated"), bool)
            or not isinstance(code_file.get("bytes"), int)
            or isinstance(code_file.get("bytes"), bool)
            or not isinstance(code_file.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", code_file["sha256"])
            or (
                code_file.get("content") is not None
                and not isinstance(code_file.get("content"), str)
            )
        ):
            failures.append(f"{label}: capsule substantive code file is malformed")
    required_experience_lists = (
        "cann_apis",
        "compiler_errors",
        "modifications",
        "error_fix_links",
        "avoid",
    )
    for field in required_experience_lists:
        if not isinstance(capsule.get(field), list):
            failures.append(f"{label}: capsule experience field {field} is missing or malformed")
    verifier = capsule.get("verifier")
    if (
        not isinstance(verifier, dict)
        or verifier.get("task_status") != capsule.get("task_status")
        or verifier.get("failure_class") != capsule.get("failure_class")
        or not isinstance(verifier.get("cases_passed"), int)
        or verifier.get("cases_total")
        != (expected_cases if no_operator_failure else capsule.get("case_count"))
        or (no_operator_failure and verifier.get("case_execution_observed") is not False)
        or (not no_operator_failure and verifier.get("case_execution_observed") not in (None, True))
    ):
        failures.append(f"{label}: capsule verifier experience is missing or inconsistent")
    success = capsule.get("successful_experience")
    if (
        not isinstance(success, dict)
        or success.get("source") != "llm_reflection"
        or not isinstance(success.get("verified"), bool)
        or not isinstance(success.get("summary"), str)
        or not isinstance(success.get("what_worked"), list)
        or not isinstance(success.get("reusable_strategy"), list)
    ):
        failures.append(f"{label}: capsule successful experience is missing or malformed")
    reflection = capsule.get("reflection")
    reflection_fields = (
        "summary",
        "what_worked",
        "what_failed",
        "root_causes",
        "error_fix_lessons",
        "reusable_strategy",
        "avoid",
        "next_attempt",
    )
    if (
        not isinstance(reflection, dict)
        or reflection.get("status") != "complete"
        or reflection.get("source") != "llm_reflection"
        or not isinstance(reflection.get("outcome_assessment"), str)
        or any(
            not isinstance(reflection.get(field), str if field == "summary" else list)
            for field in reflection_fields
        )
    ):
        failures.append(f"{label}: capsule LLM reflection is missing or malformed")
    reflection_artifacts = reflection.get("artifacts") if isinstance(reflection, dict) else None
    if not isinstance(reflection_artifacts, dict):
        failures.append(f"{label}: capsule LLM reflection artifacts are missing")
    else:
        hashes = [
            reflection_artifacts.get("assembled_request"),
            *(reflection_artifacts.get("raw_requests") or []),
            *(reflection_artifacts.get("raw_responses") or []),
            reflection_artifacts.get("result"),
        ]
        if any(
            not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in hashes
        ):
            failures.append(f"{label}: capsule LLM reflection artifact refs are malformed")
        else:
            for value in hashes:
                try:
                    artifacts.get(value)
                except (KeyError, FileNotFoundError):
                    failures.append(
                        f"{label}: capsule LLM reflection artifact ref is absent from CAS"
                    )
                    break
    refs = capsule.get("evidence_refs")
    if (
        not isinstance(refs, list)
        or not refs
        or any(not isinstance(ref, str) or not re.fullmatch(r"[0-9a-f]{64}", ref) for ref in refs)
        or refs != sorted(refs)
    ):
        failures.append(f"{label}: capsule evidence refs are missing, unsorted, or malformed")
    for view_key in ("searchable_view_ref", "renderable_view_ref"):
        try:
            view_text = artifacts.get(str(entry[view_key])).decode("utf-8")
        except (UnicodeDecodeError, KeyError, FileNotFoundError):
            failures.append(f"{label}: capsule {view_key} is not decodable")
            continue
        if memory_formers._contains_forbidden(view_text):
            failures.append(
                f"{label}: forbidden golden/report/credential content in capsule {view_key}"
            )
    return failures


def verify_memory_invariants(
    *,
    arm: str,
    episode_ids: list[str],
    instance_by_episode: dict[str, str],
    envelopes_by_episode: dict[str, list[Any]],
    artifacts: Any,
    ep2_first_request_system: str | None,
    expected_rewards: dict[str, float],
    public_case_counts: dict[str, int],
    alpha: float = MONTE_CARLO_ALPHA,
    q_init: float = Q_INIT,
) -> tuple[list[str], dict[str, Any]]:
    """Fail-closed two-Episode Memory mechanism invariants for arms B and C.

    Mechanism-only: this attests retrieval/selection/injection/credit/Q
    wiring and capsule formation, never Memory benefit.
    """
    failures: list[str] = []
    report: dict[str, Any] = {"arm": arm, "former_component_id": FORMER_COMPONENT_ID}
    if arm not in ARM_PROFILE_IDS:
        return [f"unsupported memory arm: {arm!r}"], report
    if len(episode_ids) != 2:
        return [f"expected exactly two Episodes, got {len(episode_ids)}"], report
    ep1, ep2 = episode_ids
    inst1 = instance_by_episode.get(ep1, ep1)
    inst2 = instance_by_episode.get(ep2, ep2)
    env1 = envelopes_by_episode.get(ep1, [])
    env2 = envelopes_by_episode.get(ep2, [])

    # -- Episode 1: null retrieval, no selection, no injection --------------
    recalled1 = _typed(env1, EventType.CANDIDATES_RECALLED)
    if len(recalled1) != 1 or _record(recalled1[0]).get("candidates") != []:
        failures.append(f"{inst1}: Episode 1 retrieval is not null (candidates observed)")
    selected1 = _typed(env1, EventType.MEMORIES_SELECTED)
    if (
        len(selected1) != 1
        or _record(selected1[0]).get("selected") != []
        or _record(selected1[0]).get("null_action") is not True
    ):
        failures.append(f"{inst1}: Episode 1 selection is not the null action")
    rendered1 = _typed(env1, EventType.MEMORY_CONTEXT_RENDERED)
    if len(rendered1) != 1:
        failures.append(f"{inst1}: expected exactly one memory-context rendering")
    else:
        record1 = _record(rendered1[0])
        if record1.get("memory_ids") not in (None, []) or record1.get("token_count"):
            failures.append(f"{inst1}: Episode 1 injected memory (ids/tokens not empty)")

    # -- Episode 1: exactly one committed memory, no self-credit, no Q ------
    committed1 = _typed(env1, EventType.MEMORIES_COMMITTED)
    memory_id: str | None = None
    if len(committed1) != 1:
        failures.append(f"{inst1}: expected exactly one MEMORIES_COMMITTED event")
    else:
        entries1 = committed1[0].event.payload.get("entries", [])
        if not isinstance(entries1, list) or len(entries1) != 1:
            failures.append(f"{inst1}: Episode 1 did not commit exactly one memory entry")
        else:
            entry1 = entries1[0]
            memory_id = str(entry1.get("memory_id"))
            provenance = entry1.get("provenance", {})
            if not isinstance(provenance, dict) or provenance.get("episode_id") != ep1:
                failures.append(f"{inst1}: Episode 1 memory provenance episode differs")
            if not isinstance(provenance, dict) or provenance.get("instance_id") != inst1:
                failures.append(f"{inst1}: Episode 1 memory provenance instance differs")
            failures += _verify_capsule_entry(
                entry1,
                episode_id=ep1,
                instance_id=inst1,
                expected_cases=public_case_counts.get(inst1),
                artifacts=artifacts,
                label=inst1,
            )
    credits1 = _typed(env1, EventType.CREDITS_ASSIGNED)
    if len(credits1) != 1 or credits1[0].event.payload.get("credits") != []:
        failures.append(f"{inst1}: Episode 1 new memory received self-credit")
    for envelope in _typed(env1, EventType.UTILITIES_UPDATED):
        if envelope.event.payload.get("estimates"):
            failures.append(f"{inst1}: Episode 1 emitted a utility update")
    drafted1 = _typed(env1, EventType.MEMORY_DRAFTED)
    if len(drafted1) != 1 or len(drafted1[0].event.payload.get("drafts", [])) != 1:
        failures.append(f"{inst1}: Episode 1 did not draft exactly one memory")
    report["episode_one"] = {
        "episode_id": ep1,
        "instance": inst1,
        "null_retrieval": not any("retrieval is not null" in f for f in failures),
        "committed_memory_id": memory_id,
    }

    # -- Episode 2: observe/recall/select/inject exactly the Episode-1 memory
    recalled2 = _typed(env2, EventType.CANDIDATES_RECALLED)
    recalled_ids: list[str] = []
    if len(recalled2) != 1:
        failures.append(f"{inst2}: expected exactly one CANDIDATES_RECALLED event")
    else:
        candidates = _record(recalled2[0]).get("candidates")
        if isinstance(candidates, list):
            recalled_ids = [
                str(candidate.get("memory_id"))
                for candidate in candidates
                if isinstance(candidate, dict)
            ]
        if memory_id is None or recalled_ids != [memory_id]:
            failures.append(
                f"{inst2}: Episode 2 did not recall exactly the Episode-1 memory "
                f"(recalled {recalled_ids}, expected {[memory_id]})"
            )
    selected2 = _typed(env2, EventType.MEMORIES_SELECTED)
    selected_ids: list[str] = []
    if len(selected2) != 1:
        failures.append(f"{inst2}: expected exactly one MEMORIES_SELECTED event")
    else:
        record = _record(selected2[0])
        selected = record.get("selected")
        if isinstance(selected, list):
            selected_ids = [str(value) for value in selected]
        if memory_id is None or selected_ids != [memory_id]:
            failures.append(
                f"{inst2}: Episode 2 selected the wrong memory ID "
                f"(selected {selected_ids}, expected {[memory_id]})"
            )
        if record.get("null_action") is not False:
            failures.append(f"{inst2}: Episode 2 selection is unexpectedly the null action")
    rendered2 = _typed(env2, EventType.MEMORY_CONTEXT_RENDERED)
    injected_text: str | None = None
    injected_sha: str | None = None
    token_count: int | None = None
    injected_ids: list[str] = []
    if len(rendered2) != 1:
        failures.append(f"{inst2}: expected exactly one memory-context rendering")
    else:
        record2 = _record(rendered2[0])
        injected = record2.get("memory_ids")
        if isinstance(injected, list):
            injected_ids = [str(value) for value in injected]
        if memory_id is None or injected_ids != [memory_id]:
            failures.append(
                f"{inst2}: Episode 2 injected the wrong memory ID "
                f"(injected {injected_ids}, expected {[memory_id]})"
            )
        raw_tokens = record2.get("token_count")
        if not isinstance(raw_tokens, int) or isinstance(raw_tokens, bool) or raw_tokens <= 0:
            failures.append(f"{inst2}: missing injection (injected artifact token_count <= 0)")
        else:
            token_count = raw_tokens
        sha = record2.get("artifact_sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            failures.append(f"{inst2}: memory-context artifact sha256 is missing or malformed")
        else:
            injected_sha = sha
            try:
                blob = artifacts.get(sha)
            except (KeyError, FileNotFoundError):
                failures.append(f"{inst2}: memory-context artifact is absent from the CAS")
            else:
                if p3.sha256(blob) != sha:
                    failures.append(
                        f"{inst2}: memory-context artifact content hash differs from its event"
                    )
                try:
                    injected_text = blob.decode("utf-8")
                except UnicodeDecodeError:
                    failures.append(f"{inst2}: memory-context artifact is not UTF-8 text")
                if not injected_text:
                    failures.append(f"{inst2}: missing injection (empty injected text)")
        if injected_text is not None and (
            ep2_first_request_system is None or injected_text not in ep2_first_request_system
        ):
            failures.append(
                f"{inst2}: injected memory text missing from the first provider request"
            )
    # Episode 2 forms its own memory only after its injection (seq ordering).
    committed2 = _typed(env2, EventType.MEMORIES_COMMITTED)
    drafted2 = _typed(env2, EventType.MEMORY_DRAFTED)
    own_memory_id: str | None = None
    if len(committed2) != 1:
        failures.append(f"{inst2}: expected exactly one MEMORIES_COMMITTED event")
    else:
        entries2 = committed2[0].event.payload.get("entries", [])
        if not isinstance(entries2, list) or len(entries2) != 1:
            failures.append(f"{inst2}: Episode 2 did not commit exactly one memory entry")
        else:
            entry2 = entries2[0]
            own_memory_id = str(entry2.get("memory_id"))
            if memory_id is not None and own_memory_id == memory_id:
                failures.append(f"{inst2}: Episode 2 re-committed the Episode-1 memory")
            provenance2 = entry2.get("provenance", {})
            if not isinstance(provenance2, dict) or provenance2.get("episode_id") != ep2:
                failures.append(f"{inst2}: Episode 2 memory provenance episode differs")
            failures += _verify_capsule_entry(
                entry2,
                episode_id=ep2,
                instance_id=inst2,
                expected_cases=public_case_counts.get(inst2),
                artifacts=artifacts,
                label=inst2,
            )
    if len(drafted2) != 1 or len(drafted2[0].event.payload.get("drafts", [])) != 1:
        failures.append(f"{inst2}: Episode 2 did not draft exactly one memory")
    if rendered2 and committed2 and drafted2:
        inject_seq = int(rendered2[0].seq)
        if not (inject_seq < int(drafted2[0].seq) < int(committed2[0].seq)):
            failures.append(
                f"{inst2}: Episode 2 memory formation is not ordered after its injection"
            )

    # -- Arm-specific credit/utility invariants -----------------------------
    reward2 = expected_rewards.get(ep2)
    credits2 = _typed(env2, EventType.CREDITS_ASSIGNED)
    updates2 = [
        envelope
        for envelope in _typed(env2, EventType.UTILITIES_UPDATED)
        if envelope.event.payload.get("estimates")
    ]
    if arm == "B":
        if len(credits2) != 1 or credits2[0].event.payload.get("credits") != []:
            failures.append(f"{inst2}: Arm B Episode 2 emitted credit (C-only factor)")
        if updates2:
            failures.append(f"{inst2}: Arm B Episode 2 emitted a Q update (C-only factor)")
        report["arm_b"] = {"credits": "none", "utilities": "none"}
    else:
        credit_report: dict[str, Any] = {}
        utility_report: dict[str, Any] = {}
        if reward2 is None:
            failures.append(f"{inst2}: no terminal reward bound for Arm C Q verification")
        if len(credits2) != 1:
            failures.append(f"{inst2}: expected exactly one CREDITS_ASSIGNED event")
        else:
            payload = credits2[0].event.payload
            credits = payload.get("credits")
            if not isinstance(credits, list) or len(credits) != 1:
                failures.append(
                    f"{inst2}: Arm C Episode 2 must emit exactly one credit "
                    "(uniform over the injected memory)"
                )
            else:
                credit = credits[0]
                credit_report = dict(credit) if isinstance(credit, dict) else {}
                if not isinstance(credit, dict) or str(credit.get("memory_id")) != memory_id:
                    failures.append(f"{inst2}: Arm C credit targets the wrong memory ID")
                elif credit.get("credit_weight") != 1.0:
                    failures.append(f"{inst2}: Arm C credit weight is not exactly 1.0")
                if reward2 is not None and isinstance(credit, dict):
                    if credit.get("reward_component") != reward2:
                        failures.append(
                            f"{inst2}: Arm C credit reward {credit.get('reward_component')} "
                            f"differs from the terminal reward {reward2:+.0f}"
                        )
                    if payload.get("reward") != reward2:
                        failures.append(
                            f"{inst2}: Arm C credit event reward differs from the terminal reward"
                        )
        if len(updates2) != 1:
            failures.append(f"{inst2}: Arm C Episode 2 must emit exactly one Q update")
        else:
            estimates = updates2[0].event.payload.get("estimates")
            if not isinstance(estimates, list) or len(estimates) != 1:
                failures.append(f"{inst2}: Arm C Q update does not carry exactly one estimate")
            else:
                estimate = estimates[0]
                utility_report = dict(estimate) if isinstance(estimate, dict) else {}
                if not isinstance(estimate, dict):
                    failures.append(f"{inst2}: Arm C Q estimate is malformed")
                else:
                    if str(estimate.get("memory_id")) != memory_id:
                        failures.append(f"{inst2}: Arm C Q update targets the wrong memory ID")
                    if (
                        estimate.get("learner_id") != MONTE_CARLO.learner_id
                        or estimate.get("learner_version") != MONTE_CARLO.learner_version
                        or estimate.get("context_key") != MONTE_CARLO.context_key
                    ):
                        failures.append(f"{inst2}: Arm C Q estimate learner binding differs")
                    if estimate.get("visits") != 1:
                        failures.append(
                            f"{inst2}: Arm C Q estimate visits is not exactly 1 "
                            f"(got {estimate.get('visits')})"
                        )
                    if reward2 is not None:
                        expected_q = q_init + alpha * (reward2 - q_init)
                        utility_report["expected_q"] = expected_q
                        if estimate.get("value") != expected_q:
                            failures.append(
                                f"{inst2}: Arm C Q value {estimate.get('value')} differs from "
                                f"the Monte Carlo update {expected_q} "
                                f"(q_init={q_init}, alpha={alpha}, reward={reward2:+.0f})"
                            )
        report["arm_c"] = {
            "credit": credit_report,
            "utility": utility_report,
            "alpha": alpha,
            "q_init": q_init,
            "reward": reward2,
        }
    report["episode_two"] = {
        "episode_id": ep2,
        "instance": inst2,
        "recalled_ids": recalled_ids,
        "selected_ids": selected_ids,
        "injected_ids": injected_ids,
        "token_count": token_count,
        "context_artifact_sha256": injected_sha,
        "injection_in_first_request": injected_text is not None
        and ep2_first_request_system is not None
        and injected_text in ep2_first_request_system,
        "own_memory_id": own_memory_id,
    }
    return failures, report


def _first_request_system_text(trajectory: list[RuntimeEvent]) -> str | None:
    """Joined system-prompt text of the first provider raw request, if decodable."""
    raw_requests = [event for event in trajectory if event.kind.value == "provider_raw_request"]
    if not raw_requests:
        return None
    try:
        body = p3.raw_json(raw_requests[0])
    except (ValueError, json.JSONDecodeError):
        return None
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    texts: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.append(
                "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
            )
    return "\n".join(texts)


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
    arm: str,
    first_body_forbidden: set[bytes] | None = None,
    require_npu_raws: bool = True,
) -> dict[str, Any]:
    """Fail-closed two-Episode Memory mechanism acceptance over the Engine evidence.

    Same terminal/evaluation/wire/report gates as the L1 harness plus the
    Arm B/C memory invariants. ``task_passed`` is reported separately per
    task; correctness and successful builds are never required.
    """
    failures: list[str] = []
    task_passed: dict[str, bool] = {}
    build_succeeded: dict[str, bool] = {}
    per_episode: dict[str, dict[str, Any]] = {}
    if len(result.runs) != 1:
        raise CANNBenchTaskError("expected exactly one Run summary")
    summary = result.runs[0]
    if summary.arm_id != arm or summary.replicate_index != 0:
        failures.append(f"run summary is not Arm {arm} replicate 0")
    episode_ids = [episode.episode_id for episode in schedule]
    instance_by_episode = {episode.episode_id: str(episode.instance_id) for episode in schedule}
    if len(episode_ids) != 2 or len(set(episode_ids)) != 2:
        failures.append("schedule does not contain exactly two unique Episodes")
    if sorted(result.scheduled_episode_ids) != sorted(episode_ids):
        failures.append("result scheduled episode ids differ from the schedule")
    if len(summary.episode_results) != len(schedule):
        failures.append(f"expected exactly {len(schedule)} Episode results")
    results_by_id = {episode.episode_id: episode for episode in summary.episode_results}
    if set(results_by_id) != set(episode_ids):
        failures.append("episode result ids differ from the schedule")
    expected_rewards: dict[str, float] = {}

    for episode_id in episode_ids:
        instance = instance_by_episode[episode_id]
        episode = results_by_id.get(episode_id)
        if episode is None:
            task_passed[instance] = False
            continue
        failures += [
            f"{instance}: {failure}"
            for failure in l1.terminal_episode_failures(episode.status, episode.reward)
        ]
        if isinstance(episode.reward, float):
            expected_rewards[episode_id] = episode.reward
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
                    f"{instance}: infra/budget/cancel/plugin/invalid outcomes reject the smoke"
                )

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

    memory_report: dict[str, Any] = {"arm": arm}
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

        schema_counts: dict[str, int] = {}
        referenced: set[str] = set()
        for envelope in store.iter_events():
            referenced.update(l1._payload_digests(envelope.event.payload))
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

        envelopes_by_episode: dict[str, list[Any]] = {}
        for episode_id in episode_ids:
            instance = instance_by_episode[episode_id]
            episode = results_by_id.get(episode_id)
            outcome = episode.outcome if episode is not None else None
            envelopes = list(store.iter_episode_events(episode_id))
            envelopes_by_episode[episode_id] = envelopes
            by_type: dict[EventType, list[Any]] = {}
            for envelope in envelopes:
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

            # Exactly one evaluator report per task, unique across Episodes,
            # matching both the public cases.yaml count and the outcome.
            episode_digests: set[str] = set()
            for events in by_type.values():
                for event in events:
                    episode_digests.update(l1._payload_digests(event.payload))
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
                            failures += l1.verify_evaluator_report(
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
            build_succeeded[instance] = l1.episode_build_succeeded(trajectory)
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

        # Memory invariants across the two-Episode schedule.
        ep2_trajectory = trajectories.get(episode_ids[1]) if len(episode_ids) == 2 else None
        memory_failures, memory_report = verify_memory_invariants(
            arm=arm,
            episode_ids=episode_ids,
            instance_by_episode=instance_by_episode,
            envelopes_by_episode=envelopes_by_episode,
            artifacts=store_artifacts,
            ep2_first_request_system=(
                _first_request_system_text(ep2_trajectory) if ep2_trajectory is not None else None
            ),
            expected_rewards=expected_rewards,
            public_case_counts=public_case_counts,
        )
        failures += memory_failures

        # Store-projection cross-checks: two committed entries; Arm B has no
        # utilities; Arm C has exactly one exact Monte Carlo estimate.
        if len(projection.memory_entries) != 2:
            failures.append(
                f"store projection must contain exactly two memory entries "
                f"(one per Episode), got {len(projection.memory_entries)}"
            )
        memory_id = (memory_report.get("episode_one") or {}).get("committed_memory_id")
        reward2 = expected_rewards.get(episode_ids[1]) if len(episode_ids) == 2 else None
        if arm == "B":
            if projection.utilities:
                failures.append("Arm B store contains utility estimates (C-only factor)")
        else:
            if len(projection.utilities) != 1:
                failures.append(
                    f"Arm C store must contain exactly one utility estimate, "
                    f"got {len(projection.utilities)}"
                )
            elif memory_id is not None and reward2 is not None:
                estimate = next(iter(projection.utilities.values()))
                expected_q = Q_INIT + MONTE_CARLO_ALPHA * (reward2 - Q_INIT)
                if (
                    str(estimate.memory_id) != memory_id
                    or estimate.value != expected_q
                    or estimate.visits != 1
                ):
                    failures.append(
                        f"Arm C projected utility ({estimate.memory_id}, "
                        f"value={estimate.value}, visits={estimate.visits}) differs from "
                        f"({memory_id}, value={expected_q}, visits=1)"
                    )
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
        "memory": memory_report,
        "aggregate_metrics": {key: metrics.get(key) for key in sorted(metrics)},
        "public_case_counts": dict(public_case_counts),
        "predicates": {
            "episodes": len(schedule),
            "arm": arm,
            "terminal": "all complete(+1) or effective_failure(-1)",
            "store_replay": "validated",
            "checkpoints": len(schedule),
            "evaluation": "exactly one per Episode",
            "evaluator_reports": "exactly one per task, unique across Episodes",
            "memory_former": FORMER_COMPONENT_ID,
            "memory_invariants": (
                "B: null episode-1 retrieval, exact episode-2 injection, no credit/Q"
                if arm == "B"
                else "C: exact episode-2 injection plus one uniform credit and one exact "
                "Monte Carlo Q update"
            ),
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
    preflight: Any,
    evidence_dir: Path,
    workspace_root: Path,
    agent_dirs: list[Path],
    secret: str,
) -> dict[str, Any]:
    """One full ExperimentRunner schedule (2 Episodes) through the real Qwen Runtime."""
    resolved, resolved_evidence = resolved_experiment(args, preflight)
    p3.write_json(evidence_dir / "resolved-config.json", resolved_evidence)
    p3.write_json(
        evidence_dir / "resolved-qwen-profile.json", preflight.profile.model_dump(mode="json")
    )
    recorders: dict[str, p5.RecordingRuntime] = {}
    reflection_recorders: dict[str, p5.RecordingRuntime] = {}

    def runtime_factory(scheduled: Any, _instance: Any) -> p5.RecordingRuntime:
        agent_dir = workspace_root / f".cann-mem-agent-{scheduled.episode_id}"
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

    def reflection_runtime_factory(scheduled: Any, _instance: Any) -> p5.RecordingRuntime:
        agent_dir = workspace_root / f".cann-mem-reflection-agent-{scheduled.episode_id}"
        if agent_dir.exists() and not getattr(args, "resume", False):
            raise ValueError("reflection agent dir preexists; failing closed")
        if not agent_dir.exists():
            agent_dir.mkdir(mode=0o700)
        agent_dirs.append(agent_dir)
        runtime = PiSdkAgentRuntime(
            PiSdkRuntimeConfig(
                worker_command=["node", str(args.worker.resolve())],
                agent_dir=agent_dir,
                cwd=_ROOT,
                system_instruction=REFLECTION_RUNTIME_INSTRUCTION,
                openai_profile=preflight.profile,
            ),
            credential_broker=CredentialBroker(args.credential_source_dir),
        )
        recorder = p5.RecordingRuntime(runtime)
        reflection_recorders[str(scheduled.episode_id)] = recorder
        return recorder

    runner = ExperimentRunner(
        ExperimentDeps(
            root=evidence_dir / "engine",
            embedder_factory=lambda run: SmokeEmbedder(),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
            reflection_runtime_factory=reflection_runtime_factory,
        ),
        resolved=resolved,
        suite=preflight.suite,
        snapshot_config=preflight.config.model_dump(mode="json"),
    )
    if len(runner.schedule) != len(args.instances):
        raise CANNBenchTaskError(
            f"memory smoke schedule must contain exactly {len(args.instances)} Episodes"
        )

    trajectories: dict[str, list[RuntimeEvent]] = {}

    def persist_episode(scheduled: Any, _result: Any) -> None:
        recorder = recorders.get(str(scheduled.episode_id))
        if recorder is None:
            raise CANNBenchTaskError("terminal Episode has no Runtime recorder")
        l1.persist_episode_trajectory_once(
            evidence_dir=evidence_dir,
            scheduled=scheduled,
            events=recorder.events,
            secret=secret,
            trajectories=trajectories,
        )

    try:
        result = runner.run(after_episode=persist_episode)
    except EpisodePaused:
        for episode in runner.schedule:
            recorder = recorders.get(episode.episode_id)
            if recorder is not None and episode.episode_id not in trajectories:
                l1.persist_episode_trajectory_once(
                    evidence_dir=evidence_dir,
                    scheduled=episode,
                    events=recorder.events,
                    secret=secret,
                    trajectories=trajectories,
                )
        raise
    if set(recorders) != {episode.episode_id for episode in runner.schedule}:
        raise CANNBenchTaskError("expected exactly one Runtime instance per Episode")
    if set(reflection_recorders) != {episode.episode_id for episode in runner.schedule}:
        raise CANNBenchTaskError("expected exactly one reflection Runtime per Episode")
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


def dry_run_plan(args: argparse.Namespace, preflight: Any) -> dict[str, Any]:
    schedule = (
        f"{len(args.instances)} L1 instances x arm {args.arm} x epoch 1 x replicate 1 "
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
        "arm": args.arm,
        "memory_profile_id": ARM_PROFILE_IDS[args.arm],
        "memory_former_component_id": FORMER_COMPONENT_ID,
        "monte_carlo_alpha": MONTE_CARLO_ALPHA,
        "q_init": Q_INIT,
        "instances": list(args.instances),
        "snapshot_instances": list(L1_INSTANCES),
        "tools": list(CANN_TOOLS),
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
        "engine_budget": l1.selected_budget_values(args),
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
        "embedder": {
            "model_id": SmokeEmbedder().model_id,
            "model_version": SmokeEmbedder().model_version,
            "dimension": SmokeEmbedder().dimension,
            "purpose": "constant-similarity mechanism fixture; no retrieval-quality claim",
        },
        "memory_invariants": {
            "episode_1": (
                "null retrieval; exactly one committed memory; no self-credit; no Q update"
            ),
            "episode_2": (
                "recall/select/inject exactly the Episode-1 memory; token_count > 0; exact "
                "injected text in the first provider request; own memory formed after injection"
            ),
            "arm_b": "no credit and no utility updates anywhere",
            "arm_c": (
                "exactly one uniform credit for the injected ID and exactly one Monte Carlo "
                f"Q update from q_init={Q_INIT} with alpha={MONTE_CARLO_ALPHA} and the "
                "terminal reward"
            ),
        },
        "public_case_counts": dict(preflight.public_case_counts),
        "snapshot_hash": preflight.snapshot_hash,
        "expected_snapshot_hash": EXPECTED_SNAPSHOT_HASH,
        "task_reference_policy": l1.TASK_REFERENCE_POLICY,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Two-Episode Qwen CANN Memory mechanism smoke (Arms B/C)"
    )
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
    parser.add_argument("--budget-profile", default=l1.DEFAULT_BUDGET_PROFILE_ID)
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=DEFAULT_SNAPSHOT_ROOT,
    )
    parser.add_argument(
        "--static-knowledge-root",
        type=Path,
        default=Path("/data/evoagent/cann-static-knowledge/v1"),
    )
    parser.add_argument("--sandbox-build", type=Path, default=SANDBOX_SCRIPT)
    parser.add_argument("--evaluator-launcher", type=Path, default=EVALUATOR_SCRIPT)
    parser.add_argument("--device-id", type=int, required=True)
    parser.add_argument("--arm", choices=("B", "C"), default=DEFAULT_ARM)
    parser.add_argument("--instances", default=",".join(DEFAULT_INSTANCES))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--thinking", choices=("on", "off"), default="on")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--pause-file",
        type=Path,
        help="operator marker; PI pauses after a completed provider turn before the next one",
    )
    args = parser.parse_args(argv)
    p3.resolve_deployment_arguments(args)
    l1.resolve_budget_arguments(args)
    args.thinking = args.thinking == "on"
    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be positive")
    args.instances = parse_instances(args.instances)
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
    # Same trusted-operational-path policy as the L1 harness.
    private_paths = [args.credential_source_dir]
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
            l1.verify_resume_provenance(evidence, preflight.provenance)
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
                arm=args.arm,
                first_body_forbidden=wire_forbidden,
            )
            acceptance["snapshot_rehash"] = p5.rehash_snapshot(preflight.config)
            p3.write_json(evidence / "acceptance.json", acceptance)
            phases.append("acceptance")
            if not acceptance["mechanism_accepted"]:
                raise CANNBenchTaskError(
                    "memory smoke mechanism acceptance failed: " + "; ".join(acceptance["failures"])
                )
            passed = True
    except EpisodePaused:
        paused = True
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
        failure = p5._safe_failure(exc, secret, private_paths)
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
            p3.write_json(
                evidence / "summary.json",
                {
                    "dry_run": False,
                    "paused": True,
                    "passed": False,
                    "failure": None,
                    "phases": phases,
                    "scope": "two-Episode Memory mechanism smoke; see scope-nonclaims.json",
                },
            )
            print(
                json.dumps(
                    {
                        "paused": True,
                        "resume_exit_code": l1.PAUSE_EXIT_CODE,
                        "evidence": str(evidence),
                        "workspace": str(workspace_root),
                    },
                    sort_keys=True,
                )
            )
            return l1.PAUSE_EXIT_CODE  # noqa: B012 - deliberate no-seal pause boundary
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
            mechanism_accepted: bool | None = None
            acceptance_path = evidence / "acceptance.json"
            if acceptance_path.is_file():
                stored_acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))
                value = stored_acceptance.get("mechanism_accepted")
                mechanism_accepted = value if isinstance(value, bool) else None
            p3.write_json(
                evidence / "summary.json",
                {
                    "dry_run": args.dry_run,
                    "passed": passed and failure is None,
                    "failure": failure,
                    "acceptance": {"mechanism_accepted": mechanism_accepted},
                    "scanner_passed": scanner_passed,
                    "scanner_clean": scanner_clean,
                    "scanner_status": scanner_status,
                    "scanner_blocking": False,
                    "scanner_policy": SCANNER_POLICY,
                    "phases": phases,
                    "scope": "two-Episode Memory mechanism smoke; see scope-nonclaims.json",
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
