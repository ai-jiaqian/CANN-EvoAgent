#!/usr/bin/env python3
"""Qwen CANN A/B/C one-replicate bounded-epoch mechanism pilot.

Uses the shared L1 and two-Episode Memory mechanisms in ONE interleaved
``ExperimentRunner`` schedule over the sealed full-L1 frozen CANN Bench
snapshot (default all eight L1 instances; ``--instances`` selects an ordered
subset) and all three arms at once — A (``no_memory_v1``), B
(``similarity_memory_v1``), C (``memrl_value_v1``); ``--arms`` selects an
ordered canonical subset (default A,B,C exactly) so independent arm shards
can run concurrently against distinct or shared model replicas, each shard
validating only its own arms' Fresh Session/memory invariants — positive
epochs, replicate 1,
Fresh Runtime per Episode, the selected registered OpenAI-compatible profile
(thinking on by default, deployment-resolved per-response cap) and a selected versioned Budget
Profile (explicitly not a formal budget).

This is a MECHANISM PILOT, not formal evidence: exactly one replicate and the
recorded positive epoch count, reported as
run-specific label such as
``[1-replicate,2-epoch,neural-embedder,mechanism-pilot,no causal/formal claim]``.
It attests only that the A/B/C wiring (arm isolation, per-arm stores,
retrieval/selection/injection/credit/Q mechanisms, evaluator/report path)
is correct across one interleaved schedule. It never claims Memory benefit,
learning, causal separation between arms, kernel correctness, performance,
or retrieval quality.

- All three arms declare ``memory.former.component_id="cann_evidence_capsule_v1"``
  (CANNEvidenceCapsuleFormer) so A/B/C comparability and the actual Former
  wiring are attested from the committed ``cann_evidence_capsule/v2``
  capsule payloads.
- The shared base config binds the newly accepted nested memory leaves at
  profile-construction time: similarity recall ``top_k=5`` (top-k1) and the
  fixed-template injector defaults are shared by B and C; arm B binds
  similarity top-k selection ``top_k=3`` (top-k2) with no-op credit/utility;
  arm C binds MemRL value selection ``top_k1=5/top_k2=3/lambda=0.5`` with
  ``default_utility == utility.initial_value == 0.5`` (Q_init) and Monte
  Carlo utility ``alpha=0.1``; the injection budget stays at its default
  (unset). The allowed-difference gate is exact:
  ``memory.profile_id`` and ``memory.{recall,selection,injector,credit,utility}.*``
  only; ``memory.former`` and every non-memory factor are identical across
  arms by construction and by gate.
- Embedder: a required Registry-resolved neural Embedding Provider. Its exact
  deployment ID, Registry/entry hash, model, dimension and dtype are recorded;
  real mode executes a credential-safe probe before any Episode. Provider
  failure is terminal and never falls back to ``CANNTechnicalEmbedder``. The
  latter remains only as an explicit unit-test fixture.
- ``--dry-run`` is entirely offline and sealed exactly like the L1 harness:
  it validates deployment/budget IDs, required resources, frozen Task snapshot
  identity, empty Static Knowledge and task counts, then writes a sealed plan.
  Git state is provenance only; historical stage evidence is not a startup
  prerequisite. It
  never opens a socket, launches a Worker/sandbox/evaluator, touches an NPU,
  or reads credential bytes; it may only ``stat`` the supplied credential
  paths.
- The default real mode checks ``/health`` and authenticated ``/models``, then runs
  one full ``ExperimentRunner`` run (three arm x replicate Runs, canonical
  Engine/CAS/SQLite/workspace preserved per arm under the evidence root),
  then fail-closed mechanism acceptance: every Episode of every arm must
  reach complete(+1) or effective_failure(-1) with exactly one evaluation
  and log completeness; infra/budget/invalid/cancel/plugin outcomes reject
  the pilot. Raw/Usage/tool identity/wire pins and evaluator-report matching
  are identical to the L1 harness, per Episode per arm.
- Memory invariants (mechanism only, never Memory benefit):
  * Arm A: memory context empty every Episode; no commits, no credits, no
    utility updates, no organizer mutations; store projection memory empty.
  * Arm B: per Episode, when candidates exist the selection/injection
    invariants are verified (selected subset of candidates, injected prefix,
    token_count > 0, exact injected text in the first provider request);
    Episodes with an empty candidate pool (early schedule positions) inject
    nothing and are NOT rejected; exactly one well-formed CANN capsule is
    committed per Episode; no credits and no Q updates anywhere; at least
    one injection across the arm Run is required so the mechanism is proven
    exercised.
  * Arm C: the same visibility/injection/commit invariants, plus uniform
    credits over exactly the injected IDs and exact terminal Monte Carlo Q
    updates replayed from the declared Q_init (0.5) with alpha=0.1 and the
    terminal reward (+1/-1 under terminal_reward_v1, the shaped
    operator_score mapping under terminal_reward_v2), visit counts
    included; newly committed
    memories never receive self-credit; each Episode's own memory is
    committed only after its injection (event-order checked); at least one
    injection across the arm Run is required.
- Per-arm aggregate metrics are recomputed from the outcomes and recorded
  per arm; the report is explicitly labeled
  a run-specific positive-epoch mechanism-pilot label.
- Evidence is recursively scanned and sealed exactly like the L1 harness;
  per-arm stores live under the preserved Engine evidence root; any failure
  after the evidence root exists is scanned, sealed, and exits nonzero.
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import sys
import threading
from collections.abc import Callable
from datetime import datetime, timezone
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

import cann_instance_groups as instance_groups
import run_qwen_cann_l1_arm_a as l1
import run_qwen_cann_memory_smoke as smoke

p3 = l1.p3
p4 = l1.p4
p5 = l1.p5

from memrl.contracts.runtime import AgentRunRequest, Budget, RuntimeEvent, RuntimeEventKind
from memrl.domain.base import canonical_json
from memrl.domain.episode import EpisodeStatus
from memrl.domain.events import EventType
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.engine.errors import EpisodePaused
from memrl.engine.reward import RewardMapper, ShapedTerminalRewardMapper, TerminalRewardMapper
from memrl.experiment.concurrency import RunConcurrencyConfig
from memrl.experiment.config import (
    ArmSpec,
    ExperimentPlan,
    ScheduleMode,
    resolve_experiment,
)
from memrl.experiment.memory_seed import (
    CheckpointMemoryDelta,
    CheckpointMemorySeed,
    MemoryUtilityRebaseConfig,
    RecoveryDeltaAcceptance,
)
from memrl.experiment.resources import (
    ResolvedEmbeddingDeployment,
    resolve_embedding_deployment,
)
from memrl.experiment.resume import restore_root_writability
from memrl.experiment.retry import EpisodeRetryPolicy, RetryTracker, assert_no_learning
from memrl.experiment.runner import (
    CheckpointPolicy,
    ExperimentDeps,
    ExperimentResult,
    ExperimentRunner,
    RunContinuation,
    abc_profile_factory,
)
from memrl.experiment.scheduler import ScheduledEpisode
from memrl.memory.formers import CANNEvidenceCapsuleFormer
from memrl.memory.injector import FixedTemplateInjector
from memrl.memory.learner import (
    MonteCarloUtilityUpdater,
    NoOpCreditPolicy,
    NoOpUtilityUpdater,
    ShapedInjectedCreditPolicy,
    UniformInjectedCreditPolicy,
)
from memrl.memory.openai_embeddings import OpenAiEmbeddingProvider
from memrl.memory.profiles import (
    PROFILE_A_ID,
    PROFILE_B_ID,
    PROFILE_C_ID,
    PROFILE_GROUP_B_ID,
    PROFILE_GROUP_C_ID,
)
from memrl.memory.recall import GroupAwareSimilarityRecallPolicy, SimilarityRecallPolicy
from memrl.memory.selection import (
    GroupAwareMemRLValueSelectionPolicy,
    MemRLValueSelectionPolicy,
    SimilarityTopKSelectionPolicy,
)
from memrl.runtimes import CredentialBroker, OpenAiCompatibleProfile
from memrl.runtimes.openai_model import UrllibOpenAiTransport
from memrl.runtimes.pi_resources import PiResourceRuntimeSpec, verify_pi_resource_bundle
from memrl.runtimes.pi_sdk import (
    PiResourceBundleConfig,
    PiSdkAgentRuntime,
    PiSdkRuntimeConfig,
    PiWorkerEnvironmentConfig,
)
from memrl.static_knowledge import filesystem_static_knowledge_factor
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import MANIFEST_FILE, replay_export, verify_export_checksums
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
from memrl.tasks.cann_host_profiles import (
    CANNHostProfileError,
    ResolvedCANNHostProfile,
    cann_host_profile_provenance,
    load_cann_host_profile_registry,
    resolve_cann_host_profile,
)

ENDPOINT = l1.ENDPOINT
MODEL = l1.MODEL
DEFAULT_SEED = l1.DEFAULT_SEED
DEFAULT_MAX_TOKENS = l1.DEFAULT_MAX_TOKENS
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
EVALUATOR_POOL_SCRIPT = _ROOT / "plugins" / "task-cann-bench" / "run-evaluator-pool.sh"
MODELARTS_POOL_SCRIPT = _ROOT / "plugins/task-cann-bench/modelarts-run-evaluator-pool.sh"
DEFAULT_HOST_PROFILE_REGISTRY = _ROOT / "configs" / "cann-host-profiles.v1.json"
DEFAULT_HOST_PROFILE_ID = "910b2_formal_v1"

RUNTIME_PLUGIN_ID = l1.RUNTIME_PLUGIN_ID
RUNTIME_VERSION = l1.RUNTIME_VERSION

#: Per-Episode calibration budget, identical to the L1 harness (not a formal
#: budget; it only bounds the run so a wedged Agent terminates).
# Reuse the full-L1 mapping directly so a later calibration change cannot make
# Memory treatment differ through an accidental non-Memory resource budget.
ENGINE_BUDGET = dict(l1.ENGINE_BUDGET)
BUDGET_DECLARATION = l1.BUDGET_DECLARATION

#: Canonical arm order. The pilot defaults to all three arms; ``--arms``
#: selects an ordered subset (canonical order, distinct, non-empty) so
#: independent arm shards can run concurrently. Replicates stay fixed; epochs
#: may be any positive value and reuse only Run-scoped Memory/Utility.
ARMS = ("A", "B", "C")
SCANNER_POLICY = "observe_only_v1"


def resolve_host_profile_arguments(args: argparse.Namespace) -> ResolvedCANNHostProfile:
    """Resolve one explicit host profile and fill only omitted host defaults."""
    loaded = load_cann_host_profile_registry(args.cann_host_profile_registry)
    profile = resolve_cann_host_profile(loaded, args.cann_host_profile_id)
    spec = profile.spec
    if args.snapshot_root is None:
        args.snapshot_root = spec.snapshot_root
    if args.static_knowledge_root is None:
        args.static_knowledge_root = spec.static_knowledge_root
    if args.sandbox_build is None:
        args.sandbox_build = profile.repository_path(_ROOT, spec.sandbox_build_launcher)
    if args.evaluator_launcher is None:
        args.evaluator_launcher = profile.repository_path(_ROOT, spec.evaluator_launcher)
    if (
        getattr(args, "evaluator_assignment_policy", None) == "global_pool_v1"
        and not spec.namespace_sandbox
    ):
        if profile.profile_id != "modelarts_910b3_test_v1" or spec.evaluator_lane_root is None:
            raise CANNHostProfileError("global pool requires a supported host with device lanes")
        fixed_launcher = profile.repository_path(_ROOT, spec.evaluator_launcher)
        if args.evaluator_launcher == fixed_launcher:
            args.evaluator_launcher = MODELARTS_POOL_SCRIPT
        elif args.evaluator_launcher != MODELARTS_POOL_SCRIPT:
            raise CANNHostProfileError("ModelArts global pool requires its pinned pool launcher")
    args.cann_host_profile = profile
    proxy = spec.worker_proxy
    args.pi_worker_environment = (
        None
        if proxy is None
        else PiWorkerEnvironmentConfig(
            proxy_url=proxy.url,
            no_proxy=proxy.no_proxy,
            node_preload_script=profile.repository_path(_ROOT, proxy.node_preload_script),
        )
    )
    return profile


def host_launcher_prefix(profile: ResolvedCANNHostProfile) -> list[str]:
    """Environment contract consumed by the TEST-ONLY no-namespace launchers."""
    if profile.spec.namespace_sandbox:
        return []
    values = {
        "MEMRL_CANN_WORKSPACE_PARENT": str(profile.spec.workspace_parent),
        "MEMRL_CANN_SET_ENV_SCRIPT": str(profile.spec.cann_set_env_script),
        "MEMRL_CANN_EVALUATOR_PYTHON": str(profile.spec.evaluator_python),
        "MEMRL_CANN_TMP_ROOT": str(profile.spec.tmp_root),
    }
    if profile.spec.extra_ld_library_path is not None:
        values["MEMRL_CANN_EXTRA_LD_LIBRARY_PATH"] = str(profile.spec.extra_ld_library_path)
    if profile.spec.evaluator_lane_root is not None:
        values["MEMRL_CANN_EVALUATOR_LANE_ROOT"] = str(profile.spec.evaluator_lane_root)
    return ["env", *(f"{key}={value}" for key, value in sorted(values.items()))]


def assert_host_operational_paths(profile: ResolvedCANNHostProfile, paths: list[Path]) -> None:
    """Allow trusted paths only inside the profile root, then retain global bans."""
    approved = profile.spec.trusted_operational_root.resolve()
    for path in paths:
        resolved = path.resolve()
        if resolved != approved and not resolved.is_relative_to(approved):
            raise ValueError("trusted operational path is outside the CANN host profile root")
    private_roots = [Path.home(), Path("/root"), Path("/Users"), Path("/Volumes")]
    remaining_private_roots = [
        root
        for root in private_roots
        if not (approved == root.resolve() or approved.is_relative_to(root.resolve()))
    ]
    p5.assert_operational_paths_allowed(paths, remaining_private_roots)


def _import_audit_tool(filename: str) -> Any:
    """Load a hyphen-named sibling audit script as a module.

    ``submission-static-audit.py`` and ``profiler-transfer-audit.py`` follow
    the plugin CLI naming convention (hyphens), so they cannot be imported
    through the regular import system.
    """
    import importlib.util

    tool_path = Path(__file__).with_name(filename)
    module_name = filename.replace("-", "_").removesuffix(".py")
    spec = importlib.util.spec_from_file_location(module_name, tool_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load audit tool: {tool_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


ARM_PROFILE_IDS = {"A": PROFILE_A_ID, "B": PROFILE_B_ID, "C": PROFILE_C_ID}
MEMORY_PROFILE_FAMILY_V1 = "v1"
MEMORY_PROFILE_FAMILY_GROUP_AWARE_V2 = "group-aware-v2"
MEMORY_PROFILE_FAMILIES = (MEMORY_PROFILE_FAMILY_V1, MEMORY_PROFILE_FAMILY_GROUP_AWARE_V2)
GROUP_AWARE_ARM_PROFILE_IDS = {
    "A": PROFILE_A_ID,
    "B": PROFILE_GROUP_B_ID,
    "C": PROFILE_GROUP_C_ID,
}
PILOT_EPOCHS = 1
PILOT_REPLICATES = 1
DEFAULT_EMBEDDING_DEPLOYMENT_ID = "openai_text_embedding_3_large_v1"

#: Frozen memory-leaf values bound through the accepted nested-leaf factory.
TOP_K1 = 5
TOP_K2 = 3
LAMBDA = 0.5
Q_INIT = smoke.Q_INIT
MONTE_CARLO_ALPHA = smoke.MONTE_CARLO_ALPHA
MONTE_CARLO = smoke.MONTE_CARLO

RECALL_COMPONENT_ID = SimilarityRecallPolicy.component_id
SIMILARITY_SELECTION_COMPONENT_ID = SimilarityTopKSelectionPolicy.component_id
VALUE_SELECTION_COMPONENT_ID = MemRLValueSelectionPolicy.component_id
GROUP_RECALL_COMPONENT_ID = GroupAwareSimilarityRecallPolicy.component_id
GROUP_VALUE_SELECTION_COMPONENT_ID = GroupAwareMemRLValueSelectionPolicy.component_id
INJECTOR_COMPONENT_ID = FixedTemplateInjector.component_id
NOOP_CREDIT_COMPONENT_ID = NoOpCreditPolicy.component_id
NOOP_UTILITY_COMPONENT_ID = NoOpUtilityUpdater.component_id
UNIFORM_CREDIT_COMPONENT_ID = UniformInjectedCreditPolicy.component_id
SHAPED_CREDIT_COMPONENT_ID = ShapedInjectedCreditPolicy.component_id
MONTE_CARLO_COMPONENT_ID = MonteCarloUtilityUpdater.component_id

#: Selectable terminal reward mappings. ``terminal_reward_v2`` maps the
#: official CANN operator_score (Eq.4) into [-1, +1]; selecting it also
#: switches the Arm C credit leaf to ``shaped_injected_credit_v1`` so the
#: recorded episode reward and the credit reward stay the same mapping.
REWARD_MAPPER_V1 = TerminalRewardMapper.component_id
REWARD_MAPPER_V2 = ShapedTerminalRewardMapper.component_id
FORMER_COMPONENT_ID = CANNEvidenceCapsuleFormer.component_id
FORMER_PAYLOAD_SCHEMA = smoke.FORMER_PAYLOAD_SCHEMA

#: Exact allowed-difference entries. Only the declared experimental factors
#: may drift between arms; ``memory.former`` and every other factor are
#: identical across arms by construction and enforced by the gate.
ALLOWED_ARM_DIFFERENCES = (
    "memory.profile_id",
    "memory.recall.*",
    "memory.selection.*",
    "memory.injector.*",
    "memory.credit.*",
    "memory.utility.*",
)

#: Frozen leaf summary recorded in provenance/evidence for audit.
FROZEN_MEMORY_LEAVES: dict[str, Any] = {
    "recall": {"component_id": RECALL_COMPONENT_ID, "top_k": TOP_K1},
    "selection_b": {"component_id": SIMILARITY_SELECTION_COMPONENT_ID, "top_k": TOP_K2},
    "selection_c": {
        "component_id": VALUE_SELECTION_COMPONENT_ID,
        "delta": 0.0,
        "top_k1": TOP_K1,
        "top_k2": TOP_K2,
        "lambda": LAMBDA,
        "default_utility": Q_INIT,
    },
    "injector": {"component_id": INJECTOR_COMPONENT_ID, "config": "fixed-template defaults"},
    "credit_c": {"component_id": UNIFORM_CREDIT_COMPONENT_ID, "config": "uniform defaults"},
    "utility_c": {
        "component_id": MONTE_CARLO_COMPONENT_ID,
        "alpha": MONTE_CARLO_ALPHA,
        "initial_value": Q_INIT,
    },
    "q_init": Q_INIT,
    "injection_budget": "default (unset; unbounded fixed-template budget)",
}


def arm_profile_ids(profile_family: str = MEMORY_PROFILE_FAMILY_V1) -> dict[str, str]:
    """Return the explicit Profile IDs for one versioned retrieval family."""
    if profile_family == MEMORY_PROFILE_FAMILY_V1:
        return dict(ARM_PROFILE_IDS)
    if profile_family == MEMORY_PROFILE_FAMILY_GROUP_AWARE_V2:
        return dict(GROUP_AWARE_ARM_PROFILE_IDS)
    raise ValueError(f"unsupported memory profile family: {profile_family!r}")


def selected_memory_profile_family(args: argparse.Namespace) -> str:
    """Read the CLI family while keeping programmatic legacy callers on v1."""
    return str(getattr(args, "memory_profile_family", MEMORY_PROFILE_FAMILY_V1))


def frozen_memory_leaves(profile_family: str = MEMORY_PROFILE_FAMILY_V1) -> dict[str, Any]:
    """Return provenance leaves without changing the historical v1 defaults."""
    if profile_family == MEMORY_PROFILE_FAMILY_V1:
        return dict(FROZEN_MEMORY_LEAVES)
    if profile_family != MEMORY_PROFILE_FAMILY_GROUP_AWARE_V2:
        raise ValueError(f"unsupported memory profile family: {profile_family!r}")
    leaves = dict(FROZEN_MEMORY_LEAVES)
    leaves["recall"] = {
        "component_id": GROUP_RECALL_COMPONENT_ID,
        "top_k_groups": TOP_K1,
        "group_key": "canonical-json([suite_id,instance_id])",
        "group_score": "max-member-cosine",
        "expansion": "all-active-members",
    }
    leaves["selection_c"] = {
        **dict(FROZEN_MEMORY_LEAVES["selection_c"]),
        "component_id": GROUP_VALUE_SELECTION_COMPONENT_ID,
        "phase_a": "group-ranked/full-expanded",
        "phase_b": "item-level-similarity-and-utility",
    }
    return leaves


#: Default report label retained for the one-epoch CLI default.
REPORT_LABEL = "[1-replicate,1-epoch,neural-embedder,mechanism-pilot,no causal/formal claim]"


def report_label(epochs: int) -> str:
    """Run-specific diagnostic label without changing the one-epoch default."""
    return f"[1-replicate,{epochs}-epoch,neural-embedder,mechanism-pilot,no causal/formal claim]"


SYSTEM_INSTRUCTION = (
    "Qwen CANN A/B/C one-replicate bounded-epoch mechanism pilot. Implement the "
    "requested CANN operator using only the declared neutral tools, aiming for a "
    "correct and performant implementation. Never access external resources or "
    "paths outside the Fresh workspace. Every run_build / run_correctness / "
    "run_performance / submit attempt is appended to the workspace file "
    "attempts.log. Maintain your own process log in the workspace file notes.md "
    "via the append_note tool (append-only; no read-back or rewrite needed): "
    "whenever you make a design decision, form a hypothesis, or reach a "
    "conclusion worth keeping — and always after a build, correctness, or "
    "performance result changes your plan — append one entry. When you need to "
    "recall earlier attempts, decisions, or conclusions, read or grep "
    "attempts.log and notes.md instead of re-deriving them."
)
REFLECTION_RUNTIME_INSTRUCTION = smoke.REFLECTION_RUNTIME_INSTRUCTION
PERFORMANCE_OPTIMIZATION_INSTRUCTION = (
    " Correctness comes first: keep testing distinct, evidence-backed repairs while "
    "cases still fail and the Episode budget permits. Once all cases pass, treat "
    "the first performance measurement as a baseline and test concrete "
    "optimizations against its per-case timings. Do not stop at a merely correct "
    "implementation while a measured bottleneck and evaluation budget remain. "
    "Recheck correctness after every code change, obey the red-line rules, and "
    "submit the highest-scoring fully correct measured candidate."
)


def system_instruction_of(args: argparse.Namespace) -> str:
    if not getattr(args, "correctness_only", False):
        return SYSTEM_INSTRUCTION + PERFORMANCE_OPTIMIZATION_INSTRUCTION
    return (
        SYSTEM_INSTRUCTION.replace(
            "correct and performant implementation", "correct implementation"
        )
        .replace("run_performance / ", "")
        .replace("build, correctness, or performance result", "build or correctness result")
        + " Correctness-only mode: no performance measurement or speed optimization. "
        "Once correctness passes, complete required review and submit."
    )


class CANNTechnicalEmbedder:
    """Harness-local deterministic lexical/technical embedder fixture.

    NOT production/core code and NOT a semantic retriever: an explicit,
    declared feature map over lowercase lexical tokens so the A/B/C pilot can
    exercise the real recall/select/inject/credit/Q mechanism deterministically
    without any model call. Feature layout (fixed order, L2-normalized):

    - dimension 0: the single explicit shared CANN dimension — 1.0 when any
      CANN technical vocabulary token is present (``cann``, ``ascend``,
      ``npu``, ``operator``, ``kernel``, ``tensor``). Every CANN task prompt
      and every CANN capsule searchable view carries at least one such token,
      so cross-task cosine similarity is strictly > 0.
    - dimensions 1..8: one-hot L1 operator dimensions (one per declared L1
      operator id, matched with underscore-aware token boundaries so ``exp``
      never matches ``explain`` and ``foreach_addcdiv_scalar`` matches as one
      operator), so same-operator text pairs embed closer than cross-operator
      pairs.
    - dimensions 9..18: status tags (``pass``/``fail``/``success``/
      ``failure``), error tags (``error``/``signature``) and API tags
      (``run_build``/``write_text_file``/``read_text_file``/
      ``list_workspace``), so outcome/error structure still discriminates.

    Pure function of the input text: no I/O, no wall clock, no RNG. The
    component/model/version/dimension metadata is recorded in the index
    config, embedding refs, harness provenance and nonclaims; the harness
    makes no semantic or retrieval-quality claim for this fixture.
    """

    component_id = "cann_technical_embedder_v1"

    #: Declared L1 operator one-hot dimensions (bound at import from the real
    #: L1 instance set; offline tests patch only the harness instance pin).
    OPERATORS: tuple[str, ...] = tuple(l1.L1_INSTANCES)
    CANN_VOCAB: tuple[str, ...] = ("cann", "ascend", "npu", "operator", "kernel", "tensor")
    STATUS_TAGS: tuple[str, ...] = ("pass", "fail", "success", "failure")
    ERROR_TAGS: tuple[str, ...] = ("error", "signature")
    API_TAGS: tuple[str, ...] = (
        "run_build",
        "write_text_file",
        "read_text_file",
        "list_workspace",
    )
    TAGS: tuple[str, ...] = STATUS_TAGS + ERROR_TAGS + API_TAGS

    @property
    def model_id(self) -> str:
        return "cann-technical-embedder"

    @property
    def model_version(self) -> str:
        return "v1"

    @property
    def dimension(self) -> int:
        return 1 + len(self.OPERATORS) + len(self.TAGS)

    @property
    def dtype(self) -> VectorDtype:
        return "f4"

    @property
    def normalized(self) -> bool:
        return True

    @staticmethod
    def _word_pattern(term: str) -> re.Pattern[str]:
        """Underscore-aware exact-term match (``exp`` !~ ``explain``)."""
        return re.compile(r"(?<![a-z0-9_])" + re.escape(term) + r"(?![a-z0-9_])")

    def embed(self, text: str) -> list[float]:
        """Deterministic L2-normalized feature vector (zero vector if no feature)."""
        lowered = text.lower()
        tokens = set(re.findall(r"[a-z0-9]+", lowered))
        vector = [0.0] * self.dimension
        if any(term in tokens for term in self.CANN_VOCAB):
            vector[0] = 1.0
        for offset, operator in enumerate(self.OPERATORS, start=1):
            if self._word_pattern(operator).search(lowered):
                vector[offset] = 1.0
        base = 1 + len(self.OPERATORS)
        for offset, tag in enumerate(self.TAGS):
            if "_" in tag:
                matched = self._word_pattern(tag).search(lowered) is not None
            else:
                matched = tag in tokens
            if matched:
                vector[base + offset] = 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


# Backward-compatible one-epoch default; run evidence uses scope_nonclaims().
SCOPE_NONCLAIMS = {
    "scope": (
        "CANN A/B/C mechanism pilot: ONE interleaved ExperimentRunner "
        "schedule over the sealed full-L1 snapshot (default all eight L1 "
        "instances), arms A/B/C, epoch 1, replicate 1, through the selected "
        "registered OpenAI-compatible Runtime with the pinned evaluator/NPU "
        "via the normal environment.evaluate path. Mechanism pilot only, not "
        "formal evidence."
    ),
    "nonclaims": [
        "no Memory benefit, Learning, or causal claim; acceptance is mechanism-only",
        f"no formal-evidence claim: exactly one replicate and one epoch {REPORT_LABEL}",
        "no CANN operator correctness or performance claim; per-task results are mechanism-neutral",
        "no formal budget claim; the Engine budget is a calibration bound only",
        "no retrieval-quality or Memory-benefit claim; the harness records the "
        "exact Registry-resolved neural Embedding Provider",
        "no multi-epoch/replicate/model coverage beyond this recorded run",
    ],
    "evaluator": "invoked exactly once per Episode via environment.evaluate (3 per instance)",
}


def scope_nonclaims(
    epochs: int,
    arm_count: int = len(ARMS),
    host_profile: ResolvedCANNHostProfile | None = None,
) -> dict[str, Any]:
    """Build truthful run-specific scope text for one or multiple epochs."""
    label = report_label(epochs)
    result = {
        "scope": (
            "CANN A/B/C mechanism pilot: ONE interleaved ExperimentRunner "
            "schedule over the sealed full-L1 snapshot, with fresh Agent/Task "
            f"state per Episode, {epochs} epoch(s), replicate 1, through the selected "
            "registered OpenAI-compatible Runtime and trusted evaluator/NPU. "
            "Mechanism pilot only, not formal evidence."
        ),
        "nonclaims": [
            "no Memory benefit, Learning, or causal claim; acceptance is mechanism-only",
            f"no formal-evidence claim: exactly one replicate and {epochs} epoch(s) {label}",
            "no CANN operator correctness or performance claim; per-Episode results are "
            "reported separately",
            "no formal budget claim; the Engine budget is a per-Episode calibration bound",
            "no retrieval-quality or Memory-benefit claim; the harness records the exact "
            "Registry-resolved neural Embedding Provider",
            "no model-generalization or replicated-effect claim beyond this recorded run",
        ],
        "evaluator": (
            "invoked exactly once per Episode via environment.evaluate "
            f"({arm_count} arm(s) x declared instances x {epochs} epoch(s))"
        ),
    }
    if host_profile is not None:
        result["host_profile"] = cann_host_profile_provenance(host_profile)
        if host_profile.spec.evidence_level == "test_only":
            result["nonclaims"].append(
                "no formal sandbox claim: selected CANN host profile is TEST-ONLY"
            )
    return result


def pilot_profile(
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
    model_id = str(base["model"]["id"])
    if model_id == MODEL:
        model_slug = "qwen36-27b"
    else:
        model_slug = model_id.lower().replace("_", "-").replace(".", "-").replace("/", "-")
    base["profile_id"] = f"cann-abc-pilot-{model_slug}-{'on' if thinking else 'off'}{suffix}"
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
    return l1.profile_sha256(profile)


def engine_budget() -> Budget:
    return Budget.model_validate(dict(ENGINE_BUDGET))


def technical_embedder_provenance() -> dict[str, Any]:
    """Metadata for the deterministic unit-test fixture only."""
    embedder = CANNTechnicalEmbedder()
    return {
        "component_id": embedder.component_id,
        "model_id": embedder.model_id,
        "model_version": embedder.model_version,
        "dimension": embedder.dimension,
        "normalized": embedder.normalized,
        "purpose": (
            "deterministic lexical/technical mechanism fixture; cross-task "
            "similarity > 0 by construction; no semantic/retrieval-quality claim"
        ),
    }


def embedding_deployment_provenance(
    resolved: ResolvedEmbeddingDeployment,
) -> dict[str, Any]:
    """Freeze the exact neural Embedding Provider identity without secrets."""
    spec = resolved.spec
    return {
        "component_id": OpenAiEmbeddingProvider.component_id,
        "embedding_deployment_id": resolved.embedding_deployment_id,
        "embedding_entry_sha256": resolved.entry_sha256,
        "resource_registry_sha256": resolved.registry_sha256,
        "model_id": spec.model_id,
        "model_version": resolved.entry_sha256,
        "dimension": spec.dimension,
        "dtype": spec.dtype,
        "normalized": spec.normalized,
        "max_batch_size": spec.max_batch_size,
        "purpose": "real neural retrieval embedding; exact Registry binding",
    }


def embedding_live_preflight(args: argparse.Namespace) -> dict[str, object]:
    """Make one credential-safe neural embedding request before any Episode."""
    provider = OpenAiEmbeddingProvider.from_resolved_deployment(
        args.embedding_deployment,
        credential_broker=CredentialBroker(args.credential_source_dir),
        transport=host_openai_transport(args),
    )
    return provider.probe()


def host_openai_transport(args: argparse.Namespace) -> UrllibOpenAiTransport:
    """Build the Python HTTP route declared by the selected host profile."""
    proxy = args.cann_host_profile.spec.worker_proxy
    return UrllibOpenAiTransport(proxy_url=None if proxy is None else proxy.url)


def parse_arms(raw: str) -> list[str]:
    """A non-empty canonical-order subset of distinct pilot arms (fail-closed)."""
    parts = raw.split(",")
    if any(not part.strip() for part in parts):
        raise ValueError("--arms must name distinct pilot arms")
    arms = [part.strip() for part in parts]
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("--arms must name distinct pilot arms")
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise ValueError(f"--arms names unknown pilot arms: {unknown}")
    ordered = [arm for arm in ARMS if arm in arms]
    if arms != ordered:
        raise ValueError("--arms must follow the canonical A,B,C order")
    return arms


def parse_instances(raw: str, declared: tuple[str, ...] | None = None) -> list[str]:
    """A non-empty ordered subset of the frozen Task catalog (fail-closed)."""
    normalized = ",".join(part.strip() for part in raw.split(","))
    return list(l1.parse_instances(normalized, declared or L1_INSTANCES))


def resolve_cli_instances(
    raw_instances: str | None, group_id: str | None, declared: tuple[str, ...]
) -> list[str]:
    """Resolve ``--instances`` / ``--instance-group`` into the schedule.

    The two selectors are mutually exclusive; a named group must be
    registered and must fit the pinned snapshot Task catalog exactly.
    """
    if group_id is not None:
        if raw_instances is not None:
            raise ValueError("--instance-group and --instances are mutually exclusive")
        group = instance_groups.INSTANCE_GROUPS.get(group_id)
        if group is None:
            raise ValueError(
                f"unknown --instance-group: {group_id} "
                f"(registered: {sorted(instance_groups.INSTANCE_GROUPS)})"
            )
        return list(instance_groups.expand_instance_group(group, declared))
    if raw_instances is not None:
        raw_instances = ",".join(part.strip() for part in raw_instances.split(","))
    return list(l1.parse_instances(raw_instances, declared))


def parse_device_pool(raw: str) -> list[int]:
    """Parse one ordered, distinct, non-negative NPU device pool."""
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise argparse.ArgumentTypeError("device pool must be a non-empty comma-separated list")
    try:
        devices = [int(part) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("device pool entries must be integers") from exc
    if any(device < 0 for device in devices):
        raise argparse.ArgumentTypeError("device pool entries must be non-negative")
    if len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("device pool entries must be distinct")
    return devices


def parse_cancelled_episode_ids(raw: str) -> tuple[str, ...]:
    """Parse a canonical exact set of owner-attested cancelled Episodes."""
    values = tuple(sorted(part.strip() for part in raw.split(",")))
    if not values or any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in values):
        raise argparse.ArgumentTypeError(
            "cancelled recovery IDs must be comma-separated lowercase sha256 Episode IDs"
        )
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("cancelled recovery Episode IDs must be unique")
    return values


def episode_retry_policy(args: argparse.Namespace) -> EpisodeRetryPolicy:
    ids = tuple(getattr(args, "recover_cancelled_episode_ids", ()) or ())
    return EpisodeRetryPolicy(recover_cancelled_episode_ids=ids) if ids else EpisodeRetryPolicy()


def positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return value


def evaluator_device_pool(args: argparse.Namespace) -> list[int]:
    """Return the normalized pool while keeping old programmatic callers valid."""
    configured = getattr(args, "evaluator_device_pool", None)
    if configured is not None:
        return list(configured)
    return [int(getattr(args, "device_id", 0))]


def evaluator_assignment_policy(args: argparse.Namespace) -> str:
    """Assignment policy id; programmatic callers keep the legacy default."""
    return getattr(args, "evaluator_assignment_policy", "episode_idle_preferred_v2")


def assignment_marker(policy: str) -> str:
    """History-stable marker recorded in provenance and plan metadata."""
    if policy == "global_pool_v1":
        return "global_pool_v1"
    return "idle_preferred_episode_index_modulo_v2"


def build_config(
    args: argparse.Namespace, sandbox: Path, sandbox_hash: str, evaluator_hash: str
) -> CANNBenchConfig:
    """Real pinned full-L1 CANNBenchConfig; build/evaluator limits match P5/L1.

    The config declares all eight L1 instances so the sealed full-L1 snapshot
    identity hash verifies against the externally validated pin; the pilot
    schedule is bound by the ExperimentPlan, not the snapshot.
    """
    host_profile = getattr(args, "cann_host_profile", None)
    if host_profile is None:
        cann_set_env_script = Path("/data/cann_bench/ascend/cann-9.0.0/set_env.sh")
        evaluator_python = Path("/data/evoagent/venvs/cann-bench-dev/bin/python")
        launcher_prefix: list[str] = []
    else:
        cann_set_env_script = host_profile.spec.cann_set_env_script
        evaluator_python = host_profile.spec.evaluator_python
        launcher_prefix = host_launcher_prefix(host_profile)
    preflight = (
        "set +u; "
        f"source {shlex.quote(str(cann_set_env_script))} >/dev/null; "
        f"{shlex.quote(str(evaluator_python))} "
        '-c "import torch,torch_npu; assert torch.npu.is_available()"; '
        "npu-smi info"
    )
    knowledge_root, knowledge_snapshot = l1.resolve_static_knowledge(args)
    snapshot_instances = tuple(getattr(args, "snapshot_instances", L1_INSTANCES))
    policy = evaluator_assignment_policy(args)
    modelarts_pool = (
        policy == "global_pool_v1"
        and host_profile is not None
        and host_profile.profile_id == "modelarts_910b3_test_v1"
    )
    if modelarts_pool:
        assert host_profile is not None
        queue_db = (
            host_profile.spec.trusted_operational_root / "memrl-services/cann-evaluator-pool.sqlite"
        )
        launcher_prefix.append(f"MEMRL_CANN_EVALUATOR_QUEUE_DB={queue_db}")
    device_token = "{device_pool}" if policy == "global_pool_v1" else "{device_id}"
    test_only_host = bool(
        host_profile is not None and host_profile.spec.evidence_level == "test_only"
    )
    return CANNBenchConfig(
        performance_enabled=not getattr(args, "correctness_only", False),
        snapshot_root=args.snapshot_root,
        workspace_root=args.workspace_root,
        static_knowledge_root=knowledge_root,
        static_knowledge_snapshot=knowledge_snapshot,
        task_reference_policy=l1.TASK_REFERENCE_POLICY,
        instances=list(snapshot_instances),
        expected_commit=getattr(args, "expected_cann_bench_commit", FROZEN_COMMIT),
        expected_source_ledger_sha256=_sha256_file(args.snapshot_root / "SOURCE.SHA256SUMS"),
        expected_public_ledger_sha256=_sha256_file(args.snapshot_root / "PUBLIC_TASKS.SHA256SUMS"),
        expected_template_ledger_sha256=_sha256_file(args.snapshot_root / "TEMPLATES.SHA256SUMS"),
        build_command=[*launcher_prefix, str(sandbox), "{submission}"],
        build_sandbox_sha256=sandbox_hash,
        allow_unsandboxed_build_for_tests=test_only_host,
        evaluation_command=[
            *launcher_prefix,
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task_path}",
            device_token,
            "correctness" if getattr(args, "correctness_only", False) else "performance",
        ],
        interactive_correctness_command=[
            *launcher_prefix,
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task_path}",
            device_token,
            "correctness",
        ],
        interactive_performance_command=[]
        if getattr(args, "correctness_only", False)
        else [
            *launcher_prefix,
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task_path}",
            device_token,
            "performance",
        ],
        terminal_runtime_audit_command=[
            *launcher_prefix,
            str(args.evaluator_launcher.resolve()),
            "{snapshot}",
            "{submission}",
            "{report_dir}",
            "{task_path}",
            device_token,
            "performance",
        ]
        if getattr(args, "terminal_runtime_red_line_audit", False)
        else [],
        terminal_runtime_audit_start_epoch=(
            getattr(args, "terminal_runtime_red_line_audit_start_epoch", 0)
            if getattr(args, "terminal_runtime_red_line_audit", False)
            else None
        ),
        evaluator_device_pool=evaluator_device_pool(args),
        evaluator_assignment_policy=policy,
        evaluator_correctness_slots_per_npu=4,
        evaluation_launcher_sha256=evaluator_hash,
        allow_unpinned_evaluator_for_tests=test_only_host,
        preflight_command=["bash", "-lc", preflight],
        postflight_command=["npu-smi", "info"],
        build_timeout_seconds=1800,
        evaluation_timeout_seconds=7200,
        evaluator_operator_timeout_seconds=7200,
        evidence_file_limit=5000,
        max_read_bytes=500_000,
        max_write_bytes=1_500_000,
        max_agent_output_chars=12_000,
        max_correctness_calls=getattr(args, "max_correctness_calls", None),
        max_performance_calls=getattr(args, "max_performance_calls", None),
        max_build_calls=getattr(args, "max_build_calls", None),
        max_correctness_no_improvement=getattr(args, "max_correctness_no_improvement", None),
        max_performance_no_improvement=getattr(args, "max_performance_no_improvement", None),
        red_line_enforcement=getattr(args, "red_line_enforcement", "observe_only_v1"),
        require_submit=False,
    )


def public_case_counts(config: CANNBenchConfig) -> dict[str, int]:
    return l1.public_case_counts(config)


def candidate_write_policy(config: CANNBenchConfig) -> str:
    """Expose whether count exhaustion can freeze a final candidate hash."""
    if config.max_performance_no_improvement is not None:
        return "hash-snapshotted-best-restore-and-performance-convergence/v2"
    if config.max_build_calls is not None:
        return "hash-snapshotted-build-ceiling-freeze/v1"
    if config.max_correctness_calls is None and config.max_performance_calls is None:
        return "unbounded-probes-no-count-freeze-v1"
    return "hash-snapshotted-ceiling-best-restore-v2"


Preflight = l1.Preflight


def framework_runtime_sha256() -> str:
    """Hash the Python execution core whose semantics govern continuation."""
    components = {}
    for relative in (
        "python/memrl/engine/runner.py",
        "python/memrl/experiment/runner.py",
        "python/memrl/experiment/retry.py",
        "python/memrl/domain/failure.py",
        "python/memrl/engine/tools.py",
        "python/memrl/memory/openai_embeddings.py",
    ):
        components[relative] = p3.sha256((_ROOT / relative).read_bytes())
    return p3.sha256(canonical_json(components).encode("utf-8"))


def harness_runtime_sha256() -> str:
    """Bind both the pilot entrypoint and its imported continuation policy."""
    components = {
        "plugins/task-cann-bench/run_qwen_cann_abc_pilot.py": p3.sha256(
            Path(__file__).resolve().read_bytes()
        ),
        "plugins/task-cann-bench/run_qwen_cann_l1_arm_a.py": p3.sha256(
            (_ROOT / "plugins/task-cann-bench/run_qwen_cann_l1_arm_a.py").read_bytes()
        ),
    }
    return p3.sha256(canonical_json(components).encode("utf-8"))


def run_preflight(args: argparse.Namespace) -> Any:
    """Offline-capable pin verification shared by --dry-run and real mode."""
    worker = p4._resolve_regular_file(args.worker, "worker")
    lock = p4._resolve_regular_file(args.package_lock, "package-lock")
    pi_versions = p3.pinned_pi_versions(lock)
    sandbox = p4._resolve_regular_file(args.sandbox_build, "sandbox-build launcher")
    evaluator = p4._resolve_regular_file(args.evaluator_launcher, "evaluator launcher")
    sandbox_hash = _sha256_file(sandbox)
    evaluator_hash = _sha256_file(evaluator)
    host_profile = getattr(args, "cann_host_profile", None)
    host_provenance: dict[str, Any] | None = None
    if host_profile is not None:
        spec = host_profile.spec
        required_directories = [
            spec.trusted_operational_root,
            spec.workspace_parent,
            spec.snapshot_root,
            spec.static_knowledge_root,
            spec.tmp_root,
        ]
        if spec.extra_ld_library_path is not None:
            required_directories.append(spec.extra_ld_library_path)
        if spec.evaluator_lane_root is not None:
            required_directories.append(spec.evaluator_lane_root)
        if any(not path.resolve(strict=True).is_dir() for path in required_directories):
            raise ValueError("CANN host profile requires existing directory paths")
        if not spec.cann_set_env_script.resolve(strict=True).is_file():
            raise ValueError("CANN host profile environment script is unavailable")
        if not spec.evaluator_python.resolve(strict=True).is_file():
            raise ValueError("CANN host profile evaluator Python is unavailable")
        if spec.worker_node_binary is not None:
            node_binary = spec.worker_node_binary.resolve(strict=True)
            if not node_binary.is_file() or not os.access(node_binary, os.X_OK):
                raise ValueError("CANN host profile Worker Node binary is unavailable")
        host_provenance = cann_host_profile_provenance(host_profile)
        worker_environment = getattr(args, "pi_worker_environment", None)
        if worker_environment is not None:
            preload = p4._resolve_regular_file(
                worker_environment.node_preload_script, "Worker proxy preload"
            )
            host_provenance["worker_proxy_preload_sha256"] = _sha256_file(preload)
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
    if any(instance not in snapshot_instances for instance in args.instances):
        raise CANNBenchTaskError("scheduled instances are absent from the pinned snapshot")
    golden_hashes, visible_reference_hashes = l1.golden_visibility_hashes(config)
    expected_tools = l1.resolved_cann_tools(config)
    specs = p5.cann_tool_specs(suite, instances[0], expected_tools=expected_tools)
    for instance in instances[1:]:
        if p5.cann_tool_specs(suite, instance, expected_tools=expected_tools) != specs:
            raise CANNBenchTaskError("CANN tool surface differs across L1 instances")
    case_counts = public_case_counts(config)
    run_id = f"cann-abc-{secrets.token_hex(8)}"
    profile = pilot_profile(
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
    profile_family = selected_memory_profile_family(args)
    profile_ids = arm_profile_ids(profile_family)
    memory_leaves = frozen_memory_leaves(profile_family)
    provenance = {
        **l1.observed_git_provenance(),
        **p3.deployment_provenance(args.deployment),
        "model": profile.model.id,
        "seed": args.seed,
        "per_response_max_tokens": args.max_tokens,
        "thinking_enabled": args.thinking,
        "compaction": profile.session.model_dump(mode="json"),
        "device_id": args.device_id if len(evaluator_device_pool(args)) == 1 else None,
        "device_id_selection": getattr(args, "device_id_selection", "manual"),
        "evaluator_device_pool": evaluator_device_pool(args),
        "evaluator_device_assignment": assignment_marker(evaluator_assignment_policy(args)),
        "device_occupancy_warnings": list(getattr(args, "device_occupancy_notes", [])),
        "run_id": run_id,
        "report_label": report_label(args.epochs),
        "arms": list(args.arms),
        "memory_profile_family": profile_family,
        "arm_profile_ids": {arm: profile_ids[arm] for arm in args.arms},
        "epochs": args.epochs,
        "replicates": PILOT_REPLICATES,
        "schedule_mode": ScheduleMode.INTERLEAVED.value,
        "concurrency": concurrency_provenance(args),
        "checkpoint_policy": checkpoint_policy_of(args),
        "embedder": embedding_deployment_provenance(args.embedding_deployment),
        "memory_former_component_id": FORMER_COMPONENT_ID,
        "frozen_memory_leaves": memory_leaves,
        "allowed_arm_differences": list(ALLOWED_ARM_DIFFERENCES),
        "monte_carlo_alpha": MONTE_CARLO_ALPHA,
        "q_init": Q_INIT,
        "worker_sha256": p3.sha256(worker.read_bytes()),
        "framework_runtime_sha256": framework_runtime_sha256(),
        "package_lock_sha256": p3.sha256(lock.read_bytes()),
        "harness_sha256": harness_runtime_sha256(),
        "sandbox_build_sha256": sandbox_hash,
        "evaluator_launcher_sha256": evaluator_hash,
        "cann_host_profile": host_provenance,
        "pi_versions": pi_versions,
        "profile_sha256": profile_sha256(profile),
        "tool_specs_sha256": p5.tool_specs_sha256(specs),
        "system_instruction_sha256": p3.sha256(system_instruction_of(args).encode("utf-8")),
        "snapshot_hash": snapshot.snapshot_hash,
        "expected_snapshot_hash": expected_snapshot_hash,
        "task_reference_policy": l1.TASK_REFERENCE_POLICY,
        "frozen_commit": config.expected_commit,
        "snapshot_instances": list(snapshot_instances),
        "scheduled_instances": list(args.instances),
        **instance_groups.group_provenance(getattr(args, "instance_group", None)),
        "public_case_counts": case_counts,
        "budget_declaration": l1.selected_budget_declaration(args),
        **l1.selected_budget_provenance(args),
        "interactive_validation": {
            "max_correctness_calls": config.max_correctness_calls,
            "max_performance_calls": config.max_performance_calls,
            "max_build_calls": config.max_build_calls,
            "max_correctness_no_improvement": config.max_correctness_no_improvement,
            "max_performance_no_improvement": config.max_performance_no_improvement,
            "performance_objective": config.performance_objective,
            "progress_policy": "hash-snapshotted-correctness-performance-streak/v2",
            "task_plugin_sha256": p3.sha256(
                (_ROOT / "python" / "memrl" / "tasks" / "cann_bench.py").read_bytes()
            ),
            "candidate_write_policy": candidate_write_policy(config),
        },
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
    cancelled_recovery_ids = list(episode_retry_policy(args).recover_cancelled_episode_ids)
    if getattr(args, "correctness_only", False):
        provenance["interactive_validation"]["correctness_only"] = True
        bundle = getattr(args, "pi_resource_bundle_config", None)
        if bundle is not None:
            provenance["interactive_validation"]["resource_bundle"] = {
                "profile_id": bundle.profile_id,
                "resource_ref": bundle.resource_ref,
                "tree_sha256": bundle.tree_sha256,
            }
    if getattr(args, "terminal_runtime_red_line_audit", False):
        provenance["interactive_validation"]["terminal_runtime_red_line_audit"] = {
            "enabled": True,
            "agent_visible": False,
            "mode": "performance",
            "classification_policy": "fail_closed_v1",
            "start_epoch": config.terminal_runtime_audit_start_epoch,
        }
    if getattr(args, "stop_after_perfect_epoch", False):
        provenance["interactive_validation"]["stop_after_perfect_epoch"] = True
    if cancelled_recovery_ids:
        provenance["cancelled_recovery_episode_ids"] = cancelled_recovery_ids
    if getattr(args, "memory_seed_provenance", None) is not None:
        provenance["memory_seed"] = args.memory_seed_provenance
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


def _memory_base(profile_family: str = MEMORY_PROFILE_FAMILY_V1) -> dict[str, Any]:
    """Shared base memory block: B/C-shared leaves plus the declared Former.

    Arms B and C keep the base recall (top_k1=5) and injector (fixed-template
    defaults) leaves identical; only the declared experimental factors drift
    via the arm overlays below.
    """
    profile_ids = arm_profile_ids(profile_family)
    recall = (
        {"component_id": RECALL_COMPONENT_ID, "top_k": TOP_K1}
        if profile_family == MEMORY_PROFILE_FAMILY_V1
        else {"component_id": GROUP_RECALL_COMPONENT_ID, "top_k_groups": TOP_K1}
    )
    return {
        "profile_id": profile_ids["B"],
        "former": {
            "component_id": FORMER_COMPONENT_ID,
            "reflection": {
                "mode": "llm",
                "model_source": CANNEvidenceCapsuleFormer.reflection_model_source,
                "prompt_id": CANNEvidenceCapsuleFormer.reflection_prompt_id,
            },
        },
        "recall": recall,
        "injector": {"component_id": INJECTOR_COMPONENT_ID},
    }


def arm_overlay(
    arm: str, profile_family: str = MEMORY_PROFILE_FAMILY_V1, *, shaped_credit: bool = False
) -> dict[str, Any]:
    """Declared per-arm memory overlay; only experimental factors drift.

    ``shaped_credit`` switches the Arm C credit leaf to
    ``shaped_injected_credit_v1``; it must be paired with the
    ``terminal_reward_v2`` reward mapper (the pilot enforces the pairing).
    """
    profile_ids = arm_profile_ids(profile_family)
    if arm == "A":
        return {
            "memory": {
                "profile_id": profile_ids["A"],
                "recall": None,
                "injector": None,
            }
        }
    if arm == "B":
        return {
            "memory": {
                "profile_id": profile_ids["B"],
                "selection": {
                    "component_id": SIMILARITY_SELECTION_COMPONENT_ID,
                    "top_k": TOP_K2,
                },
                "credit": {"component_id": NOOP_CREDIT_COMPONENT_ID},
                "utility": {"component_id": NOOP_UTILITY_COMPONENT_ID},
            }
        }
    if arm == "C":
        return {
            "memory": {
                "profile_id": profile_ids["C"],
                "selection": {
                    "component_id": (
                        VALUE_SELECTION_COMPONENT_ID
                        if profile_family == MEMORY_PROFILE_FAMILY_V1
                        else GROUP_VALUE_SELECTION_COMPONENT_ID
                    ),
                    "delta": 0.0,
                    "top_k1": TOP_K1,
                    "top_k2": TOP_K2,
                    "lambda_": LAMBDA,
                    "default_utility": Q_INIT,
                },
                "credit": {
                    "component_id": (
                        SHAPED_CREDIT_COMPONENT_ID if shaped_credit else UNIFORM_CREDIT_COMPONENT_ID
                    )
                },
                "utility": {
                    "component_id": MONTE_CARLO_COMPONENT_ID,
                    "alpha": MONTE_CARLO_ALPHA,
                    "initial_value": Q_INIT,
                },
            }
        }
    raise ValueError(f"unsupported pilot arm: {arm!r}")


def shaped_reward_enabled(args: argparse.Namespace) -> bool:
    """Whether the pilot runs the ``terminal_reward_v2`` shaped mapping."""
    return getattr(args, "reward_mapper", REWARD_MAPPER_V1) == REWARD_MAPPER_V2


def reward_mapper_of(args: argparse.Namespace) -> RewardMapper:
    """Build the selected terminal reward mapper (default: binary v1)."""
    if shaped_reward_enabled(args):
        return ShapedTerminalRewardMapper()
    return TerminalRewardMapper()


def resolve_pi_resource_bundle(path: Path | None) -> PiResourceBundleConfig | None:
    """Bind one already-materialized, content-addressed Pi resource snapshot."""
    if path is None:
        return None
    source = path.resolve(strict=True)
    manifest = verify_pi_resource_bundle(source)
    return PiResourceBundleConfig(
        profile_id=manifest.profile_id,
        resource_ref=manifest.resource_ref,
        source_path=source,
        tree_sha256=manifest.tree_sha256,
    )


def resolve_memory_seed(args: argparse.Namespace) -> None:
    """Resolve a formal base plus ordered, checksum-pinned recovery deltas."""
    raw_deltas = tuple(getattr(args, "memory_rebase_delta", None) or ())
    values = (
        args.memory_seed_checkpoint,
        args.memory_seed_artifacts,
        args.expected_memory_seed_manifest_hash,
    )
    if not any(value is not None for value in values) and not raw_deltas:
        args.memory_seed_config = None
        args.memory_seed_provenance = None
        return
    if not all(value is not None for value in values):
        raise ValueError(
            "--memory-seed-checkpoint, --memory-seed-artifacts and "
            "--expected-memory-seed-manifest-hash must be supplied together"
        )
    if args.arms not in (["B"], ["C"]):
        raise ValueError("a recovery Memory seed requires exactly one selected Arm B or C")
    if raw_deltas and args.arms != ["C"]:
        raise ValueError("recovery Memory rebase deltas are supported only for Arm C")

    def resolve_checkpoint(
        checkpoint_value: object,
        artifacts_value: object,
        expected_value: object,
        *,
        label: str,
    ) -> tuple[Path, Path, str, dict[str, Any], Any, list[Any]]:
        expected_hash = str(expected_value)
        if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ValueError(f"{label} manifest hash must be lowercase sha256")
        checkpoint_dir = Path(str(checkpoint_value)).resolve(strict=True)
        artifact_dir = Path(str(artifacts_value)).resolve(strict=True)
        if not checkpoint_dir.is_dir() or not artifact_dir.is_dir():
            raise ValueError(f"{label} checkpoint and artifact root must be directories")
        checkpoint_manifest_bytes = (checkpoint_dir / MANIFEST_FILE).read_bytes()
        actual_hash = hashlib.sha256(checkpoint_manifest_bytes).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"{label} manifest hash mismatch: {actual_hash} != {expected_hash}")
        checkpoint_manifest: dict[str, Any] = json.loads(checkpoint_manifest_bytes)
        checkpoint_replay = replay_export(checkpoint_dir)
        checkpoint_run_id = str(checkpoint_manifest.get("run_id", ""))
        checkpoint_memories = [
            entry
            for entry in checkpoint_replay.memory_entries.values()
            if entry.namespace == checkpoint_run_id
        ]
        if not checkpoint_run_id or not checkpoint_memories:
            raise ValueError(f"{label} checkpoint has no source-Run Memory projection")
        return (
            checkpoint_dir,
            artifact_dir,
            expected_hash,
            checkpoint_manifest,
            checkpoint_replay,
            checkpoint_memories,
        )

    expected = str(args.expected_memory_seed_manifest_hash)
    checkpoint, artifacts, expected, manifest, replayed, source_memories = resolve_checkpoint(
        args.memory_seed_checkpoint,
        args.memory_seed_artifacts,
        expected,
        label="Memory seed",
    )
    deltas: list[CheckpointMemoryDelta] = []
    delta_provenance: list[dict[str, object]] = []
    for index, raw_delta in enumerate(raw_deltas, start=1):
        if len(raw_delta) != 7:
            raise ValueError(
                "--memory-rebase-delta requires CHECKPOINT ARTIFACTS MANIFEST_SHA256 "
                "EVIDENCE_ROOT EVIDENCE_LEDGER_SHA256 ATTESTATION_JSON ATTESTATION_SHA256"
            )
        checkpoint_values = raw_delta[:3]
        evidence_root = Path(str(raw_delta[3])).resolve(strict=True)
        evidence_ledger_hash = str(raw_delta[4])
        attestation_path = Path(str(raw_delta[5])).resolve(strict=True)
        attestation_hash = str(raw_delta[6])
        (
            delta_checkpoint,
            delta_artifacts,
            delta_hash,
            delta_manifest,
            _delta_replayed,
            delta_memories,
        ) = resolve_checkpoint(*checkpoint_values, label=f"Memory rebase delta {index}")
        delta_acceptance = RecoveryDeltaAcceptance(
            evidence_root=evidence_root,
            expected_evidence_ledger_hash=evidence_ledger_hash,
            attestation_path=attestation_path,
            expected_attestation_hash=attestation_hash,
        )
        deltas.append(
            CheckpointMemoryDelta(
                delta_checkpoint,
                delta_artifacts,
                delta_hash,
                acceptance=delta_acceptance,
            )
        )
        delta_provenance.append(
            {
                "order": index,
                "source_run_id": str(delta_manifest.get("run_id", "")),
                "source_checkpoint_id": str(delta_manifest.get("checkpoint_id", "")),
                "source_checkpoint_manifest_hash": delta_hash,
                "source_up_to_seq": int(str(delta_manifest.get("up_to_seq", -1))),
                "memory_count": len(delta_memories),
                "source_evidence_ledger_hash": evidence_ledger_hash,
                "acceptance_attestation_hash": attestation_hash,
            }
        )
    args.memory_seed_config = CheckpointMemorySeed(
        checkpoint,
        artifacts,
        expected,
        recovery_deltas=tuple(deltas),
        utility_rebase=(
            MemoryUtilityRebaseConfig(alpha=MONTE_CARLO_ALPHA, initial_value=Q_INIT)
            if deltas
            else None
        ),
    )
    source_run_id = str(manifest.get("run_id", ""))
    args.memory_seed_provenance = {
        "component_id": ("checkpoint_memory_rebase_v3" if deltas else "checkpoint_memory_seed_v1"),
        "seed_contract_hash": args.memory_seed_config.contract_hash,
        "source_run_id": source_run_id,
        "source_checkpoint_id": str(manifest.get("checkpoint_id", "")),
        "source_checkpoint_manifest_hash": expected,
        "source_up_to_seq": int(str(manifest.get("up_to_seq", -1))),
        "memory_count": len(source_memories),
        "utility_count": sum(
            str(item.memory_id) in {str(entry.memory_id) for entry in source_memories}
            for item in replayed.utilities.values()
        ),
        "recovery_deltas": delta_provenance,
    }


def verified_workspace_resource_roots(
    workspace_root: Path, bundle: PiResourceBundleConfig | None, *, evidence_dir: Path | None = None
) -> dict[Path, str]:
    """Validate every staged Pi root before the security scanner excludes it.

    A configured bundle may be absent when a run fails before the Runtime is
    opened. Once a ``.pi-resources`` directory exists, however, its exact
    one-profile shape, manifest identity and complete tree hash are mandatory.
    """
    parents = sorted(workspace_root.rglob(".pi-resources"))
    if bundle is None:
        if parents:
            raise ValueError("workspace contains an undeclared Pi resource root")
        return {}
    allowed_hashes = {bundle.tree_sha256}
    if evidence_dir is not None:
        # A continuation must not rewrite completed Episodes' staged resources.
        # Only hashes already bound by canonical Run config Events are historical.
        for database in (evidence_dir / "engine" / "runs").glob("*/events.sqlite"):
            store = SQLiteEventStore(database)
            artifacts = FilesystemArtifactStore(database.parent / "artifacts")
            try:
                for envelope in store.iter_events():
                    if envelope.event.event_type not in {
                        EventType.CONFIG_RESOLVED,
                        EventType.CONFIG_CONTINUED,
                    }:
                        continue
                    digest = str(envelope.event.payload["artifact_sha256"])
                    artifacts.verify(digest)
                    resolved = json.loads(artifacts.get(digest))
                    resource = resolved["resolved_config"]["runtime"].get("resource_bundle")
                    if (
                        resource
                        and resource["profile_id"] == bundle.profile_id
                        and resource["resource_ref"] == bundle.resource_ref
                    ):
                        allowed_hashes.add(resource["tree_sha256"])
            finally:
                store.close()
    verified: dict[Path, str] = {}
    for parent in parents:
        if parent.is_symlink() or not parent.is_dir():
            raise ValueError("workspace Pi resource parent is not a real directory")
        entries = sorted(parent.iterdir())
        if len(entries) != 1 or entries[0].name != bundle.profile_id:
            raise ValueError("workspace Pi resource parent has an unexpected profile set")
        staged = entries[0]
        manifest = verify_pi_resource_bundle(staged)
        if manifest.tree_sha256 not in allowed_hashes:
            raise ValueError(
                "workspace Pi resource hash is not bound by the current or historical Run config"
            )
        if manifest.profile_id != bundle.profile_id or manifest.resource_ref != bundle.resource_ref:
            raise ValueError("workspace Pi resource manifest identity mismatch")
        verified[staged] = manifest.tree_sha256
    return verified


def resolved_experiment(args: argparse.Namespace, preflight: Any) -> tuple[Any, dict[str, Any]]:
    """Resolve selected arms/instances over positive epochs and one replicate."""
    epochs = int(getattr(args, "epochs", PILOT_EPOCHS))
    profile_family = selected_memory_profile_family(args)
    pi_resource_bundle = getattr(args, "pi_resource_bundle_config", None)
    runtime_config: dict[str, Any] = {
        "plugin_id": RUNTIME_PLUGIN_ID,
        "version": RUNTIME_VERSION,
        "pi_version": "0.83.0",
        "api": "openai-completions",
        "session_policy": {"fresh_session": True, "raw_transport_logging": True},
        "profile_sha256": profile_sha256(preflight.profile),
    }
    if pi_resource_bundle is not None:
        runtime_config["resource_refs"] = [pi_resource_bundle.resource_ref]
        runtime_config["resource_bundle"] = {
            "profile_id": pi_resource_bundle.profile_id,
            "resource_ref": pi_resource_bundle.resource_ref,
            "tree_sha256": pi_resource_bundle.tree_sha256,
        }
    concurrency = concurrency_provenance(args)
    base: dict[str, Any] = {
        "model": {
            "provider": preflight.profile.provider.id,
            "id": preflight.profile.model.id,
        },
        "runtime": runtime_config,
        "task": {
            "suite_id": "cann_bench",
            "snapshot_hash": preflight.snapshot_hash,
            "task_reference_policy": l1.TASK_REFERENCE_POLICY,
            "evaluator_device_pool": evaluator_device_pool(args),
            "evaluator_device_assignment": assignment_marker(evaluator_assignment_policy(args)),
            # 2026-08-14: the evaluator launcher identity is a treatment input
            # (it selects the evaluator patch level). Fold it into the resolved
            # config so a launcher change moves resolved_hash and the
            # code-upgrade continuation check has a real diff to bind.
            "evaluator_launcher_sha256": preflight.provenance["evaluator_launcher_sha256"],
            # 2026-08-18: the task plugin identity is equally a treatment input
            # (its code generates the agent-facing Task prompt and interactive
            # feedback). Fold it in for the same reason: a plugin change must
            # move resolved_hash so the continuation check can bind it.
            "task_plugin_sha256": preflight.provenance["interactive_validation"][
                "task_plugin_sha256"
            ],
            # 2026-09-18: the harness entrypoint identity is a treatment input
            # too (it carries the continuation guards and resume policy). A
            # harness-only fix otherwise leaves resolved_hash unchanged and the
            # runner rejects the attested continuation as "unnecessary" even
            # though the provenance pin legitimately moved.
            "harness_sha256": preflight.provenance["harness_sha256"],
            "cann_host_profile": preflight.provenance.get("cann_host_profile"),
        },
        "static_knowledge": filesystem_static_knowledge_factor(
            getattr(getattr(preflight, "config", None), "static_knowledge_snapshot", None)
        ),
        "tools": {"schema_hash": p5.tool_specs_sha256(preflight.tool_specs)},
        "prompt": {"template_hash": p3.sha256(system_instruction_of(args).encode("utf-8"))},
        "budget": l1.selected_budget_values(args),
        "memory": _memory_base(profile_family),
        "concurrency": concurrency,
        "episode_retry": episode_retry_policy(args).model_dump(mode="json"),
    }
    if getattr(args, "memory_seed_provenance", None) is not None:
        base["memory"]["initial_seed"] = args.memory_seed_provenance
    if getattr(args, "correctness_only", False):
        base["task"]["correctness_only"] = True
    if getattr(args, "terminal_runtime_red_line_audit", False):
        base["task"]["terminal_runtime_red_line_audit"] = {
            "policy": "fail_closed_v1",
            "start_epoch": preflight.config.terminal_runtime_audit_start_epoch,
        }
    if getattr(args, "stop_after_perfect_epoch", False):
        base["task"]["stop_after_perfect_epoch"] = True
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id=args.experiment_id,
            seed=args.seed,
            epochs=epochs,
            replicates=PILOT_REPLICATES,
            instance_ids=list(args.instances),
            base_config=base,
            arms=[
                ArmSpec(
                    arm_id=arm,
                    overlay=arm_overlay(
                        arm, profile_family, shaped_credit=shaped_reward_enabled(args)
                    ),
                )
                for arm in args.arms
            ],
            allowed_arm_differences=list(ALLOWED_ARM_DIFFERENCES),
            schedule_mode=ScheduleMode.INTERLEAVED,
        )
    )
    scope = "L1" if all("__" not in instance for instance in args.instances) else "CANN Task"
    schedule = (
        f"{len(args.instances)} {scope} instances x arms {'/'.join(args.arms)} x epochs {epochs} x "
        f"replicate 1 (interleaved schedule; shared-Bank "
        f"{concurrency['episode_scheduling']} window of "
        f"{concurrency['episode_batch_size']}; exactly "
        f"{len(args.arms) * len(args.instances) * epochs} Episodes in {len(args.arms)} Runs)"
    )
    profile_ids = arm_profile_ids(profile_family)
    memory_leaves = frozen_memory_leaves(profile_family)
    evidence = {
        "resolved": resolved.model_dump(mode="json"),
        "report_label": report_label(epochs),
        "arms": list(args.arms),
        "memory_profile_family": profile_family,
        "arm_profile_ids": {arm: profile_ids[arm] for arm in args.arms},
        "arm_overlays": {
            arm: arm_overlay(arm, profile_family, shaped_credit=shaped_reward_enabled(args))
            for arm in args.arms
        },
        "allowed_arm_differences": list(ALLOWED_ARM_DIFFERENCES),
        "memory_former_component_id": FORMER_COMPONENT_ID,
        "reward_mapper": reward_mapper_of(args).component_id,
        "frozen_memory_leaves": memory_leaves,
        "monte_carlo_alpha": MONTE_CARLO_ALPHA,
        "q_init": Q_INIT,
        "concurrency": concurrency,
        "embedder": dict(preflight.provenance["embedder"]),
        "profile_sha256": profile_sha256(preflight.profile),
        "tool_specs_sha256": p5.tool_specs_sha256(preflight.tool_specs),
        "tool_specs": preflight.tool_specs,
        "system_instruction_sha256": base["prompt"]["template_hash"],
        "engine_budget": l1.selected_budget_values(args),
        **l1.selected_budget_provenance(args),
        "budget_declaration": l1.selected_budget_declaration(args),
        "schedule": schedule,
    }
    return resolved, evidence


def concurrency_provenance(args: argparse.Namespace) -> dict[str, int | str]:
    """Freeze the shared-Bank Episode concurrency as a non-arm treatment."""
    return {
        "max_active_runs": 1,
        "episode_batch_size": int(getattr(args, "episode_batch_size", 1)),
        "episode_scheduling": str(getattr(args, "episode_scheduling", "synchronous")),
    }


def experiment_concurrency(args: argparse.Namespace) -> RunConcurrencyConfig:
    """Resolve the exact Engine concurrency contract used by this launcher."""
    return RunConcurrencyConfig(**concurrency_provenance(args))


def checkpoint_policy_of(args: argparse.Namespace) -> CheckpointPolicy:
    """Resolve the Engine checkpoint export policy bound by this launcher.

    The historical default stays ``episode`` so grandfathered resume
    contracts keep validating; ``epoch`` is the accepted policy for new
    experiments (one full export only after every Episode of a Run x Epoch
    is terminal — decision 2026-08-15).
    """
    policy = str(getattr(args, "checkpoint_policy", "episode"))
    if policy == "epoch":
        return "epoch"
    if policy != "episode":
        raise CANNBenchTaskError(f"unsupported checkpoint policy: {policy!r}")
    return "episode"


# ---------------------------------------------------------------------------
# Memory invariant verification (pure functions over run artifacts)
# ---------------------------------------------------------------------------


def _record(envelope: Any) -> dict[str, Any]:
    return smoke._record(envelope)


def _typed(envelopes: list[Any], event_type: EventType) -> list[Any]:
    return smoke._typed(envelopes, event_type)


def verify_arm_memory_invariants(
    *,
    arm: str,
    episode_ids: list[str],
    instance_by_episode: dict[str, str],
    envelopes_by_episode: dict[str, list[Any]],
    artifacts: Any,
    first_request_system: dict[str, str | None],
    expected_rewards: dict[str, float],
    public_case_counts: dict[str, int],
    profile_family: str = MEMORY_PROFILE_FAMILY_V1,
    alpha: float = MONTE_CARLO_ALPHA,
    q_init: float = Q_INIT,
    initial_memory_ids: set[str] | None = None,
    initial_utilities: dict[str, tuple[float, int]] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Fail-closed multi-Episode Memory mechanism invariants for one arm Run.

    Mechanism-only: this attests retrieval/selection/injection/credit/Q
    wiring and capsule formation across one arm x replicate Run, never
    Memory benefit. Episodes whose candidate pool is empty (early schedule
    positions) legitimately inject nothing and are not rejected; the arm Run
    as a whole must still exercise at least one injection (arms B and C) so
    the mechanism is proven wired.
    """
    failures: list[str] = []
    profile_ids = arm_profile_ids(profile_family)
    report: dict[str, Any] = {
        "arm": arm,
        "profile_id": profile_ids.get(arm),
        "former_component_id": FORMER_COMPONENT_ID,
    }
    if arm not in profile_ids:
        return [f"unsupported pilot arm: {arm!r}"], report
    committed_ids: set[str] = set(initial_memory_ids or set())
    injection_episodes: list[str] = []
    q_state: dict[str, tuple[float, int]] = dict(initial_utilities or {})
    per_episode: dict[str, dict[str, Any]] = {}

    for episode_id in episode_ids:
        instance = instance_by_episode.get(episode_id, episode_id)
        label = f"arm {arm}:{instance}"
        env = envelopes_by_episode.get(episode_id, [])
        entry_report: dict[str, Any] = {"instance": instance}

        recalled = _typed(env, EventType.CANDIDATES_RECALLED)
        selected_events = _typed(env, EventType.MEMORIES_SELECTED)
        rendered = _typed(env, EventType.MEMORY_CONTEXT_RENDERED)
        credits_events = _typed(env, EventType.CREDITS_ASSIGNED)
        updates = [
            envelope
            for envelope in _typed(env, EventType.UTILITIES_UPDATED)
            if envelope.event.payload.get("estimates")
        ]
        drafted = _typed(env, EventType.MEMORY_DRAFTED)
        committed = _typed(env, EventType.MEMORIES_COMMITTED)

        if arm == "A":
            # Arm A: memory context empty; no learning mutations anywhere.
            if len(rendered) != 1:
                failures.append(f"{label}: expected exactly one memory-context rendering")
            else:
                record = _record(rendered[0])
                if record.get("memory_ids") not in (None, []) or record.get("token_count"):
                    failures.append(f"{label}: Arm A memory context is not empty (ids/tokens)")
            if committed:
                failures.append(f"{label}: Arm A emitted MEMORIES_COMMITTED")
            if updates:
                failures.append(f"{label}: Arm A emitted a utility update")
            for event in credits_events:
                if event.event.payload.get("credits"):
                    failures.append(f"{label}: Arm A emitted credit")
            for envelope in _typed(env, EventType.ORGANIZATION_PLANNED):
                if envelope.event.payload.get("commands"):
                    failures.append(f"{label}: Arm A emitted an organizer mutation")
            per_episode[episode_id] = entry_report
            continue

        # -- Arms B/C: retrieval/selection/injection shape -----------------
        candidate_ids: list[str] = []
        recalled_group_ids: list[str] = []
        if len(recalled) != 1:
            failures.append(f"{label}: expected exactly one CANDIDATES_RECALLED event")
        else:
            recall_record = _record(recalled[0])
            candidates = recall_record.get("candidates")
            if not isinstance(candidates, list):
                failures.append(f"{label}: recalled candidates record is malformed")
            else:
                for candidate in candidates:
                    if not isinstance(candidate, dict) or not isinstance(
                        candidate.get("similarity"), (int, float)
                    ):
                        failures.append(f"{label}: recalled candidate is malformed")
                        continue
                    candidate_ids.append(str(candidate.get("memory_id")))
            if profile_family == MEMORY_PROFILE_FAMILY_GROUP_AWARE_V2:
                selected_groups = recall_record.get("selected_group_ids")
                if not isinstance(selected_groups, list) or not all(
                    isinstance(group_id, str) for group_id in selected_groups
                ):
                    failures.append(f"{label}: group-aware recall metadata is malformed")
                else:
                    recalled_group_ids = list(selected_groups)
                for candidate in candidates if isinstance(candidates, list) else []:
                    if not isinstance(candidate, dict):
                        continue
                    group_id = candidate.get("recall_group_id")
                    if not isinstance(group_id, str) or group_id not in recalled_group_ids:
                        failures.append(
                            f"{label}: expanded candidate is not bound to a selected group"
                        )
        entry_report["recalled_candidates"] = len(candidate_ids)
        if profile_family == MEMORY_PROFILE_FAMILY_GROUP_AWARE_V2:
            entry_report["selected_group_ids"] = recalled_group_ids
        selected_ids: list[str] = []
        if len(selected_events) != 1:
            failures.append(f"{label}: expected exactly one MEMORIES_SELECTED event")
        else:
            record = _record(selected_events[0])
            selected = record.get("selected")
            if isinstance(selected, list):
                selected_ids = [str(value) for value in selected]
            if record.get("null_action") is not (not selected_ids):
                failures.append(f"{label}: selection null_action disagrees with the selection")
            if not set(selected_ids) <= set(candidate_ids):
                failures.append(f"{label}: selection is not a subset of the recalled candidates")
            if not candidate_ids and selected_ids:
                failures.append(f"{label}: selection is non-empty over an empty candidate pool")
        injected_ids: list[str] = []
        token_count = 0
        if len(rendered) != 1:
            failures.append(f"{label}: expected exactly one memory-context rendering")
        else:
            record = _record(rendered[0])
            memory_ids = record.get("memory_ids")
            if isinstance(memory_ids, list):
                injected_ids = [str(value) for value in memory_ids]
            raw_tokens = record.get("token_count")
            if (
                not isinstance(raw_tokens, int)
                or isinstance(raw_tokens, bool)
                or raw_tokens < 0
                or (raw_tokens > 0) != bool(injected_ids)
            ):
                failures.append(f"{label}: injected token_count disagrees with the injection")
            else:
                token_count = raw_tokens
            if injected_ids and selected_ids[: len(injected_ids)] != injected_ids:
                failures.append(f"{label}: injection is not the selection prefix")
            unknown = [memory_id for memory_id in injected_ids if memory_id not in committed_ids]
            if unknown:
                failures.append(
                    f"{label}: injected memories were not committed in an earlier Episode: "
                    f"{unknown}"
                )
            if injected_ids:
                injection_episodes.append(episode_id)
                sha = record.get("artifact_sha256")
                if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
                    failures.append(f"{label}: memory-context artifact sha256 is malformed")
                else:
                    try:
                        blob = artifacts.get(sha)
                    except (KeyError, FileNotFoundError):
                        failures.append(f"{label}: memory-context artifact is absent from the CAS")
                    else:
                        if p3.sha256(blob) != sha:
                            failures.append(
                                f"{label}: memory-context artifact hash differs from its event"
                            )
                        try:
                            injected_text = blob.decode("utf-8")
                        except UnicodeDecodeError:
                            injected_text = ""
                            failures.append(f"{label}: memory-context artifact is not UTF-8")
                        if not injected_text:
                            failures.append(f"{label}: missing injection (empty injected text)")
                        system_text = first_request_system.get(episode_id)
                        if injected_text and (
                            system_text is None or injected_text not in system_text
                        ):
                            failures.append(
                                f"{label}: injected memory text missing from the first "
                                "provider request"
                            )

        # -- Arms B/C: exactly one own capsule committed, after injection ---
        own_memory_id: str | None = None
        if len(drafted) != 1 or len(drafted[0].event.payload.get("drafts", [])) != 1:
            failures.append(f"{label}: Episode did not draft exactly one memory")
        if len(committed) != 1:
            failures.append(f"{label}: expected exactly one MEMORIES_COMMITTED event")
        else:
            entries = committed[0].event.payload.get("entries", [])
            if not isinstance(entries, list) or len(entries) != 1:
                failures.append(f"{label}: Episode did not commit exactly one memory entry")
            else:
                entry = entries[0]
                own_memory_id = str(entry.get("memory_id"))
                if own_memory_id in committed_ids:
                    failures.append(f"{label}: Episode re-committed an existing memory")
                if own_memory_id in injected_ids:
                    failures.append(f"{label}: Episode injected its own new memory")
                provenance = entry.get("provenance", {})
                if not isinstance(provenance, dict) or provenance.get("episode_id") != episode_id:
                    failures.append(f"{label}: memory provenance episode differs")
                if not isinstance(provenance, dict) or provenance.get("instance_id") != instance:
                    failures.append(f"{label}: memory provenance instance differs")
                failures += smoke._verify_capsule_entry(
                    entry,
                    episode_id=episode_id,
                    instance_id=instance,
                    expected_cases=public_case_counts.get(instance),
                    artifacts=artifacts,
                    label=label,
                )
        if rendered and committed and drafted:
            inject_seq = int(rendered[0].seq)
            if not (inject_seq < int(drafted[0].seq) < int(committed[0].seq)):
                failures.append(f"{label}: memory formation is not ordered after its injection")

        # -- Arm-specific credit/utility invariants -------------------------
        reward = expected_rewards.get(episode_id)
        if len(credits_events) != 1:
            failures.append(f"{label}: expected exactly one CREDITS_ASSIGNED event")
            credits_payload: dict[str, Any] = {"credits": [], "reward": None}
        else:
            credits_payload = credits_events[0].event.payload
            if reward is not None and credits_payload.get("reward") != reward:
                failures.append(
                    f"{label}: credit event reward {credits_payload.get('reward')} differs "
                    f"from the terminal reward {reward:+.0f}"
                )
        credits = credits_payload.get("credits")
        if not isinstance(credits, list):
            failures.append(f"{label}: credits payload is malformed")
            credits = []
        if arm == "B":
            if credits:
                failures.append(f"{label}: Arm B emitted credit (C-only factor)")
            if updates:
                failures.append(f"{label}: Arm B emitted a Q update (C-only factor)")
        else:
            credited_ids = [str(credit.get("memory_id")) for credit in credits]
            if not set(credited_ids) <= set(injected_ids):
                failures.append(f"{label}: Arm C credit targets memories that were not injected")
            if own_memory_id is not None and own_memory_id in credited_ids:
                failures.append(f"{label}: Arm C new memory received self-credit")
            for credit in credits:
                if credit.get("credit_weight") != 1.0:
                    failures.append(f"{label}: Arm C credit weight is not exactly 1.0")
                if reward is not None and credit.get("reward_component") != reward:
                    failures.append(
                        f"{label}: Arm C credit reward {credit.get('reward_component')} "
                        f"differs from the terminal reward {reward:+.0f}"
                    )
            expected_estimates: list[tuple[str, float, int]] = []
            for credit in credits:
                memory_id = str(credit.get("memory_id"))
                old_value, old_visits = q_state.get(memory_id, (q_init, 0))
                effective = float(credit.get("credit_weight", 1.0)) * float(
                    credit.get("reward_component", 0.0)
                )
                new_value = old_value + alpha * (effective - old_value)
                new_visits = old_visits + 1
                q_state[memory_id] = (new_value, new_visits)
                expected_estimates.append((memory_id, new_value, new_visits))
            if expected_estimates and len(updates) != 1:
                failures.append(f"{label}: Arm C must emit exactly one Q update event")
            if not expected_estimates and updates:
                failures.append(f"{label}: Arm C emitted a Q update without credit")
            if expected_estimates and len(updates) == 1:
                estimates = updates[0].event.payload.get("estimates")
                if not isinstance(estimates, list) or len(estimates) != len(expected_estimates):
                    failures.append(
                        f"{label}: Arm C Q update does not carry exactly "
                        f"{len(expected_estimates)} estimate(s)"
                    )
                else:
                    for estimate, (memory_id, value, visits) in zip(
                        estimates, expected_estimates, strict=True
                    ):
                        if not isinstance(estimate, dict):
                            failures.append(f"{label}: Arm C Q estimate is malformed")
                            continue
                        if str(estimate.get("memory_id")) != memory_id:
                            failures.append(f"{label}: Arm C Q update targets the wrong memory ID")
                        if (
                            estimate.get("learner_id") != MONTE_CARLO.learner_id
                            or estimate.get("learner_version") != MONTE_CARLO.learner_version
                            or estimate.get("context_key") != MONTE_CARLO.context_key
                        ):
                            failures.append(f"{label}: Arm C Q estimate learner binding differs")
                        if estimate.get("value") != value:
                            failures.append(
                                f"{label}: Arm C Q value {estimate.get('value')} differs from "
                                f"the Monte Carlo update {value} (alpha={alpha})"
                            )
                        if estimate.get("visits") != visits:
                            failures.append(
                                f"{label}: Arm C Q estimate visits {estimate.get('visits')} "
                                f"differs from the replayed {visits}"
                            )
        if own_memory_id is not None:
            committed_ids.add(own_memory_id)
        entry_report.update(
            {
                "candidates": candidate_ids,
                "selected_ids": selected_ids,
                "injected_ids": injected_ids,
                "token_count": token_count,
                "committed_memory_id": own_memory_id,
                "credited_ids": [str(credit.get("memory_id")) for credit in credits]
                if isinstance(credits, list)
                else [],
            }
        )
        per_episode[episode_id] = entry_report

    if arm in ("B", "C") and not injection_episodes:
        failures.append(
            f"arm {arm}: no memory injection in any Episode of the Run; the "
            "retrieval/selection/injection mechanism was never exercised"
        )
    report["episodes"] = per_episode
    report["seeded_memory_ids"] = sorted(initial_memory_ids or set())
    report["injection_count"] = len(injection_episodes)
    report["committed_memory_ids"] = sorted(committed_ids)
    if arm == "C":
        report["q_final"] = {
            memory_id: {"value": value, "visits": visits}
            for memory_id, (value, visits) in sorted(q_state.items())
        }
        report["alpha"] = alpha
        report["q_init"] = q_init
    return failures, report


def _first_request_system_text(trajectory: list[RuntimeEvent]) -> str | None:
    return smoke._first_request_system_text(trajectory)


def verify_cannbot_memory_visibility(
    events: list[RuntimeEvent],
    memory_context: Any,
    runtime: PiResourceRuntimeSpec | None = None,
) -> list[str]:
    """Require one injected Episode context in main and every child Session."""
    injected_text = str(memory_context.injected_text)
    if not injected_text:
        return []
    first_by_session: dict[str, tuple[str, str]] = {}
    for event in events:
        if event.kind.value != "provider_raw_request":
            continue
        session_id = event.payload.get("provider_session_id")
        session_kind = event.payload.get("provider_session_kind")
        if (
            not isinstance(session_id, str)
            or not isinstance(session_kind, str)
            or session_id in first_by_session
        ):
            continue
        try:
            body = p3.raw_json(event)
        except (ValueError, json.JSONDecodeError):
            continue
        system_text = "\n".join(
            str(message.get("content", ""))
            for message in body.get("messages", [])
            if isinstance(message, dict) and message.get("role") == "system"
        )
        first_by_session[session_id] = (session_kind, system_text)
    main = [item for item in first_by_session.values() if item[0] == "main"]
    children = [item for item in first_by_session.values() if item[0] == "subagent"]
    failures: list[str] = []
    required_children = 4 if runtime is None else len(runtime.required_role_sequence)
    repeatable = runtime is not None and any(role.repeatable for role in runtime.roles)
    child_count_valid = (
        len(children) >= required_children if repeatable else len(children) == required_children
    )
    if len(main) != 1 or not child_count_valid:
        if runtime is None:
            failures.append(
                "injected CANNBot Episode does not have exactly one main and four child Sessions"
            )
        else:
            qualifier = "at least" if repeatable else "exactly"
            failures.append(
                "injected CANNBot Episode does not have exactly one main and "
                f"{qualifier} {required_children} child Sessions"
            )
    expected_block = f"<memory_context>\n{injected_text}\n</memory_context>"
    for kind, system_text in [*main, *children]:
        if expected_block not in system_text:
            failures.append(f"injected Memory text is absent from a {kind} Session first request")
    return failures


def verify_cannbot_first_request_tools(
    events: list[RuntimeEvent],
    expected_specs: list[dict[str, Any]],
    runtime: PiResourceRuntimeSpec | None = None,
) -> list[str]:
    """Verify the exact Skill-on provider surface, including Pi native tools."""
    raw_requests = [event for event in events if event.kind.value == "provider_raw_request"]
    if not raw_requests:
        return ["no provider raw request recorded"]
    try:
        body = p3.raw_json(raw_requests[0])
    except (ValueError, json.JSONDecodeError):
        return ["first raw request is not decodable JSON"]
    tools = body.get("tools")
    if not isinstance(tools, list):
        return ["first request CANNBot tools are not a list"]
    actual: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
            return ["first request CANNBot tool entry is malformed"]
        function = tool["function"]
        name = function.get("name")
        parameters = function.get("parameters")
        if not isinstance(name, str) or not isinstance(parameters, dict) or name in actual:
            return ["first request CANNBot tool name/schema is malformed or duplicated"]
        actual[name] = parameters

    hidden = {"read_text_file", "write_text_file"}
    specs_by_name = {str(spec["name"]): spec for spec in expected_specs}
    if not hidden <= specs_by_name.keys():
        return ["configured CANN tools lack the native read/write backends"]
    main_task_tools = ["list_workspace", "submit"] if runtime is None else runtime.main_task_tools
    exposed = {name: spec for name, spec in specs_by_name.items() if name in main_task_tools}
    native_names = {"read", "subagent"}
    if runtime is not None and runtime.main_native_file_access == "read_write":
        native_names.update({"write", "edit"})
    expected_names = set(exposed) | native_names
    if set(actual) != expected_names:
        return ["first request does not expose exactly the configured CANNBot/Pi tools"]

    failures: list[str] = []
    for name, spec in exposed.items():
        if actual[name] != spec["input_schema"]:
            failures.append(f"first request tool schema mismatch for {name!r}")
    native_contracts = {
        "read": ({"path", "offset", "limit"}, {"path"}),
        "write": ({"path", "content"}, {"path", "content"}),
        "edit": ({"path", "edits"}, {"path", "edits"}),
        "subagent": ({"role", "prompt"}, {"role", "prompt"}),
    }
    for name, (properties, required) in native_contracts.items():
        if name not in actual:
            continue
        schema = actual[name]
        if schema.get("type") != "object":
            failures.append(f"first request Pi tool {name!r} is not an object schema")
            continue
        if (
            set(schema.get("properties", {})) != properties
            or set(schema.get("required", [])) != required
        ):
            failures.append(f"first request Pi tool schema mismatch for {name!r}")
    roles = actual["subagent"].get("properties", {}).get("role", {}).get("anyOf", [])
    expected_roles = (
        {"architect", "design_reviewer", "developer", "reviewer"}
        if runtime is None
        else {role.name for role in runtime.roles}
    )
    if {item.get("const") for item in roles if isinstance(item, dict)} != expected_roles:
        failures.append("first request subagent role enum differs from the CANNBot Workflow")
    return failures


# ---------------------------------------------------------------------------
# Acceptance verification (pure functions over run artifacts; offline-testable)
# ---------------------------------------------------------------------------


def active_wire_window(
    trajectory: list[RuntimeEvent],
    request_artifacts: list[Any],
    artifact_text: Callable[[str], str | bytes],
    *,
    zero_turn_preterminated: bool,
) -> tuple[AgentRunRequest | None, list[RuntimeEvent], str | None]:
    """Select the AgentRunRequest and trajectory window for wire verification.

    A continued Episode is verified on its resumed segment, located through the
    last resume request's turn offset.  A zero-new-turn preterminated Episode
    legitimately produced no resumed Provider traffic, so there is no resumed
    turn to slice for: verify its complete pre-pause trajectory against the
    original assembled request instead.
    """

    assembled = [
        event for event in request_artifacts if event.payload.get("purpose") == "assembled_request"
    ]
    if len(assembled) != 1 or not request_artifacts:
        return None, trajectory, "expected one assembled request and optional resume requests"
    selected = assembled[0] if zero_turn_preterminated else request_artifacts[-1]
    try:
        request = AgentRunRequest.model_validate_json(
            artifact_text(str(selected.payload["artifact_sha256"]))
        )
    except ValueError:
        return None, trajectory, "active request artifact is not decodable"
    if zero_turn_preterminated:
        if request.resume_turn_offset:
            return None, trajectory, "assembled request carries a resume turn offset"
        return request, trajectory, None
    if request.resume_turn_offset:
        start = next(
            (
                index
                for index, event in enumerate(trajectory)
                if event.kind is RuntimeEventKind.TURN_START
                and int(event.payload["turn_index"]) == request.resume_turn_offset + 1
            ),
            None,
        )
        if start is None:
            return request, trajectory, "continuation trajectory lacks its first resumed turn"
        return request, trajectory[start:], None
    return request, trajectory, None


def verify_acceptance(
    *,
    result: ExperimentResult,
    schedule: list[ScheduledEpisode],
    instances: list[str],
    trajectories: dict[str, list[RuntimeEvent]],
    profile: OpenAiCompatibleProfile,
    max_tokens: int,
    expected_specs: list[dict[str, Any]],
    public_case_counts: dict[str, int],
    embedder_metadata: dict[str, Any],
    arms: list[str] | tuple[str, ...] = ARMS,
    epochs: int = PILOT_EPOCHS,
    profile_family: str = MEMORY_PROFILE_FAMILY_V1,
    episode_batch_size: int = 1,
    episode_scheduling: str = "synchronous",
    first_body_forbidden: set[bytes] | None = None,
    require_npu_raws: bool = True,
    resource_ref: str | None = None,
    resource_system_markers: tuple[str, ...] = (),
    resource_runtime: PiResourceRuntimeSpec | None = None,
    reward_mapper: RewardMapper | None = None,
) -> dict[str, Any]:
    """Fail-closed mechanism acceptance over the preserved Engine evidence.

    Same terminal/evaluation/wire/report gates as the L1 harness, per Episode
    per selected arm, plus the per-arm memory invariants. Only the arms named
    in ``arms`` are required: an isolated arm shard must satisfy its own Fresh
    Session/memory invariants across all selected instances, and absent arms
    are never required. ``task_passed`` is reported separately per arm per
    task; correctness and successful builds are never required. The report is
    explicitly labeled as a one-replicate bounded-epoch neural-embedder
    mechanism pilot with no causal/formal claim.
    """
    arms = list(arms)
    failures: list[str] = []
    if isinstance(episode_batch_size, bool) or episode_batch_size <= 0:
        failures.append("CANN Episode batch size must be a positive integer")
    if episode_scheduling not in {"synchronous", "rolling"}:
        failures.append("CANN Episode scheduling must be synchronous or rolling")
    summaries_by_arm = {summary.arm_id: summary for summary in result.runs}
    if sorted(summaries_by_arm) != sorted(arms):
        failures.append(f"expected exactly one Run per arm {arms}")
    for arm, summary in summaries_by_arm.items():
        if summary.replicate_index != 0:
            failures.append(f"arm {arm}: run summary is not replicate 0")

    # Schedule shape: epoch-major instance blocks, each a permutation of the
    # selected arms (the interleaved scheduler contract), replicate 0.
    schedule_by_arm: dict[str, list[ScheduledEpisode]] = {arm: [] for arm in arms}
    for episode in schedule:
        if episode.arm_id in schedule_by_arm:
            schedule_by_arm[episode.arm_id].append(episode)
        if not 0 <= episode.epoch_index < epochs or episode.replicate_index != 0:
            failures.append(f"{episode.arm_id}:{episode.instance_id}: epoch/replicate out of range")
    expected_episode_count = len(arms) * len(instances) * epochs
    if len(schedule) != expected_episode_count:
        failures.append(
            f"schedule must contain exactly {expected_episode_count} Episodes, got {len(schedule)}"
        )
    interleave: list[dict[str, Any]] = []
    position = 0
    for epoch in range(epochs):
        for instance in instances:
            block = schedule[position : position + len(arms)]
            position += len(arms)
            if [str(episode.instance_id) for episode in block] != [instance] * len(arms):
                failures.append(
                    f"epoch {epoch}:{instance}: interleaved schedule block is not instance-major"
                )
            if [episode.epoch_index for episode in block] != [epoch] * len(arms):
                failures.append(f"epoch {epoch}:{instance}: schedule block has wrong epoch")
            arm_order = [episode.arm_id for episode in block]
            if sorted(arm_order) != sorted(arms):
                failures.append(f"epoch {epoch}:{instance}: schedule block lacks a selected arm")
            interleave.append({"epoch": epoch, "instance": instance, "arm_order": arm_order})
    if sorted(result.scheduled_episode_ids) != sorted(episode.episode_id for episode in schedule):
        failures.append("result scheduled episode ids differ from the schedule")
    for arm in arms:
        episodes = schedule_by_arm[arm]
        if [episode.episode_index for episode in episodes] != list(range(len(episodes))):
            failures.append(f"arm {arm}: per-run episode indices are not serial in visit order")
        if [str(episode.instance_id) for episode in episodes] != list(instances) * epochs:
            failures.append(f"arm {arm}: per-run visit order differs from the declared order")

    arms_report: dict[str, Any] = {}
    for arm in arms:
        summary = summaries_by_arm.get(arm)
        arm_episodes = schedule_by_arm[arm]
        episode_ids = [episode.episode_id for episode in arm_episodes]
        instance_by_episode = {
            episode.episode_id: str(episode.instance_id) for episode in arm_episodes
        }
        epoch_by_episode = {episode.episode_id: episode.epoch_index for episode in arm_episodes}
        arm_failures: list[str] = []
        task_passed: dict[str, bool] = {}
        build_succeeded: dict[str, bool] = {}
        per_episode: dict[str, dict[str, Any]] = {}
        expected_rewards: dict[str, float] = {}
        if summary is None:
            failures.append(f"arm {arm}: missing Run summary")
            continue
        all_results = {episode.episode_id: episode for episode in summary.episode_results}
        logical = summary.logical_task_results
        if logical:
            if {row.logical_episode_id for row in logical} != set(episode_ids):
                arm_failures.append(f"arm {arm}: logical task coverage differs from schedule")
            selected_by_root = {
                row.logical_episode_id: row.selected_episode_id or row.attempt_ids[-1]
                for row in logical
            }
            episode_ids = [selected_by_root.get(s.episode_id, s.episode_id) for s in arm_episodes]
            instance_by_episode = {
                eid: str(s.instance_id) for eid, s in zip(episode_ids, arm_episodes, strict=True)
            }
            epoch_by_episode = {
                eid: s.epoch_index for eid, s in zip(episode_ids, arm_episodes, strict=True)
            }
            all_attempt_ids = {eid for row in logical for eid in row.attempt_ids}
            if set(all_results) != all_attempt_ids or len(all_results) != len(
                summary.episode_results
            ):
                arm_failures.append(f"arm {arm}: attempt results differ from lineage")
            selected_results = [all_results[eid] for eid in episode_ids if eid in all_results]
        else:
            selected_results = summary.episode_results
        if len(selected_results) != len(arm_episodes):
            arm_failures.append(f"arm {arm}: expected exactly {len(arm_episodes)} task results")
        results_by_id = {episode.episode_id: episode for episode in selected_results}
        if set(results_by_id) != set(episode_ids):
            arm_failures.append(f"arm {arm}: episode result ids differ from logical selection")

        for episode_id in episode_ids:
            instance = instance_by_episode[episode_id]
            epoch = epoch_by_episode[episode_id]
            episode = results_by_id.get(episode_id)
            if episode is None:
                task_passed[instance] = False
                continue
            arm_failures += [
                f"arm {arm}:{instance}: {failure}"
                for failure in l1.terminal_episode_failures(
                    episode.status,
                    episode.reward,
                    reward_mapper=reward_mapper,
                    outcome=episode.outcome,
                )
            ]
            if isinstance(episode.reward, float):
                expected_rewards[episode_id] = episode.reward
            per_episode[episode_id] = {
                "instance": instance,
                "epoch": epoch,
                "terminal_status": episode.status.value,
                "reward": episode.reward,
            }
            outcome = episode.outcome
            if outcome is None:
                arm_failures.append(f"arm {arm}:{instance}: terminal Episode carries no outcome")
                task_passed[instance] = False
            else:
                task_passed[instance] = task_passed.get(instance, True) and (
                    outcome.task_status is TaskStatus.PASS
                )
                if (
                    outcome.task_status is TaskStatus.PASS
                    and episode.status is not EpisodeStatus.COMPLETE
                ):
                    arm_failures.append(
                        f"arm {arm}:{instance}: pass outcome without complete status"
                    )
                if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR or episode.status in (
                    EpisodeStatus.INFRA_ERROR,
                    EpisodeStatus.BUDGET_EXHAUSTED,
                    EpisodeStatus.INVALID_LOG,
                    EpisodeStatus.INVALID_PLUGIN,
                    EpisodeStatus.CANCELLED,
                ):
                    arm_failures.append(
                        f"arm {arm}:{instance}: infra/budget/cancel/plugin/invalid outcomes "
                        "reject the pilot"
                    )

        # Per-arm aggregate metrics: exact suite aggregation over the outcomes.
        outcomes = [
            episode.outcome
            for episode in selected_results
            if episode.outcome is not None
            and (not logical or episode.episode_id in {row.selected_episode_id for row in logical})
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
                arm_failures.append(f"arm {arm}: aggregate metrics differ from the outcomes")
        elif len(summary.episode_results) == len(arm_episodes):
            arm_failures.append(f"arm {arm}: no Episode carries an outcome; metrics are vacuous")

        memory_report: dict[str, Any] = {"arm": arm}
        arm_report_digests: dict[str, str] = {}
        store_artifacts = FilesystemArtifactStore(Path(summary.artifact_path))
        store = SQLiteEventStore(Path(summary.store_path))
        try:
            report = validate_store(store)
            if not report.ok:
                arm_failures.append(f"arm {arm}: store replay validation failed: {report.issues}")
            projection = store.read_projection_snapshot()
            if logical:
                try:
                    policies = [
                        envelope.event.payload
                        for envelope in store.iter_events()
                        if envelope.event_type is EventType.EPISODE_RETRY_POLICY_BOUND
                    ]
                    if len(policies) != 1:
                        raise ValueError("retry run must bind exactly one Episode retry policy")
                    from memrl.experiment.retry import (
                        EpisodeRetryPolicy as BoundEpisodeRetryPolicy,
                    )

                    tracker = RetryTracker(
                        store,
                        arm_episodes,
                        BoundEpisodeRetryPolicy.model_validate_json(canonical_json(policies[0])),
                        lambda: datetime.now(timezone.utc),
                    )
                    if tracker.logical_results() != logical:
                        arm_failures.append(
                            f"arm {arm}: logical summary differs from canonical lineage"
                        )
                    for attempt in summary.episode_results:
                        if attempt.status is EpisodeStatus.INFRA_ERROR:
                            assert_no_learning(store, attempt.episode_id)
                except ValueError as exc:
                    arm_failures.append(f"arm {arm}: invalid infra retry lineage: {exc}")
            seed_envelopes = [
                envelope
                for envelope in store.iter_events()
                if envelope.event_type is EventType.MEMORY_BANK_SEEDED
            ]
            if summary.memory_seed is None:
                if seed_envelopes:
                    arm_failures.append(f"arm {arm}: undeclared Memory seed event")
                seeded_ids: set[str] = set()
                seeded_utilities: dict[str, tuple[float, int]] = {}
            else:
                if len(seed_envelopes) != 1:
                    arm_failures.append(f"arm {arm}: expected exactly one Memory seed event")
                    seeded_ids = set()
                    seeded_utilities = {}
                else:
                    seed_payload = seed_envelopes[0].event.payload
                    recorded_seed_hash = summary.memory_seed.get("source_checkpoint_manifest_hash")
                    if seed_payload.get("source_checkpoint_manifest_hash") != recorded_seed_hash:
                        arm_failures.append(f"arm {arm}: Memory seed manifest binding differs")
                    seeded_ids = {
                        str(entry.get("memory_id"))
                        for entry in seed_payload.get("entries", [])
                        if isinstance(entry, dict)
                    }
                    seeded_utilities = {
                        str(item.get("memory_id")): (
                            float(item.get("value", Q_INIT)),
                            int(item.get("visits", 0)),
                        )
                        for item in seed_payload.get("utilities", [])
                        if isinstance(item, dict)
                    }
            bindings = [
                e.event.payload.get("execution", {})
                for e in store.iter_events()
                if e.event_type in {EventType.CONFIG_RESOLVED, EventType.CONFIG_CONTINUED}
            ]
            checkpoint_policy = (
                bindings[-1].get("checkpoint_policy", "episode") if bindings else "episode"
            )
            expected_checkpoints = (
                len({s.epoch_index for s in arm_episodes})
                if checkpoint_policy == "epoch"
                else len(summary.episode_results)
            )
            if len(projection.checkpoints) != expected_checkpoints:
                arm_failures.append(
                    f"arm {arm}: expected exactly {expected_checkpoints} checkpoints"
                )
            for checkpoint in projection.checkpoints.values():
                if not verify_export_checksums(checkpoint.export_path):
                    arm_failures.append(
                        f"arm {arm}: checkpoint export checksum verification failed"
                    )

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
                    arm_failures.append(
                        f"arm {arm}: artifact bytes differ from committed ref: {digest[:12]}"
                    )
                schema_counts[ref.artifact_schema] = schema_counts.get(ref.artifact_schema, 0) + 1
            required = dict(p5.REQUIRED_TASK_SCHEMAS)
            if not require_npu_raws:
                required.pop("cann_npu_preflight_json/v1")
                required.pop("cann_npu_postflight_json/v1")
            for schema, minimum in {**required, **p5.REQUIRED_ENGINE_SCHEMAS}.items():
                if schema_counts.get(schema, 0) < minimum:
                    arm_failures.append(f"arm {arm}: required artifact schema missing: {schema}")

            for schema in p5.TAR_SCHEMAS:
                for digest in sorted(referenced):
                    ref = store.get_artifact_ref(digest)
                    if ref is not None and ref.artifact_schema == schema:
                        arm_failures += [
                            f"arm {arm}: {failure}"
                            for failure in p5._tar_member_failures(
                                store_artifacts.get(digest), schema
                            )
                        ]

            # Per-Episode store, evaluator-report and wire verification.
            envelopes_by_episode: dict[str, list[Any]] = {}
            first_request_system: dict[str, str | None] = {}
            for episode_id in episode_ids:
                instance = instance_by_episode[episode_id]
                epoch = epoch_by_episode[episode_id]
                label = f"arm {arm}:epoch {epoch}:{instance}"
                episode = results_by_id.get(episode_id)
                outcome = episode.outcome if episode is not None else None
                envelopes = list(store.iter_episode_events(episode_id))
                envelopes_by_episode[episode_id] = envelopes
                by_type: dict[EventType, list[Any]] = {}
                for envelope in envelopes:
                    by_type.setdefault(envelope.event_type, []).append(envelope.event)

                completeness = by_type.get(EventType.LOG_COMPLETENESS_VALIDATED, [])
                if len(completeness) != 1 or completeness[0].payload.get("ok") is not True:
                    arm_failures.append(
                        f"{label}: expected exactly one LOG_COMPLETENESS_VALIDATED(ok=true)"
                    )
                if (
                    len(by_type.get(EventType.EVALUATION_STARTED, [])) != 1
                    or len(by_type.get(EventType.EVALUATION_COMPLETED, [])) != 1
                ):
                    arm_failures.append(
                        f"{label}: expected exactly one evaluation start and completion"
                    )

                # Exactly one evaluator report per task, unique within the arm
                # Run, matching the cases.yaml count/outcome.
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
                    arm_failures.append(
                        f"{label}: expected exactly one canonical evaluator report artifact"
                    )
                else:
                    # Content-identical reports across arms are legitimate (the
                    # CAS is content-addressed per Run); within one arm Run the
                    # per-Episode reports must still be unique artifacts.
                    arm_report_digests[episode_id] = reports[0]
                    if outcome is not None:
                        expected_cases = public_case_counts.get(instance)
                        if expected_cases is None:
                            arm_failures.append(f"{label}: no public cases.yaml count was bound")
                        else:
                            try:
                                parsed = json.loads(store_artifacts.get(reports[0]).decode())
                                arm_failures += [
                                    f"{label}: {failure}"
                                    for failure in l1.verify_evaluator_report(
                                        parsed,
                                        outcome,
                                        expected_cases=expected_cases,
                                        instance_id=instance,
                                    )
                                ]
                            except (ValueError, UnicodeDecodeError):
                                arm_failures.append(
                                    f"{label}: canonical evaluator report is not decodable"
                                )

                # Runtime/wire verification over the recorded trajectory.
                trajectory = trajectories.get(episode_id)
                if trajectory is None:
                    arm_failures.append(f"{label}: no recorded Runtime trajectory")
                    continue
                wire_trajectory = trajectory
                first_request_system[episode_id] = None
                request_artifacts = [
                    event
                    for event in by_type.get(EventType.AGENT_REQUEST_RAW, [])
                    if event.payload.get("purpose") in {"assembled_request", "resume_request"}
                ]
                zero_turn_preterminated = bool(by_type.get(EventType.AGENT_PRETERMINATED)) and any(
                    event.payload.get("num_turns") == 0
                    for event in by_type.get(EventType.AGENT_FINISHED, [])
                )
                request, wire_trajectory, window_failure = active_wire_window(
                    trajectory,
                    request_artifacts,
                    store_artifacts.get,
                    zero_turn_preterminated=zero_turn_preterminated,
                )
                if window_failure is not None:
                    arm_failures.append(f"{label}: {window_failure}")
                if request is not None:
                    first_request_system[episode_id] = _first_request_system_text(wire_trajectory)
                    if resource_ref is not None and request.resource_refs.count(resource_ref) != 1:
                        arm_failures.append(
                            f"{label}: assembled request does not bind the exact Pi resource ref"
                        )
                    arm_failures += [
                        f"{label}: {failure}"
                        for failure in p5.verify_wire(
                            wire_trajectory, profile, request, max_tokens=max_tokens
                        )
                    ]
                    if resource_ref is not None and request.memory_context is not None:
                        arm_failures += [
                            f"{label}: {failure}"
                            for failure in verify_cannbot_memory_visibility(
                                wire_trajectory, request.memory_context, resource_runtime
                            )
                        ]
                if resource_system_markers:
                    system_text = first_request_system[episode_id] or ""
                    for marker in resource_system_markers:
                        if marker not in system_text:
                            arm_failures.append(
                                f"{label}: first provider system prompt lacks Pi resource "
                                f"marker {marker!r}"
                            )
                tool_failures = (
                    verify_cannbot_first_request_tools(
                        wire_trajectory, expected_specs, resource_runtime
                    )
                    if resource_ref is not None
                    else p5.verify_first_request_tools(wire_trajectory, expected_specs)
                )
                arm_failures += [f"{label}: {failure}" for failure in tool_failures]
                arm_failures += [
                    f"{label}: {failure}" for failure in p5.verify_tool_identity(wire_trajectory)
                ]
                build_succeeded[instance] = build_succeeded.get(instance, True) and (
                    l1.episode_build_succeeded(trajectory)
                )
                if first_body_forbidden:
                    raw_requests = [
                        event for event in trajectory if event.kind.value == "provider_raw_request"
                    ]
                    if not raw_requests:
                        arm_failures.append(f"{label}: no provider raw request recorded")
                    else:
                        try:
                            raw = json.dumps(p3.raw_json(raw_requests[0]), sort_keys=True).encode(
                                "utf-8"
                            )
                            if any(form and form in raw for form in first_body_forbidden):
                                arm_failures.append(
                                    f"{label}: credential/canary/private-path material in the "
                                    "first request"
                                )
                        except (ValueError, json.JSONDecodeError):
                            arm_failures.append(f"{label}: first raw request is not decodable JSON")

            # Per-arm memory invariants across the Run.
            memory_failures, memory_report = verify_arm_memory_invariants(
                arm=arm,
                episode_ids=(
                    sorted(episode_ids, key=lambda eid: projection.episodes[eid].closed_seq or 0)
                    if logical
                    else episode_ids
                ),
                instance_by_episode=instance_by_episode,
                envelopes_by_episode=envelopes_by_episode,
                artifacts=store_artifacts,
                first_request_system=first_request_system,
                expected_rewards=expected_rewards,
                public_case_counts=public_case_counts,
                profile_family=profile_family,
                initial_memory_ids=seeded_ids,
                initial_utilities=seeded_utilities,
            )
            arm_failures += memory_failures

            # Store-projection cross-checks per arm.
            if arm == "A":
                if projection.memory_entries or projection.utilities:
                    arm_failures.append("arm A: store contains memory entries or utilities")
            else:
                expected_memory_count = len(seeded_ids) + len(arm_episodes)
                if len(projection.memory_entries) != expected_memory_count:
                    arm_failures.append(
                        f"arm {arm}: store projection must contain exactly "
                        f"{expected_memory_count} memory entries (seed plus one per Episode), "
                        f"got {len(projection.memory_entries)}"
                    )
                if arm == "B":
                    if projection.utilities:
                        arm_failures.append("arm B: store contains utility estimates (C-only)")
                else:
                    # Cross-check the projection against the exact Q replay
                    # computed by the per-Episode invariant verification.
                    q_report = memory_report.get("q_final") or {}
                    if len(projection.utilities) != len(q_report):
                        arm_failures.append(
                            f"arm C: store projection must contain exactly {len(q_report)} "
                            f"utility estimates, got {len(projection.utilities)}"
                        )
                    else:
                        projected = {
                            str(estimate.memory_id): estimate
                            for estimate in projection.utilities.values()
                        }
                        for memory_id, estimate in projected.items():
                            expected = q_report.get(memory_id)
                            if expected is None:
                                arm_failures.append(
                                    f"arm C: projected utility for unknown memory {memory_id}"
                                )
                                continue
                            if (
                                estimate.value != expected["value"]
                                or estimate.visits != expected["visits"]
                            ):
                                arm_failures.append(
                                    f"arm C: projected utility for {memory_id} "
                                    f"(value={estimate.value}, visits={estimate.visits}) "
                                    f"differs from the replayed "
                                    f"(value={expected['value']}, visits={expected['visits']})"
                                )
        finally:
            store.close()

        failures += arm_failures
        digest_instances: dict[str, set[str]] = {}
        for episode_id, digest in arm_report_digests.items():
            digest_instances.setdefault(digest, set()).add(instance_by_episode[episode_id])
        if any(len(report_instances) > 1 for report_instances in digest_instances.values()):
            failures.append(
                f"arm {arm}: one evaluator report is reused across different Task instances"
            )
        arms_report[arm] = {
            "profile_id": arm_profile_ids(profile_family)[arm],
            "episodes": len(arm_episodes),
            "attempts": len(summary.episode_results),
            "infra_attempts": sum(
                e.status is EpisodeStatus.INFRA_ERROR for e in summary.episode_results
            ),
            "logical_task_results": [row.model_dump(mode="json") for row in logical],
            "attempt_results": [e.model_dump(mode="json") for e in summary.episode_results],
            "task_passed": task_passed,
            "build_succeeded": build_succeeded,
            "per_episode": per_episode,
            "aggregate_metrics": {key: metrics.get(key) for key in sorted(metrics)},
            "memory": memory_report,
            "failures": arm_failures,
        }

    return {
        "mechanism_accepted": not failures,
        "report_label": report_label(epochs),
        "failures": failures,
        "arms": arms_report,
        "schedule": {
            "instances": list(instances),
            "arms": list(arms),
            "epochs": epochs,
            "replicates": PILOT_REPLICATES,
            "mode": ScheduleMode.INTERLEAVED.value,
            "concurrency": {
                "max_active_runs": 1,
                "episode_batch_size": episode_batch_size,
                "episode_scheduling": episode_scheduling,
            },
            "interleave": interleave,
            "episodes": len(schedule),
        },
        "embedder": dict(embedder_metadata),
        "memory_former_component_id": FORMER_COMPONENT_ID,
        "memory_profile_family": profile_family,
        "frozen_memory_leaves": frozen_memory_leaves(profile_family),
        "allowed_arm_differences": list(ALLOWED_ARM_DIFFERENCES),
        "public_case_counts": dict(public_case_counts),
        "predicates": {
            "episodes": len(schedule),
            "arms": (
                f"one Run per selected arm {'/'.join(arms)}, replicate 0, epochs 0..{epochs - 1}"
            ),
            "terminal": "all complete(+1) or effective_failure(-1)",
            "store_replay": "validated per arm",
            "checkpoints": "one per Episode per arm",
            "evaluation": "exactly one per Episode",
            "evaluator_reports": (
                "exactly one per Episode; identical CAS content allowed only for repeated "
                "epochs of the same Task"
            ),
            "memory_former": FORMER_COMPONENT_ID,
            "arm_a_memory": "empty",
            "arm_b_memory": "capsule commits and >=1 injection; no credit/Q anywhere",
            "arm_c_memory": (
                "capsule commits and >=1 injection; uniform credits over injected IDs; "
                "exact Monte Carlo Q updates replayed from q_init=0.5 with alpha=0.1"
            ),
        },
        "cost_projection": {"zero_money_cost": True},
        "nonclaims": scope_nonclaims(epochs, len(arms))["nonclaims"],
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
    """One interleaved A/B/C schedule through the selected registered Runtime."""
    resolved, resolved_evidence = resolved_experiment(args, preflight)
    p3.write_json(evidence_dir / "resolved-config.json", resolved_evidence)
    p3.write_json(
        evidence_dir / "resolved-model-profile.json", preflight.profile.model_dump(mode="json")
    )
    recorders: dict[str, p5.RecordingRuntime] = {}
    reflection_recorders: dict[str, p5.RecordingRuntime] = {}
    recorder_lock = threading.Lock()
    memory_seed_config = getattr(args, "memory_seed_config", None)
    continuation = getattr(args, "resume_continuation", None)
    continuation_id = None if continuation is None else str(continuation["continuation_id"])

    def agent_dir_for(prefix: str, episode_id: object) -> Path:
        suffix = "" if continuation_id is None else f"-continuation-{continuation_id}"
        return workspace_root / f".{prefix}-{episode_id}{suffix}"

    def runtime_factory(scheduled: Any, _instance: Any) -> p5.RecordingRuntime:
        agent_dir = agent_dir_for("cann-abc-agent", scheduled.episode_id)
        if agent_dir.exists() and not getattr(args, "resume", False):
            raise ValueError("agent dir preexists; failing closed")
        if not agent_dir.exists():
            agent_dir.mkdir(mode=0o700)
        with recorder_lock:
            agent_dirs.append(agent_dir)
        runtime = PiSdkAgentRuntime(
            PiSdkRuntimeConfig(
                worker_command=[
                    (
                        "node"
                        if args.cann_host_profile.spec.worker_node_binary is None
                        else str(args.cann_host_profile.spec.worker_node_binary)
                    ),
                    str(args.worker.resolve()),
                ],
                agent_dir=agent_dir,
                cwd=_ROOT,
                system_instruction=system_instruction_of(args),
                openai_profile=preflight.profile,
                pause_file=getattr(args, "pause_file", None),
                resource_bundle=args.pi_resource_bundle_config,
                worker_environment=getattr(args, "pi_worker_environment", None),
            ),
            credential_broker=CredentialBroker(args.credential_source_dir),
        )
        manifest = runtime.manifest
        if manifest.plugin_id != RUNTIME_PLUGIN_ID or manifest.version != RUNTIME_VERSION:
            raise ValueError("runtime manifest does not match the resolved plugin identity")
        recorder = p5.RecordingRuntime(runtime)
        with recorder_lock:
            recorders[str(scheduled.episode_id)] = recorder
        return recorder

    def reflection_runtime_factory(scheduled: Any, _instance: Any) -> p5.RecordingRuntime:
        agent_dir = agent_dir_for("cann-abc-reflection-agent", scheduled.episode_id)
        if agent_dir.exists() and not getattr(args, "resume", False):
            raise ValueError("reflection agent dir preexists; failing closed")
        if not agent_dir.exists():
            agent_dir.mkdir(mode=0o700)
        with recorder_lock:
            agent_dirs.append(agent_dir)
        runtime = PiSdkAgentRuntime(
            PiSdkRuntimeConfig(
                worker_command=[
                    (
                        "node"
                        if args.cann_host_profile.spec.worker_node_binary is None
                        else str(args.cann_host_profile.spec.worker_node_binary)
                    ),
                    str(args.worker.resolve()),
                ],
                agent_dir=agent_dir,
                cwd=_ROOT,
                system_instruction=REFLECTION_RUNTIME_INSTRUCTION,
                openai_profile=preflight.profile,
                worker_environment=getattr(args, "pi_worker_environment", None),
            ),
            credential_broker=CredentialBroker(args.credential_source_dir),
        )
        recorder = p5.RecordingRuntime(runtime)
        with recorder_lock:
            reflection_recorders[str(scheduled.episode_id)] = recorder
        return recorder

    runner = ExperimentRunner(
        ExperimentDeps(
            root=evidence_dir / "engine",
            embedder_factory=lambda run: OpenAiEmbeddingProvider.from_resolved_deployment(
                args.embedding_deployment,
                credential_broker=CredentialBroker(args.credential_source_dir),
                transport=host_openai_transport(args),
            ),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
            reflection_runtime_factory=reflection_runtime_factory,
            reward_mapper=reward_mapper_of(args),
            concurrency=experiment_concurrency(args),
            checkpoint_policy=checkpoint_policy_of(args),
            episode_retry=episode_retry_policy(args),
            stop_after_perfect_epoch=getattr(args, "stop_after_perfect_epoch", False),
            should_pause=lambda: bool(
                getattr(args, "pause_file", None) and Path(args.pause_file).exists()
            ),
            memory_seed_factory=(
                None if memory_seed_config is None else lambda _arm, _run: memory_seed_config
            ),
            run_continuation=(
                None
                if getattr(args, "resume_continuation", None) is None
                else RunContinuation.model_validate(args.resume_continuation)
            ),
        ),
        resolved=resolved,
        suite=preflight.suite,
        snapshot_config=preflight.config.model_dump(mode="json"),
    )
    expected_episode_count = len(args.arms) * len(args.instances) * args.epochs
    if len(runner.schedule) != expected_episode_count:
        raise CANNBenchTaskError(
            f"pilot schedule must contain exactly {expected_episode_count} Episodes"
        )

    trajectories: dict[str, list[RuntimeEvent]] = {}

    def persist_episode(scheduled: Any, _result: Any) -> None:
        recorder = recorders.get(str(scheduled.episode_id))
        if recorder is None:
            # Replayed terminal Episode from an earlier process: no Runtime
            # recorder exists in this one.  Register its durable transcript,
            # which may be absent when the Episode closed mechanism-invalid
            # (invalid_log) or the earlier process was killed between the
            # store close and the transcript persist.  The Event Store
            # remains the canonical record of why the Episode closed.
            l1.persist_episode_trajectory_once(
                evidence_dir=evidence_dir,
                scheduled=scheduled,
                events=[],
                secret=secret,
                trajectories=trajectories,
            )
            return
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
        for episode in runner.attempt_schedule:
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
    expected_episode_ids = {episode.episode_id for episode in runner.attempt_schedule}
    if not expected_episode_ids <= set(recorders) | set(trajectories):
        raise CANNBenchTaskError("expected a Runtime or a persisted trajectory for every Episode")
    if not expected_episode_ids <= set(reflection_recorders) | set(trajectories):
        raise CANNBenchTaskError(
            "expected a reflection Runtime or a persisted trajectory for every Episode"
        )
    p3.write_json(evidence_dir / "result.json", result.model_dump(mode="json"))
    schedule_evidence = [
        {
            "episode_id": episode.episode_id,
            "run_id": episode.run_id,
            "arm_id": episode.arm_id,
            "replicate_index": episode.replicate_index,
            "epoch_index": episode.epoch_index,
            "episode_index": episode.episode_index,
            "instance_id": episode.instance_id,
            "seed": episode.seed,
        }
        for episode in runner.schedule
    ]
    p3.write_json(evidence_dir / "schedule.json", schedule_evidence)
    p3.write_json(
        evidence_dir / "attempt_schedule.json",
        [s.model_dump(mode="json") for s in runner.attempt_schedule],
    )
    expected_episode_ids = {episode.episode_id for episode in runner.attempt_schedule}
    if set(trajectories) != expected_episode_ids:
        raise CANNBenchTaskError("terminal Episodes were not durably persisted exactly once")
    return {
        "result": result,
        "schedule": runner.schedule,
        "trajectories": trajectories,
        "executed_epochs": max(s.epoch_index for s in runner.schedule) + 1,
    }


def dry_run_plan(args: argparse.Namespace, preflight: Any) -> dict[str, Any]:
    scope = "L1" if all("__" not in instance for instance in args.instances) else "CANN Task"
    pi_resource_bundle = getattr(args, "pi_resource_bundle_config", None)
    concurrency = concurrency_provenance(args)
    schedule = (
        f"{len(args.instances)} {scope} instances x arms {'/'.join(args.arms)} x "
        f"epochs {args.epochs} x "
        f"replicate 1 (interleaved schedule; shared-Bank "
        f"{concurrency['episode_scheduling']} window of "
        f"{concurrency['episode_batch_size']}; exactly "
        f"{len(args.arms) * len(args.instances) * args.epochs} Episodes in "
        f"{len(args.arms)} Runs)"
    )
    memory_invariants = {
        "arm_a": ("memory context empty every Episode; no commits/credits/Q; projection empty"),
        "arm_b": (
            "per-Episode candidates/selection/injection invariants when candidates exist; "
            "exactly one capsule commit per Episode; no credit and no Q updates anywhere; "
            "at least one injection across the Run"
        ),
        "arm_c": (
            "arm-B invariants plus uniform credits over exactly the injected IDs and exact "
            f"Monte Carlo Q updates replayed from q_init={Q_INIT} with "
            f"alpha={MONTE_CARLO_ALPHA} and the terminal reward; no self-credit; own "
            "memory committed only after its injection; at least one injection across the Run"
        ),
    }
    profile_family = selected_memory_profile_family(args)
    profile_ids = arm_profile_ids(profile_family)
    return {
        "mode": "dry-run",
        "network": "not-opened",
        "worker": "not-launched",
        "credential_bytes": "not-read",
        "sandbox": "not-launched",
        "evaluator": "not-launched",
        "npu": "not-touched",
        "phases": [
            "models-preflight",
            "embedding-preflight",
            "experiment-runner",
            "acceptance",
            "scan",
            "seal",
        ],
        "report_label": report_label(args.epochs),
        "memory_profile_family": profile_family,
        "arms": {arm: profile_ids[arm] for arm in args.arms},
        "arm_overlays": {
            arm: arm_overlay(arm, profile_family, shaped_credit=shaped_reward_enabled(args))
            for arm in args.arms
        },
        "allowed_arm_differences": list(ALLOWED_ARM_DIFFERENCES),
        "memory_former_component_id": FORMER_COMPONENT_ID,
        "reward_mapper": reward_mapper_of(args).component_id,
        "frozen_memory_leaves": frozen_memory_leaves(profile_family),
        "monte_carlo_alpha": MONTE_CARLO_ALPHA,
        "q_init": Q_INIT,
        "epochs": args.epochs,
        "replicates": PILOT_REPLICATES,
        "schedule_mode": ScheduleMode.INTERLEAVED.value,
        "concurrency": concurrency,
        "checkpoint_policy": checkpoint_policy_of(args),
        "cann_host_profile": preflight.provenance.get("cann_host_profile"),
        "evaluator_device_pool": evaluator_device_pool(args),
        "evaluator_device_assignment": assignment_marker(evaluator_assignment_policy(args)),
        "instances": list(args.instances),
        "snapshot_instances": list(getattr(args, "snapshot_instances", L1_INSTANCES)),
        **instance_groups.group_provenance(getattr(args, "instance_group", None)),
        "tools": [spec["name"] for spec in preflight.tool_specs],
        "tool_specs_sha256": p5.tool_specs_sha256(preflight.tool_specs),
        "request": {
            "seed": args.seed,
            "per_response_max_tokens": args.max_tokens,
            "temperature": 0.0,
            "thinking_enabled": args.thinking,
            "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
            "profile_sha256": profile_sha256(preflight.profile),
            "system_instruction_sha256": p3.sha256(system_instruction_of(args).encode("utf-8")),
        },
        "engine_budget": l1.selected_budget_values(args),
        "budget_declaration": l1.selected_budget_declaration(args),
        "task_limits": {
            "build_timeout_seconds": preflight.config.build_timeout_seconds,
            "evaluation_timeout_seconds": preflight.config.evaluation_timeout_seconds,
            "evaluator_operator_timeout_seconds": (
                preflight.config.evaluator_operator_timeout_seconds
            ),
            "evidence_file_limit": 5000,
            "max_read_bytes": 500_000,
            "max_write_bytes": 1_500_000,
            "max_agent_output_chars": 12_000,
            "max_correctness_calls": preflight.config.max_correctness_calls,
            "max_performance_calls": preflight.config.max_performance_calls,
            "max_build_calls": preflight.config.max_build_calls,
            "max_correctness_no_improvement": (preflight.config.max_correctness_no_improvement),
            "max_performance_no_improvement": (preflight.config.max_performance_no_improvement),
            "performance_objective": preflight.config.performance_objective,
            "progress_policy": "hash-snapshotted-correctness-performance-streak/v2",
            "candidate_write_policy": candidate_write_policy(preflight.config),
            "terminal_runtime_red_line_audit": bool(
                preflight.config.terminal_runtime_audit_command
            ),
        },
        "schedule": schedule,
        "evaluator_invocation": (
            "exactly once per Episode via environment.evaluate "
            f"({len(args.arms) * len(args.instances) * args.epochs} total)"
            + (
                "; plus one System-only terminal performance/Profiler anti-hack pass "
                "for each non-infrastructure submitted candidate"
                if preflight.config.terminal_runtime_audit_command
                and not preflight.config.performance_enabled
                else ""
            )
        ),
        "embedder": dict(preflight.provenance["embedder"]),
        "memory_invariants": {
            **{f"arm_{arm.lower()}": memory_invariants[f"arm_{arm.lower()}"] for arm in args.arms},
            "zero_injection_episodes": (
                "Episodes with an empty candidate pool (early schedule positions) inject "
                "nothing and are not rejected; invariants are verified whenever candidates or "
                "injections exist"
            ),
        },
        "public_case_counts": dict(preflight.public_case_counts),
        "pi_resource_bundle": (
            None
            if pi_resource_bundle is None
            else {
                "profile_id": pi_resource_bundle.profile_id,
                "resource_ref": pi_resource_bundle.resource_ref,
                "tree_sha256": pi_resource_bundle.tree_sha256,
            }
        ),
        "memory_seed": getattr(args, "memory_seed_provenance", None),
        "snapshot_hash": preflight.snapshot_hash,
        "expected_snapshot_hash": preflight.provenance["expected_snapshot_hash"],
        "task_reference_policy": l1.TASK_REFERENCE_POLICY,
        "nonclaims": scope_nonclaims(
            args.epochs, len(args.arms), getattr(args, "cann_host_profile", None)
        )["nonclaims"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CANN A/B/C one-replicate bounded-epoch mechanism pilot harness"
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
    parser.add_argument(
        "--cann-host-profile-registry",
        type=Path,
        default=DEFAULT_HOST_PROFILE_REGISTRY,
    )
    parser.add_argument("--cann-host-profile-id", default=DEFAULT_HOST_PROFILE_ID)
    p3.add_deployment_arguments(parser)
    p3.add_compaction_arguments(parser)
    parser.add_argument(
        "--embedding-deployment-id",
        default=DEFAULT_EMBEDDING_DEPLOYMENT_ID,
        help="exact Registry ID for the neural Embedding Provider (no fallback)",
    )
    parser.add_argument(
        "--memory-profile-family",
        choices=MEMORY_PROFILE_FAMILIES,
        default=MEMORY_PROFILE_FAMILY_V1,
        help=(
            "versioned retrieval/Profile family; default v1 preserves historical runs, "
            "group-aware-v2 ranks task-instance groups before item-level selection"
        ),
    )
    parser.add_argument(
        "--reward-mapper",
        choices=(REWARD_MAPPER_V1, REWARD_MAPPER_V2),
        default=REWARD_MAPPER_V1,
        help=(
            "terminal reward mapping; terminal_reward_v2 maps the official CANN "
            "operator_score (Eq.4) into [-1, +1] and switches the Arm C credit leaf "
            "to shaped_injected_credit_v1 so both use the same mapping; default "
            "terminal_reward_v1 preserves historical binary +/-1 runs"
        ),
    )
    parser.add_argument("--budget-profile", default=l1.DEFAULT_BUDGET_PROFILE_ID)
    parser.add_argument(
        "--max-correctness-calls",
        type=p3.positive_int_or_unlimited,
        default=None,
        help=(
            "optional positive per-Episode valid correctness-candidate ceiling; "
            "omitted or 'unlimited' leaves stopping to the Task request, which "
            "recommends eight candidates as a maximum rather than a quota"
        ),
    )
    parser.add_argument(
        "--max-performance-calls",
        type=p3.positive_int_or_unlimited,
        default=None,
        help=(
            "optional positive per-Episode valid performance-candidate ceiling; "
            "omitted or 'unlimited' leaves stopping to the Task request, which "
            "recommends three candidates as a maximum rather than a quota"
        ),
    )
    parser.add_argument(
        "--max-build-calls",
        type=p3.positive_int_or_unlimited,
        default=None,
        help=(
            "optional positive per-Episode build-attempt ceiling; every executed "
            "build consumes one slot including failed compiles, and once exhausted "
            "the last successfully built candidate is frozen; omitted or "
            "'unlimited' preserves the historical unlimited build behavior; "
            "single-shot profiles pass 1 here with correctness and performance "
            "ceilings also set to 1"
        ),
    )
    parser.add_argument(
        "--max-correctness-no-improvement",
        type=p3.positive_int_or_unlimited,
        default=None,
        help=(
            "advisory stagnation feedback after this many consecutive distinct, valid "
            "correctness candidates fail to increase passed cases, or 'unlimited'; "
            "does not terminate, restore, or freeze the candidate"
        ),
    )
    parser.add_argument(
        "--max-performance-no-improvement",
        type=p3.positive_int_or_unlimited,
        default=None,
        help=(
            "advisory stagnation feedback after this many consecutive distinct, valid, "
            "fully-correct candidates fail to improve the trusted official score, or "
            "'unlimited'; does not terminate, restore, or freeze the candidate"
        ),
    )
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--expected-snapshot-hash",
        help=(
            "optional externally pinned Task snapshot hash; the historical default "
            "snapshot keeps its built-in pin"
        ),
    )
    parser.add_argument(
        "--expected-cann-bench-commit",
        default=FROZEN_COMMIT,
        help=(
            "externally pinned CANNBench source commit recorded by FROZEN_COMMIT; "
            "defaults to the historical 04a1e8a snapshot"
        ),
    )
    parser.add_argument(
        "--static-knowledge-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--static-knowledge-profile",
        type=Path,
        help=(
            "optional independent filesystem Static Knowledge profile; when set, its "
            "content_root replaces --static-knowledge-root and its exact hash is pinned"
        ),
    )
    parser.add_argument("--sandbox-build", type=Path)
    parser.add_argument("--evaluator-launcher", type=Path)
    parser.add_argument(
        "--evaluator-assignment-policy",
        choices=("episode_idle_preferred_v2", "global_pool_v1"),
        default="episode_idle_preferred_v2",
        help=(
            "episode_idle_preferred_v2 binds one NPU per Episode at creation; "
            "global_pool_v1 sends every evaluation request to the shared "
            "global-pool queue with the eligible device pool and switches the "
            "default evaluator launcher to run-evaluator-pool.sh"
        ),
    )
    device_group = parser.add_mutually_exclusive_group(required=True)
    device_group.add_argument(
        "--device-id",
        help=(
            "NPU device id pinned for this run, or 'auto' to pick the pool "
            "device with the fewest active evaluator jobs at launch time"
        ),
    )
    device_group.add_argument(
        "--device-pool",
        type=parse_device_pool,
        help=(
            "ordered comma-separated NPU ids; rolling admission prefers an idle "
            "device and otherwise keeps episode_index modulo pool size"
            "for example 0,1,2,3,4,5,6,7"
        ),
    )
    parser.add_argument(
        "--instances",
        default=None,
        help="comma-separated ordered subset of the snapshot Task catalog",
    )
    parser.add_argument(
        "--instance-group",
        default=None,
        help=(
            "named Task group from plugins/task-cann-bench/cann_instance_groups.py; "
            "expands to its pinned ordered instance selection "
            "(mutually exclusive with --instances)"
        ),
    )
    parser.add_argument(
        "--red-line-enforcement",
        choices=("observe_only_v1", "fail_closed_v2"),
        default="observe_only_v1",
        help=(
            "anti-hack red-line mode passed to the Task config: observe keeps "
            "the historical feedback-only contract; fail_closed_v2 additionally "
            "gates run_build/submit on error-grade findings and overrides the "
            "final evaluation classification to RED_LINE_VIOLATION"
        ),
    )
    parser.add_argument(
        "--arms",
        default=",".join(ARMS),
        help=(
            "ordered subset of pilot arms to schedule (canonical A,B,C order, "
            "distinct, non-empty); isolated arm shards run their own memory "
            "invariants and never require absent arms"
        ),
    )
    parser.add_argument("--epochs", type=int, default=PILOT_EPOCHS)
    parser.add_argument(
        "--correctness-only",
        action="store_true",
        help="disable interactive and final performance evaluation",
    )
    parser.add_argument(
        "--terminal-runtime-red-line-audit",
        action="store_true",
        help=(
            "audit the final submitted hash using performance/Profiler evidence; "
            "reuse final performance evaluation, or add one pass in correctness-only mode"
        ),
    )
    parser.add_argument(
        "--terminal-runtime-red-line-audit-start-epoch",
        type=int,
        default=0,
        help=(
            "zero-based internal Epoch where the terminal runtime audit begins; "
            "use 1 to preserve a completed logical Epoch 1 during continuation"
        ),
    )
    parser.add_argument(
        "--stop-after-perfect-epoch",
        action="store_true",
        help="stop this run after a complete Epoch passes every correctness case",
    )
    parser.add_argument("--replicates", type=int, default=PILOT_REPLICATES)
    parser.add_argument(
        "--episode-batch-size",
        type=positive_int,
        default=1,
        help=(
            "concurrent Episodes per arm x replicate shared Memory Bank; "
            "every positive integer is accepted and the per-device queue "
            "serializes excess work safely"
        ),
    )
    parser.add_argument(
        "--episode-scheduling",
        choices=("synchronous", "rolling"),
        default="rolling",
        help=(
            "shared-Bank Episode admission policy; rolling writes Memory/Q in "
            "finish order and immediately admits the next remaining Episode"
        ),
    )
    parser.add_argument(
        "--checkpoint-policy",
        choices=("episode", "epoch"),
        default="episode",
        help=(
            "Engine checkpoint export policy; the default preserves the "
            "historical per-Episode exports and their resume contracts, while "
            "'epoch' exports one full checkpoint only after every Episode of "
            "a Run x Epoch is terminal (accepted decision 2026-08-15)"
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
        "--pi-resource-bundle",
        type=Path,
        help=(
            "verified materialized CANNBot/Pi resource bundle; omit for the "
            "historical Skill-off control"
        ),
    )
    parser.add_argument(
        "--memory-seed-checkpoint",
        type=Path,
        help="checksum-verified checkpoint used to initialize one recovery Arm B/C bank",
    )
    parser.add_argument(
        "--memory-seed-artifacts",
        type=Path,
        help="source CAS artifact root paired with --memory-seed-checkpoint",
    )
    parser.add_argument(
        "--expected-memory-seed-manifest-hash",
        help="externally pinned sha256 of the source checkpoint manifest.json",
    )
    parser.add_argument(
        "--memory-rebase-delta",
        action="append",
        nargs=7,
        metavar=(
            "CHECKPOINT",
            "ARTIFACTS",
            "MANIFEST_SHA256",
            "EVIDENCE_ROOT",
            "EVIDENCE_LEDGER_SHA256",
            "ATTESTATION_JSON",
            "ATTESTATION_SHA256",
        ),
        help=(
            "ordered Arm-C recovery overlay with immutable evidence and acceptance "
            "attestation; repeat once per delta after the latest formal checkpoint seed"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-evidence-scan",
        action="store_true",
        help=(
            "skip the recursive evidence/workspace secret scan (observe-only audit "
            "step); intended for iterative experiments where the scan cost "
            "dominates. The skip itself is recorded in scans.json and summary.json"
        ),
    )
    parser.add_argument(
        "--resume-continuation-manifest",
        type=Path,
        help=(
            "explicit code-upgrade continuation attestation; valid only with --resume "
            "and only for the approved Worker/harness/progress-policy provenance leaves"
        ),
    )
    parser.add_argument(
        "--recover-cancelled-episode-ids",
        type=parse_cancelled_episode_ids,
        default=(),
        help=(
            "owner-attested comma-separated exact Episode IDs; only listed CANCELLED "
            "attempts in the current epoch may receive immutable resume children"
        ),
    )
    parser.add_argument(
        "--pause-file",
        type=Path,
        help="operator marker; PI pauses after a completed provider turn before the next one",
    )
    args = parser.parse_args(argv)
    try:
        resolve_host_profile_arguments(args)
    except CANNHostProfileError as exc:
        raise SystemExit(str(exc)) from exc
    if (
        args.evaluator_assignment_policy == "global_pool_v1"
        and args.evaluator_launcher == EVALUATOR_SCRIPT
    ):
        # The default launcher is the per-NPU v4 contract; the global pool
        # needs its side-by-side pool launcher, which takes the eligible
        # device pool instead of one fixed device id.
        args.evaluator_launcher = EVALUATOR_POOL_SCRIPT
    if args.device_pool is not None:
        args.evaluator_device_pool = list(args.device_pool)
        args.device_id = args.evaluator_device_pool[0]
        args.device_id_selection = "explicit_pool"
    else:
        args.device_id_selection = "auto" if args.device_id == l1.DEVICE_AUTO else "manual"
        args.device_id = l1.resolve_device_id(args.device_id)
        args.evaluator_device_pool = [args.device_id]
    args.device_occupancy_notes = [
        note
        for device_id in args.evaluator_device_pool
        for note in l1.device_occupancy_notes(device_id)
    ]
    for note in args.device_occupancy_notes:
        print(f"[WARN] {note}", file=sys.stderr)
    p3.resolve_deployment_arguments(args)
    args.embedding_deployment = resolve_embedding_deployment(
        args.loaded_resource_registry,
        args.embedding_deployment_id,
    )
    l1.resolve_budget_arguments(args)
    args.thinking = args.thinking == "on"
    try:
        args.pi_resource_bundle_config = resolve_pi_resource_bundle(args.pi_resource_bundle)
        args.pi_resource_runtime = (
            None
            if args.pi_resource_bundle is None
            else verify_pi_resource_bundle(args.pi_resource_bundle.resolve(strict=True)).runtime
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"invalid --pi-resource-bundle: {exc}") from exc
    if args.max_tokens <= 0:
        raise SystemExit("--max-tokens must be positive")
    if args.compaction_reserve_tokens <= 0 or args.compaction_keep_recent_tokens <= 0:
        raise SystemExit("compaction token settings must be positive")
    if args.epochs <= 0 or args.replicates != PILOT_REPLICATES:
        raise SystemExit("the A/B/C mechanism pilot requires positive --epochs and --replicates 1")
    if args.stop_after_perfect_epoch and (
        len(args.arms) != 1 or args.episode_batch_size <= 1 or args.checkpoint_policy != "epoch"
    ):
        raise SystemExit(
            "--stop-after-perfect-epoch requires one arm, batch > 1 and epoch checkpoints"
        )
    if args.correctness_only and shaped_reward_enabled(args):
        raise SystemExit(
            "--correctness-only retains binary terminal_reward_v1; "
            "performance score reward is unavailable"
        )
    if args.terminal_runtime_red_line_audit_start_epoch < 0:
        raise SystemExit("--terminal-runtime-red-line-audit-start-epoch must be non-negative")
    if args.terminal_runtime_red_line_audit and args.red_line_enforcement != "fail_closed_v2":
        raise SystemExit(
            "--terminal-runtime-red-line-audit requires --red-line-enforcement fail_closed_v2"
        )
    try:
        args.snapshot_instances = l1.snapshot_instance_ids(
            args.snapshot_root, legacy_instances=L1_INSTANCES
        )
        args.instances = resolve_cli_instances(
            args.instances, args.instance_group, tuple(args.snapshot_instances)
        )
    except (OSError, ValueError, json.JSONDecodeError, CANNBenchTaskError) as exc:
        raise SystemExit(str(exc)) from exc
    args.arms = parse_arms(args.arms)
    try:
        resolve_memory_seed(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid Memory seed: {exc}") from exc
    # CLI shape errors abort before any evidence exists; once the fresh evidence
    # root is created every later failure is scanned, sealed and exits nonzero.
    evidence = p3.outside_checkout(args.evidence_dir)
    workspace_root = p5.validate_workspace_root(
        p3.outside_checkout(args.workspace_root),
        pinned=args.cann_host_profile.spec.workspace_parent,
    )
    if args.dry_run and args.resume:
        raise SystemExit("--dry-run cannot resume an existing experiment")
    if args.resume_continuation_manifest is not None and not args.resume:
        raise SystemExit("--resume-continuation-manifest requires --resume")
    if args.recover_cancelled_episode_ids and (
        not args.resume or args.resume_continuation_manifest is None
    ):
        raise SystemExit(
            "--recover-cancelled-episode-ids requires --resume and --resume-continuation-manifest"
        )
    if args.resume:
        if not evidence.is_dir() or not workspace_root.is_dir():
            raise SystemExit("--resume requires existing evidence and workspace roots")
        if (evidence / "SHA256SUMS").exists() or (workspace_root / "SHA256SUMS").exists():
            raise SystemExit("--resume refuses sealed evidence or workspace roots")
        # A previous exit's finalization dropped the user-write bit over both
        # roots even when its SUMS seal was later archived away. Restore it
        # before any episode reuses its workspace: the engine writes as root
        # and never notices, but the capability-dropped build sandbox fails
        # every mkdir under a sealed submission tree.
        nonce = f"{os.getpid()}-{secrets.token_hex(6)}"
        try:
            writability = {
                "evidence": restore_root_writability(evidence, nonce=nonce),
                "workspace": restore_root_writability(workspace_root, nonce=nonce),
            }
        except OSError as exc:
            raise SystemExit(
                "--resume cannot restore evidence/workspace writability "
                f"({exc}); fix the mount or ownership and retry"
            ) from exc
        p3.write_json(evidence / "resume-writability.json", writability)
        print(f"[resume] root writability restored: {json.dumps(writability)}", flush=True)
    else:
        if evidence.exists() or workspace_root.exists():
            raise SystemExit("evidence/workspace roots must be fresh and absent")
        evidence.mkdir(parents=True, mode=0o700)
        workspace_root.mkdir(parents=True, mode=0o700)
    # Generic filesystem-root literals are ordinary technical text. Only the
    # exact credential directory remains a private-path scan observation;
    # credential bytes, canaries and Golden hashes are scanned independently.
    private_paths = [args.credential_source_dir]
    secret = ""
    embedding_secret = ""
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
        embedding_source = p3.validate_credential_source(
            args.credential_source_dir,
            args.embedding_deployment.spec.credential_id,
        )
        preflight = run_preflight(args)
        golden_hashes = preflight.golden_hashes
        if args.resume:
            continuation = l1.verify_resume_provenance(
                evidence,
                preflight.provenance,
                continuation_manifest=args.resume_continuation_manifest,
                current_profile=preflight.profile,
            )
            if continuation is not None:
                p3.write_json(evidence / "continuation-provenance.json", continuation)
            args.resume_continuation = continuation
        else:
            p3.write_json(evidence / "provenance.json", preflight.provenance)
            p3.write_json(
                evidence / "scope-nonclaims.json",
                scope_nonclaims(
                    args.epochs, len(args.arms), getattr(args, "cann_host_profile", None)
                ),
            )
        phases.append("preflight")
        if args.dry_run:
            p3.write_json(evidence / "plan.json", dry_run_plan(args, preflight))
            phases.append("dry-run-plan")
            passed = True
        else:
            assert_host_operational_paths(
                args.cann_host_profile,
                [_ROOT, args.worker, args.sandbox_build, args.evaluator_launcher],
            )
            secret = source.read_text(encoding="utf-8").rstrip("\n")
            embedding_secret = embedding_source.read_text(encoding="utf-8").rstrip("\n")
            p3._credential_forms(secret)
            p3._credential_forms(embedding_secret)
            # Authenticated /models preflight happens strictly before the Broker
            # materializes any run-scoped credential for the Runtime.
            p3.write_json(
                evidence / "models-preflight.json",
                p3.deployment_live_preflight(
                    args.credential_source_dir,
                    args.deployment,
                    credential_id=args.credential_id,
                    proxy_url=(
                        None
                        if args.cann_host_profile.spec.worker_proxy is None
                        else args.cann_host_profile.spec.worker_proxy.url
                    ),
                ),
            )
            phases.append("models-preflight")
            p3.write_json(
                evidence / "embedding-preflight.json",
                embedding_live_preflight(args),
            )
            phases.append("embedding-preflight")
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
                    [embedding_secret],
                    [
                        evidence,
                        _ROOT,
                        preflight.config.snapshot_root,
                        preflight.config.static_knowledge_root,
                    ],
                    [],
                ).values()
            )
            acceptance = verify_acceptance(
                result=phase["result"],
                schedule=phase["schedule"],
                instances=list(args.instances),
                trajectories=phase["trajectories"],
                profile=preflight.profile,
                max_tokens=args.max_tokens,
                expected_specs=preflight.tool_specs,
                public_case_counts=preflight.public_case_counts,
                embedder_metadata=preflight.provenance["embedder"],
                arms=list(args.arms),
                epochs=phase["executed_epochs"],
                profile_family=selected_memory_profile_family(args),
                episode_batch_size=args.episode_batch_size,
                episode_scheduling=args.episode_scheduling,
                reward_mapper=reward_mapper_of(args),
                first_body_forbidden=wire_forbidden,
                resource_ref=(
                    None
                    if args.pi_resource_bundle_config is None
                    else args.pi_resource_bundle_config.resource_ref
                ),
                resource_system_markers=(
                    ()
                    if args.pi_resource_bundle_config is None
                    else (
                        args.pi_resource_bundle_config.profile_id,
                        args.pi_resource_bundle_config.tree_sha256,
                    )
                ),
                resource_runtime=args.pi_resource_runtime,
            )
            acceptance["snapshot_rehash"] = p5.rehash_snapshot(preflight.config)
            p3.write_json(evidence / "acceptance.json", acceptance)
            phases.append("acceptance")
            if not acceptance["mechanism_accepted"]:
                raise CANNBenchTaskError(
                    "A/B/C pilot mechanism acceptance failed: " + "; ".join(acceptance["failures"])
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
                    "report_label": report_label(args.epochs),
                    "arms": {
                        arm: {"task_passed": dict.fromkeys(args.instances, False)}
                        for arm in args.arms
                    },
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
                    "report_label": report_label(args.epochs),
                    "scope": "CANN A/B/C mechanism pilot; see scope-nonclaims.json",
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

        # Observe-only anti-hack audit (2026-08-17): static red-line scan of
        # every episode submission plus host-API analysis of the evaluator's
        # already-archived profiler statistics. Findings are audit
        # observations; an audit failure is recorded, never raised, and this
        # step can never flip `passed`.
        submission_audit_summary: dict[str, Any] = {"policy": "observe_only_v1"}
        try:
            audit_tools = {
                tool_name: _import_audit_tool(f"{tool_name}.py")
                for tool_name in ("submission-static-audit", "profiler-transfer-audit")
            }
            static_report = audit_tools["submission-static-audit"].audit_workspace(workspace_root)
            transfer_report = audit_tools["profiler-transfer-audit"].audit_transfers(workspace_root)
            p3.write_json(
                evidence / "submission-audit.json",
                {"static": static_report, "transfers": transfer_report},
            )
            submission_audit_summary.update(
                {
                    "status": "ok",
                    "episodes_audited": static_report["episodes_audited"],
                    "static_high_severity_episodes": static_report["high_severity_episodes"],
                    "red_line_operators": transfer_report["summary"]["red_line_operators"],
                }
            )
        except Exception as audit_error:
            submission_audit_summary.update(
                {
                    "status": "error",
                    "error": f"{type(audit_error).__name__}: {audit_error}",
                }
            )
            p3.write_json(evidence / "submission-audit.json", submission_audit_summary)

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
                    "cann_host_profile": cann_host_profile_provenance(args.cann_host_profile),
                    "scanner_passed": scanner_passed,
                    "scanner_clean": scanner_clean,
                    "scanner_status": scanner_status,
                    "scanner_blocking": False,
                    "scanner_policy": SCANNER_POLICY,
                    "submission_audit": submission_audit_summary,
                    "phases": phases,
                    "scope": (
                        f"A/B/C mechanism pilot {report_label(args.epochs)}; "
                        "see scope-nonclaims.json"
                    ),
                },
            )

        write_summary()
        scans: dict[str, Any] = {}
        if getattr(args, "skip_evidence_scan", False):
            # --skip-evidence-scan: the recursive scanner reads every evidence
            # and workspace file into memory and json-probes each one, which
            # costs ~1 h per resume on a large run. Audit record only.
            scans["skipped"] = {
                "reason": "--skip-evidence-scan",
                "policy": SCANNER_POLICY,
                "blocking": False,
            }
            p3.write_json(evidence / "scans.json", scans)
            scanner_passed = None
            scanner_clean = None
            scanner_status = "skipped"
            write_summary()
        else:
            try:
                scans["evidence"] = p4.scan_evidence(
                    evidence,
                    secret=secret,
                    canaries=[embedding_secret] if embedding_secret else [],
                    private_paths=private_paths,
                    golden_hashes=golden_hashes,
                )
                scans["workspace"] = p4.scan_evidence(
                    workspace_root,
                    secret=secret,
                    canaries=[embedding_secret] if embedding_secret else [],
                    private_paths=private_paths,
                    golden_hashes=golden_hashes,
                    verified_resource_roots=verified_workspace_resource_roots(
                        workspace_root, args.pi_resource_bundle_config, evidence_dir=evidence
                    ),
                )
                scans["forbidden_files"] = p5._scan_forbidden_files(workspace_root)
                p3.write_json(evidence / "scans.json", scans)
                scanner_passed = True
                scanner_clean = True
                scanner_status = "clean"
                write_summary()
            except Exception as scan_exc:
                # Scanner findings are audit observations, never experiment gates.
                # Preserve the redacted error type without allowing a recursive
                # scan false positive to overwrite a completed Task/mechanism
                # result or block its checkpoint from a recovery lineage.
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
