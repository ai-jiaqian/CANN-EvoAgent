"""Construction-time binding of nested ``memory`` leaves in abc_profile_factory.

Proves that resolved recall/selection/injector/credit/utility leaves reach the
policy configs (and change behavior), that unsupported drift fails closed with
errors naming the arm and leaf, that B and C share similarity recall
semantics, that arm A rejects learning config, and that defaults are
unchanged when no leaves are declared.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import WALL_TIME, make_outcome
from memrl.contracts.memory import (
    Candidate,
    CandidateSet,
    MemoryCredit,
    MemorySelection,
    PipelineContext,
)
from memrl.domain.events import EventType
from memrl.domain.memory import MemoryId, UtilityEstimate
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.engine.reward import ShapedTerminalRewardConfig
from memrl.experiment.config import ArmSpec, ExperimentPlan, ResolvedArm, resolve_experiment
from memrl.experiment.errors import ExperimentError
from memrl.experiment.runner import (
    ExperimentDeps,
    ExperimentRunner,
    abc_profile_factory,
)
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.index import ExactIndexConfig
from memrl.memory.injector import FixedTemplateInjectorConfig
from memrl.memory.learner import (
    MonteCarloUtilityConfig,
    ShapedInjectedCreditPolicy,
    UniformCreditConfig,
)
from memrl.memory.profiles import (
    PROFILE_A_ID,
    PROFILE_B_ID,
    PROFILE_C_ID,
    PROFILE_GROUP_B_ID,
    PROFILE_GROUP_C_ID,
    MemoryProfile,
)
from memrl.memory.recall import GroupAwareRecallConfig, SimilarityRecallConfig
from memrl.memory.selection import (
    GroupAwareMemRLValueSelectionConfig,
    MemRLValueSelectionConfig,
    SimilarityTopKSelectionConfig,
)
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.testing.embeddings import HashEmbedder
from memrl.testing.runtimes import MockAgentRuntime, MockRuntimeConfig, MockToolCall
from memrl.testing.synthetic import (
    TOOL_NAME,
    SyntheticInstanceConfig,
    SyntheticTaskConfig,
    SyntheticTaskSuite,
)

ARM_ID = "arm-x"


def _arm(memory: dict[str, object]) -> ResolvedArm:
    return ResolvedArm(
        arm_id=ARM_ID,
        resolved_config={"memory": memory},  # type: ignore[dict-item]
        resolved_hash="0" * 64,
    )


def _build(memory: dict[str, object], tmp_path: Path) -> MemoryProfile:
    store = SQLiteEventStore(tmp_path / "events.sqlite")
    try:
        artifacts = FilesystemArtifactStore(tmp_path / "artifacts")
        embedder = HashEmbedder(dimension=16)
        index_config = ExactIndexConfig(
            namespace="binding-test",
            index_version="exact_v1",
            model_id=embedder.model_id,
            model_version=embedder.model_version,
            dimension=embedder.dimension,
            dtype=embedder.dtype,
        )
        return abc_profile_factory(_arm(memory), store, artifacts, embedder, index_config)
    finally:
        store.close()


def _context() -> PipelineContext:
    return PipelineContext(run_id="run", episode_id="episode", namespace="binding-test")


def _candidate(memory_id: str, similarity: float, utility: float | None = None) -> Candidate:
    estimate = None
    if utility is not None:
        estimate = UtilityEstimate(
            memory_id=MemoryId(memory_id),
            learner_id="mc-x",
            learner_version="v9",
            context_key="ctx",
            value=utility,
            visits=1,
            updated_seq=0,
        )
    return Candidate(memory_id=MemoryId(memory_id), similarity=similarity, utility=estimate, rank=0)


def _similarity_recall(profile: MemoryProfile) -> SimilarityRecallConfig:
    config = profile.retriever.recall.config  # type: ignore[attr-defined]
    assert isinstance(config, SimilarityRecallConfig)
    return config


def test_arm_b_binds_recall_selection_injector_configs(tmp_path: Path) -> None:
    profile = _build(
        {
            "profile_id": PROFILE_B_ID,
            "recall": {
                "component_id": "similarity_recall_v1",
                "min_similarity": 0.25,
                "top_k": 3,
            },
            "selection": {"component_id": "similarity_topk_selection_v1", "top_k": 1},
            "injector": {
                "component_id": "fixed_template_injector_v1",
                "header": "H",
                "footer": "F",
                "max_tokens": 7,
            },
            "credit": {"component_id": "noop_credit_v1"},
            "utility": None,
        },
        tmp_path,
    )
    assert profile.profile_id == PROFILE_B_ID
    recall = _similarity_recall(profile)
    assert recall.min_similarity == 0.25
    assert recall.top_k == 3
    assert recall.utility_learner_id is None

    selection = profile.retriever.selection.config  # type: ignore[attr-defined]
    assert isinstance(selection, SimilarityTopKSelectionConfig)
    assert selection.top_k == 1

    injector = profile.injector.config  # type: ignore[attr-defined]
    assert isinstance(injector, FixedTemplateInjectorConfig)
    assert injector.header == "H"
    assert injector.footer == "F"
    assert injector.max_tokens == 7

    # Behavior: bound top_k=1 actually truncates the selection.
    candidates = CandidateSet(
        query_text="q",
        candidates=[
            _candidate("mem-a", 0.9),
            _candidate("mem-b", 0.8),
            _candidate("mem-c", 0.7),
        ],
    )
    chosen = profile.retriever.selection.select(candidates, _context())
    assert [str(memory_id) for memory_id in chosen.selected] == ["mem-a"]


def test_arm_c_binds_value_credit_utility_configs(tmp_path: Path) -> None:
    profile = _build(
        {
            "profile_id": PROFILE_C_ID,
            "recall": {"min_similarity": 0.1, "top_k": 5},
            "selection": {
                "component_id": "memrl_value_selection_v1",
                "delta": 0.05,
                "top_k1": 3,
                "top_k2": 1,
                "lambda_": 0.9,
                "default_utility": 0.7,
            },
            "injector": {"max_tokens": 11},
            "credit": {
                "component_id": "uniform_injected_credit_v1",
                "success_reward": 2.0,
                "failure_reward": -3.0,
            },
            "utility": {
                "component_id": "monte_carlo_utility_v1",
                "alpha": 0.5,
                "learner_id": "mc-x",
                "learner_version": "v9",
                "context_key": "ctx",
                "initial_value": 0.7,
            },
        },
        tmp_path,
    )
    assert profile.profile_id == PROFILE_C_ID
    selection = profile.retriever.selection.config  # type: ignore[attr-defined]
    assert isinstance(selection, MemRLValueSelectionConfig)
    assert selection.delta == 0.05
    assert selection.top_k1 == 3
    assert selection.top_k2 == 1
    assert selection.lambda_ == 0.9
    assert selection.default_utility == 0.7

    credit = profile.credit.config  # type: ignore[attr-defined]
    assert isinstance(credit, UniformCreditConfig)
    assert credit.success_reward == 2.0
    assert credit.failure_reward == -3.0

    utility = profile.utility.config  # type: ignore[attr-defined]
    assert isinstance(utility, MonteCarloUtilityConfig)
    assert utility.alpha == 0.5
    assert utility.learner_id == "mc-x"
    assert utility.learner_version == "v9"
    assert utility.context_key == "ctx"
    assert utility.initial_value == 0.7

    # The recall utility binding is derived from memory.utility, while the
    # declared similarity leaves (min_similarity/top_k) are preserved.
    recall = _similarity_recall(profile)
    assert recall.min_similarity == 0.1
    assert recall.top_k == 5
    assert recall.utility_learner_id == "mc-x"
    assert recall.utility_learner_version == "v9"
    assert recall.utility_context_key == "ctx"

    # Behavior: lambda_=0.9 makes utility dominate similarity, so the
    # higher-Q/lower-similarity candidate wins the top_k2=1 slot.
    candidates = CandidateSet(
        query_text="q",
        candidates=[
            _candidate("mem-sim", 0.9, utility=0.0),
            _candidate("mem-q", 0.8, utility=1.0),
        ],
    )
    chosen = profile.retriever.selection.select(candidates, _context())
    assert [str(memory_id) for memory_id in chosen.selected] == ["mem-q"]

    # Behavior: alpha=0.5 moves Q halfway from initial_value toward reward.
    commands = profile.utility.update(
        [
            MemoryCredit(
                memory_id=MemoryId("mem-q"),
                credit_weight=1.0,
                reward_component=2.0,
                reason="injected_uniform",
            )
        ],
        [],
        _context(),
    )
    assert len(commands) == 1
    assert commands[0].new_value == pytest.approx(0.7 + 0.5 * (2.0 - 0.7))
    assert commands[0].learner_id == "mc-x"


def test_arm_c_binds_shaped_credit_config(tmp_path: Path) -> None:
    profile = _build(
        {
            "profile_id": PROFILE_C_ID,
            "credit": {
                "component_id": "shaped_injected_credit_v1",
                "score_metric": "operator_score",
                "score_cap": 120.0,
            },
        },
        tmp_path,
    )
    assert profile.profile_id == PROFILE_C_ID
    assert isinstance(profile.credit, ShapedInjectedCreditPolicy)
    config = profile.credit.config
    assert isinstance(config, ShapedTerminalRewardConfig)
    assert config.score_metric == "operator_score"
    assert config.score_cap == 120.0

    # Behavior: r = 2 * clamp(60, 0, 120) / 120 - 1 = 0.0 for injected memories.
    outcome = make_outcome(task_metrics={"operator_score": 60.0})
    credits = profile.credit.assign(
        MemorySelection(selected=[MemoryId("mem-1")]), [], outcome, _context()
    )
    assert len(credits) == 1
    assert credits[0].reward_component == pytest.approx(0.0)
    assert credits[0].reason == "injected_shaped"

    # Infra outcomes produce no credit even with a score present.
    infra = make_outcome(
        failure_class=FailureClass.INFRASTRUCTURE_ERROR,
        task_status=TaskStatus.FAIL,
        task_metrics={"operator_score": 90.0},
    )
    assert (
        profile.credit.assign(MemorySelection(selected=[MemoryId("mem-1")]), [], infra, _context())
        == []
    )


def test_arm_c_credit_leaf_without_component_id_binds_uniform_default(
    tmp_path: Path,
) -> None:
    profile = _build(
        {"profile_id": PROFILE_C_ID, "credit": {"success_reward": 2.0}},
        tmp_path,
    )
    credit = profile.credit.config  # type: ignore[attr-defined]
    assert isinstance(credit, UniformCreditConfig)
    assert credit.success_reward == 2.0


def test_arm_b_and_c_share_similarity_recall_semantics(tmp_path: Path) -> None:
    recall_leaf = {"min_similarity": 0.3, "top_k": 4}
    arm_b = _build({"profile_id": PROFILE_B_ID, "recall": dict(recall_leaf)}, tmp_path / "b")
    arm_c = _build(
        {
            "profile_id": PROFILE_C_ID,
            "recall": dict(recall_leaf),
            "utility": {"learner_id": "mc-x", "learner_version": "v9", "context_key": "ctx"},
        },
        tmp_path / "c",
    )
    binding_keys = {"utility_learner_id", "utility_learner_version", "utility_context_key"}
    recall_b = _similarity_recall(arm_b).model_dump(exclude=binding_keys)
    recall_c = _similarity_recall(arm_c).model_dump(exclude=binding_keys)
    assert recall_b == recall_c
    assert recall_b["min_similarity"] == 0.3
    assert recall_b["top_k"] == 4


@pytest.mark.parametrize(
    "leaf",
    [
        {"recall": {"component_id": "similarity_recall_v1", "top_k": 2}},
        {"selection": {"component_id": "similarity_topk_selection_v1", "top_k": 1}},
        {"selection": {"component_id": "memrl_value_selection_v1"}},
        {"injector": {"component_id": "fixed_template_injector_v1"}},
        {"credit": {"component_id": "uniform_injected_credit_v1"}},
        {"credit": {"component_id": "noop_credit_v1", "success_reward": 2.0}},
        {"utility": {"component_id": "monte_carlo_utility_v1", "alpha": 0.2}},
        {"recall": {}},
    ],
)
def test_arm_a_rejects_activation_like_leaves(tmp_path: Path, leaf: dict[str, object]) -> None:
    memory = {"profile_id": PROFILE_A_ID, **leaf}
    leaf_name = next(iter(leaf))
    with pytest.raises(ExperimentError, match=rf"memory\.{leaf_name}.*{ARM_ID}"):
        _build(memory, tmp_path)


def test_arm_a_accepts_explicit_null_and_noop_leaves(tmp_path: Path) -> None:
    profile = _build(
        {
            "profile_id": PROFILE_A_ID,
            "recall": {"component_id": "null_recall_v1"},
            "selection": None,
            "injector": {"component_id": "null_injector_v1"},
            "credit": {"component_id": "noop_credit_v1"},
            "utility": {"component_id": "noop_utility_v1"},
        },
        tmp_path,
    )
    assert profile.profile_id == PROFILE_A_ID


@pytest.mark.parametrize(
    ("profile_id", "leaf", "pattern"),
    [
        # Non-mapping leaf.
        (PROFILE_B_ID, {"recall": 5}, r"memory\.recall.*object mapping or null"),
        # Unknown component_id.
        (PROFILE_B_ID, {"recall": {"component_id": "bogus"}}, r"memory\.recall\.component_id"),
        # Value selection is arm C's factor, not arm B's.
        (
            PROFILE_B_ID,
            {"selection": {"component_id": "memrl_value_selection_v1"}},
            r"memory\.selection\.component_id",
        ),
        # Value learning on arm B.
        (
            PROFILE_B_ID,
            {"utility": {"component_id": "monte_carlo_utility_v1", "alpha": 0.2}},
            r"memory\.utility\.component_id",
        ),
        (
            PROFILE_B_ID,
            {"credit": {"component_id": "uniform_injected_credit_v1"}},
            r"memory\.credit\.component_id",
        ),
        # Parameters on a no-op leaf are decorative.
        (
            PROFILE_B_ID,
            {"utility": {"component_id": "noop_utility_v1", "alpha": 0.2}},
            r"memory\.utility.*must not declare parameters",
        ),
        # Utility binding on recall: value-only factor for B, derived for C.
        (
            PROFILE_B_ID,
            {"recall": {"utility_learner_id": "mc", "utility_learner_version": "v1"}},
            r"memory\.recall.*MemRL-value-only",
        ),
        (
            PROFILE_C_ID,
            {"recall": {"utility_context_key": "ctx"}},
            r"memory\.recall.*derived from memory\.utility",
        ),
        # Unknown parameter rejected by the strict config schema.
        (
            PROFILE_B_ID,
            {"selection": {"top_k": 2, "bogus": 1}},
            r"invalid memory\.selection config.*bogus",
        ),
        # Strict typing: no coercion from strings.
        (
            PROFILE_B_ID,
            {"selection": {"top_k": "two"}},
            r"invalid memory\.selection config",
        ),
        # No-op learning components are invalid for arm C.
        (
            PROFILE_C_ID,
            {"utility": {"component_id": "noop_utility_v1"}},
            r"memory\.utility\.component_id",
        ),
        (
            PROFILE_C_ID,
            {"credit": {"component_id": "noop_credit_v1"}},
            r"memory\.credit\.component_id",
        ),
        # Similarity selection is arm B's factor, not arm C's.
        (
            PROFILE_C_ID,
            {"selection": {"component_id": "similarity_topk_selection_v1", "top_k": 2}},
            r"memory\.selection\.component_id",
        ),
        # Former leaves take no parameters.
        (
            PROFILE_B_ID,
            {"former": {"component_id": "episode_capsule_v1", "x": 1}},
            r"memory\.former.*unsupported parameters",
        ),
    ],
)
def test_unsupported_drift_fails_closed(
    tmp_path: Path, profile_id: str, leaf: dict[str, object], pattern: str
) -> None:
    memory = {"profile_id": profile_id, **leaf}
    with pytest.raises(ExperimentError, match=pattern):
        _build(memory, tmp_path)


@pytest.mark.parametrize(
    "leaf",
    [
        {"selection": {"default_utility": 0.9}},
        {"utility": {"initial_value": 0.9}},
        {"selection": {"default_utility": 0.9}, "utility": {"initial_value": 0.4}},
    ],
)
def test_arm_c_q_init_mismatch_fails(tmp_path: Path, leaf: dict[str, object]) -> None:
    memory = {"profile_id": PROFILE_C_ID, **leaf}
    with pytest.raises(ExperimentError, match=rf"default_utility.*initial_value.*{ARM_ID}"):
        _build(memory, tmp_path)


def test_arm_c_q_init_explicit_equal_non_default_is_allowed(tmp_path: Path) -> None:
    profile = _build(
        {
            "profile_id": PROFILE_C_ID,
            "selection": {"default_utility": 0.9},
            "utility": {"initial_value": 0.9},
        },
        tmp_path,
    )
    selection = profile.retriever.selection.config  # type: ignore[attr-defined]
    utility = profile.utility.config  # type: ignore[attr-defined]
    assert isinstance(selection, MemRLValueSelectionConfig)
    assert isinstance(utility, MonteCarloUtilityConfig)
    assert selection.default_utility == 0.9 == utility.initial_value


def test_defaults_unchanged_without_leaves(tmp_path: Path) -> None:
    profile_b = _build({"profile_id": PROFILE_B_ID}, tmp_path / "b")
    assert _similarity_recall(profile_b) == SimilarityRecallConfig()
    selection_b = profile_b.retriever.selection.config  # type: ignore[attr-defined]
    assert selection_b == SimilarityTopKSelectionConfig(top_k=2)
    injector_b = profile_b.injector.config  # type: ignore[attr-defined]
    assert injector_b == FixedTemplateInjectorConfig()

    profile_c = _build({"profile_id": PROFILE_C_ID}, tmp_path / "c")
    selection_c = profile_c.retriever.selection.config  # type: ignore[attr-defined]
    assert selection_c == MemRLValueSelectionConfig()
    assert selection_c.default_utility == DEFAULT_Q_INIT
    credit_c = profile_c.credit.config  # type: ignore[attr-defined]
    assert credit_c == UniformCreditConfig()
    utility_c = profile_c.utility.config  # type: ignore[attr-defined]
    assert utility_c == MonteCarloUtilityConfig()


def test_group_aware_profile_ids_bind_versioned_components(tmp_path: Path) -> None:
    profile_b = _build(
        {
            "profile_id": PROFILE_GROUP_B_ID,
            "recall": {
                "component_id": "group_aware_similarity_recall_v2",
                "top_k_groups": 3,
            },
            "selection": {"component_id": "similarity_topk_selection_v1", "top_k": 2},
        },
        tmp_path / "b",
    )
    profile_c = _build(
        {
            "profile_id": PROFILE_GROUP_C_ID,
            "recall": {
                "component_id": "group_aware_similarity_recall_v2",
                "top_k_groups": 3,
            },
            "selection": {
                "component_id": "group_aware_memrl_value_selection_v2",
                "top_k1": 3,
                "top_k2": 2,
            },
        },
        tmp_path / "c",
    )

    assert isinstance(profile_b.retriever.recall.config, GroupAwareRecallConfig)  # type: ignore[attr-defined]
    assert profile_b.retriever.recall.config.top_k_groups == 3  # type: ignore[attr-defined]
    assert isinstance(  # type: ignore[attr-defined]
        profile_c.retriever.selection.config, GroupAwareMemRLValueSelectionConfig
    )
    assert profile_c.retriever.selection.config.top_k1 == 3  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# End-to-end: nested leaves flow through ExperimentRunner into stored outcomes
# ---------------------------------------------------------------------------


def _suite() -> SyntheticTaskSuite:
    return SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id="inst-a",
                    query_text="compute shared",
                    expected_answer="alpha",
                    tool_response="hint: alpha",
                ),
                SyntheticInstanceConfig(
                    instance_id="inst-b",
                    query_text="compute shared",
                    expected_answer="beta",
                    mode="effective_failure",
                ),
            ]
        )
    )


def _resolved_with_leaves(suite: SyntheticTaskSuite):
    snapshot = suite.snapshot(None)
    base = {
        "model": {"provider": "fixture", "id": "mock-model"},
        "runtime": {
            "plugin_id": "mock-runtime",
            "version": "0.1.0",
            "session_policy": {"fresh_session": True, "raw_transport_logging": True},
        },
        "task": {"suite_id": "synthetic", "snapshot_hash": snapshot.snapshot_hash},
        "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
        "tools": {"schema_hash": "synthetic-tools-v1"},
        "prompt": {"template_hash": "synthetic-prompt-v1"},
        "budget": {"max_agent_turns": 8, "max_tool_calls": 4},
        "memory": {
            "profile_id": PROFILE_A_ID,
            "credit": {"component_id": "noop_credit_v1"},
            "utility": {"component_id": "noop_utility_v1"},
        },
    }
    return resolve_experiment(
        ExperimentPlan(
            experiment_id="binding-smoke",
            seed=17,
            epochs=2,
            replicates=1,
            instance_ids=["inst-a", "inst-b"],
            base_config=base,
            arms=[
                ArmSpec(arm_id="A"),
                ArmSpec(
                    arm_id="B",
                    overlay={
                        "memory": {
                            "profile_id": PROFILE_B_ID,
                            "recall": {"top_k": 4},
                            "selection": {"top_k": 2},
                            "injector": {"max_tokens": 512},
                        }
                    },
                ),
                ArmSpec(
                    arm_id="C",
                    overlay={
                        "memory": {
                            "profile_id": PROFILE_C_ID,
                            "recall": {"top_k": 4},
                            "selection": {
                                "component_id": "memrl_value_selection_v1",
                                "top_k1": 4,
                                "top_k2": 2,
                            },
                            "injector": {"max_tokens": 512},
                            "credit": {"component_id": "uniform_injected_credit_v1"},
                            "utility": {
                                "component_id": "monte_carlo_utility_v1",
                                "alpha": 0.5,
                            },
                        }
                    },
                ),
            ],
            allowed_arm_differences=[
                "memory.profile_id",
                "memory.recall.*",
                "memory.selection.*",
                "memory.injector.*",
                "memory.credit.*",
                "memory.utility.*",
            ],
        )
    )


def test_runner_binds_nested_leaves_end_to_end(tmp_path: Path) -> None:
    suite = _suite()
    profiles: dict[str, MemoryProfile] = {}

    def profile_factory(arm, store, artifacts, embedder, index_config) -> MemoryProfile:
        profile = abc_profile_factory(arm, store, artifacts, embedder, index_config)
        profiles[arm.arm_id] = profile
        return profile

    def runtime_factory(scheduled, _instance) -> MockAgentRuntime:
        if scheduled.instance_id == "inst-a":
            config = MockRuntimeConfig(
                final_text="the answer is alpha",
                tool_calls=[
                    MockToolCall(tool_name=TOOL_NAME, arguments={"query": "compute shared"})
                ],
            )
        else:
            config = MockRuntimeConfig(final_text="the answer is beta")
        return MockAgentRuntime(config)

    runner = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "experiment",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=profile_factory,
            runtime_factory=runtime_factory,
            wall_time=lambda: WALL_TIME,
        ),
        resolved=_resolved_with_leaves(suite),
        suite=suite,
    )
    result = runner.run()

    # The declared leaves reached the constructed profiles.
    assert _similarity_recall(profiles["B"]).top_k == 4
    assert _similarity_recall(profiles["C"]).top_k == 4
    selection_b = profiles["B"].retriever.selection.config  # type: ignore[attr-defined]
    assert isinstance(selection_b, SimilarityTopKSelectionConfig)
    assert selection_b.top_k == 2
    utility_c = profiles["C"].utility.config  # type: ignore[attr-defined]
    assert isinstance(utility_c, MonteCarloUtilityConfig)
    assert utility_c.alpha == 0.5
    injector_c = profiles["C"].injector.config  # type: ignore[attr-defined]
    assert injector_c.max_tokens == 512

    # Behavior: the stored utility trajectory follows Equation 8 with the
    # declared alpha=0.5 (not the 0.1 default), proving the leaf took effect.
    summary_c = next(run for run in result.runs if run.arm_id == "C")
    store = SQLiteEventStore(summary_c.store_path)
    try:
        assert store.list_utilities()
        expected: dict[str, tuple[float, int]] = {}
        reward_by_episode: dict[str, float] = {}
        for envelope in store.iter_events():
            if envelope.event_type is EventType.CREDITS_ASSIGNED:
                assert envelope.event.episode_id is not None
                reward_by_episode[envelope.event.episode_id] = float(
                    envelope.event.payload["reward"]
                )
            elif envelope.event_type is EventType.UTILITIES_UPDATED:
                assert envelope.event.episode_id is not None
                reward = reward_by_episode[envelope.event.episode_id]
                for estimate in envelope.event.payload["estimates"]:
                    memory_id = estimate["memory_id"]
                    old_q, old_visits = expected.get(memory_id, (DEFAULT_Q_INIT, 0))
                    new_q = old_q + 0.5 * (reward - old_q)
                    expected[memory_id] = (new_q, old_visits + 1)
                    assert estimate["value"] == pytest.approx(new_q)
        assert expected
    finally:
        store.close()


def test_group_aware_runner_third_epoch_expands_two_prior_task_memories(
    tmp_path: Path,
) -> None:
    suite = SyntheticTaskSuite(
        SyntheticTaskConfig(
            instances=[
                SyntheticInstanceConfig(
                    instance_id="same-task",
                    query_text="compute alpha",
                    expected_answer="alpha",
                )
            ]
        )
    )
    snapshot = suite.snapshot(None)
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id="group-aware-e2e",
            seed=23,
            epochs=3,
            replicates=1,
            instance_ids=["same-task"],
            base_config={
                "model": {"provider": "fixture", "id": "mock-model"},
                "runtime": {
                    "plugin_id": "mock-runtime",
                    "version": "0.1.0",
                    "session_policy": {"fresh_session": True, "raw_transport_logging": True},
                },
                "task": {"suite_id": "synthetic", "snapshot_hash": snapshot.snapshot_hash},
                "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
                "tools": {"schema_hash": "synthetic-tools-v1"},
                "prompt": {"template_hash": "synthetic-prompt-v1"},
                "budget": {"max_agent_turns": 4, "max_tool_calls": 1},
                "memory": {
                    "profile_id": PROFILE_GROUP_C_ID,
                    "recall": {
                        "component_id": "group_aware_similarity_recall_v2",
                        "top_k_groups": 1,
                    },
                    "selection": {
                        "component_id": "group_aware_memrl_value_selection_v2",
                        "top_k1": 1,
                        "top_k2": 2,
                    },
                },
            },
            arms=[ArmSpec(arm_id="C")],
            allowed_arm_differences=[],
        )
    )
    runner = ExperimentRunner(
        ExperimentDeps(
            root=tmp_path / "group-aware-experiment",
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=lambda scheduled, instance: MockAgentRuntime(
                MockRuntimeConfig(final_text="the answer is alpha")
            ),
            wall_time=lambda: WALL_TIME,
        ),
        resolved=resolved,
        suite=suite,
    )

    result = runner.run()

    store = SQLiteEventStore(result.runs[0].store_path)
    try:
        recalled = [
            envelope.event.payload["record"]
            for envelope in store.iter_events()
            if envelope.event_type is EventType.CANDIDATES_RECALLED
        ]
    finally:
        store.close()
    assert len(recalled) == 3
    assert recalled[0]["candidates"] == []
    assert len(recalled[1]["candidates"]) == 1
    assert len(recalled[2]["candidates"]) == 2
    assert len({candidate["recall_group_id"] for candidate in recalled[2]["candidates"]}) == 1
    assert recalled[2]["selected_group_ids"] == ['["synthetic","same-task"]']
