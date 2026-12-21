"""Deterministic schedule: interleave, permutation, stable IDs, RNG streams."""

from __future__ import annotations

from memrl.experiment.config import (
    ArmSpec,
    ExperimentPlan,
    ResolvedExperiment,
    ScheduleMode,
    resolve_experiment,
)
from memrl.experiment.scheduler import (
    RNG_STREAM_NAMES,
    ScheduledEpisode,
    build_schedule,
    derive_seed,
    stable_id,
)

_BASE = {
    "model": {"id": "k3"},
    "runtime": {"id": "mock_v1"},
    "task": {"suite": "synthetic"},
    "static_knowledge": {"snapshot": "s1"},
    "tools": {"schema_hash": "t1"},
    "prompt": {"template_hash": "p1"},
    "budget": {"max_agent_turns": 8},
    "memory": {"retriever": {}, "learner": {}},
}


def _resolved(mode: ScheduleMode = ScheduleMode.INTERLEAVED) -> ResolvedExperiment:
    plan = ExperimentPlan(
        experiment_id="exp-1",
        seed=11,
        epochs=2,
        replicates=2,
        instance_ids=["inst-a", "inst-b"],
        base_config=_BASE,
        arms=[ArmSpec(arm_id="A"), ArmSpec(arm_id="B"), ArmSpec(arm_id="C")],
        allowed_arm_differences=[],
        schedule_mode=mode,
    )
    return resolve_experiment(plan)


def _block_key(episode: ScheduledEpisode) -> tuple[int, int, str]:
    return (episode.replicate_index, episode.epoch_index, episode.instance_id)


def test_interleaved_is_default_mode() -> None:
    plan = ExperimentPlan(
        experiment_id="exp-1",
        seed=1,
        epochs=1,
        replicates=1,
        instance_ids=["inst-a"],
        base_config=_BASE,
        arms=[ArmSpec(arm_id="A")],
        allowed_arm_differences=[],
    )
    assert plan.schedule_mode is ScheduleMode.INTERLEAVED
    assert resolve_experiment(plan).schedule_mode is ScheduleMode.INTERLEAVED


def test_interleaved_mixes_arms_within_blocks() -> None:
    schedule = build_schedule(_resolved())
    # Every (replicate, epoch, instance) block contains exactly one episode
    # per arm, and consecutive episodes are not arm-major.
    blocks: dict[tuple[int, int, str], list[str]] = {}
    for episode in schedule:
        blocks.setdefault(_block_key(episode), []).append(episode.arm_id)
    assert len(blocks) == 2 * 2 * 2
    for arm_ids in blocks.values():
        assert sorted(arm_ids) == ["A", "B", "C"]
    # Block-major ordering: all episodes of one block are contiguous.
    seen_blocks = [_block_key(e) for e in schedule]
    assert seen_blocks == sorted(seen_blocks)


def test_interleaved_permutation_is_deterministic_and_varies() -> None:
    first = build_schedule(_resolved())
    second = build_schedule(_resolved())
    assert [(e.arm_id, e.instance_id, e.epoch_index) for e in first] == [
        (e.arm_id, e.instance_id, e.epoch_index) for e in second
    ]
    # The permutation actually permutes: not every block is declared order.
    blocks: dict[tuple[int, int, str], list[str]] = {}
    for episode in first:
        blocks.setdefault(_block_key(episode), []).append(episode.arm_id)
    assert any(arm_ids != ["A", "B", "C"] for arm_ids in blocks.values())


def test_each_run_preserves_epoch_then_declared_instance_order() -> None:
    schedule = build_schedule(_resolved())
    for run_id in {e.run_id for e in schedule}:
        run_episodes = sorted(
            (e for e in schedule if e.run_id == run_id), key=lambda e: e.episode_index
        )
        assert [e.episode_index for e in run_episodes] == list(range(len(run_episodes)))
        visit_order = [(e.epoch_index, e.instance_id) for e in run_episodes]
        assert visit_order == [(0, "inst-a"), (0, "inst-b"), (1, "inst-a"), (1, "inst-b")]


def test_arm_major_mode_is_explicit_and_ordered() -> None:
    schedule = build_schedule(_resolved(ScheduleMode.ARM_MAJOR))
    keys = [(e.arm_id, e.replicate_index, e.epoch_index, e.instance_id) for e in schedule]
    expected = [
        (arm, rep, epoch, inst)
        for arm in ("A", "B", "C")
        for rep in (0, 1)
        for epoch in (0, 1)
        for inst in ("inst-a", "inst-b")
    ]
    assert keys == expected


def test_ids_are_stable_unique_and_reproducible() -> None:
    first = build_schedule(_resolved())
    second = build_schedule(_resolved())
    assert first == second
    episode_ids = [e.episode_id for e in first]
    assert len(set(episode_ids)) == len(episode_ids)
    assert all(len(e.episode_id) == 64 for e in first)
    assert all(len(e.run_id) == 64 for e in first)
    assert all(e.decision_point_id != e.episode_id for e in first)
    # Full coverage: every arm x replicate x epoch x instance exactly once.
    coverage = {(e.arm_id, e.replicate_index, e.epoch_index, e.instance_id) for e in first}
    assert len(coverage) == 3 * 2 * 2 * 2


def test_mode_changes_schedule_but_not_run_identity() -> None:
    interleaved = build_schedule(_resolved(ScheduleMode.INTERLEAVED))
    arm_major = build_schedule(_resolved(ScheduleMode.ARM_MAJOR))
    assert {e.episode_id for e in interleaved} == {e.episode_id for e in arm_major}
    assert [e.episode_id for e in interleaved] != [e.episode_id for e in arm_major]


def test_stream_seeds_are_independent_and_deterministic() -> None:
    schedule = build_schedule(_resolved())
    episode = schedule[0]
    assert set(episode.stream_seeds) == set(RNG_STREAM_NAMES)
    assert len(set(episode.stream_seeds.values())) == len(RNG_STREAM_NAMES)
    assert episode.seed == episode.stream_seeds["agent_rng"]
    assert all(0 <= value < 2**53 for value in episode.stream_seeds.values())
    other = schedule[1]
    assert other.stream_seeds["selection_rng"] != episode.stream_seeds["selection_rng"]


def test_stable_id_and_derive_seed_purity() -> None:
    assert stable_id("run", "exp-1", "A", 0) == stable_id("run", "exp-1", "A", 0)
    assert stable_id("run", "exp-1", "A", 0) != stable_id("run", "exp-1", "A", 1)
    seed = derive_seed(11, "agent_rng", "run-x", 0, "inst-a", 0)
    assert seed == derive_seed(11, "agent_rng", "run-x", 0, "inst-a", 0)
    assert 0 <= seed < 2**53
    assert seed != derive_seed(12, "agent_rng", "run-x", 0, "inst-a", 0)


def test_interleaved_permutation_uses_schedule_stream_not_global_random() -> None:
    # Mutating the global random module state must not change the schedule.
    import random

    first = build_schedule(_resolved())
    random.seed(12345)
    random.random()
    second = build_schedule(_resolved())
    assert [e.episode_id for e in first] == [e.episode_id for e in second]
