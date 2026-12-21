"""Deterministic serial schedule and RNG derivation (architecture 17).

Default order interleaves arms within replicate → epoch → instance blocks,
with the arm order inside each block deterministically permuted by the
schedule RNG stream, so wall-clock drift (provider load, caches) is not
confounded with the arm factor. ``ARM_MAJOR`` mode (arm → replicate →
epoch → instance, declared order) is explicit opt-in for analysis runs.

All IDs and stream seeds are SHA-256-derived from the logical identity of
the run or episode — never from wall-clock, process-global ``random``, or
object addresses — so the same resolved experiment always schedules
identically and crash resume regenerates the same IDs. Within one
``arm x replicate`` run, the episode sequence always follows epoch →
declared instance order regardless of the permutation.
"""

from __future__ import annotations

import hashlib
import random
from typing import Literal

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.experiment.config import ResolvedExperiment, ScheduleMode

#: Independent RNG stream names; draws in one stream never shift another.
RNG_STREAM_NAMES: tuple[str, ...] = (
    "schedule_rng",
    "selection_rng",
    "agent_rng",
    "task_data_rng",
)


def stable_id(*parts: object) -> str:
    """Deterministic 64-hex id derived from the logical parts."""
    return hashlib.sha256(canonical_json([str(part) for part in parts]).encode("utf-8")).hexdigest()


def derive_seed(experiment_seed: int, *parts: object) -> int:
    """Deterministic non-negative JavaScript-safe 53-bit seed for one stream."""
    digest = hashlib.sha256(
        canonical_json([experiment_seed, *[str(part) for part in parts]]).encode("utf-8")
    ).digest()
    # TS Runtime Workers accept only Number.isSafeInteger seeds. Keep every
    # derived stream inside the exact 0..2^53-1 cross-language wire range.
    return int.from_bytes(digest[:8], "big") & ((1 << 53) - 1)


class ScheduledEpisode(StrictModel):
    """One episode in the deterministic serial schedule."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    decision_point_id: str = Field(min_length=1)
    arm_id: str = Field(min_length=1)
    replicate_index: int = Field(ge=0)
    epoch_index: int = Field(ge=0)
    episode_index: int = Field(ge=0)
    instance_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    stream_seeds: dict[str, int] = Field(default_factory=dict)


def _permute_arms(
    plan: ResolvedExperiment, replicate: int, epoch: int, instance_id: str
) -> list[str]:
    """Deterministically permute arm ids for one interleaved block.

    The permutation draws from the ``schedule_rng`` stream seeded by the
    block identity, so it is stable across processes and resumes and is
    independent of selection/agent draws.
    """
    arm_ids = [arm.arm_id for arm in plan.arms]
    seed = derive_seed(plan.seed, "schedule_rng", replicate, epoch, instance_id)
    random.Random(seed).shuffle(arm_ids)
    return arm_ids


def _schedule_episode(
    plan: ResolvedExperiment,
    *,
    arm_id: str,
    replicate: int,
    epoch: int,
    instance_id: str,
    episode_index: int,
) -> ScheduledEpisode:
    run_id = stable_id("run", plan.experiment_id, arm_id, replicate)
    episode_id = stable_id("episode", run_id, epoch, instance_id, episode_index)
    decision_point_id = stable_id("decision-point", episode_id, "episode_start", 0)
    stream_seeds = {
        name: derive_seed(plan.seed, name, run_id, epoch, instance_id, episode_index)
        for name in RNG_STREAM_NAMES
    }
    return ScheduledEpisode(
        run_id=run_id,
        episode_id=episode_id,
        decision_point_id=decision_point_id,
        arm_id=arm_id,
        replicate_index=replicate,
        epoch_index=epoch,
        episode_index=episode_index,
        instance_id=instance_id,
        seed=stream_seeds["agent_rng"],
        stream_seeds=stream_seeds,
    )


def build_schedule(plan: ResolvedExperiment) -> list[ScheduledEpisode]:
    """Build the full serial schedule according to ``plan.schedule_mode``.

    INTERLEAVED (default): replicate → epoch → instance blocks; arm order
    inside each block is permuted by the schedule RNG. ARM_MAJOR: arm →
    replicate → epoch → instance in declared order. In both modes each
    arm x replicate run visits epochs ascending and instances in declared
    order, and ``episode_index`` is per-run serial in that visit order.
    """
    if plan.schedule_mode is ScheduleMode.ARM_MAJOR:
        return _build_arm_major(plan)
    return _build_interleaved(plan)


def _build_arm_major(plan: ResolvedExperiment) -> list[ScheduledEpisode]:
    episodes: list[ScheduledEpisode] = []
    for arm in plan.arms:
        for replicate in range(plan.replicates):
            episode_index = 0
            for epoch in range(plan.epochs):
                for instance_id in plan.instance_ids:
                    episodes.append(
                        _schedule_episode(
                            plan,
                            arm_id=arm.arm_id,
                            replicate=replicate,
                            epoch=epoch,
                            instance_id=instance_id,
                            episode_index=episode_index,
                        )
                    )
                    episode_index += 1
    return episodes


def _build_interleaved(plan: ResolvedExperiment) -> list[ScheduledEpisode]:
    episodes: list[ScheduledEpisode] = []
    # Per-run serial counters: each arm x replicate run numbers its episodes
    # in its own visit order (epoch → declared instance order), which the
    # block permutation never disturbs.
    next_index: dict[tuple[str, int], int] = {
        (arm.arm_id, replicate): 0 for arm in plan.arms for replicate in range(plan.replicates)
    }
    for replicate in range(plan.replicates):
        for epoch in range(plan.epochs):
            for instance_id in plan.instance_ids:
                for arm_id in _permute_arms(plan, replicate, epoch, instance_id):
                    key = (arm_id, replicate)
                    episodes.append(
                        _schedule_episode(
                            plan,
                            arm_id=arm_id,
                            replicate=replicate,
                            epoch=epoch,
                            instance_id=instance_id,
                            episode_index=next_index[key],
                        )
                    )
                    next_index[key] += 1
    return episodes
