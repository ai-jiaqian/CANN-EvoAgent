"""Experiment config resolution and the arm allowed-difference gate.

A/B/C causal comparability requires that arms differ *only* along declared
experimental factors (architecture section 17). This module resolves each
arm by deep-merging its overlay onto the shared base config, hashes the
resolved config canonically, and rejects any leaf-path difference outside
``allowed_arm_differences``.

Allowed paths are dot-separated. An entry allows only that exact leaf; a
trailing ``.*`` opts into the whole subtree (``memory.retriever.selection.*``
also allows ``memory.retriever.selection.top_k2``). Bare subtree matching
never happens implicitly.

The base config must declare every controlled top-level factor in
``REQUIRED_BASE_FACTORS`` so the gate can actually see drift in model,
runtime, task snapshot, static knowledge, tools, prompt, budget and memory
config; a factor absent from the base config cannot be compared and would
silently allow drift.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Literal

from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, JsonValue, StrictModel, canonical_json
from memrl.experiment.errors import ConfigGateError

#: Controlled top-level factors that must exist in the base config so the
#: allowed-difference gate can compare them (architecture section 17).
REQUIRED_BASE_FACTORS: tuple[str, ...] = (
    "model",
    "runtime",
    "task",
    "static_knowledge",
    "tools",
    "prompt",
    "budget",
    "memory",
)


class ScheduleMode(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Episode scheduling order across arms.

    ``INTERLEAVED`` (default) runs replicate → epoch → instance blocks with
    the arm order inside each block deterministically permuted by the
    schedule RNG stream, so wall-clock drift is not confounded with the arm
    factor. ``ARM_MAJOR`` runs all episodes of one arm before the next;
    it is explicit opt-in for analysis runs, never for formal A/B/C.
    """

    INTERLEAVED = "interleaved"
    ARM_MAJOR = "arm_major"


class ArmSpec(StrictModel):
    """One experiment arm: an id plus an overlay on the shared base config."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    arm_id: str = Field(min_length=1)
    overlay: dict[str, JsonValue] = Field(default_factory=dict)


class ExperimentPlan(StrictModel):
    """Declarative experiment plan before resolution."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    experiment_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    epochs: int = Field(gt=0)
    replicates: int = Field(gt=0)
    instance_ids: list[str] = Field(min_length=1)
    base_config: dict[str, JsonValue] = Field(default_factory=dict)
    arms: list[ArmSpec] = Field(min_length=1)
    allowed_arm_differences: list[str] = Field(default_factory=list)
    schedule_mode: ScheduleMode = ScheduleMode.INTERLEAVED


class ConfigDifference(StrictModel):
    """One leaf-path difference between the base and one arm's config."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    path: str = Field(min_length=1)
    base_value: JsonValue = None
    arm_value: JsonValue = None


class ResolvedArm(StrictModel):
    """One arm after deep-merge resolution, with its canonical hash."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    arm_id: str = Field(min_length=1)
    resolved_config: dict[str, JsonValue] = Field(default_factory=dict)
    resolved_hash: str = Field(min_length=64, max_length=64)
    differences: list[ConfigDifference] = Field(default_factory=list)


class ResolvedExperiment(StrictModel):
    """Fully resolved, gate-validated experiment ready to schedule."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    experiment_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    epochs: int = Field(gt=0)
    replicates: int = Field(gt=0)
    instance_ids: list[str]
    schedule_mode: ScheduleMode
    base_hash: str = Field(min_length=64, max_length=64)
    arms: list[ResolvedArm]


def deep_merge(
    base: Mapping[str, JsonValue], overlay: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Recursively merge ``overlay`` onto ``base`` (dicts merge, others replace).

    Returns a fully deep-copied dict: the result shares no mutable structure
    with either input, so mutating plan configs after resolution can never
    silently change a resolved arm without changing its hash. Lists and
    scalars are replaced wholesale — they are treated as leaf values.
    """
    merged: dict[str, JsonValue] = {}
    for key, value in base.items():
        merged[key] = copy.deepcopy(value)
    for key, overlay_value in overlay.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(overlay_value, dict):
            merged[key] = deep_merge(base_value, overlay_value)
        else:
            merged[key] = copy.deepcopy(overlay_value)
    return merged


def flatten_config(config: Mapping[str, JsonValue], prefix: str = "") -> dict[str, JsonValue]:
    """Flatten nested dicts into dot-separated leaf paths.

    Lists are leaf values (compared as a whole), never indexed into paths.
    Empty dicts are leaf values too.
    """
    flat: dict[str, JsonValue] = {}
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            flat.update(flatten_config(value, path))
        else:
            flat[path] = value
    return flat


def config_hash(config: Mapping[str, JsonValue]) -> str:
    """SHA-256 of the canonical JSON serialization of ``config``."""
    return hashlib.sha256(canonical_json(dict(config)).encode("utf-8")).hexdigest()


def diff_config(
    base: Mapping[str, JsonValue], resolved: Mapping[str, JsonValue]
) -> list[ConfigDifference]:
    """Leaf-path differences between base and one resolved arm config."""
    base_flat = flatten_config(base)
    arm_flat = flatten_config(resolved)
    differences: list[ConfigDifference] = []
    for path in sorted(set(base_flat) | set(arm_flat)):
        base_value = base_flat.get(path)
        arm_value = arm_flat.get(path)
        if path not in base_flat or path not in arm_flat or base_value != arm_value:
            differences.append(
                ConfigDifference(path=path, base_value=base_value, arm_value=arm_value)
            )
    return differences


def is_allowed_difference(path: str, allowed: Sequence[str]) -> bool:
    """Whether ``path`` is covered by the allowed-difference entries.

    Matching is exact by default: an entry allows only its own leaf path.
    A trailing ``.*`` opts into the subtree (the entry ``a.b.*`` allows
    ``a.b`` itself and any ``a.b.<...>`` path). A bare entry never matches
    nested paths implicitly.
    """
    for entry in allowed:
        if entry.endswith(".*"):
            prefix = entry[: -len(".*")]
            if path == prefix or path.startswith(f"{prefix}."):
                return True
        elif path == entry:
            return True
    return False


def resolve_experiment(plan: ExperimentPlan) -> ResolvedExperiment:
    """Resolve all arms and enforce the allowed-difference gate.

    Every arm's resolved config is diffed against the shared base at leaf
    paths; any difference outside ``allowed_arm_differences`` aborts the
    experiment at resolution time, never mid-run. The base config must
    declare every ``REQUIRED_BASE_FACTORS`` top-level factor; duplicate arm
    ids and duplicate instance ids are rejected.
    """
    violations: dict[str, list[str]] = {}

    missing_factors = [f for f in REQUIRED_BASE_FACTORS if f not in plan.base_config]
    if missing_factors:
        violations["<base>"] = [f"missing controlled factor: {f}" for f in missing_factors]

    arm_ids = [arm.arm_id for arm in plan.arms]
    if len(set(arm_ids)) != len(arm_ids):
        violations.setdefault("<plan>", []).append("duplicate arm_id values")
    if len(set(plan.instance_ids)) != len(plan.instance_ids):
        violations.setdefault("<plan>", []).append("duplicate instance_id values")

    resolved_arms: list[ResolvedArm] = []
    for arm in plan.arms:
        resolved = deep_merge(plan.base_config, arm.overlay)
        differences = diff_config(plan.base_config, resolved)
        illegal = [
            d.path
            for d in differences
            if not is_allowed_difference(d.path, plan.allowed_arm_differences)
        ]
        if illegal:
            violations[arm.arm_id] = illegal
        resolved_arms.append(
            ResolvedArm(
                arm_id=arm.arm_id,
                resolved_config=resolved,
                resolved_hash=config_hash(resolved),
                differences=differences,
            )
        )
    if violations:
        raise ConfigGateError(violations)

    return ResolvedExperiment(
        experiment_id=plan.experiment_id,
        seed=plan.seed,
        epochs=plan.epochs,
        replicates=plan.replicates,
        instance_ids=list(plan.instance_ids),
        schedule_mode=plan.schedule_mode,
        base_hash=config_hash(plan.base_config),
        arms=resolved_arms,
    )
