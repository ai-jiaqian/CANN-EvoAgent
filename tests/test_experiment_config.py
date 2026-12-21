"""Experiment config: merge, hash, diff, allowed-difference gate, factors."""

from __future__ import annotations

import pytest

from memrl.experiment.config import (
    REQUIRED_BASE_FACTORS,
    ArmSpec,
    ExperimentPlan,
    config_hash,
    deep_merge,
    diff_config,
    flatten_config,
    is_allowed_difference,
    resolve_experiment,
)
from memrl.experiment.errors import ConfigGateError

_BASE = {
    "model": {"provider": "kimi", "id": "k3", "temperature": 0.0},
    "runtime": {"id": "mock_v1", "version": "0.1.0"},
    "task": {"suite": "synthetic", "snapshot": "sha256:abc"},
    "static_knowledge": {"snapshot": "sha256:def", "mode": "read_only"},
    "tools": {"schema_hash": "sha256:123"},
    "prompt": {"template_hash": "sha256:456"},
    "budget": {"max_agent_turns": 8},
    "memory": {
        "retriever": {"recall": {"top_k1": 4}, "selection": {"policy": "similarity"}},
        "learner": {"credit": "noop", "utility": "noop"},
    },
}

_ABC_ALLOWED = [
    "memory.retriever.selection.*",
    "memory.learner.credit",
    "memory.learner.utility",
]


def _plan(arms: list[ArmSpec], allowed: list[str]) -> ExperimentPlan:
    return ExperimentPlan(
        experiment_id="exp-1",
        seed=7,
        epochs=2,
        replicates=1,
        instance_ids=["inst-a", "inst-b"],
        base_config=_BASE,
        arms=arms,
        allowed_arm_differences=allowed,
    )


def test_deep_merge_recurses_and_replaces_leaves() -> None:
    overlay = {
        "memory": {"retriever": {"selection": {"policy": "memrl_value"}}},
        "budget": {"max_agent_turns": 4},
    }
    merged = deep_merge(_BASE, overlay)
    assert merged["memory"]["retriever"]["recall"] == {"top_k1": 4}  # preserved
    assert merged["memory"]["retriever"]["selection"] == {"policy": "memrl_value"}
    assert merged["budget"] == {"max_agent_turns": 4}
    assert _BASE["budget"] == {"max_agent_turns": 8}  # inputs unmutated


def test_deep_merge_deep_copies_no_aliasing() -> None:
    base = {"a": {"b": [1, 2]}}
    overlay = {"c": {"d": [3]}}
    merged = deep_merge(base, overlay)
    merged["a"]["b"].append(99)  # type: ignore[index,union-attr]
    merged["c"]["d"].append(99)  # type: ignore[index,union-attr]
    assert base == {"a": {"b": [1, 2]}}
    assert overlay == {"c": {"d": [3]}}


def test_config_hash_is_stable_and_sensitive() -> None:
    assert config_hash(_BASE) == config_hash(dict(_BASE))
    changed = deep_merge(_BASE, {"budget": {"max_agent_turns": 9}})
    assert config_hash(changed) != config_hash(_BASE)


def test_flatten_treats_lists_as_leaves() -> None:
    flat = flatten_config({"a": {"b": [1, 2], "c": {"d": 1}}, "e": None})
    assert flat == {"a.b": [1, 2], "a.c.d": 1, "e": None}


def test_diff_detects_change_add_and_remove() -> None:
    resolved = deep_merge(_BASE, {"memory": {"learner": {"credit": "uniform_injected"}}})
    diffs = diff_config(_BASE, resolved)
    assert [(d.path, d.base_value, d.arm_value) for d in diffs] == [
        ("memory.learner.credit", "noop", "uniform_injected")
    ]
    added = diff_config({}, {"x": 1})
    assert added[0].path == "x" and added[0].base_value is None
    removed = diff_config({"x": 1}, {})
    assert removed[0].path == "x" and removed[0].arm_value is None


def test_allowed_difference_exact_by_default_subtree_only_explicit() -> None:
    allowed = ["memory.retriever.selection.*", "memory.learner.credit"]
    assert is_allowed_difference("memory.retriever.selection", allowed)
    assert is_allowed_difference("memory.retriever.selection.top_k2", allowed)
    assert is_allowed_difference("memory.learner.credit", allowed)
    # Bare entries are exact-only: no implicit subtree matching.
    assert not is_allowed_difference("memory.learner.credit.alpha", allowed)
    # Near-miss prefixes never match.
    assert not is_allowed_difference("memory.retriever.selection2", allowed)
    assert not is_allowed_difference("memory.retriever.selection2.policy", allowed)
    assert not is_allowed_difference("memory.retriever", allowed)
    assert not is_allowed_difference("budget.max_agent_turns", allowed)


def test_gate_accepts_declared_abc_differences() -> None:
    arms = [
        ArmSpec(arm_id="A", overlay={}),
        ArmSpec(
            arm_id="B",
            overlay={"memory": {"retriever": {"selection": {"policy": "similarity_topk"}}}},
        ),
        ArmSpec(
            arm_id="C",
            overlay={
                "memory": {
                    "retriever": {"selection": {"policy": "memrl_value"}},
                    "learner": {"credit": "uniform_injected", "utility": "monte_carlo"},
                }
            },
        ),
    ]
    resolved = resolve_experiment(_plan(arms, _ABC_ALLOWED))
    assert [arm.arm_id for arm in resolved.arms] == ["A", "B", "C"]
    assert resolved.arms[0].resolved_hash != resolved.arms[1].resolved_hash
    assert resolved.arms[0].differences == []
    assert [d.path for d in resolved.arms[2].differences] == [
        "memory.learner.credit",
        "memory.learner.utility",
        "memory.retriever.selection.policy",
    ]


def test_gate_rejects_undeclared_subtree_drift_under_exact_entry() -> None:
    arms = [
        ArmSpec(arm_id="A", overlay={}),
        ArmSpec(
            arm_id="B",
            overlay={"memory": {"learner": {"credit": {"mode": "u", "alpha": 0.5}}}},
        ),
    ]
    # Only the exact leaf "memory.learner.credit" is allowed; a nested change
    # underneath it requires an explicit ".*" entry.
    with pytest.raises(ConfigGateError):
        resolve_experiment(_plan(arms, ["memory.learner.credit"]))


def test_gate_rejects_forbidden_drift() -> None:
    arms = [
        ArmSpec(arm_id="A", overlay={}),
        ArmSpec(arm_id="B", overlay={"budget": {"max_agent_turns": 99}}),
    ]
    with pytest.raises(ConfigGateError) as exc_info:
        resolve_experiment(_plan(arms, _ABC_ALLOWED))
    assert exc_info.value.violations == {"B": ["budget.max_agent_turns"]}


def test_gate_rejects_model_or_prompt_drift() -> None:
    arms = [
        ArmSpec(arm_id="A", overlay={}),
        ArmSpec(arm_id="B", overlay={"model": {"id": "other-model"}}),
    ]
    with pytest.raises(ConfigGateError):
        resolve_experiment(_plan(arms, _ABC_ALLOWED))


def test_base_config_must_declare_all_controlled_factors() -> None:
    incomplete = {k: v for k, v in _BASE.items() if k != "static_knowledge"}
    plan = ExperimentPlan(
        experiment_id="exp-1",
        seed=7,
        epochs=1,
        replicates=1,
        instance_ids=["inst-a"],
        base_config=incomplete,
        arms=[ArmSpec(arm_id="A")],
        allowed_arm_differences=[],
    )
    with pytest.raises(ConfigGateError) as exc_info:
        resolve_experiment(plan)
    assert exc_info.value.violations == {"<base>": ["missing controlled factor: static_knowledge"]}


def test_all_required_factors_present_in_reference_base() -> None:
    assert set(REQUIRED_BASE_FACTORS) <= set(_BASE)


def test_duplicate_arm_ids_rejected() -> None:
    arms = [ArmSpec(arm_id="A"), ArmSpec(arm_id="A")]
    with pytest.raises(ConfigGateError, match="duplicate arm_id"):
        resolve_experiment(_plan(arms, []))


def test_duplicate_instance_ids_rejected() -> None:
    plan = ExperimentPlan(
        experiment_id="exp-1",
        seed=7,
        epochs=1,
        replicates=1,
        instance_ids=["inst-a", "inst-a"],
        base_config=_BASE,
        arms=[ArmSpec(arm_id="A")],
        allowed_arm_differences=[],
    )
    with pytest.raises(ConfigGateError, match="duplicate instance_id"):
        resolve_experiment(plan)
