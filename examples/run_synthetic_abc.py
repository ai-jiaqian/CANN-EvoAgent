#!/usr/bin/env python3
"""Run the versioned M3 A/B/C mechanism smoke over real SQLite/CAS.

This is deterministic fixture evidence only. It does not measure CANN or prove
that Memory improves a task. Re-running the same ``--root`` resumes/no-ops the
already terminal Episodes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from memrl.contracts.runtime import AgentRuntime
from memrl.domain.base import JsonValue, canonical_json
from memrl.domain.task import TaskInstance
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory
from memrl.experiment.scheduler import ScheduledEpisode
from memrl.memory.profiles import PROFILE_A_ID, PROFILE_B_ID, PROFILE_C_ID
from memrl.testing.embeddings import HashEmbedder
from memrl.testing.runtimes import MockAgentRuntime, MockRuntimeConfig, MockToolCall
from memrl.testing.synthetic import (
    TOOL_NAME,
    SyntheticInstanceConfig,
    SyntheticTaskConfig,
    SyntheticTaskSuite,
)


def build_runner(root: Path) -> ExperimentRunner:
    suite = SyntheticTaskSuite(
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
    snapshot = suite.snapshot(None)
    base: dict[str, JsonValue] = {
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
        "memory": {"profile_id": PROFILE_A_ID},
    }
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id="synthetic-abc-smoke",
            seed=17,
            epochs=2,
            replicates=1,
            instance_ids=["inst-a", "inst-b"],
            base_config=base,
            arms=[
                ArmSpec(arm_id="A"),
                ArmSpec(arm_id="B", overlay={"memory": {"profile_id": PROFILE_B_ID}}),
                ArmSpec(arm_id="C", overlay={"memory": {"profile_id": PROFILE_C_ID}}),
            ],
            allowed_arm_differences=["memory.profile_id"],
        )
    )

    def runtime_factory(scheduled: ScheduledEpisode, _instance: TaskInstance) -> AgentRuntime:
        if scheduled.instance_id == "inst-a":
            return MockAgentRuntime(
                MockRuntimeConfig(
                    final_text="the answer is alpha",
                    tool_calls=[
                        MockToolCall(
                            tool_name=TOOL_NAME,
                            arguments={"query": "compute shared"},
                        )
                    ],
                )
            )
        return MockAgentRuntime(MockRuntimeConfig(final_text="the answer is beta"))

    return ExperimentRunner(
        ExperimentDeps(
            root=root,
            embedder_factory=lambda run: HashEmbedder(dimension=16),
            profile_factory=abc_profile_factory,
            runtime_factory=runtime_factory,
        ),
        resolved=resolved,
        suite=suite,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="persistent run directory")
    args = parser.parse_args()
    result = build_runner(args.root.resolve()).run()
    print(canonical_json(result))


if __name__ == "__main__":
    main()
