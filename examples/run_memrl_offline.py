"""Run two offline epochs through the CANN capsule and group-aware MemRL pipeline.

The model replies, reflection, token-hash embeddings and verdicts are fixtures.
No kernels are compiled or benchmarked. SQLite events and rendered memories are
produced by the real engine in a temporary directory.
"""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from memrl.domain.events import EventType
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.runner import (
    ExperimentDeps,
    ExperimentRunner,
    RunExecutionSummary,
    abc_profile_factory,
)
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.formers import CANNEvidenceCapsuleFormer
from memrl.memory.profiles import PROFILE_GROUP_C_ID
from memrl.storage.sqlite_store import SQLiteEventStore
from memrl.tasks.cann_bench import cann_retrieval_descriptor
from memrl.testing.embeddings import HashEmbedder
from memrl.testing.runtimes import MockAgentRuntime, MockRuntimeConfig
from memrl.testing.synthetic import SyntheticInstanceConfig, SyntheticTaskConfig, SyntheticTaskSuite

OPERATORS = ("exp", "log", "tanh", "sigmoid", "relu", "gelu")


def run_fixture(root: Path) -> RunExecutionSummary:
    instances = []
    for name in OPERATORS:
        proto = root / f"{name}.yaml"
        proto.write_text(
            f"operator:\n  schema: {name}(Tensor x) -> Tensor y\n  formula: y = {name}(x)\n",
            encoding="utf-8",
        )
        instances.append(
            SyntheticInstanceConfig(
                instance_id=name,
                query_text=cann_retrieval_descriptor(name, proto),
                expected_answer=name,
            )
        )
    suite = SyntheticTaskSuite(SyntheticTaskConfig(instances=instances))
    plan = ExperimentPlan(
        experiment_id="memrl-offline",
        seed=17,
        epochs=2,
        replicates=1,
        instance_ids=list(OPERATORS),
        arms=[ArmSpec(arm_id="C")],
        base_config={
            "model": {"provider": "fixture", "id": "mock-model"},
            "runtime": {
                "plugin_id": "mock-runtime",
                "version": "0.1.0",
                "session_policy": {"fresh_session": True, "raw_transport_logging": True},
            },
            "task": {"suite_id": "synthetic", "snapshot_hash": suite.snapshot(None).snapshot_hash},
            "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
            "tools": {"schema_hash": "empty"},
            "prompt": {"template_hash": "operator-descriptor"},
            "budget": {"max_agent_turns": 2},
            "memory": {
                "profile_id": PROFILE_GROUP_C_ID,
                "former": {"component_id": CANNEvidenceCapsuleFormer.component_id},
                "recall": {"top_k_groups": 5},
                "selection": {"top_k1": 5, "top_k2": 3, "lambda_": 0.5},
                "utility": {"initial_value": DEFAULT_Q_INIT, "alpha": 0.1},
            },
        },
    )
    # Give the expected answer in epoch 0 and a wrong answer in epoch 1.
    deps = ExperimentDeps(
        root=root,
        embedder_factory=lambda run: HashEmbedder(),
        profile_factory=abc_profile_factory,
        runtime_factory=lambda ep, task: MockAgentRuntime(
            MockRuntimeConfig(final_text=ep.instance_id if ep.epoch_index == 0 else "wrong")
        ),
        reflection_runtime_factory=lambda ep, task: MockAgentRuntime(
            MockRuntimeConfig(
                final_text=f"Fixture lesson for {ep.instance_id}. Check the signature."
            )
        ),
        checkpoint_policy="epoch",
    )
    return ExperimentRunner(deps, resolved=resolve_experiment(plan), suite=suite).run().runs[0]


def show_trace(run: RunExecutionSummary) -> None:
    """Read actual injections and learned values back from the event log."""
    print("CPU fixture only. Mock model and verifier. No NPU measurements.")
    print("Memory labels use operator@epoch. Initial Q = 0.5.")
    with closing(SQLiteEventStore(run.store_path)) as store:
        labels = {}
        for episode in run.episode_results:
            epoch = store.get_episode(episode.episode_id).spec.epoch_index
            events = {
                e.event_type: e.event.payload for e in store.iter_episode_events(episode.episode_id)
            }
            recalled = events[EventType.CANDIDATES_RECALLED]["record"]
            injected = events[EventType.MEMORY_CONTEXT_RENDERED]["record"]["memory_ids"]
            updated = events.get(EventType.UTILITIES_UPDATED, {}).get("estimates", [])
            (entry,) = events[EventType.MEMORIES_COMMITTED]["entries"]
            name = entry["provenance"]["instance_id"]
            labels[entry["memory_id"]] = f"{name}@{epoch}"
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "operator": name,
                        "groups": len(recalled["selected_group_ids"]),
                        "candidates": len(recalled["candidates"]),
                        "injected": [labels[mid] for mid in injected],
                        "reward": episode.reward,
                        "updated_q": {
                            labels[u["memory_id"]]: round(u["value"], 6) for u in updated
                        },
                    }
                )
            )


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        show_trace(run_fixture(Path(directory)))
