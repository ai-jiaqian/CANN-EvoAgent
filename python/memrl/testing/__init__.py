"""Deterministic test fixtures: embeddings, synthetic task, mock runtimes.

Everything in this package is a fixture for Engine/Memory tests — pure,
deterministic, free of model/network/hardware dependencies. Fixtures prove
orchestration mechanics; they never constitute benchmark evidence.
"""

from memrl.testing.embeddings import HashEmbedder
from memrl.testing.runtimes import (
    MockAgentRuntime,
    MockRuntimeConfig,
    MockRuntimeError,
    MockRuntimeErrorSpec,
    MockToolCall,
    RecordedReplayRuntime,
    collect_events,
)
from memrl.testing.synthetic import (
    TOOL_EXECUTOR,
    TOOL_NAME,
    SyntheticEnvironment,
    SyntheticInstanceConfig,
    SyntheticTaskConfig,
    SyntheticTaskError,
    SyntheticTaskSuite,
)

__all__ = [
    "TOOL_EXECUTOR",
    "TOOL_NAME",
    "HashEmbedder",
    "MockAgentRuntime",
    "MockRuntimeConfig",
    "MockRuntimeError",
    "MockRuntimeErrorSpec",
    "MockToolCall",
    "RecordedReplayRuntime",
    "SyntheticEnvironment",
    "SyntheticInstanceConfig",
    "SyntheticTaskConfig",
    "SyntheticTaskError",
    "SyntheticTaskSuite",
    "collect_events",
]
