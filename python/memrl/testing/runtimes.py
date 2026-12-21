"""Deterministic mock and recorded-replay agent runtimes.

``MockAgentRuntime`` emits the full typed ``RuntimeEvent`` stream
(request-correlated raw provider events, typed usage, tool calls through
the Engine ``ToolGateway``, one terminal ``FINISHED``) with every byte a
pure function of the ``AgentRunRequest`` and its config — no wall-clock,
no RNG, no global state. It exists so M3 runner tests can drive the full
episode lifecycle deterministically.

``RecordedReplayRuntime`` replays a previously recorded event list
byte-identically for one episode (Recorded Agent Replay, architecture
section 16). It validates tool results against the recorded transcript and
fails closed on any divergence; it never makes model calls and never
claims counterfactual outcomes.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Iterator
from typing import Literal

from pydantic import Field

from memrl.contracts.runtime import (
    AgentResult,
    AgentRunRequest,
    RuntimeEvent,
    RuntimeEventKind,
    ToolGateway,
    ToolRequestPayload,
    ToolResultPayload,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.plugin import PluginManifest, PluginSource

PLUGIN_VERSION = "0.1.0"
INTERFACE_VERSION = "1"


class MockRuntimeError(Exception):
    """Mock runtime configuration or contract violation (fail-closed)."""


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _request_id(episode_id: str, ordinal: int) -> str:
    return hashlib.sha256(f"mock-request:{episode_id}:{ordinal}".encode()).hexdigest()[:32]


class MockToolCall(StrictModel):
    """One tool call the mock runtime performs during its turn."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    tool_name: str = Field(min_length=1)
    arguments: dict[str, object] = Field(default_factory=dict)


class MockRuntimeErrorSpec(StrictModel):
    """Config-driven runtime error emission (ERROR event instead of FINISHED)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    stage: str = Field(min_length=1)
    message: str = Field(min_length=1)


class MockRuntimeConfig(StrictModel):
    """Behavior knobs for the deterministic mock runtime."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    final_text: str = "mock answer"
    turns: int = Field(default=1, ge=1)
    input_tokens_per_turn: int = Field(default=8, ge=0)
    output_tokens_per_turn: int = Field(default=4, ge=0)
    tool_calls: list[MockToolCall] = Field(default_factory=list)
    compact_after_turn: int | None = Field(default=None, ge=1)
    emit_raw_transport: bool = True
    emit_terminal_response: bool = True
    emit_usage: bool = True
    fail_with_error: MockRuntimeErrorSpec | None = None


class MockAgentRuntime:
    """Deterministic ``AgentRuntime`` emitting typed events per contracts.

    Fresh session per ``run()`` call: the runtime keeps no cross-episode
    state, and every emitted payload derives from the request (episode id,
    seed, messages, memory context) and the immutable config.
    """

    component_id = "mock_agent_runtime_v1"

    def __init__(self, config: MockRuntimeConfig | None = None) -> None:
        self._config = config if config is not None else MockRuntimeConfig()

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="mock-runtime",
            version=PLUGIN_VERSION,
            interface_version=INTERFACE_VERSION,
            source=PluginSource(distribution="memrl.testing", source_hash="in-tree"),
            config_schema="mock_runtime_config/v1",
            capabilities=["raw_transport_logging", "tools", "usage"],
            deterministic=True,
            replayable=True,
            required_artifact_schemas=[],
        )

    @property
    def config(self) -> MockRuntimeConfig:
        return self._config

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[RuntimeEvent]:
        """Yield the deterministic event stream for one episode."""
        config = self._config
        episode_id = request.episode_id

        first_turn = request.resume_turn_offset + 1
        for turn in range(first_turn, first_turn + config.turns):
            request_id = _request_id(episode_id, turn)
            if config.emit_raw_transport:
                body = canonical_json(
                    {
                        "model": "mock-model",
                        "episode_id": episode_id,
                        "turn": turn,
                        "seed": request.seed,
                        "messages": [m.model_dump(mode="json") for m in request.messages],
                        "memory_context": (
                            request.memory_context.model_dump(mode="json")
                            if request.memory_context is not None
                            else None
                        ),
                    }
                )
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                    payload={
                        "request_id": request_id,
                        "attempt": 1,
                        "body_base64": _b64(body),
                    },
                )
            yield RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": turn})

            for call_index, tool_call in enumerate(config.tool_calls, start=1):
                call_id = f"{episode_id}:mock-call:{turn}:{call_index}"
                yield RuntimeEvent(
                    kind=RuntimeEventKind.TOOL_REQUEST,
                    payload=ToolRequestPayload(
                        call_id=call_id,
                        tool_name=tool_call.tool_name,
                        arguments=dict(tool_call.arguments),
                    ).model_dump(mode="json"),
                )
                output_text = tool_gateway.call(
                    tool_call.tool_name, dict(tool_call.arguments), call_id=call_id
                )
                yield RuntimeEvent(
                    kind=RuntimeEventKind.TOOL_RESULT,
                    payload=ToolResultPayload(call_id=call_id, output_text=output_text).model_dump(
                        mode="json"
                    ),
                )

            yield RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE,
                payload={
                    "message": {
                        "role": "assistant",
                        "content": config.final_text,
                        "tool_call_id": None,
                    }
                },
            )
            if config.emit_raw_transport:
                response_body = canonical_json(
                    {
                        "request_id": request_id,
                        "turn": turn,
                        "content": config.final_text,
                        "finish_reason": "stop",
                    }
                )
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                    payload={
                        "request_id": request_id,
                        "attempt": 1,
                        "body_base64": _b64(response_body),
                        "status": 200,
                        "final": config.emit_terminal_response,
                    },
                )
            if config.emit_usage:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.USAGE,
                    payload={
                        "request_id": request_id,
                        "input_tokens": config.input_tokens_per_turn,
                        "output_tokens": config.output_tokens_per_turn,
                    },
                )

            if config.compact_after_turn == turn:
                compaction_id = f"{episode_id}:mock-compaction:1"
                summary = f"summary after turn {turn}: {config.final_text}"
                yield RuntimeEvent(
                    kind=RuntimeEventKind.COMPACTION_START,
                    payload={"compaction_index": 1, "reason": "threshold"},
                )
                if config.emit_raw_transport:
                    yield RuntimeEvent(
                        kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                        payload={
                            "request_id": compaction_id,
                            "attempt": 1,
                            "call_kind": "compaction",
                            "call_index": 1,
                            "body_base64": _b64("summarize trajectory"),
                        },
                    )
                    yield RuntimeEvent(
                        kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                        payload={
                            "request_id": compaction_id,
                            "attempt": 1,
                            "call_kind": "compaction",
                            "call_index": 1,
                            "body_base64": _b64(summary),
                            "status": 200,
                            "final": True,
                        },
                    )
                if config.emit_usage:
                    yield RuntimeEvent(
                        kind=RuntimeEventKind.USAGE,
                        payload={
                            "request_id": compaction_id,
                            "call_kind": "compaction",
                            "call_index": 1,
                            "input_tokens": 6,
                            "output_tokens": 3,
                        },
                    )
                yield RuntimeEvent(
                    kind=RuntimeEventKind.COMPACTION_END,
                    payload={
                        "compaction_index": 1,
                        "reason": "threshold",
                        "successful": True,
                        "aborted": False,
                        "will_retry": False,
                        "summary": summary,
                        "first_kept_entry_id": f"entry-{turn}",
                        "tokens_before": 220000,
                        "estimated_tokens_after": 30000,
                    },
                )

        if config.fail_with_error is not None:
            yield RuntimeEvent(
                kind=RuntimeEventKind.ERROR,
                payload={
                    "stage": config.fail_with_error.stage,
                    "message": config.fail_with_error.message,
                },
            )
            return

        yield RuntimeEvent(
            kind=RuntimeEventKind.FINISHED,
            payload={
                "result": AgentResult(
                    episode_id=episode_id,
                    final_text=config.final_text,
                    num_turns=request.resume_turn_offset + config.turns,
                    finish_reason="stop",
                ).model_dump(mode="json")
            },
        )


class RecordedReplayRuntime:
    """Replay one episode's recorded events byte-identically.

    Tool requests drive the Engine ``ToolGateway`` with the recorded
    ``call_id`` and the returned text must equal the recorded tool result;
    any divergence raises (fail-closed), because the replay would no longer
    be evidence-identical. This is re-execution evidence, never a
    counterfactual claim (architecture section 16).
    """

    component_id = "recorded_replay_runtime_v1"

    def __init__(self, recorded: dict[str, list[RuntimeEvent]]) -> None:
        self._recorded = {key: list(events) for key, events in recorded.items()}

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="recorded-replay-runtime",
            version=PLUGIN_VERSION,
            interface_version=INTERFACE_VERSION,
            source=PluginSource(distribution="memrl.testing", source_hash="in-tree"),
            config_schema="recorded_replay/v1",
            capabilities=["replay", "raw_transport_logging", "tools", "usage"],
            deterministic=True,
            replayable=True,
            required_artifact_schemas=[],
        )

    @classmethod
    def record(
        cls, runtime: MockAgentRuntime, request: AgentRunRequest, tool_gateway: ToolGateway
    ) -> RecordedReplayRuntime:
        """Capture one mock run into a replayable transcript."""
        events = list(runtime.run(request, tool_gateway))
        return cls({request.episode_id: events})

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[RuntimeEvent]:
        events = self._recorded.get(request.episode_id)
        if events is None:
            raise MockRuntimeError(f"no recorded events for episode {request.episode_id!r}")
        pending_tools: dict[str, str] = {}
        for event in events:
            if event.kind is RuntimeEventKind.TOOL_REQUEST:
                request_payload = ToolRequestPayload.model_validate(event.payload)
                output = tool_gateway.call(
                    request_payload.tool_name,
                    request_payload.arguments,
                    call_id=request_payload.call_id,
                )
                pending_tools[request_payload.call_id] = output
            elif event.kind is RuntimeEventKind.TOOL_RESULT:
                result_payload = ToolResultPayload.model_validate(event.payload)
                actual = pending_tools.pop(result_payload.call_id, None)
                if actual is None:
                    raise MockRuntimeError(
                        f"recorded tool result {result_payload.call_id!r} has no request"
                    )
                if actual != result_payload.output_text:
                    raise MockRuntimeError(
                        f"recorded tool result {result_payload.call_id!r} diverged: "
                        f"expected {result_payload.output_text!r}, got {actual!r}"
                    )
            yield event
        if pending_tools:
            raise MockRuntimeError(f"tool calls without recorded results: {sorted(pending_tools)}")


def collect_events(
    runtime: MockAgentRuntime, request: AgentRunRequest, tool_gateway: ToolGateway
) -> list[RuntimeEvent]:
    """Drain a mock run into a list (test convenience)."""
    return list(runtime.run(request, tool_gateway))
