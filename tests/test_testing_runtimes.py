"""Mock and recorded runtimes: typed events, correlation, replay fidelity."""

from __future__ import annotations

import base64
import json

import pytest

from memrl.contracts.runtime import (
    AgentRunRequest,
    Budget,
    FinishedPayload,
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    RuntimeEventKind,
    ToolGateway,
    UsagePayload,
)
from memrl.testing.runtimes import (
    MockAgentRuntime,
    MockRuntimeConfig,
    MockRuntimeError,
    MockRuntimeErrorSpec,
    MockToolCall,
    RecordedReplayRuntime,
    collect_events,
)


class StubGateway:
    """ToolGateway double returning deterministic tool output."""

    def __init__(self, output: str = "tool output") -> None:
        self.output = output
        self.calls: list[tuple[str, dict[str, object], str]] = []

    def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
        self.calls.append((name, arguments, call_id))
        return self.output


def _request(episode_id: str = "ep-1") -> AgentRunRequest:
    return AgentRunRequest(
        episode_id=episode_id,
        budget=Budget(max_agent_turns=4),
        seed=7,
    )


def test_mock_satisfies_gateway_protocol() -> None:
    assert isinstance(StubGateway(), ToolGateway)


def test_mock_emits_full_typed_stream() -> None:
    runtime = MockAgentRuntime()
    events = collect_events(runtime, _request(), StubGateway())
    kinds = [event.kind for event in events]
    assert kinds == [
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        RuntimeEventKind.TURN_START,
        RuntimeEventKind.MESSAGE,
        RuntimeEventKind.PROVIDER_RAW_RESPONSE,
        RuntimeEventKind.USAGE,
        RuntimeEventKind.FINISHED,
    ]
    # Every payload validates against its typed model.
    for event in events:
        event.parse_payload()


def test_raw_events_are_correlated_and_base64() -> None:
    events = collect_events(MockAgentRuntime(), _request(), StubGateway())
    request_event = events[0].parse_payload()
    response_event = events[3].parse_payload()
    usage_event = events[4].parse_payload()
    assert isinstance(request_event, ProviderRawRequestPayload)
    assert isinstance(response_event, ProviderRawResponsePayload)
    assert isinstance(usage_event, UsagePayload)
    assert request_event.request_id == response_event.request_id == usage_event.request_id
    assert response_event.final is True
    assert response_event.status == 200
    body = json.loads(base64.b64decode(request_event.body_base64).decode())
    assert body["episode_id"] == "ep-1"
    assert body["seed"] == 7


def test_multi_turn_request_response_usage_correlation() -> None:
    events = collect_events(
        MockAgentRuntime(MockRuntimeConfig(turns=3)),
        _request(),
        StubGateway(),
    )
    request_ids = [
        ProviderRawRequestPayload.model_validate(event.payload).request_id
        for event in events
        if event.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST
    ]
    response_ids = [
        ProviderRawResponsePayload.model_validate(event.payload).request_id
        for event in events
        if event.kind is RuntimeEventKind.PROVIDER_RAW_RESPONSE
    ]
    usage_ids = [
        UsagePayload.model_validate(event.payload).request_id
        for event in events
        if event.kind is RuntimeEventKind.USAGE
    ]
    assert len(set(request_ids)) == 3
    assert request_ids == response_ids == usage_ids


def test_mock_is_deterministic() -> None:
    runtime = MockAgentRuntime()
    first = collect_events(runtime, _request(), StubGateway())
    second = collect_events(MockAgentRuntime(), _request(), StubGateway())
    assert [e.model_dump(mode="json") for e in first] == [e.model_dump(mode="json") for e in second]


def test_tool_calls_flow_through_gateway_with_call_ids() -> None:
    config = MockRuntimeConfig(
        tool_calls=[MockToolCall(tool_name="lookup_hint", arguments={"query": "x"})]
    )
    gateway = StubGateway(output="hint")
    events = collect_events(MockAgentRuntime(config), _request(), gateway)
    assert gateway.calls == [("lookup_hint", {"query": "x"}, "ep-1:mock-call:1:1")]
    kinds = [event.kind for event in events]
    assert RuntimeEventKind.TOOL_REQUEST in kinds
    assert RuntimeEventKind.TOOL_RESULT in kinds
    result_index = kinds.index(RuntimeEventKind.TOOL_RESULT)
    assert events[result_index].payload["output_text"] == "hint"


def test_finished_carries_agent_result() -> None:
    config = MockRuntimeConfig(final_text="done", turns=2)
    events = collect_events(MockAgentRuntime(config), _request(), StubGateway())
    finished = events[-1].parse_payload()
    assert isinstance(finished, FinishedPayload)
    assert finished.result.final_text == "done"
    assert finished.result.num_turns == 2
    assert finished.result.episode_id == "ep-1"


def test_missing_raw_transport_scenario() -> None:
    config = MockRuntimeConfig(emit_raw_transport=False)
    events = collect_events(MockAgentRuntime(config), _request(), StubGateway())
    kinds = [event.kind for event in events]
    assert RuntimeEventKind.PROVIDER_RAW_REQUEST not in kinds
    assert RuntimeEventKind.PROVIDER_RAW_RESPONSE not in kinds
    assert kinds[-1] is RuntimeEventKind.FINISHED


def test_missing_terminal_response_scenario() -> None:
    config = MockRuntimeConfig(emit_terminal_response=False)
    events = collect_events(MockAgentRuntime(config), _request(), StubGateway())
    responses = [
        e.parse_payload() for e in events if e.kind is RuntimeEventKind.PROVIDER_RAW_RESPONSE
    ]
    assert len(responses) == 1
    assert responses[0].final is False


def test_runtime_error_scenario_has_no_finished() -> None:
    config = MockRuntimeConfig(
        fail_with_error=MockRuntimeErrorSpec(stage="provider", message="gateway 5xx")
    )
    events = collect_events(MockAgentRuntime(config), _request(), StubGateway())
    kinds = [event.kind for event in events]
    assert kinds[-1] is RuntimeEventKind.ERROR
    assert RuntimeEventKind.FINISHED not in kinds
    assert events[-1].payload["stage"] == "provider"


def test_recorded_replay_matches_mock_byte_for_byte() -> None:
    config = MockRuntimeConfig(
        tool_calls=[MockToolCall(tool_name="lookup_hint", arguments={"query": "x"})]
    )
    request = _request()
    recording_gateway = StubGateway(output="hint")
    recorded = RecordedReplayRuntime.record(MockAgentRuntime(config), request, recording_gateway)
    replay_gateway = StubGateway(output="hint")
    replayed = collect_events(recorded, request, replay_gateway)  # type: ignore[arg-type]
    original = collect_events(MockAgentRuntime(config), request, StubGateway(output="hint"))
    assert [e.model_dump(mode="json") for e in replayed] == [
        e.model_dump(mode="json") for e in original
    ]
    # Replay drove the gateway with the recorded call id.
    assert replay_gateway.calls == [("lookup_hint", {"query": "x"}, "ep-1:mock-call:1:1")]


def test_recorded_replay_fails_on_tool_divergence() -> None:
    config = MockRuntimeConfig(
        tool_calls=[MockToolCall(tool_name="lookup_hint", arguments={"query": "x"})]
    )
    request = _request()
    recorded = RecordedReplayRuntime.record(
        MockAgentRuntime(config), request, StubGateway(output="hint")
    )
    with pytest.raises(MockRuntimeError, match="diverged"):
        collect_events(recorded, request, StubGateway(output="DIFFERENT"))  # type: ignore[arg-type]


def test_recorded_replay_unknown_episode_fails_closed() -> None:
    recorded = RecordedReplayRuntime({})
    with pytest.raises(MockRuntimeError, match="no recorded events"):
        collect_events(recorded, _request(), StubGateway())  # type: ignore[arg-type]


def test_runtime_manifests_declare_determinism() -> None:
    assert MockAgentRuntime().manifest.deterministic is True
    assert RecordedReplayRuntime({}).manifest.replayable is True
    assert "raw_transport_logging" in MockAgentRuntime().manifest.capabilities
    assert "raw_transport_logging" in RecordedReplayRuntime({}).manifest.capabilities
    assert "tools" in RecordedReplayRuntime({}).manifest.capabilities
    assert "usage" in RecordedReplayRuntime({}).manifest.capabilities
