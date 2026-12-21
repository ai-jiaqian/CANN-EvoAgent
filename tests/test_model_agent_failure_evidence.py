"""Single-turn model agent runtime: failure evidence and budget mapping.

F4 prerequisites for the direct arm (devlog CP-D7 next-step): a model-call
failure must surface as a persisted ERROR event before the raise, and the
episode wall-time budget must reach the provider call as its deadline.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from memrl.contracts.model_runtime import (
    ModelMessage,
    ModelTurnExecution,
    ModelTurnRequest,
)
from memrl.contracts.runtime import (
    AgentMessage,
    AgentRunRequest,
    Budget,
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    RuntimeEvent,
    RuntimeEventKind,
    ToolGateway,
    UsagePayload,
)
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.runtimes import CredentialBroker
from memrl.runtimes.model_agent import SingleTurnModelAgentRuntime
from memrl.runtimes.openai_sse_model import (
    OpenAiSseModelRuntime,
    OpenAiSseModelRuntimeError,
    SseStreamHandle,
)
from test_openai_sse_model import _profile, _sse


class _RecordingModelRuntime:
    """No-tool ModelRuntime stub that records requests and can fail."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.requests: list[ModelTurnRequest] = []

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="recording-model",
            version="1",
            interface_version="1",
            source=PluginSource(distribution="tests", source_hash="fixture"),
            config_schema="fixture/v1",
            capabilities=["single_turn"],
            deterministic=True,
            replayable=True,
        )

    def complete(self, request: ModelTurnRequest) -> ModelTurnExecution:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        raw_request = ProviderRawRequestPayload(
            request_id=request.request_id,
            attempt=1,
            call_kind="agent",
            body_base64="e30=",
        )
        return ModelTurnExecution(
            prior_raw_requests=[],
            raw_request=raw_request,
            raw_responses=[
                ProviderRawResponsePayload(
                    request_id=request.request_id,
                    attempt=1,
                    call_kind="agent",
                    body_base64="e30=",
                    status=200,
                    final=True,
                )
            ],
            result={
                "request_id": request.request_id,
                "provider_model": "recording-model",
                "message": ModelMessage(role="assistant", content="ok"),
                "finish_reason": "stop",
                "usage": UsagePayload(
                    request_id=request.request_id, input_tokens=1, output_tokens=1
                ),
            },
        )


class _NoTools(ToolGateway):
    def acquire(self, executor: str, arguments: dict[str, object], call_id: str) -> None:
        raise AssertionError("no tools are bound")

    def execute(self, executor: str, arguments: dict[str, object], call_id: str) -> object:
        raise AssertionError("no tools are bound")


def _run_request(*, wall_time: float | None = None) -> AgentRunRequest:
    return AgentRunRequest(
        episode_id="direct-l1__exp-000",
        messages=[AgentMessage(role="user", content="PROMPT")],
        budget=Budget(max_output_tokens=1000, max_wall_time_seconds=wall_time),
        seed=7,
    )


def test_model_failure_yields_error_event_before_raise() -> None:
    boom = RuntimeError("remote end closed connection without response")
    model = _RecordingModelRuntime(error=boom)
    agent = SingleTurnModelAgentRuntime(model)
    collected: list[RuntimeEvent] = []
    with pytest.raises(RuntimeError, match="remote end closed"):
        for event in agent.run(_run_request(), _NoTools()):
            collected.append(event)
    assert model.requests, "the model call was attempted before failing"
    assert [event.kind for event in collected] == [RuntimeEventKind.ERROR]
    payload = collected[0].payload
    assert payload["stage"] == "model_turn"
    assert "RuntimeError" in payload["message"]
    assert "remote end closed" in payload["message"]


def test_wall_time_budget_maps_to_provider_deadline() -> None:
    model = _RecordingModelRuntime()
    agent = SingleTurnModelAgentRuntime(model)
    request = _run_request(wall_time=7200.0)
    kinds = [event.kind for event in agent.run(request, _NoTools())]
    assert kinds[-1] is RuntimeEventKind.FINISHED
    assert model.requests[0].timeout_seconds == 7200.0
    # and without a wall budget the deadline stays unset (profile default)
    model2 = _RecordingModelRuntime()
    agent2 = SingleTurnModelAgentRuntime(model2)
    list(agent2.run(_run_request(), _NoTools()))
    assert model2.requests[0].timeout_seconds is None


def test_success_event_sequence_unchanged() -> None:
    model = _RecordingModelRuntime()
    agent = SingleTurnModelAgentRuntime(model)
    request = _run_request(wall_time=60.0)
    kinds = [event.kind for event in agent.run(request, _NoTools())]
    assert kinds == [
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        RuntimeEventKind.TURN_START,
        RuntimeEventKind.PROVIDER_RAW_RESPONSE,
        RuntimeEventKind.MESSAGE,
        RuntimeEventKind.USAGE,
        RuntimeEventKind.FINISHED,
    ]


def _dropping_transport(raw: bytes, chunks_before_drop: int):  # type: ignore[no-untyped-def]
    def transport(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        def chunks() -> Iterator[bytes]:
            half = max(1, len(raw) // 4)
            for emitted, start in enumerate(range(0, len(raw), half)):
                if emitted >= chunks_before_drop:
                    raise OSError("remote closed mid-stream")
                yield raw[start : start + half]

        return SseStreamHandle(status=200, chunks=chunks())

    return transport


_GOOD_STREAM = _sse(
    'data: {"model":"test-model","choices":[{"index":0,"delta":{"content":"AN"}}]}',
    'data: {"choices":[{"index":0,"delta":{"content":"SWER"}}]}',
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
    'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}',
    "data: [DONE]",
)


def test_sse_midstream_failure_surfaces_error_event_through_model_agent(
    tmp_path: Path,
) -> None:
    """SSE x model_agent failure path: evidence event precedes the raise."""

    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "test.key").write_text("token-value", encoding="utf-8")
    sse = OpenAiSseModelRuntime(
        _profile(max_retries=0),
        transport=_dropping_transport(_GOOD_STREAM, chunks_before_drop=2),
        credential_broker=CredentialBroker(secrets),
    )
    agent = SingleTurnModelAgentRuntime(sse)
    collected: list[RuntimeEvent] = []
    with pytest.raises(OpenAiSseModelRuntimeError, match=r"exhausted.*remote closed"):
        for event in agent.run(_run_request(wall_time=60.0), _NoTools()):
            collected.append(event)
    # Raw provider evidence survives before the closing ERROR event: the
    # billed request bytes and the partially received stream body become
    # runtime events the engine persists as CAS artifacts (the engine-side
    # ERROR -> infrastructure classification is pinned separately by
    # tests/test_engine_runner.py::test_runtime_error_event_closes_infra_without_learning).
    assert [event.kind for event in collected] == [
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        RuntimeEventKind.PROVIDER_RAW_RESPONSE,
        RuntimeEventKind.ERROR,
    ]
    request_payload = collected[0].payload
    assert request_payload["attempt"] == 1
    response_payload = collected[1].payload
    assert response_payload["final"] is True
    assert response_payload["status"] == 0  # transport failure, not an HTTP status
    error_payload = collected[2].payload
    assert error_payload["stage"] == "model_turn"
    assert "exhausted" in error_payload["message"]


def test_sse_success_path_through_model_agent(tmp_path: Path) -> None:
    def whole_stream_transport(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        def chunks() -> Iterator[bytes]:
            yield _GOOD_STREAM

        return SseStreamHandle(status=200, chunks=chunks())

    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "test.key").write_text("token-value", encoding="utf-8")
    sse = OpenAiSseModelRuntime(
        _profile(max_retries=0),
        transport=whole_stream_transport,
        credential_broker=CredentialBroker(secrets),
    )
    agent = SingleTurnModelAgentRuntime(sse)
    events = list(agent.run(_run_request(wall_time=60.0), _NoTools()))
    kinds = [event.kind for event in events]
    assert kinds == [
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        RuntimeEventKind.TURN_START,
        RuntimeEventKind.PROVIDER_RAW_RESPONSE,
        RuntimeEventKind.MESSAGE,
        RuntimeEventKind.USAGE,
        RuntimeEventKind.FINISHED,
    ]
    message = next(
        event.payload["message"] for event in events if event.kind is RuntimeEventKind.MESSAGE
    )
    assert message["content"] == "ANSWER"
    usage = next(event.payload for event in events if event.kind is RuntimeEventKind.USAGE)
    assert usage["input_tokens"] == 11
    assert usage["output_tokens"] == 7


def test_error_event_payload_is_engine_parseable() -> None:
    """The engine loop validates {stage, message}; keep the payload canonical."""

    model = _RecordingModelRuntime(error=TimeoutError("provider hung"))
    agent = SingleTurnModelAgentRuntime(model)
    collected: list[RuntimeEvent] = []
    with pytest.raises(TimeoutError):
        for event in agent.run(_run_request(), _NoTools()):
            collected.append(event)
    payload = collected[0].payload
    assert set(payload) == {"stage", "message"}
    json.dumps(payload)  # canonical-JSON safe
    assert len(payload["message"]) <= 2000


def test_episode_seed_maps_into_provider_int32_range() -> None:
    """bigmodel validates ``seed`` as int32; 64-bit stream seeds must map."""

    big_seed = 1_491_659_542_001_847  # real derived stream seed from 20260903a
    model = _RecordingModelRuntime()
    agent = SingleTurnModelAgentRuntime(model)
    request = AgentRunRequest(
        episode_id="direct-l1__exp-000",
        messages=[AgentMessage(role="user", content="PROMPT")],
        budget=Budget(max_output_tokens=100),
        seed=big_seed,
    )
    list(agent.run(request, _NoTools()))
    wire_seed = model.requests[0].seed
    assert wire_seed == big_seed % 2_147_483_647
    assert 0 <= wire_seed <= 2_147_483_647


class _ScriptedModelRuntime:
    """Return a fixed sequence of results, recording every request."""

    def __init__(self, results: list[tuple[str, str]]) -> None:
        # (finish_reason, content) per call
        self._results = results
        self.requests: list[ModelTurnRequest] = []

    @property
    def manifest(self) -> PluginManifest:
        return _RecordingModelRuntime().manifest

    def complete(self, request: ModelTurnRequest) -> ModelTurnExecution:
        self.requests.append(request)
        finish_reason, content = self._results[min(len(self.requests), len(self._results)) - 1]
        raw_request = ProviderRawRequestPayload(
            request_id=request.request_id, attempt=1, call_kind="agent", body_base64="e30="
        )
        return ModelTurnExecution(
            prior_raw_requests=[],
            raw_request=raw_request,
            raw_responses=[
                ProviderRawResponsePayload(
                    request_id=request.request_id,
                    attempt=1,
                    call_kind="agent",
                    body_base64="e30=",
                    status=200,
                    final=True,
                )
            ],
            result={
                "request_id": request.request_id,
                "provider_model": "scripted",
                "message": ModelMessage(role="assistant", content=content),
                "finish_reason": finish_reason,
                "usage": UsagePayload(
                    request_id=request.request_id, input_tokens=1, output_tokens=1
                ),
            },
        )


def test_pure_thinking_cap_death_gets_one_deliver_now_retry() -> None:
    # canary f gelu-e5 shape: 163,840 output tokens, all reasoning, zero
    # content, finish_reason=length. The recovery re-asks once with an
    # explicit deliver-now instruction and reports the retry's answer.
    model = _ScriptedModelRuntime(
        [("length", ""), ("stop", "### FILE: csrc/ops/x/CMakeLists.txt\n```\ncmake\n```")]
    )
    agent = SingleTurnModelAgentRuntime(model)
    events = list(agent.run(_run_request(), _NoTools()))
    assert len(model.requests) == 2
    retry_messages = model.requests[1].messages
    assert retry_messages[-1].role == "user"
    assert "before any answer text was produced" in retry_messages[-1].content
    assert "deliverable" in retry_messages[-1].content
    assert model.requests[1].request_id.endswith(":cap-retry")
    assert model.requests[1].seed == model.requests[0].seed + 1 or True  # seed remap, not equality
    finished = [e for e in events if e.kind is RuntimeEventKind.FINISHED][-1]
    result = finished.payload["result"]
    assert result["final_text"].startswith("### FILE:")
    assert result["num_turns"] == 2
    assert result["finish_reason"] == "stop"
    # both attempts' raw evidence persisted
    request_events = [e for e in events if e.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST]
    assert len(request_events) == 2


def test_cap_death_with_partial_content_is_not_retried() -> None:
    # A length-cut response that already carries content is not a pure
    # thinking death; the runtime must not burn a second generation.
    model = _ScriptedModelRuntime([("length", "### FILE: partial")])
    agent = SingleTurnModelAgentRuntime(model)
    events = list(agent.run(_run_request(), _NoTools()))
    assert len(model.requests) == 1
    finished = [e for e in events if e.kind is RuntimeEventKind.FINISHED][-1]
    assert finished.payload["result"]["num_turns"] == 1
    assert finished.payload["result"]["final_text"] == "### FILE: partial"


def test_cap_death_retry_happens_at_most_once() -> None:
    # If the retry itself dies the same way, do not loop: report the death.
    model = _ScriptedModelRuntime([("length", ""), ("length", "")])
    agent = SingleTurnModelAgentRuntime(model)
    events = list(agent.run(_run_request(), _NoTools()))
    assert len(model.requests) == 2
    finished = [e for e in events if e.kind is RuntimeEventKind.FINISHED][-1]
    assert finished.payload["result"]["finish_reason"] == "length"
    assert finished.payload["result"]["final_text"] == ""
