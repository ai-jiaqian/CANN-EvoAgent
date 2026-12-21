"""Typed runtime event payloads: validation, correlation, exhaustiveness."""

from __future__ import annotations

import base64
from typing import Any

import pytest
from pydantic import ValidationError

from memrl.contracts.runtime import (
    RUNTIME_PAYLOAD_MODELS,
    AgentMessagePayload,
    AgentResult,
    CompactionEndPayload,
    CompactionStartPayload,
    FinishedPayload,
    ProviderAbortPayload,
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    ProviderTimeoutPayload,
    RuntimeErrorPayload,
    RuntimeEvent,
    RuntimeEventKind,
    ToolRequestPayload,
    ToolResultPayload,
    TurnStartPayload,
    UsagePayload,
    parse_runtime_payload,
)

_B64 = base64.b64encode(b'{"model":"k3"}').decode("ascii")


def test_payload_model_registry_is_exhaustive() -> None:
    """Every RuntimeEventKind has exactly one typed payload model."""
    assert set(RUNTIME_PAYLOAD_MODELS) == set(RuntimeEventKind)


def _example_payload(kind: RuntimeEventKind) -> dict[str, Any]:
    if kind is RuntimeEventKind.PROVIDER_RAW_REQUEST:
        return {"request_id": "req-1", "attempt": 1, "body_base64": _B64}
    if kind is RuntimeEventKind.PROVIDER_RAW_RESPONSE:
        return {
            "request_id": "req-1",
            "attempt": 1,
            "body_base64": _B64,
            "status": 200,
            "final": True,
        }
    if kind is RuntimeEventKind.PROVIDER_TIMEOUT:
        return {
            "request_id": "req-1",
            "attempt": 1,
            "timeout_seconds": 160.0,
            "reason": "episode_deadline",
        }
    if kind is RuntimeEventKind.PROVIDER_ABORT:
        return {"request_id": "req-1", "attempt": 1, "reason": "caller_abort"}
    if kind is RuntimeEventKind.TURN_START:
        return {"turn_index": 1}
    if kind is RuntimeEventKind.COMPACTION_START:
        return {"compaction_index": 1, "reason": "threshold"}
    if kind is RuntimeEventKind.COMPACTION_END:
        return {
            "compaction_index": 1,
            "reason": "threshold",
            "successful": True,
            "aborted": False,
            "will_retry": False,
            "summary": "kept facts",
            "first_kept_entry_id": "entry-7",
            "tokens_before": 220000,
            "estimated_tokens_after": 30000,
            "error_message": None,
        }
    if kind is RuntimeEventKind.MESSAGE:
        return {"message": {"role": "assistant", "content": "hi", "tool_call_id": None}}
    if kind is RuntimeEventKind.TOOL_REQUEST:
        return {"call_id": "ep-1:tool:1", "tool_name": "read", "arguments": {}}
    if kind is RuntimeEventKind.TOOL_RESULT:
        return {"call_id": "ep-1:tool:1", "output_text": "ok"}
    if kind is RuntimeEventKind.USAGE:
        return {"request_id": "req-1", "input_tokens": 3, "output_tokens": 4}
    if kind is RuntimeEventKind.FINISHED:
        return {
            "result": {
                "episode_id": "ep-1",
                "final_text": "done",
                "num_turns": 1,
                "finish_reason": "stop",
            }
        }
    if kind is RuntimeEventKind.ERROR:
        return {"stage": "run", "message": "boom"}
    raise AssertionError(f"unhandled kind {kind}")  # pragma: no cover


@pytest.mark.parametrize("kind", list(RuntimeEventKind))
def test_every_kind_roundtrips_through_typed_model(kind: RuntimeEventKind) -> None:
    parsed = parse_runtime_payload(kind, _example_payload(kind))
    assert parsed.schema_version == 1
    event = RuntimeEvent(kind=kind, payload=_example_payload(kind))
    assert event.parse_payload() == parsed


def test_raw_request_payload_decodes_exact_bytes() -> None:
    parsed = parse_runtime_payload(
        RuntimeEventKind.PROVIDER_RAW_REQUEST,
        {"request_id": "req-1", "attempt": 1, "body_base64": _B64},
    )
    assert isinstance(parsed, ProviderRawRequestPayload)
    assert parsed.request_id == "req-1"
    assert parsed.body_bytes() == b'{"model":"k3"}'


def test_raw_response_payload_terminal_flag_and_correlation() -> None:
    chunk = parse_runtime_payload(
        RuntimeEventKind.PROVIDER_RAW_RESPONSE,
        {"request_id": "req-1", "attempt": 1, "body_base64": _B64, "final": False},
    )
    assert isinstance(chunk, ProviderRawResponsePayload)
    assert chunk.final is False
    terminal = ProviderRawResponsePayload(
        request_id="req-1", attempt=1, body_base64=_B64, status=200, final=True
    )
    assert terminal.final is True
    assert terminal.body_bytes() == b'{"model":"k3"}'


@pytest.mark.parametrize(
    ("payload_type", "required"),
    [
        (ProviderRawRequestPayload, {"request_id": "r", "attempt": 1, "body_base64": _B64}),
        (
            ProviderRawResponsePayload,
            {"request_id": "r", "attempt": 1, "body_base64": _B64, "final": True},
        ),
        (UsagePayload, {"request_id": "r", "input_tokens": 1, "output_tokens": 2}),
    ],
)
def test_provider_session_identity_is_optional_but_atomic(
    payload_type: Any, required: dict[str, object]
) -> None:
    legacy = payload_type(**required)
    assert legacy.provider_session_id is None
    current = payload_type(
        **required,
        provider_session_id="ep:provider-session:main",
        provider_session_kind="main",
    )
    assert current.provider_session_kind == "main"
    with pytest.raises(ValidationError, match="Session identity"):
        payload_type(
            **required,
            provider_session_id="ep:provider-session:main",
        )


def test_provider_timeout_payload_is_a_typed_terminal_transport_state() -> None:
    parsed = parse_runtime_payload(
        RuntimeEventKind.PROVIDER_TIMEOUT,
        _example_payload(RuntimeEventKind.PROVIDER_TIMEOUT),
    )
    assert isinstance(parsed, ProviderTimeoutPayload)
    assert parsed.timeout_seconds == 160.0


def test_provider_timeout_payload_accepts_request_deadline_reason() -> None:
    parsed = parse_runtime_payload(
        RuntimeEventKind.PROVIDER_TIMEOUT,
        {
            "request_id": "request-1",
            "attempt": 1,
            "timeout_seconds": 600.0,
            "reason": "request_deadline",
        },
    )

    assert isinstance(parsed, ProviderTimeoutPayload)
    assert parsed.reason == "request_deadline"


def test_provider_abort_payload_is_a_typed_terminal_transport_state() -> None:
    parsed = parse_runtime_payload(
        RuntimeEventKind.PROVIDER_ABORT,
        _example_payload(RuntimeEventKind.PROVIDER_ABORT),
    )
    assert isinstance(parsed, ProviderAbortPayload)
    assert parsed.reason == "caller_abort"
    with pytest.raises(ValidationError):
        parse_runtime_payload(
            RuntimeEventKind.PROVIDER_ABORT,
            {"request_id": "req-1", "attempt": 1, "reason": "unclassified"},
        )


def test_raw_payloads_require_request_id_and_terminal_flag() -> None:
    with pytest.raises(ValidationError):
        ProviderRawRequestPayload(attempt=1, body_base64=_B64)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ProviderRawResponsePayload(  # missing required ``final``
            request_id="req-1", attempt=1, body_base64=_B64
        )  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ProviderRawResponsePayload(request_id="", attempt=1, body_base64=_B64, final=True)


def test_raw_payloads_reject_invalid_base64() -> None:
    with pytest.raises(ValidationError, match="base64"):
        ProviderRawRequestPayload(request_id="r", attempt=1, body_base64="not!base64")
    with pytest.raises(ValidationError, match="base64"):
        ProviderRawResponsePayload(request_id="r", attempt=1, body_base64="not!base64", final=True)


def test_usage_payload_requires_request_id() -> None:
    parsed = parse_runtime_payload(
        RuntimeEventKind.USAGE, {"request_id": "req-1", "input_tokens": 12, "output_tokens": 34}
    )
    assert isinstance(parsed, UsagePayload)
    assert parsed.request_id == "req-1"
    with pytest.raises(ValidationError):
        UsagePayload(input_tokens=1, output_tokens=2)  # type: ignore[call-arg]


def test_tool_and_message_payloads() -> None:
    request = parse_runtime_payload(
        RuntimeEventKind.TOOL_REQUEST,
        {"call_id": "ep-1:tool:1", "tool_name": "read_file", "arguments": {"path": "x"}},
    )
    assert isinstance(request, ToolRequestPayload)
    assert request.tool_name == "read_file"

    result = parse_runtime_payload(
        RuntimeEventKind.TOOL_RESULT, {"call_id": "ep-1:tool:1", "output_text": "data"}
    )
    assert isinstance(result, ToolResultPayload)

    message = parse_runtime_payload(
        RuntimeEventKind.MESSAGE,
        {"message": {"role": "assistant", "content": "done", "tool_call_id": None}},
    )
    assert isinstance(message, AgentMessagePayload)
    assert message.message.role == "assistant"


def test_turn_start_and_error_payloads() -> None:
    turn = parse_runtime_payload(RuntimeEventKind.TURN_START, {"turn_index": 2})
    assert isinstance(turn, TurnStartPayload)
    assert turn.turn_index == 2
    error = parse_runtime_payload(RuntimeEventKind.ERROR, {"stage": "run", "message": "timeout"})
    assert isinstance(error, RuntimeErrorPayload)
    assert error.stage == "run"


def test_compaction_payload_requires_auditable_success_evidence() -> None:
    start = parse_runtime_payload(
        RuntimeEventKind.COMPACTION_START,
        {"compaction_index": 2, "reason": "overflow"},
    )
    assert isinstance(start, CompactionStartPayload)
    end = parse_runtime_payload(
        RuntimeEventKind.COMPACTION_END,
        {
            "compaction_index": 2,
            "reason": "overflow",
            "successful": True,
            "aborted": False,
            "will_retry": True,
            "summary": "summary",
            "first_kept_entry_id": "entry-2",
            "tokens_before": 250000,
            "estimated_tokens_after": 28000,
        },
    )
    assert isinstance(end, CompactionEndPayload)
    with pytest.raises(ValidationError, match="requires summary"):
        parse_runtime_payload(
            RuntimeEventKind.COMPACTION_END,
            {
                "compaction_index": 2,
                "reason": "overflow",
                "successful": True,
                "aborted": False,
                "will_retry": True,
            },
        )
    with pytest.raises(ValidationError, match="requires aborted=true or an error"):
        CompactionEndPayload(
            compaction_index=2,
            reason="overflow",
            successful=False,
            aborted=False,
            will_retry=False,
        )


def test_compaction_usage_requires_call_index() -> None:
    with pytest.raises(ValidationError, match="requires call_index"):
        UsagePayload(
            request_id="ep:provider:compaction:1:stream:1:attempt:1",
            call_kind="compaction",
            input_tokens=12,
            output_tokens=3,
        )


def test_finished_payload_wraps_agent_result() -> None:
    finished = parse_runtime_payload(
        RuntimeEventKind.FINISHED,
        {
            "result": {
                "episode_id": "ep-1",
                "final_text": "ok",
                "num_turns": 2,
                "finish_reason": "stop",
            }
        },
    )
    assert isinstance(finished, FinishedPayload)
    assert isinstance(finished.result, AgentResult)
    assert finished.result.finish_reason == "stop"


def test_invalid_payload_fails_closed() -> None:
    with pytest.raises(ValidationError):
        parse_runtime_payload(
            RuntimeEventKind.USAGE, {"request_id": "r", "input_tokens": -1, "output_tokens": 0}
        )
    with pytest.raises(ValidationError):
        parse_runtime_payload(RuntimeEventKind.USAGE, {"request_id": "r", "input_tokens": 1})
    with pytest.raises(ValidationError):
        parse_runtime_payload(RuntimeEventKind.TOOL_REQUEST, {"call_id": "", "tool_name": "x"})
    with pytest.raises(ValidationError):
        parse_runtime_payload(RuntimeEventKind.TURN_START, {"turn_index": 0})
