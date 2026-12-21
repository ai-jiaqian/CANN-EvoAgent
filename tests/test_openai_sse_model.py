"""Offline contracts for the streaming OpenAI SSE ModelRuntime."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from memrl.contracts.model_runtime import (
    ModelMessage,
    ModelTurnRequest,
    ModelTurnTimeoutError,
)
from memrl.runtimes import (
    CredentialBroker,
    OpenAiCompatibleProfile,
    OpenAiModelRuntime,
    OpenAiSseModelRuntime,
    OpenAiSseModelRuntimeError,
)
from memrl.runtimes.openai_sse_model import (
    SseHttpError,
    SseStreamHandle,
    build_stream_body,
    parse_sse_stream,
)


def _profile(*, max_retries: int = 3, thinking_level: str | None = None) -> OpenAiCompatibleProfile:
    payload: dict[str, object] = {
        "schema_version": 1,
        "profile_id": "sse-test-profile",
        "provider": {
            "schema_version": 1,
            "id": "sse-test-provider",
            "base_url": "http://127.0.0.1:18011/v1",
            "auth_mode": "bearer",
            "credential_id": "test.key",
            "auth_header": True,
        },
        "model": {
            "schema_version": 1,
            "id": "test-model",
            "context_window": 131072,
            "max_tokens": 65536,
            "reasoning": True,
            "compat": {
                "schema_version": 1,
                "supports_developer_role": False,
                "supports_reasoning_effort": True,
                "supports_usage_in_streaming": True,
                "max_tokens_field": "max_tokens",
                "thinking_format": "deepseek",
                "requires_reasoning_content_on_assistant_messages": True,
                "supports_strict_mode": False,
            },
        },
        "transport": {
            "schema_version": 1,
            "request_timeout_seconds": 60.0,
            "max_retries": max_retries,
            "redirect_policy": "none",
        },
        "generation": {
            "schema_version": 1,
            "temperature": 0.0,
            "seed_mode": "payload-hook",
            "thinking_enabled": True,
        },
    }
    if thinking_level is not None:
        generation = cast(dict[str, object], payload["generation"])
        generation["thinking_level"] = thinking_level
    return OpenAiCompatibleProfile.model_validate(payload)


def _request(**overrides: object) -> ModelTurnRequest:
    payload: dict[str, object] = {
        "request_id": "direct-l1__exp-000:provider:1:attempt:1",
        "episode_id": "direct-l1__exp-000",
        "messages": [ModelMessage(role="user", content="PROMPT")],
        "seed": 7,
        "max_output_tokens": 1000,
        "timeout_seconds": 60.0,
    }
    payload.update(overrides)
    return ModelTurnRequest(**payload)  # type: ignore[arg-type]


def _sse(*events: str) -> bytes:
    return ("\n\n".join(events) + "\n\n").encode("utf-8")


def test_stream_body_matches_nonstreamed_plus_stream_flag() -> None:
    profile = _profile()
    request = _request()
    streamed = json.loads(build_stream_body(profile, request))
    nonstreamed = json.loads(OpenAiModelRuntime(profile)._body(request))
    assert streamed["stream"] is True
    assert nonstreamed["stream"] is False
    assert {**nonstreamed, "stream": True} == streamed


def test_deepseek_thinking_level_on_wire() -> None:
    """A declared level rides as thinking.level; absent stays byte-identical."""

    request = _request()
    assert json.loads(build_stream_body(_profile(), request))["thinking"] == {"type": "enabled"}
    leveled = json.loads(build_stream_body(_profile(thinking_level="max"), request))["thinking"]
    assert leveled == {"type": "enabled", "level": "max"}
    # The non-streamed runtime mirrors the same body apart from stream.
    assert json.loads(OpenAiModelRuntime(_profile(thinking_level="max"))._body(request))[
        "thinking"
    ] == {"type": "enabled", "level": "max"}


def test_thinking_level_requires_deepseek_format_and_enabled() -> None:
    payload = json.loads(_profile(thinking_level="max").model_dump_json())
    payload["model"]["compat"]["thinking_format"] = "openai"
    with pytest.raises(ValidationError, match=r"deepseek-format"):
        OpenAiCompatibleProfile.model_validate(payload)
    disabled = json.loads(_profile(thinking_level="max").model_dump_json())
    disabled["generation"]["thinking_enabled"] = False
    with pytest.raises(ValidationError, match="thinking_level requires thinking_enabled"):
        OpenAiCompatibleProfile.model_validate(disabled)


def test_request_validator_pins_thinking_level() -> None:
    from memrl.runtimes.openai_profile import validate_openai_request_body

    profile = _profile(thinking_level="max")
    body = build_stream_body(profile, _request())
    validate_openai_request_body(body, profile=profile, seed=7, max_output_tokens=1000)
    tampered = json.loads(body)
    tampered["thinking"]["level"] = "low"
    with pytest.raises(ValueError, match=r"thinking\.level"):
        validate_openai_request_body(
            json.dumps(tampered).encode(), profile=profile, seed=7, max_output_tokens=1000
        )
    missing = json.loads(body)
    del missing["thinking"]["level"]
    with pytest.raises(ValueError, match=r"thinking\.level"):
        validate_openai_request_body(
            json.dumps(missing).encode(), profile=profile, seed=7, max_output_tokens=1000
        )
    # A level-less profile keeps accepting the historical level-less body.
    levelless = _profile()
    validate_openai_request_body(
        build_stream_body(levelless, _request()),
        profile=levelless,
        seed=7,
        max_output_tokens=1000,
    )


def test_parse_sse_accumulates_and_fail_closed() -> None:
    good = _sse(
        'data: {"model":"test-model","choices":[{"index":0,"delta":{"reasoning_content":"th"}}]}',
        'data: {"choices":[{"index":0,"delta":{"content":"ANS"}}]}',
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}',
        "data: [DONE]",
    )
    message, finish_reason, usage = parse_sse_stream(good, expected_model="test-model")
    assert message.content == "ANS"
    assert message.reasoning_content == "th"
    assert finish_reason == "stop"
    assert usage == (11, 7)

    no_done = _sse('data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}')
    with pytest.raises(Exception, match="without \\[DONE\\]"):
        parse_sse_stream(no_done, expected_model="test-model")
    no_usage = _sse(
        'data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}',
        "data: [DONE]",
    )
    with pytest.raises(Exception, match="no usage"):
        parse_sse_stream(no_usage, expected_model="test-model")
    wrong_model = _sse(
        'data: {"model":"other","choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}',
        'data: {"usage":{"prompt_tokens":1,"completion_tokens":1}}',
        "data: [DONE]",
    )
    with pytest.raises(Exception, match="does not match"):
        parse_sse_stream(wrong_model, expected_model="test-model")
    provider_error = _sse('data: {"error": {"message": "rate limited"}}')
    with pytest.raises(Exception, match="provider stream error"):
        parse_sse_stream(provider_error, expected_model="test-model")


def test_parse_sse_accepts_vllm_reasoning_field() -> None:
    """vLLM streams name the reasoning delta ``reasoning`` (bigmodel uses
    ``reasoning_content``); the parser must capture both shapes."""
    stream = _sse(
        'data: {"model":"GLM-5.3-W4A8","choices":[{"index":0,"delta":{"reasoning":"th"}}]}',
        'data: {"choices":[{"index":0,"delta":{"reasoning":" ink"}}]}',
        'data: {"choices":[{"index":0,"delta":{"content":"ANS"}}]}',
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}',
        "data: [DONE]",
    )
    message, finish_reason, usage = parse_sse_stream(stream, expected_model="GLM-5.3-W4A8")
    assert message.content == "ANS"
    assert message.reasoning_content == "th ink"
    assert finish_reason == "stop"
    assert usage == (11, 7)


def _fake_transport(raw: bytes, chunks_before_drop: int | None = None):  # type: ignore[no-untyped-def]
    state = {"calls": 0}

    def transport(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        state["calls"] += 1

        def chunks() -> Iterator[bytes]:
            half = max(1, len(raw) // 3)
            for emitted, start in enumerate(range(0, len(raw), half)):
                if chunks_before_drop is not None and emitted >= chunks_before_drop:
                    raise OSError("remote closed")
                yield raw[start : start + half]

        return SseStreamHandle(status=200, chunks=chunks())

    return transport, state


def _broker(tmp_path: Path) -> CredentialBroker:
    secrets = tmp_path / "secrets"
    secrets.mkdir(exist_ok=True)
    (secrets / "test.key").write_text("token-value", encoding="utf-8")
    return CredentialBroker(secrets)


_GOOD_STREAM = _sse(
    'data: {"model":"test-model","choices":[{"index":0,"delta":{"content":"OFF"}}]}',
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
    'data: {"usage":{"prompt_tokens":3,"completion_tokens":1}}',
    "data: [DONE]",
)


def test_complete_returns_validated_execution(tmp_path: Path) -> None:
    transport, state = _fake_transport(_GOOD_STREAM)
    runtime = OpenAiSseModelRuntime(
        _profile(), transport=transport, credential_broker=_broker(tmp_path)
    )
    execution = runtime.complete(_request())
    assert state["calls"] == 1
    assert execution.result.message.content == "OFF"
    assert execution.result.finish_reason == "stop"
    assert execution.prior_raw_requests == []
    assert len(execution.raw_responses) == 1
    assert base64.b64decode(execution.raw_responses[0].body_base64) == _GOOD_STREAM


def test_complete_retries_then_succeeds_with_contiguous_attempts(tmp_path: Path) -> None:
    flaky_stream = _GOOD_STREAM
    calls = {"n": 0}

    def flaky(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("connection reset before first byte")

        def chunks() -> Iterator[bytes]:
            yield flaky_stream

        return SseStreamHandle(status=200, chunks=chunks())

    runtime = OpenAiSseModelRuntime(
        _profile(), transport=flaky, credential_broker=_broker(tmp_path)
    )
    execution = runtime.complete(_request())
    assert calls["n"] == 3
    assert [raw.attempt for raw in execution.prior_raw_requests] == [1, 2]
    assert execution.raw_request.attempt == 3
    assert execution.result.message.content == "OFF"


def test_complete_protocol_error_carries_full_sse_bytes(tmp_path: Path) -> None:
    malformed = _sse('data: {"choices":[{"delta":{"content":"par"}}]}')  # no DONE/usage
    transport, _ = _fake_transport(malformed)
    runtime = OpenAiSseModelRuntime(
        _profile(max_retries=0), transport=transport, credential_broker=_broker(tmp_path)
    )
    with pytest.raises(OpenAiSseModelRuntimeError) as excinfo:
        runtime.complete(_request())
    assert excinfo.value.raw_response is not None
    assert base64.b64decode(excinfo.value.raw_response.body_base64) == malformed


def test_complete_partial_drop_keeps_partial_bytes_on_last_attempt(
    tmp_path: Path,
) -> None:
    partial = _sse('data: {"model":"test-model","choices":[{"delta":{"content":"par"}}]}')
    transport, _ = _fake_transport(partial, chunks_before_drop=1)
    runtime = OpenAiSseModelRuntime(
        _profile(max_retries=0), transport=transport, credential_broker=_broker(tmp_path)
    )
    with pytest.raises(OpenAiSseModelRuntimeError) as excinfo:
        runtime.complete(_request())
    assert excinfo.value.raw_response is not None
    decoded = base64.b64decode(excinfo.value.raw_response.body_base64)
    assert decoded and partial.startswith(decoded)  # arrived prefix preserved


def test_complete_rejects_tools(tmp_path: Path) -> None:
    from memrl.contracts.runtime import ToolSpec

    tool = ToolSpec(
        name="forbidden_tool",
        description="must be rejected",
        input_schema={"type": "object", "additionalProperties": False},
    )
    runtime = OpenAiSseModelRuntime(_profile(), credential_broker=_broker(tmp_path))
    with pytest.raises(OpenAiSseModelRuntimeError, match="rejects tool"):
        runtime.complete(_request(tools=[tool]))


def test_complete_raises_timeout_under_deadline(tmp_path: Path) -> None:
    def dead_transport(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        raise OSError("connection refused")
        raise AssertionError("unreachable")  # pragma: no cover

    class SteppingClock:
        def __init__(self) -> None:
            self.now = 0.0

        def __call__(self) -> float:
            self.now += 1.0
            return self.now

    runtime = OpenAiSseModelRuntime(
        _profile(max_retries=5),
        transport=dead_transport,
        credential_broker=_broker(tmp_path),
        monotonic=SteppingClock(),
    )
    with pytest.raises(ModelTurnTimeoutError):
        runtime.complete(_request(timeout_seconds=1.0))


def test_http_400_is_fatal_with_body_evidence(tmp_path: Path) -> None:
    calls = {"n": 0}

    def bad_request_transport(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        calls["n"] += 1
        raise SseHttpError(400, b'{"error": "invalid request"}')

    runtime = OpenAiSseModelRuntime(
        _profile(max_retries=3),
        transport=bad_request_transport,
        credential_broker=_broker(tmp_path),
    )
    with pytest.raises(OpenAiSseModelRuntimeError, match="HTTP 400") as excinfo:
        runtime.complete(_request())
    assert calls["n"] == 1  # deterministic client error: never retried
    assert excinfo.value.raw_response is not None
    assert excinfo.value.raw_response.status == 400
    assert (
        base64.b64decode(excinfo.value.raw_response.body_base64) == b'{"error": "invalid request"}'
    )


def test_http_500_retries_then_exhausts_with_body(tmp_path: Path) -> None:
    calls = {"n": 0}

    def server_error_transport(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        calls["n"] += 1
        raise SseHttpError(500, b"upstream exploded")

    runtime = OpenAiSseModelRuntime(
        _profile(max_retries=2),
        transport=server_error_transport,
        credential_broker=_broker(tmp_path),
    )
    with pytest.raises(
        OpenAiSseModelRuntimeError, match="exhausted 3 streaming attempts: HTTP 500"
    ):
        runtime.complete(_request())
    assert calls["n"] == 3


def test_openai_thinking_format_opts_into_streamed_usage() -> None:
    patched = _profile().model_dump(mode="json")
    patched["model"]["compat"]["thinking_format"] = "openai"
    patched["model"]["compat"]["max_tokens_field"] = "max_completion_tokens"
    profile = OpenAiCompatibleProfile.model_validate(patched)
    body = json.loads(build_stream_body(profile, _request()))
    assert body["stream_options"] == {"include_usage": True}
    # bigmodel-style deepseek format must NOT carry the opt-in field.
    deepseek_body = json.loads(build_stream_body(_profile(), _request()))
    assert "stream_options" not in deepseek_body


def test_deepseek_vllm_usage_opt_in_via_extension() -> None:
    # vLLM-served deepseek deployments only emit a streamed usage chunk with
    # the opt-in; pin it through request_body_extension (bigmodel-style
    # endpoints must stay extension-free). Regression pin for the 2026-09-16
    # "stream carried no usage" infra wipe of the d1 direct line.
    patched = _profile().model_dump(mode="json")
    patched["provider"]["request_body_extension"] = {
        "chat_template_kwargs": {"reasoning_effort": "high"},
        "stream_options": {"include_usage": True},
    }
    profile = OpenAiCompatibleProfile.model_validate(patched)
    body = json.loads(build_stream_body(profile, _request()))
    assert body["stream_options"] == {"include_usage": True}
    assert body["chat_template_kwargs"] == {"reasoning_effort": "high"}


def test_extension_body_divergence_is_intentional() -> None:
    patched = _profile().model_dump(mode="json")
    patched["provider"]["request_body_extension"] = {"x_routing": "pin-1"}
    profile = OpenAiCompatibleProfile.model_validate(patched)
    streamed = json.loads(build_stream_body(profile, _request()))
    nonstreamed = json.loads(OpenAiModelRuntime(profile)._body(_request()))
    assert streamed["x_routing"] == "pin-1"  # streaming runtime merges extras
    assert "x_routing" not in nonstreamed  # non-streamed sibling does not


def test_parse_sse_rejects_tool_calls_and_sloppy_usage() -> None:
    tool_delta = _sse(
        'data: {"model":"test-model","choices":[{"index":0,'
        '"delta":{"tool_calls":[{"id":"1","function":{"name":"x"}}]}}]}',
        "data: [DONE]",
    )
    with pytest.raises(Exception, match="tool_calls"):
        parse_sse_stream(tool_delta, expected_model="test-model")

    finish_tools = _sse(
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
        'data: {"usage":{"prompt_tokens":1,"completion_tokens":1}}',
        "data: [DONE]",
    )
    with pytest.raises(Exception, match="tool_calls"):
        parse_sse_stream(finish_tools, expected_model="test-model")

    string_usage = _sse(
        'data: {"choices":[{"index":0,"delta":{"content":"x"},"finish_reason":"stop"}]}',
        'data: {"usage":{"prompt_tokens":"11","completion_tokens":2}}',
        "data: [DONE]",
    )
    with pytest.raises(Exception, match="non-negative integers"):
        parse_sse_stream(string_usage, expected_model="test-model")

    wrong_index = _sse(
        'data: {"choices":[{"index":1,"delta":{"content":"x"}}]}',
        "data: [DONE]",
    )
    with pytest.raises(Exception, match="index must be 0"):
        parse_sse_stream(wrong_index, expected_model="test-model")


def test_parse_sse_detects_bare_error_frame() -> None:
    """bigmodel aborts streams with a NON-SSE-framed error object."""

    aborted = _sse(
        'data: {"choices":[{"index":0,"delta":{"reasoning_content":"th"}}]}',
        '{"error":{"code":"500","message":"操作失败"}}',
    )
    with pytest.raises(Exception, match="provider stream error frame"):
        parse_sse_stream(aborted, expected_model="test-model")


def test_server_midstream_abort_retries_and_recovers(tmp_path: Path) -> None:
    """EOF-without-[DONE] is transient: the call must retry, not fail."""

    good = _sse(
        'data: {"model":"test-model","choices":[{"index":0,"delta":{"content":"ANS"}}]}',
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}',
        "data: [DONE]",
    )
    aborted = _sse(
        'data: {"model":"test-model","choices":[{"index":0,"delta":{"reasoning_content":"x"}}]}',
        '{"error":{"code":"500","message":"操作失败"}}',
    )
    state = {"calls": 0}

    def transport(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        state["calls"] += 1
        stream = aborted if state["calls"] <= 2 else good

        def chunks() -> Iterator[bytes]:
            yield stream

        return SseStreamHandle(status=200, chunks=chunks())

    runtime = OpenAiSseModelRuntime(
        _profile(max_retries=3),
        transport=transport,
        credential_broker=_broker(tmp_path),
        monotonic=lambda: 0.0,
    )
    execution = runtime.complete(_request())
    assert state["calls"] == 3
    assert execution.result.message.content == "ANS"
    assert [r.attempt for r in execution.prior_raw_requests] == [1, 2]


def test_server_abort_exhausts_retries_with_schema_evidence(tmp_path: Path) -> None:
    aborted = _sse(
        'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}',
        '{"error":{"code":"500","message":"操作失败"}}',
    )

    def transport(
        url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> SseStreamHandle:
        def chunks() -> Iterator[bytes]:
            yield aborted

        return SseStreamHandle(status=200, chunks=chunks())

    runtime = OpenAiSseModelRuntime(
        _profile(max_retries=1),
        transport=transport,
        credential_broker=_broker(tmp_path),
        monotonic=lambda: 0.0,
    )
    with pytest.raises(OpenAiSseModelRuntimeError) as excinfo:
        runtime.complete(_request())
    message = str(excinfo.value)
    assert "provider_schema (after 2 attempts)" in message
    assert "provider stream error frame" in message
    assert excinfo.value.raw_response is not None
    assert b"partial" in excinfo.value.raw_response.body_bytes()


def test_profile_dump_emits_thinking_level_null() -> None:
    """The TS worker's exact() requires the key; dumps must never drop it."""

    dumped = _profile().model_dump(mode="json")
    assert dumped["generation"]["thinking_level"] is None
    assert (
        _profile(thinking_level="max").model_dump(mode="json")["generation"]["thinking_level"]
        == "max"
    )
