"""Single-turn OpenAI ModelRuntime contracts and fake-transport behavior."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memrl.contracts.model_runtime import (
    ModelMessage,
    ModelRuntime,
    ModelToolCall,
    ModelTurnRequest,
    ModelTurnTimeoutError,
)
from memrl.contracts.runtime import ToolSpec
from memrl.runtimes.openai_model import (
    OpenAiHttpResponse,
    OpenAiModelRuntime,
    OpenAiModelRuntimeError,
    UrllibOpenAiTransport,
)
from memrl.runtimes.openai_profile import (
    CredentialBroker,
    OpenAiCompatibleProfile,
    OpenAiModelCompat,
    OpenAiModelProfile,
    OpenAiProviderProfile,
    OpenAiSessionProfile,
    OpenAiTransportProfile,
)


class FakeTransport:
    def __init__(self, document: dict[str, object], *, status: int = 200) -> None:
        self.document = document
        self.status = status
        self.requests: list[tuple[str, dict[str, str], bytes, float]] = []

    def post(
        self, *, url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> OpenAiHttpResponse:
        self.requests.append((url, headers, body, timeout_seconds))
        return OpenAiHttpResponse(
            status=self.status,
            body=json.dumps(self.document, separators=(",", ":")).encode("utf-8"),
        )


def test_urllib_transport_accepts_only_credential_free_explicit_proxy() -> None:
    UrllibOpenAiTransport(proxy_url="http://proxy.example:80")
    with pytest.raises(ValueError, match="credential-free"):
        UrllibOpenAiTransport(proxy_url="http://user:secret@proxy.example:80")


class FlakyTransport(FakeTransport):
    def __init__(self, document: dict[str, object], *, failures: int) -> None:
        super().__init__(document)
        self.failures = failures

    def post(
        self, *, url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> OpenAiHttpResponse:
        if self.failures > 0:
            self.requests.append((url, headers, body, timeout_seconds))
            self.failures -= 1
            raise OSError("temporary connection reset")
        return super().post(
            url=url,
            headers=headers,
            body=body,
            timeout_seconds=timeout_seconds,
        )


class TimeoutTransport(FakeTransport):
    def post(
        self, *, url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> OpenAiHttpResponse:
        self.requests.append((url, headers, body, timeout_seconds))
        raise TimeoutError("simulated caller deadline")


def _profile(*, bearer: bool = False) -> OpenAiCompatibleProfile:
    return OpenAiCompatibleProfile(
        profile_id="direct-openai-qwen",
        provider=OpenAiProviderProfile(
            id="local-openai",
            base_url="http://127.0.0.1:18080/v1",
            auth_mode="bearer" if bearer else "none",
            credential_id="local-model" if bearer else None,
            auth_header=bearer,
        ),
        model=OpenAiModelProfile(
            id="Qwen-Test",
            context_window=32768,
            max_tokens=4096,
            reasoning=True,
            compat=OpenAiModelCompat(
                supports_developer_role=False,
                supports_reasoning_effort=False,
                supports_usage_in_streaming=True,
                max_tokens_field="max_tokens",
                thinking_format="qwen-chat-template",
                requires_reasoning_content_on_assistant_messages=False,
                supports_strict_mode=False,
            ),
        ),
        # This fixture exercises the single-turn ModelRuntime adapter directly,
        # outside the Pi Session that owns bounded context compaction.
        session=OpenAiSessionProfile(compaction="disabled"),
        transport=OpenAiTransportProfile(redirect_policy="none"),
    )


def _request(*, history: list[ModelMessage] | None = None) -> ModelTurnRequest:
    return ModelTurnRequest(
        request_id="episode-1:model:turn:1",
        episode_id="episode-1",
        messages=history
        or [
            ModelMessage(role="system", content="Use tools exactly."),
            ModelMessage(role="user", content="What is the weather?"),
        ],
        tools=[
            ToolSpec(
                name="weather",
                description="Get weather",
                input_schema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            )
        ],
        seed=42,
        max_output_tokens=512,
    )


def _response(message: dict[str, object], *, finish_reason: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-1",
        "model": "Qwen-Test",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


def test_model_message_enforces_tool_history_shape() -> None:
    call = ModelToolCall(call_id="call-1", name="weather", arguments={"city": "Paris"})
    assistant = ModelMessage(role="assistant", content="", tool_calls=[call])
    tool = ModelMessage(role="tool", content="sunny", tool_call_id="call-1")
    assert assistant.tool_calls == [call]
    assert tool.tool_call_id == "call-1"

    with pytest.raises(ValueError, match="tool_call_id"):
        ModelMessage(role="tool", content="sunny")
    with pytest.raises(ValueError, match="assistant"):
        ModelMessage(role="user", content="hello", tool_calls=[call])


def test_direct_runtime_rejects_redirects_until_hops_can_be_captured() -> None:
    profile = _profile().model_copy(
        update={"transport": OpenAiTransportProfile(redirect_policy="same-origin-only")}
    )
    with pytest.raises(ValueError, match="redirect_policy=none"):
        OpenAiModelRuntime(profile, transport=FakeTransport({}))


def test_text_turn_preserves_raw_transport_usage_and_request_contract() -> None:
    transport = FakeTransport(
        _response(
            {"role": "assistant", "content": "It is sunny.", "reasoning_content": "checked"},
            finish_reason="stop",
        )
    )
    runtime = OpenAiModelRuntime(_profile(), transport=transport)
    assert isinstance(runtime, ModelRuntime)

    execution = runtime.complete(_request())

    assert execution.result.message.content == "It is sunny."
    assert execution.result.message.reasoning_content == "checked"
    assert execution.result.usage.input_tokens == 11
    assert execution.result.usage.output_tokens == 7
    assert execution.raw_request.request_id == "episode-1:model:turn:1"
    assert execution.raw_responses[-1].final is True
    sent = json.loads(execution.raw_request.body_bytes())
    assert sent["model"] == "Qwen-Test"
    assert sent["max_tokens"] == 512
    assert sent["seed"] == 42
    assert sent["stream"] is False
    assert sent["chat_template_kwargs"] == {"enable_thinking": True}
    assert sent["tools"][0]["function"]["name"] == "weather"


def test_direct_runtime_retries_transport_failure_with_audited_attempt() -> None:
    transport = FlakyTransport(
        _response({"role": "assistant", "content": "recovered"}, finish_reason="stop"),
        failures=2,
    )
    profile = _profile().model_copy(
        update={"transport": OpenAiTransportProfile(max_retries=2, redirect_policy="none")}
    )

    execution = OpenAiModelRuntime(profile, transport=transport).complete(_request())

    assert len(transport.requests) == 3
    assert execution.result.message.content == "recovered"
    assert [raw.attempt for raw in execution.prior_raw_requests] == [1, 2]
    assert execution.raw_request.attempt == 3
    assert execution.raw_responses[0].attempt == 3


def test_direct_runtime_fails_closed_after_transport_retry_budget() -> None:
    transport = FlakyTransport(
        _response({"role": "assistant", "content": "unreached"}, finish_reason="stop"),
        failures=2,
    )
    profile = _profile().model_copy(
        update={"transport": OpenAiTransportProfile(max_retries=1, redirect_policy="none")}
    )

    with pytest.raises(OpenAiModelRuntimeError, match="exhausted 2 attempts") as exc_info:
        OpenAiModelRuntime(profile, transport=transport).complete(_request())

    assert len(transport.requests) == 2
    assert [raw.attempt for raw in exc_info.value.prior_raw_requests] == [1]
    assert exc_info.value.raw_request is not None
    assert exc_info.value.raw_request.attempt == 2


def test_direct_runtime_applies_caller_deadline_without_retrying_timeout() -> None:
    transport = TimeoutTransport(
        _response({"role": "assistant", "content": "unreached"}, finish_reason="stop")
    )
    profile = _profile().model_copy(
        update={"transport": OpenAiTransportProfile(max_retries=3, redirect_policy="none")}
    )
    request = _request().model_copy(update={"timeout_seconds": 12.5})

    with pytest.raises(ModelTurnTimeoutError) as exc_info:
        OpenAiModelRuntime(profile, transport=transport, monotonic=lambda: 0.0).complete(request)

    assert len(transport.requests) == 1
    assert transport.requests[0][3] == 12.5
    assert exc_info.value.record.raw_request.request_id == request.request_id
    assert exc_info.value.record.timeout.timeout_seconds == 12.5


def test_reasoning_only_turn_is_a_valid_empty_benchmark_answer() -> None:
    transport = FakeTransport(
        _response(
            {"role": "assistant", "content": None, "reasoning_content": "No call needed."},
            finish_reason="stop",
        )
    )

    execution = OpenAiModelRuntime(_profile(), transport=transport).complete(_request())

    assert execution.result.message.content == ""
    assert execution.result.message.reasoning_content == "No call needed."
    assert execution.result.message.tool_calls == []


def test_empty_turn_is_a_valid_empty_benchmark_answer() -> None:
    transport = FakeTransport(
        _response({"role": "assistant", "content": None}, finish_reason="stop")
    )

    execution = OpenAiModelRuntime(_profile(), transport=transport).complete(_request())

    assert execution.result.message == ModelMessage(role="assistant", content="")


def test_tool_turn_normalizes_declared_calls_and_replay_history() -> None:
    transport = FakeTransport(
        _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "arguments": json.dumps({"city": "Paris"}),
                        },
                    }
                ],
            },
            finish_reason="tool_calls",
        )
    )
    runtime = OpenAiModelRuntime(_profile(), transport=transport)
    execution = runtime.complete(_request())
    assert execution.result.message.tool_calls == [
        ModelToolCall(call_id="call-1", name="weather", arguments={"city": "Paris"})
    ]

    followup = _request(
        history=[
            ModelMessage(role="user", content="What is the weather?"),
            execution.result.message,
            ModelMessage(role="tool", content="sunny", tool_call_id="call-1"),
        ]
    )
    replay_transport = FakeTransport(
        _response({"role": "assistant", "content": "It is sunny."}, finish_reason="stop")
    )
    OpenAiModelRuntime(_profile(), transport=replay_transport).complete(followup)
    sent = json.loads(replay_transport.requests[0][2])
    assert sent["messages"][1]["tool_calls"][0]["function"]["name"] == "weather"
    assert sent["messages"][2] == {
        "role": "tool",
        "content": "sunny",
        "tool_call_id": "call-1",
    }


def test_benchmark_request_can_capture_undeclared_tool_for_task_scoring() -> None:
    transport = FakeTransport(
        _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "hallucinated-1",
                        "type": "function",
                        "function": {"name": "touch", "arguments": '{"path":"x"}'},
                    }
                ],
            },
            finish_reason="tool_calls",
        )
    )
    request = _request().model_copy(update={"allow_undeclared_tool_calls": True})

    execution = OpenAiModelRuntime(_profile(), transport=transport).complete(request)

    assert execution.result.message.tool_calls == [
        ModelToolCall(call_id="hallucinated-1", name="touch", arguments={"path": "x"})
    ]


def test_text_accompanying_native_tool_calls_is_preserved() -> None:
    transport = FakeTransport(
        _response(
            {
                "role": "assistant",
                "content": "I will check the weather now.",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "arguments": json.dumps({"city": "Paris"}),
                        },
                    }
                ],
            },
            finish_reason="tool_calls",
        )
    )

    execution = OpenAiModelRuntime(_profile(), transport=transport).complete(_request())

    assert execution.result.message.content == "I will check the weather now."
    assert execution.result.message.tool_calls == [
        ModelToolCall(call_id="call-1", name="weather", arguments={"city": "Paris"})
    ]


@pytest.mark.parametrize(
    ("message", "match"),
    [
        (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "undeclared", "arguments": "{}"},
                    }
                ],
            },
            "undeclared tool",
        ),
        (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": "[]"},
                    }
                ],
            },
            "arguments must decode to an object",
        ),
    ],
)
def test_response_failures_are_explicit(message: dict[str, object], match: str) -> None:
    runtime = OpenAiModelRuntime(
        _profile(), transport=FakeTransport(_response(message, finish_reason="stop"))
    )
    with pytest.raises(OpenAiModelRuntimeError, match=match):
        runtime.complete(_request())


def test_bearer_credential_is_transport_only_and_cleaned(tmp_path: Path) -> None:
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "local-model").write_text("test-secret", encoding="utf-8")
    transport = FakeTransport(
        _response({"role": "assistant", "content": "ok"}, finish_reason="stop")
    )
    runtime = OpenAiModelRuntime(
        _profile(bearer=True),
        transport=transport,
        credential_broker=CredentialBroker(secrets),
    )
    execution = runtime.complete(_request())
    assert transport.requests[0][1]["Authorization"] == "Bearer test-secret"
    assert b"test-secret" not in execution.raw_request.body_bytes()
    assert not list(tmp_path.glob("memrl-cred-*"))
