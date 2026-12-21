"""Direct single-turn OpenAI Chat Completions ``ModelRuntime``.

The adapter deliberately has no agent loop. A benchmark driver owns user-turn
progression and tool execution; this adapter only serializes one request,
normalizes one response, and returns exact raw transport/Usage evidence.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

from memrl.contracts.model_runtime import (
    ModelMessage,
    ModelToolCall,
    ModelTurnExecution,
    ModelTurnRequest,
    ModelTurnResult,
    ModelTurnTimeoutError,
    ModelTurnTimeoutRecord,
)
from memrl.contracts.runtime import (
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    ProviderTimeoutPayload,
    UsagePayload,
)
from memrl.domain.base import canonical_json
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.runtimes.openai_profile import (
    CredentialBroker,
    CredentialBrokerError,
    OpenAiCompatibleProfile,
    PreparedCredential,
    parse_openai_usage,
)


@dataclass(frozen=True)
class OpenAiHttpResponse:
    """Exact non-streamed HTTP response returned by a transport."""

    status: int
    body: bytes


@runtime_checkable
class OpenAiHttpTransport(Protocol):
    """Injectable HTTP boundary used by the direct OpenAI adapter."""

    def post(
        self, *, url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> OpenAiHttpResponse: ...


class UrllibOpenAiTransport:
    """Small standard-library non-streamed OpenAI transport."""

    def __init__(self, *, proxy_url: str | None = None) -> None:
        if proxy_url is not None:
            parsed = urlsplit(proxy_url)
            if (
                parsed.scheme != "http"
                or parsed.hostname is None
                or parsed.port is None
                or parsed.username
                or parsed.password
                or parsed.path not in ("", "/")
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("proxy must be credential-free http://host:port")
        self._proxy_url = proxy_url

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(
            self,
            req: urllib.request.Request,
            fp: Any,
            code: int,
            msg: str,
            headers: Any,
            newurl: str,
        ) -> None:
            del req, fp, code, msg, headers, newurl
            return None

    def post(
        self, *, url: str, headers: dict[str, str], body: bytes, timeout_seconds: float
    ) -> OpenAiHttpResponse:
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            handlers: list[Any] = [self._NoRedirect()]
            if self._proxy_url is not None:
                handlers.insert(
                    0,
                    urllib.request.ProxyHandler(
                        {"http": self._proxy_url, "https": self._proxy_url}
                    ),
                )
            opener = urllib.request.build_opener(*handlers)
            with opener.open(request, timeout=timeout_seconds) as response:
                return OpenAiHttpResponse(status=response.status, body=response.read())
        except urllib.error.HTTPError as exc:
            return OpenAiHttpResponse(status=exc.code, body=exc.read())
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError(f"OpenAI transport timed out: {exc.reason}") from exc
            raise OSError(f"OpenAI transport failed: {exc.reason}") from exc


class OpenAiModelRuntimeError(RuntimeError):
    """Fail-closed provider/transport/schema error with optional raw evidence."""

    def __init__(
        self,
        message: str,
        *,
        prior_raw_requests: list[ProviderRawRequestPayload] | None = None,
        raw_request: ProviderRawRequestPayload | None = None,
        raw_response: ProviderRawResponsePayload | None = None,
    ) -> None:
        super().__init__(message)
        self.prior_raw_requests = prior_raw_requests or []
        self.raw_request = raw_request
        self.raw_response = raw_response


def _provider_message(message: ModelMessage) -> dict[str, object]:
    document: dict[str, object] = {"role": message.role, "content": message.content}
    if message.role == "assistant" and message.tool_calls:
        document["content"] = message.content or None
        document["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": canonical_json(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
    if message.role == "tool":
        document["tool_call_id"] = message.tool_call_id
    if message.reasoning_content is not None:
        document["reasoning_content"] = message.reasoning_content
    return document


def _provider_tools(request: ModelTurnRequest) -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            },
        }
        for tool in request.tools
    ]


class OpenAiModelRuntime:
    """Strict direct OpenAI-compatible implementation of ``ModelRuntime``."""

    component_id = "openai_chat_completions_model_runtime_v1"

    def __init__(
        self,
        profile: OpenAiCompatibleProfile,
        *,
        transport: OpenAiHttpTransport | None = None,
        credential_broker: CredentialBroker | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if profile.transport.redirect_policy != "none":
            raise ValueError(
                "direct OpenAI ModelRuntime v1 requires redirect_policy=none so every "
                "provider response remains explicit raw evidence"
            )
        self._profile = profile
        self._transport = transport if transport is not None else UrllibOpenAiTransport()
        self._credential_broker = credential_broker
        self._monotonic = monotonic

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self.component_id,
            version="0.1.0",
            interface_version="1",
            source=PluginSource(distribution="memrl-framework", source_hash="in-tree"),
            config_schema="direct_openai_model_runtime/v1",
            capabilities=[
                "single_turn",
                "raw_transport_logging",
                "tool_calls",
                "usage",
                "assistant_tool_history",
            ],
            deterministic=False,
            replayable=False,
            required_artifact_schemas=[
                "provider_request_bytes/v1",
                "provider_response_bytes/v1",
            ],
        )

    def _body(self, request: ModelTurnRequest) -> bytes:
        profile = self._profile
        max_tokens = profile.model.max_tokens
        if request.max_output_tokens is not None:
            max_tokens = min(max_tokens, request.max_output_tokens)
        document: dict[str, object] = {
            "model": profile.model.id,
            "messages": [_provider_message(message) for message in request.messages],
            "temperature": profile.generation.temperature,
            profile.model.compat.max_tokens_field: max_tokens,
            "stream": False,
        }
        if request.tools:
            document["tools"] = _provider_tools(request)
            document["tool_choice"] = request.tool_choice
        if profile.generation.seed_mode == "payload-hook":
            document["seed"] = request.seed
        # Convert to ``str`` so this additive runtime remains compatible with
        # the original qwen-only profile Literal as well as independently
        # extended provider profiles in a dirty/in-flight working tree.
        thinking_format = str(profile.model.compat.thinking_format)
        enabled = profile.generation.thinking_enabled
        if thinking_format == "qwen-chat-template":
            document["chat_template_kwargs"] = {"enable_thinking": enabled}
        elif thinking_format == "deepseek":
            thinking: dict[str, object] = {"type": "enabled" if enabled else "disabled"}
            if enabled and profile.generation.thinking_level is not None:
                thinking["level"] = profile.generation.thinking_level
            document["thinking"] = thinking
        elif thinking_format == "openai" and enabled:
            document["reasoning_effort"] = profile.model.thinking_level
        return canonical_json(document).encode("utf-8")

    def _raw_request(
        self, request: ModelTurnRequest, body: bytes, *, attempt: int
    ) -> ProviderRawRequestPayload:
        return ProviderRawRequestPayload(
            request_id=request.request_id,
            attempt=attempt,
            body_base64=base64.b64encode(body).decode("ascii"),
        )

    def _raw_response(
        self,
        request: ModelTurnRequest,
        response: OpenAiHttpResponse,
        *,
        attempt: int,
    ) -> ProviderRawResponsePayload:
        return ProviderRawResponsePayload(
            request_id=request.request_id,
            attempt=attempt,
            body_base64=base64.b64encode(response.body).decode("ascii"),
            status=response.status,
            final=True,
        )

    def _credential(self) -> PreparedCredential | None:
        provider = self._profile.provider
        if provider.auth_mode == "none":
            return None
        if self._credential_broker is None or provider.credential_id is None:
            raise OpenAiModelRuntimeError("credential: bearer profile requires a credential broker")
        try:
            return self._credential_broker.prepare(provider.credential_id)
        except CredentialBrokerError as exc:
            raise OpenAiModelRuntimeError(f"credential: {exc}") from exc

    def _headers(self, credential: PreparedCredential | None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self._profile.provider.allowed_nonsecret_headers,
        }
        if credential is not None:
            secret = credential.file.read_text(encoding="utf-8")
            headers["Authorization"] = f"Bearer {secret}"
        return headers

    def _tool_calls(self, raw: object, *, declared: set[str] | None) -> list[ModelToolCall]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise ValueError("tool_calls must be a list")
        calls: list[ModelToolCall] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, dict) or item.get("type") != "function":
                raise ValueError("tool call must be a function object")
            call_id = item.get("id")
            function = item.get("function")
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("tool call id must be a non-empty string")
            if call_id in seen:
                raise ValueError(f"duplicate tool call id {call_id!r}")
            seen.add(call_id)
            if not isinstance(function, dict):
                raise ValueError("tool call function must be an object")
            name = function.get("name")
            arguments_text = function.get("arguments")
            if not isinstance(name, str) or not name:
                raise ValueError("tool call name must be a non-empty string")
            if declared is not None and name not in declared:
                raise ValueError(f"undeclared tool {name!r}")
            if not isinstance(arguments_text, str):
                raise ValueError("tool call arguments must be a JSON string")
            arguments: Any = json.loads(arguments_text)
            if not isinstance(arguments, dict):
                raise ValueError("tool call arguments must decode to an object")
            calls.append(ModelToolCall(call_id=call_id, name=name, arguments=arguments))
        return calls

    def _result(self, request: ModelTurnRequest, response: OpenAiHttpResponse) -> ModelTurnResult:
        document: Any = json.loads(response.body.decode("utf-8"))
        if not isinstance(document, dict):
            raise ValueError("provider response must be an object")
        provider_model = document.get("model")
        if provider_model != self._profile.model.id:
            raise ValueError("response model does not match the pinned profile model")
        choices = document.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("provider response must contain exactly one choice")
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index") != 0:
            raise ValueError("provider response choice must have index 0")
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ValueError("provider response must contain an assistant message")
        content_raw = message.get("content")
        if content_raw is None:
            content = ""
        elif isinstance(content_raw, str):
            content = content_raw
        else:
            raise ValueError("assistant content must be text or null")
        reasoning = message.get("reasoning_content")
        if reasoning is not None and not isinstance(reasoning, str):
            raise ValueError("assistant reasoning_content must be text or null")
        calls = self._tool_calls(
            message.get("tool_calls"),
            declared=(
                None
                if request.allow_undeclared_tool_calls
                else {tool.name for tool in request.tools}
            ),
        )
        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason:
            raise ValueError("provider response finish_reason must be a non-empty string")
        usage = parse_openai_usage(response.body)
        if usage is None:
            raise ValueError("provider response is missing usage")
        normalized = ModelMessage(
            role="assistant",
            content=content,
            reasoning_content=reasoning,
            tool_calls=calls,
        )
        return ModelTurnResult(
            request_id=request.request_id,
            provider_model=provider_model,
            message=normalized,
            finish_reason=finish_reason,
            usage=UsagePayload(
                request_id=request.request_id,
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
            ),
        )

    def complete(self, request: ModelTurnRequest) -> ModelTurnExecution:
        body = self._body(request)
        if len(body) > self._profile.transport.max_request_bytes:
            raise OpenAiModelRuntimeError("provider_transport: request exceeds byte limit")
        credential = self._credential()
        scrub = credential.scrub if credential is not None else (lambda text: text)
        request_deadline = (
            None if request.timeout_seconds is None else self._monotonic() + request.timeout_seconds
        )
        try:
            headers = self._headers(credential)
            max_attempts = self._profile.transport.max_retries + 1
            prior_raw_requests: list[ProviderRawRequestPayload] = []
            for attempt in range(1, max_attempts + 1):
                raw_request = self._raw_request(request, body, attempt=attempt)
                remaining = (
                    None
                    if request_deadline is None
                    else max(0.001, request_deadline - self._monotonic())
                )
                timeout_seconds = self._profile.transport.request_timeout_seconds
                caller_deadline_controls = remaining is not None and remaining <= timeout_seconds
                if remaining is not None:
                    timeout_seconds = min(timeout_seconds, remaining)
                try:
                    response = self._transport.post(
                        url=self._profile.provider.base_url.rstrip("/") + "/chat/completions",
                        headers=headers,
                        body=body,
                        timeout_seconds=timeout_seconds,
                    )
                    break
                except Exception as exc:
                    deadline_elapsed = (
                        request_deadline is not None and self._monotonic() >= request_deadline
                    )
                    if request.timeout_seconds is not None and (
                        deadline_elapsed
                        or (caller_deadline_controls and isinstance(exc, TimeoutError))
                    ):
                        raise ModelTurnTimeoutError(
                            ModelTurnTimeoutRecord(
                                prior_raw_requests=prior_raw_requests,
                                raw_request=raw_request,
                                timeout=ProviderTimeoutPayload(
                                    request_id=request.request_id,
                                    attempt=attempt,
                                    timeout_seconds=request.timeout_seconds,
                                ),
                            )
                        ) from exc
                    if attempt < max_attempts:
                        prior_raw_requests.append(raw_request)
                        continue
                    raise OpenAiModelRuntimeError(
                        scrub(f"provider_transport: exhausted {max_attempts} attempts: {exc}"),
                        prior_raw_requests=prior_raw_requests,
                        raw_request=raw_request,
                    ) from exc
            raw_response = self._raw_response(request, response, attempt=attempt)
            if len(response.body) > self._profile.transport.max_response_bytes:
                raise OpenAiModelRuntimeError(
                    "provider_transport: response exceeds byte limit",
                    prior_raw_requests=prior_raw_requests,
                    raw_request=raw_request,
                    raw_response=raw_response,
                )
            if response.status < 200 or response.status >= 300:
                raise OpenAiModelRuntimeError(
                    f"provider_transport: HTTP {response.status}",
                    prior_raw_requests=prior_raw_requests,
                    raw_request=raw_request,
                    raw_response=raw_response,
                )
            try:
                result = self._result(request, response)
            except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
                raise OpenAiModelRuntimeError(
                    f"provider_schema: {exc}",
                    prior_raw_requests=prior_raw_requests,
                    raw_request=raw_request,
                    raw_response=raw_response,
                ) from exc
            return ModelTurnExecution(
                prior_raw_requests=prior_raw_requests,
                raw_request=raw_request,
                raw_responses=[raw_response],
                result=result,
            )
        finally:
            if credential is not None:
                credential.cleanup()
