"""Streaming OpenAI Chat Completions ``ModelRuntime``.

Some OpenAI-compatible providers (bigmodel among them) drop non-streamed
completions after a server-side window of roughly fifteen minutes, which is
shorter than one thinking-on kernel-generation turn. This adapter executes the
same strict single-turn contract as :class:`memrl.runtimes.OpenAiModelRuntime`
but over an SSE transport: ``complete()`` blocks until the stream terminates
and returns the complete SSE byte stream as the raw response evidence.

Provider caveats kept honest here: redirects are never followed (every
response stays explicit raw evidence), non-2xx bodies are preserved as raw
evidence, and the usage chunk must arrive in-band — providers that require an
opt-in for streamed usage (OpenAI proper) get ``stream_options`` only under
the ``openai`` thinking format; bigmodel-style endpoints already emit usage.
vLLM-served deployments under the ``deepseek`` thinking format also require
the opt-in: pin ``{"stream_options": {"include_usage": true}}`` through the
deployment's ``request_body_extension`` (merged below) rather than hardcoding
it here, because bigmodel-style deepseek endpoints must not carry the field.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from memrl.contracts.model_runtime import (
    ModelMessage,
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
)


class OpenAiSseModelRuntimeError(RuntimeError):
    """Fail-closed provider/transport/protocol error with raw evidence."""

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


class SseHttpError(RuntimeError):
    """Non-2xx HTTP response from an SSE transport; carries status and body."""

    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body


class _SseProtocolError(RuntimeError):
    """Internal: decoded stream violates the contract; carries raw bytes."""


@dataclass(frozen=True)
class SseStreamHandle:
    """Observed HTTP status plus the raw SSE chunk stream."""

    status: int
    chunks: Iterator[bytes]


#: Injectable SSE boundary: ``(url, headers, body, timeout_seconds)`` returning
#: the observed status and the raw response chunks in arrival order.
SseTransport = Callable[[str, dict[str, str], bytes, float], SseStreamHandle]

_RETRIABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}


class UrllibSseTransport:
    """Standard-library streaming POST for ``text/event-stream``.

    Redirects are refused so a provider hop can never silently move the
    credential or hide an intermediate response from the evidence layer.
    """

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args: object, **kwargs: object) -> None:
            return None

    def post_stream(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout_seconds: float,
    ) -> SseStreamHandle:
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        opener = urllib.request.build_opener(self._NoRedirect())
        try:
            response = opener.open(request, timeout=timeout_seconds)
        except urllib.error.HTTPError as exc:
            raise SseHttpError(exc.code, exc.read()) from exc
        return SseStreamHandle(status=response.status, chunks=self._iter(response))

    @staticmethod
    def _iter(response: Any) -> Iterator[bytes]:
        with response:
            while True:
                chunk = response.read(8192)
                if not chunk:
                    break
                yield chunk


def _provider_message(message: ModelMessage) -> dict[str, object]:
    document: dict[str, object] = {"role": message.role, "content": message.content}
    if message.role == "assistant" and message.tool_calls:
        document["content"] = message.content or None
        document["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": canonical_json(call.arguments)},
            }
            for call in message.tool_calls
        ]
    if message.role == "tool":
        document["tool_call_id"] = message.tool_call_id
    if message.reasoning_content is not None:
        document["reasoning_content"] = message.reasoning_content
    return document


def build_stream_body(profile: OpenAiCompatibleProfile, request: ModelTurnRequest) -> bytes:
    """Streamed counterpart of the non-streamed body, plus provider extras.

    Mirrors ``OpenAiModelRuntime`` bodies byte-for-byte for extension-free
    profiles apart from ``stream``; ``request_body_extension`` is merged here
    because streaming-only providers rely on it for routing pins (the fast
    lane rejects extension-bearing deployments for the non-streamed runtime).
    """

    max_tokens = profile.model.max_tokens
    if request.max_output_tokens is not None:
        max_tokens = min(max_tokens, request.max_output_tokens)
    document: dict[str, object] = {
        "model": profile.model.id,
        "messages": [_provider_message(message) for message in request.messages],
        "temperature": profile.generation.temperature,
        profile.model.compat.max_tokens_field: max_tokens,
        "stream": True,
    }
    if profile.generation.seed_mode == "payload-hook":
        document["seed"] = request.seed
    thinking_format = str(profile.model.compat.thinking_format)
    enabled = profile.generation.thinking_enabled
    if thinking_format == "qwen-chat-template":
        document["chat_template_kwargs"] = {"enable_thinking": enabled}
    elif thinking_format == "deepseek":
        thinking: dict[str, object] = {"type": "enabled" if enabled else "disabled"}
        if enabled and profile.generation.thinking_level is not None:
            thinking["level"] = profile.generation.thinking_level
        document["thinking"] = thinking
    elif thinking_format == "openai":
        if enabled:
            document["reasoning_effort"] = profile.model.thinking_level
        # OpenAI proper only emits a streamed usage chunk with an opt-in.
        document["stream_options"] = {"include_usage": True}
    if profile.provider.request_body_extension:
        document.update(profile.provider.request_body_extension)
    return canonical_json(document).encode("utf-8")


def parse_sse_stream(
    raw: bytes, *, expected_model: str
) -> tuple[ModelMessage, str, tuple[int, int]]:
    """Decode one complete SSE exchange; fail closed on any contract breach.

    Returns the normalized assistant message, finish reason, and the
    ``(input_tokens, output_tokens)`` pair from the usage chunk.
    """

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: tuple[int, int] | None = None
    model: str | None = None
    saw_done = False
    for raw_line in raw.decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            # Some providers terminate a failing stream with a NON-SSE-framed
            # bare error object (bigmodel: {"error":{"code":"500",...}} on a
            # mid-stream abort). Detect it so the failure carries the real
            # server error instead of a generic missing-[DONE] diagnosis.
            if line.startswith("{") and '"error"' in line:
                try:
                    bare: Any = json.loads(line)
                except json.JSONDecodeError:
                    bare = None
                if isinstance(bare, dict) and "error" in bare:
                    raise _SseProtocolError(f"provider stream error frame: {bare['error']}")
            continue
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        try:
            document: Any = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise _SseProtocolError(f"malformed SSE data chunk: {exc}") from exc
        if not isinstance(document, dict):
            raise _SseProtocolError("SSE data chunk is not an object")
        if "error" in document:
            raise _SseProtocolError(f"provider stream error: {document['error']}")
        if "usage" in document:
            raw_usage = document["usage"]
            if not isinstance(raw_usage, dict):
                raise _SseProtocolError("usage chunk is not an object")
            input_tokens = raw_usage.get("prompt_tokens")
            output_tokens = raw_usage.get("completion_tokens")
            if (
                isinstance(input_tokens, bool)
                or isinstance(output_tokens, bool)
                or not isinstance(input_tokens, int)
                or not isinstance(output_tokens, int)
                or input_tokens < 0
                or output_tokens < 0
            ):
                raise _SseProtocolError("usage chunk numbers are not non-negative integers")
            usage = (input_tokens, output_tokens)
        if isinstance(document.get("model"), str):
            model = document["model"]
        choices = document.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            if choice.get("index", 0) != 0:
                raise _SseProtocolError("stream choice index must be 0")
            delta = choice.get("delta")
            if isinstance(delta, dict):
                if delta.get("tool_calls") is not None:
                    raise _SseProtocolError(
                        "stream carried tool_calls; this runtime declares no tools"
                    )
                if isinstance(delta.get("content"), str):
                    content_parts.append(delta["content"])
                if isinstance(delta.get("reasoning_content"), str):
                    reasoning_parts.append(delta["reasoning_content"])
                elif isinstance(delta.get("reasoning"), str):
                    # vLLM's OpenAI-compatible stream names the same field
                    # ``reasoning`` (bigmodel emits ``reasoning_content``).
                    reasoning_parts.append(delta["reasoning"])
            if isinstance(choice.get("finish_reason"), str):
                finish_reason = choice["finish_reason"]
    if model is not None and model != expected_model:
        raise _SseProtocolError(f"stream model {model!r} does not match pinned {expected_model!r}")
    if finish_reason == "tool_calls":
        raise _SseProtocolError("stream finished on tool_calls; this runtime declares no tools")
    if not saw_done:
        raise _SseProtocolError("stream ended without [DONE]")
    if finish_reason is None:
        raise _SseProtocolError("stream carried no finish_reason")
    if usage is None:
        raise _SseProtocolError("stream carried no usage")
    message = ModelMessage(
        role="assistant",
        content="".join(content_parts),
        reasoning_content="".join(reasoning_parts) or None,
    )
    return message, finish_reason, usage


class OpenAiSseModelRuntime:
    """Strict single-turn streaming implementation of ``ModelRuntime``."""

    component_id = "openai_sse_chat_completions_model_runtime_v1"

    def __init__(
        self,
        profile: OpenAiCompatibleProfile,
        *,
        transport: SseTransport | None = None,
        credential_broker: CredentialBroker | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if profile.transport.redirect_policy != "none":
            raise ValueError(
                "streaming OpenAI SSE ModelRuntime v1 requires redirect_policy=none so every "
                "provider response remains explicit raw evidence"
            )
        self._profile = profile
        self._transport: SseTransport = transport or UrllibSseTransport().post_stream
        self._credential_broker = credential_broker
        self._monotonic = monotonic

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self.component_id,
            version="0.1.0",
            interface_version="1",
            source=PluginSource(distribution="memrl-framework", source_hash="in-tree"),
            config_schema="openai_sse_model_runtime/v1",
            capabilities=[
                "single_turn",
                "raw_transport_logging",
                "usage",
                "streaming_transport",
            ],
            deterministic=False,
            replayable=False,
            required_artifact_schemas=[
                "provider_request_bytes/v1",
                "provider_response_bytes/v1",
            ],
        )

    def _credential(self) -> PreparedCredential | None:
        provider = self._profile.provider
        if provider.auth_mode == "none":
            return None
        if self._credential_broker is None or provider.credential_id is None:
            raise OpenAiSseModelRuntimeError(
                "credential: bearer profile requires a credential broker"
            )
        try:
            return self._credential_broker.prepare(provider.credential_id)
        except CredentialBrokerError as exc:
            raise OpenAiSseModelRuntimeError(f"credential: {exc}") from exc

    def _headers(self, credential: PreparedCredential | None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **self._profile.provider.allowed_nonsecret_headers,
        }
        if credential is not None:
            secret = credential.file.read_text(encoding="utf-8")
            headers["Authorization"] = f"Bearer {secret}"
        return headers

    def _timeout_error(
        self,
        request: ModelTurnRequest,
        prior_raw_requests: list[ProviderRawRequestPayload],
        raw_request: ProviderRawRequestPayload,
    ) -> ModelTurnTimeoutError:
        assert request.timeout_seconds is not None
        return ModelTurnTimeoutError(
            ModelTurnTimeoutRecord(
                prior_raw_requests=prior_raw_requests,
                raw_request=raw_request,
                timeout=ProviderTimeoutPayload(
                    request_id=request.request_id,
                    attempt=raw_request.attempt,
                    timeout_seconds=request.timeout_seconds,
                ),
            )
        )

    def _fatal(
        self,
        message: str,
        prior_raw_requests: list[ProviderRawRequestPayload],
        raw_request: ProviderRawRequestPayload,
        *,
        status: int,
        body: bytes,
    ) -> OpenAiSseModelRuntimeError:
        return OpenAiSseModelRuntimeError(
            message,
            prior_raw_requests=prior_raw_requests,
            raw_request=raw_request,
            raw_response=ProviderRawResponsePayload(
                request_id=raw_request.request_id,
                attempt=raw_request.attempt,
                body_base64=base64.b64encode(body).decode("ascii"),
                status=status,
                final=True,
            ),
        )

    def complete(self, request: ModelTurnRequest) -> ModelTurnExecution:
        if request.tools:
            raise OpenAiSseModelRuntimeError(
                "streaming model runtime v1 is single-turn and rejects tool surfaces"
            )
        body = build_stream_body(self._profile, request)
        if len(body) > self._profile.transport.max_request_bytes:
            raise OpenAiSseModelRuntimeError("provider_transport: request exceeds byte limit")
        credential = self._credential()
        scrub = credential.scrub if credential is not None else (lambda text: text)
        url = self._profile.provider.base_url.rstrip("/") + "/chat/completions"
        try:
            headers = self._headers(credential)
            deadline = (
                None
                if request.timeout_seconds is None
                else self._monotonic() + request.timeout_seconds
            )
            max_attempts = self._profile.transport.max_retries + 1
            prior_raw_requests: list[ProviderRawRequestPayload] = []
            attempt = 0
            while True:
                attempt += 1
                raw_request = ProviderRawRequestPayload(
                    request_id=request.request_id,
                    attempt=attempt,
                    body_base64=base64.b64encode(body).decode("ascii"),
                )
                raw = bytearray()
                timeout_seconds = self._profile.transport.request_timeout_seconds
                if deadline is not None:
                    timeout_seconds = min(timeout_seconds, max(0.001, deadline - self._monotonic()))
                try:
                    handle = self._transport(url, headers, body, timeout_seconds)
                    for chunk in handle.chunks:
                        raw.extend(chunk)
                    observed_status = handle.status
                except SseHttpError as exc:
                    if exc.status in _RETRIABLE_HTTP_STATUSES:
                        if deadline is not None and self._monotonic() >= deadline:
                            raise self._timeout_error(
                                request, prior_raw_requests, raw_request
                            ) from exc
                        if attempt >= max_attempts:
                            raise self._fatal(
                                scrub(
                                    f"provider_transport: exhausted {max_attempts} streaming "
                                    f"attempts: HTTP {exc.status}"
                                ),
                                prior_raw_requests,
                                raw_request,
                                status=exc.status,
                                body=exc.body,
                            ) from exc
                        prior_raw_requests.append(raw_request)
                        continue
                    raise self._fatal(
                        scrub(f"provider_transport: HTTP {exc.status}"),
                        prior_raw_requests,
                        raw_request,
                        status=exc.status,
                        body=exc.body,
                    ) from exc
                except Exception as exc:
                    if deadline is not None and self._monotonic() >= deadline:
                        raise self._timeout_error(request, prior_raw_requests, raw_request) from exc
                    if attempt >= max_attempts:
                        raw_response = (
                            ProviderRawResponsePayload(
                                request_id=request.request_id,
                                attempt=attempt,
                                body_base64=base64.b64encode(bytes(raw)).decode("ascii"),
                                status=0,
                                final=True,
                            )
                            if raw
                            else None
                        )
                        raise OpenAiSseModelRuntimeError(
                            scrub(
                                f"provider_transport: exhausted {max_attempts} streaming "
                                f"attempts: {exc}"
                            ),
                            prior_raw_requests=prior_raw_requests,
                            raw_request=raw_request,
                            raw_response=raw_response,
                        ) from exc
                    prior_raw_requests.append(raw_request)
                    continue
                try:
                    message, finish_reason, usage = parse_sse_stream(
                        bytes(raw), expected_model=self._profile.model.id
                    )
                except _SseProtocolError as exc:
                    # A completed-but-invalid stream is the signature of a
                    # server-side mid-stream abort (EOF without [DONE], bare
                    # 500 error frame) - transient, so it retries like any
                    # transport failure instead of failing the episode on
                    # attempt 1 (20260903b run-b evidence: 4.7MB of healthy
                    # deltas, then a bare {"error":{"code":"500"}} line).
                    partial = ProviderRawResponsePayload(
                        request_id=request.request_id,
                        attempt=attempt,
                        body_base64=base64.b64encode(bytes(raw)).decode("ascii"),
                        status=observed_status,
                        final=True,
                    )
                    if deadline is not None and self._monotonic() >= deadline:
                        raise self._timeout_error(request, prior_raw_requests, raw_request) from exc
                    if attempt >= max_attempts:
                        raise OpenAiSseModelRuntimeError(
                            f"provider_schema (after {max_attempts} attempts): {exc}",
                            prior_raw_requests=prior_raw_requests,
                            raw_request=raw_request,
                            raw_response=partial,
                        ) from exc
                    prior_raw_requests.append(raw_request)
                    continue
                final_usage = UsagePayload(
                    request_id=request.request_id,
                    input_tokens=usage[0],
                    output_tokens=usage[1],
                )
                result = ModelTurnResult(
                    request_id=request.request_id,
                    provider_model=self._profile.model.id,
                    message=message,
                    finish_reason=finish_reason,
                    usage=final_usage,
                )
                return ModelTurnExecution(
                    prior_raw_requests=prior_raw_requests,
                    raw_request=raw_request,
                    raw_responses=[
                        ProviderRawResponsePayload(
                            request_id=request.request_id,
                            attempt=attempt,
                            body_base64=base64.b64encode(bytes(raw)).decode("ascii"),
                            status=observed_status,
                            final=True,
                        )
                    ],
                    result=result,
                )
        finally:
            if credential is not None:
                credential.cleanup()
