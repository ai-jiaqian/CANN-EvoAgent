"""Single-turn model inference contracts for benchmark-controlled Episodes.

Unlike :class:`memrl.contracts.runtime.AgentRuntime`, a ``ModelRuntime`` never
owns an agent/environment loop. It performs exactly one provider inference
turn and returns normalized assistant text/tool calls plus the raw transport
and Usage evidence needed by the Engine/driver.
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, model_validator

from memrl.contracts.runtime import (
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    ProviderTimeoutPayload,
    ToolSpec,
    UsagePayload,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, JsonValue, StrictModel
from memrl.domain.plugin import PluginManifest


class ModelToolCall(StrictModel):
    """One normalized provider function/tool call."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class ModelMessage(StrictModel):
    """Canonical model-turn message, including replayable tool history."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    reasoning_content: str | None = None
    tool_calls: list[ModelToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def _shape_valid(self) -> ModelMessage:
        if self.role == "tool":
            if self.tool_call_id is None:
                raise ValueError("tool messages require tool_call_id")
        elif self.tool_call_id is not None:
            raise ValueError("tool_call_id is only valid on tool messages")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("tool_calls are only valid on assistant messages")
        if self.reasoning_content is not None and self.role != "assistant":
            raise ValueError("reasoning_content is only valid on assistant messages")
        return self


class ModelTurnRequest(StrictModel):
    """One provider inference turn controlled by a benchmark driver."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    episode_id: str = Field(min_length=1)
    messages: list[ModelMessage] = Field(min_length=1)
    tools: list[ToolSpec] = Field(default_factory=list)
    seed: int = Field(ge=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    timeout_seconds: float | None = Field(default=None, gt=0)
    tool_choice: Literal["auto", "none", "required"] = "auto"
    allow_undeclared_tool_calls: bool = False

    @model_validator(mode="after")
    def _tools_valid(self) -> ModelTurnRequest:
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("tool names must be unique within one model turn")
        if not self.tools and self.tool_choice == "required":
            raise ValueError("tool_choice=required needs at least one declared tool")
        return self


class ModelTurnTimeoutRecord(StrictModel):
    """Raw request evidence for a model turn ended by its caller deadline."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    prior_raw_requests: list[ProviderRawRequestPayload] = Field(default_factory=list)
    raw_request: ProviderRawRequestPayload
    timeout: ProviderTimeoutPayload

    @model_validator(mode="after")
    def _correlation_valid(self) -> ModelTurnTimeoutRecord:
        request_id = self.raw_request.request_id
        raw_requests = [*self.prior_raw_requests, self.raw_request]
        if self.timeout.request_id != request_id:
            raise ValueError("provider timeout/raw request request_id mismatch")
        if self.timeout.attempt != self.raw_request.attempt:
            raise ValueError("provider timeout/raw request attempt mismatch")
        if any(raw.request_id != request_id for raw in raw_requests):
            raise ValueError("model timeout raw request ids disagree")
        attempts = [raw.attempt for raw in raw_requests]
        if attempts != list(range(1, self.raw_request.attempt + 1)):
            raise ValueError("model timeout raw request attempts must be contiguous from 1")
        return self


class ModelTurnTimeoutError(TimeoutError):
    """A model turn reached its explicit caller-owned wall-time deadline."""

    def __init__(self, record: ModelTurnTimeoutRecord) -> None:
        super().__init__(
            f"model request {record.timeout.request_id} exceeded "
            f"{record.timeout.timeout_seconds:.3f}s Episode deadline"
        )
        self.record = record


class ModelTurnResult(StrictModel):
    """Normalized terminal result for one model inference turn."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    provider_model: str = Field(min_length=1)
    message: ModelMessage
    finish_reason: str = Field(min_length=1)
    usage: UsagePayload

    @model_validator(mode="after")
    def _correlation_valid(self) -> ModelTurnResult:
        if self.message.role != "assistant":
            raise ValueError("model turn result must contain an assistant message")
        if self.usage.request_id != self.request_id:
            raise ValueError("model turn Usage request_id mismatch")
        return self


class ModelTurnExecution(StrictModel):
    """Result plus exact raw provider evidence for one inference turn."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    prior_raw_requests: list[ProviderRawRequestPayload] = Field(default_factory=list)
    raw_request: ProviderRawRequestPayload
    raw_responses: list[ProviderRawResponsePayload] = Field(min_length=1)
    result: ModelTurnResult

    @model_validator(mode="after")
    def _raw_correlation_valid(self) -> ModelTurnExecution:
        request_id = self.result.request_id
        raw_requests = [*self.prior_raw_requests, self.raw_request]
        if any(raw.request_id != request_id for raw in raw_requests):
            raise ValueError("raw request/result request_id mismatch")
        attempts = [raw.attempt for raw in raw_requests]
        if attempts != list(range(1, self.raw_request.attempt + 1)):
            raise ValueError("raw request retry attempts must be contiguous from 1")
        finals = 0
        for index, response in enumerate(self.raw_responses):
            if response.request_id != request_id:
                raise ValueError("raw response/result request_id mismatch")
            if response.attempt not in attempts:
                raise ValueError("raw response has no matching request attempt")
            if response.final:
                finals += 1
                if index != len(self.raw_responses) - 1:
                    raise ValueError("only the last raw response may be final")
        if finals != 1:
            raise ValueError("model turn requires exactly one final raw response")
        return self


@runtime_checkable
class ModelRuntime(Protocol):
    """Provider/model adapter that executes exactly one inference turn."""

    @property
    def manifest(self) -> PluginManifest: ...

    def complete(self, request: ModelTurnRequest) -> ModelTurnExecution: ...
