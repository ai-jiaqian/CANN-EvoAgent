"""Agent runtime contracts (architecture section 7).

Runtimes see only neutral requests: canonical messages, resource refs,
memory context, tool specs, budget, seed and session policy. They never see
task internals, memory stores or experiment arms. Tool execution stays on
the Python engine side through ``ToolGateway`` so budgets, admission and
logging are uniform.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field, field_validator, model_validator

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.plugin import PluginManifest


class ToolSpec(StrictModel):
    """Neutral tool definition exposed to the agent."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    name: str = Field(min_length=1)
    description: str
    input_schema: dict[str, Any] = Field(default_factory=dict)


class ToolBinding(StrictModel):
    """A tool spec plus the engine-side executor name.

    The engine executes tools through ``ToolGateway.call``; runtimes only
    forward tool calls and results across the wire.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    spec: ToolSpec
    executor: str = Field(min_length=1)


class AgentMessage(StrictModel):
    """One canonical chat message."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None


class MemoryContext(StrictModel):
    """Fully rendered memory context actually injected into the prompt.

    The complete injected text is persisted (not just memory IDs) so replay
    and audits never depend on re-rendering.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    injected_text: str
    memory_ids: list[str] = Field(default_factory=list)
    token_count: int | None = Field(default=None, ge=0)


class Budget(StrictModel):
    """Per-Episode budget limits; ``None`` tracks usage without enforcing a cap."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    max_agent_turns: int | None = Field(default=None, gt=0)
    max_input_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    max_tool_calls: int | None = Field(default=None, gt=0)
    max_wall_time_seconds: float | None = Field(default=None, gt=0)


class SessionPolicy(StrictModel):
    """Session requirements for formal runs."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    fresh_session: bool = True
    # A fresh Episode starts a new Session; a controlled interruption of that
    # same Episode may reopen its own persisted Session.
    resume_interrupted_session: bool = True
    raw_transport_logging: bool = True


class AgentInput(StrictModel):
    """Neutral initial input handed to the runtime."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    messages: list[AgentMessage] = Field(default_factory=list)
    resource_refs: list[str] = Field(default_factory=list)


class AgentRunRequest(StrictModel):
    """Complete runtime request. Contains no task-internal objects."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str = Field(min_length=1)
    messages: list[AgentMessage] = Field(default_factory=list)
    resource_refs: list[str] = Field(default_factory=list)
    workspace_path: str | None = None
    memory_context: MemoryContext | None = None
    tools: list[ToolSpec] = Field(default_factory=list)
    budget: Budget
    seed: int = Field(ge=0)
    session_policy: SessionPolicy = Field(default_factory=SessionPolicy)
    # Count of Agent turns already durably charged for this still-open Episode.
    # It is Engine-owned and lets a reopened Pi Session continue turn identity
    # rather than replaying turn 1.
    resume_turn_offset: int = Field(default=0, ge=0)
    # Count of logical compactions already durably started for this still-open
    # Episode. A reopened Runtime continues the same compaction namespace and
    # cumulative compaction budget instead of replaying compaction 1.
    resume_compaction_offset: int = Field(default=0, ge=0)
    # A code-upgrade continuation may deliberately start a new private Runtime
    # Session while retaining the Engine-owned turn namespace and workspace.
    # This is distinct from silently reopening a possibly torn Session file.
    session_resume_mode: Literal["persisted", "continuation"] = "persisted"


class AgentResult(StrictModel):
    """Final runtime result for an episode."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    episode_id: str = Field(min_length=1)
    final_text: str
    num_turns: int = Field(ge=0)
    finish_reason: str = Field(min_length=1)


class RuntimeEventKind(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Streaming runtime event kinds."""

    PROVIDER_RAW_REQUEST = "provider_raw_request"
    PROVIDER_RAW_RESPONSE = "provider_raw_response"
    PROVIDER_TIMEOUT = "provider_timeout"
    PROVIDER_ABORT = "provider_abort"
    TURN_START = "turn_start"
    COMPACTION_START = "compaction_start"
    COMPACTION_END = "compaction_end"
    MESSAGE = "message"
    TOOL_REQUEST = "tool_request"
    TOOL_RESULT = "tool_result"
    USAGE = "usage"
    FINISHED = "finished"
    ERROR = "error"


def _validate_base64(value: str) -> str:
    """Require valid standard base64 (fail-closed on corrupt evidence)."""
    try:
        base64.b64decode(value.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError("payload body must be valid base64-encoded bytes") from exc
    return value


class ProviderRawRequestPayload(StrictModel):
    """Fully serialized provider request body, exactly as sent.

    ``request_id`` is assigned by the runtime and correlates the request with
    its raw response events and usage event. ``body_base64`` is the exact
    request body bytes, base64-encoded so arbitrary bytes survive JSON.
    Transient evidence: the engine persists the decoded bytes to the CAS and
    records only the artifact reference in canonical events. Authentication
    headers are stripped at the transport boundary and never appear here.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    call_kind: Literal["agent", "compaction"] = "agent"
    call_index: int | None = Field(default=None, ge=1)
    provider_session_id: str | None = Field(default=None, min_length=1)
    provider_session_kind: Literal["main", "subagent"] | None = None
    body_base64: str

    _body_valid = field_validator("body_base64")(_validate_base64)

    def body_bytes(self) -> bytes:
        """Decoded exact request body bytes."""
        return base64.b64decode(self.body_base64.encode("ascii"), validate=True)

    @model_validator(mode="after")
    def _classification_consistent(self) -> ProviderRawRequestPayload:
        if self.call_kind == "compaction" and self.call_index is None:
            raise ValueError("compaction provider request requires call_index")
        if (self.provider_session_id is None) != (self.provider_session_kind is None):
            raise ValueError("provider request Session identity must be complete")
        return self


class ProviderRawResponsePayload(StrictModel):
    """Raw provider response body or chunk, exactly as received.

    ``request_id`` correlates this response with its raw request. Streamed
    providers emit one event per chunk with ``final=False`` and exactly one
    terminal event with ``final=True``; non-streamed providers emit exactly
    one ``final=True`` event. The flag is required — forgetting it produces
    a structurally invalid payload, not a silent non-terminal response.
    Transient like the request body.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    call_kind: Literal["agent", "compaction"] = "agent"
    call_index: int | None = Field(default=None, ge=1)
    provider_session_id: str | None = Field(default=None, min_length=1)
    provider_session_kind: Literal["main", "subagent"] | None = None
    body_base64: str
    status: int | None = None
    final: bool

    _body_valid = field_validator("body_base64")(_validate_base64)

    def body_bytes(self) -> bytes:
        """Decoded exact response body/chunk bytes."""
        return base64.b64decode(self.body_base64.encode("ascii"), validate=True)

    @model_validator(mode="after")
    def _classification_consistent(self) -> ProviderRawResponsePayload:
        if self.call_kind == "compaction" and self.call_index is None:
            raise ValueError("compaction provider response requires call_index")
        if (self.provider_session_id is None) != (self.provider_session_kind is None):
            raise ValueError("provider response Session identity must be complete")
        return self


class ProviderTimeoutPayload(StrictModel):
    """Auditable terminal transport state when no provider response arrived."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    timeout_seconds: float = Field(gt=0)
    reason: Literal["episode_deadline", "request_deadline"] = "episode_deadline"


class ProviderAbortPayload(StrictModel):
    """Auditable terminal transport state for a caller-aborted attempt.

    The runtime (Pi session) cancelled or superseded the in-flight request —
    for example a delegated session aborted mid-call. Like a timeout, the
    attempt keeps request-only evidence: no response bytes are fabricated.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    reason: Literal["caller_abort"]


class TurnStartPayload(StrictModel):
    """Start of one agent turn (one LLM response plus its tool calls)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    turn_index: int = Field(ge=1)


class CompactionStartPayload(StrictModel):
    """Pi began one bounded context summarization call."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    compaction_index: int = Field(ge=1)
    reason: Literal["threshold", "overflow"]


class CompactionEndPayload(StrictModel):
    """Auditable terminal state of one Pi context compaction."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    compaction_index: int = Field(ge=1)
    reason: Literal["threshold", "overflow"]
    successful: bool
    aborted: bool
    will_retry: bool
    summary: str | None = None
    first_kept_entry_id: str | None = None
    tokens_before: int | None = Field(default=None, ge=0)
    estimated_tokens_after: int | None = Field(default=None, ge=0)
    error_message: str | None = None

    @model_validator(mode="after")
    def _terminal_consistent(self) -> CompactionEndPayload:
        if self.successful:
            if self.aborted or self.error_message is not None:
                raise ValueError("successful compaction cannot be aborted or carry an error")
            if self.summary is None or self.first_kept_entry_id is None:
                raise ValueError("successful compaction requires summary and kept-entry identity")
            if self.tokens_before is None or self.estimated_tokens_after is None:
                raise ValueError("successful compaction requires before/after token evidence")
        elif self.summary is not None:
            raise ValueError("failed compaction must not carry a summary")
        elif not self.aborted and self.error_message is None:
            raise ValueError("failed compaction requires aborted=true or an error")
        return self


class AgentMessagePayload(StrictModel):
    """One normalized canonical message produced or consumed by the runtime."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    message: AgentMessage


class ToolRequestPayload(StrictModel):
    """Runtime request for the engine to execute one declared tool."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResultPayload(StrictModel):
    """Result text the runtime received back for one tool request."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    call_id: str = Field(min_length=1)
    output_text: str


class ProviderReportedUsage(StrictModel):
    """Provider-declared totals preserved verbatim for audit."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class UsageReconciliation(StrictModel):
    """Provider-reported usage that disagrees with the counted delivery.

    Relays that switch upstream mid-run reset prompt caches and then report
    usage totals inconsistent with the content actually delivered. The
    delivered content stays valid, so the worker keeps the episode alive,
    charges the counted totals in ``UsagePayload`` fields, and attaches the
    provider's own numbers here for audit instead of failing the episode.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    status: Literal["mismatch"]
    provider_reported: ProviderReportedUsage


class UsagePayload(StrictModel):
    """Total token usage for one complete provider response.

    Emitted exactly once per provider response (never per chunk) and carries
    the response's totals, not deltas. ``request_id`` correlates the usage
    with its raw request/response events so the budget ledger charges each
    response exactly once. ``reconciliation`` is present only when the
    provider-reported totals disagreed with the counted delivery; the token
    fields always carry the counted values.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    call_kind: Literal["agent", "compaction"] = "agent"
    call_index: int | None = Field(default=None, ge=1)
    provider_session_id: str | None = Field(default=None, min_length=1)
    provider_session_kind: Literal["main", "subagent"] | None = None
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    reconciliation: UsageReconciliation | None = None

    @model_validator(mode="after")
    def _classification_consistent(self) -> UsagePayload:
        if self.call_kind == "compaction" and self.call_index is None:
            raise ValueError("compaction usage requires call_index")
        if (self.provider_session_id is None) != (self.provider_session_kind is None):
            raise ValueError("provider Usage Session identity must be complete")
        return self


class FinishedPayload(StrictModel):
    """Terminal runtime result; exactly one per episode run."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    result: AgentResult


class RuntimeErrorPayload(StrictModel):
    """Runtime-level failure evidence (classified by the task plugin later)."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    stage: str = Field(min_length=1)
    message: str


#: Typed payload model for each runtime event kind.
RUNTIME_PAYLOAD_MODELS: dict[RuntimeEventKind, type[StrictModel]] = {
    RuntimeEventKind.PROVIDER_RAW_REQUEST: ProviderRawRequestPayload,
    RuntimeEventKind.PROVIDER_RAW_RESPONSE: ProviderRawResponsePayload,
    RuntimeEventKind.PROVIDER_TIMEOUT: ProviderTimeoutPayload,
    RuntimeEventKind.PROVIDER_ABORT: ProviderAbortPayload,
    RuntimeEventKind.TURN_START: TurnStartPayload,
    RuntimeEventKind.COMPACTION_START: CompactionStartPayload,
    RuntimeEventKind.COMPACTION_END: CompactionEndPayload,
    RuntimeEventKind.MESSAGE: AgentMessagePayload,
    RuntimeEventKind.TOOL_REQUEST: ToolRequestPayload,
    RuntimeEventKind.TOOL_RESULT: ToolResultPayload,
    RuntimeEventKind.USAGE: UsagePayload,
    RuntimeEventKind.FINISHED: FinishedPayload,
    RuntimeEventKind.ERROR: RuntimeErrorPayload,
}


def parse_runtime_payload(kind: RuntimeEventKind, payload: dict[str, Any]) -> StrictModel:
    """Validate a raw runtime event payload against its typed model.

    Fail-closed: unknown kinds or schema mismatches raise (KeyError /
    pydantic.ValidationError), never silently pass through.
    """
    return RUNTIME_PAYLOAD_MODELS[kind].model_validate(payload)


class RuntimeEvent(StrictModel):
    """One streaming runtime event. Raw transport goes to artifacts."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    kind: RuntimeEventKind
    payload: dict[str, Any] = Field(default_factory=dict)

    def parse_payload(self) -> StrictModel:
        """Return this event's payload validated against its typed model."""
        return parse_runtime_payload(self.kind, self.payload)


@runtime_checkable
class ToolGateway(Protocol):
    """Engine-side tool execution passed to the runtime."""

    def call(self, name: str, arguments: dict[str, Any], *, call_id: str) -> str:
        """Execute a tool by name and return the (possibly truncated) result.

        ``call_id`` is the runtime-assigned identity from the tool request;
        the engine derives stable event operation ids and the idempotency key
        from it, so a deterministic runtime replaying an already-completed
        call short-circuits instead of re-executing.
        """
        ...


@runtime_checkable
class AgentRuntime(Protocol):
    """An agent runtime adapter, e.g. Pi SDK worker, mock, recorded replay."""

    @property
    def manifest(self) -> PluginManifest: ...

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[RuntimeEvent]:
        """Stream runtime events; the last event must be ``FINISHED``."""
        ...
