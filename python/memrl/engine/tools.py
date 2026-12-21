"""Engine-owned Tool Gateway (architecture sections 7, 11, 14).

Runtimes never execute task tools directly: they call this gateway, which
owns admission (only declared tools), budget reservation, canonical
``TOOL_CALL`` / ``TOOL_RESULT_RAW`` events, and raw-output persistence in
the CAS. The exact text returned to the agent and the untruncated raw
output are both recorded; pairing by the runtime-supplied ``call_id`` is
what the completeness validator later checks.

Identity and resume contract:

- The runtime assigns ``call_id`` (from its tool request). All canonical
  operation ids and the budget ``operation_key`` derive from it, so a
  deterministic runtime replaying an already-completed call short-circuits
  against ``completed_calls`` (verified same tool/arguments) instead of
  re-executing, and the budget event dedupes by key.
- The task executor receives a stable ``operation_id`` derived from
  ``call_id`` and must be idempotent with respect to it.
- At-least-once delivery exists in exactly one window: a crash after the
  ``TOOL_CALL`` event (and its budget event) committed but before the
  ``TOOL_RESULT_RAW`` event committed. On resume the unpaired call is
  re-executed; budget is not double-charged (key dedupe) and the executor
  sees the same ``operation_id``.
- If the executor raises unexpectedly, the gateway persists/registers an
  error artifact and the paired ``TOOL_RESULT_RAW`` (``is_error=True``)
  *before* raising ``ToolGatewayExecutionError`` — evidence stays paired
  and complete for classification; such calls are never replayed.

Artifact registration and the result event commit atomically through the
sink's ``append_with_artifact`` (one transaction in the real store), so an
event can never reference an unregistered artifact.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from jsonschema import validators
from jsonschema.exceptions import SchemaError, ValidationError
from pydantic import Field

from memrl.contracts.runtime import ToolBinding, ToolSpec
from memrl.contracts.storage import ArtifactStore
from memrl.contracts.task import ToolExecutionResult
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json, new_id
from memrl.domain.events import (
    ArtifactRef,
    Event,
    EventEnvelope,
    EventId,
    EventType,
    OperationId,
)
from memrl.domain.failure import InfrastructureFailure
from memrl.engine.budget import BudgetKind, BudgetLedger
from memrl.engine.errors import (
    ToolArgumentsRejectedError,
    ToolGatewayError,
    ToolGatewayExecutionError,
)
from memrl.engine.state import EpisodePhase, episode_operation_id

#: Artifact schema tag for untruncated tool outputs.
TOOL_RAW_OUTPUT_SCHEMA = "tool_raw_output/v1"


class CompletedToolCall(StrictModel):
    """One tool call whose canonical call/result pair is fully committed.

    Rebuilt from committed events on resume and passed to the gateway so a
    deterministic runtime replaying the same ``call_id`` short-circuits
    (success) or fails closed (previous executor error).
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    output_text: str
    is_error: bool = False
    fatal_error: bool = False
    infra_retryable: bool | None = None
    infra_reason: str = ""


@runtime_checkable
class CanonicalEventSink(Protocol):
    """Append-only sink for canonical events (SQLite store or test double)."""

    def append(self, event: Event) -> EventEnvelope: ...

    def append_with_artifact(self, event: Event, ref: ArtifactRef) -> EventEnvelope:
        """Atomically register artifact metadata and append the event."""
        ...


@runtime_checkable
class ToolExecutor(Protocol):
    """Task-side executor invoked by the gateway.

    Receives the binding's executor name, the call arguments and a stable
    ``operation_id`` (derived from the runtime ``call_id``) that the
    implementation must treat as an idempotency key.
    """

    def __call__(
        self, executor: str, arguments: dict[str, Any], *, operation_id: str
    ) -> ToolExecutionResult: ...


class EngineToolGateway:
    """ToolGateway implementation bound to one episode."""

    component_id = "engine_tool_gateway_v1"

    def __init__(
        self,
        *,
        run_id: str,
        episode_id: str,
        bindings: Sequence[ToolBinding],
        execute: ToolExecutor,
        artifact_store: ArtifactStore,
        event_sink: CanonicalEventSink,
        budget: BudgetLedger,
        wall_time: Callable[[], datetime] | None = None,
        completed_calls: Sequence[CompletedToolCall] = (),
    ) -> None:
        names = [binding.spec.name for binding in bindings]
        if len(set(names)) != len(names):
            raise ToolGatewayError(f"duplicate tool bindings: {sorted(names)}")
        self._run_id = run_id
        self._episode_id = episode_id
        self._bindings = {binding.spec.name: binding for binding in bindings}
        self._validators: dict[str, Any] = {}
        for binding in bindings:
            validator_cls = validators.validator_for(binding.spec.input_schema)
            try:
                validator_cls.check_schema(binding.spec.input_schema)
            except SchemaError as exc:
                raise ToolGatewayError(
                    f"invalid input schema for tool {binding.spec.name!r}: {exc.message}"
                ) from exc
            self._validators[binding.spec.name] = validator_cls(binding.spec.input_schema)
        self._execute = execute
        self._artifacts = artifact_store
        self._sink = event_sink
        self._budget = budget
        self._wall_time = wall_time or (lambda: datetime.now(timezone.utc))
        self._completed: dict[str, CompletedToolCall] = {}
        for prior in completed_calls:
            if prior.call_id in self._completed:
                raise ToolGatewayError(f"duplicate completed call id: {prior.call_id!r}")
            self._completed[prior.call_id] = prior

    @property
    def tool_specs(self) -> list[ToolSpec]:
        """Declared tool specs, in binding order."""
        return [binding.spec for binding in self._bindings.values()]

    @property
    def completed_calls(self) -> list[CompletedToolCall]:
        """Completed calls known to this gateway (replay short-circuit set)."""
        return list(self._completed.values())

    def _append(self, event_type: EventType, operation_id: str, payload: dict[str, Any]) -> None:
        event = Event(
            event_id=EventId(new_id()),
            operation_id=OperationId(operation_id),
            event_type=event_type,
            run_id=self._run_id,
            episode_id=self._episode_id,
            wall_time=self._wall_time(),
            payload=payload,
        )
        self._sink.append(event)

    def _append_result(
        self,
        *,
        call_id: str,
        raw_bytes: bytes,
        output_text: str,
        is_error: bool,
        error: str | None,
        metadata: dict[str, Any],
    ) -> None:
        """Persist raw output to the CAS and commit the paired result event.

        Artifact metadata registration and the ``TOOL_RESULT_RAW`` event
        commit atomically through ``append_with_artifact``.
        """
        ref = self._artifacts.put(
            raw_bytes,
            mime="text/plain",
            producer="engine.tool_gateway",
            schema=TOOL_RAW_OUTPUT_SCHEMA,
        )
        event = Event(
            event_id=EventId(new_id()),
            operation_id=OperationId(
                episode_operation_id(
                    self._episode_id, EpisodePhase.RUN_AGENT, f"tool-result:{call_id}"
                )
            ),
            event_type=EventType.TOOL_RESULT_RAW,
            run_id=self._run_id,
            episode_id=self._episode_id,
            wall_time=self._wall_time(),
            payload={
                "call_id": call_id,
                "artifact_sha256": ref.sha256,
                "output_text": output_text,
                "is_error": is_error,
                "error": error,
                "metadata": metadata,
            },
        )
        self._sink.append_with_artifact(event, ref)

    def _record_evaluator_queue_wait(self, *, call_id: str, metadata: dict[str, Any]) -> None:
        """Audit trusted evaluator admission wait without charging work time.

        Task plugins may expose this only from a pinned evaluator launcher. A
        malformed value is ignored here and remains visible in the raw Tool
        artifact; it must never make a neutral Tool result fatal.
        """
        queue = metadata.get("evaluator_queue")
        if not isinstance(queue, dict):
            return
        wait = queue.get("queue_wait_seconds")
        if (
            not isinstance(wait, (int, float))
            or isinstance(wait, bool)
            or not math.isfinite(float(wait))
            or float(wait) <= 0
        ):
            return
        self._budget.consume(
            BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS,
            float(wait),
            operation_key=f"evaluator-queue-wait:tool:{call_id}",
        )

    def _replay(self, name: str, arguments: dict[str, Any], prior: CompletedToolCall) -> str:
        """Return a previously completed call without re-executing."""
        if prior.tool_name != name:
            raise ToolGatewayError(
                f"call id {prior.call_id!r} replay mismatch: completed for "
                f"{prior.tool_name!r}, requested {name!r}"
            )
        if json.loads(canonical_json(prior.arguments)) != json.loads(canonical_json(arguments)):
            raise ToolGatewayError(f"call id {prior.call_id!r} replay mismatch: arguments differ")
        if prior.infra_retryable is not None:
            raise InfrastructureFailure(
                prior.infra_reason, stage="task_infrastructure", retryable=prior.infra_retryable
            )
        if prior.fatal_error:
            raise ToolGatewayError(
                f"call id {prior.call_id!r} previously ended in an executor exception; "
                "it is terminal evidence and cannot be replayed"
            )
        return prior.output_text

    def call(self, name: str, arguments: dict[str, Any], *, call_id: str) -> str:
        """Admit, budget, log, execute and persist one tool call."""
        if not call_id:
            raise ToolGatewayError("call_id is required for tool execution")
        prior = self._completed.get(call_id)
        if prior is not None:
            return self._replay(name, arguments, prior)
        binding = self._bindings.get(name)
        if binding is None:
            raise ToolGatewayError(f"undeclared tool: {name!r}")
        try:
            self._validators[name].validate(arguments)
        except ValidationError as exc:
            location = ".".join(str(part) for part in exc.absolute_path) or "<root>"
            raise ToolArgumentsRejectedError(
                call_id=call_id,
                tool_name=name,
                message=f"at {location}: {exc.message}",
            ) from exc

        # Reserve budget before any irreversible execution. The operation
        # key derives from call_id, so a crash after TOOL_CALL but before
        # TOOL_RESULT_RAW re-executes the call on resume *without*
        # double-charging (the rebuilt ledger already knows the key).
        self._budget.consume(BudgetKind.TOOL_CALL, 1, operation_key=f"tool-call:{call_id}")

        self._append(
            EventType.TOOL_CALL,
            episode_operation_id(self._episode_id, EpisodePhase.RUN_AGENT, f"tool-call:{call_id}"),
            {
                "call_id": call_id,
                "tool_name": name,
                "executor": binding.executor,
                "arguments": arguments,
            },
        )

        operation_id = episode_operation_id(
            self._episode_id, EpisodePhase.RUN_AGENT, f"tool-execute:{call_id}"
        )
        try:
            result = self._execute(binding.executor, arguments, operation_id=operation_id)
        except Exception as exc:
            # Unexpected executor failure: persist/register the error
            # artifact and the paired TOOL_RESULT_RAW *before* raising, so
            # the episode's evidence stays complete for classification.
            error_text = f"{type(exc).__name__}: {exc}"
            self._append_result(
                call_id=call_id,
                raw_bytes=error_text.encode("utf-8"),
                output_text="",
                is_error=True,
                error=error_text,
                metadata={},
            )
            self._completed[call_id] = CompletedToolCall(
                call_id=call_id,
                tool_name=name,
                arguments=arguments,
                output_text="",
                is_error=True,
                fatal_error=True,
            )
            raise ToolGatewayExecutionError(call_id=call_id, tool_name=name, original=exc) from exc
        if not isinstance(result, ToolExecutionResult):
            raise ToolGatewayError(
                f"executor {binding.executor!r} returned {type(result).__name__}, "
                "expected ToolExecutionResult"
            )

        self._record_evaluator_queue_wait(call_id=call_id, metadata=result.metadata)

        self._append_result(
            call_id=call_id,
            raw_bytes=result.raw_text().encode("utf-8"),
            output_text=result.output_text,
            is_error=result.is_error,
            error=None,
            metadata=result.metadata,
        )
        infra = result.metadata.get("infrastructure_failure")
        infra_retryable = (
            infra.get("retryable")
            if isinstance(infra, dict) and isinstance(infra.get("retryable"), bool)
            else None
        )
        self._completed[call_id] = CompletedToolCall(
            infra_retryable=infra_retryable,
            infra_reason=str(infra.get("reason", "")) if isinstance(infra, dict) else "",
            call_id=call_id,
            tool_name=name,
            arguments=arguments,
            output_text=result.output_text,
            is_error=result.is_error,
            fatal_error=False,
        )
        infra = result.metadata.get("infrastructure_failure")
        if isinstance(infra, dict) and isinstance(infra.get("retryable"), bool):
            raise InfrastructureFailure(
                str(infra.get("reason", "task infrastructure failure")),
                stage="task_infrastructure",
                retryable=infra["retryable"],
            )
        return result.output_text
