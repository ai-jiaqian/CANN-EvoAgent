"""Engine tool gateway: admission, budget, replay, error pairing, CAS."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from memrl.contracts.runtime import Budget, ToolBinding, ToolSpec
from memrl.contracts.task import ToolExecutionResult
from memrl.domain.events import ArtifactRef, Event, EventEnvelope, EventType
from memrl.engine.budget import BudgetKind, BudgetLedger
from memrl.engine.errors import (
    BudgetExhaustedError,
    ToolArgumentsRejectedError,
    ToolGatewayError,
    ToolGatewayExecutionError,
)
from memrl.engine.tools import CompletedToolCall, EngineToolGateway
from memrl.storage.artifact_store import FilesystemArtifactStore

_WALL_TIME = datetime(2026, 7, 30, 12, 0, 0, tzinfo=timezone.utc)


class RecordingSink:
    """Canonical event sink double: assigns seq like the store."""

    def __init__(self) -> None:
        self.events: list[Event] = []
        self.registered: dict[str, ArtifactRef] = {}

    def append(self, event: Event) -> EventEnvelope:
        self.events.append(event)
        return EventEnvelope(seq=len(self.events), event=event)

    def append_with_artifact(self, event: Event, ref: ArtifactRef) -> EventEnvelope:
        existing = self.registered.get(ref.sha256)
        assert existing is None or existing == ref
        self.registered[ref.sha256] = ref
        return self.append(event)


def _wall_time() -> datetime:
    return _WALL_TIME


def _binding(
    name: str = "read_file",
    executor: str = "fs.read",
    input_schema: dict[str, Any] | None = None,
) -> ToolBinding:
    return ToolBinding(
        spec=ToolSpec(
            name=name,
            description="read a file",
            input_schema=input_schema if input_schema is not None else {},
        ),
        executor=executor,
    )


def _ok_execute(executor: str, args: dict[str, Any], *, operation_id: str) -> ToolExecutionResult:
    return ToolExecutionResult(output_text="contents")


def _gateway(
    artifacts: FilesystemArtifactStore,
    sink: RecordingSink,
    *,
    max_tool_calls: int | None = 10,
    execute: Any = None,
    completed_calls: list[CompletedToolCall] | None = None,
    bindings: list[ToolBinding] | None = None,
    budget: BudgetLedger | None = None,
) -> EngineToolGateway:
    return EngineToolGateway(
        run_id="run-1",
        episode_id="ep-1",
        bindings=bindings if bindings is not None else [_binding()],
        execute=execute or _ok_execute,
        artifact_store=artifacts,
        event_sink=sink,
        budget=budget or BudgetLedger(Budget(max_agent_turns=10, max_tool_calls=max_tool_calls)),
        wall_time=_wall_time,
        completed_calls=completed_calls or [],
    )


def test_undeclared_tool_fails_closed(artifacts: FilesystemArtifactStore) -> None:
    gateway = _gateway(artifacts, RecordingSink())
    with pytest.raises(ToolGatewayError, match="undeclared tool"):
        gateway.call("rm_rf", {}, call_id="c1")


def test_call_id_is_required(artifacts: FilesystemArtifactStore) -> None:
    gateway = _gateway(artifacts, RecordingSink())
    with pytest.raises(ToolGatewayError, match="call_id is required"):
        gateway.call("read_file", {}, call_id="")


def test_duplicate_bindings_rejected(artifacts: FilesystemArtifactStore) -> None:
    with pytest.raises(ToolGatewayError, match="duplicate tool bindings"):
        _gateway(
            artifacts,
            RecordingSink(),
            bindings=[_binding("read_file", "fs.read"), _binding("read_file", "fs.other")],
        )


def test_happy_path_persists_pair_and_registers_artifact(
    artifacts: FilesystemArtifactStore,
) -> None:
    sink = RecordingSink()
    gateway = _gateway(artifacts, sink)
    out = gateway.call("read_file", {"path": "desc.md"}, call_id="call-1")
    assert out == "contents"

    assert [event.event_type for event in sink.events] == [
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT_RAW,
    ]
    call_event, result_event = sink.events
    assert call_event.payload["call_id"] == "call-1"
    assert call_event.payload["tool_name"] == "read_file"
    assert call_event.payload["executor"] == "fs.read"
    assert call_event.payload["arguments"] == {"path": "desc.md"}
    assert result_event.payload["call_id"] == "call-1"
    assert result_event.payload["is_error"] is False

    sha = result_event.payload["artifact_sha256"]
    assert artifacts.get(sha) == b"contents"
    assert sha in sink.registered
    # Operation ids derive from the runtime call id (stable across resume).
    assert call_event.operation_id == "episode:ep-1:run_agent:tool-call:call-1"
    assert result_event.operation_id == "episode:ep-1:run_agent:tool-result:call-1"


def test_executor_receives_stable_operation_id(artifacts: FilesystemArtifactStore) -> None:
    seen: list[str] = []

    def execute(executor: str, args: dict[str, Any], *, operation_id: str) -> ToolExecutionResult:
        seen.append(operation_id)
        return ToolExecutionResult(output_text="ok")

    gateway = _gateway(artifacts, RecordingSink(), execute=execute)
    gateway.call("read_file", {}, call_id="call-7")
    assert seen == ["episode:ep-1:run_agent:tool-execute:call-7"]


def test_raw_output_persisted_separately_from_agent_text(
    artifacts: FilesystemArtifactStore,
) -> None:
    sink = RecordingSink()

    def execute(executor: str, args: dict[str, Any], *, operation_id: str) -> ToolExecutionResult:
        return ToolExecutionResult(
            output_text="truncated…",
            raw_output="full output " * 100,
            is_error=False,
            metadata={"total_matches": 120, "truncated": True},
        )

    gateway = _gateway(artifacts, sink, execute=execute)
    out = gateway.call("read_file", {}, call_id="c1")
    assert out == "truncated…"
    sha = sink.events[1].payload["artifact_sha256"]
    assert artifacts.get(sha).decode() == "full output " * 100
    assert sink.events[1].payload["metadata"] == {
        "total_matches": 120,
        "truncated": True,
    }


def test_budget_exhaustion_blocks_before_execution(
    artifacts: FilesystemArtifactStore,
) -> None:
    sink = RecordingSink()
    executed: list[str] = []

    def execute(executor: str, args: dict[str, Any], *, operation_id: str) -> ToolExecutionResult:
        executed.append(executor)
        return ToolExecutionResult(output_text="x")

    gateway = _gateway(artifacts, sink, max_tool_calls=1, execute=execute)
    gateway.call("read_file", {}, call_id="c1")
    with pytest.raises(BudgetExhaustedError):
        gateway.call("read_file", {}, call_id="c2")
    assert executed == ["fs.read"]
    assert len(sink.events) == 2  # only the first call/result pair


def test_budget_operation_key_aligns_with_call_id(artifacts: FilesystemArtifactStore) -> None:
    recorded: list[tuple[BudgetKind, float, str, str]] = []

    class Recorder:
        def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
            recorded.append((kind, amount, unit, operation_key))

    ledger = BudgetLedger(Budget(max_agent_turns=10, max_tool_calls=5), recorder=Recorder())
    gateway = _gateway(artifacts, RecordingSink(), budget=ledger)
    gateway.call("read_file", {}, call_id="call-9")
    assert recorded == [(BudgetKind.TOOL_CALL, 1, "calls", "tool-call:call-9")]


def test_evaluator_queue_wait_is_audited_separately_from_tool_budget(
    artifacts: FilesystemArtifactStore,
) -> None:
    recorded: list[tuple[BudgetKind, float, str, str]] = []

    class Recorder:
        def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
            recorded.append((kind, amount, unit, operation_key))

    def execute(executor: str, args: dict[str, Any], *, operation_id: str) -> ToolExecutionResult:
        return ToolExecutionResult(
            output_text="ok",
            metadata={"evaluator_queue": {"queue_wait_seconds": 12.5}},
        )

    ledger = BudgetLedger(Budget(max_agent_turns=10, max_tool_calls=5), recorder=Recorder())
    gateway = _gateway(artifacts, RecordingSink(), execute=execute, budget=ledger)
    gateway.call("read_file", {}, call_id="queue-call")
    assert recorded == [
        (BudgetKind.TOOL_CALL, 1, "calls", "tool-call:queue-call"),
        (
            BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS,
            12.5,
            "seconds",
            "evaluator-queue-wait:tool:queue-call",
        ),
    ]


def test_replay_completed_call_short_circuits_without_reexecution(
    artifacts: FilesystemArtifactStore,
) -> None:
    sink = RecordingSink()
    executed: list[str] = []

    def execute(executor: str, args: dict[str, Any], *, operation_id: str) -> ToolExecutionResult:
        executed.append(executor)
        return ToolExecutionResult(output_text="fresh")

    completed = CompletedToolCall(
        call_id="call-1",
        tool_name="read_file",
        arguments={"path": "a"},
        output_text="prior output",
    )
    recorded: list[str] = []

    class Recorder:
        def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
            recorded.append(operation_key)

    ledger = BudgetLedger(
        Budget(max_agent_turns=10, max_tool_calls=1),
        recorder=Recorder(),
        known_operation_keys=["tool-call:call-1"],
    )
    gateway = _gateway(artifacts, sink, execute=execute, completed_calls=[completed], budget=ledger)
    out = gateway.call("read_file", {"path": "a"}, call_id="call-1")
    assert out == "prior output"
    assert executed == []  # no re-execution
    assert sink.events == []  # no duplicate canonical events
    assert recorded == []  # no double budget charge (key already known)


def test_replay_rejects_mismatched_name_or_arguments(
    artifacts: FilesystemArtifactStore,
) -> None:
    completed = CompletedToolCall(
        call_id="call-1", tool_name="read_file", arguments={"path": "a"}, output_text="x"
    )
    gateway = _gateway(artifacts, RecordingSink(), completed_calls=[completed])
    with pytest.raises(ToolGatewayError, match="replay mismatch"):
        gateway.call("other_tool", {"path": "a"}, call_id="call-1")
    with pytest.raises(ToolGatewayError, match="arguments differ"):
        gateway.call("read_file", {"path": "b"}, call_id="call-1")


def test_expected_tool_error_is_replayable(artifacts: FilesystemArtifactStore) -> None:
    completed = CompletedToolCall(
        call_id="call-1",
        tool_name="read_file",
        arguments={},
        output_text="compile failed",
        is_error=True,
        fatal_error=False,
    )
    gateway = _gateway(artifacts, RecordingSink(), completed_calls=[completed])
    assert gateway.call("read_file", {}, call_id="call-1") == "compile failed"


def test_executor_exception_call_is_not_replayable(
    artifacts: FilesystemArtifactStore,
) -> None:
    completed = CompletedToolCall(
        call_id="call-1",
        tool_name="read_file",
        arguments={},
        output_text="",
        is_error=True,
        fatal_error=True,
    )
    gateway = _gateway(artifacts, RecordingSink(), completed_calls=[completed])
    with pytest.raises(ToolGatewayError, match="cannot be replayed"):
        gateway.call("read_file", {}, call_id="call-1")


def test_input_schema_rejects_arguments_before_budget_or_execution(
    artifacts: FilesystemArtifactStore,
) -> None:
    sink = RecordingSink()
    binding = _binding(
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        }
    )
    gateway = _gateway(artifacts, sink, bindings=[binding])
    with pytest.raises(ToolArgumentsRejectedError, match="invalid arguments") as exc_info:
        gateway.call("read_file", {"path": 1}, call_id="bad-args")
    assert exc_info.value.call_id == "bad-args"
    assert exc_info.value.tool_name == "read_file"
    assert sink.events == []


def test_invalid_tool_schema_rejected_at_gateway_construction(
    artifacts: FilesystemArtifactStore,
) -> None:
    invalid = _binding(input_schema={"type": "not-a-json-schema-type"})
    with pytest.raises(ToolGatewayError, match="invalid input schema"):
        _gateway(artifacts, RecordingSink(), bindings=[invalid])


def test_executor_exception_persists_error_pair_before_raising(
    artifacts: FilesystemArtifactStore,
) -> None:
    sink = RecordingSink()

    def failing(executor: str, args: dict[str, Any], *, operation_id: str) -> ToolExecutionResult:
        raise RuntimeError("backend exploded")

    gateway = _gateway(artifacts, sink, execute=failing)
    with pytest.raises(ToolGatewayExecutionError) as exc_info:
        gateway.call("read_file", {}, call_id="call-1")
    assert exc_info.value.call_id == "call-1"
    assert isinstance(exc_info.value.original, RuntimeError)

    assert [event.event_type for event in sink.events] == [
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT_RAW,
    ]
    result_event = sink.events[1]
    assert result_event.payload["call_id"] == "call-1"
    assert result_event.payload["is_error"] is True
    assert "RuntimeError: backend exploded" in result_event.payload["error"]
    sha = result_event.payload["artifact_sha256"]
    assert artifacts.get(sha) == b"RuntimeError: backend exploded"
    assert sha in sink.registered
    # The failed call is recorded as terminal evidence; replay fails closed.
    with pytest.raises(ToolGatewayError, match="cannot be replayed"):
        gateway.call("read_file", {}, call_id="call-1")


def test_wrong_executor_return_type_fails_closed(
    artifacts: FilesystemArtifactStore,
) -> None:
    gateway = _gateway(
        artifacts, RecordingSink(), execute=lambda e, a, *, operation_id: "bare string"
    )
    with pytest.raises(ToolGatewayError, match="ToolExecutionResult"):
        gateway.call("read_file", {}, call_id="c1")


def test_duplicate_completed_call_ids_rejected(artifacts: FilesystemArtifactStore) -> None:
    completed = CompletedToolCall(
        call_id="c1", tool_name="read_file", arguments={}, output_text="x"
    )
    with pytest.raises(ToolGatewayError, match="duplicate completed call id"):
        _gateway(artifacts, RecordingSink(), completed_calls=[completed, completed])


def test_infrastructure_tool_result_is_persisted_before_interrupt_and_replay(artifacts):
    from memrl.domain.failure import InfrastructureFailure

    sink = RecordingSink()
    executions = []

    def execute(*args, **kwargs):
        executions.append(1)
        return ToolExecutionResult(
            output_text="NPU failed",
            raw_output="raw device evidence",
            is_error=True,
            metadata={
                "infrastructure_failure": {
                    "reason": "npu_initialization_failure",
                    "retryable": False,
                }
            },
        )

    gateway = _gateway(artifacts, sink, execute=execute)
    for _ in range(2):
        with pytest.raises(InfrastructureFailure, match="npu_initialization_failure"):
            gateway.call("read_file", {}, call_id="infra-tool")
    assert executions == [1]
    results = [e for e in sink.events if e.event_type is EventType.TOOL_RESULT_RAW]
    assert len(results) == 1
    assert results[0].payload["metadata"]["infrastructure_failure"]["retryable"] is False
    assert sink.registered
