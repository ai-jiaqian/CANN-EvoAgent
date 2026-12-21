"""Engine ↔ real SQLite/CAS integration smoke.

Covers the paths unit doubles cannot: artifact registration via
``append_with_artifact``, the budget recorder wiring into canonical
``BUDGET_CONSUMED`` events, tool call/result pairing in the real store,
replay == live projection parity, and crash-resume (rebuilt gateway +
ledger from persisted state, replayed call short-circuits, no duplicate
operations).
"""

from __future__ import annotations

from typing import Any

from conftest import WALL_TIME, fake_hash, make_episode, make_run
from memrl.contracts.runtime import Budget, ToolBinding, ToolSpec
from memrl.contracts.task import ToolExecutionResult
from memrl.domain.events import EventType
from memrl.engine.budget import BudgetKind, BudgetLedger
from memrl.engine.completeness import EpisodeEvidence, validate_episode_completeness
from memrl.engine.tools import CompletedToolCall, EngineToolGateway
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.replay import replay_store, validate_store
from memrl.storage.sqlite_store import SQLiteEventStore


class StoreBudgetRecorder:
    """ConsumptionRecorder persisting canonical budget events to the store."""

    def __init__(self, store: SQLiteEventStore, run_id: str, episode_id: str) -> None:
        self._store = store
        self._run_id = run_id
        self._episode_id = episode_id

    def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
        with self._store.transaction("budget") as txn:
            txn.record_budget_consumption(
                run_id=self._run_id,
                episode_id=self._episode_id,
                kind=kind.value,
                amount=amount,
                unit=unit,
                operation_key=operation_key,
                detail={},
                operation_id=f"budget:{self._episode_id}:{operation_key}",
                wall_time=WALL_TIME,
            )


def _binding() -> ToolBinding:
    return ToolBinding(
        spec=ToolSpec(name="read_file", description="read a file", input_schema={}),
        executor="fs.read",
    )


def _execute(executor: str, args: dict[str, Any], *, operation_id: str) -> ToolExecutionResult:
    path = str(args.get("path", ""))
    return ToolExecutionResult(
        output_text=f"text:{path}",
        raw_output=f"raw:{path}:{'x' * 5000}",
    )


def _completed_from_events(store: SQLiteEventStore, episode_id: str) -> list[CompletedToolCall]:
    """Rebuild the gateway's replay set from committed paired events."""
    calls: dict[str, dict[str, Any]] = {}
    results: dict[str, dict[str, Any]] = {}
    for envelope in store.iter_episode_events(episode_id):
        if envelope.event_type is EventType.TOOL_CALL:
            calls[str(envelope.event.payload["call_id"])] = envelope.event.payload
        elif envelope.event_type is EventType.TOOL_RESULT_RAW:
            results[str(envelope.event.payload["call_id"])] = envelope.event.payload
    completed: list[CompletedToolCall] = []
    for call_id in sorted(set(calls) & set(results)):
        completed.append(
            CompletedToolCall(
                call_id=call_id,
                tool_name=str(calls[call_id]["tool_name"]),
                arguments=calls[call_id]["arguments"],
                output_text=str(results[call_id]["output_text"]),
                is_error=bool(results[call_id]["is_error"]),
                fatal_error=results[call_id].get("error") is not None,
            )
        )
    return completed


def _make_gateway(
    store: SQLiteEventStore,
    artifacts: FilesystemArtifactStore,
    ledger: BudgetLedger,
    completed: list[CompletedToolCall],
) -> EngineToolGateway:
    return EngineToolGateway(
        run_id="run-1",
        episode_id="ep-1",
        bindings=[_binding()],
        execute=_execute,
        artifact_store=artifacts,
        event_sink=store,
        budget=ledger,
        wall_time=lambda: WALL_TIME,
        completed_calls=completed,
    )


def test_gateway_real_store_crash_resume_replay_parity(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore
) -> None:
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="op:episode", wall_time=WALL_TIME)

    budget = Budget(max_agent_turns=8, max_tool_calls=4)
    recorder = StoreBudgetRecorder(store, "run-1", "ep-1")
    ledger = BudgetLedger(budget, recorder=recorder)
    gateway = _make_gateway(store, artifacts, ledger, [])

    # --- live execution: two tool calls ------------------------------- #
    out1 = gateway.call("read_file", {"path": "a.md"}, call_id="call-1")
    out2 = gateway.call("read_file", {"path": "b.md"}, call_id="call-2")
    assert (out1, out2) == ("text:a.md", "text:b.md")

    events = list(store.iter_episode_events("ep-1"))
    tool_events = [
        e for e in events if e.event_type in {EventType.TOOL_CALL, EventType.TOOL_RESULT_RAW}
    ]
    assert [e.event_type for e in tool_events] == [
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT_RAW,
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT_RAW,
    ]
    assert [e.event.payload["call_id"] for e in tool_events] == [
        "call-1",
        "call-1",
        "call-2",
        "call-2",
    ]

    # Raw artifacts: CAS bytes hold the untruncated output and every result
    # artifact is registered in the store's artifact table.
    for result_event in tool_events[1::2]:
        sha = str(result_event.event.payload["artifact_sha256"])
        assert store.get_artifact_ref(sha) is not None
        raw = artifacts.get(sha).decode()
        assert raw.startswith("raw:")
        assert len(raw) > 5000

    # Budget: two canonical consumption rows with stable operation keys.
    budget_rows = store.list_budget_events("run-1")
    assert [(r.kind, r.amount, r.operation_key) for r in budget_rows] == [
        ("tool_call", 1.0, "tool-call:call-1"),
        ("tool_call", 1.0, "tool-call:call-2"),
    ]

    # --- crash + resume: rebuild from persisted state only ------------ #
    resumed_ledger = BudgetLedger.from_records(
        budget, store.list_budget_events("run-1"), recorder=recorder
    )
    resumed_gateway = _make_gateway(
        store, artifacts, resumed_ledger, _completed_from_events(store, "ep-1")
    )

    # Replayed call short-circuits: no new events, no double budget charge.
    seq_before_replay = store.latest_seq()
    assert resumed_gateway.call("read_file", {"path": "a.md"}, call_id="call-1") == "text:a.md"
    assert store.latest_seq() == seq_before_replay
    assert len(store.list_budget_events("run-1")) == 2

    # New work after resume lands with a fresh call id.
    assert resumed_gateway.call("read_file", {"path": "c.md"}, call_id="call-3") == "text:c.md"
    rows = store.list_budget_events("run-1")
    assert [r.operation_key for r in rows] == [
        "tool-call:call-1",
        "tool-call:call-2",
        "tool-call:call-3",
    ]

    # Idempotent re-apply of an already-committed operation id returns the
    # original envelope instead of duplicating rows.
    first_seq = store.latest_seq()
    again = _make_gateway(
        store,
        artifacts,
        BudgetLedger.from_records(budget, store.list_budget_events("run-1"), recorder=recorder),
        _completed_from_events(store, "ep-1"),
    )
    assert again.call("read_file", {"path": "c.md"}, call_id="call-3") == "text:c.md"
    assert store.latest_seq() == first_seq

    # --- replay parity + completeness --------------------------------- #
    assert replay_store(store) == store.read_projection_snapshot()
    report = validate_store(store)
    assert report.ok, report.issues

    result_artifacts = [
        str(e.event.payload["artifact_sha256"])
        for e in store.iter_episode_events("ep-1")
        if e.event_type is EventType.TOOL_RESULT_RAW
    ]
    evidence = EpisodeEvidence(
        episode_id="ep-1",
        assembled_request_artifact=fake_hash("assembled"),
        finished_results=1,
        tool_call_ids=["call-1", "call-2", "call-3"],
        tool_result_ids=["call-1", "call-2", "call-3"],
        tool_result_artifacts=result_artifacts,
        outcome_artifact_hashes=[fake_hash("outcome")],
        memory_context_artifact=fake_hash("memory"),
        require_raw_transport=False,
    )
    # Tool result artifacts are genuinely in the CAS; assembled/outcome/memory
    # hashes are placeholders here (runner-owned in the full episode), so the
    # probe knows them plus whatever the CAS contains.
    placeholder_hashes = {fake_hash("assembled"), fake_hash("outcome"), fake_hash("memory")}
    assert validate_episode_completeness(
        evidence,
        artifact_exists=lambda sha: sha in placeholder_hashes or artifacts.exists(sha),
    ).ok


def test_gateway_can_reuse_empty_artifact_registered_for_memory_context(
    store: SQLiteEventStore, artifacts: FilesystemArtifactStore
) -> None:
    """Regression for a real E2E failure on an empty grep result.

    Empty Memory context and an empty Tool result are the same CAS bytes but
    have different logical producers/schemas.  The second use must still
    commit a paired Tool result instead of becoming an infrastructure error.
    """
    with store.transaction("setup") as txn:
        txn.start_run(make_run(), operation_id="op:run", wall_time=WALL_TIME)
        txn.open_episode(make_episode(), operation_id="op:episode", wall_time=WALL_TIME)

    empty_memory_ref = artifacts.put(
        b"",
        mime="text/plain",
        producer="engine.runner",
        schema="memory_context/v1",
    )
    with store.transaction("register-empty-memory") as txn:
        txn.register_artifact(empty_memory_ref)

    budget = Budget(max_agent_turns=2, max_tool_calls=1)
    gateway = EngineToolGateway(
        run_id="run-1",
        episode_id="ep-1",
        bindings=[_binding()],
        execute=lambda _executor, _args, *, operation_id: ToolExecutionResult(
            output_text="", raw_output=""
        ),
        artifact_store=artifacts,
        event_sink=store,
        budget=BudgetLedger(budget, recorder=StoreBudgetRecorder(store, "run-1", "ep-1")),
        wall_time=lambda: WALL_TIME,
    )

    assert gateway.call("read_file", {}, call_id="empty-grep") == ""
    results = [
        event
        for event in store.iter_episode_events("ep-1")
        if event.event_type is EventType.TOOL_RESULT_RAW
    ]
    assert len(results) == 1
    assert results[0].event.payload["artifact_sha256"] == empty_memory_ref.sha256
    assert results[0].event.payload["is_error"] is False

    empty_response_ref = artifacts.put(
        b"",
        mime="application/json",
        producer="engine.runner",
        schema="provider_raw_response/v1",
    )
    assert empty_response_ref.sha256 == empty_memory_ref.sha256
    with store.transaction("register-empty-provider-response") as txn:
        txn.register_artifact(empty_response_ref)
    assert store.get_artifact_ref(empty_memory_ref.sha256) == empty_memory_ref
