"""Budget ledger: limits, operation keys, recorder order, resume rebuild."""

from __future__ import annotations

import pytest

from memrl.contracts.runtime import Budget
from memrl.engine.budget import UNIT_BY_KIND, BudgetKind, BudgetLedger
from memrl.engine.errors import BudgetExhaustedError, EngineError
from memrl.storage.payloads import BudgetEventRecord


def _budget() -> Budget:
    return Budget(
        max_agent_turns=3,
        max_input_tokens=1000,
        max_output_tokens=500,
        max_tool_calls=2,
        max_wall_time_seconds=60.0,
    )


class RecordingSink:
    def __init__(self) -> None:
        self.records: list[tuple[BudgetKind, float, str, str]] = []

    def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
        self.records.append((kind, amount, unit, operation_key))


class FailingSink:
    def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None:
        raise EngineError("persistence conflict")


def _record(
    seq: int, kind: str, amount: float, *, operation_key: str | None = None
) -> BudgetEventRecord:
    return BudgetEventRecord(
        seq=seq,
        run_id="run-1",
        episode_id="ep-1",
        kind=kind,
        amount=amount,
        unit=UNIT_BY_KIND.get(BudgetKind(kind), "tokens"),
        operation_key=operation_key or f"op-{seq}",
    )


def test_consume_within_limit_and_exact_boundary() -> None:
    sink = RecordingSink()
    ledger = BudgetLedger(_budget(), recorder=sink)
    ledger.consume(BudgetKind.INPUT_TOKENS, 600, operation_key="t1")
    ledger.consume(BudgetKind.INPUT_TOKENS, 400, operation_key="t2")  # exactly at limit
    assert ledger.usage(BudgetKind.INPUT_TOKENS) == 1000
    assert ledger.remaining(BudgetKind.INPUT_TOKENS) == 0
    assert ledger.would_exceed(BudgetKind.INPUT_TOKENS, 1)
    assert sink.records == [
        (BudgetKind.INPUT_TOKENS, 600, "tokens", "t1"),
        (BudgetKind.INPUT_TOKENS, 400, "tokens", "t2"),
    ]


def test_exceeding_limit_raises_before_recording() -> None:
    sink = RecordingSink()
    ledger = BudgetLedger(_budget(), recorder=sink)
    ledger.consume(BudgetKind.TOOL_CALL, 1, operation_key="c1")
    ledger.consume(BudgetKind.TOOL_CALL, 1, operation_key="c2")
    with pytest.raises(BudgetExhaustedError) as exc_info:
        ledger.consume(BudgetKind.TOOL_CALL, 1, operation_key="c3")
    assert exc_info.value.kind == "tool_call"
    assert exc_info.value.limit == 2
    assert exc_info.value.current == 2
    assert ledger.usage(BudgetKind.TOOL_CALL) == 2
    assert [r[3] for r in sink.records] == ["c1", "c2"]


def test_amounts_must_be_finite_and_positive() -> None:
    ledger = BudgetLedger(_budget())
    for bad in (0, -5, float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and positive"):
            ledger.consume(BudgetKind.INPUT_TOKENS, bad, operation_key=f"bad-{bad}")


def test_operation_key_is_required() -> None:
    ledger = BudgetLedger(_budget())
    with pytest.raises(ValueError, match="operation_key"):
        ledger.consume(BudgetKind.INPUT_TOKENS, 1, operation_key="")


def test_recorder_persists_before_local_mutation() -> None:
    ledger = BudgetLedger(_budget(), recorder=FailingSink())
    with pytest.raises(EngineError, match="persistence conflict"):
        ledger.consume(BudgetKind.INPUT_TOKENS, 10, operation_key="k1")
    assert ledger.usage(BudgetKind.INPUT_TOKENS) == 0  # local state not ahead of log


def test_known_operation_key_dedupes_resume_reconsumption() -> None:
    sink = RecordingSink()
    records = [_record(1, "input_tokens", 300, operation_key="t1")]
    ledger = BudgetLedger.from_records(_budget(), records, recorder=sink)
    ledger.consume(BudgetKind.INPUT_TOKENS, 300, operation_key="t1")  # resume re-apply
    assert ledger.usage(BudgetKind.INPUT_TOKENS) == 300  # not double-counted
    assert sink.records == []  # not re-persisted
    ledger.consume(BudgetKind.INPUT_TOKENS, 100, operation_key="t2")  # new work proceeds
    assert ledger.usage(BudgetKind.INPUT_TOKENS) == 400
    assert sink.records == [(BudgetKind.INPUT_TOKENS, 100, "tokens", "t2")]


def test_would_exceed_is_pure() -> None:
    ledger = BudgetLedger(_budget())
    assert ledger.would_exceed(BudgetKind.AGENT_TURN, 4)
    assert not ledger.would_exceed(BudgetKind.AGENT_TURN, 3)
    assert ledger.usage(BudgetKind.AGENT_TURN) == 0


def test_uncapped_kinds_are_tracked_without_limit() -> None:
    ledger = BudgetLedger(_budget())
    ledger.consume(BudgetKind.MEMORY_INJECTION_TOKENS, 10_000, operation_key="m1")
    assert ledger.limit_for(BudgetKind.MEMORY_INJECTION_TOKENS) is None
    assert ledger.remaining(BudgetKind.MEMORY_INJECTION_TOKENS) is None
    assert ledger.usage(BudgetKind.MEMORY_INJECTION_TOKENS) == 10_000


def test_fully_unlimited_budget_tracks_every_kind_without_rejecting_work() -> None:
    ledger = BudgetLedger(Budget())
    for index, kind in enumerate(
        (
            BudgetKind.AGENT_TURN,
            BudgetKind.INPUT_TOKENS,
            BudgetKind.OUTPUT_TOKENS,
            BudgetKind.TOOL_CALL,
            BudgetKind.WALL_TIME_SECONDS,
        ),
        start=1,
    ):
        ledger.consume(kind, 1_000_000, operation_key=f"uncapped-{index}")
        assert ledger.limit_for(kind) is None
        assert ledger.remaining(kind) is None
        assert not ledger.would_exceed(kind, 1_000_000_000)
        assert ledger.usage(kind) == 1_000_000


def test_evaluator_queue_wait_is_tracked_without_a_wall_budget_cap() -> None:
    ledger = BudgetLedger(_budget())
    ledger.consume(BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS, 7_200, operation_key="queue-1")
    assert ledger.limit_for(BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS) is None
    assert ledger.usage(BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS) == 7_200


def test_wall_time_uses_seconds_unit() -> None:
    ledger = BudgetLedger(_budget())
    ledger.consume(BudgetKind.WALL_TIME_SECONDS, 59.5, operation_key="w1")
    with pytest.raises(BudgetExhaustedError):
        ledger.consume(BudgetKind.WALL_TIME_SECONDS, 1.0, operation_key="w2")


def test_from_records_rebuilds_usage_for_resume() -> None:
    records = [
        _record(1, "input_tokens", 300),
        _record(2, "input_tokens", 200),
        _record(3, "tool_call", 1),
    ]
    ledger = BudgetLedger.from_records(_budget(), records)
    assert ledger.usage(BudgetKind.INPUT_TOKENS) == 500
    assert ledger.usage(BudgetKind.TOOL_CALL) == 1
    assert ledger.would_exceed(BudgetKind.INPUT_TOKENS, 501)
    assert not ledger.would_exceed(BudgetKind.INPUT_TOKENS, 500)


def test_from_records_rejects_unknown_kind() -> None:
    bad = BudgetEventRecord(
        seq=1,
        run_id="run-1",
        episode_id=None,
        kind="gpu_hours",
        amount=1,
        unit="hours",
        operation_key="op-1",
    )
    with pytest.raises(EngineError, match="unknown budget kind"):
        BudgetLedger.from_records(_budget(), [bad])


def test_from_records_rejects_unit_drift() -> None:
    drifted = BudgetEventRecord(
        seq=1,
        run_id="run-1",
        episode_id="ep-1",
        kind="input_tokens",
        amount=100,
        unit="requests",  # canonical unit is "tokens"
        operation_key="op-1",
    )
    with pytest.raises(EngineError, match="unit drift"):
        BudgetLedger.from_records(_budget(), [drifted])


def test_totals_snapshot() -> None:
    ledger = BudgetLedger(_budget())
    ledger.consume(BudgetKind.AGENT_TURN, 1, operation_key="a1")
    ledger.consume(BudgetKind.OUTPUT_TOKENS, 42, operation_key="o1")
    assert ledger.totals == {"agent_turn": 1, "output_tokens": 42}
