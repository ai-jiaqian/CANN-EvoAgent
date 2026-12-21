"""Budget ledger (architecture section 13).

One ledger per episode/run tracks consumption against the declared
``Budget`` limits and emits every consumption to an optional recorder (the
engine wires it to canonical ``BUDGET_CONSUMED`` events). The ledger is
pure: it never writes to storage itself, and it fails closed — any
would-exceed consumption raises ``BudgetExhaustedError`` and the episode
closes as ``BUDGET_EXHAUSTED``, never as an ordinary agent failure.

Every consumption carries a stable caller-chosen ``operation_key``:

- the key is persisted in the canonical budget event and the folded row;
- the engine derives the event ``operation_id`` from it, so crash resume
  dedupes by key and never double-charges;
- re-consuming an already-known key is a no-op (resume idempotency);
- the recorder persists *before* the local total is mutated, so a
  persistence failure (e.g. a conflicting duplicate key) never leaves the
  in-memory ledger ahead of the canonical log.

Kinds not present in ``Budget`` (memory injection tokens) are tracked for
audit with no limit; their cap is enforced by the Injector itself.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Protocol, runtime_checkable

from memrl.contracts.runtime import Budget
from memrl.engine.errors import BudgetExhaustedError, EngineError
from memrl.storage.payloads import BudgetEventRecord


class BudgetKind(str, Enum):  # str-enum mixin for py3.10 compatibility
    """Well-known budget consumption kinds."""

    AGENT_TURN = "agent_turn"
    INPUT_TOKENS = "input_tokens"
    OUTPUT_TOKENS = "output_tokens"
    TOOL_CALL = "tool_call"
    WALL_TIME_SECONDS = "wall_time_seconds"
    EVALUATOR_QUEUE_WAIT_SECONDS = "evaluator_queue_wait_seconds"
    MEMORY_INJECTION_TOKENS = "memory_injection_tokens"


#: Reporting unit for each well-known kind (persisted in budget events).
UNIT_BY_KIND: dict[BudgetKind, str] = {
    BudgetKind.AGENT_TURN: "turns",
    BudgetKind.INPUT_TOKENS: "tokens",
    BudgetKind.OUTPUT_TOKENS: "tokens",
    BudgetKind.TOOL_CALL: "calls",
    BudgetKind.WALL_TIME_SECONDS: "seconds",
    BudgetKind.EVALUATOR_QUEUE_WAIT_SECONDS: "seconds",
    BudgetKind.MEMORY_INJECTION_TOKENS: "tokens",
}


@runtime_checkable
class ConsumptionRecorder(Protocol):
    """Sink for every accepted consumption (canonical event wiring).

    Implementations persist the consumption (typically a canonical
    ``BUDGET_CONSUMED`` event whose ``operation_id`` derives from
    ``operation_key``) and raise on persistence conflicts.
    """

    def record(self, kind: BudgetKind, amount: float, unit: str, operation_key: str) -> None: ...


class BudgetLedger:
    """Per-episode consumption tracker with fail-closed limit enforcement."""

    def __init__(
        self,
        budget: Budget,
        *,
        recorder: ConsumptionRecorder | None = None,
        initial: Mapping[BudgetKind, float] | None = None,
        known_operation_keys: Iterable[str] | None = None,
    ) -> None:
        self._budget = budget
        self._recorder = recorder
        self._usage: dict[BudgetKind, float] = dict(initial) if initial is not None else {}
        self._known_operation_keys: set[str] = set(known_operation_keys or ())

    @classmethod
    def from_records(
        cls,
        budget: Budget,
        records: Iterable[BudgetEventRecord],
        *,
        recorder: ConsumptionRecorder | None = None,
    ) -> BudgetLedger:
        """Rebuild a ledger from persisted budget events (crash resume).

        Fail-closed on unknown kinds and on unit drift: canonical log
        entries the current code does not understand indicate version
        drift, not data to skip. Known ``operation_key`` values are loaded
        so re-consumption after resume dedupes by key.
        """
        totals: dict[BudgetKind, float] = {}
        known_keys: set[str] = set()
        for record in records:
            try:
                kind = BudgetKind(record.kind)
            except ValueError as exc:
                raise EngineError(f"unknown budget kind in canonical log: {record.kind!r}") from exc
            expected_unit = UNIT_BY_KIND[kind]
            if record.unit != expected_unit:
                raise EngineError(
                    f"budget unit drift for kind {record.kind!r}: log has "
                    f"{record.unit!r}, expected {expected_unit!r}"
                )
            totals[kind] = totals.get(kind, 0.0) + record.amount
            known_keys.add(record.operation_key)
        return cls(budget, recorder=recorder, initial=totals, known_operation_keys=known_keys)

    @property
    def budget(self) -> Budget:
        return self._budget

    def limit_for(self, kind: BudgetKind) -> float | None:
        """Declared limit for ``kind``; None means tracked-but-uncapped."""
        budget = self._budget
        if kind is BudgetKind.AGENT_TURN:
            return float(budget.max_agent_turns) if budget.max_agent_turns else None
        if kind is BudgetKind.INPUT_TOKENS:
            return float(budget.max_input_tokens) if budget.max_input_tokens else None
        if kind is BudgetKind.OUTPUT_TOKENS:
            return float(budget.max_output_tokens) if budget.max_output_tokens else None
        if kind is BudgetKind.TOOL_CALL:
            return float(budget.max_tool_calls) if budget.max_tool_calls else None
        if kind is BudgetKind.WALL_TIME_SECONDS:
            return float(budget.max_wall_time_seconds) if budget.max_wall_time_seconds else None
        return None

    def usage(self, kind: BudgetKind) -> float:
        return self._usage.get(kind, 0.0)

    def remaining(self, kind: BudgetKind) -> float | None:
        limit = self.limit_for(kind)
        return None if limit is None else limit - self.usage(kind)

    def would_exceed(self, kind: BudgetKind, amount: float) -> bool:
        limit = self.limit_for(kind)
        return limit is not None and self.usage(kind) + amount > limit

    def consume(self, kind: BudgetKind, amount: float, *, operation_key: str) -> None:
        """Consume ``amount`` of ``kind`` or raise ``BudgetExhaustedError``.

        The limit check happens *before* the consumption is recorded, so
        callers can reject irreversible work (e.g. a tool execution) in
        advance. If ``operation_key`` is already known (crash resume), the
        call is a no-op. Otherwise the recorder persists first; only after
        persistence succeeds is the local total mutated.
        """
        if not operation_key:
            raise ValueError("operation_key is required for budget consumption")
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError(f"budget consumption must be finite and positive, got {amount}")
        if operation_key in self._known_operation_keys:
            return
        limit = self.limit_for(kind)
        current = self.usage(kind)
        if limit is not None and current + amount > limit:
            raise BudgetExhaustedError(kind=kind.value, amount=amount, limit=limit, current=current)
        if self._recorder is not None:
            self._recorder.record(kind, amount, UNIT_BY_KIND[kind], operation_key)
        self._usage[kind] = current + amount
        self._known_operation_keys.add(operation_key)

    @property
    def totals(self) -> dict[str, float]:
        """Current usage keyed by kind value (audit/debug view)."""
        return {kind.value: amount for kind, amount in self._usage.items()}
