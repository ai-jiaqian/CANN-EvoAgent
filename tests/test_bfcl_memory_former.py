"""BFCL whole-case Memory structure and leakage gates."""

from __future__ import annotations

import json

import pytest

from memrl.contracts.memory import MemoryReflectionResult, PipelineContext
from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind
from memrl.domain.outcome import FailureClass, OutcomeObservation, OutcomeRef, TaskStatus
from memrl.memory.bfcl_former import (
    BFCL_MEMORY_SCHEMA,
    BFCL_QUERY_SCHEMA,
    BFCLEvidenceFormer,
)
from memrl.memory.errors import FormingError


def _query() -> str:
    return json.dumps(
        {
            "schema": BFCL_QUERY_SCHEMA,
            "category": "multi_turn_base",
            "current_intent": ["Check the weather before booking."],
            "available_functions": [
                {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object"},
                }
            ],
        },
        sort_keys=True,
    )


def _context(query: str | None = None) -> PipelineContext:
    return PipelineContext(
        run_id="run-1",
        episode_id="episode-1",
        namespace="bfcl",
        query_text=query or _query(),
    )


def _outcome() -> OutcomeObservation:
    return OutcomeObservation(
        outcome_ref=OutcomeRef("a" * 64),
        episode_id="episode-1",
        task_status=TaskStatus.PASS,
        failure_class=FailureClass.SUCCESS,
        task_metrics={"accuracy": 1.0},
        raw_artifact_hashes=["b" * 64],
    )


def _trajectory() -> list[RuntimeEvent]:
    return [
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={"message": {"role": "user", "content": "Check Paris."}},
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.TOOL_REQUEST,
            payload={
                "call_id": "call-1",
                "tool_name": "get_weather",
                "arguments": {"city": "Paris"},
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.TOOL_RESULT,
            payload={"call_id": "call-1", "output_text": "sunny"},
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={"message": {"role": "assistant", "content": "It is sunny."}},
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={"message": {"role": "user", "content": "Book two days."}},
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.TOOL_REQUEST,
            payload={
                "call_id": "call-2",
                "tool_name": "book_trip",
                "arguments": {"days": 2},
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.TOOL_RESULT,
            payload={"call_id": "call-2", "output_text": "booked"},
        ),
    ]


def _reflection(text: str) -> MemoryReflectionResult:
    return MemoryReflectionResult(
        final_text=text,
        runtime_plugin_id="fake-runtime",
        runtime_plugin_version="1",
        assembled_request_artifact="c" * 64,
        raw_request_artifacts=["d" * 64],
        raw_response_artifacts=["e" * 64],
        result_artifact="f" * 64,
    )


def test_bfcl_former_creates_one_whole_case_memory_with_turn_call_structure() -> None:
    draft = BFCLEvidenceFormer().form(_trajectory(), _outcome(), _context())[0]
    payload = json.loads(draft.payload_text)

    assert payload["schema"] == BFCL_MEMORY_SCHEMA
    assert payload["category"] == "multi_turn_base"
    assert len(payload["turns"]) == 2
    assert payload["turns"][0]["steps"][0]["function"] == "get_weather"
    assert payload["turns"][0]["steps"][0]["execution_status"] == "executed"
    assert payload["turns"][1]["steps"][0]["function"] == "book_trip"
    assert payload["tool_chain"] == ["get_weather", "book_trip"]
    assert draft.searchable_text == _query()


def test_bfcl_former_preserves_terminal_undeclared_tool_without_executing_it() -> None:
    trajectory = _trajectory()[:4]
    trajectory.extend(
        [
            RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE,
                payload={"message": {"role": "user", "content": "Now notify my colleague."}},
            ),
            RuntimeEvent(
                kind=RuntimeEventKind.TOOL_REQUEST,
                payload={
                    "call_id": "undeclared-1",
                    "tool_name": "touch",
                    "arguments": {"path": "/tmp/not-executed"},
                },
            ),
            RuntimeEvent(
                kind=RuntimeEventKind.FINISHED,
                payload={
                    "result": {
                        "episode_id": "episode-1",
                        "final_text": "",
                        "num_turns": 2,
                        "finish_reason": "undeclared_tool",
                    }
                },
            ),
        ]
    )

    draft = BFCLEvidenceFormer().form(trajectory, _outcome(), _context())[0]
    step = json.loads(draft.payload_text)["turns"][1]["steps"][0]

    assert step["function"] == "touch"
    assert step["result"] is None
    assert step["execution_status"] == "not_executed"


def test_bfcl_former_still_rejects_unexplained_unfinished_tool_calls() -> None:
    trajectory = _trajectory()[:-1]

    with pytest.raises(FormingError, match="unfinished tool calls"):
        BFCLEvidenceFormer().form(trajectory, _outcome(), _context())


def test_bfcl_reflection_prompt_has_dynamic_fields_and_no_private_checker_data() -> None:
    prompt = BFCLEvidenceFormer().reflection_prompt(_trajectory(), _outcome(), _context())

    assert "Task Pattern" in prompt.user_prompt
    assert "Turn Dependencies" in prompt.user_prompt
    assert "Reusable Strategy" in prompt.user_prompt
    assert "do not serialize JSON" in prompt.user_prompt
    assert "Do not re-evaluate, debate, or correct" in prompt.user_prompt
    assert "at most 3 list items" in prompt.user_prompt
    assert "Finish immediately after Next Attempt" in prompt.user_prompt
    assert "ground_truth" not in prompt.user_prompt.lower()
    assert "possible_answer" not in prompt.user_prompt.lower()


def test_bfcl_reflected_memory_preserves_complete_summary_schema() -> None:
    text = json.dumps(
        {
            "category": "multi_turn_base",
            "task_pattern": "Inspect state before committing a dependent action.",
            "turn_dependencies": ["Turn 2 uses weather observed in turn 1."],
            "failure_type": "success",
            "what_worked": ["Called the observation function first."],
            "what_failed": [],
            "reusable_strategy": ["Resolve dependencies in turn order."],
            "avoid": ["Do not book before observing required state."],
            "next_attempt": ["Repeat the observe-then-act chain."],
        }
    )
    draft = BFCLEvidenceFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection(text)
    )[0]
    reflection = json.loads(draft.payload_text)["reflection"]

    assert draft.searchable_text == _query()
    assert reflection["status"] == "complete"
    assert reflection["task_pattern"].startswith("Inspect state")
    assert reflection["turn_dependencies"] == ["Turn 2 uses weather observed in turn 1."]
    assert reflection["next_attempt"] == ["Repeat the observe-then-act chain."]


def test_bfcl_plain_text_reflection_is_framework_serialized() -> None:
    text = """Task Pattern
Inspect state before committing a dependent action.

Turn Dependencies
- Turn 2 uses weather observed in turn 1.

Failure Type
model-authored value is not trusted

What Worked
- Called the observation function first.

What Failed
- Booking was not completed.

Reusable Strategy
- Resolve dependencies in turn order.

Avoid
- Do not book before observing required state.

Next Attempt
1. Repeat the observe-then-act chain."""
    draft = BFCLEvidenceFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection(text)
    )[0]
    reflection = json.loads(draft.payload_text)["reflection"]

    assert reflection["category"] == "multi_turn_base"
    assert reflection["failure_type"] == "success"
    assert reflection["task_pattern"].startswith("Inspect state")
    assert reflection["turn_dependencies"] == ["Turn 2 uses weather observed in turn 1."]
    assert reflection["next_attempt"] == ["Repeat the observe-then-act chain."]


def test_bfcl_unsectioned_reflection_is_preserved_as_task_pattern() -> None:
    draft = BFCLEvidenceFormer().form_reflected(
        _trajectory(),
        _outcome(),
        _context(),
        _reflection("Verify observable state before each dependent function call."),
    )[0]
    reflection = json.loads(draft.payload_text)["reflection"]

    assert reflection["task_pattern"] == (
        "Verify observable state before each dependent function call."
    )
    assert reflection["reusable_strategy"] == []


def test_bfcl_malformed_model_json_does_not_discard_completed_episode() -> None:
    malformed = (
        '{"avoid":["Do not skip verification"],'
        '"reusable_strategy":["Observe state before acting"],'
        '"task_pattern":"dependent calls"'
    )
    draft = BFCLEvidenceFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection(malformed)
    )[0]
    reflection = json.loads(draft.payload_text)["reflection"]

    assert reflection["status"] == "complete"
    assert reflection["category"] == "multi_turn_base"
    assert reflection["failure_type"] == "success"
    assert "dependent calls" in reflection["task_pattern"]


@pytest.mark.parametrize(
    "query",
    [
        json.dumps(
            {
                "schema": BFCL_QUERY_SCHEMA,
                "category": "multi_turn_base",
                "current_intent": ["hidden"],
                "available_functions": [],
                "ground_truth": ["secret"],
            }
        ),
        json.dumps(
            {
                "schema": BFCL_QUERY_SCHEMA,
                "category": "multi_turn_base",
                "current_intent": ["look up possible_answer"],
                "available_functions": [],
            }
        ),
    ],
)
def test_bfcl_former_rejects_private_answer_material(query: str) -> None:
    with pytest.raises(FormingError, match=r"BFCL query|leakage guard"):
        BFCLEvidenceFormer().form(_trajectory(), _outcome(), _context(query))


def test_bfcl_former_rejects_private_material_in_model_visible_tool_output() -> None:
    trajectory = _trajectory()
    trajectory[2] = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_RESULT,
        payload={"call_id": "call-1", "output_text": "possible_answer: hidden"},
    )
    with pytest.raises(FormingError, match="leakage guard"):
        BFCLEvidenceFormer().form(trajectory, _outcome(), _context())
