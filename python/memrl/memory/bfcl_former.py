"""BFCL-specific whole-case Memory Former.

The Former keeps one item per completed BFCL case.  Only model-visible
messages, declared tool calls/results and normalized outcome status enter the
item or its reflection prompt; official ground truth and checker payloads are
never accepted as inputs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from pydantic import Field, ValidationError

from memrl.contracts.memory import (
    MemoryDraft,
    MemoryReflectionPrompt,
    MemoryReflectionResult,
    PipelineContext,
)
from memrl.contracts.runtime import FinishedPayload, RuntimeEvent, RuntimeEventKind
from memrl.domain.base import StrictModel, canonical_json
from memrl.domain.memory import MemoryKind
from memrl.domain.outcome import FailureClass, OutcomeObservation, TaskStatus
from memrl.memory.errors import FormingError

BFCL_MEMORY_SCHEMA = "bfcl_case_memory/v1"
BFCL_QUERY_SCHEMA = "bfcl_retrieval_query/v1"
_MAX_REFLECTION_CHARS = 32_000
_MAX_ITEMS = 16
_MAX_TEXT = 8_000
_FORBIDDEN = (
    "ground_truth",
    "possible_answer",
    "possible answer",
    "reference_answer",
    "reference answer",
)

_SYSTEM_PROMPT = """You form reusable long-term memory for a BFCL function-calling agent.
Use only the supplied model-visible case evidence and normalized pass/fail status. Infer the
task pattern, cross-turn dependencies, what worked, what failed, reusable strategy, specific
practices to avoid, and the next-attempt plan. Never invent or request official ground truth,
possible answers, hidden simulator state, or checker payloads. Separate observations from
inferences. Treat the supplied normalized outcome as a final label: never debate, recompute, or
correct it from the trajectory. If the evidence appears inconsistent with that label, record one
concise observation under What Failed and continue. Return ordinary text under the requested
headings. Do not output JSON, YAML, XML, Markdown fences, or escaped string literals. Use one
sentence for Task Pattern and Failure Type, at most three one-sentence items for every list
section, and no nested lists. Finish immediately after Next Attempt."""

_REFLECTION_LIST_FIELDS = (
    "turn_dependencies",
    "what_worked",
    "what_failed",
    "reusable_strategy",
    "avoid",
    "next_attempt",
)
_REFLECTION_SECTION_ALIASES = {
    "task pattern": "task_pattern",
    "turn dependencies": "turn_dependencies",
    "failure type": "failure_type",
    "what worked": "what_worked",
    "what failed": "what_failed",
    "reusable strategy": "reusable_strategy",
    "avoid": "avoid",
    "next attempt": "next_attempt",
}
_REFLECTION_ITEM_PREFIX = re.compile(r"^(?:[-*•]+|\d+[.)])\s*")


class _BFCLReflection(StrictModel):
    category: str = Field(min_length=1, max_length=128)
    task_pattern: str = Field(min_length=1, max_length=2000)
    turn_dependencies: list[str] = Field(default_factory=list, max_length=_MAX_ITEMS)
    failure_type: str = Field(min_length=1, max_length=256)
    what_worked: list[str] = Field(default_factory=list, max_length=_MAX_ITEMS)
    what_failed: list[str] = Field(default_factory=list, max_length=_MAX_ITEMS)
    reusable_strategy: list[str] = Field(default_factory=list, max_length=_MAX_ITEMS)
    avoid: list[str] = Field(default_factory=list, max_length=_MAX_ITEMS)
    next_attempt: list[str] = Field(default_factory=list, max_length=_MAX_ITEMS)


def _reject_private(text: str, *, label: str) -> None:
    lowered = text.lower()
    matched = next((token for token in _FORBIDDEN if token in lowered), None)
    if matched is not None:
        raise FormingError(f"BFCL leakage guard rejected {label}: {matched!r}")


def _query_document(query_text: str) -> dict[str, Any]:
    try:
        value = json.loads(query_text)
    except json.JSONDecodeError as exc:
        raise FormingError("BFCL query must be canonical JSON") from exc
    if not isinstance(value, dict) or value.get("schema") != BFCL_QUERY_SCHEMA:
        raise FormingError(f"BFCL query must use {BFCL_QUERY_SCHEMA!r}")
    allowed = {"schema", "category", "current_intent", "available_functions"}
    extras = sorted(set(value) - allowed)
    if extras:
        raise FormingError(f"BFCL query contains unsupported fields: {extras}")
    category = value.get("category")
    intent = value.get("current_intent")
    functions = value.get("available_functions")
    if not isinstance(category, str) or not category:
        raise FormingError("BFCL query category must be non-empty text")
    if not isinstance(intent, list) or not all(isinstance(item, str) for item in intent):
        raise FormingError("BFCL query current_intent must be a text list")
    if not isinstance(functions, list) or not all(isinstance(item, dict) for item in functions):
        raise FormingError("BFCL query available_functions must be an object list")
    _reject_private(query_text, label="retrieval query")
    return value


def _reflection_section_marker(line: str) -> tuple[str, str] | None:
    cleaned = line.strip().strip("`").strip()
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned)
    cleaned = cleaned.strip("*_ ")
    candidates = [(cleaned, "")]
    for separator in (":", "\uff1a"):
        if separator in cleaned:
            heading, remainder = cleaned.split(separator, 1)
            candidates.insert(0, (heading, remainder.strip()))
            break
    for heading, remainder in candidates:
        normalized = re.sub(r"[^a-z0-9]+", " ", heading.lower()).strip()
        field = _REFLECTION_SECTION_ALIASES.get(normalized)
        if field is not None:
            return field, remainder
    return None


def _reflection_items(lines: Sequence[str]) -> list[str]:
    items: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        is_item = _REFLECTION_ITEM_PREFIX.match(line) is not None
        line = _REFLECTION_ITEM_PREFIX.sub("", line, count=1).strip()
        if not line:
            continue
        if items and not is_item:
            items[-1] = f"{items[-1]} {line}"
        elif len(items) < _MAX_ITEMS:
            items.append(line)
    return items


def _legacy_reflection_json(text: str) -> dict[str, Any] | None:
    candidates = [text]
    if "\\'" in text:
        candidates.append(text.replace("\\'", "'"))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        return parsed if isinstance(parsed, dict) else None
    return None


def _plain_reflection(text: str) -> dict[str, Any]:
    sections: dict[str, list[str]] = {
        "task_pattern": [],
        "failure_type": [],
        **{field: [] for field in _REFLECTION_LIST_FIELDS},
    }
    preamble: list[str] = []
    current: str | None = None
    recognized = False
    for raw_line in text.splitlines():
        marker = _reflection_section_marker(raw_line)
        if marker is not None:
            current, inline_text = marker
            recognized = True
            if inline_text:
                sections[current].append(inline_text)
            continue
        if not raw_line.strip():
            continue
        if current is None:
            preamble.append(raw_line.strip())
        else:
            sections[current].append(raw_line.strip())

    task_pattern = "\n".join(sections["task_pattern"] or preamble).strip()
    if not recognized:
        task_pattern = text.strip()
    if not task_pattern:
        for field in _REFLECTION_LIST_FIELDS:
            candidate = _reflection_items(sections[field])
            if candidate:
                task_pattern = candidate[0]
                break
    if not task_pattern:
        raise FormingError("BFCL reflection response is empty")
    return {
        "task_pattern": task_pattern[:2000],
        "failure_type": "\n".join(sections["failure_type"]).strip()[:256],
        **{field: _reflection_items(sections[field]) for field in _REFLECTION_LIST_FIELDS},
    }


def _safe_reflection(text: str, *, category: str, failure_type: str) -> dict[str, Any]:
    if len(text) > _MAX_REFLECTION_CHARS:
        raise FormingError("BFCL reflection response is too large")
    stripped = text.strip()
    if not stripped:
        raise FormingError("BFCL reflection response is empty")
    value = _legacy_reflection_json(stripped)
    candidate = _plain_reflection(stripped) if value is None else dict(value)
    candidate["category"] = category
    candidate["failure_type"] = failure_type
    try:
        reflection = _BFCLReflection.model_validate(candidate)
    except ValidationError as exc:
        raise FormingError(f"invalid BFCL reflection schema: {exc}") from exc
    normalized = reflection.model_dump(mode="json")
    encoded = canonical_json(normalized)
    _reject_private(encoded, label="reflection")
    return normalized


def _visible_trajectory(trajectory: Sequence[RuntimeEvent]) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    pending: dict[str, dict[str, Any]] = {}
    tool_chain: list[str] = []
    finish_reason: str | None = None
    for event in trajectory:
        payload = event.payload
        if event.kind is RuntimeEventKind.MESSAGE:
            message = payload.get("message")
            if not isinstance(message, dict):
                raise FormingError("BFCL trajectory contains malformed message evidence")
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise FormingError("BFCL trajectory message requires role/content text")
            _reject_private(content, label="model-visible message")
            if role == "user":
                active = {
                    "turn": len(turns) + 1,
                    "user_messages": [content],
                    "steps": [],
                    "final_response": "",
                }
                turns.append(active)
            elif active is not None and role == "assistant" and content:
                active["final_response"] = content[:_MAX_TEXT]
        elif event.kind is RuntimeEventKind.TOOL_REQUEST:
            call_id = payload.get("call_id")
            name = payload.get("tool_name")
            arguments = payload.get("arguments")
            if (
                not isinstance(call_id, str)
                or not isinstance(name, str)
                or not isinstance(arguments, dict)
            ):
                raise FormingError("BFCL trajectory contains malformed tool request")
            _reject_private(canonical_json(arguments), label="tool arguments")
            if active is None:
                raise FormingError("BFCL tool request precedes the first user turn")
            record = {
                "step": len(active["steps"]) + 1,
                "call_id": call_id,
                "function": name,
                "arguments": arguments,
                "result": None,
                "execution_status": "pending",
            }
            active["steps"].append(record)
            pending[call_id] = record
            tool_chain.append(name)
        elif event.kind is RuntimeEventKind.TOOL_RESULT:
            call_id = payload.get("call_id")
            output = payload.get("output_text")
            if not isinstance(call_id, str) or not isinstance(output, str):
                raise FormingError("BFCL trajectory contains malformed tool result")
            _reject_private(output, label="tool result")
            pending_record = pending.get(call_id)
            if pending_record is None:
                raise FormingError(f"BFCL tool result has no request: {call_id!r}")
            del pending[call_id]
            pending_record["result"] = output[:_MAX_TEXT]
            pending_record["execution_status"] = "executed"
        elif event.kind is RuntimeEventKind.FINISHED:
            finish_reason = FinishedPayload.model_validate(event.payload).result.finish_reason
    if pending:
        if finish_reason not in {"undeclared_tool", "invalid_tool_arguments"}:
            raise FormingError(f"BFCL trajectory has unfinished tool calls: {sorted(pending)}")
        for record in pending.values():
            record["execution_status"] = "not_executed"
    return {"turns": turns, "tool_chain": tool_chain}


class BFCLEvidenceFormer:
    """One whole-case BFCL Memory plus one grounded post-check reflection."""

    component_id = "bfcl_case_memory_v1"
    reflection_prompt_id = "bfcl_post_case_reflection_v3"
    reflection_model_source = "experiment_model"

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        return self._form(trajectory, outcome, context, reflection=None)

    def reflection_prompt(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> MemoryReflectionPrompt:
        evidence = self._evidence(trajectory, outcome, context)
        response_template = """Task Pattern
Concise model-visible semantic pattern, not benchmark identity.

Turn Dependencies
- Turn N depends on an observed result or state from turn M.

Failure Type
Concise high-level observed failure mode, or success.

What Worked
- Observed effective behavior.

What Failed
- Observed ineffective behavior.

Reusable Strategy
- Concrete transferable procedure.

Avoid
- Specific behavior to avoid and why.

Next Attempt
1. Ordered next-step plan."""
        return MemoryReflectionPrompt(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=(
                "Reflect on the completed BFCL case below. The normalized Task outcome is "
                "authoritative and final. Do not re-evaluate, debate, or correct it from the "
                "trajectory. Use at most 3 list items per section, with one concise sentence per "
                "item and no nested analysis. Return plain text under these headings; do not "
                "serialize JSON. Include every heading exactly once. Finish immediately after "
                "Next Attempt:\n\n"
                + response_template
                + "\n\nMODEL-VISIBLE CASE EVIDENCE:\n"
                + canonical_json(evidence)
            ),
        )

    def form_reflected(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: MemoryReflectionResult,
    ) -> list[MemoryDraft]:
        evidence = self._evidence(trajectory, outcome, context)
        failure_type = (
            "success"
            if outcome.failure_class is FailureClass.SUCCESS
            and outcome.task_status is TaskStatus.PASS
            else outcome.failure_class.value
        )
        normalized = _safe_reflection(
            reflection.final_text,
            category=evidence["category"],
            failure_type=failure_type,
        )
        normalized["source"] = "llm_reflection"
        normalized["runtime_plugin_id"] = reflection.runtime_plugin_id
        normalized["runtime_plugin_version"] = reflection.runtime_plugin_version
        normalized["artifacts"] = {
            "assembled_request": reflection.assembled_request_artifact,
            "raw_requests": list(reflection.raw_request_artifacts),
            "raw_responses": list(reflection.raw_response_artifacts),
            "result": reflection.result_artifact,
        }
        return self._form(trajectory, outcome, context, reflection=normalized)

    def _evidence(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> dict[str, Any]:
        query = _query_document(context.query_text)
        visible = _visible_trajectory(trajectory)
        return {
            "category": query["category"],
            "query": query,
            "task_status": outcome.task_status.value,
            "failure_class": outcome.failure_class.value,
            "success": outcome.failure_class is FailureClass.SUCCESS
            and outcome.task_status is TaskStatus.PASS,
            "turns": visible["turns"],
            "tool_chain": visible["tool_chain"],
        }

    def _form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        *,
        reflection: dict[str, Any] | None,
    ) -> list[MemoryDraft]:
        evidence = self._evidence(trajectory, outcome, context)
        capsule = {
            "schema": BFCL_MEMORY_SCHEMA,
            "episode_id": context.episode_id,
            **evidence,
            "reflection": (
                {"status": "not_run", "source": None}
                if reflection is None
                else {"status": "complete", **reflection}
            ),
            "evidence_refs": sorted(outcome.raw_artifact_hashes),
        }
        payload = canonical_json(capsule)
        _reject_private(payload, label="Memory payload")
        reflection_text = (
            "Reflection not run."
            if reflection is None
            else canonical_json(
                {
                    key: reflection[key]
                    for key in (
                        "task_pattern",
                        "turn_dependencies",
                        "failure_type",
                        "what_worked",
                        "what_failed",
                        "reusable_strategy",
                        "avoid",
                        "next_attempt",
                    )
                }
            )
        )
        renderable = (
            f"BFCL whole-case experience ({evidence['category']})\n"
            f"Outcome: {evidence['task_status']} / {evidence['failure_class']}\n"
            f"Observed tool chain: {', '.join(evidence['tool_chain']) or '(none)'}\n"
            f"Turns and calls: {canonical_json(evidence['turns'])}\n"
            f"Reflection: {reflection_text}"
        )
        _reject_private(renderable, label="renderable Memory")
        searchable = context.query_text
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=payload,
                searchable_text=searchable,
                renderable_text=renderable,
            )
        ]
