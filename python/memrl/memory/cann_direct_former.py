"""Direct-inference CANN capsule Former: one-shot evidence + thinking review.

The direct arm (``cann_direct``) runs a single no-tool model call: the episode
trajectory carries the exact prompt, the streamed provider exchange (thinking
stream included) and nothing else.  ``CANNDirectFormer`` distills that
trajectory into the same ``cann_evidence_capsule/v2`` schema the harness arm
writes, so both arms share one Bank, one retrieval identity (the pure operator
descriptor) and one injection rendering contract.  Direct-specific evidence —
the decision review grounded in the model's own thinking stream and per-call
process signals — lives in a ``direct`` sub-object plus a ``source_arm``
marker and never changes how retrieval or selection treat the capsule.

Design freeze: devlog CP-D6 (2026-09-03, owner approved).  Two honest
deviations from the spoken design are deliberate: the submitted answer is the
bounded final model output, not a scaffold diff (Formers must not reach into
task snapshots/workspaces), and the renderable ``process`` line carries no
wall time (trajectory events have no timestamps; wall time lives in the
engine ledger).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from memrl.contracts.memory import (
    MemoryDraft,
    MemoryReflectionPrompt,
    MemoryReflectionResult,
    PipelineContext,
)
from memrl.contracts.runtime import (
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    RuntimeEvent,
    RuntimeEventKind,
)
from memrl.domain.base import canonical_json
from memrl.domain.memory import MemoryKind
from memrl.domain.outcome import (
    CaseResult,
    FailureClass,
    OutcomeObservation,
    TaskStatus,
)
from memrl.memory.errors import FormingError
from memrl.memory.formers import (
    _CANN_LESSON_FORMAT_RULES,
    _CANN_SCHEMA,
    _annotated_reflection_item,
    _annotated_reflection_summary,
    _bounded,
    _contains_forbidden,
    _derive_instance,
    _ensure_json_safe,
    _extract_tagged_lessons,
    _guard_json_value,
    _guard_text,
    _guard_token,
    _parse_cann_reflection,
    _reflection_section_marker,
    _trusted_reflection_assessment,
)
from memrl.runtimes.openai_sse_model import parse_sse_stream

#: Thinking-stream bound for the reflection input (owner decision 2026-09-03).
#: The declared model context (1,310,720 tokens) makes the full stream fit;
#: the bound only guards pathological tails, and head+tail keeps the
#: decision-dense regions when it fires.
_MAX_THINKING_CHARS = 400_000
_THINKING_HEAD_FRACTION = 0.7

#: Bounds kept aligned with the harness capsule (formers.py).
_MAX_CASES_IN_PAYLOAD = 64
_MAX_FAILED_CASES_IN_RENDER = 32
_MAX_FINAL_ANSWER_CHARS_PAYLOAD = 64_000
_MAX_FINAL_ANSWER_CHARS_RENDER = 24_000
_MAX_TASK_PROMPT_CHARS = 200_000

#: Decision-review contract: short verbatim quotes, verified as substrings of
#: exactly the thinking text the reflection model saw (fail-closed removal,
#: never a fabricated anchor).  Dropping is audited via a counter.
_MAX_QUOTE_CHARS = 120
_MAX_DECISION_POINTS = 8
_MAX_DECISION_FIELD_CHARS = 400

_VERDICTS = ("vindicated", "refuted", "untested")

_DECISION_HEADING = re.compile(r"^decision\s*review$", re.IGNORECASE)
_DECISION_ITEM = re.compile(
    r"^(?:[-*\u2022]+|\d+[.)])?\s*decision\s*[:\uff1a]\s*(.+)$", re.IGNORECASE
)
_QUOTE_LINE = re.compile(r'^\s*quote\s*[:\uff1a]\s*["\u201c](.*)["\u201d]\s*$', re.IGNORECASE)
_VERDICT_LINE = re.compile(
    r"^\s*verifier\s+verdict\s*[:\uff1a]\s*(vindicated|refuted|untested)\b[,;:\u2014-]?\s*(.*)$",
    re.IGNORECASE,
)
_USAGE_CHUNK = re.compile(r"^data:\s*(\{.*\})\s*$")


def _decision_heading(line: str) -> bool:
    """Recognize a Decision Review heading with the shared parser's tolerance.

    The heading must survive the same decorations models actually emit
    (backticks, hashes, bold markers, fullwidth colon, inline tail) as
    ``_reflection_section_marker`` accepts, otherwise the direct-only block
    escapes excision and its unverified quotes fold into a standard section.
    """

    cleaned = line.strip().strip("`").strip()
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned)
    cleaned = cleaned.strip("*_ ")
    for separator in (":", "\uff1a"):
        if separator in cleaned:
            cleaned = cleaned.split(separator, 1)[0]
            break
    return _DECISION_HEADING.match(cleaned.strip()) is not None


_CANN_DIRECT_REFLECTION_SYSTEM_PROMPT = (
    "You form useful long-term memory for a direct-inference CANN coding setup: one "
    "model, one shot, no tools, no intermediate verification. Reflect only on the "
    "supplied evidence from this completed attempt: the exact prompt you received "
    "(including any injected past experience), your full thinking stream, the answer "
    "you submitted, and the final independent Verifier report. The attempt may be a "
    "success, partial success, or failure. Extract what transfers: review the key "
    "decisions you made while thinking - each with a short verbatim quote from your "
    "own thinking, what the Verifier later showed, and whether the decision was "
    "vindicated or refuted; and state lessons with their transfer scope. Do not copy "
    "large code blocks. Do not invent APIs, compiler output, verifier results, or "
    "causal certainty. Distinguish observed facts from your inference, and phrase "
    "every inference as a hypothesis, not a verdict. Never declare an operator, "
    "case, or checker unsolvable or impossible to pass: one attempt cannot establish "
    "that; state what was observed and what remains untested. Return ordinary text "
    "under the requested headings. Do not output JSON, YAML, XML, Markdown fences, "
    "or escaped string literals. Write one list item per line."
)

_CANN_DIRECT_RESPONSE_TEMPLATE = """Summary
Concise overall reflection.

What Worked
- Observed useful part and why.

Decision Review
- Decision: <what you decided while thinking>
  Quote: "<short verbatim quote from your thinking stream>"
  Verifier verdict: vindicated | refuted | untested - <case evidence>

What Failed
- Observed failure and impact.

Root Causes
- Grounded inference, explicitly labeled when uncertain.

Error/Fix Lessons
- Error -> change -> observed result -> lesson.

Reusable Strategy
- Concrete transferable procedure.

Avoid
- Specific practice to avoid and why.

Next Attempt
1. Ordered improvement for the next operator or attempt."""


@dataclass(frozen=True)
class _DirectFacts:
    """Deterministic facts extracted from one direct-inference trajectory."""

    task_prompt: str
    task_prompt_truncated: bool
    injected_memory: str | None
    thinking: str | None
    final_answer: str
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    stream_attempts: int


def _last_agent_request(trajectory: Sequence[RuntimeEvent]) -> ProviderRawRequestPayload:
    """Last agent-kind raw request (retries carry identical messages)."""

    payload: ProviderRawRequestPayload | None = None
    for event in trajectory:
        if event.kind is RuntimeEventKind.PROVIDER_RAW_REQUEST:
            candidate = ProviderRawRequestPayload.model_validate(event.payload)
            if candidate.call_kind == "agent":
                payload = candidate
    if payload is None:
        raise FormingError("direct trajectory carries no provider raw request")
    return payload


def _decode_request_body(request: ProviderRawRequestPayload) -> dict[str, Any]:
    try:
        body = json.loads(request.body_bytes().decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise FormingError(f"direct request body is not valid JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise FormingError("direct request body is not an object")
    return body


def _extract_request(
    request: ProviderRawRequestPayload,
) -> tuple[str, bool, str | None]:
    """Return ``(user prompt, truncated, injected memory system or None)``."""

    body = _decode_request_body(request)
    messages = body.get("messages")
    if not isinstance(messages, list) or not any(
        isinstance(message, dict)
        and message.get("role") == "user"
        and isinstance(message.get("content"), str)
        for message in messages
    ):
        raise FormingError("direct request carries no user message")
    user_parts = [
        message["content"]
        for message in messages
        if isinstance(message, dict)
        and message.get("role") == "user"
        and isinstance(message.get("content"), str)
    ]
    system_parts = [
        message["content"]
        for message in messages
        if isinstance(message, dict)
        and message.get("role") == "system"
        and isinstance(message.get("content"), str)
    ]
    task_prompt, truncated = _bounded("\n".join(user_parts), _MAX_TASK_PROMPT_CHARS)
    return task_prompt, truncated, ("\n".join(system_parts) if system_parts else None)


def _stream_groups(trajectory: Sequence[RuntimeEvent], request_id: str) -> list[list[bytes]]:
    """Group agent raw response chunk bytes per ``attempt`` exchange.

    Only responses correlating with the last agent request count: a stray
    non-agent exchange in the trajectory must never shadow the episode's own
    completion under the last-parseable-wins rule.
    """

    groups: dict[int, list[bytes]] = {}
    order: list[int] = []
    for event in trajectory:
        if event.kind is not RuntimeEventKind.PROVIDER_RAW_RESPONSE:
            continue
        response = ProviderRawResponsePayload.model_validate(event.payload)
        if response.call_kind != "agent" or response.request_id != request_id:
            continue
        if response.attempt not in groups:
            groups[response.attempt] = []
            order.append(response.attempt)
        groups[response.attempt].append(response.body_bytes())
    return [groups[attempt] for attempt in order]


def _scan_reasoning_tokens(raw: bytes) -> int | None:
    """Read ``completion_tokens_details.reasoning_tokens`` from the usage chunk."""

    for raw_line in raw.decode("utf-8", errors="replace").splitlines():
        match = _USAGE_CHUNK.match(raw_line.strip())
        if match is None:
            continue
        try:
            document = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(document, dict) or not isinstance(document.get("usage"), dict):
            continue
        details = document["usage"].get("completion_tokens_details")
        if isinstance(details, dict):
            value = details.get("reasoning_tokens")
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
    return None


def _parse_single_completion(raw: bytes) -> tuple[str, str | None, str | None, int, int] | None:
    """Fallback for non-streamed runtimes: one final JSON completion body."""

    try:
        document = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(document, dict):
        return None
    choices = document.get("choices")
    usage = document.get("usage")
    if not isinstance(choices, list) or not choices or not isinstance(usage, dict):
        return None
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        return None
    reasoning = message.get("reasoning_content")
    finish = choice.get("finish_reason") if isinstance(choice, dict) else None
    input_tokens = usage.get("prompt_tokens")
    output_tokens = usage.get("completion_tokens")
    if not (
        isinstance(input_tokens, int)
        and not isinstance(input_tokens, bool)
        and isinstance(output_tokens, int)
        and not isinstance(output_tokens, bool)
    ):
        return None
    return (
        message["content"],
        reasoning if isinstance(reasoning, str) else None,
        finish if isinstance(finish, str) else None,
        input_tokens,
        output_tokens,
    )


def _extract_exchange(
    request: ProviderRawRequestPayload,
    groups: Sequence[Sequence[bytes]],
) -> tuple[str, str | None, str | None, int | None, int | None, int | None]:
    """Recover the completed exchange: thinking, answer, finish, usage.

    Streamed runtimes: each attempt's chunks are re-joined into the exact SSE
    byte stream and decoded by the strict core parser (rejects tool calls,
    requires finish reason and usage).  The last attempt that parses is the
    completed exchange.  Non-streamed single-JSON bodies are a fallback so the
    Former stays runtime-agnostic.  Fail-closed: no parseable exchange means
    the trajectory is malformed evidence, not an empty memory.
    """

    if not groups:
        raise FormingError("direct trajectory carries no provider raw response")
    expected_model = _decode_request_body(request).get("model")
    if not isinstance(expected_model, str) or not expected_model:
        raise FormingError("direct request body carries no pinned model id")

    message = None
    finish_reason: str | None = None
    usage: tuple[int, int] | None = None
    reasoning_tokens: int | None = None
    for group in groups:
        raw = b"".join(group)
        try:
            candidate_message, candidate_finish, candidate_usage = parse_sse_stream(
                raw, expected_model=expected_model
            )
        except RuntimeError:
            # Retry attempts and provider error bodies are expected to fail
            # the strict parse; keep scanning for the completed exchange.
            continue
        message = candidate_message
        finish_reason = candidate_finish
        usage = candidate_usage
        reasoning_tokens = _scan_reasoning_tokens(raw)
    if message is None:
        last = b"".join(groups[-1])
        fallback = _parse_single_completion(last)
        if fallback is None:
            raise FormingError("direct trajectory carries no parseable provider exchange")
        content, reasoning, finish, input_tokens, output_tokens = fallback
        return content, reasoning, finish, input_tokens, output_tokens, _scan_reasoning_tokens(last)
    if usage is None:  # pragma: no cover - parse_sse_stream guarantees usage
        raise FormingError("parsed SSE stream carries no usage")
    return (
        message.content,
        message.reasoning_content,
        finish_reason,
        usage[0],
        usage[1],
        reasoning_tokens,
    )


def _extract_facts(trajectory: Sequence[RuntimeEvent]) -> _DirectFacts:
    request = _last_agent_request(trajectory)
    task_prompt, prompt_truncated, injected_memory = _extract_request(request)
    groups = _stream_groups(trajectory, request.request_id)
    (
        content,
        thinking,
        finish,
        input_tokens,
        output_tokens,
        reasoning_tokens,
    ) = _extract_exchange(request, groups)
    if not content.strip():
        raise FormingError("direct exchange carried an empty final answer")
    return _DirectFacts(
        task_prompt=task_prompt,
        task_prompt_truncated=prompt_truncated,
        injected_memory=injected_memory,
        thinking=thinking,
        final_answer=content,
        finish_reason=finish,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        stream_attempts=len(groups),
    )


def _bounded_thinking(thinking: str | None) -> tuple[str, bool]:
    """Bound the thinking stream for reflection input; head+tail keeps decisions."""

    if thinking is None:
        return "", False
    if len(thinking) <= _MAX_THINKING_CHARS:
        return thinking, False
    head = int(_MAX_THINKING_CHARS * _THINKING_HEAD_FRACTION)
    tail = _MAX_THINKING_CHARS - head
    elided = len(thinking) - head - tail
    truncated = (
        f"{thinking[:head]}\n"
        f"...[thinking truncated: {elided} chars elided; head+tail kept]...\n"
        f"{thinking[-tail:]}"
    )
    return truncated, True


def _split_decision_review(text: str) -> tuple[str, str]:
    """Split reflection prose into (main, decision_review) at the block level.

    Decision Review sits between the standard sections in the response
    template; the cut spans from its heading to the next heading the shared
    harness parser recognizes, so every standard section still reaches that
    parser intact on either side of the direct-only block.
    """

    main: list[str] = []
    decision: list[str] = []
    in_decision = False
    for line in text.splitlines():
        if not in_decision and _decision_heading(line):
            in_decision = True
            continue
        if in_decision and _reflection_section_marker(line) is not None:
            in_decision = False
        (decision if in_decision else main).append(line)
    return "\n".join(main), "\n".join(decision)


@dataclass(frozen=True)
class _DecisionPoint:
    decision: str
    quote: str
    verdict: str
    evidence: str


def _parse_decision_review(
    section_text: str, thinking_shown: str
) -> tuple[list[dict[str, Any]], int]:
    """Parse Decision Review items and verify each quote against the thinking.

    A quote is a valid anchor only if it is a substring of the exact thinking
    text the reflection model saw (post-truncation).  Unverifiable items are
    dropped and counted - never repaired, never kept unanchored.
    """

    items: list[_DecisionPoint] = []
    stray_dropped = 0
    current: _DecisionPoint | None = None
    for raw_line in section_text.splitlines():
        if not raw_line.strip():
            continue
        item_match = _DECISION_ITEM.match(raw_line.strip())
        if item_match is not None:
            if current is not None:
                items.append(current)
            decision, _ = _bounded(item_match.group(1).strip(), _MAX_DECISION_FIELD_CHARS)
            current = _DecisionPoint(decision=decision, quote="", verdict="untested", evidence="")
            continue
        if current is None:
            # Orphan content inside the decision block (a lost bullet or a
            # continuation line without its item) is dropped and audited,
            # never silently discarded.
            stray_dropped += 1
            continue
        quote_match = _QUOTE_LINE.match(raw_line)
        if quote_match is not None:
            current = _DecisionPoint(
                decision=current.decision,
                quote=quote_match.group(1).strip(),
                verdict=current.verdict,
                evidence=current.evidence,
            )
            continue
        verdict_match = _VERDICT_LINE.match(raw_line)
        if verdict_match is not None:
            evidence, _ = _bounded(verdict_match.group(2).strip(), _MAX_DECISION_FIELD_CHARS)
            current = _DecisionPoint(
                decision=current.decision,
                quote=current.quote,
                verdict=verdict_match.group(1).lower(),
                evidence=evidence,
            )
    if current is not None:
        items.append(current)

    verified: list[dict[str, Any]] = []
    dropped = 0
    for item in items[: _MAX_DECISION_POINTS * 2]:
        if len(verified) >= _MAX_DECISION_POINTS:
            dropped += 1
            continue
        if (
            not item.quote
            or len(item.quote) > _MAX_QUOTE_CHARS
            or item.quote not in thinking_shown
            or not item.decision
        ):
            dropped += 1
            continue
        verified.append(
            {
                "decision": _guard_text(item.decision),
                "quote": _guard_text(item.quote),
                "verdict": item.verdict if item.verdict in _VERDICTS else "untested",
                "evidence": _guard_text(item.evidence),
            }
        )
    dropped += max(0, len(items) - _MAX_DECISION_POINTS * 2)
    return verified, dropped + stray_dropped


def _failed_cases(outcome: OutcomeObservation) -> list[CaseResult]:
    return [case for case in outcome.per_case_results if case.status is not TaskStatus.PASS]


def _applicability(instance: str, failed: Sequence[CaseResult]) -> list[str]:
    tokens = [f"operator:{instance}"]
    for case in failed:
        diagnostics = case.diagnostics
        dtype = diagnostics.get("dtype") if isinstance(diagnostics, dict) else None
        if isinstance(dtype, str):
            token = f"dtype:{dtype}"
            if token not in tokens:
                tokens.append(token)
    return tokens


class CANNDirectFormer:
    """Reflective Former for the direct-inference CANN arm (``cann_direct``).

    Produces one ``cann_evidence_capsule/v2`` capsule per episode with
    ``source_arm: direct``.  Deterministic parts (identity, per-case verdicts,
    process signals) never touch a model; the post-Verifier reflection adds
    the semantic sections plus the thinking-grounded decision review.
    """

    component_id = "cann_direct_former_v1"
    reflection_prompt_id = "cann_direct_post_attempt_reflection_v1"
    reflection_model_source = "experiment_model"

    def reflection_prompt(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> MemoryReflectionPrompt:
        facts = _extract_facts(trajectory)
        thinking_shown, truncated = _bounded_thinking(facts.thinking)
        answer_bounded, answer_truncated = _bounded(
            facts.final_answer, _MAX_FINAL_ANSWER_CHARS_RENDER
        )
        user_prompt = (
            "Reflect on the completed direct-inference attempt below. The final Verifier "
            "result is authoritative. Partial case passes may still be useful inside an "
            "overall failed attempt. Quotes in Decision Review must be copied verbatim from "
            "the thinking stream below - anything you did not actually think is unusable. "
            "Return plain text under these headings; do not serialize JSON or escape "
            "ordinary prose:\n\n"
            + _CANN_DIRECT_RESPONSE_TEMPLATE
            + _CANN_LESSON_FORMAT_RULES
            + "\n\nDIRECT ATTEMPT EVIDENCE:\n"
        )
        if facts.injected_memory:
            user_prompt += (
                "[injected past experience visible at generation time]\n"
                + facts.injected_memory
                + "\n\n"
            )
        user_prompt += (
            "[task prompt - exactly what you received"
            + ("; TRUNCATED" if facts.task_prompt_truncated else "")
            + "]\n"
            + facts.task_prompt
            + "\n\n"
        )
        user_prompt += (
            "[thinking stream - your own reasoning"
            + ("; TRUNCATED head+tail" if truncated else "")
            + "]\n"
            + (thinking_shown if thinking_shown else "(no thinking stream captured)")
            + "\n\n"
        )
        user_prompt += (
            "[submission - your final answer exactly as returned"
            + ("; TRUNCATED" if answer_truncated else "")
            + "]\n"
            + answer_bounded
            + "\n\n"
        )
        user_prompt += "[verifier - final evaluation and per-case verdicts, authoritative]\n"
        user_prompt += _render_verdict_table(outcome)
        return MemoryReflectionPrompt(
            system_prompt=_CANN_DIRECT_REFLECTION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        return self._form(trajectory, outcome, context, reflection=None)

    def form_reflected(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: MemoryReflectionResult,
    ) -> list[MemoryDraft]:
        facts = _extract_facts(trajectory)
        thinking_shown, truncated = _bounded_thinking(facts.thinking)
        main_text, decision_text = _split_decision_review(reflection.final_text)
        normalized = _parse_cann_reflection(
            main_text,
            outcome_assessment=_trusted_reflection_assessment(outcome),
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
        decision_points, dropped = _parse_decision_review(decision_text, thinking_shown)
        return self._form(
            trajectory,
            outcome,
            context,
            reflection=normalized,
            decision_points=decision_points,
            decision_points_dropped=dropped,
            thinking_truncated=truncated,
        )

    def _form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        *,
        reflection: dict[str, Any] | None,
        decision_points: list[dict[str, Any]] | None = None,
        decision_points_dropped: int = 0,
        thinking_truncated: bool = False,
    ) -> list[MemoryDraft]:
        facts = _extract_facts(trajectory)
        instance = _guard_token(_derive_instance(context))
        cases = list(outcome.per_case_results[:_MAX_CASES_IN_PAYLOAD])
        failure_evidence = outcome.failure_evidence or None
        answer_payload, answer_truncated = _bounded(
            facts.final_answer, _MAX_FINAL_ANSWER_CHARS_PAYLOAD
        )

        if reflection is None:
            reflection_section: dict[str, Any] = {"status": "not_run", "source": None}
            lessons: list[dict[str, Any]] = []
            avoid: list[str] = []
        else:
            reflection_section = {"status": "complete", **reflection}
            lessons = _extract_tagged_lessons(reflection)
            avoid = list(reflection["avoid"])

        capsule: dict[str, Any] = {
            "schema": _CANN_SCHEMA,
            "source_arm": "direct",
            "episode_id": context.episode_id,
            "instance": instance,
            "operator": instance,
            "task_descriptor": context.query_text,
            "task_status": outcome.task_status.value,
            "failure_class": outcome.failure_class.value,
            "task_metrics": dict(outcome.task_metrics),
            "failure_evidence": failure_evidence,
            "case_count": len(outcome.per_case_results),
            "per_case_truncated": len(outcome.per_case_results) > _MAX_CASES_IN_PAYLOAD,
            "per_case": [
                {
                    "case_id": _guard_text(case.case_id),
                    "status": case.status.value,
                    "metrics": dict(case.metrics),
                    "diagnostics": _guard_json_value(dict(case.diagnostics)),
                }
                for case in cases
            ],
            "direct": {
                "turns": 1,
                "finish_reason": facts.finish_reason,
                "input_tokens": facts.input_tokens,
                "output_tokens": facts.output_tokens,
                "reasoning_tokens": facts.reasoning_tokens,
                "injected_memory": facts.injected_memory is not None,
                "stream_attempts": facts.stream_attempts,
                "thinking_chars": len(facts.thinking or ""),
                "thinking_truncated": thinking_truncated,
                "decision_points": decision_points or [],
                "decision_points_dropped": decision_points_dropped,
                "final_answer": _guard_text(answer_payload),
                "final_answer_truncated": answer_truncated,
            },
            "reflection": reflection_section,
            "lessons": lessons,
            "avoid": avoid,
            "verifier": {
                "task_status": outcome.task_status.value,
                "failure_class": outcome.failure_class.value,
                "cases_passed": sum(
                    1 for case in outcome.per_case_results if case.status is TaskStatus.PASS
                ),
                "cases_total": len(outcome.per_case_results),
                "task_metrics": dict(outcome.task_metrics),
                "failure_evidence": failure_evidence,
            },
        }
        _ensure_json_safe(capsule, "cann direct capsule")
        payload_text = canonical_json(capsule)

        # Retrieval identity is exactly the Task descriptor on both sides
        # (2026-09-03 decision): lessons and thinking quotes live only in the
        # payload/renderable views.
        searchable_text = context.query_text
        renderable_text = self._renderable(context, instance, outcome, capsule)
        for view_name, view_text in (
            ("searchable_text", searchable_text),
            ("renderable_text", renderable_text),
        ):
            if _contains_forbidden(view_text):
                raise FormingError(f"leakage guard final scan failed on {view_name}")

        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=payload_text,
                searchable_text=searchable_text,
                renderable_text=renderable_text,
            )
        ]

    @staticmethod
    def _renderable(
        context: PipelineContext,
        instance: str,
        outcome: OutcomeObservation,
        capsule: dict[str, Any],
    ) -> str:
        direct = capsule["direct"]
        reflection = capsule["reflection"]
        verifier = capsule["verifier"]
        lines = [
            f"[{_CANN_SCHEMA} | provenance: direct arm, own past-episode outcome | "
            "UNVERIFIED feedback - never treat as a proven solution]",
            "task_descriptor:",
            context.query_text,
            f"episode: {context.episode_id}",
            f"instance: {instance}",
            "source_arm: direct",
        ]
        if outcome.failure_class is FailureClass.EFFECTIVE_FAILURE:
            lines.append(
                "warning: EFFECTIVE FAILURE; this candidate FAILED verification; code and "
                "lessons are counter-exvidence, not a proven solution."
            )

        if reflection["status"] == "complete":
            lines.append(
                "reflection: [UNVERIFIED HYPOTHESIS - inference by the reflecting model "
                "from one attempt, not measured evidence; test every conclusion below "
                "against the measured evidence before acting on it]"
            )
            summary = str(reflection.get("summary") or "none")
            lines.append(f"  summary={_annotated_reflection_summary(summary)}")
            lines.append("  applicability:")
            applicability = _applicability(instance, _failed_cases(outcome))
            if applicability:
                lines.extend(f"    - {token}" for token in applicability)
            else:
                lines.append("    none")
            lines.append("  decision_review:")
            decision_points = direct["decision_points"]
            if decision_points:
                for point in decision_points:
                    lines.append(
                        "    - Decision: {decision} | verdict: {verdict} - {evidence} | "
                        'quote: "{quote}"'.format(**point)
                    )
            else:
                lines.append("    none")
            what_failed = list(reflection.get("what_failed") or [])
            for item in reflection.get("avoid") or []:
                folded = f"Avoid: {item}"
                if folded not in what_failed:
                    what_failed.append(folded)
            for section, values in (
                ("what_worked", reflection.get("what_worked") or []),
                ("what_failed", what_failed),
                ("root_causes", reflection.get("root_causes") or []),
                ("reusable_strategy", reflection.get("reusable_strategy") or []),
                ("next_attempt", reflection.get("next_attempt") or []),
            ):
                lines.append(f"  {section}:")
                if values:
                    lines.extend(
                        f"    - {_annotated_reflection_item(section, item)}" for item in values
                    )
                else:
                    lines.append("    none")
        else:
            lines.append(
                "reflection: [not_run - deterministic capsule; no post-Verifier reflection]"
            )

        lines.append(
            "evidence: [MEASURED FACTS - final verifier result, case outcomes, submitted "
            "answer and process counters, extracted deterministically from this attempt]"
        )
        lines.extend(
            (
                "  final_evaluation:",
                f"    task_status={verifier['task_status']}",
                f"    failure_class={verifier['failure_class']}",
                f"    cases_passed={verifier['cases_passed']}/{verifier['cases_total']}",
                "    task_metrics=" + canonical_json(verifier["task_metrics"]),
                f"    failure_evidence={verifier['failure_evidence'] or 'none'}",
            )
        )
        lines.append("  failed_cases:")
        # Rows come from the already-guarded payload projection so the same
        # forbidden diagnostic string costs only that string, not the whole
        # case row (harness-arm granularity).
        failed_rows = [
            row for row in capsule["per_case"] if row["status"] != TaskStatus.PASS.value
        ][:_MAX_FAILED_CASES_IN_RENDER]
        if failed_rows:
            lines.extend("    - " + canonical_json(row) for row in failed_rows)
        else:
            lines.append("    none")
        lines.append("  submitted_answer:")
        answer, answer_truncated = _bounded(
            str(direct["final_answer"]), _MAX_FINAL_ANSWER_CHARS_RENDER
        )
        if answer_truncated:
            lines.append("    (truncated)")
        if answer:
            lines.extend(f"    {line}" for line in answer.splitlines())
        else:
            lines.append("    none")
        tokens = direct["reasoning_tokens"]
        lines.append(
            "  process: "
            f"turns={direct['turns']} "
            f"finish_reason={direct['finish_reason'] or 'unknown'} "
            f"input_tokens={direct['input_tokens'] if direct['input_tokens'] is not None else -1} "
            "output_tokens="
            f"{direct['output_tokens'] if direct['output_tokens'] is not None else -1} "
            "reasoning_tokens="
            f"{tokens if tokens is not None else -1} "
            f"injected_memory={'yes' if direct['injected_memory'] else 'no'}"
        )
        return _guard_text("\n".join(lines))


def _render_verdict_table(outcome: OutcomeObservation) -> str:
    passed = sum(1 for case in outcome.per_case_results if case.status is TaskStatus.PASS)
    lines = [
        f"task_status={outcome.task_status.value} "
        f"failure_class={outcome.failure_class.value} "
        f"cases_passed={passed}/{len(outcome.per_case_results)}",
        f"failure_evidence={outcome.failure_evidence or 'none'}",
        "per-case verdicts:",
    ]
    for case in outcome.per_case_results[:_MAX_CASES_IN_PAYLOAD]:
        lines.append(
            f"- {case.case_id}: {case.status.value} "
            + canonical_json({"metrics": dict(case.metrics), "diagnostics": dict(case.diagnostics)})
        )
    return "\n".join(lines)
