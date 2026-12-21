"""Built-in Formers: what to distill from an episode (architecture 9.1).

Raw and generic capsule Formers are deterministic. The CANN Former keeps a
deterministic evidence layer and asks the Engine for one grounded LLM
reflection after the final Verifier result. Each produces exactly one
``MemoryDraft`` per episode. Text views are inline; the commit path persists
them as artifacts and fills content-addressed refs.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from pydantic import Field, ValidationError

from memrl.contracts.memory import (
    MemoryDraft,
    MemoryReflectionPrompt,
    MemoryReflectionResult,
    PipelineContext,
)
from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind
from memrl.domain.base import StrictModel, canonical_json
from memrl.domain.memory import MemoryKind
from memrl.domain.outcome import (
    CaseResult,
    FailureClass,
    OutcomeObservation,
    OutcomeRef,
    TaskStatus,
)
from memrl.memory.errors import FormingError


class RawTrajectoryFormer:
    """Archive the full trajectory verbatim as one memory.

    ``payload_text`` / ``renderable_text`` are canonical JSON lines of the
    runtime events (kind + payload, sorted keys); ``searchable_text`` is the
    decision-point query text (the intent). Fail-closed: non-JSON-safe
    event payloads raise instead of being silently dropped.
    """

    component_id = "raw_trajectory_v1"

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        lines = [
            canonical_json({"kind": event.kind.value, "payload": event.payload})
            for event in trajectory
        ]
        payload_text = "\n".join(lines)
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=payload_text,
                searchable_text=context.query_text,
                renderable_text=payload_text,
            )
        ]


class EpisodeCapsuleFormer:
    """Deterministic rule-based episode capsule (no LLM).

    Fixed-format summary of the episode outcome and trajectory shape. The
    same inputs always produce byte-identical text.
    """

    component_id = "episode_capsule_v1"

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        total = len(outcome.per_case_results)
        passed = sum(1 for c in outcome.per_case_results if c.status is TaskStatus.PASS)
        capsule = (
            f"episode: {context.episode_id}\n"
            f"query: {context.query_text}\n"
            f"task_status: {outcome.task_status.value}\n"
            f"failure_class: {outcome.failure_class.value}\n"
            f"cases_passed: {passed}/{total}\n"
            f"runtime_events: {len(trajectory)}"
        )
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=capsule,
                searchable_text=context.query_text,
                renderable_text=capsule,
            )
        ]


# -- CANN evidence capsule -----------------------------------------------

_CANN_SCHEMA = "cann_evidence_capsule/v2"

# Workspace process-log file maintained by the agent under the notes contract.
# It enters the capsule as bounded process evidence (its final content), and is
# explicitly excluded from the accepted code diff: process notes are agent
# claims, never candidate code, and must not ride the verification banner.
_PROCESS_NOTES_PATH = "notes.md"
_APPEND_NOTE_TOOL = "append_note"
_MAX_PROCESS_NOTES_CHARS = 8000
_READ_TOOL = "read_text_file"
_WRITE_TOOL = "write_text_file"
_BUILD_TOOL = "run_build"
_CORRECTNESS_TOOL = "run_correctness"
_PERFORMANCE_TOOL = "run_performance"
_SUBMIT_TOOL = "submit"
_BUILD_HEADER = re.compile(r"^build exit_code=(-?\d+) timed_out=(True|False)$")
_INSTANCE_FROM_QUERY = re.compile(
    r"(?:cann bench `([^`]+)` operator|cann bench operator:\s*([a-z][a-z0-9_]*))",
    re.IGNORECASE,
)
_ERROR_LINE = re.compile(r"error", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")

#: Bounds that keep every capsule view bounded regardless of episode size.
_MAX_CASES_IN_PAYLOAD = 64
_MAX_CASE_TOKENS = 16
_MAX_FILES_IN_PAYLOAD = 64
_MAX_FILES_IN_RENDERABLE = 16
_MAX_ERROR_LINES_IN_SIGNATURE = 8
_MAX_ERROR_LINES_IN_RENDERABLE = 5
_MAX_ERROR_LINE_CHARS = 200
_MAX_PAYLOAD_EVIDENCE_CHARS = 2000
_MAX_RENDERABLE_EVIDENCE_CHARS = 300
_MAX_CODE_FILES = 16
_MAX_CODE_CHARS_PER_FILE = 24_000
_MAX_CODE_CHARS_TOTAL = 64_000
_MAX_MODIFICATIONS = 64
_MAX_DIFF_CHARS = 6000
_MAX_RENDERABLE_CODE_CHARS = 24_000
_MAX_AVOID_ITEMS = 16
_MAX_REFLECTION_RESPONSE_CHARS = 32_000
_MAX_REFLECTION_ITEMS = 16
_MAX_CANDIDATE_OBSERVATIONS = 64
_MAX_FAILED_CASE_DIAGNOSTICS = 64

_REFLECTION_LIST_FIELDS = (
    "what_worked",
    "what_failed",
    "root_causes",
    "error_fix_lessons",
    "reusable_strategy",
    "avoid",
    "next_attempt",
)
_REFLECTION_SECTION_ALIASES = {
    "summary": "summary",
    "what worked": "what_worked",
    "what failed": "what_failed",
    "root causes": "root_causes",
    "error fix lessons": "error_fix_lessons",
    "reusable strategy": "reusable_strategy",
    "avoid": "avoid",
    "next attempt": "next_attempt",
}

# -- Rendered-view evidence/conclusion separation ---------------------------
#
# The 2026-08-18 Full-v2 campaign showed that reflection conclusions rendered
# with the same textual weight as measured evidence propagate unfalsified
# "this case is unsolvable" verdicts across epochs (cummin_14: the injected
# verdict said checker artifact/unsolvable while another arm passed the same
# case every epoch). The renderable view therefore separates the two layers
# explicitly and downgrades definitive unsolvability claims.

#: Reflection sections that carry model inference (causal guesses, transfer
#: strategies, plans) rather than observed facts. Every rendered item in
#: these sections carries the explicit ``[unverified-hypothesis]`` prefix.
_REFLECTION_INFERENTIAL_SECTIONS = frozenset({"root_causes", "reusable_strategy", "next_attempt"})

#: Minimum number of INDEPENDENT failure hypotheses (from distinct
#: episodes/sources; one hypothesis repeated across epochs is correlated
#: evidence, not independent confirmation) required before an "unsolvable"
#: verdict may be rendered as a definitive statement. The Former renders one
#: capsule per episode and has no cross-capsule aggregation input, so a
#: single capsule can never meet the threshold: every unsolvability claim
#: found in its reflection is downgraded to an unverified hypothesis. Three
#: (not two) because the campaign's repeated failure signatures reproduced
#: the same single hypothesis for three epochs while another arm solved the
#: task — repetition count must not substitute for independence.
_UNSOLVABLE_VERDICT_INDEPENDENT_SOURCES = 3

#: Definitive unsolvability assertions detected in any rendered reflection
#: text (English + the Chinese phrasings the campaign actually observed).
#: ``\\w*`` covers inflected tails (passed/solved/fixable/satisfies); matching
#: too broadly only adds a hedge, never removes information.
_UNSOLVABLE_CLAIM_PATTERN = re.compile(
    r"\bunsolvable\b"
    r"|\bunfixable\b"
    r"|\bunachievable\b"
    r"|\bnot (?:achievable|solvable|fixable|passable)\b"
    r"|\bimpossible to (?:pass|solve|satisfy|fix)\b"
    r"|\b(?:cannot|can\s+never|can't|will\s+never)\s+(?:ever\s+|be\s+)*(?:pass|solve|satisfy|fix)\w*"
    r"|\bno solution (?:exists|is possible)\b"
    r"|\bno way to (?:pass|solve)\b"
    r"|无法通过"
    r"|不可能通过"
    r"|不可解"
    r"|无解",
    re.IGNORECASE,
)

_REFLECTION_INFERENTIAL_ITEM_PREFIX = "[unverified-hypothesis] "

_UNSOLVABLE_DOWNGRADE_PREFIX = (
    "[unverified-hypothesis | downgraded definitive unsolvability verdict: calling a task or "
    "case unsolvable requires >= "
    f"{_UNSOLVABLE_VERDICT_INDEPENDENT_SOURCES} independent failure hypotheses; this single "
    "capsule provides at most one] "
)

#: Layer headers make the evidence/conclusion split legible in the injected
#: text itself: the disclaimer and warning come first, the inferential
#: reflection layer is labeled as hypotheses, and the measured facts follow.
_REFLECTION_LAYER_HEADER = (
    "reflection: [UNVERIFIED HYPOTHESIS - inference by the reflecting model from one episode, "
    "not measured evidence; test every conclusion below against the measured evidence before "
    "acting on it]"
)
_EVIDENCE_LAYER_HEADER = (
    "evidence: [MEASURED FACTS - final verifier result, case outcomes, build output and the "
    "accepted diff, extracted deterministically from this episode]"
)


def _annotated_reflection_item(section: str, item: str) -> str:
    """Prefix one rendered reflection item with its evidence-class annotation.

    Any item asserting unsolvability is downgraded regardless of section,
    because a single capsule can never support that verdict; inferential
    sections additionally carry the standing unverified-hypothesis prefix.
    """

    if _UNSOLVABLE_CLAIM_PATTERN.search(item):
        return f"{_UNSOLVABLE_DOWNGRADE_PREFIX}{item}"
    if section in _REFLECTION_INFERENTIAL_SECTIONS:
        return f"{_REFLECTION_INFERENTIAL_ITEM_PREFIX}{item}"
    return item


def _annotated_reflection_summary(summary: str) -> str:
    """Apply the unsolvability downgrade to the one-line reflection summary."""

    if _UNSOLVABLE_CLAIM_PATTERN.search(summary):
        return f"{_UNSOLVABLE_DOWNGRADE_PREFIX}{summary}"
    return summary


def _scored_case_counts(
    outcome: OutcomeObservation, cases: Sequence[CaseResult]
) -> tuple[int, int]:
    """Return semantic score counts without inventing evaluator case rows.

    A trusted empty evaluator report means that the candidate did not expose
    the requested operator. The Task layer preserves the raw 0/0 report and an
    empty ``per_case_results`` list, but records the deterministic Agent result
    as 0/N against the frozen public-case denominator. Only that explicitly
    marked shape may use task metrics here; every other outcome is derived from
    observed case rows.
    """

    passed = sum(1 for case in cases if case.status is TaskStatus.PASS)
    total = len(cases)
    metrics = outcome.task_metrics
    if (
        metrics.get("target_operator_exposed") == 0.0
        and metrics.get("case_execution_observed") == 0.0
        and metrics.get("evaluator_reported_total_cases") == 0.0
        and metrics.get("passed_cases") == 0.0
    ):
        scored_total = metrics.get("total_cases")
        if (
            isinstance(scored_total, (int, float))
            and not isinstance(scored_total, bool)
            and float(scored_total).is_integer()
            and scored_total > 0
        ):
            return 0, int(scored_total)
    return passed, total


_REFLECTION_ITEM_PREFIX = re.compile(r"^(?:[-*•]+|\d+[.)])\s*")

_CANN_REFLECTION_SYSTEM_PROMPT = """You form useful long-term memory for a CANN coding agent.
Reflect only on the supplied evidence from one completed episode and its final Verifier result.
The episode may be a success, partial success, or failure. In every case identify concrete
lessons: what actually worked, what failed, likely root causes, error-to-fix lessons, reusable
strategy, practices to avoid, and the best next attempt. Do not copy large code blocks. Do not
invent APIs, compiler output, verifier results, or causal certainty. Distinguish observed facts
from your inference, and phrase every inference as a hypothesis, not a verdict. Never declare an
operator, case, or checker unsolvable or impossible to pass: one episode cannot establish that;
state what was observed and what remains untested. Return ordinary text under the requested
headings. Do not output JSON, YAML, XML, Markdown fences, or escaped string literals. Write one
list item per line."""

# v2 lesson contract: classified, verification-stated, quantified lessons. The
# process_notes section of the evidence is the agent's own account; measured
# rows (failed_cases / candidate_history / build_history / final_evaluation)
# are the only source a `verified` tag may rest on.
_CANN_LESSON_FORMAT_RULES = """

LESSON FORMAT RULES (apply to What Worked, What Failed, Error/Fix Lessons,
Reusable Strategy, Avoid):
- Start every item with a bracketed tag like [L1|verified], [L2|verified],
  [L1|refuted], [L3|verified], [L4|unverified], where
  L1 = hardware/API fact transferring to ALL operators,
  L2 = method transferring to the operator family (e.g. elementwise),
  L3 = fact specific to this operator,
  L4 = process/workflow heuristic;
  state is `verified` (the measured rows below directly support it),
  `refuted` (the measurements disproved it - negative knowledge, keep it),
  or `unverified` (plausible inference only).
- Carry the key numbers verbatim from the evidence: thresholds, error
  values, identical-error signatures, before/after timings, boundary
  constants, score deltas. Vague quantifiers ("much faster") are not
  acceptable when the evidence holds the number.
- Never invent a number: every figure must appear in the evidence below.
  `process_notes` is the agent's own account - verify its claims against
  the measured rows before tagging `verified`; unsupported notes claims
  stay `unverified`."""


class _CANNLLMReflection(StrictModel):
    """Normalized semantic reflection generated by the configured LLM."""

    outcome_assessment: str = Field(min_length=1, max_length=64)
    summary: str = Field(min_length=1, max_length=4000)
    # The model is asked for every list, but omission of one optional semantic
    # facet must not discard an otherwise useful post-Verifier reflection.
    # Present values remain type/size validated; only absence normalizes to [].
    what_worked: list[str] = Field(default_factory=list, max_length=_MAX_REFLECTION_ITEMS)
    what_failed: list[str] = Field(default_factory=list, max_length=_MAX_REFLECTION_ITEMS)
    root_causes: list[str] = Field(default_factory=list, max_length=_MAX_REFLECTION_ITEMS)
    error_fix_lessons: list[str] = Field(default_factory=list, max_length=_MAX_REFLECTION_ITEMS)
    reusable_strategy: list[str] = Field(default_factory=list, max_length=_MAX_REFLECTION_ITEMS)
    avoid: list[str] = Field(default_factory=list, max_length=_MAX_AVOID_ITEMS)
    next_attempt: list[str] = Field(default_factory=list, max_length=_MAX_REFLECTION_ITEMS)


_CANN_NAMESPACED_API = re.compile(r"\bAscendC::([A-Za-z_][A-Za-z0-9_]*)")
_KNOWN_CANN_API_NAMES = frozenset(
    {
        "Abs",
        "Add",
        "Adds",
        "Brcb",
        "Cast",
        "Compare",
        "DataCopy",
        "DataCopyPad",
        "Div",
        "Duplicate",
        "Exp",
        "GetBlockIdx",
        "GetBlockNum",
        "GlobalTensor",
        "LocalTensor",
        "Max",
        "Min",
        "Mul",
        "Muls",
        "PipeBarrier",
        "Reciprocal",
        "Select",
        "SetFlag",
        "SetValue",
        "Sub",
        "SyncAll",
        "TBuf",
        "TPipe",
        "TQue",
        "WaitFlag",
    }
)
_KNOWN_CANN_API_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(_KNOWN_CANN_API_NAMES, key=len, reverse=True)) + r")\b"
)
_ISSUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bno matching function\b", re.IGNORECASE), "no_matching_function"),
    (re.compile(r"\bundeclared identifier\b", re.IGNORECASE), "undeclared_identifier"),
    (re.compile(r"\bexpected .+\b", re.IGNORECASE), "syntax_expected"),
    (re.compile(r"\bno member named\b", re.IGNORECASE), "missing_member"),
    (re.compile(r"\bundefined reference\b", re.IGNORECASE), "undefined_reference"),
    (re.compile(r"\btype mismatch\b", re.IGNORECASE), "type_mismatch"),
)

#: Marker substituted for any line/token the leakage guard redacts. The
#: marker itself must never contain a forbidden substring.
_REDACTED = "[redacted:leakage-guard]"

#: Lowercase substrings forbidden in any text a future agent may see or
#: embed: hidden-task material, credential-like secrets, and absolute
#: private path roots (aligned with the CANN Bench LeakagePolicy).
_FORBIDDEN_SUBSTRINGS = (
    "golden.py",
    "reports/",
    "runs/",
    "historical",
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "credential",
    "authorization",
    "bearer",
    "/data/",
    "/home/",
    "/users/",
    "/root/",
    "/mnt/",
    "c:\\",
)


def _contains_forbidden(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in _FORBIDDEN_SUBSTRINGS)


def _guard_text(text: str) -> str:
    """Redact forbidden lines deterministically (line-preserving)."""
    return "\n".join(_REDACTED if _contains_forbidden(line) else line for line in text.split("\n"))


def _guard_token(value: str) -> str:
    """Sanitize one whitespace-free searchable-text token."""
    cleaned = _WHITESPACE.sub("_", value.strip())
    return _REDACTED if _contains_forbidden(cleaned) else cleaned


def _guard_json_value(value: Any) -> Any:
    """Leakage-guard strings inside one JSON-safe diagnostic tree."""

    if isinstance(value, str):
        return _guard_text(value)
    if isinstance(value, list):
        return [_guard_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _guard_json_value(item) for key, item in value.items()}
    return value


def _trusted_reflection_assessment(outcome: OutcomeObservation) -> str:
    """Derive the overall assessment from trusted Task truth, not model syntax."""
    if outcome.failure_class is FailureClass.SUCCESS and outcome.task_status is TaskStatus.PASS:
        return "success"
    if outcome.task_status is TaskStatus.PARTIAL:
        return "partial_success"
    return "failure"


def _reflection_section_marker(line: str) -> tuple[str, str] | None:
    """Recognize one human-readable Reflection heading and optional inline text."""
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


def _reflection_items(lines: Sequence[str], *, limit: int) -> list[str]:
    """Normalize bullets while retaining paragraph continuations deterministically."""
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
        elif len(items) < limit:
            items.append(line)
    return items


def _parse_plain_reflection(text: str) -> dict[str, Any]:
    """Parse best-effort sectioned prose; any nonempty prose keeps a summary."""
    sections: dict[str, list[str]] = {
        "summary": [],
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

    if not recognized:
        summary = text.strip()
    else:
        summary_lines = sections["summary"] or preamble
        summary = "\n".join(summary_lines).strip()
        if not summary:
            for field in _REFLECTION_LIST_FIELDS:
                candidate = _reflection_items(sections[field], limit=1)
                if candidate:
                    summary = candidate[0]
                    break
    if not summary:
        raise FormingError("CANN reflection response is empty")
    summary, _ = _bounded(summary, 4000)

    normalized: dict[str, Any] = {"summary": summary}
    for field in _REFLECTION_LIST_FIELDS:
        limit = _MAX_AVOID_ITEMS if field == "avoid" else _MAX_REFLECTION_ITEMS
        normalized[field] = _reflection_items(sections[field], limit=limit)
    return normalized


def _legacy_reflection_json(text: str) -> dict[str, Any] | None:
    """Read historical JSON responses without requiring JSON from new models."""
    candidates = [text]
    if "\\'" in text:
        # Apostrophes do not require escaping in JSON strings. Some providers
        # emit Python-style ``\'`` anyway; removing only that invalid escape is
        # lossless and preserves the historical structured response.
        candidates.append(text.replace("\\'", "'"))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
        return None
    return None


def _parse_cann_reflection(text: str, *, outcome_assessment: str) -> dict[str, Any]:
    """Normalize model prose and let framework code own canonical JSON."""
    if len(text) > _MAX_REFLECTION_RESPONSE_CHARS:
        raise FormingError(
            f"CANN reflection response exceeds {_MAX_REFLECTION_RESPONSE_CHARS} characters"
        )
    stripped = text.strip()
    if not stripped:
        raise FormingError("CANN reflection response is empty")
    parsed = _legacy_reflection_json(stripped)
    candidate = _parse_plain_reflection(stripped) if parsed is None else dict(parsed)
    candidate["outcome_assessment"] = outcome_assessment
    try:
        required = set(_CANNLLMReflection.model_fields)
        reflection = _CANNLLMReflection.model_validate(
            {key: candidate[key] for key in required if key in candidate}
        )
    except ValidationError as exc:
        raise FormingError(f"invalid CANN reflection schema: {exc}") from exc

    guarded: dict[str, Any] = {}
    for key, value in reflection.model_dump(mode="json").items():
        if isinstance(value, str):
            guarded[key] = _guard_text(value)
        else:
            guarded[key] = [_guard_text(item) for item in value]
    _ensure_json_safe(guarded, "CANN LLM reflection")
    return guarded


def _ensure_json_safe(value: Any, what: str) -> None:
    """Fail closed on any value canonical JSON cannot represent strictly."""
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise FormingError(f"non-JSON-safe {what}: {exc}") from exc


def _normalize_error_line(line: str) -> str:
    """Stable normalization: lowercase, paths -> ``<path>``, digits -> ``#``."""
    tokens = []
    for token in _WHITESPACE.split(line.strip().lower()):
        if not token:
            continue
        if "/" in token or "\\" in token:
            token = "<path>"
        tokens.append(_DIGITS.sub("#", token))
    return " ".join(tokens)


def _derive_instance(context: PipelineContext) -> str:
    """Task/instance id from metadata, else from the deterministic CANN prompt."""
    for key in ("task_name", "instance_id"):
        value = context.metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    match = _INSTANCE_FROM_QUERY.search(context.query_text)
    if match is not None:
        return next(group.strip() for group in match.groups() if group is not None)
    return "unknown"


@dataclass(frozen=True)
class _WriteRecord:
    """One successful agent-authored ``write_text_file`` operation."""

    sequence: int
    event_index: int
    path: str
    byte_count: int
    sha256: str
    content: str | None


@dataclass(frozen=True)
class _CandidateObservation:
    """One trusted interactive correctness/performance result plus its code view."""

    sequence: int
    event_index: int
    mode: str
    submission_sha256: str
    passed_cases: int
    total_cases: int
    all_passed: bool
    infrastructure_error: bool
    official_score: float | None
    avg_speedup: float | None
    cases: tuple[dict[str, Any], ...]
    code_snapshot: dict[str, str]
    runtime_termination: dict[str, Any] | None


class _BuildResult:
    """One parsed ``run_build`` tool result."""

    __slots__ = ("attempt", "error_lines", "event_index", "exit_code", "timed_out")

    def __init__(
        self,
        exit_code: int | None,
        timed_out: bool,
        error_lines: list[str],
        *,
        attempt: int = 0,
        event_index: int = -1,
    ) -> None:
        self.exit_code = exit_code
        self.timed_out = timed_out
        self.error_lines = error_lines
        self.attempt = attempt
        self.event_index = event_index


def _parse_build_result(output_text: str) -> _BuildResult:
    """Parse the CANN ``run_build`` visible output; unparseable = no exit code."""
    header, _, body = output_text.partition("\n")
    match = _BUILD_HEADER.match(header)
    if match is None:
        return _BuildResult(exit_code=None, timed_out=False, error_lines=[])
    exit_code = int(match.group(1))
    timed_out = match.group(2) == "True"
    error_lines: list[str] = []
    if exit_code != 0:
        seen: set[str] = set()
        for raw_line in body.split("\n"):
            if not _ERROR_LINE.search(raw_line):
                continue
            normalized = _normalize_error_line(raw_line)
            if not normalized or normalized in seen:
                continue
            guarded = _guard_text(normalized)
            if guarded in seen:
                continue
            seen.add(guarded)
            error_lines.append(guarded)
            if len(error_lines) >= _MAX_ERROR_LINES_IN_SIGNATURE:
                break
    return _BuildResult(exit_code=exit_code, timed_out=timed_out, error_lines=error_lines)


def _error_signature(builds: Sequence[_BuildResult]) -> str | None:
    """sha256 over the normalized compiler-error lines of the last failed build."""
    for build in reversed(builds):
        if build.exit_code is not None and build.exit_code != 0:
            if not build.error_lines:
                return None
            digest = hashlib.sha256("\n".join(build.error_lines).encode("utf-8"))
            return f"sha256:{digest.hexdigest()}"
    return None


def _language_for_path(path: str) -> str:
    suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return {
        "c": "c",
        "cc": "cpp",
        "cpp": "cpp",
        "cxx": "cpp",
        "h": "cpp-header",
        "hpp": "cpp-header",
        "py": "python",
        "sh": "shell",
    }.get(suffix, "text")


def _extract_cann_apis(content: str) -> list[str]:
    """Return deterministic CANN API tokens observed in agent-written code.

    Namespace-qualified identifiers are strongest evidence. A bounded known
    vocabulary also catches common unqualified Ascend C calls/types without
    claiming that arbitrary capitalized user identifiers are CANN APIs.
    """

    names = {f"AscendC::{match}" for match in _CANN_NAMESPACED_API.findall(content)}
    names.update(_KNOWN_CANN_API_PATTERN.findall(content))
    # Prefer the explicit namespace when both forms denote the same symbol.
    qualified_bases = {name.split("::", 1)[1] for name in names if name.startswith("AscendC::")}
    names.difference_update(qualified_bases)
    return sorted(_guard_token(name) for name in names)


def _issue_token(error_line: str) -> str:
    for pattern, label in _ISSUE_PATTERNS:
        if pattern.search(error_line):
            return label
    words = [
        word
        for word in re.findall(r"[a-z]+", error_line.lower())
        if word not in {"error", "path", "line", "at", "the", "a", "an", "to"}
    ]
    return "_".join(words[:4]) if words else "compiler_error"


def _bounded(value: str, max_chars: int) -> tuple[str, bool]:
    if len(value) <= max_chars:
        return value, False
    return value[:max_chars], True


def _bounded_tail(value: str | None, max_chars: int) -> str | None:
    """Bound a process log keeping head and tail.

    The header identifies the file contract; the tail carries the newest
    entries. Both survive, the middle is elided with an explicit marker.
    """
    if value is None or len(value) <= max_chars:
        return value
    head = value[: max(max_chars // 4, 200)]
    tail = value[-(max_chars - len(head) - 32) :]
    return f"{head}\n…[process notes truncated: {len(value) - max_chars} chars elided]…\n{tail}"


_LESSON_TAG = re.compile(r"^\[L([1-4])\|(verified|refuted|unverified)\]\s*(.*)$", re.DOTALL)
_LESSON_SECTIONS = (
    "what_worked",
    "what_failed",
    "root_causes",
    "reusable_strategy",
    "next_attempt",
    "avoid",
)
#: Lessons stay in the payload/renderable views only. The retrieval identity
#: is exactly the Task descriptor on both sides (2026-09-03 decision); lesson
#: classification still matters for the payload's structured ``lessons`` list.


def _extract_tagged_lessons(reflection: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Deterministically parse ``[L1|verified]``-tagged reflection items.

    v2 lesson contract: the reflection prompt asks for a bracketed
    class/state tag on every item. Tagged items become structured lessons;
    untagged prose (including every v1 reflection) stays verbatim in the
    reflection sections and simply yields no lesson entries.
    """
    if reflection is None:
        return []
    lessons: list[dict[str, Any]] = []
    for section in _LESSON_SECTIONS:
        for raw in reflection.get(section) or []:
            if not isinstance(raw, str):
                continue
            match = _LESSON_TAG.match(raw)
            if match is None:
                continue
            lessons.append(
                {
                    "class": f"L{match.group(1)}",
                    "state": match.group(2),
                    "section": section,
                    "text": _guard_text(match.group(3)),
                }
            )
    return lessons


def _line_diff(before: str, after: str, path: str) -> tuple[str, int, int, bool]:
    lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"{path}:before",
            tofile=f"{path}:after",
            lineterm="",
        )
    )
    added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    guarded = _guard_text("\n".join(lines))
    text, truncated = _bounded(guarded, _MAX_DIFF_CHARS)
    return text, added, removed, truncated


class CANNEvidenceCapsuleFormer:
    """Evidence-preserving CANN capsule plus grounded post-Verifier reflection.

    Distills one ``cann_evidence_capsule/v2`` capsule per episode:

    - ``payload_text``: canonical JSON with the existing replay/audit evidence
      plus one ``memory`` projection containing final evaluation, concrete
      failed-Case diagnostics, ordered build/candidate/error-to-fix history,
      the accepted/evaluated code Diff, best-candidate facts and Reflection.
    - ``process_notes``: the agent-maintained ``notes.md`` entries (bounded
      tail) as explicit process evidence. Since 2026-09-03 notes are
      append-only via the ``append_note`` tool (legacy full-file writes are
      still replayed). Notes are reflection INPUT: they render into the
      evidence draft that feeds the reflection prompt and stay in the payload
      for audit, but the injected renderable no longer carries the raw notes —
      the reflection layer already restates their verified content, so
      shipping both was double cost and a contradiction source. Notes remain
      excluded from the accepted code diff — they are agent claims, never
      candidate code — and the reflection must verify notes claims against
      measured rows.
    - lesson format: the reflection prompt (v2) demands classified,
      verification-stated, quantified lessons (``[L1|verified]``-style tags,
      key numbers verbatim from evidence, no invented figures).
    - ``searchable_text``: exactly the canonical Task descriptor supplied in
      ``PipelineContext.query_text``. Episode-specific evidence remains in
      the payload and renderable views; it never changes retrieval identity.
    - ``renderable_text``: the bounded Agent-visible ``memory`` projection;
      complete code, hashes and raw reports remain in audit artifacts. An
      effective failure is explicitly labeled UNVERIFIED — never as a proven
      solution. The view separates measured evidence from reflection
      conclusions: the failure warning precedes the reflection layer, the
      reflection layer is headed as UNVERIFIED HYPOTHESIS with per-item
      ``[unverified-hypothesis]`` prefixes on inferential sections, and any
      definitive unsolvability claim is downgraded because one capsule can
      never support that verdict. ``payload_text`` keeps the unmodified
      reflection values; only this projection annotates them.

    Evidence extraction is deterministic. Formal Engine execution detects the
    reflective interface, persists one no-tool model call, and invokes
    ``form_reflected``. Direct ``form`` is evidence-only and explicitly marks
    reflection as not run; it never substitutes fixed success/Avoid templates.
    Empty, oversized or leakage-bearing reflection content raises
    ``FormingError``. Model formatting alone does not.
    """

    component_id = "cann_evidence_capsule_v1"
    reflection_prompt_id = "cann_post_verifier_reflection_v2"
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
        """Build the bounded factual input for one LLM reflection."""
        evidence_draft = self._form(
            trajectory, outcome, context, reflection=None, render_process_notes=True
        )[0]
        response_template = """Summary
Concise overall reflection.

What Worked
- Observed useful part and why.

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
        user_prompt = (
            "Reflect on the completed CANN episode below. The final Verifier result is "
            "authoritative. Partial case passes and successful builds may still be useful "
            "inside an overall failed episode. Return plain text under these headings; do not "
            "serialize JSON or escape ordinary prose:\n\n"
            + response_template
            + _CANN_LESSON_FORMAT_RULES
            + "\n\nEPISODE EVIDENCE:\n"
            + evidence_draft.renderable_text
        )
        return MemoryReflectionPrompt(
            system_prompt=_CANN_REFLECTION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

    def form_reflected(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: MemoryReflectionResult,
    ) -> list[MemoryDraft]:
        """Combine deterministic evidence with one logged semantic reflection."""
        normalized = _parse_cann_reflection(
            reflection.final_text,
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
        return self._form(trajectory, outcome, context, reflection=normalized)

    def form_budget_terminal(
        self,
        trajectory: Sequence[RuntimeEvent],
        context: PipelineContext,
        *,
        budget_wall_time_seconds: float | None = None,
        reflection: MemoryReflectionResult | None = None,
        render_process_notes: bool = False,
    ) -> list[MemoryDraft]:
        """Capsule for an episode closed by budget exhaustion.

        The episode never reached official terminal evaluation, so the
        synthetic internal outcome below exists only to drive the shared
        evidence extraction; every persisted field that classifies the
        episode is overridden to ``budget_exhausted`` with an explicit cause
        statement derived from in-session verifier runs. Evidence extraction
        is deterministic; when the Engine supplies one logged
        ``MemoryReflectionResult`` (``budget_reflection_prompt``) the
        capsule gains the same semantic Reflection sections as a normal
        terminal, marked with a budget-scoped ``outcome_assessment``. No
        reward/credit semantics are implied: the capsule is informational,
        and its confidence marker distinguishes
        ``budget_terminal/self_verified`` (at least one passing interactive
        correctness run) from ``budget_terminal/unverified``.
        """

        normalized: dict[str, Any] | None = None
        if reflection is not None:
            # Placeholder assessment: ``_form`` finalizes it from the single
            # source of truth (``_budget_terminal_facts.self_verified``, which
            # requires a valid non-infrastructure observation) so the capsule's
            # confidence marker and the reflection assessment can never
            # disagree.
            normalized = _parse_cann_reflection(
                reflection.final_text,
                outcome_assessment="budget_exhausted",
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
        synthetic_outcome = OutcomeObservation(
            outcome_ref=OutcomeRef(
                "budget-terminal:" + hashlib.sha256(context.episode_id.encode("utf-8")).hexdigest()
            ),
            episode_id=context.episode_id,
            task_status=TaskStatus.PARTIAL,
            failure_class=FailureClass.EFFECTIVE_FAILURE,
            per_case_results=[],
            task_metrics={},
            raw_artifact_hashes=[],
            failure_evidence=(
                "budget_exhausted: agent-time budget exhausted before official "
                "terminal evaluation; in-session verifier evidence only"
            ),
        )
        return self._form(
            trajectory,
            synthetic_outcome,
            context,
            reflection=normalized,
            budget_terminal=True,
            budget_wall_time_seconds=budget_wall_time_seconds,
            render_process_notes=render_process_notes,
        )

    def budget_reflection_prompt(
        self,
        trajectory: Sequence[RuntimeEvent],
        context: PipelineContext,
        *,
        budget_wall_time_seconds: float | None = None,
    ) -> MemoryReflectionPrompt:
        """Build the bounded factual input for one budget-terminal reflection.

        Same shape as the normal post-Verifier reflection, but the framing
        states the real terminal cause: the episode did not fail
        verification, it ran out of wall-time budget before official
        evaluation, so in-session evidence is the authority.
        """
        evidence_draft = self.form_budget_terminal(
            trajectory,
            context,
            budget_wall_time_seconds=budget_wall_time_seconds,
            render_process_notes=True,
        )[0]
        response_template = """Summary
Concise overall reflection.

What Worked
- Observed useful part and why.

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
        user_prompt = (
            "Reflect on the CANN episode below. Unlike a failed verification, this episode "
            "ran out of its agent-time BUDGET before official terminal evaluation. The "
            "budget_terminal cause states exactly what state was reached. In-session "
            "verifier evidence is authoritative: a passing self-check with a measured "
            "performance score is one step from a real success, and that passing state "
            "should be protected, not redesigned from scratch. Focus the reflection on "
            "what state was reached, what consumed the budget, whether the best kernel "
            "was preserved or broken by later edits, and how a next attempt can bank the "
            "passing candidate first and then optimize only under re-verification "
            "discipline. Return plain text under these headings; do not serialize JSON "
            "or escape ordinary prose:\n\n"
            + response_template
            + _CANN_LESSON_FORMAT_RULES
            + "\n\nEPISODE EVIDENCE:\n"
            + evidence_draft.renderable_text
        )
        return MemoryReflectionPrompt(
            system_prompt=_CANN_REFLECTION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

    def _form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        *,
        reflection: dict[str, Any] | None,
        budget_terminal: bool = False,
        budget_wall_time_seconds: float | None = None,
        render_process_notes: bool = False,
    ) -> list[MemoryDraft]:
        tool_requests: dict[str, tuple[str, dict[str, Any], int]] = {}
        builds: list[_BuildResult] = []
        files: dict[tuple[str, str], dict[str, Any]] = {}
        writes: list[_WriteRecord] = []
        note_entries: list[str] = []
        baseline_code: dict[str, str] = {}
        current_code: dict[str, str] = {}
        candidate_observations: list[_CandidateObservation] = []
        submitted_sha256: str | None = None
        file_write_events = 0
        process_notes: str | None = None
        for event_index, event in enumerate(trajectory):
            _ensure_json_safe(event.payload, f"trajectory payload ({event.kind.value})")
            payload = event.payload
            if event.kind is RuntimeEventKind.TOOL_REQUEST:
                call_id = payload.get("call_id")
                tool_name = payload.get("tool_name")
                arguments = payload.get("arguments")
                if (
                    isinstance(call_id, str)
                    and isinstance(tool_name, str)
                    and isinstance(arguments, dict)
                ):
                    tool_requests[call_id] = (tool_name, arguments, event_index)
            elif event.kind is RuntimeEventKind.TOOL_RESULT:
                call_id = payload.get("call_id")
                output_text = payload.get("output_text")
                if not isinstance(call_id, str) or not isinstance(output_text, str):
                    raise FormingError(f"malformed tool_result payload (call_id={call_id!r})")
                request = tool_requests.get(call_id)
                tool_name = request[0] if request is not None else None
                arguments = request[1] if request is not None else {}
                if tool_name == _READ_TOOL:
                    path = arguments.get("path")
                    if (
                        isinstance(path, str)
                        and path.startswith("submission/")
                        and path not in baseline_code
                        and path not in current_code
                        and not output_text.startswith("not a file:")
                    ):
                        baseline_code[_guard_text(path)] = _guard_text(output_text)
                elif tool_name == _WRITE_TOOL:
                    file_write_events += 1
                    entry = self._parse_write_result(output_text, arguments)
                    if entry is not None:
                        files[(entry["path"], entry["sha256"])] = entry
                        writes.append(
                            _WriteRecord(
                                sequence=len(writes) + 1,
                                event_index=event_index,
                                path=entry["path"],
                                byte_count=entry["bytes"],
                                sha256=entry["sha256"],
                                content=entry.pop("content", None),
                            )
                        )
                        if writes[-1].content is not None:
                            if writes[-1].path == _PROCESS_NOTES_PATH:
                                # Final-content wins; the process log is
                                # evidence, not candidate code, so it never
                                # enters code snapshots or the accepted diff.
                                process_notes = writes[-1].content
                            else:
                                current_code[writes[-1].path] = writes[-1].content
                elif tool_name == _APPEND_NOTE_TOOL:
                    # The append-only process log (2026-09-03): capture accepted
                    # entries in call order; rejections are excluded via the
                    # result's explicit is_error flag, never text sniffing.
                    note_content = arguments.get("content")
                    if isinstance(note_content, str) and payload.get("is_error") is not True:
                        note_entries.append(note_content.strip())
                elif tool_name == _BUILD_TOOL:
                    build = _parse_build_result(output_text)
                    build.attempt = len(builds) + 1
                    build.event_index = event_index
                    builds.append(build)
                elif tool_name in {_CORRECTNESS_TOOL, _PERFORMANCE_TOOL}:
                    observation = self._parse_candidate_observation(
                        output_text,
                        event_index=event_index,
                        sequence=len(candidate_observations) + 1,
                        expected_mode=(
                            "correctness" if tool_name == _CORRECTNESS_TOOL else "performance"
                        ),
                        code_snapshot=current_code,
                    )
                    if observation is not None:
                        candidate_observations.append(observation)
                elif tool_name == _SUBMIT_TOOL:
                    parsed = self._parse_json_object(output_text)
                    if parsed is not None and parsed.get("submitted") is True:
                        value = parsed.get("submission_sha256")
                        if isinstance(value, str):
                            submitted_sha256 = value

        instance = _guard_token(_derive_instance(context))
        budget_terminal_facts: dict[str, Any] | None = None
        if budget_terminal:
            budget_terminal_facts = self._budget_terminal_facts(
                candidate_observations,
                budget_wall_time_seconds=budget_wall_time_seconds,
            )
            if reflection is not None:
                # Single source of truth: the reflection assessment is
                # finalized from the same facts that decide the capsule's
                # confidence marker, so the two can never disagree.
                reflection["outcome_assessment"] = (
                    "budget_exhausted_self_verified"
                    if budget_terminal_facts["self_verified"]
                    else "budget_exhausted_unverified"
                )
        cases = sorted(outcome.per_case_results, key=lambda c: c.case_id)
        evidence_refs = sorted(outcome.raw_artifact_hashes)
        signature = _error_signature(builds)
        successful_exit_code = 0 if any(b.exit_code == 0 for b in builds) else None
        failure_evidence = (
            _guard_text(outcome.failure_evidence)[:_MAX_PAYLOAD_EVIDENCE_CHARS]
            if outcome.failure_evidence
            else None
        )
        files_written = [files[key] for key in sorted(files)][:_MAX_FILES_IN_PAYLOAD]
        code = self._code_payload(writes)
        if note_entries:
            # The append-only channel is the canonical process log for new
            # runs; the legacy full-file write capture stays for replaying
            # pre-2026-09-03 trajectories.
            process_notes = "\n\n".join(note_entries)
        modifications = self._modifications(writes)
        cann_apis = sorted(
            {
                api
                for write in writes
                if write.content is not None
                for api in _extract_cann_apis(write.content)
            }
        )
        compiler_errors = self._compiler_errors(builds)
        error_fix_links = self._error_fix_links(builds, writes, modifications)
        verifier = self._verifier(outcome, cases, failure_evidence)
        lessons = _extract_tagged_lessons(reflection)
        successful_experience = (
            None
            if reflection is None
            else {
                "source": "llm_reflection",
                "verified": outcome.failure_class is FailureClass.SUCCESS
                and outcome.task_status is TaskStatus.PASS,
                "summary": reflection["summary"],
                "what_worked": reflection["what_worked"],
                "reusable_strategy": reflection["reusable_strategy"],
            }
        )
        avoid = [] if reflection is None else list(reflection["avoid"])
        memory = self._memory_content(
            instance=instance,
            outcome=outcome,
            cases=cases,
            builds=builds,
            writes=writes,
            modifications=modifications,
            build_error_fix_links=error_fix_links,
            verifier=verifier,
            baseline_code=baseline_code,
            current_code=current_code,
            observations=candidate_observations,
            submitted_sha256=submitted_sha256,
            reflection=reflection,
            process_notes=process_notes,
        )
        if budget_terminal_facts is not None:
            last_check = budget_terminal_facts["last_passing_self_check"]
            memory["budget_terminal"] = budget_terminal_facts
            memory["evidence"]["final_evaluation"] = {
                "task_status": "not_evaluated",
                "failure_class": "budget_exhausted",
                "cases_passed": last_check["passed_cases"] if last_check else None,
                "cases_total": last_check["total_cases"] if last_check else None,
                "task_metrics": {},
                "failure_evidence": budget_terminal_facts["cause"],
            }

        capsule = {
            "schema": _CANN_SCHEMA,
            "episode_id": context.episode_id,
            "instance": instance,
            "operator": instance,
            "task_descriptor": context.query_text,
            "task_status": outcome.task_status.value,
            "failure_class": outcome.failure_class.value,
            "task_metrics": dict(outcome.task_metrics),
            "failure_evidence": failure_evidence,
            "case_count": len(cases),
            "per_case_truncated": len(cases) > _MAX_CASES_IN_PAYLOAD,
            "per_case": [
                {
                    "case_id": _guard_text(case.case_id),
                    "status": case.status.value,
                    "metrics": dict(case.metrics),
                    "diagnostics": _guard_json_value(dict(case.diagnostics)),
                }
                for case in cases[:_MAX_CASES_IN_PAYLOAD]
            ],
            "build": {
                "attempts": len(builds),
                "successful_exit_code": successful_exit_code,
                "error_signature": signature,
            },
            "process_notes": _bounded_tail(process_notes, _MAX_PROCESS_NOTES_CHARS),
            "file_write_events": file_write_events,
            "files_written": files_written,
            "code": code,
            "cann_apis": cann_apis,
            "compiler_errors": compiler_errors,
            "modifications": modifications,
            "verifier": verifier,
            "error_fix_links": error_fix_links,
            "reflection": (
                {"status": "not_run", "source": None}
                if reflection is None
                else {"status": "complete", **reflection}
            ),
            "lessons": lessons,
            "successful_experience": successful_experience,
            "avoid": avoid,
            "memory": memory,
            "evidence_refs": evidence_refs,
        }
        if budget_terminal_facts is not None:
            capsule["task_status"] = "not_evaluated"
            capsule["failure_class"] = "budget_exhausted"
            capsule["failure_evidence"] = budget_terminal_facts["cause"]
            capsule["verifier"] = memory["evidence"]["final_evaluation"]
            capsule["terminal"] = budget_terminal_facts
        _ensure_json_safe(capsule, "cann evidence capsule")
        payload_text = canonical_json(capsule)

        # Retrieval identity is exactly the Task descriptor on both sides
        # (2026-09-03 decision): the query and the memory embedding cover the
        # same pure operator information, and lessons live only in the
        # payload/renderable views. The v2 sentinel digest channel is closed.
        searchable_text = context.query_text
        renderable_text = self._renderable(
            context,
            instance,
            outcome,
            memory,
            budget_terminal=budget_terminal_facts,
            include_process_notes=render_process_notes,
        )
        # Fail-closed final scan: nothing forbidden may reach agent-visible views.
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
    def _parse_json_object(text: str) -> dict[str, Any] | None:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    @classmethod
    def _parse_candidate_observation(
        cls,
        text: str,
        *,
        event_index: int,
        sequence: int,
        expected_mode: str,
        code_snapshot: dict[str, str],
    ) -> _CandidateObservation | None:
        parsed = cls._parse_json_object(text)
        if parsed is None or parsed.get("mode") != expected_mode:
            return None
        submission_sha256 = parsed.get("submission_sha256")
        if not isinstance(submission_sha256, str):
            return None

        def integer(key: str) -> int:
            value = parsed.get(key, 0)
            return (
                int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0
            )

        def number(key: str) -> float | None:
            value = parsed.get(key)
            return (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else None
            )

        raw_cases = parsed.get("cases")
        cases = (
            tuple(
                _guard_json_value(case)
                for case in raw_cases[:_MAX_CASES_IN_PAYLOAD]
                if isinstance(case, dict)
            )
            if isinstance(raw_cases, list)
            else ()
        )
        termination = parsed.get("runtime_termination")
        return _CandidateObservation(
            sequence=sequence,
            event_index=event_index,
            mode=expected_mode,
            submission_sha256=submission_sha256,
            passed_cases=integer("passed_cases"),
            total_cases=integer("total_cases"),
            all_passed=parsed.get("all_passed") is True,
            infrastructure_error=parsed.get("infrastructure_error") is True,
            official_score=number("official_score"),
            avg_speedup=number("avg_speedup"),
            cases=cases,
            code_snapshot=dict(code_snapshot),
            runtime_termination=(
                _guard_json_value(termination) if isinstance(termination, dict) else None
            ),
        )

    @staticmethod
    def _candidate_labels(
        observations: Sequence[_CandidateObservation], submitted_sha256: str | None
    ) -> dict[str, str]:
        labels: dict[str, str] = {}
        for observation in observations:
            labels.setdefault(
                observation.submission_sha256,
                f"candidate_{len(labels) + 1}",
            )
        if submitted_sha256 is not None:
            labels.setdefault(submitted_sha256, f"candidate_{len(labels) + 1}")
        return labels

    @staticmethod
    def _case_evidence(row: dict[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
        metrics: dict[str, float] = {}
        diagnostics: dict[str, Any] = {}
        accuracy = row.get("accuracy")
        if isinstance(accuracy, dict):
            for key in ("mere", "mare", "max_abs_error"):
                value = accuracy.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metrics[key] = float(value)
            for source, target in (
                ("threshold", "accuracy_threshold"),
                ("mare_threshold", "mare_threshold"),
            ):
                value = accuracy.get(source)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    diagnostics[target] = float(value)
            accuracy_error = accuracy.get("error_msg")
            if isinstance(accuracy_error, str) and accuracy_error:
                diagnostics["error_message"] = _guard_text(accuracy_error)
        error = row.get("error")
        if isinstance(error, str) and error:
            diagnostics["error_message"] = _guard_text(error)
        message = str(diagnostics.get("error_message", "")).lower()
        if "timeout" in message or "timed out" in message or "超时" in message:
            diagnostics["failure_type"] = "timeout"
        elif metrics or "accuracy" in message or "mismatch" in message or "精度" in message:
            diagnostics["failure_type"] = "accuracy_mismatch"
        elif message:
            diagnostics["failure_type"] = "evaluator_failure"
        return metrics, diagnostics

    @classmethod
    def _failed_case_history(
        cls,
        observations: Sequence[_CandidateObservation],
        final_cases: Sequence[CaseResult],
        labels: dict[str, str],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for index, observation in enumerate(observations):
            if observation.infrastructure_error:
                continue
            for probe_case in observation.cases:
                if probe_case.get("status") == "success":
                    continue
                case_id = _guard_text(str(probe_case.get("case_id", "unknown")))
                metrics, diagnostics = cls._case_evidence(probe_case)
                resolved_by: str | None = None
                for later in observations[index + 1 :]:
                    if later.infrastructure_error:
                        continue
                    if any(
                        str(candidate.get("case_id")) == str(probe_case.get("case_id"))
                        and candidate.get("status") == "success"
                        for candidate in later.cases
                    ):
                        resolved_by = labels[later.submission_sha256]
                        break
                rows.append(
                    {
                        "candidate": labels[observation.submission_sha256],
                        "case_id": case_id,
                        "metrics": metrics,
                        "diagnostics": diagnostics,
                        "resolved_by": resolved_by,
                    }
                )
                if len(rows) >= _MAX_FAILED_CASE_DIAGNOSTICS:
                    return rows

        # Final evaluator failures may contain richer diagnostics than an
        # interactive probe. Preserve them even when no interactive result was
        # available; exact duplicate candidate/case rows are not fabricated.
        for final_case in final_cases:
            if final_case.status is not TaskStatus.FAIL:
                continue
            rows.append(
                {
                    "candidate": "final_evaluation",
                    "case_id": _guard_text(final_case.case_id),
                    "metrics": dict(final_case.metrics),
                    "diagnostics": _guard_json_value(dict(final_case.diagnostics)),
                    "resolved_by": None,
                }
            )
            if len(rows) >= _MAX_FAILED_CASE_DIAGNOSTICS:
                break
        return rows

    @staticmethod
    def _build_history(
        builds: Sequence[_BuildResult], writes: Sequence[_WriteRecord]
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        previous_event = -1
        for build in builds:
            changed = [
                write.sequence
                for write in writes
                if previous_event < write.event_index < build.event_index
            ]
            rows.append(
                {
                    "attempt": build.attempt,
                    "result": (
                        "passed"
                        if build.exit_code == 0 and not build.timed_out
                        else "timed_out"
                        if build.timed_out
                        else "failed"
                    ),
                    "errors": list(build.error_lines),
                    "change_write_sequences": changed,
                }
            )
            previous_event = build.event_index
        return rows

    @staticmethod
    def _candidate_history(
        observations: Sequence[_CandidateObservation], labels: dict[str, str]
    ) -> list[dict[str, Any]]:
        return [
            {
                "sequence": item.sequence,
                "candidate": labels[item.submission_sha256],
                "mode": item.mode,
                "passed_cases": item.passed_cases,
                "total_cases": item.total_cases,
                "all_passed": item.all_passed,
                "infrastructure_error": item.infrastructure_error,
                "official_score": item.official_score,
                "avg_speedup": item.avg_speedup,
            }
            for item in observations[:_MAX_CANDIDATE_OBSERVATIONS]
        ]

    @staticmethod
    def _selected_candidate(
        observations: Sequence[_CandidateObservation],
        submitted_sha256: str | None,
    ) -> tuple[str | None, str]:
        if submitted_sha256 is not None:
            return submitted_sha256, "active_submit"
        for observation in reversed(observations):
            termination = observation.runtime_termination
            if isinstance(termination, dict):
                best = termination.get("best_candidate_sha256")
                if isinstance(best, str):
                    return best, "runtime_convergence_restore"
        # Without an explicit submit/restore event, the authoritative evaluator
        # sees the final workspace. Do not relabel an earlier observed best as
        # the evaluated candidate merely because its score was higher.
        return None, "final_workspace"

    @staticmethod
    def _best_candidate(
        observations: Sequence[_CandidateObservation],
        labels: dict[str, str],
        selected_sha256: str | None,
        final_selection_reason: str,
    ) -> dict[str, Any]:
        performance_candidates = [
            item
            for item in observations
            if not item.infrastructure_error and item.all_passed and item.official_score is not None
        ]
        best: _CandidateObservation | None
        if performance_candidates:
            best = max(
                performance_candidates,
                key=lambda item: float(item.official_score or 0.0),
            )
            selection_basis = "best_observed_performance"
        else:
            correctness_candidates = [
                item for item in observations if not item.infrastructure_error
            ]
            best = max(
                correctness_candidates,
                key=lambda item: item.passed_cases,
                default=None,
            )
            selection_basis = "best_observed_correctness" if best is not None else "unavailable"
        best_sha256 = best.submission_sha256 if best is not None else None
        matching = [item for item in observations if item.submission_sha256 == best_sha256]
        best_passed_cases = max((item.passed_cases for item in matching), default=None)
        total = max((item.total_cases for item in matching), default=None)
        performance_observation = next(
            (
                item
                for item in reversed(matching)
                if item.official_score is not None and not item.infrastructure_error
            ),
            None,
        )
        return {
            "candidate": labels.get(best_sha256, "unavailable") if best_sha256 else "unavailable",
            "selection_basis": selection_basis,
            "passed_cases": best_passed_cases,
            "total_cases": total,
            "official_score": (
                performance_observation.official_score
                if performance_observation is not None
                else None
            ),
            "avg_speedup": (
                performance_observation.avg_speedup if performance_observation is not None else None
            ),
            "final_candidate": (
                labels.get(selected_sha256, "final_workspace")
                if selected_sha256 is not None
                else "final_workspace"
            ),
            "final_selection_reason": final_selection_reason,
            "selected_for_final_evaluation": (
                best_sha256 == selected_sha256 if selected_sha256 is not None else None
            ),
        }

    @staticmethod
    def _accepted_code_diff(
        *,
        baseline_code: dict[str, str],
        current_code: dict[str, str],
        written_paths: Sequence[str],
        observations: Sequence[_CandidateObservation],
        selected_sha256: str | None,
        labels: dict[str, str],
        verified: bool,
    ) -> dict[str, Any]:
        selected = next(
            (
                item.code_snapshot
                for item in reversed(observations)
                if item.submission_sha256 == selected_sha256
            ),
            current_code,
        )
        files: list[dict[str, Any]] = []
        unchanged_paths: set[str] = set()
        remaining = _MAX_RENDERABLE_CODE_CHARS
        for path in sorted(selected):
            if remaining <= 0:
                break
            diff, added, removed, truncated = _line_diff(
                baseline_code.get(path, ""), selected[path], path
            )
            if not diff:
                unchanged_paths.add(path)
                continue
            bounded, bounded_truncated = _bounded(diff, max(remaining, 0))
            remaining -= len(bounded)
            files.append(
                {
                    "path": path,
                    "diff": bounded,
                    "added_lines": added,
                    "removed_lines": removed,
                    "diff_truncated": truncated or bounded_truncated,
                }
            )
        represented = {str(item["path"]) for item in files}
        for path in sorted(set(written_paths) - represented - unchanged_paths):
            files.append(
                {
                    "path": path,
                    "diff": None,
                    "added_lines": 0,
                    "removed_lines": 0,
                    "diff_truncated": False,
                    "content_available": False,
                }
            )
        return {
            "candidate": (
                labels.get(selected_sha256, "final_workspace")
                if selected_sha256 is not None
                else "final_workspace"
            ),
            "verification": "verified" if verified else "unverified",
            "files": files,
        }

    @staticmethod
    def _validation_error_fix_history(
        observations: Sequence[_CandidateObservation],
        writes: Sequence[_WriteRecord],
        modifications: Sequence[dict[str, Any]],
        labels: dict[str, str],
    ) -> list[dict[str, Any]]:
        by_sequence = {int(item["write_sequence"]): item for item in modifications}
        rows: list[dict[str, Any]] = []
        for current, following in pairwise(observations):
            fixes = [
                write
                for write in writes
                if current.event_index < write.event_index < following.event_index
                and write.sequence in by_sequence
            ]
            if not fixes:
                continue
            failed_case_ids = [
                _guard_text(str(case.get("case_id", "unknown")))
                for case in current.cases
                if case.get("status") != "success"
            ]
            rows.append(
                {
                    "phase": current.mode,
                    "candidate": labels[current.submission_sha256],
                    "observation": {
                        "passed_cases": current.passed_cases,
                        "total_cases": current.total_cases,
                        "official_score": current.official_score,
                        "failed_cases": failed_case_ids,
                    },
                    "changes": [
                        {
                            "write_sequence": write.sequence,
                            "path": write.path,
                            "diff": by_sequence[write.sequence]["diff"],
                        }
                        for write in fixes
                    ],
                    "next_candidate": labels[following.submission_sha256],
                    "next_result": {
                        "mode": following.mode,
                        "passed_cases": following.passed_cases,
                        "total_cases": following.total_cases,
                        "official_score": following.official_score,
                    },
                    "association": "temporal_not_causal",
                }
            )
        return rows

    @classmethod
    def _memory_content(
        cls,
        *,
        instance: str,
        outcome: OutcomeObservation,
        cases: Sequence[CaseResult],
        builds: Sequence[_BuildResult],
        writes: Sequence[_WriteRecord],
        modifications: Sequence[dict[str, Any]],
        build_error_fix_links: Sequence[dict[str, Any]],
        verifier: dict[str, Any],
        baseline_code: dict[str, str],
        current_code: dict[str, str],
        observations: Sequence[_CandidateObservation],
        submitted_sha256: str | None,
        reflection: dict[str, Any] | None,
        process_notes: str | None,
    ) -> dict[str, Any]:
        labels = cls._candidate_labels(observations, submitted_sha256)
        selected_sha256, selection_reason = cls._selected_candidate(observations, submitted_sha256)
        failed_cases = cls._failed_case_history(observations, cases, labels)
        validation_history = cls._validation_error_fix_history(
            observations, writes, modifications, labels
        )
        build_history = [
            {
                "phase": "build",
                "candidate": None,
                "observation": {
                    "attempt": link["failed_build_attempt"],
                    "errors": list(link["errors"]),
                },
                "changes": list(link["fixes"]),
                "next_candidate": None,
                "next_result": {
                    "attempt": link["next_build_attempt"],
                    "succeeded": link["next_build_succeeded"],
                },
                "association": link["association"],
            }
            for link in build_error_fix_links
        ]
        applicability = [f"operator:{instance}"]
        for row in failed_cases:
            diagnostics = row["diagnostics"]
            dtype = diagnostics.get("dtype") if isinstance(diagnostics, dict) else None
            if isinstance(dtype, str):
                token = f"dtype:{dtype}"
                if token not in applicability:
                    applicability.append(token)
            shape = diagnostics.get("shape") if isinstance(diagnostics, dict) else None
            if isinstance(shape, list):
                token = "shape:" + "x".join(str(item) for item in shape)
                if token not in applicability:
                    applicability.append(token)

        if reflection is None:
            reflection_memory: dict[str, Any] = {
                "status": "not_run",
                "summary": None,
                "applicability": applicability,
                "what_worked": [],
                "what_failed": [],
                "root_causes": [],
                "reusable_strategy": [],
                "next_attempt": [],
            }
        else:
            what_failed = list(reflection["what_failed"])
            what_failed.extend(
                f"Avoid: {item}"
                for item in reflection["avoid"]
                if f"Avoid: {item}" not in what_failed
            )
            reflection_memory = {
                "status": "complete",
                "summary": reflection["summary"],
                "applicability": applicability,
                "what_worked": list(reflection["what_worked"]),
                "what_failed": what_failed,
                "root_causes": list(reflection["root_causes"]),
                "reusable_strategy": list(reflection["reusable_strategy"]),
                "next_attempt": list(reflection["next_attempt"]),
            }

        return {
            "evidence": {
                "accepted_code_diff": cls._accepted_code_diff(
                    baseline_code=baseline_code,
                    current_code=current_code,
                    written_paths=[
                        write.path for write in writes if write.path != _PROCESS_NOTES_PATH
                    ],
                    observations=observations,
                    selected_sha256=selected_sha256,
                    labels=labels,
                    verified=(
                        outcome.failure_class is FailureClass.SUCCESS
                        and outcome.task_status is TaskStatus.PASS
                    ),
                ),
                "failed_cases": failed_cases,
                "build_history": cls._build_history(builds, writes),
                "candidate_history": cls._candidate_history(observations, labels),
                "error_to_fix_history": [*build_history, *validation_history],
                "process_notes": _bounded_tail(process_notes, _MAX_PROCESS_NOTES_CHARS),
                "final_evaluation": {
                    "task_status": verifier["task_status"],
                    "failure_class": verifier["failure_class"],
                    "cases_passed": verifier["cases_passed"],
                    "cases_total": verifier["cases_total"],
                    "task_metrics": dict(verifier["task_metrics"]),
                    "failure_evidence": verifier["failure_evidence"],
                },
                "best_candidate": cls._best_candidate(
                    observations,
                    labels,
                    selected_sha256,
                    selection_reason,
                ),
            },
            "reflection": reflection_memory,
        }

    @staticmethod
    def _parse_write_result(output_text: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        """Extract a successful write plus agent-authored content when present."""
        try:
            parsed = json.loads(output_text)
        except json.JSONDecodeError:
            return None  # failed write: no file was written
        if not isinstance(parsed, dict):
            return None
        path = parsed.get("path")
        byte_count = parsed.get("bytes")
        sha256 = parsed.get("sha256")
        if not isinstance(path, str) or not isinstance(sha256, str):
            return None
        if not isinstance(byte_count, int) or isinstance(byte_count, bool):
            return None
        guarded_path = _guard_text(path)
        content = arguments.get("content")
        request_path = arguments.get("path")
        if content is not None and not isinstance(content, str):
            raise FormingError("write_text_file content is not a string")
        if request_path is not None and not isinstance(request_path, str):
            raise FormingError("write_text_file path is not a string")
        if isinstance(request_path, str) and request_path != path:
            raise FormingError("write_text_file request/result path mismatch")
        if isinstance(content, str):
            encoded = content.encode("utf-8")
            if len(encoded) != byte_count or hashlib.sha256(encoded).hexdigest() != sha256:
                raise FormingError("write_text_file request/result content mismatch")
            content = _guard_text(content)
        return {
            "path": guarded_path,
            "bytes": byte_count,
            "sha256": sha256,
            "content": content,
        }

    @staticmethod
    def _code_payload(writes: Sequence[_WriteRecord]) -> dict[str, Any]:
        latest: dict[str, _WriteRecord] = {}
        for write in writes:
            latest[write.path] = write
        final_files: list[dict[str, Any]] = []
        remaining = _MAX_CODE_CHARS_TOTAL
        omitted_files = 0
        for path in sorted(latest):
            if len(final_files) >= _MAX_CODE_FILES:
                omitted_files += 1
                continue
            write = latest[path]
            if write.content is None:
                final_files.append(
                    {
                        "path": path,
                        "language": _language_for_path(path),
                        "content": None,
                        "content_truncated": False,
                        "bytes": write.byte_count,
                        "sha256": write.sha256,
                    }
                )
                continue
            allowance = min(_MAX_CODE_CHARS_PER_FILE, max(remaining, 0))
            content, truncated = _bounded(write.content, allowance)
            remaining -= len(content)
            final_files.append(
                {
                    "path": path,
                    "language": _language_for_path(path),
                    "content": content,
                    "content_truncated": truncated,
                    "bytes": write.byte_count,
                    "sha256": write.sha256,
                }
            )
        return {
            "final_files": final_files,
            "final_file_count": len(latest),
            "omitted_file_count": omitted_files,
            "write_count": len(writes),
        }

    @staticmethod
    def _modifications(writes: Sequence[_WriteRecord]) -> list[dict[str, Any]]:
        previous: dict[str, str] = {}
        modifications: list[dict[str, Any]] = []
        for write in writes[:_MAX_MODIFICATIONS]:
            before = previous.get(write.path)
            content_available = write.content is not None
            if before is None:
                change_type = "create" if content_available else "unknown"
                diff = ""
                added = len(write.content.splitlines()) if write.content is not None else 0
                removed = 0
                diff_truncated = False
                before_apis: set[str] = set()
            elif write.content is None:
                change_type = "unknown"
                diff = ""
                added = 0
                removed = 0
                diff_truncated = False
                before_apis = set(_extract_cann_apis(before))
            else:
                change_type = "update"
                diff, added, removed, diff_truncated = _line_diff(before, write.content, write.path)
                before_apis = set(_extract_cann_apis(before))
            after_apis = set(_extract_cann_apis(write.content or ""))
            modifications.append(
                {
                    "write_sequence": write.sequence,
                    "path": write.path,
                    "change_type": change_type,
                    "bytes": write.byte_count,
                    "sha256": write.sha256,
                    "content_available": content_available,
                    "added_lines": added,
                    "removed_lines": removed,
                    "diff": diff,
                    "diff_truncated": diff_truncated,
                    "cann_apis_added": sorted(after_apis - before_apis),
                    "cann_apis_removed": sorted(before_apis - after_apis),
                }
            )
            if write.content is not None:
                previous[write.path] = write.content
        return modifications

    @staticmethod
    def _compiler_errors(builds: Sequence[_BuildResult]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for build in builds:
            if build.exit_code in (None, 0) and not build.timed_out:
                continue
            rows.append(
                {
                    "build_attempt": build.attempt,
                    "exit_code": build.exit_code,
                    "timed_out": build.timed_out,
                    "error_signature": _error_signature([build]),
                    "errors": list(build.error_lines),
                    "issue_tokens": sorted({_issue_token(line) for line in build.error_lines}),
                }
            )
        return rows

    @staticmethod
    def _error_fix_links(
        builds: Sequence[_BuildResult],
        writes: Sequence[_WriteRecord],
        modifications: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        by_sequence = {int(item["write_sequence"]): item for item in modifications}
        links: list[dict[str, Any]] = []
        for index, build in enumerate(builds):
            if build.exit_code in (None, 0) and not build.timed_out:
                continue
            next_build = builds[index + 1] if index + 1 < len(builds) else None
            end = next_build.event_index if next_build is not None else 1 << 60
            fixes = [
                write
                for write in writes
                if build.event_index < write.event_index < end and write.sequence in by_sequence
            ]
            links.append(
                {
                    "failed_build_attempt": build.attempt,
                    "error_signature": _error_signature([build]),
                    "errors": list(build.error_lines),
                    "fix_write_sequences": [write.sequence for write in fixes],
                    "fix_paths": sorted({write.path for write in fixes}),
                    "fixes": [
                        {
                            "write_sequence": write.sequence,
                            "path": write.path,
                            "diff": by_sequence[write.sequence]["diff"],
                            "added_lines": by_sequence[write.sequence]["added_lines"],
                            "removed_lines": by_sequence[write.sequence]["removed_lines"],
                        }
                        for write in fixes
                    ],
                    "next_build_attempt": next_build.attempt if next_build is not None else None,
                    "next_build_succeeded": (
                        next_build.exit_code == 0 and not next_build.timed_out
                        if next_build is not None
                        else None
                    ),
                    "association": "temporal_not_causal",
                }
            )
        return links

    @staticmethod
    def _budget_terminal_facts(
        observations: Sequence[_CandidateObservation],
        *,
        budget_wall_time_seconds: float | None,
    ) -> dict[str, Any]:
        """Deterministic cause statement for a budget-exhausted episode.

        ``confidence`` separates episodes whose preserved kernel carries at
        least one passing interactive correctness run (``self_verified``)
        from those that never passed in-session (``unverified``).
        """
        passing_correctness = [
            obs
            for obs in observations
            if obs.mode == "correctness" and obs.all_passed and not obs.infrastructure_error
        ]
        performances = [
            obs
            for obs in observations
            if obs.mode == "performance"
            and not obs.infrastructure_error
            and obs.official_score is not None
        ]
        last_corr = passing_correctness[-1] if passing_correctness else None
        last_perf = performances[-1] if performances else None
        self_verified = last_corr is not None
        if last_corr is not None and last_perf is not None:
            cause = (
                "agent-time budget exhausted while the submission was in a "
                "PASSING self-verified state (last run_correctness: "
                f"{last_corr.passed_cases}/{last_corr.total_cases} all_passed; last "
                f"run_performance: score={last_perf.official_score}, "
                f"speedup={last_perf.avg_speedup}). No official terminal evaluation "
                "ran. Re-verify the preserved kernel first to bank a proven candidate; "
                "further optimization is allowed only with a concrete verifiable "
                "hypothesis, re-verification after each edit, and a restorable passing "
                "submission."
            )
        elif last_corr is not None:
            cause = (
                "agent-time budget exhausted after passing self-checks but before "
                f"a performance run (last run_correctness: {last_corr.passed_cases}/"
                f"{last_corr.total_cases} all_passed). No official terminal "
                "evaluation ran. Re-verify the preserved kernel first to bank a "
                "proven candidate, then measure performance before any further edit."
            )
        else:
            cause = (
                "agent-time budget exhausted before any passing self-check; "
                "per-attempt failure evidence is preserved below."
            )
        return {
            "kind": "budget_exhausted",
            "confidence": (
                "budget_terminal/self_verified" if self_verified else "budget_terminal/unverified"
            ),
            "self_verified": self_verified,
            "cause": cause,
            "wall_time_seconds": (
                round(budget_wall_time_seconds, 1) if budget_wall_time_seconds is not None else None
            ),
            "passing_self_checks": len(passing_correctness),
            "evaluation_calls": len(observations),
            "last_passing_self_check": (
                {
                    "submission_sha256": last_corr.submission_sha256,
                    "passed_cases": last_corr.passed_cases,
                    "total_cases": last_corr.total_cases,
                }
                if last_corr is not None
                else None
            ),
            "last_performance": (
                {
                    "submission_sha256": last_perf.submission_sha256,
                    "official_score": last_perf.official_score,
                    "avg_speedup": last_perf.avg_speedup,
                }
                if last_perf is not None
                else None
            ),
        }

    @staticmethod
    def _verifier(
        outcome: OutcomeObservation,
        cases: Sequence[CaseResult],
        failure_evidence: str | None,
    ) -> dict[str, Any]:
        passed, total = _scored_case_counts(outcome, cases)
        return {
            "task_status": outcome.task_status.value,
            "failure_class": outcome.failure_class.value,
            "cases_passed": passed,
            "cases_total": total,
            "case_execution_observed": len(cases) > 0,
            "task_metrics": dict(outcome.task_metrics),
            "failure_evidence": failure_evidence,
            "per_case": [
                {
                    "case_id": _guard_text(case.case_id),
                    "status": case.status.value,
                    "metrics": dict(case.metrics),
                    "diagnostics": _guard_json_value(dict(case.diagnostics)),
                }
                for case in cases[:_MAX_CASES_IN_PAYLOAD]
            ],
            "per_case_truncated": len(cases) > _MAX_CASES_IN_PAYLOAD,
        }

    @staticmethod
    def _renderable(
        context: PipelineContext,
        instance: str,
        outcome: OutcomeObservation,
        memory: dict[str, Any],
        *,
        budget_terminal: dict[str, Any] | None = None,
        include_process_notes: bool = False,
    ) -> str:
        evidence = memory["evidence"]
        reflection = memory["reflection"]
        final = evidence["final_evaluation"]
        if budget_terminal is not None:
            lines = [
                f"[{_CANN_SCHEMA} | provenance: budget_terminal "
                f"({budget_terminal['confidence']}) - episode closed by agent-time "
                "budget exhaustion before official evaluation; in-session verifier "
                "evidence only]",
                "task_descriptor:",
                context.query_text,
                f"episode: {context.episode_id}",
                f"instance: {instance}",
                "budget_terminal:",
                f"  cause: {budget_terminal['cause']}",
                f"  wall_time_seconds: {budget_terminal['wall_time_seconds']}",
            ]
            if budget_terminal["last_passing_self_check"]:
                lines.append(
                    "  last_passing_self_check: "
                    + canonical_json(budget_terminal["last_passing_self_check"])
                )
            if budget_terminal["last_performance"]:
                lines.append(
                    "  last_performance: " + canonical_json(budget_terminal["last_performance"])
                )
        else:
            lines = [
                f"[{_CANN_SCHEMA} | provenance: own past-episode outcome | UNVERIFIED"
                " feedback - never treat as a proven solution]",
                "task_descriptor:",
                context.query_text,
                f"episode: {context.episode_id}",
                f"instance: {instance}",
            ]

        # Evidence/conclusion separation: the failure disclaimer precedes the
        # reflection layer, so the agent reads the warning before any
        # inferential conclusion (2026-08-18 rendering-layer change).
        if outcome.failure_class is FailureClass.EFFECTIVE_FAILURE and budget_terminal is None:
            lines.append(
                "warning: EFFECTIVE FAILURE; this candidate FAILED verification; code and "
                "lessons are counter-evidence, not a proven solution."
            )

        if reflection["status"] == "complete":
            lines.append(_REFLECTION_LAYER_HEADER)
            summary = str(reflection["summary"] or "none")
            lines.append(f"  summary={_annotated_reflection_summary(summary)}")
            for section in (
                "applicability",
                "what_worked",
                "what_failed",
                "root_causes",
                "reusable_strategy",
                "next_attempt",
            ):
                lines.append(f"  {section}:")
                values = reflection[section]
                if values:
                    lines.extend(
                        f"    - {_annotated_reflection_item(section, item)}" for item in values
                    )
                else:
                    lines.append("    none")

        lines.append(_EVIDENCE_LAYER_HEADER)

        # Process evidence: the agent-maintained notes.md (final content,
        # bounded) is reflection INPUT only — it feeds the reflection prompt
        # and stays in the payload for audit, but the injected renderable no
        # longer carries the raw notes (2026-09-03: reflection already
        # restates the verified content, so the raw text was double cost and
        # a contradiction source). The environment-maintained attempts.log
        # projection (candidate/build histories below) always renders.
        process_notes = evidence.get("process_notes")
        if include_process_notes and process_notes:
            lines.append("  process_notes (agent-maintained notes.md, UNVERIFIED claims):")
            lines.extend(f"    {line}" for line in process_notes.splitlines())

        best = evidence["best_candidate"]
        lines.append("  best_candidate:")
        lines.append("    " + canonical_json(best))

        accepted = evidence["accepted_code_diff"]
        lines.append("  accepted_code_diff:")
        lines.append(
            f"    candidate={accepted['candidate']} verification={accepted['verification']}"
        )
        if accepted["files"]:
            for file in accepted["files"]:
                if file["diff"] is None:
                    lines.append(f"    --- {file['path']} content unavailable ---")
                    continue
                lines.append(
                    f"    --- {file['path']} +{file['added_lines']}/-{file['removed_lines']} ---"
                )
                lines.append(str(file["diff"]))
        else:
            lines.append("    none")

        lines.extend(
            (
                "  final_evaluation:",
                f"    task_status={final['task_status']}",
                f"    failure_class={final['failure_class']}",
                f"    cases_passed={final['cases_passed']}/{final['cases_total']}",
                "    task_metrics=" + canonical_json(final["task_metrics"]),
                "    failure_evidence=" + str(final["failure_evidence"] or "none"),
            )
        )

        lines.append("  failed_cases:")
        if evidence["failed_cases"]:
            lines.extend("    - " + canonical_json(row) for row in evidence["failed_cases"])
        else:
            lines.append("    none")

        lines.append("  candidate_history:")
        if evidence["candidate_history"]:
            lines.extend("    - " + canonical_json(row) for row in evidence["candidate_history"])
        else:
            lines.append("    none")

        lines.append("  build_history:")
        if evidence["build_history"]:
            lines.extend("    - " + canonical_json(row) for row in evidence["build_history"])
        else:
            lines.append("    none")

        return _guard_text("\n".join(lines))
