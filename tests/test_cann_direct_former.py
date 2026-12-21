"""Direct-inference CANN capsule Former: extraction, capsule, injection view."""

from __future__ import annotations

import base64
import json

import pytest

from conftest import DictTextSource, fake_hash, make_context
from memrl.contracts.memory import (
    MemoryReflectionResult,
    MemorySelection,
    MemoryView,
    PipelineContext,
    ReflectiveFormer,
)
from memrl.contracts.runtime import (
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    RuntimeEvent,
    RuntimeEventKind,
)
from memrl.domain.memory import MemoryEntry, MemoryId, MemoryKind, MemoryProvenance
from memrl.domain.outcome import (
    CaseResult,
    FailureClass,
    OutcomeObservation,
    OutcomeRef,
    TaskStatus,
)
from memrl.memory.cann_direct_former import CANNDirectFormer
from memrl.memory.errors import FormingError
from memrl.memory.injector import FixedTemplateInjector

MODEL = "glm-5.3-flash"
DESCRIPTOR = (
    "CANN Bench operator: gelu\n"
    "Signature: gelu(Tensor x) -> Tensor y\n"
    "Semantics: y = 0.5 * x * (1 + erf(x / sqrt(2)))"
)
TASK_PROMPT = "Implement the CANN Bench `l1__gelu` operator.\nTask files and scaffold follow..."
INJECTED_MEMORY = "Prior experience:\nRelevant past experience:\n\n[memory 1]\nold capsule"
THINKING = (
    "Reading the proto: gelu needs erf. The Erf intrinsic should give us "
    "reference precision for free, so I will call it directly. "
    "Tiling: 128 elements per block with 4096 bytes reserved."
)
FINAL_ANSWER = (
    '### FILE: gelu_custom.cpp\n```cpp\n#include "kernel_tensor.h"\n'
    "// gelu implementation with AscendC::Erf\n```\n"
    "### FILE: gelu_custom_tiling.h\n```cpp\n// tiling 128\n```"
)
REFUSED_SUMMARY_SENTENCE = "the erf path is unsolvable at float32 tolerance"


def _request_body(*, system: str | None = None, model: str = MODEL) -> dict[str, object]:
    messages: list[dict[str, str]] = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": TASK_PROMPT})
    return {"model": model, "messages": messages, "stream": True}


def _raw_request(body: dict[str, object], *, attempt: int = 1) -> RuntimeEvent:
    payload = ProviderRawRequestPayload(
        request_id="ep-1:model:turn:1",
        attempt=attempt,
        call_kind="agent",
        body_base64=base64.b64encode(json.dumps(body).encode("utf-8")).decode("ascii"),
    )
    return RuntimeEvent(
        kind=RuntimeEventKind.PROVIDER_RAW_REQUEST, payload=payload.model_dump(mode="json")
    )


def _sse_chunk(document: dict[str, object]) -> bytes:
    return f"data: {json.dumps(document)}\n\n".encode()


def _direct_sse_bytes(
    *,
    reasoning: str = THINKING,
    content: str = FINAL_ANSWER,
    reasoning_tokens: int = 74331,
) -> bytes:
    reasoning_mid = len(reasoning) // 2
    content_mid = len(content) // 2
    parts = [
        _sse_chunk({"model": MODEL}),
        _sse_chunk(
            {"choices": [{"index": 0, "delta": {"reasoning_content": reasoning[:reasoning_mid]}}]}
        ),
        _sse_chunk(
            {"choices": [{"index": 0, "delta": {"reasoning_content": reasoning[reasoning_mid:]}}]}
        ),
        _sse_chunk({"choices": [{"index": 0, "delta": {"content": content[:content_mid]}}]}),
        _sse_chunk({"choices": [{"index": 0, "delta": {"content": content[content_mid:]}}]}),
        _sse_chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        _sse_chunk(
            {
                "usage": {
                    "prompt_tokens": 41802,
                    "completion_tokens": 80612,
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                }
            }
        ),
        b"data: [DONE]\n\n",
    ]
    return b"".join(parts)


def _raw_response(chunk: bytes, *, attempt: int = 1, final: bool = False) -> RuntimeEvent:
    payload = ProviderRawResponsePayload(
        request_id="ep-1:model:turn:1",
        attempt=attempt,
        body_base64=base64.b64encode(chunk).decode("ascii"),
        status=200,
        final=final,
    )
    return RuntimeEvent(
        kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE, payload=payload.model_dump(mode="json")
    )


def _split_stream(raw: bytes, parts: int = 3) -> list[RuntimeEvent]:
    size = max(1, len(raw) // parts)
    events: list[RuntimeEvent] = []
    chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
    for index, chunk in enumerate(chunks):
        events.append(_raw_response(chunk, final=index == len(chunks) - 1))
    return events


def _trajectory(*, system: str | None = None, thinking: str = THINKING) -> list[RuntimeEvent]:
    raw = _direct_sse_bytes(reasoning=thinking)
    events = [_raw_request(_request_body(system=system))]
    events.append(RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": 1}))
    events.extend(_split_stream(raw))
    events.append(
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={"message": {"role": "assistant", "content": FINAL_ANSWER}},
        )
    )
    events.append(RuntimeEvent(kind=RuntimeEventKind.USAGE, payload={}))
    return events


def _outcome(
    *,
    failure_class: FailureClass = FailureClass.EFFECTIVE_FAILURE,
    task_status: TaskStatus = TaskStatus.PARTIAL,
    failure_evidence: str | None = "float32 MARE exceeded on case-b",
) -> OutcomeObservation:
    return OutcomeObservation(
        outcome_ref=OutcomeRef(fake_hash("direct-outcome")),
        episode_id="ep-1",
        task_status=task_status,
        failure_class=failure_class,
        per_case_results=[
            CaseResult(
                case_id="case-b",
                status=TaskStatus.FAIL,
                metrics={"mare": 3.2e-4},
                diagnostics={"dtype": "float32", "tolerance": 1e-3},
                raw_artifact_hash=fake_hash("case-b"),
            ),
            CaseResult(
                case_id="case-a",
                status=TaskStatus.PASS,
                metrics={"mare": 2.1e-6},
                raw_artifact_hash=fake_hash("case-a"),
            ),
        ],
        task_metrics={"total_cases": 2.0, "passed_cases": 1.0},
        raw_artifact_hashes=[fake_hash("raw-b"), fake_hash("raw-a")],
        failure_evidence=failure_evidence,
    )


def _context() -> PipelineContext:
    return make_context(query_text=DESCRIPTOR, episode_id="ep-1")


def _reflection_result(text: str) -> MemoryReflectionResult:
    return MemoryReflectionResult(
        final_text=text,
        runtime_plugin_id="single_turn_model_agent_runtime_v1",
        runtime_plugin_version="0.1.0",
        assembled_request_artifact=fake_hash("asm"),
        raw_request_artifacts=[fake_hash("rr")],
        raw_response_artifacts=[fake_hash("rs")],
        result_artifact=fake_hash("res"),
    )


def _reflection_text(
    *,
    quote: str = "The Erf intrinsic should give us reference precision for free",
    decision_block: str | None = None,
) -> str:
    if decision_block is None:
        decision_block = (
            "Decision Review\n"
            "- Decision: use AscendC::Erf intrinsic directly\n"
            f'  Quote: "{quote}"\n'
            "  Verifier verdict: refuted (case-b mare=3.2e-4 > 1e-3)\n"
            "- Decision: second decision with a fabricated anchor\n"
            '  Quote: "this exact sentence was never thought"\n'
            "  Verifier verdict: untested\n"
        )
    return (
        "Summary\nerf intrinsic insufficient; direct one-shot 1/2 with float32 MARE failure.\n\n"
        "What Worked\n- [L3|verified] full submission written in one shot\n\n"
        + decision_block
        + "\nWhat Failed\n- [L1|refuted] AscendC::Erf intrinsic for float32 MARE\n\n"
        "Root Causes\n- the intrinsic is a lower-precision internal approximation\n\n"
        "Error/Fix Lessons\n- Error -> change -> observed result -> lesson.\n\n"
        "Reusable Strategy\n- treat injected refuted lessons as binding\n\n"
        "Avoid\n- hardware Reciprocal for the 1/sqrt(2) scaling\n\n"
        "Next Attempt\n1. apply the A&S 7.1.26 + Laplace structure first\n"
    )


# -- trajectory extraction ----------------------------------------------------


def test_former_satisfies_reflective_contract() -> None:
    assert isinstance(CANNDirectFormer(), ReflectiveFormer)


def test_form_builds_deterministic_six_part_capsule() -> None:
    drafts = CANNDirectFormer().form(_trajectory(), _outcome(), _context())
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.kind == MemoryKind.EPISODE.value
    assert draft.namespace == "run-1"
    assert draft.searchable_text == DESCRIPTOR
    capsule = json.loads(draft.payload_text)
    assert capsule["schema"] == "cann_evidence_capsule/v2"
    assert capsule["source_arm"] == "direct"
    assert capsule["instance"] == "gelu"
    assert capsule["task_descriptor"] == DESCRIPTOR
    assert capsule["per_case"][0]["case_id"] == "case-b"
    assert capsule["per_case"][0]["diagnostics"]["dtype"] == "float32"
    assert capsule["verifier"]["cases_passed"] == 1
    assert capsule["verifier"]["cases_total"] == 2
    assert capsule["reflection"] == {"status": "not_run", "source": None}
    direct = capsule["direct"]
    assert direct["turns"] == 1
    assert direct["finish_reason"] == "stop"
    assert direct["input_tokens"] == 41802
    assert direct["output_tokens"] == 80612
    assert direct["reasoning_tokens"] == 74331
    assert direct["thinking_chars"] == len(THINKING)
    assert direct["injected_memory"] is False
    assert "gelu implementation" in direct["final_answer"]


def test_renderable_deterministic_layers_and_warning() -> None:
    draft = CANNDirectFormer().form(_trajectory(), _outcome(), _context())[0]
    text = draft.renderable_text
    assert text.startswith("[cann_evidence_capsule/v2 | provenance: direct arm")
    assert "source_arm: direct" in text
    assert "warning: EFFECTIVE FAILURE" in text
    assert "reflection: [not_run" in text
    assert "evidence: [MEASURED FACTS" in text
    assert "cases_passed=1/2" in text
    assert '"case_id":"case-b"' in text
    assert '"dtype":"float32"' in text
    assert "gelu implementation" in text  # bounded submitted answer renders
    assert "reasoning_tokens=74331" in text
    assert "injected_memory=no" in text


def test_renderable_success_has_no_warning() -> None:
    outcome = _outcome(
        failure_class=FailureClass.SUCCESS, task_status=TaskStatus.PASS, failure_evidence=None
    )
    draft = CANNDirectFormer().form(_trajectory(), outcome, _context())[0]
    assert "warning: EFFECTIVE FAILURE" not in draft.renderable_text


def test_reflection_prompt_carries_lossless_pillars() -> None:
    former = CANNDirectFormer()
    prompt = former.reflection_prompt(_trajectory(system=INJECTED_MEMORY), _outcome(), _context())
    user = prompt.user_prompt
    assert "[injected past experience visible at generation time]" in user
    assert INJECTED_MEMORY in user
    assert TASK_PROMPT in user
    assert THINKING in user  # reassembled across chunk boundaries
    assert FINAL_ANSWER in user
    assert "cases_passed=1/2" in user
    assert "case-b" in user
    assert "[thinking stream - your own reasoning]" in user
    assert "[verifier - final evaluation and per-case verdicts, authoritative]" in user
    assert "direct-inference CANN coding setup" in prompt.system_prompt
    bare = former.reflection_prompt(_trajectory(), _outcome(), _context()).user_prompt
    assert "[injected past experience" not in bare


def test_retry_attempts_last_parseable_wins() -> None:
    events = [
        _raw_request(_request_body()),
        RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": 1}),
        _raw_response(b"HTTP garbage", attempt=1),
        _raw_response(b"HTTP garbage", attempt=1, final=True),
    ]
    raw = _direct_sse_bytes()
    size = max(1, len(raw) // 3)
    chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
    for index, chunk in enumerate(chunks):
        events.append(_raw_response(chunk, attempt=2, final=index == len(chunks) - 1))
    drafts = CANNDirectFormer().form(events, _outcome(), _context())
    capsule = json.loads(drafts[0].payload_text)
    assert capsule["direct"]["stream_attempts"] == 2
    assert capsule["direct"]["finish_reason"] == "stop"
    assert capsule["direct"]["reasoning_tokens"] == 74331


def test_non_sse_single_json_fallback() -> None:
    completion = {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": FINAL_ANSWER,
                    "reasoning_content": THINKING,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }
    events = [
        _raw_request(_request_body()),
        _raw_response(json.dumps(completion).encode("utf-8"), final=True),
    ]
    drafts = CANNDirectFormer().form(events, _outcome(), _context())
    capsule = json.loads(drafts[0].payload_text)
    assert capsule["direct"]["thinking_chars"] == len(THINKING)
    assert capsule["direct"]["input_tokens"] == 10
    assert capsule["direct"]["reasoning_tokens"] is None


@pytest.mark.parametrize(
    "events",
    [
        # no raw response at all
        [_raw_request(_request_body())],
        # response present but no parseable exchange
        [
            _raw_request(_request_body()),
            _raw_response(b"not sse and not json", final=True),
        ],
    ],
)
def test_fail_closed_on_missing_or_malformed_exchange(
    events: list[RuntimeEvent],
) -> None:
    with pytest.raises(FormingError):
        CANNDirectFormer().form(events, _outcome(), _context())


def test_fail_closed_on_request_without_user_message() -> None:
    body = {"model": MODEL, "messages": [{"role": "system", "content": "x"}]}
    events = [_raw_request(body), _raw_response(_direct_sse_bytes(), final=True)]
    with pytest.raises(FormingError):
        CANNDirectFormer().form(events, _outcome(), _context())


# -- reflection path -----------------------------------------------------------


def test_decision_review_quotes_verified_fail_closed() -> None:
    former = CANNDirectFormer()
    drafts = former.form_reflected(
        _trajectory(), _outcome(), _context(), _reflection_result(_reflection_text())
    )
    capsule = json.loads(drafts[0].payload_text)
    direct = capsule["direct"]
    assert direct["decision_points_dropped"] == 1
    (point,) = direct["decision_points"]
    assert point["decision"].startswith("use AscendC::Erf")
    assert point["verdict"] == "refuted"
    assert "case-b" in point["evidence"]
    assert point["quote"] in THINKING
    text = drafts[0].renderable_text
    assert "decision_review:" in text
    assert "verdict: refuted" in text
    assert "never thought" not in text  # fabricated anchor never renders
    assert "reflection: [UNVERIFIED HYPOTHESIS" in text
    assert "summary=erf intrinsic insufficient" in text
    assert "Avoid: hardware Reciprocal" in text  # avoid folded into what_failed
    assert "[L1|refuted] AscendC::Erf intrinsic" in text  # tags stay verbatim


def test_lesson_tags_extracted_to_payload() -> None:
    drafts = CANNDirectFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection_result(_reflection_text())
    )
    capsule = json.loads(drafts[0].payload_text)
    classes = {(lesson["class"], lesson["state"]) for lesson in capsule["lessons"]}
    assert ("L3", "verified") in classes
    assert ("L1", "refuted") in classes


def test_unsolvable_downgrade_and_hypothesis_prefix() -> None:
    text = _reflection_text().replace(
        "direct one-shot 1/2 with float32 MARE failure.",
        f"direct one-shot 1/2; {REFUSED_SUMMARY_SENTENCE}.",
    )
    drafts = CANNDirectFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection_result(text)
    )
    rendered = drafts[0].renderable_text
    assert "downgraded definitive unsolvability verdict" in rendered
    assert "[unverified-hypothesis] the intrinsic is a lower-precision" in rendered
    assert "[unverified-hypothesis] treat injected refuted lessons" in rendered


def test_thinking_truncation_head_tail_and_middle_quote_dropped() -> None:
    head_quote = "decide head approach early"
    middle_quote = "middle deliberation nobody will see"
    # >400K chars with the middle quote inside the elided [head 280K, tail
    # 120K) window and the head quote inside the kept head.
    thinking = f"{head_quote} " + "a" * 300_000 + f" {middle_quote} " + "b" * 300_000
    assert len(thinking) > 400_000
    former = CANNDirectFormer()
    prompt = former.reflection_prompt(_trajectory(thinking=thinking), _outcome(), _context())
    assert "thinking truncated:" in prompt.user_prompt
    assert head_quote in prompt.user_prompt  # head kept
    assert middle_quote not in prompt.user_prompt  # elided middle gone
    reflection = _reflection_text(quote=head_quote)
    drafts = former.form_reflected(
        _trajectory(thinking=thinking),
        _outcome(),
        _context(),
        _reflection_result(reflection),
    )
    capsule = json.loads(drafts[0].payload_text)
    assert capsule["direct"]["decision_points_dropped"] == 1  # fabricated quote dropped
    (point,) = capsule["direct"]["decision_points"]
    assert point["quote"] == head_quote
    assert capsule["direct"]["thinking_truncated"] is True


# -- injection view -------------------------------------------------------------


def _memory_entry(memory_id: str, renderable_ref: str) -> MemoryEntry:
    return MemoryEntry(
        memory_id=MemoryId(memory_id),
        kind=MemoryKind.EPISODE,
        namespace="run-1",
        payload_ref=fake_hash(f"{memory_id}:payload"),
        searchable_view_ref=fake_hash(f"{memory_id}:searchable"),
        renderable_view_ref=renderable_ref,
        provenance=MemoryProvenance(
            suite_id="cann_direct",
            instance_id="l1__gelu",
            episode_id="ep-1",
            event_range=(0, 1),
        ),
        created_seq=1,
        content_hash=fake_hash(f"{memory_id}:content"),
    )


def test_injection_view_end_to_end() -> None:
    drafts = [
        CANNDirectFormer().form(_trajectory(), _outcome(), _context())[0],
        CANNDirectFormer().form(
            _trajectory(system=INJECTED_MEMORY),
            _outcome(
                failure_class=FailureClass.SUCCESS,
                task_status=TaskStatus.PASS,
                failure_evidence=None,
            ),
            _context(),
        )[0],
    ]
    texts: dict[str, str] = {}
    entries = []
    for index, draft in enumerate(drafts, start=1):
        ref = fake_hash(f"renderable-{index}")
        texts[ref] = draft.renderable_text
        entries.append(_memory_entry(f"mem-{index}", ref))
    view = MemoryView(entries=tuple(entries), active_ids=())
    selection = MemorySelection(selected=["mem-1", "mem-2"])
    injected = FixedTemplateInjector(text_source=DictTextSource(texts)).render(
        selection, view, None, _context()
    )
    assert injected.memory_ids == ["mem-1", "mem-2"]
    assert injected.injected_text.startswith("Relevant past experience:")
    assert injected.injected_text.endswith("End of past experience.")
    assert "[memory 1]" in injected.injected_text
    assert "[memory 2]" in injected.injected_text
    # every agent-visible byte came from a capsule renderable
    for draft in drafts:
        assert draft.renderable_text in injected.injected_text


# -- review-hardening pins (stage-4 code review findings) ----------------------


def test_leakage_guard_redacts_forbidden_content_per_string() -> None:
    answer_with_secret = (
        "### FILE: gelu_custom.cpp\n```cpp\n"
        '// reference: golden.py\n#include "kernel_tensor.h"\n```'
    )
    events = [
        _raw_request(_request_body()),
        *_split_stream(_direct_sse_bytes(content=answer_with_secret)),
    ]
    outcome = _outcome().model_copy(
        update={
            "per_case_results": [
                CaseResult(
                    case_id="case-b",
                    status=TaskStatus.FAIL,
                    metrics={"mare": 3.2e-4},
                    diagnostics={"dtype": "float32", "path": "/data/golden.py"},
                    raw_artifact_hash=fake_hash("case-b"),
                ),
            ]
        }
    )
    draft = CANNDirectFormer().form(events, outcome, _context())[0]
    text = draft.renderable_text
    assert "golden.py" not in text
    assert "[redacted:leakage-guard]" in text
    # per-string granularity: the case row survives with its identity
    assert '"case_id":"case-b"' in text
    assert '"dtype":"float32"' in text


def test_answer_bounds_flagged_in_payload_and_renderable() -> None:
    long_answer = "x" * 70_000  # over both the 64K payload and 24K render bounds
    events = [
        _raw_request(_request_body()),
        *_split_stream(_direct_sse_bytes(content=long_answer)),
    ]
    draft = CANNDirectFormer().form(events, _outcome(), _context())[0]
    capsule = json.loads(draft.payload_text)
    assert capsule["direct"]["final_answer_truncated"] is True
    assert len(capsule["direct"]["final_answer"]) == 64_000
    assert "(truncated)" in draft.renderable_text


def test_good_attempt_then_garbage_keeps_good_exchange() -> None:
    events = [
        _raw_request(_request_body()),
        *_split_stream(_direct_sse_bytes()),
        _raw_response(b"late garbage", attempt=2),
        _raw_response(b"late garbage", attempt=2, final=True),
    ]
    drafts = CANNDirectFormer().form(events, _outcome(), _context())
    capsule = json.loads(drafts[0].payload_text)
    assert capsule["direct"]["stream_attempts"] == 2
    assert capsule["direct"]["finish_reason"] == "stop"
    assert capsule["direct"]["reasoning_tokens"] == 74331


def test_decision_point_cap_and_overlong_quote() -> None:
    long_quote = THINKING[:200]  # verbatim but over the 120-char quote bound
    items = []
    for index in range(10):
        items.append(
            f"- Decision: decision number {index}\n"
            f'  Quote: "{THINKING[: 30 + index]}"\n'
            "  Verifier verdict: untested"
        )
    items.append(f'- Decision: overlong quote\n  Quote: "{long_quote}"')
    text = _reflection_text(decision_block="Decision Review\n" + "\n".join(items) + "\n")
    drafts = CANNDirectFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection_result(text)
    )
    capsule = json.loads(drafts[0].payload_text)
    direct = capsule["direct"]
    assert len(direct["decision_points"]) == 8  # capped at _MAX_DECISION_POINTS
    # 10 items -> 2 over cap, plus the overlong-quote item = 3 dropped
    assert direct["decision_points_dropped"] == 3
    assert all(len(point["quote"]) <= 120 for point in direct["decision_points"])


def test_decorated_decision_review_heading_is_excised() -> None:
    text = _reflection_text().replace("Decision Review", "**Decision Review**")
    drafts = CANNDirectFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection_result(text)
    )
    rendered = drafts[0].renderable_text
    assert "never thought" not in rendered  # unexcised quotes must never leak
    capsule = json.loads(drafts[0].payload_text)
    assert capsule["direct"]["decision_points_dropped"] == 1
    assert len(capsule["direct"]["decision_points"]) == 1
    # standard sections still parsed on both sides of the decorated block
    assert "summary=erf intrinsic insufficient" in rendered


@pytest.mark.parametrize("position", ["start", "end"])
def test_decision_review_at_block_edges(position: str) -> None:
    block = (
        "Decision Review\n"
        "- Decision: use AscendC::Erf intrinsic directly\n"
        '  Quote: "The Erf intrinsic should give us reference precision for free"\n'
        "  Verifier verdict: refuted (case-b mare=3.2e-4 > 1e-3)"
    )
    text = _reflection_text(decision_block="")
    text = (block + "\n\n" + text) if position == "start" else (text + "\n\n" + block)
    drafts = CANNDirectFormer().form_reflected(
        _trajectory(), _outcome(), _context(), _reflection_result(text)
    )
    capsule = json.loads(drafts[0].payload_text)
    assert len(capsule["direct"]["decision_points"]) == 1
    assert capsule["direct"]["decision_points_dropped"] == 0
    assert "summary=erf intrinsic insufficient" in drafts[0].renderable_text


def test_compile_failure_outcome_forms_a_capsule() -> None:
    """Compile-dead submissions are failures that MUST stay learnable.

    The 2026-09-05 canary reclassified agent-caused compile failures from
    infra to EFFECTIVE_FAILURE (0/0 cases, log-tail evidence); this pins the
    memory side of that contract: the Former never skips such outcomes.
    """

    from memrl.domain.outcome import FailureClass, TaskStatus

    outcome = _outcome(
        failure_class=FailureClass.EFFECTIVE_FAILURE,
        task_status=TaskStatus.FAIL,
        failure_evidence=(
            "submission compile failure; evaluator log tail: "
            "[ERROR] \u7f16\u8bd1\u5931\u8d25\u4f46\u672a\u8bc6\u522b\u5230 "
            "csrc/ops/<op>/ \u9519\u8bef\uff0c\u653e\u5f03"
        ),
    )
    outcome = outcome.model_copy(update={"per_case_results": ()})
    drafts = CANNDirectFormer().form(_trajectory(), outcome, _context())
    assert len(drafts) == 1
    capsule = json.loads(drafts[0].payload_text)
    assert capsule["failure_class"] == "effective_failure"
    assert capsule["failure_evidence"].startswith("submission compile failure")
    assert capsule["per_case"] == []
    assert capsule["verifier"]["cases_total"] == 0
