"""Benchmark-controlled scripted multi-turn interaction driver."""

from __future__ import annotations

import base64

import pytest

from memrl.contracts.model_runtime import (
    ModelMessage,
    ModelToolCall,
    ModelTurnExecution,
    ModelTurnRequest,
    ModelTurnResult,
    ModelTurnTimeoutError,
    ModelTurnTimeoutRecord,
)
from memrl.contracts.runtime import (
    ProviderRawRequestPayload,
    ProviderRawResponsePayload,
    ProviderTimeoutPayload,
    ToolSpec,
    UsagePayload,
)
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.engine.errors import ToolArgumentsRejectedError
from memrl.interaction.scripted import (
    ScriptedInteractionDriver,
    ScriptedInteractionError,
    ScriptedInteractionPlan,
    ScriptedTurn,
)


def _raw_request(request: ModelTurnRequest) -> ProviderRawRequestPayload:
    return ProviderRawRequestPayload(
        request_id=request.request_id,
        attempt=1,
        body_base64=base64.b64encode(b"{}").decode("ascii"),
    )


def _execution(request: ModelTurnRequest, message: ModelMessage) -> ModelTurnExecution:
    return ModelTurnExecution(
        raw_request=_raw_request(request),
        raw_responses=[
            ProviderRawResponsePayload(
                request_id=request.request_id,
                attempt=1,
                body_base64=base64.b64encode(b"{}").decode("ascii"),
                status=200,
                final=True,
            )
        ],
        result=ModelTurnResult(
            request_id=request.request_id,
            provider_model="fake-model",
            message=message,
            finish_reason="tool_calls" if message.tool_calls else "stop",
            usage=UsagePayload(request_id=request.request_id, input_tokens=1, output_tokens=1),
        ),
    )


class QueueRuntime:
    def __init__(self, messages: list[ModelMessage]) -> None:
        self.messages = list(messages)
        self.requests: list[ModelTurnRequest] = []

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id="queue-model-runtime",
            version="1",
            interface_version="1",
            source=PluginSource(distribution="tests", source_hash="fixture"),
            config_schema="fixture/v1",
            capabilities=["single_turn"],
            deterministic=True,
            replayable=True,
        )

    def complete(self, request: ModelTurnRequest) -> ModelTurnExecution:
        self.requests.append(request)
        if not self.messages:
            raise AssertionError("unexpected model call")
        return _execution(request, self.messages.pop(0))


class RecordingGateway:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object], str]] = []

    def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
        self.calls.append((name, arguments, call_id))
        return f"result:{name}:{arguments['value']}"


class BatchRecordingGateway:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
        del name, arguments, call_id
        raise AssertionError("parallel tool calls must use the batch boundary")

    def call_many(self, calls: list[ModelToolCall]) -> list[str]:
        self.batches.append([call.call_id for call in calls])
        return [f"batch-result:{call.call_id}" for call in calls]


class PartialRejectingBatchGateway:
    def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
        del name, arguments, call_id
        raise AssertionError("parallel tool calls must use the batch boundary")

    def call_many(self, calls: list[ModelToolCall]) -> list[str]:
        assert [call.call_id for call in calls] == ["ok", "bad", "not-run"]
        raise ToolArgumentsRejectedError(
            call_id="bad",
            tool_name="stateful_action",
            message="at value: 'bad' is not of type 'integer'",
        ).record_completed_batch_prefix([("ok", "result:ok")])


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class DeadlineGateway:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.calls: list[str] = []
        self.batch_calls = 0

    def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
        del name, arguments
        self.calls.append(call_id)
        self.clock.now += 1.0
        return f"result:{call_id}"

    def call_many(self, calls: list[ModelToolCall]) -> list[str]:
        del calls
        self.batch_calls += 1
        raise AssertionError("a deadline-bound batch must retain a per-tool cancellation seam")


def _plan() -> ScriptedInteractionPlan:
    tool = ToolSpec(
        name="stateful_action",
        description="Apply one action",
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
        },
    )
    return ScriptedInteractionPlan(
        episode_id="bfcl-1",
        initial_messages=[ModelMessage(role="system", content="Follow the functions.")],
        turns=[
            ScriptedTurn(
                messages=[ModelMessage(role="user", content="First instruction")], tools=[tool]
            ),
            ScriptedTurn(
                messages=[ModelMessage(role="user", content="Future instruction")], tools=[tool]
            ),
        ],
        seed=42,
        max_model_calls=6,
        max_output_tokens=256,
    )


def test_scripted_driver_hides_future_turns_and_replays_tool_results() -> None:
    runtime = QueueRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(call_id="call-1", name="stateful_action", arguments={"value": 1})
                ],
            ),
            ModelMessage(role="assistant", content="first complete"),
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(call_id="call-2", name="stateful_action", arguments={"value": 2})
                ],
            ),
            ModelMessage(role="assistant", content="all complete"),
        ]
    )
    gateway = RecordingGateway()

    result = ScriptedInteractionDriver().run(_plan(), runtime=runtime, tool_gateway=gateway)

    assert result.final_text == "all complete"
    assert result.model_calls == 4
    assert result.completed_turns == 2
    assert gateway.calls == [
        ("stateful_action", {"value": 1}, "call-1"),
        ("stateful_action", {"value": 2}, "call-2"),
    ]
    first_contents = [message.content for message in runtime.requests[0].messages]
    assert "First instruction" in first_contents
    assert "Future instruction" not in first_contents
    second_step = runtime.requests[1].messages
    assert second_step[-2].tool_calls[0].call_id == "call-1"
    assert second_step[-1] == ModelMessage(
        role="tool", content="result:stateful_action:1", tool_call_id="call-1"
    )
    third_contents = [message.content for message in runtime.requests[2].messages]
    assert "Future instruction" in third_contents
    assert [request.request_id for request in runtime.requests] == [
        "bfcl-1:model:turn:1:step:1",
        "bfcl-1:model:turn:1:step:2",
        "bfcl-1:model:turn:2:step:1",
        "bfcl-1:model:turn:2:step:2",
    ]
    assert [request.seed for request in runtime.requests] == [42, 43, 44, 45]


def test_scripted_driver_allows_tool_reveal_without_new_user_message() -> None:
    baseline = _plan()
    plan = ScriptedInteractionPlan(
        episode_id="tool-reveal",
        initial_messages=baseline.initial_messages,
        turns=[ScriptedTurn(messages=[], tools=baseline.turns[0].tools)],
        seed=42,
        max_model_calls=2,
    )
    runtime = QueueRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(
                        call_id="call-1",
                        name="stateful_action",
                        arguments={"value": 1},
                    )
                ],
            ),
            ModelMessage(role="assistant", content="done"),
        ]
    )

    result = ScriptedInteractionDriver().run(plan, runtime=runtime, tool_gateway=RecordingGateway())

    assert result.completed_turns == 1
    assert result.model_calls == 2


def test_scripted_plan_rejects_tool_only_first_turn_without_context() -> None:
    with pytest.raises(ValueError, match="needs model context"):
        ScriptedInteractionPlan(
            episode_id="missing-context",
            turns=[ScriptedTurn(messages=[], tools=_plan().turns[0].tools)],
            seed=42,
            max_model_calls=1,
        )


def test_scripted_driver_rejects_reused_tool_call_identity() -> None:
    call = ModelToolCall(call_id="duplicate", name="stateful_action", arguments={"value": 1})
    runtime = QueueRuntime(
        [
            ModelMessage(role="assistant", content="", tool_calls=[call]),
            ModelMessage(role="assistant", content="", tool_calls=[call]),
        ]
    )
    with pytest.raises(ScriptedInteractionError, match="duplicate tool call id"):
        ScriptedInteractionDriver().run(_plan(), runtime=runtime, tool_gateway=RecordingGateway())


def test_scripted_driver_enforces_model_call_budget() -> None:
    plan = _plan().model_copy(update={"max_model_calls": 1})
    runtime = QueueRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(call_id="call-1", name="stateful_action", arguments={"value": 1})
                ],
            )
        ]
    )
    with pytest.raises(ScriptedInteractionError, match="max_model_calls exhausted"):
        ScriptedInteractionDriver().run(plan, runtime=runtime, tool_gateway=RecordingGateway())


def test_scripted_driver_allows_uncapped_model_calls_until_model_finishes() -> None:
    plan = _plan().model_copy(update={"max_model_calls": None})
    messages = [
        ModelMessage(
            role="assistant",
            content="",
            tool_calls=[
                ModelToolCall(
                    call_id=f"uncapped-{index}",
                    name="stateful_action",
                    arguments={"value": index},
                )
            ],
        )
        for index in range(1, 8)
    ]
    messages.extend(
        [
            ModelMessage(role="assistant", content="first complete"),
            ModelMessage(role="assistant", content="second complete"),
        ]
    )

    result = ScriptedInteractionDriver().run(
        plan,
        runtime=QueueRuntime(messages),
        tool_gateway=RecordingGateway(),
    )

    assert result.model_calls == 9
    assert result.completed_turns == 2
    assert result.final_text == "second complete"


def test_scripted_driver_finishes_a_byte_identical_tool_result_loop_as_stagnation() -> None:
    plan = _plan().model_copy(update={"max_model_calls": None, "stagnation_repeat_threshold": 3})
    runtime = QueueRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(
                        call_id=f"repeat-{index}",
                        name="stateful_action",
                        arguments={"value": 1},
                    )
                ],
            )
            for index in range(3)
        ]
    )

    result = ScriptedInteractionDriver().run(
        plan,
        runtime=runtime,
        tool_gateway=RecordingGateway(),
    )

    assert result.termination_reason == "stagnation"
    assert result.model_calls == 3
    assert result.completed_turns == 0
    assert result.final_text == ""
    assert len(runtime.requests) == 3


def test_scripted_driver_finishes_model_authored_invalid_arguments_normally() -> None:
    class RejectingGateway(RecordingGateway):
        def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
            raise ToolArgumentsRejectedError(
                call_id=call_id,
                tool_name=name,
                message="at value: 'one' is not of type 'integer'",
            )

    runtime = QueueRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(
                        call_id="bad-arguments",
                        name="stateful_action",
                        arguments={"value": "one"},
                    )
                ],
            )
        ]
    )

    result = ScriptedInteractionDriver().run(
        _plan(),
        runtime=runtime,
        tool_gateway=RejectingGateway(),
    )

    assert result.termination_reason == "invalid_tool_arguments"
    assert result.model_calls == 1
    assert result.completed_turns == 0
    assert result.executions[0].result.message.tool_calls[0].arguments == {"value": "one"}


def test_scripted_driver_preserves_completed_prefix_before_invalid_arguments() -> None:
    runtime = QueueRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(
                        call_id="ok",
                        name="stateful_action",
                        arguments={"value": 1},
                    ),
                    ModelToolCall(
                        call_id="bad",
                        name="stateful_action",
                        arguments={"value": "one"},
                    ),
                    ModelToolCall(
                        call_id="not-run",
                        name="stateful_action",
                        arguments={"value": 2},
                    ),
                ],
            )
        ]
    )

    result = ScriptedInteractionDriver().run(
        _plan(),
        runtime=runtime,
        tool_gateway=PartialRejectingBatchGateway(),
    )

    assert result.termination_reason == "invalid_tool_arguments"
    assert [
        (message.role, message.tool_call_id, message.content) for message in result.transcript
    ] == [
        ("system", None, "Follow the functions."),
        ("user", None, "First instruction"),
        ("assistant", None, ""),
        ("tool", "ok", "result:ok"),
    ]


def test_scripted_driver_does_not_stop_when_repeated_actions_change_state() -> None:
    class ChangingGateway(RecordingGateway):
        def call(self, name: str, arguments: dict[str, object], *, call_id: str) -> str:
            super().call(name, arguments, call_id=call_id)
            return f"state-version:{len(self.calls)}"

    plan = _plan().model_copy(update={"max_model_calls": None, "stagnation_repeat_threshold": 2})
    repeated = [
        ModelMessage(
            role="assistant",
            content="",
            tool_calls=[
                ModelToolCall(
                    call_id=f"progress-{index}",
                    name="stateful_action",
                    arguments={"value": 1},
                )
            ],
        )
        for index in range(3)
    ]
    runtime = QueueRuntime(
        [
            *repeated,
            ModelMessage(role="assistant", content="first complete"),
            ModelMessage(role="assistant", content="second complete"),
        ]
    )

    result = ScriptedInteractionDriver().run(
        plan,
        runtime=runtime,
        tool_gateway=ChangingGateway(),
    )

    assert result.termination_reason == "completed"
    assert result.completed_turns == 2
    assert result.model_calls == 5


def test_scripted_driver_stops_before_starting_work_after_episode_deadline() -> None:
    clock = FakeClock()

    class AdvancingRuntime(QueueRuntime):
        def complete(self, request: ModelTurnRequest) -> ModelTurnExecution:
            execution = super().complete(request)
            clock.now += 1.0
            return execution

    plan = _plan().model_copy(update={"max_model_calls": None, "max_wall_time_seconds": 1.5})
    runtime = AdvancingRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(
                        call_id="before-deadline",
                        name="stateful_action",
                        arguments={"value": 1},
                    )
                ],
            ),
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(
                        call_id="after-deadline",
                        name="stateful_action",
                        arguments={"value": 2},
                    )
                ],
            ),
        ]
    )
    gateway = RecordingGateway()

    result = ScriptedInteractionDriver(monotonic=clock.monotonic).run(
        plan,
        runtime=runtime,
        tool_gateway=gateway,
    )

    assert result.termination_reason == "timeout"
    assert result.model_calls == 2
    assert result.completed_turns == 0
    assert [call[2] for call in gateway.calls] == ["before-deadline"]
    assert result.executions[-1].result.message.tool_calls == []


def test_scripted_driver_stops_inside_large_tool_batch_at_episode_deadline() -> None:
    clock = FakeClock()
    calls = [
        ModelToolCall(
            call_id=f"parallel-{index}",
            name="stateful_action",
            arguments={"value": index},
        )
        for index in range(4)
    ]
    runtime = QueueRuntime([ModelMessage(role="assistant", content="", tool_calls=calls)])
    gateway = DeadlineGateway(clock)
    plan = _plan().model_copy(update={"max_model_calls": None, "max_wall_time_seconds": 1.5})

    result = ScriptedInteractionDriver(monotonic=clock.monotonic).run(
        plan,
        runtime=runtime,
        tool_gateway=gateway,
    )

    assert result.termination_reason == "timeout"
    assert result.model_calls == 1
    assert gateway.calls == ["parallel-0", "parallel-1"]
    assert gateway.batch_calls == 0
    assert [call.call_id for call in result.executions[0].result.message.tool_calls] == [
        "parallel-0",
        "parallel-1",
    ]
    assistant = next(message for message in result.transcript if message.role == "assistant")
    assert [call.call_id for call in assistant.tool_calls] == ["parallel-0", "parallel-1"]
    assert [message.tool_call_id for message in result.transcript if message.role == "tool"] == [
        "parallel-0",
        "parallel-1",
    ]


def test_scripted_driver_turns_in_flight_provider_deadline_into_task_timeout() -> None:
    class TimeoutRuntime(QueueRuntime):
        def complete(self, request: ModelTurnRequest) -> ModelTurnExecution:
            self.requests.append(request)
            assert request.timeout_seconds is not None
            raw_request = _raw_request(request)
            raise ModelTurnTimeoutError(
                ModelTurnTimeoutRecord(
                    raw_request=raw_request,
                    timeout=ProviderTimeoutPayload(
                        request_id=request.request_id,
                        attempt=1,
                        timeout_seconds=request.timeout_seconds,
                    ),
                )
            )

    runtime = TimeoutRuntime([])
    plan = _plan().model_copy(update={"max_model_calls": None, "max_wall_time_seconds": 1.5})

    result = ScriptedInteractionDriver(monotonic=lambda: 0.0).run(
        plan,
        runtime=runtime,
        tool_gateway=RecordingGateway(),
    )

    assert result.termination_reason == "timeout"
    assert result.executions == []
    assert result.timed_out_model_turn is not None
    assert result.timed_out_model_turn.timeout.timeout_seconds == 1.5
    assert runtime.requests[0].timeout_seconds == 1.5


def test_scripted_driver_scores_undeclared_tool_as_a_terminal_model_action() -> None:
    runtime = QueueRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(
                        call_id="undeclared-1",
                        name="not_in_this_turn",
                        arguments={"value": 1},
                    )
                ],
            )
        ]
    )
    gateway = RecordingGateway()

    result = ScriptedInteractionDriver().run(
        _plan().model_copy(update={"max_model_calls": None}),
        runtime=runtime,
        tool_gateway=gateway,
    )

    assert result.termination_reason == "undeclared_tool"
    assert result.model_calls == 1
    assert result.completed_turns == 0
    assert gateway.calls == []


def test_scripted_driver_preserves_parallel_tool_call_batch_when_supported() -> None:
    runtime = QueueRuntime(
        [
            ModelMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ModelToolCall(
                        call_id="parallel-1",
                        name="stateful_action",
                        arguments={"value": 1},
                    ),
                    ModelToolCall(
                        call_id="parallel-2",
                        name="stateful_action",
                        arguments={"value": 2},
                    ),
                ],
            ),
            ModelMessage(role="assistant", content="done"),
            ModelMessage(role="assistant", content="second turn done"),
        ]
    )
    gateway = BatchRecordingGateway()

    result = ScriptedInteractionDriver().run(_plan(), runtime=runtime, tool_gateway=gateway)

    assert gateway.batches == [["parallel-1", "parallel-2"]]
    assert result.transcript[3:5] == [
        ModelMessage(
            role="tool",
            content="batch-result:parallel-1",
            tool_call_id="parallel-1",
        ),
        ModelMessage(
            role="tool",
            content="batch-result:parallel-2",
            tool_call_id="parallel-2",
        ),
    ]


class MismatchedRuntime(QueueRuntime):
    def complete(self, request: ModelTurnRequest) -> ModelTurnExecution:
        execution = super().complete(request)
        other_request = request.model_copy(update={"request_id": "wrong-request"})
        return _execution(other_request, execution.result.message)


def test_scripted_driver_rejects_runtime_request_correlation_failure() -> None:
    runtime = MismatchedRuntime([ModelMessage(role="assistant", content="done")])
    with pytest.raises(ScriptedInteractionError, match="request_id mismatch"):
        ScriptedInteractionDriver().run(_plan(), runtime=runtime, tool_gateway=RecordingGateway())
