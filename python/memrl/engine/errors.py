"""Engine error types. All are fail-closed: callers abort, never degrade."""

from __future__ import annotations


class EngineError(Exception):
    """Base class for experiment-engine failures."""


class InvalidPhaseTransitionError(EngineError):
    """An episode attempted an illegal state-machine transition."""


class BudgetExhaustedError(EngineError):
    """A budget consumption would exceed its declared limit."""

    def __init__(
        self,
        *,
        kind: str,
        amount: float,
        limit: float,
        current: float,
    ) -> None:
        self.kind = kind
        self.amount = amount
        self.limit = limit
        self.current = current
        super().__init__(
            f"budget exhausted for {kind}: current {current} + {amount} > limit {limit}"
        )


class RuntimeBudgetExhaustedError(EngineError):
    """A Runtime-enforced Episode budget reached its declared terminal limit."""


class LogCompletenessError(EngineError):
    """Required episode evidence is missing or inconsistent (INVALID_LOG)."""


class EpisodePaused(EngineError):
    """A requested safe-point pause; the Episode deliberately stays OPEN.

    This is neither a provider failure nor a cancellation outcome.  The caller
    must later resume with the same resolved experiment/configuration.
    """


class ToolGatewayError(EngineError):
    """Tool admission, execution wiring or persistence failed."""


class ToolArgumentsRejectedError(ToolGatewayError):
    """A model-authored Tool call failed the declared input schema.

    The declaration/schema itself has already been validated when the gateway
    is constructed.  This error therefore identifies untrusted model output,
    not a broken Tool executor or evidence pipeline.  Scripted runtimes may
    terminate that Task attempt normally and let the Task evaluator score it.
    """

    def __init__(self, *, call_id: str, tool_name: str, message: str) -> None:
        self.call_id = call_id
        self.tool_name = tool_name
        self.validation_message = message
        self.completed_batch_prefix: tuple[tuple[str, str], ...] = ()
        super().__init__(f"invalid arguments for tool {tool_name!r} (call {call_id!r}): {message}")

    def record_completed_batch_prefix(
        self, completed: list[tuple[str, str]]
    ) -> ToolArgumentsRejectedError:
        """Attach results already produced by a sequential batch adapter."""
        self.completed_batch_prefix = tuple(completed)
        return self


class ToolGatewayExecutionError(ToolGatewayError):
    """A task executor raised unexpectedly during tool execution.

    Raised only *after* the gateway persisted and registered the error
    artifact and the paired ``TOOL_RESULT_RAW`` event, so the episode's
    evidence stays complete for classification.
    """

    def __init__(self, *, call_id: str, tool_name: str, original: BaseException) -> None:
        self.call_id = call_id
        self.tool_name = tool_name
        self.original = original
        super().__init__(
            f"tool executor for {tool_name!r} (call {call_id}) raised "
            f"{type(original).__name__}: {original}"
        )
