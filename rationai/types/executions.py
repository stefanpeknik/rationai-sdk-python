"""Durable executions: what scheduling admits and polling reads."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from rationai.types._parse import JsonValue, mapping, string, strings
from rationai.types.analyses import AnalysisResult


class ExecutionStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ExecutionErrorCode(StrEnum):
    """Error codes model-service records on a failed execution.

    The scheduler's own codes come first, then the analysis runner's. An
    integration may record codes of its own, so `ExecutionError.code` stays a
    plain string; compare it against these members for the known ones.
    """

    RUN_OUTCOME_UNKNOWN = "run_outcome_unknown"
    PROVIDER_FINISH_OUTCOME_UNKNOWN = "provider_finish_outcome_unknown"
    PROCESSING_ATTEMPTS_EXHAUSTED = "processing_attempts_exhausted"
    PROVIDER_FINISH_ATTEMPTS_EXHAUSTED = "provider_finish_attempts_exhausted"
    DEADLINE_EXCEEDED = "execution_deadline_exceeded"
    """The execution's own deadline passed."""
    PROTECTED_CONTEXT_UNREADABLE = "protected_context_unreadable"
    RUN_DEADLINE_EXCEEDED = "run_deadline_exceeded"
    """The run's deadline passed inside the analysis runner."""
    RUN_INTERNAL_ERROR = "run_internal_error"
    INPUT_UNAVAILABLE = "input_unavailable"
    MODEL_FAILED = "model_failed"
    MODEL_CONTRACT_MISMATCH = "model_contract_mismatch"
    """A served model runs another declaration than the one admitted."""
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    INVALID_RUN_REQUEST = "invalid_run_request"
    """The analysis runner refused the stored request."""
    ANALYSIS_RUNNER_UNAVAILABLE = "analysis_runner_unavailable"


@dataclass(frozen=True, slots=True)
class ExecutionError:
    """Why an execution failed, safe to show the caller.

    Attributes:
        code: Stable error code; see `ExecutionErrorCode` for the known ones.
        message: Human-readable explanation.
    """

    code: str
    message: str


@dataclass(frozen=True, slots=True)
class Execution:
    """A durable run of an analysis.

    Attributes:
        id: Execution ID.
        analysis_id: The analysis it runs.
        models: The served models the analysis calls.
        analysis_digest: The digest of the analysis as model-service resolved
            it when it accepted the execution.
        status: Current status.
        configuration: Every setting the run uses, fixed when the execution
            was accepted.
        result: The outputs once the execution succeeded.
        error: Failure details once the execution failed.
        provider_pending: True while a failure or cancellation has not yet
            been reported to the integration that submitted the execution.
    """

    id: str
    analysis_id: str
    models: list[str]
    analysis_digest: str
    status: ExecutionStatus
    configuration: dict[str, JsonValue] | None = None
    result: AnalysisResult | None = None
    error: ExecutionError | None = None
    provider_pending: bool = False

    @property
    def finished(self) -> bool:
        """Whether the execution has reached a terminal status."""
        return self.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }

    @classmethod
    def from_dict(cls, value: object) -> Execution:
        """Parse an execution view from the API.

        Args:
            value: The decoded JSON object.

        Returns:
            The parsed execution.

        Raises:
            ValueError: If the object does not match the execution view.
        """
        values = mapping(value, "execution")
        try:
            status = ExecutionStatus(string(values, "status"))
        except ValueError as error:
            raise ValueError("execution has an unknown status") from error
        raw_configuration = values.get("configuration")
        raw_result = values.get("result")
        raw_error = values.get("error")
        provider_pending = values.get("provider_pending", False)
        if not isinstance(provider_pending, bool):
            raise ValueError("execution provider_pending must be a boolean")
        return cls(
            id=string(values, "id"),
            analysis_id=string(values, "analysis_id"),
            models=strings(values, "models"),
            analysis_digest=string(values, "analysis_digest"),
            status=status,
            configuration=(
                mapping(raw_configuration, "execution configuration")
                if raw_configuration is not None
                else None
            ),
            result=(
                AnalysisResult.from_dict(raw_result) if raw_result is not None else None
            ),
            error=_execution_error(raw_error) if raw_error is not None else None,
            provider_pending=provider_pending,
        )


@dataclass(frozen=True, slots=True)
class ScheduledExecution:
    """The outcome of scheduling.

    Attributes:
        execution: The admitted execution.
        created: False when the key repeated an earlier submission.
        idempotency_key: The key sent; reuse it to recover this submission.
    """

    execution: Execution
    created: bool
    idempotency_key: str

    @classmethod
    def from_dict(cls, value: object, *, idempotency_key: str) -> ScheduledExecution:
        """Parse a schedule response.

        Args:
            value: The decoded JSON object.
            idempotency_key: The key the submission was sent with.

        Returns:
            The admitted execution.

        Raises:
            ValueError: If the object is not a schedule response.
        """
        values = mapping(value, "schedule response")
        created = values.get("created")
        if not isinstance(created, bool):
            raise ValueError("schedule response created must be a boolean")
        return cls(
            execution=Execution.from_dict(values.get("execution")),
            created=created,
            idempotency_key=idempotency_key,
        )


def _execution_error(value: object) -> ExecutionError:
    values = mapping(value, "execution error")
    return ExecutionError(string(values, "code"), string(values, "message"))
