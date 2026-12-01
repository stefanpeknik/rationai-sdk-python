from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import httpx


class APIErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    UNKNOWN_PIPELINE = "unknown_pipeline"
    UNKNOWN_MODEL = "unknown_model"
    SCHEDULE_CONFLICT = "schedule_conflict"
    SCHEDULING_UNAVAILABLE = "scheduling_unavailable"
    UNKNOWN_EXECUTION = "unknown_execution"
    PIPELINE_RUNNER_BACKPRESSURE = "pipeline_runner_backpressure"
    PIPELINE_RUNNER_UNAVAILABLE = "pipeline_runner_unavailable"
    UNAUTHENTICATED = "unauthenticated"
    FORBIDDEN = "forbidden"


class RationAIAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: APIErrorCode | str,
        status_code: int | None,
        retryable: bool,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        # model-service's id for the request, in its log lines.
        self.request_id = request_id


class InvalidRequestError(RationAIAPIError):
    pass


class UnknownPipelineError(RationAIAPIError):
    """No deployed pipeline has the requested ID."""


class UnknownModelError(RationAIAPIError):
    pass


class ScheduleConflictError(RationAIAPIError):
    pass


class SchedulingUnavailableError(RationAIAPIError):
    pass


class UnknownExecutionError(RationAIAPIError):
    pass


class PipelineRunnerBackpressureError(RationAIAPIError):
    """The pipeline runner has no free capacity now; retry later."""


class PipelineRunnerUnavailableError(RationAIAPIError):
    """Runs are unavailable or their outcome unknown."""


class UnauthenticatedError(RationAIAPIError):
    """The request carried no valid credentials."""


class ForbiddenError(RationAIAPIError):
    """The credentials do not allow this action."""


_ERROR_TYPES: dict[str, type[RationAIAPIError]] = {
    APIErrorCode.INVALID_REQUEST: InvalidRequestError,
    APIErrorCode.UNKNOWN_PIPELINE: UnknownPipelineError,
    APIErrorCode.UNKNOWN_MODEL: UnknownModelError,
    APIErrorCode.SCHEDULE_CONFLICT: ScheduleConflictError,
    APIErrorCode.SCHEDULING_UNAVAILABLE: SchedulingUnavailableError,
    APIErrorCode.UNKNOWN_EXECUTION: UnknownExecutionError,
    APIErrorCode.PIPELINE_RUNNER_BACKPRESSURE: PipelineRunnerBackpressureError,
    APIErrorCode.PIPELINE_RUNNER_UNAVAILABLE: PipelineRunnerUnavailableError,
    APIErrorCode.UNAUTHENTICATED: UnauthenticatedError,
    APIErrorCode.FORBIDDEN: ForbiddenError,
}


def api_error(response: httpx.Response) -> RationAIAPIError | None:
    if response.status_code < 400:
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    detail = body.get("detail")
    if not isinstance(detail, dict):
        return None
    code = detail.get("code")
    message = detail.get("message")
    retryable = detail.get("retryable")
    if (
        not isinstance(code, str)
        or not code
        or not isinstance(message, str)
        or not message
        or not isinstance(retryable, bool)
    ):
        return None
    error_type = _ERROR_TYPES.get(code, RationAIAPIError)
    try:
        typed_code: APIErrorCode | str = APIErrorCode(code)
    except ValueError:
        typed_code = code
    return error_type(
        message,
        code=typed_code,
        status_code=response.status_code,
        retryable=retryable,
        request_id=response.headers.get("x-request-id"),
    )


def raise_for_api_error(response: httpx.Response) -> None:
    error = api_error(response)
    if error is not None:
        raise error
    response.raise_for_status()


class UnsupportedFormatError(ValueError):
    """A stored output whose media type or version no reader knows."""
