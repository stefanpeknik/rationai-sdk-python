"""Analyses: `GET /v1/analyses`, and synchronous and scheduled runs of one."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import quote
from uuid import uuid4

import httpx
from httpx import USE_CLIENT_DEFAULT
from httpx._client import UseClientDefault
from httpx._types import TimeoutTypes

from rationai._resource import APIResource, AsyncAPIResource
from rationai.errors import raise_for_api_error
from rationai.resources._scheduling import (
    SCHEDULE_ATTEMPTS,
    check_timeout,
    retry_delay,
    scheduling_unavailable,
    transport_unavailable,
)
from rationai.types.analyses import AnalysisInfo, AnalysisResult
from rationai.types.executions import ScheduledExecution


if TYPE_CHECKING:
    from rationai.types.analyses import AnalysisRequest


class Analyses(APIResource):
    """List deployed analyses and run them."""

    def list(
        self, *, timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT
    ) -> list[AnalysisInfo]:
        """List the deployed analyses.

        Args:
            timeout: HTTP timeout for the request.

        Returns:
            Every analysis with its inputs, outputs, settings and models.
        """
        response = self._get("v1/analyses", timeout=timeout)
        raise_for_api_error(response)
        return [AnalysisInfo.from_dict(item) for item in response.json()]

    def run(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        *,
        run_timeout_seconds: float = 3600,
        timeout: TimeoutTypes | UseClientDefault = None,
    ) -> AnalysisResult:
        """Run an analysis and wait for its outputs.

        Args:
            analysis_id: The analysis, e.g. "prostate-heatmap".
            request: Inputs, their access, settings and output path.
            run_timeout_seconds: Server-side deadline from the time of this call.
            timeout: HTTP timeout; defaults to no timeout for this request.

        Returns:
            The run's outputs.

        Raises:
            UnknownAnalysisError: If the analysis is not deployed.
            InvalidRequestError: If the request does not fit the analysis.
        """
        response = self._post(
            _path(analysis_id, "run"),
            json=_run_body(request, run_timeout_seconds),
            timeout=timeout,
        )
        raise_for_api_error(response)
        return AnalysisResult.from_dict(response.json())

    def schedule(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        *,
        requested_timeout_seconds: int | None = None,
        idempotency_key: str | None = None,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> ScheduledExecution:
        """Schedule a durable run, reusing the same key during transient retries.

        Args:
            analysis_id: The analysis, e.g. "prostate-heatmap".
            request: Inputs, their access, settings and output path.
            requested_timeout_seconds: Optional server-side execution deadline.
            idempotency_key: Recovery key; generated if omitted. Reuse the same
                key after a client restart to recover an ambiguous submission.
            timeout: HTTP timeout for each submission attempt.

        Returns:
            The admitted execution, replay flag, and idempotency key.

        Raises:
            UnknownAnalysisError: If the analysis is not deployed.
            ScheduleConflictError: If the key was used for another request.
            SchedulingUnavailableError: If scheduling stayed unavailable
                through every retry.
        """
        key = idempotency_key or str(uuid4())
        body = _schedule_body(request, requested_timeout_seconds)
        headers = _schedule_headers(key)
        for attempt in range(SCHEDULE_ATTEMPTS):
            try:
                response = self._post(
                    _path(analysis_id, "schedule"),
                    json=body,
                    headers=headers,
                    timeout=timeout,
                )
            except httpx.TransportError as error:
                if attempt + 1 == SCHEDULE_ATTEMPTS:
                    raise transport_unavailable() from error
                time.sleep(retry_delay(None, attempt))
                continue
            if scheduling_unavailable(response) and attempt + 1 < SCHEDULE_ATTEMPTS:
                time.sleep(retry_delay(response, attempt))
                continue
            raise_for_api_error(response)
            return ScheduledExecution.from_dict(response.json(), idempotency_key=key)
        raise AssertionError("schedule retry loop did not return or raise")


class AsyncAnalyses(AsyncAPIResource):
    """List deployed analyses and run them without blocking the event loop."""

    async def list(
        self, *, timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT
    ) -> list[AnalysisInfo]:
        """List the deployed analyses.

        Args:
            timeout: HTTP timeout for the request.

        Returns:
            Every analysis with its inputs, outputs, settings and models.
        """
        response = await self._get("v1/analyses", timeout=timeout)
        raise_for_api_error(response)
        return [AnalysisInfo.from_dict(item) for item in response.json()]

    async def run(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        *,
        run_timeout_seconds: float = 3600,
        timeout: TimeoutTypes | UseClientDefault = None,
    ) -> AnalysisResult:
        """Run an analysis and wait for its outputs.

        Args:
            analysis_id: The analysis, e.g. "prostate-heatmap".
            request: Inputs, their access, settings and output path.
            run_timeout_seconds: Server-side deadline from the time of this call.
            timeout: HTTP timeout; defaults to no timeout for this request.

        Returns:
            The run's outputs.

        Raises:
            UnknownAnalysisError: If the analysis is not deployed.
            InvalidRequestError: If the request does not fit the analysis.
        """
        response = await self._post(
            _path(analysis_id, "run"),
            json=_run_body(request, run_timeout_seconds),
            timeout=timeout,
        )
        raise_for_api_error(response)
        return AnalysisResult.from_dict(response.json())

    async def schedule(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        *,
        requested_timeout_seconds: int | None = None,
        idempotency_key: str | None = None,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> ScheduledExecution:
        """Schedule a durable run, reusing the same key during transient retries.

        Args:
            analysis_id: The analysis, e.g. "prostate-heatmap".
            request: Inputs, their access, settings and output path.
            requested_timeout_seconds: Optional server-side execution deadline.
            idempotency_key: Recovery key; generated if omitted. Reuse the same
                key after a client restart to recover an ambiguous submission.
            timeout: HTTP timeout for each submission attempt.

        Returns:
            The admitted execution, replay flag, and idempotency key.

        Raises:
            UnknownAnalysisError: If the analysis is not deployed.
            ScheduleConflictError: If the key was used for another request.
            SchedulingUnavailableError: If scheduling stayed unavailable
                through every retry.
        """
        key = idempotency_key or str(uuid4())
        body = _schedule_body(request, requested_timeout_seconds)
        headers = _schedule_headers(key)
        for attempt in range(SCHEDULE_ATTEMPTS):
            try:
                response = await self._post(
                    _path(analysis_id, "schedule"),
                    json=body,
                    headers=headers,
                    timeout=timeout,
                )
            except httpx.TransportError as error:
                if attempt + 1 == SCHEDULE_ATTEMPTS:
                    raise transport_unavailable() from error
                await asyncio.sleep(retry_delay(None, attempt))
                continue
            if scheduling_unavailable(response) and attempt + 1 < SCHEDULE_ATTEMPTS:
                await asyncio.sleep(retry_delay(response, attempt))
                continue
            raise_for_api_error(response)
            return ScheduledExecution.from_dict(response.json(), idempotency_key=key)
        raise AssertionError("schedule retry loop did not return or raise")


def _schedule_body(
    request: AnalysisRequest, requested_timeout_seconds: int | None
) -> dict[str, object]:
    check_timeout(requested_timeout_seconds)
    return {
        **request.to_dict(),
        "requested_timeout_seconds": requested_timeout_seconds,
    }


def _schedule_headers(idempotency_key: str) -> dict[str, str]:
    if not idempotency_key:
        raise ValueError("idempotency_key must be non-empty")
    return {"idempotency-key": idempotency_key}


def _run_body(
    request: AnalysisRequest, run_timeout_seconds: float
) -> dict[str, object]:
    if (
        not isinstance(run_timeout_seconds, int | float)
        or isinstance(run_timeout_seconds, bool)
        or run_timeout_seconds <= 0
    ):
        raise ValueError("run_timeout_seconds must be positive")
    return {
        **request.to_dict(),
        "deadline_at": (
            datetime.now(UTC) + timedelta(seconds=run_timeout_seconds)
        ).isoformat(),
    }


def _path(analysis_id: str, action: str) -> str:
    return f"v1/analyses/{quote(analysis_id, safe='')}/{action}"
