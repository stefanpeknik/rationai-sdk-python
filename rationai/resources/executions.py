from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING
from urllib.parse import quote

from httpx import USE_CLIENT_DEFAULT
from httpx._client import UseClientDefault
from httpx._types import TimeoutTypes

from rationai._resource import APIResource, AsyncAPIResource
from rationai.errors import raise_for_api_error
from rationai.types.executions import Execution


if TYPE_CHECKING:
    from collections.abc import Sequence


LOOKUP_LIMIT = 1000


class Executions(APIResource):
    """Read, look up, wait on and cancel durable executions."""

    def get(
        self,
        execution_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> Execution:
        """Fetch one execution.

        Args:
            execution_id: Execution ID.
            timeout: HTTP timeout for the request.

        Returns:
            The execution's current state.

        Raises:
            UnknownExecutionError: If the execution does not exist.
        """
        response = self._get(
            f"v1/executions/{quote(execution_id, safe='')}",
            timeout=timeout,
        )
        raise_for_api_error(response)
        return Execution.from_dict(response.json())

    def cancel(
        self,
        execution_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> Execution:
        """Request cancellation of an execution.

        Args:
            execution_id: Execution ID.
            timeout: HTTP timeout for the request.

        Returns:
            The execution after the cancellation request.

        Raises:
            UnknownExecutionError: If the execution does not exist.
        """
        response = self._post(
            f"v1/executions/{quote(execution_id, safe='')}/cancel",
            timeout=timeout,
        )
        raise_for_api_error(response)
        return Execution.from_dict(response.json())

    def lookup(
        self,
        execution_ids: Sequence[str],
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> list[Execution]:
        """Fetch many executions at once; unknown IDs are left out.

        Args:
            execution_ids: Execution IDs, sent in batches of 1000.
            timeout: HTTP timeout for each batch request.

        Returns:
            The executions that exist.
        """
        found: list[Execution] = []
        for start in range(0, len(execution_ids), LOOKUP_LIMIT):
            response = self._post(
                "v1/executions/lookup",
                json={"ids": list(execution_ids[start : start + LOOKUP_LIMIT])},
                timeout=timeout,
            )
            raise_for_api_error(response)
            found.extend(Execution.from_dict(item) for item in response.json())
        return found

    def wait(
        self,
        execution_ids: Sequence[str],
        *,
        poll_interval: float = 2.0,
        wait_timeout: float | None = None,
    ) -> list[Execution]:
        """Poll until every listed execution has finished.

        Args:
            execution_ids: Execution IDs to wait for.
            poll_interval: Seconds between polls.
            wait_timeout: Seconds to wait in total; None waits forever.

        Returns:
            The finished executions.

        Raises:
            TimeoutError: If they do not all finish within `wait_timeout`.
        """
        deadline = None if wait_timeout is None else time.monotonic() + wait_timeout
        while True:
            executions = self.lookup(execution_ids)
            if len(executions) == len(execution_ids) and all(
                execution.finished for execution in executions
            ):
                return executions
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("executions did not finish in time")
            time.sleep(poll_interval)


class AsyncExecutions(AsyncAPIResource):
    """Read, look up, wait on and cancel durable executions without blocking."""

    async def get(
        self,
        execution_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> Execution:
        """Fetch one execution.

        Args:
            execution_id: Execution ID.
            timeout: HTTP timeout for the request.

        Returns:
            The execution's current state.

        Raises:
            UnknownExecutionError: If the execution does not exist.
        """
        response = await self._get(
            f"v1/executions/{quote(execution_id, safe='')}",
            timeout=timeout,
        )
        raise_for_api_error(response)
        return Execution.from_dict(response.json())

    async def cancel(
        self,
        execution_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> Execution:
        """Request cancellation of an execution.

        Args:
            execution_id: Execution ID.
            timeout: HTTP timeout for the request.

        Returns:
            The execution after the cancellation request.

        Raises:
            UnknownExecutionError: If the execution does not exist.
        """
        response = await self._post(
            f"v1/executions/{quote(execution_id, safe='')}/cancel",
            timeout=timeout,
        )
        raise_for_api_error(response)
        return Execution.from_dict(response.json())

    async def lookup(
        self,
        execution_ids: Sequence[str],
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> list[Execution]:
        """Fetch many executions at once; unknown IDs are left out.

        Args:
            execution_ids: Execution IDs, sent in batches of 1000.
            timeout: HTTP timeout for each batch request.

        Returns:
            The executions that exist.
        """
        found: list[Execution] = []
        for start in range(0, len(execution_ids), LOOKUP_LIMIT):
            response = await self._post(
                "v1/executions/lookup",
                json={"ids": list(execution_ids[start : start + LOOKUP_LIMIT])},
                timeout=timeout,
            )
            raise_for_api_error(response)
            found.extend(Execution.from_dict(item) for item in response.json())
        return found

    async def wait(
        self,
        execution_ids: Sequence[str],
        *,
        poll_interval: float = 2.0,
        wait_timeout: float | None = None,
    ) -> list[Execution]:
        """Poll until every listed execution has finished.

        Args:
            execution_ids: Execution IDs to wait for.
            poll_interval: Seconds between polls.
            wait_timeout: Seconds to wait in total; None waits forever.

        Returns:
            The finished executions.

        Raises:
            TimeoutError: If they do not all finish within `wait_timeout`.
        """
        deadline = None if wait_timeout is None else time.monotonic() + wait_timeout
        while True:
            executions = await self.lookup(execution_ids)
            if len(executions) == len(execution_ids) and all(
                execution.finished for execution in executions
            ):
                return executions
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("executions did not finish in time")
            await asyncio.sleep(poll_interval)
