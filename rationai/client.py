from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, Self

import httpx
from httpx import URL
from httpx._types import TimeoutTypes


if TYPE_CHECKING:
    from rationai.resources.executions import AsyncExecutions, Executions
    from rationai.resources.models import AsyncModels, Models
    from rationai.resources.pipelines import AsyncPipelines, Pipelines
    from rationai.resources.qc import AsyncQualityControl, QualityControl


DEFAULT_MODEL_SERVICE_URL = (
    "http://rayservice-model-control-plane.rationai-jobs-ns.svc.cluster.local:8080"
)


class Client(httpx.Client):
    def __init__(
        self,
        *,
        base_url: URL | str = DEFAULT_MODEL_SERVICE_URL,
        qc_base_url: URL
        | str = "http://rayservice-qc-serve-svc.rationai-jobs-ns.svc.cluster.local:8000",
        timeout: TimeoutTypes = 100,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            base_url=base_url,
            timeout=timeout,
            follow_redirects=True,
            **kwargs,
        )
        self.qc_base_url = qc_base_url

    def __enter__(self) -> Self:
        super().__enter__()
        return self

    @cached_property
    def models(self) -> Models:
        from rationai.resources.models import Models

        return Models(self, base_url=self.base_url)

    @cached_property
    def qc(self) -> QualityControl:
        from rationai.resources.qc import QualityControl

        return QualityControl(self, base_url=self.qc_base_url)

    @cached_property
    def pipelines(self) -> Pipelines:
        from rationai.resources.pipelines import Pipelines

        return Pipelines(self, base_url=self.base_url)

    @cached_property
    def executions(self) -> Executions:
        from rationai.resources.executions import Executions

        return Executions(self, base_url=self.base_url)


class AsyncClient(httpx.AsyncClient):
    def __init__(
        self,
        *,
        base_url: URL | str = DEFAULT_MODEL_SERVICE_URL,
        qc_base_url: URL
        | str = "http://rayservice-qc-serve-svc.rationai-jobs-ns.svc.cluster.local:8000",
        timeout: TimeoutTypes = 100,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            base_url=base_url,
            timeout=timeout,
            follow_redirects=True,
            **kwargs,
        )
        self.qc_base_url = qc_base_url

    async def __aenter__(self) -> Self:
        await super().__aenter__()
        return self

    @cached_property
    def models(self) -> AsyncModels:
        from rationai.resources.models import AsyncModels

        return AsyncModels(self, base_url=self.base_url)

    @cached_property
    def qc(self) -> AsyncQualityControl:
        from rationai.resources.qc import AsyncQualityControl

        return AsyncQualityControl(self, base_url=self.qc_base_url)

    @cached_property
    def pipelines(self) -> AsyncPipelines:
        from rationai.resources.pipelines import AsyncPipelines

        return AsyncPipelines(self, base_url=self.base_url)

    @cached_property
    def executions(self) -> AsyncExecutions:
        from rationai.resources.executions import AsyncExecutions

        return AsyncExecutions(self, base_url=self.base_url)
