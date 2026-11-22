from __future__ import annotations

import unittest

import httpx

import rationai
from rationai.types import ExecutionStatus, SharedArtifact
from tests.test_analyses import (
    PROSTATE_HEATMAP,
    RESULT,
    execution_body,
    heatmap_request,
)
from tests.test_models import PROSTATE_CLASSIFIER


def model_service(requests: list[tuple[str, str]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        path = request.url.path
        if path.endswith("/v1/analyses"):
            return httpx.Response(200, json=[PROSTATE_HEATMAP])
        if path.endswith("/run"):
            return httpx.Response(200, json=RESULT)
        if path.endswith("/schedule"):
            return httpx.Response(
                202, json={"execution": execution_body(), "created": True}
            )
        if path.endswith("/cancel"):
            return httpx.Response(200, json=execution_body(status="cancelled"))
        if "/v1/executions/" in path:
            return httpx.Response(200, json=execution_body())
        return httpx.Response(200, json=PROSTATE_CLASSIFIER)

    return httpx.MockTransport(handler)


PREFIXED_CALLS = [
    ("GET", "/model-service/v1/models/prostate-classifier-1"),
    ("GET", "/model-service/v1/analyses"),
    ("POST", "/model-service/v1/analyses/prostate-heatmap/run"),
    ("POST", "/model-service/v1/analyses/prostate-heatmap/schedule"),
    ("GET", "/model-service/v1/executions/execution-1"),
    ("POST", "/model-service/v1/executions/execution-1/cancel"),
]


class ClientTests(unittest.TestCase):
    def test_every_resource_keeps_the_url_prefix(self) -> None:
        requests: list[tuple[str, str]] = []
        with rationai.Client(
            base_url="https://example.invalid/model-service/",
            transport=model_service(requests),
        ) as client:
            client.models.get("prostate-classifier-1")
            client.analyses.list()
            client.analyses.run("prostate-heatmap", heatmap_request())
            scheduled = client.analyses.schedule("prostate-heatmap", heatmap_request())
            client.executions.get(scheduled.execution.id)
            client.executions.cancel(scheduled.execution.id)

        self.assertEqual(requests, PREFIXED_CALLS)

    def test_conflicting_model_service_urls_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            rationai.Client(
                base_url="https://one.invalid/",
                models_base_url="https://two.invalid/",
            )
        with self.assertRaises(ValueError):
            rationai.AsyncClient(
                base_url="https://one.invalid/",
                models_base_url="https://two.invalid/",
            )


class AsyncClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_legacy_model_url_configures_every_async_resource(
        self,
    ) -> None:
        requests: list[tuple[str, str]] = []
        async with rationai.AsyncClient(
            models_base_url="https://example.invalid/model-service",
            transport=model_service(requests),
        ) as client:
            await client.models.get("prostate-classifier-1")
            (analysis,) = await client.analyses.list()
            result = await client.analyses.run("prostate-heatmap", heatmap_request())
            scheduled = await client.analyses.schedule(
                "prostate-heatmap", heatmap_request(), idempotency_key="async-request"
            )
            await client.executions.get(scheduled.execution.id)
            cancelled = await client.executions.cancel(scheduled.execution.id)

        self.assertEqual(requests, PREFIXED_CALLS)
        self.assertEqual(analysis.id, "prostate-heatmap")
        self.assertIsInstance(result.outputs["heatmap"], SharedArtifact)
        self.assertEqual(scheduled.idempotency_key, "async-request")
        self.assertEqual(scheduled.execution.analysis_id, "prostate-heatmap")
        self.assertEqual(cancelled.status, ExecutionStatus.CANCELLED)


if __name__ == "__main__":
    unittest.main()
