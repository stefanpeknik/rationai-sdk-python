from __future__ import annotations

import unittest

import httpx

import rationai
from rationai.types import ExecutionErrorCode, ExecutionStatus
from tests.test_pipelines import (
    RESULT,
    api_error,
    execution_body,
    heatmap_request,
)


class ExecutionTests(unittest.TestCase):
    def test_get_and_cancel_report_the_pipeline_and_its_result(self) -> None:
        requests: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append((request.method, request.url.path))
            if request.url.path.endswith("missing"):
                return api_error("unknown_execution", 404)
            return httpx.Response(
                200, json=execution_body(status="succeeded", result=RESULT)
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            execution = client.executions.get("execution-1")
            cancelled = client.executions.cancel("execution-1")
            with self.assertRaises(rationai.UnknownExecutionError):
                client.executions.get("missing")

        self.assertEqual(execution.pipeline_id, "prostate-heatmap")
        self.assertEqual(execution.models, ["prostate-classifier-1"])
        self.assertEqual(execution.pipeline_digest, "a1b2c3")
        self.assertEqual(execution.parameters, {"stride_fraction": 1.0})
        self.assertEqual(execution.status, ExecutionStatus.SUCCEEDED)
        self.assertEqual(cancelled.result, execution.result)
        assert execution.result is not None
        self.assertEqual(
            execution.result.models["prostate-classifier-1"].digest, "d1e2f3"
        )
        self.assertEqual(
            requests,
            [
                ("GET", "/v1/executions/execution-1"),
                ("POST", "/v1/executions/execution-1/cancel"),
                ("GET", "/v1/executions/missing"),
            ],
        )

    def test_an_execution_without_its_pipeline_digest_is_refused(self) -> None:
        for digest in (None, ""):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                rationai.types.Execution.from_dict(
                    execution_body() | {"pipeline_digest": digest}
                )

    def test_failed_execution_exposes_error_and_provider_pending(self) -> None:
        execution = rationai.types.Execution.from_dict(
            execution_body(
                status="failed",
                error={"code": "model_contract_mismatch", "message": "digest differs"},
            )
            | {"provider_pending": True}
        )

        self.assertTrue(execution.finished)
        self.assertTrue(execution.provider_pending)
        assert execution.error is not None
        self.assertEqual(
            execution.error.code, ExecutionErrorCode.MODEL_CONTRACT_MISMATCH
        )

    def test_scheduler_and_run_failures_read_their_known_codes(self) -> None:
        # Wire values from model-service's ExecutionErrorCode and FailureCode.
        for code, known in (
            ("run_outcome_unknown", ExecutionErrorCode.RUN_OUTCOME_UNKNOWN),
            ("execution_deadline_exceeded", ExecutionErrorCode.DEADLINE_EXCEEDED),
            ("run_deadline_exceeded", ExecutionErrorCode.RUN_DEADLINE_EXCEEDED),
            ("input_unavailable", ExecutionErrorCode.INPUT_UNAVAILABLE),
            ("model_failed", ExecutionErrorCode.MODEL_FAILED),
        ):
            execution = rationai.types.Execution.from_dict(
                execution_body(status="failed", error={"code": code, "message": "x"})
            )
            assert execution.error is not None
            with self.subTest(code=code):
                self.assertEqual(execution.error.code, known)

    def test_run_and_scheduled_execution_have_equivalent_results(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/run"):
                return httpx.Response(200, json=RESULT)
            if request.url.path.endswith("/schedule"):
                return httpx.Response(
                    202, json={"execution": execution_body(), "created": True}
                )
            return httpx.Response(
                200, json=execution_body(status="succeeded", result=RESULT)
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            synchronous = client.pipelines.run("prostate-heatmap", heatmap_request())
            scheduled = client.pipelines.schedule("prostate-heatmap", heatmap_request())
            completed = client.executions.get(scheduled.execution.id)

        self.assertEqual(completed.result, synchronous)


if __name__ == "__main__":
    unittest.main()
