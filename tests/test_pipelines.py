from __future__ import annotations

import json
import unittest
from datetime import datetime

import httpx

import rationai
from rationai.types import (
    ExecutionStatus,
    InlineOutput,
    InputAccess,
    ModelRun,
    OutputKind,
    PipelineInput,
    PipelineOutput,
    PipelineParameter,
    PipelineRequest,
    PipelineResult,
    SharedArtifact,
    SharedPathInput,
)


SCORE_GRID = "application/vnd.rationai.score-grid+npz; version=1"

# What POST /v1/pipelines/prostate-heatmap/run answers: its one output and
# what its model ran.
RESULT = {
    "outputs": {
        "heatmap": {
            "kind": "shared_artifact",
            "path": "/shared/outputs/heatmap.npz",
            "media_type": SCORE_GRID,
        },
    },
    "models": {
        "prostate-classifier-1": {
            "digest": "d1e2f3",
            "weights_revision": "file:///weights/prostate.onnx@sha256:abc",
            "execution_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        }
    },
}


def execution_body(
    *, status: str = "queued", result: object = None, error: object = None
) -> dict[str, object]:
    return {
        "id": "execution-1",
        "pipeline_id": "prostate-heatmap",
        "models": ["prostate-classifier-1"],
        "pipeline_digest": "a1b2c3",
        "status": status,
        "parameters": {"stride_fraction": 1.0},
        "result": result,
        "error": error,
        "provider_pending": False,
    }


def api_error(code: str, status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code,
        json={
            "detail": {
                "code": code,
                "message": f"safe {code}",
                "retryable": code == "scheduling_unavailable",
            }
        },
        headers={"Retry-After": "0"},
    )


def heatmap_request() -> PipelineRequest:
    return PipelineRequest(
        inputs={
            "slide": SharedPathInput("slides/input.svs"),
            "region_of_interest": SharedPathInput("masks/roi.tiff"),
        },
        input_access=InputAccess(kind="shared_storage", state={"root": "/shared"}),
        output_path="outputs/heatmap.npz",
        parameters={"stride_fraction": 1.0},
    )


# GET /v1/pipelines as model-service answers it for the prostate heatmap.
PROSTATE_HEATMAP = {
    "id": "prostate-heatmap",
    "summary": "Scores each tile of a prostate slide into a heatmap.",
    "inputs": {
        "slide": {"required": True},
        "region_of_interest": {"required": False},
    },
    "outputs": {
        "heatmap": {
            "kind": "shared_artifact",
            "format": "score_grid",
            "media_type": "application/vnd.rationai.score-grid+npz; version=1",
        }
    },
    "parameters": {
        "stride_fraction": {
            "schema": {
                "type": "number",
                "minimum": 0.05,
                "maximum": 1,
                "description": "How far apart tiles are.",
            },
            "default": 0.5,
        },
    },
    "models": ["prostate-classifier-1"],
    "providers": {},
}


class PipelineCatalogTests(unittest.TestCase):
    def test_pipelines_list_inputs_output_parameters_and_models(self) -> None:
        paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.path)
            return httpx.Response(200, json=[PROSTATE_HEATMAP])

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            (pipeline,) = client.pipelines.list()

        self.assertEqual(paths, ["/v1/pipelines"])
        self.assertEqual(pipeline.id, "prostate-heatmap")
        self.assertEqual(
            pipeline.inputs,
            {
                "slide": PipelineInput(required=True),
                "region_of_interest": PipelineInput(required=False),
            },
        )
        self.assertEqual(
            pipeline.outputs["heatmap"],
            PipelineOutput(
                kind=OutputKind.SHARED_ARTIFACT,
                format="score_grid",
                media_type="application/vnd.rationai.score-grid+npz; version=1",
            ),
        )
        self.assertEqual(
            pipeline.parameters,
            {
                "stride_fraction": PipelineParameter(
                    schema={
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 1,
                        "description": "How far apart tiles are.",
                    },
                    default=0.5,
                )
            },
        )
        self.assertEqual(pipeline.models, ["prostate-classifier-1"])
        self.assertEqual(pipeline.providers, {})


class PipelineRunTests(unittest.TestCase):
    def test_run_posts_the_request_without_a_model_and_parses_the_outputs(
        self,
    ) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=RESULT)

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            result = client.pipelines.run(
                "prostate-heatmap", heatmap_request(), run_timeout_seconds=30
            )

        (sent,) = captured
        self.assertEqual(
            (sent.method, sent.url.path), ("POST", "/v1/pipelines/prostate-heatmap/run")
        )
        body = json.loads(sent.content)
        deadline = datetime.fromisoformat(body.pop("deadline_at"))
        self.assertIsNotNone(deadline.tzinfo)
        self.assertEqual(
            body,
            {
                "inputs": {
                    "slide": {"kind": "shared_path", "path": "slides/input.svs"},
                    "region_of_interest": {
                        "kind": "shared_path",
                        "path": "masks/roi.tiff",
                    },
                },
                "input_access": {
                    "kind": "shared_storage",
                    "state": {"root": "/shared"},
                },
                "output_path": "outputs/heatmap.npz",
                "parameters": {"stride_fraction": 1.0},
            },
        )
        self.assertEqual(
            result.outputs["heatmap"],
            SharedArtifact("/shared/outputs/heatmap.npz", SCORE_GRID),
        )
        self.assertEqual(
            result.models,
            {
                "prostate-classifier-1": ModelRun(
                    digest="d1e2f3",
                    weights_revision="file:///weights/prostate.onnx@sha256:abc",
                    execution_providers=[
                        "CUDAExecutionProvider",
                        "CPUExecutionProvider",
                    ],
                )
            },
        )

    def test_an_inline_output_carries_its_value(self) -> None:
        result = PipelineResult.from_dict(
            {
                "outputs": {"summary": {"kind": "inline", "value": {"tiles": 42}}},
                "models": {},
            }
        )

        self.assertEqual(result.outputs, {"summary": InlineOutput({"tiles": 42})})
        self.assertEqual(result.models, {})

    def test_a_result_must_say_what_its_models_ran(self) -> None:
        ran: dict[str, object] = {
            "digest": "d1e2f3",
            "weights_revision": "local@1",
            "execution_providers": ["CPUExecutionProvider"],
        }
        broken_results: tuple[dict[str, object], ...] = (
            {"outputs": {}},
            {"outputs": {}, "models": {"m": ran | {"digest": ""}}},
            {
                "outputs": {},
                "models": {"m": ran | {"execution_providers": None}},
            },
        )
        for broken in broken_results:
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                PipelineResult.from_dict(broken)

    def test_optional_fields_are_left_out_of_the_body(self) -> None:
        bodies: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=RESULT)

        request = PipelineRequest(
            inputs={"slide": SharedPathInput("slide.svs")},
            input_access=InputAccess("shared_storage", {"root": "/shared"}),
        )
        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            client.pipelines.run("prostate-heatmap", request)

        self.assertNotIn("parameters", bodies[0])
        self.assertNotIn("output_path", bodies[0])


class PipelineErrorTests(unittest.TestCase):
    def test_api_errors_have_distinct_exception_types(self) -> None:
        cases = (
            ("unknown_pipeline", 404, rationai.UnknownPipelineError),
            ("invalid_request", 422, rationai.InvalidRequestError),
            (
                "pipeline_runner_backpressure",
                429,
                rationai.PipelineRunnerBackpressureError,
            ),
            (
                "pipeline_runner_unavailable",
                503,
                rationai.PipelineRunnerUnavailableError,
            ),
            ("schedule_conflict", 409, rationai.ScheduleConflictError),
            ("scheduling_unavailable", 503, rationai.SchedulingUnavailableError),
            ("unauthenticated", 401, rationai.UnauthenticatedError),
            ("forbidden", 403, rationai.ForbiddenError),
        )
        for code, status_code, error_type in cases:
            with (
                self.subTest(code=code),
                rationai.Client(
                    base_url="http://model-service",
                    transport=httpx.MockTransport(
                        lambda _request, code=code, status_code=status_code: api_error(
                            code, status_code
                        )
                    ),
                ) as client,
                self.assertRaises(error_type) as raised,
            ):
                client.pipelines.schedule(
                    "prostate-heatmap", heatmap_request(), idempotency_key="k"
                )
            self.assertEqual(raised.exception.code, code)

    def test_a_failed_run_keeps_its_code_and_names_the_request(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            response = api_error("model_contract_mismatch", 422)
            response.headers["X-Request-ID"] = "7f3c"
            return response

        with (
            rationai.Client(
                base_url="http://model-service", transport=httpx.MockTransport(handler)
            ) as client,
            self.assertRaises(rationai.RationAIAPIError) as raised,
        ):
            client.pipelines.run("prostate-heatmap", heatmap_request())

        self.assertEqual(raised.exception.code, "model_contract_mismatch")
        self.assertEqual(raised.exception.request_id, "7f3c")


class PipelineScheduleTests(unittest.TestCase):
    def test_schedule_names_the_pipeline_and_reports_its_identity(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                202, json={"execution": execution_body(), "created": True}
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            scheduled = client.pipelines.schedule(
                "prostate-heatmap",
                heatmap_request(),
                requested_timeout_seconds=600,
                idempotency_key="heatmap-001",
            )

        (sent,) = captured
        self.assertEqual(
            (sent.method, sent.url.path),
            ("POST", "/v1/pipelines/prostate-heatmap/schedule"),
        )
        self.assertEqual(sent.headers["idempotency-key"], "heatmap-001")
        body = json.loads(sent.content)
        self.assertEqual(body["requested_timeout_seconds"], 600)
        self.assertEqual(body["parameters"], {"stride_fraction": 1.0})
        self.assertNotIn("deadline_at", body)
        self.assertTrue(scheduled.created)
        self.assertEqual(scheduled.idempotency_key, "heatmap-001")
        execution = scheduled.execution
        self.assertEqual(execution.pipeline_id, "prostate-heatmap")
        self.assertEqual(execution.models, ["prostate-classifier-1"])
        self.assertEqual(execution.pipeline_digest, "a1b2c3")
        self.assertEqual(execution.status, ExecutionStatus.QUEUED)

    def test_generated_idempotency_key_is_reused_for_schedule_retry(self) -> None:
        payloads: list[dict[str, object]] = []
        keys: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payloads.append(json.loads(request.content))
            keys.append(request.headers["idempotency-key"])
            if len(payloads) == 1:
                return api_error("scheduling_unavailable", 503)
            return httpx.Response(
                202, json={"execution": execution_body(), "created": True}
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            scheduled = client.pipelines.schedule("prostate-heatmap", heatmap_request())

        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0], payloads[1])
        self.assertNotIn("idempotency_key", payloads[0])
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(scheduled.idempotency_key, keys[0])

    def test_a_repeated_key_reports_the_earlier_execution(self) -> None:
        with rationai.Client(
            base_url="http://model-service",
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200, json={"execution": execution_body(), "created": False}
                )
            ),
        ) as client:
            scheduled = client.pipelines.schedule(
                "prostate-heatmap", heatmap_request(), idempotency_key="again"
            )

        self.assertFalse(scheduled.created)


if __name__ == "__main__":
    unittest.main()
