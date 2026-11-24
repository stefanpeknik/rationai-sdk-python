from __future__ import annotations

import os
import time
import unittest
from uuid import uuid4

import rationai
from rationai.types import (
    ExecutionStatus,
    InputAccess,
    PipelineRequest,
    ProviderInput,
    SharedPathInput,
)


class PipelineIntegrationTests(unittest.TestCase):
    def test_run_and_schedule_return_equivalent_results(self) -> None:
        required = {
            name: os.environ.get(name)
            for name in (
                "RATIONAI_MODEL_SERVICE_URL",
                "RATIONAI_PIPELINE_SHARED_ROOT",
                "RATIONAI_PIPELINE_SLIDE_PATH",
            )
        }
        missing = tuple(name for name, value in required.items() if not value)
        if missing:
            self.skipTest("pipeline integration environment is not configured")
        service_url = required["RATIONAI_MODEL_SERVICE_URL"]
        shared_root = required["RATIONAI_PIPELINE_SHARED_ROOT"]
        slide_path = required["RATIONAI_PIPELINE_SLIDE_PATH"]
        # Optional: prostate-heatmap runs without a region of interest.
        roi_path = os.environ.get("RATIONAI_PIPELINE_ROI_PATH")
        assert service_url is not None
        assert shared_root is not None
        assert slide_path is not None
        timeout_seconds = int(
            os.environ.get("RATIONAI_PIPELINE_TIMEOUT_SECONDS", "3600")
        )
        pipeline_id = os.environ.get("RATIONAI_TEST_PIPELINE", "prostate-heatmap")
        inputs: dict[str, SharedPathInput | ProviderInput] = {
            "slide": SharedPathInput(slide_path)
        }
        if roi_path:
            inputs["region_of_interest"] = SharedPathInput(roi_path)
        request = PipelineRequest(
            inputs=inputs,
            output_path=f"outputs/sdk-integration-{uuid4()}.npz",
            input_access=InputAccess(
                kind="shared_storage",
                state={"root": shared_root},
            ),
        )

        with rationai.Client(base_url=service_url) as client:
            synchronous = client.pipelines.run(
                pipeline_id,
                request,
                run_timeout_seconds=timeout_seconds,
            )
            scheduled = client.pipelines.schedule(
                pipeline_id,
                request,
                requested_timeout_seconds=timeout_seconds,
                idempotency_key=f"sdk-integration-{uuid4()}",
            )
            deadline = time.monotonic() + timeout_seconds
            execution = scheduled.execution
            while (
                execution.status in {ExecutionStatus.QUEUED, ExecutionStatus.RUNNING}
                and time.monotonic() < deadline
            ):
                time.sleep(2)
                execution = client.executions.get(execution.id)

        self.assertEqual(execution.status, ExecutionStatus.SUCCEEDED)
        self.assertEqual(execution.pipeline_id, pipeline_id)
        self.assertEqual(execution.result, synchronous)


if __name__ == "__main__":
    unittest.main()
