from __future__ import annotations

import unittest

import httpx

import rationai
from rationai.types import ModelInfo


# GET /v1/models/prostate-classifier-1 as model-service answers it.
PROSTATE_CLASSIFIER = {
    "id": "prostate-classifier-1",
    "declaration": {
        "weights": {"use": "mlflow", "uri": "mlflow-artifacts:/169/model.onnx"},
        "runtime": {"use": "onnx", "tensorrt": True},
        "input": {"tile_size": 512, "mpp": 0.468},
        "output": {"kind": "scores", "channels": 1, "size": 1, "range": [0, 1]},
    },
    "digest": "10a8ee8a2b15a8e79d1e304eddf97b0ec8243c1dbd27bf94054ba3e4f256e557",
    "analyses": ["prostate-heatmap"],
}


class ModelCatalogTests(unittest.TestCase):
    def test_served_models_list_their_declaration_digest_and_analyses(self) -> None:
        paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.path)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json=[PROSTATE_CLASSIFIER])
            if request.url.path == "/v1/models/prostate-classifier-1":
                return httpx.Response(200, json=PROSTATE_CLASSIFIER)
            return httpx.Response(
                404,
                json={
                    "detail": {
                        "code": "unknown_model",
                        "message": "unknown model",
                        "retryable": False,
                    }
                },
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            (listed,) = client.models.list()
            single = client.models.get("prostate-classifier-1")
            with self.assertRaises(rationai.UnknownModelError):
                client.models.get("missing")

        self.assertEqual(single, listed)
        self.assertEqual(listed.id, "prostate-classifier-1")
        self.assertEqual(listed.declaration["input"], {"tile_size": 512, "mpp": 0.468})
        self.assertEqual(listed.digest, PROSTATE_CLASSIFIER["digest"])
        self.assertEqual(listed.analyses, ["prostate-heatmap"])

    def test_a_model_without_its_declaration_or_digest_is_refused(self) -> None:
        for field in ("declaration", "digest"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ModelInfo.from_dict(PROSTATE_CLASSIFIER | {field: None})


if __name__ == "__main__":
    unittest.main()
