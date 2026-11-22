from __future__ import annotations

import unittest

import httpx

import rationai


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
    "contract": "spatial-scores",
    "parameters": {"tile_size": 512, "mpp": 0.468},
    "builders": ["heatmap"],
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
        assert listed.declaration is not None
        self.assertEqual(listed.declaration["input"], {"tile_size": 512, "mpp": 0.468})
        self.assertEqual(listed.digest, PROSTATE_CLASSIFIER["digest"])
        self.assertEqual(listed.analyses, ["prostate-heatmap"])

    def test_the_catalog_reads_without_the_builder_fields(self) -> None:
        served_only = {
            key: value
            for key, value in PROSTATE_CLASSIFIER.items()
            if key not in {"contract", "parameters", "builders"}
        }
        with rationai.Client(
            base_url="http://model-service",
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, json=[served_only])
            ),
        ) as client:
            (model,) = client.models.list()

        self.assertEqual(model.analyses, ["prostate-heatmap"])


if __name__ == "__main__":
    unittest.main()
