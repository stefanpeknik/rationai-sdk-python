"""The read-only model catalog: `GET /v1/models` and `GET /v1/models/{model_id}`.

Raw per-tile inference does not go through model-service; send the tile to the
model's Ray Serve ingress (`POST /<model-id>/`) instead.
"""

from __future__ import annotations

from urllib.parse import quote

from httpx import USE_CLIENT_DEFAULT
from httpx._client import UseClientDefault
from httpx._types import TimeoutTypes

from rationai._resource import APIResource, AsyncAPIResource
from rationai.errors import raise_for_api_error
from rationai.types.builders import ModelInfo


class Models(APIResource):
    """Read the catalog of deployed models."""

    def list(
        self, *, timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT
    ) -> list[ModelInfo]:
        """List deployed models with their contracts and compatible builders.

        Args:
            timeout: HTTP timeout for the request.

        Returns:
            Every deployed model.
        """
        response = self._get("v1/models", timeout=timeout)
        raise_for_api_error(response)
        return [ModelInfo.from_dict(item) for item in response.json()]

    def get(
        self,
        model_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> ModelInfo:
        """Describe one deployed model.

        Args:
            model_id: Model ID, e.g. "virchow2".
            timeout: HTTP timeout for the request.

        Returns:
            The model's contract, parameters and compatible builders.

        Raises:
            UnknownModelError: If the model is not deployed.
        """
        response = self._get(_model_path(model_id), timeout=timeout)
        raise_for_api_error(response)
        return ModelInfo.from_dict(response.json())


class AsyncModels(AsyncAPIResource):
    """Read the catalog of deployed models without blocking the event loop."""

    async def list(
        self, *, timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT
    ) -> list[ModelInfo]:
        """List deployed models with their contracts and compatible builders.

        Args:
            timeout: HTTP timeout for the request.

        Returns:
            Every deployed model.
        """
        response = await self._get("v1/models", timeout=timeout)
        raise_for_api_error(response)
        return [ModelInfo.from_dict(item) for item in response.json()]

    async def get(
        self,
        model_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> ModelInfo:
        """Describe one deployed model.

        Args:
            model_id: Model ID, e.g. "virchow2".
            timeout: HTTP timeout for the request.

        Returns:
            The model's contract, parameters and compatible builders.

        Raises:
            UnknownModelError: If the model is not deployed.
        """
        response = await self._get(_model_path(model_id), timeout=timeout)
        raise_for_api_error(response)
        return ModelInfo.from_dict(response.json())


def _model_path(model_id: str) -> str:
    return f"v1/models/{quote(model_id, safe='')}"
