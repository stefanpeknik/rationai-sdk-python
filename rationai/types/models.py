"""The model catalog, as `GET /v1/models` lists it."""

from __future__ import annotations

from dataclasses import dataclass

from rationai.types._parse import JsonValue, mapping, string, strings


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """A model: what it computes and the pipelines that call it.

    Attributes:
        id: The model's ID, e.g. "virchow2".
        declaration: Its model file as deployed: loader, runtime,
            `input` (type, shape and mpp), `output`, batching and resources.
        digest: What decides its outputs; an execution's pipeline was
            resolved against it.
        pipelines: IDs of the deployed pipelines that call it.
    """

    id: str
    declaration: dict[str, JsonValue]
    digest: str
    pipelines: list[str]

    @classmethod
    def from_dict(cls, value: object) -> ModelInfo:
        """Parse a model from `GET /v1/models`.

        Args:
            value: The decoded JSON object.

        Returns:
            The model.

        Raises:
            ValueError: If the object is not a model.
        """
        values = mapping(value, "model")
        return cls(
            id=string(values, "id"),
            declaration=mapping(values.get("declaration"), "model declaration"),
            digest=string(values, "digest"),
            pipelines=strings(values, "pipelines"),
        )
