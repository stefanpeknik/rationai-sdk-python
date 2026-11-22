"""The served-model catalog, as `GET /v1/models` lists it."""

from __future__ import annotations

from dataclasses import dataclass

from rationai.types._parse import JsonValue, mapping, optional_string, string, strings


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """A served model: what it computes and the analyses that call it.

    Attributes:
        id: The served model's ID, e.g. "virchow2".
        declaration: Its served-model file as deployed: weights, runtime,
            `input` (tile size and mpp), `output`, batching and resources.
            None for a model model-service has not migrated yet.
        digest: What decides its outputs; an execution's analysis was
            resolved against it. None for a model not migrated yet.
        analyses: IDs of the deployed analyses that call it.
    """

    id: str
    declaration: dict[str, JsonValue] | None
    digest: str | None
    analyses: list[str]

    @classmethod
    def from_dict(cls, value: object) -> ModelInfo:
        """Parse a served model from `GET /v1/models`.

        Args:
            value: The decoded JSON object.

        Returns:
            The model.

        Raises:
            ValueError: If the object is not a served model.
        """
        values = mapping(value, "model")
        declaration = values.get("declaration")
        return cls(
            id=string(values, "id"),
            declaration=(
                None
                if declaration is None
                else mapping(declaration, "model declaration")
            ),
            digest=optional_string(values, "digest"),
            analyses=strings(values, "analyses"),
        )
