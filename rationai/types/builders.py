from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Literal


type JsonValue = (
    bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None
)


class ExecutionStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class InputKind(StrEnum):
    SHARED_PATH = "shared_path"
    PROVIDER = "provider"


class OutputKind(StrEnum):
    INLINE = "inline"
    SHARED_ARTIFACT = "shared_artifact"


@dataclass(frozen=True, slots=True)
class SharedPathInput:
    path: str
    kind: Literal[InputKind.SHARED_PATH] = InputKind.SHARED_PATH


@dataclass(frozen=True, slots=True)
class ProviderInput:
    name: str
    kind: Literal[InputKind.PROVIDER] = InputKind.PROVIDER


type BuilderInput = SharedPathInput | ProviderInput


@dataclass(frozen=True, slots=True)
class InputAccess:
    kind: str
    state: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class BuilderRequest:
    """Select a model and supply the builder's inputs and their access.

    `configuration` changes some of the builder's settings for this request (see
    `BuilderInfo.configuration_schema`); the rest keep the builder's defaults.
    model-service checks them before it accepts the request, and a scheduled
    execution keeps them. `output_path` optionally places the builder's artifact.
    """

    model_id: str
    inputs: dict[str, BuilderInput]
    input_access: InputAccess
    output_path: str | None = None
    configuration: dict[str, JsonValue] | None = None

    def to_dict(self) -> dict[str, object]:
        """The request body; the builder and model are in the URL."""
        body: dict[str, object] = {
            "inputs": {name: asdict(value) for name, value in self.inputs.items()},
            "input_access": asdict(self.input_access),
        }
        if self.output_path is not None:
            body["output_path"] = self.output_path
        if self.configuration is not None:
            body["configuration"] = self.configuration
        return body


@dataclass(frozen=True, slots=True)
class InlineOutput:
    value: JsonValue
    kind: Literal[OutputKind.INLINE] = OutputKind.INLINE


@dataclass(frozen=True, slots=True)
class SharedArtifact:
    path: str
    media_type: str | None = None
    kind: Literal[OutputKind.SHARED_ARTIFACT] = OutputKind.SHARED_ARTIFACT


type BuilderOutput = InlineOutput | SharedArtifact


@dataclass(frozen=True, slots=True)
class BuilderResult:
    outputs: dict[str, BuilderOutput]

    @classmethod
    def from_dict(cls, value: object) -> BuilderResult:
        mapping = _mapping(value, "builder result")
        outputs = _mapping(mapping.get("outputs"), "builder outputs")
        return cls({name: _output(output) for name, output in outputs.items()})


class ExecutionErrorCode(StrEnum):
    """Error codes model-service itself records on a failed execution.

    A builder may report its own codes too, so `ExecutionError.code` stays a
    plain string; compare it against these members for the known ones.
    """

    BUILDER_OUTCOME_UNKNOWN = "builder_outcome_unknown"
    PROVIDER_FINISH_OUTCOME_UNKNOWN = "provider_finish_outcome_unknown"
    PROCESSING_ATTEMPTS_EXHAUSTED = "processing_attempts_exhausted"
    PROVIDER_FINISH_ATTEMPTS_EXHAUSTED = "provider_finish_attempts_exhausted"
    DEADLINE_EXCEEDED = "execution_deadline_exceeded"
    UNKNOWN_MODEL = "unknown_model"
    INCOMPATIBLE_MODEL = "incompatible_model"
    PROTECTED_CONTEXT_UNREADABLE = "protected_context_unreadable"


@dataclass(frozen=True, slots=True)
class ExecutionError:
    """Why an execution failed, safe to show the caller.

    Attributes:
        code: Stable error code; see `ExecutionErrorCode` for the known ones.
        message: Human-readable explanation.
    """

    code: str
    message: str


@dataclass(frozen=True, slots=True)
class Execution:
    """A durable execution of a builder with a model.

    Attributes:
        id: Execution ID.
        builder_id: Builder that runs the execution.
        model_id: Model the builder uses.
        status: Current status.
        configuration: Every setting the builder runs with, fixed when the
            execution was accepted.
        result: Builder outputs once the execution succeeded.
        error: Failure details once the execution failed.
        provider_pending: True while a failure or cancellation has not yet
            been reported to the integration that submitted the execution.
    """

    id: str
    builder_id: str
    model_id: str
    status: ExecutionStatus
    configuration: dict[str, JsonValue] | None = None
    result: BuilderResult | None = None
    error: ExecutionError | None = None
    provider_pending: bool = False

    @property
    def finished(self) -> bool:
        """Whether the execution has reached a terminal status."""
        return self.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }

    @classmethod
    def from_dict(cls, value: object) -> Execution:
        """Parse an execution view from the API.

        Args:
            value: The decoded JSON object.

        Returns:
            The parsed execution.

        Raises:
            ValueError: If the object does not match the execution view.
        """
        mapping = _mapping(value, "execution")
        try:
            status = ExecutionStatus(_string(mapping, "status"))
        except ValueError as error:
            raise ValueError("execution has an unknown status") from error
        raw_configuration = mapping.get("configuration")
        raw_result = mapping.get("result")
        raw_error = mapping.get("error")
        provider_pending = mapping.get("provider_pending", False)
        if not isinstance(provider_pending, bool):
            raise ValueError("execution provider_pending must be a boolean")
        return cls(
            id=_string(mapping, "id"),
            builder_id=_string(mapping, "builder_id"),
            model_id=_string(mapping, "model_id"),
            status=status,
            configuration=(
                _mapping(raw_configuration, "execution configuration")
                if raw_configuration is not None
                else None
            ),
            result=(
                BuilderResult.from_dict(raw_result) if raw_result is not None else None
            ),
            error=_execution_error(raw_error) if raw_error is not None else None,
            provider_pending=provider_pending,
        )


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """A deployed model: its inference contract, parameters and usable builders."""

    id: str
    contract: str
    parameters: dict[str, JsonValue]
    builders: list[str]

    @classmethod
    def from_dict(cls, value: object) -> ModelInfo:
        mapping = _mapping(value, "model")
        parameters = _mapping(mapping.get("parameters"), "model parameters")
        builders = mapping.get("builders")
        if not isinstance(builders, list) or not all(
            isinstance(item, str) for item in builders
        ):
            raise ValueError("model builders must be a list of strings")
        return cls(
            id=_string(mapping, "id"),
            contract=_string(mapping, "contract"),
            parameters=parameters,
            builders=builders,
        )


@dataclass(frozen=True, slots=True)
class BuilderInfo:
    """A builder: the contract it accepts, its inputs and outputs and settings.

    Attributes:
        id: Builder ID, e.g. "heatmap".
        accepts: The inference contract of the models it takes.
        inputs: Its inputs by name, each with whether it is required and its
            media type.
        outputs: Its outputs by name, each with its kind.
        configuration: The builder's default settings.
        configuration_schema: The JSON Schema of the settings a request may
            change, with a description of each.
    """

    id: str
    accepts: str
    inputs: dict[str, JsonValue]
    outputs: dict[str, JsonValue]
    configuration: dict[str, JsonValue]
    configuration_schema: dict[str, JsonValue]

    @classmethod
    def from_dict(cls, value: object) -> BuilderInfo:
        mapping = _mapping(value, "builder")
        return cls(
            id=_string(mapping, "id"),
            accepts=_string(mapping, "accepts"),
            inputs=_mapping(mapping.get("inputs"), "builder inputs"),
            outputs=_mapping(mapping.get("outputs"), "builder outputs"),
            configuration=_mapping(mapping.get("configuration"), "configuration"),
            configuration_schema=_mapping(
                mapping.get("configuration_schema"), "configuration schema"
            ),
        )


@dataclass(frozen=True, slots=True)
class ScheduledExecution:
    execution: Execution
    created: bool
    idempotency_key: str

    @classmethod
    def from_dict(
        cls,
        value: object,
        *,
        idempotency_key: str,
    ) -> ScheduledExecution:
        mapping = _mapping(value, "schedule response")
        created = mapping.get("created")
        if not isinstance(created, bool):
            raise TypeError("schedule response created must be a boolean")
        return cls(
            execution=Execution.from_dict(mapping.get("execution")),
            created=created,
            idempotency_key=idempotency_key,
        )


def _output(value: object) -> BuilderOutput:
    mapping = _mapping(value, "builder output")
    kind = mapping.get("kind")
    if kind == OutputKind.INLINE:
        inline_value = mapping.get("value")
        _ensure_json(inline_value, "inline output")
        return InlineOutput(inline_value)
    if kind == OutputKind.SHARED_ARTIFACT:
        media_type = mapping.get("media_type")
        if media_type is not None and not isinstance(media_type, str):
            raise ValueError("shared artifact media_type must be a string or null")
        return SharedArtifact(_string(mapping, "path"), media_type)
    raise ValueError("builder output has an unknown kind")


def _execution_error(value: object) -> ExecutionError:
    mapping = _mapping(value, "execution error")
    return ExecutionError(_string(mapping, "code"), _string(mapping, "message"))


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object")
    return value


def _string(mapping: dict[str, Any], name: str) -> str:
    value = mapping.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _ensure_json(value: object, name: str) -> None:
    if value is None or isinstance(value, bool | int | float | str):
        return
    if isinstance(value, list):
        for item in value:
            _ensure_json(item, name)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _ensure_json(item, name)
        return
    raise ValueError(f"{name} must contain only JSON-compatible values")
