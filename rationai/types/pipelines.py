"""Pipelines: what the catalog lists, what a run sends and what it returns."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Literal

from rationai.types._parse import JsonValue, ensure_json, mapping, string, strings


class InputKind(StrEnum):
    SHARED_PATH = "shared_path"
    PROVIDER = "provider"


class OutputKind(StrEnum):
    INLINE = "inline"
    SHARED_ARTIFACT = "shared_artifact"


@dataclass(frozen=True, slots=True)
class SharedPathInput:
    """A file on the storage model-service shares, relative to its root.

    Attributes:
        path: The file's path, resolved on the server.
    """

    path: str
    kind: Literal[InputKind.SHARED_PATH] = InputKind.SHARED_PATH


@dataclass(frozen=True, slots=True)
class ProviderInput:
    """An input an integration such as EMPAIA supplies by name.

    Attributes:
        name: The integration's name for it.
    """

    name: str
    kind: Literal[InputKind.PROVIDER] = InputKind.PROVIDER


type RunInput = SharedPathInput | ProviderInput


@dataclass(frozen=True, slots=True)
class InputAccess:
    """How model-service reaches the inputs, e.g. shared storage and its root.

    Attributes:
        kind: The access kind, e.g. "shared_storage".
        state: What that kind needs, e.g. `{"root": "/mnt/shared"}`.
    """

    kind: str
    state: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class PipelineRequest:
    """The inputs of one pipeline run, their access, settings and output path.

    The pipeline names the models it calls, so a request names none.
    `configuration` changes some of the pipeline's settings for this run (see
    `PipelineInfo.parameters`); the rest keep the pipeline's values.
    model-service checks them before it accepts the request, and a scheduled
    execution keeps them. `output_path` optionally places the output file.

    Attributes:
        inputs: The pipeline's inputs by name, e.g. "slide".
        input_access: How model-service reaches them.
        output_path: Where the output file goes; None for the default place.
        configuration: Settings that differ from the pipeline's.
    """

    inputs: dict[str, RunInput]
    input_access: InputAccess
    output_path: str | None = None
    configuration: dict[str, JsonValue] | None = None

    def to_dict(self) -> dict[str, object]:
        """The request body; the pipeline is in the URL.

        Returns:
            The JSON body.
        """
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
    """An output returned in the response itself.

    Attributes:
        value: The output.
    """

    value: JsonValue
    kind: Literal[OutputKind.INLINE] = OutputKind.INLINE


@dataclass(frozen=True, slots=True)
class SharedArtifact:
    """An output file on shared storage; `rationai.formats.read` opens it.

    Attributes:
        path: The file's path on the server.
        media_type: Its versioned media type, naming its data format.
    """

    path: str
    media_type: str | None = None
    kind: Literal[OutputKind.SHARED_ARTIFACT] = OutputKind.SHARED_ARTIFACT


type RunOutput = InlineOutput | SharedArtifact


@dataclass(frozen=True, slots=True)
class ModelRun:
    """What a model ran during a run.

    Attributes:
        digest: The model's declaration digest.
        weights_revision: The weights it loaded, e.g. `<repo>@<commit>`.
        execution_providers: What its runtime actually ran on: ONNX Runtime's
            providers in priority order, or the torch device.
    """

    digest: str
    weights_revision: str
    execution_providers: list[str]


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """What a run produced.

    Attributes:
        outputs: Each output by the name the pipeline gives it.
        models: What each model the pipeline called ran, by
            model ID; empty for a pipeline that calls none.
    """

    outputs: dict[str, RunOutput]
    models: dict[str, ModelRun]

    @classmethod
    def from_dict(cls, value: object) -> PipelineResult:
        """Parse a run result from the API.

        Args:
            value: The decoded JSON object.

        Returns:
            The result.

        Raises:
            ValueError: If the object is not a run result.
        """
        values = mapping(value, "result")
        outputs = mapping(values.get("outputs"), "result outputs")
        models = mapping(values.get("models"), "result models")
        return cls(
            {name: _output(output) for name, output in outputs.items()},
            {model_id: _model_run(ran) for model_id, ran in models.items()},
        )


@dataclass(frozen=True, slots=True)
class PipelineInput:
    """A pipeline input, as the catalog lists it.

    Attributes:
        required: Whether a run must give it.
    """

    required: bool


@dataclass(frozen=True, slots=True)
class PipelineOutput:
    """A pipeline output, as the catalog lists it.

    Attributes:
        kind: How it is returned; a file on shared storage today.
        format: The data format's name, e.g. "score_grid".
        media_type: The format's versioned media type.
    """

    kind: OutputKind
    format: str
    media_type: str


@dataclass(frozen=True, slots=True)
class PipelineParameter:
    """A pipeline parameter, as the catalog lists it.

    Attributes:
        schema: The JSON Schema of its values: type, limits and description.
        default: The value a run uses unless it sets one.
    """

    schema: dict[str, JsonValue]
    default: JsonValue


@dataclass(frozen=True, slots=True)
class PipelineInfo:
    """A deployed pipeline: its inputs, output, parameters and models.

    Attributes:
        id: The pipeline ID, e.g. "prostate-heatmap".
        summary: What it does.
        inputs: What a run reads, by name.
        outputs: What a run writes: the pipeline's one output, by its name,
            with its data format.
        parameters: What a run may set, by name, each with its schema and
            default.
        models: The models it calls, in step order.
        providers: Where else it is offered (its file's `providers`), e.g. EMPAIA; empty for nowhere.
    """

    id: str
    summary: str
    inputs: dict[str, PipelineInput]
    outputs: dict[str, PipelineOutput]
    parameters: dict[str, PipelineParameter]
    models: list[str]
    providers: dict[str, JsonValue]

    @classmethod
    def from_dict(cls, value: object) -> PipelineInfo:
        """Parse a pipeline from `GET /v1/pipelines`.

        Args:
            value: The decoded JSON object.

        Returns:
            The pipeline.

        Raises:
            ValueError: If the object is not a pipeline.
        """
        values = mapping(value, "pipeline")
        return cls(
            id=string(values, "id"),
            summary=string(values, "summary"),
            inputs={
                name: _pipeline_input(item)
                for name, item in mapping(
                    values.get("inputs"), "pipeline inputs"
                ).items()
            },
            outputs={
                name: _pipeline_output(item)
                for name, item in mapping(
                    values.get("outputs"), "pipeline outputs"
                ).items()
            },
            parameters={
                name: _pipeline_parameter(item)
                for name, item in mapping(
                    values.get("parameters"), "pipeline parameters"
                ).items()
            },
            models=strings(values, "models"),
            providers=mapping(values.get("providers"), "pipeline providers"),
        )


def _pipeline_input(value: object) -> PipelineInput:
    required = mapping(value, "pipeline input").get("required")
    if not isinstance(required, bool):
        raise ValueError("pipeline input required must be a boolean")
    return PipelineInput(required)


def _pipeline_parameter(value: object) -> PipelineParameter:
    values = mapping(value, "pipeline parameter")
    default = values.get("default")
    ensure_json(default, "pipeline parameter default")
    return PipelineParameter(
        schema=mapping(values.get("schema"), "pipeline parameter schema"),
        default=default,
    )


def _pipeline_output(value: object) -> PipelineOutput:
    values = mapping(value, "pipeline output")
    try:
        kind = OutputKind(string(values, "kind"))
    except ValueError as error:
        raise ValueError("pipeline output has an unknown kind") from error
    return PipelineOutput(
        kind=kind,
        format=string(values, "format"),
        media_type=string(values, "media_type"),
    )


def _output(value: object) -> RunOutput:
    values = mapping(value, "output")
    kind = values.get("kind")
    if kind == OutputKind.INLINE:
        inline_value = values.get("value")
        ensure_json(inline_value, "inline output")
        return InlineOutput(inline_value)
    if kind == OutputKind.SHARED_ARTIFACT:
        media_type = values.get("media_type")
        if media_type is not None and not isinstance(media_type, str):
            raise ValueError("shared artifact media_type must be a string or null")
        return SharedArtifact(string(values, "path"), media_type)
    raise ValueError("output has an unknown kind")


def _model_run(value: object) -> ModelRun:
    values = mapping(value, "model run")
    return ModelRun(
        digest=string(values, "digest"),
        weights_revision=string(values, "weights_revision"),
        execution_providers=strings(values, "execution_providers"),
    )
