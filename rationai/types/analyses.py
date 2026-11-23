"""Analyses: what the catalog lists, what a run sends and what it returns."""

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
class AnalysisRequest:
    """The inputs of one analysis run, their access, settings and output path.

    The analysis names the served models it calls, so a request names none.
    `configuration` changes some of the analysis's settings for this run (see
    `AnalysisInfo.settings_schema`); the rest keep the analysis's values.
    model-service checks them before it accepts the request, and a scheduled
    execution keeps them. `output_path` optionally places the output file.

    Attributes:
        inputs: The analysis's inputs by name, e.g. "slide".
        input_access: How model-service reaches them.
        output_path: Where the output file goes; None for the default place.
        configuration: Settings that differ from the analysis's.
    """

    inputs: dict[str, RunInput]
    input_access: InputAccess
    output_path: str | None = None
    configuration: dict[str, JsonValue] | None = None

    def to_dict(self) -> dict[str, object]:
        """The request body; the analysis is in the URL.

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
class ServedModelRun:
    """What a served model ran during a run.

    Attributes:
        digest: The served model's declaration digest.
        weights_revision: The weights it loaded, e.g. `<repo>@<commit>`.
        execution_providers: What its runtime actually ran on: ONNX Runtime's
            providers in priority order, or the torch device.
    """

    digest: str
    weights_revision: str
    execution_providers: list[str]


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """What a run produced.

    Attributes:
        outputs: Each output by the name the analysis gives it.
        served_models: What each served model the analysis called ran, by
            served-model ID; empty for an analysis that calls none.
    """

    outputs: dict[str, RunOutput]
    served_models: dict[str, ServedModelRun]

    @classmethod
    def from_dict(cls, value: object) -> AnalysisResult:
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
        served_models = mapping(values.get("served_models"), "result served_models")
        return cls(
            {name: _output(output) for name, output in outputs.items()},
            {
                model_id: _served_model_run(ran)
                for model_id, ran in served_models.items()
            },
        )


@dataclass(frozen=True, slots=True)
class AnalysisInput:
    """An analysis input, as the catalog lists it.

    Attributes:
        required: Whether a run must give it.
    """

    required: bool


@dataclass(frozen=True, slots=True)
class AnalysisOutput:
    """An analysis output, as the catalog lists it.

    Attributes:
        kind: How it is returned; a file on shared storage today.
        format: The data format's name, e.g. "score_grid".
        media_type: The format's versioned media type.
    """

    kind: OutputKind
    format: str
    media_type: str


@dataclass(frozen=True, slots=True)
class AnalysisInfo:
    """A deployed analysis: its inputs, outputs, settings and served models.

    Attributes:
        id: The analysis ID, e.g. "prostate-heatmap".
        summary: What it does.
        inputs: What a run reads, by name.
        outputs: What a run writes, by name, each with its data format.
        settings: The per-run settings with the analysis's values.
        settings_schema: The JSON Schema of the `configuration` a run may
            send, with a description of each setting.
        models: The served models it calls, in step order.
        exposure: Where else it is offered, e.g. EMPAIA; empty for nowhere.
    """

    id: str
    summary: str
    inputs: dict[str, AnalysisInput]
    outputs: dict[str, AnalysisOutput]
    settings: dict[str, JsonValue]
    settings_schema: dict[str, JsonValue]
    models: list[str]
    exposure: dict[str, JsonValue]

    @classmethod
    def from_dict(cls, value: object) -> AnalysisInfo:
        """Parse an analysis from `GET /v1/analyses`.

        Args:
            value: The decoded JSON object.

        Returns:
            The analysis.

        Raises:
            ValueError: If the object is not an analysis.
        """
        values = mapping(value, "analysis")
        return cls(
            id=string(values, "id"),
            summary=string(values, "summary"),
            inputs={
                name: _analysis_input(item)
                for name, item in mapping(
                    values.get("inputs"), "analysis inputs"
                ).items()
            },
            outputs={
                name: _analysis_output(item)
                for name, item in mapping(
                    values.get("outputs"), "analysis outputs"
                ).items()
            },
            settings=mapping(values.get("settings"), "analysis settings"),
            settings_schema=mapping(
                values.get("settings_schema"), "analysis settings_schema"
            ),
            models=strings(values, "models"),
            exposure=mapping(values.get("exposure"), "analysis exposure"),
        )


def _analysis_input(value: object) -> AnalysisInput:
    required = mapping(value, "analysis input").get("required")
    if not isinstance(required, bool):
        raise ValueError("analysis input required must be a boolean")
    return AnalysisInput(required)


def _analysis_output(value: object) -> AnalysisOutput:
    values = mapping(value, "analysis output")
    try:
        kind = OutputKind(string(values, "kind"))
    except ValueError as error:
        raise ValueError("analysis output has an unknown kind") from error
    return AnalysisOutput(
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


def _served_model_run(value: object) -> ServedModelRun:
    values = mapping(value, "served model run")
    return ServedModelRun(
        digest=string(values, "digest"),
        weights_revision=string(values, "weights_revision"),
        execution_providers=strings(values, "execution_providers"),
    )
