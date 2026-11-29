# Pipeline, execution and model types

Run inputs and outputs use explicit tagged dataclasses. In particular, an
inline string remains an inline value and is never guessed to be an artifact
path.

`PipelineRequest` contains inputs, input access, an optional `output_path` and
optional `parameters`. `parameters` sets some of the pipeline's parameters by
name; `PipelineInfo.parameters` lists the ones a run may set, each with its
JSON Schema and default, and the rest keep their defaults. model-service
refuses a request with a value the pipeline rejects (`InvalidRequestError`,
whose message names the parameter), and a scheduled execution reports every
parameter value it runs with in `Execution.parameters`. Omitting `output_path` uses
the pipeline's default destination.

An `Execution` names the pipeline it runs (`pipeline_id`), the models
it calls (`models`) and the digest of the pipeline as model-service resolved
it when it accepted the execution (`pipeline_digest`). A failed execution's
`error.code` is one of `ExecutionErrorCode` unless an integration recorded a
code of its own.

API errors carry `request_id`, the id model-service's log lines name the
request by.

::: rationai.types.pipelines

::: rationai.types.executions

::: rationai.types.models
