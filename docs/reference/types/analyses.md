# Analysis, execution and model types

Run inputs and outputs use explicit tagged dataclasses. In particular, an
inline string remains an inline value and is never guessed to be an artifact
path.

`AnalysisRequest` contains inputs, input access, an optional `output_path` and
optional `configuration`. `configuration` changes some of the analysis's
settings; `AnalysisInfo.settings_schema` lists the ones a run may change, with
their descriptions, and the rest keep the analysis's values. model-service
refuses a request with a setting the analysis rejects (`InvalidRequestError`,
whose message names the setting), and a scheduled execution reports every
setting it runs with in `Execution.configuration`. Omitting `output_path` uses
the analysis's default destination.

An `Execution` names the analysis it runs (`analysis_id`), the served models
it calls (`models`) and the digest of the analysis as model-service resolved
it when it accepted the execution (`analysis_digest`). An execution submitted
through the retired builder routes reads `analysis_digest=None`, and its
`analysis_id` is `<builder>:<model>` when no analysis matches it.

API errors carry `request_id`, the id model-service's log lines name the
request by.

::: rationai.types.analyses

::: rationai.types.executions

::: rationai.types.models
