# Builder types

Builder inputs and outputs use explicit tagged dataclasses. In particular, an
inline string remains an inline value and is never guessed to be an artifact
path.

`BuilderRequest` contains inputs, input access, an optional `output_path` and
optional `configuration`. `configuration` changes some of the builder's
settings; `BuilderInfo.configuration_schema` lists the ones a request may
change, with their descriptions, and the rest keep the builder's defaults.
model-service refuses a request with a setting the builder rejects
(`InvalidRequestError`, whose message names the setting), and a scheduled
execution reports every setting it runs with in `Execution.configuration`.
Omitting `output_path` uses the builder's default destination.

API errors carry `request_id`, the id model-service's log lines name the
request by.

::: rationai.types.builders
