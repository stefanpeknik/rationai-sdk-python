# Executions

Execution polling exposes only `queued`, `running`, `succeeded`, `failed`, and
`cancelled`. A normalized result is available after success; failures expose a
safe structured error. `lookup` and `wait` fetch up to 1000 executions per
request. There is no result download: a succeeded execution carries its
builder outputs in `Execution.result`, and `Execution.provider_pending` stays
true while a failure or cancellation is still being reported to the submitting
integration.

## `rationai.resources.executions.Executions`

::: rationai.resources.executions.Executions

## `rationai.resources.executions.AsyncExecutions`

::: rationai.resources.executions.AsyncExecutions
