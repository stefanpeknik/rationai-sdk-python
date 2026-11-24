# Pipelines

A pipeline is a deployed whole-slide job, such as `prostate-heatmap` or
`virchow2-embeddings`. It names the models it calls, so a request only
gives inputs, settings and an output path.

`client.pipelines.list()` lists the deployed pipelines: each one's inputs, its
outputs with their data formats, its settings with a JSON Schema of the ones a
run may change, and its models.

`client.pipelines.run` waits for the outputs on the request it opens.
`client.pipelines.schedule` returns a durable execution that can be recovered
through `client.executions`.

Both use the client's `base_url`. Scheduling sends an `Idempotency-Key`
header, generates the key when none is supplied, and reuses it for transport
or temporary availability retries. Pass an explicit key when a submission must
be recovered after restarting the client process.

Synchronous runs have no separate HTTP timeout by default; their absolute
run deadline is authoritative. Pass `timeout` explicitly when the client
transport should stop waiting sooner.

The example below requires the slide and ROI files to be visible to
model-service under `/shared`. Paths are resolved on the server, not on the
client machine.

```python
from rationai import Client, formats
from rationai.types import PipelineRequest, InputAccess, SharedPathInput

request = PipelineRequest(
    inputs={
        "slide": SharedPathInput("slides/input.svs"),
        "region_of_interest": SharedPathInput("masks/roi.tiff"),
    },
    output_path="outputs/heatmap.npz",
    input_access=InputAccess(kind="shared_storage", state={"root": "/shared"}),
    configuration={"stride_fraction": 1.0},
)

mode = "scheduled"  # Change to "immediate" to wait for the result instead.
with Client(base_url="http://localhost:8080") as client:
    if mode == "immediate":
        heatmap = client.pipelines.run("prostate-heatmap", request).outputs["heatmap"]
        grid = formats.read(heatmap.path, heatmap.media_type)
        print(grid.values.shape)
    else:
        scheduled = client.pipelines.schedule(
            "prostate-heatmap", request, idempotency_key="heatmap-001"
        )
        current = client.executions.get(scheduled.execution.id)
        print(current.status, current.pipeline_digest)
```

Use a distinct idempotency key for each new scheduled request. Reuse the same
key only to recover or replay that request. A scheduled result is available
through `client.executions.get(...)` after its status becomes `succeeded`.

## `rationai.resources.pipelines.Pipelines`

::: rationai.resources.pipelines.Pipelines

## `rationai.resources.pipelines.AsyncPipelines`

::: rationai.resources.pipelines.AsyncPipelines
