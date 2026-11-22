# Quick start

## Sync vs Async clients

This SDK provides two clients:

- `rationai.Client` (sync): Uses blocking HTTP requests. Best for scripts, notebooks, CLIs, or when your code is already synchronous.
- `rationai.AsyncClient` (async): Uses non-blocking HTTP requests (`await`). Best when you already have an `asyncio` event loop (FastAPI, async workers) or you want to run many requests concurrently.

Both clients expose the same high-level resources:

- `client.models` for the read-only model catalog
- `client.qc` for quality control endpoints
- `client.slide` for slide-level operations (e.g. heatmaps)
- `client.analyses` for listing analyses and running them, immediately or scheduled
- `client.executions` for polling, waiting on and cancelling scheduled work

### What’s the actual difference?

- **Sync** calls (e.g. `client.models.list()`) block the current thread until the request completes.
- **Async** calls (e.g. `await client.models.list()`) yield control back to the event loop while the network request is in flight, so other tasks can run.

### Lifecycle (important)

- Prefer using context managers so connections are closed:
  - sync: `with rationai.Client(...) as client: ...`
  - async: `async with rationai.AsyncClient(...) as client: ...`
- If you don’t use `with`, call `client.close()` (sync) / `await client.aclose()` (async).

For details on what is sent over the wire, see: [How it works](../how-it-works.md).

For the full API reference, see the [reference documentation](../../reference/client.md).

## Synchronous client

```python
import rationai

with rationai.Client() as client:
    for analysis in client.analyses.list():
        print(analysis.id, analysis.models, list(analysis.outputs))
```

## Asynchronous client

```python
import asyncio
import rationai

async def main():
    async with rationai.AsyncClient() as client:
        model = await client.models.get("virchow2")
        print(model.declaration["input"], model.analyses)

asyncio.run(main())
```

To run a model over a slide, run an analysis that calls it; see
[Analyses](../../reference/resources/analyses.md). Single tiles go straight to
the model's Ray Serve ingress (`POST /<model-id>/`), not through the SDK.

## Common pitfalls

- **Forgetting to close clients**: prefer `with ...` / `async with ...`.

- **Too much async concurrency**: cap with a semaphore (start small like 4–16) to avoid server overload/timeouts.

- **Timeouts**: QC can take longer. Increase per-request timeout if needed.

- **QC and analysis paths are server-side**: `wsi_path` / `output_path` and analysis input paths must exist where the service runs.

## Configuration

You can override service URLs and timeouts:

```python
from rationai import Client

client = Client(
    base_url="http://localhost:8080",
    qc_base_url="http://localhost:8001",
    timeout=300,
)
```

Existing code can pass `models_base_url` instead of `base_url`; both configure
the same model-service origin. See [Analyses](../../reference/resources/analyses.md)
for a request example.

