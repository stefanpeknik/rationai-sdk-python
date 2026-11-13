# RationAI Python SDK

Python SDK for interacting with RationAI pathology image analysis services (model catalog, builders, durable executions and QC).

[Quick start](learn/get-started/quick-start.md)

[How it works](learn/how-it-works.md)

[API reference](reference/client.md)

## What you can do

- Browse deployed models via `client.models` and run them over slides via `client.builders`.
- Run quality-control workflows via `client.qc`.
- Choose sync (`Client`) or async (`AsyncClient`) depending on your app.

## Minimal examples

### Model example

```python
import rationai

with rationai.Client() as client:
	for model in client.models.list():
		print(model.id, model.builders)
```

### QC example

```python
import rationai

with rationai.Client() as client:
	xopat_url = client.qc.check_slide(
		wsi_path="/data/slides/slide.svs",
		output_path="/data/qc-output/slide-001",
	)
	print(xopat_url)
```
