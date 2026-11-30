# RationAI Python SDK

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen)](https://rationai.github.io/rationai-sdk-python/)

Python SDK for interacting with RationAI pathology image analysis services. This library provides synchronous and asynchronous clients for the model catalog, pipelines (whole-slide jobs that call models), durable executions, readers for pipeline outputs, and quality control operations.

## Documentation

Comprehensive documentation is available at **[rationai.github.io/rationai-sdk-python](https://rationai.github.io/rationai-sdk-python/)**.

## Features

- **Model catalog**: List models with `client.models.list()` or describe one with `client.models.get(model_id)`: its declaration, digest and the pipelines that call it.
- **Quality Control**: Automated quality checks for Whole Slide Images (WSI).
- **Pipelines**: Run a pipeline (e.g. `prostate-heatmap`, `virchow2-embeddings`), synchronously with `client.pipelines.run` or as durable work you poll later with `client.pipelines.schedule`. List them with `client.pipelines.list()`.
- **Output readers**: Open `score_grid` and `embedding_table` outputs with `rationai.formats.read`; unknown format versions are refused.
- **Concurrency**: Built-in async support for high-throughput processing.

## Requirements

- Python 3.12 or higher

## Installation

Install the package directly from GitHub:

```bash
pip install git+https://github.com/RationAI/rationai-sdk-python.git
```

Reading `embedding_table` outputs needs `h5py`, from the `hdf5` extra:

```bash
pip install "rationai-sdk[hdf5] @ git+https://github.com/RationAI/rationai-sdk-python.git"
```

## Quick Start

```python
import rationai
from rationai import formats
from rationai.types import PipelineRequest, InputAccess, SharedPathInput

request = PipelineRequest(
    inputs={"slide": SharedPathInput("slides/input.svs")},
    input_access=InputAccess(kind="shared_storage", state={"root": "/shared"}),
)

with rationai.Client() as client:
    for pipeline in client.pipelines.list():
        print(pipeline.id, pipeline.models, list(pipeline.parameters))
    heatmap = client.pipelines.run("prostate-heatmap", request).outputs["heatmap"]

grid = formats.read(heatmap.path, heatmap.media_type)
print(grid.values.shape, grid.cell_size)
```

Paths are resolved on the server's shared storage. To run a model over a
whole slide, run a pipeline that calls it (`client.pipelines.run`, or
`client.pipelines.schedule` for durable work). Raw per-tile inference does not go through
model-service or this SDK: send the input straight to the model's Ray Serve ingress (`POST /<model-id>/`)
as one LZ4 frame of its declared dtype and shape (an image channels first,
`3,h,w`), with that shape in `x-input-shape`; the reply is one LZ4 frame of
float32 with its shape in `x-output-shape`.

For asynchronous usage, configuration options, and advanced features, please refer to the [documentation](https://rationai.github.io/rationai-sdk-python/).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
