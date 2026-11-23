# RationAI Python SDK

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen)](https://rationai.github.io/rationai-sdk-python/)

Python SDK for interacting with RationAI pathology image analysis services. This library provides synchronous and asynchronous clients for the model catalog, analyses (whole-slide jobs that call served models), durable executions, readers for analysis outputs, and quality control operations.

## Documentation

Comprehensive documentation is available at **[rationai.github.io/rationai-sdk-python](https://rationai.github.io/rationai-sdk-python/)**.

## Features

- **Model catalog**: List served models with `client.models.list()` or describe one with `client.models.get(model_id)`: its declaration, digest and the analyses that call it.
- **Quality Control**: Automated quality checks for Whole Slide Images (WSI).
- **Analyses**: Run an analysis (e.g. `prostate-heatmap`, `virchow2-embeddings`), synchronously with `client.analyses.run` or as durable work you poll later with `client.analyses.schedule`. List them with `client.analyses.list()`.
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
from rationai.types import AnalysisRequest, InputAccess, SharedPathInput

request = AnalysisRequest(
    inputs={"slide": SharedPathInput("slides/input.svs")},
    input_access=InputAccess(kind="shared_storage", state={"root": "/shared"}),
)

with rationai.Client() as client:
    for analysis in client.analyses.list():
        print(analysis.id, analysis.models, list(analysis.outputs))
    heatmap = client.analyses.run("prostate-heatmap", request).outputs["heatmap"]

grid = formats.read(heatmap.path, heatmap.media_type)
print(grid.values.shape, grid.cell_size)
```

Paths are resolved on the server's shared storage. To run a model over a
whole slide, run an analysis that calls it (`client.analyses.run`, or
`client.analyses.schedule` for durable work). Raw per-tile inference does not go through
model-service or this SDK: send the LZ4-compressed uint8 RGB tile straight to
the model's Ray Serve ingress (`POST /<model-id>/`).

For asynchronous usage, configuration options, and advanced features, please refer to the [documentation](https://rationai.github.io/rationai-sdk-python/).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
