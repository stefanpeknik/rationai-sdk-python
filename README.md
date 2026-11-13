# RationAI Python SDK

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen)](https://rationai.github.io/rationai-sdk-python/)

Python SDK for interacting with RationAI pathology image analysis services. This library provides synchronous and asynchronous clients for the model catalog, builders (whole-slide processing with a selected model), durable executions, and quality control operations.

## Documentation

Comprehensive documentation is available at **[rationai.github.io/rationai-sdk-python](https://rationai.github.io/rationai-sdk-python/)**.

## Features

- **Model catalog**: List deployed models with `client.models.list()` or describe one with `client.models.get(model_id)`.
- **Quality Control**: Automated QC workflows for Whole Slide Images (WSI).
- **Builders**: Run a builder (e.g. `heatmap`, `tile-embeddings`) with a chosen model, synchronously or as durable work you poll later. List builders with `client.builders.list()`.
- **Concurrency**: Built-in async support for high-throughput processing.

## Requirements

- Python 3.12 or higher

## Installation

Install the package directly from GitHub:

```bash
pip install git+https://github.com/RationAI/rationai-sdk-python.git
```

## Quick Start

```python
import rationai

with rationai.Client() as client:
    for model in client.models.list():
        print(model.id, model.contract, model.builders)
```

To run a model over a whole slide, use a builder (`client.builders.run` or
`client.builders.schedule`). Raw per-tile inference does not go through
model-service or this SDK: send the LZ4-compressed uint8 RGB tile straight to
the model's Ray Serve ingress (`POST /<model-id>/`).

For asynchronous usage, configuration options, and advanced features, please refer to the [documentation](https://rationai.github.io/rationai-sdk-python/).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
