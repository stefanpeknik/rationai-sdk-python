# Models

`client.models` reads the catalog of models (`list` and `get`): each
model's declaration (its model file as deployed, with `input` giving the
type, shape and mpp it takes), its digest and the pipelines that call it.

`infer` runs one input through a model on its Ray Serve route,
`POST {serve_base_url}/<model-id>/`, and returns the float32 output. The
array must have the dtype and shape the model declares under `input`; an
image is a channels-first uint8 `(3, height, width)` tile, and an
`(height, width, 3)` one is not turned around for you. Whole slides go
through pipelines.

```python
import numpy as np
from rationai import Client

with Client(serve_base_url="http://localhost:8000") as client:
    tile = np.zeros((3, 512, 512), dtype=np.uint8)
    score = client.models.infer("prostate-classifier-1", tile)
print(score.shape)  # (1, 1, 1)
```

## `rationai.resources.models.Models`

::: rationai.resources.models.Models

## `rationai.resources.models.AsyncModels`

::: rationai.resources.models.AsyncModels
