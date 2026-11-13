# Models

`client.models` reads the model catalog (`list` and `get`). It does not run
models: whole slides go through builders, and single tiles go straight to the
model's Ray Serve ingress (`POST /<model-id>/`).

## `rationai.resources.models.Models`

::: rationai.resources.models.Models

## `rationai.resources.models.AsyncModels`

::: rationai.resources.models.AsyncModels
