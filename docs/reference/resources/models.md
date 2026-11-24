# Models

`client.models` reads the catalog of models (`list` and `get`): each
model's declaration (its model file as deployed, with `input` giving
tile size and mpp), its digest and the pipelines that call it. It does not run
models: whole slides go through pipelines, and single tiles go straight to the
model's Ray Serve ingress (`POST /<model-id>/`).

## `rationai.resources.models.Models`

::: rationai.resources.models.Models

## `rationai.resources.models.AsyncModels`

::: rationai.resources.models.AsyncModels
