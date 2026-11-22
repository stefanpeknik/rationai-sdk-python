# Models

`client.models` reads the catalog of served models (`list` and `get`): each
model's declaration (its served-model file as deployed, with `input` giving
tile size and mpp), its digest and the analyses that call it. It does not run
models: whole slides go through analyses, and single tiles go straight to the
model's Ray Serve ingress (`POST /<model-id>/`).

## `rationai.resources.models.Models`

::: rationai.resources.models.Models

## `rationai.resources.models.AsyncModels`

::: rationai.resources.models.AsyncModels
