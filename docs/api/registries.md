# Registry names

Configuration refers to components by name — `{"name": "scale_to_unit_norm"}`,
`{"class": "TopKSAE"}`, `{"name": "warmup_cosine"}`. These are those names, in
full. They are also the names to pass `register()` if you are adding your own;
see [Custom autoencoders](../guides/custom-sae.md).

This page is generated from the registries and a test fails if it drifts, so it
is complete by construction rather than by maintenance.

## Autoencoders

Used in `saes[].sae.class`.

- `batchtopk`
- `batchtopksae`
- `jumprelu`
- `jumprelusae`
- `topk`
- `topksae`
- `vanilla`
- `vanillasae`


Aliases: `topk` and `topksae` are the same class.


## Transforms

Used in `saes[].transform[].name`.

- `cast_dtype`
- `compose`
- `drop_positions`
- `flatten`
- `identity`
- `mean_center`
- `running_standardize`
- `scale_to_unit_norm`
- `select_valid_tokens`


Applied in order. `compose` is implicit when you give a list.


## Losses

Used in `saes[].loss[].name`.

- `auxk`
- `composite`
- `l0`
- `reconstruction`
- `sparsity`


`composite` is implicit when you give a list. Omit `loss` entirely and each architecture picks a sensible default.


## Metrics

Used in `evaluators[].metrics[]`.

- `activation_frequency`
- `cosine_reconstruction`
- `dead_feature_fraction`
- `decoder_cosine_similarity`
- `explained_variance`
- `feature_orthogonality`
- `l0`
- `l1`
- `normalized_reconstruction_error`
- `reconstruction_mse`


## Schedules

Used in any coefficient or `lr_schedule`.

- `constant`
- `cosine`
- `linear`
- `warmup_cosine`


A bare number is a `constant`.


## Optimizers

Used in `saes[].optimizer.name`.

- `adam`
- `adamw`
- `rmsprop`
- `sgd`


## Timestep samplers

Used in `backbone.timestep_sampler.name`.

- `custom`
- `logit_normal`
- `uniform`


Diffusion backbones only.
