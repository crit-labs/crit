# dory2-model

The model plugin of Nemotron-Labs Dory 2.0 checkpoints: config.json `model_type` `dory2`.

Every layer is a sublayer of one block: gated DeltaProduct, attention without positions, or a relu^2 MLP. The middle
`n_recurrent_layers` run `n_recurrent_loops` times over the same weights, each pass with its own state, keys and values
(`recurrent_kv_cache_mode` `per_loop`; `last_loop` is refused). The sublayers after the input block are conditioned on
the pass, which the family's own pieces ([techniques/dory2](techniques/dory2/README.md)) fold into each pass's norms and matrices.

The model drafts for itself: with a drafter that asks the model's draft head (greedy-head-drafter) and option `mtp`,
each draft is a pass of the model at one loop, 52 of the 124 sublayer applications of a full pass, over the states the
full model committed. It costs a prompt nothing, needs no other checkpoint and holds the matrices past the input block a
second time, in the encoding `mtp_encode` names. What a request emits stays the full model's.

The number of passes is the config's `n_recurrent_loops`, fixed for an engine.

A finished model plugin, built once and kept: `crit plugins add dory2-model` copies it into an engine with the models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), and the core it extends, whose options it takes |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind, the residual, the loop's seam and the config values it computes |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [tests/](tests) | A small random checkpoint served by an engine of this plugin, against a port of NVIDIA's vLLM implementation (`tests/reference`), under the release's names and a second spelling |
