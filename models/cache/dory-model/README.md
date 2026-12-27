# dory-model

The model plugin of Dory 1.0 checkpoints: config.json `model_type` `dory`.

The nGPT layers and the loop's rule are the family's own pieces ([techniques/dory](techniques/dory/README.md)). A release's config counts a layer's attention and MLP as a layer each; crit reads it a decoder layer (config_keys.json, `halves`), and the layout's names rules read its tensors (`layers.2n` the attention, `layers.2n+1` the MLP) as that layer's; a checkpoint transformers saved, whose layers are whole, reads too. A pass keeps keys and values of its own (`recurrent_kv_cache_mode` `per_loop`); `last_loop` is refused.

A finished model plugin, built once and kept: `crit plugins add dory-model` copies it into an engine with the models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), and the core it extends, whose options it takes |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind and FFN, the residual, the loop (its seam and what its later passes read), the config values the reference assumes where config.json is silent, and the config values it computes (`requires`) |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [tests/](tests) | A small random checkpoint of the architecture served by an engine of this plugin, against the reference's log-probabilities and greedy choices |
