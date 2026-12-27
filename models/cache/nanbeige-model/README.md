# nanbeige-model

The model plugin of looped Nanbeige checkpoints: config.json `model_type` `nanbeige`.

A pre-norm decoder (`attention`, `swiglu`, `pre-norm`) whose whole stack runs `num_loops` times over the same weights, each pass with its own keys and values. Between two passes the row takes the decoder's final norm ([pass-norm](../../techniques/seams/pass-norm/README.md)), unless `skip_loop_final_norm` is true. The reference in its tests is the release's rule written over transformers' decoder layers, since transformers has no such model.

A finished model plugin, built once and kept: `crit plugins add nanbeige-model` copies it into an engine with the models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), and the core it extends, whose options it takes |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind and FFN, the residual, the loop (its seam and what its later passes read), the config values the reference assumes where config.json is silent, and the config values it computes (`requires`) |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [tests/](tests) | A small random checkpoint of the architecture served by an engine of this plugin, against the reference's log-probabilities and greedy choices |
