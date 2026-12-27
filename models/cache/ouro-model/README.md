# ouro-model

The model plugin of Ouro checkpoints: config.json `model_type` `ouro`.

A decoder of blocks between two norms (`attention`, `swiglu`, `sandwich`) whose whole stack runs `total_ut_steps` times over the same weights, each pass with its own keys and values and the decoder's final norm after it ([pass-norm](../../techniques/seams/pass-norm/README.md)). Every token runs every pass: a config whose `early_exit_threshold` is under 1.0, or that names an `early_exit_step`, is refused. The reference in its tests is the release's rule written over transformers' decoder layers, since transformers has no such model.

A finished model plugin, built once and kept: `crit plugins add ouro-model` copies it into an engine with the models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), and the core it extends, whose options it takes |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind and FFN, the residual, the loop (its seam and what its later passes read), the config values the reference assumes where config.json is silent, and the config values it computes (`requires`) |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [tests/](tests) | A small random checkpoint of the architecture served by an engine of this plugin, against the reference's log-probabilities and greedy choices |
