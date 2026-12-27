# iquest-loopcoder-model

The model plugin of IQuest-Coder Loop checkpoints: config.json `model_type` `iquestloopcoder`.

A pre-norm decoder (`attention`, `swiglu`, `pre-norm`) whose whole stack runs `loop_num` times over the same weights, a pass's rows going into the next as they are. The first pass keeps the keys and values of the whole text, a later one only its last `loop_window_size` positions, and reads both ([pass-attention](../../techniques/mixers/pass-attention/README.md)). The reference in its tests is the release's rule written over transformers' decoder layers, since transformers has no such model. LoopCoder-V2 (`iquestpltcoder`) is another architecture, whose code is not published: crit refuses its loop settings.

A finished model plugin, built once and kept: `crit plugins add iquest-loopcoder-model` copies it into an engine with the models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), and the core it extends, whose options it takes |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind and FFN, the residual, the loop (its seam and what its later passes read), the config values the reference assumes where config.json is silent, and the config values it computes (`requires`) |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [tests/](tests) | A small random checkpoint of the architecture served by an engine of this plugin, against the reference's log-probabilities and greedy choices |
