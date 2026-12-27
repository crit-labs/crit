# glm5-4-model

The model plugin of GLM-5.4 checkpoints: config.json `model_type` `glm_loop_text`, `glm_loop`.

The text decoder of GLM-5.4: `loop_prelude_layers`, then `loop_layers` run `loop_cycles` times, then `loop_coda_layers`, every pass of the loop damped by a gate of its own ([damp](../../techniques/seams/damp/README.md)). Its attention is latent, over the `index_topk` positions an indexer picks, which the layers after it share; a later pass reads the first pass's rows at the positions picked then beside its own last `loop_swa_window`, in one softmax ([token-indexed-latent-attention](../../techniques/mixers/token-indexed-latent-attention/README.md)). The indexer's Hadamard turn is left out: it changes no product. Text alone: images and the MTP layer are not read. A GPU reads the picks and the window through crit's kernel [latent-attention](../../../kernels/techniques/attention/latent-attention/README.md). The reference in its tests is the rule of transformers' `glm_loop` written over its GLM-5 modules, which transformers' releases have.

A finished model plugin, built once and kept: `crit plugins add glm5-4-model` copies it into an engine with the models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), and the core it extends, whose options it takes |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind and FFN, the residual, the loop (its seam and what its later passes read), the config values the reference assumes where config.json is silent, and the config values it computes (`requires`) |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [tests/](tests) | A small random checkpoint of the architecture served by an engine of this plugin, against the reference's log-probabilities and greedy choices |
