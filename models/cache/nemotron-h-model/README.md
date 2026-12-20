# nemotron-h-model

The model plugin of Nemotron-H checkpoints: config.json `model_type` `nemotron_h` and `nemotron_h_omni`.

A hybrid decoder whose every layer is one block behind one RMSNorm, joined into one residual stream: Mamba-2 mixers
(the state-space scan as the recurrence slot's linear rule, a gated group RMSNorm), grouped-query attention without
rotary positions, and mixtures of ungated relu^2 experts in a latent width where the checkpoint stores one (fc1_latent_proj down,
fc2_latent_proj back; Nano 3 and Cascade 3 store none and run them in the hidden width) beside a shared relu^2 MLP, routed by sigmoid scores with a correction bias. Its multi-token-prediction layer
(an attention sublayer then an experts sublayer) drafts.

A finished model plugin, built once and kept: `crit plugins add nemotron-h-model` copies it into an engine with the
models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`: the recurrence slot for Mamba-2, the router and experts for the MoE layers), the draft heads it provides, and the core it extends, whose options it takes |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind (`mamba2`, `nope-attention`, `latent-moe`), the `nemotron-h` residual, the MTP draft layer, the config values the reference assumes where config.json is silent, the rules that rename the release's tensors (`language_model.`, `backbone.embeddings`), and the static FP8 scales it leaves unread |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [techniques/nemotron-h](techniques/nemotron-h/README.md) | The family's own pieces: the `nemotron-h` residual and the `mamba2`, `nope-attention`, `latent-moe` and `none` blocks |
| [tests/](tests) | Small random checkpoints served by an engine of this plugin against transformers' NemotronH, in transformers' names and in the release's own names that the layout's rules map back ([checkpoints.json](tests/checkpoints.json)), with the experts offloaded, on the host and CPU tiers, and its MTP layer drafting |
