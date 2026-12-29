# glm5-next-model

The model plugin of GLM-5.3-Flash checkpoints: config.json `model_type` `glm5_next_text`, and `glm5_next`, the
multimodal release whose text model it serves.

A hybrid decoder over four residual streams joined by manifold-constrained hyper-connections (each block reads a row
mixed from the streams, and the streams take its output and a doubly stochastic mix of themselves, Sinkhorn-normalised):
Kimi delta attention layers (a decay a key channel of the recurrent state) and, every fourth layer, multi-head latent
attention without positions whose indexer scores pools of four positions and keeps the best within its budget. Dense
clamped SwiGLU MLPs on the first layers, then a mixture of clamped SwiGLU experts routed by sigmoid scores and a bias,
with a shared expert. It drafts from the release's MTP layer (safetensors, or GGUF's nextn block).

A model plugin built for an engine of GLM-5.3-Flash and kept: `crit plugins add glm5-next-model` copies it into an
engine with the models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that
core mounts. Its recurrence slot is
[recurrent-state-recovery](../../../inference/techniques/recurrence/recurrent-state-recovery/README.md), whose pools
keep a decay a key row for it (`decays_keys`).

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), the core it extends, and the sparse-indexer kernel its indexer uses where it builds |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind (`kimi-delta`, `glm5-latent-attention`) and FFN (`auto`), the [hyper-streams](../../techniques/residuals/hyper-streams/README.md) residual, the draft layer, the config values the reference assumes where config.json is silent, and the GGUF converter's renames and transforms (architecture `glm5-next`) |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [techniques/glm5next](techniques/glm5next/README.md) | The family's own pieces: kimi-delta, glm5-latent-attention |
| [tests/](tests) | Small random checkpoints served by an engine of this plugin against transformers' glm5_next_text log-probabilities and greedy choices: dense attention, the indexer within a small budget, the checkpoint written as GGUF and under other tensor names, and drafting from an MTP layer against plain decoding ([checkpoints.json](tests/checkpoints.json)) |
