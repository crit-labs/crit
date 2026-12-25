# diffusion-gemma-model

The model plugin of DiffusionGemma checkpoints: config.json `model_type` `diffusion_gemma`.

A decoder that writes its reply a canvas of tokens at a time (`canvas_length`, 256 in the released checkpoint),
denoising the whole canvas over up to 48 passes. One set of weights reads in two ways:

- **Causally**, a prompt and every finished canvas, into the KV cache: Gemma 4's text decoder with its
  mixture-of-experts block (blocks between two RMSNorms each, attention with query, key and value norms at scale 1,
  sliding-window layers beside full ones of another head shape and rotary table, whose values are their key
  projection's rows, a mixture of experts beside a GELU-gated MLP, embeddings scaled by the square root of the hidden
  width, logits capped by a tanh).
- **Both ways**, a canvas: its tokens see each other and the sequence before them, a sliding layer's the last
  positions its window holds before the canvas. The layers scale their output by a scalar of their own there
  (`model.decoder.layers.N.layer_scalar`, where the causal reading takes `model.encoder.language_model.layers.N`'s),
  and the rows carry the expected embeddings of the pass before.

What a pass keeps, when a canvas settles and how it is conditioned is
[entropy-canvas](../../techniques/canvases/entropy-canvas/README.md)'s, its schedule the checkpoint's
generation_config.json.

What follows a reply token by token does not go with a canvas: the engine takes no drafter, and Core declares no
structured output and no forced calls for it (`decoding:canvas`). A request streams a canvas at a time. The
checkpoint's image encoder is left unread: the engine serves text only. Tool calls and the thought channel are formats
crit registers (`named-braces`, `thought-channel`), found from the chat template.

Scores ([crit_core.canvas](../../../inference/core/python/crit_core/canvas.py)) read a text as canvases with half
of their tokens replaced by noise, one pass each, so they measure what the engine computes when it decodes. They are
no autoregressive perplexity and compare only with the reference scored the same way.

A finished model plugin, built once and kept: `crit plugins add diffusion-gemma-model` copies it into an engine with
the models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves and the attention it needs (`needs`), the slots its step calls (`requires`), and the core it extends, whose options it takes |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind and FFN (`attention`, `auto`, `sandwich`; `auto`: `parallel-moe`), the canvas, the config values the reference assumes where config.json is silent, the rules that rename the checkpoint's tensors to the names the techniques read, and the tensors left unread |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [tests/](tests) | A small random checkpoint of the architecture served by an engine of this plugin: every pass of every canvas against the reference's logits, what a pass keeps and when a canvas ends against the reference's sampler and stopping rule, the scores, and the serving contracts, under transformers' names and a release's own |
