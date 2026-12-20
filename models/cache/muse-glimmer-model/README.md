# muse-glimmer-model

The model plugin of Muse Glimmer checkpoints: config.json `model_type` `muse_glimmer`, `muse_glimmer_text` (the text
decoder of the image-and-text release; its vision tower is not read).

A dense decoder of grouped-query attention and a SwiGLU MLP, in a repeating pattern of sliding-window and full
layers:

- **Blocks between two norms**, zero-centred RMSNorms (`1 + w`, the layout's `norm_offset` 1); the norms after each
  block at the config's own `post_norm_eps`. The embedding rows pass a weightless RMSNorm before layer 0, and the
  final norm has plain weights ([normed-sandwich](techniques/normed-sandwich/README.md)).
- **Attention with a gate projection of its own** (`gate_proj` beside `q_proj`, `k_proj`, `v_proj`, one stacked
  product), a sigmoid output gate, query and key norms without weights, the queries times `qk_scale_factor`; rotary
  positions on the sliding layers only, none on the full ones
  ([split-gated-attention](techniques/split-gated-attention/README.md)).
- **Logits** times `output_multiplier`, then capped by `final_logit_softcapping` (the models core's
  `logit_multiplier` and `logit_softcap`).

Its message format is in [tools.py](tools.py): the model writes its reasoning as a `to=self` message ended by
`<|eom|>`, then a header `<|start|>assistant to=user<|message|>` before its answer, and a tool call as a message to the
tool, `to=NAME<|message|>`, holding `<atem:function_calls>` with one `<atem:invoke name="...">` and an
`<atem:parameter name="...">` for each argument. The reasoning format drops the messages' headers from the reply
(Core's `ReasoningFormat.headers`).

The release's NVFP4 checkpoint (ModelOpt `MIXED_PRECISION`) stores the MLP as W4A4 NVFP4 and the attention, the
embedding table and the head as weight-only NVFP4 (no `input_scale`): the projections slot multiplies those weight
only, and the embeddings slot reads the table as stored. Meta's DFlash 2 companion drafter
(`...-assistant`, a `DFlash2DraftModel`) is read by Core's drafter reader; the plugin provides the hidden-state taps
the dflash-drafter technique reads.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), the core it extends and its two techniques' sources |
| [layout.json](layout.json) | The architecture: split-gated-attention on both layer kinds (no rotary on the full ones), swiglu, the normed-sandwich residual, the logits' multiplier and cap |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [techniques/](techniques) | The family's own attention block and residual |
| [tools.py](tools.py) | The family's tool-call and reasoning syntax |
| [tests/](tests) | A small random checkpoint served by an engine of this plugin against transformers' log-probabilities and greedy choices, under transformers' names and a release's own spelling; the message format parsed through Core's splitter |
