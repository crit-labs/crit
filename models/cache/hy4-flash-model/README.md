# hy4-flash-model

The model plugin of Hy4.1-flash checkpoints: config.json `model_type` `hy_v4_flash`, the release whose text model it
serves (its image encoder is left unread).

A decoder over four residual streams that each keep themselves (independent hyper-connections: a block reads a sum of the
streams and adds its output to each by a weight of its own). Every layer is gated multi-head latent attention with a
learned sink a head: three of four within a window of 512 positions and with twice the heads, the others over the groups
of four positions an indexer picks within its budget. A dense MLP on the first layer, then clamped SwiGLU experts of a
latent width, half the row's, beside a shared expert. Ahead of four layers a memory of hashed n-grams, a table of hundreds
of millions of rows, is gated into the streams.

It drafts from the release's DFly drafter kept in a folder of its own ([dfly-drafter](techniques/dfly-drafter/README.md):
option `draft_folder`, or `--drafter`), or from a hidden-state drafter (`taps:hidden-states`).

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model types it serves (`needs`), the slots its step calls (`requires`), the core it extends, and the sparse-indexer kernel its indexer uses where it builds |
| [layout.json](layout.json) | The architecture: the model technique of each layer kind (`hy4-indexed-latent-attention`, [latent-attention](../../techniques/mixers/latent-attention/README.md)) and FFN (`auto`), the n-gram memory ahead of its layers, the [hyper-streams](../../techniques/residuals/hyper-streams/README.md) residual, the release's tensor names, and the GGUF converter's renames (architecture `hy_v4_flash`, its n-gram table in a file of its own) |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [techniques/hy4flash](techniques/hy4flash/README.md) | The family's own pieces: hy4-indexed-latent-attention, hy4-engram |
| [techniques/dfly-drafter](techniques/dfly-drafter/README.md) | Its companion drafter DFly as the device draft head |
| [tools.py](tools.py) | The tool-call and reasoning syntax its chat template teaches |
| [tests/](tests) | Small random checkpoints served by an engine of this plugin against transformers' hy_v4_flash log-probabilities and greedy choices: every position read, the indexer within a small budget with its picks, and the checkpoint written as GGUF ([checkpoints.json](tests/checkpoints.json)) |
