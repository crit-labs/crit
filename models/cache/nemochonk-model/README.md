# nemochonk-model

The model plugin of NemoChonk checkpoints (Mistral's NemoChonk-Nano): config.json `model_type` `nemochonk`.

A hybrid decoder whose layers are the checkpoint's sublayers, each one block, joined by three wide residual streams:
gated DeltaProduct mixers (each token several gated delta-rule updates of its state), multi-query attention without
positions over the positions a token-level indexer picks, dense FFNs of clamped relu^2, and a latent mixture of
experts routed from a shortcut row the streams give it, beside a shared MLP. Its multi-token-prediction layer drafts.

A finished model plugin, built once and kept: `crit plugins add nemochonk-model` copies it into an engine with the
models core it extends ([model-template](../../core/model-template/README.md)) and the techniques that core mounts.
Its recurrence slot is [householder-recurrence](../../../inference/techniques/recurrence/householder-recurrence/README.md),
which runs the several updates a token over the library's pooled gated-delta recurrence.

| File | What it holds |
| --- | --- |
| [plugin.json](plugin.json) | The model type it serves (`needs`), the slots its step calls (`requires`), the core it extends, and the sparse-indexer kernel its attention uses where it builds |
| [layout.json](layout.json) | The architecture: the model technique of each sublayer kind, the wide-streams residual, the draft layer, and the rules that rename the release's tensors to the names the techniques read; the release's serving block scales and its image encoder are listed as unread |
| [plugin.py](plugin.py) | The plugin's three functions, the core's over this layout |
| [techniques/nemochonk](techniques/nemochonk/README.md) | The family's own pieces: wide-streams, gated-delta-product, nemochonk-mqa, nemochonk-mlp, nemochonk-moe |
| [tests/](tests) | Small random checkpoints served by an engine of this plugin against a transformers port of the architecture (`tests/reference`), in the release's own tensor names and in transformers-style names the test's rules map back ([checkpoints.json](tests/checkpoints.json)); on a GPU its MTP layer drafting in captured rounds |

The reference port (`tests/reference/modeling_nemochonk.py`, `configuration_nemochonk.py`) was written from the
architecture as Mistral's vLLM fork implements it, because transformers has no modeling code for it; `tiny.py` builds
the test checkpoints with it.
