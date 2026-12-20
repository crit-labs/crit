# split-gated-attention

A model technique of the [muse-glimmer-model](../../README.md) package ([a family's own pieces](../../../README.md#a-familys-own-pieces)):
grouped-query attention whose sigmoid output gate is a projection of its own.

| | |
| --- | --- |
| projections | `q, k, v, g = h @ [W_q \| W_k \| W_v \| W_g]`, one stacked product (`gate_proj` beside the other three) |
| norms | `q = rms(q) * qk_scale_factor`, `k = rms(k)`: RMSNorms without weights |
| positions | rotary on the layer kinds the layout leaves `rotary` unset; `"rotary": false` gives none |
| output | `(softmax(q k^T * scale) v * sigmoid(g)) @ W_o` |

It is the library's [attention](../../../../techniques/mixers/attention/README.md) block with those three changes,
and refuses a checkpoint that stores query or key norm weights or sinks. Layout fields beside attention's: `gate`
(the gate projection's name), `rotary`, `query_scale` (the config key of the queries' factor).

| File | What it holds |
| --- | --- |
| [entry.json](entry.json) | Its id, the block it provides and what its code reads |
| [code/split_gated_attention.py](code/split_gated_attention.py) | The block class and its registry (`BLOCKS`) |
