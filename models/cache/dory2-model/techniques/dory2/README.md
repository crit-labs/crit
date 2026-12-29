# dory2

Dory 2's own model techniques, composed only by [dory2-model](../../README.md)'s layout. Each is described in full in
[code/dory2.py](code/dory2.py)'s docstring.

| Technique | Kind | What it does |
| --- | --- | --- |
| `looped-sublayers` | residual | One stream of sublayers, one block each behind one norm; it computes each pass's conditioning vector and folds it into every sublayer: scale and shift into the pass's own norm, adapter and gate into its first and last matrix |
| `state-update` | seam | The state the passes move by a learned rate a channel, and the conditioned row each pass starts from |
| `grouped-delta-product` | block | Several gated delta-rule updates a token through the recurrence slot (householder-recurrence), its value heads sharing fewer key heads |
| `conditioned-attention` | block | Grouped-query attention without positions |
| `conditioned-mlp` | block | The relu^2 MLP |
| `no-ffn` | block | The FFN no sublayer has; never run |
| `one-loop` | drafter | The model at one loop drafting for the model at all of its loops, over that model's own states, keys and values ([code/one_loop.py](code/one_loop.py)) |

A pass holds matrices of its own (the memory plan counts them), so a step reads the bytes it would read without the
conditioning. Tested as whole engines by the plugin's [tests](../../tests/test_device.py); its `reads` in
[entry.json](entry.json) are checked against its code by tests/test_technique_reads.py.
