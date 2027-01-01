# nemochonk

NemoChonk's own model techniques, composed only by [nemochonk-model](../../README.md)'s layout. Each is described in
full in [code/nemochonk.py](code/nemochonk.py)'s docstring.

| Technique | Kind | What it does |
| --- | --- | --- |
| `wide-streams` | residual | Three residual streams; a block reads a sigmoid-weighted sum of them and writes its update to every stream with a bounded forget; the head reads the readout's mix. A mixer followed by an MoE also reads the MoE's shortcut row |
| `gated-delta-product` | block | q, k, v (several keys and values a head) through a causal depthwise convolution, a decay and betas; each token is several gated delta-rule updates through the recurrence slot (householder-recurrence), the output gated before a per-head RMSNorm |
| `nemochonk-mqa` | block | Multi-query attention without positions over the top positions a token-level indexer scores (indexed attention at blocks of one position) |
| `nemochonk-mlp` | block | The dense FFN with a tanh-clamped relu^2 (the norms slot's `relu_square` with its `cap`) |
| `nemochonk-moe` | block | The latent shortcut MoE: sigmoid routing with a bias, the routed experts in a latent width with a norm, plus the shared clamped MLP. In a decode step it routes before the mixer it follows and hands the routes to an experts plugin that takes them early (`experts:ahead`) |
| `nemochonk-none` | block | The block a sublayer kind lacks; never run |

Tested as whole engines by the plugin's [tests](../../tests/test_device.py); its `reads` in [entry.json](entry.json) are
checked against its code by tests/test_technique_reads.py.
