# streams

Several residual streams (hyper-connections) mixed by weights the streams compute themselves.

## How it works

Several residual streams. A mix of the streams s (S of them, each the model's hidden width) is

    n = rms_norm(s)                                     each stream by its own weight (the layout's norm offset)
    g = sigmoid(up(silu(down(n) / S)))                  one gate a value: the low-rank maps read every stream
    h = mean over the streams of g * n                  the block's input row
    w = 2 * sigmoid(inject(n) / S)                      one weight a stream: s += w * block(h)

A layer mixes before its mixer and before its FFN; the last mix, without a block or weights, is the row the head
reads. The streams start as S copies of the embedding row. Layout keys (beside `block`): count (the config key of
S, hc_count by default), mixer, ffn and final (the three mixes' prefixes: attn_hyper_connection.,
mlp_hyper_connection., hyper_connection_mixer.), norm, down, up and inject (their tensors' names: hc_norm,
input_mix_weight_down, input_mix_weight_up, block_inject_weight). A draft layer's feature is the streams before
the last mix, [S * hidden] a row. The streams keep no single running row, so a published hidden-state drafter
(DFlash, EAGLE-3: `taps:hidden-states`) taps the row a tapped layer's mixer reads, its first mix of the streams, as
the layer runs (`advance_tapped`, which model-template's residual step calls).

## Launches

A mix on the device is three launches where the projections plugin finishes its products (the streams' add and norm,
the down product, the up product), and otherwise five, each product's quantizing pre-pass beside them:

| Launch | What |
| --- | --- |
| the streams' add and norm | `norms.stream_add_norm`: the block output before joins the streams, each stream normalized |
| down product | the low-rank down matrix (with the injection weights' rows) over a token's streams as one row; a decode call's FP8 rows are quantized by the product itself or its pre-pass, because four streams of 2,048 values are two programs of the norm; a prompt chunk's come from the norm as codes, the normed streams themselves then unwritten (the gated stream sum norms the streams again from the norm's factors, the same bits) |
| activation and gates | `norms.silu_gates`: `silu(down / S)` for the up product, already in the form it multiplies, and `2 * sigmoid(inject / S)`. In the down product's own launch where the projections plugin takes the `silu_gates` hook and the up product needs no pre-pass for rows handed over plain ([fused calls](../../../../docs/PLUGINS.md#fused-calls)): the same bits, one launch less. With a norms plugin that lacks the fused form: torch's cast, divide and fill around two `sigmoid_mul` calls, the same bits in five launches and a pre-pass |
| up product | the low-rank up matrix |
| gated stream sum | `norms.stream_sum`, its row in the form the block's first product reads. In the up product's own launch where the projections plugin takes the `stream_sum` hook for the mix's stream count and the block's first products need no pre-pass for them |

The mix stays above [one launch a block](../../../../docs/CONTRIBUTION_CRITERIA.md#one-launch-a-block) because its
steps each need the whole result of the step before: a kernel that runs them all holds a barrier between its
phases, and a barrier costs what a launch in a captured graph costs. Measured on an RTX 5090 at 9 tokens of 4
streams of 2,048 (rank 256): the five launches take 18.9 us a mix; one kernel with the norm, both products in
scalar FP32, the gates and the sum, in four phases, takes 26.9 us at its best program count, of which the launch
and its three barriers alone are 2.9 us. The products also keep their order as launches of the projections'
kernel, so prompt rows have the decode bits without a second form. What the fused form removes is the framework's
operations between the launches, which is where the time went: the mix's middle, from the down product's rows to
the up product's output, went from 12.4 us in seven launches to 5.0 us in two, with the same bits.

## Use it

A layout names it as its `residual` (`streams`); the model plugin mounts [code/streams.py](code/streams.py) as its source `streams`. What it reads is in [entry.json](entry.json) (`reads`): the tensors after the block's prefix and the config keys, as its code names them.
