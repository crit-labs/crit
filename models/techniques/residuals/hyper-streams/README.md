# hyper-streams

Several residual streams joined by hyper-connections: a block reads a sigmoid-weighted sum of them, and its output goes
back into each by weights of its own.

## How it works

S residual streams, each a copy of the embedding row at the start. Ahead of each block the streams' flattened row,
normed without a weight, times the connection's matrix gives a few numbers `x` (all in FP32):

    pre  = sigmoid(scale_0 x + base) + eps          one a stream: the block reads RMSNorm(sum_s pre_s stream_s)
    post = magnitude * sigmoid(scale_1 x + base)    one a stream, its share of the block's output

The layout's `join` says how the streams take the output:

| `join` | The streams after a block | The head reads |
| --- | --- | --- |
| `sinkhorn` (default) | `post_s out + sum_r comb_rs stream_r`: comb is a softmax made doubly stochastic by `hc_sinkhorn_iters` of Sinkhorn's iterations (manifold-constrained hyper-connections) | the final norm of the streams' mean |
| `independent` | `(post_s + eps) out + stream_s`: every stream keeps itself | the same, or the final norm of a last sigmoid-weighted sum where the checkpoint stores its connection (`head`) |

Layout keys (beside `block`): `count` (the config key of S, `hc_mult`), `mixer` and `ffn` (the two connections' prefixes
before `fn`, `base` and `scale`), `join`, `magnitude` (the config key of post's factor; 2 without one), `after` (the
names of the norms of the mixer's and the FFN's outputs, each used where the layer stores it) and `head` (the prefix of
the last connection's `fn`, `base` and `scale`: `hc_head_`).

Blocks that add rows into the residual ahead of a layer (`before`) read and return the streams. A draft layer is the
checkpoint's MTP layer without streams, over the final-normed row. A hidden-state drafter taps the sum a layer's mixer
reads, before its norm.

[streams](../streams/README.md) is another family of hyper-connections, whose streams are gated a value at a time.

## Use it

A layout names it as its `residual` (`hyper-streams`); the model plugin mounts
[code/hyper_streams.py](code/hyper_streams.py) as its source `hyper_streams`. What it reads is in
[entry.json](entry.json) (`reads`): the tensors after the block's prefix and the config keys, as its code names them.
