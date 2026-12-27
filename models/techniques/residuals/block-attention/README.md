# block-attention

Attention residuals over blocks of layers, each block of a layer reading an attention over the rows the blocks before it left.

## How it works

Attention residuals over blocks of layers.

The layers are grouped in blocks of `block` (the config's n_layers_per_attn_res_block): at a block's first layer
the row so far becomes one more block summary, and the layer's own sum starts again from its attention's output.
Each block input is an attention over the summaries and the row so far, all normed without a weight, by a learned
query (FP32):

    mix(blocks, h, query) = softmax(query . rms(s) / sqrt(hidden)) . rms(s)   s: the summaries, then h

    q_in = k_in = v_in = mix(blocks, h, attention_query)     (layer 0: h; a full layer has three queries)
    a = mixer(norm(q_in), norm(k_in), norm(v_in)); a = conv_after_attention(a)
    r = a at a block's first layer (h joins the summaries), else h + a
    y = conv_after_ffn(ffn(norm(mix(blocks, r, ffn_query))));  the layer's row: r + y

The last row is the head's input: mix(blocks, h, final query), then the final norm. A layer of a
loop's later pass may take rows of the pass before into its inputs
([pass-messages](../../seams/pass-messages/README.md)), after the mixes and before the norms. Tensor names are
transformers' (a layout's names rules rename a checkpoint's own); the mixer is a relative-attention block, whose post
convolutions the residual runs. Layout keys (beside `block`): embed_norm (the embedding's norm, after the lookup),
block_key (the config key of the block size).

## Use it

A layout names it as its `residual` (`block-attention`); the model plugin mounts [code/block_attention.py](code/block_attention.py) as its source `block_attention`, beside the sources it imports (attention). What it reads is in [entry.json](entry.json) (`reads`): the tensors after the block's prefix and the config keys, as its code names them.
