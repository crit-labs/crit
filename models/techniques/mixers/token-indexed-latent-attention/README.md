# token-indexed-latent-attention

Latent attention over the positions an indexer picks a token, layers that share picks, and a loop's later passes over the first pass's rows and their own window.

## How it works

[Latent attention](../latent-attention/README.md)'s projections and absorbed queries over
[indexed attention](../indexed-attention/README.md)'s selection at blocks of one position: a token reads the `index_topk`
positions its indexer scores highest,

    score(p) = sum_h w_h relu(q_h . k_p) / sqrt(dim) / sqrt(heads)

and `indexer_types` says which layers have an indexer (`full`) and which read the last one's picks (`shared`).

In a later pass of a loop a layer reads the first pass's rows at the positions picked then and, behind a window, its own
pass's, in one softmax. The attention slot gives each read's log-sum-exp, so the one softmax is the two mixes joined by
`g = sigmoid(lse_first - lse_own)`.

The cached row [latent | rotary key] is [latent-attention](../latent-attention/README.md)'s, one a position in a pool of
keys only: the first passes' rows in a pool of every position, a later pass's in a ring that keeps its window.

On CUDA the picks run on crit's kernel [sparse-indexer](../../../../kernels/techniques/attention/sparse-indexer/README.md)
where it takes the indexer's shape, and both reads on
[latent-attention](../../../../kernels/techniques/attention/latent-attention/README.md): the picks as its block lists, the
window as its sliding window.

## Use it

A layout names it for the config's indexed layers, and for a loop's later passes with their `window`:

```json
"mixers": {"indexed_attention": {"block": "token-indexed-latent-attention", "prefix": "self_attn."}},
"loop": {"block": "damp", "later": {"indexed_attention": {"window": "loop_swa_window"}}}
```

The model plugin mounts [code/token_indexed_latent_attention.py](code/token_indexed_latent_attention.py) as its source
`token_indexed_latent_attention`, beside `latent_attention` and `indexed_attention`. What it reads is in [entry.json](entry.json)
(`reads`).
