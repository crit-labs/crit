# pass-attention

Attention of a loop's later passes: a token reads the keys and values the loop's first pass kept of every position and, behind a window, its own pass's, the two mixes joined by a gate.

## How it works

The [attention](../attention/README.md) block of a looped layer's later passes. A pass writes its keys and values into a
window's ring and reads twice with one set of queries, the first pass's rows of the whole text and its own last `window`
ones:

    out = o_proj(g * first + (1 - g) * own),   g = sigmoid(w_h . q_h + b_h)   a head h, q_h its rotated query

So the cache of a loop grows with the text once, whatever its passes: `crit fit` and Eval's limits count the first pass
in full and the later ones as their windows.

## Use it

A layout names it under its `loop`'s `later`, over the layer kind's own entry, which runs the first pass:

```json
"loop": {"later": {"full_attention": {"block": "pass-attention", "window": "loop_window_size"}}}
```

The model plugin mounts [code/pass_attention.py](code/pass_attention.py) as its source `pass_attention`, beside
`attention`. What it reads is in [entry.json](entry.json) (`reads`).
