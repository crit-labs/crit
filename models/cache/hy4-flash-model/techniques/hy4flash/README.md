# hy4flash

Hy4.1-flash's own model techniques, composed only by [hy4-flash-model](../../README.md)'s layout. Each is described in
full in [code/hy4flash.py](code/hy4flash.py)'s docstring.

| Technique | Kind | What it does |
| --- | --- | --- |
| `hy4-indexed-latent-attention` | block | [Latent attention](../../../../techniques/mixers/latent-attention/README.md) over the groups of four positions an indexer picks and the token's own group, each group's key a gated-softmax pool of its positions' keys, rotated at its first position |
| `hy4-engram` | block, ahead of a layer | The hashed n-gram memory: a row a hash head from a table kept where the plan puts it (the checkpoint's file on an SSD), an E4M3 round trip and a norm a row, a key a stream whose gate weighs one value row |

Tested as whole engines by the plugin's [tests](../../tests/test_device.py).
