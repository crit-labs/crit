# dory

Dory's layers on the unit sphere (nGPT) and its loop: norm-1 rows, queries, keys and block outputs, blocks that move the row by a learned rate a channel, and passes that start from the last one's row and the row before the loop.

## How it works

| Piece | What it computes |
| --- | --- |
| `sphere` (residual) | `h = unit(x); x = h + abs(rate) * (unit(block(h)) - h)`, `rate` a channel (`lambda_1`, `lambda_2`) |
| `sphere-attention` (block) | Queries and keys at norm 1, the rotated queries times `sqk ** 2` a channel, the mix gated by `sigmoid(gate_proj(h) * s_gate ** 2)`, its row at norm 1 ahead of `o_proj`; a rotary table a layer type |
| `sphere-swiglu` (block) | The gate and up rows scaled a channel (`suv_gate`, `suv_up`), their product at norm 1 ahead of `down_proj` |
| `reinject` (seam) | Every pass of the loop, the first included, starts from `unit(x) + unit(x0)`, `x0` the row before the loop |

`unit(x)` is `x / sqrt(sum(x ** 2) + 1e-6)`. The arithmetic is that of transformers' `dory`.

## Use it

The family's own pieces: [dory-model](../../README.md) mounts [code/dory.py](code/dory.py) as its source `dory` and its
layout names them. What they read is in [entry.json](entry.json) (`reads`).
