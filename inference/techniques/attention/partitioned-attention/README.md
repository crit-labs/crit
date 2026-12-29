# Partitioned attention

The technique's code is a host reference, not a distributed runtime; its plugin serves the technique on one GPU through
attention-state's device form ([on one GPU](#on-one-gpu)).

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## What the code supplies

[implementation.py](code/implementation.py) supplies `SequencePartition` (owner,
local/global position, lengths, page addresses), `attention_partial` (stable
single-query attention with causal positions and optional selected keys),
`merge_partials`, and `combine_and_scatter`, which reduces `[rank][query][head]`
partials into `[rank][local_head][query]` (heads must divide evenly).

## Worked example

Run from `code/`. Four ranks share two tokens; two ranks contribute empty shards.

```python
from implementation import SequencePartition, attention_partial, merge_partials

rows = ((0, (1., 0.), (2.,)), (1, (0., 1.), (8.,)))
parts = []
for rank in range(4):
    layout = SequencePartition(4, rank)
    local = [row for row in rows if layout.owner(row[0]) == rank]
    parts.append(attention_partial((1., 1.), local, value_width=1,
                                   query_position=1))
assert merge_partials(parts).output == (5.,)
assert SequencePartition(4, 1).global_position(3) == 13
assert attention_partial((1., 1.), rows, value_width=1,
                         query_position=0).output == (2.,)
```

## On one GPU

The plugin's device form is this technique within one device, through attention-state's device form
([device_attention.py](../attention-state/code/device_attention.py)) and crit's kernel `paged-kv-attention` (built for
the engine's device, tuned or default knobs). A decode or verify row's keys are split into partitions, each partition's
partial output and log-sum-exp are computed in parallel, and the partials merge in partition order. The length is read
on the device, so one CUDA graph serves every length. How the keys are split depends on the option `reader` ([what reads
the pages](../attention-state/README.md#what-reads-the-pages)):

- `auto` (the default) and `cuda`: contiguous splits of one chunk of positions per
  pool, read by the kernel's CUDA tile; `auto` takes `split` for a pool the tile does
  not take.
- `split`: interleaved ownership at piece granularity, piece `i` (16 to 128
  positions, by the head width and page kind or the engine's tuning; option `piece`)
  to partition `i mod P` (option `partitions`).
- `flash`: contiguous splits too, read by Triton tiles that pack a window's columns
  times a KV head's query heads.

With each, a column's bits are the same alone, in a window and in a round.
`partitions` and `piece` apply to the split launches only.

`forward(..., lse=True)` also returns each token's log-sum-exp, the normalizer a merge
across devices needs, and `merge(outs, lses)` is `merge_partials` on the device (an
empty part, `-inf`, weighs nothing). Without the kernel (where it does not build) the
partitions run in torch as one masked FP32 softmax per row. The plugin's tests compare
it with softmax-attention's device form (bit for bit), merged shards of a sequence with
the whole, and the host form with direct softmax.

Two options trade exactness for speed:

- `sparse_partitions`: the partitions of a sparse attention's block-sparse decode and
  verify launches (0, the default: attention-state's 4; up to 64). A decode row then
  rounds apart from the same row in a prompt, so it is a relaxed engine's choice.
- `prompt_precision`: prompt chunks in low precision for quality mode speed, as
  softmax-attention's
  ([low-precision prompt chunks](../attention-state/README.md#low-precision-prompt-chunks)).

Like softmax-attention it provides `attention:fused`: a gated attention's output gate
in the merge's launch (attention-state's [On the device](../attention-state/README.md#on-the-device);
option `fusion`).

[Host fixtures](../../../../tests/test_reusable_techniques.py) compare dense and sparse partitions with direct softmax.
