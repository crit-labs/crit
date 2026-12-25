# Partitioned attention

Split a long KV sequence across ranks so each evaluates the same queries over
disjoint keys, then merge the partial results exactly. The technique's code is a
host reference, not a distributed runtime; its plugin serves the technique on one
GPU through attention-state's device form ([on one GPU](#on-one-gpu)).

## When to use it

Use it when replicating KV wastes memory, for dense or globally selected sparse
keys. Short contexts may lose to communication overhead.

## How it works

`SequencePartition` assigns global position `p` to rank `p % world`, at local
position `p // world`; counts differ by at most one. A causal query at `q` sees
only positions `p <= q`, using **global** positions. For local output `o[r]` and
log normalizer `L[r]`:

```text
M = max(L)
w[r] = exp(L[r] - M) / sum(exp(L[s] - M))
output = sum(w[r] * o[r])
global_L = M + log(sum(exp(L[r] - M)))
```

An empty shard supplies zero output and `L = -inf`; all-empty attention, NaN and
positive infinity are errors. The merge equals attention over the union of keys
up to reduction-order rounding.

## What the code and engine supply

[implementation.py](code/implementation.py) supplies `SequencePartition` (owner,
local/global position, lengths, page addresses), `attention_partial` (stable
single-query attention with causal positions and optional selected keys),
`merge_partials`, and `combine_and_scatter`, which reduces `[rank][query][head]`
partials into `[rank][local_head][query]` (heads must divide evenly).

The engine applies query/key transforms, passes rows as
`(global_position, key, value)` with identical query, scale and selection on every
rank, guarantees disjoint, complete ownership, and supplies collectives and
buffers (a native path all-gathers normalizers and reduce-scatters weighted outputs).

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

The plugin's device form is this technique within one device, through
attention-state's device form ([device_attention.py](../attention-state/code/device_attention.py))
and crit's kernel `paged-kv-attention` (built for the engine's device, tuned or
default knobs). A decode or verify row's keys are split into partitions, each
partition's partial output and log-sum-exp are computed in parallel, and the partials
merge in partition order by the formula above. A long row's work so spreads over the
GPU and follows its own length, read on the device, so one CUDA graph serves every
length. How the keys are split depends on the option `reader`
([what reads the pages](../attention-state/README.md#what-reads-the-pages)):

- `auto` (the default) and `cuda`: contiguous splits of one chunk of positions per
  pool, read by the kernel's CUDA tile; `auto` takes `split` for a pool the tile does
  not take.
- `split`: the interleaved ownership above at piece granularity, piece `i` (16 to 128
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

## Adapting it

Every visible key contributes once. Preserve global causal positions, query/head
order, scale and sparse selection. Changing partition count requires remapping
live KV and invalidating graph bindings. Interleaving, page size, tiles and
transport are adaptable.

## Costs and validation

Sharded KV approaches `1/world` per rank. Missing
ranks, duplicated keys or mismatched masks give plausible wrong answers; failed
collectives must block publication. [Host fixtures](../../../../tests/test_reusable_techniques.py)
compare dense and sparse partitions with direct softmax, including uneven and
empty shards and extreme normalizers. Native attention, collectives and
performance are unqualified.
