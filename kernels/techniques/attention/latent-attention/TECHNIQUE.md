# A kernel for latent attention over compressed rows

Serve multi-head latent attention directly from its compressed cache: one row a position, read once, used for both
scores and values.

## The problem

Latent attention caches one compressed vector and a short rotary key for each position, shared by all heads. General
attention kernels expect a key and a value for each head. Expanding the cache for them makes 128 heads' worth of keys
and values out of every row and gives away the compression.

## When it helps

- The model uses latent attention (the DeepSeek-V2 family and its relatives).
- Decode, speculative windows, or prompts resumed from a cache, where each token's bits must not depend on its batch.
- Long caches, where the compressed row is what makes them fit.

## When it does not

- Long prompts from scratch where memory is not short: expanding to per-head keys and values needs about a third of the
  arithmetic.
- Ordinary attention: use the [paged kernels](../paged-kv-attention/TECHNIQUE.md).

## How it works

The key up-projection is moved to the query side ("absorbed"): each head's query is multiplied by it once, and scores
can then be taken in the compressed space.

- **Score** = scale * (query latent . cached latent + query rotary . cached rotary key), two matrix-unit products into
  one accumulator.
- **Values** are the same cached latents, already loaded for the score, weighted by the probabilities. The result stays
  in the compressed space, and the value up-projection follows outside the kernel.

A block takes up to 64 query rows (columns times heads) and one partition of the positions, loading each piece of cached
rows once for all of them. Output columns can be shared out over two or four blocks to relieve registers. Partial
softmax states are merged in partition order, so a token's bits are the same alone, in a window and in any batch.

**When partial states get too large.** With 128 heads and a rank of 512, a 64-column window needs hundreds of megabytes
of them. The fused form has one block walk the partitions in turn: the same bits and no buffer. It is much slower for a
single decode token.

**Prompts** use one online softmax over all positions, faster and in another order, so their bits differ from decode's.
Block lists and sliding windows use the same loops with other positions.

## Port it to your engine

The engine supplies the cache as pages of `latent, rotary key` rows (BF16, FP16, or FP8 with one scale a part), absorbed
queries, page tables and positions, and applies the value up-projection to the output.

Preserve:

- rotary positions on the rotary part only;
- one piece size and partition count for a cache;
- the merge in partition order, with a learned sink last.

Reference: [the Triton kernels](torch-ext/latent_attention/__init__.py),
[latent_attention.py](../../../../inference/techniques/attention/attention-state/code/latent_attention.py) (the
operation in float64), [test_latent_attention.py](tests/test_latent_attention.py). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, rank 512, rotary width 64, BF16 cache, default settings, against FlashInfer 0.7.3's latent attention, us:

| Heads | Read | This kernel | FlashInfer |
| --- | --- | --- | --- |
| 16 | 1 row, 4,096 positions | 25.1 | 32.0 |
| 128 | 1 row, 4,096 | 24.8 | 44.9 |
| 128 | 1 row, 32,768 | 98 | 112 |
| 128 | 4 rows, 8,192 | 118 | 104 |
| 128 | 8 rows, 32,768 | 857 | 678 |
| 128 | prompt of 2,048 tokens | 5,470 | 4,780 |

- Prompts run at 0.78 to 0.92 of FlashInfer's speed. With decode's exact bits they take 1.1 to 2.1 times as long as the
  plain prompt form.
- An FP8 cache holds twice the positions at about the same speed with FP16 queries, and about 0.85 of it with BF16 ones.
- 64 heads, one token at position 32,768: 103 to 109 us for all positions, 65 us for a list of 2,049, and 48 us for a
  sliding window of 128.

## Sources

- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434):
  multi-head latent attention.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): the latent attention kernel it was measured against.
- crit's own work: splitting the compressed rows over blocks with a fixed merge.
