# Selecting the keys of a sparse attention on the GPU

Score every compressed key for each token on the matrix units, then find the k best with a radix select instead of a
sort.

## The problem

Sparse attention reads a few hundred positions instead of all of them, but it first has to choose them. At long contexts
the choice becomes most of the layer's work: 64 heads of width 128 over 50,000 keys are 410 million multiply-adds a
token, and a prompt does that for every token. Written as tensor operations, every head's scores are stored before they
are added, which at 2,048 tokens no longer fits memory, and the selection sorts.

## When it helps

- The model has a learned index: a weighted sum over heads of `max(0, query . key)`, then the k best keys.
- Contexts of thousands of keys and more, in decode and in prompts.
- Steps are recorded as CUDA graphs with room for the largest context.

## When it does not

- Dense models. This implements a selection the model was trained with; it does not make a dense model sparse.
- More than 128 index heads, or head widths other than 64, 128 and 256.

## How it works

**Scores.** A block of the grid takes a few tokens with all their heads and multiplies them by a block of keys. It then
applies `max(0, .)`, the head's weight and the sum over heads in registers, so only one number a token and key reaches
memory. The heads are added in a fixed pairwise tree, which keeps a token's score independent of the tile. A block whose
keys all lie past its tokens' ends exits, so a graph recorded for the largest context costs what the current one needs.

**Select.** Scores become 32-bit keys whose integer order is their numeric order. Four passes count 8-bit digits,
highest first, and yield the k-th largest value and how many of its ties to keep. A fifth pass writes the positions
above it, in ascending order. Nothing is sorted. Ties go to the lower position, and NaN ranks below everything.

**Few tokens.** In decode, a CUDA version copies a slice of scores into shared memory and runs all five passes there.
Long rows take two launches: the best k of each slice, then the best k of those.

**Keys in place.** Keys can be read from a paged store through a list of rows, without gathering them.

## Port it to your engine

The engine supplies index queries, keys (16-bit, or FP8 with scales), a weight for each head and token, and the number
of keys each token may see.

Preserve:

- a causal end: a token sees only keys that are complete at its position. When keys stand for blocks of positions, the
  token's own unfinished block is added to the list afterwards;
- the tie rule, and positions in ascending order;
- the head sum's fixed tree.

Reference: [the Triton kernels](torch-ext/sparse_indexer/__init__.py),
[cuda_select.cu](torch-ext/sparse_indexer/cuda_select.cu), [radix.cuh](../../../core/include/crit_kcore/radix.cuh),
[sparse_index.py](../../../../inference/techniques/attention/attention-state/code/sparse_index.py) (float64 reference),
[test_sparse_indexer.py](tests/test_sparse_indexer.py). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, CUDA graphs, 64 index heads of 128, k = 512, BF16 keys, against PyTorch operations:

| Keys | Tokens | Scores | Select | PyTorch, both |
| --- | --- | --- | --- | --- |
| 8,192 | 1 | 8.2 us | 9.1 us | 77.8 us |
| 8,192 | 2,048 | 1.67 ms | 0.14 ms | 17.9 ms |
| 50,000 | 1 | 10.2 us | 13.2 us | 116 us |
| 50,000 | 256 | 1.30 ms | 0.13 ms | 13.7 ms |
| 50,000 | 2,048 | 9.7 ms | 0.83 ms | several seconds, out of memory for its products |

With room for 200,000 keys, one token's select takes 4.0 us when it sees 25 of them and 18.5 us when it sees all.

## Sources

- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556): sparse
  attention with a learned index.
- crit's own work: scoring without storing each head's scores, and the radix select.
