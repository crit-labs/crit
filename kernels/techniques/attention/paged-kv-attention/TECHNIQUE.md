# Attention kernels over a paged KV cache

Read a cache kept in small pages, in 16 bits or as FP8, INT8 or NVFP4, with kernels for decode rows, speculative windows
and prompt chunks whose results do not depend on the tokens beside them.

## The problem

A paged cache shares memory between requests, but its rows are scattered, and a decode step must read all of them for
every token. The step is limited by that read, by short rows that leave most of the GPU idle, and by long rows that one
block works through alone. The softmax also has to be split over blocks, and each way of splitting gives slightly
different sums, so a token decoded alone, verified in a window and processed in a prompt can come out three different
ways.

## When it helps

- The KV cache is [paged](../../../../inference/techniques/attention/attention-state/TECHNIQUE.md), and you want one
  kernel family for decode, windows, trees and prompts.
- The cache is stored in 8 or 4 bits and should be read as stored.
- Verified drafts, or prompts resumed from a cache, must match plain decoding exactly.
- The model needs sliding windows, block lists, learned sinks or output gates in the kernel.

## When it does not

- 16-bit pages, prompts only, and no need for exact agreement: FlashInfer was faster on most prompts and wide windows
  measured here.
- Head widths that are not powers of two between 16 and 512.
- [Latent attention](../latent-attention/TECHNIQUE.md), whose cache holds one compressed row a position.

## How it works

**Decode: split by positions, merge in order.** A row's positions are cut into pieces and dealt to a fixed number of
partitions, one block each. A block keeps an online softmax state for each query: the running maximum, the running sum
and the weighted output. A merge folds the partial states *in partition order*. Pieces and partitions depend on the
cache's shape, never on the batch, so a token's bits depend only on its own keys and query. A block reads its row's
length on the GPU and stops there, so one CUDA graph serves every length.

**Without partial states.** One block can also walk its row's partitions in turn and fold them itself. The bits are the
same and no buffer is needed. That suits wide windows and prompt rows, whose partial states would be large, and it is
what gives a prompt token its decode bits.

**Share the keys among queries.** Several query heads read one KV head, and a window has many columns. Packing them into
one tile loads each key block once for all of them. The CUDA version keeps the tile in shared memory, while the Triton
version keeps it in registers, which limits it to about 32 rows at a head width of 256.

**Quantized pages.** FP8 or INT8 with one scale a position and head: codes are converted exactly to the queries' type,
the key's scale multiplies the score, and the value's scale is folded into the probability. NVFP4 pages are decoded the
same way.

**Low-precision prompts.** For the positions a tile sees completely, keys are used in 8 or 4 bits with their group's
mean removed first, and probabilities and values in FP8. The newest variant multiplies the FP8 keys and values exactly
as the pages store them, with each query as the sum of two FP8 terms. This changes the arithmetic: check quality.

**A visible window for all.** Masks, sinks (a score without a value, folded in last), distance biases and output gates
are applied inside the same launch.

## Port it to your engine

The engine supplies pages of keys and values with scales, a page table for each row, each token's position on the GPU,
and queries with their rotary positions applied.

Preserve:

- one choice of piece size, partition count and block size for a cache, across decode, windows and exact prompt rows;
- the merge in partition order;
- scores masked at each column's own position, inside windows as well;
- one kernel for all rows that have to agree: the faster tiles sum in another order than the plain ones.

Reference: [the Triton kernels](torch-ext/paged_kv_attention), among them
[_low.py](torch-ext/paged_kv_attention/_low.py) and [_flash.py](torch-ext/paged_kv_attention/_flash.py);
[cuda_window.cu](torch-ext/paged_kv_attention/cuda_window.cu) and
[cuda_low.cu](torch-ext/paged_kv_attention/cuda_low.cu);
[attention_softmax.cuh](../../../core/include/crit_kcore/attention_softmax.cuh) (the online softmax); [tests](tests),
against float64 attention. How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

One RTX 5090, CUDA graphs, against FlashInfer 0.7.3 on the same pages. Ratios above 1 mean this kernel is faster.

Decode rows and windows, CUDA version, tuned at 4 rows of 4K positions:

| Shape, rows | 4K positions, 1 / 4 / 16 columns | 131K positions, 1 / 4 / 16 columns |
| --- | --- | --- |
| Qwen3.8-Flash-Next, BF16, 1 row | 0.57 / 0.62 / 0.69 | 0.90 / 0.85 / 0.76 |
| Qwen3.8-Flash-Next, FP8, 4 rows | 1.00 / 1.02 / 1.00 | 0.87 / 0.82 / 0.81 |
| Nanbeige4.3-33B, INT8, 4 rows | 1.63 / 1.65 / 0.83 | 1.69 / 1.49 / 0.65 |

Qwen3.8-Flash-Next has 24 query and 2 KV heads of 256, Nanbeige4.3-33B 56 and 8 of 128. FlashInfer read the INT8 pages
widened to BF16, twice the bytes.

A prompt chunk of 2,048 tokens after 1,024 cached positions, Qwen3.8-Flash-Next's heads, BF16: 1,190 us with
decode's exact bits, 654 us for FlashInfer, and about 0.94 of FlashInfer's speed when bits may follow the chunk's
length.

A chunk of 2,048 tokens over FP8 pages with row scales, 24 query and 8 KV heads of 128:

| Cached positions | 16-bit arithmetic | FP8 keys and values as stored | with one-term queries (`fp8x1`) |
| --- | --- | --- | --- |
| 14,336 | 2.8 ms | 1.7 ms | 1.5 ms |
| 100,352 | 17.5 ms | 8.5 ms | 7.2 ms |
| 196,608 | 34.0 ms | 16.7 ms | 14.5 ms |

A chunk of 1,024 tokens over FP8 pages with one scale a pool, 24 query and 4 KV heads of 256 (Qwen3.8-27B):

| Cached positions | 16-bit arithmetic | FP8 keys and values as stored | with one-term queries (`fp8x1`) |
| --- | --- | --- | --- |
| 14,336 | 3.1 ms | 1.7 ms | 1.4 ms |
| 100,000 | 20.5 ms | 8.6 ms | 6.3 ms |
| 198,976 | 40.9 ms | 17.0 ms | 11.7 ms |

A sliding window of 128 over 60,000 positions, 8 query and 2 KV heads of 128, one decode row: 10 to 12 us against 31 to
49 for the whole row. [The kernel's full timing tables](README.md#measured) have more.

## Sources

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180):
  the paged cache.
- [FlashAttention](https://github.com/Dao-AILab/flash-attention): attention as a tiled online softmax.
- [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005):
  attention kernels for serving, with keys split over blocks.
- [SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization](https://arxiv.org/abs/2411.10958):
  low-precision prompt attention in 8 bits.
- [SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training](https://arxiv.org/abs/2505.11594):
  its FP4 form.
- crit's own work: the fixed split and merge that give decode, windows and prompts the same bits.
