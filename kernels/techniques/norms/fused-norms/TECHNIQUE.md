# Fusing the small operations between matrix products

Write each chain of elementwise operations (norms, rotary positions, gates, sums of streams) as one kernel that reads
its inputs once.

## The problem

Written as tensor operations, a normalization with a residual is nine launches and a query and key preparation is 46.
Each moves a few kilobytes in decode, where launches, not data, set the time; a model of tens of layers launches
thousands. In prompts, every link of the chain reads and writes the same activations again. A framework's mean over a
row may also sum in an order that depends on the number of rows.

## When it helps

- Decode of few tokens, where a profile shows many kernels of a microsecond or two between the matrix products.
- Prompts, for chains that pass over the same rows several times.
- A token's bits must not depend on the batch.

## When it does not

- A library already fuses the same chain. FlashInfer's norm with a 16-bit residual moves fewer bytes than this one does
  with an FP32 residual, and is faster past 64 rows.
- The operations are already inside a neighbouring product's launch, which is better still
  ([an example](../../projections/decode-gemv/TECHNIQUE.md)).

## How it works

Every kernel follows one pattern: read the inputs in their own types, compute in FP32, round once at the output. The
functions:

- RMS norm with an optional residual added first, and norms of query and key heads with rotary positions applied, both
  tensors in one launch;
- a linear-attention output's norm times its gate;
- activation times a row (SiLU, GELU, sigmoid), and a sum of two branches through a gate;
- weighted sums over several residual streams, and one row added to all streams followed by their norms;
- a gated delta layer's decay and gate.

**Fixed reductions.** A norm needs a sum of squares. It is laid out over the threads by the row's *width* alone, so row
count and batching cannot change it. Very wide rows are held in registers across a block, or read twice.

**Quantize on the way out.** If the next product takes 8-bit or 4-bit activations, the norm can write the codes and
scales in the same launch, and the product then needs no pass of its own to quantize.

**Start early.** On compute capability 9.0 and newer, such a small kernel can let the next one start while it runs, so
that its weight loads overlap.

## Port it to your engine

The engine supplies rows whose last dimension is contiguous, the norms' weights and epsilon, and rotary frequencies or a
table.

Preserve:

- the model's own rounding points. With a residual, normalize the sum *as stored*;
- rotary angles computed as the model's reference does, in FP32;
- reductions laid out by width only;
- a fused form with exactly the separate calls' bits, so it can be switched off to test it.

Reference: [the Triton kernels](torch-ext/fused_norms/__init__.py),
[epilogue.py](../../../core/python/crit_kcore/epilogue.py) (the activations, shared with the product kernels),
[test_fused_norms.py](tests/test_fused_norms.py), [test_norm_quant.py](tests/test_norm_quant.py). Triton compiles them
at first use.

## What was measured

RTX 5090, CUDA graphs, Qwen3.8-27B's shape (hidden width 5,120, 24 query and 4 KV heads of 256), default settings, us
for 1 / 8,192 rows:

| Operation | One kernel | Tensor operations (kernels) |
| --- | --- | --- |
| Residual and RMS norm | 2.4 / 331 | 11.2 / 1,159 (9) |
| Query and key norms with rotary positions | 5.0 / 156 | 58.7 / 1,722 (46) |
| Gated RMS norm | 1.7 / 193 | 17.9 / 2,543 (13) |
| SiLU product | 1.7 / 543 | 3.2 / 914 (2) |

Against FlashInfer 0.7.3, tuned: head norms with rotary positions 1.3 to 2.5 times as fast; head norms alone 1.2 to 1.9
times; the hidden norm with an FP32 residual 0.57 of its speed at 512 rows and more; plain norms and SiLU products about
level.

## Sources

- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467): the normalization.
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864): rotary positions.
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202): gated activations.
- [Hyper-Connections](https://arxiv.org/abs/2409.19606): several residual streams.
- [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880): constrained mixing of them.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): the kernels it was measured against.
- crit's own work: the fused forms and their fixed reductions.
