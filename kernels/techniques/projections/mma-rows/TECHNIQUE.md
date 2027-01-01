# Decode rows on tensor cores, with one summation order for any row count

Products of 1 to 64 rows with quantized weights on the GPU's matrix units, plus a prompt version that gives every row
the same bits.

## The problem

At a few rows a product is limited by reading the weights, so an ordinary loop suffices. Speculative windows, small
batches and short prompts have 8 to 64 rows, and there an ordinary loop is limited by arithmetic. Library matrix
products are built for thousands of rows: at a few they leave speed unused, and they choose their algorithm, and with it
the order of every sum, by the row count.

## When it helps

- Decode, verify windows and short prompts of 1 to 64 rows.
- FP8 weights with 8-bit activations (compute capability 8.9 on) or NVFP4 weights with 4-bit activations (the 12.0
  family): both go to the matrix units as stored, and up to 16 rows cost about the same as one.
- A token has to score the same alone, in a window and in a prompt.

## When it does not

- INT4 weights with zero points at one row: a [plain loop](../decode-gemv/TECHNIQUE.md) is faster (60 us against 72 at
  34816 x 5120, both at default settings). At 4 rows it depends on the loop's settings: 70 us
  tuned and 118 at its defaults, against 75.
- Long prompts that need speed and not identical bits: a library product is 10 to 30% faster there (see the
  measurements).
- Input widths that are not multiples of 32.

## How it works

**A block of the grid takes 16 to 128 matrix rows over all inputs**, and one or two columns of 8 activation rows.

1. Before it waits for the previous kernel, it loads what that kernel does not write: its first weights and its scales.
   They arrive while the previous kernel finishes.
2. It reads the activation rows, or quantizes them itself into shared memory, which saves a launch for small matrices.
3. The inputs are cut into a fixed number of splits. Each warp multiplies one split, one chain of matrix instructions
   from zero.
4. One thread an output adds the splits in order, applies the scales and stores.

Since all parts of a sum meet in one block, there is no second pass and no traffic through the cache. The number of
splits depends on the matrix only, which makes a row's bits independent of the rows beside it.

**Rows for prompts.** The same chains, with each decoded weight reused for 64 activation rows staged in shared memory.
Every row has the bits it has in decode.

**Almost 16-bit rows on the fast units.** A row can be split into two low-precision rows: the row quantized, and the
error of that quantized again. Both multiply the same weights and their sums are added at the end. The product runs at
half the 4-bit or 8-bit unit's rate, which is still two to four times the 16-bit unit's.

**Work after the product**, such as a gate or a sum of streams, is done in step 4 instead of in a kernel of its own. An
MLP's gate and up matrices, with rows interleaved by eights, give `act(gate) * up` in one launch.

## Port it to your engine

The engine supplies weights in the stated layouts, 16-bit rows on 16-byte boundaries, scratch for a separate quantizing
pass, and partial-sum buffers for calls of more than 16 rows.

Preserve:

- the split count as a function of the matrix;
- the instruction and the operand placement within a chain: they are part of the order;
- one quantizing rule for decode and prompt rows;
- the counter buffer left at zero between calls.

Reference: [row_tile.cuh](mma_rows_cuda/row_tile.cuh) (decode, for all formats),
[prompt_tile.cuh](mma_rows_cuda/prompt_tile.cuh), [code_prompt.cuh](mma_rows_cuda/code_prompt.cuh),
[tile_parts.cuh](mma_rows_cuda/tile_parts.cuh) (decoders and quantizers), and the tests:
[test_mma_rows.py](tests/test_mma_rows.py), [test_prompt_tile.py](tests/test_prompt_tile.py),
[test_epilogues.py](tests/test_epilogues.py). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

One RTX 5090, a call in a CUDA graph, weights from GPU memory, default settings, us, this kernel / a library on the same
weights:

| Weights and activations, outputs x inputs | 1 row | 4 | 16 | Library |
| --- | --- | --- | --- | --- |
| FP8 with FP8, 17408 x 5120 | 52 / 66 | 54 / 61 | 59 / 59 | cuBLASLt FP8 |
| FP8 with FP8, 2048 x 4096 | 5.6 / 16.5 | 5.6 / 15.6 | 8.4 / 14.7 | cuBLASLt FP8 |
| NVFP4 with NVFP4, 34816 x 5120 | 66 / 91 | 70 / 91 | 72 / 85 | cuBLASLt NVFP4 |
| NVFP4 with 16-bit, 34816 x 5120 | 64 / 67 | 65 / 67 | 80 / 71 | FlashInfer |
| BF16, 5120 x 6144 | 37 / 40 | 38 / 46 | 38 / 46 | cuBLAS |
| INT4, 34816 x 5120 | 72 / 61 | 75 / 65 | 105 / 254 | PyTorch INT4 |

This kernel's times include quantizing the activations; the library's do not.

Prompts of 2,048 and 8,192 rows run at 0.79 to 0.91 of a library's speed: 886 and 3,520 us against 722 and 3,028 for
NVFP4 with NVFP4 at 34816 x 5120. [The kernel's full timing
tables](README.md#measured) have more shapes and the variants that were no faster.

## Sources

- [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/):
  NVFP4.
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433): the 8-bit formats.
- [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537): MXFP8.
- [ARCQuant: Boosting NVFP4 Quantization with Augmented Residual Channels for LLMs](https://arxiv.org/abs/2601.07475):
  a residual quantized again and multiplied beside the first, as extra channels.
- [CUTLASS](https://github.com/NVIDIA/cutlass): warp-specialized matrix products, a model for the FP4 prompt kernel.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/):
  results that do not depend on the batch.
- crit's own work: one order for decode, windows and prompts.
