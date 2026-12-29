# A 16-bit prompt product whose rows do not depend on the batch

A dense BF16 or FP16 matrix product with fixed tiles and one pass over the inputs whatever the number of rows, at about
cuBLAS's speed.

## The problem

When a server batches the prompts of several requests, a library product may pick another algorithm for the larger
batch. Its sums are then divided differently, and a request's logits depend on who else was being served.

## When it helps

- Prompts of several requests share a pass, or a prompt is cut into chunks of different sizes.
- Weights are 16-bit, or 4-bit weights are decoded to 16 bits for the prompt.
- You want source you control rather than a [pinned library algorithm](../pinned-gemm/TECHNIQUE.md).

## When it does not

- Quantized weights and activations with their own matrix instructions, which are much faster.
- Narrow matrices (about 5,000 outputs) at 32 to 128 rows, if speed matters more than identical bits: a library splits
  the sum over more of the GPU.
- Only repeatability of the *same* call is needed. Libraries give that already.

## How it works

Each output is one accumulator that takes the inputs in order in steps of a fixed size, with FP32 accumulation and one
rounding at the end. The tile, the number of warps and the depth of the load pipeline decide *which* outputs a block
computes and how its operands arrive, never the order of a sum. They are free to change with the row count: small tiles
fill the GPU at 16 rows, large ones reuse operands better at thousands.

The step along the inputs is the one parameter that belongs to the order. Fix it for each shape.

**Splitting the sum without losing the property.** Narrow matrices have too few tiles to fill a GPU. The sum may be
divided over several blocks, with FP32 partial sums added in a fixed order, as long as the number of parts comes from
the matrix's shape and not from the row count.

There is a Triton version (a few dozen lines) and a CUDA one, which stages operands through a ring in shared memory and
keeps its blocks alive over many tiles.

## Port it to your engine

The engine supplies row-major 16-bit operands with contiguous rows; the CUDA version needs 16-byte alignment and an
input width that is a multiple of 8.

Preserve:

- one step size a shape, and splits taken from the shape;
- FP32 accumulation and a single rounding.

If you change tiles with the row count, test on your GPU that both tiles give a row the same bits. That was verified on
compute capability 12.0 only.

Reference: [the Triton package](torch-ext/fixed_tile_gemm/__init__.py),
[cuda_gemm.cu](torch-ext/fixed_tile_gemm/cuda_gemm.cu), [test_fixed_tile_gemm.py](tests/test_fixed_tile_gemm.py). How to
build the sources: [the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, BF16 matrices of Qwen3.8-27B, speed relative to cuBLAS (above 1 is faster).

The CUDA version, tuned a shape, PyTorch 2.14.1:

| Outputs x inputs | 16 rows | 128 | 512 | 2,048 | 8,192 |
| --- | --- | --- | --- | --- | --- |
| 34816 x 5120 | 1.03 | 1.09 | 1.06 | 1.07 | 1.19 |
| 5120 x 17408 | 1.26 | 0.92 | 1.13 | 1.12 | 1.05 |
| 14336 x 5120 | 1.25 | 0.99 | 1.02 | 1.04 | 1.05 |

The Triton version runs at 0.82 to 1.19 untuned, and at 0.92 to 1.14 tuned on the first two matrices.

## Sources

- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/):
  why results change with the batch size and what to do about it.
- [Triton](https://github.com/triton-lang/triton): the language of one version.
- [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/): the library it was measured against.
- crit's own work: the fixed tiles for this purpose.
