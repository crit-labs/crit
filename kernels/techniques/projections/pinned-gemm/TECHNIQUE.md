# Pinning one library algorithm, so a prompt row does not depend on the prompt's length

Ask cuBLASLt for its list of algorithms once a matrix shape, keep the first whose sums do not depend on the row count,
and use it for every call.

## The problem

cuBLAS chooses an algorithm for each call from its row count, and algorithms divide a row's sum differently. The same
prompt token then gets slightly different values when the prompt is longer, cut into other chunks, padded to a recorded
size, or batched with another request. Where activations are quantized, one last-digit change can flip a whole code in
the next layer.

## When it helps

- You already use cuBLASLt for prompts and want its speed with row-count-independent results.
- Prompts are padded to recorded sizes, resumed from a cache, or share a pass with others.
- BF16, FP16, FP32, FP8, MXFP8, MXFP4 or NVFP4 on both operands, as far as the GPU's library supports them.

## When it does not

- Results may vary in the last digits, and the library's own choice is faster on your shapes. In the
  table below the pinned call took 10 to 16% longer in some cases with FP32 outputs, and 9 to 15% less for FP8 at 512 rows
  and more. The others are level.
- A prompt row must equal its *decode* row. This makes prompt rows equal to each other only; see
  [rows with one order](../mma-rows/TECHNIQUE.md).
- The library lists no suitable algorithm. On an RTX 5090 with cuBLASLt 13.1 that was so for FP8 with a scale a row;
  apply such scales after an unscaled product.

## How it works

A sum is divided by "split-K" or a reduction scheme. An algorithm without either computes each output in one pass over
the inputs, so the row count has nothing to change.

1. Ask the heuristic for its list at a typical row count (2,048 here).
2. Drop every algorithm with split-K or a reduction scheme.
3. Test the rest in order: rows of a 4,096-row call have to equal, bit for bit, the first rows of calls at 22 other row
   counts and slices at several offsets. Keep the first that passes.
4. Use it for every row count, letting the library validate each new count once.

Do not time candidates when choosing. Timing noise could pick another algorithm in the next process, and with it other
bits. For the same reason, do not substitute a different algorithm for short calls, even one that agreed on test data:
16-bit outputs hide most differences.

## Port it to your engine

The engine supplies the shapes, and operands in cuBLASLt's layouts (block scales in its tiled 128 x 4 layout). Load the
same cuBLASLt your framework loaded.

Preserve:

- no split-K and no reduction scheme;
- a choice from shape, format, device and library version, without timing;
- a new choice after any library update.

Reference: [pinned_gemm.cu](pinned_gemm_cuda/pinned_gemm.cu) (host code, a few cuBLASLt calls),
[the choice](torch-ext/pinned_gemm/__init__.py), [test_pinned_gemm.py](tests/test_pinned_gemm.py). How to build the
sources: [the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, cuBLASLt 13.1, pinned / the library's own choice, us:

| Format, outputs x inputs | 64 rows | 512 | 4,096 |
| --- | --- | --- | --- |
| BF16 to BF16, 34816 x 5120 | 235 / 236 | 891 / 905 | 6,841 / 6,901 |
| BF16 to FP32, 5120 x 17408 | 124 / 120 | 520 / 474 | 3,858 / 3,466 |
| FP8 to FP32, 16384 x 5120 | 71 / 61 | 211 / 232 | 1,324 / 1,560 |
| NVFP4 to BF16, 34816 x 5120 | 70 / 71 | 213 / 216 | 1,402 / 1,407 |

Choosing takes 0.03 to 0.1 s a shape, about 0.4 s for the first in a process.

## Sources

- [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/): cuBLASLt and its algorithm queries.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/):
  why the row count changes results.
- crit's own work: the rule that picks an algorithm.
