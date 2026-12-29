# Choosing the arithmetic and the kernel for quantized matrices

For each stored matrix, decide what decode rows and prompt rows multiply and which kernel runs them, so that both are
fast and their results agree as closely as your engine needs.

## The problem

The fast kernel for one token and the fast kernel for a prompt are different programs that add in different orders, and
often use different arithmetic: 16-bit inputs in decode, 8-bit or 4-bit inputs in prompts. A token then gets other
logits when it is decoded, verified as a draft, or processed again from a cached prompt. With 4-bit inputs on one side
only, the difference measured here was 9% of the largest output. Libraries add another source: they choose an algorithm
by the number of rows.

## When it helps

- FP8, MXFP8, NVFP4, AWQ, GPTQ or BF16 checkpoints on an NVIDIA GPU.
- Prompt caches, speculative decoding or score comparisons, which mix decode and prompt results.
- Prompts are slow because 8-bit or 4-bit weights are multiplied in BF16.

## When it does not

- GGUF files: see [their page](../gguf-projections/TECHNIQUE.md).
- You need one universal decoder. Each format has its own packing, scales and rounding.

## How it works

**1. Choose the arithmetic.** "W4A8" means 4-bit weights times 8-bit inputs. Lower inputs make prompts much faster on
tensor cores and change the results. Use the inputs the checkpoint was calibrated for if it gives scales for them, and
measure quality otherwise. Let decode multiply the same quantized inputs as prompts wherever the two must agree. This
matters far more than the order of additions.

**2. Choose how closely rows must agree**, then the prompt kernel:

| Requirement | Prompt kernel |
| --- | --- |
| None beyond repeatable runs | the fastest matrix product, accumulated in the tensor cores |
| A row's bits do not depend on the prompt's length | the same product [pinned to one configuration](../../../../kernels/techniques/projections/pinned-gemm/TECHNIQUE.md) |
| A prompt row has its decode row's bits | [the decode kernel's own order](../../../../kernels/techniques/projections/mma-rows/TECHNIQUE.md), tiled for many rows |

**3. Choose the decode kernel** by format and row count:
[a matrix-vector kernel](../../../../kernels/techniques/projections/decode-gemv/TECHNIQUE.md) for a few rows, or
[a tensor-core tile](../../../../kernels/techniques/projections/mma-rows/TECHNIQUE.md) for windows and batches. Do not
switch between them by row count if a token's bits matter.

**4. Tell calls apart by purpose, not by length.** Mark each call as decode or prompt. A short last chunk of a prompt
must take the prompt path.

**5. Spend precision where it is cheap.** Matrices used only for drafts can be re-encoded in 4 bits, since the target
checks every draft. Doing the same to the output head or other target matrices changes the text: measure it.

**6. Fuse.** A product can apply the activation, gate or sum that follows, and a norm can write the quantized inputs the
next product needs.

## Port it to your engine

The engine supplies the format's exact layout: nibble order, scale type and grouping, zero points, and whether a global
scale multiplies or divides.

Preserve:

- packing and scale types: BF16 and FP32 scales are not interchangeable;
- each input row quantized on its own, never with a scale shared by a batch;
- stacked matrices with their own scales by row;
- a slow correct fallback for shapes a kernel does not take, reported instead of silent.

Reference: codecs in plain Python and C++ to test against: [nvfp4.py](code/nvfp4.py), [nvfp4.h](code/nvfp4.h),
[row_fp8.h](code/row_fp8.h), [fp8_block.h](code/fp8_block.h), [int4.py](code/int4.py) (AWQ and GPTQ repacking),
[quantizers.py](code/quantizers.py) (inputs), [reencoding.py](code/reencoding.py);
[device_matrices.py](code/device_matrices.py) shows the choices in one place. Test every path with the same row alone,
in windows of several sizes and in prompts of several lengths, and compare the bits.

## What was measured

One RTX 5090, at Qwen3.8-27B's matrix shapes. Prompt products against the library's product in the same arithmetic;
above 1 is faster than the library:

| Arithmetic, rows | Against | Ratio |
| --- | --- | --- |
| FP8 weights and inputs, 128 to 8,192 | cuBLASLt | 1.04 to 1.50 tuned, 0.96 to 1.34 default |
| NVFP4 weights and inputs, 34816 x 5120, 128 to 8,192 | cuBLASLt | 0.93 to 0.96 tuned |
| BF16, 16 to 128 | cuBLAS | 1.0 to 1.14, one shape 0.80 |
| BF16, past 256 | cuBLAS | 0.84 to 1.00 |

If decode multiplied 16-bit inputs while prompts multiplied quantized ones, outputs differed by up to 2.5% (FP8) and
8.8% (NVFP4) of the largest output. With the same quantized inputs in both, by at most 1e-5 and 7e-7.

INT4 (AWQ and GPTQ) at 1 / 4 / 8 / 16 rows, a 10240 x 5120 matrix: 20.8 / 23.3 / 30.5 / 57.2 us for the matrix-vector
kernel and 21.6 / 23.7 / 26.1 / 36.3 for the tile. Each kernel's page has its own tables. No whole-model speedup is
claimed here.

## Sources

- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433): the 8-bit formats.
- [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537): MXFP8's shared scales.
- [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/):
  NVFP4.
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978):
  AWQ's 4-bit weights.
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323):
  GPTQ's 4-bit weights.
- [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer): checkpoints with calibrated input scales.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/):
  results that do not depend on the batch.
- crit's own work: the choice of kernels by how closely rows must agree.
