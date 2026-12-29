# Multiplying a few rows by stored weights, read once

Matrix products of 1 to 16 activation rows with NVFP4, FP8, MXFP8, BF16 or INT4 weights, decoded on the fly, at about
the speed the weights can be read.

## The problem

A decode step multiplies a handful of rows by every weight, so its time is the time to read the weights. Two things get
in the way. Many library products take a narrow format on both operands or not at all, so 4-bit or 8-bit weights against
16-bit activations are first widened, which doubles or quadruples the read. And a library picks its algorithm by the row
count, so a token's result changes with the number of tokens beside it, and batched or speculative decoding stops
matching serial decoding.

## When it helps

- Decode with 1 to 16 rows a step, weights in one of these formats, 16-bit activations.
- INT4 checkpoints from AWQ or GPTQ at one row, on the CUDA cores: level with PyTorch's INT4 product and faster than the
  [tensor-core rows](../mma-rows/TECHNIQUE.md). At 4 rows it stays so with block sizes tuned for the matrix.
- A token must get the same result alone and beside others.

## When it does not

- Prompts, or more than 16 rows.
- Activations are quantized as well (W4A4, W8A8): the tensor cores take such operands as stored; use
  [those rows](../mma-rows/TECHNIQUE.md).
- INT4 at 4 rows with the default settings on a large matrix: 118 us at 34816 x 5120, against 75 for the tensor-core
  rows and 65 for PyTorch. From 8 rows on the tensor-core rows are faster, tuned or not.
- NVFP4 or FP8 weights where the tensor-core rows measure faster. Try both on your matrices.

## How it works

There are two ways to compute the same products.

**On the CUDA cores.** A warp owns one or a few matrix rows. Each lane loads 16 bytes of codes at a time, turns them
into FP32 values (exactly: a code times its block scale fits FP32) and multiplies every activation row by them, so a
weight is read once for all rows. The lanes' sums meet in one tree of shuffles, and the row's scale is applied once at
the end. A new weight format is a new decoder; the loop stays.

**On the tensor cores, in Triton.** Weights whose values fit a 16-bit float exactly are decoded to it, and a block of 16
rows by some hundreds of inputs is one dot product instruction. Long rows are split into a fixed number of parts whose
sums are added in order. This way costs the same for 1 to 16 rows, while the first grows compute bound past about 8.

**One order for every row count.** The split, the lanes and the tree follow the matrix's shape, never the number of
rows. That is what keeps a row's bits the same in every batch.

**Work beside the product.** The small kernel that follows (an activation, a gated product, a sum of streams) can run
where each output is finished, which saves a launch. Folding work in *before* the product did not pay, because every
block repeats it.

## Port it to your engine

The engine supplies the weights in the layout the kernel reads (codes, block scales, a factor a row), activation rows on
16-byte boundaries, and scratch memory for the split sums.

Preserve:

- the summation order as a function of the matrix alone;
- one of the two ways for a given matrix throughout: they sum in different orders;
- GPTQ's input permutation and zero-point convention, if the checkpoint has them.

Reference: [gemv_cuda.cuh](decode_gemv_cuda/gemv_cuda.cuh) (the CUDA loop), the decoders in
[formats.cuh](../../../core/include/crit_kcore/formats.cuh), [triton_any.py](torch-ext/decode_gemv/triton_any.py) and
[dot_gemv.py](torch-ext/decode_gemv/dot_gemv.py) (Triton), [test_decode_gemv.py](tests/test_decode_gemv.py) (against
FP64, and every row count alone and batched). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, a call in a CUDA graph with weights coming from GPU memory rather than the cache, default settings, us at 1 /
4 / 8 / 16 rows:

| Weights, outputs x inputs | CUDA cores | Triton |
| --- | --- | --- |
| FP8, 34816 x 5120 | 109 / 110 / 128 / 304 | 110 / 111 / 111 / 111 |
| BF16, 34816 x 5120 | 212 / 216 / 260 / 254 | 214 / 214 / 215 / 216 |
| NVFP4, 34816 x 5120 | 62 / 73 / 95 / 179 | 76 / 77 / 78 / 83 |
| INT4, 34816 x 5120 | 60 / 118 / 128 / 172 | 129 / 170 / 170 / 171 |

- **FP8**, Triton, tuned, on the 23 matrix shapes of Qwen3.8-27B: 1.4 to 2.7 times as fast as cuBLAS on the weights
  widened to BF16.
- **INT4**, CUDA cores, tuned, against PyTorch's INT4 product: level at 1 and 4 rows (58 / 70 us against 61 / 68 at
  34816 x 5120), 1.2 to 1.8 times as fast at 8 to 16, on three shapes.
- **NVFP4** against FlashInfer's: ahead on some shapes and behind on others (0.74 to 1.48 times its speed on two large
  matrices).
- Fusing a gated activation after a 2048 x 512 product took 2.12 us against 2.89 for two launches.

## Sources

- [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/):
  NVFP4.
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433): the 8-bit formats.
- [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537): MXFP8.
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978):
  AWQ's INT4 weights.
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323):
  GPTQ's INT4 weights.
- crit's own work: the split and its fixed order.
