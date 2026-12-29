# FP8 products that give decode and prompts the same bits

Products of FP8 weights and FP8 activations, both with block scales, in one summation order shared by a decode kernel
and a prompt kernel, with faster prompt kernels beside them for engines that do not need identical bits.

## The problem

FP8 checkpoints store scales a tensor, a row, 32 inputs (MXFP8) or a 128 x 128 block. For the last kind the RTX 50
series had no library product at all with cuBLASLt from PyTorch 2.14.1. And where products exist, the kernel that
decodes one token sums in another order than the one that processes the prompt, so a token's logits depend on the path
it took.

## When it helps

- FP8 weights with block scales, on a GPU with FP8 matrix units (compute capability 8.9 on).
- A decoded, verified and prefilled token must agree exactly.
- Fast prompts for scales a row: the kernel for those was faster than cuBLASLt on the measured shapes.

## When it does not

- MXFP8 on both operands and only speed counts: cuBLASLt is about 10% faster from 512 tokens on.
- GPUs older than 8.9.
- 16-bit activations; use [decode rows](../decode-gemv/TECHNIQUE.md) for those.

## How it works

**The shared order.** For each block of 32 inputs, one FP8 matrix instruction from a zero accumulator gives a block sum.
The sum is multiplied by `weight scale * activation scale` and added, as one fused step, to lane `block mod 16`. The 16
lanes are added in a halving tree. Decode rows, a simple prompt kernel and a staged one all do exactly this, so a
token's bits never depend on which of them ran, or on the tokens beside it.

**The staged prompt kernel** visits the blocks lane by lane, in the order in which the tree uses the lanes. An output
then holds one running lane and a few partial sums instead of 16 lanes, which is what frees registers for larger tiles.
Quantized activations can be written in that visiting order from the start, so their loads become contiguous.

**The faster prompt kernels** let the matrix units accumulate over many blocks. Which one applies depends on the scales:

- constant along the inputs (one a row): accumulate everything, multiply once at the end;
- MXFP8: the block-scaled instruction applies the scales;
- anything else: accumulate while neither operand's scale changes, then fold that span in with one multiply-add.

Their bits follow the token count and the tuning.

## Port it to your engine

The engine supplies the codes, a table of scales with its granularity along rows and inputs, and activations quantized
with one scale a group of 32 inputs or a multiple of it.

Preserve:

- the lane of each block, the rounding of the scale product, and the tree;
- the check on your GPU. What a matrix instruction does inside a block is not specified, so equal bits are established
  for one architecture at a time.

Reference: [fp8_block.cu](fp8_block_cuda/fp8_block.cu),
[declared_rows.cuh](../../../core/include/crit_kcore/declared_rows.cuh) and
[declared_staged.cuh](../../../core/include/crit_kcore/declared_staged.cuh) (the loops),
[fp8_block_tests.cu](tests/fp8_block_tests.cu) and [fp8_block_order_tests.cu](tests/fp8_block_order_tests.cu) (compile
with nvcc alone; run them on the target first). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, weights from GPU memory.

| Kernel | Scales | Bits | At 2,048 tokens and more |
| --- | --- | --- | --- |
| Simple prompt kernel | any | shared with decode | 79 to 97 TFLOPS |
| Staged | any | shared with decode | 180 to 255 |
| Accumulating, spans | any | its own | 315 to 350 |
| Accumulating, MXFP8 | MXFP8 | its own | 390 to 440 |
| Accumulating, rows | a row | its own | 480 to 530 |

- **Decode**, MXFP8, tuned: 14.3 us against cuBLASLt's 22.5 at 5120 x 2560 for 1 to 8 tokens, 47 to 49 against 66 at
  12288 x 5120.
- **Scales a row**, on Qwen3.8-27B's FP8 matrices, tuned: 1.04 to 1.50 times cuBLASLt's speed from 128 to 8,192 tokens.
- **The price of the shared order**: the staged kernel reaches 0.41 to 0.75 of cuBLASLt's MXFP8 product.
- **128 x 128 scales**, on DeepSeek V4 Flash's attention matrices, against cuBLASLt's MXFP8 product, which does less
  work: 1.0 to 1.3 times its speed on small matrices and short prompts, 0.65 to 0.9 elsewhere.

## Sources

- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433): the 8-bit formats.
- [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537): MXFP8's shared scales.
- [CUTLASS](https://github.com/NVIDIA/cutlass): staged products that accumulate in the instruction, a model for the
  prompt kernels.
- crit's own work: the order shared by decode and prompts.
