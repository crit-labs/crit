# 4-bit expert products with the same bits on every processor

Kernels for 4-bit weights and 4-bit or 8-bit activations in which the block sums are exact integers, so GPU decode, GPU
prompts and a CPU give identical results.

## The problem

When a
[CPU computes part of a layer's experts](../../../../inference/techniques/experts/host-expert-arithmetic/TECHNIQUE.md),
or experts move between CPU and GPU while serving, floating-point sums in different orders make the output depend on
where each expert happened to be. Forcing a CPU to imitate a GPU's FP32 order is exact but slow.

## When it helps

- Experts are split between CPU and GPU and the output must not show it.
- NVFP4 weights with 4-bit activations, or NVFP4 or INT4 weights with 8-bit ones.
- GPUs from compute capability 8.0, which need no FP4 matrix units for this.

## When it does not

- Everything runs on one GPU of the 12.0 family: FP4 matrix units are several times faster on prompts.
- Activations have to stay at 16 bits.
- Widths that are not multiples of 64.

## How it works

An NVFP4 value times two is an integer (0, 1, 2, 3, 4, 6, 8, 12 or a negative of these), and so is a quantized
activation. The dot product of 16 such pairs is an exact 32-bit integer, whatever instruction computes it: byte dot
products on GPU cores, 8-bit matrix units, or AVX-512 on a CPU. Then one fixed FP32 step a block:
`lane = fma(float(sum), weight_scale * activation_scale, lane)` with block `b` in lane `b mod 16`, a halving tree over
the lanes, and the row's factor.

- **Decode**: 1 to 8 tokens a matrix, on the CUDA cores, each half-warp holding one row's 16 lanes.
- **Prompts, staged**: blocks are visited lane by lane in the order the tree needs them, so an output keeps five
  registers rather than sixteen lanes. The block sums come from the 8-bit matrix units.
- **Quantizers and the gate** (SiLU times up) are defined with IEEE operations only and have CPU twins.
- **A native prompt kernel** for 4-bit activations gives up the shared order and accumulates in the FP4 matrix units.
  Use it where nothing has to match a CPU.

## Port it to your engine

The engine supplies each matrix's codes, block scales and factor, the activations quantized with the rule here, and a
list of jobs: a matrix, its rows and where the output goes.

Preserve:

- the scale product rounded before the fused step, lanes, tree and factor;
- the same quantizer and gate on both processors;
- explicit rounding intrinsics on the GPU, so the compiler fuses nothing else.

Reference: [int_block.cu](int_block_cuda/int_block.cu), [int_block.h](int_block_cuda/int_block.h),
[host_int.h](../../../../inference/techniques/experts/host-expert-arithmetic/code/host_int.h) (the CPU side),
[int_block_tests.cu](tests/int_block_tests.cu) (against a scalar oracle, bit for bit). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, tuned, random weights, us. The libraries compute other arithmetic (BF16 for decode, 4-bit activations for
prompts), so they bound the speed and do not give these bits.

| Outputs x inputs | 1 / 4 / 8 tokens | cuBLAS BF16 |
| --- | --- | --- |
| 1280 x 2560 | 12.3 / 22.5 / 36.9 | 10.2 / 16.4 / 16.4 |
| 2560 x 640 | 6.1 / 10.2 / 14.3 | 6.1 / 8.2 / 8.2 |

| Outputs x inputs | Staged, 128 / 1,024 / 4,096 tokens | cuBLASLt NVFP4 |
| --- | --- | --- |
| 1280 x 2560 | 36.8 / 75.8 / 294.9 | 12.3 / 12.3 / 26.6 |
| 2560 x 640 | 14.3 / 44.7 / 153.6 | 8.2 / 8.2 / 20.4 |

The native kernel, on Qwen3.8-27B's NVFP4 MLP matrices, reaches 0.89 to 0.96 of cuBLASLt's speed at 512 to 8,192 tokens.

## Sources

- [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/):
  the weight format.
- [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537): block-scaled formats.
- [CUTLASS](https://github.com/NVIDIA/cutlass): staged matrix products that accumulate in the instruction, a model for
  the prompt kernel.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/):
  why the order of additions matters.
- crit's own work: the integer order shared by CPU and GPU.
