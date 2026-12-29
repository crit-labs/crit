# A kernel for routed experts read as stored

Group a layer's routes by expert on the GPU and compute gate, up, activation and down for all of them in a few launches,
from BF16, FP8, NVFP4, MXFP4 or INT4 experts.

## The problem

A decode step of a mixture of experts multiplies a few tokens by many small matrices. A launch an expert costs more than
the work in it, and widening 4-bit experts to 16 bits quadruples what has to be read. Prompts pose the opposite problem:
thousands of routes, spread unevenly over the experts.

## When it helps

- Routed experts of the form `down(act(gate(x)) * up(x))`, SiLU or tanh-GELU, with widths that are multiples of 64.
- Decode of a few tokens over hundreds of experts.
- A token must get the same result alone, in a batch and in a prompt.

## When it does not

- Prompt speed on NVFP4 is all that counts: FlashInfer's fused layer was up to 1.7 times faster on the measured layers
  from 512 tokens on, though not on all of them.
- Experts of another form.

[The technique around the kernel](../../../../inference/techniques/experts/grouped-experts/TECHNIQUE.md) covers the
storage of experts, the table that finds them and the final sum.

## How it works

**Plan.** Sort the routes by expert, stably; cut each expert's routes into items of 8 (decode) or 32 to 128 (prompts).
Launches have a fixed maximum size, and blocks past the item count, which the GPU itself computed, exit at once.

**Compute.** A warp owns 16 rows of one expert and all routes of its item, so each weight is read once an item. Weights
are decoded to BF16 exactly and multiplied on the matrix units with FP32 sums. Every output is a single chain over the
inputs in ascending order for every item size, which is why the item size changes speed and not bits.

**Choose the arithmetic by format.** NVFP4 with 4-bit activations can use the FP4 matrix units of the 12.0 family, and
FP8 the FP8 units from 8.9 on, both with operands as stored. The integer order shared with a CPU is
[a variant as well](../int-block-experts/TECHNIQUE.md).

**One launch for a decode layer.** For up to 32 routes, plan, gate/up and down can be tasks of one persistent launch:
blocks take tasks from a queue, and a task issues its weight loads before it waits for its operands. One expert's down
rows then start while others are still computing gate and up.

**Combine.** Sum each token's rows in the router's order with fused multiply-adds, skipping routes that were not
computed here.

## Port it to your engine

The engine supplies the store of experts with a layout (offsets of each part), the table from expert to place, ids and
weights, and work buffers for the largest call.

Preserve:

- one chain an output, in input order;
- route rows kept apart until the final ordered sum;
- a stable sort;
- the declared activation precision: 4-bit inputs only where the experts carry input scales.

Reference: [grouped_experts.cu](grouped_experts_cuda/grouped_experts.cu), [plan.cuh](grouped_experts_cuda/plan.cuh),
[mma_experts.cu](grouped_experts_cuda/mma_experts.cu) (FP4 and FP8 units),
[tasks.cuh](../../../core/include/crit_kcore/tasks.cuh) (the persistent launch), [tests](tests). How to build the
sources: [the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, PyTorch 2.14.1, all experts in GPU memory, default settings, random routes:

| Experts | Decode layer, 1 / 2 / 4 / 8 tokens | Prompt of 2,048 / 8,192 tokens |
| --- | --- | --- |
| NVFP4, 16-bit inputs, 512 x top 10, 2560 x 640 | 30 / 49 / 85 / 152 us | 3.84 / 10.25 ms |
| NVFP4, 4-bit inputs, the same | 34 / 53 / 90 / 160 us | 4.17 / 10.60 ms |
| FP8, 113 x top 8, 4096 x 1536 | 109 / 190 / 341 / 590 us | 6.42 / 22.16 ms |
| BF16, 128 x top 8, 4096 x 1536 | 196 / 370 / 668 / 1,183 us | 6.58 / 22.91 ms |

- **One pass against FlashInfer's grouped product** on weights widened to BF16, NVFP4 experts, tuned: decode 1.7 to 5.2
  times as fast, prompts 1.3 to 4.3 times.
- **A whole NVFP4 layer against FlashInfer 0.7.3's fused layer**, FP4 units: 1.03 to 1.52 times as fast at 1 to 64
  tokens. Prompts of 512 / 2,048 / 8,192 tokens: 1,121 / 1,317 / 3,162 us against 1,098 / 1,330 / 2,715 (512 experts,
  top 10), and 347 / 741 / 2,218 against 300 / 441 / 1,426 (128 experts, top 8).
- **One launch a decode layer**: a recorded round of Qwen4-35B-A3B with three rows took 5,359 us instead of 5,635.

## Sources

- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538):
  routed mixtures of experts.
- [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/):
  the 4-bit format.
- [CUTLASS](https://github.com/NVIDIA/cutlass): warp-specialized matrix products, a model for the FP4 kernels.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): the fused expert layer it was measured against.
- crit's own work: the grouping without a readback and the shared order of decode and prompts.
