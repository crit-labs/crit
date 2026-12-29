# Running routed experts grouped, from one block of bytes an expert

Store each expert as one contiguous block, find it through a table, group a layer's routes by expert on the GPU, and
compute each expert once for all the tokens routed to it.

## The problem

A mixture-of-experts layer is many small matrix products on different weights. A loop over experts launches hundreds of
tiny kernels and has to read the routes back to the host first. Converting stored 4-bit or 8-bit experts to 16 bits
costs two to four times the memory and the read. And if decode and prompts use different kernels, a token's result
depends on which of them computed it.

## When it helps

- The model has top-k routed experts of the gated form `down(act(gate(x)) * up(x))`, with SiLU or tanh-GELU.
- The experts are stored in BF16, FP8, NVFP4, MXFP4 or INT4 and should be read as stored.
- Experts may live in a cache, move between memories, or be computed partly on the CPU.

## When it does not

- The experts have another form, or widths that are not multiples of 64.
- A provider's fused expert layer is faster on your GPU and shapes, and you do not need a token's result to be
  independent of the tokens beside it. Large NVFP4 prompts are such a case (see the measurements).

## How it works

**One block an expert.** Gate and up are stacked into one matrix of `2 * inter` rows; down follows, then scales, each
part at an aligned offset. Per-row factors and input scales are in the block too. An expert then moves between disk,
host and GPU as one copy, and a CPU can read the same bytes in place.

**A table from expert to place.** The kernel takes a store of blocks and an integer an expert: its place, or a negative
value for "not here", whose routes it skips. The same call thus serves experts that all fit and a cache of some of them.

**Group, compute, combine.** The routes are sorted by expert, stably, and cut into items of a few tokens for one expert.
Each item's gate and up rows are computed, then the activation, then down. Every route's output row is kept apart, and a
last pass sums each token's rows in the router's order. That last rule is what allows part of the rows to come from
somewhere else, such as the CPU, without changing the sum.

**No host round trip.** Every launch uses its largest possible size, and blocks past the GPU's own item count exit. The
call can therefore be recorded in a CUDA graph.

**Bits that do not depend on the batch.** Each output is one chain of multiplications in a fixed order whatever the
item's size, so a token's result is the same alone, in a batch, in decode or in a prompt. The
[kernel's page](../../../../kernels/techniques/experts/grouped-experts/TECHNIQUE.md) has the arithmetic for each format.

**Stored activation precision.** An NVFP4 checkpoint may declare 4-bit inputs (it carries an input scale) or leave them
at 16 bits. Follow the declaration a layer at a time, and never run a 4-bit layer whose scales are missing.

## Port it to your engine

The engine supplies:

- expert ids and routing weights for each token, and the experts' stored tensors at load;
- a store in GPU memory, and the table if not all experts are in it;
- the shared expert and the residual, added after the routed sum.

Preserve:

- each token's outputs summed in the router's order, as `fma(weight, row, sum)`;
- one fixed summation order an output, whatever the number of routes in the call;
- the block layout in one definition, used by the loader, the cache, the CPU and the kernel;
- padding tokens masked to id -1, so they read no expert.

Reference:

- [bundles.py](code/bundles.py): the layout of a block for each format, packing, and unpacking.
- [fallback.py](code/fallback.py): the whole computation in PyTorch. It is slow and correct; port against it.
- [prompt_items.py](code/prompt_items.py): how many routes an item of a prompt should take.
- Tests: [test_plugin.py](tests/test_plugin.py) (against an FP64 reference), [test_device.py](tests/test_device.py) (a
  route alone, batched, in parts, through a permuted store).

## What was measured

RTX 5090, every expert in GPU memory:

- 512 NVFP4 experts (2560 x 640, top 10), 16-bit inputs, default settings: a decode layer takes 30 us for one token and
  85 us for four, 0.92 to 1.31 TB/s of weights. The PyTorch version takes 20 ms for one token.
- 113 FP8 experts (4096 x 1536, top 8), default settings: 109 us for one token, 1.39 TB/s, and 96 to 112 TFLOPS in
  prompts of 2,048 and 8,192 tokens.
- NVFP4 experts without input scales (Inkling-2-Mini, 2304 x 1152, top 8), with inputs quantized to 4 bits at each row's
  own scale, against 16-bit inputs: 3.99 against 6.55 ms a layer at 4,096 tokens, 1.49 against 2.18 at 1,024, and slower
  at 16 (0.31 against 0.28). This changes the arithmetic, so check quality.

The kernel's page has more shapes and the comparison with a library's fused layer.

## Sources

- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538):
  the layer itself: a router and the experts it picks.
- [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/):
  the 4-bit format of the stored experts.
- crit's own work: one block an expert and the grouping by table.
