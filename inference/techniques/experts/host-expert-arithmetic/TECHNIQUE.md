# Computing experts on the CPU with the GPU's exact bits

Fix the order of every multiplication and addition of an expert, and implement that order on both processors, so that
moving an expert between CPU and GPU never changes a token.

## The problem

When some of a layer's experts run on the CPU, which ones do depends on the cache, and so on earlier requests. CPU and
GPU libraries round and sum in different orders. The same prompt then gives slightly different logits from one run to
the next, near-ties flip, and greedy output stops repeating. The bug is hard to find because nothing is wrong in either
half.

## When it helps

- [Experts do not fit the GPU](../expert-offload/TECHNIQUE.md) and the CPU computes some of the misses.
- Output must repeat, or must not depend on earlier requests.
- Host memory reads faster than the link copies, which gives the CPU a chance to win at all.

## When it does not

- Every expert fits on the GPU, or a measured trial gives the CPU no share.
- The GPU side is a library product whose summation order is not specified. Replace it, or accept the drift.
- The output may differ slightly from run to run: then the CPU's fastest arithmetic is the simpler choice.

## How it works

**The FP32 order.** Element `k` of a row goes to lane `k mod 16`. Each step is
`lane = fma(round(code * scale), x[k], lane)`, in increasing `k`. The lanes are then added in a halving tree, and the
sum is multiplied by the row's final factor. Sixteen lanes fit one AVX-512 register, two AVX2 registers, or a loop any
compiler vectorizes. Interleaving rows and splitting them over threads leaves each row's own steps alone.

**The integer order, which is fast as well.** A 4-bit weight times two is a small integer, and so is an activation
quantized to 4 or 8 bits a block. The dot product of a 16-value block is then an exact integer, and every processor's
integer instructions agree on it in any order. Only one FP32 step a block is left to fix:
`lane = fma(float(sum), weight_scale * activation_scale, lane)`, block `b` in lane `b mod 16`, then the halving tree.

For a checkpoint that declares 4-bit inputs this is its own arithmetic. For a weight-only checkpoint, 8-bit inputs are
an extra approximation to be judged for quality.

**The rest of the expert must match too.** The activation needs an exponential, and GPU and CPU libraries differ there.
Build it from IEEE operations only (fused multiply-adds and an exact power-of-two scaling), and use the same quantizer
for the intermediate on both sides.

**Return rows, not sums.** The CPU returns one row for each route, and the GPU adds them in the router's order. A sum
made on the CPU would depend on which experts it was given.

## Port it to your engine

The engine supplies:

- a GPU kernel written to the same order;
  [this one](../../../../kernels/techniques/experts/int-block-experts/TECHNIQUE.md) computes the integer order;
- how gate, up and down are composed, and a decoder if the checkpoint stores scales in its own way;
- a worker pool, and a CPU share decided by timing both processors together: they share host memory's bandwidth.

Preserve:

- one rounding for each step of the order, with the compiler's fused-multiply contraction turned off;
- lane assignment, block order and the pairing of the final tree;
- scales decoded to exactly the values the GPU uses, and the row's final factor applied the same way;
- the same exponential, gate and quantizer on both sides.

Reference:

- [implementation.py](code/implementation.py): the FP32 order in plain Python, the easiest place to start.
- [declared.py](code/declared.py): both orders, the quantizers and the gate in PyTorch, on any device.
- [host_int.h](code/host_int.h), [host_int.cpp](code/host_int.cpp), [host_int_avx2.cpp](code/host_int_avx2.cpp),
  [host_int_avx512.cpp](code/host_int_avx512.cpp): the integer order, scalar and vectorized.
- [host_nvfp4.h](code/host_nvfp4.h), [host_nvfp4.cpp](code/host_nvfp4.cpp) and the files beside them: the FP32 order,
  with a portable path for Arm and RISC-V.
- [native.py](code/native.py): builds the C++ into a shared library at load.

Check each vector path against the scalar one bit for bit, then the GPU kernel against the same oracle on the target.

## What was measured

One Ryzen 5 9600:

- The integer order on 6 threads under WSL2, AVX-512, weights interleaved: 40 to 42 GB/s of weights for one token, 26
  for three, 16 to 22 for eight. With rows stored plainly: 30 to 40, 20, and 11 to 16.
- The FP32 order, one thread under Windows, AVX-512, 4096-column rows: about 8 GB/s for one token.

Not measured: Arm and RISC-V.

## Sources

- [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/):
  the weight format.
- [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537): block-scaled formats in general.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/):
  why the order of additions changes a model's output.
- crit's own work: both orders of operations and their implementations on CPU and GPU.
