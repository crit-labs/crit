# Finding and replacing the small operations between matrix products

List the elementwise steps of a layer, give each one a fused call with a clear contract, and check that no token's
result depends on its batch.

## The problem

Between its matrix products, a transformer layer normalizes, rotates, gates and adds. Engines written with tensor
operations run each of these as a chain of small kernels. In decode, a launch costs more than the data it moves, so
hundreds of tiny kernels a token add up. They also hide a correctness problem: a framework's reduction over rows may
choose its order by the number of rows, and a token then gets other bits in a batch than alone.

## When it helps

- A trace of one decode step shows chains of casts, squares, means and multiplications.
- Speculative decoding or prompt caching needs a token to get the same bits in every batch.
- You want one tested definition of these operations for several models.

## When it does not

- The matrix product before or after can do the step in its own launch.
- Unusual normalizations, such as layer norm with a bias or group norm, which are not covered.

## How it works

1. Trace one decode step and group the kernels between products by what they compute together.
2. Replace each group by one call: RMS norm (optionally adding a residual first), head norms with rotary positions, a
   gated norm, activation products, sums over residual streams, decays and gates of a recurrent layer.
3. Keep the contract: read inputs in their own type, compute in FP32, round once at the output, reduce in an order fixed
   by the row's width.
4. Fuse two neighbouring calls only where the fused form gives exactly the bits of both, so that it can be switched off
   to check it.

Where no kernel is available, plain framework operations can keep the contract. In PyTorch, the built-in fused
`rms_norm` reduced each row independently of its batch on the GPU, while `mean` and `sum` over the last dimension did
not.

[The kernels](../../../../kernels/techniques/norms/fused-norms/TECHNIQUE.md) are a page of their own.

## Port it to your engine

The engine supplies each layer's norm weights, epsilon, rotary settings and gate layout from the model's configuration.

Preserve:

- the residual rounded to its stored type before it is normalized, if the model's reference does so;
- the rotary angle as the reference computes it: FP32 position times FP32 inverse frequency;
- finite, masked values in padding rows.

Reference: [rows.py](code/rows.py) (each operation in FP64, plain Python), [torch_norms.py](code/torch_norms.py) (torch
operations with the same contract), [conformance.py](code/conformance.py) (checks for your own version: against FP64,
rows alone and batched, strided inputs, CUDA graph replay).

## What was measured

RTX 5090, one kernel against the chain of torch operations, at Qwen3.8-27B's shape: a norm with residual took 2.4
against 11.2 us for one row, and query and key norms with rotary positions 5.0 against 58.7 us.
[The kernels' page](../../../../kernels/techniques/norms/fused-norms/TECHNIQUE.md#what-was-measured) has the table. The
effect on a whole model's speed is not recorded.

## Sources

- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467): the normalization.
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864): rotary positions.
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202): gated products such as SwiGLU.
- [Hyper-Connections](https://arxiv.org/abs/2409.19606): several residual streams and their mixing.
- crit's own work: the list of fused calls and the rule that a row's bits depend on its width alone.
