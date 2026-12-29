# Top-k expert routing in one kernel

Compute a router's scores, pick the top k experts and weight them in a single launch, one warp a token.

## The problem

Written with tensor operations, routing is four to six kernels: softmax or sigmoid, a bias, a sort or top-k, a gather, a
renormalization and casts. Each is a launch for a few kilobytes of data, repeated in every layer. In decode the launches
cost more than the arithmetic. Ties and NaNs are also left to whatever the library's sort does.

## When it helps

- A mixture of experts decodes few tokens a step, with tens of expert layers.
- Results must not depend on how a library breaks ties.
- The step is recorded as a CUDA graph.

## When it does not

- The router limits how many expert *groups* a token may use. That rule is not implemented.
- More than 1,024 experts, or a top k above 32.

## How it works

Each warp takes one token's row and holds the experts spread over its 32 lanes.

1. The scores: softmax (a warp maximum and a warp sum) or sigmoid, before or after the selection, as the model defines.
2. A correction bias for each expert is added for the selection only; the weights come from the unbiased scores.
3. The top k come out one at a time by a warp-wide maximum over a key of value and index. The larger value wins, then
   the lower index. NaN ranks below everything, so a row of NaNs still picks valid, distinct experts and gives them
   weight 0.
4. The picked weights are renormalized (divided by `max(sum + epsilon, floor)`) and scaled, summed in selection order.

16-bit logits are widened and the weights rounded to the model's type in the same launch.

## Port it to your engine

The engine supplies the router's logits, and the model's rule: softmax or sigmoid, before or after selection, bias,
renormalization with its epsilon and floor, and scaling.

Preserve:

- the tie rule, and NaN below every number;
- the bias in the selection only;
- weights rounded where the model's reference rounds them.

Reference: [topk_routing_cuda](topk_routing_cuda), [routing.cuh](../../../core/include/crit_kcore/routing.cuh) (a row's
routing, usable inside another kernel), [test_topk_routing.py](tests/test_topk_routing.py) (against an FP64 reference).
How to build the sources: [the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, random logits.

Default settings, a CUDA graph of 48 selections, for 1 to 32 tokens: 5.6 to 6.3 us for 512 experts top 10, against 27.4
to 30.4 us for softmax and a stable sort in PyTorch; 2.8 to 3.5 against 19.4 to 22.9 us for 128 experts top 8.

Tuned, against PyTorch operations around the faster of `torch.topk` and FlashInfer 0.7.3's `top_k` (PyTorch 2.14.1):

| Router | 1 to 64 tokens | 512 | 4,096 |
| --- | --- | --- | --- |
| 512 experts, top 10, softmax | 8.2 us, 2.9 to 3.0x faster | 4.0x | 8.4x |
| 256 experts, top 8, sigmoid with bias | 8.2 us, 3.4x faster | 4.0x | 17.0x |

These single-launch times are at the timer's floor; the graph times above are the better guide for decode.

## Sources

- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538):
  top-k routing.
- [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664): a bias that
  affects selection only.
- crit's own work: doing it in one launch with fixed ties.
