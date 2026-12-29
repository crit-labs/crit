# Sampling kernels: the whole sampling law on the GPU

Apply bias, penalties, temperature, top-k, top-p and min-p to rows of logits, draw a token with a counter-based random
number, and verify speculative drafts, without copying logits to the CPU and without sorting the vocabulary.

## The problem

Sampling on the CPU copies a row of 100,000 to 250,000 floats for each token and makes the GPU wait. On the GPU the
plain way is a sort of the vocabulary in every step. And if random numbers come from a generator with state, then
rejected drafts, batching and retries all change the text a seed gives.

## When it helps

- The decode step is a CUDA graph, and tokens should be chosen inside it.
- Requests with different sampling settings share a batch.
- Sampled requests should use speculative decoding.
- A structured-output mask must be applied on the GPU.

## When it does not

- Greedy decoding only: an argmax is enough.
- An engine whose host copy already overlaps with GPU work, and which does not speculate.

## How it works

[The inference side](../../../../inference/techniques/sampling/token-sampling/TECHNIQUE.md) explains the rules and the
verification of drafts. This page is about the kernels.

**Fast path.** Greedy rows and top-k up to 64 need only the best k + 1 tokens of a row. Blocks of 4,096 logits each keep
their best, and one block a row merges the lists, computes the weights in FP64 and draws. Rows without top-k take the
same path, which settles them if the draw lands in the top 64.

**Full path.** Rows the fast path cannot settle are marked, and a second set of kernels takes exactly those. It turns
values into integer keys with the same order and finds every boundary (top-k by count, top-p and the draw by weight)
with one search: walk the key's eight 4-bit digits from the top, sum the weights for each digit, and descend into the
digit where the running sum crosses the target. No sort is needed. A row's 1,024 threads can be spread over up to 32
cooperating blocks.

Both paths are always launched, and the choice is made on the GPU, so one graph serves every mix of requests.

**Draws.** The uniform number is Philox4x32-10 of the seed, the output position, a stream and a purpose. It needs no
stored state.

**Fixed sums.** FP32 partial sums over a fixed stride, then FP64 in thread order. A row's result does not depend on its
neighbours.

**Verification** treats every draft position as a row and writes one predicted token for each: the draft if it is
accepted, otherwise the correction. Log-probabilities can come from the same launches.

## Port it to your engine

The engine supplies FP32 logits, a record of sampling settings for each request in GPU memory, token counts for the
penalties, and scratch memory.

Preserve:

- the order of the steps (bias, bans, penalties, temperature, top-k, top-p, min-p) and one tie rule: higher value first,
  then lower id;
- penalties computed in FP64. Settings such as 0.8 are not exact in FP32, and rounding them moves a top-p boundary;
- draws keyed by output position and purpose;
- the hand-over to the full path of every row whose candidates cannot be proven sufficient.

Reference: [sampling.cu](sampling_cuda/sampling.cu) and [sampling.h](sampling_cuda/sampling.h);
[radix.cuh](../../../core/include/crit_kcore/radix.cuh) (the digit search);
[sampling.py](../../../../inference/techniques/sampling/token-sampling/code/sampling.py), a mirror in plain Python to
test against; [test_token_sampling.py](tests/test_token_sampling.py). The sources also include the repository's
[sampling.h](../../../../inference/core/include/crit/sampling.h), which holds the settings and the Philox draw. How to
build the sources: [the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

One RTX 5090, one request, a row of 248,077 logits, CUDA graphs:

| Draw | Fast path | Full path |
| --- | --- | --- |
| Top-k 20, top-p 0.95 | about 15 us | about 3.5 ms |
| Greedy | about 7 us | about 0.28 ms |
| Verify 8 drafts | about 20 us | about 4.6 ms |

A flat distribution at top-p 0.95 without top-k needs the full path, so measure with the settings your requests use.
Log-probabilities with 20 alternatives add about 4 us to a fast draw. These figures were not compared with a sort.

## Sources

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192): verifying sampled
  drafts.
- [Block Verification Accelerates Speculative Decoding](https://arxiv.org/abs/2403.10444): block verification.
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): top-p.
- [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082): min-p.
- [Random123](https://github.com/DEShawResearch/random123): the Philox generator.
- crit's own work: the fast path and the digit search for every boundary.
