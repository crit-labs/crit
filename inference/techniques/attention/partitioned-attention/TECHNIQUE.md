# Attention split into parts and merged exactly

Split a sequence's keys into disjoint parts, attend each part separately, and merge the partial outputs by their
log-sum-exps into the output that attention over all keys would give.

## The problem

One long row of attention is one long job. On a single GPU, one thread block that walks 100,000 keys leaves the rest of
the device idle. Across GPUs, copying the whole KV cache to each wastes the memory you added them for.

## When it helps

- Decoding one or a few sequences at long context on one GPU: the parts run side by side.
- A KV cache spread over several GPUs.

## When it does not

- Short contexts: one part is enough, and the merge or the communication costs more than it saves.
- Many sequences at once already fill the GPU.

## How it works

Each part `r` runs ordinary attention over its own keys and returns its output `o[r]` and its log normalizer
`L[r] = log(sum(exp(scores)))`. The merge is

```text
M = max(L)
w[r] = exp(L[r] - M) / sum over s of exp(L[s] - M)
output = sum over r of w[r] * o[r]
global L = M + log(sum over r of exp(L[r] - M))
```

A part without visible keys gives zeros and `L = -inf`, so it weighs nothing. The result equals attention over all keys,
up to the rounding of another summation order.

**Who owns a key.** Across devices, position `p` goes to rank `p mod world` at local index `p / world`, so the ranks
stay balanced as the sequence grows. On one GPU, pieces of 16 to 128 positions go to partition `piece mod P`, or each
partition takes one contiguous chunk. The causal test always uses the global position.

**Stable bits.** If the split depends only on positions, and the merge runs in partition order, a token has the same
bits alone, in a batch and among drafts. A split by the number of rows in the batch loses that.

## Port it to your engine

Your engine supplies the queries, keys and positions, the same scale and mask for every part, and across GPUs a gather
of the normalizers and a sum of the weighted outputs.

Preserve:

- every visible key belongs to exactly one part. A missing or doubled part gives a plausible wrong answer, not an error;
- global positions in the causal test and in the rotary embedding;
- an all-empty row is an error, not zeros.

Changing the number of ranks means moving the cached keys.

Reference: [implementation.py](code/implementation.py), plain Python: `SequencePartition`, `attention_partial`,
`merge_partials`, `combine_and_scatter`. The one-GPU form is a kernel:
[paged KV attention](../../../../kernels/techniques/attention/paged-kv-attention/TECHNIQUE.md). Copy the partition cases
of [test_reusable_techniques.py](../../../../tests/test_reusable_techniques.py): uneven and empty parts, extreme
normalizers, dense and sparse keys, all against a direct softmax.

## What was measured

The split across GPUs: not measured, and no distributed runtime is supplied. The kernel page has the measurements of the
one-GPU form.

## Sources

- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889): attention
  over keys that are spread over several devices.
- [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005):
  attention kernels that split a row's keys over blocks and merge the parts.
