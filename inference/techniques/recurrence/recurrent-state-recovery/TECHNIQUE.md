# Undoing rejected drafts in recurrent layers

Use speculative decoding on models with recurrent layers without saving the state after every drafted token: keep the
state before the round and the small inputs of each step, and replay the accepted ones.

## The problem

A KV cache forgets rejected drafts by moving a pointer. A recurrent state cannot: each token has been mixed into a
matrix of megabytes a layer. Saving the matrix after every draft makes rollback easy, but a round then writes the whole
state once a token. In the layers measured below, that doubled the time of a decode step and needed 1.3 GiB a sequence
for a window of eight.

## When it helps

- Hybrid models (gated delta, and by the same idea other linear-attention layers) with speculative decoding.
- The state is large next to the inputs of a step.
- The accepted count is known only on the GPU, inside a recorded round.

## When it does not

- States of a few KiB, where saving each one is simplest.
- Token trees. Each branch needs its own state; draft chains instead.
- No speculative decoding.

## How it works

One token's update, with decay g, key k, value v and gate beta:

```text
G      = exp(g) * S
delta  = beta * (v - k . G)
S_next = G + outer(k, delta)
output = q . S_next
```

The update is fully described by k, g and delta, a few KiB a layer. Three ways to return to an accepted prefix of n
tokens:

| Strategy | During the round | After it |
| --- | --- | --- |
| Checkpoints | write the state after every token | copy the n-th |
| Recompute | keep the starting state, store k, g and delta | replay n updates now |
| Deferred | the same storage | record n; the next round replays them as it reads the state |

Deferred reads and writes the big state once a round and needs no work at commit. Anything that reads the state outside
a round (saving a prefix, copying a sequence) must first apply what is pending.

**Same bits.** Verification, replay and ordinary decode must use one update expression with the same order of fused
multiply-adds. `fma(S, decay, k*delta)` and `fma(k, delta, S*decay)` round differently, and the difference shows only
near ties.

**Repeatable commit.** If a stop rule later keeps fewer tokens, commit again with the smaller n from the round's start.

**Convolution windows** and every other per-token state return to the same n.

**Prompts** are computed in chunks: see
[the recurrent kernels](../../../../kernels/techniques/recurrence/recurrent-scans/TECHNIQUE.md). Their sums run in
another order than decode's, unless a form with equal bits is chosen.

## Port it to your engine

The engine supplies a pool of states, room for the inputs of the widest window, and the accepted count (a value in GPU
memory is enough).

Preserve:

- one update expression on every path;
- the round's starting state until the commit is final;
- the count of tokens a state stands for, kept beside it;
- failed or cancelled rounds leaving the old state in place.

Reference: [reference.py](code/reference.py) (plain Python, FP64), [device_states.py](code/device_states.py)
(`StatePool`, the three strategies), [chunked_prefill.py](code/chunked_prefill.py) (prompts in chunks, readable),
[the kernels](../../../../kernels/techniques/recurrence/recurrent-scans/TECHNIQUE.md). Test it by rolling a window back
to every possible count, continuing, and comparing state and outputs bit for bit with decoding the accepted tokens one
at a time.

## What was measured

One RTX 5090, 48 layers at Qwen3.8-27B's shape (16 key and 48 value heads, 128 x 128), convolution, scan and commit in
one CUDA graph, whole round in ms:

| Sequences x tokens | Deferred | Recompute | Checkpoints |
| --- | --- | --- | --- |
| 1 x 1 | 0.51 | 0.71 | 1.01 |
| 1 x 8 | 1.06 | 1.14 | 1.94 |
| 4 x 1 | 1.19 | 2.05 | 3.19 |
| 4 x 8 | 2.60 | 3.13 | 6.50 |

Memory beside the states, for windows of 8: 25 MB a sequence (deferred), 144 MiB (recompute), 1.3 GiB (checkpoints). All
three gave identical bits. Tokens per second with drafts, on a whole model, are not recorded here.

## Sources

- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464): the gated delta rule.
- [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484):
  computing it in chunks for prompts.
- [STree: Speculative Tree Decoding for Hybrid State-Space Models](https://arxiv.org/abs/2505.14969): speculative
  decoding for models with state-space layers.
- [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692): a decay for each key
  row.
- crit's own work: the deferred commit and the comparison of the three strategies.
