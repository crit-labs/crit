# Kernels for recurrent layers: gated delta, state-space and short convolutions

Run linear-attention and state-space layers fast in both directions: prompts in parallel chunks on the matrix units, and
decode over many sequences' states in one launch, with ways to undo rejected drafts.

## The problem

A recurrent layer's state after a token depends on every token before it, so a prompt looks sequential. Done token by
token it leaves the GPU mostly idle. Decode has other troubles: each sequence has a state of megabytes that every step
reads and rewrites, and speculative decoding must be able to return to the state before a rejected token. A state cannot
simply be truncated as a KV cache can.

## When it helps

- Hybrid models with gated delta layers, Mamba-2 state-space layers or short causal convolutions.
- Prompts of hundreds of tokens or more.
- Several sequences, or speculative windows, a step.

## When it does not

- Pure attention models.
- Recurrences with other update rules.
  [Products of several reflections a token](../../../../inference/techniques/recurrence/householder-recurrence/TECHNIQUE.md)
  have a page of their own.
- One sequence without drafts, if speed alone counts: FlashInfer's decode step was faster at 1 to 16 rows on a state
  that was already in the cache.

## How it works

**Prompts in chunks.** Within a chunk of 32 or 64 tokens the delta rule can be solved at once. With keys K, scaled
queries Q, values V, gates beta and cumulative decays, build the lower triangular matrix `A` of gated key products and
invert `I + A`, which is small. All of the chunk's updates are then matrix products with the chunk's *starting* state.
Only that state passes from chunk to chunk.

- Pass 1, all chunks in parallel: `K K^T`, `Q K^T`, the inverse and the decays.
- Pass 2, chunks in order: each block of the grid owns some columns of the state, which stay in registers.

**Precision.** With operands in FP16 the results are off by about 1e-3 relative. Writing each FP32 operand as the sum of
two BF16 numbers doubles the matrix instructions and brings the error near FP32's. In the measurements below it was also
faster, for other reasons.

**Exact prompt rows.** A token's bits depend only on its chunk's starting state and the chunk's tokens so far. If decode
keeps the state at the last chunk boundary and recomputes the open chunk, decode and prompts agree bit for bit.

**Decode over a pool.** One launch updates many sequences' states, found through a table. The state lies as
`[key width][value width]`, and a block owns 32 value columns. Each row says how it commits:

- *stash*: keep each token's key, decay and update, and let the next step replay the accepted ones first;
- *checkpoints*: write the state after every token;
- *recompute*: keep the start state and replay the accepted tokens when they are known;
- *final*: write the end state, for prompts.

All of them use one update expression, so they give the same bits as decoding the accepted tokens one at a time.
[Undoing rejected tokens](../../../../inference/techniques/recurrence/recurrent-state-recovery/TECHNIQUE.md) explains
when each one pays.

**Convolutions** with 2 to 8 taps carry a window of past inputs, with the same commit choices.

## Port it to your engine

The engine supplies keys, queries, values, log decays and gates for each token, and an FP32 pool of states and
convolution windows.

Preserve:

- the state in FP32;
- decays computed so that values near 1 stay exact (FP64 exponential, rounded once), or long generations drift;
- one update expression in every path;
- keys normalized exactly once, either by the caller or in the kernel.

Reference: [the CUDA sources](recurrent_scans_cuda) (`delta_pairs.cu` is the two-term prompt form),
[the Python calls](torch-ext/recurrent_scans/__init__.py), [bench.py](bench.py) (an FP64 recurrence to test against),
[tests](tests). How to build the sources: [the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090. Prompts, us a layer, 16 key and 32 value heads of 128:

| Tokens | FP32 on CUDA cores | FP16 on matrix units | Two BF16 terms |
| --- | --- | --- | --- |
| 512 | 261 | 65 | 55 |
| 2,048 | 1,170 | 230 | 152 |
| 8,192 | 4,483 | 883 | 586 |
| Largest error against FP64 | 1.7e-6 | 2.8e-3 | 3.2e-5 |

Against FlashInfer 0.7.3 at Qwen3.8-27B's shape (16 key and 48 value heads), the FP16 form took 65 / 221 / 829 us for
512 / 2,048 / 8,192 tokens, and FlashInfer 153 / 292 / 841.

Decode rows at that shape, states not in the cache, us:

| Rows | Loads staged ahead | Plain | FlashInfer |
| --- | --- | --- | --- |
| 1 | 8.2 | 8.2 | 6.1 |
| 4 | 14.3 | 16.4 | 14.3 |
| 16 | 38.9 | 41.5 | 55.9 |

At the same shape, a round of 48 layers (convolution, scan and commit) in one CUDA graph takes 0.51 ms for one token and
1.06 for a window of 8. Writing a state after every token costs up to 2.5 times the stash, and recomputing up to 1.7
times. Mamba-2 speeds are not recorded.

## Sources

- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464): the gated delta rule.
- [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484):
  solving a chunk at once.
- [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060):
  Mamba-2.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention): the chunked algorithms (MIT).
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): its gated delta kernels, whose staging the decode rows
  follow (Apache-2.0).
- crit's own work: the pooled rows with their commits and the two-term prompt form.
