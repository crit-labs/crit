# recurrent-scans

CUDA kernels for the recurrent layers of hybrid language models, crit's kernel `recurrent-scans` (operations
`gated-delta`, `ssd-scan` and `causal-conv`, recurrent-state-recovery's):

- **Gated delta** (Qwen3-Next / Qwen3.5 gated DeltaNet): `gated_delta_prefill`, a chunked two-pass prefill (64-token
  chunks) in FP32 on CUDA cores (register-blocked for 128-dim keys) or, with `tensor_cores=True`, the chunked WY form on
  tensor cores (FP16 operands, FP32 accumulation and state); `pool_delta_prompt`, the same form at FP32's accuracy for a
  model's BF16 rows (every FP32 operand in two BF16 parts); and `gated_delta_scan`, a token-by-token scan for decode
  and speculative verify.
- **Mamba-2** state-space recurrence: in the pool rows as `pool_delta(..., linear=True)`, the form crit's Mamba-2
  engines run (the nemotron-h model technique), and for one sequence `ssd_prefill` and `ssd_scan`.
- **Short causal depthwise convolution** with its carried window: `causal_conv1d`.
- **Pools of sequences** for serving many requests and speculative rounds, one launch over many sequences' rows, each
  from its own sequence's state in a pool `[layers][sequences][v_heads][dk][dv]` (FP32). Rows come from a table the host
  writes or from a captured round's device tensors and a slot table, so a round is captured once.

| Pool function | Runs |
| --- | --- |
| `pool_delta` | Decode and verify rows: keys and queries L2-normalized inside the scan, BF16, FP16 or FP32 inputs, grouped key heads, dk up to 256 and any dv. `linear=True` runs the decayed linear recurrence instead of the delta rule (Mamba-2's state-space scan: delta = beta v, without the correction by k . S) with the same commits |
| `pool_conv` / `conv_segments` | The causal convolution over pooled windows (2 to 8 taps, and 2 to 4 taps at dilation 2 to 4, the dilation read from the window's width, `pool_conv_supported`), deferred the same way, long rows split into 32-row segments with the same bits (`conv_segments_rows`: several such rows in one launch) |
| `pool_conv_prompt` | One sequence's prompt chunk padded to a captured graph's bucket, its sequence and real length read on the device, the padding output as zeros and the window moved past the real inputs only (with `pool_delta`'s FINAL row written into the live state, a chunk replays for any sequence and length) |

A `pool_delta` row's kind says how it commits (writing the accepted count and selecting a checkpoint are the caller's):

| Row kind | Keeps |
| --- | --- |
| `STASH` (deferred) | Each token's normalized key, decay and delta; the sequence's next row replays the accepted prefix first |
| `CHECKPOINTS` | The state before and after every token |
| `RECOMPUTE` | Its start state (`pool_delta_replay` commits) |
| `FINAL` | Its final state (a prompt row) |

The scans are column invariant (a token decoded alone equals the same token inside a multi-token verify, bit for bit)
and can write the state after every token (`checkpoints`), which speculative decoding needs to roll back rejected
drafts. The pool rows add row invariance (a row's bits do not depend on the rows beside it) and one update expression on
every path (verify, checkpoint, stash replay, recompute), so every commit strategy gives the same bits as decoding the
accepted tokens one by one. Per-token decays are FP64 `exp` rounded once to FP32, so a decay near 1 does not drift the
state over a long decode. The state and the arithmetic are FP32. The single-sequence functions take FP32 inputs and
update the state in place, with key dims 64 or 128 and value dims a multiple of 64 (Mamba-2: d_state 64 or 128, head_dim
a multiple of 32); the pool rows take FP32, BF16 or FP16 inputs, key dims 1 to 256 and any value dim.

GPUs: NVIDIA sm_80 and newer (kernel.json's capabilities: 8.0 to 12.1). FP32 SIMT, and for the tensor-core prefill
mma.sync m16n8k16 (FP16, FP32 accumulation), ldmatrix and cp.async, all from sm_80 on; no architecture-specific
instruction. The prefills take up to 98,816 bytes of shared memory a block (the tensor-core prefill's two stages at
dk 128; the FP32 passes up to 96 KB), within the 99 KB a block every one of those GPUs offers.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## The prefill on tensor cores (`delta-prefill-tc`)

`gated_delta_prefill(..., tensor_cores=True)` computes the chunked WY (UT-transform) form of the gated delta rule, the
algorithm of flash-linear-attention's `chunk_gated_delta_rule` (MIT) and FlashInfer's chunked gated-delta prefill
(Apache-2.0), written here from the algorithm (no code adapted). Per value head and 64-token chunk with start state S,
cumulative log decays G, keys K, scaled queries Q and values V:

```text
A = strictly lower(beta_i e^{G_i - G_j} k_i . k_j),  T = (I + A)^-1,  Tb = T diag(beta)
delta = Tb (V - diag(e^G) K S)          O = diag(e^G) Q S + P delta,  P = lower(e^{G_i - G_j} q_i . k_j)
S' = e^{G_last} S + (diag(e^{G_last - G}) K)^T delta
```

- **Pass 1** (block per key head and chunk, every chunk at once): K and Q to FP16, `K K^T` and `Q K^T` by mma.sync once
  for all the key head's value heads, then per value head A, `T` by forward substitution in FP32, `Tb`, `P` and G.
- **Pass 2** (block per value head and `WARPS` x 16 value columns, the chunks in order): each warp keeps its slice of
  the state transposed in FP32 MMA accumulators, whose registers are also the operand of the next product (flash
  attention's reuse of its score tile), so no data moves between lanes. The chunk's K, Q, Tb and P stream through
  `STAGES` cp.async shared-memory stages.
- **Overlap** (`OVERLAP` 1; the default is 0, two launches): one launch holds both passes, pass 1's items taken by the
  blocks pass 2 leaves free. The host takes it only where every block fits on the device at once.

Numerics: products of FP16 operands (each rounded once a chunk) summed in FP32; the inverse, the gates and the state in
FP32. BF16's 8 bits fail the bench's tolerance. Values and states must lie within FP16's range (|x| < 65504; keys and
queries are normalized). On the bench's prompts the outputs are within 8.3e-5 and the final state within 8.5e-4 of the
FP64 recurrence (1e-3 + 1e-3|x| allowed). `exactness` repeatable: a prompt row's bits follow the prompt's length. dk 64
or 128, dv a multiple of 16; scratch `delta_tc_scratch_bytes`.

## A prompt at FP32's accuracy on tensor cores (`delta-prompt-pairs`)

`pool_delta_prompt` is the same chunked WY form over 32-token chunks for a model's BF16 rows, one sequence's prompt from
its pool state, with no operand rounded away:

- keys, queries and values arrive in BF16 and are multiplied as they are; their L2 normalization is a factor on the
  FP32 sums;
- every operand that is FP32 (the state, `T diag(beta)`, `P`, the deltas) is the sum of two BF16 numbers, `hi` the value
  rounded and `lo` the rest rounded, 16 bits of significand between them, so a product with it is two MMAs into one
  FP32 accumulator.

A single 16-bit operand anywhere puts the outputs 1e-4 to 1e-3 off, relative, where pairs stay within a few 1e-6 to
3e-5: FP32's own error over a long prompt. A captured prompt chunk reads its sequence and real length on the device,
padding taking no step. A token's bits follow the tokens before it and its 32-token chunk, so a prompt cut at multiples
of 32 has one prompt's bits. `exactness` repeatable; dk 64 or 128, dv a multiple of 8.

RTX 5090, 16 key and 32 value heads of 128, us a layer, against the two other chunked prefills on the same prompts:

| Tokens | `delta-prefill-rb` (FP32) | `delta-prefill-tc` (FP16) | `delta-prompt-pairs` |
| --- | --- | --- | --- |
| 512 | 261 | 65 | 55 |
| 1,024 | 502 | 114 | 86 |
| 2,048 | 1,170 | 230 | 152 |
| 4,096 | 2,274 | 449 | 296 |
| 8,192 | 4,483 | 883 | 586 |
| largest error against FP64 | 1.7e-6 | 2.8e-3 | 3.2e-5 |

## The chunk-aligned exact form (`delta-chunk-rows`)

`delta-prefill-tc`'s bits for a token depend on the prompt only through the token's 64-token chunk (counted from the
prompt's first token) and the state at that chunk's start. So recomputing a chunk so far from its start state gives
every token of it the bits the whole prompt gives it, however many of the chunk's later tokens the launch also holds,
and the state after a complete chunk is the prompt's state there.

`gated_delta_chunk_rows` runs many such rows in one launch pair: meta int32 [rows, 4] = (first, tokens, slot_in,
slot_out), row r the packed tokens first .. first + tokens - 1, chunked from its first token (the caller starts a row at
a 64-aligned position of its sequence), from `states_in[slot_in]`; the state after the row's complete chunks goes to
`states_out[slot_out]` (not written when slot_out < 0 or the row completes no chunk), the row's outputs to its tokens'
rows of `out`.

| Step | Row |
| --- | --- |
| Decode | The chunk so far plus the new token, from the chunk's start state |
| Verify window | The same with more tokens, crossing a boundary when it reaches one |
| Prompt | From position 0 |

All of them give a token the same bits, so an engine whose recurrent layers decode this way has exact prompt rows on
tensor cores. The state kept per sequence is the last boundary's plus the chunk's tokens, not the running state.

## Structures and knobs

kernel.json lists each way the kernel computes as a structure; five of them have knobs a sweep tunes per layer shape
(key and value heads, dk, dv) and row count:

| Structure | Knobs (default) | What they change |
| --- | --- | --- |
| `delta-prefill-rb` (`gated_delta_prefill`, dk 128) | `COLS` 16 / 32 / 64 (64), `THREADS` 128 to 1024 (512), `MINB` 0 / 2 (0) | pass 2's block: the value columns it owns (so the grid, value heads x dv / COLS), its threads and so each thread's tile rows, the minimum blocks a multiprocessor in `__launch_bounds__`. The tuning is looked up by the prompt's tokens |
| `delta-prefill-tc` (`gated_delta_prefill(tensor_cores=True)`, dk 64 / 128) | `WARPS` 1 / 2 / 4 / 8 (4), `STAGES` 1 / 2 (2), `OVERLAP` 0 / 1 (0) | pass 2's block: its warps (16 value columns each, so the grid, value heads x dv / (16 WARPS)), its shared-memory stages (2: the next chunk's tiles load during the current one), and whether both passes share one launch. Looked up by the prompt's tokens |
| `delta-prompt-pairs` (`pool_delta_prompt`, dk 64 / 128) | `WARPS` 2 / 4 / 8 (4), `STAGES` 2 / 3 (2) | pass 2's block: its warps (8 value columns each, so the grid, value heads x dv / (8 WARPS)) and the shared-memory stages its chunks load through |
| `pool-delta` (`pool_delta`) | `SLOTS` 1 / 2 / 4 (1), `PREFETCH` 0 / 1 (1), `MINB` 0 to 6 (0), `LANE_COLS` 4 / 8 / 16 (4) | the 32-column slots a block covers, whether the next token's inputs load while the current one updates the state, the minimum blocks a multiprocessor, the value columns a lane holds (a slot then takes 32 / LANE_COLS warps, a lane reading 16 to 64 contiguous bytes a key row). The tuning is looked up by the launch's rows (sequences) |
| `pool-delta-pipe` (`pool_delta(pipelined=True)`) | `LANE_COLS` 4 / 8 / 16 (8), `ITEMS` 1 / 2 / 4 / 8 (1), `STAGES` 1 / 2 (1), `MINB` 0 / 2 / 4 / 6 (0) | the value columns a lane holds (a block then has 32 / LANE_COLS warps), the slots a block runs one after another, the slots' state tiles in flight ahead of the one running, the minimum blocks a multiprocessor. Looked up by the launch's rows |

No knob changes a value, and none is an order knob. `pool-delta`'s pending counts and stash parities belong to each 32
value columns whatever the block, so a row run in one configuration continues one run in another, and a row's bits are
the same in every configuration, beside any rows and in `pool-delta-pipe`, in any mix from call to call.

The other structures (the prefill at dk 64, the commit replay, the pool convolutions, the single-sequence scans and
convolution, Mamba-2) have no knobs: their blocks are either the pending counts' slots, which a tuning must not change
between calls, or a path no plugin times. No plugin calls the single-sequence Mamba-2 structures (`ssd-prefill`,
`ssd-columns`) or the single-sequence convolution (`causal-conv`): a Mamba-2 layer decodes through `pool_delta(...,
linear=True)` and the pool convolutions. They are the direct forms of the operations `ssd-scan` and `causal-conv` over
one sequence's own state and window.

## Yardstick

The tuned structures' `yardstick` (kernel.json) is FlashInfer 0.7.3, which `crit kernels sweep` times on the same inputs
beside the tuned kernel (`library_us`, `vs_library` = library time / tuned time); flash-linear-attention (`fla`) is not
installed in crit-venv, so it is not timed. `delta-prefill-rb` and `delta-prefill-tc`: `chunk_gated_delta_rule` with
log-domain gates and the keys and queries normalized beforehand as here, on q, k and v rounded to BF16 once (it takes
16-bit inputs only: half the input bytes) and the start state transposed once to its V-major layout. `pool-delta`:
`gated_delta_rule_decode_pretranspose` for one token a row (it also writes the updated state back, which the STASH rows
defer) or `gated_delta_rule_mtp` without the state update for verify windows, on the same FP32 states transposed once,
the gates given as its pre-activation inputs (`A_log` and `dt_bias` zero, `a` and `b` the inverse softplus and logit of
the same decay and beta, made once), BF16 out.

RTX 5090, Qwen3.8-27B's gated-delta layer (16 key / 48 value heads, dk = dv = 128), tuned / FlashInfer in us (the
timer's ticks are 2.05 us on this machine, so the shortest rows move in whole ticks):

| Structure | Workload | Rows: tuned / library (vs_library) |
| --- | --- | --- |
| `delta-prefill-rb` | a prompt from a random state | 512: 305 / 153 (0.50); 2,048: 1,296 / 296 (0.23); 8,192: 4,979 / 847 (0.17) |
| `delta-prefill-tc` | the same prompts, FP32 inputs (FlashInfer: BF16) | 512: 65 / 153 (2.34); 2,048: 221 / 292 (1.32); 8,192: 829 / 841 (1.01) |
| `pool-delta` | decode rows (one token each) from FP32 states | 1: 8.2 / 6.1 (0.75); 2: 9.9 / 6.1 to 8.2 (0.62 to 0.83); 4: 14.3 / 10.2 (0.71); 8: 22.5 / 16.1 (0.72); 16: 38.9 / 30.7 (0.79); 32: 69.4 / 123 (1.77) |
| `pool-delta-pipe` | the same decode rows | 1: 8.2 / 6.1 (0.75); 2: 9.6 / 6.1 (0.64); 4: 14.3 / 10.2 (0.72); 8: 22.5 / 16.4 (0.73); 16: 36.8 / 30.7 (0.83); 32: 67.6 / 123 (1.82) |

- **Prompts**: `delta-prefill-tc`'s defaults are the sweep's pick at every length; `OVERLAP` 1 was slower at every
  length. Its time per 8,192 tokens is 222 us of pass 1 (bound by memory) and 648 us of pass 2.
- **Decode rows on warm states** (the sweep's timer runs every call on the same state): the gap is each block's chain of
  dependent loads and barriers at low occupancy, not the read pattern. Lanes along the value columns and loading the
  first token's inputs with the state came out no faster.

## The pool rows staged (`pool-delta-pipe`)

`pool_delta(..., pipelined=True)` runs `pool-delta`'s rows with its bits on another schedule. A block of 32 /
`LANE_COLS` warps runs `ITEMS` slots (value head, 32 value columns, row) one after another. Each slot's state tile and
the row's first 8 tokens go into shared memory by cp.async `STAGES` slots ahead of the one the block runs, and the next
slot's pending count, parity and decay inputs load into registers meanwhile, so no load of a slot waits on another. The
mechanism follows FlashInfer's gated-delta decode (Apache-2.0), written here for crit's [dk][dv] layout and sums; no
code adapted. Shared memory a stage: the tile plus 8 tokens (21,024 bytes at dk 128, BF16).

On cold states, as a model's 48 layers are, us at the shape above:

| Rows | `pool-delta-pipe` | `pool-delta` (`MINB` 4, `LANE_COLS` 8) | FlashInfer |
| --- | --- | --- | --- |
| 1 / 2 / 4 / 8 / 16 decode rows | 8.2 / 10.2 / 14.3 / 22.5 / 38.9 | 8.2 / 10.2 / 16.4 / 26.3 / 41.5 | 6.1 / 8.2 / 14.3 / 20.5 / 55.9 |
| The same, 16 calls back to back in one graph, a call | 5.1 / 7.6 / 13.3 / 22.1 / 37.9 | | 5.1 / 8.1 / 16.1 / 32.9 / 66.5 |
| 1 / 4 / 16 verify rows of 4 tokens | 10.2 / 22.5 / 53.2 | 14.3 / 26.6 to 36.8 / 73.7 to 88.6 | 10.2 / 19.6 / 48.3 |

A scanned prompt row goes on in windows of 8 tokens, each staged while the one before it runs, into the stage's own bytes
and one more window's (4,640 bytes at dk 128, BF16) by turns. One row, us, eight states (RTX 5090, 16 key and 48 value
heads of 128 x 128, default knobs; two runs each):

| Tokens | Windows staged | Tokens past 8 loaded a lane at a time |
| --- | --- | --- |
| 4 | 20 / 21 | 21 / 20 |
| 64 | 55 / 55 | 69 / 70 |
| 1,024 | 694 / 691 | 938 / 944 |

`ITEMS` 1 is the fastest for these rows at every `LANE_COLS`; a block that runs several slots one after another takes 1.5
to 4 times as long, so a tuning picked on decode rows may suit a prompt less.

## Build, test, sweep

```sh
crit kernels build recurrent-scans                       # this GPU, default knobs (cached in CRIT_KERNEL_CACHE)
crit kernels build recurrent-scans --arch 80 --arch 86 --arch 89 --arch 90a --arch 100a --arch 120a   # every GPU it claims
python -m pytest kernels/techniques/recurrence/recurrent-scans/tests -q
crit kernels sweep recurrent-scans --model CHECKPOINT --out TUNING_DIR       # or --shapes FILE
```

The sweep reads the gated-delta layer's shape from the checkpoint's config (`linear_num_key_heads`,
`linear_num_value_heads`, `linear_key_head_dim`, `linear_value_head_dim`) and times `bench.py`'s benches: the prefill on
512, 2,048 and 8,192 tokens of FP32 inputs (normalized keys and queries, as the plugins pass them) against an FP64
token-by-token recurrence (outputs and final state within 1e-3 + 1e-3|x|), and the pool rows on 1 to 32 sequences of one
BF16 token each (`"tokens"` in a shapes file for verify rows) against the FP64 recurrence within 1e-5 + 1e-4|x|, each
row's bits checked alone and beside the others. A sweep build compiles only those two paths, BF16 pool rows, and returns
cudaErrorNotSupported from the rest. A plugin builds the kernel with the engine's tuning
(`CRIT_KERNEL_TUNING=TUNING_DIR`) or with the default knobs.

```python
from crit_kernels.build import load
import torch

rs = load("recurrent-scans")   # built for this GPU on first use
dev = torch.device("cuda")
# A gated-delta layer of 16 key and 48 value heads (dk = dv = 128) over a 1,000-token prompt, then one decode step.
T, kh, vh, d = 1000, 16, 48, 128
q = torch.nn.functional.normalize(torch.randn(T + 1, kh, d, device=dev), dim=-1)
k = torch.nn.functional.normalize(torch.randn(T + 1, kh, d, device=dev), dim=-1)
v = torch.randn(T + 1, vh, d, device=dev)
log_decay = -torch.rand(T + 1, vh, device=dev) * 0.1   # log of the per-token decay, <= 0
beta = torch.rand(T + 1, vh, device=dev)
state = torch.zeros(vh, d, d, device=dev)               # updated in place
prompt_out = rs.gated_delta_prefill(q[:T], k[:T], v[:T], log_decay[:T], beta[:T], state, scale=d ** -0.5)
step_out = rs.gated_delta_scan(q[T:], k[T:], v[T:], log_decay[T:], beta[T:], state, scale=d ** -0.5)
```

## Functions

`causal_conv1d`, `gated_delta_prefill`, `gated_delta_chunk_rows`, `gated_delta_scan`, `ssd_prefill`, `ssd_scan`,
`pool_delta`, `pool_delta_prompt`, `pool_delta_replay`, `pool_conv`, `conv_segments`, `conv_segments_rows`,
`pool_conv_prompt`, the pool layout helpers `pool_blocks`, `pool_half_floats` and `pool_conv_blocks`, and the feature
checks `pool_delta_prompt_supported` and `pool_conv_supported` (row kinds `STASH`, `CHECKPOINTS`, `RECOMPUTE`, `FINAL`,
`FLUSH`; replay modes `REPLAY`, `FLUSH_PENDING`). Their arguments are in `torch-ext/recurrent_scans/__init__.py`.
