# Recover accepted recurrent state without per-token matrix snapshots

Speculative verification of a gated-delta recurrent layer can keep the starting
matrix and step inputs, compute verification outputs without saving a matrix per
token, then reconstruct only the accepted state. This trades state storage for
repair work. The entry supplies a bounded single-head host reference, the CUDA device
commit of a captured round's accepted prefix, the recurrence slot's device form (a
pool of every sequence's state and convolution window with three commit
strategies), and a two-pass chunked prefill reference.

## When to use it

Use it when verification needs a large recurrent state but only a short accepted
prefix is committed. Measure total proposal, verification and recovery cost
before choosing it. The code has no draft head, tokenizer, sampling policy or
transformer; it verifies one selected rooted chain at a time and does not evaluate
a branching tree in parallel.

## How it works

For key width `K` and value width `V`, the matrix holds `K * V` elements in
`matrix[k * V + v]` order. Each step supplies query `q[K]`, key `k[K]`, value
`v[V]`, `log_decay <= 0` and `beta` in `[0, 1]`; the engine computes projections,
convolutions, gating and head mappings beforehand. With optional query/key
normalization `x / sqrt(sum(x*x) + epsilon)`:

```text
G      = exp(log_decay) * H
delta  = beta * (v - transpose(k) * G)
H_next = G + outer(k, delta)
output = query_scale * transpose(q) * H_next
```

The host reference uses FP64 with `math.fsum`. A device
adaptation must state where activations, beta, outputs and state are rounded and
reproduce its ordinary decode contract during verification and recovery; equality
in real arithmetic does not survive different intermediate casts.

**Output without a second pass.** `output = query_scale * (exp(log_decay) *
transpose(q) * H + (q . k) * delta)`. `transpose(q) * H` and `transpose(k) * H`
read the same matrix, and `q . k` is state independent, so each column needs one
state read plus one update write. Its rounding differs from the formula above, so
compare a kernel using it against its own decode contract.

**One update expression everywhere.** Decode, verify, prefill and deferred replay
must evaluate the step with the same operations in the same order.
`fmaf(S, decay, k * delta)` and `fmaf(k, delta, S * decay)` round differently,
and the drift only shows near ties, which a short exactness check can miss.
crit's kernel recurrent-scans routes every pool path (verify, checkpoint, stash replay,
recompute) through one `fmaf(k, delta, S * decay)`, and the device form's torch
formula through one expression of its own.

**Verify and recover.** `verify_chain(matrix, nodes, path, geometry, prefix_after=)`
keeps the initial matrix, the validated inputs and the physical path, and evaluates
the outputs with only a running matrix. `recover(accepted)` on its result
reconstructs the state after any accepted prefix from the starting matrix and leaves
the round as it was, so an engine recovers the accepted state (and a checkpoint
inside the prefix) before it replaces the committed one: a failure or a cancelled
round keeps the original.

**After-token counts.** Starting at `P`, verify ordinal `i` is the state after
`P + i + 1` materialized tokens. `checkpoint_node(P, accepted_nodes, B)` maps a
checkpoint count `B > P` to its physical node (`B == P` is the initial state). Nodes are topologically
numbered and a chain may skip siblings, so an ordinal never equals a node by
assumption.

### Two-pass chunked prefill

Within a chunk of `C` tokens with inclusive cumulative log decay `g`, normalized
keys `k` and queries `q`, define `L_ij = b_i e^{g_i - g_j} k_i . k_j` for `j < i`
and `T = (I + L)^-1`. Corrected values are `U = Ub - W S0` with
`Ub = T diag(b) V` and `W = T diag(b e^g) K`; outputs are
`o_t = s (e^{g_t} q_t . S0 + sum_{i <= t} e^{g_t - g_i} (q_t . k_i) U_i)` and the
state after the chunk is `S_C = e^{g_C} S0 + sum_i e^{g_C - g_i} k_i U_i^T`. `T`,
`W`, `Ub` and the decayed `q . k` matrix are state independent, so pass 1 computes
them for all chunks in parallel and pass 2 walks chunks in order with matrix
products only (use FP32-equivalent accuracy, for example split TF32, for long
prompts). It only helps where matrix units run the needed precision much faster
than scalar code; otherwise a per-column kernel holding state in registers is as
fast. In one measured engine a two-pass kernel cut the recurrence from 58 to 42 ms
per 2,048 tokens without a measurable change in time to first token.

## What the code supplies

| File | Supplies |
| --- | --- |
| [reference.py](code/reference.py) | Python formula, output-only verification and accepted-prefix reconstruction |
| [chunked_prefill.py](code/chunked_prefill.py) | `prepare_chunk`, `apply_chunk`, `two_pass`, `sequential`, `max_difference` |
| [device_states.py](code/device_states.py) | The recurrence slot's device form: `StatePool` (states, stashes, convolution windows, round slot table), `forward`, `convolve`, `accept`, `commit_round` by strategy, over recurrent-scans' pool kernels or a capture-safe torch formula; `FLA_TILES` and `fla_pinned`, the stated tiles fla's chunked kernels run on |
| [slot.py](code/slot.py) | `RecurrenceSlot`, the device form both gated-delta recurrence plugins (this one and sequential-recurrence) fill the slot with: the kernel for a pool, `StatePool`s from the options, prompt-row crossovers, facts, exactness, `close()` |

The reference's limits (65,536 state elements, 1,024 nodes, chain length 64, magnitude `1e12`) are its own; the device
form has none of them. Invalid shapes, gates, parents, paths and overflowing intermediates are rejected.

## What the engine supplies

Bind the starting matrix and inputs to the exact model representation and
committed token count. Calls on a pool must be serialized; borrowed `state()` views
are valid only under serialized access.

Every other continuation component (embedding context, target and draft KV) goes back
to the same accepted prefix with the recurrent state; the pool restores its state and
its convolution window and cannot discover what else an engine keeps.
[Checkpoint bundles](../../memory/checkpoint-storage/README.md) offer a checked component
inventory. Only materialized tokens count as accepted; a correction or bonus may
need another target forward first. [MTP execution](../../speculation/mtp-decode/README.md) owns
the acceptance policy.

An asynchronous adaptation must retain the starting state, inputs, gates, path,
destinations and scratch until completion, reconstruct a boundary before
overwriting its `H`, and order side-stream recovery between verification input
production and the next target forward.

### The scans themselves are a kernel's

The layer's prompt and decode arithmetic is crit's kernel
[recurrent-scans](../../../../kernels/techniques/recurrence/recurrent-scans)': its pool rows (`pool_delta`,
`pool_delta_replay`, `pool_conv`, `conv_segments`) and its chunked prefills, which the `prefill` option names:

| `prefill` | Prompt rows run on |
| --- | --- |
| `tensor_pairs` | The chunked WY form on tensor cores at FP32's accuracy; what `auto` (the default) takes for BF16 rows |
| `fp32` | FP32 on CUDA cores, for rows of another dtype |
| `tensor_cores` | FP16 operands with FP32 accumulation and state |

[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (`fla.ops.gated_delta_rule`) runs prompt
chunks only where sequential-recurrence's `fla` option asks for it, as a yardstick. What this entry adds is the
speculative part: which state a verify keeps, how the accepted prefix becomes the live state without a host read, and
the pool that ties a slot's rows to them.

### Device commit pattern

On a GPU the accepted count comes from a device acceptance kernel, for example a
[device speculative round](../../speculation/device-speculative-round/README.md)'s
`control[n_emitted]`. Keep the accepted state with no host read:

| Strategy | Verify row | Commit |
| --- | --- | --- |
| Per-column checkpoints | writes the state before its first column and after each column | copies the one after the accepted count (in the pool a gather) |
| Recompute | keeps its start state and stashes each column's key, decay and delta | replays the first `n` stashed steps from the start state into the live state |
| Deferred | first replays its sequence's pending prefix from the stash (writing the live state), then verifies from it and stashes | records the count (in the pool a fill of the per-block counts) |

- **A commit can run again** with a smaller count before the sequence's next row (a host truncation): checkpoints keep
  the state before column 0, recompute its start, and deferred overwrites the count.
- **A flush makes a deferred commit final.** The pool applies a pending deferred prefix before it reads or serializes
  state outside a row (`state()`, `window()`, `fork()`), so rerun `commit_round` with a smaller count before any flush,
  never after one. Each deferred row consumes its block's count, so nothing replays a prefix twice.
- **All three give bitwise-identical state and outputs.**

`tier_views(sequence)` gives a sequence's committed state (a flush first) and convolution windows as device views, in
one order for every sequence; in the chunk form they hold the boundary and the chunk's held tokens, so a restored
sequence keeps its bits. Core's prompt cache tiers copy a kept place out of them and into an opened sequence of a pool
of the same `export_identity()` ([the prompt cache](../../../../docs/PLUGINS.md#the-prompt-cache)).

**Which strategy suits which regime.** A decode or verify row of a large state is
bound by reading and writing that state: deferred reads and writes it once per row,
recompute once more at commit, checkpoints writes it `columns + 1` times. Measured on
one RTX 5090 at 48 layers of 48 value heads x 128 x 128 (16 key heads), every layer's convolution, scan and the commit
captured as one CUDA graph:

| Rows x columns | Deferred: round (commit) | Recompute: round (commit) | Checkpoints: round (commit) |
| --- | --- | --- | --- |
| 1 x 1 | 0.51 ms (0.01) | 0.71 ms (0.23) | 1.01 ms (0.42) |
| 1 x 4 | 0.76 ms (0.01) | 0.90 ms (0.23) | 1.44 ms (0.43) |
| 1 x 8 | 1.06 ms (0.01) | 1.14 ms (0.22) | 1.94 ms (0.42) |
| 4 x 1 | 1.19 ms (0.02) | 2.05 ms (0.84) | 3.19 ms (1.61) |
| 4 x 4 | 1.79 ms (0.01) | 2.53 ms (0.84) | 4.49 ms (1.61) |
| 4 x 8 | 2.60 ms (0.01) | 3.13 ms (0.85) | 6.50 ms (1.61) |
| 8 x 8 | 4.28 ms (0.01) | | |

| Strategy | Keeps beside the states, 48 layers at 8 columns |
| --- | --- |
| Deferred | A stash of 25 MB per sequence: `columns * (key_heads * keys + heads + heads * values)` values per layer |
| Recompute | One state per round row: 144 MiB |
| Checkpoints | `columns + 1` states per round row: 1.3 GiB |

Deferred is faster in every regime measured and is the default of both plugins (`commit: deferred`). Recompute suits an
engine that reads the live state right after each commit, checkpoints a small state (a few KiB per layer). The torch
formula (no kernel) takes 92 us a layer for one row of one column, where the kernel takes 5.4: a fallback, not a decode
path.

### Prompt chunks

Per layer at the same shape, in ms:

| Path | 2,048 tokens | 8,192 tokens |
| --- | --- | --- |
| `tensor_pairs` (32 value heads) | 0.15 | 0.59 |
| `tensor_cores`, FP32 inputs | 0.21 | 0.78 |
| FlashInfer's `chunk_gated_delta_rule`, BF16 inputs | 0.29 | 0.84 |
| fla in BF16 / FP32 | 0.56 / 0.77 | 3.2 in FP32 |
| `fp32` | 1.32 | 5.2 |
| The column scan | 2.05 | |

`tensor_cores` rounds the operands to FP16 once a chunk, a precision lever a configuration names: on Qwen4-35B-A3B NVFP4
a 14k-token prefill runs at 13,139 tok/s against `fp32`'s 11,681, but 15 of 254 rows of a 255-token prefix choose
another top-1 than the whole prompt, over crit smoke's `causal` share, where `fp32` keeps it at 10.

Every chunked kernel sums in another order than the scan, so a prompt row's bits follow the prompt's length and
chunking: the facts' `recurrence_prompts` pools say which kernel runs (`chunked`, `chunked_arithmetic`) and
`chunked_row_invariant: false`. With `tensor_pairs` a token's bits depend on the tokens before it and its 32-token chunk
alone, so spans cut at multiples of 32 give a prefix the whole prompt's rows but in its last chunk.

**Short prompts: `exact_rows`.** A chunked kernel pays a fixed cost per call, the column scan one launch whose time
grows with the tokens (0.03 ms at 16, 0.12 at 128, 0.45 at 512 a layer, with the convolution). A prompt row of up to
`exact_rows` tokens runs the scan, a longer one the chunked kernel, in an eager call and in a captured prompt bucket
alike.

| Setting | Prompt rows |
| --- | --- |
| `exact_rows: -1` (the default) | `tensor_pairs` takes every prompt row; any other chunked kernel only rows past the longest prompt span, at least 512 |
| `exact_rows: N` | The scan up to N tokens; 0 gives every prompt row to the chunked kernel |
| `prompt_rows: scan` | The scan for every prompt row, which `auto` takes where the engine asks `row-exact` or higher of them ([exactness](../../../../docs/PLUGINS.md#exactness)) |

A prompt row through the scan has the bits of decoding its tokens one by one (state, window, outputs), so a model whose
prompt chunks are at most `exact_rows` tokens long gives a prefix the whole prompt's rows bit for bit. That costs
prefill: on a 27B engine with chunks of 1,024 tokens, `exact_rows` 1,024 against 512 cost 12-13% (6,213 against 7,040
tok/s at 8K). No pool measures the crossover when it is made, since a measured one moves with the machine's load, and
where it falls between a prompt's last chunk and its full chunks a prefix's rows part from the whole prompt's.
`device_states.scan_rows()` measures where the chunked kernel gets faster on a pool's shape and device, for eager calls
and captured ones, to recommend a value: against fla in FP32 on the RTX 5090 987 tokens eager and 106-156 captured,
since fla's ~33 ms of host time over 48 layers is the same at every length and the scan's is ~3 ms.

### `decode: scan` or `chunk`

`scan`, the default, runs decode and verify rows through the column scan and prompt rows as `prompt_rows` and
`exact_rows` say. `chunk` runs every row through recurrent-scans' chunk-aligned exact form (`delta-chunk-rows`,
[chunk_states.py](code/chunk_states.py)): a sequence keeps the state at its last 64-aligned position and the chunk's
tokens since, and each step recomputes the chunk so far from that state, so a prompt row has the bits of decoding its
tokens and runs on tensor cores. It buys exact prompt rows with decode time. On one RTX 5090 over Qwen3.8-27B's 48
gated-delta layers:

| | `scan` | `chunk` |
| --- | --- | --- |
| An exact prompt of 2,048 / 8,192 tokens | 78.8 / 312.7 ms | 12.3 / 44.8 ms |
| A decode step at one sequence | 0.52 ms | 1.36 ms (1.34 ms more at 8 sequences, 5.1 ms more at 32) |

So `chunk` wins only where an engine asks `row-exact` or higher of its prompt rows and its answers are short: at one
sequence an 8K prompt's saving pays for about 320 decoded tokens, a 2K prompt's for about 80. An engine that asks no
exact prompt rows gains nothing from it, since the chunked prefill already runs its prompts about as fast.

### fla's tiles

fla autotunes the six Triton kernels of its chunked forward by timing their configs at a shape's first call, and keeps
the pick in Triton's cache. Not every tile gives the same bits (outputs differ by up to 2.4e-4 with BF16 rows), so the
plugin pins each kernel to one stated tile (`device_states.FLA_TILES`, one of fla's own configs): fla then times nothing
and a prompt row gets the same bits on every run, at the autotuner's speed in FP32 and about 3% more kernel time in
BF16.

## The device form (the recurrence slot)

[device_states.py](code/device_states.py) is the slot's device form
([crit_plugins.device](../../../core/python/crit_plugins/device.py)), which this
technique's plugin and the base `sequential-recurrence` share. A `StatePool` keeps per
layer and sequence the live FP32 state `[heads][keys][values]`, a two-half stash of
`widest + 1` columns and its per-block counts, and with `conv=(channels, kernel)` or
`(channels, kernel, dilation)` the convolution's window (the last `(kernel - 1) * dilation`
inputs of each channel: tap `i` of token `t` reads `x[t - (kernel - 1 - i) * dilation]`) and
its input stash. recurrent-scans' pool rows run 2 to 8 taps undilated and 2 to 4 taps at
dilation 2 to 4 (a model's dilated n-gram convolution, Flash-Next's PLE: 4 taps at dilation
3); another shape runs the torch formula, which the engine's facts record. A pool for a
convolution alone takes a one-value state (`heads = keys = values = 1`). Queries and keys
come at the checkpoint's key heads (`key_heads`, value head `h` reading key head
`h // (heads / key_heads)`).

With the plugin's `elastic` option (this technique's plugin and `sequential-recurrence`) everything a sequence keeps
lies in a paged range of the device's memory ([crit_plugins.memory](../../../core/python/crit_plugins/memory.py)): its
states, its stash, its convolution window and the convolution's stash. A pool sized for every sequence an engine may
serve at once backs a sequence when it opens, the device's givers (an expert cache) making room first, and gives it back
once the sequences past it closed, keeping one sequence's room. On Qwen3.8-Flash-Next a pool of 8 sequences (0.99 GiB)
takes 0.17 GiB with one request in flight. A prompt row that runs the scan keeps its final state until its accept, in
the pool's lowest free unit, so the step allocates no copy of it. Sequence 0 and a spare sequence stay backed, sequences
open lowest first, and the kernels skip a row without a sequence, so no row touches a state that is not backed. Where
the driver has no virtual memory API the pool is one allocation.

- **step() rows.** `forward` and `convolve` run every row of a `StepBatch` in one launch:
  a row of up to `widest + 1` tokens (decode, verify) applies its sequence's pending
  count, scans from the live state and stashes; `accept(sequence, count)` records the
  count (any prefix). A longer row (a prompt chunk) keeps its final state and window,
  which `accept(sequence, its tokens)` makes live and `accept(sequence, 0)` drops; it
  runs the scan up to the pool's `scan_rows` tokens (`scan_rows_captured` while the stream
  captures a graph; both the plugin's `exact_rows`) and the chunked kernel past it (this
  plugin: recurrent-scans' chunked prefill, on tensor cores or in FP32 by `prefill`;
  `sequential-recurrence`: fla in FP32, on its stated tiles, else the same prefill).
- **captured prompt chunks** (`prompts:recurrence`, Core's `crit_plugins.prompt_graphs`).
  A `PromptBatch` (one sequence's chunk padded to a bucket) reads its sequence and count on
  the device from the rows the pool's `stage_prompt(batch)` wrote before the replay, and
  writes the final state and window over the live ones (no accept follows;
  `commit_prompt(batch)` after the replay). A bucket of up to `scan_rows_captured` tokens runs the scan
  over the chunk's real tokens: the bits of the step path's scan rows over the same tokens. A
  larger bucket runs the chunked kernel over the whole bucket with the padding's decay 1 and
  beta 0 (a step that keeps the state's bits), within the chunked tolerance of the scan. The
  convolution (recurrent-scans' `pool_conv_prompt`) convolves the real inputs only and moves
  the window past them. Padding outputs zeros; padding alone (a capture's runs) changes no
  sequence.
- **captured rounds.** `bind(slot, sequence)` writes the sequence into the pool's device
  slot table; a `RoundBatch`'s rows read their sequences through it and run the
  strategy's kind; `commit_round(view)` keeps `view.n_emitted` columns per row by the
  plugin's `commit` option. Nothing reads the host, nothing allocates but the output,
  so a round of (rows, width) is captured once.
- **arithmetic.** recurrent-scans' `pool_delta` / `pool_delta_replay` / `pool_conv` /
  `conv_segments` / `gated_delta_prefill`, crit's kernel (declared in the plugin's
  manifest) built for the GPU on first use, with the engine's tuning
  (`CRIT_KERNEL_TUNING`) or its default knobs; the engine's facts say `tuned`, `built` or
  `fallback`. Where it does not build, the same semantics in torch, a row at a time (CPU,
  or a GPU without the kernel), capture-safe.

- **a decay a key row** (`decay_keys`, the slot's `decays_keys()`, which a model's block calls
  before its pools are made). Kimi delta attention's forget gate decays each row of a head's
  state by its own factor: `log_decay` is `[tokens][heads][keys]`, and a token computes
  `S = diag(exp(g)) S`, then the delta rule over that `S` (`delta = beta (v - k . S)`,
  `S += k delta`, `o = q . S`). Such a pool stashes each column's decay vector and runs the
  torch formula (recurrent-scans' rows take one decay a head); a prompt row past `scan_rows`
  runs the chunked form in torch (`chunked_kind` "kda": chunks of 64 in the WY form, each
  pair of a chunk's tokens decayed by `exp(G_i - G_j)` of the cumulative log decays, never
  their parts, so nothing overflows; FP32), within the chunked tolerance below.

Each decode or verify row's bits are its own (the rows beside it change nothing), a
verify row's accepted columns have the bits of decoding them one by one, and a row
rolled back to any count continues as the serial decode, state and window, by every
strategy and on both paths. Prompt rows through a chunked kernel follow the FP64
recurrence within `2e-3 + 2e-2 |x|` (another summation order), the scan within
`1e-5 + 1e-4 |x|`.

## Worked example

Run from `code/` with Python 3.11+. Node 1 is a rejected sibling; the checkpoint at
64 is the state after physical node 0, not node 2.

```python
from reference import Geometry, Node, Step, checkpoint_node, verify_chain

geometry = Geometry(2, 1)
first = Step((0.3, 0.7), (0.4, -0.2), (1.0,), -0.2, 0.6)
second = Step((0.5, -0.1), (0.1, 0.8), (-0.5,), -0.1, 0.4)
round = verify_chain((0.0, 0.0),
                     (Node(None, first), Node(0, first), Node(0, second)),
                     (0, 2), geometry, prefix_after=63)
assert checkpoint_node(63, round.path, 64) == 0
assert round.recover(0) == round.initial
checkpoint = round.recover(1)
assert checkpoint.after_tokens == 64
restored = verify_chain(checkpoint.matrix, (Node(None, second),), (0,),
                        geometry, prefix_after=checkpoint.after_tokens)
assert restored.recover(1).matrix == round.recover(2).matrix
assert round.initial.matrix == (0.0, 0.0)

# Prompt prefill: the two-pass chunked form equals the token-by-token recurrence.
from chunked_prefill import max_difference, sequential, two_pass
steps = [first, second, first, second, second]
direct = sequential((0.1, -0.2), steps, geometry)
chunked = two_pass((0.1, -0.2), steps, geometry, chunk_size=2)
assert max_difference(direct, chunked) < 1e-12
```

## Adapting it

Preserve one update expression on every path, after-token checkpoint identity,
all-or-nothing commit, and idempotent device commit from round-start state. The
strategy, storage precision and bounds are adaptable; an engine with BF16 state or
activations must state its own cast points.

An engine that stores state in BF16 rounds it once per token, and round to nearest
pushes a slowly changing value the same way each time. Stochastic rounding, up with
probability equal to the discarded fraction, makes each stored value an unbiased
estimate of the FP32 one; draw its bits from the seed, position, layer and element
(Core's Philox draw), so a replay or recompute of the same step stores the same bits
and checkpoint and recompute stay bitwise identical. No code here does it (the pool
keeps FP32 states), and whether it brings a BF16-state engine closer to the reference
over long outputs is not measured.

## Costs and validation

For state size `S`, step input size `I`, output width `V` and chain length `D`, a
retained round uses `O(S + nodes*I + D*V)` instead of `O(D*S)` snapshots, but
recovery still recomputes the recurrence. The device strategies' costs are measured
above.

The plugin's tests check the device form as stated above, on CPU, on CUDA with recurrent-scans and with the torch
formula; `sequential-recurrence`'s, that every autotuned kernel fla's chunked path reaches holds its stated tile. The
strategies' check against the FP64 host oracle is recurrent-scans' fixture. Full-model continuation, device casts and
performance remain engine qualification work.
