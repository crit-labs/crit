# Run a whole speculative round on the device

One decode step runs a complete speculative round on the GPU (draft
K tokens, verify K+1 columns, accept, select the accepted state, advance the
frontier); the host waits once, on one readback. Greedy requests compare
drafts with the target's argmax; sampled requests verify by rejection sampling
through [token-sampling](../../sampling/token-sampling/README.md), which writes predictions the
same accept kernel consumes, so both decode modes share one round.

## When to use it

Use it once a synchronous speculative loop is correct and the remaining cost is
host round trips: per-token readbacks, host acceptance and bookkeeping, or many
small launches. Keep the synchronous rule in [mtp-decode](../mtp-decode/README.md)
(`verify`) as the correctness oracle.

It does not help when verifying K+1 columns costs about K+1 ordinary steps.

## How it works

Core's round driver ([crit_plugins.rounds](../../../core/python/crit_plugins/rounds.py)) runs
the round; this entry holds its rules and the pieces an engine's own round adds. The
device holds each row's state: `pending` (its last emitted token), `frontier` (that
token's position), `allowance` (the output tokens it may still emit), `out_count`,
`stops`, and the previous round's tokens (`catch_up_tokens`, `catch_up_count`). The host
only mirrors counts it reads back. A round of (rows, width, mode) is one captured graph:

1. **Draft**: the drafter catches up on the previous round's tokens and writes
   `drafts[K]` after `pending`.
2. **Verify**: feed `pending, d1..dK` at positions `frontier..frontier+K`, write
   `predictions[i]` (the target's greedy argmax after `pending, d1..di`) and keep
   whatever provisional state selecting any accepted prefix needs: KV columns, recurrent
   checkpoints or saved inputs.
3. **Accept, advance, commit**: the rule below, each row's state moved by its count, and
   the engine's own state kept at the accepted column.
4. **Pack**: one block a row (the count, the matched drafts, the frontier after the round,
   the tokens, the engine's counters), with log-probabilities where a row asked for them,
   copied to pinned host memory. The host waits on one event.

Acceptance is mtp-decode's greedy rule (`verify`). With remaining allowance `R`:

```text
out = 0, matched = 0
while matched < K and out < R and drafts[matched] == predictions[matched]:
    emit drafts[matched]; matched += 1
    if that token is a stop: stop the round (no correction)
if out < R and not stopped: emit predictions[matched]   # correction or bonus
```

Emitting `m` tokens materializes the old pending token and the first `m - 1`
emitted tokens, so verify column `m - 1` holds the accepted state. The round moves
`frontier` by `m` and makes the last emitted token `pending`; the commit selects column
`m - 1` (or the round start when `m == 0`), reading `n_emitted` from device memory.

Core may keep fewer tokens than the device chose, for example at a request stop the
device did not know. `truncate(keep)` then recomputes frontier, pending token and count
from the round's start and runs the commit again. Because the commit is a pure function
of round-start state and verify outputs, this is exact. Draft width zero is ordinary
decoding through the same path, the natural timing baseline.

### Sampled requests

The accept only compares `drafts[i]` with `predictions[i]`. For a sampled request, verify
writes the target's K+1 FP32 logit rows instead of argmaxes, and
[token-sampling](../../sampling/token-sampling/README.md#how-it-works)'s `predictions_device` turns
them into predictions. With greedy drafts every column holds the target's own draw,
so a draft stands exactly when it equals it and the round emits, token for token,
what plain sampling emits with the same seed (given column-invariant verify
arithmetic). With sampled drafts column `i` holds the draft when the rejection test
`u_accept * q(d) < p(d)` accepts it, otherwise a draw from `max(p - q, 0)`, and
column K a bonus draw from the target. The unchanged greedy rule then emits the
accepted drafts and the first differing prediction. Every draw is Core's
`uniform(seed, output position, stream, purpose)`, so a truncation or a rejected
tail needs no generator state, and the emitted text is a sample of the target's
processed law (temperature, top-k, top-p, min-p, penalties) for any drafter and
width.

A draw at a round's column `c` belongs to output `out_count + c`, and `out_count` moves only
by the tokens Core kept, so a truncated round and its successor draw what they should.
Greedy drafts are simplest; drafts drawn from the drafter's own processed law accept
more often at high temperature (`1 - TV(p, q)` instead of `p(argmax q)`), at the
cost of one law per draft step and K dense `q` rows. A drafter's stopping rule (for
example a confidence threshold) changes only the width, never the output law.

### Forced replay

crit Eval's `replay` ([adapter](https://github.com/crit-labs/crit-eval/blob/main/docs/ADAPTER.md)) and crit serve's
score call run the speculative loop on a fixed continuation: drafts are accepted while they equal its next tokens and
every correction or bonus token comes from it. The accept needs no change for that: with `predictions[c] =
continuation[out_count + c]` the unchanged rule emits exactly the continuation, and the allowance, capped at the tokens
left, ends it. Verify still computes and keeps every column's state, so the accepted prefix is materialized as usual,
and log-probabilities for the forced tokens come from the same logits. The driver does this in its `replay` and `forced`
modes, or for one row of an ordinary round (`start_row`'s `follow`).

### Column-invariant arithmetic

Greedy speculative output equals plain greedy output only when verify computes
each of its K+1 columns exactly as the one-token step computes its single column.
A kernel that picks its K split, tile or reduction tree from the column count
changes low-order bits with the width, and an argmax near a tie can flip. Make
every kernel on the verify and step paths column invariant: a fixed K split per
matrix, partial sums reduced in a fixed order, epilogues without width-dependent
fused multiply-add contraction, and attention that reduces each query's keys in
the same order for one or K+1 queries. One measured engine with column-invariant
GEMVs (8 warps splitting K, reduced in a fixed order) produced plain greedy output
on every speed case in every candidate.
[column_invariance.py](code/column_invariance.py) checks an operator by running
the same columns alone and inside batches of several widths.

### Finite padding

Fixed-width graphs compute columns that no result reads: catch-up columns past the
emitted count, verify columns past the allowance or a cut draft, padding rows of a
batch. Masking keeps them out of the real rows only while everything they hold is
finite. A masked key enters attention, like any masked term of a weighted sum, with
weight 0, and `0 * NaN` and `0 * inf` are NaN, so one non-finite key or value in a
junk column silently poisons every real row that reads it. Zero such buffers when
allocating them instead of leaving them uninitialized,
keep stale values finite (a row that turned non-finite can be read as zeros where it
enters), and give junk columns a valid token id and position when a fixed-width step
gathers an embedding or writes a cache row for them (hidden-state-drafters' catch-up
marks them -1: use the pending token and the plan's position
`frontier - n_emitted + c` there).

## What the code supplies

The technique's host pieces:

| File | Supplies |
| --- | --- |
| [catch_up.py](code/catch_up.py) | `catch_up_plan` and a `PositionalDrafter` toy for stateful drafters |
| [round_budget.py](code/round_budget.py) | `RoundBudget`: tokens per round, round/step ratio, speedup `tokens_per_round / ratio`, pass/fail at 1.3 |
| [python_round.py](code/python_round.py) | The technique's pieces for rounds on Core's round driver (`crit_plugins.rounds`, [Python engines](#python-engines)): `rejection_predictions` and `draw` for sampled rounds, `override_drafts` and `CopyDrafts` for copied drafts |

## What the engine supplies

The model arithmetic, the KV layout and three capture-safe steps. `Rounds` composes them from the
plugins' device forms; `SpeculativeRounds` takes them as an engine's own hooks ([Python engines](#python-engines)):

| Step | Contract |
| --- | --- |
| draft | Write `view.drafts[:, :K]` after `view.pending` at `view.frontier`, plus any private draft state |
| verify | Feed `view.columns()` (the pending token, then the drafts) at `frontier..frontier+K`; give each column's logits, or write `view.predictions[:, :K + 1]`; keep per-column state or inputs |
| commit | Keep the model state after column `view.n_emitted - 1`, from the round's start; idempotent, may run twice |

A verifier plugin may replace the chain accept with another walk that writes the same counts and tokens, such as the
tree walk of [draft trees](../draft-trees/README.md); truncation, commit and the single readback stay unchanged.

No step synchronizes with the host, reads back, allocates or uses a pointer that changes between rounds. A recurrent
layer can use the device commit in [recurrent-state-recovery](../../recurrence/recurrent-state-recovery/README.md); a KV
cache advances its provisional frontier as in [attention-state](../../attention/attention-state/README.md).

One capture serves every frontier only if launch shapes do not depend on context
length. When a kernel takes a host-side length bound (a split count or grid sized
from the maximum visible keys), capture one graph per frontier range
and select it from the host frontier mirror.

**Stateful drafters.** A drafter with its own per-position state must first
ingest what the previous round accepted, a count only the device knows. Process a
fixed `K + 1` columns (with widths chosen per round, the widest round's `K + 1`:
the previous round may have emitted more than a narrower round's `K + 1`; Core's round
driver keeps `view.catch_up_tokens` that wide, and
[hidden-state-drafters](../hidden-state-drafters/README.md) says what an EAGLE-3 drafter
reads there) and mask by position: column `c` holds the previous verify's
feature `c` and the `c`-th emitted token at position `frontier - n_emitted + c`;
columns `c >= n_emitted` are junk at positions `>= frontier`, overwritten before
any read. Seed the first draft from column `n_emitted - 1`. When the prefill
materializes the whole prompt and produces the first output itself, `start_row` seeds the
row with it: the state a one-column round at `frontier - 1` leaves after emitting `first`,
so the first catch-up ingests (last prefilled feature, `first`).

Because the commit can run twice (in the round, then after a Core truncation), an
in-place state update would apply the prefix twice. Keep round-start state
separate from live state, or record only the count and apply the prefix at the
next verify (the deferred strategy in
[recurrent-state-recovery](../../recurrence/recurrent-state-recovery/README.md)).

## Worked example

Run from `code/`. A round costing 1.2 ordinary steps that publishes three tokens
passes; a round costing 2.5 steps fails even with four tokens.

```python
from round_budget import DeviceTiming, RoundBudget

budget = RoundBudget()
budget.observe_step([DeviceTiming("forward", 0, 1000)])
budget.observe_round([DeviceTiming("forward", 0, 1100), DeviceTiming("accept", 0, 100)], emitted=3)
report = budget.report()
assert report.passed and abs(report.ratio - 1.2) < 1e-12
assert report.tokens_per_round == 3 and abs(report.speedup - 2.5) < 1e-12

slow = RoundBudget()
slow.observe_step([1000])
slow.observe_round([2000, 500], emitted=4)
assert not slow.report().passed and slow.report().threshold == 1.3

# Column invariance: a fixed summation order gives every column the same bits at any batch width; a split
# chosen from the width does not.
import math
import random
from column_invariance import check, fixed_order_dot, width_split_dot

rng = random.Random(1)
weights = [[rng.uniform(-1, 1) * 10 ** rng.randint(-3, 3) for _ in range(16)] for _ in range(4)]
columns = [[rng.uniform(-1, 1) * 10 ** rng.randint(-3, 3) for _ in range(16)] for _ in range(6)]
filler = [[rng.uniform(-1, 1) for _ in range(16)] for _ in range(4)]
assert check(fixed_order_dot(weights), columns, widths=(2, 4, 8), filler=filler) == []
assert check(width_split_dot(weights), columns, widths=(2, 4, 8), filler=filler)  # some columns change bits

# Finite padding: a masked junk column enters a weighted sum with weight 0, and 0 * NaN is NaN.
probabilities, values = [0.25, 0.75, 0.0], [1.0, 2.0, float("nan")]   # the last column is masked junk
assert math.isnan(sum(p * v for p, v in zip(probabilities, values)))  # the real row is poisoned
values[2] = 0.0                                                         # finite junk: the mask holds
assert sum(p * v for p, v in zip(probabilities, values)) == 1.75
```

## Python engines

A model plugin runs the same round in torch, for every request it decodes at once, through Core's round driver
([crit_plugins.rounds](../../../core/python/crit_plugins/rounds.py)). `Rounds` composes the library's device forms into
the round (the drafter's `draft:device`, the model's `verify(view, batch)` over a `RoundBatch`, the sampler's
`rounds:sampler` predictions, each pool's `commit_round`), refusing to capture a selection whose plugins lack those
facts; `SpeculativeRounds(hooks, rows, widest, device)` runs it over an engine's own three hooks (`hooks.draft`,
`hooks.verify`, `hooks.commit`), whose contracts are [the steps above](#what-the-engine-supplies). For sampled rows the
verify writes `rejection_predictions` (accept a draft with probability min(1, p/q), else draw from max(p - q, 0); the
last column draws from p), and `view.logprobs` when the driver keeps them.

Every buffer is allocated once, so `capture(rows, width, mode)` records a round as one CUDA graph at load, per width,
row count and mode, and `launch` replays it; a round without a graph runs eagerly (and on the CPU for host tests).

| Mode | The round's predictions |
| --- | --- |
| `greedy`, `sampled` | The target's own |
| `replay` | A fixed continuation (crit Eval's replay) |
| `forced` | The continuation, which is the draft too: scoring K + 1 positions of a fixed text per pass |

`start_row` seeds a row after its prefill; `release` and `move` let rows join and leave between rounds while the
decoding rows stay at the front; `launch(rows, width, mode, hold=...)` lets rows a step does not schedule sit a round
out; `truncate(keep)` applies a smaller count Core kept and calls `commit` again. `read()` waits on the round's one
event and returns each row's tokens.

Served by Core's step engine, the rounds need no Python per decode step: a model's `native_rounds(library)` returns
`SpeculativeRounds.native_rounds(library, widths)` (one width per row count, each captured first), binds each decoding
row's slot to its session (`bind(slot, session)` after `start_row`, again after a `move`, `unbind` after `release`).
Core then launches the captured graph, reads the block and commits the tokens itself ([native decode
rounds](../../../core/src/runtime/README.md#native-decode-rounds)); the model's `step()` sees only prompt chunks and
steps it gave no width. A row that goes on keeps every token of its round, so the model's `commit` has nothing to do for
a native round, and `ahead=True` lets Core launch the next one before the last has ended. Launch every round on the
stream that was current when `native_rounds` was called.

### Copied drafts

A neural drafter guesses each token; a copy drafter that finds the context repeating earlier text (an edited file, a
quoted tool result, an agent's recurring step) knows it. `CopyDrafts(rows, widest, device, threshold)` lets the copy win
where it is likely right: before each launch the engine stages every row's copy proposal with `set(slot, tokens,
matched)` (from mtp-decode's `PromptCopyIndex.propose_matched` over that row's accepted context; `clear(slot)` where
there is none), and the draft hook calls `apply(view)` after the drafter wrote `view.drafts`. A row whose match covers
at least `threshold` tokens takes the copied tokens for its first drafts (`override_drafts`); the others keep the
drafter's.

For sampled rows, pass the drafter's `draft_probs` to `apply`: each copied position's law becomes one-hot at the copied
token, so `rejection_predictions` keeps the target's distribution. The drafter catches up from the emitted tokens as
always, never from an overridden draft. `apply` runs in a captured round.
[The round fixtures](../../../../tests/test_python_rounds.py) decode plain greedy output exactly with copies on and off
and check the sampled law. It is not measured on a real model: how often copies win depends on the workload, so measure
acceptance on the engine's own traffic before relying on it.

### Table rows of draft tokens

A model that reads per-token rows from a table on disk ([lookup-table-rows](../../memory/lookup-table-rows/README.md))
needs every verify column's rows before verify reads them, and read after drafting they leave the GPU idle for a whole
round of disk reads. Start each draft token's rows the moment the token exists, with `RowPrefetch.start` under the next
draft step: a host drafter knows its tokens at once; a device drafter writes each step's token to mapped pinned memory
that a host thread polls ([the host's handoffs](../../../core/python/crit_plugins/host/README.md)), or the engine drafts
a step ahead. Before the step that reads the rows, `wait` on that round's tickets copies only what is still in flight.
`RowPrefetch.stats()` says how much of the round the table still costs.

### Width

Core's round driver chooses the width per round (`crit_plugins.rounds`, width policy `rate`, on the device inside
the captured rounds): per-depth acceptance c_d with decay, 1 + c_1 + c_1 c_2 + ... tokens a row, over each captured
round's measured time per row count, the most tokens per unit of time among the captured widths.

## Adapting it

Preserve: device acceptance following the greedy rule exactly; exactly one
readback per round (no host fence inside a launch); `frontier`
advancing by `n_emitted` with the accepted state at column `n_emitted - 1`; a
smaller Core count applied before the next round; draws keyed by the output position;
an idempotent commit; shared token IDs and tie rule between draft and target; column-invariant kernels.

Adaptable: the drafter, draft width, how verify stores provisional state, batching
rows, and which widths and row counts are captured.

Keep the `draft` step's kernels recognisable in a kernel trace. Both steps are recorded into the
round's graph, so host-side ranges (NVTX) cannot separate them; kernel names can. Give the
drafter's kernels names that contain `draft` (a separate launch or plan for the drafter's matrices), or declare
`kernel_work` rules with `"term": "draft"` in the engine's info. Then `crit eval status RESULT
--kernels kernels.json` splits each round into its verify pass and its draft steps for an engine that
does not time them itself (`verify_ms`, `draft_ms`), and gives their gaps apart.

## Costs and validation

A round costs one draft pass, one K+1-column verify, the accept, state selection, the
pack, one graph launch and one small copy to the host, plus `O(K)` storage a row and any
per-column state verify keeps. The driver's own bookkeeping (start, accept with advance,
pack) runs in three small kernels where they build, else in about a hundred torch launches.

**Profile a whole round first.** Feed `RoundBudget` the ordinary step time (K = 0
or the engine's normal decode) and the round time. A failing ratio usually means
overhead (host syncs, extra readbacks, uncaptured work, small launches), not slow
kernels; a passing ratio with few tokens per round points at the drafter. See
[the profiling recipe](#profile-a-whole-round).

**Report acceptance with every speed** (`accepted_tokens_per_round` beside
`decode_tps`), and compare round time
when generated text differs.

**Choose draft width on mixed text.** Measure several widths (K = 2..8) on prose,
code, reasoning and another language, such as the
[crit eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md) speed suite. Each extra position adds a
draft step and a verify column, so widen K and cheapen the drafter together (a
cheaper drafter encoding or a [draft vocabulary subset](../draft-vocabulary-subset/README.md)
changes acceptance only). Per-round K from recent acceptance: size the round's buffers
for the widest K and choose each round's K; the buffers are shared and each width
has a graph of its own, captured at load. With routed experts offloaded to host memory, each column routes
independently, so measure expert misses per round before adding draft tokens.

### Profile a whole round

Time the round's graph launches against the host step around them: the gap is host work.
Confirm the shape with Nsight Systems:

```sh
nsys profile --cuda-graph-trace=graph --trace=cuda,nvtx,osrt --sample=none -o round ./engine-benchmark
nsys stats --report cuda_api_sum,cuda_gpu_trace round.nsys-rep
```

Compare two runs differing only in generated tokens: each extra round should add one
`cudaGraphLaunch` and one wait on its event, and nothing that grows with the tokens it
emits. Only after the ratio passes, use `--cuda-graph-trace=node` or Nsight
Compute for individual kernels.

Failure modes: steps that are not capture-safe fail at capture; a device count
outside `1..allowance`, an out-of-vocabulary token, a matched count above it or a
device frontier other than the host mirror plus the count is refused; a round that
could write past the context is refused; a failed truncation leaves device
state undefined, so the request must fail.

[Python fixtures](../../../../tests/test_device_rounds.py) check catch-up against exact
ingestion and the round's budget.
They qualify round mechanics, not model arithmetic or speed.
