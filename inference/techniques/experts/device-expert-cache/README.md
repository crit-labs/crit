# Plan and fill an expert cache on the device

Routed experts live in host memory and a device slot cache holds the hot ones. The
cache directory lives on the device, so a whole decode step, including residency
decisions and miss copies, runs as captured graphs with no host synchronization.
`ExpertCache` is the ready component: one call per routed layer, a warm start from a
residency profile, admission limits that send part of the misses to the CPU at a split
measured on the target, and the telemetry Eval reads. A replay helper compares cache
policies offline.

## The device form an engine serves

The plugin's `cache(layers, experts, layout, slots, device, source, lend=None)` (the "experts:cache" device
extension) returns [expert_cache.py](code/expert_cache.py)'s `ExpertCache`, the cache a model plugin calls:

```text
store = parts["expert_source"].open_store(layout, layers, experts, device)   # BundleStore: put() each bundle
cache = parts["expert_residency"].cache(layers, experts, layout, slots, device, store, lend=kv_pool)
slots = cache.plan(layer, ids)                         # decode and verify rows: capture-safe
out = experts.forward_bundles(layer, x, ids, weights, cache.store, slots, layout["format"])
store_t, slots = cache.prompt(layer, ids)              # prompt chunks: never admits
cache.telemetry()                                      # slots, resident, lent, reads, hits, fills, fill_bytes, ...
```

- **One store tensor.** `cache.store` is `[S][bundle_bytes]` on the device and every slot table indexes it: the own
  slots, the prompt ring and, with `lend`, the KV pool's pages no sequence holds (attention-state's pool made with
  `spare` bytes for the own slots: one allocation, so a lent slot is a row of the same tensor).
- **One plan per routed layer.** `plan(layer, ids)` takes a step's routes as the router gives them (`[tokens][top]`,
  duplicates and -1 allowed) and writes the layer's slot table (`[experts]`: a slot, -1 not routed, -2 the CPU tier) in
  one launch of crit's kernel [expert-directory](../../../../kernels/techniques/experts/expert-directory), then one fill
  launch copies the admitted bundles from the store's device address over the link. No host synchronization, no
  allocation: a captured round replays it. Where the kernel does not build (or `native: false`),
  [device_directory.py](code/device_directory.py)'s torch ops plan by the same rule; `facts()` says which ran.
- **Prompts never admit**: [prompt chunks](#prompt-chunks) read their experts through a ring of slots.
- **Lent slots.** With `lend`, the pool calls back before it hands out a page at or past the lowest lent slot's
  first page: the slots under the new floor are made unavailable on the stream before the KV is written, and empty again
  when pages are freed. A swap's copy into a reclaimed slot is waited for first.
- **Admission limits** need a CPU tier (`cpu_tier`): `admit_quota`, `quota_table` (by miss count, from
  [split.py](code/split.py); one table, or one per token bucket as `"tokens:q0,q1;tokens:..."`) and `second_touch`
  send the misses they do not admit to slot -2, which the CPU half of heterogeneous-expert-dispatch computes;
  `plan(layer, ids, decided=fn)` hands the slot table to `fn` before the fill (to post the CPU tier's routes first).
- **Residency** (`policy`): the clock admits a step's misses, [`ranked`](#ranked-residency) swaps the most routed
  experts in every few rounds, and [`recent`](#recent-residency) keeps what was routed last. `start_round(view)` marks a
  round: the round driver calls it inside the captured round, `plan()` outside a capture when it sees a new one.
- **Link layers** (`link_layers`, `link_slots`, recent residency): layers whose experts the CPU tier does not compute (a
  W4A16 draft layer beside W4A4 ones). The round lists `link_slots` more victims as their reserve, which the CPU tier's
  copies never take; a link layer's plan admits every miss at once from it and copies it before the layer reads it. Set
  `link_slots` to what one round routes in those layers: a route is lost (failure bit 2) only when the round's whole
  victim list is spent.
- **A pinned core** (`pin(keys)`, recent residency): these experts' bundles in slots of their own for good, which no
  plan, shrink, preload or prompt ring takes. So a store need not hold them: a `BundleStore` on a file takes
  `leave(keys)` before it is sealed and maps a filler over those bundles' pages ([host_memory.py](code/host_memory.py)'s
  `leave_out`), one range of addresses still, and `pin()` reads each once from the file straight into its slot.
  `trace_replay.recent(..., pinned=keys)` replays the rule with a core, and `telemetry()` counts it (`pinned`).
- **An elastic store** (`max_slots`): the slots live in one reserved address range (`crit_plugins.memory`), backed for
  `slots` of them; `grow(n)` and `shrink(n)` back more or fewer between steps while every slot keeps its address, so
  captured rounds and kernel arguments stay valid. A shrink first moves the hottest experts of the slots that go into
  the coldest slots that stay.
- **Telemetry**: `telemetry()` (decode plans' distinct reads and hits, fills, fill and staging bytes, misses sent to
  the CPU tier, prompt reads, hits and copies) never waits for the device: it returns the last snapshot that landed
  in pinned memory, copied on a stream of its own (`sync=True` reads the counters now). Per row of a captured round:
  plans made with `rows=` add into fixed `[round_rows][2]` counters (`row_counters()`), and `count_round(view)` adds
  them into `view.counter("expert_reads")` and `view.counter("expert_hits")` and zeroes them, capture-safe. A row the
  round holds has its ids set to -1 by the model before `plan()`. `round_problems()` names what keeps a round from
  being captured (a file tier).
- **Stores**: [expert_store.py](code/expert_store.py)'s `BundleStore` (expert-tensors' `open_store`): bundles in
  anonymous memory of the store's own, registered mapped, with a CUDA view of its device address (under WSL it differs
  from the host pointer). With a path every bundle is also written to a file, and a complete file is read into the
  store's memory instead of being built. The device never reads the file's mapping: registering one faults the OS's page
  cache in a page at a time (27 minutes for a 65 GiB store, where reading it into memory takes 20 seconds and
  registering that 4). A store file is bound to its checkpoint's `identity`, and a path one open store maps is refused
  to another. A file tier without a device-readable region (ssd-expert-materialization) is filled through `read()` on
  the host, so a plan over it cannot be captured. Where such a store sets `retains`, a plan hands it each bundle its
  copies replace (`retain(keys, rows)`), so it can hold each expert once, in a slot or with itself (expert-offload's
  disk tier).
- **Compressed scales stay compressed.** A checkpoint's CSF-compressed NVFP4 scales (ModelOpt's encoding, about half the
  bytes of E4M3 scales) can stay so in the store, chosen by the expert_source plugin's `csf_scales` option
  (`"gate_up_scale:256,down_scale:128"`: the components and the exception words each bundle holds). `put()` takes a
  slot-layout bundle, or the checkpoint's CSF scales (`put(layer, expert, bundle, compressed={component: (fixed,
  exceptions)})`, a list of parts for gate and up scales stacked by rows); `store.compressed` names them and
  `store.layout` is the store's own (`csf_layout`). The cache rebuilds every slot in the slot layout as it fills it, so
  host memory and link bytes per miss shrink by the scales' half. `csf_decode` decodes CSF alone.

- **Opaque rows.** The cache never reads what a slot holds, so a model whose experts (or any rows it keeps off the
  device: table rows, a layer group's weights) sit in a layout of its own uses it unchanged through the `experts:rows`
  extension, with no experts plugin's bundle layout:

  ```text
  store = residency.row_store(groups, keys, row_bytes, device, rows)    # rows: [groups * keys][row_bytes] uint8
  cache = residency.row_cache(groups, keys, row_bytes, slots, device, store, lend=None)
  slots = cache.plan(group, ids)                                         # as cache()'s plan, capture-safe
  mine = decode_my_layout(cache.rows()[slots[ids]])                      # [S][row_bytes]: the slots' rows
  ```

  A row is any number of bytes: each slot holds one padded to a multiple of 16 (`row_slot_bytes`), and `rows()` is
  the store without the padding. `row_store()` builds a `BundleStore` of the rows (host memory regions: Linux), and
  `row_cache()` takes any other source with `keys`, `bundle_bytes` (the padded row), `layout`, `mapped` and
  `read(keys, into)`, a mapped one `region()` too.

The kernel expert-directory is CUDA C++ only (crit's kernel build, sm_80 and newer); elsewhere the torch ops serve.

### Prompt chunks

`prompt(layer, ids)` serves a chunk from the residency and a ring of slots (`ring_slots`, twice the experts of a layer
by default), borrowed from the own slots for a prompt step.

| Chunk | What is copied into the ring |
| --- | --- |
| At least `stage_routes` routes (a layer's expert count by default) | Every non-resident expert of the layer, by the copy engine on a side stream, and the step's next layer under the current one |
| Fewer than eight times `stage_routes` routes, on at most 85% of the layer's non-resident experts | Only the experts it routes, a later chunk of its span the ones it routes beyond them (`telemetry()`'s `routed_chunks`). Once a span's chunks together route more than that share, its later layers are staged whole |
| Shorter | Its routed misses, planned on the device |
| Shorter, with a CPU tier | Nothing, where `prompt_cpu(layer, ids, cpu_us, link_us)` finds its missed routes cheaper on the CPU tier by the caller's two measured times: it gives a table that marks them -2, and None where the link is the sooner |

- **A staged layer serves every chunk that reads it.** A model that runs a span layer by layer calls `prompt(layer,
  ...)` once a chunk for the same layer, and the layer's experts cross the link once for the span.
- **A step ends with `end_prompt()`**, which gives the ring back (an eager decode plan ends a step left open; `ring:
  fixed` keeps the ring apart). `end_prompt(hold=True)` keeps the ring with what is staged in it for a span that takes
  several steps: decode plans run meanwhile in the slots beside it, and the next step stages only what left the cache
  since.
- **A step plans all its routed layers with `plan()` or all with `prompt()`**, on one stream; a step of prompt chunks
  and decode rows uses `prompt()`.
- **Slots.** Without a CPU tier the own slots less the ring hold at least a layer's every expert, so a plan always finds
  a victim: a cache that could lose a route is refused when it is made.

## When to use it

Use it when a host round trip per routed layer costs more than the layer's decode
arithmetic. It needs device-readable host memory for the store (for example mapped
pinned memory) and enough slots for one plan's routes. Skip it when every expert fits
on the device, when the host already overlaps planning with device work, or for large
prefill batches, where a host plan grouped by expert is simpler.

## How it works

### Keys, slots and a plan

Keys are `group * experts + expert` (a group is usually a layer). The directory is
device arrays `key_slot`, `slot_key`, `slot_ref` (clock bit), `slot_pin` (stamp of
the last plan using the slot) and a state block (`hand`, `stamp`, failure bits).

A plan takes the distinct experts of one group. It bumps the stamp, then each hit sets
its reference bit and is pinned. Misses are admitted in route order by a clock: slots
pinned by this plan are skipped, referenced slots lose their bit, and the first other
slot is the victim. The victim is remapped and pinned and a copy `store[key] -> slot` is
written. Because hits are pinned first, a miss never evicts a bundle the same layer
reads. A fill moves the bundles, and the expert arithmetic reads each expert at its slot
in the plan's table.

### The host store

The cache copies whole bundles, so the store holds one contiguous bundle per key in key order, where a checkpoint keeps
an expert's matrices and scales as separate tensors or stacks a layer's experts in one.
[expert_store.py](code/expert_store.py)'s `build_store` reads them once into one file: every bundle the same size, each
component 16-byte aligned. Beside it goes an index with each component's offset and the checkpoint's fingerprint, so an
unchanged source is not packed again. Name each component's tensor by a template over `{group}` and `{expert}`; a
template without `{expert}` slices a stacked tensor. Register memory the store filled itself (`BundleStore`): its pages
are there, and `cudaHostRegister` takes about a second for 16 GiB.

### Feeding the expert arithmetic

The experts plugin's `forward_bundles` takes the cache's store
tensor and the plan's slot table, so a captured step goes from the plan to the experts with no host
round trip; it leaves the experts at slot -2 to the CPU tier. An engine that calls a provider's
grouped GEMM itself (CUTLASS's ptr-array grouped GEMM, `cublasGemmGroupedBatchedEx`, or a
block-scaled grouped GEMM for 4-bit formats, from [Kernels' libraries](../../../../kernels/README.md#libraries))
writes that GEMM's pointer arrays on the device from the same table: a component of an expert is at
`store + slot * bundle_bytes + offset`, the offsets from the store's index.

### Lent capacity

Device memory a request cannot use can hold slots: KV-cache positions beyond the request's length (revalidated when a
request begins) and the prompt workspace between prompts (invalidated while a prompt chunk runs). The gain grows with
the context the engine is built for and shrinks as requests fill it, so size it from the engine's own KV capacity and
workspace, not a fixed slot count. Keep both kinds out of a prompt's plans while the memory is in use, and never let a
lent slot back a key the current pass reads. Expert residency's
[slot loans](../expert-residency/README.md#lending-owner-memory-to-the-cache) give the owner that reclaim lifecycle on
the host.

### Adapting during decode

Keep the cache adapting while it decodes: admit the experts a miss fetches over the link instead of reading them around
the cache, and keep the replacement policy running between requests rather than freezing the slots after a warmup. Set
the split between misses computed on the CPU and misses copied over the link from speeds measured on the target machine,
each path alone and both together. Do not trade adaptivity for repeatable Eval numbers: Eval warms each case until
consecutive requests agree (crit-eval's `speed.steady_state`), so a cache that settles is measured at the speed it
settles to, and one frozen early is measured cold.

### Ranked residency

Admitting misses during the step adapts the cache on the critical path: every admission is a bundle copy the step waits
for, and recency evicts experts that the work keeps using. With a CPU tier
([host-expert-tier](../host-expert-tier/README.md)) the cache can adapt off that path. With the admission quota at 0
every miss goes to the CPU, and every plan counts its routes on the device. Every `period` windows (a decode or verify
round each), at a fixed window boundary, [ranked_residency.py](code/ranked_residency.py)'s rule decays each key's score
by `decay`, adds the routes since the last boundary and ranks every key of every layer together. It swaps the top keys
that are not resident in for empty slots, then for the lowest-ranked resident keys whose score is lower, at most
`max_swaps` per boundary, or `burst_swaps` after a topic change moved more than `burst_fraction` of the top. The host's
`RankedSchedule` begins the swaps at one boundary (`begin_swaps`: victims unmapped, copies on a side stream) and commits
them at the next (`commit_swaps`); the device form swaps at a round's start, the bundles copied in the round like
misses, and without a CPU tier its clock admits misses too.

The placement at every window depends only on the route history, never on how fast a copy ran, so with exact tiers
request-history and prompt-cache gates hold while the cache adapts. The defaults (decay 0.85, every 3 windows, 96 swaps,
384 in a burst) are a starting point: measure the settled hit rate and the repeat speed on the target before tuning
them.

### Recent residency

Routing is recent before it is frequent: the experts a round reads are mostly those the rounds just before it read, and
a ranking by decayed counts lags behind them. With `policy: recent` and a CPU tier the cache follows the routing round
by round at no cost to the step. A plan sends every miss to the CPU tier (slot -2) and, in the same launch, gives it the
next slot of the round's victim list; its bundle is copied into that slot on a side stream beside the round, and
`start_round` maps it for the next. The victims are the `max_swaps` open slots whose expert was routed longest ago,
listed at the round's start (empty slots first, never one routed this round); misses past them stay the CPU tier's until
a later round. [recent_residency.py](code/recent_residency.py)'s `RecentResidency` is the rule on the host, and the
device gives its hits, copies and slots plan for plan.

On recorded decode routing of a 49-layer, 512-expert model (1,232 rounds, about 1,250 distinct expert reads a round),
replayed by [trace_replay.py](code/trace_replay.py), and on the real experts alone on an RTX 5090 beside a Ryzen 5 9600:

| | Ranked defaults | Recent |
| --- | --- | --- |
| 8,000 slots, replayed | 79% hits | 89% |
| 9,300 slots, replayed | 83% | 92% |
| About 11,000 slots, measured | 85%, 40.5 ms a round | 94%, 16.4 ms a round |

The copies need a fill fast enough to land within the round (`fill_blocks` 16 or more there: 4 blocks cost 1.6 ms a
round). `max_swaps` bounds a round's copies, and a bound of a layer's experts costs nothing (512 against 96: 94.1%
against 90.5% hits).

### Expected victims

With `victims: expected` (recent residency) the victims come from measured rates. The expert routed longest ago is not
always the one least likely to come back: a layer that routes some experts steadily and others once in a while leaves
its steady experts unrouted for a round or two between uses, and recent residency evicts them for experts that will not
return.

`ExpectedUses` ([recent_residency.py](code/recent_residency.py); `_Expected` in [expert_cache.py](code/expert_cache.py)
is its device twin, capture-safe) measures, per layer, how often an expert at each place of the layer's history order is
routed in the next round: for each half-life of a geometric set (1 to 64 rounds) an expert's routed rounds decay, its
place in the layer's order falls in one of 32 parts of the layer's experts, and the layer counts per part the rounds it
routed an expert there of those it could. An expert's rate is its part's (used + 0.5) / (seen + 1), under the half-life
whose rates predicted the layer's routes best (squared error). The round's victims are the open slots of the lowest rate
(empty slots first), ties to the one routed longest ago, then to the lower slot.

The default stays `recent`: the option pays where a cache is tight against its routing. On an RTX 5090 (drafter-off
greedy decode of 256 tokens at four prompt lengths, the same tokens on both sides) Nemotron 3.5 Super at 81% hits misses
1.3 to 3.6% fewer experts and decodes 0.5 to 1.2% faster; Qwen3.8-Flash-Next at 94% hits does not move. Replayed (256
copies a round), misses a round fall by 4 to 9% on Nemotron 3.5 Super at 8,000 to 16,000 slots and by about 1% on
Qwen3.8-Flash-Next, where one of six cells loses.

### Admission limits and the CPU/link split

Two limits keep the link from becoming the step's bottleneck, and both run inside the plan. `admit_quota` admits at most
that many misses per plan in route order (routers list their experts by weight, so the heaviest misses take the link),
and `admit_by_misses` gives that quota by the plan's miss count (the device form's `quota_table`). `second_touch` serves
a key's first miss without admitting it, so a one-off route does not evict a hot expert. A miss over the limits takes no
victim; its slot is -2 (`"store"` in the host reference), and the CPU tier computes it from host memory.

Derive the quota table from measurements with [split.py](code/split.py): time one routed layer with k link misses alone,
j CPU misses alone and both at once (`calibrate`). `quota_table` then picks the fastest measured split per miss count,
never interpolating, and `needs_recalibration` says when the hit rate has moved far enough to measure again. (For scale
only: on one RTX 5090 with a PCIe 4.0 link and a 6-core CPU, about 3 link misses per layer, overlapped with the CPU's,
was fastest.) Under the batch invariance rules the CPU rows must give the device's bits, as [host expert
arithmetic](../host-expert-arithmetic/README.md) does; in quality mode `speed` they need not.

### Starting warm: a residency profile

A cold cache spends its first requests on misses. The package may ship a residency or routing profile, a file the engine
reads at start to fill the cache before its first request; every file in the package folder is bound to it, so the
profile is part of the candidate's identity. Load it at engine start, never per request, and keep adapting from it.

Routing depends on content, so the profile is a content-dependent choice under AGENTS.md's rule: build it from a general
corpus unrelated to Eval (never Eval's prompts, pinned continuation, held-out prompts or look-alike text), and state
that corpus and a held-out check in several languages and domains in the proposal. crit names such a corpus:
[corpus.json](code/corpus.json) lists public web text in seven languages and code in three to tune on, plus held-out
sources to check on, and [corpus.py](code/corpus.py) fetches it, caches it and records each dataset's revision. State
`describe(...)` as the corpus.

The engine runs its own forward over each text and logs one plan per routed layer and token.
[residency_profile.py](code/residency_profile.py)'s `build_profile` keeps the most routed keys and records the corpus
and a held-out check, `held_out_check` gives cold and preloaded hit rates on at least two held-out traces, and
`load_profile` checks the file against the engine's geometry. The cache's `preload` maps the keys to the first slots,
unreferenced, so a profile entry no route uses is the clock's first victim.

### Lookahead prefetch

The host reference plans it (`ClockDirectory.prefetch`, `pool_slots`); the device form has none, since it makes decode
slower where it is measured ([costs](#costs-and-validation)). The next group's router applied to the current input
predicts many of its experts. A prefetch plan tags a pool half (by group parity, so the half being filled is never the
one consumed) with valid, distinct, nonresident predictions in prediction order and writes store-to-pool copies, run on
a side stream. Prefetch never changes residency, and the copies only pay off when they overlap the layer's arithmetic.

### Offline policy replay

Each policy starts empty and applies the same ordered
groups of bundle keys, pinning every hit before admitting misses in order. If a bundle
cannot fit after evicting all unpinned entries, admission is bypassed; the miss is
still served and charged. Policies are LRU, LFU (LRU ties), second-chance clock and
farthest-next-use, an offline hindsight reference that is optimal only for
single-demand groups, equal sizes and mandatory admission. Optional `second-touch`
admission retains a bundle only after a demand in a prior group.

A warmup prefix updates state but is not scored. The scored suffix reports hits,
misses, fetch bytes, admissions, bypasses, evictions and the sum of optional
per-bundle `miss_ms`, which is not elapsed time. Traces can also carry
`Capacity(bytes)` (shrink is refused rather than evicting pins), `Decay(n, d)`,
`Pin`/`Release` of resident content, and `Demand(keys, phase, traffic)`. Only decode
demand promotes a hit (recency, frequency and the clock bit); prefill reuses hits and
bypasses misses unless `prefill_populates=True`. Prefetch and draft misses are admitted
like decode misses, enter at the current recency and can evict resident bundles;
`protect_decode_groups=n` keeps keys from the last `n` decode groups out of their
eviction. Whether a prefetch or draft is later used changes only accounting (wasted and
unused prefetch bytes).

## What the code supplies

- [device_cache.py](code/device_cache.py): `ClockDirectory`, the host reference of the
  same rules (`plan` with the admission limits, `prefetch`, `preload`), and `simulate` for
  hit rates of routing traces.
- [residency_profile.py](code/residency_profile.py): `build_profile`, `held_out_check`,
  `write_profile` and `load_profile`.
- [split.py](code/split.py): `SplitTimings`, `calibrate`, `best_split`, `quota_table` and
  `needs_recalibration`.
- [ranked_residency.py](code/ranked_residency.py): `RankedOptions`, `RankedPolicy` (`boundary`, `decide` from the
  device's cumulative route counts and the slots' keys) and `RankedSchedule`, which drives a `ClockDirectory`
  window by window.
- [recent_residency.py](code/recent_residency.py): `RecentResidency` (`preload`, `start_round`, `plan`, `note`,
  `close_slots` and `open_slots`; `victims` recent or expected, `ExpectedUses` the latter's rates), recent residency's
  rule on the host, the device cache's twin under `policy: recent`, and [trace_replay.py](code/trace_replay.py):
  `windows` (a recorded trace cut into rounds), `recent`, `ranked`, `static` and `sweep`, a policy's hit rate, misses
  and copies a round for a slot count and its options.
- [corpus.json](code/corpus.json) / [corpus.py](code/corpus.py): the profile corpus,
  `load_manifest`, `fetch` and `describe`.
- [expert_store.py](code/expert_store.py): `Component`,
  `layout`, `build_store` and `open_store` (`Store` with `bundle`, `component`, `register`); `open_rows` and
  `row_slot_bytes` for opaque rows.
- [replay.py](code/replay.py): `Bundle`, the event types, `replay` and
  `compare_policies`. It does not reproduce `ClockDirectory`'s prefetch pool.
- The device form: [expert_cache.py](code/expert_cache.py) (`ExpertCache`),
  [device_directory.py](code/device_directory.py) (`DeviceDirectory`: the directory tensors, plans, fills and
  host-driven changes, torch ops as the fallback), crit's kernel
  [expert-directory](../../../../kernels/techniques/experts/expert-directory) loaded by [native.py](code/native.py) (its
  plan and fill, built for the device), [host_memory.py](code/host_memory.py) and
  `BundleStore` in expert_store.py; `LayerDirectory` in device_cache.py is their host twin.

## What the engine supplies

The store (one contiguous bundle per key), slot and pool allocations, an initial
directory (all `-1`, zero bits), the expert arithmetic reading `Use`, the router and
predictor, and stream forks and joins. Per routed layer inside the decode graph:

```text
router -> top-k ids/weights (device)
cache.plan(layer, ids): hits pinned, misses admitted, their bundles copied store -> slots
experts over the plan's slot table
```

Read the failure bits (`telemetry()`'s `failure`) before trusting a run: 1 means a route
outside the layer's experts, 2 a miss that found no victim.

## Recipe

Bring a cache up in this order. Each step names what to measure before the next.

1. **Build the store** with `build_store` and pin it with `Store.register`.
   Measure the load time.
2. **Size the slots** from the memory the engine can lend (KV positions beyond the
   request, the prompt workspace), not a fixed count. Measure the free memory after the
   load at the required context.
3. **Serve misses from the store first.** Use `ExpertCache` with no limits and decode with
   every miss admitted. Measure `expert_hits / expert_reads` and the step time against
   the link floor.
4. **Load a profile.** Build it with `residency_profile.py` from routes over `corpus.json`'s
   tuning sources, and check that `held_out_check` raises the hit rate on its held-out ones. Measure the
   first requests' decode speed with the profile and without it.
5. **Measure the split.** Run `split.calibrate` with the engine's own layer timings at the
   hit rate step 3 settles to, then set the cache's quota from `quota_table(...)`. Measure
   decode against step 2's, and calibrate again when `needs_recalibration` says so.
6. **Try second-touch** when hot experts get evicted by one-off routes (`bypassed` rises,
   and the hit rate falls between requests). Keep it only when decode improves.
7. **Only then try lookahead prefetch.** Keep it only when the integrated step gets faster.

## Worked example

```python
from device_cache import ClockDirectory

d = ClockDirectory(slots=4, groups=2, experts=8, pool_slots=2)
print(d.plan(0, [1, 2, 3]).fills)       # three store copies into slots 0, 1, 2
print(d.prefetch(1, [5, 6]))            # [(13, 0), (14, 1)]: pool half 1 tagged
p = d.plan(1, [5, 2])                   # 5 comes from the pool; 2 (key 10) is new too
print(p.hits, p.misses, p.fills)        # 0 2 [(('pool', 0), 13, 3), ('store', 10, 0)]
print(d.plan(0, [1, 2]).hits)           # 1: expert 2 survived, expert 1 was evicted

limited = ClockDirectory(slots=8, groups=1, experts=16, admit_quota=1)
print(limited.plan(0, [4, 5, 6]).slots)  # [0, 'store', 'store']: one link miss, two for the CPU
warm = ClockDirectory(slots=4, groups=1, experts=16)
print(warm.preload([7, 3]), warm.plan(0, [3, 9]).hits)  # [(7, 0), (3, 1)] 1

from split import SplitTimings, quota_table

timings = SplitTimings(link={1: 1.0, 2: 2.5}, cpu={1: 1.5, 2: 3.0}, both={(1, 1): 1.6})
assert quota_table(timings)[2] == 1    # two misses: one over the link, one on the CPU

from replay import Bundle, compare_policies, replay

catalog = {key: Bundle(8, miss_ms=2.0) for key in "abcd"}
trace = tuple((key,) for key in "aabcda")
results = compare_policies(trace, catalog, 8, warmup_groups=2)
assert all(r.demands == 4 and r.peak_resident_bytes <= 8 for r in results)
scan = replay(trace, catalog, 8, admission="second-touch", warmup_groups=2)
assert (scan.hits, scan.misses, scan.fetch_bytes) == (1, 3, 24)
assert scan.estimated_miss_ms == 6.0  # synthetic additive miss cost, not latency
assert scan.bypasses == 3           # every bypass still serves the exact expert
```

## Adapting it

Preserve: every route of one plan pinned against that plan's admissions; complete
copies before the arithmetic reads a slot; a key mapped to at most one slot; the same
clock rule on host and device when both plan; with a prefetch pool, the half being
consumed never refilled before its plan. Free to change: replacement policy (if it respects the pins),
bundle layout, copy granularity and blocks per bundle, the predictor and prefetch
width, and mapped reads versus DMA for misses.

For replay, bundle keys must distinguish model content, layer/expert and
representation, sizes must include padding, and each group must be the complete
simultaneous demand set; changing either when converting a router log can fabricate
locality. `peak_resident_bytes` counts only retained bundles, so reserve scratch and
in-flight copies separately. Choose a policy on tuning traces and confirm it on
held-out ones; hindsight results are not an online implementation.

## Costs and validation

Measured on an RTX 5090 with a PCIe 4.0 link (one run; for scale, not a promise), 49 layers x 512 experts, 7,000 slots,
bundles of 2,780,176 bytes:

| | |
| --- | --- |
| A layer's plan in a captured round, top-10, 1 / 4 / 8 tokens | 2.6 / 3.6 / 3.9 us (the torch ops: about 262 us) |
| Fills by 16-byte SM loads, 85 or more blocks, 4 to 40 bundles | 25.0-26.0 GB/s |
| The copy engine, per bundle / one 40-bundle run | 25.7-26.9 / 28.7 GB/s |
| Prompt staging of an 8K-token chunk's ~495 missing experts a layer | 27.4 GB/s, hidden under a layer's compute of 50 ms or more |
| The program fill of a CSF store | 12-19 GB/s of store bytes: a CSF store trades fill speed for host memory |

Mapped-memory miss copies are bound by the host link and occupy SMs while waiting, so too many prefetch blocks slow the
main stream. Lookahead prefetch, measured with a decode graph of 4-token verify passes:

- **Prediction works.** The next layer's router, applied to the hidden state after the current layer, catches 75% of
  misses with 3% extra reads.
- **SM copies do not overlap.** On a side stream they run only between the pass's kernels, so each prefetched expert
  costs as much as a miss.
- **Late copy-engine copies stall.** Copies issued from a host thread after the prediction arrive too late, and the
  consuming layer waits for them.
- **The copy engine can overlap**, at 27 GB/s beside decode GEMVs with 2% slowdown, so its transfers must start well
  before the consuming layer.

Speculative verification of several tokens multiplies distinct misses because each column routes independently. A higher
hit rate alone does not prove a faster engine: miss sizes, dispatch, copy contention and admission overhead can reverse
it.

The host suite checks `ClockDirectory` pinning, victims, pool tags, admission limits and preload, plus the profile
builder and the split table. The device form's tests ([tests/test_device.py](tests/test_device.py), on CUDA and on
torch's CPU) check the CUDA plan and the torch ops against `LayerDirectory` bit for bit over random route streams, every
slot of a plan holding its expert's bundle byte for byte, captured plans replayed over new routes, prompt chunks,
preload, the CPU tier quota, ranked swaps and lent slots. [tests/test_csf.py](tests/test_csf.py) checks the CSF decoder,
and the [measured policy fixtures](../../../../tests/test_measured_expert_policies.py) compare replay's clock with
`ClockDirectory` and check hindsight against an exhaustive oracle. None of these measure performance.
