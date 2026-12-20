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
  duplicates and -1 allowed) and writes the layer's slot table (`[experts]`: a slot, -1 not routed, -2 the CPU tier)
  in one launch of crit's kernel [expert-directory](../../../../kernels/techniques/experts/expert-directory) (one block: distinct experts in the order first
  routed, hits pinned, misses decided in that order, clock victims by a warp, several per 32-slot window, the same as
  `LayerDirectory`'s one-slot scan), then one fill launch that copies the admitted bundles with SM loads from the
  store's device address (registered host memory read over the link) by a fixed grid (`fill_blocks`, `fill_vector`).
  No host synchronization, no allocation: a captured round replays it. Where the kernel does not build (or
  `native: false`), [device_directory.py](code/device_directory.py)'s torch ops plan by the same rule (the clock's
  victims from cumulative sums over the slots in scan order) and fill with copies; `facts()` says which ran.
- **Prompts never admit.** A chunk of at least `stage_routes` routes (the layer's expert count by default: such a
  chunk routes nearly every expert) reads the residency once per prompt step and stages every non-resident expert of
  the layer into ring slots by the copy engine on a side stream, consecutive keys in one copy, and stages the next
  layer of the step under the current one; a segment is handed to a layer only after
  its copies' event and reused only after the layer that read it ran. A shorter chunk plans its routed misses into
  ring slots on the device. A chunk of fewer than eight times `stage_routes` routes that routes at most 85% of the
  layer's non-resident experts (a few dozen to a few hundred tokens of ordinary text keep to the experts their topic
  uses) has only the experts it routes staged, a later chunk of its span the ones it routes beyond them, and once a
  span's chunks together route more than that share the later layers are staged whole: staged whole, a short prompt
  paid for every expert off the device, about the same seconds whatever its length. `telemetry()` counts the prompt
  steps' chunk sizes decided so (`routed_chunks`). The ring (`ring_slots`, twice the experts of a layer by default, or once, or none, as the
  own slots allow) is borrowed from the own slots for a prompt step and given back by `end_prompt()`, which the model
  calls at the end of every step that called `prompt()` (an eager decode plan ends a step left open; `ring: fixed`
  keeps the ring apart). A step plans all its routed layers with `plan()` or all with `prompt()` (a step of prompt
  chunks and decode rows uses `prompt()`), on one stream. A staged layer serves every chunk that reads it: a model
  that runs a span of a prompt layer by layer calls `prompt(layer, ...)` once a chunk for the same layer, and the
  calls after the first read the layer's experts where the first found them, so the layer's experts cross the link
  once for the span and not once a chunk. Such a span takes several steps: `end_prompt(hold=True)` ends a step and
  keeps the ring with what is staged in it, decode plans (captured rounds too) run meanwhile in the slots beside
  it, and the next step's first `prompt()` reads the residency again and stages only what left the cache since
  (in the ring slots of the layer staged ahead, which is staged again in its turn). With a CPU tier a short
  chunk's misses may go to it instead: `prompt_cpu(layer, ids, cpu_us, link_us)` gives a table that marks the
  experts not resident -2, as a plan's that sends a miss to the CPU tier, copies nothing and borrows no ring, where
  the chunk's missed routes cost less on the CPU tier than their experts over the link by the caller's two measured
  times, and None where the link is the sooner (the caller then asks `prompt()`). Without a CPU tier the own slots less the ring hold at
  least a layer's every expert (and ranked residency's swaps), so a plan always finds a victim: a cache that could
  lose a route is refused when it is made.
- **Lent slots.** With `lend`, the pool calls back before it hands out a page at or past the lowest lent slot's
  first page: the slots under the new floor are made unavailable (keys dropped, no victim search takes them) on the
  stream before the KV is written, and empty again when pages are freed. A swap's copy into a reclaimed slot is
  waited for first.
- **Admission limits** need a CPU tier (`cpu_tier`): `admit_quota`, `quota_table` (by miss count, from
  [split.py](code/split.py); one table, or one per token bucket as `"tokens:q0,q1;tokens:..."`) and `second_touch`
  send the misses they do not admit to slot -2, which the CPU half of heterogeneous-expert-dispatch computes;
  `plan(layer, ids, decided=fn)` hands the slot table to `fn` before the fill (to post the CPU tier's routes first).
  `policy: ranked` counts routes on the device; `start_round(view)` (the round driver calls it inside the captured
  round, `plan()` outside a capture when it sees a new round) ranks the decayed counts every `period`-th round and
  swaps the top keys in at once, their bundles copied in the round like misses; with `cpu_tier` its plans admit
  nothing, without it the clock admits misses too.
- **Recent residency** (`policy: recent`, with `cpu_tier`): what is resident is what was routed last. A plan sends
  every miss to the CPU tier (slot -2) and, in the same launch, gives it the next slot of the round's victim list;
  its bundle is copied into that slot on a side stream beside the round, and `start_round` maps it for the next
  round. The victims are the `max_swaps` open slots whose expert was routed longest ago, listed at the round's start
  (empty slots first, never one routed this round), so a round copies at most `max_swaps` misses and the rest stay
  the CPU tier's until a later round misses them again. The copies never stall a layer: the CPU tier computes the
  miss now, the link carries it for later. [recent_residency.py](code/recent_residency.py)'s `RecentResidency` is the
  rule on the host, and the device gives its hits, copies and slots plan for plan. With `victims: expected` the
  victims are instead the open slots whose expert is least likely to be routed again (ties to the one routed longest
  ago): see "Expected victims" below.
- **Link layers** (`link_layers`, `link_slots`, recent residency): layers whose experts the CPU tier does not
  compute (a W4A16 draft layer beside W4A4 ones). The round lists `link_slots` more victims, the list's last, as
  their reserve; a link layer's plan admits every miss at once from the list's end down, maps it, stamps it with the
  round and copies it before the layer reads it, as a clock plan does. The CPU tier's copies never take the reserve.
  Where the round's other plans stamped reserve slots (a step plans the decoder's layers before the draft layer),
  the link plan goes on below the reserve, down to the CPU tier's next victim, so a route is lost (failure bit 2)
  only when the whole list is spent. `link_slots` is what one round routes in those layers: every plan of a
  captured round counts, its victims listed once at its start. A prompt ring then takes a layer's experts beside
  `link_slots`, not beside a layer's experts held whole.
- **A pinned core** (`pin(keys)`, recent residency): these experts' bundles in slots of their own for good. No
  plan lists such a slot as a victim, no shrink gives it back (an elastic cache never shrinks below its core, and
  compaction leaves it where it is) and no preload or prompt ring takes it, so an expert of the core never misses
  and its bundle is never read from the store again. That is what lets a store hold it nowhere else: a
  `BundleStore` on a file takes `leave(keys)` before it is sealed and maps a filler over those bundles' pages
  ([host_memory.py](code/host_memory.py)'s `leave_out`: one small piece of shared memory mapped again and again),
  so the store stays one range of addresses with one registration and one device address, and host memory holds
  each of those experts not at all: a store read from its file reads the kept bundles alone, and one just built
  gives the left ones' pages back. `read()`, `bundle()` and `peek()` give such a bundle from the file, past
  the OS's page cache at a queue depth (Core's host reads); `pin()` reads each once, from the file straight
  into its slot. `trace_replay.recent(..., pinned=keys)` replays the rule
  with a core, and `telemetry()` counts it (`pinned`).
- **An elastic store** (`max_slots`): the slots live in one reserved address range
  (`crit_plugins.memory`'s elastic ranges, the driver's virtual memory API), backed for `slots` of them; `grow(n)` and
  `shrink(n)` back more or fewer between steps while every slot keeps its address, so captured rounds and kernel
  arguments stay valid. A shrink first moves the hottest experts of the slots that go into the coldest slots that
  stay. The prompt ring sits at the range's start and is among the slots counted.
- **Telemetry**: `telemetry()` (decode plans' distinct reads and hits, fills, fill and staging bytes, misses sent to
  the CPU tier, prompt reads, hits and copies) never waits for the device: it returns the last snapshot that landed
  in pinned memory, copied on a stream of its own (`sync=True` reads the counters now). Per row of a captured round:
  plans made with `rows=` add into fixed `[round_rows][2]` counters (`row_counters()`), and `count_round(view)` adds
  them into `view.counter("expert_reads")` and `view.counter("expert_hits")` and zeroes them, capture-safe. A row the
  round holds has its ids set to -1 by the model before `plan()`. `round_problems()` names what keeps a round from
  being captured (a file tier).
- **Stores**: [expert_store.py](code/expert_store.py)'s `BundleStore` (expert-tensors' `open_store`): bundles put into
  anonymous memory of the store's own, registered mapped, with a CUDA view of its device address
  ([host_memory.py](code/host_memory.py): under WSL the device address differs from the host pointer). With a path
  every bundle is also written to a file, and a complete file is read into the store's memory instead of being
  built again, by direct reads at a queue depth (Core's host reads). The file is never what the device reads: a
  file's mapping is the OS's page cache, which a registration faults in a page at a time and the OS may drop
  meanwhile, and a 65 GiB store then took 27 minutes to register where reading it into memory takes 20 seconds
  (4.5 GB/s) and registering that 4 (measured, an RTX 5090 host under WSL2). A store file is bound to its checkpoint's `identity` and opens complete only for it and its layout; a
  path one open store maps is refused to another. A file tier without a device-readable region (ssd-expert-materialization) is filled through `read()` on the
  host, so a plan over it synchronizes and cannot be captured. Such a store may keep what the cache evicts: where
  it sets `retains`, a plan copies each bundle its copies replace back to the host first and hands it over
  (`retain(keys, rows)`), and reads for a prompt's ring slots say `keep=True`, so the store can hold each expert
  once, in a slot or with itself (expert-offload's disk tier).
- **Compressed scales stay compressed.** A checkpoint's CSF-compressed NVFP4 scales (ModelOpt's encoding, about half
  the bytes of E4M3 scales) can stay so in the store, chosen by the expert_source plugin's `csf_scales` option
  (`"gate_up_scale:256,down_scale:128"`: the components and the exception words each bundle holds; expert-tensors and
  ssd-expert-materialization both take it). `open_store()` still takes the experts plugin's slot layout and `put()` a
  slot-layout bundle: the store encodes those components from the bundle's scale bytes, or takes the checkpoint's CSF
  scales (`put(layer, expert, bundle, compressed={component: (fixed, exceptions)})`, a list of parts for gate and up
  scales stacked by rows); `store.compressed` names them and `store.layout` is the store's own (`csf_layout`: its
  bundle layout and a fill program). The cache rebuilds every slot in the slot layout as it fills it (the kernel's program fill: components copied, scales decoded a
  slab of 16 rows per block, then the exception words; the torch ops otherwise). Host memory and link bytes per miss
  shrink by the scales' half. Prompt staging over such a store copies chunks of 32 store bundles by the copy engine
  into a device buffer and rebuilds them into the ring slots by the program fill, on the copy stream. `csf_decode`
  decodes CSF on the host or the device alone.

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
  `read(keys, into)`, a mapped one `region()` too. Plans, fills, prompts, policies, lending and telemetry are the
  bundles' ([test_rows.py](tests/test_rows.py): a toy experts block of 27-byte int8 rows reads its experts back from
  the cache byte for byte and computes what it computes over the host rows).

The kernel expert-directory is CUDA C++ only (crit's kernel build, sm_80 and newer); elsewhere the torch ops serve.

## When to use it

Use it when a host round trip per routed layer costs more than the layer's decode
arithmetic. It needs device-readable host memory for the store (for example mapped
pinned memory) and enough slots for one plan's routes. Skip it when every expert fits
on the device, when the host already overlaps planning with device work, or for large
prefill batches, where a host plan grouped by expert is simpler.

## How it works

Keys are `group * experts + expert` (a group is usually a layer). The directory is
device arrays `key_slot`, `slot_key`, `slot_ref` (clock bit), `slot_pin` (stamp of
the last plan using the slot) and a state block (`hand`, `stamp`, failure flag).

One warp plans the distinct routes of one group (at most 32). It bumps the stamp,
then each hit sets its reference bit and is pinned. Misses are admitted in route
order by a clock: slots pinned by this plan are skipped, referenced slots lose their
bit, and the first other slot is the victim (one ballot per `min(32, slots)` slots,
same victims as a serial scan). The victim is remapped and pinned and a copy job
`store[key] -> slot` is written, or pool-to-slot if the lookahead pool holds the key.
Because hits are pinned first, a miss never evicts a bundle the same layer reads. A
copy kernel moves the bundles and the expert arithmetic reads `uses[i].bundle`.

**The host store.** The cache copies whole bundles, so the store holds one contiguous bundle
per key in key order. A checkpoint keeps an expert's matrices and scales as separate tensors,
often over several shards, or stacks a layer's experts in one tensor.
[expert_store.py](code/expert_store.py)'s `build_store` reads them once into one file: every
bundle the same size, each component 16-byte aligned. Beside it goes an index with each
component's offset and the checkpoint's fingerprint, so an unchanged source is not packed again.
Name each component's tensor by a template over `{group}` and `{expert}`; a template without
`{expert}` slices a stacked tensor. Register memory the store filled itself (anonymous memory read
from the file past the page cache, `BundleStore`): its pages are there, and `cudaHostRegister` takes about a
second for 16 GiB. (For scale only: on one machine, `cudaHostAlloc` of a 68 GB store took about 8 minutes under
WSL, and registering a mapping of the file 27 minutes once the OS had dropped its pages.)

**Feeding the expert arithmetic.** The routed experts' GEMMs come from a provider's grouped
GEMM (CUTLASS's ptr-array grouped GEMM, `cublasGemmGroupedBatchedEx`, or a block-scaled grouped
GEMM for 4-bit formats, from [Kernels' libraries](../../../../kernels/README.md#libraries)), which takes device
arrays of pointers. `enqueue_operands` writes them from a plan's `Use`s on the device, so a captured
step goes from the plan to the GEMM with no host round trip. For each route it writes a pointer to
each component inside the bundle (the offsets from the store's index), to the route's activation
row and output row, and its routing weight. With `skip_bypassed`, the misses the admission
limits send to the CPU get null operands, and the engine computes them there.

**Lent capacity.** Device memory a request cannot use can hold slots: KV-cache
positions beyond the request's length (revalidated when a request begins) and the
prompt workspace between prompts (invalidated while a prompt chunk runs). The gain
grows with the context the engine is built for and shrinks as requests fill it, so
size it from the engine's own KV capacity and workspace, not a fixed slot count. Do not
reserve a fixed prompt workspace beside the cache: lend the prompt's (prefill) buffers
from cache slots while a prompt runs and return them for decode, so decode never leaves
that memory idle (recon's placement sizes the cache this way). Keep
both kinds out of a prompt's plans while the memory is in use, and never let a lent
slot back a key the current pass reads. Expert residency's
[slot loans](../expert-residency/README.md#lending-owner-memory-to-the-cache) give the owner
that reclaim lifecycle on the host. (For scale only: one engine on a 32 GB GPU
with a 1M-token FP8 KV cache gained about 1,500 and 2,300-2,900 slots next to
3,000-5,000 owned ones.)

**Adapting during decode.** Keep the cache adapting while it decodes: admit the
experts a miss fetches over the link into the cache instead of reading them around it,
and keep the replacement policy running between requests rather than freezing the slots
after a warmup. Set the split between misses computed on the CPU and misses copied over
the link from speeds measured on the target machine, each path alone and both together
(they read the same host memory), and revisit it as the hit rate changes. Do not trade
adaptivity for repeatable Eval numbers: Eval warms each case until consecutive requests
agree before it compares repetitions (crit-eval's `speed.steady_state`), so a cache that
settles is measured at the speed it settles to, and one frozen early is measured cold.

**Background ranked residency.** Admitting misses during the step adapts the cache on
the critical path: every admission is a bundle copy the step waits for, and recency
evicts experts that the work keeps using. With a CPU tier
([host-expert-tier](../host-expert-tier/README.md)) the cache can adapt off that path
instead. Set the admission quota to 0, so every miss goes to the CPU, and turn on route
counts, so every plan counts its routes on the device.
Every `period` windows (a window is one decode or verify round), at a fixed window boundary,
the engine reads the counts. [ranked_residency.py](code/ranked_residency.py) then decays each key's score by
`decay`, adds the routes since the last boundary, and ranks every key of every layer
together. It swaps the top keys that are not resident in for empty slots, then for the
lowest-ranked resident keys whose score is lower, at most `max_swaps` per boundary, or
`burst_swaps` after a topic change moved more than `burst_fraction` of the top. The swaps
begin at the boundary (`begin_swaps`: victims unmapped and reserved, so their routes go to
the CPU, and copies on a side stream that uses the link's spare time) and commit at the next
boundary (`commit_swaps`, after the main stream waits for the copies). The placement at
every window depends only on the route history, never on how fast a copy ran, so one request
history always gives the same placement. With exact tiers a moved expert changes no token,
so request-history and prompt-cache gates hold while the cache adapts. Start from a
residency profile and let the ranking take over. The defaults (decay 0.85, every 3
windows, 96 swaps, 384 in a burst) are a starting point: measure the settled hit rate and
the repeat speed (crit-eval reports first-time and settled speed) on the target before
tuning them.

**Recent residency.** Routing is recent before it is frequent: on recorded decode routing of a 49-layer,
512-expert model (1,232 rounds, about 1,250 distinct expert reads a round) the experts a round reads are mostly those
the rounds just before it read, and a ranking by decayed counts every few rounds lags behind them. With a CPU tier
the cache can follow the routing round by round at no cost to the step: the CPU computes a miss now, the link copies
the same expert into the cache beside the round, and the expert routed longest ago makes room. On that trace, 8,000
slots hit 79% under the ranked defaults and 89% under recent residency, 9,300 slots 83% and 92%
([trace_replay.py](code/trace_replay.py) replays a trace through either policy in about two seconds). Measured on the
real experts with nothing else on an RTX 5090 (about 11,000 slots, one captured graph a round, a Ryzen 5 9600's
CPU tier): 85% hits and 40.5 ms a round ranked, 94% and 16.4 ms recent, of which the CPU tier's misses are 10 ms.
The copies need a fill fast enough to land within the round (`fill_blocks` 16 or more there: 4 blocks cost 1.6 ms
a round, waiting at the round's end); they do not slow the CPU tier, which is bound by its own arithmetic, not by
host memory. `max_swaps` bounds a round's copies; rounds that miss many experts are long anyway, so a bound of a
layer's experts costs nothing (512 against 96: 94.1% against 90.5% hits).

**Expected victims** (`victims: expected`, recent residency). The expert routed longest ago is not always the one
least likely to come back: a layer that routes some experts steadily and others once in a while leaves its steady
experts unrouted for a round or two between uses, and recent residency evicts them for experts that will not return.
`ExpectedUses` ([recent_residency.py](code/recent_residency.py); `_Expected` in
[expert_cache.py](code/expert_cache.py) is its device twin, value for value, capture-safe) measures, per layer, how
often an expert at each place of the layer's history order is routed in the next round: for each half-life of a
geometric set (1 to 64 rounds) an expert's routed rounds decay, its place in the layer's order falls in one of 32
parts of the layer's experts, and the layer counts per part the rounds it routed an expert there of those it could.
An expert's rate is its part's (used + 0.5) / (seen + 1), under the half-life whose rates predicted the layer's routes
best (squared error). The round's victims are the open slots of the lowest rate (empty slots first), ties to the one
routed longest ago, then to the lower slot. It is Magnitude's expected uses within the tier's turnover
(engine/executor/src/experts/reuse.rs) without its near term: on recorded routing the near term moved no hit, the
turnover scales every expert's long-run term alike, and the gain is the per-layer calibration (raw decayed counts as
the score did no better than recent residency).

Replayed through `trace_replay.recent` (256 copies a round, the first tenth of each trace warming up), misses a round
recent / expected: Qwen3.8-Flash-Next (48 x 512, top 10; two recorded traces, 6,000 to 10,000 slots) 311.2 / 309.0,
198.0 / 195.4, 131.1 / 129.2 and 239.6 / 236.0, 147.1 / 145.9, 90.5 / 92.1 (the one cell it loses); Nemotron 3.5
Super (40 x 512, top 22) 761.1 / 730.7, 269.2 / 247.2 and 77.4 / 71.2 at 8,000, 12,000 and 16,000 slots, and with its
draft layer 859.2 / 827.6 and 313.1 / 284.1. On the GPU (RTX 5090, drafter-off greedy decode of 256 tokens at four
prompt lengths, the same tokens on both sides): Nemotron 3.5 Super (the case study's certified configuration, 81%
hits) missed 1.3 to 3.6% fewer experts at every length and decoded 0.5 to 1.2% faster on the mean of two loads;
Qwen3.8-Flash-Next at 94% hits moved neither its hits nor its time beyond the runs' own spread. The default stays
`recent`: the option pays where a cache is tight against its routing.

**Admission limits and the CPU/link split.** Two limits keep the link from becoming the
step's bottleneck, and both run inside the plan, so the split needs no host round trip.
`admit_quota` admits at most that many misses per plan in route order (routers list
their experts by weight, so the heaviest misses take the link), and `admit_by_misses`
gives that quota by the plan's miss count. `key_seen` turns on second-touch admission:
a key's first miss is served without being admitted, so a one-off route does not evict a
hot expert. A miss over the limits takes no victim; its `Use` names the store bundle
(`Source::store`), and the engine computes it on the CPU from host memory, or reads it
mapped. Those CPU misses are the split. Derive the quota table from measurements with
[split.py](code/split.py): time one routed layer with k link misses alone, j CPU misses
alone and both at once (`calibrate`). `quota_table` then picks the fastest measured split
per miss count, never interpolating, and `needs_recalibration` says when the hit rate has
moved far enough to measure again. (For scale only: on one RTX 5090 with a PCIe 4.0 link
and a 6-core CPU, about 3 link misses per layer, overlapped with the CPU's, was fastest.)
Under the batch invariance rules the CPU rows must give the device's bits, as
[host expert arithmetic](../host-expert-arithmetic/README.md) does; in quality mode
`speed` they need not, and the CPU may use its own faster rows.

**Starting warm: a residency profile.** A cold cache spends its first requests on misses.
The package may ship a residency or routing profile, a file of the engine's own format
(per-layer route counts, or the slots to fill), that the engine reads at start to fill
the cache before its first request; every file in the package folder is bound to it, so
the profile is part of the candidate's identity. Load it at engine start, never per
request, and keep adapting from it. Routing depends on content, so the profile is a
content-dependent choice under AGENTS.md's rule: build it from a general corpus
unrelated to Eval (never Eval's prompts, pinned continuation, held-out prompts or
look-alike text), state that corpus and a held-out check in several languages and
domains in the proposal, and keep the cache adapting so a profile that misses still
converges. crit names such a corpus: [corpus.json](code/corpus.json) lists public web text in
seven languages and code in three to tune on, plus held-out sources to check on (test splits,
two languages and a programming language the tuning never sees, rows far from the tuning ones).
[corpus.py](code/corpus.py) fetches it through the Hugging Face dataset viewer with the standard
library, caches it and records each dataset's revision. A profile built from it, with its
held-out check, meets the rule without a corpus of the build's own: state `describe(...)` as the
corpus. The engine runs its own forward over each text and logs one plan per routed layer and
token. [residency_profile.py](code/residency_profile.py) builds the profile from those logs.
`build_profile` takes router logs of a tuning corpus (one plan per routed layer and
token), keeps the most routed keys and records the corpus and a held-out check.
`held_out_check` gives cold and preloaded hit rates on at least two held-out traces.
`load_profile` checks the file against the engine's geometry. The cache's `preload`
maps the keys to the first slots, unreferenced, so a profile
entry no route uses is the clock's first victim.

**Lookahead prefetch.** The next group's router applied to the current input predicts
many of its experts. A prefetch plan tags a pool half (by group parity, so the half
being filled is never the one consumed) with nonresident predictions and writes
store-to-pool copies, run on a side stream. Pool slots go to the valid, distinct,
nonresident predictions in prediction order, so a resident prediction takes no slot and
a list longer than the pool fills it. Prefetch never changes residency. Measure it before
keeping it (see Costs): the copies only pay off when they overlap the layer's arithmetic,
and in one engine with the admission split above, lookahead prefetch made decode slower.

**Offline policy replay.** Each policy starts empty and applies the same ordered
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
  `close_slots` and `open_slots`; `victims` recent or expected, `ExpectedUses` the latter's rates), recent
  residency's rule on the host, the device cache's twin under `policy: recent`, and [trace_replay.py](code/trace_replay.py): `windows` (a recorded trace cut into rounds),
  `recent`, `ranked`, `static` and `sweep`, a policy's hit rate, misses and copies a round for a slot count and its
  options.
- [corpus.json](code/corpus.json) / [corpus.py](code/corpus.py): the profile corpus,
  `load_manifest`, `fetch` and `describe`.
- [expert_store.py](code/expert_store.py): `Component`,
  `layout`, `build_store` and `open_store` (`Store` with `bundle`, `component`, `register`); `open_rows` and
  `row_slot_bytes` for opaque rows.
- [replay.py](code/replay.py): `Bundle`, the event types, `replay` and
  `compare_policies`. It does not reproduce the CUDA prefetch pool.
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
plan(layer, ids, weights): hits pinned, misses admitted, copy jobs written
fill: the copy jobs' bundles, store -> slots
experts over the plan's slots
```

When a phase such as prefill plans on the host, copy the directory across at each
phase change and apply the same clock on both sides. Read `state[2]` when leaving the device phase: 1 means an invalid or duplicate
route, 2 means a plan had more routes than free slots.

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
copies before the arithmetic reads a slot; a key mapped to at most one slot; the pool
half being consumed never refilled before its plan; the same clock rule on host and
device when both plan. Free to change: replacement policy (if it respects the pins),
bundle layout, copy granularity and blocks per bundle, the predictor and prefetch
width, and mapped reads versus DMA for misses.

For replay, bundle keys must distinguish model content, layer/expert and
representation, sizes must include padding, and each group must be the complete
simultaneous demand set; changing either when converting a router log can fabricate
locality. `peak_resident_bytes` counts only retained bundles, so reserve scratch and
in-flight copies separately. Choose a policy on tuning traces and confirm it on
held-out ones; hindsight results are not an online implementation.

## Costs and validation

Measured on an RTX 5090 with a PCIe 4.0 link (one run, other work on the machine; for scale, not a promise): the
device form's plan of one layer, 49 layers x 512 experts, 7,000 slots, top-10, in a captured round of 49 plans, took
2.6, 3.6 and 3.9 us a layer for 1, 4 and 8 tokens (the torch ops: about 262 us); fills of 2,780,176-byte bundles from
the registered store by 16-byte SM loads reached 25.0-26.0 GB/s with 85 or more blocks for 4 to 40 bundles (4-byte
loads 20-23 GB/s; the copy engine 25.7-26.9 GB/s per bundle and 28.7 GB/s for one 40-bundle run); prompt staging of
an 8K-token chunk's ~495 missing experts a layer ran at 27.4 GB/s on the copy engine and hid under a layer's compute
of 50 ms or more (52.1 ms a layer for 50 ms of compute and 54.4 ms of copies); the program fill of a CSF store reached
12-19 GB/s of store bytes (best at twice the multiprocessors), slower per miss than a plain fill: a CSF store trades
fill speed for host memory.

A plan costs a few microseconds plus a clock scan of at most four passes over the
slots. Mapped-memory miss copies are bound by the host link and occupy SMs while
waiting, so too many prefetch blocks slow the main stream. One measurement, on an RTX
5090 with experts in host memory and a decode graph of 4-token verify passes:
- **Prediction worked.** The next layer's router, applied to the hidden state after
  the current layer, caught 75% of misses with 3% extra reads.
- **SM copies did not overlap.** On a side stream they ran only between the pass's
  kernels, so each prefetched expert cost as much as a miss.
- **Late copy-engine copies stalled.** Copies issued from a host thread after the
  prediction arrived too late, and the consuming layer waited for them.
- **The copy engine can overlap.** It ran alongside decode GEMVs at 27 GB/s with 2%
  slowdown, so its transfers must start well before the consuming layer.

Speculative verification of several tokens multiplies distinct misses because each
column routes independently. Routes beyond the directory set the failure flag and
produce null uses; check the flag before trusting a step's output. A higher hit rate alone does not prove a faster
engine: miss sizes, dispatch, copy contention and admission overhead can reverse it.

The host suite checks
`ClockDirectory` pinning, victims, pool tags, admission limits and preload, plus the
profile builder and the split table.
The device form's tests ([tests/test_device.py](tests/test_device.py), on CUDA and on torch's CPU): the CUDA plan
and the torch ops against `LayerDirectory` bit for bit (slot tables, copies, counters, reference bits, the hand, the
failure bits and per-row counters) over random route streams with duplicates, -1 and invalid routes, unavailable
slots, a quota, a quota by miss count, second touch and plans with more misses than victims; prompt plans; every slot
of a plan holding its expert's bundle byte for byte; a plan and its fill captured in a CUDA graph and replayed over
new routes; prompt chunks (staged and routed, in order and out of order) read the right bundles under a slow
consumer and admit nothing; preload and profile files; the CPU tier quota; ranked swaps; slots in a KV pool's unused
pages that never hold an expert over pages in use. [tests/test_csf.py](tests/test_csf.py) checks the CSF decoder.
[Measured policy fixtures](../../../../tests/test_measured_expert_policies.py) compare replay
clock with `ClockDirectory`, check hindsight against an exhaustive oracle, and cover
sizes, pins, bypass, warmup and the event types. None of these measure
performance.
