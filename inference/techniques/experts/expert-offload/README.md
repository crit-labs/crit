# Offload routed experts

One plugin in the experts slot serves routed experts wherever they fit. The model plugin calls it exactly as it calls
experts that fit; the plugin decides where every expert lives, who computes each route and how prompt chunks run, sizes
itself on the device's free memory while the engine serves, and says what it decided.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## When to use it

Use it whenever the routed experts might not fit beside the model's weights and its KV cache at the required context:
recon's placement scenario `sparse_device_host` (experts in host memory) or `sparse_device_host_disk` (not even that).
It also serves experts that do fit (the device tier), so an engine need not know which case it is in.
Experts gated by GELU (Gemma 4's) are served as SwiGLU ones are: the model plugin calls `activate("gelu_tanh")`
before `open()` (the fact `experts:activations`), the device rows take the gate in the grouped-experts kernel, and
every miss goes over the link, since the CPU tier computes SiLU-gated NVFP4 and INT4 experts.

## How it works

The model plugin makes three calls, and a fourth where it has memory to lend:

```text
experts = parts["experts"]                           # expert-offload; expert_source: expert-tensors
experts.begin(layers, experts_per_layer, "nvfp4", hidden, inter, device_bytes=kv_and_state_bytes)
for layer, expert in every_expert:                   # skipped when experts.complete (a store file reopened)
    experts.load(layer, expert, gate_up, down, "nvfp4")
experts.open()                                       # after the model's own pools (else the first forward() opens)
out = experts.forward(layer, x, ids, weights, rows=batch.rows_t, prompt=is_prompt_chunk)
```

`layers` counts every layer whose experts load, a draft layer's included. Nothing else is the model's to call: Core
tells the plugin of every step it ends (`end_step`: `crit_plugins.device.STEP_FRAMES`), frames every step with the
device's memory and tells that memory when the load is over, and captured
rounds find the plugin in its slot (its `start_round` and `count_round` run inside the round).

**The decision tree.**

| Question | Answer | Decided |
| --- | --- | --- |
| Where do the experts live? | `device` when they fit beside `device_bytes` and `reserve_mib`; `ram` when host memory holds them beside `ram_headroom_mib` and the lookup tables the model holds in host memory off the device (not those read from their files) (`begin(host_bytes)`, which the models core counts); else `disk` | `begin()`, from the device's free memory and the host's available memory |
| How big is the device cache? | Every byte the device has free while the engine serves (below) | `open()`, then Core's step frames |
| Who computes a decode miss? | `cpu` where it builds: [the CPU tier](#the-cpu-tier) computes every miss in the device's bits beside the device, while the link copies the missed expert into the cache beside the round; `link`: every miss copied into a cache slot before its layer reads it | `open()`: the CPU path needs nvfp4 W4A4 or int4 experts, the native tier and the in-stream join built here, and a mapped store |
| Which experts stay? | Those routed last (`policy: recent`): a missed expert serves from the next round, in the slot of the expert routed longest ago | every decode round |
| Which arithmetic? | Wherever the CPU computes misses, the device's decode rows take the CPU's integer order, so who computes an expert never changes a token; with misses over the link every row is grouped-experts' own arithmetic ([below](#arithmetic)) | the miss path, `prompt_arithmetic` |
| Prompt chunks | The layer's non-resident experts staged through the cache's ring by the copy engine, one layer ahead; nothing admitted. A short chunk borrows as many ring slots as it has routes. A staged layer serves every chunk that reads it, across steps (below) | every `forward(prompt=True)` |
| Who serves a short prompt chunk's misses? | The link or the CPU tier, whichever `open()` measured the sooner; the CPU tier only where prompt rows keep its order ([below](#short-prompt-chunks)) | every short `forward(prompt=True)` |
| What does the cache give back? | An elastic cache is a giver of the device's ledger: a prompt step's room, and the pages a KV pool backs as a sequence grows, come out of its coldest slots, down to its ring and, without a CPU tier, a layer's experts (over the link a miss needs a slot). A cache that keeps its size gives nothing back, so at `open()` it leaves the model's elastic pools the bytes they have reserved and not backed (`reasons.pools`) | the ledger's `need()` |
| Where do weight-only layers live? | In the cache with the rest, their misses over the link ([below](#weight-only-layers-beside-w4a4-ones)) | `open()` |

### Arithmetic

A prompt chunk that stages its experts never sends a route to the CPU. With misses over the link every row is
[grouped-experts](../grouped-experts/README.md)' tensor arithmetic. In quality mode `speed` it is the experts' own
tensor cores where the kernel has them on this GPU, as grouped-experts' `arithmetic: auto` chooses them (the facts'
`decode_arithmetic` says which):

- `fp4` for W4A4 NVFP4 experts and `fp8` for FP8 ones;
- `tensor` on 16-bit activations for NVFP4 experts without input scales: their checkpoint was not calibrated for
  4-bit ones;
- FP4 prompt calls in the items grouped-experts' `prompt_items: auto` would choose (the facts' `prompt_items`);
- FP4 and FP8 prompt rows with their routes in BF16 until they are summed, where the engine asks them `row-exact` or
  less.

With `prompt_arithmetic: tensor` prompt chunks run on tensor cores also beside a CPU tier, which `auto` chooses where
the engine asks `repeatable` or `row-exact` prompt rows. `fp4-row` is `tensor` with the prompt rows of experts without
input scales on the FP4 tensor cores, each route at a scale of its own (`row-exact`): about 1.6 times the prompt rate,
and activations no calibration fitted. It took both weight-only models it was judged on past the speed budget, so try it
as a change of its own and judge its quality.

### Short prompt chunks

A chunk of fewer routes than a layer has experts copies its routed misses into the ring. Where the CPU tier computes
decode misses and prompt rows keep its order (`prompt_arithmetic` declared), it sends them to the CPU tier instead when
they cost less there than their experts over the link: under four fifths, as for decode misses, by the two times
`open()` measured (`miss_times_us`). Then nothing is copied and no ring is borrowed, and the bits are the same.

### Weight-only layers beside W4A4 ones

An NVFP4 checkpoint may store some layers' experts weight-only (W4A16: no input scales; a draft layer's) beside W4A4
ones. The CPU tier computes W4A4 experts only, so where it serves the other layers' misses those layers are the cache's
**link layers** under the recent policy: they live in the cache with the rest, each miss is admitted in its own plan
from a reserve of the round's victims and copied over the link before the layer reads it, and their rows are the
kernel's tensor arithmetic (the bits they had held whole). `reasons.link_layers` names them and the reserve.

- **The reserve** is what one decode round routes in a layer, `begin(decode_rows=, top=)`: a model's requests at once
  times every row a captured round runs through the layer, times its top k (a layer's experts where the model does not
  say). A tight cache so keeps its prompt ring: FP4-Local Qwen3.8-Flash-Next's 512-expert draft layer takes 240 slots
  beside a ring's 512, where held whole it took 512 and left too few for the ring.
- **The order of the plans:** a captured round plans the draft layer first (the drafter before the verify). A step
  decoding eagerly plans the decoder's layers first, whose hits and CPU-tier copies may take the round's every victim,
  so there a link layer's plan starts a round of its own.
- **Otherwise** they stay whole on the device, outside the cache and the tier, under the ranked policy, and are cached
  as the others where every miss goes over the link (misses `link`, a file tier, a store with compressed scales).

### Prompts: a layer's experts once a span

`stages_prompts()` tells the model plugin that prompt chunks stage so. A model plugin that then runs every chunk of a
span through one layer before the next (model-template's passes) calls `forward(layer, ..., prompt=True)` once a chunk
for the same layer, and the cache serves the later calls from what the first staged: each layer's experts cross the link
once for the span, the next layer's staged under the current one.

Such a span takes several of Core's steps. While a prompt goes on (`end_step(prompts_open=True)`) the ring stays
borrowed with the layer staged in it, decode rows of other requests plan beside it, and the next step stages only what
their plans pushed out of the cache. The ring goes back when no prompt is in flight, or when the request that held it is
cancelled.

Measured through model-template: [the page](TECHNIQUE.md#what-was-measured) and
[the serving contracts](../../../../models/core/model-template/README.md#the-serving-contracts).

The measured times of the link and the CPU tier size the plan and change no bit, so a package's decisions record keeps
them (keyed by the device, the bundle size and the tier's shape) and a later start reads them instead of measuring. On a
machine whose link and CPU tier read host memory at about the same rate, a short chunk's two ways cost the same and the
link keeps it; the CPU's way is for a slower link.

### The cache's memory

Under WDDM (Windows, WSL) an allocation past the device's memory is not refused: it moves to system memory and
everything that reads it slows down. So the cache never takes memory it was not shown to be free:

- `open()` leaves `reserve_mib` free for what the model still makes (graphs, workspaces, its first prompts).
- The cache is a giver of the device's memory (`crit_plugins.memory`): it gives back its coldest slots when asked
  (`release`) and grows into free memory when told (`regrow`). Once the engine's warm requests ran, Core tells that
  memory the load is over (`serve()`) and the cache grows into every free byte the device does not keep. Its slots live
  in an elastic range (address space for every expert, backed as it grows), so a resize moves no slot and breaks no
  captured round.
- What stays free is the device's to say ([the device's memory](../../../core/python/crit_plugins/memory.py)): the run's
  VRAM headroom (`vram_headroom_bytes`) and the step arena, the most a step took while the engine loaded. The cache
  gives back only where something is needed outside the arena (a KV pool backing pages for a longer context, a kept
  prompt's room), and grows back once the device is quiet. `telemetry()`'s `elastic` section repeats what the device
  keeps (`headroom_bytes`, `arena_bytes`).
- With attention-state's `elastic` option a KV pool backs only the pages sequences hold and asks the device's givers
  before it grows, with no call from the model plugin; a recurrence plugin's `elastic` option does the same for
  recurrent states (on Qwen3.8-Flash-Next 0.14 GiB instead of 1.0 for a pool of 8 sequences: about 300 more cache slots
  and 6% fewer misses).
- Where the pool cannot be elastic, the model can lend it: `pool = kv_cache.pool(...,
  spare=experts.spare_bytes(pool_bytes))` and `experts.open(lend=pool)` put the cache's own slots in the pool's spare
  bytes and its further slots in the pages no sequence holds, taken back before KV lands there. Such a cache keeps
  its size.

### The cache

[code/expert_cache.py](code/expert_cache.py)'s `ExpertCache` is one tensor of slots on the device and a directory
beside it. For each routed layer of a decode round `plan(layer, ids)` writes the layer's slot table: a slot, -1 for an
expert not routed, -2 for one the CPU tier computes. Crit's kernel
[expert-directory](../../../../kernels/techniques/experts/expert-directory/README.md) plans in one launch and fills in
another, with no host synchronization and no allocation, so a captured round replays both. Where the kernel does not
build, torch ops plan by the same rule. [code/device_cache.py](code/device_cache.py) is that rule on the host, and the
tests hold the device to it plan for plan.

| Residency | Rule |
| --- | --- |
| `recent` | A miss goes to the CPU tier and is copied beside the round into the slot of the expert routed longest ago; it serves from the next round. A round lists its victims once, at its start |
| `recent` with `victims: expected` | The victims are the experts least likely to be routed again: each layer measures how often an expert at each place of its history order is routed in the next round |
| `ranked` | Every `swap_period` rounds the decayed route counts of all layers are ranked, and the top experts not resident are swapped in |
| clock | Without a CPU tier: every miss is copied before its layer reads it, into the next slot the clock finds unused |

A model that knows a decode layer's routes before the work in front of the layer (one that routes on rows of before the
layer's mixer) hands them over at once: `route_ahead(layer, ids, rows=...)`, then `forward` with the same ids
(`experts:ahead`). The layer is planned at that call and its misses cross the link on a stream beside the mixer, where
`forward` alone would wait for them. The plans are the same in the same order, and so are the bits. It does nothing
where no copy is waited for: experts on the device, or misses the CPU tier computes.

A placement depends on the route history alone, never on how fast a copy ran, so the same requests give the same bits.

A profile (`profile`) fills the cache at the start. Build it from general text, never from Eval's prompts:
[code/corpus.py](code/corpus.py) fetches the public corpus [corpus.json](code/corpus.json) names, and
[code/residency_profile.py](code/residency_profile.py) builds a profile from a routing log and checks it on held-out
text.

### The CPU tier

[code/host_tier.cpp](code/host_tier.cpp) computes a layer's missed experts on the host's worker pool (Core's
[`crit_plugins.host`](../../../core/python/crit_plugins/host/README.md)), in
[host-expert-arithmetic](../host-expert-arithmetic/README.md#integer-block-rows)'s integer order and from the bundles
where they lie in the store. The device posts a layer's routes, their tokens and those tokens' rows into a handoff
inside the stream (crit's kernel [cpu-routes](../../../../kernels/techniques/experts/cpu-routes/README.md)); the CPU
answers with one unweighted row a route; and the device sums a token's rows in its own route order. So a token's bits
never depend on who computed which expert, on the pool's size or on the CPU's instruction set. A layer has one post and
one join. One without misses pays about 5 us for both.

### The store

**Between loads.** The store holds every expert as a bundle, in host memory the device and the CPU tier read in place
(expert-tensors' `BundleStore`) or, in the disk tier, in a file.
Building it reads every routed expert from the checkpoint and packs it: minutes for tens of
gigabytes. A store file is built once and reopened (`complete`: the model skips its expert loads).

- `store_dir` names its folder. Without one the plugin uses the host's plugin cache (`CRIT_PLUGIN_CACHE`, which crit run
  sets to `.plugin-cache` in the run's folder; `crit run stop` removes it). Point it at another folder to share stores
  between runs, or at nothing for no cache.
- In the plugin cache a file is keyed by the checkpoint, the layout and the code of the package's plugins, so candidates
  whose model plugins differ each reopen their own.
- A new file is written only on a local disk and where the machine's cache ledger (`crit_plugins.prepared.File`) makes
  room: every run's kept stores together stay under `CRIT_PLUGIN_CACHE_GIB` (default 100) and the disk keeps
  `CRIT_DISK_FLOOR_GIB` (default 50) free, the least recently opened stores of any run removed first. Where it cannot,
  the store is built in host memory and `reasons.store` says why.

**Between engines.** The ram tier's store stays in host memory for the next engine built for the model in the same
process (Core's `LoadContext.keep`): crit serve's model pool keeps it while the model is loaded, and crit eval's process
for its next engine. It is keyed as the cache file is, the next engine skips its loads, its bytes count as free host
memory when that engine chooses its tier, and an engine whose experts go to another tier closes it first.

**The disk tier keeps each expert once.** What host memory has free (`host_tier_mib`, by default all of it beside
`ram_headroom_mib`) is a host tier between the file and the device cache. The cache hands an expert it evicts back to
it, and an expert that goes up into a slot leaves it, so the two add up: a 16 GB card and 24 GB of free host memory keep
40 GB of experts off the file. A prompt's ring slots are no residence: an expert read for them stays in the host tier.
`telemetry()`'s `file_store` counts the tier's hits, the file's reads and what went either way.

**A disk miss is an exchange inside the round.** The plan's copies are posted from the device's stream to the host
([file_exchange.py](code/file_exchange.py), over Core's handoff), which answers with a row of host memory that holds
each expert, after reading the file where no row does ([file_tier.cpp](code/file_tier.cpp): direct reads in pieces, a
layer's misses all at once). The device then swaps slot and row: the missed expert goes up, the evicted one comes down.
So decode rounds are captured in this tier too. It needs a host tier that holds at least one layer's experts; with less,
or where the native part does not build, misses are read on the host between steps and `round_problems()` says why.

Measured with Qwen3.8-Flash-Next (24,576 experts of 2.8 MB, about 8,500 of them in the cache of an RTX 5090) with the
host tier held to a budget, the file on a Crucial P510, greedy without a drafter, eight short prompts of 32 tokens, the
same tokens at every budget. The second pass repeats the prompts, so more of its experts are in host memory:

| Host tier | First pass | Experts a step from the file | Second pass | Experts a step from the file |
| --- | --- | --- | --- | --- |
| 4 GiB | 47.4 ms a step | 51.9 | 40.7 ms a step | 43.9 |
| 12 GiB | 40.1 ms | 36.8 | 24.4 ms | 14.7 |
| 24 GiB | 32.5 ms | 22.2 | 18.3 ms | 4.0 |
| 43 GiB | 27.1 ms | 12.5 | 16.8 ms | 1.8 |

It is not measured on a model larger than host memory.

**The ram tier can hold its hottest experts once (`pinned`).** In the ram tier host memory holds every expert and the
device holds the resident ones a second time. `pinned` gives a share of the cache's slots at `open()` to a core that
never leaves: the experts the `profile` file ranks hottest are read once from the store file straight into slots no
plan, shrink, preload or prompt ring takes, and the store maps a filler over their pages, so host memory never holds
them. Every reply keeps its bits. The core comes from `profile` alone, never from `profile_save`: it is a bet on what
every workload routes, so make the profile from general text.

A core costs hits where the workload routes differently from the profile, and `crit plugins offload --trace T --profile
P` replays that before an engine is loaded. On Qwen3.8-Flash-Next (about 8,660 slots, a profile of general text, chat
prompts) a core of half the slots (10.3 GiB the store does not hold) hits 89.3% where the plain rule hits 90.7%, and
decodes 0.7% slower. It pays on a host short of memory: on a PC whose 84 GB Linux VM leaves Windows 10 GB, the engine
without a core pushed Windows into its page file while it loaded, and its first reply ran at 22 tok/s, against 64 with
the core. The plugin cannot see such a host from inside the VM, so `pinned` is off by default.

### What it says

`facts()["expert_offload"]` names the tier, the miss path, the slots, the policy and the reason for each decision, and
`prompts`: whether prompt chunks stage their layers' experts, the link's rate as measured at `open()` (`link_us` a
bundle, `link_gib_s`) and a sweep, the bytes and seconds of bringing every expert the cache does not hold to the device
once (`sweep_bytes`, `sweep_seconds`): what a long chunk run through every layer pays, and a span run layer by layer
pays once for all its chunks. `telemetry()["expert_offload"]` carries the cache's and the CPU tier's counters, the
elastic cache's size and what prompt chunks took, who holds the device's memory (`device`: the cache, the model's
weights, pools and workspaces in torch's allocator, what is free), and `diagnosis`, one line: the hit rate over the
slots, where the misses went, those shares, and the next lever when the hit rate is low.

### Layers stored in several formats (format `mixed`)

A checkpoint may keep some layers' experts wider than the rest (NVFP4 in most layers, MXFP8 in the last few).
`begin(..., "mixed", ..., formats={layer: format})` takes each layer's format, `load()` each expert in its layer's, and
every layer's rows run as they would in an engine whose every layer is stored so (`formats.Mixed` in
[code/formats.py](code/formats.py)). `facts()` lists the layers of each format (`formats`).

- On the device each layer's experts take their own bytes.
- Off it every miss goes over the link: the CPU tier computes one format. A wider bundle takes whole rows of the
  narrowest's, and the cache's slots are of a few sizes as a GGUF's are, where the wider layers are enough for slots of
  their own. Where they are few beside a small cache, every slot is the widest layer's, and the cache then holds fewer
  experts than its bytes would.
- Experts narrower than a multiple of 128 are not widened with zeros for the FP4 tensor cores here, as those of a
  checkpoint in NVFP4 alone are on the device.

### Experts a GGUF checkpoint stores (format `gguf`)

A GGUF file quantizes each layer's expert stacks in a block format of its own, so `begin(..., "gguf", ...,
formats={layer: (gate_up, down)})` takes each layer's formats and a bundle is an expert's stored rows as the file has
them: its gate and up rows, then at the next 64-byte boundary its down rows
([code/gguf_experts.py](code/gguf_experts.py)). Bundles are cached, staged and streamed over the link as any other.

- **The slot** is the smallest layer bundle past which the wider layers hold at most a sixteenth of the experts' bytes.
  In host memory and in the store file a narrower layer's bundles take their own bytes, and a miss or a staged layer
  brings those alone over the link. Where every miss goes over the link the device's slots are of a few sizes too
  ([code/slot_sizes.py](code/slot_sizes.py), `reasons.slot_sizes`): each layer's experts take slots of the smallest
  kind that holds them, as many kinds as leave each one the slots a decode plan may ask for (a layer's experts) when
  the cache has given half its memory back. Beside the CPU tier, on the disk tier and in slots lent by a KV pool every
  slot is the largest. Hy4.1-flash Q3_K_S (eight sizes, 2.3 to 3.8 MB) on an RTX 5090: 7,113 experts in the 20.4 GiB
  that held 5,828, 83 % of decode reads hit where 76 % did, 27.8 tok/s where it was 25.9, and 61 GB of store
  where the file took 79. A wider layer's is stored in pieces of a slot and kept whole on the device,
  outside the cache (`reasons.outsized`).
- **The arithmetic** is crit's kernel gguf-rows', read where the rows lie in the cache's slots: decode rows on its
  gathered gemv, a prompt chunk's routes grouped by slot on its matmul, which has the same bits, so a prompt row has its
  decode row's bits.
- **The CPU tier** computes GGUF misses in torch on the host in gguf-rows' declared order (`GgufCpuTier`), with the bits
  the route has in a slot. It is not native, so a round with it is not captured (`round_problems` says so). `misses:
  auto` takes it only where the cache is too small for link misses: it is not timed, and the link serves the others.
- The model plugin hands GGUF experts as stored only to an experts plugin that provides `experts:gguf`, as this one
  does.

### Its parts, and where a new one goes

Expert offloading is one of crit's [first-class systems](../../../../docs/SYSTEMS.md#expert-offload): an engine that needs
something it cannot do gets a part here, never a cache, a store or a CPU tier beside it.

| Part | Interface | There now |
| --- | --- | --- |
| Where bundles are kept | `Store` in [expert_store.py](code/expert_store.py) | `BundleStore` in host memory, `FileStore` ([file_store.py](code/file_store.py)) on disk; `exchange()` serves a store the device cannot read in place |
| What the cache keeps | `Residency` in [device_residency.py](code/device_residency.py), by name in `POLICIES` | `clock`, `recent`, `ranked`, each with its host twin |
| How experts are stored | `formats.stored()` in [formats.py](code/formats.py) | a checkpoint's tensors, in one format or a format a layer, a GGUF's rows |
| Who computes a miss | `DeviceDispatch` in [device_dispatch.py](code/device_dispatch.py) | the native CPU tier, the GGUF one in torch |

[pricing.py](code/pricing.py) measures what a miss costs, [decide.py](code/decide.py) chooses from it and
[store_files.py](code/store_files.py) says where a store file is kept and what names it.

### The decisions as functions

The decisions are plain functions of sizes and measured times ([code/decide.py](code/decide.py)), so they run without
a device:

```python
from decide import GIB, cache_slots, choose_misses, choose_tier

# 65.8 GB of routed experts, a 32 GB device with 6 GiB of the model's pools still to come, 80 GiB of host memory free.
experts, free, pools, host = 65_800_000_000, 30 * GIB, 6 * GIB, 80 * GIB
assert choose_tier(experts, free, pools, host, margin=3 * GIB, ram_headroom=2 * GIB) == "ram"
assert choose_tier(experts, free, pools, 48 * GIB, margin=3 * GIB, ram_headroom=2 * GIB) == "disk"
assert choose_tier(20 * GIB, free, pools, host, margin=3 * GIB, ram_headroom=2 * GIB) == "device"
assert cache_slots(24 * GIB, 3 * GIB, 2_780_176) == 8109    # every free byte past the margin, a scratch slot beside

# Who serves a miss: the CPU tier only where it takes under four fifths of the link's time.
assert choose_misses("nvfp4", True, measured={"cpu": 464.0, "link": 102.0}) == "link"
assert choose_misses("nvfp4", True, measured={"cpu": 60.0, "link": 102.0}) == "cpu"
assert choose_misses("bf16", True) == "link"                # a format the CPU tier does not compute
assert choose_misses("gguf", True) == "link"                # a tier in torch, taken only where it is asked for
```

## Tuning

Nothing needs setting. To see what a setting is worth before changing an engine:

1. Serve with `record_routes: 250000` and `trace_path: routes.json`, and send a few requests of the kind the engine
   will serve (a general corpus, never Eval's prompts): `crit run ... record-routes --candidate ID --corpus FILE`
   does both on a run's candidate.
2. `crit plugins offload --model M --device-file DEVICE --context TOKENS --trace routes.json --out offload.json`
   replays the trace through the cache's residency at several sizes and copy budgets (two seconds each) and writes
   the options; put `offload.json` in the package and set `settings: offload.json`.
3. [code/bench.py](code/bench.py) runs the plugin alone on the engine's store file and the trace, a captured graph a
   round as an engine's rounds run it: `python bench.py --model M --store experts.bin --trace routes.json
   --variant 'fill_blocks=8' --variant 'swaps=128'` prints, for the options and each
   variant, the round's time, the CPU tier's share and time per missed expert, the hit rate, and the misses and
   copies a round. A setting is judged in two minutes, without an engine build or an Eval. `--hold-gib G` holds
   device memory beside the plugin, as an engine's weights and pools do, and `--model-us U` puts U microseconds of
   device work after every layer's experts, as a model's own layers do: with both set to an engine's numbers the
   bench's round is that engine's (Qwen3.8-Flash-Next: 10.5 GiB and 450 us give 50 ms a round, the engine's 40 to
   56). The emulated work is a kernel that only waits: the bench judges what a setting costs the experts and the
   CPU tier, not what device work running beside a model's own kernels costs those kernels (copies launched after
   a layer's CPU work won 3% here and lost 20% in the engine, where they ran beside the model's kernels instead of
   while the device waited for the CPU).

**The cache is what the model leaves.** More slots are worth more than any setting here. On Qwen3.8-Flash-Next's
recorded routing, 7,200 slots miss 144 experts a round, 8,200 miss 115, 9,100 miss 94 and 10,000 miss 79: each GiB given
to the cache is 390 slots and about 7% fewer misses. What gave it memory there, from 18.9 to 21.8 GiB (8,408 slots):

| Change | Gives the cache |
| --- | --- |
| The token table read from the host (the embeddings slot's `open()` with the table's tensor): the same bits, and a round's lookup of 4 rows costs 80 us either way | 1.1 GiB |
| Elastic recurrent states, for an engine with more state slots than one request uses | 0.9 GiB |
| A VRAM headroom of 0.25 GiB instead of 1 GiB | 0.7 GiB |
| The round driver's `share_pool`: one memory pool for every captured round | 0.2 GiB |

Weights held as they are stored, instead of a BF16 output head, count the same way. `telemetry()`'s `device` and the
diagnosis give the shares: the three plugins that hold most beside the cache and the three largest tensors by shape,
from Core's census of the device (the engine's `"memory"` telemetry has all of it).

| Option | Default | Meaning |
| --- | --- | --- |
| `tier` | `auto` | Pin `device`, `ram` or `disk` |
| `host_tier_mib` | -1 | The disk tier's host tier: -1 takes the host memory free beside `ram_headroom_mib`, 0 none (the page cache holds what was read) |
| `misses` | `auto` | Pin `cpu` or `link`. `auto` measures both at load and takes the CPU tier only where it needs under four fifths of the link's time ([below](#how-misses-auto-decides)) |
| `keep_routes` | 0 | N keeps each token's first N routes and leaves the rest out: an approximation, judged by Eval's drift budget in quality mode `speed` ([below](#keep_routes-a-changed-model)) |
| `policy` | `recent` | The cache's residency beside the CPU tier: `recent`, or `ranked` (decayed route counts ranked every `swap_period` rounds) |
| `victims` | `recent` | The slots a round's misses take under the recent policy: `recent`, those whose expert was routed longest ago; `expected`, those whose expert is least likely to be routed again, by each layer's measured rate at the expert's place in its history order ([the cache](#the-cache)). Nemotron 3.5 Super at 81% hits: 1.3 to 3.6% fewer misses and the same greedy replies 0.5 to 1.2% faster; Qwen3.8-Flash-Next at 94%: no change |
| `swaps` | 512 | The most misses a round copies in (ranked: the most experts one boundary swaps in) |
| `swap_period`, `side_swaps` | 3, on | Ranked policy: the rounds between swap boundaries, and a boundary's copies on a side stream beside the round |
| `fill_blocks` | 32 | Thread blocks of the copies' fill kernel: too few and a round waits for its copies |
| `prompt_arithmetic` | `auto` | `tensor`: prompt chunks on tensor cores; `fp4-row`: `tensor`, with 4-bit activations for the prompt rows of experts without input scales; `declared`: the decode rows' order. `auto` is `tensor` where the engine asks `repeatable` or `row-exact` prompt rows, else `declared` ([exactness](../../../../docs/PLUGINS.md#exactness)) |
| `reserve_mib` | 3072 | Device memory left free at `open()`, until the warm requests ran |
| `elastic` | on | The cache grows and shrinks with the device's free memory; off, it keeps its size from `open()` |
| `store_dir`, `store_path` | empty | Where the bundle store file is kept, or an existing complete store. With neither, the store goes to the host's plugin cache where there is one, else it is built in host memory at every load |
| `profile`, `profile_save` | empty | A routing profile the cache starts from, and where the plugin writes the routing it counted |
| `pinned` | 0 | The ram tier's pinned core: this share (up to 0.9) of the cache's slots at `open()` holds the experts `profile` ranks hottest for good, and host memory does not hold them. For a host short of memory; needs `misses: cpu`, the recent policy, a profile and a store file |
| `settings` | empty | A tuned settings file in the package |
| `record_routes`, `trace_path` | 0, empty | Record the decode routes for `--trace` and the bench |
| `workers`, `pin` | -1, on | The CPU tier's threads |
| `max_tokens`, `round_rows` | 64, 64 | The most tokens a decode call posts the CPU at once, and the rows of a captured round the cache counts reads and hits for |

### A drafter beside the cache

Every verified draft brings expert misses of its own, and the drafter's weights take memory the cache would hold
experts in. So the model template's rounds choose between their widest draft and none by their own times
([draft widths](../../../../docs/PLUGINS.md#captured-rounds), `width_policy: auto`), each tried on served text: the times
calibrated at load are of held rows, which take the same token every time, so without drafts their experts are all in
the cache. Hy4.1-flash (Q3_K_S, 61 GB of experts
over an RTX 5090's link, three 600-token prompts of 160 sampled tokens each, twice) decoded at 19.2 tok/s with seven
drafts in every round, 25.4 where the rounds choose, and 27.8 without its drafter, whose 1,400 slots held experts
instead. Where the telemetry's `drafts.rounds_by_width` has nearly every round at width 0, build the engine without the
drafter.

### How `misses: auto` decides

`open()` has the host price what a missed expert adds to a decode layer either way
([`crit_plugins.host`](../../../core/python/crit_plugins/host/README.md)'s `price`; one to four seconds, once: a package keeps the answer). It captures
this plugin's own decode rounds over two small caches, one for each kind of engine, one token through up to 16 layers,
and times them in turns on the device's stream (`telemetry()`'s `miss_times_us`, the rounds' own prices in
`miss_trials_us`). Both are a layer's share of a round that misses one expert in every layer, over the round of an engine
without the CPU tier that misses none.

- **`link`:** the plan, the copy and the rows in the device's own arithmetic.
- **`cpu`:** the plan, the post, the join and the read, the layer's other rows in the declared order, and the copy
  beside the round. `compute` is one more missed expert of the layer, `handoff` the rest, which a layer pays once.

The CPU tier takes the misses where `cpu` is under four fifths of `link`. The link's rate (`link_us`), which sizes a
prompt's plan, is timed apart, before the CPU tier exists: a store just opened pays an expert's first use several times
over, and an idle device brings its link up to speed only after a fraction of a second under load.

The choice changes the device rows' arithmetic, since beside the CPU tier every device row runs the declared order. So
it is a [measured decision](../../../../docs/PLUGINS.md#measured-decisions): a package whose record holds it (`crit
plugins decisions`) takes the same path in every process (`miss_times_from`: `recorded`), and without one each load
measures.

Qwen3.8-Flash-Next (`keep_routes` 7) on an RTX 5090 and a Ryzen 5 9600 under WSL chooses the link ([the
times](TECHNIQUE.md#what-was-measured); 12 prompts of 26 to 3,584 tokens, greedy, no drafter, a warm cache): the CPU
reads an expert from the same host memory the copy beside it reads, so there it saves little of the copy's time.

### `keep_routes`: a changed model

N keeps each token's first N routes of the router's order and leaves the rest out, not renormalized: fewer expert rows
and fewer misses for a changed model. What a row computes is the same whatever the cache holds, so replies stay
repeatable and independent of the rows beside them, which a skip of only the missed experts would not be.

Measured on Qwen3.8-Flash-Next (10 routes a token) on an RTX 5090:

| Routes kept | Misses a round (8,408 slots, replayed) | Decode, against all routes | Most likely token kept | Mean total variation, top 20 |
| --- | --- | --- | --- | --- |
| 10 | 143 | | | |
| 9 | 119 | 16% faster | 95.2% | 0.039 |
| 8 | 98 | 22% faster | 95.1% | 0.045 |
| 7 | 80 | | | |

Speed and drift come from the cache in 8,662 slots, six greedy replies of 256 tokens and 1,536 positions of the
all-routes replies scored again. Every greedy reply leaves the all-routes reply within its first 80 tokens, where a
second all-routes run repeats the first bit for bit.

## Costs and validation

On the page's machine and model, the plugin alone (bench.py). Of the page's round times the CPU tier takes:

| Residency | Misses and copies a round | The CPU tier |
| --- | --- | --- |
| `ranked`, every 3 rounds, 96 swaps | 183, 34 | 26.3 ms |
| `recent`, `swaps` 96 | 119, 61 | 15.2 ms |
| `recent`, `swaps` 256 | 80, 72 | 10.8 ms |
| `recent`, `swaps` 512 | 74, 74 | 10.2 ms |

`fill_blocks` 4, 16, 32, 64: 18.6, 17.0, 16.7 and 16.8 ms a round; the CPU tier took 133 to 137 us a missed expert
whatever the fill's rate (host memory reads 49 GB/s here, the tier and the copies together use about half).

In an engine (fresh prompts of 320 tokens, sampled, after a 6,316-token prompt), where the
model's weights and pools leave the cache less:

| Engine | Cache slots, hits | tok/s sampled |
| --- | --- | --- |
| `ranked`, in the KV pool's spare bytes and idle pages | 8,070, 74% | 36.6 |
| `recent`, an elastic cache beside whole KV pools | 6,050, 82% | 39.5 |
| `recent`, in the KV pool's spare bytes and idle pages | 8,166, 87% | 45.8 |
| `recent`, an elastic cache beside elastic KV pools, nothing lent | 7,250, 87% | 53.5 |

A round of the last engine takes 40 to 56 ms: the CPU tier's misses 11 to 36 ms (110 to 150 us a missed expert),
the experts' device rows about 6 ms, and the rest is the model's own device work. A 35-token prompt's first token
takes 0.5 to 0.6 s there, most of it its missed experts staged through the ring. With a headroom of 1 GiB its least free
device memory at a prompt step's peak was 1,137 MiB over the 6,316-token prompt and the ten prompts after it; with 0.25
GiB the device has 330 to 430 MiB free between requests.

GGUF experts, on Unsloth's UD-IQ1_M Qwen3.8-Flash-Next (48 expert layers of 512, 34.8 GB stored) through model-template
with every option at its default, the same machine, 131,072 tokens of context: the ram tier, every miss over the link
(the CPU tier takes 83 ms an expert in torch, the link 54 us), a slot of 1.51 MB with two layers kept whole on the
device (1.88 GiB), a store of 38.7 GB and an elastic cache of 13,589 to 15,863 slots (22.3 GiB).

| Prompt tokens | Prefill, layer by layer |
| --- | --- |
| 1,024 | 210 tok/s |
| 4,096 | 835 tok/s |
| 16,384 | 1,377 tok/s |

Decode after a 2,000-token prompt ran at 63.7 tok/s sampled without a drafter, 95% of its expert reads hits, and a
cancel inside the 16,384-token prompt settled in 0.49 s. The first 24-token prompt took 1.80 s (every routed expert
staged into a cold cache), the same prompt again 0.39 s.

Host tests check the host form against the reference bit for bit, the decision tree on given sizes and what a prompt
step's memory follows. CUDA tests (`tests/test_device.py`) check that link misses give the all-device bits for decode
rows and prompt chunks, that CPU misses and the experts copied in beside the rounds give the declared all-device
bits, that the disk tier gives them too, with and without a host tier, and that recorded routes are the decode routes.
