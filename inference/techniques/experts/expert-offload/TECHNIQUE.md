# Serving a mixture of experts whose experts do not fit the GPU

Keep the experts routed most recently in GPU memory, every expert in host memory (or on disk), and serve each miss by
whichever is quicker on the machine: a copy over the link, or the CPU computing it.

## The problem

A mixture of experts reads only the experts its router picks, a few percent of the weights a token. When all experts
together are larger than the GPU, placing whole layers in host memory wastes this: a layer on the CPU is slow for every
token, though most tokens want experts that were wanted a moment ago. Prompts are the opposite case. A chunk of a
hundred tokens or more routes to nearly every expert of a layer, so a cache does not help it, and every chunk pays for
moving nearly the whole model over the link.

## When it helps

- The routed experts plus the rest of the model and its KV cache exceed the GPU's memory.
- Routing repeats: the same experts are picked again within a few tokens. Record a trace and replay it to see.
- Decode serves one or a few sequences, so a step routes a small share of the experts.

## When it does not

- The experts fit. Keep them on the GPU and run [grouped experts](../grouped-experts/TECHNIQUE.md) on them.
- The model is dense: it reads every weight for every token, so
  [place whole layers](../../memory/dense-layer-offload/TECHNIQUE.md).
- Many sequences decode at once. Together they route to most of a layer's experts, and the hit rate falls.

## How it works

**Where the experts live.** Decide once at load, from free memory: on the GPU if they fit beside the model's own pools;
in host memory if that holds them; otherwise in a file. Each expert is one contiguous block of bytes, so it moves as a
unit.

**The cache.** GPU memory left over by the model holds as many experts as fit. For each layer and step, the engine looks
up the routed experts and gets, for each, its place in the cache or a miss. A miss is copied into the place of the
expert routed longest ago. This choice depends on the routing history alone, never on how fast a copy ran, so the same
requests always give the same placement. The lookup, the choice of victims and the copies all run
[on the GPU](../../../../kernels/techniques/experts/expert-directory/TECHNIQUE.md), so a step never waits for the host
to read back the routes.

**Who serves a miss.** There are two ways, and the choice is measured at load:

- *The link*: copy the expert into the cache before the layer reads it.
- *The CPU*: compute the missed expert's rows from host memory while the GPU computes the hits, and copy the expert into
  the cache beside the step, so it is a hit from the next step on. The
  [handoff runs inside the GPU's stream](../../../../kernels/techniques/experts/cpu-routes/TECHNIQUE.md). The CPU has to
  compute in [the GPU's bits](../host-expert-arithmetic/TECHNIQUE.md); otherwise the output depends on cache state.

The reference takes the CPU only where it costs under four fifths of the link's time.

**Prompts.** Do not admit a prompt's experts to the cache. Stage each layer's missing experts through a ring of cache
places, copying the next layer's while the current one computes. Then change the loop order: run *every chunk* of the
prompt through one layer before going on to the next. Each layer's experts then cross the link once for the prompt
rather than once a chunk.

**Memory.** The cache should take every byte the GPU does not need, and give some back when the KV cache grows. More
cache is worth more than any other setting here.

**Disk.** When host memory does not hold every expert, use it as a second cache in front of the file. Keep each expert
in one place only: a miss swaps the expert going up with the one evicted, so the two caches add up.

## Port it to your engine

The engine supplies:

- the router's expert ids and weights for each layer, and the experts' tensors at load;
- a grouped expert kernel that takes a table from expert to place in a store;
- a figure for the memory its KV cache and work buffers still need;
- for prompts, a loop that can run all chunks through a layer before the next layer.

Preserve:

- the order in which a token's expert outputs are summed (the router's), whoever computed each one;
- a residency rule that reads the routing history only;
- a completed copy before any read of its place;
- prompt chunks that leave the cache's contents alone.

Start with the link alone: cache, recency rule, ring and layer-by-layer prompts. Add the CPU only if its measured time
for a miss beats the link's.

Reference:

- [decide.py](code/decide.py): where experts live, cache size and who serves misses, as plain functions of sizes and
  times.
- [device_cache.py](code/device_cache.py): the cache's rule on the host, small enough to port;
  [device_directory.py](code/device_directory.py) is the same rule in tensor operations.
- [recent_residency.py](code/recent_residency.py) and [ranked_residency.py](code/ranked_residency.py): two residency
  rules.
- [expert_store.py](code/expert_store.py), [file_store.py](code/file_store.py), [file_tier.cpp](code/file_tier.cpp):
  host memory and the file behind it.
- [host_tier.cpp](code/host_tier.cpp): the CPU's worker side.
- [trace_replay.py](code/trace_replay.py): replays a routing trace at several cache sizes without a model.
- Tests: [test_cache.py](tests/test_cache.py) (the rule, plan for plan),
  [test_residency_profile.py](tests/test_residency_profile.py), [test_device.py](tests/test_device.py) (misses give the
  all-on-GPU bits).

## What was measured

All on one RTX 5090 and a Ryzen 5 9600 under WSL2, with Qwen3.8-Flash-Next in NVFP4 (49 expert layers of 512 experts,
2.78 MB each, 68 GB in host memory) unless a line names another model.

The expert layers alone, 1,232 recorded decode steps, about 11,000 cache places:

| Rule | Hits | A step |
| --- | --- | --- |
| Ranked by decayed route counts, every 3 steps, 96 swaps | 85.4% | 40.5 ms |
| Most recent, at most 96 copies a step | 90.5% | 22.1 ms |
| Most recent, at most 256 | 93.6% | 17.0 ms |
| Most recent, at most 512 | 94.1% | 16.4 ms |

In a whole engine, sampled decode went from 36.6 tok/s (ranked, 8,070 places) to 53.5 (most recent, 7,250 places, with
KV pools that back only the pages in use).

Prompts of 16,384 tokens:

| Model | Layer by layer | Chunk by chunk |
| --- | --- | --- |
| Qwen3.8-Flash-Next | 2,131 tok/s | 555 tok/s |
| Gemma 4 26B (46 GB of BF16 experts) | 4,727 tok/s | 1,050 tok/s |

- **Link or CPU:** a miss cost its layer 121 us over the link and 145 us on the CPU, and decode agreed (12.3 against
  13.3 ms a step). On this machine the link wins.
- **Cache size:** on the recorded routes 7,200 places missed 144 experts a step, 8,200 missed 115 and 10,000 missed 79.
- **Disk**, greedy, second pass over eight short prompts: 40.7 ms a step with 4 GiB of host memory in front of the file,
  24.4 with 12, 18.3 with 24 and 16.8 with 43. A model larger than host memory was not measured.

## Sources

- [MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache](https://arxiv.org/abs/2401.14361):
  keeping a mixture's experts outside the GPU behind a cache.
- [Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models](https://arxiv.org/abs/2402.07033):
  computing missed experts on the CPU instead of copying their weights.
- crit's own work: the recency rule with bounded copies, prompts layer by layer, and the choice between link and CPU by
  measurement.
