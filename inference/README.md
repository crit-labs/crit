# crit Inference

Inference holds crit's reusable inference techniques. Each entry explains a
mechanism, supplies actual code and states what an engine must preserve when it
adapts that code. Entries are techniques, not compute kernels: the GEMMs, attention,
normalization and scan kernels an engine runs come from crit's kernel templates in
[Kernels](../kernels/README.md) (built for the engine's device and tuned by `crit kernels sweep`), from
libraries such as cuBLASLt, CUTLASS, FlashInfer and flash-linear-attention, or the
engine writes them. A library plugin that needs a kernel no provider has loads one of
crit's kernels declared in its plugin.json and keeps a torch fallback, and mechanism code that runs on the device (a cache directory, a
mailbox, a round's accept, a CPU SIMD codec) stays in its technique
([kernels and plugins](../docs/PLUGINS.md#kernels-and-plugins)). Agents copy, specialize,
combine or fuse entries; the engine owns that design, and an engine may write every plugin
itself instead of taking an entry.

Use [Core](core/README.md) for lifecycle, requests and resources,
[Kernels](../kernels/README.md) to find and integrate kernels (external links never
substitute for code an entry claims to supply), and [Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md)
to measure the engine; NLL, perplexity and KL code is in
[Eval measurements](https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md). [crit serve](../docs/SERVING.md)
never selects an Inference technique. Engines can adapt artifact-loading while preserving content identity, byte ownership and drain-before-release.

## Find the useful entry

Start from the problem: [the technique library](../docs/TECHNIQUES.md) lists the inference techniques and the kernels by
what you see in an engine, and `crit techniques search` answers in plain words. Each entry has two texts:

- **`TECHNIQUE.md`** explains the technique for any engine: the problem, when it helps and when it does not, how it
  works, how to port it, what was measured, and its sources.
- **`README.md`** is its use in crit: the code's interface, the engine plugin and its options, and the tests.

An engine for a new model starts from the [model template](../models/core/model-template/README.md), the core that every
model plugin extends, or from a finished one of [models/cache](../models/cache/README.md).

Each entry has a Python host reference; the entries that fill a slot also serve on a device as plugins, and some add
C++ or CUDA mechanism code. Each entry states its tested scope and missing native or engine work. Host tests establish
tested semantics, not an integration or a speedup. Before adapting, name the
engine gap, check overlap with existing code and define the comparison that would
justify the cost; the answer may be no new code.

```text
crit inference list
crit inference search "exact fallback" --json
crit inference show expert-offload
crit inference check
```

## Read and adapt an entry

Each technique has a `TECHNIQUE.md` (its page, for any engine), a `README.md` (its use in crit), an `entry.json` (its
facts), a `code/` folder and, when it fills an engine slot, the plugin files; a labelled hook
does not prove its backend exists. In `entry.json`,
`agent_guidance.use_when`/`avoid_when` guide selection, `provides`/`engine_supplies`
split responsibility and `preserve`/`adapt` separate invariants from choices.

`category` must be one of the values below; `crit inference check` enforces it and
`crit inference list` groups by it. A new category needs a change to `CATEGORIES`
in [inference.py](../cli/crit/inference.py) and to this table.

| Category | Entries about |
| --- | --- |
| `attention` | KV state, attention kernels and KV storage formats |
| `projections` | Weight formats, projection GEMM/GEMV and fused row epilogues |
| `experts` | Expert residency, caching, dispatch, contributions and file-backed fetch |
| `speculation` | Speculative rounds and drafts |
| `recurrence` | Recurrent layers' updates, their state and its recovery |
| `norms` | Norms, activations and residual-stream arithmetic between the projections |
| `sampling` | Token sampling and constrained output |
| `memory` | Artifact loading, import checks, host/device memory, tables on disk and serialized state |

**Operations of a technique: `operations.json`.** crit's kernels live in [Kernels](../kernels/README.md), and techniques
keep no lists of them ([kernels and plugins](../docs/PLUGINS.md#kernels-and-plugins)). A technique whose operations run on the device
states each one's contract in `operations.json` beside its README: per operation (`id`, `what`), the technique's CPU
reference to check a kernel against (`reference`: a file of the technique and its symbol), how to check it on the
target before trusting it (`verify`, tolerance included) and, where the contract promises one, what must stay
bit-equal (`invariance`). `crit inference show ID` prints them and `crit inference check` validates the file (and
refuses kernel lists, provider names, kernel source paths and a leftover `kernels.json`). The kernels themselves come
from crit's kernel templates (`kernels/techniques/<family>/<id>/`) and the libraries in [Kernels' libraries](../kernels/README.md#libraries);
a technique's plugin declares crit's kernels it loads in its plugin.json. Run each candidate against the reference on the target GPU and
checkpoint, keep the fastest that passes, and drop one that fails. A technique with no device arithmetic of its own
(bookkeeping, scheduling, host formulas) has none.

**Plugins.** An entry that fills an engine slot is a plugin of the same id
([crit plugins](../docs/PLUGINS.md#the-library)): `plugin.json`, `plugin.py` and
`tests/` beside its README put its own code behind the slot's interface, imported
through the manifest's `sources` (`"code"`), with tests against the slot's base plugin
or the technique's exact reference. Its variants are options, and parts that only work
together are one fused plugin. The techniques are grouped by category
(`techniques/CATEGORY/ID`, as kernels' and models'), and the plain plugin of each slot
sits in its category beside them (chain-verifier, device-placement, expert-tensors,
experts-reference, greedy-head-drafter, memory-table-rows, projections-dense,
sequential-recurrence, softmax-attention, topk-router, torch-norms). Together they are
crit's library: `crit plugins list` shows them, `crit inference show ID` lists a
technique's plugin and the plugins built on its code, and `crit plugins add
ENGINE/plugins ID...` copies plugins and the code they import into an engine, which then
puts its own device code behind the same interface and keeps the tests. One entry
only lends its code to plugins (checkpoint-storage), and three are no plugin, because a model plugin or Core calls them rather than plugs them into a slot:
artifact-loading, model-import-audit and device-speculative-round.
dense-layer-offload is the placement slot's layer planner.

What Core does for every engine has no entry here, since no engine chooses it: the scheduling of requests and of
prompt steps (Core's [runtime](core/src/runtime/README.md), with request priority, mixed batches and step
publication, and the prompt-step budgets of `crit_plugins.steps`), the host's handoffs that run device-decided host
work inside a captured graph ([crit_plugins.host](core/python/crit_plugins/host/README.md)), what host memory the
OS can back (`crit_plugins.host.memory`), measured choices recorded once and replayed (`crit_plugins.decisions`) and
the captured prompt chunks, which run the smallest captured bucket that holds a chunk (`crit_plugins.prompt_graphs`).
These were entries of their own (session-scheduling, concurrent-request-execution, host-work-mailbox,
host-memory-admission, recorded-selection) before Core took them over.

Read the mechanism (units, identities, arithmetic, state transitions) before
porting; the Python object model is a reference, not a required interface. To
compose entries, agree on their shared facts: representation, byte extents,
generation, ownership, completion, visibility and reduction order. A native
adaptation may change placement, layout or batching but must keep sources alive
and ready before reading.

## Writing a technique

A new technique is accepted with its page and its facts filled in. A kernel needs the same two files.

**The page, `TECHNIQUE.md`.** It starts with a title and one paragraph on what the technique does, then has these
headings in this order: The problem, When it helps, When it does not, How it works, Port it to your engine, What was
measured, Sources. Someone who has never heard of crit must be able to port the technique from it: it uses no word that
only crit defines, names the reference code and tests to copy, and gives every number its GPU, model and conditions.
Where nothing was measured, it says so.

**The facts, `entry.json`.** Both kinds fill in `summary`, `agent_guidance` (`use_when`, `avoid_when`, `provides`,
`engine_supplies`, `preserve`, `adapt`), `requires`, `validation`, `symptoms` and `sources`. `symptoms` names what a
user sees, from the list in [techniques.py](../cli/crit/techniques.py). `sources` lists the papers and projects the
technique comes from, each opened and checked; what crit worked out itself goes in `own_work`. After a change to the
facts or to a page's title, write the index again:

```text
python tests/test_technique_library.py --write
```

**The `README.md`** keeps the use in crit and links the page, with nothing written twice. An Inference README holds
exactly one fenced `python` block, runnable from `code/` with Python 3.11+ and the standard library. The host suite
runs these blocks and checks both files:

```text
python -B -m unittest discover -s tests -p "test_techniq*.py" -v
crit inference check
```

A technique that fills an engine slot is a plugin too: `plugin.json`, `plugin.py` and
`tests/` beside its README, a host reference built on its `code/` and tested against
the slot's base plugin or the technique's exact reference ([crit
plugins](../docs/PLUGINS.md#the-library)). One that fills no slot lends its code to a
plugin's `sources` or is a service an engine is built on (`ENGINE_SERVICES` in
[cli/crit/plugins.py](../cli/crit/plugins.py)); `tests/test_plugin_library.py` holds
every entry to one of the three and runs every plugin's tests:

```text
crit plugins test
crit plugins test --only ID
```

Host fixtures live under `tests/`. Engine construction follows the
[optimization workflow](../docs/BUILDING_ENGINES.md).

## Build the native code

Inference's C++ and CUDA code and its fixtures build with their own
[CMakeLists.txt](CMakeLists.txt), using Core only through the public SDK
(`crit::core`). By default it builds Core from this checkout:

```sh
cmake -S inference -B build/inference -DCMAKE_BUILD_TYPE=Release
cmake --build build/inference --config Release
ctest --test-dir build/inference -C Release --output-on-failure
```

`-DCRIT_INFERENCE_INSTALLED_CORE=ON` uses an installed Core SDK from
`CMAKE_PREFIX_PATH`. `-DCRIT_INFERENCE_CUDA=ON` adds the CUDA kernels and fixtures
(CUDA Toolkit 13.1+ and a device). The [plugin engine walkthrough](starters/plugin-engine/README.md)
is the smallest engine package Core's loader runs.
