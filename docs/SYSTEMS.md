# First-class systems

<!-- Written from cli/crit/systems.toml by `python tests/test_systems.py --write`; edit the list, not this page. -->

Each system here is the one way crit does its job: one owner, one interface, one place where new parts go in, and a
rule that fails when code goes around it ([tests/test_systems.py](../tests/test_systems.py)). Read this page before
changing crit.

1. **Use it.** Where a system covers what you touch, go through its interface.
2. **Extend it for everyone.** If it cannot do what you need, add that to the system itself, with its test and its
   entry in the same commit. Never add a second path beside it.
3. **Exceptions only shrink.** A new one, or a higher count on one that stands, needs the maintainer's yes.
4. **A system joins the list only when it is finished**: the old path deleted, and a planted bypass failing its rule.

Where nothing is listed yet a small fix is fine: name it in your report, it shows where the next system is needed.
The list is [cli/crit/systems.toml](../cli/crit/systems.toml). `crit run serve --check` reads an engine's own plugins by
the same rules and reports what it finds ([serving check](RUN_RECORDS.md#serving-check)).

| System | Interface |
| --- | --- |
| [Plugin slots](#plugin-slots) | a plugin.json's `provides`, `needs` and `sources`, and `context.capability(slot)` |
| [Model support](#model-support) | a model plugin in models/cache: its layout.json over the model techniques, whose entry.json declares what each reads |
| [Core's rules](#core-rules) | `crit_plugins.exactness`, `crit_plugins.steps`, `crit_plugins.memory`, `crit_plugins.device` and `crit_plugins.rounds`, imported |
| [Shared math table](#shared-math) | `crit_plugins.primitives` |
| [Checkpoint description](#checkpoint) | `crit_core.model.open_model(path)` and `text_section(config)` |
| [Served-engine settings](#served-settings) | `crit_api.residency.host_environment`, and a command's `ServedEngine(variables=)` |
| [CPU host](#cpu-host) | `crit_plugins.host` (`context.host`) |
| [Run state](#run-state) | `crit.run.state.RunState`, which reads the run's event log (`crit.run.events`: `publish`, `append`, `read`, `standing`, `sealed`) |
| [Graph capture](#graph-capture) | `crit_plugins.graphs`, used through the round driver, the prompt graphs or `crit_plugins.captures.Captures` |
| [Device memory](#device-memory) | `crit_plugins.memory.of(device)` (an engine's: `context.memory`): `free`, `torch`, `release`, `mark` and `peak`, its elastic, paged and growing ranges, `scratch`, `give` |
| [Step program](#step-program) | `crit_plugins.program`: a block makes its calls through `ctx.run` and `ctx.beside`, and the program joins them (`crit_plugins.joins`); `crit_plugins.beside` for copies that go on beside the rounds |
| [Kernels](#kernel-templates) | `crit_plugins.kernels.load_kernel(ID, folder=...)` |
| [Recorded timings](#recorded-timings) | `crit_plugins.decisions.settle`; its measurement by `crit_plugins.host.current().price`, a prompt step's by `crit_plugins.steps` |
| [Load reads and prepared weights](#load-reads) | `context.reads.take(path, offset, size)` for a checkpoint's bytes (`crit_plugins.files.read_into` into memory of a plugin's own); `context.prepared` for tensors a load makes, `crit_plugins.prepared.File` for a file of a plugin's own layout |
| [Matrix paths and exactness](#matrix-paths) | `crit_plugins.arithmetic`: a matrix's `Path`s with `compute` and `levels`; `kept(decode, prompt)` for rows no matrix's paths describe |
| [Expert offloading](#expert-offload) | the `experts` slot filled by expert-offload: `begin(...)`, `load(...)` per expert, `open(...)` after the model's own pools, `forward(...)` per routed layer; its options and its `reasons` say what it chose |
| [Engine description](#engine-description) | `crit_core.spec`: `engine_spec(package, model)`, `option(package, configuration, name)`; before a package exists, `crit.spec`: `library_spec(model)`, `max_context(...)`, `placement(...)` |

<a id="plugin-slots"></a>

## Plugin slots

- **Owns:** what an engine is made of: each job a slot that one plugin fills, a plugin reaching another only through its slot or a declared source
- **Interface:** a plugin.json's `provides`, `needs` and `sources`, and `context.capability(slot)`
- **New parts go in:** a plugin of its own folder; a new slot in `crit_plugins.manifest`
- **Counts as a bypass:** importing another plugin's code by its path, or Core naming a plugin of the library
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that imports code by its path
  - [inference/core/python/crit_plugins/assemble.py](../inference/core/python/crit_plugins/assemble.py): the loader refuses a selection with an unfilled, doubled or undeclared slot, and a model plugin that never called a computing slot
  - [tests/test_interface.py](../tests/test_interface.py): an engine whose plugins call Core as an earlier crit was called is refused before it loads, and the library's own are not
  - [tests/test_core_layering.py](../tests/test_core_layering.py): Core imports nothing above it and names no plugin of the library
  - [tests/test_plugins.py](../tests/test_plugins.py): the loader's refusals
- **Exceptions:**
  - `inference/techniques/experts/host-expert-arithmetic/code/implementation.py` (1): the standard-library reference of the row order, run as a script and never by an engine
  - `inference/techniques/memory/model-import-audit/code/implementation.py` (1): a script that finds the checkout's own Core where crit is not installed

<a id="model-support"></a>

## Model support

- **Owns:** everything one model family needs: its name, its tensors' spelling, its layout and the code only it uses
- **Interface:** a model plugin in models/cache: its layout.json over the model techniques, whose entry.json declares what each reads
- **New parts go in:** models/cache/MODEL for a model, models/techniques/CATEGORY/ID for a mechanism a second model can use
- **Counts as a bypass:** shared code that names a model, asks which model it serves or spells one checkpoint's tensors
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that asks which model it serves
  - [tests/test_model_neutral.py](../tests/test_model_neutral.py): no shared file names a model or spells a checkpoint's tensors, and every model technique runs under two layouts
  - [tests/test_technique_reads.py](../tests/test_technique_reads.py): each model technique's entry.json declares exactly what its code reads
- **Exceptions:** none

<a id="core-rules"></a>

## Core's rules

- **Owns:** the values every part of crit must agree on: exactness levels and settings, quality modes, the cancel grace, memory headrooms and what fits, step settings, decode rows and draft widths
- **Interface:** `crit_plugins.exactness`, `crit_plugins.steps`, `crit_plugins.memory`, `crit_plugins.device` and `crit_plugins.rounds`, imported
- **New parts go in:** the one Core module that owns the value
- **Counts as a bypass:** a second definition of one, or a sum of its parts
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that defines exactness levels or quality modes; defines a default quality mode or exactness; defines the cancel grace; defines a memory headroom; adds up what a context needs; defaults the RAM headroom; sets the small engine's KV margin; defines a step setting; takes a KV page of its own; defines the decode rows; states a kernel's row limit; defines a draft width policy
  - [tests/test_core_ownership.py](../tests/test_core_ownership.py): each value Core owns is assigned and spelled out in its one module, and no engine's policy is module state
- **Exceptions:** none

<a id="shared-math"></a>

## Shared math table

- **Owns:** the formulas several tiers compute alike: a routed expert's activation and a recurrence's update rule, with their kernel ids
- **Interface:** `crit_plugins.primitives`
- **New parts go in:** an entry of `crit_plugins/primitives.json` and its formula on each tier, or the reason a tier has none
- **Counts as a bypass:** numbering or listing an activation or a rule in a plugin or a kernel
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that numbers an activation or an update rule
  - [tests/test_primitives.py](../tests/test_primitives.py): every tier computes exactly the table's entries, with its ids and its formulas
- **Exceptions:** none

<a id="checkpoint"></a>

## Checkpoint description

- **Owns:** what a checkpoint holds: its files, tensors, config, tokenizer and quantization, in every layout crit reads
- **Interface:** `crit_core.model.open_model(path)` and `text_section(config)`
- **New parts go in:** `crit_core.model`: a layout read there works for every command and plugin
- **Counts as a bypass:** opening or parsing a checkpoint's files with a rule of its own (what a write does is left out)
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that reads a checkpoint's weight files; reads a checkpoint's description files; reads a config's text section; reads a checkpoint's quantization
- **Exceptions:**
  - `cli/crit/fit.py` (2): fetches a repository's header files into a folder, which open_model then describes
  - `cli/crit/preflight/cut.py` (6): writes a cut's index, and its config's quantization with the layers renumbered
  - `cli/crit/run/recon.py` (4): digests the config file of a drafter, and reports the config's keys as they stand
  - `inference/core/python/crit_plugins/prepared.py` (1): reads the files it wrote itself, with Core's header reader
  - `inference/techniques/memory/model-import-audit/code/example.py` (1): calls the audit
  - `inference/techniques/memory/model-import-audit/code/implementation.py` (5): a strict audit of the files themselves
  - `models/core/model-template/code/checkpoint.py` (1): reads the tensors of the files the description names
  - `models/core/model-template/code/companion.py` (2): whether a folder is a draft model's at all
  - `models/core/model-template/code/fallback.py` (1): transformers reads the checkpoint's folder itself
  - `models/core/python/crit_models/testing/__init__.py` (2): writes a test checkpoint in another layout
  - `models/core/python/crit_models/testing/gguf_checkpoint.py` (5): writes a test checkpoint as a GGUF

<a id="served-settings"></a>

## Served-engine settings

- **Owns:** what a served engine's host process starts with: its captures, plugin cache, kept files and environment
- **Interface:** `crit_api.residency.host_environment`, and a command's `ServedEngine(variables=)`
- **New parts go in:** `crit_api.residency`
- **Counts as a bypass:** a command that spells a host variable, or sets its own environment for the host to inherit
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that spells a served engine's host variable; sets its own environment
- **Exceptions:**
  - `cli/crit/run/evaluation.py` (1): sets the allocator of Eval's reference, and puts it back before an engine's host starts

<a id="cpu-host"></a>

## CPU host

- **Owns:** the machine's cores: every thread of an engine, where it runs, the worker pool, the lanes and what CPU work costs
- **Interface:** `crit_plugins.host` (`context.host`)
- **New parts go in:** `crit_plugins/host`, Python and C++ alike
- **Counts as a bypass:** a plugin, a model plugin or a kernel that starts a thread, makes a pool, pins a core or sets a library's thread count
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that starts a thread; makes a pool; sets a library's thread count; pins or ranks a thread; starts a native thread; makes a worker pool of its own
  - [tests/test_host.py](../tests/test_host.py): the host's own promises: its plan, pool, lanes and prices
- **Exceptions:** none

<a id="run-state"></a>

## Run state

- **Owns:** where a run stands: its segment and phase, the state each candidate is in, what a command may do there and the next step
- **Interface:** `crit.run.state.RunState`, which reads the run's event log (`crit.run.events`: `publish`, `append`, `read`, `standing`, `sealed`)
- **New parts go in:** a row of `crit.run.events.CHANGES` for an event, of `crit.run.state.COMMANDS` for what a command asks
- **Counts as a bypass:** keeping a run's or a candidate's state in a file of its own, or reading the log or a seal without the module
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that keeps where a run stands in a file; opens the event log itself; asks for a candidate's seal itself
  - [tests/test_run_state.py](../tests/test_run_state.py): every command starts exactly in the states the table gives it, and every step named is one its command takes
  - [tests/test_run_events.py](../tests/test_run_events.py): the log is the one account of a run, and a writer that ended early is finished
- **Exceptions:** none

<a id="graph-capture"></a>

## Graph capture

- **Owns:** every captured CUDA graph: its stream, its memory, what may stay in it, the eager runs before it and its replay
- **Interface:** `crit_plugins.graphs`, used through the round driver, the prompt graphs or `crit_plugins.captures.Captures`
- **New parts go in:** a plugin's `captures:<slot>` fact for what a pass calls, `Captures` for a pass of another shape
- **Counts as a bypass:** making or replaying a graph of torch's or CUDA's own
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that captures a graph itself
  - [tests/test_graphs.py](../tests/test_graphs.py): what a capture may keep, what it runs first and what it puts back
- **Exceptions:**
  - `kernels/techniques/attention/paged-kv-attention/bench.py` (2): a kernel bench: it times one kernel's launches alone, outside any engine
  - `kernels/techniques/norms/fused-norms/bench.py` (2): a kernel bench: it times one kernel's launches alone, outside any engine
  - `kernels/techniques/norms/fused-norms/benchmarks/shapes.py` (2): a kernel bench: it times one kernel's launches alone, outside any engine
  - `kernels/techniques/norms/row-ops/bench.py` (2): a kernel bench: it times one kernel's launches alone, outside any engine

<a id="device-memory"></a>

## Device memory

- **Owns:** every byte of a device: what is free, what torch holds and nothing uses, what each plugin may take and who gives when it runs short
- **Interface:** `crit_plugins.memory.of(device)` (an engine's: `context.memory`): `free`, `torch`, `release`, `mark` and `peak`, its elastic, paged and growing ranges, `scratch`, `give`
- **New parts go in:** a plugin that holds memory it can hand back registers it with `memory.give`; a new kind of range is a class of `crit_plugins.memory`
- **Counts as a bypass:** clearing or reading torch's allocator, asking the driver what is free, or allocating from the driver
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that hands back torch's unused blocks itself; reads the device's memory itself; takes or caps device memory past torch's allocator
  - [tests/test_memory.py](../tests/test_memory.py): what counts as free, who gives first and what a step's arena holds
- **Exceptions:**
  - `inference/core/python/crit_plugins/audit.py` (3): `crit plugins memory` checks the ledger against torch's own counters, so it reads them itself; it runs beside no served request
  - `kernels/techniques/norms/fused-norms/benchmarks/shapes.py` (1): a kernel bench: it times one kernel's launches alone, outside any engine

<a id="step-program"></a>

## Step program

- **Owns:** which calls of a step share a launch, and what runs on a second stream beside the rest
- **Interface:** `crit_plugins.program`: a block makes its calls through `ctx.run` and `ctx.beside`, and the program joins them (`crit_plugins.joins`); `crit_plugins.beside` for copies that go on beside the rounds
- **New parts go in:** a rule of `crit_plugins.joins` for calls that may share a launch, an entry of `crit_plugins.calls` for a call it should know, a plugin's `fuses()` for a hook it takes
- **Counts as a bypass:** a model block that asks whether two calls join, or code that puts a step's work on a stream of its own
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that asks for a join itself; opens a second stream; puts a step's work on the branch stream itself
  - [tests/test_step_program.py](../tests/test_step_program.py): what joins, in what order, and the bits of the calls made apart
  - [tests/test_branches.py](../tests/test_branches.py): what runs beside the rest, and that both streams meet again
  - [tests/test_beside.py](../tests/test_beside.py): copies that outlive a step land where the next reader waits for them
- **Exceptions:**
  - `kernels/techniques/norms/fused-norms/benchmarks/shapes.py` (1): a kernel bench: it times one kernel's launches alone, outside any engine

<a id="kernel-templates"></a>

## Kernels

- **Owns:** every device kernel an engine launches: its source, its build, its tuning table and the tests of its bits
- **Interface:** `crit_plugins.kernels.load_kernel(ID, folder=...)`
- **New parts go in:** a folder of `kernels/techniques` started from a template (`crit kernels new`), with its bench and its tests ([kernels/README.md](../kernels/README.md))
- **Counts as a bypass:** a kernel written, compiled or launched inside a plugin or a model
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that holds a device kernel of its own
  - [tests/test_kernel_contracts.py](../tests/test_kernel_contracts.py): what each kernel template states of its inputs, outputs and bits
- **Exceptions:**
  - `inference/techniques/recurrence/recurrent-state-recovery/code/device_states.py` (2): it writes no kernel: it sets the tiles of the fla library's own Triton kernels, so Triton's tuner does not time them at load

<a id="recorded-timings"></a>

## Recorded timings

- **Owns:** every choice an engine makes by timing this machine, and the step sizes that follow from such timings: measured once, recorded, decided the same at the next start
- **Interface:** `crit_plugins.decisions.settle`; its measurement by `crit_plugins.host.current().price`, a prompt step's by `crit_plugins.steps`
- **New parts go in:** a `settle(plugin, name, key=, measure=, decide=)` call in the plugin that chooses
- **Counts as a bypass:** a clock read in a plugin to choose or size something, which two starts may then do differently
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that times work itself
  - [tests/test_decisions.py](../tests/test_decisions.py): a recorded choice is replayed, a cold or foreign one measured again
  - [tests/test_steps.py](../tests/test_steps.py): a prompt step's size from its calibration, and what may change it
- **Exceptions:**
  - `inference/techniques/experts/expert-offload/code/pricing.py` (4): the link's time, which `open()` settles as the decision `link`: a copy's wall time, host side included, which the stream's clock does not see
  - `inference/techniques/experts/expert-offload/code/bench.py` (9): a bench of a recorded trace, run by hand: no engine reads it
  - `inference/techniques/experts/expert-offload/code/gguf_experts.py` (2): a count for the telemetry: nothing is chosen by it
  - `inference/techniques/experts/expert-offload/code/host_tier.cpp` (6): counts for the telemetry: nothing is chosen by them
  - `inference/techniques/recurrence/recurrent-state-recovery/code/device_states.py` (5): `scan_rows` recommends a value for the `exact_rows` option, which a configuration states: no engine calls it
  - `models/core/model-template/code/model.py` (3): the three chunks `Steps.calibrated` times and settles as the decision `spans`, and the start of a step whose length Core bounds
  - `models/core/model-template/code/passes.py` (5): a prompt pass stops at the deadline Core gives the step: it cuts between whole chunks and layers, which keeps every bit

<a id="load-reads"></a>

## Load reads and prepared weights

- **Owns:** the bytes a load takes from files, in the order the next start reads them ahead; and what a load makes from a checkpoint and keeps for later starts: where it lies, what it was made from, the machine's room for it, and that a file is whole or not there
- **Interface:** `context.reads.take(path, offset, size)` for a checkpoint's bytes (`crit_plugins.files.read_into` into memory of a plugin's own); `context.prepared` for tensors a load makes, `crit_plugins.prepared.File` for a file of a plugin's own layout
- **New parts go in:** a `keep` and a `find` under a key that names everything the bytes depend on, or a `File` whose path does
- **Counts as a bypass:** a plugin that opens a file of weights itself, writes them to a file of its own, or enters one in the machine's ledger itself
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that enters files in the machine's ledger itself; writes a file of weights itself; opens a file of weights itself
- **Exceptions:**
  - `inference/techniques/memory/artifact-loading/code/implementation.py` (1): the technique itself: a file its caller names, read and checked against its digest
  - `inference/techniques/memory/checkpoint-storage/code/implementation.py` (1): the technique itself: files its caller stores in a folder of the caller's
  - `inference/techniques/memory/checkpoint-storage/code/raw_files.py` (3): the technique itself: files its caller stores in a folder of the caller's
  - `inference/techniques/memory/checkpoint-storage/code/bundle_example.py` (2): an example, which writes the toy file it reads
  - `inference/techniques/memory/model-import-audit/code/example.py` (1): an example, which writes the toy file it reads

<a id="matrix-paths"></a>

## Matrix paths and exactness

- **Owns:** what computes a row, by phase, and from that how exact the row is: the path a call takes, the rows a decode call may hold, the level each phase keeps
- **Interface:** `crit_plugins.arithmetic`: a matrix's `Path`s with `compute` and `levels`; `kept(decode, prompt)` for rows no matrix's paths describe
- **New parts go in:** a `Path` with its `Arithmetic` in the plugin that loads the matrix; an order in the kernel's `kernel.json`, which `kernels.order` reads
- **Counts as a bypass:** a plugin that writes down how exact its rows are: the level then says what someone believed, whatever computes them. `PluginTestCase` holds the levels to the bits the rows come out with
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that states a level by hand; states facts of its rows' bits by hand
  - [inference/core/python/crit_plugins/testing.py](../inference/core/python/crit_plugins/testing.py): `assertKeepsRows` and `assertPathsCompute` compare the bits of rows computed alone, together and as a prompt with the level said
  - [tests/test_arithmetic.py](../tests/test_arithmetic.py): the level that follows from what computes each phase
- **Exceptions:** none

<a id="expert-offload"></a>

## Expert offloading

- **Owns:** where a mixture of experts' routed experts live and who computes each route: the store, the device cache and what it keeps, the prompt ring, the CPU tier and its joins in the stream
- **Interface:** the `experts` slot filled by expert-offload: `begin(...)`, `load(...)` per expert, `open(...)` after the model's own pools, `forward(...)` per routed layer; its options and its `reasons` say what it chose
- **New parts go in:** a part of expert-offload behind the interface its kind has: a store (`expert_store.Store`), a rule for what the cache keeps (`device_residency.POLICIES`), a stored format (`formats.stored`)
- **Counts as a bypass:** a second cache, store or CPU tier for experts, in a model plugin or a plugin of its own, or a plugin that assembles one from expert-offload's modules
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that keeps experts in a cache, a store or a CPU tier of its own; takes expert-offload's parts apart; runs the kernels of the expert cache or of the CPU tier's joins itself
  - [inference/techniques/experts/expert-offload/tests/test_plugin.py](../inference/techniques/experts/expert-offload/tests/test_plugin.py): the tier, the store's place and key, the stores and the formats
  - [inference/techniques/experts/expert-offload/tests/test_cache.py](../inference/techniques/experts/expert-offload/tests/test_cache.py): the cache against its host twins under each residency
  - [inference/techniques/experts/expert-offload/tests/test_dispatch.py](../inference/techniques/experts/expert-offload/tests/test_dispatch.py): the device's and the CPU's rows of one call
  - [tests/test_offload.py](../tests/test_offload.py): a plan of a model larger than the device names expert-offload and its options
- **Exceptions:** none

<a id="engine-description"></a>

## Engine description

- **Owns:** what an engine is before it loads: its context, its KV bytes a token, its headrooms, precisions and every plugin option, each with where it came from
- **Interface:** `crit_core.spec`: `engine_spec(package, model)`, `option(package, configuration, name)`; before a package exists, `crit.spec`: `library_spec(model)`, `max_context(...)`, `placement(...)`
- **New parts go in:** a fact in the plugin's `resolve()`, which the spec carries and the loader holds the engine to
- **Counts as a bypass:** a command that works out one of these values itself: it then plans for another engine than the one that loads
- **Held by:**
  - [tests/test_systems.py](../tests/test_systems.py): code that sizes a model without the engine's description; reads a plugin option's default from its manifest
  - [tests/test_library_spec.py](../tests/test_library_spec.py): a run, its recon, the preflight's cut and an offload plan are sized by the one spec, and an option is the spec's
  - [inference/core/python/crit_core/engine.py](../inference/core/python/crit_core/engine.py): the loader refuses an engine whose facts differ from what its spec resolved
- **Exceptions:** none
