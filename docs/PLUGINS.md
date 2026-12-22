# crit plugins

Every crit engine is Core plus plugins, and nothing else. Core is what every model and every device share
(requests, sessions, admission, the concurrent step scheduler, stop rules, sampling control, chat templates, the
serving and Eval contracts); it knows no architecture and no hardware, so it is never an engine on its own. Each
part that depends on the model or the device is a plugin in a slot: the architecture in `model`, where tensors live
in `placement`, the matrix kernels in `projections`, the attention kernels in `attention`, the KV format in
`kv_cache`, the sampler in `sampler`, the drafter in `drafter`, and so on. Each plugin is a folder of the engine with
a manifest that says what it fills, needs, provides and runs on, and its own tests. Core's loader puts the plugins
together once, when the engine loads, so a plugin costs nothing per token: the model plugin calls the other plugins'
objects as it would call its own code, and CUDA graphs capture them like any other code.

That gives a build three things before Eval measures anything:

- **Each plugin is tested alone,** against a reference, by `crit plugins test`.
- **The selection is checked** when the engine loads: one plugin per slot, every need met, no conflict, one
  memory budget for all of them.
- **Each plugin's effect is measured on the one engine** by `crit run ... ablate`. The candidate is served with its
  plugins switched off one at a time and on one at a time, a short bench and [crit smoke](../smoke/README.md) run
  on each variant, and the report says which plugin pays, which slows the engine and which breaks it.

A plugin is the engine's own code. Plugins follow the engine's design: an engine can fuse two techniques into one
plugin that fills both slots, and it writes its own code in any slot. What it cannot do is run outside them: a
package is its plugins and the configuration that selects them, and crit serve, crit-eval and `crit run` run nothing
else ([the engine](#the-engine)).

crit's [Inference](../inference/README.md) is its [library of plugins](#the-library): every technique that fills a
slot is a plugin, tested against a reference, and every slot crit tests has a plain base plugin. An engine starts from
them. `crit plugins add` copies plugins into the engine with what they need, and the engine then replaces their
insides with its own device code while the same tests keep passing.

```sh
crit plugins list                                   # crit's library: its techniques and base plugins
crit plugins list --model MODEL --device cuda       # per slot, the library plugins that fit the checkpoint and the GPU
crit plugins add ENGINE/plugins token-sampling draft-trees
crit plugins add ENGINE/plugins token-sampling --update   # the library's current copy over the engine's
crit plugins list ENGINE/plugins
crit plugins check ENGINE/plugins --selection configuration.json
crit plugins test ENGINE/plugins
crit plugins variants ENGINE/plugins --selection configuration.json
crit plugins memory ENGINE --model MODEL            # what each device buffer really holds (the memory audit)
crit plugins decisions ENGINE --model MODEL         # record the choices its plugins time at load (measured decisions)
crit run --id RUN_ID ablate --candidate CANDIDATE_ID
```

## A plugin

A plugin is a folder whose name is its id, under the package's `plugins/` folder:

```text
plugins/
  eagle3-drafter/
    plugin.json
    plugin.py
    tests/test_drafter.py
```

`plugin.json`:

```json
{
  "schema": "crit-plugin-v1",
  "id": "eagle3-drafter",
  "title": "EAGLE-3 drafter from the checkpoint's companion head",
  "fills": ["drafter"],
  "needs": ["taps:hidden-states"],
  "provides": ["draft:hidden-states"],
  "conflicts": ["sampler:host"],
  "options": {"width": {"type": "int", "default": 6, "min": 1, "max": 16}},
  "entry": "plugin.py:create"
}
```

| Field | Meaning |
| --- | --- |
| `fills` | The slots it fills. Two plugins in one slot exclude each other; a fused plugin fills several. A plugin that fills none is a core other plugins extend (`extends`): no engine selects it, and it has no `entry` |
| `needs` | Facts the rest of the engine must provide: another plugin's `provides` or the engine's own facts (its GPU, its model's layout). An item that is a list is met by any one of its facts |
| `provides` | Facts it gives the plugins that need them. Two plugins never provide the same fact |
| `needs_when` | Needs that hold only where a fact does: `{"stored:nvfp4": ["cuda:fp4"]}` for a plugin that decodes NVFP4 only on FP4 tensor cores |
| `conflicts` | Facts it cannot run beside: a selection where another plugin provides one is refused |
| `supports` | The model's kinds it can serve beside: `layers` (of `full_attention`, `sliding_attention`, `linear_attention`, `other`), `states` (of `kv`, `recurrent`, `window`) and `otherwise`, the alternative to name. The model plugin states the model's kinds in its `resolve()` (`layer_kinds`, `state_kinds`), and a selection whose model has a kind a selected plugin does not list is refused before any plugin exists, at candidate creation and at load, naming the plugin, the kind and the alternative (draft-trees: attention layers and KV alone) |
| `requires` | Other slots its code calls, which a selection using it must fill: a `model` plugin of a hybrid architecture requires `recurrence`, one of a mixture of experts the expert slots |
| `requires_when` | Slots it requires only where a fact holds: `{"model_type:qwen3_next": ["recurrence", "router", "experts"]}` for a model plugin of several architectures |
| `devices` | The devices it runs on: `cuda`, `rocm`, `metal`, `vulkan`, `cpu`, or `host` for a plugin of a policy slot (`placement`, `graphs`, `expert_residency`, `expert_source`, `drafter`, `verifier`), whose code decides rather than computes. A plugin without devices is a host reference: the oracle device plugins are tested against, which no engine serves |
| `options` | Its settings, each `{type, default}` (`int`, `float`, `bool`, `str` or `choice` with `choices`; numbers may have `min` and `max`). An option that drops or approximates the model's work says so: `approximates: {exact: [the values that compute the model as stored], what: what the others change}`. The engine's facts list the approximations its configuration sets (`approximations`), and an ablation variant that sets one says its speed does not judge it: its drift against the reference scores does |
| `entry` | `FILE.py:FUNCTION`, its factory: `create(context, options, parts)` returns the plugin's object |
| `reference` | The plugins its tests compare it with, which fill its slots between them, each once: the plugin it replaces (its slot's plain plugin), or for a fused plugin the separate plugins it must equal |
| `test_with` | The other plugins its tests assemble beside it, which must be in the engine too |
| `sources` | Folders of code it imports, by name: `{"sampling": "code"}` makes the plugin's `code/` folder the subpackage `.sampling`, so `plugin.py` reads `from .sampling import sampling`; `"../token-sampling/code"` imports another technique's. A source that is another plugin's folder (it holds a plugin.json) imports as in its own plugin, its own sources nested under it ([plugins built on plugins](#plugins-built-on-plugins)) |
| `extends` | The name of a source that is another plugin's folder: the plugin it extends, whose options it takes, its own adding to them or replacing one of the same name ([plugins built on plugins](#plugins-built-on-plugins)) |
| `kernels` | crit's kernels its code loads, each `{name, fallback}` and optionally `backend` ([kernels and plugins](#kernels-and-plugins)) |
| `steps` | A `model` plugin's only: `{"lanes": n, "pending": n}`, the most requests it steps at once (2 or more) and the most that wait for a lane (0 or more): Core's step plan decides lanes and waiting places within them ([Step settings](#step-settings-core-decides-the-model-plugin-states-its-limits)) |
| `tool_format` | A `model` plugin's only: `FILE.py:NAME`, the `crit_core.text.ToolFormat` its model writes tool calls in, for a chat template whose syntax `crit_core.text.tools` does not register. crit serve declares tools from the manifest alone; the resident engine imports `FILE.py` (standard library and `crit_core` only) and parses calls with it. A grammar cannot write such a syntax, so forced calls (`tool_choice` required or named) stay undeclared |
| `reasoning_format` | A `model` plugin's only: `FILE.py:NAME`, the `crit_core.text.ReasoningFormat` (opening and closing markers) its model writes its thinking between, where `crit_core.text.reasoning` registers no format the chat template uses. crit serve splits the reasoning from the reply by it (`reasoning_content`) and declares the thinking budget |
| `images_when` | A `model` plugin's only, with `inputs:images` among its `provides`: the checkpoint facts one of which says a checkpoint carries images (`["section:vision_config"]`: its config.json holds that section), for a plugin that also serves checkpoints without. Core declares `chat-images-v1` and calls `prepare` only for those checkpoints; a loaded model whose `info()` states `images: false` (the checkpoint lacks what the plugin reads) serves none either. Without the key the plugin takes images of every checkpoint it serves |
| `tests` | Its test folder (default `tests`) |

The factory gets the engine's `context` (crit serve's [model context](SERVING.md#cores-resident-adapter), so
device weights it leases through `context.device` stay loaded when the engine is built again, and so does a
host-side store it builds from the checkpoint and keeps with `context.keep(name, key, build, close)`: the next engine
of the model in the host, or in crit eval's process, gets the store kept under that name with that key back instead of
building it, as expert-offload's ram tier does), its checked
options and `parts`: the plugins already created, by slot. A plugin is created after every plugin whose facts it
needs, so `parts["kv_cache"]` is there for an attention plugin that needs a KV fact. A module-level
`memory(context, options)` returning `{"device": bytes, "host": bytes}` declares the workspaces the factory
allocates, which Core's loader checks against the engine's budget before any plugin is created and measures while
the factory runs ([memory](#memory)). A module-level `resolve(context, options, dry)` returns the engine facts
the plugin can tell before any plugin exists, from the checkpoint's headers, its options and the selection alone
(`dry`: `plugin(slot)`, `facts(slot)`, and `module(slot)` for what a slot's plugin offers a dry answer, such as the
kv_cache plugin's `position_bytes`), with no weights read and no device touched: model-template states the KV its
pools take a token (`kv_bytes_per_token`, each plugin's share summed), priced by attention-state. Core runs every
`resolve()` before a load and refuses an engine whose facts are not what its plugins resolved, and `crit plugins
resolve PACKAGE --model M` prints the answer in seconds, which `crit run` checks a plan's `kv_bytes_per_token`
against when the candidate is created. An object with `close()` is closed when the engine closes, in the reverse of
creation: it closes the device memory it made (an elastic range stays in the device's registry, backed, until it is
closed, and an engine opened next in the process would start without it) and keeps no reference that outlives the
engine (Core proves every close returned its memory: [a close returns its memory](#a-close-returns-its-memory));
one with `facts()` adds the engine facts it knows of its own work, and one with `telemetry()` reports its
work so far ([facts and telemetry](#facts-and-telemetry)).

Slot names give plugins of different engines one meaning per slot. Core names the engine's own
([manifest.py](../inference/core/python/crit_plugins/manifest.py), `SLOTS`): `model`, `placement`, `kv_cache`,
`drafter`, `verifier`, `sampler`. A layer part's slot is defined by its base plugin, in its manifest's `defines`
([contracts.py](../inference/core/python/crit_plugins/contracts.py)): `attention` (softmax-attention), `projections`
(projections-dense), `experts` (experts-reference), `expert_residency` and `expert_source` (expert-tensors), `router`
(topk-router), `recurrence` (sequential-recurrence), `norms` (torch-norms), `embeddings` (memory-table-rows), each
with its host interface, its device form, its comparison cases and its facts, so a new layer part or a new variant of
one is a definition its technique adds, not a change to Core. An engine may name others; `crit plugins list` shows the
ones nothing defines. Scheduling is no slot: Core's concurrent
runtime schedules every engine's steps (mixed prefill and decode, admission, the prefill chunk and batch tokens the
model's info sets), since every engine batches. `graphs` is a slot the model plugin calls: it asks the graphs plugin
which capture to run for a step's shape (the [captured prompt chunks](#captured-prompt-chunks) it runs through
Core's prompt graphs ask for it), and Core's scheduler never does.

### Every engine is plugins

Core is the part of an engine that is the same for every model and every device: requests, sessions, admission,
the concurrent step scheduler, stop rules, sampling control, chat templates and the serving and Eval contracts. It
knows no architecture and no hardware, so it is never an engine on its own: an engine is Core plus a selection of
plugins, and Core runs nothing a selection does not assemble. Every engine fills the required slots
(`REQUIRED_SLOTS`): `model`, `placement`, `projections`, `attention`, `kv_cache` and `sampler`, and any slot its
plugins `require`.

- **`model`** is the architecture: its layer plan, its weight names and the forward pass, written over the other
  slots' plugins. Its object is the step model Core's concurrent runtime runs: `step(rows)` computes one row for
  each scheduled request, prompt and decode rows of many requests together, and its info declares
  `max_concurrency` of 2 or more. One request at a time is a batch of one; a model that cannot batch is refused
  (`crit_plugins.model_problems`). A model plugin `needs` the architectures it implements, which the loader
  provides as facts from the checkpoint's `config.json` (`model_type:qwen3_5`), fills only `model`, and is created
  last, after every plugin its step calls; the facts it provides (its draft head) are the engine's.
- **`placement`** says where each tensor lives at the context the engine serves (the device, host memory, files),
  before anything loads. The base `device-placement` puts everything on the device and refuses a model that does
  not fit. The plan is the placement, not advice: the model plugin plans every tensor it keeps on the device
  (weights, KV, state), and on CUDA Core's loader refuses an engine that holds more device memory than its plans
  put there (`plan_problems`, with `PLAN_SLACK` for small tensors and workspace).

A selection for an engine is checked as a whole (`check(..., device="cuda")`): every required slot is filled, and
every plugin runs on the engine's device, or on the host in a policy slot. A host reference never serves.

### Plugins built on plugins

A plugin that changes part of a library plugin subclasses it or wraps it instead of copying it: a fused routing kernel
over the base router's rule, a device form beside another plugin's host form. It names the plugin among its sources
and, to take its options, in `extends`:

```json
"sources": {"base": "../experts/topk-router"},
"extends": "base"
```

The base's modules then import as in their own plugin (`from .base.plugin import TopKRouter`, the base's own sources
nested under `.base`), so a subclass overrides what it changes and keeps the rest, the host reference included. A
wrapper creates the base's object as Core's loader would, with the options the base declares
(`crit_plugins.compose.create_base(__name__, context, options, parts)`), and a plugin that wraps a plugin of the
engine an option names creates it by id (`package_plugin(context, plugin_id, parts, options)`). The extension states
its own `fills`, `needs`, `provides` and `devices`: a fact of the base (`rounds:<slot>`, a capture-safe form) is the
extension's only once its own tests show it. `crit plugins add` brings the plugin a library plugin extends with it.
[test_plugin_compose.py](../tests/test_plugin_compose.py) shows one: an engine's fused router over topk-router, its
selection bit for bit topk-router's.

### Slot interfaces

Each slot has an interface, Core's slots in [crit_plugins/slots.py](../inference/core/python/crit_plugins/slots.py)
(`INTERFACES`) and a defined slot's in its definition (`defines.slots.SLOT.host`): the methods the engine calls on the
slot's plugin, with their arguments and what they return:

| Slot | Methods |
| --- | --- |
| `model` | `info`, `open`, `step`, `commit`, `retire`, `score` (and optionally `admission`, `native_rounds`) |
| `placement` | `plan` |
| `sampler` | `select`, `law`, `predictions` |
| `drafter` | `start`, `propose`, `observe`, `release` |
| `verifier` | `accept` |
| `kv_cache` | `open`, `stage`, `commit`, `rollback`, `rows`, `fork`, `release` |
| `attention` | `attend` |
| `projections` | `prepare`, `project`, `dense` |
| `router` | `route` |
| `experts` | `run` |
| `expert_source` | `add`, `matrices` |
| `expert_residency` | `plan`, `resident` |
| `recurrence` | `prefill` |
| `graphs` | `choose` |
| `embeddings` | `load`, `rows` |
| `norms` | `rms_norm_rows`, `gated_rms_norm_rows`, `rope_rows`, `act_mul_rows`, `l2_norm_rows`, `stream_sum_rows`, `stream_add_rows` |

The interface is the host form of the slot, the one its host references and every plugin's tests speak: token ids,
rows of numbers and dicts. A drafter's proposal is
`{tokens, parents, laws}` (node 0 the pending token, `parents[i] < i`, so a chain has parents `-1, 0, 1, ...`), and a
verifier's `accept` returns `{tokens, accepted, path}`. Facts the engine supplies are named the same way across
plugins: `draft:head` (the draft model's `head(paths, rows=None)`), `draft:head-rows` (it scores a subset of the
vocabulary), `taps:hidden-states`.

### Device form

A plugin that runs on a device (`cuda`, `rocm`, `metal`, `vulkan` or `cpu`) adds its slot's device form
(Core's slots: [crit_plugins/device.py](../inference/core/python/crit_plugins/device.py), `DEVICE_INTERFACES`; a defined
slot's: `defines.slots.SLOT.device`) to the host form: the methods
the model plugin calls inside its batched step, with torch tensors on the engine's device. Both forms run the same
arithmetic, so the plugin's tests compare its host form with the slot's host reference on crit's cases and its device
form with its host form, and `assertImplements` checks it has both. Assembling an engine refuses a plugin without its
slot's device form as the plugin is created: the host form is an oracle, and declaring `cpu` does not make one serve.

| Slot | Device form |
| --- | --- |
| `projections` | `load(tensors, format, role=None, encode=None)` (bf16, fp8:channel, fp8:tensor, mxfp8, nvfp4 as stored, `{weight, scale, global_scale, input_scale}`; awq and gptq as stored, `{qweight, qzeros, scales}` (gptq also `g_idx`); role, the matrix's part in the model's own words, where the model plugin gives one (`head` is the output head, which quantized-projections holds in NVFP4 in quality mode `speed` with exactness `relaxed` and in FP8 in `speed` otherwise: [precision](#precision)); encode, for a matrix only a drafter reads, the format the plugin re-encodes it to, recorded in its facts as `draft_encoding`), `matmul(x, matrix, out_dtype=None, prompt=False)` (each row's bits those of the row alone in a call of up to `invariant_rows(plugin)` rows: [row invariance](#row-invariance); `prompt=True` for a prompt chunk, which takes the prompt rows' arithmetic at every length, so a short prompt is not multiplied as decode rows) |
| `kv_cache` | `pool(layers, kv_heads, head_dim, tokens, device, dtype, *, value_dim=None)`: a KV pool (`crit_plugins.device.KV_POOL`) with `open`, `close`, `fork`, `length`, `reserve(batch)` (each token's KV slot), `write(layer, slots, keys, values)` (a slot below 0 skipped), `keep(sequence, length)` and `gather(layer, sequence, count)` (a sequence's keys and values), and `kv_heads`, `head_dim`, `value_dim` (0: a pool of keys only, with `kv:keys`); `assertImplements` writes, forks, rolls back and gathers through it |
| `attention` | `forward(layer, queries, pool, batch, scale=None)`: each token attends its sequence's KV up to its position, over a StepBatch or (with `rounds:attention`) a RoundBatch; with the attention facts also `blocks` and `block_size` (`attention:blocks`: each token reads only its listed KV blocks, chosen canonically by `crit_plugins.device.topk_blocks`), `parents` (`attention:tree`: a verify window's columns see their ancestors in the draft tree), `lse=True` (`attention:lse`: each token's log-sum-exp beside its output) , `sinks` (`attention:sinks`: each query head's sink logit, one more position with no value in every token's softmax), `sliding` (`attention:sliding`: a sliding window, a token's last positions), `latent=R` (`attention:latent`: latent attention over a pool of keys only whose rows are each position's latent then its rotary key, the latent the value too) and `bias` (`attention:distance-bias`: each token's scores added for the positions just behind it, by how far behind) |
| `recurrence` | `pool(layers, heads, keys, values, device, sequences=None, widest=0, conv=None, key_heads=None, rows=None)`: a state pool with `open`, `close`, `fork`, `accept(sequence, count)` (any prefix of a row of up to widest + 1 tokens), `state`, `window` and `flush`; `forward(layer, query, key, value, log_decay, beta, pool, batch, geometry)` over a StepBatch or RoundBatch, each decode or verify row's bits its own; `convolve(layer, x, weight, bias, pool, batch, activation='silu')`, the causal depthwise convolution over each sequence's window in the pool (`conv=(channels, kernel)` or `(channels, kernel, dilation)`: the window the last (kernel - 1) * dilation inputs) |
| `router` | `select(logits, top, bias=None)`: each token's routed experts and their weights, by the host form's rule. A plugin with `typed` also reads BF16 or FP16 logits as their FP32 values and takes `weights_dtype` (each weight the FP32 value of its rounding to that dtype): a model's casts around the call, in the call |
| `experts` | `load(layer, expert, gate_up, down, format='bf16')` (bfloat16 matrices, or the stored tensors as projections' `load` takes them: fp8:channel, fp8:block, nvfp4, int4, mxfp4; a plugin refuses a format it does not compute), `forward(layer, x, ids, weights)`: the routed SwiGLU block of each token row over the layer's loaded experts, FP32 out, a token's result independent of the rows beside it (a store of bundles goes through `experts:bundles`) |
| `embeddings` | `store(rows, format=None, scales=None, scale=1.0, dtype=None, device=None)` (a table on the device, or stored NVFP4 rows with their E4M3 scales and global scale, decoded on lookup; `device` the one it serves, by default the one `rows` are on, so a host table's rows read on the CPU need not pass through the device), `lookup(ids)`: the rows of a step's ids; `store` returns a table handle with its own `lookup(ids)` and `close()`, so one plugin holds any number of tables; with `embeddings:host` also `open(source, width, dtype, device)` for a table in host memory or files and `prefetch(ids)` for ids known ahead |
| `sampler` | `sample(logits, params)`: one token per logits row by Core's law, inside a constrained row's `allowed` mask (`crit_plugins.Allowed.mask(device, width)`) |
| `norms` | `rms_norm(x, weight, eps, offset=0.0, residual=None, out_dtype=None)` (with a residual, `residual += x` in place and the sum normalized: `(y, residual)`; a weight `[dim]` or one per head or residual stream), `rms_norm_heads`, `rms_norm_rope`, `gated_rms_norm`, `rope` (half or interleaved pairs, partial, inverse frequencies or a table), `silu_mul`, `gelu_mul`, `sigmoid_mul`, `l2_norm`, `stream_sum` and `stream_add` (residual streams mixed and added into): inputs in their own dtype, FP32 inside, one rounding to `out_dtype`, strided views read in place, each row's bits independent of the rows beside it and of the row count |

A step's tokens are one `StepBatch` (`crit_plugins.StepBatch.build(rows, device)`): rows of consecutive tokens of one
sequence each (a prompt chunk, a decode token, a verify window), packed in row order with each token's position, so
a token's KV slot, its attention window and its recurrent state follow from the one batch every plugin reads. Each row
is (sequence, first position, token count, phase), its phase `PREFILL` or `DECODE` (`crit_core.batch`) from the row's
placement: the model gives it, and `build` refuses a row without one. A captured decode round reads a `RoundBatch`
instead, and a captured prompt chunk a `PromptBatch`: the same fields at fixed device addresses, with no host lists
(`batch.round`, `batch.prompt`; [captured rounds](#captured-rounds), [captured prompt chunks](#captured-prompt-chunks)).

#### A row's phase

A plugin reads a row's phase from the batch (`batch.prompt_row(r)`, `batch.prompts`), never from its length: a prompt
chunk of one token (the remainder of a prompt-cache hit) is a prompt row with the prompt rows' arithmetic, and a
verify window of any width a decode row with the decode rows'. A `RoundBatch`'s rows are decode rows, a
`PromptBatch`'s row a prompt chunk. The calls a step's matrices multiply its rows in follow the same rule
(`crit_plugins.device.row_groups`: a prompt chunk alone with `prompt=True`, decode tokens in runs of
`invariant_rows(projections)` with `prompt=False`), and a plugin called with a `prompt` flag routes by it. Choosing among
kernels of the same phase is a plugin's own business only where a row's bits do not depend on how many rows share its
call; a choice that changes bits by size within a phase is declared in the plugin's facts (`row_invariance`), and none
decides the phase by size. Each such rule broke once: a short prompt chunk fell on a threshold's decode side (attention's
window of 16, the latent reader's 64 columns, a one-token chunk multiplied as a decode row) and got other bits than the
same rows in a longer chunk.

The routing conformance in `crit_plugins.testing` holds it: `routing_grid(window, widest)` is a phase x length grid of
steps (a one-token prompt chunk, chunks of the window, past it and past `widest`, decode rows, verify windows of several
widths, mixed steps), and `assertRoutesByPhase(route, vary=())` runs `route(batch)` (one step through the plugin with
recording kernels in place of its own, returning each token's path) over it: every token of a phase takes one path,
and each row the path it takes in a step alone; a phase in `vary` (a declared size choice) may take other paths at other
lengths. `assertProjectionsRouteByPhase(plugin, matrix, width, record)` multiplies each step as a model does and holds a
projections plugin's kernel choice to it. softmax-attention's `tests/test_routing.py` runs it over attention-state's
softmax and latent readers on the CPU, and the projections plugins run it over their kernels.

#### Row invariance

A batched engine's reply must not depend on the requests beside it, so the device forms promise each row's bits alone
where a model plugin batches rows. A projections plugin's `matmul` keeps every row's bits those of the row alone in a
call of up to `invariant_rows(plugin)` rows (`crit_plugins.device.invariant_rows`: the plugin's facts' `row_invariance`
`rows`, at least `DECODE_ROWS`, 8); `assertImplements` checks it at as many rows as the facts promise (up to 32). A
model plugin splits a step's decode rows, verify windows included, into calls of at most that many rows with
`prompt=False`, and passes each prompt chunk with `prompt=True` (`row_groups`, by the rows' phases): `prompt` is
required, so a prompt of a few tokens is not multiplied as decode rows (crit smoke's causal test compares a prompt's
prefix with the whole prompt) and a decode call past `invariant_rows` is refused (`crit_plugins.device.decode_call`),
never taken as prompt rows by its length. A prompt chunk's rows may sum in another order than a shorter chunk's unless the facts also say `prompt_rows`
(quantized-projections' `prompt_gemm: pinned` or `fixed_tiles`); even then a prompt row is not a decode row's bits,
which only the decode kernel gives ([building engines](BUILDING_ENGINES.md#3-build-check-and-compare) on preserve's
honesty check). The attention, recurrence, router, experts and norms device forms keep a row's bits whatever rows share
the call.

#### Measured decisions

Nothing an engine computes may depend on how fast something ran in this process. A plugin that chooses between two
ways by timing both as it loads (who computes a missed expert, how a layer's work splits) resolves a near-tie
differently in the next process, and where the two ways give other bits the same request gets another text there:
no repeat check inside one process sees it. A choice that only changes speed (a spin time, a thread count) is free.
One that can change a bit is a decision, settled through
[crit_plugins.decisions](../inference/core/python/crit_plugins/decisions.py):

```python
from crit_plugins import decisions
way = decisions.settle("my-plugin", "misses",
                       key={"device": name, "hidden": hidden, "format": format},   # what else the choice depends on
                       measure=lambda: {"cpu_us": cpu, "link_us": link},           # runs only when no record answers
                       decide=lambda found: "cpu" if found["cpu_us"] < 0.8 * found["link_us"] else "link")
```

`settle` replays the package's record where it holds the decision with the same key and measures otherwise. A
measurement is the engine's only when the engine was warm: the process's first load builds stores, reads the
checkpoint's pages cold and compiles kernels, so a decision measured there (a spans calibration at 2.45 s per 512
tokens where a warm load times 0.9) is no decision to replay. Every decision says how it was measured
(`conditions`: the load of the process it was measured in, `first_load`), and a record whose decision was measured on
a first load, or does not say, is measured again (`stale` says why). A record also names the engine it was measured
on (`engine`: `crit_plugins.decisions.engine_identity`, the digest of the package's configuration, tuning tables and
plugins, without the record, the kernels' record and compiled kernels), and a record made for another engine does not
answer: a candidate that changed its kernel tables or KV options and kept its parent's record measures its decisions
again, and its `serve --check` says to record them for it, where it replayed timings of another engine before (a
record that names no engine, written before records did, answers as it did). `crit plugins decisions PACKAGE --model MODEL`
loads the engine twice, drops the first load's measurements and writes the second's record into the package. With
`--context TOKENS` it loads once more, at the lower context crit run's checks and Eval reopen the engine at, and the
record holds a decision keyed by the context (model-template's prompt spans) once at each, so neither reopen times it
(with
the kernels' record, `kernel-record.json`: the matrices, kernel order, CUDA variants, weight formats and Triton
compiles a first start builds for); the
configuration names it (`"decisions": "decisions.json"`), as it names the kernel tuning (a configuration that names
none takes the package's `decisions.json` where it has one, so a sealed configuration's record joins it; `null`: no
record), and Core's loader applies it before any plugin is made, so the package Eval measured decides as the package served does. The engine's telemetry
carries every decision under `decisions` (key, choice, `recorded` or `measured`, the measurement) with one digest
over the choices: two processes whose texts part show different digests when a decision is why. `crit run serve --check`'s `decisions_alike` reads every load the check served (the reopen at the lower context
among them): it fails where two loads settled one decision with the same key otherwise (the reopened engine measured
again and took the other path, so it serves at another speed), and is unverified where a load measured a decision the
package's record does not hold. Kernel choices have
their own record, the [tuning tables](#kernels-and-plugins) and a prompt GEMM's pinned algorithm
([pinned-gemm](../kernels/techniques/projections/pinned-gemm/README.md)); this is the same rule for everything else, and
Core's own measurements follow it: the round times a width policy weighs (`crit_plugins.rounds`, `width-costs`) are a
decision, so a reopen at another context decodes at the widths the package was measured at. The
same holds while an engine serves: a placement or a width that follows a measurement changes at a boundary the
requests fix (a round's end, a count of rounds), never when a copy or a timer happens to finish.

### Shared primitives

A routed expert block's activation and a pooled recurrence's update rule are declared once, in Core's table
[crit_plugins/primitives.json](../inference/core/python/crit_plugins/primitives.json) (`crit_plugins.primitives`):
each activation's name, whether its block has gate rows (relu2's bundles hold the up rows alone), its caps, the
config names that mean it, its formula and the integer id the experts kernels number it by; each rule's formula and
kernel id. The experts plugins' `activate()` checks (`check_activation`), the bundle layouts' gating, the kernels' ids,
the CPU tier's and GGUF experts' reach, the references' FP64 formula (`gate_product`) and the models core's config
names all read it. Each primitive is computed on several tiers (the references, the CUDA kernels, their torch
fallback, the declared order, the CPU tier, GGUF experts; for rules the reference, the torch scan, the CUDA scan and
the chunked prompt kernel), and an entry either has its formula on a tier or states why it is absent there
(`absent`). A tier lists what it computes beside its own code (`COMPUTES`, `RULES`, a kernel package's id table,
which imports nothing of crit's), and tests/test_primitives.py holds every list and id to the table and runs the
torch formulas: a new activation or rule is a table entry plus its formula on each tier, or a stated absence, and one
that misses a tier fails there, naming the tier.

### Device extensions

A plugin may offer device forms beyond its slot's, each named by the fact it provides
(Core's: [crit_plugins/device.py](../inference/core/python/crit_plugins/device.py), `DEVICE_EXTENSIONS`; a layer part's:
its base plugin's `defines.facts`, such as softmax-attention's `attention:sinks` and `attention:distance-bias` or
experts-reference's `experts:activations`). A plugin that provides one of these facts has its methods
(`assertImplements` checks them, and Core's loader refuses a plugin that provides the fact without them), and a plugin
that needs the fact may call them. The methods of a pool's facts (Core's `POOL_EXTENSIONS`: `rounds:kv_cache`,
`prompts:kv_cache`, `kv:scales`, `kv:keys`, `kv:sliding`; a defined fact's `pool`: `rounds:recurrence`,
`prompts:recurrence`) live on the pool the slot's device form returns, the others on the plugin.

| Fact | Methods | What it says |
| --- | --- | --- |
| `rounds:<slot>` | `rounds:kv_cache`: `bind(slot, sequence, capacity)`, `unbind`, `commit_round(view)`; `rounds:recurrence`: `bind`, `unbind`, `move`, `commit_round(view)`; `rounds:sampler`: `reserve`, `stage`, `laws`, `draft_device`, `predictions_device`, `logprobs_device`; `rounds:attention`, `rounds:projections`, `rounds:experts`, `rounds:router`, `rounds:embeddings`, `rounds:norms`: none beyond the slot's | The slot's device form runs inside a [captured round](#captured-rounds) over a RoundBatch, capture-safely, and its per-sequence state follows the round slots |
| `packed:<slot>` | none beyond the slot's (`packed:attention`, `packed:kv_cache`, `packed:recurrence`, `packed:projections`, `packed:experts`, `packed:router`, `packed:embeddings`, `packed:norms`) | The slot's device form, and the pool it returns, also take a packed round's RoundBatch ([ragged verify](#captured-rounds): each row a prefix of its columns, read from `starts_t` and `counts_t`, never as rows x (width + 1)) |
| `prompts:<slot>` | `prompts:kv_cache`, `prompts:recurrence`: `stage_prompt(batch)`, `commit_prompt(batch)`; `prompts:attention`, `prompts:projections`, `prompts:experts`, `prompts:router`, `prompts:embeddings`, `prompts:norms`: none beyond the slot's | The slot's prompt form runs inside a [captured prompt chunk](#captured-prompt-chunks) over a PromptBatch: it reads the batch's device tensors only, launches the same work for a bucket whatever the context, and its padding changes no state |
| `draft:device` | `draft(view, head, sampler)`, `commit_round(view)` (and `reserve`, `bind`, `unbind`, `move`, `seed` where it keeps per-slot state) | A drafter that drafts inside a captured round from the model's device draft head (`draft:head-device`) |
| `draft:prediction` | `seed(slot, tokens, prediction=None, outputs=1)` | A drafter that drafts from the reply a request predicts (`StepRequest.prediction`, the OpenAI field `prediction`): the round driver hands it the tokens as it seeds the slot (`Rounds.bind(..., prediction=)`), every draft is verified like any other, and a model plugin whose rounds hold one says `predicts` in its info |
| `verify:device` | `accept_device(view)` | A verifier that accepts inside a captured round: each row's emitted tokens and counts, after a stop and within its allowance |
| `experts:bundles` | `layout(format, hidden, inter)`, `pack(gate_up, down, format, layer=None)`, `forward_bundles(layer, x, ids, weights, store, slots, format)` | Experts as bundles in a slot store: `layout` is the one definition of a bundle, which store builders and the CPU expert tier call; with `layer`, a bundle declares that layer's activations as a load does |
| `experts:routes` | `route_outputs(layer, x, ids, store, slots, format)`, `combine(y, ids, weights, slots=None)` | A layer's routes as rows, so another tier's rows join a token's sum in route order |
| `experts:cache` | `cache(layers, experts, layout, slots, device, source, lend=None)` -> an expert cache (`store`, `plan`, `prompt`, `end_prompt`, `start_round`, `count_round`, `telemetry`) | A device expert cache in the expert_residency slot |
| `experts:store` | `open_store(layout, layers, experts, device, path=None, identity=None)`, the store's `put(layer, expert, bundle, compressed=None)` | Bundles of the experts plugin's slot layout in host memory or files, which a device expert cache fills its slots from; a store file is bound to the checkpoint's identity; with the expert_source plugin's `csf_scales` option the store keeps the named scale components CSF-compressed (its own layout, a fill program the cache runs to rebuild the slot layout) |
| `embeddings:host` | `open(source, width, dtype, device, resident=False)`, `prefetch(ids)` | Lookup-table rows kept in host memory (`resident`) or files, staged to the device; lookup-table-rows' and memory-table-rows' `rows` and `place` options say how and where every table is held ([lookup tables](../inference/techniques/memory/lookup-table-rows/README.md#how-a-table-is-held-and-where-it-lives)) |
| `kv:scales` | `set_scales(layer, key_scale, value_scale)` | An FP8 pool's static per-layer scales (a checkpoint's k_scale and v_scale) |
| `kv:keys` | `rows_at(layer, slots, dtype=None)`, `slots_at(round_slots, positions, rows=None)` | Rows at chosen positions: a pool of keys only (an indexer's keys) or a per-block row cache, read and written inside a captured round, and inside a captured prompt chunk where the pool provides `prompts:kv_cache` (`slots_at(None, positions)`: of the sequence `stage_prompt` staged). `round_slots` has positions' shape or its leading dimensions (each position takes the slot at its leading index, a row's positions together), and `rows` names those slots as `round_slots[rows]`, so no caller repeats a slot. `rows_at` gathers a copy (FP32, or `dtype`: a pool storing it converts nothing); a kernel reads the rows where they lie, from `layer_pages(layer)` through the slots (crit's sparse-indexer takes them as `slots=`), which copies nothing |
| `kv:sliding` | `pool(..., sliding=W, span=, positions=)` | A pool of sliding-window layers: each sequence a ring of pages holding its last positions, whatever its length; the attention reads it with its window |
| `attention:blocks`, `attention:tree`, `attention:lse`, `attention:sinks`, `attention:sliding`, `attention:latent`, `attention:distance-bias` | forward's keywords | Block-sparse attention, draft-tree masks, log-sum-exps, attention sinks, sliding windows, latent attention, a relative-position bias by distance (the attention row above) |
| `attention:latent-layers` | `forward_latent_layers(layers, queries, pool, batch, rank, scale=None)` | Latent attention over several of one pool's layers in one call (shared-KV attention's KV heads as pseudo layers), each layer's heads with the bits a forward a layer gives them; prompt rows through the decode reader's fused launch take one launch for every layer |
| `norms:fused` | `rms_norm_rope_pair`, `rope_pair`, `stream_add_norm`, `silu_gates`, `gated_add` | One call where a layer's separate norms calls take two or more, each output with the separate calls' bits |
| `projections:fused` | `fuses(matrix, hook, rows, prompt)`; `matmul(..., prologue=NAME)` or `matmul(..., epilogue=(NAME, *arguments))` | A matmul that does its neighbour's element-wise work in its own launch, each output with the separate calls' bits ([Fused calls](#fused-calls)) |
| `experts:fused` | `fuses(layer, hook, prompt)`; `forward(..., epilogue=(NAME, *arguments))` | An experts call that finishes its block's rows with the norms' element-wise work that joins them to other rows in its combine's launch, the separate calls' bits ([Fused calls](#fused-calls)) |
| `attention:fused` | `fuses(hook, prompt)`; `forward(..., epilogue=(NAME, *arguments))` | An attention call that finishes its output with the norms' element-wise work in its own last launch, the separate call's bits ([Fused calls](#fused-calls)) |
| `projections:lanes`, `norms:lanes` | none beyond the slot's | Every call is safe on a branch's second stream: buffers the calls share in stream order are one per lane ([Branches](#branches)) |
| `projections:draft-nvfp4`, `projections:draft-fp8` | none beyond the slot's | `load(..., encode=...)` re-encodes a matrix only a drafter reads to that format; a model plugin's draft-precision `auto` takes only one its projections plugin provides |

Two optional methods let a plugin's configuration speak for it. A plugin whose configuration can keep it out of a
captured round or prompt chunk (a device expert cache over a file tier, a table read through Python) has
`round_problems() -> [reason, ...]` (no arguments; `[]` when it can be captured), which the round driver and the
prompt graphs ask before any capture: a reason refuses the captures, naming the plugin and slot, and the model runs
those rows eagerly through `step()`; an answer that is not a list of non-empty strings is the plugin's error. A pool
that holds a fixed number of round rows says how many as `round_rows` (an int), and `crit_plugins.rounds.Rounds`
refuses rounds of more rows when it is built. A plugin that provides `packed:<slot>` but cannot, as configured,
verify a packed round's rows takes the keyword: `round_problems(packed=True) -> [reason, ...]` (recurrent-state-recovery
on a GPU where its pools run the torch formula), and the driver then runs rectangular rounds, naming it.

### Rows handed over quantized

A projections plugin whose matrices multiply quantized activations quantizes the rows it is given, one kernel
before each product. The rows usually come from a norms call, whose kernel holds each row whole and can write the
quantized row in the same launch. Neither plugin knows the other; the model plugin between them asks, and Core's
`crit_plugins.quantized` holds the convention:

- **Consumer**, optional: `projections.activation_form(matrix, rows, prompt)` gives the form (a name in
  `crit_plugins.quantized.FORMS`, today `"fp8_rows"`) a matmul of that many rows in that phase reads, or None. Its
  matmul reads `crit_plugins.quantized.carried(x, form)`.
- **Producer**, optional: `norms.quantize` is the tuple of forms its row functions write with `quantize=form`
  (`rms_norm`, `gated_rms_norm`, `silu_mul`, `gelu_mul`, `sigmoid_mul`, `stream_sum`, `stream_add_norm`). The
  returned rows carry `y.quantized = {form: tensors, "version": y._version}`. A consumer that names `"fp8_codes"` reads
  nothing else of the rows, so `stream_add_norm` with `rows=False` may leave them unwritten (NaN), for a caller that
  reads them only through that product and `stream_sum`.
- **Model**: model-template's `Context.quantize(*matrices)` gives the keyword for the norms call whose rows those
  matrices multiply (`{}` where the plugins share no form or the step's calls of a matrix read different ones), and
  a block lists the matrices that read its input rows as `reads`, for the residual that norms them.

What rows carry is exact or absent: the tensors are bit for bit what the consumer's own quantizer writes, so a
product is the same with and without them, and rows written in place afterwards carry nothing (the tensor's
version). A producer may decline (it attaches nothing), and a plugin without either attribute changes nothing.

### Fused calls

A decode step multiplies a few rows by each matrix, and each product sits between small element-wise kernels: the
gated product silu(gate) * up before a down projection, a low-rank mix's activation and gates after its down
product. Each reads and writes a few kilobytes, so a decode layer's time goes to its launches, not their work. A
fused call does that element-wise work inside the projection's own launch, as a prologue that makes the operand
while it is loaded or an epilogue that finishes the outputs where they are complete. Core's `crit_plugins.fused`
holds the convention, and the parties are the ones of rows handed over quantized:

- **Producer**: `norms.fusable` is the tuple of hooks (`crit_plugins.fused.HOOKS`: `silu_mul`, `gelu_mul`,
  `gelu_tanh_mul` prologues, the `silu_gates`, `act_mul`, `stream_sum` and `softplus_decay` epilogues) whose norms
  call computes the kernel core's one definition (`crit_kcore.epilogue`), so a hook of that name gives the call's
  bits. A plugin computing the operation another way lists nothing.
- **Consumer**: a projections plugin with the fact `projections:fused` says per call whether it takes a hook,
  `fuses(matrix, hook, rows, prompt)`, and takes it as `matmul(x, matrix, prompt=..., prologue=NAME)` (x the
  norms call's input, gates then values) or `matmul(x, matrix, prompt=..., epilogue=(NAME, *arguments))`, which
  returns the hook's outputs (a tuple where it has several). A hook whose arguments' shape decides whether a call
  takes it is asked with that shape (`crit_plugins.fused.SHAPED`: `fuses(matrix, ("stream_sum", streams), ...)`).
  It refuses a call `fuses` declines, and offers a hook only where it is measured faster than the separate calls.
  quantized-projections takes `silu_gates`, `act_mul` (a gate|up product's gated product, its halves read as parts
  so each output column's gate and value finish in one program), `stream_sum` (a mix's gated sum of its streams
  under the up product's outputs) and `softplus_decay` (a gated delta layer's decay and beta from its b|a product's
  halves) on its FP8 decode GEMV (decode-gemv's dot path; the GEMV's gated-product prologue measured slower than the
  launch it saves) and has the option `fusion` (`auto`, `off`) for an ablation.
- **Model**: model-template's `Context.fuses(matrix, hook)` is true where the norms plugin lists the hook and every
  call of the step's row groups takes it; a block then calls `ctx.mm(x, matrix, prologue=...)` or
  `ctx.mm(x, matrix, epilogue=...)` (an epilogue's arguments of the step's rows, `crit_plugins.fused.ROW_ARGUMENTS`,
  cut with each row group; the others, one value a column, whole in each), and otherwise the separate calls
  (swiglu's gated product, streams' mix gates and gated stream sum, gated-delta's decay and beta).
- **Experts**: an experts plugin finishes its block the same way in its last launch, the combine of each token's
  routes (`crit_plugins.fused.EXPERT_HOOKS`: the `gated_add` that joins a MoE block's shared expert to its routed
  rows). With the fact `experts:fused` it says per call whether it takes a hook, `fuses(layer, hook, prompt)`, and
  takes it as `forward(..., epilogue=("gated_add", rows, activation, out_dtype))`, `rows()` giving the shared rows
  and their gate when the combine needs them (a branch's join); model-template's `Context.experts_fuse(layer, hook)`
  asks the norms plugin's `fusable` and the experts plugin. grouped-experts takes it (option `fusion`).
- **Attention**: an attention plugin finishes a gated attention's output in its last launch
  (`crit_plugins.fused.ATTENTION_HOOKS`: the `sigmoid_mul` of each head's output by its gate). With the fact
  `attention:fused` it says per phase whether it takes a hook, `fuses(hook, prompt)`, and takes it as
  `forward(..., epilogue=("sigmoid_mul", gate))`, the output then gated in the queries' dtype; model-template's
  `Context.attention_fuses(hook)` asks the norms plugin's `fusable` and the attention plugin, and the attention
  block passes it where its queries are in the rows' dtype. softmax-attention and partitioned-attention take it on
  decode rows and rounds through paged-kv-attention (option `fusion`): a round's split launch gates in its merge,
  any other launch in one of the kernel's own.

A fused call keeps every output's bits, so it is no numerics choice: it applies at every exactness level and
setting, and the engine is the same engine with fewer launches. A fusion that changes a value's arithmetic (an RMS
norm summed in the GEMV's order, an activation quantized in another rounding) is a different engine: it belongs to a
plugin option that only `relaxed` allows ([Exactness](#exactness)), measured by Eval like any numerics change.
[Kernels that fuse](../kernels/TEMPLATES.md#kernels-that-fuse) says how a kernel is written so its neighbours can
join it.

### Branches

A decode step's kernels run one after another on one stream, so each waits for the one before to drain even where
it does not read its result: a mixture of experts' shared expert reads only the layer's input, yet ran after the
router, the routing and the routed experts. A branch runs such work on a second stream inside the same step and the
same captured round (the fork and the join are edges of the graph), so its small kernels run beside the main
stream's. Each kernel computes what it computes, from the same inputs, so a branch is no numerics choice: the engine
is the same engine with its kernels overlapped. Core's `crit_plugins.branches` holds the convention:

- **Lanes**: work on a branch runs in lane 1 (`crit_plugins.branches.lane()`; the main stream's is lane 0). One
  stream's order was what kept the calls' shared buffers safe, so each such buffer is one per lane: Core's scratch
  (`context.scratch`) takes a lane's buffers from that lane's own range, and a plugin that keeps buffers of its own
  that its calls share (counters a call leaves zero, a workspace) keeps one set a lane and provides the fact
  `<slot>:lanes`. A plugin without such buffers provides the fact as it is. quantized-projections keeps its tile
  counters one set a lane; projections-dense, torch-norms and fused-norms share none.
- **Model**: model-template's `Context.beside(fn, *args)` runs `fn(*args)` as a branch in a decode step where the
  model takes branches (option `branches`, true by default, on CUDA, where the projections and norms plugins provide
  `projections:lanes` and `norms:lanes`) and in line otherwise; `join()` on its result waits for it and returns what
  fn returned. The moe technique runs its shared expert and the shared expert's gate beside the router and the
  routed experts; gated-delta runs its ba projection and the decay from it beside the qkvz projection and the
  convolution. Work on a branch calls only the projections and norms slots.

On Qwen4-35B-A3B (RTX 5090; 41 MoE and 30 gated-delta layers) a decode round with both branches took 6.92 to 7.04 ms
over five loads, against 7.18 to 7.45 ms without (2.5 to 7 % faster in each load), with the same tokens. The
one-stream round's time varies from load to load more than the branched round's; forms compare inside one load.

### Kernels and plugins

Kernels are not plugins: they are the arithmetic plugins run, a GEMM or GEMV, attention, a norm, a scan, a fused MoE.
A plugin takes its arithmetic in this order:

1. a provider: torch, cuBLASLt through torch's scaled matmul, FlashInfer, fla, CUTLASS
   ([Kernels' libraries](../kernels/README.md#libraries));
2. one of crit's own kernels, for an operation no provider covers well. They are templates in crit's
   [kernel library](../kernels/README.md#crits-kernels) (`kernels/techniques/<family>/<id>/`, a `kernel.json` each), source that
   crit builds for the engine's device the first time a plugin asks, with the engine's tuning table
   (`crit kernels sweep` tunes each kernel's knobs for the model on that GPU) or the kernel's default knobs. Nothing
   is downloaded. The plugin declares it in its plugin.json, `"kernels": [{"name": "ID", "fallback": "what runs
   without it"}]` (`backend` where the build is not torch's own device backend, `cpu` for a CPU kernel beside a CUDA
   torch), and loads it once, when it is created, with
   `crit_plugins.kernels.load_kernel("ID", folder=Path(__file__).parent)`, which refuses a kernel the manifest does not
   declare;
3. last, a plain torch fallback with the same contract, where the kernel cannot be built here (no CUDA toolkit, an
   architecture it does not cover): the plugin still serves correctly, and the engine's facts say so.

Every request is recorded (`crit_plugins.kernels.loaded()`), and the engine's facts carry the record under `kernels`:
per kernel its source (`tuned`: built with the engine's tuning, `built`: with its default knobs, or `fallback`), the
tuning file and, for a fallback, why. The engine's tuning is a folder of `<ID>.json` files from `crit kernels sweep`,
carried in the package: the configuration's `kernel_tuning` names that folder inside it (`"kernel_tuning": "tuning"`
with the sweep's `--out tuning` in the candidate's source), which Core's loader applies before any plugin is made, so
the package served, sealed and published is the one Eval measured. Without it `CRIT_KERNEL_TUNING` names the folder
(or `crit_plugins.kernels.use_tuning`), which no package carries. A plugin's tests cover both paths: the kernel
where it builds, and the torch fallback.

Mechanism code that runs on the device is no compute kernel and stays in its technique, built and tested there: a
sampling law bit-identical to Core's host sampler, a round's accept, draft trees and hidden-state drafters, a recurrent
commit, a host-work mailbox, an expert cache's directory and copy ring, a CPU SIMD codec. A file that mixes the two is
split. A technique keeps no list of kernels: its `operations.json` says what each device operation computes, the CPU
reference and how a kernel is verified against it ([Inference](../inference/README.md#read-and-adapt-an-entry)), and the
plugin's plugin.json is the only place a pin lives. A plugin may hold several kernels and pick one by device, shape and
format; a selection never names a kernel. Kernels are measured by the kernel workbench against a CPU reference (`crit
kernels`, `crit eval workbench`), plugins by their tests and an ablation, engines by Eval. An engine's own kernel lives
in the engine's own plugin.

<a id="exactness"></a>

### Exactness

The fastest way to compute a phase's rows is often not the most exact one, and an engine says which it wants. Its
configuration asks for a level of Core's scale (`crit_plugins.exactness`, the levels
[crit's kernels state](../kernels/README.md#exactness): `declared`, `exact`, `row-exact`, `repeatable`), one for both
phases or one each:

```json
"exactness": {"decode": "row-exact", "prompt": "repeatable"}
```

`decode` is the decode and verify rows, `prompt` the prompt rows; for the decode rows `exact` and `row-exact` are one
level, the bits a prompt row is compared with. Core's loader reads it before any plugin is made
(`crit_plugins.kernels.use_exactness`), as it does the kernel tuning, and a package that asks for a level that does
not exist is refused when it is checked. A plugin that can compute a phase's rows in more than one way then follows
two rules:

1. Where its own option leaves the choice open (`auto`), it takes its fastest way that keeps the level asked:
   `crit_plugins.kernels.asks("prompt")` is the level, or None where the configuration asks nothing, and
   `allows("prompt", "repeatable")` says whether rows of a level may run there. An option set to one way is that way,
   whatever is asked.
2. Its object's `exactness()` states what its rows keep as it is loaded, `{"decode": level, "prompt": level}`, with
   None for a phase it computes none of the rows' numbers in (a KV pool that only holds rows): the level of the kernel
   structures it runs (`crit_kernels.exactness.level`), or of its provider's path.

**Who states a level.** Every plugin in a slot that computes the rows' numbers states one for each phase: projections,
attention, kv_cache, experts, norms, recurrence, router and model. Silence is not strict: a plugin there whose
`exactness()` is missing or leaves a phase out proves nothing about those rows, so Core labels the engine `relaxed`
(its facts' `exactness.unstated` names the plugin and the phases) and a configuration that asks more than
`repeatable` for such a phase is refused, naming the plugin. The slots that compute none of the rows' numbers state
nothing, and Core keeps them in one table (`crit_plugins.exactness.COMPUTES_NO_ROWS`, `computes_rows()`):

| Slot | Why it states no level |
|---|---|
| `placement` | decides where each tensor lives |
| `embeddings` | looks a token's row up: the stored row, or its one re-encoding at load (the `rows` option) |
| `expert_residency` | keeps and moves expert tensors between places |
| `expert_source` | reads expert tensors from their storage |
| `sampler` | chooses tokens from the logits, after the rows the phases compare |
| `drafter` | drafts tokens the target's verify rows, which are decode rows, accept or reject |
| `verifier` | accepts drafts by the target's verify rows, which are decode rows |

A plugin states what it computes as it stands: before it loads a matrix or makes a pool, None where it computes no
rows yet (the projections and expert plugins) and its host form's level where that computes them (expert-offload's
reference block, the recurrences' host prefill: the token-by-token scan `exact`, the two-pass chunks `repeatable`).
`crit_plugins.testing.PluginTestCase.assertImplements`, which every plugin's tests call, holds a plugin in a
computing slot to it: as assembled, and made again beside the same plugins with each value of each of its choice and
bool options under each setting an engine may ask (strict, relaxed, none).

The engine's facts carry both under `exactness`: `asked` (the configuration's levels, or null), the lowest level any
plugin keeps in each phase, each plugin's own and the plugins that state none (`unstated`). Core refuses an engine
whose plugin keeps less than the configuration asks, or states nothing for a phase asked above `repeatable`, naming
the plugin, so an engine never serves below the level it states. A configuration that asks nothing is served as its
plugins' options say, and its facts still state what the plugins keep.

The library's plugins that follow the level, each through the option it leaves open (`auto`, the default), and what
that option becomes for the prompt rows:

| Plugin | Option | Nothing asked, or `repeatable` | `row-exact` | `exact`, `declared` |
|---|---|---|---|---|
| quantized-projections | `prompt_gemm` | the native GEMM | `pinned` | `tile` |
| gguf-projections | `prompt` | `dequantize` | `exact` | `exact` (dense matrices on mma-rows' tiles, else one row a call) |
| softmax-attention, partitioned-attention | `prompt_reader` | `prefill` | `prefill` (the split reader on the kernel, no FlashInfer), else `decode` | `decode` |
| host-expert-arithmetic | `prompt_gemm` | `native` | `declared` | `declared` |
| expert-offload | `prompt_arithmetic` | `tensor` when `repeatable` is asked, `declared` with nothing asked | `tensor` | `declared` |
| heterogeneous-expert-dispatch | `prompt_arithmetic` | `declared` (`tensor` when `repeatable` is asked and the device kernel is there) | `declared` | `declared` |
| sequential-recurrence, recurrent-state-recovery | `prompt_rows` | `chunked` | `scan` | `scan` |
| projections-dense | `prompt` | `gemm` (one cuBLAS GEMM a chunk: `repeatable`) | `rows` | `rows` (each prompt row the decode row's call: `exact`) |

With nothing asked each is what it was before the option had an `auto`. The others state what they keep and have one
way:

| Plugin | Slot | Decode | Prompt | Why |
|---|---|---|---|---|
| torch-norms, fused-norms (kernel and its torch fallback) | norms | `row-exact` | `exact` | each row's own reduction, the same formula in both phases (the CPU's sigmoid, SiLU and softplus computed by one formula for every value) |
| grouped-experts | experts | `row-exact` | `exact` with tensor arithmetic, `declared` with the declared one | the declared arithmetic is another precision, so never chosen for a level |
| experts-reference | experts | `row-exact` | `exact` | each token through its experts on its own |
| host-expert-tier | experts | `declared` | `declared` | the host's declared arithmetic |
| topk-router | router | `row-exact` | `exact` | each token's scores and its group ranks summed in a fixed order, the CPU's sigmoid one formula |
| attention-state | kv_cache | None | `repeatable` while a quantized pool keeps fresh chunk keys (`fresh_mib`), None otherwise | it holds the rows; fresh keys are a prompt chunk's own |
| a model built on model-template | model | the lowest its blocks state, None where its own arithmetic is glue | the same | [the model's own blocks](#the-models-own-blocks) |

An engine over one of these that cannot keep the level it is asked is refused with the plugin named, and asks the
level it keeps instead.

<a id="the-models-own-blocks"></a>

**The model's own blocks.** A model plugin built on [model-template](../models/core/model-template/README.md) states
the level of the arithmetic its blocks do outside the slots (`ComposedModel.exactness()`): the lowest a block of its
target's layers states, None where only element-wise glue is its own (adds, products, casts, square roots and tanh,
which give a value the same bits whatever the call holds; the glue's sigmoid is `blocks.sigmoid`, one formula on the
CPU). Where the engine asks a phase above `repeatable` (the model's `rows_alone`) each block takes its strict path:

| Block | Strict path (`rows_alone`) | Relaxed path |
|---|---|---|
| latent-attention | the absorbed per-head products of a prompt row a row at a time, as decoded: decode `row-exact`, prompt `exact` | the chunk's one product: prompt `repeatable` |
| relative-attention | the positional bias a token at a time where row-ops' BF16 product is not there: `row-exact`, `exact` | one product of all the rows: `repeatable` |
| indexed-attention | without the sparse-indexer kernel, every token scored against every block the pool can hold (one shape for every row): `row-exact`, `exact` | the row's own blocks: `repeatable` (the kernel: `row-exact`, `exact` on both) |
| block-attention | prompt rows' gates through row-ops' fused low_rank_gates, as decode rows': `row-exact`, `exact` | the step's products for prompt rows: `row-exact`; without row-ops it states None |
| the transformers fallback | the module called a row at a time: `row-exact`, `exact` | one call over the step's rows: `repeatable` |

The blocks that state no level are named in one place, `blocks.GLUE` (attention, gated-delta, swiglu, moe,
parallel-moe, ngram-rows, pre-norm, sandwich, streams): their arithmetic goes through the slots, whose plugins state
it. model-template's tests hold every block and residual of the library to one or the other. Drafters state nothing:
their rows are drafts, which the target's verify rows decide.

A plugin whose prompt rows run the arithmetic of its decode rows, in an order that never follows the row count,
states its prompt rows `exact`, not `row-exact`: a prompt row then has the bits of the same row decoded, which is
what `exact` asks. fused-norms on its kernel, grouped-experts' tensor arithmetic and host-expert-arithmetic's 16-bit
matrices are such, so an engine of a `strict` run loads over them. `row-exact` is for prompt rows with an order of
their own (a pinned GEMM beside a decode GEMV, the split reader's prompt launch).

Exact is a matter of the operands as well as the order: a prompt row is `exact` only when it multiplies what the
decode row of the same token multiplies, in the decode row's order. A prompt path that quantizes its activations
where decode keeps them in 16 bits (FP8 prompt projections), or a chunked recurrence that reassociates the state
update (the chunked delta rule in prefill), keeps `repeatable` however small its drift, and a plugin states it so
([precision](#precision)).

**The exactness setting.** A user selects an engine in one of two settings, independent of its
[quality mode](RUN_RECORDS.md#quality-modes) (`crit_plugins.exactness.SETTING_LEVELS`):

| Setting | Levels | What it promises | What it costs |
|---|---|---|---|
| `strict` | decode `row-exact`, prompt `exact` | A prompt row has the bits of the same token decoded, and a decode row does not depend on what else the batch holds: the serving checks compare a prefix with its prompt and decoding with prefilling without a tolerance, and Eval holds its honesty check to 1e-3 nats and fails every output difference | The faster prompt paths that reorder or narrow the arithmetic: a pinned GEMM, the split reader's prompt launch, FP8 prompt projections, the chunked delta rule, FP4 experts at each route's own scale (a 4,096-token prefill of an NVFP4 MoE 671 -> 562 ms on an RTX 5090 at `row-exact`; a Qwen3.8-Flash-Next engine at `exact` prefilled and decoded 2 to 3% slower than at `repeatable`) |
| `relaxed` (the default) | decode `repeatable`, prompt `repeatable` | The same request gives the same output; a prompt row may round apart from the decode row of its token and a decode row with its batch. Decoding is judged against prefilling by the drift quantized arithmetic rounds by (crit smoke's decode tolerance), Eval bounds its honesty check and lets output differences that part at a near-tie pass | Bit-for-bit agreement between the served and the scored paths; every real fault (a stale cache, a race, a wrong prefix) still fails |

An engine's configuration names a setting or its own levels (`"exactness": "relaxed"`, or a level per phase), and the
levels resolve in one place (`crit_core.engine.exactness_levels`, `crit_plugins.exactness.setting`): the
configuration's own for a phase it names, `relaxed`'s for a phase it leaves out, and `relaxed` where it names nothing,
whatever its quality mode. `crit run ... candidate` writes the run's setting into every candidate's configuration
([the run's exactness](RUN_RECORDS.md#exactness-setting)), and Core's loader asks the same wherever a package loads
(crit serve, Eval, a package made outside a run), so an engine asks strict's bits only where its configuration or its
run says so. A crit-hub card or run record from before the setting states none; it was measured `strict`, and crit
reads it so (`crit_plugins.exactness.UNRECORDED_EXACTNESS`). The engine's facts label what it keeps (`exactness.setting`, `crit_plugins.exactness.label`):
`strict` when every phase keeps strict's level, `relaxed` otherwise. A strict run refuses a candidate that asks less,
naming the phase and level; a relaxed run takes any levels. An engine whose rows multiply quantized activations can
pass smoke's drift between decoding and prefilling (a Qwen3.8-Flash-Next engine at `row-exact` failed
`decode_matches_prefill` at 0.57 nats; at `exact` it measured 0.0000): in `relaxed` such a gap passes once smoke's
rounding diagnosis shows the prompt path reproduces prefill, stated with the suspect plugins, and Eval's drift budget
prices it ([smoke: rounding or fault](../smoke/README.md#rounding-or-fault)); in `strict` it fails. Through crit 0.27 a
quality mode gave the levels (`exact` in `preserve`, `row-exact` in `speed`); it now sets only precision and the drift
budget.

A `strict` run also judges the speculative match `required` (Eval's `speculative_match` gate: every difference from
plain greedy fails), whatever the run chose: a strict engine's verify rows have the bits of the same tokens decoded,
so its speculative greedy output is its plain greedy output. A `relaxed` run keeps its own choice
([the run's speculative match](RUN_RECORDS.md#exactness-setting)).

<a id="precision"></a>

### Precision

Precision is part of exactness: a row is `exact` only when it multiplies the operands of the decode row of its token,
so a lower-precision prompt path is a lower level, and the exactness setting decides whether an engine may take it.
Within that, the precision of what is summed follows the engine's
[quality mode](RUN_RECORDS.md#quality-modes), which its configuration states:

```json
"quality_mode": "speed"
```

`crit run ... candidate` writes the run's mode into every candidate's configuration, beside its `exactness`, and the
package carries it. Core's loader reads it before any plugin is made (`crit_plugins.kernels.use_quality_mode`), and a
plugin whose precision option is left to choose (`auto`) reads `crit_plugins.kernels.quality_mode()`: in `speed` it
takes the lower precision the mode's budget starts from, in `preserve` the stored one. A precision option may read the
exactness setting beside it (`crit_plugins.kernels.exactness_setting()`, the label of the levels the configuration
asks): `speed` with `relaxed` is a build for the most tokens a second, and starts from 4-bit weights wherever a plugin
re-encodes them. An option set to one way is
that way in every mode, and an engine whose configuration states no mode (one built outside a run, or before the
setting) keeps the stored precision. A precision the mode chooses for both phases (an FP8 head that decode rows
multiply too) keeps the prompt rows `exact`; one for the prompt rows alone lowers them, and the plugin states the
level it keeps, which a `strict` engine refuses.

**KV pages are 8 bits at most in `speed` with `relaxed`.** Every attention read moves an engine's keys and values, so
an engine built for the most tokens a second never keeps them in 16 bits: in quality mode `speed` with exactness
`relaxed`, a KV page stores a key or value in 8 bits at most (FP8 with the checkpoint's KV scales, fp8:row, INT8 or
NVFP4). A KV option left to choose takes 8 bits there, and a pool of 16- or 32-bit KV pages is refused when the
engine loads, naming the rule and the setting (`crit_plugins.kernels.kv_pages_refused`, which attention-state applies
to every pool of keys and values it makes and model-template to its options `kv` and `mtp_kv`), so no candidate,
ablation variant or preflight of such a run serves one. A pool of keys only (a block's index keys) holds no KV pages.
`preserve`, `strict` and an engine that states no mode are not bound. A route whose 8-bit pages fail a check is a
defect to fix in the pages' path, not a reason for 16-bit ones; a strict or preserve build may keep them.

The prompt activations are asked as the levels are. A build plan declares what its candidate's prompt rows multiply
(`prompt_activations`, [the plan](RUN_RECORDS.md#plan)); `crit run ... candidate` writes it into the candidate's
configuration, and Core tells the plugins before any is made (`crit_plugins.kernels.use_activations`). A projections
plugin whose activation option for a stored format is left to choose reads `crit_plugins.kernels.activation(format)`
first and the quality mode only where nothing is asked of the format. Once the plugins are made, Core compares the
engine's facts' `prompt_activations` with what the configuration asks and refuses an engine that serves others, naming
what it serves and the option that chose it, in every process that loads it, so a candidate cannot serve other
activations than its plan declared. An ablation's variants ask none: they measure what other options serve.

```json
"prompt_activations": {"nvfp4": "stored", "fp8": "fp8"}
```

| Plugin | Option | `speed` | `preserve`, or no mode stated |
|---|---|---|---|
| quantized-projections | `head` | `nvfp4` with exactness `relaxed`, else `fp8` | `stored` |
| quantized-projections | `trunk` (every other target matrix stored in 16 bits) | `fp8` | `stored` |
| quantized-projections | `mxfp8_activations` | `mxfp8` (W8A8, the checkpoint's own activations) | `bf16` (W8A16) |
| model-template | `kv` (without the checkpoint's static KV scales) | `fp8:row` | `bf16` |
| model-template | `mtp_encode`, `mtp_kv` (the MTP layer and a drafter's matrices, draft-only) | the smallest re-encoding the projections plugin makes (`nvfp4`, else `fp8`, else as stored: its facts `projections:draft-nvfp4`, `projections:draft-fp8`), `fp8:row` | `bf16`, `bf16` |
| grouped-experts | `activations` | `nvfp4` (W4A4 where the experts carry input scales) | `bf16` (W4A16) |
| grouped-experts | `arithmetic` | each layer on its format's own tensor cores (`fp4`, `fp8`) where it takes them, else `tensor` | `tensor` |
| expert-offload | its device rows (no option) | as grouped-experts' `arithmetic` | `tensor` |

(`mxfp8_activations` `auto` takes the configuration's asked activation for `mxfp8` before either mode's: `stored` is
`mxfp8`, `bf16` is `bf16`.)

The output head is the vocabulary-wide matrix that makes the logits, and every decode step reads all of it. A model
plugin loads it with role `head` (`projections.load(tensors, format, role="head")`). With `head` `fp8`,
quantized-projections re-encodes a head stored in 16 bits to FP8 rows at load (E4M3 codes and one FP32 scale a row,
half the bytes), and from then on it is an FP8 matrix like a stored one, under `fp8_activations` and
`decode_activations`. A head stored quantized stays as stored. The plugin's facts record a re-encoded head under
`head_encoding` (stored and encoded format, bytes before and after, what chose it), and the model plugin's memory plan
counts the head at the bytes it is held in. Three things to know:

- With `head` `nvfp4` (its `auto` in `speed` with exactness `relaxed`) the head stored in 16 bits is re-encoded to
  NVFP4 at load instead (E2M1 codes, an E4M3 scale per 16 values and one FP32 global scale: a quarter of the 16-bit
  bytes). No activation scale is calibrated for it, so it multiplies weight only: 16-bit decode rows, and prompt rows
  in the plugin's `prompt` arithmetic. Its facts' `prompt_activations` say so (`nvfp4` the `prompt` arithmetic where
  every NVFP4 matrix is re-encoded, else the re-encoded roles under `nvfp4_by_role`), and a plan declares them.
- An FP8 or NVFP4 head re-encodes target weights. In a run whose `weights_policy` is `as_stored`, set `head` to
  `stored`.
- A model whose embeddings share the head's tensor keeps its 16-bit table for the lookup beside the FP8 head, so
  there the option saves time and no memory.
- A model plugin with a head option of its own drops it: the library's option does the same with the FP64 encoder.

The other target matrices stored in 16 bits (attention, dense and shared-expert projections a model plugin loads with
a role other than `head`) follow `trunk`: in `speed`, with exactness `relaxed` too, re-encoded to FP8 rows at load,
half the bytes every decode step reads of them and W8A8 prompt rows at the FP8 rate; recorded under `trunk_encoding`.
`trunk` `nvfp4` (weight only, as the head's) is a lever, not relaxed's default: on Qwen4-35B-A3B it took the
drafter-off decode step about 4 % longer than FP8 and prefill 16 % longer. The roles
`trunk_keep` names stay as stored (by default `router`, `shared_gate`, `index_qk`: small matrices whose outputs pick an
expert or a key), and so does a matrix whose shape cuBLASLt's FP8 does not take (`trunk_kept`). Like the head these
are target weights: where `weights_policy` is `as_stored`, set `trunk` to `stored` too.

The KV pages follow the mode where the checkpoint gives no static scales (`kv: auto`: FP8 with them in both modes,
else `fp8:row` in `speed`), and so does the MTP layer, which only drafts: the target verifies every draft, so its
precision changes no published token, only how many drafts are accepted. NVFP4 and FP8 experts run their stored
activations and their own tensor cores in `speed`.

In `preserve` an FP8 head is a precision change like any other: set `head` to `fp8` and measure it.

MXFP8 matrices multiply the activations the checkpoint declares for them (`mxfp8_activations` `mxfp8`: each 32
inputs of a row in E4M3 under a shared power of two) in `speed`, where a quantized format's prompt rows start at its
stored activations and a run's plan declares them so, and 16-bit activations (`bf16`, the stored weights exact)
otherwise. The plugin's facts say what the option became under `chosen`.

### When two plugins only pay together

Plugins in different slots that depend on each other say so with facts: a KV format provides `kv:fp8-paged`, the
attention kernel that reads it needs it. When two techniques only get fast fused, for example a dequantizing
attention kernel that reads the KV pages directly, they become one plugin that fills both slots, and its
`reference` names the separate pair. Its tests compare it with them:

```python
from crit_plugins.testing import PluginTestCase


class FusedTests(PluginTestCase):
    def test_it_equals_its_reference(self):
        fused, reference = self.assemble(), self.reference()
        for batch in fixed_batches():
            self.assertClose(fused["attention"].run(batch), reference["attention"].run(batch), atol=1e-3)
```

## The engine

An engine package is a folder of two things: `plugins/` (its plugins: its own at `plugins/ID`, a copy of a library
plugin where `crit plugins add` puts it, `plugins/CATEGORY/ID`, with `plugins/plugins.json` marking the folder) and
`configuration.json`, whose `plugins` names the plugin of every slot:

```text
package/
  plugins/
    plugins.json
    qwen3_5-model/            fills model, requires recurrence
    fp8-paged-attention/      fills attention
    fp8-pages/                fills kv_cache
    nvfp4-gemm/               fills projections
    gated-delta-scan/         fills recurrence
    device-sampler/           fills sampler
    eagle3-drafter/           fills drafter
    memory/device-placement/  fills placement
  configuration.json
```

```json
{"plugins": {
  "use":     {"model": "qwen3_5-model", "placement": "device-placement", "projections": "nvfp4-gemm",
              "attention": "fp8-paged-attention", "kv_cache": "fp8-pages", "recurrence": "gated-delta-scan",
              "sampler": "device-sampler", "drafter": "eagle3-drafter"},
  "base":    {"attention": "sdpa-attention", "kv_cache": "bf16-pages", "drafter": null},
  "options": {"eagle3-drafter": {"width": 6}}
}}
```

`use` gives the plugin filling each slot (a fused plugin is named in every slot it fills, `null` leaves an optional
slot empty). `base` gives each slot its plain choice, the plugin an ablation falls back to when it switches the
slot's plugin off: `null` for a slot the engine can run without, and by default the plugin in use for a slot every
engine fills or a plugin in use requires (its manifest's `requires` and `requires_when`), which the ablation then
never switches. `options` sets plugins' options. A base is a plugin the engine
serves, so it runs on the device too; a base that cannot load (16-bit weights of a model that only fits quantized)
leaves its slot's plugin unmeasured and, since the `base` variant fails with it, every plugin's `alone`.

The package has no entry of its own. Core's loader, `crit_core.engine.load(package, model)`, is the one way an
engine runs:

1. It reads the selection (the run's configuration over the package's, so an ablation's variant is a selection
   too) and the facts plugins need: from the checkpoint's `config.json` its `model_type` and `architectures`
   (`model_type:qwen3_5`, `architecture:...`) and how its matrices are stored (`stored:plain`, `stored:nvfp4`,
   `stored:fp8`, `stored:mxfp8`, `stored:mxfp4`, `stored:awq`, ...; a checkpoint of mixed formats has each format its
   layers use; `crit_core.engine.stored_facts`), and from the device its kind
   (`device:cuda`) and, for CUDA, its compute capability (`cuda:sm_120`) and tensor-core formats (`cuda:bf16`,
   `cuda:fp8`, `cuda:fp4`; `crit_core.engine.machine_facts`, from a crit eval probe device file or `nvidia-smi`).
   `crit run candidate` and `package` check against the run's device file. A fact Core cannot read is left out,
   so a plugin that needs it does not fit.
2. It checks the selection as a whole engine on the device its model plugin names (`check(..., device=)`): every
   required slot filled, every plugin's needs met, every plugin running on that device.
3. It creates the plugins (`assemble`), the model plugin last, with a `LoadContext`: the package, the checkpoint
   (`model`, `config`), the configuration, the served context (`context_tokens`), the device, whether the engine
   drafts, and under crit serve its model context (`serving`: verified model files, device leases that stay loaded
   when the engine is built again). `context.cache` is a folder for files a plugin can build again from the
   checkpoint and reopen at the next load (expert-offload's bundle store): the `CRIT_PLUGIN_CACHE` environment
   variable's, which crit run sets to `.plugin-cache` in the run's folder and crit serve to `plugin-cache` under
   crit's cache home (`CRIT_CACHE_HOME`), unless it is set already (empty: none); `crit run stop` removes a run's
   folder. It is None where no host gave one, and a plugin then keeps nothing between
   loads. `context.policy` is the engine's policy ([crit_plugins.policy](../inference/core/python/crit_plugins/policy.py)):
   what its configuration asks of its plugins (the kernel tuning, the decisions record, the exactness, the quality
   mode, the prompt activations) and the cache folder. The functions plugins call (`crit_plugins.kernels.asks`,
   `allows`, `quality_mode`, `activation`, `tuning_file`, `load_kernel`, `crit_plugins.decisions.settle`) answer
   from it: Core activates it while the engine loads and around every call it makes into the engine's plugins after
   (each step, admission, commit, retirement and score on the engine's worker, `prepare`, `telemetry`, `close`), and
   the host's worker pool carries it into its tasks. So two engines in one process (crit serve's host building the
   next engine, ablation variants, `crit eval ab`) never see each other's policy. The `use_*` functions set the
   active engine's policy, and outside any engine the process's own (a test, a quick try).
4. It refuses a model plugin that cannot batch (`crit_plugins.model_problems`) or falls short of what every engine
   serves (`crit_core.engine.serving_problems`): token log-probabilities with 20 alternatives, fixed-text scores
   (`scoring`, `query_scoring`, `replay`), Core's sampling fields (`temperature`, `top_p`, `top_k`, `min_p`, `seed`,
   plus the ones its sampler provides as `sampling:penalties`, `sampling:logit_bias`, `sampling:min_tokens`) and,
   when the selection drafts, plain decoding on request (`plain`).
5. Once every factory has run, it hands torch's cached, unused device memory back (the load's temporaries,
   [memory](#memory)) and runs the model plugin's object on Core's concurrent runtime (`crit_core.native.StepEngine`
   over the `crit_core_steps` library, `CRIT_CORE_STEP_LIBRARY`, which exports Core's engine C ABI), whose
   facts carry `{"plugins": use}` and the plugins' own facts ([facts and telemetry](#facts-and-telemetry)). A model
   plugin with `native_rounds(library)` hands Core its captured decode rounds as the engine opens.
6. It checks that the engine is its plugins. Every plugin's factory got the other slots' plugins behind counting
   proxies (`crit_plugins.observe`: a call to a plugin, or to an object its methods made such as a KV pool or a
   loaded matrix, counts for its slot). The model plugin must have asked the placement plugin where its tensors live,
   and one short greedy request must reach every computing slot of the selection (`slot_problems`): a call through
   its proxy, or a replay of a captured graph whose capture called it (a decode round's, a native round's, a prompt
   chunk's: the round driver and the prompt graphs note the slots each capture called and count every replay as one
   call of each). A model plugin that does a slot's work itself, and fills the slot with a plugin it never calls, is
   refused. The same request is then kept to one token its greedy choice is not: a model plugin whose rows do not
   hand Core's mask to the sampler is refused too, since no constrained reply of it would keep to its language. On
   CUDA, last, the device memory the engine holds after those requests must stay within what its placement plans put
   on the device (`crit_core.engine.plan_problems`). Once the checks pass the proxies leave the hot path: every proxy
   a plugin keeps (in its attributes, containers, closures, partials, torch modules and the objects it made) is
   replaced by its target (`Assembly.unobserve`), and one held where Core cannot reach it passes calls through,
   counting nothing.

Loading compiles a package's plugin modules from their source and never writes or runs bytecode beside it, so a sealed
package keeps and runs the bytes its manifest lists, even when a script without `-B` loads it.

A crit engine is its plugins, run through Core's loader, and nothing else. crit serve reaches the engine through Core's
resident adapter (`crit_core.engine.resident`, chat-resident-v1) and crit-eval through Core's eval-v1 adapter (`crit
eval run --package DIR`, `crit_core/eval_adapter.py`); both serve the same engine, and what it serves is Core's to say
(`crit_core.engine.capabilities`). crit serve serves a run's candidates, the engines `crit pull` installed and the
routes of an engine `crit engine add` grew from sealed candidates, nothing else: a package becomes servable as a run's candidate (`crit run ... candidate` and `package`), which `crit run ...
eval` and `crit run ... serve` serve before it is sealed and crit serve once it is ([serving](SERVING.md)), so an
engine measured outside a run, a proof of a model's plugins among them, is built and sealed through crit's run tools
too. `crit run candidate` and `crit run package` check every source and package with `check_package` before they
record it, without running any of its code, and refuse anything else.

crit serve's `/v1/models` card carries the facts in `engine_facts`, and the ablation checks them to know the engine
runs the variant it was given. A package keeps its plugins in `plugins/`, grouped by category as
crit's library groups them (`plugins/attention/softmax-attention`): they are part of its bytes, like the rest of its source, so a plugin from another engine or
from crit-hub is copied in.

### An engine of routes

An engine grows per model instead of being built again for each one. Each model it serves is a **route**: what a
package is today, the files of the sealed package its run measured (its plugins, their `_sources`, its kernel tuning,
its decisions record and its `configuration.json`) with the checkpoint and the limits it serves at. A route's
**digest** is the hash of its configuration and of every file it pins, by path and SHA-256, so a route names the exact
bytes it was measured on. The engine keeps every route's files once, in a pool addressed by their SHA-256:

```text
engine/
  engine.json                       its name, the GPU it is built for, each route's digest, the default route
  pool/<sha[:2]>/<sha256>           every file any route pins, stored once, read-only
  routes/<model>/route.json         a route: its files, digest, checkpoint, limits, origin (run, candidate, package)
  .routes/<digest>/                 a route materialised as a plain plugin package, built again at will
```

Core's loader stays single-model. crit serve picks the route for the request's model, materialises it as a plain
package (hard links into the pool, checked byte for byte) and loads it with `crit_core.engine.load(package, model,
configuration)`, so rule 2 of the charter holds per route: one plugin per slot in every route. A one-route engine is
exactly a package: the route's digest is the package's (`crit.engine.routes.package_digest`), and `crit engine export`
writes a route back out as a standalone package. A package's own `manifest.json`, a record about it, is no file of
its route.

```sh
crit engine add someone/grown --workspace runs --run RUN [--candidate ID] [--as MODEL]
crit engine add someone/grown --package DIR --model CHECKPOINT --context TOKENS [--as MODEL] [--device PROBE]
crit engine show someone/grown
crit engine remove someone/grown MODEL
crit engine export someone/grown MODEL OUT
crit engine status someone/grown [--library] [--fit [--device PROBE]] [--workspace WORKSPACE]
crit engine upgrade someone/grown MODEL OUT [--plugin plugins/ID] [--from ROUTE]
crit engine upgrade someone/grown MODEL --run WORKSPACE [--plugin plugins/ID] [--from ROUTE] [--approved-by NAME]
crit engine upgrade someone/grown MODEL --finish --run WORKSPACE [--candidate ID]
crit engine list
```

`ENGINE` is a folder, or `OWNER/NAME` in the engine store (`--store`, default `PROJECT/engines`), which crit serve
`--engine OWNER/NAME` serves ([serving](SERVING.md#installed-engines)); the first `add` makes it. A run's sealed
candidate (its selected one unless `--candidate` names another) becomes a route with the run's checkpoint, the
manifest of its files, its context and headrooms and the GPU of its device file; a package becomes one with the
checkpoint `--model` names (every file hashed), the context `--context` gives, settings.toml's headrooms and the GPU of
`--device` (else settings.toml's device), after `check_package` finds it an engine for that checkpoint. A route is named
by its model as crit-hub names a checkpoint (`--as`; default the model id of the engine's route of that checkpoint
where it has one, so `--replace` finds it, else the checkpoint folder's name). In a store, a checkpoint or
drafter in the store's `models/` and the store's engine a run built onto are recorded by their store folders, never by
an absolute path, so a moved store still serves; a checkpoint outside the store keeps its path. The compiled kernels the run
kept beside its sealed package (`crit plugins compile PACKAGE --out RUN_ROOT/compiled`) join the route as its
`compiled/`, so its first start on a machine like the run's compiles nothing; the sealed package stays as it is and
the route's origin records what was carried.

A model may have several routes side by side, each its own run and certification: a `fast` route measured for speed,
an `exact` one in preserve mode, a long-context one. `--route NAME` names one; its key is `MODEL:NAME` (its folder
`routes/MODEL~NAME/`, as a Windows file name holds no colon), while a model's unnamed route is keyed `MODEL`. Named
routes share the pool's bytes like any others and follow the same growth rule; `remove`, `export`, `upgrade` and
`status` take the route's key.

The growth rule: adding a model adds a route and may add files to the pool, and never changes a byte another route
pins. crit checks it by comparing every other route's digest before and after the merge and refuses the merge
otherwise, so a route's certification can never be invalidated by a model added later. A model-specific change to a
shared plugin is a new plugin that `extends` it, and a newer library version of a shared plugin is a second set of
bytes in the pool that only the new route pins. A model that has a route keeps it: a new version of it is a route
upgrade, `--replace`, made after its candidate's checks and Eval, and the new route records the digest it
replaces. `crit engine remove MODEL` drops the route and deletes every pool file and materialised package no other
route pins.

A route's per-GPU layer is one GPU, since kernel tuning, measured decisions and compiled kernels belong to the GPU they
were swept and measured on: its tuning tables (the folder configuration `kernel_tuning` names), its decisions record
(configuration `decisions`, else `decisions.json`) and its compiled kernels (`.so`, `.cubin`, `.ptx` and their kind,
`crit.engine.routes.gpu_layer`). The rest, its plugins, their sources and its configuration, is portable. The engine
records the GPU of its first route; a route measured on another GPU is that GPU's version of the route, keyed
`MODEL[:NAME]#GPU` (`#rtx-4090`), beside the original and under the same growth rule. crit serve serves each route in
its version for the machine's GPU (settings.toml's `device`; no device, the original), and refuses one with no version
for it, naming the port. `crit engine port ENGINE ROUTE OUT [--device PROBE]` writes the route's portable part, every
file but its per-GPU layer, with a configuration that names no kernel tuning and no decisions record, so it loads on
the new GPU with the kernels' default knobs; `crit run create --onto ENGINE` on that GPU, for the route's checkpoint,
is the port run, which starts from that part ([onto engine](RUN_RECORDS.md#onto-engine)): the same plugins, the
kernels swept again, the decisions recorded again, `crit serve --check` and a certified Eval, then `crit engine add`.

Routes pin their own plugin versions, so a route added later may pin a newer version of a plugin an older route
shares. `crit engine status` says, per route, which plugins it pins (`plugins/<id>`, and `plugins/_sources/<folder>`
for code they import) are the pool's newest version (the bytes of the most recently added route that holds the plugin)
and which lag, with the route that holds the newest and the files an upgrade would touch, and which other routes pin
the same bytes; `--library` adds how each route's plugins stand to crit's library, as `crit plugins status` says for
a package. A route that lags keeps serving its pins. Moving it is a deliberate, staged step: `crit engine upgrade
ENGINE MODEL OUT` writes the route's package with the lagging plugins (or only those `--plugin` names) replaced by
the newest version, and prints the steps that follow. The package becomes a new candidate in the route's run, whose
parent is the certified one; its plugin tests and `crit serve --check --data` take minutes, `crit eval ab` compares it
with the route, and a certified Eval runs only when the card's numbers should change. Then `crit engine add ENGINE
--run RUN --candidate ID --replace` moves the route, which records the digest it replaces. `crit engine upgrade
ENGINE MODEL --run WORKSPACE` makes it a candidate of the route's own run instead
([feeding an improvement back](#feeding-an-improvement-back)).

`crit engine add --run` keeps the run's measurements that hold for the route in the engine's `measurements/`: the
Eval, `serve --check` and A/B of its package, and the plugin tests of the plugin closures it pins
([reusable measurements](RUN_RECORDS.md#reusable-measurements)). `crit engine status` counts, per route, the kept
measurements that hold for it as it is; `crit engine upgrade` says what the upgrade invalidates and what it keeps:
the route's Eval, check and A/B go with its digest, a plugin's tests only where its closure changed, and every other
route keeps all of its.

#### Feeding an improvement back

A route built later often improves a plugin the engine's older routes share: the second model's run tuned a sampler, a
kernel or a scheduler, and measured it. That improvement can go back to every route that pins the plugin, so each
model the engine gains can make its other routes better. `crit engine status` names it: per route, `offers` lists each
plugin another route holds in other bytes, the route it comes from, the version (the sha of its files) and that
route's evidence for it (`crit.engine.improve`): the Eval and A/B kept for that route as a whole, the plugin tests of
that version's closure, and the rows of the ablations its run kept (`candidates/ID/logs/ablation-*.json`) that name the
plugin, with the change it made in that engine. An offer is `measured` when it has evidence, `unmeasured` when it has
none (a newer version is never an improvement by being newer), and `declined` when this route already took that version
on that evidence and did not qualify; new evidence offers it again. `improvements` names the measured offers. `--fit`
checks each offer without the GPU: the route's package with the other version, Core's `check_package` against the
route's checkpoint and the device (`--device`, else settings.toml's).

`crit engine upgrade ENGINE ROUTE --from SOURCE --run WORKSPACE` makes the improvement a candidate of the route's run,
under crit run's rules. It writes the route's package with SOURCE's versions of the plugins they differ in (or those
`--plugin` names) into `work/upgrades/`, copies SOURCE's evidence beside it, and writes the plan: `upgrade`, the route (its candidate takes the certified Eval whatever its rung), a lever per swapped
plugin (`upgrade-ID`), its change cited `measured:` from the copied ablation where one measured it, an estimate of no
change otherwise (said in the result), and a forecast moved from the parent's newest Eval by the measured changes. The
parent is the route's candidate. The plan is recorded through crit run's own checks (`crit run plan`); one they refuse
(the parent not on the ladder, a review owed, a lever without a measured change where one is needed) stays as a draft
beside the package, with the refusal and the step that records it once completed. A recorded plan becomes the
candidate, and `crit run next` names its steps. The candidate takes a budgeted candidate: a run that is stopped or has
used its segment's budget takes one only with the user's approval, `--approved-by NAME`, which opens a segment of one
candidate (`crit run resume --candidates 1`) and records who approved it; without it the result says so and records
nothing. The engine's `upgrades/ROUTE.jsonl` records each upgrade started and finished.

The candidate's measurements reuse what still holds ([reusable measurements](RUN_RECORDS.md#reusable-measurements)):
the plugin tests of every plugin whose closure the swap leaves unchanged. The swapped plugins' tests, `crit serve
--check` and every Eval part are measured again, as each of them measures the loaded engine and the swap changes it;
the result's `measurements.reuse` says which. The normal certified Eval rules decide whether it qualifies.

`crit engine upgrade ENGINE ROUTE --finish --run WORKSPACE` closes it. A plan crit run refused at the upgrade, completed
and recorded by hand, keeps its `upgrade` field, and its candidate is the one finished. Once the candidate is selected in its run, the
route moves onto it, as `crit engine add --replace` does: the route records the digest it replaced, and its origin's
`improved_from` names each plugin, the route it came from and its version. A candidate sealed without qualifying leaves
the route as it was and is recorded `not_qualified` with the versions and the evidence it was judged on, so status
does not offer them again until new evidence arrives. A candidate still open is told its next step.

### Memory

The placement plan is the placement, not advice: the model plugin plans every tensor it keeps on the device (weights,
KV, state, an optional draft-only copy) through the placement plugin, and on CUDA the loader refuses an engine that
holds more device memory after its first requests than its plans and the plugins' declarations put there
(`plan_problems`, with `PLAN_SLACK`, 5% and 64 MiB, for small tensors). The device bytes a plan is given are
`crit_plugins.device.free_device_bytes()` (the device memory's `free(release=True)`): the free memory after torch's allocator hands back what it caches for
nothing, since a model plugin that re-encodes or converts weights before planning its pools leaves those temporaries
cached, and `torch.cuda.mem_get_info` alone counts them as taken (one engine's KV pool refused to fit for it). Where
a request's temporaries end (a prompt's last chunk, a long score), the engine's step plan (`context.steps.release()`,
[step settings](#step-settings)) hands the cache back only when the device has less free than the next step needs (the
headroom and the step arena, `crit_plugins.device.release_cached_under` below that), so one request's cached blocks
leave room for the next one's without a release, and its wait on the device, after every step. Three things keep
the plan's count honest:

- **Declared memory is measured.** A plugin's `memory(context, options) -> {"device", "host"}` declares the workspaces
  its factory allocates when it is made. The loader measures each factory's device growth while it runs
  (`crit_plugins.assemble.device_bytes`: torch's allocated bytes on CUDA, read without initializing it), less the
  device bytes of the placement plans made meanwhile. A declaration counts as planned only up to what the factory was
  measured to take (`Assembly.declared_device`), so a workspace declared and never allocated covers no other memory,
  and a plugin that takes more than it declares (beyond `DECLARED_SLACK`, 5% and 64 MiB: small tables, rounding, a
  math library's workspace per stream) is refused, the error naming the plugin, its declaration and the measurement.
  On a device whose memory Core cannot read, a declaration counts as given and the plan check names the plugin.
  Declare what the factory allocates: a workspace allocated only when an optional kernel loads is declared then, not
  otherwise, and one allocated at the first request belongs in a placement plan. `crit plugins test` runs the same
  check through `PluginTestCase.assemble`.
- **The load's temporaries go back.** Once every factory has run, the loader hands back the device memory torch's
  caching allocator holds for nothing (checkpoint conversions, warm-ups; `crit_plugins.assemble.release_cached`, CUDA
  only), before the engine opens and its captures are measured and before the plan check, so neither sees memory the
  engine does not keep. The engine's telemetry reports the device memory allocated and reserved at each step of the
  load (`"load"`: `made` after the factories, `released_cached`, `opened` after the release, `warm` and
  `released_after_warm` after the warm requests, `checked` after the first requests; None where the device's memory
  cannot be read), each with `other`: the device memory neither torch nor an elastic range holds and that is not
  free (the process's CUDA context, libraries, modules and graphs, and other processes), so what a stage took
  outside torch shows.
- **The start is timed.** The loader times each step of the load and each plugin's import and factory, and counts what
  the load added to the kernel and plugin caches (`crit_core.start`); the telemetry's `load.start` carries it (cold
  when the load built anything). A plugin builds or computes something at load once: what a warm start would do again
  belongs in a cache (`context.cache`, crit's kernel cache), so a warm start stays within its 30 s budget, which
  `crit run serve --check` fails (`start_time`, [the start](SERVING.md#the-start)).
- **Captures are planned.** Core's round driver and prompt graphs measure the device memory their captures take (the
  warm-ups' lasting allocations, the graph pools, the capture stream's workspaces) and plan it through the placement
  plugin as their own entries, `"rounds:captures"` and `"prompts:captures"`; a placement that puts them off the device
  refuses the captures. A model plans no fixed capture workspace of its own.

**The device's memory.** Every byte of a device is somebody's, and one object knows whose:
`crit_plugins.memory.of(device)`, the same for Core and for every plugin (a plugin's factory also finds it as
`context.memory`). Core's loader and the plugins read and move device memory through it and nowhere else.

- **Readings.** `total`, `free()` (the driver's free bytes, and never more than the card has left by its own
  count, `card_free`: on Windows and under WSL the driver's reading is the process's budget and does not see
  other programs; blocks torch's allocator holds unused count as taken),
  `torch()` (its allocator here: allocated, reserved, and `unused`, the whole blocks nothing uses and
  `release()` hands back; the empty segments of captured graphs' own pools are not among them), `release()`
  (hand those back; `release(below=n)` only when fewer than n bytes are free), `mark()` and `peak()` (the most
  torch held since the mark: what a step took at its peak).
- **Elastic ranges.** `elastic(owner, name, max_bytes)` reserves an address range and backs it granule by granule
  through the driver's virtual memory API: `grow(n)` and `shrink(n)` back more or less of it while every address
  stays, so a tensor over it, a captured round and a kernel's arguments stay valid; `back(first, end)` and
  `release(first, end)` back it in places. `elastic_ranges` says whether the device and driver have the API; a
  plugin keeps one fixed allocation where they do not. `back(first, end, host=True)` backs granules from host
  memory, which the driver pins and maps into the range: kernels read and write them at the same addresses, over
  the link and at no device memory (a range's `host_mapped`, its `host` bytes in the report).
- **Paged ranges.** A pool's units are what its sequences take as they come: a KV pool's pages, a state pool's
  sequences. `paged(owner, name, nbytes, planes)` is an elastic range of planes (a layer's tensor each: first
  byte, bytes a unit, units) whose units are backed together: `back(units)` asks the givers first and says
  whether the device had the memory, `trim(units)` gives back what lies past and lets the givers grow into it.
  A range made with `host_bytes` may back units from host memory when the device has none (`back(units,
  host=True)`): attention-state's `host_pages_mib` serves a context the device does not hold that way, exact
  and at the link's rate, instead of refusing it.
  attention-state's and the recurrence plugins' `elastic` option put their pools on it, so a pool sized for the
  longest context and every sequence at once takes device memory only for what is open.
- **Growing buffers.** A workspace a plugin makes for each call shape it meets (a prompt chunk of every size)
  adds up, and a captured graph keeps each one's address for good. `growing(owner, name, max_bytes)` is one
  buffer at a fixed address: `take(nbytes)` backs its first `nbytes`, the givers making room first, and returns
  that prefix. Calls of one stream run one after another, so the shapes share its rows and cost the largest's
  bytes, not their sum. An engine's scratch is one.
- **Scratch.** What a call only computes in (a kernel's partial sums, route rows, a decoded tile) and nothing
  reads once it has returned is scratch, and an engine's calls run one after another on its stream, so they all
  compute in the same bytes. `context.scratch` is the engine's (`crit_plugins.memory.Scratch`, made by Core's
  loader and closed with the engine; `memory.scratch()` makes one for code that runs without an engine):
  `take(nbytes)` gives the first bytes of one growing buffer, `take(a, b, ...)` a call's buffers together. A call
  takes its scratch every time it runs, all of it in one take, and holds nothing there across calls: the next
  call's take is the same bytes. The scratch therefore costs the engine its largest call's bytes, where a
  workspace per plugin costs their sum, and its address never moves, so a captured call keeps it. It grows
  outside captures only (a capture's warm-ups take a call's size first; a take that would grow it inside a
  capture raises). `crit plugins test` runs with `CRIT_SCRATCH_POISON=1`: every take then hands out bytes
  filled with 0xFF (NaN as a float, -1 as an index), inside captured graphs too, so a call that reads what an
  earlier call left there fails its test. A plugin keeps a buffer of its own only for what outlives a call
  (state, results, tables). The split-KV reader's partials, the sampler's launch scratch, the route rows of
  expert-offload's and heterogeneous-expert-dispatch's device part and quantized-projections' tile activations
  and partial sums are taken from it.
- **State is read where it lies.** A pool's rows are its own (KV pages, index keys, recurrent states), at the
  slots its sequences hold. A kernel takes the pool's store and the slots (`layer_pages(layer)` and a reservation's
  or `slots_at()`'s slots, as the attention reads KV through page tables) and loads what it needs from there. A
  gathered copy of a sequence's rows for a kernel to read is a buffer the size of the state, written every call,
  and inside a captured graph it stays in the graph's pool for good: on Qwen3.8-Flash-Next the gathers of whole
  sequences' index keys were 146 of the 174 MiB the largest round's graph took.
- **The ledger.** A plugin that can give memory back is a giver, `give(name, release, regrow)`: it releases at least
  what it is asked and grows into the room it is told. What stays free is the device's to say (the headroom and a
  step's room, below), and a giver's own `keep` only adds to it; whoever is about to take device memory it cannot do
  without calls `need(bytes)` first, and the givers release what the device lacks to hold those bytes with what is
  kept still free; `settle()` lets them grow back down to it.
- **One eviction order.** Each giver has a rank (`give(..., rank=)`: `IDLE`, `COPIES`, `WORK`), and `need()` asks
  the lowest first: kept prompts no prompt reused for a minute (Core's prompt cache over elastic pools, `IDLE`), then
  an expert cache's slots (`COPIES`), then prompts kept for a conversation's next turn (`WORK`). A giver that grows
  back says whether it would take more (`hungry=`), and a settle that finds no room for it has the `IDLE` givers
  give it a slice. The device's report counts what each giver released and regrew (`givers`), so a request's share
  is the difference of two reports.
- **The headroom.** The device keeps the run's VRAM headroom free at every moment (`memory.headroom`): Core's loader
  sets it from the configuration's `vram_headroom_bytes`, which `crit run ... candidate` writes into every candidate
  from the run (`crit_plugins.memory.HEADROOM`, crit Eval's 0.25 GiB, where a configuration names none), and no
  plugin option sizes or tunes it. The run's device-memory checks read it at every step's peak. Nothing is taken from a
  giver while the device has room. A settle is bounded: backing device memory costs the driver time by the granule
  (a second for two gigabytes under WSL), a settle runs inside a step's frames, and a step must end inside the
  cancel grace. So `settle()` grows the givers back 64 MiB at a time for 50 ms at most and says whether more is
  left (`owed`); the next steps' settles go on, and while memory is owed Core's `watch()` asks the engine for a
  step of its own, as it does for another program's memory (below).
- **Load, then serve.** While an engine loads, what its plugins left free at their creation is the load's (graphs,
  workspaces, first prompts) and `settle()` does nothing. Once the warm requests ran, Core calls `serve()`: torch's
  unused blocks go back to the driver and the givers take what is left. No plugin is called for it.
- **Other programs.** The device is not the engine's alone. When a desktop or another process takes memory while
  the engine serves, nothing in the engine asked for it, and under WDDM the driver then moves allocations to system
  memory without an error. Core calls `relieve()` before each step it runs: where less is free than the givers
  keep, they release the difference at once, and when what other programs hold has grown since the last look they
  wait five seconds before `settle()` lets them grow back. The report counts it (`outside`). A tier of copies
  loses speed by this and never a token. Rounds Core launches without the engine's Python run no step: a
  thread of Core's (`watch()`) reads the free memory five times a second and, when it fell under what the givers
  keep, asks the engine for a step (`NativeRounds.ask_step()`): the next decode step then runs through `step()`
  once, where `relieve()` gives the memory back, and the rounds go on.
- **The census.** When the load is over Core walks the plugin objects and counts each live tensor of torch's
  allocator for the plugin whose code made the object holding it (`census(plugins)`). The engine's telemetry
  carries the device as it stands (`"memory"`, from `report()`): free, torch's allocator, each elastic range's
  backed bytes, each plugin's bytes, the largest tensors one by one (`tensors`: plugin, bytes, shape and dtype,
  so a table a pass gathers a few rows of, or a pool sized past what is served, shows by its shape), what captured
  graphs' own pools hold (torch keeps a pool for its graph's replays, in use or not), what no plugin object holds,
  and what is neither torch's nor a range's nor free (the CUDA context, other processes, a desktop). The walk
  (`holdings(plugins)`) starts at the plugin objects and at the globals of the plugins' own modules, so a buffer
  a module keeps for all its objects is its plugin's too.
- **One pool for an engine's graphs.** A captured graph's temporaries live in a memory pool torch keeps for its
  replays. An engine's graphs never run at once, so they share one: `context.graphs`, the engine's pool, which
  Core's round driver and prompt graphs capture into by default (they find it through the factory's `parts`).
  Each capture reuses the bytes of the temporaries captured before it, so the pool holds far less than their
  sum (four rounds' pools of 494 MiB became one of 270 on Qwen3.8-Flash-Next, where the largest graph alone
  takes 174), and after the load nothing a replay touches is allocated again. It asks one thing of the plugins: a tensor made inside a capture that anything
  reads later is kept for good, never dropped or replaced (`share_pool=False` gives a driver's graphs pools of
  their own). Pools are made through `pool(owner, name)` and captures run inside `capturing(pool)`, so the
  census lists each pool's bytes by name (`pools`: `core/graphs`, `captures/matrix workspaces`).
- **Steps that allocate.** `made()` counts the allocations torch's allocator has made on the device. A step that
  only replays graphs makes none, and Core holds an engine to that where asked: with
  `CRIT_CORE_STEP_ALLOCATIONS=0` a step that allocates on the device once the load is over ends the engine
  with the count, and a probed engine (`CRIT_CORE_STEP_PROBE=1`) reports each kind of step's allocations in its
  telemetry (`core.probe`: `allocations`, `most_allocations`). Native rounds run no Python and allocate nothing.
- **The audit.** The census says who holds a byte; the audit says what the engine does with it.
  `crit plugins memory PACKAGE --model MODEL` loads the engine in process, serves two short prompt sets of its
  own and fingerprints every page of the device memory the process holds before and after
  (`crit_plugins.audit`): torch's blocks and every backed granule of the elastic ranges, read by the engine's own
  thread as a request ends, before its sequence closes (`StepEngine.audit`). It reports each buffer
  by the plugin and attribute that hold it with the bytes the workload wrote, how far into it the writes reach
  and what stayed zero, and draws the verdicts that are certain (dead: all zero at every reading; oversized: a
  part never written) apart from those that are not (unchanged bytes that hold something: weights, a table, or a
  workspace only the load wrote). The bytes Core knows to be scratch (a capture's temporaries, growing buffers)
  it fills with a mark first, so there every unwritten byte is certain, and a greedy reply repeated after the
  workload must come out the same. Each graph's pool is listed with the allocations its captures made, by the
  code that made them (`record()` turns torch's allocation history on for the audit's load), each paged range
  with the units backed and written, and each kind of step with its graph replays, allocations and transient
  peak. It needs nothing from the engine's plugins. Run it when a plan is about device memory (a larger expert
  cache, a longer context, a workspace to shrink) and after a change that adds a buffer; its verdicts hold for
  its workload, one request at a time, which the report states.

Some memory is worth more in use than in reserve: a device expert cache hits more with every slot it has, yet a
prompt step needs room for its temporaries, and under WDDM (Windows, WSL) an allocation past the device's memory
does not fail: it moves to system memory, and every kernel that reads it slows down. So that such a plugin holds
every byte the requests in flight do not need and none they do, the device's memory frames every step Core runs,
and Core also tells the plugins:

- **Core allocates every byte a step takes.** Core's step engine runs each step's `step()` and `score()` in the
  device's step pool (`crit_plugins.memory`'s `step_pool()`: a torch memory pool whose segments come from Core's
  allocator, a small library built at load and handed to torch's pluggable allocator), which makes a segment where
  the device has the bytes free and logs it; the device's ledger counts the log at every step frame (no Python runs
  inside torch's allocation, so no thread reading torch's allocator can deadlock a step). The givers keep free the headroom and the step arena (`memory.arena`: the most a
  step took while the engine loaded, whose warm requests run the largest prompt and score steps, a prompt and a text
  scored with 20 alternatives as long as the longest chunk a prompt-step budget gives, or the model's own word for
  its deepest step, info's `step_bytes`, whichever is more; a step a plugin runs at load to measure it, such as a
  calibration's chunk at the deepest position, runs as Core's measured step, `memory.measure(run)`, and counts too;
  where it runs out of device memory the givers make room and it runs again),
  less what the steps hold of it now: a step's temporaries live there, so nothing is forecast, nothing is
  made room for during a step, and no plugin asks the ledger before a temporary. A segment past the arena is lent
  from free memory and counted (`overflows`), one that leaves less than the headroom free is counted (`breaches`),
  one the device does not have is refused (torch's out-of-memory error); the device's report carries the counts
  (`steps`, counted from the moment the engine serves, the load's own apart under `load`), and `crit run serve
  --check` fails `step_memory` on any segment refused, past the arena or past the headroom over its requests. The
  headroom is judged by the engine's own use: each serving segment's free bytes are kept with the memory outside the
  engine then (`segment_memory`, `outside_at_serve`: the driver, other programs on the card), and the check counts
  what other programs took past the least they held as still free.
  Once no prompt is in flight the pool retires and its segments go back to
  the driver; a tensor a step made and a plugin keeps holds its segment, counted as the engine's (`retired`).
- **The prompt-step budget.** A model plugin that chunks its prompts asks Core for a chunk's rows
  (`context.steps.budget(chunk, prior=...)`: `crit_plugins.steps.StepBudget`, `rows(position)`) and says which
  chunks a step ran (`ran(rows, position)`); Core's step engine times every step that ran prompt rows and the budget
  fits its time to what the steps took at each depth, the model's calibration at load the first guess, so every
  prompt step stays within the run's bound as the engine serves (where a chunk's boundaries change its rows' bits,
  the engine asking prompt rows below row-exact, the spans stay the calibration's and overruns are counted). On a
  host whose GPU watchdog resets a GPU after a long step (Windows' TDR, native or WSL; `crit_core.machine`'s
  `step_time_limit()`, three quarters of the watchdog's delay, 1.5 s at Windows' default 2 s, which
  `CRIT_GPU_WATCHDOG_SECONDS` names or turns `off`), no span is predicted past that limit in either mode: the budget
  learns per depth what the steps took over its form, carries a ratio that grows with depth on to depths not run
  yet, and shortens a span that would pass it, counted in its facts (`guarded`). A reset loses the GPU until the
  machine restarts, which no bit pattern is worth.
- **Step frames** (`crit_plugins.device.STEP_FRAMES`). A plugin object of any slot that has the method is told of
  every step Core runs: `begin_step(prompt_tokens)` before the model's `step()` (the prompt tokens its rows
  prefill, 0 for decode rows alone) or its `score()` (the text's tokens, with `score=True` where the method takes
  the argument: a score holds its rows' logits beside its chunks' temporaries, so what it takes is no prompt
  step's measure), and `end_step(prompts_open)` after it (whether a row is still prefilling, so another prompt
  step follows). The model plugin makes neither call. Native rounds run no
  Python, so a frame is a step the model runs: prompt chunks, scores, eager decode.

expert-offload's cache is the first giver: it opens with a reserve, takes every free byte the device does not keep
once the load is over, gives the device's step room its coldest slots when asked, and grows back when told. A probed step's free device memory (the run's
full-context checks) is read when the model's step returns, before the end frames.

#### A close returns its memory

crit serve's reload and model switch, Eval's lower-context round, an ablation's variants and the preflight's reopens
open an engine again in the same process, so a reference that outlives an engine (a round driver kept, a head that
holds the model in a cycle, a scratch a plugin keeps in a module) keeps gigabytes the next engine runs out of. Core's
close therefore proves it returned its memory (`crit_plugins.lifetime`): it drops every reference it holds,
collects, empties torch's cache, retires the step pool and measures the device against its level before the load.
Every elastic range, giver and captured graph the load made must be gone (the device follows each graph a driver
captures through `memory.capturing(pool, graph)` by a weak reference) and torch's allocated and reserved bytes must
be back, with no tolerance. What the process keeps for every engine is named, never tolerated: a pool made with
`memory.pool(owner, name, process=True)` (the capture stream's cuBLAS workspaces) and a tensor listed with
`memory.process(owner, name, tensor)` (a plugin's constant table, buffers every engine's matrices share: list
anything a plugin keeps in a module for every engine this way); torch's cuBLAS workspaces are freed by the check;
the CUDA context, modules and compiled kernels lie outside torch's allocator and are not measured. A close that
kept memory names what holds it (the ranges, givers and graphs, torch's bytes, the tensors the plugins' modules
hold, and each plugin object still alive with the chain of references that keeps it), is the closed engine's
telemetry's `close`, warns (raises `LeakingClose` under `CRIT_CLOSE_CHECK=raise`), and the next load on the device
refuses to start beside it with that report. A close beside another open engine is not judged: the device's
readings do not tell engines apart, and crit opens one at a time. `crit run serve --check` judges every close it
makes (`close_returns_memory`), and every plugin's own tests hold its close to the same rule
([each plugin's own tests](#each-plugins-own-tests)).

### The host

**The host's processors.** An engine's threads share one machine: the workers that compute what the device does not
hold, the thread that answers the device's doorbells, the loop that drives the device. Left to each plugin, every one
starts its own pool and picks its own cores, and the threads of an engine outnumber them. So the host is one object,
as a device's memory is: `crit_plugins.host.current()`, which every plugin also gets as `context.host`.

- **The plan.** `cores` are the physical cores the process may run on, `plan()` says who runs where: the first core
  is the service's (the thread that answers the device's doorbells and runs their jobs), each other core has one
  worker of the pool, pinned to it (Linux). Nothing else of the engine computes on the host while the device waits
  for a job, so a job has every core, each once.
- **The pool.** `pool()` is the process's worker pool, one for Core and every plugin: one batch at a time, claimed
  by the workers and the caller without a lock, batches of different callers one after the other. Native code built
  apart from Core runs on it through two addresses, `pool().native` (the pool's C entry and the pool: `PoolRef` in
  Core's `pool.h`, whose folder is `crit_plugins.host.INCLUDE`); Python has `pool().run(tasks, fn)`. The first
  `pool(workers, pin)` may size it; what it is serves everyone after that, since any split of a batch gives the same
  result. A plugin never starts worker threads of its own.
- **File reads.** `reads(owner, path)` reads one file at a queue depth: positioned reads from 8 threads at once,
  each with its own handle, opened past the OS's page cache where the file system allows (`direct=False` for
  buffered reads). It is for a tier that keeps bytes of a file larger than host memory itself, so that the drive is
  busy and nothing is held twice. The threads wait in the kernel and compute nothing, so they are no workers of the
  pool; the report lists each open file's reads, bytes and whether they are direct.
- **Handoffs.** Work the device decides and the host does inside one CUDA stream, captured graphs included
  ([the handoffs' protocol](../inference/core/python/crit_plugins/host/README.md)): `handoff(device, owner, name,
  slots, payload_bytes, serve, context)` gives slots in mapped pinned memory; a plugin's kernel writes a job into a
  slot's payload and raises its doorbell (`handoff_device.cuh`, with the slot's device addresses `words(slot)`), the
  service thread runs the handler (a C function of the plugin's host library) and answers, and `join(slot)` makes
  the stream wait where the device reads the result. The join is the cheaper capturable one measured on the device
  (`joins(device)`): the driver's stream wait or a one-thread poll kernel. A stream's wait has no clock, so a
  job that never returned would hang the device for good: the service has a second thread that only watches, and
  a job that runs past the job budget (20 s; `job_budget(ms)`) fails its handoff. Its waits are answered at once,
  `failures()` names it with the reason, and Core ends the engine at its next step (also between rounds it
  launches itself) instead of serving on what such a window computed. The plan and the pool know no device; a
  handoff's device side is a runtime service of the device's backend (CUDA is the one built today, and
  `handoff()` raises `NativeUnavailable` for any other device).
- **The report.** The engine's telemetry carries the host as it stands (`"host"`, from `report()`): cores and
  memory (total, available), the pool's workers and batches, the service thread's CPU, each handoff's join and jobs,
  and what was built on the machine.

**Native code built at load** (`crit_plugins.native`). A plugin's C++ and device code is source, compiled on the
machine the first time it is needed, cached by content and recorded: `library(name, units, includes)` builds a shared
library with the system's C++ compiler and opens it with ctypes; `extension(name, sources, includes)` builds a torch
extension for the device's architecture. Both raise `NativeUnavailable` where they cannot build, and the plugin runs
its fallback or refuses to load; `built()` (in the host's report as `"native"`) says what was built and what was not.
A plugin does not carry a build of its own.

### Compiling at load

Every kernel an engine runs compiles while it loads, none on a request. A plugin compiles what it launches when it is
made or at its first eager call, which is at load (a prompt chunk's or a round's warm-ups, or Core's first requests):
attention-state launches each window width class and table class a step can take once there. The round driver runs
one eager round of every (rows, width) it has no graph of, every row held (`SpeculativeRounds.warm`), and Core serves
at load one request of each kind the first request is not: a sampled one, one with log-probabilities, a plain one (an
engine that drafts), a replay with log-probabilities and a score (Eval's scored continuation), prompts of 37 and
601 tokens (past an attention window and the default buckets: the eager prompt readers, a recurrence's chunked kernel),
a prompt of each length the model's info names in `warm_prompts` (the lengths past which its paths change: model-template
names its sparse attention's budget, two chunks past it, so the block selection's kernels compile at load), and two
distinct ones together
(`crit_core.engine.warm_requests`; the kinds run are in the load telemetry, `"warmed"`). A kernel whose variants grow
with a request's shape keeps them in classes a load can run (a launch width rounded to its tile, page tables in
multiples of 16 pages), and its plugin's tests check it with `crit_plugins.testing.compiles()` or
`PluginTestCase.assertNoCompileAfter`; the device engine tests check whole engines at new prompt lengths and round
widths. attention-state launches its block-list reader and merge at every query tile on its first call with block
lists, as it does its window reader. Core holds every engine to it, whatever its plugins' tests check: once the load is over the loader keeps a
compile watch for the engine's life (`crit_plugins.compiles.Watch`: Triton JIT compiles, torch extension builds),
the engine's telemetry counts what it saw (`core.compiles_after_load`: the count and the first few named), and
`crit run serve --check` fails `compiles_after_load` when any of its requests compiled.

### Facts and telemetry

An engine's facts are what it states about itself for crit serve's `/v1/models` card (`engine_facts`), Eval and the
ablation: the model plugin's info, then each plugin object's optional `facts()` for the keys the info states none of
(the first plugin in creation order winning a key), then `plugins` (the plugin filling each slot), `kernels` (crit's kernels its plugins asked for and how each was built: tuned, built or fallback) and `exactness` (the levels the configuration asks and the ones its plugins keep: [exactness](#exactness)). The facts Eval reads
(`crit_core.serving.ENGINE_FACTS`) include a projections plugin's `prompt_activations`, which crit-eval prices
prefill by, and the kv_cache plugin's `kv_bytes_per_token`: the device bytes one more token of context takes in the
pools it made (every layer's keys and values at its pool's precision, their scales too, summed over every pool, a
draft layer's among them), which crit-eval sizes the KV cache and prices the KV term of its floors by. Without that
count Eval leaves the KV term out and names it missing rather than assume a precision.

A generation's result carries its rounds: Core counts every decode row as one round (`rounds`); when the request
drafted it lists per round `accepted` and `drafted` (and Core adds them up over the engine's requests in its
telemetry, `core.drafts`: `requests`, `rounds`, `accepted`, `drafted`, null where a round's count was not known;
`crit run serve --check` fails `drafts_accepted` for a drafting engine that accepted none of its drafts over 32 or
more rounds of its replies, a drafter that proposes nothing the model keeps), and it sums each of the engine's named round counters (the model
info's `round_counters`, such as `expert_reads` and `expert_hits`) over its native rounds. A model that names
`nonfinite` among them has the round driver count, row by row, the verified columns whose logits held a NaN or an
infinity (one reduction over the logits a round), and Core fails a request that saw one instead of returning tokens
that are not the model's; the engine's telemetry counts them (`core.nonfinite_requests`). The model plugin's
optional `request_facts(session)` (keys of `crit_core.serving.REQUEST_FACTS`), which Core asks for when a session
ends with a length or stop finish, is merged in round by round: its step() rounds' entries take their places in Core's
lists, its count of a round counter adds to the native rounds', and its other facts stand as given.

`Assembly.telemetry()` gathers each plugin object's optional `telemetry()` and the model's, section by section (a
device expert cache's `{"expert_cache": {slots, resident, lent, reads, hits, fills, fill_bytes}}`, the round
driver's `{"drafts": {rounds, drafted, offered_by_depth, accepted_by_depth}}`, the first plugin in creation order
winning a key); Core exposes it as `StepEngine.telemetry()` with its own `"core"` counters (`steps`, `rows`,
`native_rounds`, `prompt_tokens`, `step_seconds`) and the load's memory (`"load"`, above). crit serve's `/health` answers it as
`engine_telemetry` (None when the engine reports none or its report fails), and the eval-v1 adapter's `telemetry()`
returns it to Eval. `telemetry()` runs on a thread of its own while the engine steps and its native rounds run, so it
reads counters only: no state a step changes, no device synchronization and no wait on the device (device counters
reach host memory through each round's own copies, and a report may be a round behind), no allocation a round reads.
Raising is allowed.

<a id="step-settings"></a>

### The layer localiser's tap

`crit diff` finds the first layer where an engine's rows leave the official forward through a Core fact any model
plugin may offer: its model's `layer_rows(ids)` (the residual's rows on entry to every layer application, then the
final-normed rows: `[(name, rows FP32 [tokens][hidden])]`, names `layer N` and `final`, the text run as a fresh prompt
in its prompt chunks) and `layer_parts()` (`[{layer, kind, mixer, ffn}]`, the blocks each layer runs). Core's engine
reads them (`StepEngine.layer_rows`, `layer_parts`); the models core's plugins offer them, and a model plugin of its
own (one not over the models core) that offers them is localised the same way. One that offers none is told so by
name.

### Step settings: Core decides, the model plugin states its limits

How many requests an engine steps at once, how long a prompt step may take and when cached device memory goes back
decide the schedule crit serve and Eval get, so they are Core's (inference/core/README.md#what-core-decides): the engine's step
plan, `LoadContext.steps` (`crit_plugins.steps.Steps`, step contract `CONTRACT` 3, which a model plugin states as
`step_contract` in its info). The model plugin declares what it can take in its manifest, `"steps": {"lanes": the
most requests it steps at once, "pending": the most that wait}` (Core's loader hands it to `Steps.capable`), states
what is true of it and asks the plan for the rest. Its options for these settings (model-template's `concurrency`,
`pending`, `span_seconds`, `activations_mib`) default to `CORE` (-1): Core decides, and a configuration that names a
value bounds Core's choice (under contract 2 the options' defaults repeated Core's values as bounds of their
own):

| Setting | Whose | How |
| --- | --- | --- |
| Lanes (`max_concurrency`) | Core's | `steps.lanes(bound)`: `LANES` (4), at most the model's bound (the most it takes) and the caller's cap on the requests Core holds (crit serve's `--max-concurrency`, at least 2 since every engine batches). The model sizes what a lane holds (recurrent states, a captured round's rows, draft buffers) for the answer, and its info reports it. |
| Waiting places (`max_pending`) | Core's | `steps.pending(bound, lanes)`: `PENDING` (2), at most the model's bound, within the cap less the lanes. Core's runtime orders them by [priority](../inference/core/src/runtime/README.md#request-priority). |
| The prompt spans | Core's | `steps.calibrated(plugin, chunk, key=, measure=, ...)`: Core settles the model's three timed prompt steps as the plugin's decision `spans` (recorded like any other), fits them (`fit`) and gives the budget; a step's bound is `steps.seconds(bound)`, at most `SECONDS` (three quarters of the cancel grace), the model's tighter where it names one. |
| The most prompt rows a step takes (`prefill_chunk`) | Core's, within the model's bound | `steps.chunk(bound)` is the most Core would take (`CHUNKS`, up to 4,096); `calibrated(..., chosen=True)` then takes the longest of them whose step at position 0 the three timed steps predict within `STALL` (0.3 of the grace: what a cancel or a reply decoding beside the prompt waits for) and whose temporaries take at most `CHUNK_SHARE` of the device's memory and `CHUNK_ROOM` of what is free. A configuration that names a chunk pins it. |
| The activation reserve | Core's | Planned before load from the model's need (`steps.activations(need)`, `ACTIVATIONS` without one); once the warm requests ran Core keeps its measured step arena free and the givers take the rest. |
| The release threshold | Core's | `steps.release()` at a prompt's or a request's end, below `steps.threshold()`: the configuration's `release_below_mib` (0: never), else the device's headroom and the step arena, what the next step needs free. A model plugin releases through it and keeps no threshold of its own. |
| Vocabulary, positions, the most tokens a row reports (`max_row_tokens`), page size, whether it chunks or runs prefill passes, captured rounds and prompt buckets, prompt-cache entries | The model's | Facts and limits of the model plugin and its slots, reported in its info: Core schedules within them. |

The context is the caller's (a run's KV capacity, a measurement's lower context); a model plugin's own context
option applies only where a load names none. A model plugin that states no `step_contract` (an engine's older copy)
chose its lanes, waiting places, spans and release itself; it still loads, and Core's runtime applies its cap over
the lanes it declares.

### The model plugin

The `model` plugin is the architecture: it loads the checkpoint's tensors where the placement plugin puts them and
computes Core's batched step over the other slots' plugins. Its object implements the `model` interface
(`crit_plugins.slots.INTERFACES`), the step model Core's concurrent runtime drives:

| Method | What Core calls it for |
| --- | --- |
| `info()` | Core's settings (`vocabulary`, `context`, `max_concurrency` of 2 or more, `max_pending`, `max_batch_tokens`, `prefill_chunk`, `max_row_tokens`, `stop_tokens`, `sampling`, `token_logprobs`, `max_top_logprobs`, `scoring`, `score_paths`, `warm_prompts`: the prompt lengths Core serves at load beside its own) and facts (`implementation`, `speculative`, `plain`, `replay`, `prompt_activations`, `decode_via_prompt`, ...) |
| `open(request)` | A session for a `StepRequest` (key, prompt, output limit, sampling, stop tokens, log-probabilities, replay, plain, `prompt_cache`: whether it may be served from the [prompt cache](#the-prompt-cache), `decode_via_prompt`: [decode through the prompt path](#decode-through-the-prompt-path), and `prediction`: the tokens of the reply the request predicts, None without one, which a model hands its round driver or leaves unread) |
| `step(rows)` | One `StepResult` per scheduled `StepRow`: prompt chunks and decode rows of many requests in one step, each row's tokens independent of the other rows; a constrained row's `allowed` goes to the sampler as its `params["allowed"]` |
| `commit(decisions)` | Core's decision per row of the last step: the tokens kept, an end, a cancel |
| `retire(session, finish)` | The request ended; its state goes |
| `score(ids, first_target, path, queries, top_k)` | Fixed text scored alone on the engine |
| `admission(request)`, `native_rounds(library)` | Optional: page-reserving admission, decode rounds Core launches without calling `step()` ([captured rounds](#captured-rounds)) |
| `request_facts(session)`, `telemetry()` | Optional: the request's facts as its session retires, merged into its result with Core's facts of its rounds, and the engine's work so far by section ([facts and telemetry](#facts-and-telemetry)) |
| `prepare(ids, images, cancelled)` | With the fact `inputs:images` (`crit_plugins.IMAGES`): a prompt's images (`crit_plugins.Image`, decoded bytes in order) laid out on the request's thread; returns the ids to prefill, each image's positions in place of its placeholder, and the inputs `open()` gets as `StepRequest.inputs` |

Structured output and forced tool calls are Core's, for every engine. A constrained request (a `response_format`, a
`tool_choice` that forces calls) decodes plainly (`StepRequest.plain`, one token per row), and before each step Core's
matcher of its constraint (json mode or a compiled grammar over the model's byte vocabulary, `crit/constraints.h`)
puts the tokens it may take next on its row as `StepRow.allowed`, a `crit_plugins.Allowed`. The model plugin hands it
to the sampler with the row's params, the sampler masks every other token before its rules, and Core checks the token
the row produced: one outside the mask, or more than one, fails that request. Where the sampler's captured rounds mask
(token-constraints' `stage_mask`, the round driver's `Rounds.masks`), a model plugin binds a greedy constrained
request to a round slot at width 0 like any other, and Core stages its allowed set for the slot between two rounds
([native decode rounds](../inference/core/src/runtime/README.md#native-decode-rounds)), so it shares the rounds.

#### Decode through the prompt path

A model plugin whose info says `decode_via_prompt: true` honours a debug request's `StepRequest.decode_via_prompt`:
it computes each of that request's decode rows as a one-token prompt chunk (its matrices with `prompt=True`, its
experts and per-head products as a prompt's), with the request's own KV cache and positions, and never binds the
request to a round slot; Core never runs such a request in a native round. Its rows then differ from the prefill's
only where the paths share something wrong, so crit smoke decodes a failed decode comparison again this way and
reports `rounding` when the gap vanishes and `fault` when it stays ([rounding or
fault](../smoke/README.md#rounding-or-fault)); a served score asks for it with `"decode_via_prompt": true`
([fixed-text scores](SERVING.md#fixed-text-scores)), which Core refuses on a model that does not say it. The hook is
the model plugin's opt-in: [model-template](../models/core/model-template/README.md) honours it. The attention plugin
reads a one-token row as it reads any row of that length, so the hook leaves its reader as it is.

A model plugin whose info says `prefill_continuation: true` also lists the score path `"decode"`: `score(ids,
first_target, "decode")` chunks the text as such a decode runs it, `ids[:first_target]` in the prompt's spans with the
last chunk ending at `first_target`, then every later token a one-token chunk. A served score's
`"prefill_continuation": true` reads the continuation's rows from it, and crit smoke compares a decode through the
prompt path with those rows, the same tokens in the same chunking, where a long prefill's rows follow its chunks.

#### The prompt cache

The prompt cache is Core's, as the scheduler is: `crit_plugins.prompt_cache.PromptCache` keeps ended requests'
sequences in the model plugin's pools, so a prompt that begins as one of them did (a conversation's next turn, an
agent's next tool step) prefills only the rest. It is a ledger over the pools' own `open`, `fork`, `keep` and
`close` and touches no KV byte. A model plugin gives it its pools and calls it where it opened and closed
sequences:

```python
self.cache = PromptCache(pools=[kv_pool], states=[state_pool], entries=8)
reused = self.cache.open(session.handle, request.prompt, request.prompt_cache)   # open(): the prefix it reuses
self.cache.mark(session.handle, position)        # optional: the state pools stand at `position` of the prompt
self.cache.retire(session.handle, tokens)        # retire(): the tokens whose rows the pools hold; None drops it
```

With `tiers=` (a `crit_plugins.prompt_tiers.PromptTiers`; off by default) the cache also keeps what leaves the
device. Every sequence it keeps is copied behind its request, off every request's path, as blocks of whole pages of
its tokens' rows: gathered from the pools' pages into a device staging buffer and copied into one pinned host arena
on a low-priority side stream (the whole arena, the tiers' `host_bytes`, which `PromptTiers.sized(share, ...)` takes
as a share of the host memory Core reports, is touched as the engine loads and registered with the driver on the
engine's thread at its warm-up: a registration from another thread breaks a graph capture, and one while serving
stalls the engine's launches). A block is keyed by a hash
chain of its tokens under the model's `fingerprint` (its weights, its pools' storage, the kernel choices that change
bits) and each pool's `export_identity()`, so a later turn copies only the blocks its last turn lacked, conversations
that share a system prompt share its blocks, and matching a prompt walks its block keys. Before a kept sequence (or a
mark's state copy) closes, the tiers make the reuse of its memory wait for the copies still reading it: on the
engine's stream, or on the host where a pool's freed memory may go elsewhere (`tier_reuse()`). A later prompt that
shares more with the tiers than with anything the device holds opens from them where the copy is predicted to cost
less than the prefill it saves (bytes over the bandwidths measured on the machine against Core's step budget's
`prefill_seconds`): the blocks are copied into freshly taken pages on another side stream, and the engine's stream
waits on them. With a disk (`disk=`, checkpoint-storage's `RawStore`: a small header and the raw bytes, 4 KiB aligned,
direct I/O where the OS has it) a writer thread writes every block from the arena once its copy settled, the host
drops its least recently used blocks first (a copy's deepest first, so what stays restores), a block only on disk is
streamed back through a few arena regions, and the next engine of the same fingerprint indexes the store's headers
after a restart. The fingerprint covers the engine's measured decisions, so copies outlive a restart for a package
that records its decisions (`crit plugins decisions`); one that measures them anew on every load keys its copies anew
(the telemetry's `disk.restart` says so). A cache that resumes at marks (state pools, or a
model's own payload) keeps a stand at each place its states stood beside the blocks up to it: each mark's state copy
(a state pool's `tier_views(sequence)`) and payload, and restores at the deepest stand the new prompt still shares,
the state pools' states and the payload (`resumed()`, on its device) as they stood there, the restored sequence
holding the place as a mark. Every row pool gives its rows (`tier_rows`, `tier_stores`, `tier_slots`, `tier_take`:
attention-state's `KVPool` does, but for a sliding ring, which a cache with tiers refuses; a draft layer's rows sit one
behind, model-template's MTP rows say so in `tier_rows`), every state pool its states (recurrent-state-recovery's
`StatePool`, its chunk form too). model-template sets them with `prompt_cache_host_share` (a share of the host
memory available once the engine loaded, pinned at its warm-up: 0.1 by default, 0 turns the host tier off),
`prompt_cache_disk` (a folder, empty by default: no disk tier) and `prompt_cache_disk_gib` (its budget; 0: half the
folder's free space), keyed by `LoadContext.fingerprint`. Where the tiers cannot run (a sliding ring, no fingerprint,
a device other than CUDA without a disk asked, the prompt cache off) or a share of what is available holds no block,
the engine loads as without them, nothing pinned, and its facts' `prompt_tiers` say why; its telemetry's say
what they copied, restored, recomputed and waited for, at which bandwidths. Closing the engine closes the tiers, their
arena unregistered and unmapped.

Prefill starts after the reused prefix, and the prompt's first step reports it as
`StepResult.reused_prompt_tokens` with the rows it computed, which Core counts as a retained prefix and crit serve
as the request's cached prompt tokens. `pools` are cut anywhere: the kept sequence is forked, its pages shared until
one of the two writes, and the fork kept to the shared prefix. `states` hold one state per sequence that nothing
rolls back (a recurrence's state pool, a sliding window's ring), so they resume only where they stood: at a kept
sequence's end, or at a position the model marked while it prefilled, a copy of the state per mark (`marks`, 2 by
default, the newest). A sequence that resumed at a mark holds that mark too, the same copy, beside the ones it
makes, so a conversation keeps the place its last turn resumed from. Which marks stay is the cache's rule, since the
model marks every chunk's end: the newest by default, or with `spread` (a token count) marks that lie about twice as
far apart with each step back from the newest, so a long prompt changed in its middle resumes near the change
instead of nowhere. With `shared_least` the cache learns where conversations part: a prompt that shares that many
tokens more with a kept sequence than the place it can resume from (a system prompt and tool list every
conversation of a client repeats) gets that place as its first stop (`cache.stop(handle, frontier)`), and the mark
the model makes there is a shared one, kept outside the count of `marks` and held by every sequence that resumes
from it, so it outlives the conversations that made it. A later prompt rarely repeats a prompt to its last token: the same
prompt sent again computes its last token anew, and a chat template may end a prompt otherwise than it renders
that turn in the next one (a thinking model's opening tag). A model with states therefore gives the cache a
`tail` (8 tokens, say) and passes `stop=cache.stop(session.handle)` to `step_item`: the prompt chunk then ends
that many tokens before the prompt's end, the model marks there as it commits, and the tail is the next step's
chunk, which marks the prompt's end. The shorter chunk costs the prompt a step (about 45 ms on a 27B model's
engines), so `stop()` is None where it would not pay: for a prompt that resumed at a kept prompt's end, whose
conversation repeats its prompts whole and which holds that place for the turn sent again, and for a prompt
shorter than `tail_least` (a prefill chunk, say), prefilled whole in about a step's time. The last prompt token is
always computed: its row gives the first output token. Kept sequences leave least recently used first, past
`entries` or `tokens`, and on `evict()`: the model calls it when its page reservations run short, and a pool that
offers `on_exhausted(callback)` (attention-state's) calls it itself before it refuses a page, so a kept sequence
never costs a request its pages. One that a newer sequence extends leaves too. A request that decoded in Core's
native rounds, which publish its output without the model seeing it, is kept to its prompt: with states it retires
with `stands=False`, since its state is past the tokens it can name, and later prompts resume at its marks. A model
with state of its own beside the pools (a hidden row its draft layer reads) hands it over where it stood,
`mark(sequence, position, payload)` and `retire(sequence, tokens, payload)`, gets it back from
`resumed(sequence)` after `open()`, and resumes at those places only (`at_marks`). A state is large where a KV
page is small, so `marking` bounds the open sequences that hold marks at once, and a model need not size its
state pool for the marks: they may stand in the states no open request uses, a mark the pool has no room for
takes a kept sequence's (and is refused when none is left), and the model takes the copies back when a request
or a score needs a state, with `evict()` for the
kept sequences' and then `unmark()` for the open ones'. The cache then costs no device memory, and keeps
nothing while every state is a request's.

A request allows the cache with `StepRequest.prompt_cache`. crit serve's requests do, unless they carry
`"crit": {"prompt_cache": false}` (`chat-prompt-cache-v1`, which every plugin package declares); a request that
does not reuses nothing, marks nothing and is not kept, so it runs as on an engine without a cache. Everything that
measures sends it so: Eval's timed, scored and concurrent requests, crit smoke, `crit run measure` and the
ablation's benches. Eval's follow-up turns allow the cache: a model plugin that keeps one states `prompt_cache:
true` in its info, Eval measures the turns against their floor with a prompt cache (its goal `followup_ttft`) and
its prompt_cache gate holds the cached path to the answers the fresh one gave.
[test_prompt_cache.py](../tests/test_prompt_cache.py) shows the ledger and the toy engine that keeps one
(`toy-model`'s `prompt_cache` option): a follow-up turn reuses the kept turn, answers as fresh, and requests at
once each fork the kept sequence. [test_device_prompt_cache.py](../tests/test_device_prompt_cache.py) does the same
on a GPU over attention-state's paged pool, through `step()`, captured rounds and drafting rounds, and for a hybrid
model whose recurrent state resumes at the marks it set as it committed each prompt chunk.

A model plugin `needs` the architectures it implements, `requires` the slots its architecture calls beyond the
required ones, fills only `model`, and is created last; the facts it `provides` (`draft:head`, `taps:hidden-states`)
are the engine's, which the drafter and verifier read. Its own tests compare it with the transformers reference on a
small checkpoint and check that a batch of requests decodes what each decodes alone. A model plugin over the models
core provides `taps:hidden-states` wherever its residual gives its running row (or, over several streams, the row a
tapped layer's mixer reads, `advance_tapped`): a published hidden-state drafter
(EAGLE-3, DFlash, a SoloSpec adapter, ... in the folder its option `draft_folder` names) is then its device draft head, through the
library's drafter technique of the drafter's format, and the target's verify and prompt chunks keep the residual
stream at the drafter's taps for it ([model-template](../models/core/model-template/README.md)).

Core puts the prompt chunks of several requests into one step. A GEMM's sums for a row depend on how many rows it
multiplies (cuBLAS picks its kernel by shape), so a model plugin that runs those chunks through its matrices
together gives a request another reply than it gets alone, and crit-eval's concurrency gate fails it: run each
prompt chunk on its own, unless the projections plugin's facts say `row_invariance` `prompt_rows` (quantized-projections
with `prompt_gemm: pinned` or `fixed_tiles`): then prompt chunks of more than `invariant_rows(projections)` rows may share a
pass, and a shorter one keeps a pass of its own. Decode rows may always share one, split into calls of at most
`invariant_rows(projections)` rows ([row invariance](#row-invariance)).

`row_invariance.prompt_exact` (quantized-projections' `prompt_gemm: tile`, with `gemv: mma`): every prompt row's
output has the bits the same row gets as a decode row, alone or batched, at every prompt length, so a token scored
in a prompt has the served token's log-probability exactly. A `strict` engine, whose honesty check is exact,
selects `prompt_gemm: tile`, `gemv: mma` (weight-only NVFP4: `activations: bf16`, `prompt: bf16`) and
softmax-attention's `prompt_reader: decode`; a Nanbeige4.3-33B engine prefills about 2,300 tok/s that way
(395 with prompt rows through the decode GEMV in 16-row calls).

A model plugin's norms, rotary positions and gated products belong in the `norms` slot (its manifest `requires` it),
named by what they compute: `h, x = norms.rms_norm(block_output, next_weight, eps, residual=x)` adds a block's output
to the residual stream and normalizes it for the next block in one call, `norms.rms_norm_rope(q, q_norm, eps,
batch.positions_t, inv_freq)` does a query's head norm and its rotary positions, `norms.silu_mul(proj.matmul(h,
gate_up))` the MLP's product over one gate|up matrix, and a model with several residual streams mixes them with
`rms_norm` (a weight per stream), `stream_sum` and `stream_add`. torch's own reductions over a row are no substitute:
they do not keep a row's bits when the row count changes.
The norms slot also computes a gated delta or state-space layer's discretized log-decay and beta gate from its
projection's rows (`softplus_decay`, host `softplus_decay_rows`). A norms plugin that provides `norms:fused` also has
fused forms of calls a layer runs back to back, each output with the bits of the separate calls: `rms_norm_rope_pair`
and `rope_pair` (a layer's queries and keys in one call), `stream_add_norm` (a row added into the residual
streams, then the streams' norms), `silu_gates` (a low-rank mix's activation and gates from its down product's
rows: torch's divide, then two `sigmoid_mul` calls) and `gated_add` (two branches' rows summed in FP32 with one gate
a row and rounded once: torch's widening, product, sum and rounding, and with activation `sigmoid` torch's sigmoid of
the gate's logits before them, in the same call). A model checks the fact, or probes the method where a plugin
written before a form may fill the slot, and otherwise calls the separate forms.

A mixture-of-experts layer calls `ids, w = router.select(logits, top)`, then `experts.forward(layer, x, ids, w)` over
the experts plugin's loaded experts. Experts that do not all fit the device move as bundles: an experts plugin that
provides `experts:bundles` defines one expert as one contiguous block of bytes in its stored format (`layout`, the
one definition every store builder and CPU tier calls; `pack`), the expert_source's `open_store` holds every bundle in
host memory the device reads (or files), and a device expert cache (`experts:cache`) keeps the hot ones in the slots
of a store `[slots][bundle_bytes]`. Per routed layer `slots = cache.plan(layer, ids)` in decode and verify rows
(`store, slots = cache.prompt(layer, ids)` in a prompt chunk, `cache.end_prompt()` after the step), then
`experts.forward_bundles(layer, x, ids, w, cache.store, slots, format)`. A slot table entry is a slot >= 0, -1 for an
expert not routed, -2 for one another tier computes (its routes are skipped); with `experts:routes` a CPU tier's rows
join a token's sum in route order (`route_outputs`, then `combine`), so a token's bits do not depend on which tier
computed which route.

A hybrid model's gated-delta layer calls the recurrence slot twice: `y = recurrence.convolve(layer, qkv, conv_weight,
None, pool, batch)` (the pool made with `conv=(channels, kernel)`), then `recurrence.forward(layer, q, k, v,
log_decay, beta, pool, batch, geometry)` with q and k at the checkpoint's key heads (`key_heads=` at pool creation).
It commits with `pool.accept(sequence, count)` after each step, or in captured rounds through the pool's
`commit_round(view)`; a pool made with `widest` = the drafter's widest width commits any prefix of a verify window.

A model plugin with draft layers (an MTP layer, an EAGLE head) provides its draft head on the device
(`draft:head-device`: `catch_up(view)`, `logits(depth, tokens, view, parents=None)`, `commit_round(view)`, optionally
`rows` and `d2t`) beside its host head (`draft:head`), so a drafter with `draft:device` drafts from it inside
captured rounds. A head that drafts a frontier of several entries a depth along their `parents` (each entry's own path
through the draft layers) also provides `draft:head-tree`, which draft-trees needs; a chain-only head does not, so a
selection pairing it with draft-trees is refused at resolve. model-template's MTP head drafts trees (its frontier
entries a pass of the MTP layer's own tree under ancestor masks), and the models core verifies a tree's nodes under
their ancestor masks (`attention:tree`) at each depth's rotary position, where every layer is attention without a
sliding window and the model keeps no recurrent state, convolution window or token window: a load that asks trees of
another model is refused, naming what follows one chain. Sampled requests draft from the request's own processed law (Core's `draft` draws) and verify by
rejection sampling, which keeps the target's distribution; greedy rounds equal plain greedy decoding. The host forms
draft greedily, so a sampled request's device rounds and its host decoding emit different, equally distributed text.

### Captured rounds

A model plugin decodes its rows in captured rounds through Core's round driver, `crit_plugins.rounds.Rounds(model,
sampler, rows=, widest=, device=, drafter=, head=, verifier=, pools=[...], extra_parts=[...], parts=, uses=,
vocabulary=, sampled=, counters=, widths=, width_policy=)`, so Core launches them natively with no Python between
rounds. The model plugin
adds one method, `verify(view, batch)`: the target pass over a `RoundBatch` of R rows of W + 1 columns (each bound
row's pending token and its W drafts at its frontier, at fixed device addresses), returning the logits of every
column, `[rows][width + 1][vocabulary]` FP32. One round of R rows at width W then runs, inside one CUDA graph:

- start: `start_round(view)` on every part that has it;
- draft: the drafter's `draft(view, head, sampler)` (`draft:device`, called at every width so a stateful head never
  misses a round's tokens) writes W drafts per row from the model's draft head. A drafter whose configuration never
  asks the head (mtp-decode's copy drafts alone, `override` 0) says so with `uses_head = False`: a model plugin
  that loads a draft layer for its drafter refuses that selection instead of keeping the layer up for nothing;
- verify and predict: the model's `verify(view, batch)`, then the sampler's `predictions_device(view, logits,
  draft_laws)` (`rounds:sampler`: greedy argmax or rejection sampling with Core's draws);
- accept: the verifier's `accept_device(view)` (`verify:device`) or the driver's chain accept writes each row's
  emitted tokens and counts, and with log-probabilities the sampler's `logprobs_device` scores them;
- advance and commit: the driver advances each row's own state from what it emitted, then the model's, every pool's,
  the drafter's and the head's `commit_round(view)` keep each row's accepted prefix (idempotent from the round's
  start: a truncation commits again);
- count and pack: `count_round(view)` on every part that has it adds the part's counts of the round into the engine's
  named counters (`view.counter(name)`), and one block of results reaches pinned host memory. A part names the
  counters it adds to in `round_counters` (a tuple of names: an experts plugin with a cache names `expert_reads` and
  `expert_hits`), and the driver has them beside the model's own `counters=` (`rounds.counter_names`), so a model
  plugin need not know what the plugins of its slots count.

The parts are the model, sampler, drafter, head, verifier, every pool, the plugins of the slots the round uses
(expert-offload in the experts slot) and the extra parts the model registers (`extra_parts`: a device expert cache
the model made itself), each once; with no Python between native rounds, a part's per-round
bookkeeping runs in its two hooks. The driver's own steps (the start's copies, the chain accept, each row's advance,
the acceptance counts, the judged rows, the readback block and the next widths) run in three launches of Core's
round-steps CUDA extension (`crit_plugins/round_steps.cu`, its torch module `round_steps_module.cpp`, built like the round clock), the same integers as its
torch steps, which run where it does not (off CUDA, ROCm, past 63 drafts a round, no build) and with the ablation
switch `CRIT_ROUND_STEPS=0`. `bind(slot, sequence, frontier, token, allowance, capacity, stops=, params=,
session=, tokens=, outputs=)` puts a sequence into a round slot in every pool (a KV pool reserves its pages up to
`capacity`, so a captured round never allocates; pools and the drafter with `seed(slot, tokens)` get its tokens so
far, and with `prediction=` a drafter whose seed takes one (`draft:prediction`, `rounds.predicts`) the tokens of the
reply the request predicts, which any other round leaves unread; the sampler stages its rules), `unbind` and `move` keep the decoding rows packed at the front, and a row a step
does not schedule sits a round out (`view.hold`: it emits nothing, and every commit keeps it as it was). Each (rows,
width, mode) is one graph, captured at load into the engine's graph pool ([memory](#memory); a pool of its own with
`share_pool=False`, or where no loader made the engine) on one capture stream per device, two eager
warm-ups first, with cuBLAS workspaces made in a pool Core keeps for them (`capture_workspaces`: torch frees a
stream's workspaces whenever a graph captured on it goes, and an engine closed beside another must not free what the
other's graphs write); the memory the captures take is planned as `"rounds:captures"` ([memory](#memory)). Inputs a
model computes from the tokens before each column (hashed n-gram ids) come from a `TokenRing` among its pools.

A drafting model may let its rounds choose their draft width: the driver captures rounds at several widths
(`widths=`, each in 0 .. widest) and a width policy (`width_policy=`, or `crit_plugins.rounds.width_policy(name,
**options)` from a model plugin's option) picks each round's width from the rounds before it, inside the captured
round. `FixedWidth` (the default) never changes it; `StepWidth` steps one captured width up after a round that kept
every draft and one down after one that kept fewer; `RateWidth` picks the width with the most tokens per unit of
round time from each draft depth's acceptance rate and the captured rounds' measured times (`calibrate()`);
`LoadWidth` (`load`) makes RateWidth's choice per stream, per context and per load: acceptance counted per row (a
stream whose drafts keep failing weighs as it is), round costs per context-length bucket (doubling buckets of the
deepest decoding row's position) corrected online from each round's own device time (`RoundClock`: a timestamp
kernel inside the captured round where the device has a global timer, else the calibrated costs stand), and a width
of each row's own (`row_widths()`) that a round packing each row's own columns reads. The
policy writes the next width per row count into the driver's width table, which each round's pack copies to host
memory, so Core's native rounds read it before the next launch (`crit_core.native.NativeRounds` takes the engine's
widths array by address and its widest round, and the engine may rewrite the array between steps within it), and a
model's own launches ask `rounds.width(rows)`. The width changes which drafts are verified, never what a row emits:
greedy rounds emit the target's greedy tokens at any width, and sampled rounds keep the target's law. A model plugin
sizes every buffer and grant for the widest round and puts `rounds.width_facts()` (`draft_widths`, `width_policy`)
in its info; the driver's telemetry gives the policy and the rounds run at each width (`drafts.rounds_by_width`).

Ragged verify (`packed=True`, model-template's option `ragged_verify`; off by default, rectangular rounds unchanged):
a rectangular round verifies width + 1 columns of every row, a row that keeps fewer drafts included. A packed round
verifies only the columns each row drafts (one for a row that does not draft, is held or has finished), packed row
after row into a bucket of total tokens captured as a graph of its own (`RoundBatch.fill_packed`: a table the round
computes once gives each packed token its round slot, column and position). Only the model's verify is packed: the
model computes the packed tokens and hands its logits and draft features back as [rows][width + 1]
(`RoundBatch.unpack`), the driver marks the predictions of the columns it did not verify cut, and the draft,
sampler, accept, score, advance and commit steps keep their rectangular views, so a row's tokens are the same as in a
rectangular round, greedy and sampled (the race draw too). Each round's pack chooses the next round's bucket per row
count, the cheapest captured round holding what its rows draft (`host_buckets`, which Core's native rounds read with
the widths and launch through `launch_packed`). The buckets and their count come from the driver's measurements at
load (`pack_rounds`): the rectangular rounds' calibrated times name the candidates (the totals of the same row count's
narrower captured widths whose rounds measured cheaper), best saving first, captured while the packed captures have
taken less device memory than the rectangular ones took, then timed (`packed-costs`, a recorded decision as
`width-costs`). With `LoadWidth` the policy prices a packed round by its packed rows: it adds the rows' next draft
depths likeliest first while tokens per unit of round time rise and gives each row the depths it took as its own
width (`row_limits()`), so a row whose drafts keep failing costs one column. Every slot the model's verify calls
provides `packed:<slot>` and the model's own `round_problems(packed=True)` gives no reason (model-template names a
layer block that reads a round's rows as rows x (width + 1): indexed-attention where it selects blocks); else, and for
a verifier that accepts on the device (trees keep their own packing), the rounds stay rectangular and
`rounds.packed_refused` (the facts' `rounds.packed`, the info's `ragged_verify`) names why. The telemetry's
`rounds.packed` counts the packed rounds, the columns they verified and the columns their rectangular rounds would
have.

Before capturing, the driver checks the selection (`rounds.problems`, `crit_plugins.rounds.round_problems`): every slot
the model's verify calls (`uses`, by default every computing slot) provides `rounds:<slot>`, the sampler
`rounds:sampler`, the drafter `draft:device`, a tree drafter's verifier `verify:device` and its attention
`attention:tree`, and none of them gives a reason of its own (`round_problems()`). When one fails it refuses
(`RoundsRefused`, naming the plugin), `native_rounds` returns None and the model decodes through `step()`: correct,
slower; the driver's `problems` lists the reasons after loading. A model plugin serving rounds returns
`rounds.native_rounds(library, widths)` from its `native_rounds(library)`, declares `max_row_tokens` and
`decode_token_work` of widest + 1 and `round_counters` naming the driver's counters (`rounds.counter_names`: its own
and those its parts name) in its info (Core refuses to open an
engine whose settings cannot hold its rounds), and keeps `step()` for prompts and whatever rounds do not cover
(constrained requests where the sampler's rounds do not mask, replays, rows past the captured widths); bind a session to a round slot when its prompt completes
and unbind it as it retires. [test_device_engine_rounds.py](../tests/test_device_engine_rounds.py) shows it: the
Llama-layout model plugin decodes the same tokens in plain and drafting rounds as through `step()`, batched as alone,
each result counting its rounds and accepted drafts.

### Captured prompt chunks

A model plugin runs a sequence's short prompt chunk as one captured graph through Core's
`crit_plugins.prompt_graphs.PromptGraphs(forward, device=, buckets=, parts=, uses=, pools=, extra_parts=, history=, next_pools=)`:
`forward(batch)` is the chunk's forward over a `PromptBatch` (the chunk's tokens first, then padding to the bucket,
`valid_t` marking the real ones, positions frontier + i for all), the same prompt arithmetic as the model's eager
path, its output (a tensor, or several in a tuple or list) at fixed addresses. `prepare()` captures every bucket at load (16, 64, 128 and 512 tokens by
default), and `run(sequence, frontier, tokens)` in `step()` replays the smallest captured bucket that holds the
chunk and returns its output, or None for the eager path (a chunk longer than every bucket). Every plugin the forward calls provides `prompts:<slot>`: its prompt form reads
the batch's device tensors only and its padding changes no state; pools stage the sequence before each replay
(`stage_prompt`) and settle it after (`commit_prompt`). A run's host work is one copy of the chunk from pinned staging.
A forward that reads each token's id with the ids before it (hashed n-grams) asks a `history`: the batch then carries
that many of the sequence's ids ahead of the chunk (`run(sequence, frontier, tokens, before=)`), and
`batch.windows(count)` is each token's window of `count` ids, -1 before the sequence's first token, a view of the
batch's buffer. A forward that also writes a draft layer's keys and values, a position's from the token after it, names
that layer's pools `next_pools`: the driver then keeps a second batch, `next`, with the same bucket and frontier and the
tokens from the chunk's second on (`run(..., after=)` gives the one past its end), which stages and settles those pools.
Core chooses the bucket, by the chunk's length alone and never by a time: a replay gives exactly what the eager path
gives for the same padded chunk, and the unpadded eager path's output only where every plugin's prompt form keeps a
row's bits whatever the padding, so the chunk's length must decide which arithmetic it runs. An engine that wants its
prompt chunks eager captures no buckets. The captures' memory is planned as `"prompts:captures"`.

### Captured passes of a plugin's own

A pass neither the rounds nor the prompt graphs shape (a model plugin that decodes without drafts or verify, its
state in a layout of its own with no `bind`, `unbind` or `commit_round`; a layer group it replays alone; a step of
fixed shape) is captured through Core's `crit_plugins.captures.Captures(forward, device=, keys=, parts=, uses=,
fact=, extra_parts=, warmups=, name=, share_pool=)`: `forward(key)` is a capture-safe pass over buffers at fixed
addresses, `prepare()` captures one graph per key at load (a row count, a token bucket, any hashable shape), and
`run(key)` replays it and returns its output (the graph's own tensors), or runs `forward(key)` eagerly where the key
is not captured. The plugin writes a step's inputs into its buffers before `run()`. The helper keeps the drivers' rules:
before any capture every slot of `uses` provides `fact(slot)` (`rounds:<slot>` by default) and gives no
`round_problems()` reason (`capture_problems`; else `prepare()` captures nothing and `capture()` raises
`CapturesRefused`); each key's eager warm-ups and its capture run on the process's capture stream, each part of
`extra_parts` putting back what they changed (`reset_capture()`); the graphs share the engine's graph pool; the
memory they take is planned as `"<name>:captures"`; and a replay counts as a call of each slot its capture called.
The device work sits behind a capture backend, so a plugin tests its capture logic on the CPU:
`backend=crit_plugins.captures.EagerCapture()` records the pass and replays it by running it again into the captured
outputs; `CudaCapture` (the default) captures CUDA graphs, and that a replay gives the eager pass's output is checked
where a GPU is. [test_captures.py](../tests/test_captures.py) shows a model of that kind.

## Each plugin's own tests

`crit plugins test ENGINE/plugins` runs each plugin's `tests/test*.py` in a process of its own (no plugin shares
another's imports or device state), several plugins at once (`--jobs`, `CRIT_PLUGIN_TEST_JOBS`, default half the
cores up to 4), and fails a plugin that has none. Processes at once still share the device, so a plugin whose tests
failed while others ran beside it runs them again alone once the others are done: its result is that run's, and it
keeps both outcomes ("passed alone after failing beside 3 other test processes", or "failed alone too"), which
`crit plugins test` and `serve --check`'s `plugin_test_ID` items report. A plugin whose tests passed before under the
same key (its files, the plugins its tests use, crit's `crit_plugins` and `crit_core`, and the environment: Python,
torch, the device, `CRIT_KERNEL_TUNING` and the provider packages' versions) is reported `cached` without running them
again; `--no-cache` runs every plugin's tests. Every assembly a test makes through `assemble()` or `reference()` is
closed when the test ends and must return its memory, as Core's engine close must ([a close returns its
memory](#a-close-returns-its-memory)): the test fails naming what still holds it. `PluginTestCase` gives a test:

| Helper | What it does |
| --- | --- |
| `assemble(use, options, context, facts, use_options=)` | The plugin in its own slots, with the other plugins (`use`, their options by id in `use_options`) and engine facts it needs |
| `reference(use, options, context, facts)` | Its `reference` plugins in its slots |
| `assertImplements()` | Its object in each slot it fills has the slot's interface methods, its device form and the methods of every device extension it provides; a projections plugin keeps its rows' bits (`assertKeepsRows`) and a KV pool writes, forks, rolls back and gathers (`assertKeepsKV`) |
| `device()` | The device its tests run on, from the manifest's `devices` (a test of a CUDA-only plugin skips without CUDA) |
| `core_runtime()` | The `crit_core_steps` library a test that runs the engine on Core's runtime loads, found as Core's loader finds it (`CRIT_CORE_STEP_LIBRARY`, else the checkout's build, else what `crit core build` built); the test skips unchecked, saying to run `crit core build`, when there is none. Gate on it, never on the environment variable alone; `crit_plugins.testing.core_runtime()` is the same for `setUpClass` |
| `skipUnchecked(reason)` | Skips the test as one that leaves the plugin's correctness unchecked, which fails the plugin (below); `raise crit_plugins.testing.unchecked(reason)` does the same in `setUpClass` |
| `assertMatchesReference(use, options, atol=, rtol=, cases=)` | It and its reference give the same values on crit's cases for its slots (Core's slots' `CASES` in [slots.py](../inference/core/python/crit_plugins/slots.py), a defined slot's the `cases` its definition names, such as softmax-attention's cases.py; `crit_plugins.testing.cases_for(__file__)` gives a test both): token ids and counts exactly, numbers within `atol + rtol * abs(expected)`. `cases` names other slots whose cases see it, as the `experts` cases see an `expert_source` |
| `assertClose(actual, expected)` | Numbers, or nested lists of them, within a tolerance |
| `assertRoutesByPhase(route, window=16, widest=64, vary=())` | Routing conformance ([a row's phase](#a-rows-phase)): `route(batch)`, one step through the plugin with recording kernels returning each token's path, over `routing_grid`'s phase x length grid; every token of a phase takes one path (a phase in `vary` may follow its row's length) and each row the path it takes alone |
| `assertProjectionsRouteByPhase(plugin, matrix, width, record)` | The same for a projections plugin, each step multiplied as a model multiplies it (`row_groups`); `record()` yields the list its kernels append `(label, rows)` to; a prompt row's kernel may follow its chunk's length unless the facts say `row_invariance` `prompt_rows` |

A skipped test is one of two kinds, and the test says which. A skip because no device the plugin runs on is here
(`device()` on a machine without CUDA for a CUDA-only plugin, a GPU-only check of an engine that runs on the CPU) is
the machine's: it is no failure, and `crit plugins test` lists it with its reason after the counts, since the pass
does not cover it. A skip that leaves the plugin's correctness unchecked where it could have run here is unchecked: a
model plugin's comparison with its reference not run, or Core's runtime missing (`core_runtime()`). Its reason
carries `unchecked: ` (`skipUnchecked`, `unchecked()`), and `crit plugins test` fails a plugin whose tests skip so,
even when every test that ran passed; `crit run serve --check` fails its `plugin_test_ID`, and no such result is
cached. A model plugin's engines (crit_models.testing) skip unchecked without Core's runtime or transformers, and plainly where their
plugins do not run on the machine's device. Every other `skipTest` stays the machine's: mark a skip unchecked when the
plugin runs here and only something it could have had (a build, a reference package) is missing.

Test against the reference the plugin replaces: the slot's plain plugin, the technique's CPU reference in
[Inference](../inference/README.md), or a fused plugin's separate pair. A device plugin keeps its library twin's
tests and tightens or loosens only the tolerance its arithmetic needs (FP32 against FP64, a quantized format against
the dense one). Tests of one plugin should run in seconds; the engine's quality as a whole is
[crit smoke](../smoke/README.md)'s and Eval's.

## The library

crit's library is its [Inference](../inference/README.md) folder, which crit's wheel ships as package data
(`crit/library/inference`), so an installed crit lists, tests and adds its plugins as a checkout does. Every technique
that fills a slot is one plugin:
its entry folder holds `plugin.json`, `plugin.py` and `tests/` beside its README and `code/`, and the plugin's id is
the technique's (`inference/draft-trees/`). A technique's variants are its options (`quantized-projections`'
`format`, `device-expert-cache`'s `policy`), and parts that only work together are one fused plugin (`draft-trees`
fills `drafter` and `verifier`). Each plugin is built on the technique's own code (its `sources`: `"code"`, and
another technique's `"../ID/code"` when it combines two), with tests against the slot's base plugin or the
technique's exact reference: one that names its `devices` adds its slot's device form and serves there, one that
names none is a host reference, the oracle that device plugins are tested against.

The library is grouped by category, as kernels' and models' techniques are: `inference/techniques/CATEGORY/ID`
(attention, experts, memory, norms, projections, recurrence, sampling, speculation). Each slot's plain plugin sits
in its category beside the techniques (softmax-attention, projections-dense, topk-router, experts-reference,
expert-tensors, sequential-recurrence, torch-norms, memory-table-rows, device-placement, chain-verifier,
greedy-head-drafter): what a technique is tested against and what a selection's `base` falls back to. A plain
plugin is no technique, so it has no entry of its own; some are built on a
technique's code (`softmax-attention` reads attention-state's rows). `crit plugins list` and `crit plugins test`
without a folder act on the whole library, and `crit inference show ID` lists the technique's plugin and the plugins
that use its code.

| Slot | Base plugin | Techniques (the plugin each is compared with) |
| --- | --- | --- |
| `model` | | The finished model plugins of [models/cache](../models/cache/README.md) (`llama-qwen3-model`, `qwen3-5-model`, `qwen4-exp-model`, `deepseek-v3-model`, `gemma4-model`, `inkling2-loop-model`): each a layout composed from blocks by the models core it extends, `model-template`, against transformers on a small checkpoint |
| `placement` | `device-placement` (every tensor on the device, runs on the host) | |
| `attention` | `softmax-attention` | `partitioned-attention` (against `softmax-attention`) |
| `kv_cache` | | `attention-state` |
| `projections` | `projections-dense` | `quantized-projections` (`format` int8, int4 or nvfp4, against `projections-dense`); `host-expert-arithmetic` (against `quantized-projections` in nvfp4) |
| `experts` | `experts-reference` | `expert-offload` (bitwise against `experts-reference` on the host; experts of any size against the device); `grouped-experts` (against `experts-reference`); `heterogeneous-expert-dispatch` (with async-expert-contributions' code, bitwise against `experts-reference`); `host-expert-tier` (against `experts-reference`) |
| `expert_residency` | | `device-expert-cache` (`policy` clock or ranked); `expert-residency` |
| `expert_source` | `expert-tensors` | `ssd-expert-materialization` (exactly against `expert-tensors`) |
| `router` | `topk-router` | |
| `recurrence` | `sequential-recurrence` | `recurrent-state-recovery` (against `sequential-recurrence`); `householder-recurrence` (against `sequential-recurrence` with one step, bitwise against recurrent-state-recovery's pool over sub-tokens) |
| `drafter` | `greedy-head-drafter` | `mtp-decode` (prompt and history copies); `draft-vocabulary-subset` (against `greedy-head-drafter`); `hidden-state-drafters` |
| `verifier` | `chain-verifier` | |
| `drafter` and `verifier` | | `draft-trees`, fused (against `greedy-head-drafter` with `chain-verifier`) |
| `sampler` | | `token-sampling`; `token-constraints` (against `token-sampling`) |
| `embeddings` | `memory-table-rows` | `lookup-table-rows` (against `memory-table-rows`) |
| `norms` | `torch-norms` | `fused-norms` (against `torch-norms`) |

Three entries fill no slot themselves and lend their code to plugins that do: async-expert-contributions,
expert-streamed-prefill (whose moe_block is `experts-reference`) and checkpoint-storage (model-template's source
`checkpoint_storage`: the prompt cache's disk tier is its `RawStore`). Three entries are no plugin
(`ENGINE_SERVICES` in [cli/crit/plugins.py](../cli/crit/plugins.py)): artifact-loading, model-import-audit and
device-speculative-round, since a model plugin calls them and no slot holds them. What Core does for every engine
(scheduling, the host's handoffs, host memory admission, recorded decisions, the captured prompt chunks' buckets) is
Core's, with no entry ([inference](../inference/README.md)).
The plugin system itself is Core's, since an engine loads with it: `crit_plugins` in
[core/python](../inference/core/python/README.md) holds the manifest, the assembly, the slot interfaces and device forms, the
kernel loader, Core's round driver, prompt graphs and general capture helper, the composition helpers, the test
helpers and the ablation's variants, and holds no technique. The library and `crit plugins` are crit's command line
([cli/crit/plugins.py](../cli/crit/plugins.py)).

`crit plugins add ENGINE/plugins ID...` copies library plugins into an engine with their `reference` and
`test_with` plugins, so their tests run there. Each plugin's folder is copied whole to its place in the library: a
plugin to `ENGINE/plugins/CATEGORY/ID/`, a technique with its README, code and operations.json, and
`ENGINE/plugins/plugins.json` marks the folder of plugins.
Code a plugin imports from another plugin of the engine is that plugin's copy, as in the library; the code of a
technique that is no plugin of the engine goes to `ENGINE/plugins/_sources/` at its path in Inference
(`_sources/experts/expert-streamed-prefill/code`), and the copied manifest points there. A plugin the engine has already is
kept as the engine's own, and so is a source it has a copy of already; naming a plugin the engine has is refused,
unless `--update` asks to replace the engine's copy with the library's current one (where `crit plugins add` put
it; the engine's own plugins that read it or name it as their reference stay as they are). The command lists the
needs no plugin of the engine provides:
the engine's own facts (`draft:head`), or a slot whose plugin is still to be chosen. The copy is the engine's from
then on: it changes it like the rest of its source.

The library goes on changing after the copy. `crit plugins status ENGINE/plugins` says how each of the engine's
plugins, and each folder of code under `_sources`, stands to it: `current` (the library's files as they are now),
`behind` (a copy of an earlier library version, which the engine did not change: it names that version's commit
and date and counts the library's changes since), `changed` (a copy of no library version, so the engine changed
it) or `own`. It reads the versions from the history of the crit checkout the library lies in; with the library
of an installed wheel, which has none, a copy that is not current `differs`. `--json` prints the rows.
`crit plugins update ENGINE/plugins` replaces every copy that is behind with the library's current one, the code
under `_sources` too, and leaves the copies the engine changed and its own plugins as they are (`--dry-run` says
what it would replace). An engine that took a library plugin unchanged gets the library's fixes that way; its
tests and its Eval then say whether it keeps its results.

Every slot has library plugins that run on the device; those of every slot but `model` have their host form as before
and the slot's [device form](#device-form) in torch, over providers where one covers the arithmetic and crit's own kernels
where none does, each with its torch fallback ([kernels and plugins](#kernels-and-plugins)). Their facts say which
[device extensions](#device-extensions) they provide (each plugin.json's `provides`):

| Slot | Library plugin | Device form |
| --- | --- | --- |
| `kv_cache` | `attention-state` | A paged KV pool of every sequence: BF16, FP16, FP32 and FP8 E4M3 pages with the layer's scales (static ones from the checkpoint through `kv:scales`), FP8 E4M3 (`fp8:row`), INT8 or NVFP4 (`nvfp4`, quality mode speed's: E2M1 codes with an E4M3 scale per 16 values) pages with one scale per position and KV head, copy-on-write forks, pools of keys only and rows at chosen slots (`kv:keys`); rows of up to its `window` tokens read as window rows; with `step_rows`, a step's slots and window rows' metadata in device buffers at fixed addresses, so a model replays its decode steps from CUDA graphs; round slots for captured rounds (up to `round_rows`, pages reserved at bind, slots computed and lengths committed on the device) and prompt buffers for captured prompt chunks; over FP8 and INT8 pages a fresh buffer of a prompt chunk's own 16-bit keys and values (`fresh_mib`, off by default: 0 reads the chunk from the pages, which keeps a scored continuation on the served decode's reads; facts `prompt_kv`, `prompt_kv_fresh_tokens`); its unused pages lent to a device expert cache (`spare`, `lendable()`, `on_reserve()`); pools of sliding-window layers whose sequences are rings of pages (`kv:sliding`: `sliding`, `span`, `positions`; fact `kv_sliding_bytes_per_sequence`); pages written by crit's kernel paged-kv-attention where it loads; `kv_bytes_per_token` in its facts |
| `attention` | `softmax-attention` (base), `partitioned-attention` | Each row's queries over its sequence's pages read in place (one device form, attention-state's code/device_attention.py): FlashInfer's paged prefill over 16-bit and FP8 prompt rows when FlashInfer is installed (the KV split pinned, so a row does not depend on the rows beside it); decode and verify windows of every page type through crit's kernel paged-kv-attention's split-KV reader (KV partitions walking each row's length on the device, merged by their log-sum-exps; block lists take PIECE_PARTITIONS in every launch, so prompt, step and round rows sum a list in one order), in a step as in a captured round, so a decode row's bits are the same in both and plain, log-probability and replay requests decode what a drafted round decodes (softmax-attention's `decode: flashinfer` reads a step's window rows with FlashInfer's decode instead, for engines that decode in steps only), with tree masks and block lists; fp8:row and INT8 prompt rows through its prompt reader; otherwise the rows gathered and torch's SDPA, or a masked softmax over the page tables that captures in a CUDA graph. Captured prompt chunks read the staged prompt table on the device. `prompt_reader`: `prefill` (the default) reads prompt rows through a prompt reader, the fastest and another reduction than decode rows'; `decode` reads a step's prompt rows and captured chunks in the decode's reduction (window rows of up to 64 columns through the split-KV reader, or its torch fallback), so a scored token equals the same token served, bit for bit (facts `prompt_reads`, `served_vs_scored`). `prompt_precision` (default `16-bit`; `int8`, `int8-fp8`, `fp4-fp8` in quality mode speed only, never chosen by itself) reads prompt chunks through paged-kv-attention's `low-prefill` (SageAttention2's INT8 Q K^T over smoothed keys and FP8 P V, row-exact) where its feature check serves the pool, the 16-bit prompt reader elsewhere (attention-state's README, "Low-precision prompt chunks"); a model plugin takes it through the attention slot, with no option of its own. partitioned-attention is the same on one GPU, with log-sum-exps and `merge` for partials of other devices |
| `projections` | `projections-dense` (base), `quantized-projections`, `host-expert-arithmetic` (cpu) | BF16 matrices (`out_dtype` FP32 for logits, on the CPU too). quantized-projections: stored BF16, FP8 (per channel or tensor), MXFP8, NVFP4 and AWQ / GPTQ INT4 matrices (INT4 with a zero point a group, repacked at load); with `prompt_gemm: native` the quantized prompt GEMMs on crit's own kernels, and with `auto` (the default) only where they measured faster than the provider path; MXFP8 checkpoints' own activations with `mxfp8_activations: mxfp8`; prompt rows through cuBLASLt (torch's scaled matmul) with FP8 or NVFP4 activations, or with 16-bit activations on the matrix decoded a chunk of rows at a time (BF16, FP16 accumulation or FP8 rows by `prompt` and `prompt_roles`; FP8 matrices' W8A16 with `fp8_activations: bf16`); with `prompt_gemm: pinned` every format's prompt GEMMs on one split-K-free cuBLASLt algorithm per shape and format, chosen at load (pinned-gemm), and with `fixed_tiles` the BF16 and weight-only ones through fixed-tile-gemm, so a prompt row's bits are the same at every prompt length, chunk and padded bucket (`row_invariance` `prompt_rows`); decode rows (up to `decode_rows`, 16) through mma-rows' tensor-core tile or decode-gemv's GEMVs at the prompt rows' activations (`decode_activations: prompt`) or 16-bit ones, each row's bits alone and batched; short prompts through the tile as far as it measured faster (`tile_rows: auto`); every call path of a matrix run once at load, so no request compiles; the prompt arithmetic of every format in its facts (`prompt_arithmetic`); draft-only matrices re-encoded at load (`encode`). host-expert-arithmetic: stored NVFP4 / INT4 matrices weight only (the FP32 order) or W4A4 / W4A8 (the integer block order) on the CPU, BF16 a row at a time, every row's bits those of the row alone at any count |
| `recurrence` | `sequential-recurrence` (base), `recurrent-state-recovery`, `householder-recurrence` | Every sequence's FP32 state and convolution window in a pool; decode tokens and verify windows of a step or a captured round in one column-scan launch (recurrent-scans where installed, else torch), the accepted prefix kept on the device (`commit`: deferred, checkpoints or recompute); prompt rows of up to `exact_rows` tokens (by default -1: the model's longest prompt span once it tells it, at least 512, so every span runs the scan and a prefix's rows equal the whole prompt's whatever prefill_chunk a route pins; a stated value otherwise, 0: none) through the same scan, so their bits are a decode's, and longer ones through fla's chunked kernel (sequential-recurrence; each of its autotuned Triton kernels pinned to one stated tile, `FLA_TILES`, since fla's autotune picks among tiles of other bits) or recurrent-scans' two-pass prefill (recurrent-state-recovery); which one a chunk runs and on which tiles follows from the configuration, never from a timing (a model whose chunk grid stays within `exact_rows` keeps every prompt row exact and a prefix's rows equal to the whole prompt's); householder-recurrence: a gated DeltaProduct layer's `steps` updates a token as those rows over sub-tokens, its state pool counting sub-tokens and its convolution window tokens |
| `router` | `topk-router` (base) | Softmax or sigmoid routing, correction bias, group limits, renormalization: one launch of crit's kernel topk-routing where it loads and the rule has no group limit, torch otherwise; capture-safe (a row of NaN logits still picks valid distinct experts, NaN ranking below -inf) |
| `experts` | `experts-reference` (base), `expert-offload`, `grouped-experts`, `host-expert-tier` (cpu), `heterogeneous-expert-dispatch` | expert-offload: experts larger than the device in one plugin, the model calling it as for experts that fit (begin, load, open, forward), its decision tree placing them on the device, in host memory behind a device cache in every byte the device has free while the engine serves, or in a file, misses computed by the CPU tier while the link copies them in beside the round (or copied over the link), prompt chunks staged, a diagnosis in its telemetry. experts-reference: the routed SwiGLU block over the experts' dense matrices, FP64 products in fixed chunks, capture-safe. grouped-experts: each expert one bundle in its stored format (bf16, fp8 channel or block, nvfp4 W4A16, or with `activations: nvfp4` each NVFP4 layer as its stored matrices declare, W4A4 where they carry input scales, int4, mxfp4), the routes grouped by expert on the device over the plugin's bundles or a residency cache's slot store, through crit's kernel grouped-experts or its torch fallback; a route's bits independent of the rows beside it and of decode against prompt; a long prompt chunk runs in parts, each combined into its tokens' rows as it goes, one prompt workspace serving the shorter prompt-sized calls of its shape. host-expert-tier: NVFP4 W4A4 / INT4 W4A8 experts in host-expert-arithmetic's declared integer block order on the CPU (a native tier built at load over a pinned worker pool, or torch with the same bits). heterogeneous-expert-dispatch: on CUDA, the routes an expert cache sends to the CPU (slot -2) computed by host-expert-tier's tier and joined inside the stream through one of the host's handoffs, the split never changing a bit |
| `expert_residency` | `device-expert-cache` | The directory on the device (`experts:cache`): one capture-safe plan launch and one fill launch per routed layer (a slot table: slot, -1 not routed, -2 the CPU tier), fills by SM loads from a registered host store, prompt chunks through a copy-engine ring that never admits, a KV pool's unused pages as slots, clock or ranked policy, telemetry and per-row counters through `count_round`; the same cache over opaque byte rows of the model's own layout (`experts:rows`: `row_store`, `row_cache`, read back by `cache.rows()`) |
| `expert_source` | `expert-tensors` (base), `ssd-expert-materialization` | Bundle stores (`experts:store`, `open_store`): bundles in registered host memory with a device view, or a file tier read by a native reader behind a host tier, which a cache fills from on the host; `csf_scales` keeps NVFP4 scale components CSF-compressed in the store |
| `embeddings` | `memory-table-rows` (base), `lookup-table-rows` | A device table, or (memory-table-rows' `host`, lookup-table-rows' `open`) a table in registered host memory gathered over the link; lookup-table-rows also reads tables in files (native positioned reads, prefetch into a hot-row cache, the gather a host function a CUDA graph captures) and stored NVFP4 rows decoded on the device |
| `norms` | `torch-norms` (base), `fused-norms` | torch ops with every reduction through torch's fused rms_norm (torch's mean over a row is not row-invariant at hidden widths); fused-norms: FlashInfer for the calls whose function it computes exactly, one launch per call of crit's kernel fused-norms for the rest, torch-norms' arithmetic where it is not there |
| `sampler` | `token-sampling`, `token-constraints` | Core's sampling law over logits rows, Core's Philox draws; `staged(rows, device)` keeps a step's rules in device buffers and draws on the device, so a model captures its sampling in its decode graph; inside captured rounds (`rounds:sampler`) its sampling law (sampling.cu, built at load) draws drafts with their sparse laws, predicts every verify column by rejection sampling and scores the emitted tokens, or the torch law. token-constraints masks each constrained row to its allowed set first (in captured rounds with each slot's mask staged beside its rules) |
| `placement` | `device-placement` (base), `dense-layer-offload` | Every tensor on the device (`reserve_mib` kept free beside the plan), or with `off_device` the groups of those name prefixes (routed experts' bundles, lookup tables) in host memory, then files, and `slots()` to size a device expert cache; whole layers on the device while they fit and the rest in host memory, by dense-layer-offload's planner over measured rates (host policy code) |
| `drafter`, `verifier` | `greedy-head-drafter`, `chain-verifier` (base); `mtp-decode`, `hidden-state-drafters`, `draft-vocabulary-subset`, `draft-trees` | Host policy over the engine's draft head (`draft:head`), and inside captured rounds `draft:device` / `verify:device`: the chain over the model's device draft head, copies from device token histories (mtp-decode, `override` putting long copies over the head's chain), d2t mapping and the confidence cut on the device, subset rows chosen again on the device, trees; the chain accept and the tree walk on the device |

The library's model plugins are built on one core, [model-template](../models/core/model-template/README.md): the
architecture as [model techniques](../models/techniques/README.md) (grouped-query and gated softmax attention, block-sparse attention
with an indexer, latent attention, relative attention, gated delta-rule layers, hashed n-gram table rows, SwiGLU MLPs,
mixtures of experts over any experts plugin, residual schemes; the checkpoint's MTP layer as the device draft head)
composed by a layout, data that each finished model plugin keeps beside its manifest
([models/cache](../models/cache/README.md): one plugin an architecture family, extending the core) over
the layer kinds several families share ([What belongs in crit](CONTRIBUTION_CRITERIA.md)), on the serving contracts
every model plugin keeps: exact rows, prompt spans timed at load within crit serve's cancel grace and the device's
room, a placement plan of every device tensor, captured rounds and prompt chunks, the prompt cache, fixed-text scores
in the prompt's spans. An engine whose checkpoint a finished model plugin serves starts from it with no model code
of its own; one whose architecture none serves builds its model plugin on the same core, with a layout file and block
classes of its own (`model_plugin(folder, blocks=)`), keeps it (`crit models cache add`) so it is built once, and
writes a model plugin from scratch only where the layer loop itself differs. Each finished model plugin is tested as
a whole engine through Core's loader against transformers on a
small random checkpoint. [test_device_engine.py](../tests/test_device_engine.py) shows a hand-written model plugin
whole, as Core's tests use one: the KV pool, attention,
projections, sampling, fused-norms and placement plugins copied with `crit plugins add` beside a Llama-layout model
plugin, run by Core's loader on a GPU, give transformers' log-probabilities and greedy choices for the same checkpoint,
decode the same tokens batched as alone, and decode the same tokens with torch-norms in fused-norms' place.
[test_hybrid_engine.py](../tests/test_hybrid_engine.py) does the same for a hybrid mixture of experts: a
Qwen3-Next-layout model plugin over the library's gated-delta recurrence, top-k router, experts block, expert store and
norms beside the attention, KV, projection and sampling plugins, against transformers' FP32 arithmetic on the same BF16
weights, and again with grouped-experts in the experts slot.
[test_device_engine_rounds.py](../tests/test_device_engine_rounds.py) decodes through Core's captured rounds.

One library technique plugin is still a host reference (it names no `devices`): expert-residency, a host planning
tool whose device counterpart is device-expert-cache. An engine does not serve a host reference: Core's loader refuses
one in a served selection. Host references and every plugin's host form are the oracles a device plugin is tested
against. An engine's own plugin in a slot keeps the slot's interface, options and tests, puts its own device code
behind the device form (`forward`, `matmul`, `sample`, `select`, ...), declares the device it runs on, and is
compared with the library plugin it came from.

## Ablation

`crit run --id RUN_ID ablate --candidate ID` serves a packaged candidate built from plugins under a check attempt,
then for each variant builds the engine again, in a fresh host process (`crit run --same-host`: the same resident host), with that variant's `plugins` over the
candidate's configuration (the model's files and device weights stay loaded), checks that the engine reports the
variant's plugins, sends the run's cases and runs crit smoke. An engine built again in the host runs its first
requests cold, so each case is sent until two requests in a row take the same time per decode round (within 3%, at
most 8 requests) before its `--repetitions` (default 3); a case whose workload has no warmup is not warmed. The
variants (`crit plugins variants` lists them):

| Variant | Plugins |
| --- | --- |
| `full` | As built |
| `base` | Every slot at its base |
| `without:ID` | As built, with ID's slots at their base |
| `only:ID` | At the base, with ID in its slots (when two or more plugins switch) |

A slot every engine fills, or one a plugin in use requires, has the plugin in use as its default base, so no variant
switches it: to measure a swap there (one experts plugin for another), name the other plugin in the candidate's
`plugins.base` for that slot, and `without:ID` serves the engine with it.

A variant that equals an earlier one is served once and lists the other names in `also`; one its plugins refuse
(an attention kernel without the KV format it reads) is reported as refused and not served. Variants are checked
against the engine's own facts as the candidate's selection shows them: what its plugins need and none of them
provides, which the engine as built supplies. `--variant NAME` serves only some of them, `--no-smoke` leaves the
suite out, and `--smoke-test TEST` runs some of its tests.

The run's cases are the workload the user captured, often one prompt. A plugin whose effect depends on the text it
decodes (a drafter, copied drafts, a draft width, a vocabulary subset) can look neutral there and still cost decode on
long prompts or other languages. `--data EVAL_DATA` adds crit-eval's speed cases and held-out prompts to every
variant (`eval:ID`, `eval:heldout:ID`): each request is the case's messages at the model's sampling as Eval sends them,
`--seeds N` requests each (default 3, one seed apiece where the package declares seeded sampling), and the report
judges each plugin on their geometric mean with the run's cases (prefill on Eval's long prompts alone). Use it on every ablation of a drafting engine.

`--set PLUGIN.OPTION=VALUE[;PLUGIN.OPTION=VALUE...]` (repeatable) serves an option variant `set:...`: the full
selection with those options changed, on the same cases. With `--set` and no `--variant`, only `full` and the option
variants run, so `ablate --data EVAL_DATA --set mtp-decode.override=0 --set attention-state.fresh_mib=64` is an
in-process A/B of two options against the engine as built, on Eval's text, without writing a probe script. Each
option variant gets a row like a plugin's, its `in_engine` changes against `full`.

The level the engine asks of its rows ([exactness](#exactness)) is set the same way: `--set exactness.prompt=repeatable`
(or `exactness.decode=LEVEL`, or `exactness=LEVEL` for both phases) serves the candidate asking that level over its
own, so the report says what a level costs or gains before a candidate is built for it. Each variant's row carries the
engine's `exactness` fact, what was asked and what each plugin kept; a variant whose plugins keep less than it asks
fails with Core's refusal.

`--rounds N` serves every variant N times in alternating order (as listed, then reversed), as `crit eval ab`
alternates two engines, crit smoke in the first round alone. A short bench's variants are served minutes apart, and
the device drifts between them (clocks, temperature, other processes) by more than a small change: one pass judges
against 3% noise. With rounds each comparison is made round by round, between variants served side by side: each
change is the median of the rounds' paired changes (the row's `paired` lists them, per KPI), and a KPI counts as
better or worse only where every round's change lies on that side and their median beyond 0.5%. A 1% change is
measurable that way (`tests/test_run_ablate.py` resolves one in four rounds), at N times the attempt's time: ablate
the few variants in question (`--variant`, `--set`) with `--rounds 4`. Each variant's row then holds the median KPIs
and per-case figures over its rounds and `rounds`, each round's state, load time and KPIs.

The ablation is one check attempt, so it has the run's check process cap (an hour by default) for two variants
and two more per plugin, each built again, benched and smoke-tested (crit smoke takes a minute or two on a working
engine). When they do not fit, serve `full` and the `without:` variants in one attempt and `base` with the `only:`
ones in another: each report judges the plugins from the variants it served. An attempt that runs out of time keeps
the report of the variants it served and leaves the rest unmeasured.

The report, `candidates/ID/logs/ablation-ATTEMPT.json`, holds each variant's per-case medians (decode and prefill
tokens per second, time to first token, tokens per round) and warmup requests, their geometric mean over the cases
with the time per decode round they give, its crit smoke items, and a row per plugin. Prefill is scored as Eval scores
it: with `--data`, over the long prompts of Eval's protocol (`speed.prefill_cases`) alone, which the variant's
`prefill_cases` names; the short prompts count in the time to first token. Without them it is the mean over the run's
own cases, often a few hundred tokens long, where a prompt-path change that pays on long prompts can look neutral:
judge one with `--data` or on an Eval of the candidate.

| Field | Meaning |
| --- | --- |
| `in_engine` | Each KPI's relative change, `full` against `without:ID`: what the plugin adds to the engine as built |
| `alone` | `only:ID` against `base`: what it adds on its own |
| `breaks` | crit smoke tests that fail with it and pass without it (`load` when the engine only loads without it) |
| `verdict` | `breaks`, `pays` (better by more than the noise, 3%, on some KPI and worse on none; with `--rounds`, better in every round and by more than 0.5% in their median), `slows`, `trades` (better on one KPI, worse on another), `neutral` or `unmeasured` |
| `prefill_cases` | The change of prefill on each prompt it is scored over, `in_engine` and `alone` |
| `paired` | With `--rounds`: each KPI's change in every round, `in_engine` and `alone` |
| `judged` | The KPIs the verdict read (below: the time per decode round in place of decode where both variants draft) |

Where both variants of a comparison draft (more than 1.05 tokens a round), the row also compares their time per
decode round (`round_ms`). A plugin outside the drafter changes how long a round takes, while the tokens a short bench
accepts per round move with what it samples: two variants that accept 3.2 and 3.8 tokens a round can decode at the
same speed with one round 20% faster. So such a plugin's verdict reads `round_ms` in place of decode; a plugin in
the drafter or verifier slot, whose drafts are what a round keeps, is still judged by decode.

A short bench is not Eval: its numbers rank variants of one engine on one machine in one session, and a change
within the noise is no result. Use the ablation to decide what goes into the candidate Eval measures: drop or fix a
plugin that breaks or slows the engine, keep one that pays, and give each plan lever that fills a slot its fate
from it (that lever is one plugin, by the same id). The ablation records no check and no benchmark; its report is
the attempt's evidence.

## Tests of crit plugins

`tests/test_plugins.py` covers manifests (references, sources, test_with), selections (fused plugins, needs,
conflicts, options, cycles), the assembly (order, memory budget, closing on failure), the test runner and the
ablation's variants and verdicts. `tests/test_plugin_library.py` runs every library plugin's tests, holds every
Inference entry to being a plugin, lending one its code or being an engine service, checks that each kernel a plugin
declares is one its code asks `load_kernel` for and is one of crit's kernels (`kernels/techniques/<family>/<id>/kernel.json`),
and adds plugins into a temporary engine where their tests pass again. `tests/test_device_contracts.py` holds
plugins to the device extensions they provide, and `tests/test_core_rounds.py`, `tests/test_python_rounds.py` and
`tests/test_device_engine_rounds.py` cover Core's round driver, `tests/test_captures.py` its general capture helper
and `tests/test_plugin_compose.py` plugins built on plugins.
`tests/test_run_ablate.py` packages a toy engine built from three plugins as a run's candidate, serves it through
crit serve and ablates it: drafting three tokens a round pays, the slow attention plugin slows the engine, an
engine that does not report its plugins fails every variant, and in four alternating rounds an option that makes
decode rounds 1% longer slows the engine while the same options served again change nothing.
