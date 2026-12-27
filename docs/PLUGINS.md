# crit plugins

Every crit engine is Core plus plugins, and nothing else. Core is what every model and every device share: requests,
sessions, admission, the step scheduler, stop rules, sampling control, chat templates, the serving and Eval contracts.
Whatever depends on the model or the device is a plugin in a slot: the architecture in `model`, where tensors live in
`placement`, the matrix kernels in `projections`, the attention kernels in `attention`, the KV format in `kv_cache`,
the sampler in `sampler`, the drafter in `drafter`, and so on. A plugin is a folder with a manifest, its code and its
tests. Core's loader puts the plugins together once, at load, so a plugin costs nothing per token and CUDA graphs
capture it like any other code.

A build gets three things from that before Eval measures anything:

- **Each plugin is tested alone** against a reference (`crit plugins test`).
- **The selection is checked** at load: one plugin per slot, every need met, no conflict, one memory budget.
- **Each plugin's effect is measured on the one engine** by [`crit run ... ablate`](#ablation): which plugin pays,
  which slows the engine and which breaks it.

An engine starts from crit's [library](#the-library). `crit plugins add` copies plugins into it, and from then on they
are the engine's own code: it may replace their insides with its own device code while the same tests keep passing, fuse
two techniques into one plugin that fills both slots, or write its own for any slot. It cannot run code outside them:
crit serve, crit-eval and `crit run` run nothing else ([the engine](#the-engine)).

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
| `fills` | The slots it fills. A fused plugin fills several. One that fills none is a core other plugins extend: it has no `entry`, and no engine selects it |
| `needs` | Facts the rest of the engine must provide: another plugin's `provides` or the engine's own (its GPU, its model's layout). A list as an item is met by any one of its facts |
| `provides` | Facts it gives the plugins that need them. Two plugins never provide the same fact |
| `needs_when` | Needs that hold only where a fact does: `{"stored:nvfp4": ["cuda:fp4"]}` for a plugin that decodes NVFP4 only on FP4 tensor cores |
| `conflicts` | Facts it cannot run beside |
| `supports` | The model's kinds it can serve beside: `layers` (of `full_attention`, `sliding_attention`, `linear_attention`, `other`), `states` (of `kv`, `recurrent`, `window`) and `otherwise`, the alternative to name. The model plugin states its kinds in `resolve()` (`layer_kinds`, `state_kinds`), and a selection with a kind not listed is refused at candidate creation and at load |
| `requires` | Other slots its code calls, which a selection must fill: a hybrid architecture's `model` plugin requires `recurrence`, a mixture of experts' the expert slots |
| `requires_when` | The same where a fact holds: `{"model_type:qwen3_next": ["recurrence", "router", "experts"]}` |
| `devices` | `cuda`, `rocm`, `metal`, `vulkan`, `cpu`, or `host` for a policy slot (`placement`, `expert_source`, `drafter`, `verifier`), whose code decides rather than computes. A plugin without devices is a host reference: an oracle for tests, which no engine serves |
| `options` | Its settings, each `{type, default}` (`int`, `float`, `bool`, `str` or `choice` with `choices`; numbers may have `min` and `max`) with a `description` of what each value does and costs, the option's full reference. An option that drops or approximates the model's work adds `approximates: {exact: [the values that compute the model as stored], what: what the others change}`: the engine's facts list the ones its configuration sets (`approximations`), and an ablation says that speed alone does not judge them |
| `entry` | `FILE.py:FUNCTION`, its factory |
| `reference` | The plugins its tests compare it with: the slot's plain plugin, or for a fused plugin the separate plugins it must equal |
| `test_with` | The other plugins its tests assemble beside it, which must be in the engine too |
| `sources` | Folders of code it imports, by name: `{"sampling": "code"}` makes `code/` the subpackage `.sampling`; `"../token-sampling/code"` imports another technique's; another plugin's folder imports as in its own plugin ([plugins built on plugins](#plugins-built-on-plugins)) |
| `extends` | The name of a source that is the plugin it extends, whose options it takes |
| `kernels` | crit's kernels its code loads, each `{name, fallback}` and optionally `backend` ([kernels and plugins](#kernels-and-plugins)) |
| `steps` | `model` only: `{"lanes": n, "pending": n}`, the most requests it steps at once (2 or more) and the most that wait ([step settings](#step-settings)) |
| `tool_format` | `model` only: `FILE.py:NAME`, the `crit_core.text.ToolFormat` its model writes tool calls in, where `crit_core.text.tools` registers none for the chat template. The file imports only the standard library and `crit_core`. A grammar cannot write such a syntax, so forced calls stay undeclared |
| `reasoning_format` | `model` only: `FILE.py:NAME`, the `crit_core.text.ReasoningFormat` (opening and closing markers) its model thinks between, where `crit_core.text.reasoning` registers none. crit serve splits `reasoning_content` by it and declares the thinking budget |
| `images_when` | `model` only, with `inputs:images` provided: the checkpoint facts one of which says a checkpoint carries images (`["section:vision_config"]`), for a plugin that also serves checkpoints without. A loaded model whose `info()` states `images: false` serves none either |
| `tests` | Its test folder (default `tests`) |

The factory, `create(context, options, parts)`, returns the plugin's object. `parts` holds the plugins created before
it, by slot: a plugin is created after every plugin whose facts it needs. Under crit serve, `context` is also the
[model context](SERVING.md#cores-resident-adapter): device weights leased through `context.device` and stores kept with
`context.keep(name, key, build, close)` stay loaded when the engine is built again in the same host.

Two optional module-level functions answer before any plugin exists:

- `memory(context, options)` returns `{"device": bytes, "host": bytes}`, the workspaces the factory allocates
  ([memory](#memory)).
- `resolve(context, options, dry)` returns the engine facts it can tell from the checkpoint's headers, its options and
  the selection, with no weights read and no device touched (`dry` has `plugin(slot)`, `facts(slot)` and
  `module(slot)`). Core refuses an engine whose facts are not what its plugins resolved. `crit plugins resolve PACKAGE
  --model M` prints them in seconds, and `crit run` checks a plan's `kv_bytes_per_token` against them.

The object may also have `facts()` and `telemetry()` ([facts and telemetry](#facts-and-telemetry)), and `close()`,
which Core calls in the reverse order of creation. It closes the device memory the plugin made and leaves no reference
that outlives the engine ([a close returns its memory](#a-close-returns-its-memory)).

### Every engine is plugins

Every engine fills the required slots (`REQUIRED_SLOTS`): `model`, `placement`, `projections`, `attention`, `kv_cache`
and `sampler`, and any slot its plugins `require`. A selection is checked as a whole (`check(..., device="cuda")`):
every required slot filled, every plugin running on the engine's device, or on the host in a policy slot.

- **`model`** is the architecture: its layer plan, its weight names and the forward pass, written over the other slots'
  plugins. It steps many requests at once (`max_concurrency` of 2 or more) and is refused if it cannot
  ([the model plugin](#the-model-plugin)).
- **`placement`** says where each tensor lives (the device, host memory, files) before anything loads. The base
  `device-placement` puts everything on the device and refuses a model that does not fit.

Core names the engine's own slots ([manifest.py](../inference/core/python/crit_plugins/manifest.py), `SLOTS`): `model`,
`placement`, `kv_cache`, `drafter`, `verifier`, `sampler`. A layer part's slot is defined by its base plugin's manifest
(`defines`, [contracts.py](../inference/core/python/crit_plugins/contracts.py)) with its host interface, device form,
comparison cases and facts: `attention` (softmax-attention), `projections` (projections-dense), `experts`
(experts-reference), `expert_source` (expert-tensors), `router` (topk-router), `recurrence`
(sequential-recurrence), `norms` (torch-norms), `embeddings` (memory-table-rows). A new layer part is therefore a
definition its technique adds, not a change to Core. Scheduling is no slot, since every engine batches, nor is the
choice of a captured graph.

### Plugins built on plugins

A plugin that changes part of a library plugin subclasses or wraps it instead of copying it. It names the plugin among
its sources and, to take its options, in `extends`:

```json
"sources": {"base": "../experts/topk-router"},
"extends": "base"
```

The base's modules import as in their own plugin (`from .base.plugin import TopKRouter`). A wrapper creates the base's
object with `crit_plugins.compose.create_base(__name__, context, options, parts)`, or a plugin of the engine that an
option names with `package_plugin(context, plugin_id, parts, options)`. The extension states its own `fills`, `needs`,
`provides` and `devices`: a fact of the base (`rounds:<slot>`) is the extension's only once its own tests show it.
[test_plugin_compose.py](../tests/test_plugin_compose.py) shows a fused router over topk-router.

### Slot interfaces

Each slot has a host interface: the methods its host references and every plugin's tests speak, with token ids, rows of
numbers and dicts. Core's slots are in [crit_plugins/slots.py](../inference/core/python/crit_plugins/slots.py)
(`INTERFACES`), a defined slot's in its definition (`defines.slots.SLOT.host`):

| Slot | Methods |
| --- | --- |
| `model` | `info`, `open`, `step`, `commit`, `retire`, `score` (and optionally `admission`, `native_rounds`, `prepare`) |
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
| `recurrence` | `prefill` |
| `embeddings` | `load`, `rows` |
| `norms` | `rms_norm_rows`, `gated_rms_norm_rows`, `rope_rows`, `act_mul_rows`, `l2_norm_rows`, `stream_sum_rows`, `stream_add_rows` |

A drafter's proposal is `{tokens, parents, laws}` (node 0 the pending token, `parents[i] < i`, so a chain has parents
`-1, 0, 1, ...`), and a verifier's `accept` returns `{tokens, accepted, path}`. The engine's own facts have one name
across plugins: `draft:head` (the draft model's `head(paths, rows=None)`), `draft:head-rows` (it scores a subset of the
vocabulary), `taps:hidden-states`.

### Device form

A plugin that names a device adds its slot's device form: the methods the model plugin calls inside its batched step,
with torch tensors on the engine's device (Core's slots:
[crit_plugins/device.py](../inference/core/python/crit_plugins/device.py), `DEVICE_INTERFACES`; a defined slot's:
`defines.slots.SLOT.device`). Both forms run the same arithmetic: the plugin's tests compare its host form with the
slot's reference and its device form with its host form. An engine refuses a plugin without its slot's device form.

| Slot | Device form |
| --- | --- |
| `projections` | `load(tensors, format, role=None, encode=None)` (bf16, fp8:channel, fp8:tensor, mxfp8, nvfp4 as stored, `{weight, scale, global_scale, input_scale}`; awq and gptq as stored, `{qweight, qzeros, scales}` (gptq also `g_idx`); role, the matrix's part in the model's own words, where the model plugin gives one (`head` is the output head, which quantized-projections holds in NVFP4 in quality mode `speed` with exactness `relaxed` and in FP8 in `speed` otherwise: [precision](#precision)); encode, for a matrix only a drafter reads, the format the plugin re-encodes it to, recorded in its facts as `draft_encoding`), `matmul(x, matrix, out_dtype=None, prompt=False)` (decode rows, each row's bits those of the row alone in a call of up to the rows the matrix takes: [row invariance](#row-invariance); `prompt=True` for a prompt chunk, which takes the prompt rows' arithmetic at every length, so a short prompt is not multiplied as decode rows) |
| `kv_cache` | `pool(layers, kv_heads, head_dim, tokens, device, dtype, *, value_dim=None)`: a KV pool (`crit_plugins.device.KV_POOL`) with `open`, `close`, `fork`, `length`, `reserve(batch)` (each token's KV slot), `write(layer, slots, keys, values)` (a slot below 0 skipped), `keep(sequence, length)` and `gather(layer, sequence, count)` (a sequence's keys and values), and `kv_heads`, `head_dim`, `value_dim` (0: a pool of keys only, with `kv:keys`); `assertImplements` writes, forks, rolls back and gathers through it |
| `attention` | `forward(layer, queries, pool, batch, scale=None)`: each token attends its sequence's KV up to its position, over a StepBatch or (with `rounds:attention`) a RoundBatch; with the attention facts also `blocks` and `block_size` (`attention:blocks`: each token reads only its listed KV blocks, chosen canonically by `crit_plugins.device.topk_blocks`), `parents` (`attention:tree`: a verify window's columns see their ancestors in the draft tree), `lse=True` (`attention:lse`: each token's log-sum-exp beside its output) , `sinks` (`attention:sinks`: each query head's sink logit, one more position with no value in every token's softmax), `sliding` (`attention:sliding`: a sliding window, a token's last positions), `latent=R` (`attention:latent`: latent attention over a pool of keys only whose rows are each position's latent then its rotary key, the latent the value too; with `blocks` or `sliding` as above, never `parents`) and `bias` (`attention:distance-bias`: each token's scores added for the positions just behind it, by how far behind) |
| `recurrence` | `pool(layers, heads, keys, values, device, sequences=None, widest=0, conv=None, key_heads=None, rows=None)`: a state pool with `open`, `close`, `fork`, `accept(sequence, count)` (any prefix of a row of up to widest + 1 tokens), `state`, `window` and `flush`; `forward(layer, query, key, value, log_decay, beta, pool, batch, geometry)` over a StepBatch or RoundBatch, each decode or verify row's bits its own; `convolve(layer, x, weight, bias, pool, batch, activation='silu')`, the causal depthwise convolution over each sequence's window in the pool (`conv=(channels, kernel)` or `(channels, kernel, dilation)`: the window the last (kernel - 1) * dilation inputs) |
| `router` | `select(logits, top, bias=None)`: each token's routed experts and their weights, by the host form's rule. A plugin with `typed` also reads BF16 or FP16 logits as their FP32 values and takes `weights_dtype` (each weight the FP32 value of its rounding to that dtype): a model's casts around the call, in the call |
| `experts` | `load(layer, expert, gate_up, down, format='bf16')` (bfloat16 matrices, or the stored tensors as projections' `load` takes them: fp8:channel, fp8:block, nvfp4, int4, mxfp4; a plugin refuses a format it does not compute), `forward(layer, x, ids, weights)`: the routed SwiGLU block of each token row over the layer's loaded experts, FP32 out, a token's result independent of the rows beside it (a store of bundles goes through `experts:bundles`) |
| `embeddings` | `store(rows, format=None, scales=None, scale=1.0, dtype=None, device=None)` (a table on the device, or stored NVFP4 rows with their E4M3 scales and global scale, decoded on lookup; `device` the one it serves, by default the one `rows` are on, so a host table's rows read on the CPU need not pass through the device), `lookup(ids)`: the rows of a step's ids; `store` returns a table handle with its own `lookup(ids)` and `close()`, so one plugin holds any number of tables; with `embeddings:host` also `open(source, width, dtype, device)` for a table in host memory or files and `prefetch(ids)` for ids known ahead |
| `sampler` | `sample(logits, params)`: one token per logits row by Core's law, inside a constrained row's `allowed` mask (`crit_plugins.Allowed.mask(device, width)`) |
| `norms` | `rms_norm(x, weight, eps, offset=0.0, residual=None, out_dtype=None)` (with a residual, `residual += x` in place and the sum normalized: `(y, residual)`; a weight `[dim]` or one per head or residual stream), `rms_norm_heads`, `rms_norm_rope`, `gated_rms_norm`, `rope` (half or interleaved pairs, partial, inverse frequencies or a table), `silu_mul`, `gelu_mul`, `sigmoid_mul`, `l2_norm`, `stream_sum` and `stream_add` (residual streams mixed and added into): inputs in their own dtype, FP32 inside, one rounding to `out_dtype`, strided views read in place, each row's bits independent of the rows beside it and of the row count |

A step's tokens are one `StepBatch` (`crit_plugins.StepBatch.build(rows, device)`): rows of consecutive tokens of one
sequence each (a prompt chunk, a decode token, a verify window), packed in row order. Each row is (sequence, first
position, token count, phase), its phase `PREFILL` or `DECODE` (`crit_core.batch`). A captured decode round reads a
`RoundBatch` and a captured prompt chunk a `PromptBatch`: the same fields at fixed device addresses, with no host lists
(`batch.round`, `batch.prompt`).

#### A row's phase

A plugin reads a row's phase from the batch (`batch.prompt_row(r)`, `batch.prompts`), never from its length. A prompt
chunk of one token is a prompt row, and a verify window of any width a decode row. A plugin called with a `prompt` flag
routes by it. Choosing among kernels of the same phase is a plugin's own business only where a row's bits do not depend
on how many rows share its call; a choice by size that changes bits is declared in its facts (`row_invariance`).

The routing conformance in `crit_plugins.testing` holds plugins to it: `assertRoutesByPhase(route, vary=())` runs a step
with recording kernels over a phase x length grid (`routing_grid(window, widest)`), and
`assertProjectionsRouteByPhase(plugin, matrix, width, record)` does the same for a projections plugin
(`path_calls(matrix)` records one that lists its [matrices' paths](#a-matrixs-paths)).

#### Row invariance

A reply must not depend on the requests beside it, so the device forms keep each row's bits those of the row alone:

- A projections plugin's `matmul` does so in decode calls (`prompt=False`) of up to the rows the matrix takes: what
  `call_rows(matrix)` says with the fact `projections:call-rows`, else its facts' `row_invariance` `rows`, at least
  `DECODE_ROWS`, 8 (`crit_plugins.device.invariant_rows`). A longer decode call is refused. The attention, recurrence,
  router, experts and norms forms do so whatever rows share the call.
- A model plugin multiplies through Core's `RowGroups` (`crit_plugins.row_groups`): a step's decode rows, verify windows
  included, in as few calls as each matrix takes them in, and each prompt chunk alone with `prompt=True`.
- A prompt chunk's rows may sum in another order than a shorter chunk's unless the facts say `prompt_rows`
  (quantized-projections' `prompt_gemm: pinned` or `fixed_tiles`). They have the bits of the same rows decoded only
  where the facts say `prompt_exact` (`prompt_gemm: tile`).

<a id="a-matrixs-paths"></a>

#### A matrix's paths

Whether a row keeps its bits in another call, at another chunk length, or between a prompt and a decode step follows
from what computes it. A projections plugin states that once: for each matrix, the paths its rows can take
([crit_plugins.arithmetic](../inference/core/python/crit_plugins/arithmetic.py)). Its routing, its facts and its
`exactness()` are read off them:

```python
from crit_plugins.arithmetic import Arithmetic, Path, compute, levels, row_invariance
from crit_plugins.kernels import order

tile = Path("mma-rows", Arithmetic("bf16", **order("mma-rows", "decode-tile", splits)), run_tile, rows=64)
gemm = Path("cublas", Arithmetic("bf16"), run_gemm)                # its order follows the call: it names none
paths = {"decode": (tile,), "prompt": (gemm,)}

y = compute(paths["prompt" if prompt else "decode"], x, matrix)    # the path this call takes
kept = levels(paths, rows=64)                                      # {"decode": "row-exact", "prompt": "repeatable"}
facts = row_invariance(64, kept["prompt"])                         # rows, prompt_rows, prompt_exact
```

- An `Arithmetic` is what a path computes of a row: the activations it multiplies, the matrix's values, the order a
  sum's terms are added in and the precision of the sums. Two paths of one `Arithmetic` give a row the same bits.
- An order belongs to the kernel and the matrix. `kernels.order(kernel, structure)` names the one a kernel.json states.
  A path whose order follows the call (a library that picks its kernel by the row count) names none and is `repeatable`.
- A call takes the first path that holds its rows; one longer than the last path takes is cut.
- `assertPathsCompute(paths, matrix, columns)` of `PluginTestCase` holds every path to what it says.
- Rows no matrix's paths describe (attention, experts, norms, a model's block) take `kept(decode, prompt)`: the
  arithmetic of each phase, of `ALONE` (a row's bits its own), `CALL` (sums that follow the call) and `DECLARED`, or None
  for a phase the plugin computes nothing of. `kept(ALONE, ALONE)` is `row-exact` and `exact`, since a prompt row is
  then computed as the row decoded.

#### Measured decisions

Nothing an engine computes may depend on how fast something ran in this process: a near-tie resolved by a timing
resolves differently in the next process, and the same request then gets another text. A choice that only changes speed
(a spin time, a thread count) is free. One that can change a bit is a decision, settled through
[crit_plugins.decisions](../inference/core/python/crit_plugins/decisions.py):

```python
from crit_plugins import decisions
way = decisions.settle("my-plugin", "misses",
                       key={"device": name, "hidden": hidden, "format": format},   # what else the choice depends on
                       measure=lambda: {"cpu_us": cpu, "link_us": link},           # runs only when no record answers
                       decide=lambda found: "cpu" if found["cpu_us"] < 0.8 * found["link_us"] else "link")
```

- `settle` replays the package's record where it holds the decision with the same key, and measures otherwise. It
  measures again what a process's first load measured (cold stores, kernels compiling) and what was recorded for
  another engine (`engine_identity`: another configuration, tuning or plugins).
- What a start measured is kept in crit's cache for the engine's later starts on this machine
  ([the start](SERVING.md#the-start)), unless that start built something. The telemetry gives such a decision the source
  `kept`.
- `crit plugins decisions PACKAGE --model MODEL` loads the engine twice and writes the second load's decisions into the
  package, with the kernels' record (`kernel-record.json`). `--context TOKENS` adds the decisions at the lower context
  crit run's checks and Eval reopen the engine at.
- The configuration names the record (`"decisions": "decisions.json"`); one that names none takes the package's
  `decisions.json` where there is one, and `null` means that every load measures.
- The telemetry lists every decision under `decisions` with one digest over the choices. `crit run serve --check` fails
  `decisions_alike` where two loads settled one decision differently, and leaves it unverified where a load settled one
  the record lacks.
- While an engine serves, a placement or a width that follows a measurement changes at a boundary the requests fix (a
  round's end, a count of rounds), never when a copy or a timer happens to finish.

Kernel choices have records of their own: the [tuning tables](#kernels-and-plugins) and a prompt GEMM's
[pinned algorithm](../kernels/techniques/projections/pinned-gemm/README.md).

### Shared primitives

A routed expert block's activation and a pooled recurrence's update rule are declared once, in
[crit_plugins/primitives.json](../inference/core/python/crit_plugins/primitives.json): the name, the config names that
mean it, the formula, the kernels' id. The experts plugins, bundle layouts, kernels, CPU tier, references and the models
core read it. A new activation or rule is a table entry plus its formula on each tier that computes it (references, CUDA
kernels, torch fallback, declared order, CPU tier, GGUF experts), or a stated absence (`absent`).
tests/test_primitives.py fails one that misses a tier and names it.

### Device extensions

A plugin may offer device forms beyond its slot's, each named by the fact it provides (Core's: `DEVICE_EXTENSIONS` in
[crit_plugins/device.py](../inference/core/python/crit_plugins/device.py); a layer part's: its base plugin's
`defines.facts`). A plugin that provides the fact must have the methods, or the loader refuses it. The methods of a
pool's facts (`POOL_EXTENSIONS`: `rounds:kv_cache`, `prompts:kv_cache`, `kv:scales`, `kv:keys`, `kv:sliding`; a defined
fact's `pool`: `rounds:recurrence`, `prompts:recurrence`) live on the pool the device form returns, the others on the
plugin.

| Fact | Methods | What it says |
| --- | --- | --- |
| `rounds:<slot>` | `rounds:kv_cache`: `bind(slot, sequence, capacity)`, `unbind`, `commit_round(view)`; `rounds:recurrence`: `bind`, `unbind`, `move`, `commit_round(view)`; `rounds:sampler`: `reserve`, `stage`, `laws`, `draft_device`, `predictions_device`, `logprobs_device`; `rounds:attention`, `rounds:projections`, `rounds:experts`, `rounds:router`, `rounds:embeddings`, `rounds:norms`: none beyond the slot's | The slot's device form runs inside a [captured round](#captured-rounds) over a RoundBatch, capture-safely, and its per-sequence state follows the round slots |
| `packed:<slot>` | none beyond the slot's (`packed:attention`, `packed:kv_cache`, `packed:recurrence`, `packed:projections`, `packed:experts`, `packed:router`, `packed:embeddings`, `packed:norms`) | The slot's device form, and the pool it returns, also take a packed round's RoundBatch ([ragged verify](#captured-rounds): each row a prefix of its columns, read from `starts_t` and `counts_t`, never as rows x (width + 1)) |
| `captures:<slot>` | none beyond the slot's; the model plugin's is `captures:model` | Its calls may be captured before any ran: what they keep for later calls they make in a `lasting()` block ([what a captured call keeps](#what-a-captured-call-keeps)) |
| `prompts:<slot>` | `prompts:kv_cache`, `prompts:recurrence`: `stage_prompt(batch)`, `commit_prompt(batch)`; `prompts:attention`, `prompts:projections`, `prompts:experts`, `prompts:router`, `prompts:embeddings`, `prompts:norms`: none beyond the slot's | The slot's prompt form runs inside a [captured prompt chunk](#captured-prompt-chunks) over a PromptBatch: it reads the batch's device tensors only, launches the same work for a bucket whatever the context, and its padding changes no state |
| `draft:device` | `draft(view, head, sampler)`, `commit_round(view)` (and `reserve`, `bind`, `unbind`, `move`, `seed` where it keeps per-slot state) | A drafter that drafts inside a captured round from the model's device draft head (`draft:head-device`) |
| `draft:prediction` | `seed(slot, tokens, prediction=None, outputs=1)` | A drafter that drafts from the reply a request predicts (`StepRequest.prediction`, the OpenAI field `prediction`): the round driver hands it the tokens as it seeds the slot (`Rounds.bind(..., prediction=)`), every draft is verified like any other, and a model plugin whose rounds hold one says `predicts` in its info |
| `verify:device` | `accept_device(view)` | A verifier that accepts inside a captured round: each row's emitted tokens and counts, after a stop and within its allowance |
| `experts:bundles` | `layout(format, hidden, inter)`, `pack(gate_up, down, format, layer=None)`, `forward_bundles(layer, x, ids, weights, store, slots, format)` | Experts as bundles in a slot store: `layout` is the one definition of a bundle, which store builders and the CPU expert tier call; with `layer`, a bundle declares that layer's activations as a load does |
| `experts:routes` | `route_outputs(layer, x, ids, store, slots, format)`, `combine(y, ids, weights, slots=None)` | A layer's routes as rows, so another tier's rows join a token's sum in route order |
| `experts:store` | `open_store(layout, layers, experts, device, path=None, identity=None)`, the store's `put(layer, expert, bundle, compressed=None)` | Bundles of the experts plugin's slot layout in host memory or files, which a device expert cache fills its slots from; a store file is bound to the checkpoint's identity; with the expert_source plugin's `csf_scales` option the store keeps the named scale components CSF-compressed (its own layout, a fill program the cache runs to rebuild the slot layout) |
| `embeddings:host` | `open(source, width, dtype, device, resident=False)`, `prefetch(ids)` | Lookup-table rows kept in host memory (`resident`) or files, staged to the device; lookup-table-rows' and memory-table-rows' `rows` and `place` options say how and where every table is held ([lookup tables](../inference/techniques/memory/lookup-table-rows/README.md#how-a-table-is-held-and-where-it-lives)) |
| `kv:scales` | `set_scales(layer, key_scale, value_scale)` | An FP8 pool's static per-layer scales (a checkpoint's k_scale and v_scale) |
| `kv:keys` | `rows_at(layer, slots, dtype=None)`, `slots_at(round_slots, positions, rows=None)` | Rows at chosen positions: a pool of keys only (an indexer's keys) or a per-block row cache, read and written inside a captured round, and inside a captured prompt chunk where the pool provides `prompts:kv_cache` (`slots_at(None, positions)`: of the sequence `stage_prompt` staged). `round_slots` has positions' shape or its leading dimensions (each position takes the slot at its leading index, a row's positions together), and `rows` names those slots as `round_slots[rows]`, so no caller repeats a slot. `rows_at` gathers a copy (FP32, or `dtype`: a pool storing it converts nothing); a kernel reads the rows where they lie, from `layer_pages(layer)` through the slots (crit's sparse-indexer takes them as `slots=`), which copies nothing |
| `kv:sliding` | `pool(..., sliding=W, span=, positions=)` | A pool of sliding-window layers: each sequence a ring of pages holding its last positions, whatever its length; the attention reads it with its window |
| `attention:blocks`, `attention:tree`, `attention:lse`, `attention:sinks`, `attention:sliding`, `attention:latent`, `attention:distance-bias` | forward's keywords | Block-sparse attention, draft-tree masks, log-sum-exps, attention sinks, sliding windows, latent attention, a relative-position bias by distance (the attention row above) |
| `attention:span` | `forward_span(layer, queries, keys, values, pool, batch, scale=None, sliding=0)` | Bidirectional attention inside a row: each token attends its sequence's KV before the row and every token of its own row, whose keys and values are the ones given and never enter the pool. For tokens computed together that all see each other: a canvas a diffusion model denoises, an image's tokens. A StepBatch of such rows says so (`span`). `captures_span(pool, heads, dtype)`: whether it runs inside a captured graph, on a SpanBatch (one span at fixed device addresses, crit_plugins.device) whose pages the pool's `stage_prompt` staged |
| `attention:latent-layers` | `forward_latent_layers(layers, queries, pool, batch, rank, scale=None)` | Latent attention over several of one pool's layers in one call (shared-KV attention's KV heads as pseudo layers), each layer's heads with the bits a forward a layer gives them; prompt rows through the decode reader's fused launch take one launch for every layer |
| `norms:fused` | `rms_norm_rope_pair`, `rope_pair`, `stream_add_norm`, `silu_gates`, `gated_add` | One call where a layer's separate norms calls take two or more, each output with the separate calls' bits |
| `projections:fused` | `fuses(matrix, hook, rows, prompt)`; `matmul(..., prologue=NAME)` or `matmul(..., epilogue=(NAME, *arguments))` | A matmul that does its neighbour's element-wise work in its own launch, each output with the separate calls' bits ([Fused calls](#fused-calls)) |
| `projections:call-rows` | `call_rows(matrix)` | How many decode rows one call of the matrix takes: a drafted round of many rows is one launch a matrix where its kernel takes them ([row invariance](#row-invariance)) |
| `projections:weights` | `weights(matrix)` | The tensors a decode product of the matrix reads from end to end, which a captured round may read [ahead of the product](#captured-rounds) |
| `experts:fused` | `fuses(layer, hook, prompt)`; `forward(..., epilogue=(NAME, *arguments))` | An experts call that finishes its block's rows with the norms' element-wise work that joins them to other rows in its combine's launch, the separate calls' bits ([Fused calls](#fused-calls)) |
| `attention:fused` | `fuses(hook, prompt)`; `forward(..., epilogue=(NAME, *arguments))` | An attention call that finishes its output with the norms' element-wise work in its own last launch, the separate call's bits ([Fused calls](#fused-calls)) |
| `projections:lanes`, `norms:lanes` | none beyond the slot's | Every call is safe on a branch's second stream: buffers the calls share in stream order are one per lane ([Branches](#branches)) |
| `projections:draft-nvfp4`, `projections:draft-fp8` | none beyond the slot's | `load(..., encode=...)` re-encodes a matrix only a drafter reads to that format; a model plugin's draft-precision `auto` takes only one its projections plugin provides |

Two optional methods let a configuration speak for its plugin:

- `round_problems() -> [reason, ...]` (`[]` when it can be captured), asked before any capture. A reason refuses the
  captures, naming the plugin, and the model runs those rows through `step()`. A plugin whose answer differs for packed
  rounds or for prompt chunks takes `packed=True` or `prompt=True`.
- `round_rows` (an int) on a pool that holds a fixed number of round rows: `crit_plugins.rounds.Rounds` refuses more.

### The step program

A decode layer is a few matrix products, each between small element-wise functions of other slots, and its time goes as
much to the launches as to their work. Two plugins can do two neighbours' work in one launch, but no plugin knows its
neighbour. So a model's blocks only call the slots' functions, one after another, inside a run of Core's step program
(`crit_plugins.program`; model-template's `ctx.run`), and Core decides what is launched:

- **Recorded calls.** A call of a function `crit_plugins.calls` names is recorded and gives Values
  (`crit_plugins.values`), which the block uses as the tensors they stand for: a view, a shape or a dtype launches
  nothing. An operation of torch's on them, a function the table does not name (a pool's write, a recurrence, a block's
  own kernel) and the end of the run launch what was recorded, in its order. Only a pass that a graph keeps is recorded:
  its Python runs once, its launches at every replay. In a pass outside a capture (an offload engine's prompt chunk, a
  constrained row's step, a score) recording a call would take longer than joining it saves, so each call is made as the
  block comes to it, and the block gets tensors.
- **Joins.** Before that, `crit_plugins.joins` puts two calls into one launch wherever the plugins on both sides do
  that: rows [handed over quantized](#rows-handed-over-quantized), [fused calls](#fused-calls), a layer's queries and
  keys normed in one call (`rms_norm_rope_pair`), a row added to residual streams and their norm (`stream_add_norm`). It
  joins only what cannot be told apart from the separate calls: nothing else reads the rows between the two, and no call
  that writes in place lies between them.
- **Two streams.** `Program.beside` runs independent work on a second stream ([branches](#branches)).

Every join keeps the separate calls' bits, so it is free at every exactness level, and a plugin that offers none gets
the separate calls. `CRIT_JOINS=0` launches every call apart: what joining is worth, and whether a wrong row is its
fault; `CRIT_JOINS=1` records and joins passes outside a capture too. `Program.log`, where it is a list, names every
launch, the functions it joins and its matrix.

A slot function with a new signature or a new join needs an entry in `calls.py` or a rule in `joins.py`, never a
question a block asks. [test_step_program.py](../tests/test_step_program.py) holds the rules to the separate calls' bits.

### Rows handed over quantized

A projections plugin whose matrices multiply quantized activations quantizes the rows it is given. The norms call before
it holds each row whole and can write the quantized row in the same launch, by the convention of
`crit_plugins.quantized`:

- **Consumer:** `projections.activation_form(matrix, rows, prompt)` names the form a matmul reads (one of `FORMS`), or
  None. Its matmul reads `crit_plugins.quantized.carried(x, form)`. An optional `prepass(matrix, rows, prompt)` says
  whether plain rows cost the call a quantizing launch of its own: False where the product quantizes them as it loads
  them, and then it gets them plain.
- **Producer:** `norms.quantize` is the tuple of forms its row functions write with `quantize=form`. The returned rows
  carry them as `y.quantized`. For a consumer of `"fp8_codes"`, `stream_add_norm` with `rows=False` may leave the rows
  themselves unwritten.

The step program passes `quantize` to the norms call where that spares a product its quantizing launch. What rows carry
is exact or absent: bit for bit what the consumer's own quantizer writes, and dropped once the rows are written in place.
A plugin without either attribute changes nothing.

### Fused calls

Small element-wise kernels around a product are done inside its own launch: a prologue makes the operand while it is
loaded, an epilogue finishes the outputs. The convention is `crit_plugins.fused`:

- **Producer:** `norms.fusable` is the tuple of hooks (`HOOKS`: the prologues `silu_mul`, `gelu_mul`, `gelu_tanh_mul`,
  the epilogues `silu_gates`, `act_mul`, `stream_sum`, `softplus_decay`) its norms calls compute with the kernel core's
  one definition (`crit_kcore.epilogue`). A plugin that computes the operation another way lists nothing.
- **Projections** (`projections:fused`): `fuses(matrix, hook, rows, prompt)` says per call whether it takes a hook, and
  `matmul(..., prologue=NAME)` or `matmul(..., epilogue=(NAME, *arguments))` takes it. A hook whose arguments' shape
  decides is asked with that shape (`SHAPED`: `("stream_sum", streams)`).
- **Experts** (`experts:fused`, `EXPERT_HOOKS`: `gated_add`, which joins a shared expert to the routed rows, and
  `routes`, which leaves the routed rows' sum to the norm after them): `fuses(layer, hook, prompt)` and
  `forward(..., epilogue=("gated_add", rows, activation, out_dtype))`.
- **Attention** (`attention:fused`, `ATTENTION_HOOKS`: `sigmoid_mul`, each head's output by its gate):
  `fuses(hook, prompt)` and `forward(..., epilogue=("sigmoid_mul", gate))`.

The step program asks both sides. A fused call hands its rows over plain, so it keeps two calls apart where a product of
those rows would then launch a pre-pass that the norms call can save it.

A plugin offers a hook only where it measured faster than the separate calls. quantized-projections, grouped-experts,
softmax-attention and partitioned-attention have the option `fusion` (`auto`, `off`) for an ablation.

A fused call keeps every output's bits, so it applies at every exactness level. A fusion that changes a value's
arithmetic is a different engine: a plugin option that only `relaxed` allows ([exactness](#exactness)), measured by
Eval. [Kernels that fuse](../kernels/TEMPLATES.md#kernels-that-fuse) says how to write a kernel its neighbours can join.

### Branches

A branch runs work that does not read its neighbour's result (a mixture of experts' shared expert beside the router and
the routed experts) on a second stream inside the same step and the same captured round. Each kernel computes what it
computed, so a branch changes no bit. On Qwen4-35B-A3B it took 2.5 to 7% off a decode round. The convention is
`crit_plugins.branches`:

- **Lanes:** a branch runs in lane 1, the main stream in lane 0. Buffers that calls share in stream order are one per
  lane: `context.scratch` does that itself, and a plugin with shared buffers of its own keeps one set a lane. It then
  provides `<slot>:lanes`, as a plugin without such buffers does.
- **The step program:** `Program.beside(fn, *args)` (model-template's `ctx.beside`) runs `fn(*args)` as a branch in a
  decode step on CUDA, with `projections:lanes` and `norms:lanes` and the model's option `branches` (on by default), and
  in line otherwise. The step waits for it where it first reads its rows. A branch calls only the projections and norms
  slots.

Copies that outlive a step (a cache bringing in what a round missed, a prompt's next layer staged while this one computes)
belong to no block's `beside`: a plugin opens a `crit_plugins.beside.Beside(device)` for each such line of work, forks
from the current stream and joins where the next reader waits. `Reading` there reads counters without waiting for the
device. No plugin opens a stream of its own ([systems](SYSTEMS.md#step-program)).

### Kernels and plugins

Kernels are not plugins: they are the arithmetic plugins run. A plugin takes its arithmetic in this order:

1. **One of crit's own [kernels](../kernels/README.md#crits-kernels)**, where crit has one: source crit builds for the
   engine's device the first time a plugin asks, with the engine's tuning table (`crit kernels sweep`) or the default
   knobs. The plugin declares it in its plugin.json, `"kernels": [{"name": "ID", "fallback": "what runs without it"}]`
   (`backend: cpu` for a CPU kernel beside a CUDA torch), and loads it once, when it is created, with
   `crit_plugins.kernels.load_kernel("ID", folder=Path(__file__).parent)`.
2. **A library**, for an operation crit has no kernel for (torch, cuBLASLt, FlashInfer, fla, CUTLASS). Where crit has
   one, a library is a yardstick an option names, never the default ([libraries](../kernels/README.md#libraries)).
3. **A plain torch fallback** with the same contract, where the kernel cannot be built here.

The engine's facts say under `kernels` how each was built (`tuned`, `built` or `fallback`, and why). The tuning is a
folder of `<ID>.json` files inside the package, which the configuration names (`"kernel_tuning": "tuning"`), so the
package served is the one Eval measured; `CRIT_KERNEL_TUNING` names a folder no package carries. A plugin's tests cover
the kernel and the fallback.

Mechanism code that runs on the device is no compute kernel and stays in its technique, built and tested there: a
sampling law, a round's accept, a drafter, a recurrent commit, an expert cache's directory. A plugin may hold several
kernels and pick one by device, shape and format; a selection never names a kernel. An engine's own kernel lives in the
engine's own plugin. Kernels are measured against a CPU reference (`crit kernels`, `crit eval workbench`), plugins by
their tests and an ablation, engines by Eval.

<a id="exactness"></a>

### Exactness

The fastest way to compute a phase's rows is often not the most exact one, so an engine says which it wants. Its
configuration asks for a level of Core's scale (`crit_plugins.exactness`, [the levels](../kernels/README.md#exactness)
crit's kernels state: `declared`, `exact`, `row-exact`, `repeatable`), one for both phases or one each:

```json
"exactness": {"decode": "row-exact", "prompt": "repeatable"}
```

`decode` is the decode and verify rows, `prompt` the prompt rows. For decode rows `exact` and `row-exact` are one level.
A plugin that can compute a phase's rows in more than one way follows two rules:

1. Where its option leaves the choice open (`auto`), it takes its fastest way that keeps the level asked.
   `crit_plugins.kernels.asks("prompt")` is the level, or None where nothing is asked; `allows("prompt", "repeatable")`
   says whether rows of a level may run there. An option set to one way is that way, whatever is asked.
2. Its object's `exactness()` states what its rows keep as it is loaded, `{"decode": level, "prompt": level}`, with None
   for a phase it computes none of the rows' numbers in. It is read off what
   computes them ([a matrix's paths](#a-matrixs-paths)), never written down.

**Who states a level.** Every plugin in a slot that computes the rows' numbers: projections, attention, kv_cache,
experts, norms, recurrence, router and model. A phase left out proves nothing: Core labels such an engine `relaxed` (its
facts' `exactness.unstated` names the plugin) and refuses it where the configuration asks more than `repeatable`. The
other slots state nothing (`crit_plugins.exactness.COMPUTES_NO_ROWS` says why for each): placement, embeddings,
expert_source, sampler, drafter and verifier. `PluginTestCase.assertImplements` holds a plugin to its
statement with every value of its choice and bool options under every setting.

Core refuses an engine whose plugin keeps less than the configuration asks, naming the plugin. The facts carry `asked`,
the lowest level kept in each phase, each plugin's own and `unstated`.

**What `auto` becomes** for the prompt rows, by the level asked of them:

| Plugin | Option | Nothing asked, or `repeatable` | `row-exact` | `exact`, `declared` |
|---|---|---|---|---|
| quantized-projections | `prompt_gemm` | the native GEMM | `pinned` | `tile` |
| gguf-projections | `prompt` | `dequantize` | `exact` | `exact` (dense matrices on mma-rows' tiles, else one row a call) |
| softmax-attention, partitioned-attention | `prompt_reader` | `prefill` (without the kernel `decode` where decode rows are asked `row-exact`) | `prefill` (with `reader` `auto` or `split` on the kernel, no FlashInfer), else `decode` | `decode` |
| host-expert-arithmetic | `prompt_gemm` | `native` | `declared` | `declared` |
| expert-offload | `prompt_arithmetic` | `tensor` when `repeatable` is asked, `declared` with nothing asked | `tensor` | `declared` |
| sequential-recurrence, recurrent-state-recovery | `prompt_rows` | `chunked` | `scan` | `scan` |
| projections-dense | `prompt` | `gemm` (one cuBLAS GEMM a chunk: `repeatable`) | `rows` | `rows` (each prompt row the decode row's call: `exact`) |

The others have one way:

| Plugin | Slot | Decode | Prompt | Why |
|---|---|---|---|---|
| torch-norms, fused-norms (kernel and its torch fallback) | norms | `row-exact` | `exact` | each row's own reduction, the same formula in both phases (the CPU's sigmoid, SiLU and softplus computed by one formula for every value) |
| grouped-experts | experts | `row-exact` | `exact` with tensor arithmetic, `declared` with the declared one | the declared arithmetic is another precision, so never chosen for a level |
| experts-reference | experts | `row-exact` | `exact` | each token through its experts on its own |
| topk-router | router | `row-exact` | `exact` | each token's scores and its group ranks summed in a fixed order, the CPU's sigmoid one formula |
| attention-state | kv_cache | None | `repeatable` while a quantized pool keeps fresh chunk keys (`fresh_mib`), None otherwise | it holds the rows; fresh keys are a prompt chunk's own |
| a model built on model-template | model | the lowest its blocks state, None where its own arithmetic is glue | the same | [the model's own blocks](#the-models-own-blocks) |

<a id="the-models-own-blocks"></a>

**The model's own blocks.** A model plugin built on [model-template](../models/core/model-template/README.md) states the
lowest level a block of its layers states for arithmetic done outside the slots, None where only element-wise glue is
its own. Where the engine asks a phase above `repeatable` (the model's `rows_alone`), each block takes its strict path:

| Block | Strict path (`rows_alone`) | Relaxed path |
|---|---|---|
| latent-attention | the absorbed per-head products of a prompt row a row at a time, as decoded: decode `row-exact`, prompt `exact` | the chunk's one product: prompt `repeatable` |
| relative-attention | the positional bias a token at a time where row-ops' BF16 product is not there: `row-exact`, `exact` | one product of all the rows: `repeatable` |
| indexed-attention | without the sparse-indexer kernel, every token scored against every block the pool can hold (one shape for every row): `row-exact`, `exact` | the row's own blocks: `repeatable` (the kernel: `row-exact`, `exact` on both) |
| pass-messages | prompt rows' gates through row-ops' fused low_rank_gates, as decode rows': `row-exact`, `exact` | the step's products for prompt rows: `row-exact`; without row-ops it states None |
| the transformers fallback | the module called a row at a time: `row-exact`, `exact` | one call over the step's rows: `repeatable` |

Blocks whose arithmetic goes through the slots state none (`blocks.GLUE`), and model-template's tests hold every block
to one or the other.

**`exact` or `row-exact` for prompt rows.** A prompt row is `exact` when it has the bits of the same row decoded: the
same operands in the same order, whatever the row count. `row-exact` is for prompt rows with an order of their own (a
pinned GEMM beside a decode GEMV) or other operands (activations quantized that decode keeps in 16 bits). A chunked
recurrence is `repeatable` however small its drift.

**The exactness setting.** A user picks one of two settings, independent of the engine's
[quality mode](RUN_RECORDS.md#quality-modes):

| Setting | Levels | What it promises | What it costs |
|---|---|---|---|
| `strict` | decode `row-exact`, prompt `exact` | A prompt row has the bits of the same token decoded, and a decode row does not depend on its batch. The serving checks compare without a tolerance, Eval holds its honesty check to 1e-3 nats and fails every output difference | The faster prompt paths: a pinned GEMM, the split reader's prompt launch, FP8 prompt projections, the chunked delta rule, FP4 experts at each route's own scale |
| `relaxed` (the default) | both `repeatable` | The same request gives the same output, a sampled one at the same [draft widths](#captured-rounds). A prompt row may round apart from the decode row of its token, and a decode row with its batch | Bit-for-bit agreement between the served and the scored paths. Smoke, Eval's honesty check and its near-tie rule bound the difference, and every real fault (a stale cache, a race, a wrong prefix) still fails |

A configuration names a setting or its own levels; a phase it leaves out is `relaxed`'s, whatever the quality mode.
`crit run ... candidate` writes the run's setting into every candidate ([the run's
exactness](RUN_RECORDS.md#exactness-setting)): a strict run refuses a candidate that asks less, a relaxed run takes any
levels. The facts label what the engine keeps (`exactness.setting`). A card or run record that names no setting is read as
`strict`.

- In `relaxed`, a drift between decoding and prefilling past smoke's tolerance passes once smoke's diagnosis shows
  rounding ([rounding or fault](../smoke/README.md#rounding-or-fault)), and Eval's drift budget prices it. In `strict`
  it fails.
- A `strict` run judges the speculative match `required`, whatever the run chose, since a strict engine's speculative
  greedy output is its plain greedy output. A `relaxed` run keeps its own choice.

<a id="precision"></a>

### Precision

A row is `exact` only when it multiplies the operands of the decode row of its token, so a lower-precision prompt path
is a lower exactness level. Within that, precision follows the engine's [quality mode](RUN_RECORDS.md#quality-modes),
which `crit run ... candidate` writes into the configuration:

```json
"quality_mode": "speed"
```

A plugin whose precision option is left to choose (`auto`) reads `crit_plugins.kernels.quality_mode()`: in `speed` it
takes the lower precision the mode's budget starts from, in `preserve`, or with no mode stated, the stored one. It may
also read `exactness_setting()`: `speed` with `relaxed` is a build for the most tokens a second and starts from 4-bit
weights wherever a plugin re-encodes them. An option set to one way is that way in every mode.

**KV pages are 8 bits at most in `speed` with `relaxed`.** Every attention read moves the keys and values, so there a KV
page stores them in FP8, INT8 or NVFP4, and a pool of 16- or 32-bit pages is refused at load
(`crit_plugins.kernels.kv_pages_refused`). A route whose 8-bit pages fail a check has a defect to fix in the pages'
path. `preserve`, `strict` and an engine that states no mode are not bound, nor is a pool of keys only.

**Prompt activations are declared.** A build plan states what its candidate's prompt rows multiply
([the plan](RUN_RECORDS.md#plan)), `crit run ... candidate` writes it into the configuration, and Core refuses an engine
whose facts' `prompt_activations` say otherwise. A projections plugin reads `crit_plugins.kernels.activation(format)`
before the quality mode. An ablation's variants ask none.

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

What to know about the re-encoded matrices (head and trunk, facts `head_encoding` and `trunk_encoding`):

- They are target weights. In a run whose `weights_policy` is `as_stored`, set `head` and `trunk` to `stored`.
- An FP8 head or trunk matrix is from then on like a stored FP8 one, under `fp8_activations` and `decode_activations`.
  An NVFP4 one has no calibrated activation scale, so it multiplies weight only: 16-bit decode rows, and prompt rows in
  the plugin's `prompt` arithmetic, which a plan declares.
- A model plugin loads the output head with role `head`, and counts it in the memory plan at the bytes it is held in.
  Where the embeddings share the head's tensor, the 16-bit table stays for the lookup, so re-encoding saves time and no
  memory.
- `trunk` `nvfp4` is a lever, not a default: on Qwen4-35B-A3B it made the drafter-off decode step about 4% and prefill
  16% longer than FP8. The roles `trunk_keep` names (by default `router`, `shared_gate`, `index_qk`, whose outputs pick
  an expert or a key) stay as stored, as do matrices whose shape cuBLASLt's FP8 does not take (`trunk_kept`).
- In `preserve` any of this is a precision change like another: set the option and measure it.

The MTP layer only drafts and the target verifies every draft, so its precision changes no published token, only how
many drafts are accepted.

### When two plugins only pay together

Plugins in different slots that depend on each other say so with facts: a KV format provides `kv:fp8-paged`, and the
attention kernel that reads it needs it. Two techniques that only get fast fused become one plugin that fills both
slots, with the separate pair as its `reference`:

```python
from crit_plugins.testing import PluginTestCase


class FusedTests(PluginTestCase):
    def test_it_equals_its_reference(self):
        fused, reference = self.assemble(), self.reference()
        for batch in fixed_batches():
            self.assertClose(fused["attention"].run(batch), reference["attention"].run(batch), atol=1e-3)
```

## The engine

An engine package is a folder of two things: `plugins/` (its own at `plugins/ID`, a library copy at
`plugins/CATEGORY/ID`, with `plugins/plugins.json` marking the folder) and `configuration.json`, whose `plugins` names
the plugin of every slot:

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

- `use` gives the plugin filling each slot. A fused plugin is named in every slot it fills, and `null` leaves an
  optional slot empty.
- `base` gives each slot the plugin an ablation falls back to when it switches the slot's plugin off: `null` for a slot
  the engine can run without. A slot every engine fills, or one a plugin in use requires, defaults to the plugin in use,
  which the ablation then never switches. A base must serve on the device too.
- `options` sets plugins' options.

Core's loader, `crit_core.engine.load(package, model)`, is the one way an engine runs. crit serve reaches it through
Core's resident adapter (chat-resident-v1), crit-eval through the eval-v1 adapter (`crit eval run --package DIR`). It:

1. reads the selection and the facts plugins need: `model_type:...`, `architecture:...` and `stored:...` (how the
   matrices are stored: `plain`, `nvfp4`, `fp8`, `mxfp8`, `mxfp4`, `awq`, ...) from the checkpoint, `device:cuda`,
   `cuda:sm_120` and `cuda:bf16`, `cuda:fp8`, `cuda:fp4` from the device. A fact Core cannot read is left out, so a
   plugin that needs it does not fit;
2. checks the selection as a whole engine on the device;
3. creates the plugins, the model plugin last, with a `LoadContext`: the package, the checkpoint (`model`, `config`),
   the configuration, the served context (`context_tokens`), the device, `serving` (crit serve's model context), `cache`
   (a folder for files a plugin can build again from the checkpoint, None where no host gave one: `CRIT_PLUGIN_CACHE`)
   and `policy` (what the configuration asks of its plugins,
   [crit_plugins.policy](../inference/core/python/crit_plugins/policy.py), active around every call into this engine's
   plugins, so two engines in one process never see each other's);
4. refuses a model plugin that cannot batch, or that falls short of what every engine serves
   (`crit_core.engine.serving_problems`): log-probabilities with 20 alternatives, fixed-text scores, Core's sampling
   fields (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, and what its sampler provides as `sampling:penalties`,
   `sampling:logit_bias`, `sampling:min_tokens`) and, with a drafter, plain decoding on request;
5. runs the model plugin on Core's concurrent runtime (`crit_core.native.StepEngine`), with its captured rounds;
6. checks that the engine is its plugins: one short greedy request must reach every computing slot of the selection
   through its plugin, or through a captured graph that called it (`slot_problems`), the rows must hand Core's
   constraint mask to the sampler, and on CUDA the device memory must stay within the placement plans (`plan_problems`).

A package is served as a run's candidate, as an engine `crit pull` installed or as a route of an engine, nothing else,
so an engine measured outside a run is built and sealed through crit's run tools too. `crit run candidate` and `crit run
package` check every package (`check_package`) without running any of its code. Loading never writes or runs bytecode
beside the source, so a sealed package keeps the bytes its manifest lists.

A package keeps its plugins and the model template as they were when it was built. Core, crit_models and the kernels are
the installed crit's. So what such a copy calls of them keeps its name, its parameters and its meaning from one crit to
the next, also where crit's own plugins no longer call it.

### An engine of routes

Use one when a machine serves more than one model: engines built apart, or grown one from another, then run behind one
address, and a request picks its model by name.

Each model an engine serves is a **route**: the files of the sealed package its run measured (plugins, `_sources`,
kernel tuning, decisions record, `configuration.json`) with the checkpoint and the limits it serves at. A route's
**digest** is the hash of its configuration and of every file it pins, so it names the exact bytes it was measured on.
The files lie once in a pool addressed by their SHA-256:

```text
engine/
  engine.json                       its name, the GPU it is built for, each route's digest, the default route
  pool/<sha[:2]>/<sha256>           every file any route pins, stored once, read-only
  routes/<model>/route.json         a route: its files, digest, checkpoint, limits, origin (run, candidate, package)
  .routes/<digest>/                 a route materialised as a plain plugin package, built again at will
```

crit serve materialises the route for the request's model as a plain package (hard links into the pool, checked byte for
byte) and loads it, so Core's loader stays single-model. A route's digest is its package's, and `crit engine export`
writes it back out as one.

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

- `ENGINE` is a folder, or `OWNER/NAME` in the engine store (`--store`, default `PROJECT/engines`), which `crit serve
  --engine OWNER/NAME` serves ([serving](SERVING.md#installed-engines)). The first `add` makes it.
- `add --run` takes the run's selected candidate (or `--candidate`) with the run's checkpoint, context, headrooms and
  GPU, and the compiled kernels the run kept, so the route's first start compiles nothing. `add --package` takes the
  checkpoint `--model` names, `--context`, settings.toml's headrooms and the GPU of `--device`, after `check_package`.
- `--as` names the route, by default the name an existing route of that checkpoint has, else the checkpoint folder's.
- `--route NAME` keeps several routes of one model side by side (a `fast` one, an `exact` one), keyed `MODEL:NAME` in
  every command; a model's unnamed route is keyed `MODEL`.
- What lies in the store (checkpoints, drafters) is recorded by its store folder, so a moved store still serves.

**The growth rule:** adding a model adds a route and may add files to the pool, and never changes a byte another route
pins. crit compares every other route's digest before and after and refuses the merge otherwise, so a model added later
never invalidates a certification. A model-specific change to a shared plugin is a new plugin that `extends` it. A new
version of an existing route is an upgrade, `--replace`, and records the digest it replaces. `remove` deletes every pool
file no other route pins.

**One GPU a route:** kernel tuning, the decisions record and compiled kernels belong to the GPU they were measured on.
The rest of a route is portable. A route measured on another GPU is kept beside the original, keyed `MODEL[:NAME]#GPU`
(`#rtx-4090`), and crit serve takes the version for the machine's GPU or refuses, naming the port. `crit engine port
ENGINE ROUTE OUT [--device PROBE]` writes the portable part, which loads on the new GPU with default knobs; `crit run
create --onto ENGINE` there is the run that sweeps, records and certifies it ([onto
engine](RUN_RECORDS.md#onto-engine)), and `crit engine add` adds it.

#### Combining engines

Where a route was built does not matter to the engine that holds it, so engines made apart become one:

| What you have | What makes it a route |
| --- | --- |
| A finished run of your own | `crit engine add ENGINE --workspace RUNS --run RUN`, once a run; the first makes the engine |
| Another engine, your own or one `crit pull` installed | `crit engine export OTHER ROUTE OUT`, then `crit engine add ENGINE --package OUT --model CHECKPOINT --context TOKENS --as MODEL` |
| Another checkpoint of the same crit-hub engine | `crit pull OWNER/NAME --checkpoint MODEL` adds its route to the installed engine |
| No engine for the model yet | `crit run create --onto ENGINE` builds it from the engine's route, then `crit engine add --run` ([onto engine](RUN_RECORDS.md#onto-engine)) |

```sh
crit engine export crit-labs/some-engine qwen4-35b-a3b@NVFP4 out/qwen4
crit engine add you/my-engine --package out/qwen4 --model CHECKPOINT --context 200000 --as qwen4-35b-a3b@NVFP4
crit engine show you/my-engine
crit serve --engine you/my-engine
```

An exported route keeps its digest, so it is the same engine for that model as before. Four things to know:

- **The model's name.** Without `--as` a route takes the checkpoint folder's name, which is what clients then send.
- **The context.** An export carries no limits: give `--context` the one the route was measured at (`limits.kv_tokens`
  in its `route.json`, or its crit-hub card).
- **Several routes of one model.** `--route fast` adds it as `MODEL:fast`, `--label` says what it is, and `--default`
  makes a route the one a request for the engine's own name gets.
- **A companion drafter from crit-hub stays behind.** An export does not carry the record of where a pulled route's
  drafter lies. Combine the other way round: add your routes to the pulled engine.

To serve engines beside each other without merging them, list them in a
[catalog](SERVING.md#several-models-on-one-server) instead.

#### Upgrading a route

Routes pin their own plugin versions, so a later route may hold a newer version of a plugin an older one shares. `crit
engine status` says per route which plugins lag behind the pool's newest, which route holds the newest and which files
an upgrade would touch; `--library` compares them with crit's library. A route that lags keeps serving its pins. To move
it:

1. `crit engine upgrade ENGINE MODEL OUT` writes the route's package with the lagging plugins (or those `--plugin`
   names) replaced, and prints the steps that follow. With `--run WORKSPACE` it makes a candidate of the route's own run
   instead ([below](#feeding-an-improvement-back)).
2. The candidate takes its plugin tests, `crit run serve --check --data`, `crit eval ab` against the route, and a
   certified Eval where the card's numbers should change.
3. `crit engine add ENGINE --run RUN --candidate ID --replace` moves the route.

The engine keeps each route's measurements that still hold in `measurements/` ([reusable
measurements](RUN_RECORDS.md#reusable-measurements)). An upgrade invalidates the route's Eval, check and A/B, and a
plugin's tests only where the plugin or what it uses changed. Every other route keeps all of its own.

#### Feeding an improvement back

A later route often improves a plugin the older ones share. `crit engine status` lists such offers per route (`offers`):
the plugin, the route it comes from, its version and that route's evidence for it (its Eval, A/B, plugin tests and
ablation rows). An offer is `measured` with evidence, `unmeasured` without (newer alone is no improvement) and
`declined` once this route took it on that evidence and did not qualify. `--fit` checks each offer without the GPU.

- `crit engine upgrade ENGINE ROUTE --from SOURCE --run WORKSPACE` writes the route's package with SOURCE's versions
  and, beside it, the evidence, a plan with a lever per swapped plugin (`upgrade-ID`) and the candidate's proposal, and
  makes it a candidate of the route's run through crit run's own checks. What they refuse stays there as a draft, with
  the steps that record it once completed. The upgrade has an id, in the engine's log (`upgrades/`) and in the plan
  (`upgrade_id`): its candidates are those built from that plan, a failed draft's fix among them.
- It takes a budgeted candidate. A run that is stopped or out of budget takes one only with the user's approval,
  `--approved-by NAME`, which opens a segment of one candidate and records who approved it.
- The swapped plugins' tests, `serve --check` and every Eval part are measured again; the tests of unchanged plugins are
  reused (`measurements.reuse`). The normal certified Eval rules decide.
- `crit engine upgrade ENGINE ROUTE --finish --run WORKSPACE` closes the newest open upgrade, or the one that
  `--candidate ID` was made for, by its newest candidate: selected, it becomes the route, whose origin's `improved_from`
  names each plugin and where it came from. One that did not qualify leaves the route as it was, and status does not
  offer that version again until new evidence arrives. Any other upgrade says what it waits for. One that started from
  an older version of the route is refused, as its candidate lacks what the route took since.

### Memory

The placement plan is the placement, not advice. On CUDA the loader refuses an engine that holds more device memory
after its first requests than its plans and its plugins' declarations put there (beyond 5% and 64 MiB). One object a
device knows who holds what: `crit_plugins.memory.of(device)`, a factory's `context.memory`. Core and the plugins read
and move device memory through it and nowhere else. The module's own description
([memory.py](../inference/core/python/crit_plugins/memory.py)) says how each part works; this is what a plugin does:

| To hold | Use |
| --- | --- |
| Weights, KV, state, tables | The placement plugin's plan, made by the model plugin for every tensor, within `crit_plugins.device.free_device_bytes()` |
| A workspace the factory allocates | A declaration, `memory(context, options)`. The loader measures the factory and refuses one that takes more than it declared. What is allocated at the first request belongs in a placement plan |
| What a call only computes in | `context.scratch.take(nbytes)`, or `take(a, b, ...)` for a call's buffers together: one take a call, every time it runs. All calls share the same bytes, so nothing survives a call. Plugin tests fill it with NaN bytes (`CRIT_SCRATCH_POISON=1`) to catch a call that reads what another left |
| A workspace whose size follows the call's shape and that must outlive a call | `memory.growing(owner, name, max_bytes)`: one buffer at a fixed address, `take(nbytes)` |
| A pool whose units come and go (KV pages, states) | `memory.paged(owner, name, nbytes, planes)`: `back(units)` and `trim(units)`. With `host_bytes`, `back(units, host=True)` backs units from host memory at the link's speed (attention-state's `host_pages_mib`) |
| A tier that may use every free byte (an expert cache) | `memory.elastic(owner, name, max_bytes)`: `grow(n)`, `shrink(n)`, `back` and `release`, every address staying valid. Where the device has no such API (`elastic_ranges`), one fixed allocation |
| A captured graph's temporaries | The engine's one graph pool, `context.graphs`, which Core's drivers capture into. Nothing a call keeps for later calls lies there ([what a captured call keeps](#what-a-captured-call-keeps)) |

- **State is read where it lies.** A kernel takes the pool's store and the slots (`layer_pages(layer)`, `slots_at()`)
  and loads what it needs. A gathered copy is a buffer the size of the state, written every call and kept by every
  graph.
- **Givers.** A plugin that can give memory back registers `give(name, release, regrow, rank=)`. Whoever must have
  device memory calls `need(bytes)`, and the givers release what is missing, lowest rank first: kept prompts nobody
  reused for a minute (`IDLE`), an expert cache's slots (`COPIES`), prompts kept for a next turn (`WORK`). `settle()`
  lets them grow back, a little at a time. Core also asks them when another program takes memory, since under WDDM
  (Windows, WSL) an allocation past the device's memory does not fail but moves to system memory and slows every kernel
  that reads it.
- **The headroom** stays free at every moment. The loader sets it from the configuration's `vram_headroom_bytes`, which
  the run writes, and no plugin option sizes it.
- **A step's temporaries are Core's.** Each `step()` and `score()` runs in the device's step pool. The givers keep the
  step arena free, the most a step took while the engine loaded (or info's `step_bytes`), so no plugin asks for room
  before a temporary. A step a plugin runs at load to measure it runs as `memory.measure(run)`.
- **Prompt chunks have a budget.** A model plugin that chunks its prompts asks `context.steps.budget(chunk, prior=...)`
  for a chunk's rows (`rows(position)`) and reports what a step ran (`ran(rows, position)`), so every prompt step stays
  within the run's bound, and within the GPU watchdog's limit on Windows and WSL (`CRIT_GPU_WATCHDOG_SECONDS` names it
  or turns it `off`).
- **Step frames.** A plugin object with `begin_step(prompt_tokens)` and `end_step(prompts_open)` is told of every step
  Core runs, a score with `score=True` where it takes the argument. Native rounds run no Python and have no frames.
- **What a warm start would build again belongs in a cache**, so that a warm start stays within its 30 s
  ([the start](SERVING.md#the-start)). Tensors made from the checkpoint go to Core's store (`context.prepared`,
  `crit_plugins.prepared`): `find(plugin, key)` gives `({name: tensor}, facts)` as an earlier start kept them, or None,
  and `keep(plugin, key, tensors, facts)` keeps them, one safetensors file a key, written while the load goes on. The
  key names everything the bytes depend on: the stored tensors, the options, the code that makes them. A file
  whose layout is the plugin's goes under `context.cache` as a `crit_plugins.prepared.File`: `held()`, else
  `write(nbytes, fill)`, or `opened(nbytes)` where it is filled in place.
- **A load takes its files' bytes from Core's reader** (`context.reads`, `crit_plugins.load_reads`): `take(path, offset,
  size)` gives them as a tensor on the device, or in host memory with `host=True`. Core keeps the order a load took them
  in, with a kept file in place of what it was made from, and the engine's next start with the same plugin cache and
  drafter reads ahead in that order on a thread of its own, while the load prepares kernels and layouts. A model plugin
  names what a first start will take (`expect(spans)`) and ends the reading once its weights are loaded (`finish()`),
  before it measures or captures anything. What was read ahead and not taken yet counts as free device memory, and what
  could not be read, a kept file that is gone say, holds none.

What crit holds an engine to:

| Check | Fails when |
| --- | --- |
| The load | The engine holds more than its plans, or a factory takes more than it declared |
| `serve --check`: `step_memory` | A step's segment was refused, or went past the arena or the headroom |
| `serve --check`: `start_time` | A warm start took longer than its budget |
| `serve --check`: `close_returns_memory` | [A close](#a-close-returns-its-memory) kept memory |
| `CRIT_CORE_STEP_ALLOCATIONS=0` | A step allocated on the device after the load |

The telemetry carries the load's memory step by step (`load`) and the device as it stands (`memory`): free, each elastic
range, each plugin's bytes, the largest tensors, each graph pool, the givers and what other programs hold.

**The audit** says what the engine does with each byte. `crit plugins memory PACKAGE --model MODEL [--out FILE]` loads
the engine, serves two short prompt sets, fingerprints every page of device memory before and after, and reports each
buffer by the plugin and attribute that hold it: dead, oversized or unchanged. Run it when a plan is about device memory
(a larger expert cache, a longer context) and after a change that adds a buffer. Its verdicts hold for its workload, one
request at a time.

#### A close returns its memory

crit serve's reload, Eval's lower-context round and an ablation's variants open an engine again in the same process, so
a reference that outlives an engine keeps gigabytes the next one needs. Core's close therefore proves it returned its
memory (`crit_plugins.lifetime`): every elastic range, giver and captured graph of the load gone and torch's bytes back
to their level before it, with no tolerance. A close that kept memory names what holds it, warns (or raises under
`CRIT_CLOSE_CHECK=raise`), and the next load on the device refuses to start beside it.

What a plugin keeps for every engine of the process is named: a tensor listed with `memory.process(owner, name, tensor)`.
Every plugin's own tests hold its close to the same rule.

### The host

An engine's threads share one machine, so the host is one object too: `crit_plugins.host.current()`, a factory's
`context.host` ([how it works](../inference/core/python/crit_plugins/host/README.md)).

- **The plan.** `cores` are the physical cores the process may run on. The first is the service's, the thread that
  answers the device's doorbells; each other core has one worker of the pool, pinned to it on Linux. `plan()` also names
  the CPUs the other threads keep to while the host computes, and torch's thread count, one a core.
- **The pool.** `pool()` is the one worker pool of the process, for Core and every plugin: `pool().run(tasks, fn)` in
  Python, `pool().native` for native code (`PoolRef` in `pool.h`, whose folder is `crit_plugins.host.INCLUDE`).
- **Lanes.** Every other thread is a lane's: `background(owner, name, threads=1)` for work that computes beside the
  engine (packing, compiling, writing a cache) and `readers(owner, name, depth)` for reads that something waits for. A
  lane takes tasks (`submit`, `map`), a loop (`serve`) or one task (`once`). A background lane yields by itself: while a
  batch or a job runs, its threads leave the workers' cores. Native code starts its threads through `native_threads`
  (`ThreadsRef` in `threads.h`). `tests/test_systems.py` fails for a plugin, model plugin or template that starts
  a thread, makes a pool, sets torch's thread count or pins a core in any other way.
- **Prices.** `price(device, ways)` times whole ways of doing one piece of a step's work on the device's stream, with the
  device busy as in a step. A plugin that may use the CPU decides by it, never by what the CPU takes alone.
- **File reads.** `reads(owner, path)` reads a file larger than host memory at a queue depth, past the OS's page cache
  where the file system allows (`direct=False` for buffered reads).
- **Handoffs.** Work the device decides and the host does inside one CUDA stream, captured graphs included:
  `handoff(device, owner, name, slots, payload_bytes, serve, context)`. A kernel writes a job into a slot and raises its
  doorbell (`handoff_device.cuh`, `words(slot)`), the service thread runs the handler, and `join(slot)` makes the stream
  wait for it. A job past its budget (20 s; `job_budget(ms)`) fails the handoff, and Core ends the engine with the
  reason instead of serving what it computed. CUDA has handoffs today; other devices raise `NativeUnavailable`.
- **Native code** (`crit_plugins.native`) is source, compiled on the machine the first time it is needed and cached by
  content: `library(name, units, includes)` for a shared library opened with ctypes, `extension(name, sources,
  includes)` for a torch extension. Both raise `NativeUnavailable` where they cannot build, and the plugin runs its
  fallback or refuses to load. A plugin carries no build of its own.

The telemetry's `host` section reports the cores, memory, pool, lanes, handoffs, open files and what was built (`native`).

### Compiling at load

Every kernel an engine runs compiles while it loads, none on a request. A plugin compiles what it launches when it is
made or at its first call, which may be a captured one. The round driver runs one eager round of every (rows, width) it
has no graph of, and Core serves one request of every kind at load (`crit_core.engine.warm_requests`: sampled, with
log-probabilities, plain, a replay, a score, several prompt lengths, two at once, one that goes on from a prompt the
prompt cache kept, and each length the model's info names in `warm_prompts`, past which its paths change).

A kernel whose variants grow with a request's shape keeps them in classes a load can run (a launch width rounded to its
tile, page tables in multiples of 16 pages). Its plugin's tests check it with `crit_plugins.testing.compiles()` or
`PluginTestCase.assertNoCompileAfter`. Core watches every engine for its whole life (`crit_plugins.compiles.Watch`): the
telemetry counts compiles as `core.compiles_after_load`, and `crit run serve --check` fails a check of that name.

### Facts and telemetry

An engine's **facts** are what it states about itself, for `/v1/models` (`engine_facts`), Eval and the ablation: the
model plugin's info, then each plugin object's optional `facts()` for keys the info lacks, then `plugins`, `kernels` and
`exactness`. Eval reads two that a plugin must get right (`crit_core.serving.ENGINE_FACTS`): a projections plugin's
`prompt_activations`, which prices prefill, and the kv_cache plugin's `kv_bytes_per_token`, the device bytes one more
token takes over every pool, scales and draft layers included. Without the second, Eval leaves the KV term out and says
so.

A generation's **result** counts its `rounds`, the `accepted` and `drafted` tokens of each where the request drafted,
and the model info's `round_counters` (`expert_reads`, `expert_hits`). A model that names `nonfinite` among them has the
driver count verified columns whose logits held a NaN or an infinity, and Core fails such a request. The optional
`request_facts(session)` (keys of `crit_core.serving.REQUEST_FACTS`) adds the model plugin's own as a session retires.
`crit run serve --check` fails `drafts_accepted` for a drafting engine that accepted no draft over 32 or more rounds.

**Telemetry** is the engine's work so far, by section: each plugin object's optional `telemetry()` and the model's, with
Core's own `core` and `load`. crit serve answers it on `/health` as `engine_telemetry`, and Eval keeps it. It runs on a
thread of its own while the engine steps, so it reads counters only: no state a step changes, no wait on the device, no
allocation a round reads. Raising is allowed.

### The layer localiser's tap

`crit diff` finds the first layer where an engine's rows leave the official forward. It reads a model's
`layer_rows(ids)` (the residual's rows on entry to every layer application, then the final-normed rows: `[(name, rows
FP32 [tokens][hidden])]`, names `layer N` and `final`, the text run as a fresh prompt in its prompt chunks) and
`layer_parts()` (`[{layer, kind, mixer, ffn}]`). The models core's plugins offer both, and a model plugin of its own
that offers them is localised the same way.

<a id="step-settings"></a>

### Step settings: Core decides, the model plugin states its limits

How many requests an engine steps at once, how long a prompt step may take and when cached device memory goes back are
Core's to decide ([what Core decides](../inference/core/README.md#what-core-decides)), through the engine's step plan,
`LoadContext.steps` (`crit_plugins.steps.Steps`). The model plugin declares what it can take in its manifest (`steps`),
states the step contract in its info (`step_contract`, `CONTRACT` 3) and asks the plan for the rest. Its options for
these settings (model-template's `concurrency`, `pending`, `span_seconds`, `activations_mib`) default to -1, Core's
choice; a value in the configuration bounds it.

| Setting | Asked with | Core's choice |
| --- | --- | --- |
| Lanes (`max_concurrency`) | `steps.lanes(bound)` | 4, within the model's bound and crit serve's `--max-concurrency`. The model sizes recurrent states, round rows and draft buffers for the answer |
| Waiting places (`max_pending`) | `steps.pending(bound, lanes)` | 2, within the bound and the cap less the lanes, ordered by [priority](../inference/core/src/runtime/README.md#request-priority) |
| The prompt spans | `steps.calibrated(plugin, chunk, key=, measure=, ...)` | Fitted to three timed prompt steps, recorded as the decision `spans`. A step's bound is `steps.seconds(bound)`, at most three quarters of the cancel grace |
| The most prompt rows a step takes (`prefill_chunk`) | `steps.chunk(bound)`, then `calibrated(..., chosen=True)` | The longest chunk, up to 4,096, whose step at position 0 stays within 0.3 of the grace and whose temporaries fit. A configuration that names a chunk pins it |
| The activation reserve | `steps.activations(need)` | Planned from the model's need until the warm requests have run, then the measured step arena |
| The release threshold | `steps.release()` at a prompt's or a request's end | The configuration's `release_below_mib` (0: never), else what the next step needs free |

Vocabulary, positions, `max_row_tokens`, page size, captured rounds, prompt buckets and prompt-cache entries are the
model's facts, which Core schedules within. The context is the caller's. A model plugin that states no `step_contract`
(an older copy) still loads and keeps its own choices under Core's cap on lanes.

### The model plugin

The `model` plugin is the architecture: it loads the checkpoint's tensors where the placement plugin puts them and
computes Core's batched step over the other slots' plugins. It `needs` the architectures it implements, `requires` the
slots its layers call, fills only `model` and is created last. Its object implements the `model` interface
(`crit_plugins.slots.INTERFACES`):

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

The facts it provides (`draft:head`, `taps:hidden-states`) are the engine's. Its tests compare it with transformers on a
small checkpoint and check that a batch of requests decodes what each decodes alone. Build it on the models core,
[model-template](../models/core/model-template/README.md), unless the layer loop itself differs.

**Constraints are Core's.** A constrained request (a `response_format`, a forced tool call) decodes plainly, one token a
row, and Core puts the tokens it may take next on its row as `StepRow.allowed` (`crit_plugins.Allowed`). The model
plugin hands it to the sampler with the row's params, and Core fails a request whose row produced another token. Where
the sampler's captured rounds mask (token-constraints), a greedy constrained request shares the rounds at width 0
([native decode rounds](../inference/core/src/runtime/README.md#native-decode-rounds)).

**Canvases.** A model that computes several tokens together over several steps (`decode_pass_steps`) can follow no
constraint. Its manifest provides `decoding:canvas` and its `info()` states `constraints: false`, each only with the
other, and Core refuses a constraint before any row runs. It scores a text on the path `denoise`, over the canvases of
`crit_core.canvas`.

**Prompt chunks are multiplied alone**, unless the projections plugin's facts say `row_invariance` `prompt_rows`; then
chunks may share a pass. Decode rows may always share one
([row invariance](#row-invariance)). With `row_invariance.prompt_exact` (quantized-projections' `prompt_gemm: tile` and
`gemv: mma`) a prompt row has the bits the same row gets as a decode row, at every prompt length; a `strict` engine
selects that and softmax-attention's `prompt_reader: decode`.

**What the slots do for the layers:**

- **Norms, rotary positions and gated products** belong in the `norms` slot, since torch's own reductions do not keep a
  row's bits when the row count changes. `rms_norm(block_output, next_weight, eps, residual=x)` adds a block's output to
  the residual and normalizes it for the next block in one call. It also computes several residual streams
  (`stream_sum`, `stream_add`) and a gated delta layer's decay (`softplus_decay`). A plugin that provides `norms:fused`
  has one call where a layer's separate ones take two or more; a model checks the fact and otherwise calls them apart.
- **A mixture of experts** calls `ids, w = router.select(logits, top)`, then `experts.forward(layer, x, ids, w)`.
  Experts that may not all fit the device are [expert-offload](../inference/techniques/experts/expert-offload/README.md)'s
  whole job: `experts.begin(...)` before the loads, `experts.open()` after the model's own pools, then the same
  `forward(..., prompt=)`. It keeps them as bundles (`experts:bundles`) in a store the expert_source opens, holds the
  ones in use in a cache on the device, and has a miss computed on the CPU or copied over the link; a token's bits do
  not depend on where its experts were.
- **A gated-delta layer** calls `recurrence.convolve(layer, qkv, conv_weight, None, pool, batch)`, then
  `recurrence.forward(layer, q, k, v, log_decay, beta, pool, batch, geometry)`, and commits with
  `pool.accept(sequence, count)` after each step or the pool's `commit_round(view)` in captured rounds.
- **Draft layers** (an MTP layer, an EAGLE head) are provided on the device as `draft:head-device` (`catch_up(view)`,
  `logits(depth, tokens, view, parents=None)`, `commit_round(view)`, optionally `rows` and `d2t`) beside the host head
  (`draft:head`), so a `draft:device` drafter drafts from them inside captured rounds. A head that drafts several
  entries a depth along their `parents` also provides `draft:head-tree`, which draft-trees needs. Trees need attention
  layers without a sliding window and no recurrent state or window. A model plugin over the models core also provides
  `taps:hidden-states`, for a published hidden-state drafter (EAGLE-3, DFlash, a SoloSpec adapter) named by
  `draft_folder`.

Greedy drafting rounds equal plain greedy decoding. Sampled requests verify by rejection sampling, which keeps the
target's distribution.

#### Decode through the prompt path

A model plugin whose info says `decode_via_prompt: true` honours a debug request's `StepRequest.decode_via_prompt`: it
computes each of its decode rows as a one-token prompt chunk and never binds the request to a round slot. crit smoke
decodes a failed comparison again this way and reports `rounding` when the gap vanishes and `fault` when it stays
([rounding or fault](../smoke/README.md#rounding-or-fault)). A served score asks for it with `"decode_via_prompt": true`
([fixed-text scores](SERVING.md#fixed-text-scores)).

One whose info says `prefill_continuation: true` also lists the score path `"decode"`: `score(ids, first_target,
"decode")` prefills `ids[:first_target]` in the prompt's spans and runs every later token as a one-token chunk, which is
what a served score's `"prefill_continuation": true` reads.

#### The prompt cache

Core's prompt cache (`crit_plugins.prompt_cache.PromptCache`) keeps ended requests' sequences in the model plugin's
pools, so a prompt that begins as one of them did (a conversation's next turn, an agent's next tool step) prefills only
the rest. A model plugin gives it its pools and calls it where it opened and closed sequences:

```python
self.cache = PromptCache(pools=[kv_pool], states=[state_pool], entries=8)
reused = self.cache.open(session.handle, request.prompt, request.prompt_cache)   # open(): the prefix it reuses
self.cache.mark(session.handle, position)        # optional: the state pools stand at `position` of the prompt
self.cache.retire(session.handle, tokens)        # retire(): the tokens whose rows the pools hold; None drops it
```

- **Row pools** (`pools`) are cut anywhere: the kept sequence is forked at the shared prefix. **State pools** (`states`:
  recurrences, a sliding window's ring) resume only where they stood, at a kept sequence's end or at a position the
  model marked (`marks`, 2 by default; `spread` spaces them out, `shared_least` adds one where conversations part).
- A later prompt rarely repeats a prompt to its last token, so a model with states gives the cache a `tail` (8 tokens,
  say) and passes `stop=cache.stop(session.handle)` to `step_item`: a chunk then ends that far before the prompt's end,
  and the model marks there. A prompt shorter than `tail_least` has no such stop.
- A model with state of its own hands it over as a `payload` of `mark` and `retire`, gets it back from
  `resumed(sequence)`, and resumes at those places only (`at_marks`).
- Kept sequences leave least recently used first, past `entries` or `tokens`, and when a request needs their pages or
  states (`evict()`, `unmark()`, a pool's `on_exhausted(callback)`), so the cache costs no request its memory.
- The first step reports the reuse as `StepResult.reused_prompt_tokens`, which clients see as cached prompt tokens. The
  last prompt token is always computed.

**Host and disk tiers** (`tiers=`, `crit_plugins.prompt_tiers.PromptTiers`) copy every kept sequence behind its request
into pinned host memory, and to disk where a folder is named. A prompt the device no longer holds restores from the copy
where that is predicted to cost less than prefilling. model-template sets them with `prompt_cache_host_share` (0.1 of
the available host memory by default, 0 for none), `prompt_cache_disk` (a folder, none by default) and
`prompt_cache_disk_gib`. Copies on disk outlive a restart for a package that records its
[decisions](#measured-decisions). A pool gives its rows through `tier_rows`, `tier_stores`, `tier_slots` and
`tier_take`, a state pool its states through `tier_views`; a sliding ring has no tiers. The facts' `prompt_tiers` say
why they are off.

A request allows the cache with `StepRequest.prompt_cache`; crit serve's do unless they carry `"crit": {"prompt_cache":
false}`. Everything that measures sends that: Eval's timed, scored and concurrent requests, crit smoke, `crit run
measure`, the ablation. Eval's follow-up turns allow it where the model's info states `prompt_cache: true`, and its
prompt_cache gate holds the cached path to the fresh one's answers. The modules' own descriptions
([prompt_cache.py](../inference/core/python/crit_plugins/prompt_cache.py),
[prompt_tiers.py](../inference/core/python/crit_plugins/prompt_tiers.py)) say how both work, and
[test_prompt_cache.py](../tests/test_prompt_cache.py) shows a toy engine with one.

### Captured rounds

A model plugin decodes its rows through Core's round driver, `crit_plugins.rounds.Rounds(model, sampler, rows=, widest=,
device=, drafter=, head=, verifier=, pools=[...], extra_parts=[...], parts=, uses=, vocabulary=, sampled=, counters=,
widths=, width_policy=)`, so that Core launches them natively with no Python between rounds. The model plugin adds one
method, `verify(view, batch)`: the target pass over a `RoundBatch` of R rows of W + 1 columns (each row's pending token
and its W drafts), returning every column's logits, `[rows][width + 1][vocabulary]` FP32. One round of (rows, width,
mode) is one CUDA graph, captured at load:

- start: `start_round(view)` on every part that has it;
- draft: the drafter's `draft(view, head, sampler)` (`draft:device`), at every width. A drafter that never asks the head
  says `uses_head = False`;
- verify and predict: the model's `verify(view, batch)`, then the sampler's `predictions_device(view, logits,
  draft_laws)` (`rounds:sampler`);
- accept: the verifier's `accept_device(view)` (`verify:device`) or the driver's chain accept, then the sampler's
  `logprobs_device`;
- commit: `commit_round(view)` of the model, every pool, the drafter and the head keeps each row's accepted prefix. It
  is idempotent from the round's start;
- count: `count_round(view)` adds a part's counts to the engine's named counters (`view.counter(name)`), which the part
  names in `round_counters`.

The parts are the model, sampler, drafter, head, verifier, every pool, the plugins of the slots the round uses and the
model's `extra_parts`, each once. No Python runs between native rounds, so a part's bookkeeping lives in these hooks.

A copy or a fill inside a capture (`copy_`, `clone`, `zero_` of a contiguous tensor, a result's copy to host memory)
would be a node the device leaves the kernels' queue for, at the cost of several launches however few bytes it moves.
Core makes launches of them in every graph it captures (`crit_plugins.graphs.new_graph`), one for those that follow one
another. A copy of a large tensor still costs its bytes, so a round reads state where it lies.

**Weights read ahead.** A decode product waits for its matrix to come from the device's memory, and that memory idles
while the step's small functions run. A round can use the pause: launches beside its own bring the matrices of its next
products into the device's L2 cache ([read_ahead.py](../inference/core/python/crit_plugins/read_ahead.py)), and nothing
waits for them, so every bit stays. It pays where the small functions take a good part of the round, and it costs where
the products alone keep the memory busy, as they do from some number of tokens on. So the driver times a few of its
rounds both ways at load and settles up to how many tokens a round reads ahead (`read-ahead:<mode>`, a [measured
decision](#measured-decisions)), where the projections plugin names what its products read (`projections:weights`).
`CRIT_READ_AHEAD=0` keeps every round from it and `1` has every round do it, untimed.

**Rounds launched ahead.** With `native_rounds(library, widths, ahead=True)` Core launches the rows' next round shortly
before the one it waits for ends, so the device does not wait for the host in between ([native decode
rounds](../inference/core/src/runtime/README.md#native-decode-rounds) says when). The model's `commit()` then hears of
no native round but one that ran a constrained row: a row that goes on keeps every token its round gave it, and one that
ends is retired, its state up to one round past its last token.

`bind(slot, sequence, frontier, token, allowance, capacity, stops=, params=, session=, tokens=, outputs=, prediction=)`
puts a sequence into a round slot in every pool, with its pages reserved up to `capacity`; `unbind` and `move` keep the
decoding rows packed at the front. Bind a session when its prompt completes and unbind it as it retires. A row a step
does not schedule sits the round out (`view.hold`). Inputs a model computes from the tokens before each column (hashed
n-gram ids) come from a `TokenRing` among its pools.

**Draft widths.** The driver captures rounds at several `widths`, and a policy (`crit_plugins.rounds.width_policy(name,
**options)`) picks each round's width from the rounds before it:

| Policy | Picks |
| --- | --- |
| `FixedWidth` (the default) | Always the same width |
| `StepWidth` | One width up after a round that kept every draft, one down after one that kept fewer |
| `RateWidth` | The width with the most tokens per unit of round time, from each depth's acceptance and the measured round times |
| `LoadWidth` (`load`) | The same per stream, context length and load, corrected from each round's own device time, with a width for each row |

The width changes which drafts are verified. A greedy row emits the same tokens at any width, and so does a sampled one
under [the race draw](../inference/techniques/sampling/token-sampling/README.md). Under the default draw a sampled row
keeps its law, but one seed gives another text at other widths, which every policy but `FixedWidth` picks from earlier
requests' rounds too. A model plugin sizes every buffer for the widest round and puts `rounds.width_facts()` in its
info; the telemetry has `drafts.rounds_by_width`.

**Ragged verify** (`packed=True`, model-template's `ragged_verify`, off by default). A rectangular round verifies
every column of every row; a packed one verifies only the columns each row drafts, in buckets of total tokens chosen at
load from measured times (`packed-costs`, a recorded decision). Tokens are the same as in rectangular rounds. Every slot
the verify calls provides `packed:<slot>` and no part gives a `round_problems(packed=True)` reason, else the rounds stay
rectangular and the facts' `rounds.packed` names why. Trees keep their own packing.

**When rounds are refused.** Before capturing, the driver checks that every slot the verify calls (`uses`) provides
`rounds:<slot>`, the sampler `rounds:sampler`, the drafter `draft:device`, a tree drafter's verifier `verify:device` and
its attention `attention:tree`, and that none gives a `round_problems()` reason. Otherwise it raises `RoundsRefused`
naming the plugin, `native_rounds` returns None, and the model decodes through `step()`: correct, but slower. The
driver's `problems` lists the reasons.

A model plugin serving rounds returns `rounds.native_rounds(library, widths, ahead=True)` from its
`native_rounds(library)`, declares `max_row_tokens` and `decode_token_work` of widest + 1 and `round_counters` of
`rounds.counter_names` in its info, and keeps `step()` for prompts and whatever rounds do not cover.
[test_device_engine_rounds.py](../tests/test_device_engine_rounds.py) shows one;
[rounds.py](../inference/core/python/crit_plugins/rounds.py) says how the driver works. `CRIT_ROUND_STEPS=0` runs the
driver's own steps in torch instead of its CUDA extension, the same integers, and `CRIT_GRAPH_COPIES=0` keeps a captured
graph's copies and fills as they are, both for an ablation.

### Captured prompt chunks

A model plugin runs a sequence's short prompt chunk as one captured graph through
`crit_plugins.prompt_graphs.PromptGraphs(forward, device=, buckets=, parts=, uses=, pools=, extra_parts=, history=,
next_pools=)`:

- `forward(batch)` is the chunk's forward over a `PromptBatch`: the chunk's tokens, then padding to the bucket,
  `valid_t` marking the real ones, with the prompt arithmetic of the eager path.
- `prepare()` captures every bucket at load (16, 64, 128 and 512 tokens by default). `run(sequence, frontier, tokens)`
  replays the smallest bucket that holds the chunk, or returns None for a longer one, which runs eagerly.
- Every plugin the forward calls provides `prompts:<slot>`: it reads the batch's device tensors only, and its padding
  changes no state. Pools stage the sequence before a replay (`stage_prompt`) and settle it after (`commit_prompt`).
- A forward that reads the ids before each token (hashed n-grams) asks a `history` (`run(..., before=)`,
  `batch.windows(count)`). One that also writes a draft layer's keys and values names those pools `next_pools`
  (`run(..., after=)`), and the driver keeps a second batch, `next`, one token ahead.

The bucket follows the chunk's length alone, never a time. A replay gives what the eager path gives for the same padded
chunk, and the unpadded path's output only where every plugin's prompt form keeps a row's bits whatever the padding. An
engine that wants its prompt chunks eager captures no buckets.

### Captured passes of a plugin's own

A pass neither driver shapes (a decode without drafts, a layer group replayed alone, a step of fixed shape) is captured
through `crit_plugins.captures.Captures(forward, device=, keys=, parts=, uses=, fact=, extra_parts=, name=,
share_pool=)`: `forward(key)` is a capture-safe pass over buffers at fixed addresses, `prepare()` captures one graph per
key at load, and `run(key)` replays it, or runs it eagerly where the key is not captured. The plugin writes a step's
inputs into its buffers first. The helper keeps the drivers' rules: every slot of `uses` provides `fact(slot)`
(`rounds:<slot>` by default) and gives no `round_problems()` reason, and each part of `extra_parts` puts back what the
capture's runs changed (`reset_capture()`). `backend=crit_plugins.captures.EagerCapture()` tests the logic on the CPU
([test_captures.py](../tests/test_captures.py)).

### What a captured call keeps

An engine's graphs share one memory, where each one's temporaries lie over the others'. A tensor made inside a capture
is therefore written over by the replays of the graphs captured before it. What a call makes and keeps for its later
calls (a workspace at its first use, a table, a buffer a larger call outgrew) it makes in a block of its own:

```python
from crit_plugins.memory import lasting

with lasting():
    self.table = torch.arange(n, device=device)
```

- Inside a capture the block runs at once, outside the graph and its memory. Elsewhere it changes nothing. It may read
  back to the host what it makes, never what the captured pass computes.
- A buffer it replaces is kept while a captured graph uses it.
- `context.scratch`, `memory.growing` and `memory.process` (given a callable) make theirs this way. A kernel module keeps
  its own in the kernel core's [`Workspace`](../kernels/core/README.md#workspace-pythoncrit_kcoreworkspacepy).
- What the calls of one pass make for one another (one table for every layer) goes in the batch's `shared` dictionary,
  under a key of the plugin's own. The drivers empty it after each pass (`batch.release()`).

A plugin that keeps to this says so with the fact `captures:<slot>`, and its tests show it with `assertCapturesAtOnce`.
Where the model plugin and every plugin that a driver's passes call provide it, the driver captures each pass in one run
of its Python, and the load fails over a tensor that a pass leaves in the graphs' memory. (`memory.of(device).record()`
before the load lets the error name the code that made it.) Elsewhere each pass runs eagerly before its capture, with
the launches and streams the capture will have, since a capture cannot make an engine's caches give memory back. A call
that needs a value before it can launch, such as a choice it measures, raises inside the capture: that pass runs eagerly
and is captured again. [graphs.py](../inference/core/python/crit_plugins/graphs.py) says how Core captures.

## Each plugin's own tests

`crit plugins test ENGINE/plugins` runs each plugin's `tests/test*.py` in a process of its own, several at once
(`--jobs`, `CRIT_PLUGIN_TEST_JOBS`, by default half the cores up to 4), and fails a plugin that has none. One that
failed beside others runs again alone, and that result counts. One whose files, tested plugins, Core and environment did
not change is reported `cached` (`--no-cache` runs everything). Every assembly a test makes must return its memory when
the test ends. `PluginTestCase` gives a test:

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
| `assertCapturesAtOnce(*passes, ready=)` | The plugin's calls keep to `captures:<slot>` ([what a captured call keeps](#what-a-captured-call-keeps)): each pass, the largest first and none run before, is captured in one run into one graph memory, leaves nothing there, and its replays give an eager run's bits; `ready()` puts their state back before each run |
| `assertProjectionsRouteByPhase(plugin, matrix, width, record)` | The same for a projections plugin, each step multiplied as a model multiplies it (`RowGroups`); `record()` yields the list its kernels append `(label, rows)` to, `path_calls(matrix)` for one with paths; a prompt row's kernel may follow its chunk's length unless the facts say `row_invariance` `prompt_rows` |
| `assertPathsCompute(paths, matrix, columns)` | A projections plugin's [paths](#a-matrixs-paths) compute what they say: a path with a named order gives a row its bits whatever rows share its run, and paths of one `Arithmetic` the same bits |

A skipped test is one of two kinds, and says which. A skip because the machine lacks a device the plugin runs on is no
failure, and is listed. A skip that leaves the plugin's correctness unchecked where it could have run (no transformers
to compare with, no Core runtime) carries `unchecked: ` (`skipUnchecked`, `unchecked()`), and fails the plugin.

Test against what the plugin replaces: the slot's plain plugin, the technique's CPU reference, or a fused plugin's
separate pair. A device plugin keeps its library twin's tests and changes only the tolerance its arithmetic needs. One
plugin's tests should run in seconds; the engine as a whole is [crit smoke](../smoke/README.md)'s and Eval's.

## The library

crit's library is its [Inference](../inference/README.md) folder, which the wheel ships too. Every technique that fills
a slot is one plugin at `inference/techniques/CATEGORY/ID`, with `plugin.json`, `plugin.py` and `tests/` beside its
README and `code/`. A technique's variants are its options, and parts that only work together are one fused plugin.
`crit plugins list` and `test` without a folder act on the whole library, and `crit inference show ID` lists a
technique's plugin and the plugins that use its code.

Each slot's base plugin is what a technique is tested against and what a selection's `base` falls back to:

| Slot | Base plugin | Techniques (the plugin each is compared with) |
| --- | --- | --- |
| `model` | | The finished model plugins of [models/cache](../models/cache/README.md) (`llama-qwen3-model`, `qwen3-5-model`, `qwen4-exp-model`, `deepseek-v3-model`, `gemma4-model`, `diffusion-gemma-model`, `inkling2-loop-model`, `nanbeige-model`, `ouro-model`, `iquest-loopcoder-model`, `glm5-4-model`, `dory-model`, `muse-glimmer-model`, `nemotron-h-model`, `nemochonk-model`, `glm5-next-model`): each a layout composed from blocks by the models core it extends, `model-template`, against transformers on a small checkpoint |
| `placement` | `device-placement` (every tensor on the device, runs on the host) | |
| `attention` | `softmax-attention` | `partitioned-attention` (against `softmax-attention`) |
| `kv_cache` | | `attention-state` |
| `projections` | `projections-dense` | `quantized-projections` (`format` int8, int4 or nvfp4, against `projections-dense`); `host-expert-arithmetic` (against `quantized-projections` in nvfp4) |
| `experts` | `experts-reference` | `expert-offload` (bitwise against `experts-reference` on the host; experts of any size against the device); `grouped-experts` (against `experts-reference`) |
| `expert_source` | `expert-tensors` | |
| `router` | `topk-router` | |
| `recurrence` | `sequential-recurrence` | `recurrent-state-recovery` (against `sequential-recurrence`); `householder-recurrence` (against `sequential-recurrence` with one step, bitwise against recurrent-state-recovery's pool over sub-tokens) |
| `drafter` | `greedy-head-drafter` | `mtp-decode` (prompt and history copies); `draft-vocabulary-subset` (against `greedy-head-drafter`); `hidden-state-drafters` |
| `verifier` | `chain-verifier` | |
| `drafter` and `verifier` | | `draft-trees`, fused (against `greedy-head-drafter` with `chain-verifier`) |
| `sampler` | | `token-sampling`; `token-constraints` (against `token-sampling`) |
| `embeddings` | `memory-table-rows` | `lookup-table-rows` (against `memory-table-rows`) |
| `norms` | `torch-norms` | `fused-norms` (against `torch-norms`) |

Each plugin's README says how it computes and which options matter, and its plugin.json what it `provides`. One
entry lends its code to plugins and fills no slot: checkpoint-storage. Three are called by a model plugin and are no plugin: artifact-loading, model-import-audit and
device-speculative-round.

**Copying.** `crit plugins add ENGINE/plugins ID...` copies plugins into an engine with their `reference` and
`test_with` plugins, each to `ENGINE/plugins/CATEGORY/ID/`; the code of a technique that is no plugin of the engine goes
to `ENGINE/plugins/_sources/`. A plugin the engine already has is kept as its own unless `--update` asks for the
library's current copy. The command lists the needs nothing in the engine provides yet.

**Following the library.** `crit plugins status ENGINE/plugins` says how each copy stands to it: `current`, `behind` (an
earlier version the engine did not change), `changed` or `own`; against an installed wheel, which has no history, a copy
that is not current `differs`. `crit plugins update ENGINE/plugins` replaces the copies that are behind (`--dry-run`
shows which). A changed copy stays, and with it every copy it shares code with (one imports the other's), since one
version may lack what the other imports. `crit plugins add ENGINE/plugins ID... --update` replaces a changed plugin and
the code it imports; `update` then brings the rest. The plugins' tests and Eval say whether the engine keeps its
results.

**Model plugins.** The finished ones ([models/cache](../models/cache/README.md)) are layouts over one core,
[model-template](../models/core/model-template/README.md), composed from [model
techniques](../models/techniques/README.md) and tested as whole engines against transformers. An engine whose checkpoint
one of them serves needs no model code. One whose architecture none serves builds its model plugin on the same core,
with a layout and blocks of its own (`model_plugin(folder, blocks=)`), and keeps it with `crit models cache add`. Three
tests show hand-written engines whole: [test_device_engine.py](../tests/test_device_engine.py),
[test_hybrid_engine.py](../tests/test_hybrid_engine.py) and
[test_device_engine_rounds.py](../tests/test_device_engine_rounds.py).

## Ablation

`crit run --id RUN_ID ablate --candidate ID` serves a packaged candidate under a check attempt, then builds the engine
again for each variant with that variant's plugins, sends the run's cases and runs crit smoke. Each case is sent until
two requests in a row take the same time per decode round (within 3%, at most 8 requests), then `--repetitions` times
(default 3). The variants (`crit plugins variants` lists them):

| Variant | Plugins |
| --- | --- |
| `full` | As built |
| `base` | Every slot at its base |
| `without:ID` | As built, with ID's slots at their base |
| `only:ID` | At the base, with ID in its slots (when two or more plugins switch) |

A slot every engine fills, or one a plugin in use requires, is never switched: to measure a swap there, name the other
plugin in the candidate's `plugins.base` for that slot. A variant that equals an earlier one is served once (`also`),
and one its plugins refuse is reported as refused.

| Option | What it does |
| --- | --- |
| `--data EVAL_DATA` | Adds crit-eval's speed cases and held-out prompts to every variant (`--seeds N` requests each, default 3). Use it on every ablation of a drafting engine: a drafter can look neutral on one captured prompt and cost decode on long prompts or other languages |
| `--set PLUGIN.OPTION=VALUE[;...]` | Serves an option variant `set:...`, an A/B of options against the engine as built. Repeatable. Without `--variant`, only `full` and the option variants run |
| `--set exactness.prompt=LEVEL`, `exactness.decode=LEVEL`, `exactness=LEVEL` | Serves the candidate asking another [level](#exactness), so the report says what the level costs |
| `--rounds N` | Serves every variant N times in alternating order and judges each change round by round (`paired`): better or worse only where every round agrees and the median passes 0.5%. The way to see a 1% change, at N times the time |
| `--variant NAME` | Serves only the named variants |
| `--no-smoke`, `--smoke-test TEST` | Leaves crit smoke out, or runs some of its tests |

The ablation is one check attempt under the run's process cap (an hour by default). Where the variants do not fit, serve
`full` and the `without:` ones in one attempt and `base` with the `only:` ones in another. An attempt that runs out of
time keeps the report of what it served.

The report, `candidates/ID/logs/ablation-ATTEMPT.json`, holds each variant's per-case medians, their geometric mean, its
smoke items, and a row per plugin. With `--data`, prefill is scored over the long prompts of Eval's protocol alone; the
run's own cases are often too short to show a prompt-path change.

| Field | Meaning |
| --- | --- |
| `in_engine` | Each KPI's relative change, `full` against `without:ID`: what the plugin adds to the engine as built |
| `alone` | `only:ID` against `base`: what it adds on its own |
| `breaks` | crit smoke tests that fail with it and pass without it (`load` when the engine only loads without it) |
| `verdict` | `breaks`, `pays` (better by more than the noise, 3%, on some KPI and worse on none; with `--rounds`, better in every round and by more than 0.5% in their median), `slows`, `trades` (better on one KPI, worse on another), `neutral` or `unmeasured` |
| `prefill_cases` | The change of prefill on each prompt it is scored over, `in_engine` and `alone` |
| `paired` | With `--rounds`: each KPI's change in every round, `in_engine` and `alone` |
| `judged` | The KPIs the verdict read (below: the time per decode round in place of decode where both variants draft) |

Where both variants draft, a plugin outside the drafter and verifier slots is judged by its time per decode round
(`round_ms`) instead of decode, since the tokens a short bench accepts per round move with what it samples.

A short bench ranks variants of one engine on one machine in one session. It is not Eval, and a change within the noise
is no result. Use it to decide what goes into the candidate Eval measures: drop or fix a plugin that breaks or slows the
engine, keep one that pays, and give each plan lever that fills a slot its fate from it.

## Tests of crit plugins

| Tests | Cover |
| --- | --- |
| `tests/test_plugins.py`, `tests/test_plugin_compose.py` | Manifests, selections, the assembly, the test runner, the ablation's variants and verdicts, plugins built on plugins |
| `tests/test_plugin_library.py` | Every library plugin's tests, that every Inference entry is a plugin or says why not, that each declared kernel is one the plugin asks for, and `crit plugins add` |
| `tests/test_device_contracts.py` | The device extensions plugins provide |
| `tests/test_core_rounds.py`, `tests/test_python_rounds.py`, `tests/test_device_engine_rounds.py`, `tests/test_captures.py` | Core's round driver and its capture helper |
| `tests/test_graph_copies.py` | The copies and fills of a captured graph as launches: the same bytes, in the same order |
| `tests/test_read_ahead.py` | Weights read ahead in a captured round: which matrices and when, the same bits, and up to which size of a round, timed at load |
| `tests/test_run_ablate.py` | A toy engine of three plugins packaged as a candidate, served through crit serve and ablated |
