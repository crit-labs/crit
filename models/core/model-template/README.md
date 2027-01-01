# Compose a model plugin from blocks

Write a model plugin by choosing and configuring tested blocks instead of writing the architecture and its serving
from scratch. `model-template` is the models core: a plugin that fills no slot and that every model plugin extends.
A finished model plugin ([models/cache](../../cache/README.md)) is a layout over it; an engine whose architecture
none serves builds its own the same way: a layout file, and a block class for a layer part no block computes.

## When to use it

Use it for every engine whose checkpoint is a decoder of the kinds below. The serving contracts are where
hand-written model plugins fail crit's checks most often (a prompt step past the cancel grace at the full context, a
prompt row that is not the decode row's bits, a decode row that changes with the rows beside it, memory at a step's
peak), and the core keeps all of them in one place.

Don't use it for a post-norm decoder, an encoder, or attention the attention slot does not compute; write those
parts as blocks of your own (below), or a model plugin of your own where the layer loop itself differs from the
residuals the core has.

## What it is made of

| Part | What it does | File |
| --- | --- | --- |
| Layouts | Data, a model plugin's `layout.json`: which block each layer kind of the config runs, the FFN of each layer, how the blocks join the residual, the draft layer, the tensor names and the config values the family's reference assumes ([its fields](#the-layout)) | [models/cache](../../cache/README.md) |
| Residuals | How blocks read and write the row a layer hands on: `pre-norm`, `sandwich`, `streams` and `hyper-streams` (hyper-connections), `block-attention` (attention over blocks of layers). Each is a model technique; the protocol (`begin`, `advance`, `end`, `carry`) is in residual.py | [models/techniques](../../techniques/README.md), [code/residual.py](code/residual.py) |
| Loops | How a looped decoder runs its layers several times over the same weights: the config's schedule (crit_models reads every known spelling and refuses a loop setting it does not know), the seam between two passes (`pass-norm`, `damp`, `pass-messages`) and the mixers of the later passes (`pass-attention`: the first pass's keys and values beside a window of the pass's own). Every pass of a layer is a layer application with KV of its own, so pools, prompt passes, rounds and the prompt cache follow a loop as they follow any decoder | [code/loop.py](code/loop.py), [models/techniques](../../techniques/README.md) |
| Blocks | The arithmetic of each layer part over the other slots' plugins: `attention`, `indexed-attention`, `latent-attention`, `relative-attention`, `pass-attention`, `token-indexed-latent-attention`, `gated-delta`, `swiglu`, `moe`, `parallel-moe`, and `ngram-rows` ahead of a layer. Each is a model technique the core's manifest mounts as a source, found by `blocks.library()`; the block contract and the helpers they share (`Context`, `row_sum`) are in blocks.py | [models/techniques](../../techniques/README.md), [code/blocks.py](code/blocks.py) |
| The draft layer | The checkpoint's multi-token-prediction layer as the device draft head of Core's captured rounds: one decoder layer of the model's own blocks in its own pools, entered and left as the residual does it | [code/model.py](code/model.py) `MtpHead`, [code/residual.py](code/residual.py) |
| Drafter techniques | A drafter other than the MTP layer as the draft head: stored in the checkpoint, beside it or in a published folder ([drafters](#drafters)) | [code/model.py](code/model.py) `feature_head`; [code/draft_cache.py](code/draft_cache.py), [code/companion.py](code/companion.py) |
| Vocabulary shortlists | The output head's rows of a frequency shortlist, multiplied alone ([drafters](#drafters)) | [code/shortlist.py](code/shortlist.py) |
| Kernels | A block asks the model for crit's kernel by its id (`model.kernel(id)`: built for this machine with the engine's tuning, or None and the block runs its torch form). The model plugin's plugin.json declares it, else the core's: [row-ops](../../../kernels/techniques/norms/row-ops/README.md), the row operations between the techniques' products | [code/model.py](code/model.py) `kernel` |
| The serving contracts | Exact rows and prompt spans ([below](#the-serving-contracts)) | Core's [row_groups.py](../../../inference/core/python/crit_plugins/row_groups.py) and [steps.py](../../../inference/core/python/crit_plugins/steps.py) |
| The step model | Core's model interface over the blocks: the placement plan of every device tensor, the pools, `step`, `commit`, `retire`, `score`, admission, captured rounds and prompt chunks, the prompt cache, info, facts and telemetry | [code/model.py](code/model.py) |
| compose() | The model plugin's object from a layout and the blocks it names; its twin resolve(), the engine's KV before any load; `model_plugin()`, the three functions a model plugin's plugin.py gives Core's loader | [code/compose.py](code/compose.py) |
| The shape | The model before its weights: layer kinds, each layer's mixer, the residual, the draft layer, the decoder's tensor prefix and the KV pools (which layers share one, heads, widths, positions, page type), the same for a load and a dry resolve | [code/shape.py](code/shape.py) |
| The checkpoint | The tensors Core's description of it lists, a safetensors checkpoint's or a GGUF file's under the same names ([below](#gguf-checkpoints)): those the blocks read, and the matrices as the projections and experts slots load them | [code/checkpoint.py](code/checkpoint.py), [code/gguf.py](code/gguf.py) |

[models/cache](../../cache/README.md) lists the finished model plugins: the model types each serves and what its tests
check against transformers.

### Drafters

- **A drafter technique** (a model technique's `DRAFTERS`, such as
  [block-drafter](../../techniques/drafters/block-drafter/README.md)) is the layout's draft `{block, prefix}` and the
  technique's own keys. The core asks it whether the checkpoint stores it, which layer applications it taps, its bytes
  and spare cache positions, and makes its head (`feature_head`), which reads each prompt's feature rows (the tapped
  rows, then the final-normed row) as its chunks run, eager or captured. A head that keeps its own cache of the
  committed positions extends `FeatureCache` and gives its rows (`cache_rows`).
  A technique that drafts from the target's own weights says `of_target`, and its draft names no prefix.
- **A companion drafter** is a draft model in a folder of its own beside the checkpoint, the layout's draft `{block,
  companion: MODEL_TYPE, names}`. The folder is option `draft_folder` (a run's `--drafter`), else the one beside the
  checkpoint that holds that model_type and that the technique's `fits(config, shape)` accepts; the technique reads it
  through `model.draft_companion`.
- **A published hidden-state drafter** (EAGLE-3, DFlash, DFlash 2, a SoloSpec LoRA adapter and others Core's reader
  describes: `crit_core.model.drafters.read_drafter`) is a folder `draft_folder` names. Any model plugin whose residual
  gives its running row (the fact `taps:hidden-states`) drafts from it, whatever its layout's draft names, through the
  technique registered under its format (`Drafter.format`). Its taps are Core's residual-stream indices: tap k is the
  hidden state after k layers (`entry_taps`).
- **The draft head** is the target's own (`draft_head` shared, the default), so a 4-bit or FP8 head is the drafts' head
  too and no copy is made.
- **Shortlists** (FR-Spec) multiply only the head's rows of a frequency list, the other tokens' logits -inf.
  `draft_vocab` does so for the drafts, which the full head verifies, so strict keeps it; `head_vocab` for the target's
  emitted rows, in exactness `relaxed` only. The special and end tokens are always in, the rest ranks by `vocab_counts`
  (`python code/shortlist.py MODEL OUT.json TEXT...`), else the lowest ids. Both are 0 by default and pay only with
  counts that cover what the deployment emits: on Qwen4-35B-A3B NVFP4 generic lists made decode 3 to 9 % slower and
  `head_vocab` looped German and Chinese output, where counts of the engine's own outputs gave +8 % (`draft_vocab`) and
  +12 % (with `head_vocab`).

## The serving contracts

**Exact rows.** Every matmul of a step goes through one function (Core's `RowGroups.matmul`): each prompt chunk alone with
`prompt=True`, so a prompt row takes the prompt rows' arithmetic at every length, and one-token rows (decode rows, a
round's columns, draft steps, logits rows) in as few calls as each matrix takes them in, so each row has the bits it
has alone. Norms, rotary positions and gated products are the norms slot's. A request decodes the same
alone and beside others, and a step's decode rows never take the prompt path: with expert-offload a step's decode
rows and its prompt chunks are separate calls. The one exception is a debug request that asks `decode_via_prompt`
([decode through the prompt path](../../../docs/PLUGINS.md#decode-through-the-prompt-path), crit smoke's rounding or
fault): its decode rows run as one-token prompt chunks in step(), after the step's other decode rows, never in a
round slot (info `decode_via_prompt: true`). Its score path `"decode"` (info `prefill_continuation: true`) prefills a
text in that request's chunking: the prompt in its spans, then each continuation token a one-token chunk.

**The level of the model's own arithmetic.** The model plugin states it as every plugin that computes the rows'
numbers does (`exactness()`, [Exactness](../../../docs/PLUGINS.md#the-models-own-blocks)): the lowest level a block of
the target's layers states, None for a phase where only element-wise glue is its own. Where the engine asks a phase
above `repeatable` (`rows_alone`), relative-attention's bias, indexed-attention's
torch scores, pass-messages' gates and the transformers fallback take their strict paths, each prompt row computed
as the same row decoded (prompt `exact`); in `relaxed` their faster paths, stated `repeatable` (pass-messages'
`row-exact`). latent-attention's absorbed products and hyper-streams' connections are `exact` in every setting
(`blocks.alone`: calls of one row count). The blocks whose arithmetic is all the slots' are named in `blocks.GLUE`, and `tests/test_plugin.py`
(`ExactnessTests`) holds every library block to stating its levels or being named there.

**Prompt spans within the cancel grace.** Core cancels a request between steps, and crit serve retires the engine whose
cancel does not settle within its grace (one second): `serve --check` fails a candidate whose slowest prompt step at the
full context takes longer. So a prompt chunk ends at its span, which Core's prompt-step budget gives
(`crit_plugins.steps.StepBudget`, through the load context's `steps`):

- **The calibration.** The template times three prompt steps at load on a sequence of its own (a short and a full
  `prefill_chunk` at position 0, a full one at the deepest position the engine serves), and Core's step plan fits
  `seconds = c + a * rows + b * rows * (position + rows)` and the peak bytes a row takes. It is a
  [measured decision](../../../docs/PLUGINS.md#measured-decisions) `crit plugins decisions` records in the package.
- **The budget** times every prompt step the engine runs and keeps, per depth, how far the steps there ran over the fit,
  so a deep step that runs past the bound shrinks the next chunks at that depth and never the shallow ones.
- **The bound** is Core's (`steps.seconds`), or `span_seconds` where it is lower (0.75 s by default: three quarters of
  the grace), within the device's room. Where a step's fixed part alone passes it, the span is the one that prefills
  fastest and the facts' `spans.over_budget` says so.
- **`prefill_chunk: -1`** (the default) lets Core pick the chunk from the same fit: a step's fixed part is paid once a
  chunk, so a larger chunk prefills faster until the step is too long for a cancel or too large for the device. Where
  prompts run layer by layer, because their experts come from host memory, a step's fit cannot tell what a longer chunk
  saves: the layers' experts cross the link once a pass, whatever the chunk. There Core times a pass of 8,192 tokens at
  each length the step arena has room for and takes the longest that computes it at least a tenth faster than the last
  one taken, the seconds of bringing the experts left out. It adds about 25 s to a first load, and the package's record
  spares the next.
- **Below `row-exact`** a chunk's boundaries change its rows' bits, so the spans stay the calibration's (`adaptive`
  false).

The facts' `spans` carry the calibration, the ratio per depth and the steps past the bound. Fixed-text scores run in the
same spans.

```python
from crit_plugins.steps import StepBudget, fit

# Three prompt steps timed at load: a short and a full chunk at position 0, a full chunk at the deepest position.
costs = fit({(128, 0): 0.060, (512, 0): 0.210, (512, 200_000): 0.290}, peaks={512: 96 << 20})
spans = StepBudget(512, prior=costs, seconds=0.75, deepest=200_000)
assert spans.rows(0) == 512 and spans.rows(200_000) == 512      # every step within the bound: whole chunks

# The engine's deep steps take longer than the calibration said: the budget learns it from the steps it times.
for _ in range(12):
    rows = spans.rows(200_000)
    spans.ran(rows, 200_000)
    spans.observe(0.05 + 3e-4 * rows + 1e-8 * rows * (200_000 + rows))
assert spans.rows(200_000) < 512 and spans.rows(0) == 512 and spans.facts()["over_bound"] > 0
```

**Prompts layer by layer (passes).** Chunk by chunk, each prompt chunk runs through every layer before the next chunk
starts. An experts plugin that keeps routed experts off the device then moves nearly every expert of every layer over
the link for every chunk, so prefill runs at the link's rate and one chunk's step can pass the cancel grace by itself.
Where the experts plugin says it stages prompt chunks so (`stages_prompts()`: expert-offload with experts in host memory
or a file), the template runs a prompt's spans as a pass instead: every chunk of the span through layer 0, then every
chunk through layer 1, and so on, so each layer's experts cross the link once for the span.

- **A pass takes as many of Core's steps as its work takes time** ([Core's prefill
  passes](../../../inference/core/src/runtime/README.md#model-progress)): a step runs chunks through layers until
  `span_seconds` or half the cancel grace is up, and the step in which the last layer ends consumes the span. A cancel
  settles between a pass's steps as between any others.
- **Several requests' passes go through the layers together**: at each layer their chunks follow one another, so its
  experts cross the link once for all of them. A pass that starts beside one under way catches up first, unless the
  other is so far along that the layers they would share are fewer than those it would wait for; then it starts once the
  other has ended.
- **A pass changes no token.** A chunk through a layer is the same call with the same inputs in either order. What a
  layer leaves the next is each chunk's residual state, kept between layers in device memory the device's givers make
  room for (`pass_mib` bounds it).
- **Where it ends.** At a place the prompt cache marks, as a chunk does. A request cancelled inside a pass has its
  sequence dropped rather than kept for later prompts.
- **Options.** `passes: on` runs passes with any experts plugin, `off` never; the facts' `passes` say which and why, and
  the telemetry's `prompt_passes` count passes, their tokens, chunks and steps.

Measured on two checkpoints whose experts do not fit an RTX 5090 (32 GB; expert-offload at its defaults with the
experts in host memory, 131,072 tokens of context, 1,024-token chunks, fresh prompts, no drafter; prefill tokens a
second, chunk by chunk against layer by layer):

| Prompt tokens | Qwen3.8-Flash-Next (68 GB of NVFP4 experts, 52 GB off the device) | Gemma 4 26B (46 GB of BF16 experts, 29 GB off the device) |
| --- | --- | --- |
| 1,024 | 508 against 489 | 731 against 745 |
| 4,096 | 557 against 1,266 | 968 against 2,445 |
| 16,384 | 555 against 2,131 | 1,050 against 4,727 |
| 65,536 | 2,285 layer by layer | 4,323 layer by layer |
| Slowest prompt step | 2.18 s against 0.62 s | 1.39 s against 0.56 s |
| A cancel inside a long prompt settles after | 0.47 s against 0.61 s | 2.16 s against 0.16 to 0.54 s |

Replies (greedy and seeded sampled) and scores were the same bits in both orders on both checkpoints. One chunk
pays one sweep of the experts either way, so a prompt of a single chunk gains nothing; from the second chunk on the
sweep is shared.

**Memory.** Every tensor the model keeps on the device is planned through the placement plugin before it is made
(weights by name, the KV and state pools and the pools its blocks declare, `activations_mib` for a step's temporaries).
Routed experts are left out of the plan where the experts plugin places them itself (`experts:offload`).

A lookup table a block reads rows of (the token embeddings, a hashed n-gram table) is planned as `tables.<name>` at the
bytes the embeddings plugin holds it in, and lives on the device, in host memory or in files, where the plan put it. A
placement plugin may put tables off the device (device-placement's `off_device: "tables."`), and the embeddings plugin's
`place` option names one place for every table whatever the placement says. A table off the device needs an embeddings
plugin with `embeddings:host`: lookup-table-rows reads host memory or files, memory-table-rows host memory alone. Every
table's lookups give BF16 rows.

A prompt or a score that ends hands torch's cached blocks back when the device has less free than the next step needs
(`release_below_mib` overrides it; [step settings](../../../docs/PLUGINS.md#step-settings)).

**The prompt cache.** Option `prompt_cache` (1) is the ended requests' sequences Core's prompt cache keeps on the
device. Its host tier is on by default (`prompt_cache_host_share` 0.1: a tenth of the host memory available once the
engine loaded, about 1.5 s more load time for 8 GB; 0 turns it off), and `prompt_cache_disk` (a folder, within
`prompt_cache_disk_gib`) adds a disk tier that outlives a restart. The facts' `prompt_tiers` say whether the tiers are
on and, where not, why: a sliding window's ring among the KV pools, a load without an engine fingerprint, a device other
than CUDA, or a share too small to hold one block ([prompt cache](../../../docs/PLUGINS.md#the-prompt-cache)).

Recurrent states resume only where a copy of them was kept. Option `prompt_marks` (4) is how many places of a prompt keep
one: its end, 8 tokens before it, and the others further apart with their distance from the end. Where two prompts part,
the second leaves a copy too. Another question about a long document so prefills from the last place before the
question. Each copy takes a sequence's states in the state pool (`state_sequences` in the facts); an elastic pool
(the recurrence's option `elastic`) holds memory only for those in use. A load they do not fit in keeps fewer, down to 2
(`prompt_marks` in the facts).

**Requests and lanes.** The model declares `max_concurrency`, the lanes Core's step plan gives it (`steps.lanes`: at
most option `concurrency`, within crit serve's `--max-concurrency`; its waiting places likewise, option `pending`), and
sizes its states and captured rounds for them.

| Option | What it does |
| --- | --- |
| `admission: reserve` (the default) | Admits a request by the KV pages of its prompt, whole output and a round's verify rows |
| `admission: replay`, in a strict engine | Admits on actual use; Core preempts a request the pages run short for and replays its accepted tokens as a prompt ([preemption by replay](../../../inference/core/src/runtime/README.md#preemption-by-replay)) |
| `mtp` | With a drafter that asks the model's draft head (`greedy-head-drafter`, or `mtp-decode` with an `override`), drafts from the checkpoint's MTP layer in captured rounds; a drafter that never asks it is refused |
| `ragged_verify` (off) | Packs a drafting engine's rounds: the verify computes only the columns each row drafts, with the same tokens ([ragged verify](../../../docs/PLUGINS.md#captured-rounds)). Rounds stay rectangular where a block reads them so, and the facts' `rounds.packed` says why |

Requests decode in Core's native rounds once their prompt is in, a greedy constrained request at width 0 where the
sampler's rounds mask; other constrained requests, long replays and rows the rounds cannot hold decode through `step()`.
A request's predicted reply (`StepRequest.prediction`) goes to a drafter that drafts from one (`draft:prediction`; the
model's info then says `predicts`).

**Devices.** CUDA, and the CPU: there every block runs the same arithmetic over the slots' CPU forms, decoding goes
through `step()` (captured rounds and prompt chunks are a GPU's) and no span is timed. It is how the plugin's tests
run where there is no GPU, and a way to check a layout against its reference before a GPU is free.

## How to use it

An engine for a checkpoint a finished model plugin serves takes that plugin (`crit plugins list --model MODEL
--device cuda` names it; `crit plugins add` brings the core with it):

```sh
crit plugins add ENGINE/plugins qwen3-5-model attention-state softmax-attention quantized-projections \
  token-constraints device-placement fused-norms memory-table-rows sequential-recurrence
```

```json
{"plugins": {"use": {"model": "qwen3-5-model", "placement": "device-placement", "projections": "quantized-projections",
                     "attention": "softmax-attention", "kv_cache": "attention-state", "sampler": "token-constraints",
                     "norms": "fused-norms", "embeddings": "memory-table-rows", "recurrence": "sequential-recurrence"},
             "options": {"qwen3-5-model": {"context": 262144, "concurrency": 4, "prefill_chunk": 1024}}}}
```

The model plugin's manifest requires the slots its layout calls (`requires`, and `requires_when` for the model types
that route experts), so `crit plugins check` names a missing recurrence or experts slot before anything loads. A
mixture of experts takes a router and an experts plugin; the router's options must state the checkpoint's rule (the
core refuses one that does not, naming the options). The options are the core's, set under the model plugin's id.

### A new model plugin

**An architecture no finished model plugin serves.** Start with `crit models inspect MODEL`: the model plugin that
serves it if one does, the model techniques that read its config keys and tensors, and what no technique reads. The
plugin is a folder in the engine beside the core `crit plugins add ENGINE/plugins model-template` put there:

```text
ENGINE/plugins/my-model/
  plugin.json     the manifest: fills model, the model types it serves, the slots it calls, the core it extends
  layout.json     the architecture: the technique of each layer kind
  plugin.py       the core's three functions over the layout; a class for a layer part no technique computes
  tests/          a small random checkpoint served by its engine, against the reference
```

```json
{"schema": "crit-plugin-v1", "id": "my-model", "title": "The model plugin of My checkpoints",
 "fills": ["model"], "needs": [["model_type:my_model", "model_type:my_model_text"]],
 "requires": ["norms", "embeddings"], "devices": ["cuda", "cpu"],
 "sources": {"core": "../model-template"}, "extends": "core",
 "test_with": ["attention-state", "device-placement", "fused-norms", "memory-table-rows", "projections-dense",
               "softmax-attention", "token-sampling", "torch-norms"],
 "entry": "plugin.py:create"}
```

`needs` names the config model_types it serves, `requires` the slots its layout calls beyond the core's own (add
`recurrence` for linear-attention layers, `router` and `experts` for a mixture of experts; `requires_when` where only
some model types have them), `provides` `draft:head` and `draft:head-device` where the layout has a draft layer, and
`kernels` each crit kernel a block of its layout loads. `extends` gives it the core's options.

#### The layout

The format of `layout.json` is the finished plugins' ([models/cache](../../cache/README.md)):

| Field | What it holds |
| --- | --- |
| `mixers` | The block of each layer kind (`full_attention`, `sliding_attention`, `linear_attention`, or the config's own name of a layer type; a config that spells them as one string a letter a layer is read through config_keys.json's `layer_type_patterns`). A mixer's `window`: the positions its layers read, or the config key that holds them |
| `ffn` | The FFN block. `auto`: a mixture of experts on the layers the config routes, a SwiGLU MLP elsewhere; `routed` and `dense` may name the blocks of each |
| `residual`, `before`, `norm_offset` | How the blocks join the residual, blocks that add rows into it ahead of some layers, and 1 for zero-centred RMSNorms |
| `loop` | For a checkpoint that runs layers several times: `{block, ...its own fields, later, requires}` ([loop.py](code/loop.py)). `block` names the seam between two passes (none: a pass's rows go into the next as they are), `later` gives, a layer kind, the mixer fields that differ after the first pass, `requires` the config values the loop computes. A looped checkpoint under a layout without it is refused |
| `draft` | The draft layer's prefix, or a [drafter](#drafters) |
| `defaults` | The config values the family's reference assumes where config.json is silent |
| `requires` | Config values the layout's blocks compute for; any other value is refused at load |
| `routed_if` | The config key that switches the family's experts on |
| `embed_scale`, `logit_softcap`, `logit_multiplier` | `sqrt_hidden`; the config key of a tanh cap on the logits; the config key of a fixed factor ahead of the cap |
| `logit_scale` | A learned factor a token of the vocabulary on the logits: `{tensor, over}`, the tensor beside the head and the config key it is divided by (none: 1) |
| `expert_caps`, `mlp_clamp`, `expert_clamp` | The config keys of a capped SwiGLU's two caps; the config key of the limit a clamped SwiGLU clamps its gate below and its up within, in the experts and the MLPs (`mlp_clamp`) or in the routed experts alone (`expert_clamp`) |
| `head_rows` | The config key of the rows the head predicts where it stores more |
| `names` | Rules that rename a checkpoint's own tensor names to the ones the blocks read: [pattern, replacement] regular expressions, a third entry shifting the number the first group matched, a fourth dividing it after that (a layer the checkpoint keeps as two) |
| `unread` | The checkpoint's tensors the layout knowingly leaves unread, each `{names, beside (optional: the dtype its matrix's weight is stored in), reason}`; tests/test_checkpoint_manifests.py fails on any other unread tensor |
| `images` | The input block that turns a request's images into rows of its prompt: `{block, ...its own fields, requires}` ([image-rows](../../techniques/inputs/image-rows/README.md)). A prompt with images is served outside the prompt cache, the captured prompt graphs and the passes |
| `canvas` | The rule a reply is written by where the model computes a canvas of its tokens together over several passes: `{block, prefix, length}` ([canvas.py](code/canvas.py)). The layout then has no `draft` and no `before`, its mixers attend a span (`spans`), and the manifest provides `decoding:canvas` |
| `gguf` | How a converter wrote each GGUF architecture ([GGUF checkpoints](#gguf-checkpoints)) |

```python
# ENGINE/plugins/my-model/plugin.py
from pathlib import Path
from .core.template.compose import model_plugin

resolve, memory, create = model_plugin(Path(__file__).resolve().parent)        # layout.json beside it
```

Where a layer part needs arithmetic no block has, write the block in the plugin and hand it to the core: the
library's techniques import from the core's sources (`.core.KEY.KEY`, the `source` key of each technique's entry).

```python
from pathlib import Path
from .core.attention.attention import Attention
from .core.template.compose import model_plugin

class WindowedAttention(Attention):          # a block: __init__(model, layer, prefix, spec), forward(h, ctx)
    def forward(self, h, ctx):
        ...                                  # ctx.mm for every matmul, model.norms for every norm

resolve, memory, create = model_plugin(Path(__file__).resolve().parent,
                                       blocks={"windowed-attention": WindowedAttention})
```

A piece the plugin keeps as a technique of its own (a block, a residual or a drafter, with its entry and tests: a
family's pieces in a finished model plugin, [models/cache](../../cache/README.md#a-familys-own-pieces)) is laid out as
a library technique is, in the plugin's folder: `techniques/ID/entry.json`, `README.md`, `code/KEY.py` giving `BLOCKS`,
`RESIDUALS` or `DRAFTERS`, mounted by the plugin's manifest as its own source (`"sources": {"core":
"../model-template", "KEY": "techniques/ID/code"}`). The core mounts those sources beside its own (`blocks.library()`,
`own_sources()`), so the layout names them as it names the library's, and a name a library technique gives already
is refused. Its code imports the core's code through the core it extends (`from ..core.template.blocks import
_tensor`, `from ..core.attention.attention import Attention`), and `crit.models.mounted(KEY, plugin=FOLDER)` imports
it for a test.

The plugin's module-level `resolve()` (compose's `resolve`) is the model before its weights (code/shape.py's
`Shape`: layer kinds, residual, draft layer, the decoder's prefix and the KV pools, each pool's layers, heads,
widths, positions and page type), over the checkpoint's headers alone, its pools priced by the kv_cache plugin's
`position_bytes`: `crit plugins resolve` prints its `kv_bytes_per_token` in seconds. The load is the same `Shape` and
makes exactly the pools it lists, and Core refuses a load whose facts are not what its plugins resolved.
A block's contract:

- **A mixer block** has `pool` (the key of the pool its layer's state lives in: `"kv"`, `("kv", window)`, `"states"`, or
  a pool it declares, with `keeps_kv = False` where its layers keep no KV in the model's pools), `forward(h, ctx)` and,
  where a draft layer may run it, `write(h, ctx)` (its rows' state written, nothing read).
- **An FFN block** has `forward(h, ctx)`; **a `before` block** `forward(residual, ctx)`, which returns the residual with
  its rows added.
- **`ctx` is the step**: its batch, positions, row groups, the slots each pool reserved, the tokens' ids and, for a
  block that sets `token_window`, each token's window of ids (`ctx.windows`).
- **State of its own** is a class method, `pools(model, spec, layers)` giving `[{key, kind: "keys" | "window", layers,
  ...}]`, and a lookup table `tables(model, prefix, spec)`: the model plans their bytes, makes the pools and follows
  them through steps, rounds and the prompt cache.
- **Exact rows** hold for the new block when every matmul goes through `ctx.mm`, every norm and product through the
  norms slot, every attention and recurrence through their slots, and a row sum of its own runs in one fixed order
  (`blocks.row_sum`).
- **Launches**: a block only calls the slots' functions, and Core's step program joins the calls that can share a launch
  ([the step program](../../../docs/PLUGINS.md#the-step-program)). Arithmetic of the block's own ends what the calls
  before it can be joined with, so it uses the slots' functions where they have it (`norms.gated_add` for a sum of two
  rows), and `ctx.compute(fn, *rows)` for code that takes tensors only.

Test the plugin as the finished ones' tests do: a small random checkpoint of the architecture with every part the real
one ships, scored and decoded against its reference implementation, batched against alone. `crit models tiny MODEL --out
TINY` makes such a checkpoint from the reference's own modeling code, and `crit models diff --model TINY --plugin
ENGINE/plugins/my-model` scores it through the plugin's engine and the reference. Once it passes, `crit models cache add
ENGINE/plugins/my-model` keeps the plugin, so the next engine for the architecture takes it with `crit plugins add
my-model` ([keeping a plugin](../../cache/README.md#keeping-a-plugin-a-run-built)).

## GGUF checkpoints

A GGUF file (or a split set, or a folder holding one) is read as a safetensors checkpoint is: Core derives its
config.json from its metadata (or reads the base model's beside it), and `code/gguf.py` gives the blocks its tensors
under the Hugging Face names they read. The reader knows GGUF's common convention alone: the parts every converter names
alike (`blk.N.attn_q`, `blk.N.ffn_norm`, `token_embd`, `output`), a routed layer's experts as `ffn_{gate,up,down}_exps`
stacks (or one `ffn_gate_up_exps`), and a set of generic steps. What each architecture's converter did is data in the
plugin's layout: `gguf` maps each general.architecture to an entry of

- `parts`: {GGUF part: name under the layer}, over the convention's;
- `outside`: {GGUF tensor: name}; `{key}` in a name is the one layer the config key lists;
- `draft`: the draft block's own parts. The first draft (nextn) block after the text layers is read as the layout's
  draft layer where the entry names its parts;
- `experts`, `constants`: the routed experts' prefix, and integer arrays a converter moves to metadata;
- `transforms`: the converter's steps with every parameter they take, undone exactly:

| Transform | Undoes |
| --- | --- |
| `zero-centred`, `negated-exp` | Norms stored 1 + w, values stored -exp(w), in FP32 |
| `squeezed` | A unit axis dropped |
| `permuted-rotary`, `tiled-heads` | Query and key rows interleaved per head, heads tiled where the Hugging Face layout groups them: moved back as whole rows, or as whole blocks of the stored format, so a quantized matrix is never decoded for it |
| `joined-rows`, `joined-columns`, `split-rows` | Tensors the converter wrote as one, or one written as several parts |
| `split-heads` | A matrix split by heads into a key part (each head's rows transposed) and a value part: joined back and decoded, as latent attention reads it. `heads`, `rows` (the key rows a head) and `values` (its value rows) are checked where given |

A tensor that maps to no name is refused at load, so a converter's new part fails there and not as a wrong answer.

Quantized matrices load as stored (`gguf:<TYPE>`, for
[gguf-projections](../../../inference/techniques/projections/gguf-projections/README.md)). Routed experts reach an
experts plugin that takes them as stored (`experts:gguf`: expert-offload) as each expert's rows of the file's stacks,
and any other as their values in BF16. Tables stored in a block format are read through an embeddings plugin that
decodes rows on lookup (`embeddings:gguf`: lookup-table-rows). Everything else is decoded on the host by Core's
decoders.

`tests/test_gguf.py` reads every tensor of each architecture a layout reads back from a file written as the converter
writes it, and GGUF copies of the model plugins' test checkpoints are served as whole engines against transformers.

## The transformers fallback

A block crit has no technique for can run through the checkpoint's own transformers module inside the engine: the core's
block `transformers` (code/fallback.py), named in a layout like any block (`"ffn": {"block": "transformers"}`, or
`{"block": "auto", "routed": "transformers"}` for the routed layers alone; spec `module` names the decoder layer's
module, default `mlp`). It builds the module from the checkpoint's config, gives it the checkpoint's tensors under the
block's prefix in 16 bits on the engine's device, and computes what the reference computes: eager PyTorch, slow,
correct, a starting point to replace block by block. Each block checks its parity at load (seeded probe rows against the
module's FP64 copy, refused past 16-bit rounding, naming the layer).

It serves stateless blocks whose tensors the checkpoint stores as the module declares them. An MoE layer whose experts
transformers fuses and the checkpoint keeps per expert is refused by name, and stateful mixers have no adapter to Core's
pools. An engine that asks a phase above `repeatable` calls the module a row at a time, as each row is decoded (decode
`row-exact`, prompt `exact`); in `relaxed` one call runs over the step's rows (`repeatable`).

## Not covered

- **Experts:** MXFP8 experts load as their BF16 values, twice their bytes, where the experts plugin does not take them
  as stored (`experts:mxfp8`: grouped-experts and expert-offload do). Layers whose experts are stored in several formats
  need an experts plugin that holds each in its own (grouped-experts, or expert-offload's `experts:mixed`). Experts stored in other names than
  `experts.N.{gate,up,down}_proj` or the fused `gate_up_proj` / `down_proj`.
- **Images:** inkling2-loop-model serves text alone, and the images of a model that decodes canvases are not read. A
  canvas model's replies take no constraint and no drafter.
- **Attention:** an indexer that scores every position's own key with weighted heads (`indexed-attention` is the
  block-pooled form); latent attention's per-head maps in a quantized format or on a kernel; captured prompt chunks for
  a block-sparse indexed attention without crit's kernel sparse-indexer (its chunks run eager).
- **Families:** a draft layer for deepseek-v3-model; Gemma 4's smaller variants (gemma4-model's layout refuses a config
  that has them).
- **Formats:** FP8 in blocks other than MXFP8's.
- **GGUF:** a draft layer shipped in a file of its own; a lone gemma4 or deepseek2 file without its base model's
  config.json; a Gemma 4 file whose converter trimmed the token rows past the tokenizer's vocabulary; a gated delta net
  whose value heads the converter tiled in a format whose blocks are wider than a head.

## Validation

The harness a model plugin's tests run on is [crit_models.testing](../python/crit_models/testing/__init__.py)
(`Engines`, `Layout`): a class names the plugin's folder and a small random checkpoint and gets every check below,
for a finished plugin and for one an engine is building alike.

```python
# ENGINE/plugins/my-model/tests/test_device.py
from pathlib import Path
from crit_models import testing as t

class MyModelTests(t.Layout):
    plugin = Path(__file__).resolve().parents[1]

    @classmethod
    def checkpoint(cls, root):
        config = t.transformers.MyConfig(vocab_size=256, hidden_size=128, num_hidden_layers=2)
        return cls.save(t.transformers.MyForCausalLM(config), root)
```

A small random model hides most
selection bugs, so the harness sharpens what a test must depend on: the output head always (a greedy choice no
rounding flips), `sharp_routes` for routed experts (a near-tie route no rounding flips) and `sharp_attention` for a
model that limits what a token attends (an indexer's blocks, a window). Without `sharp_attention` such a model
attends every position almost alike, and its scores follow the reference whatever the limit picks: an indexer that
took its lowest-scoring blocks passed every check here until the class set it.

`tests/test_plugin.py` (host): the layout of every model plugin that extends the core checks; the manifest's options
are compose()'s defaults; spans are the longest within the budget and the room,
and the fastest where a step's fixed part passes the budget; row groups; matrices read as stored (MXFP8, NVFP4 with
compressed scales decoded). Each finished model plugin's `tests/test_device.py` (transformers, Core's step library;
CUDA, or the CPU where there is none): a whole engine through Core's loader against transformers' log-probabilities
and greedy choices, requests
together as alone, seeded sampled requests repeatable and batched as alone, and on a GPU spans timed at load and
16-token spans scoring as whole chunks. crit's `tests/test_model_template.py` varies those classes over the library
plugins a model plugin's own tests do not use: expert-offload in the experts slot in its
device, host-memory and file tiers (rounds counting each request's expert reads and hits), captured prompt chunks
decoding as eager ones, MTP drafting in captured rounds giving the plain greedy replies, DeepSeek V3's latent
attention and grouped sigmoid routing, and Qwen4Exp below and past its indexer's budget, its prompt in steps of other
sizes and with end tokens inside it.

qwen4-exp-model's draft layer has no reference to score it against (transformers ignores `mtp.*` for this
architecture). A test gives the layer weights whose drafts are known instead, and on Qwen3.8-Flash-Next 81% of a greedy
reply's drafts are accepted at width 3, 58% sampled at temperature 0.7. Judge another checkpoint by its acceptance (the
request facts' `accepted` beside `drafted`). An indexer's cut between blocks that score exactly alike keeps the lower
blocks; a reference that breaks such ties another way reads other blocks there.
