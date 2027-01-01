# Building engines

The engineering details behind [AGENTS.md](../AGENTS.md): what a request, a captured case, a package and a
measurement must look like, and how to read what Eval reports. AGENTS.md says what to build and how to judge it;
`crit run ... next` says which step comes next; [Run records](RUN_RECORDS.md) defines every command and payload.
Commands below omit crit run's global options (`--project CRIT_ROOT --root RUN_ROOT --id RUN_ID`, before the action).

A release starts only from a crit commit where the checkpoint manifest test (`tests/test_checkpoint_manifests.py`)
and the release-time stress test (`python tests/stress.py`) pass ([real checkpoints](CONTRIBUTING.md#real-checkpoints)).
An engine build starts with the run's own preflight (`crit run ... preflight`, [below](#preflight)): the library at
its defaults on the run's checkpoint, sized from the run, so a toolkit bug its geometry exposes is one the build sees
in minutes instead of spending candidates finding it.

## Setup

Once per machine, in this order. Each step says how to check it.

1. **Python 3.11 or newer,** in a virtual environment of its own:

   ```sh
   python -m venv .venv
   . .venv/bin/activate          # Windows: .venv\Scripts\activate
   ```

2. **PyTorch for the GPU.** crit does not install it, since the right build depends on the machine. Take the command
   from [PyTorch's selector](https://pytorch.org/get-started/locally/): stable, your system, Pip, and the newest CUDA
   version your driver supports. On Windows the plain `pip install torch` gives a build without CUDA, so there the
   command needs the selector's `--index-url https://download.pytorch.org/whl/cuNNN`. The selector's page lists the
   Python versions PyTorch supports. Check that it sees the GPU:

   ```sh
   python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
   ```

   The last word must be `True`. The kernels written in Triton also need the `triton` package: PyTorch's Linux wheels
   bring it, and on native Windows it is `triton-windows` (`python -m pip install triton-windows`), at the version of
   the `triton` that PyTorch release asks for.
3. **The compilers.** CMake 3.28 or newer and a C++20 compiler (GCC, Clang, or MSVC from Visual Studio's C++ Build
   Tools) for Core, and the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads), whose `nvcc` builds the kernels
   and whose cuBLASLt `crit eval probe` measures. Take the toolkit of the CUDA version PyTorch was built for. On
   Windows, work in a shell with the MSVC developer environment. Check with `cmake --version` and `nvcc --version`.
4. **crit,** from a checkout's root, or the released wheel with `python -m pip install crit`:

   ```sh
   python -m pip install -e inference/core/python -e models/core/python -e .
   ```

   crit Eval comes with it. Its quality reference also needs transformers: add `".[reference]"` from a checkout, or
   `"crit[reference]"`.
5. **Core's runtime,** which every engine runs on. It is built here once, and again after an update of crit:

   ```sh
   crit core build
   crit core where               # the library Core loads
   ```

6. **The machine's settings and limits.** Copy [settings.example.toml](../settings.example.toml) to `settings.toml` in the
   folder crit runs in (a checkout's root) and edit it. A crit installed with pip carries the file in its package's
   `library/guides` folder, which this prints:

   ```sh
   python -c "import crit; print(crit.__path__[0] + '/library/guides')"
   ```

   Then probe the GPU while nothing else uses it:

   ```sh
   crit eval probe --out device.json
   ```

For an engine you already have, steps 1 and 4 are enough to read the library and to measure the engine's speed. The
probe of step 6, which also needs the CUDA toolkit, adds the GPU's limits to the scores
([improving an engine](IMPROVING_ENGINES.md)).

## 1. The request

Before a run, `crit fit MODEL [--device PROBE]` says what the checkpoint can reach on the device at all: crit Eval's
limit model on the library engine's sizing, the same placement and max context `create` and `recon` use, with the decode
ceiling of one plain pass in each expert source, and the prefill and TTFT floors at a few prompt lengths (`--prompt`).
Every number is a bound, never a forecast; the off-device expert sources are priced at even routing, the pessimistic
case, which an engine whose cache hits more often passes. MODEL is a checkpoint folder, a GGUF file or a Hugging Face
repository (`OWNER/NAME[@REVISION]`), of which crit reads only the config and the safetensors headers (range reads,
cached in `CRIT_CACHE_HOME`'s `headers/` as sparse files); a crit-hub checkout beside crit (or `--hub`) adds the cards
of that checkpoint with what they measured. `--json` prints the report.

Probe the device (`crit eval probe --out device.json`, or `device` in `settings.toml`) and `create` sizes the
context as Eval's [max context](https://github.com/crit-labs/crit-eval/blob/main/docs/CONTEXT.md): the context the
user wants (`context_tokens`, default 200,000) capped by the model's positions and the KV cache that fits, frozen as
`kv_tokens` with why it is that size in `hardware_constraints.context`. Free-memory headroom comes from
`settings.toml` (copy `settings.example.toml`); a value in the request replaces the machine's setting, so add one only
when the user asks.

```json
{
  "model_path": "ABSOLUTE_LOCAL_MODEL_PATH",
  "correctness_criteria": "REPLACE_WITH_FIXED_CRITERIA",
  "device": "ABSOLUTE_PATH_TO_DEVICE_JSON",
  "candidate_budget": 3,
  "workload": {
    "prompt_tokens": 512, "output_tokens": 128, "concurrency": 1,
    "repetitions": 3, "warmup_runs": 1, "mode": "resident"
  },
  "targets": {}
}
```

```text
crit run --project CRIT_ROOT --root RUN_ROOT create --record request.json [--from-engine ENGINE_DIR | --onto ENGINE]
```

These values are a template, not acceptance criteria; `cases` holds several workloads. `model_path` is the model as
the user has it: a Hugging Face model folder, or a GGUF file whose config, tokenizer and chat template crit derives
from its metadata ([GGUF models](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#gguf-models)). There
is no time budget, only a 30-day safety window. Provider credentials and spend caps are configured separately.

An engine built outside a run (a proof of a model's plugins over the library, say) is measured and served only as a
run's candidate. Create a run with `candidate_budget` 1, so its first candidate takes the full Eval, finish recon.md
(say under Decisions how and where the source was built), record a first plan with no levers (it imports a baseline
as is), and create the candidate from the package's `plugins/` folder.

### Preflight

Right after `create`, `next` names `preflight` (until the run has a report for this crit and checkpoint):

```text
crit run ... preflight [--budget-minutes 15]
```

It cuts the checkpoint, packages a candidate of the library's plugins at their defaults for it, serves it in one load
per quality mode as `serve --check` does and runs the scenarios its facts make meaningful (the run's context, a 32k
prompt, a reopen at a lower context, the engine's lanes at once, a cancel inside a prefill, a prompt-cache follow-up
past the sliding window's ring, drafting where there is a draft layer or a companion drafter, a memory pressure where
routed experts live partly off the device), every size from the run, in about 15 minutes. The report is
`preflight/KEY/preflight.md` in the run folder ([preflight](RUN_RECORDS.md#preflight)). Read its failed scenarios
before recon.md's plans: each is the library at its defaults failing on this checkpoint, so either the first
candidate's plan works around it (another plugin, an option) or the build reports it as a crit bug. It is not a
gate: the build goes on either way, and Eval and `serve --check` judge the candidates.

## 2. Recon and captured cases

`recon`'s `frozen` block (`sampling`, `chat_template`, `template_variables`, `stop_token_ids`, `stop_strings`) goes
into every candidate's configuration as `recon`; edit it, with the reason in `recon.md`, before the candidate it
should change. `template_variables` turn thinking off where the chat template can (`enable_thinking`, or a
`reasoning_effort` of `no_think`), as Eval renders its prompts. `--force` gathers again and keeps `recon.md`. `recon.json` also fingerprints the checkpoint
(architecture, weight layout, tokenizer, template); `recon --compare OTHER_MODEL` says what another checkpoint
changes for the engine (an equal fingerprint: weight values only). `recon --drafter PATH` records a companion
drafter's pass bytes. `recon --data EVAL_DATA`, once the data holds the reference's scores (`crit eval reference`, or
after the first Eval), records smoke's reference, which `serve --check`'s crit smoke judges `fluent` against
instead of an absolute perplexity ([crit smoke](../smoke/README.md#against-the-checkpoints-reference)).
`recon --copy-acceptance RECORDS` replays recorded replies (JSONL rows of `messages` or a rendered `prompt` with the
reply's `output` text, or `prompt_ids` with `output_ids`) through mtp-decode's copy drafts on the CPU and prints, for
a few `window`/`history_window` pairs and draft widths, the tokens a round would emit, the acceptance and a speed
estimate (`--column-cost`: what one more verified position adds to a decode step, measured on the engine); a
drafting plan can weigh copy drafts with it before a candidate builds them. Record the replies on prompts like the
served ones, never crit Eval's.

Each case's request is a JSON file under `captured/CASE/`, `{"messages": [...], "tools": [...],
"chat_template_kwargs": {...}}` (the last two optional), whose messages render to the workload's `prompt_tokens` as
the candidate renders them: `crit_core.text.load_model_text(MODEL_DIR, clock=None).encode_chat(messages,
tools=tools, add_generation_prompt=True, **chat_template_kwargs)` with recon's `template_variables` under the
request's own. A request that needs a template switch names it in its `chat_template_kwargs`. `capture --case
CASE_ID [--text FILE] --inputs inputs.json` writes one (a neutral passage, or the text given, cut and padded to the
exact count) and sets its manifest row; `resolve --record inputs.json` then freezes the model and input identities.

## 3. Build, check and compare

`build --candidate ID --record recipe.json [--drop GLOB]` copies the retained source to `work/builds/ID-ATTEMPT`, runs
the recipe's literal `build.command` there to the reservation's deadline (log `logs/build-ATTEMPT.log`), settles the
attempt and packages the folder: every file the build added or changed is bound as a dependency, and `--drop`
removes intermediates first. A recipe is its `build` only: Core's loader runs the package, so there is no launch
entry. An [external engine](RUN_RECORDS.md#external-engines) is the one exception: its configuration declares the
command that starts its own server, and `serve`, `eval`, `measure`, `ablate` and `kernels` start and stop it (whole
process tree) under each attempt. Build commands are literal arguments, without shell expansion. The package holds runnable files,
dependencies and notices; data the engine reads at start (a residency profile that fills a device expert cache)
belongs in it too, as part of the candidate's identity.

A build or check crit does not run itself is reserved before launch, supervised to the returned deadline (the whole
process tree) and settled with its logs and cleanup, failures included:

```text
reserve --candidate ID --operation build --seconds PROCESS_CAP
settle --reservation RESERVATION_PATH --record result.json
package --candidate ID --source PACKAGE_DIR --record recipe.json
check --candidate ID --record check.json
```

The library's plugins are meant to give a fast engine from candidate 1 with no model code at all for a checkpoint
a finished model plugin serves ([models/cache](../models/cache/README.md)), and a model plugin composed from the
[model techniques](../models/techniques/README.md) on the [models core](../models/core/model-template/README.md) for
another ([the model plugin](PLUGINS.md#the-model-plugin)): decode rounds captured through Core's round driver,
short prompt chunks through Core's prompt graphs, the drafter over the model's device draft head (a draft layer in
the checkpoint, or a companion drafter in a folder beside it that the plugin's layout reads), the family's own pieces
its plugin holds, and the KV pool,
attention, projections, recurrence and experts plugins each in its stored format with crit's kernel (built for the
GPU, tuned by `crit kernels sweep`) or its torch fallback. A mixture of experts larger than the device needs no engine
code for its experts: [expert-offload](../inference/techniques/experts/expert-offload/README.md) in the experts slot takes the same calls as
experts that fit (begin(), load(), open() after the model's pools, forward()) and decides by itself where the experts
live (device, host memory, a file), keeps those routed last in a device expert cache that takes every byte the device
has free past the run's VRAM headroom while the engine serves (the device keeps the headroom and a prompt step's
measured room, the cache gives and grows back: nothing for a build to size or tune), computes misses on the
CPU tier while the link copies them in beside the round, stages prompt chunks, and says what it decided and why.
With their `elastic` option the pools hold only what their open sequences use (attention-state's KV pages, the
recurrence plugin's states), and the expert cache the rest. `crit plugins offload --model M --device-file DEVICE --context TOKENS` gives the options from config.json
and the probe, and with `--trace` (the routes expert-offload's `record_routes` keeps) replays the cache's residency at
several sizes and copy budgets in seconds, and with `--profile` also with a pinned core of the profile's hottest
experts (expert-offload's `pinned`, for a host short of memory: those experts are held on the device alone and the
replay shows what the core costs in hits); expert-offload's `bench.py` times the plugin alone on the engine's store. A drafting model plugin
may let its rounds choose their draft width among several captured ones (`Rounds(widths=..., width_policy=...)`),
sizing every buffer for the widest, and verify only the columns each row drafts (`Rounds(packed=True)`,
model-template's `ragged_verify`: [ragged verify](PLUGINS.md#captured-rounds)), so rows that draft less, or not at
all, cost less in a batched round.

In `preserve`, Eval's honesty check holds every reply token's log-probability and its alternatives within 0.001
nats of the same reply scored as fixed text. The reply comes from decode rows and the score from prompt rows, so the
two paths must give a token the same bits, and a prompt path that sums in another order (a GEMM for long prompt calls
against a GEMV for decode rows, a prompt reader against the split-KV reader) misses it by thousandths to tenths of a
nat. The library keeps one arithmetic on both paths with three settings: the attention plugin's `prompt_reader:
decode`; attention-state's `fresh_mib: 0`, so a prompt chunk over FP8 or INT8 pages reads its own keys and values
from the pages; and prompt calls through the projections' decode kernel (quantized-projections' `prompt_gemm: tile`,
or `tile_rows` for the chunks up to it). An engine that asks `exact` prompt rows
(a `strict` run's candidates do, whatever the quality mode) gets the first and the third from the plugins' `auto` options
([plugins and exactness](PLUGINS.md#exactness)) and is refused while `fresh_mib` keeps fresh keys. Prefill then runs
at the decode kernels'
rate: on a 33B NVFP4 model on one RTX 5090, 385 tokens a second through the GEMV and 1,024 through the tile, against
about 2,150 on the prompt path. A `relaxed` engine's honesty bound is looser, so the prompt reader, fresh chunk keys
and pinned prompt GEMMs fit it.

| Check | What to retain |
| --- | --- |
| Baseline | Requests through Core admission, session, commit and retirement; exact source and package identities |
| Strategy | Measured bottleneck; alternatives with estimated ceilings; the plugin in each slot, the Inference code it starts from and the facts your engine supplies |
| Correctness | Separate arithmetic, functional and resource gates with fixed criteria; failures stay failed |
| Repeatability | Same output in a fresh process and after other requests, long ones included (Eval's request-history gate) |
| Performance | Matched inputs and protocol, warmups, every repetition, prefill, decode, request and load costs, physical memory; text-dependent settings such as draft width tuned on mixed cases |
| Coverage | Representative contexts and request shapes; operator tests alone don't qualify a model |

Measure cold and changing requests, not only warm repeats; charge initialization, transfers, synchronization and
refresh to the measurement they serve; keep polling out of timed paths; define aggregation first. One fast sample is
not a result. Choose implementations (kernel variants, library algorithms) from a table recorded in the candidate's
configuration, not by timing at load: near-ties resolve differently per process and can change outputs.

`measure` serves the packaged candidate through `crit serve` and records one benchmark per case from what a chat
client receives; a case of concurrency above 1 sends its requests at once and adds their aggregate throughput. It
comes after `check --from-eval`: a benchmark qualifies only on the checks recorded before it
([measured benchmarks](RUN_RECORDS.md#measured-benchmarks)). A `benchmark --record` payload remains for workloads
`measure` does not cover (cold mode).

### Speed levers

The library's options that change an engine's speed, each with its default and where it is described: a plugin's
option, set in `configuration.plugins.options`, which `crit run ... ablate --set PLUGIN.OPTION=VALUE` serves beside
the engine as built on the same cases ([ablation](PLUGINS.md#ablation)).

| Lever | Default | What it changes |
| --- | --- | --- |
| Draft width policy: the model plugin's `width_policy` (`auto`, `fixed`, `step`, `rate`, `load`) over `widths` | `auto`: `load` over 0 and `width` where the experts are off the device, `fixed` at `width` elsewhere | How each round picks its draft width among the captured ones: never, a step after each round, by acceptance and the rounds' measured times, or per stream, context and load ([captured rounds](PLUGINS.md#captured-rounds)) |
| Sampled drafting's draw: token-sampling's `draw` (`inverse`, `race`) | `inverse` | Under `race` every sampled draw is an exponential race keyed by position and token, so a drafter racing its own law keeps the target's token exactly when both races share a winner ([token-sampling](../inference/techniques/sampling/token-sampling/README.md)) |
| A published hidden-state drafter: the model plugin's `draft_folder` | none | Drafts from a drafter in a published format Core's reader describes (EAGLE-3, DFlash, DFlash 2, DSpark, DSpine, a SoloSpec adapter) in that folder, whatever the layout's own draft is ([hidden-state-drafters](../inference/techniques/speculation/hidden-state-drafters/README.md), [model-template](../models/core/model-template/README.md)) |
| KV page type: the model plugin's `kv` (`int8` and `nvfp4` among them) | `auto` | `int8`: `fp8:row`'s bytes with about a quarter of its rounding error on keys and values without outliers, for a model whose drift comes from its KV pages. `nvfp4`, quality mode `speed` only: a long-context option, every attention read changing more than `fp8:row`'s ([attention-state](../inference/techniques/attention/attention-state/README.md)) |
| Prompt cache tiers: `prompt_cache_host_share`, `prompt_cache_disk`, `prompt_cache_disk_gib` | host share 0.1, no disk | A kept sequence evicted from the device restores from pinned host memory, or from a disk folder that outlives a restart, where that costs less than prefilling; the facts' `prompt_tiers` say whether they are on ([model-template](../models/core/model-template/README.md)) |
| Routes kept: expert-offload's `keep_routes` | 0 (all) | Each token's first N routes alone: fewer expert rows and misses for a changed model, which Eval's drift budget judges ([a changed model](../inference/techniques/experts/expert-offload/README.md#keep_routes-a-changed-model)) |
| Who serves a miss: expert-offload's `misses` (`auto`, `cpu`, `link`) | `auto` | The CPU tier or the link for decode misses; `auto` takes the CPU tier only where a timed miss there needs under four fifths of the link's time ([how it decides](../inference/techniques/experts/expert-offload/README.md#how-misses-auto-decides)) |
| Cache residency: expert-offload's `policy` (`recent`, `ranked`) | `recent` | What the device expert cache holds beside the CPU tier: the experts routed last, or decayed route counts ranked every `swap_period` rounds ([expert-offload](../inference/techniques/experts/expert-offload/README.md#the-cache)) |
| Copy budget: expert-offload's `swaps` | 512 | The most misses a round copies into the cache over the link ([expert-offload tuning](../inference/techniques/experts/expert-offload/README.md#tuning)) |
| Captured prompt chunks: the model plugin's `prompt_buckets` | `auto` | Prompt chunks of these token counts run as captured graphs (`auto`: Core's sizes up to the prompt span, where the engine asks its prompt rows no more than `repeatable`, none elsewhere), so a chunk's launches cost one replay: first tokens sooner, most where prompts are short or chunks small ([model-template](../models/core/model-template/README.md)) |
| Exact prompt rows of a recurrence: `exact_rows` (sequential-recurrence, recurrent-state-recovery) | -1 | -1: a prefix's rows equal the whole prompt's, however prompts are chunked: every prompt row through the tensor-core kernel (`prefill: tensor_pairs` over BF16 rows), whose bits for a token follow only the tokens before it and its 32-token chunk, or through the exact scan where that kernel does not run. A count: prompt rows up to it run the exact column scan, longer ones the chunked kernel (another summation order) ([recurrent-state-recovery](../inference/techniques/recurrence/recurrent-state-recovery/README.md)) |
| Sparse attention's decode partitions: `sparse_partitions` (softmax-attention, partitioned-attention) | 0 (the prompt rows' count) | How many partitions a decode or verify row's listed KV blocks split into: more fill more of the GPU for a round's few rows, and round decode rows apart from prompt rows (exactness `relaxed`) ([partitioned-attention](../inference/techniques/attention/partitioned-attention/README.md)) |
| Prompt attention's arithmetic: `prompt_precision` (softmax-attention, partitioned-attention) | `16-bit` | Quality mode `speed` only. Prompt chunks read the cached context in low precision; over FP8 KV pages `fp8-fp8` multiplies the stored codes as they are, the fast one on long prompts, and `fp8x1-fp8` takes a third fewer products with coarser queries ([attention-state](../inference/techniques/attention/attention-state/README.md#low-precision-prompt-chunks)) |
| Places a prompt keeps its recurrent states: the model plugin's `prompt_marks` | 4 | Where a later prompt can resume in a model with recurrent states, so another question about a long document prefills little more than the question; each place takes a sequence's states ([model-template](../models/core/model-template/README.md)) |
| Prompt GEMM: quantized-projections' `prompt_gemm` | `auto` | Which GEMM prompt rows go through (a provider's, fixed or pinned tiles, crit's tile, native); `auto` takes the fastest that keeps the level the configuration asks of prompt rows ([quantized-projections](../inference/techniques/projections/quantized-projections/README.md)) |
| Pairs: quantized-projections' `activations: nvfp4_pair`, `fp8_activations: fp8_pair` | off | Each activation row as the sum of two quantized rows on the sm_120 family's fast tensor cores: nearly 16-bit precision, the same bits in prompts and decode, and faster prompts than 16-bit rows give an engine with exact prompt rows ([quantized-projections](../inference/techniques/projections/quantized-projections/README.md)) |
| Decode activations per format: quantized-projections' `decode_formats` | none | Per stored format, whether decode rows keep the prompt rows' activations or 16-bit ones (`nvfp4=prompt,fp8=bf16`): a cheaper decode product, priced by Eval's drift budget ([quantized-projections](../inference/techniques/projections/quantized-projections/README.md)) |
| Prompt activations of weight-only experts: `prompt_arithmetic: fp4-row` (grouped-experts, expert-offload) | `auto`: 16-bit activations | NVFP4 experts the checkpoint stores without input scales (recon lists them) read prompts about 1.6 times as fast on 4-bit activations at each route's own scale. Nothing calibrated them for those, so quality decides ([grouped-experts](../inference/techniques/experts/grouped-experts/README.md)) |
| Draft-only weights: the model plugin's `mtp_encode` and `draft_head` | `auto`, `shared` | A draft layer's matrices and the draft steps' head re-encoded (`fp8`, `nvfp4`) for the drafts alone: the stored target verifies every draft, so the encoding moves acceptance and the draft's time, never the tokens. Measure it with widths, on tokens a round and the draft's own time ([model-template](../models/core/model-template/README.md)) |
| Routed experts' encoding: the model plugin's `experts_encode` (`stored`, `nvfp4`, `fp8`) | `stored` | A checkpoint's 16-bit routed experts re-encoded to NVFP4 or FP8 rows as they load, transformed target weights (weights policy `transformable`): about a quarter (NVFP4) or half (FP8) of the bytes, so a mixture whose BF16 experts would go to expert-offload's host tier fits on the device and every expert read is a device read; the experts' error is Eval's drift budget's ([model-template](../models/core/model-template/README.md)) |
| Prompt span: the model plugin's `prefill_chunk` | Core's (-1) | The most tokens a prompt step takes: Core takes the longest of 512 to 4,096 whose step the load's three timed steps predict short enough for a cancel and small enough for the device, or, with the experts in host memory, the longest that computes a timed pass at least a tenth faster; a value pins it; the step arena holds a full chunk at the bytes a row the load's calibration measured ([model-template](../models/core/model-template/README.md), [step settings](PLUGINS.md#step-settings-core-decides-the-model-plugin-states-its-limits)) |
| Fused calls: quantized-projections' `fusion` (`auto`, `off`) | `auto` | Decode projections do the step that follows them in their own launch: streams' mix gates (`silu_gates`) and a sum over streams (`stream_sum`) on mma-rows' tiles and the FP8 dot GEMV, a gated activation (`act_mul`) or a gated delta layer's decay and beta (`softplus_decay`) on the dot GEMV. Fewer launches a round, the same bits; `off` measures what it is worth ([fused calls](PLUGINS.md#fused-calls)). The kernels launch as programmatic dependents either way |
| Planned activations: the model plugin's `activations_mib` | Core's | The device memory the load plans for a step's temporaries before Core measures any step; it does not size the step arena, which the measured steps do ([model-template](../models/core/model-template/README.md)) |

### Serve concurrent requests

Every engine serves several requests at once; one request at a time is a batch of one. With
[mixed batches](../inference/core/src/runtime/README.md#mixed-token-work-batches) (`max_batch_tokens`) one step runs every
scheduled request's decode rows and prompt chunks and reads each weight once. Core supplies what every batched engine
needs:

| Need | Core |
| --- | --- |
| A step's row layout and logits rows; a scheduled row's rows | [Batched steps](../inference/core/python/crit_core/batch.md): `StepLayout`, `step_item` |
| Admission that keeps every admitted request able to finish | `PageReservations` |
| Batched rows that keep their serial bits | The [batch invariance rules](../inference/core/python/crit_core/batch.md#batch-invariance) |
| KV pages, copy-on-write forks, round slots | The [attention-state](../inference/techniques/attention/attention-state/README.md#on-the-device) plugin's paged pool |
| Serving | Core's loader runs the model plugin on its [step engine](../inference/core/src/runtime/README.md#step-engines); crit serve serves it as `chat-concurrent-v1` |

A request's tokens must not depend on the requests sharing its steps: every kernel on the step path follows the
invariance rules. Measure concurrency as a workload of its own (a case with `workload.concurrency` N) and through
Eval's [concurrency](https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md#concurrency) part, which
crit serve's `max_concurrent_requests` turns on.

### Run the common Eval suite

`crit run ... eval --candidate ID --data EVAL_DATA_DIR` serves the packaged candidate through `crit serve` and runs
every Eval part over the chat API, quality through the engine's score call against the model's scores of the same
texts (`crit eval reference` stores them in the data once). It applies the run's quality terms and `kv_tokens`,
retains the result as `candidates/ID/eval/ATTEMPT.json`, writes the plan's [outcome](RUN_RECORDS.md#outcome) and
prints the priorities the result gives and each KPI's fraction of its limit with its largest gaps: a low fraction is
the next plan's room, not a result. The model plugin declares `token_logprobs` with 20 alternatives, `scoring`,
`query_scoring` and `replay`, which Core's loader requires.

How far an Eval goes has one controller, the candidate's rung: crit passes it to Eval as a cap (none, stage 1,
stage 2, or certified), and within that cap Eval chooses the
[stages](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#stages) whose requests fit its 45-minute
budget at the candidate's measured rates. Stage 1: each speed case once, short quality texts, the request history,
the memory the required context needs. Stage 2 adds repetitions, follow-up turns, the long quality text and the
long-context curve's first point. Stage 3 the sampled suite, the speculative match and the follow-up turns again. Only the
certified Eval serves the required context itself and reopens the engine at a lower context, which the capacity and
lower-context gates need.

Eval measures each speed case at steady state (crit-eval's `speed.steady_state`), so an engine that adapts to what
it serves, such as an expert cache, needs no freezing. Eval journals every request beside the result; an attempt that
stops goes on with `--resume` in a new attempt, answering the measured requests from the journal. A fix to the
candidate is a new package and a new Eval, not a resume. `crit eval journal FILE` says how far an attempt got.

Where recon's placement keeps weights off the device, Eval prices them at host memory's tier
([memory tiers](https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md#memory-tiers)), routed experts
at the hit rate the engine reports (`expert_reads` and `expert_hits` in its decode telemetry, or the expert cache's
reads and hits in `telemetry()`), the KV at `kv_bytes_per_token`. The engine's facts declare `host_bytes_per_pass`
(`{"link", "cpu"}`) where its own path differs from the faster of the link and the CPU.

Read the reports beyond the KPIs ([Measurements](https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md#limits)):

- **Prefill by term:** `crit eval status RESULT --kernels kernels.json` puts each prefill term (matmul per weight
  format, attention, recurrence, other kernels, the host's share of the first token) next to its floor, and splits
  a speculative round into its verify pass and draft steps.
- **Prefill ceilings by activation format:** declare the engine's `prompt_activations` (the model plugin's info);
  status prices the ceilings at BF16, FP16 accumulation, FP8 and the stored format, says which the quality evidence
  rules out and names the fastest shown passing as the reachable limit.
- **Quality during development:** `crit eval run --package P --only quality` scores in process (development
  evidence, never the gate; pass the run's `--quality-mode`). `--attribute-drift` gives each matrix group's share of
  the budget from the engine's `exact_variants`, with its spread over positions (`budget_spread`).
- **Time to first token by part**, the sampled cases' **standard errors** (`--adaptive-sampled` repeats a noisy
  case), acceptance beyond the built draft width (`wider_draft`) and the **device memory** left free at the required
  context.
- **The draft step's share of a round:** when a round costs about the same at every draft width, the draft steps
  dominate it; the draft head is then the lever (`draft-vocabulary-subset`, after its README's caution on held-out
  languages, and `draft-trees`). Declare `draft_bytes_per_step` so Eval prices the round with its draft steps, and
  `drafts_per_pass` where one pass yields several drafts (a block drafter).

Hardware telemetry stays in process, through Core's [eval-v1 adapter](https://github.com/crit-labs/crit-eval/blob/main/docs/ADAPTER.md)
over the package (`--package DIR`): `crit eval pin --package` for tokens per round and acceptance on the pinned
continuation, `crit eval ab --package` to confirm small differences, `crit eval kernels --package` to start kernel
work (its decode line gives the launches a round and how many are torch's own operations: the
[one launch a block](CONTRIBUTION_CRITERIA.md#one-launch-a-block) target); pass `--context KV_TOKENS` to each. Class the engine's kernels in its model plugin's info `kernel_work`
(`{"match": NAME_PART, "term": matmul|attention|recurrent|other|draft, "format": nvfp4|fp8|bf16}`, or `crit eval
kernels --work RULES`) and keep draft kernels named `draft`, so status joins each term to its floor. Trace every case
the prefill score takes. Under WSL a profiler may record no kernels of CUDA graph replays or of `cuLaunchKernelEx`
launches (crit's CUDA kernels may be): time such work with CUDA events around the call and a spin kernel
(`torch.cuda._sleep`) before it, so the span holds no host gaps.

Eval results are evidence, not run records; they reach the run's checks only through `check --from-eval`
([Eval evidence](RUN_RECORDS.md#eval-evidence)).

## 4. Seal and deliver

A candidate measured by `measure` or a completed `eval` seals `completed`; `built` is a servable engine without
measurements; a failure seals with its failure lifecycle. Sealing needs settled attempts and closes the candidate for
good. A failed gate does not prevent serving, but prevents qualification. Once sealed, verify A → B → A switching with
`crit serve`.

```text
stop --record stop.json
resume --candidates N
crit serve --workspace RUN_ROOT --run RUN_ID --candidate CANDIDATE_ID --project CRIT_ROOT --write-launchers
```

`stop` records the reason, the critique and each goal's headroom ([stop](RUN_RECORDS.md#stop)); `resume` adds
candidates and keeps prior attempts, criteria and sealed results ([recovery](RUN_RECORDS.md#recovery-and-resume)).

### Where an engine's own piece goes once it works

A sealed engine is not where the next build looks. A piece the engine wrote that any model can use is proposed to
crit's shared code ([what belongs in crit](CONTRIBUTION_CRITERIA.md)). A piece only this model's family uses (its
tool-call syntax, a drafter published beside its checkpoints, a technique only its layout composes) is proposed to
the family's finished model plugin ([a family's own pieces](../models/cache/README.md#a-familys-own-pieces)): name it
in `summary.md`'s toolkit feedback with where it lies in the engine and the tests that hold it (tiny random
checkpoints of the family in two checkpoint layouts against the official implementation). Once it is promoted there,
`crit run ... recon` lists it for the family's next build, and the library's layout uses it where the checkpoint calls
for it.
