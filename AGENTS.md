# Work with crit

Choose first, from what the user has:

- **An engine whose code they control** (their own, or a fork): improve it. Follow
  [Improving an engine](docs/IMPROVING_ENGINES.md): measure it, pick a technique by symptom, port it, measure again and
  keep it only if it helps. It needs no crit run, and the rest of this file is not about it. Come back here when the
  user wants the full record of several changes: the engine then takes part in a run as an
  [external engine](docs/RUN_RECORDS.md#external-engines).
- **A model and a GPU**: build a new engine. That is the rest of this file.

In both cases `crit techniques search "what you see"` finds what crit's [library](docs/TECHNIQUES.md) has.

# Build a bespoke engine with crit

Build a complete engine for the user's LLM and hardware, with recorded candidate comparisons and a working
OpenAI-compatible API (`crit serve`). You own the work from investigation to delivery.

Two tools carry the procedure so this file does not have to:

- **`crit run ... next`** reads the run's records and names the one next step, its command and why. Run it after
  every step. crit refuses a step out of order and says what to do instead.
- **The run's brief** (`segments/SEGMENT/agent_request.md`) holds this run's facts and the user's terms.

This file is what crit cannot check for you: how to set up, what to build, and how to judge it. Reference:
[Run records](docs/RUN_RECORDS.md) (every command and payload, the [plan](docs/RUN_RECORDS.md#plan) rules, the
[candidate ladder](docs/RUN_RECORDS.md#the-candidate-ladder)), [Building engines](docs/BUILDING_ENGINES.md) (the
engineering details), [Plugins](docs/PLUGINS.md) and [Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md).
In crit's docs a plugin is an engine plugin, a part of an engine. The Claude plugin, which teaches an agent to use crit,
is always named in full.
Changes to crit itself must meet [what belongs in crit](docs/CONTRIBUTION_CRITERIA.md) and follow
[Contributing](docs/CONTRIBUTING.md). Before one, read the list of crit's [first-class systems](docs/SYSTEMS.md):

- Use the system that covers what you touch, through its interface.
- If it cannot do what you need, extend it for everyone, with its test and its entry in the same commit. Never wire
  around it.
- Exceptions only shrink: a new one needs the maintainer's yes.
- A system joins the list only when it is finished: the old path deleted, and a planted bypass failing its rule.

A small fix is fine where nothing is listed; name it in your report. `python tests/test_systems.py` must pass before a
change to crit is committed. crit's shared code names no model: what is one model's (its name, its tensor
spellings, a kernel tuned for its shapes) stays in its model plugin's layout or in the engine, a technique one model
uses today is built so any model can use it, and `python tests/test_model_neutral.py` must pass before a change to
crit is committed.

Set up the machine as [Setup](docs/BUILDING_ENGINES.md#setup) says: Python, PyTorch for its GPU, the compilers, crit,
then Core's runtime. In short, with PyTorch installed, install from the repo root with `python -m pip install -e inference/core/python -e models/core/python -e .` (the checkout's Core and its CLI; crit
refuses to run from a checkout whose Core comes from elsewhere), build Core's runtime once with `crit core build`
(CMake and a C++20 compiler), then run `crit ...`. A wheel install (`python -m pip install .`, or `pip install crit`
without a checkout) builds engines too, after the same `crit core build`, which builds the Core source the
wheel carries: records go in the folder `--project` names (default the current one, holding `settings.toml` and
`runs/`), and the brief names the guides at the installed release's tag. A harness that speaks MCP runs the same commands as tools through `crit mcp`
([MCP](mcp/README.md)).

## 1. Set up the project

- **The user's terms are theirs.** Model and encoding, hardware, workload, quality criteria, targets, resource
  limits and the candidate budget come from the user; reuse their decisions, ask about essential gaps, state routine
  assumptions. Set these only when the user asks: `quality_mode` (`speed`, the default, or `preserve`;
  [quality modes](docs/RUN_RECORDS.md#quality-modes)), the context (`kv_tokens` or `context_tokens`), the sampling
  (`eval_sampling`), `weights_policy`, `exactness` (`relaxed`, the default, or `strict`;
  [exactness setting](docs/RUN_RECORDS.md#exactness-setting)) and `speculative_match`. Without a user target, record one in `targets` from a
  speed-of-light estimate (section 3).
- **Create the run** with the user's request ([request](docs/RUN_RECORDS.md#request)) in the user's workspace
  (default `<crit-repo>/runs/`). Probe the device first (`crit eval probe`, or `device` in `settings.toml`): crit
  then sizes the context as Eval's max context, the user's wanted context capped by the model's positions and the KV
  cache that fits. Preflight the model, tools and dependencies before starting the clock. For a supplied run, read
  its brief and honor its scope; an expired run needs an authorized resume. Building an engine never includes
  publishing repository changes.
- **Keep work in the run.** Source, models, dependencies, builds and results go under the run's `work/`, never in
  product folders. Never alter existing projects or sealed candidates. Where the user runs crit under WSL, work
  that must run there goes in `wsl_run_root` from `settings.toml` (ask if unset), never in shared registries or
  home directories.
- **The platform is the user's choice.** crit builds, measures and serves engines on Linux, on native Windows and in
  WSL2; never require WSL or Linux. On native Windows, kernels build from a shell with the MSVC developer environment
  (Visual Studio's C++ Build Tools) and Triton comes from the `triton-windows` package. Only kernel tracing
  (`crit run ... kernels`, `crit run ... profile`) needs Linux; say so if the user wants it, and offer WSL2 then.
- **Start from a crit-hub engine when one exists for the model.** `create --from-engine ENGINE_DIR` records it as
  the run's origin ([origin engine](docs/RUN_RECORDS.md#origin-engine)). Its source at the pinned commit is
  candidate 1 (`"lineage": "origin-engine"`), unchanged; its small Eval is the run's baseline. When `resolve` says
  the model is another checkpoint, candidate 1 absorbs what `recon --compare` says differs.
- **Build onto the user's engine when they name one.** `create --onto ENGINE` keeps the engine's newest route (or the
  run's model's own route, where the engine has one on this GPU) as a package under `captured/onto/` and records the engine ([onto engine](docs/RUN_RECORDS.md#onto-engine)); candidate 1
  starts from it with the model plugin for this run's architecture, and the selected candidate joins the engine with
  `crit engine add`. A request to build from crit alone never takes `--onto`.
- **When an engine gains a route, check whether its other routes gain from it.** `crit engine status ENGINE --fit`
  lists, per route, the plugins the new route holds in other versions with the new route's evidence; an improvement
  that fits goes back as a candidate of that route's run (`crit engine upgrade ENGINE ROUTE --from NEW --run
  WORKSPACE`, its budget the user's to extend) and moves the route with `--finish` once it qualifies
  ([feeding an improvement back](docs/ROUTES.md#feeding-an-improvement-back)). Report the offers you did not take.
- **Run the preflight first.** `crit run ... preflight`, which `next` names on a new run, serves a cut of the
  run's checkpoint with the library's plugins at their defaults in minutes, sized from the run, and keeps its report
  in the run folder ([preflight](docs/RUN_RECORDS.md#preflight)). Its failed scenarios are where the library at its
  defaults breaks on this checkpoint: plan the first candidate around them and report them as toolkit feedback. It
  is not a gate.
- **Study the model before the first candidate.** `recon` reads `generation_config.json`, the tokenizer and chat
  templates and `config.json`, writes the facts to `work/recon.json` and scaffolds `work/recon.md`. Finish
  `recon.md` from the model card and the transformers reference implementation (norm and attention quirks, rope
  scaling, draft heads, known issues), citing sources. Where they override the files, edit `recon.json`'s `frozen`
  block and say why under Decisions; every candidate freezes it (sampling, chat template and its variables, stop
  tokens). A template's `enable_thinking` stays frozen off, as Eval renders prompts.
- **The sampling is the model's, not yours.** Eval's sampled suite and the served default use the model's
  `generation_config.json` (else the protocol default). Never pick a temperature, not even one the model card
  recommends; write card recommendations down. Only the user overrides it, with `eval_sampling`; then pass
  `crit eval prepare --sampling` exactly those settings, and never otherwise.
- **Name the placement scenario.** recon records where the weights fit at the required context: `fits_device`,
  `sparse_device_host` (routed experts beyond device memory fit host memory), `sparse_device_host_disk`,
  `dense_device_host` or `beyond_host`, with one plain pass's floor per expert source (device, link, CPU). Write
  recon.md's placement plan from the scenario's starting design: candidate 1 is a proof of concept of the scenario,
  not a placeholder below it. In `sparse_device_host` and `sparse_device_host_disk` that means the routed experts
  through [expert-offload](inference/techniques/experts/expert-offload/README.md) and the checkpoint's drafter from candidate 1 on: the
  model plugin calls it as for experts that fit, and it places the experts, keeps those routed last in a device
  cache that takes every byte the device has free past the run's VRAM headroom while the engine serves, computes
  misses on the CPU and says why.
  Give the pools their `elastic` option beside it (attention-state's KV pools, the recurrence plugin's states): they
  then hold only what their open sequences use, and the expert cache the rest. `crit plugins offload` gives the
  options. In
  `dense_device_host` and `beyond_host`, tell the user what speed to expect before building.
- **Write recon.md's plans** before the first candidate: the drafting plan for both decode modes, the prefill
  arithmetic plan (each matrix group's prompt activation format and, in `preserve`, its quality measurement), and the
  placement plan. crit refuses a candidate while one is missing.

## 2. Use the toolkit

An engine is Core plus a plugin selection, and nothing else ([crit plugins](docs/PLUGINS.md)). Core knows no model
and no device: it runs requests, sessions, admission, the concurrent step scheduler, stop rules, sampling control,
chat templates and the serving and Eval contracts. Everything that depends on the model or the device is a plugin in
a slot. A candidate is a plugin package: `plugins/` and the configuration whose `plugins.use` fills every slot an
engine fills (`model`, `placement`, `projections`, `attention`, `kv_cache`, `sampler`, and every slot the model
plugin `requires`) with plugins that run on the device. There is no adapter, launch entry or engine library to write.
An external engine the user improves (vision A) is the one exception: it stays its own code and server, declared with
its launch command in `configuration.engine`, and `crit run` records, checks, measures and ablates it the same way
([external engines](docs/RUN_RECORDS.md#external-engines)).

- **Start from the selection.** Choose the `model` plugin for the checkpoint's architecture, then a plugin for each
  slot it calls: the finished model plugin that serves the checkpoint where there is one
  ([models/cache](models/cache/README.md); `crit models inspect MODEL` names it, the
  [model techniques](models/techniques/README.md) that read its config and tensors, and what none reads), and for any
  other a model plugin of the engine's own that extends the models core
  ([model-template](models/core/model-template/README.md#a-new-model-plugin): a manifest, a layout file, a block
  class only for a layer part no technique computes), which keeps the serving contracts `serve --check` holds an
  engine to (exact rows, prompt spans within the cancel grace, the device's room at a step's peak, drafting and
  batching) without writing them again. Check a new model plugin on a tiny random checkpoint first (`crit models
  tiny`, then `crit models diff --model TINY --plugin ENGINE/plugins/ID`), and keep it once it passes (`crit models
  cache add ENGINE/plugins/ID`: `crit plugins add ID` then puts it into any engine) so the architecture is built
  once. The finished model plugin may hold pieces of its family's own (its techniques, its tool-call syntax, a
  companion drafter it reads: `crit run ... recon` lists them); take them before writing your own.
  Take the slots' plugins from crit's library and crit-hub (`crit plugins list --model MODEL --device cuda` lists
  what fits and the slots nothing fits; `crit plugins add`; `crit plugins status ENGINE/plugins` says which copies the
  library has changed since and which the engine changed, and `crit plugins update` brings the unchanged ones up
  to the library, but for those that share code with a changed one; `crit plugins add ID --update` replaces a changed
  one too). Put your own device code inside a plugin where it pays, keep each
  plugin's tests against its reference passing (`crit plugins test`) and declare the devices it runs on. A model
  plugin you write tests on a small random checkpoint with every part the real one ships (its draft layers too), in
  unittest files `test*.py` in its own `tests/` folder: `serve --check` runs every plugin's tests and fails a plugin
  that has none.
  The library's host references are oracles and never serve.
- **The slots do the work.** Core's loader refuses an engine whose model plugin never called a computing slot or
  never asked the placement plugin where its tensors live: a slot's arithmetic lives in that slot's plugin.
- **Every engine batches.** The model plugin's `step(rows)` computes many requests' prompt chunks and decode rows at
  once and declares `max_concurrency` of 2 or more. A row's tokens never depend on the rows beside it: multiply through
  Core's `RowGroups` (`crit_plugins.row_groups`), which cuts decode rows into calls each matrix takes and passes each
  prompt chunk alone with `prompt=True`, so a short prompt is not multiplied as decode rows
  ([row invariance](docs/PLUGINS.md#row-invariance)). It
  serves token log-probabilities with 20 alternatives, fixed-text scores and, when the selection drafts, plain
  decoding on request.
- **Rounds and prompt chunks in graphs.** Decode rounds go through Core's round driver (`crit_plugins.rounds`,
  [captured rounds](docs/PLUGINS.md#captured-rounds)) and short prompt chunks through Core's prompt graphs. A plugin
  that lacks its `rounds:` or `prompts:` fact makes the driver fall back to `step()` (correct, slower): the
  engine's facts record it (`plain_steps`, with the driver's problems), and `serve --check` fails `fallbacks` until
  the plugin provides the fact or the plan names the fallback ([fallbacks](docs/RUN_RECORDS.md#fallbacks)). So does a
  kernel that runs its torch fallback (`kernels` with source `fallback`): fix its build, or plan it. Requests that ask for log-probabilities, replays and constrained requests go
  through the rounds too; a drafting engine that sends them through `step()` measures one token a pass on Eval's
  long-context point.
- **The host is Core's.** All CPU work goes through `crit_plugins.host` (`context.host`,
  [the host](docs/PLUGINS.md#the-host)), Python and C++ alike: a batch a step waits for on its worker pool, host work
  the device decides inside a round through a handoff, work beside the engine on a `background` lane, reads on a
  `readers` lane, and what CPU work costs from `price`. A plugin starts no thread, makes no pool, sets no thread
  count and pins no core (`python tests/test_systems.py` fails and names the call to use), and carries no build of
  its own: its C++ and device code is built at load through `crit_plugins.native`. If the host cannot do what a plugin
  needs, extend the host. The engine's telemetry shows the cores, the pool, the lanes and each handoff (`"host"`).
- **Record what the plugins time at load.** A plugin that picks a path by a measurement (expert-offload's
  `misses: auto`, a `rate` draft width policy's round costs) can pick the other one in the next process: the paths
  need not give the same bits, and a drafting package without a record verified other widths from one load to the
  next (the same greedy text in 105 to 108 rounds on Qwen4-35B-A3B). `crit run build` and `crit run package` make
  the record as they package, where the source has none that answers for it (any change to a file or an option voids
  one). That loads the engine on the device, so run them as you run other GPU work. They print why when they could
  not. For a package made outside a run, use `crit plugins decisions PACKAGE --model MODEL --context TOKENS` after its
  last edit
  ([measured decisions](docs/PLUGINS.md#measured-decisions)).
- **Audit the device's memory before planning it.** `crit plugins memory PACKAGE --model MODEL --context TOKENS`
  loads the engine, serves two short prompt sets and says what each device buffer really holds: the ones nothing
  writes (dead), the ones written in a small part (oversized), each captured graph's pool by the code whose
  allocations fill it, each paged pool's units in use, and each step's allocations and transient peak
  ([memory](docs/PLUGINS.md#memory), `--out` for JSON). Run it when device memory is the lever (an expert cache
  that could be larger, a longer context) and after adding a buffer. Its verdicts are for its workload, one
  request at a time: a pool it calls oversized may be sized for requests it did not send.
- **[Inference](inference/README.md)** holds techniques (each a plugin of the same id) and their references; adapt,
  combine or fuse them, preserving correctness and ownership invariants. Nothing is mandatory. A technique's
  `operations.json` says what each device operation computes and how a kernel is checked against it.
- **[Kernels](kernels/README.md):** crit's kernels are templates in `kernels/techniques/<family>/<id>/`, built on this machine
  for its GPU; `crit kernels sweep ID --model MODEL` tunes each one's knobs (warps, tiles, splits, stages) on the
  model's shapes against the operation's reference. Sweep the kernels the selection's plugins load into the candidate's source,
  the largest share of a kernel trace first (`crit kernels rank --trace` on `crit eval kernels`' report; a kernel
  that launched nothing in it pays no sweep) (`--out tuning`; `--matrices` with the candidate's serve --check report tunes exactly the shapes it loaded) and name that folder in the configuration (`"kernel_tuning": "tuning"`), so the package carries it.
  That table changes speed alone. `tuning/orders/ID.json`, written where another summation order is faster, changes results: try it as a change of its own and judge its quality;
  `CRIT_KERNEL_TUNING` is for a quick try, and no package or launcher carries it. Pick each operation's kernel in [three levels](kernels/README.md#levels):
  (1) crit's kernel wherever one covers the operation, swept for the model; (2) only where crit has none, a
  [library's](kernels/README.md#libraries); (3) where neither fits, a kernel the engine writes. A crit kernel that trails its
  library yardstick is a lead for a better structure or knob, never a reason to swap in the library. Measure each
  kernel the engine adopts on its own shapes against its floor (`crit eval status --kernels`); a level 2 or 3 kernel
  that trails another provider at the same arithmetic is replaced. A kernel the engine writes stays in the engine; a
  structure that proves out beyond this run can reach its template later, under the contribution criteria. A kernel
  the engine writes gets a workbench folder (`crit kernels new`),
  checked and timed with `crit eval workbench`; its `bench.json` is the lever's `yardstick`. Only the run's criteria
  can exclude a provider, by naming it. A request to build from crit alone keeps the providers and excludes earlier
  results: past runs, earlier engines for the model and records outside this run.
- **Transformed weights:** when `weights_policy` is `transformable` (the default in `speed`), re-encode stored
  16-bit matrices as the engine loads them (declare `weights: "transformed"` and `configuration.re_encoding`). Where memory
  or bandwidth bounds decode, measure re-encoding the 16-bit matrices before other levers. Draft-only weights take
  any encoding in any run, since the stored target verifies every token.
- **[Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md)** measures a candidate as a chat client
  gets it, through `crit run ... eval`; in-process telemetry (tokens per round, acceptance, kernels) comes from
  `crit eval ... --package DIR`. Use the same prepared data for every engine of one model.

Retain Core revision and build inputs, dependency identities and notices with the candidate's source. Keep
model-specific changes in the engine; record toolkit gaps in the summary.

## 3. Build and compare candidates

Work in rounds, one candidate per round. A candidate's number is its rung on the
[candidate ladder](docs/RUN_RECORDS.md#the-candidate-ladder), which sets how far its round goes and how far Eval
measures it:

| Candidate | Round | Eval |
| --- | --- | --- |
| 1 | Proof of concept of the placement scenario: builds and passes `serve --check` | None (an origin engine: small) |
| 2 | Plugin round: every library and crit-hub plugin that fits, kept only where `ablate --data EVAL_DATA` shows it pays | At most small (stage 1) |
| 3, 4 | Crit rounds: improve with crit's toolkit, each technique measured against its floor | At most medium (stage 2) |
| 5 on | Crit round, then critique rounds: the parent's two weakest terms improved beside other levers | Full, certified |

The segment's last budgeted candidate always takes the full Eval, and only the full Eval qualifies a candidate. At
the default budget of 3 that is candidate 3: proof of concept, plugin round, then one crit round, certified. A
larger budget the user gives climbs the rungs above.
When Eval refuses the run's model, `crit run ... eval` records the run's [rung
unreachable](docs/RUN_RECORDS.md#rung-unreachable) state: seal each candidate `built` after `serve --check`, plan
from the newest one, and expect none certified. A
candidate that fails to build or pass `serve --check` is a draft: seal it with what stopped it and build the fix
from the same plan, at no cost to the budget. So check a candidate fully before its Eval: an Eval of a broken engine
spends a candidate. `serve --check --data EVAL_DATA` is that check: the plugin tests, the serving checks, one
request at the full context (its slowest prompt step against crit serve's one-second cancel grace, the least free
device memory against the run's headroom), [crit smoke](smoke/README.md) at the run's context and at a quarter of it, and Eval's pre-check of the gates rounds
most often fail on, the quality texts' drift by the run's budget among them. Fix what it fails before spending a round. `crit smoke --url` runs the smoke suite against any
served engine while you build. Once the data holds the reference's scores, `recon --data EVAL_DATA` records smoke's
reference, so `fluent` judges the engine against its checkpoint rather than an absolute perplexity. Where a quality
check or gate fails and you do not know where, `crit diff --package PACKAGE --model MODEL` (on the checkpoint, or a
`crit models tiny` of it) names the first layer whose rows leave the official forward beyond the 16-bit baseline (and
the checkpoint's declared activation formats, where it declares them), its blocks and the plugins they call, before
you spend ablations on it.

Each round:

1. **Plan** the candidate before any code, as an ambitious one-shot from the physical limits and the last round:
   `crit run ... plan --draft` writes the skeleton with the facts crit computes (the parent's scores, limits,
   noise, gaps and the parent plan's outcome); fill it, `plan --check` it, then `plan --record` it. The
   [plan rules](docs/RUN_RECORDS.md#plan) say what a plan holds and what crit refuses. Include every lever that
   helps a goal without costing a higher priority; effort is never a reason to leave one out. A lever's change rests
   on a measurement wherever one can be taken first (`crit run ... ablate --data EVAL_DATA --set
   PLUGIN.OPTION=VALUE`, cited as `measured:PATH`). A forecast is an estimate: crit warns where it looks too low, and
   you never raise one to clear a warning. A plan proved wrong before its candidate exists is replaced by a plan that
   `supersedes` it.
2. **Build** the plan's levers as plugins: a lever that fills a slot is a plugin of the same id with its tests
   against the slot's base or the technique's reference; a lever inside one plugin is its new version or option;
   two techniques that only pay fused become one plugin filling both slots, tested against the separate pair. Start
   a slot's lever from its Inference technique (`crit plugins add`), then replace its host Python with device code
   and keep its tests passing. The library's own speed options, each with its default, are listed in
   [speed levers](docs/BUILDING_ENGINES.md#speed-levers). A lever still in development when the rest is ready is deferred, not waited for.
3. **Check and ablate.** `serve --check --data EVAL_DATA`, then `ablate --candidate ID --data EVAL_DATA`, which
   serves the candidate with each plugin switched off and alone on Eval's speed cases and held-out prompts: fix or
   drop what slows or breaks the engine, drop what is neutral, and measure every option a plugin is given (a
   threshold, a width, a buffer size) the same way, never from a guess. Without `--data`, the run's own case (often
   one short prompt) judges a drafting plugin, and one that loses on long prompts or other languages looks neutral.
   A change under the single pass's 3% noise is no result: measure it again with `--rounds 4` on just those variants.
   A larger change from one pass is not confirmed either: an engine that warms slowly (an expert cache, a drafter's
   acceptance) can move by more between passes, so a change the next plan keeps or drops is measured with
   `--rounds 2` or more first. An option that approximates the model (fewer routes, a narrower KV) is judged by
   its drift too: `--quality` scores each variant's Eval quality texts against the run's drift budget.
4. **Evaluate** on the rungs that have an Eval, with `--baseline` set to the run's first candidate that has one (a
   certified Eval's generality gate measures its package again beside the new one, about 9 minutes on a 27B), then
   `crit eval kernels` and `crit eval status RESULT --baseline PARENT_RESULT --kernels KERNELS`. Read every report
   status gives before the next plan ([Eval's reports](docs/BUILDING_ENGINES.md#run-the-common-eval-suite)). A failed
   gate, an exactness drop or a repeat difference is a bug and the next candidate's first item. Every lever gets a
   fate in the next proposal: built, pruned (only after measuring it against its floor) or deferred.
5. **Revisit recon** when a result contradicts it, or when the engine switches behaviour at a threshold Eval does
   not cross: update `recon.md` and add a run case that crosses it.
6. **Repeat** until the targets are met, the candidate budget is used, neither decode nor prefill is needed, or the
   run is blocked. When neither is needed with candidates left, record a stop plan from the newest Eval and stop with
   `search_exhausted`.

How to judge a round:

- **Decode speed is sampled decode, always.** Every decode tok/s you report, compare, plan on or hand off is
  measured sampled, at the run's sampling: crit Eval's sampled suite, and `crit run measure`, `ablate`, `profile` and
  `kernels`, which send sampled requests unless a captured request names its own temperature. Greedy decode is for
  correctness comparisons only (drafted against plain output, one candidate's text against another's), never a
  speed: do not time greedy decode with your own script and report it, and never put a greedy number anywhere as the
  engine's speed. crit labels every greedy timing comparison-only (`decode_greedy`, a benchmark's
  `comparison_only`), and an Eval without a sampled suite has no decode score: fix what stopped it rather than
  quoting the greedy one.
- **Judge a change to crit's code on drafter-off decode.** Whether a kernel or plugin change is kept is decided on
  decode with the drafter off (one token a step, greedy, the same tokens on both sides), as time a step, two runs a
  side alternating in one job ([measure a speed change](docs/CONTRIBUTING.md#measure-a-speed-change)). Drafted decode
  folds in what drafting does: a width policy that times its rounds at load (`rate`, `load`) picks other widths when
  kernel costs shift, and sampled acceptance varies between runs, so drafted tok/s moves by more than the change
  itself. A change to drafting (a drafter, its head's precision, a width policy) is judged apart, on tokens a round at
  fixed widths and the draft's own time. The engine's speed is still reported sampled, as above: this rule is for
  deciding a change, not for reporting a speed.
- **Eval sets the goals; the priority rule orders them.** `crit eval status` gives one goal per KPI (decode,
  prefill, time to first token, and long-context decode and time to first token), each from its score to its
  physical limit with its noise. The headline decode is the sampled one. Decode and prefill are each *needed* while
  a lever can still raise it by more than its noise; the needed one further from its limit is p1, the other p2, both
  p1 when within noise of each other. Time to first token is never p1 and never the reason for a candidate on its
  own. Eval also states the follow-up turns' first token
  against its floor with a prompt cache and the most clients' aggregate against its batched ceiling: neither is
  ranked or forecast, but each gap gets a fate in the plan, a lever that improves it or an answer in `gaps`. crit computes the priorities in each plan ([plan](docs/RUN_RECORDS.md#plan)). Priorities decide conflicts and
  order, never what is left out. Never weigh by the end-to-end score.
- **The limit is the ceiling, not the engine's own speed.** Decode = tokens per round / round time. A pass cannot
  beat bytes read / bandwidth (weights plus KV and recurrent state); a draft step has its own bytes floor. Prefill is
  bound by FLOPs at the GEMM rate per weight format, plus attention. Time to first token is at least the larger of
  the compute floor and one weight read. Bytes from host memory, the link or the disk have their own rates, priced
  by recon's placement and by Eval. Report the expert cache's `expert_reads` and `expert_hits` from candidate 1 where
  weights live off the device, and `kv_bytes_per_token`; without them Eval's floors are optimistic and named so.
  `crit eval probe` measures bandwidth and GEMM rates.
- **Count launches, then fuse.** At decode a round's kernels are often too small to fill the GPU: compare a
  round's time with its kernel time and its launch count (an nsys trace of a captured round, `--cuda-graph-trace=node`).
  Where launches and gaps hold a real share, fusion is a build step: take the fused calls the plugins offer
  ([fused calls](docs/PLUGINS.md#fused-calls): a norms plugin's `fusable` hooks inside a projection's launch), then
  fuse further neighbours in the engine's own kernels the way [kernels that fuse](kernels/TEMPLATES.md#kernels-that-fuse)
  says: a core loop with prologue and epilogue hooks from the kernel core, programmatic dependent launch, and
  bit-equality tests against the separate kernels. A fusion that keeps every bit is free at any exactness; one that
  changes arithmetic is a numerics lever under `relaxed` only, measured by Eval.
- **Strategy first.** Working baseline, measured bottlenecks, then compare strategies, not only settings. Reach the
  highest-ceiling strategy in working form before tuning kernels: tuning does not transfer between strategies.
- **A term is exhausted only when measured.** A kernel term is done when it runs near its floor at the arithmetic
  the engine already uses (each matmul's achieved TFLOPS at its own prompt activations), or when another kernel
  structure or a vendor library at the same arithmetic was measured on it. Tiling, block and launch variants of one
  kernel reject those variants, not the term. A kernel's share of its phase bounds what replacing it can gain
  (share x (1 - 1/speedup)): size kernel work by that bound. An isolated benchmark is a lead; measure the integrated
  engine before building on it.
- **Build for both decode modes.** Eval runs both on the same speed cases. Greedy, for correctness: speculative
  output equals plain greedy in the exactness setting `strict`, and in `relaxed` when the run requires
  `speculative_match`; by default (`reported`) the drift budget judges it there, and Eval judges each output fork. Sampled, at the model's sampling, the speed: verify drafts by rejection sampling
  (accept with probability min(1, p/q), resample from max(p - q, 0) on the first rejection; a greedy draft is q
  one-hot) and sample on the device inside the captured round ([token-sampling](inference/techniques/sampling/token-sampling/README.md)'s
  `rounds:sampler`; its host oracle is [mtp-decode](inference/techniques/speculation/mtp-decode/README.md)). A drafter that only helps
  greedy requests leaves the headline at one token per pass. Fill the sampler with
  [token-constraints](inference/techniques/sampling/token-constraints/README.md) (token-sampling's law, each constrained row masked first):
  JSON, grammar and forced-call requests then decode in the captured rounds too, not one Python step a token. A
  model plugin that drafts also decodes plainly on request (`chat-plain-v1`).
- **The context is a requirement.** Build every candidate for `kv_tokens`. Beyond weights and KV the engine gets
  `context_reserve_gib` (default 3 GiB) for activations, workspaces, graphs and speed techniques. Speed depends on
  the tokens held, never the capacity: Eval fails a candidate that is slower opened at a lower context. A prompt's
  rows never depend on its length: pin the prompt GEMMs' kernels (crit's
  [pinned-gemm](kernels/techniques/projections/pinned-gemm/README.md), quantized-projections' `prompt_gemm`), or
  smoke's `causal` fails it.
- **Speed in `relaxed` means the most tokens a second.** A run in quality mode `speed` with exactness `relaxed` asks
  for the fastest engine the model can make on the user's GPU, held only by Eval's drift budget, as fast engines
  that trade accuracy for speed are. Build that engine: 4-bit is its default precision, every relaxed path other
  engines take is open to it, and anything kept wider (8 or 16 bits) is a choice a measurement has to justify, a
  quality failure or a speed loss, never a default kept for safety. Going below 4-bit is not the aim; the drift budget
  is the limit, not the bit count.
- **Quality is a budget to spend.** Spend `quality_budget` on speed; drift below it is no gain. In `speed`, the
  stored format's activations on quantized matrices, the KV pages, the head and (where `weights_policy` allows)
  re-encoded dense weights at the precision the mode and setting start from (below) are the starting arithmetic,
  judged together by the Eval, not levers to justify one by one. In `preserve`, measure each precision change per group of layers before building on it: `crit eval run
  --package P --only quality --quality-mode preserve --attribute-drift` with the model plugin's `exact_variants`.
  A difference inside the quality spread (`budget_spread`) is no measurement, in either mode: compare two variants'
  budget used against the 5th-95th percentile spread Eval prints beside it before reading one as better.
- **Exactness is the user's setting.** The run's `exactness` is `relaxed` (the default) or `strict`, independent of
  the quality mode ([exactness setting](docs/RUN_RECORDS.md#exactness-setting)). `configuration.exactness` says how
  exact the engine's rows are, for the `decode` and the `prompt` rows, on [the kernels' scale](kernels/README.md#exactness):
  `declared`, `exact`, `row-exact` or `repeatable`; a candidate that sets none takes its run's setting's. `strict`
  asks `row-exact` decode rows and `exact` prompt rows, the bits of the same token decoded (its operands as well as
  its order: no FP8 prompt projections over a 16-bit decode, no chunked recurrence), which `serve --check` and Eval
  judge without a tolerance; crit refuses a candidate that asks less, so a faster order needs the user to amend the
  run to `relaxed`. `relaxed` asks `repeatable`: plugins take the fastest paths other engines use, decoding against
  prefilling is judged by the drift budget once smoke shows it is rounding, and Eval passes near-tie forks; a higher
  level for a phase is a lever like any other, measured with its speed. A plugin whose option is `auto` takes its
  fastest way that keeps the level, the engine's facts say what each plugin keeps and the setting it keeps, and Core
  refuses an engine that keeps less than it asks ([exactness](docs/PLUGINS.md#exactness)).
- **Precision follows the quality mode.** A candidate's configuration states the run's `quality_mode` and
  `exactness`, and a plugin's precision option left on `auto` follows them ([precision](docs/PLUGINS.md#precision)).
  Load the output head with role `head`: quantized-projections then holds it in NVFP4 in `speed` with `relaxed`, in FP8
  in `speed` with `strict`, in `preserve` as stored, and every other target matrix stored in 16 bits (`trunk`) in FP8
  in `speed` (weight-only NVFP4 trunks measured slower), as stored in `preserve`. Write no head or precision option of your own into the model plugin,
  and count each matrix in the memory plan at the bytes it is held in. Where `weights_policy` is `as_stored`, set
  quantized-projections' `head` and `trunk` to `stored`. In `speed` the KV pages, the MTP layer and the experts'
  arithmetic follow the mode too (8- and 4-bit where they pay); the KV pages' format is the one that measures fastest
  at the run's context. In `speed` with `relaxed` the KV pages are never 16-bit: 8 bits at most, and crit refuses a
  16-bit KV pool there at load ([precision](docs/PLUGINS.md#precision)). Where 8-bit pages fail a check, find and fix
  why; 16-bit pages are no fallback in that setting. The plan's `prompt_activations` are
  written into the candidate's configuration: an activation option left on `auto` takes them, and Core refuses an
  engine that serves others at load, naming the option that chose them. Where a 4-bit format's `stored` activations
  fail quality, `fp8` (8-bit activations on the 4-bit weights) is the rung before `bf16`; measure it before giving
  up the tensor-core rate. Budget the KV cache from what the engine
  takes (`crit plugins resolve PACKAGE --model M --context N`: its plugins' answer from the checkpoint's headers,
  in seconds, no load; every load is held to it), not from recon.md's figure, which is Eval's protocol price; state
  it in the plan (`kv_bytes_per_token`): creating the candidate refuses a plan its engine does not match, and
  `serve --check` fails `plan_kv` where the loaded pools take another. A plan that changes the prompt chunk states
  its candidate's options (`options`, `{plugin: {option: value}}`): crit projects the full-context prompt step and
  the step arena from the parent's records before any code and warns, or refuses a step past the host's GPU
  watchdog that no budget can shorten.
- **Output differences are bugs until explained.** A drop in plain-greedy equality against an earlier candidate,
  or a difference between repeated identical requests (Eval's `repeatable` and `request_history` gates), is a bug
  until its root cause is demonstrated: the differing kernel or state located and the difference reproduced. Never
  blame rounding, FP8 KV or accumulation order without that. In `relaxed`, Eval judges each difference itself
  ([forks](https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md#forks-in-the-relaxed-setting)): one
  that parts at a near-tie needs no root cause; one Eval calls decisive is a bug as above.
- **Never fit the engine to Eval's suite.** Never size or choose anything content-dependent (vocabulary or draft-head
  subsets, draft tables, n-gram or prompt caches, acceptance thresholds, routing) by its Eval score or from Eval's
  prompts, pinned continuation or held-out prompts, and never special-case Eval's token ids, lengths or cases.
  Hardware and shape tuning is fine for every length: Eval draws held-out and long-context lengths per run. A
  content-dependent choice needs a general corpus unrelated to Eval and a held-out check in several languages and
  domains, both stated in the proposal; a residency profile from `expert-offload`'s `corpus.json` meets this.
- **Never train or fine-tune a drafter.** Use the checkpoint's drafter or a published companion drafter, as released.
- **Long jobs.** Downloads, `crit eval reference`, Evals and builds take minutes to hours. Run each as a background
  command your harness tracks and wakes you on (never a detached `nohup`, `setsid` or `wsl ... &`, never a sleep
  loop), and never end a turn without such a wake pending. While one holds the GPU, do the next round's CPU work. An
  Eval that stopped goes on with `crit run ... eval --resume`, never from the start. A session restart ends the
  jobs it started: when you resume, read what each left (its log, its outputs) before anything else, and run again
  what died.

## 4. Deliver a served engine

Include serving unless the user asked for less. crit serve runs the plugin package through Core's loader and Core's
resident adapter ([serving](docs/SERVING.md#cores-resident-adapter)), which brings the chat template, tools,
per-request sampling, streaming, log-probabilities, scores and concurrent requests for every engine. The plugins load
weights once; keep ended requests' sequences in Core's prompt cache ([the prompt cache](docs/PLUGINS.md#the-prompt-cache)),
so a conversation's next turn prefills only what is new (Eval states the follow-up turns against that floor, and
holds the cached path to the fresh one's answers); keep model allocations across requests and switches through the serving context's device leases
(`context.serving`); keep request state private to a session; honor cancellation and cleanup through Core's
decisions (`commit`, `retire`). A cancel must settle within crit serve's fixed one-second grace, or the host is
retired with its weights: size prompt chunks so the slowest, at the full context, finishes well inside it. After sealing, verify candidate switching with `crit serve`: serve the selected
candidate, switch to another sealed one and back, and compare a greedy reply before and after (`crit run ...
switch-check` does all three). Report anything
unverified.

## 5. Critique and hand off

Review the engine against the physical limits; a working engine or a speedup alone is not enough. Select the best
qualified candidate ([states](docs/RUN_RECORDS.md#states)) and say whether it beats the baseline; apply the agreed
criteria without relaxing them. Publish reason, critique, opportunities and cleanup with `crit run ... stop`: its
`headroom` gives each goal's start, reached and limit, what you built and the physical cause of the remaining
distance. Effort, time and candidate count are not causes. Start from `stop --draft`: it lists every default of the
engine that nothing in the run tested, and what limits the speed by the newest Eval. Do this before the last candidate is
sealed: ablate the defaults that could matter (`ablate --set`), and give the rest a reason in `untested`. `summary.md`
repeats both lists.

Write `summary.md` at the run root and tell the user: target and workload; baseline versus recommended candidate;
gains and tradeoffs; checks and limitations; techniques and kernels; Eval results and missing coverage; remaining
work; source and package paths. Say when none qualified, and, with the rung unreachable, that no candidate is
certified and why (`crit run ... next` says it). Put toolkit feedback here, not into Core or Inference. A piece
you wrote that only this model's family uses and that works (a tool format, a drafter, a technique only its layout
composes) is toolkit feedback too: propose it back to the family's finished model plugin
([a family's own pieces](models/cache/README.md#a-familys-own-pieces)), naming where it lies in the engine and what
tested it, so the next build of the family starts from it; shared code still takes only what any model can use.
Record the cost with `crit run ... cost --transcript <your session transcript> --agent "<agent and model>"`, and name
with `--idle FROM..UNTIL` each stretch your session was offline with nothing running (a restart, a lost
connection), so the record gives the active hours beside the wall hours.

Compile the selected candidate's kernels for the GPU it serves: `crit plugins compile PACKAGE --model MODEL --out
RUN_ROOT/compiled` loads it once and writes the kernel builds and Triton compiles its load used, which the package
published from it carries as `compiled/`, so its first start on a machine like this one compiles nothing
([the start](docs/SERVING.md#the-start)); say where they are in `summary.md`.

Always give the actual candidate and its serve command, and run it once with `--write-launchers` (it writes
`serve.cmd` and `serve.sh` into the run folder):

```text
crit serve --workspace "RUN_ROOT" --run "RUN_ID" --candidate "CANDIDATE_ID" --project "CRIT_ROOT"
```

Clients connect to `http://127.0.0.1:8000/v1`; Anthropic and `/api/chat` clients use `http://127.0.0.1:8000`
([other API dialects](docs/SERVING.md#other-api-dialects)), and `GET /metrics` serves Prometheus metrics. Without
the target hardware, label results unmeasured; never invent measurements or claim to have started a server on the
user's machine.
