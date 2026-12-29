# crit CLI

The `crit` command is installed with the Python distribution (`python -m pip install -e inference/core/python -e models/core/python -e .` from
the checkout, or `python -m pip install .`) and drives every part of crit; `crit core build` then builds Core's
runtime, which every engine runs on. Each subcommand prints its own options with
`--help`. Both installs build engines: the wheel carries crit's plugin library (Inference) as package data, so
`crit plugins` and `crit inference` act on it from an installed crit as from a checkout; `crit run` keeps its records
against a crit checkout (`--project`) or, from an installed crit without one, in any folder (`--project`, default the
current one), whose `settings.toml` it reads and whose `runs/` is the default root. Such a run's brief names the
installed release's guides, crit's repository at its tag, instead of a checkout.

| Command | What it does | Guide |
| --- | --- | --- |
| `crit run` | Keeps a run's records: create, recon, plan, candidate, package, serve, measure, ablate, eval, seal, select, stop, cost | [Run records](../docs/RUN_RECORDS.md) |
| `crit eval` | The common suite: probe the device, pin outputs, score quality references, run, compare, A/B, profile kernels | [Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md) |
| `crit serve` | Serves a sealed candidate, an engine with all its models or a catalog of several over the OpenAI, Anthropic, Responses and `/api/chat` APIs | [API](../api/README.md) |
| `crit fit` | The ceiling of a checkpoint (a folder, or a Hugging Face repository's config and headers alone) on a device before any build: the placement scenario, the context that fits, and decode, prefill and TTFT bounds from crit Eval's limit model, beside its crit-hub cards | [The request](../docs/BUILDING_ENGINES.md#1-the-request) |
| `crit runs` | Across runs: the backlog of what they learned about crit, counted by kind, slot, plugin, kernel, GPU and architecture, and whether starting from an engine pays | [Feedback](../docs/RUN_RECORDS.md#feedback), [Cost](../docs/RUN_RECORDS.md#cost) |
| `crit engine` | Grows one engine per model: adds a run's sealed candidate or a package as a route, removes a route and the bytes only it pinned, shows and exports routes, says which routes lag a newer plugin and starts their upgrade | [An engine of routes](../docs/ROUTES.md) |
| `crit pull` | Installs a crit-hub engine (requirements, pinned source, build, checked checkpoint) for `crit serve --engine` | [Installed engines](../docs/SERVING.md#installed-engines) |
| `crit bench` | Measures an installed crit-hub engine with crit Eval beside its card's numbers | [Benchmark your machine](../docs/SERVING.md#benchmark-your-machine) |
| `crit hub` | Adds a `crit bench` result to its crit-hub card (`crit hub report`) for a pull request | [Benchmark your machine](../docs/SERVING.md#benchmark-your-machine) |
| `crit core` | Builds Core's runtime, `crit_core_steps`, where Core's loader finds it (`build`), or names the one it loads (`where`) | [Core](../inference/core/README.md) |
| `crit smoke` | Checks a served engine's quality paths in minutes: prefill that never depends on prompt length, decode against prefill, request isolation, recall | [Smoke tests](../smoke/README.md) |
| `crit techniques` | The technique library, inference techniques and kernels together: lists, searches in plain words, shows a page, and exports the pages as Markdown | [Techniques](../docs/TECHNIQUES.md), [Improving an engine](../docs/IMPROVING_ENGINES.md) |
| `crit kernels` | Lists, searches, builds, sweeps and checks crit's kernels on this GPU, reports their speed against the libraries, ranks them by an engine's trace and scaffolds a workbench for a new one | [Kernels](../kernels/README.md) |
| `crit models` | Inspects a checkpoint against the model techniques and finished model plugins, makes tiny random checkpoints, diffs a model plugin against its reference, keeps a built model plugin | [Models](../models/README.md) |
| `crit diff` | Where an engine's rows leave the reference's, layer by layer, beside the 16-bit baseline | [The layer localiser's tap](../docs/PLUGINS.md#the-layer-localisers-tap) |
| `crit profile` | Where a served token's time goes on the device, by kernel family | `crit profile --help` |
| `crit plugins` | Lists, checks and tests an engine's plugins (engine plugins, not the Claude plugin) and shows the variants `crit run ... ablate` serves | [Plugins](../docs/PLUGINS.md) |
| `crit inference` | Lists, searches, shows and checks the Inference techniques | [Inference](../inference/README.md) |
| `crit mcp` | Serves these commands to an agent as MCP tools, long ones as jobs it waits on | [MCP](../mcp/README.md) |
| `crit contracts` | Prints where Core's native contracts live | [Core](../inference/core/README.md) |

## A run, start to finish

```text
crit eval probe --out device.json
crit run --project CRIT_ROOT create --record request.json
crit run --project CRIT_ROOT --id RUN_ID recon
crit run --project CRIT_ROOT --id RUN_ID capture --case case-0001 --inputs inputs.json
crit run --project CRIT_ROOT --id RUN_ID resolve --record inputs.json
crit run --project CRIT_ROOT --id RUN_ID plan --draft --record plan.json
crit run --project CRIT_ROOT --id RUN_ID plan --record plan.json
crit run --project CRIT_ROOT --id RUN_ID candidate --source SOURCE_DIR --record proposal.json
crit run --project CRIT_ROOT --id RUN_ID build --candidate ID --record recipe.json
crit run --project CRIT_ROOT --id RUN_ID serve --check --data EVAL_DATA_DIR --candidate ID
crit run --project CRIT_ROOT --id RUN_ID ablate --candidate ID --data EVAL_DATA_DIR
crit run --project CRIT_ROOT --id RUN_ID eval --candidate ID --data EVAL_DATA_DIR
crit run --project CRIT_ROOT --id RUN_ID check --candidate ID --from-eval
crit run --project CRIT_ROOT --id RUN_ID measure --candidate ID
crit run --project CRIT_ROOT --id RUN_ID seal --candidate ID --lifecycle completed
crit run --project CRIT_ROOT --id RUN_ID select --candidate ID
crit serve --workspace CRIT_ROOT/runs
```

Plan to seal repeat once per candidate, and how far each goes depends on its rung on the
[candidate ladder](../docs/RUN_RECORDS.md#the-candidate-ladder). `crit run --id RUN_ID next` names the next step at
any point; [AGENTS.md](../AGENTS.md) holds the rules an agent follows.

## How it is built

[cli.py](crit/cli.py) routes each subcommand to its package. Beside the packages, two leaf modules serve all of
them: [records.py](crit/records.py), strict JSON records, SHA-256 identities, file inventories and canonical
paths, and [lease.py](crit/lease.py), the single-writer lease the run coordinator and crit serve's runtime
ownership take. [run/](crit/run/) holds the run records: a
single-writer coordinator ([store.py](crit/run/store.py)) that writes every record and refuses an invalid
one, strict record schemas ([records.py](crit/run/records.py)), candidate plans and their checks
([plans.py](crit/run/plans.py)), model reconnaissance ([recon.py](crit/run/recon.py)), captured case requests
([capture.py](crit/run/capture.py)), one way to reserve, log and settle an attempt of a candidate
([attempt.py](crit/run/attempt.py)), builds under a build attempt ([build.py](crit/run/build.py)), checks from Eval
results and the standard serving checks ([checks.py](crit/run/checks.py)), Eval and measurement
through `crit serve` ([evaluation.py](crit/run/evaluation.py), [measure.py](crit/run/measure.py)), ablations of a
candidate built from plugins ([ablate.py](crit/run/ablate.py)) and build
cost from the agent's transcripts ([cost.py](crit/run/cost.py)). [pull/](crit/pull/) installs crit-hub engines:
the pipeline ([cli.py](crit/pull/cli.py)), the requirements check ([requirements.py](crit/pull/requirements.py))
and the bench and report of an installed route ([bench.py](crit/pull/bench.py), [report.py](crit/pull/report.py)).
[engine/](crit/engine/) keeps engines of routes: the format ([routes.py](crit/engine/routes.py)), the engine store
every command opens an engine through ([store.py](crit/engine/store.py)), what a route is made from
([sources.py](crit/engine/sources.py)) and `crit engine` ([cli.py](crit/engine/cli.py)). [process/](crit/process/) owns the engine
processes it launches: a per-user ownership record, a guardian that stops children when their parent dies,
and process trees that Windows owns before they run,
so a crashed run's engine processes are retired, not left holding the GPU.
