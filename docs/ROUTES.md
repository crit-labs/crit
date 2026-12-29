# Routes: many engines, one runtime

A bespoke engine is fast because it is built for one model on one GPU. Use a second model and you have a second engine,
with a server, a port and a copy of the shared code of its own. crit keeps each engine bespoke and still runs them all
in one runtime: every model gets a **route**, and a request picks its route by the model it names.

```mermaid
flowchart LR
    request["<b>Request</b><br/><small>model: qwen4-35b</small>"] --> serve["<b>crit serve</b><br/><small>--engine you/my-engine</small>"]
    subgraph engine ["you/my-engine"]
        direction TB
        glimmer["<b>Route</b> muse-glimmer-30b<br/><small>its plugins, tuning, settings</small>"]
        qwen["<b>Route</b> qwen4-35b<br/><small>its plugins, tuning, settings</small>"]
    end
    serve -. "not named" .-> glimmer
    serve == "named: loaded and served" ==> qwen
```

```sh
crit engine show you/my-engine            # its routes, and where each one came from
crit serve --engine you/my-engine         # every route, behind one address
```

## Why plugins make this work

Every crit engine is Core plus [plugins](PLUGINS.md). Core is the runtime, the same for every model: requests,
scheduling, sampling control, the API. All that is specific to a model or a GPU sits in the plugins, their settings and
their kernel tuning. So changing the model means loading another set of plugins under the same runtime, and an engine
of several models is a list of such sets.

| Shared by every route | A route's own |
| --- | --- |
| Core and `crit serve`: one process, one address, one API | The plugins it selected, each at the version it was measured with |
| The installed crit's kernel templates | The tuning that builds them for its GPU and model |
| The pool of files: a plugin two routes use unchanged is stored once | Its settings, decisions record, checkpoint and context |

No route compromises for another. Two routes may run different versions of the same plugin, or different attention
kernels, drafters and KV formats, since only one of them is loaded at a time.

## What happens to a request

1. `crit serve` reads the request's `model` and finds its route. Without a name, the engine's default route answers. A
   name with no route is a 404 that lists the routes, never another model's answer
   ([the exact rules](SERVING.md#an-engine-of-routes)).
2. If that route is loaded, the request joins its batch.
3. If not, the engine finishes the requests that came first, closes, checks every file of the new route against its
   digest and loads it: 14 to 15 s between two 30B-class models on an RTX 5090
   ([switching models](SERVING.md#switching-models)).

Routing saves you from running a server per model. It does not run two models at once.

## What a route is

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

## Commands

```sh
crit engine add someone/grown --workspace runs --run RUN [--candidate ID] [--as MODEL]
crit engine add someone/grown --package DIR --model CHECKPOINT --context TOKENS [--as MODEL] [--device PROBE]
crit engine add someone/grown --from someone/other [--only ROUTE] [--as MODEL] [--route NAME]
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
- `--drafter PATH` is where the route reads its companion drafter from, for a package whose configuration names a folder
  that will not last, such as a session's. It must hold the same drafter. Neither the package nor its digest changes.
- `add --from` takes another engine's routes as they are there: files, checkpoint, limits, drafters, label, origin and
  kept measurements. A checkpoint this engine serves already is read where it has it.
- `--as` names the route, by default the name an existing route of that checkpoint has, else the checkpoint folder's.
- `--route NAME` keeps several routes of one model side by side (a `fast` one, an `exact` one), keyed `MODEL:NAME` in
  every command; a model's unnamed route is keyed `MODEL`.
- What lies in the store (checkpoints, drafters) is recorded by its store folder, so a moved store still serves.

## What adding a model can change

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

## Combining engines

[crit-hub](https://github.com/crit-labs/crit-hub) publishes one engine per model and GPU. You combine them on your
machine: `crit pull` each one, then `crit engine add --from` takes its route into your engine. Where a route was built
does not matter to the engine that holds it:

| What you have | What makes it a route |
| --- | --- |
| A finished run of your own | `crit engine add ENGINE --workspace RUNS --run RUN`, once a run; the first makes the engine |
| Another engine, your own or one `crit pull` installed | `crit engine add ENGINE --from OTHER`: all its routes, or `--only` the ones named |
| A plain plugin package | `crit engine add ENGINE --package DIR --model CHECKPOINT --context TOKENS --as MODEL` |
| No engine for the model yet | `crit run create --onto ENGINE` builds it from the engine's route, then `crit engine add --run` ([onto engine](RUN_RECORDS.md#onto-engine)) |

```sh
crit pull crit-labs/some-engine
crit pull someone/other-engine
crit engine add you/my-engine --from crit-labs/some-engine
crit engine add you/my-engine --from someone/other-engine
crit engine show you/my-engine
crit serve --engine you/my-engine
```

A route taken from another engine keeps its digest, so it is the same engine for that model as before. Three things to
know:

- **Several routes of one model.** A model both engines route is refused until the second route has a name of its own:
  `--only MODEL --route fast` adds it as `MODEL:fast`. `--default` makes a route the one a request for the engine's own
  name gets.
- **The checkpoints stay where they are.** A route reads its checkpoint and drafter from the store it was pulled into,
  so keep that folder, or grow the combined engine in the same store. A route whose checkpoint is gone stays listed and
  fails when asked for, and the others serve.
- **A package carries less.** `--package` takes files alone, so give it the context the route was measured at
  (`limits.kv_tokens` in its `route.json`, or its crit-hub card) and, with `--as`, the name clients send.

To serve engines beside each other without merging them, list them in a
[catalog](SERVING.md#several-models-on-one-server) instead.

## Upgrading a route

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

## Feeding an improvement back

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
