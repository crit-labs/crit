# Serving an engine

`crit serve` loads an engine, keeps it resident and answers OpenAI-compatible chat requests until stopped, so any
OpenAI client (the `openai` SDKs, LangChain, Open WebUI, curl) can use it. It serves one of three things:

| Serve | With | A request's `model` names |
| --- | --- | --- |
| A run's sealed candidate | `--workspace RUNS` ([start the server](#start-the-server)) | A candidate; any other name is the default one |
| An engine, with every model it has a route for | `--engine ENGINE` ([an engine of routes](#an-engine-of-routes)) | A route |
| Several runs and engines side by side | `--models models.json` ([a catalog](#several-models-on-one-server)) | An entry of the catalog |

One engine is loaded at a time; a request for another model [switches](#switching-models). What it loads is a plugin
package, run by [Core's resident adapter](#cores-resident-adapter). `crit run ... eval` measures a candidate through the
same server ([Building engines](BUILDING_ENGINES.md#run-the-common-eval-suite)), and `crit run ... serve` serves it for
the checks a candidate passes before sealing.

## Start the server

After `python -m pip install .` (or `-e .` in a checkout; [Contributing](CONTRIBUTING.md#source-snapshots)):

```sh
crit serve --workspace /path/to/runs
```

With one run and no `--candidate`, the selected candidate loads and the server prints
`Serving RUN_ID/CANDIDATE_ID at http://127.0.0.1:8000/v1`.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(model="default", messages=[{"role": "user", "content": "Hello"}])
```

| Option | Purpose |
| --- | --- |
| `--workspace PATH` | Folder containing the `run-*` directories (required unless `--engine` or `--models` names what to serve) |
| `--run ID`, `--candidate ID` | Run (default: the only run) and starting candidate (default: the selected one) |
| `--host`, `--port` | Listen address; default `127.0.0.1:8000` |
| `--api-key KEY` | Require `Authorization: Bearer KEY`; repeat for several keys, any of which a request may carry; default the comma-separated keys in `CRIT_API_KEY`. A non-local `--host` without a key prints a warning |
| `--api-key-file PATH` | Also accept the keys in this file, one per line; blank lines and lines starting with `#` are skipped, and a file without a key is an error |
| `--ssl-certfile PATH`, `--ssl-keyfile PATH` | Serve HTTPS with this PEM certificate chain and its private key (default: the key in the certificate file); the printed URL starts with `https://` |
| `--cors-origin ORIGIN` | Allow browser requests from this origin, or `*`; without it a request a browser marks with an `Origin` is a 403, so a web page cannot drive the server ([browsers](#browsers-and-other-machines)) |
| `--model-name NAME` | Model ID reported for the default candidate |
| `--chat-template FILE` | Render chat requests with this Jinja [chat template](#chat-templates) in place of the model's own; a request's own `chat_template` still wins |
| `--reasoning-alias` | Return [reasoning](#reasoning) as `reasoning` as well as `reasoning_content`, for clients that read the field `reasoning` |
| `--models PATH` | JSON catalog of named models from several runs; replaces `--workspace`, `--run`, `--candidate` and `--model-name` |
| `--engine ENGINE`, `--store PATH` | Serve an engine without a run: `OWNER/NAME` in the engine store, which `crit pull` [installed](#installed-engines) or `crit engine add` grew (store default: `PROJECT/engines`), or an engine's folder; the request's model picks its [route](#an-engine-of-routes); replaces `--workspace`, `--models`, `--run` and `--candidate` |
| `--lenient` | Ignore, list and log the request parameters crit does not apply instead of answering 400 ([lenient requests](#lenient-requests)); never used by Eval |
| `--loop-guard ACTION`, `--loop-repeats N` | What a chat request whose messages show an agent loop gets: `stop`, `hint` or `context-error` ([session loop guard](#session-loop-guard)); default `off`, repeats 3 |
| `--timeout SECONDS` | Limit per request, from when the engine takes it; default 600. A request's `crit.timeout` can only lower it |
| `--max-queue N` | Requests that may [wait](#a-busy-engine) while the engine is busy; default 64. One more is refused at once |
| `--max-concurrency N` | Hold at most N requests in the engine at once, below what it takes on its own ([concurrent requests](#concurrent-requests)); Core's runtime applies it; default the engine's |
| `--queue-timeout SECONDS` | Limit on a request's wait for the engine, after which it is refused; default none |
| `--sse-ping-interval SECONDS` | [Keep-alive ping](#keep-alive-pings) on an OpenAI or Anthropic stream after this many seconds without output; default 15, 0 sends none |
| `--load-timeout SECONDS` | Limit on loading the starting candidate; default 600 plus the model's bytes at 200 MB/s (50 MB/s with `--verify-model`). A load whose plugins report progress (`context.working(what, done, total)`) goes on past it while they do, at most 5 minutes between two reports |
| `--idle-unload SECONDS` | [Unload the engine](#unloading-the-engine) once no request has used it for this many seconds; the next request loads it again. Default: it stays loaded |
| `--one-process` | Run each engine in a host process of its own, so everything it held goes back to the system when it is unloaded. Default: one host across reloads, which keeps the model's mapped files and host-side stores and so switches faster |
| `--verify-model` | Before loading, SHA-256 every model file against the run's frozen manifest, and give engines without `chat-model-file-v1` a private read-only copy. By default only each file's size is checked, so other bytes of the same size are served unnoticed |
| `--resident-ram-gib N`, `--resident-vram-gib N` | Optional caps on pool-owned model bytes, not total process/device memory |
| `--project PATH` | crit checkout used to verify packages; default this checkout. An installed crit without one takes any folder, default the current one |
| `--write-launchers` | Write `serve.cmd` (Windows, double-click) and `serve.sh` with the same options into the run folder, then exit. Under WSL, `serve.cmd` starts `serve.sh` in the same distribution. They never contain an API key; they keep `--api-key-file`, or set `CRIT_API_KEY` |
| `--recover-runtime` | Verify retirement of a crashed runtime, release ownership, exit |

Keys are compared in constant time, and the key file is read once, at startup. A missing key file, or a certificate
that does not load, stops `crit serve` before it loads the engine. With `--ssl-certfile` the server speaks HTTPS only,
each TLS handshake gets 10 seconds, and clients must trust the certificate (a self-signed one goes into their CA
bundle).

Ctrl+C (or SIGTERM on Linux) stops accepting requests, cancels active generation, rejects queued requests, then unloads
the engine and releases its memory ([ownership and recovery](#ownership-and-recovery)).

The server holds the machine's engine lock while it runs (`crit_core.machine`), also while its engine is
[unloaded](#unloading-the-engine), because two engines side by side can exhaust host RAM. `crit eval run --adapter`,
`pin`, `ab`, `kernels`, `reference` and `crit run measure` wait for it, and it waits for them, printing who holds the
lock; `crit eval run --url` measures the server itself and takes no lock. `CRIT_ENGINE_LOCK` names the lock file
(default `crit-engine.lock` in the system temp directory), `CRIT_ENGINE_LOCK=off` disables it. File locks do not cross
OS instances, so the holder also keeps a lease that Windows and its WSL distributions both read (`CRIT_ENGINE_LEASE`,
default `C:\ProgramData\crit\engine.lease`, `/mnt/c/ProgramData/crit/engine.lease` under WSL).

### The start

Before `Serving ...`, crit serve prints how long the start took and where the seconds went:

```text
Ready in 41.3 s, process 2.1 s, model files 0.4 s; engine 38.6 s, warm; plugins 31.0 s, open 4.2 s, warm 2.9 s; plugins: model-template 22.4 s, grouped-experts 6.0 s, token-sampling 1.9 s
```

Every kernel, extension and store an engine's plugins build is cached (crit's kernel cache, Triton's, torch's
extensions, the plugin cache `CRIT_PLUGIN_CACHE`), so only the first start after a build or an update, a **cold** one,
builds them. A **warm** start has a budget of 30 seconds, and a second more for each GiB it reads from files past the
first 16 (`crit_core.start.warm_budget`; the experts an engine keeps in host memory are read at every start): a longer
one recomputes something it could keep, the ready line says so, and `crit run serve --check` fails its `start_time` item.
`GET /health` returns the times in `engine.start` (`seconds`, `process_seconds`, `model_files_seconds`,
`engine_seconds`, `model_reused`, `cold`, and Core's account by phase and plugin as `core`), and `GET /metrics` as
`crit_serve_engine_start_seconds{cold=...}`.

What an engine finds out at a start it does not find out again: the choices its plugins time ([measured
decisions](PLUGINS.md#measured-decisions)), the sizes of its largest steps and the order in which it takes its files
stay in crit's cache (`start-records`) for every later start with the same files, code and GPU, which reads the files
ahead in that order. Tensors its plugins make from the checkpoint (packed experts, matrices held in another format) stay
in the plugin cache. `load.start.reads` and `load.start.prepared` count both, and `load.start.file_bytes` everything the
start read from files.

Each load records which kernels it built, in which variants and formats (`kernel-shapes` in crit's cache), and the next
cold start builds exactly those side by side (`crit_plugins.ahead`). A package carries that record for other machines
(`kernel-record.json`, which `crit plugins decisions` writes). It can carry the compiled kernels too:

```sh
crit plugins compile PACKAGE --model MODEL
```

loads the engine once and writes every kernel build and Triton compile it used into the package's `compiled/`. Run it at
the end of a build, on the engine's GPU, and again after crit, torch or Triton change; `--out` writes the folder
elsewhere, for a sealed package. A first start copies them into the machine's caches where the sources, tuning, torch,
CUDA, Python, OS and GPU all match, and compiles its own where any differs. `load.start.carried` counts the copied ones.

crit serve captures the CUDA graphs of the decode rounds and prompt chunks after the engine is ready, between requests'
steps (`CRIT_CAPTURES=background`, its default; `load` captures them first). Until they are captured, steps run eager
and slower, and `GET /health` shows `engine_telemetry.core.rounds_held` true.

`crit run`'s commands and `crit bench` serve their engines the same way: `crit_api.residency.host_environment` says
what every engine's process starts with. They wait for the captures before their first request, so they measure the
engine that your later requests meet. `crit run` keeps the plugin cache in the run's folder (`.plugin-cache`);
elsewhere it is `plugin-cache` under crit's cache home, unless `CRIT_PLUGIN_CACHE` names a folder (empty: no cache).

### Installed engines

`crit pull OWNER/NAME` installs a [crit-hub](https://github.com/crit-labs/crit-hub) engine's route for one
checkpoint into an [engine of routes](#an-engine-of-routes) in the store, and `crit serve --engine OWNER/NAME` serves
it without a run:

```sh
crit pull OWNER/NAME
crit serve --engine OWNER/NAME
```

`crit pull` reads the engine's card from crit-hub's [index.json](https://crit-hub.dev/index.json) (`--hub PATH`
reads a crit-hub checkout instead), then takes these steps, and installs nothing when one fails:

1. **Requirements.** Checks the card's `requirements` against this machine: the platform (Linux and WSL2 stand in for
   each other), the GPU's architecture and memory (`--device` with a `crit eval probe` result, else `device` in
   `settings.toml`, else a probe it runs) and the CUDA toolkit. `--ignore-requirements` installs anyway and records
   what was not met.
2. **Source.** Fetches the commit the card pins, that commit only (`--engines PATH` takes it from a crit-engines
   checkout), and checks the route's folder (`routes.<model>.path` in `card.lock.json`) against its `source_digest`, its
   provenance and the configuration the sealed run measured. An engine whose plugins were written for an earlier
   crit is refused here, before anything else is downloaded.
3. **Checkpoint.** Fetches it at its pinned Hugging Face revision into the store's `models/`, or takes a local copy with
   `--model PATH`, and checks every file by size and SHA-256. `--checkpoint MODEL` picks one when the card measured
   several, `--route NAME` one of several routes for it.
4. **Drafter.** Fetches and checks the card's drafter `downloads` the same way. The engine receives their folders as
   `context.drafters`, and a plugin option `draft_folder` is the first of them when the engine loads
   (`crit.engine.routes.given_drafters`), whatever folder the sealed configuration names.
5. **Build.** Runs the card's `build` command in the route's folder (`--build-timeout`, default 1800 s; output in
   `routes/<model>/logs/build.log`) and checks that the package is one Core's loader runs. Where one of the card's
   `artifact` downloads was built with a `toolchain` this machine matches, it unpacks that archive instead, checked by
   SHA-256; `--build-from-source` builds anyway.
6. **Route.** Adds the package to the engine as the checkpoint's route (`crit engine add`), with an install record of
   where it came from. The route serves at the context its card measured (`--context` sets another).

`--download REPOSITORY=PATH` (repeatable) takes a local copy of one of the card's downloads, checked as a download is.

The store (`--store`, default `PROJECT/engines`) holds `<owner>/<name>/` per engine and `models/` for the checkpoints.
No record in it names an absolute path, so a store moved to another folder still serves. A pull of a route that still
checks out does nothing (`--force` installs it again), and a damaged route is installed again. `crit pull --list` lists
the engines and their routes. A folder with one package beside an `install.json` (no routes) is
converted by its next pull, or in place and without downloads by `crit engine migrate OWNER/NAME`, which keeps the old
folder under `STORE/.legacy-installs/`.

`crit serve --engine` verifies the route byte for byte and its configuration before it loads.

#### An engine of routes

An engine that `crit engine add` grew ([an engine of routes](ROUTES.md)) holds one route per
model, and `crit serve --engine ENGINE` serves them all: `/v1/models` lists the routes, and a request's `model` picks
one.

| A request's `model` | Is served by |
| --- | --- |
| None, or the engine's own name | The engine's default route |
| `MODEL` | The model's unnamed route, else its only one; a 404 listing them when it has several and all are named |
| `MODEL:NAME` | That one of the model's routes (`fast`, `exact`, a long-context one) |
| A model without a route | A 404 naming the routes and how to build one. It is never served by another route or by default plugins, which nobody measured (`crit run preflight` tries a checkpoint with those) |

An engine of one route serves it under any name. Each route is served in its version for this machine's GPU
(settings.toml's `device`): the route itself where it was measured on this GPU, else its port `MODEL[:NAME]#GPU`; a
route with no version for this GPU is a 404 that names `crit engine port`, and without a device the original serves.
Before a route loads, every file is checked against its digest and its checkpoint is located; a route whose checkpoint
is gone fails when it is asked for, and the others keep serving. One route is resident at a time, and a request for
another [switches](#switching-models).

#### Benchmark your machine

```sh
crit bench OWNER/NAME --data eval-data --out result.json
crit hub report OWNER/NAME result.json --hub ../crit-hub --by <your GitHub account>
```

`crit bench` measures an installed engine with crit Eval and prints its card's stats beside the measured ones. It
readies Eval's data for the checkpoint in `--data` when the folder holds none, serves the engine as `crit serve
--engine` does at the context it was installed at, and runs the speed suite, and quality where the data holds the
reference's scores (`--reference` scores them first, reading the whole checkpoint). `--stage`, `--budget-minutes` and
`--parts` choose how far Eval goes, as for `crit eval run`, and `--route ROUTE` picks the route of an engine of
several, as does `crit hub report --route`. The result goes to `--out`, by default the engine's `bench/` folder in the
store, labelled with the route's digest and its source commit.

`crit hub report` checks that the result measured this route as installed at the commit the card pins, then adds it to
the card's `evidence/` in a crit-hub checkout (a fork, for a pull request), as a reproduction of the GPU and model the
card measured or as a new result.

### Several models on one server

Create a catalog, for example `models.json`:

```json
{
  "default": "text",
  "models": [
    {"name": "text", "workspace": "runs", "run": "run-0001", "candidate": "candidate-0002",
     "aliases": ["claude-sonnet-*", "gpt-4o"], "display_name": "Text engine"},
    {"name": "vision", "workspace": "runs", "run": "run-0002", "aliases": ["claude-haiku-*"]}
  ]
}
```

and start with `crit serve --models models.json`. A row names a run (`candidate` defaults to its selected one) or an
installed engine: `{"name": "fast", "engine": "OWNER/NAME", "store": "engines"}`, with `"route": "MODEL"` for one route
of several. Paths are relative to the catalog file. `default` defaults to the first entry.

`aliases` are other names clients send for an entry: exact ones (`gpt-4o`, `llama3:8b`) or patterns in which `*`
matches any characters (`claude-sonnet-*` and `claude-haiku-*` catch the models Claude Code asks for), each 1 to 128
letters, digits, `.`, `_`, `-`, `:`, `/`, `@` or `*`. `display_name` is the name its model card shows. The catalog's
optional `fallback` names the model that serves any name nothing else selects.

A request's `model` selects, case-sensitively, the entry of that name, else of that alias, else of the matching pattern
with the most characters besides `*`, else the `fallback`; without one, an unknown name is a 404. No `model` means the
default. Model lists show the names, not the aliases. OpenAI replies name the configured model, Anthropic and
`/api/chat` replies the requested one. Each entry keeps its own capabilities, context limit and configuration.

### Switching models

A request for a model that is not loaded loads it, in an engine of routes, a catalog or a run's candidates alike. Only
one model's weights are resident: the engine finishes the requests it runs and those for its model that arrived before
the switch, closes, frees its model, and the requested one loads. No request that arrives after a switch overtakes it.
`POST /v1/crit/load` loads a model ahead of its first request.

Each switch prints where its seconds went, on stderr:

    crit serve: switched to qwen4-35b-a3b@NVFP4 in 10.9 s: closed the last engine 1.0 s, freed its model 0.0 s, model
    files 0.0 s, engine 9.3 s, warm; plugins 8.7 s, settle 0.2 s, resolve 0.1 s, checks 0.1 s; plugins: qwen4-exp-model
    8.7 s, grouped-experts 0.0 s, softmax-attention 0.0 s

`GET /health` carries the last one as `last_switch` (`model`, `from`, `seconds`, `close_seconds`, `free_seconds`,
`model_files_seconds`, `engine_seconds`); `/metrics` has `crit_serve_model_switch_seconds_total` and
`crit_serve_last_switch_seconds`. A switch is short when the start is [warm](#the-start) and the package's decisions
record answers its decisions.

### Unloading the engine

| Request | Effect |
| --- | --- |
| `POST /v1/crit/unload` | Frees the engine's weights in host and device memory without stopping the server, once the requests it runs are done. With `{"model": NAME}`, only that model's engine. Answers `{"object": "crit.unload", "unloaded": true, "engine": ...}`; `unloaded` is false when no engine was loaded |
| `POST /v1/crit/load` | Loads `{"model": NAME}`, or the default model with an empty body, and answers once it is loaded, with `"object": "crit.load"` |

The next request loads the engine again. Both need the API key when one is set, and wait in the
[queue](#a-busy-engine) as a request does; only a load counts toward its limits. `--idle-unload SECONDS` unloads an
engine nobody uses, and `/api/chat` clients unload through [`keep_alive`](#other-api-dialects). While the engine is
unloaded, `/health` and the `/v1/models` cards report `loaded` false, `/health?ready=1` is a 503 and `/api/ps` lists no
model. The host process stays, with what the engine's `close()` does not release (its CUDA context, for example), and so
does the machine's engine lock.

## Endpoints

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | `{"status": "ok", "ready", "loaded", "engine", "max_concurrent_requests", "engine_telemetry"}` (with API keys, a request without one gets only `status` and `ready`). `engine_telemetry` is the loaded engine's work so far by section ([facts and telemetry](PLUGINS.md#facts-and-telemetry)). 503 when the runtime is blocked, and with `?ready=1` also while `ready` is false. No key needed |
| `GET /v1/models`, `GET /v1/models/{id}` | The served models, the default first: a run's sealed candidates, an engine's routes or the catalog's names, each with `label`, `display_name`, `context_length` (also as `max_model_len`), `default`, `loaded`, `capabilities`, `supported_sampling_parameters`, `limits`, `max_concurrent_requests` ([concurrent requests](#concurrent-requests)) and `engine_facts` ([facts for Eval](#engine-facts-and-plain-decoding)) |
| `POST /v1/chat/completions` | Chat completion, JSON or server-sent events |
| `POST /v1/completions` | [Raw-prompt completions](#raw-prompt-completions) for packages declaring `completion-v1`, JSON or server-sent events |
| `POST /v1/crit/score` | [Fixed-text scores](#fixed-text-scores) for packages declaring `chat-score-v1` |
| `POST /v1/crit/abort` | Cancels chat, score, load and tokenize requests in flight by [request id](#request-ids-and-aborting-requests) |
| `POST /v1/crit/unload`, `POST /v1/crit/load` | [Unload the engine's weights, or load a model](#unloading-the-engine), without stopping the server |
| `POST /tokenize`, `/detokenize`, `/apply-template`, `/v1/messages/count_tokens` | The engine's [tokenizer and chat template](#tokenizing) for packages declaring `chat-tokenize-v1` |
| `POST /v1/messages` | The same engine through the [Anthropic Messages API](#other-api-dialects) |
| `POST /v1/responses` | The same engine through the [OpenAI Responses API](#other-api-dialects), statelessly |
| `GET /`, `/api/version`, `/api/tags`, `/api/ps`; `POST /api/chat`, `/api/generate`, `/api/show` | The same engine through the [`/api/chat` API](#other-api-dialects) |
| `GET /metrics` | [Prometheus metrics](#metrics) of the server |

`HEAD` on any `GET` path returns the status and headers without the body. Any other method is a 405 with an `Allow`
header on a known path and a 404 elsewhere. Request bodies come with `Content-Length` or `Transfer-Encoding: chunked`,
from 1 byte to 8 MiB (`/v1/crit/load` and `/v1/crit/unload` also take none); a body outside that is a 400 (413 over
8 MiB) and closes the connection. Every error comes in the path's own dialect.

Endpoints clients look for beside chat are a 404 with code `not_supported` and a message naming the endpoint:
`/v1/completions` for a package without `completion-v1`; embeddings and reranking (`/v1/embeddings`, `/v1/rerank`,
`/v2/rerank`, `/rerank`, `/v1/score`), which need a separate embedding server; and `/v1/audio/*`, `/v1/images/*`,
`/v1/moderations`, `/v1/files` and `/v1/batches`. Other unknown paths are a 404 `not_found`.

`/health`'s `ready` is true while an engine is loaded and no switch, reload or retire is under way. After a failed
request retires the host it stays false until the next request loads the engine again, which the server does not do on
its own: use `?ready=1` to wait out a switch or reload, not to hold back all traffic.

A model card's `limits` states what a request is held to: `context_length`, `max_output_tokens`
(`context_length - 1`), `max_body_bytes` (8 MiB, images included), `max_stops` and `max_stop_bytes` (16 strings of 256
bytes), `max_tools` (128 functions), `max_top_logprobs` (20) and `max_reply_characters` (65536: a reply's text and tool
calls together, its reasoning apart; a longer reply fails).

With `--workspace`, `model` selects a candidate by `RUN_ID/CANDIDATE_ID` or `CANDIDATE_ID`, and any other name
(`"default"`, `"gpt-4o"`) the default; an unknown candidate is a 404, one that fails verification a 409. With `--engine`
it names a [route](#an-engine-of-routes) and with `--models` a [catalog entry](#several-models-on-one-server).

| Field | Behavior |
| --- | --- |
| `messages` | Optional leading `system`/`developer` messages (merged into one `system`), then user/assistant turns ending with user, or with the assistant message a request [continues](#continuing-the-final-message). Consecutive same-role turns are joined with a blank line. A `system` or `developer` message after the first turn becomes user text marked `System: ` in its place. Content is a string or ordered `text`/`image_url` parts; images require `chat-images-v1` |
| `continue_final_message`, `add_generation_prompt` | Extensions to the OpenAI API: `true` with `false` [continues](#continuing-the-final-message) the final assistant message, for packages declaring `chat-continue-v1`; one without the other is a 400 |
| `max_tokens`, `max_completion_tokens` | Output cap, 1 to `context_length - 1`; default 1024 or less to fit. At or above `context_length` it is [fitted](#fitted-output) for packages declaring `chat-fit-output-v1` |
| `thinking_budget_tokens` | An extension: the reasoning tokens a reply may write, for packages declaring `chat-thinking-budget-v1` ([thinking budget](#thinking-budget)) |
| `stream`, `stream_options.include_usage` | SSE: role chunk, text chunks, finish chunk, optional usage chunk, `[DONE]`; `: ping` comments while the engine is quiet ([keep-alive pings](#keep-alive-pings)). Any other `stream_options` key is a 400 (ignored with `--lenient`) |
| `stop` | Up to 16 strings of at most 256 UTF-8 bytes, in every dialect. Text before the first completed stop returns with `finish_reason: "stop"`; the turn is cancelled, the engine stays loaded. With tools, stops are matched in the text only ([tool calls](#tool-calls)) |
| `include_stop_str_in_output` | An extension to the OpenAI API: `true` keeps the stop string that ended the reply at the end of its text, streamed as its last piece; default `false` |
| `n` | Must be 1; omitted or null keeps 1 |
| `response_format` | `text`, `json_object` or `json_schema` ([structured output](#structured-output)); with tools only when `tool_choice` is `none` |
| `structured_outputs` | An extension: one of `regex`, `choice`, `grammar` or `json` ([structured output](#structured-output)), also as `guided_regex`, `guided_choice`, `guided_grammar` and `guided_json`; with tools only when `tool_choice` is `none` |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`, `min_tokens` (an extension: no stop token before that many tokens) | Per-request overrides when the package declares support for that field. Omitted or null fields take the model's own sampling: the run's frozen recon's, else `generation_config.json`'s where the model samples by default (`do_sample`), greedy where it does not. A request with `temperature` 0 is greedy and takes none of them. A `seed` repeats its reply, except on an engine that chooses its [draft widths](PLUGINS.md#captured-rounds) from earlier requests |
| `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` (extensions) | The DRY repetition penalty of [Core's sampling law](../inference/core/src/sampling/README.md#dry), where the package declares `sampling:dry`. `dry_multiplier` ≥ 0 (0, the default, is off), `dry_base` ≥ 1 (1.75), `dry_allowed_length` ≥ 1 (2), `dry_penalty_last_n` -1 (every token, the default), 0 (off) or a window; `dry_sequence_breakers` up to 64 strings of 1 to 64 characters, default `"\n"`, `":"`, `"\""`, `"*"` |
| `typical_p`, `tfs_z`, `mirostat`, `xtc_probability` | Samplers crit's sampling law does not have: the value that turns one off (1, 1, 0 and 0) is a no-op, any other valid value a 400 |
| `tools`, `tool_choice`, `parallel_tool_calls` | [Function calls](#tool-calls) for packages declaring `chat-tools-v1`; `tool_choice` `auto` or `none`, and `required` or a named function for packages that also declare `chat-tool-choice-v1` ([forced calls](#forced-calls)) |
| `logprobs`, `top_logprobs` | [Token log-probabilities](#token-log-probabilities) for packages declaring `chat-logprobs-v1`: every token's own and up to 20 alternatives. Not with `stop` |
| `prediction` | OpenAI's predicted output, `{"type": "content", "content": TEXT}` (or a list of text parts): the reply the client expects ([predicted output](#predicted-output)) |
| `chat_template_kwargs`, `reasoning_effort` | [Thinking controls](#thinking-controls) for packages declaring `chat-template-kwargs-v1` |
| `chat_template` | An extension vLLM shares: a Jinja [chat template](#chat-templates) this request renders with in place of the model's own, for packages declaring `chat-request-template-v1`; otherwise a 400, also with `--lenient`. At most 1 MiB |
| `crit` | crit's own extension. `{"decode": "plain"}` decodes one token per target pass, without drafting ([plain decoding](#engine-facts-and-plain-decoding)). `{"timeout": SECONDS}` lowers this request's `--timeout`: a turn that runs out is a 504. `{"prompt_cache": false}` has the engine compute every prompt token, whatever its [prompt cache](PLUGINS.md#the-prompt-cache) holds, as a measured request must |
| `priority` | An extension: an integer, default 0. Requests waiting for the engine go lower values first, then in arrival order, among requests for the same model: a request never moves ahead of a queued model switch, nor a switch ahead of requests queued before it. A running request is never preempted. Other dialects and fixed-text scores wait at 0 ([Core's rule](../inference/core/src/runtime/README.md#request-priority)) |

A field that needs a capability the package does not declare is a 400 `unsupported_parameter`, and an unknown parameter
a 400, unless the server runs with [`--lenient`](#lenient-requests). Only client metadata (`user`, `metadata`, `store`,
`service_tier`, `prompt_cache_key`, `prompt_cache_retention`, `safety_identifier`) is ignored and listed in
`X-Crit-Ignored-Parameters`. `audio`, `modalities` and legacy `functions`/`function_call` are a 400 unless null.

Responses carry `usage` and `crit_telemetry` (a stream's usage chunk carries both):

| Field | Meaning |
| --- | --- |
| `usage.prompt_tokens_details.cached_tokens` | Prompt tokens the engine did not compute |
| `prefill_tokens`, `prefill_ms`, `decode_tokens`, `decode_ms` | Each phase's timed tokens and milliseconds, null for a phase the engine did not measure ([response and telemetry](#response-and-telemetry)); its rates and the time to first token come beside them |
| `tokens_per_round`, `accepted`, `drafted` | Output tokens per target pass, and the drafts accepted and made in each round |
| `verify_ms`, `draft_ms` | Device time in verify passes and draft steps |
| `expert_reads`, `expert_hits` | The decode's routed expert reads, and those the device's expert cache served |
| `passes` | The passes over each canvas, from a model that writes canvases |
| `prediction_drafted`, `prediction_accepted` | Drafts taken from the request's `prediction`, and those the model confirmed |

### Errors and cancellation

Errors use the OpenAI shape, `type` `server_error` from 500 up and `invalid_request_error` below: a timeout is a 504, a
stopping or blocked engine a 503, an engine failure a 500 (the next request reloads). A prompt that, with `max_tokens`,
does not fit `context_length` is a 400 `context_length_exceeded` in OpenAI's words, which clients match to compact the
conversation. A stream has sent its headers before the engine sees the prompt, so an engine error there is an error
event before `[DONE]`: the `error` object a response would carry.

Closing the connection cancels the turn, streaming or not, and takes a waiting request out of the queue. Clients must
therefore keep both directions open until the response completes: a clean TCP EOF counts as a close, so half-closing the
sending side cancels too. Over HTTPS any bytes a client sends while its request runs cancel the turn, since they cannot
be told from a close. A proxy in between must pass the disconnect on, and a UI that only stops displaying text has
cancelled nothing; a client can also [abort by id](#request-ids-and-aborting-requests).

A cancelled turn has one second, fixed, to settle, counted from the cancel. An engine that settles keeps its weights;
one that does not is retired, and the next request loads it again. So **every prompt chunk, at the full context, and
every decode step must finish in well under a second.** `crit run serve --check` measures this with one request at the
run's full context (`CRIT_CORE_STEP_PROBE`) and fails `full_context_prompt_step` when:

- the slowest prompt step takes the grace or longer;
- no step finishes for 600 seconds, or the measured prefill rate, projected after 30 seconds, cannot finish the prompt
  within the attempt's deadline (`prefill too slow, about N tok/s`);
- on a host whose GPU watchdog resets a GPU after a long step (Windows' TDR, native or WSL:
  `crit_core.machine.step_time_limit()`, 1.5 s at Windows' default), the prompt's last step, projected from its first
  eighth, passes that limit. The check then names `prefill_chunk` and the prompt spans, and never runs that step.

crit serve prints one line on stderr whenever it retires or closes an engine host, saying why. After a failed or
interrupted command it retires the host before the next request runs, and a retirement it cannot prove blocks further
requests ([ownership and recovery](#ownership-and-recovery)).

### Lenient requests

Chat UIs often send fields an engine does not apply. `crit serve --lenient` ignores them instead of answering 400,
lists each in `X-Crit-Ignored-Parameters` and logs each once:

- unknown top-level keys (in every dialect), `stream_options` keys and `/api/chat` `options`;
- sampling fields the package does not declare, and the extra samplers when not off;
- [thinking controls](#thinking-controls) the package cannot apply.

Values crit knows are still checked (`top_p: 1.5` is a 400), and only names of 1 to 64 letters, digits, `_`, `.` or `-`
are ignored. Fields that change what the reply is stay refused: `functions`, `function_call`, `audio`, `modalities`,
`n` above 1; tools, images, `logprobs`, `response_format`, `chat_template` and a forced `tool_choice` without the
package's capability; Anthropic's `mcp_servers` and `container`; `/api/generate`'s `raw` without `completion-v1`,
`suffix`, `template` and `context`. `POST /v1/crit/score`, `crit run ... eval` and `crit run measure` are always strict.

### Session loop guard

An agent resends its whole conversation every turn, so an agent stuck in a loop shows it in its request.
`crit serve --loop-guard ACTION` reads the assistant turns since the last user message (tool results are not user
turns; the last 16 at most) of every chat request, in each dialect, and finds a loop by one of three signs, each
`--loop-repeats` times (default 3, at least 2):

| Sign | The last turns |
|------|----------------|
| `repeated_call` | make the same tool calls (names and arguments, keys in any order) with the same results |
| `cycle` | repeat a cycle of 2 or 3 different turns (calls with their results, or text) |
| `repeated_text` | are text of 40 or more characters without calls whose character 4-grams overlap by 80 % or more |

A call whose results change is progress, not a loop (polling a job until it ends), and nothing reads a tool's name or
what its arguments mean. `ACTION` is what a request with a loop gets:

| Action | The request |
|--------|-------------|
| `stop` | Answered without running the engine: an assistant message saying the session repeats itself, `finish_reason` `stop`, no usage |
| `hint` | Run with a system message after its last one telling the model it repeats itself (user text marked `System: `, as `messages` describes); a request that [continues](#continuing-the-final-message) its final message runs as sent |
| `context-error` | Refused as a full context: 400 `context_length_exceeded` on `messages`, which agent clients answer by compacting their history |

The reply carries `X-Crit-Loop: SIGN; repeats=N; action=ACTION`, and the server logs each loop it finds. The default,
`off`, reads nothing.

### Fitted output

Agent clients (Claude Code, Cline, Aider) send the largest output budget a model allows. For a package declaring
`chat-fit-output-v1`, a `max_tokens` at or above `context_length` is fitted instead of refused, in every dialect: the
engine generates at most the room its prompt leaves in the context and finishes with `length` when it fills it. The
reply carries that cap in `X-Crit-Max-Tokens-Applied` (a stream cannot, since its headers are sent before the engine
counts the prompt). A prompt that fills the context by itself is still refused, and a cap below `context_length` is
never changed.

### Predicted output

A client that knows most of the reply in advance (an edit of a file it holds, a reformatted document) sends it as
OpenAI's `prediction`: `{"type": "content", "content": "..."}`. An engine whose drafter drafts from it (the fact
`draft:prediction`: [mtp-decode](../inference/techniques/speculation/mtp-decode/README.md#a-predicted-reply)'s copy
drafts) proposes its tokens as drafts, and the model's own pass verifies each one. So a prediction only changes how many
passes the reply takes, down to about one per `draft width + 1` tokens: a greedy reply keeps its exact tokens, a sampled
one its law, though one seed can then draw other tokens. Plain decoding, structured output and forced tool calls draft
nothing from it, and an engine without such a drafter ignores it, so a client can always send it.
`usage.completion_tokens_details` counts `accepted_prediction_tokens`, which are part of the reply, and
`rejected_prediction_tokens`, which are not.

### A busy engine

Requests the engine cannot take yet wait in a queue, in arrival order or by `priority`. A request that finds
`--max-queue` requests already waiting (64 by default), or that waits longer than `--queue-timeout` (no limit by
default), is refused before the engine sees it, with `Retry-After: 1` and in its API's words for a busy server: a 429
`rate_limit_exceeded` for OpenAI clients and `/v1/crit/score`, a 529 `overloaded_error` for Anthropic clients, a 503
for `/api/chat` clients. A stream sends its status only once the engine takes the request, so a refused stream gets the
same. `--timeout` starts when the engine takes the request. `crit run ... eval` serves without either limit.

### Keep-alive pings

A stream that has sent nothing for `--sse-ping-interval` seconds (default 15; 0 turns pings off) gets a keep-alive ping,
so that proxies and clients with idle timeouts do not close it while a model loads or a long prompt prefills. OpenAI
streams, Responses included, get the SSE comment `: ping`, which SSE clients skip; Anthropic streams get Anthropic's
`event: ping`; the newline-delimited JSON of `/api/chat` has no such line. Pings go out between whole events, from the
moment the engine takes the request: one still [waiting](#a-busy-engine) has no status yet. `crit run ... eval` and
`measure` serve without them, and Eval's [request
bound](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#engines-behind-a-server) counts a ping as no
answer.

### Request ids and aborting requests

Every response carries `X-Request-Id`, crit's own id of the request (32 hex digits), and every error body and stream
error the same id as `request_id`. A chat request the engine failed keeps its records under `requests/<request_id>/` in
the runtime directory ([ownership and recovery](#ownership-and-recovery)). A client's own `X-Request-Id` (1 to 128
visible ASCII characters) is logged next to crit's id and can name its request for an abort.

`POST /v1/crit/abort` (behind the API key when one is set) cancels chat, score, load and waiting tokenize requests, one
by `{"request_id": ID}` (crit's id, or the client's, which works before any of the response has arrived) or every one by
`{"all": true}`. The aborted client gets a 499 `Request cancelled`, a running stream as its last event before
`[DONE]`; otherwise an abort does what a [closed connection](#errors-and-cancellation) does. The answer is
`{"object": "crit.abort", "found": true, "request_ids": [...]}`; an id no request in flight has is `"found": false`,
not an error.

### Images

Packages declaring `chat-images-v1` accept ordered text and image parts:

```json
{"role":"user","content":[{"type":"text","text":"Describe this image."},
 {"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail":"auto"}}]}
```

`detail` is `auto`, `low` or `high`. `url` is a base64 `data:image/...` URL: Core's adapter fetches nothing, so an
HTTP(S) URL is a 400, and crit serve opens no file path a client sends. The 8 MiB body limit holds for images too.

An engine takes images when its model plugin provides `inputs:images` and implements `prepare(ids, images, cancelled)`
([the model plugin](PLUGINS.md#the-model-plugin)). A model plugin over the models core has it from its layout's image
block ([image-rows](../models/techniques/inputs/image-rows/README.md)), for the checkpoints that carry the encoder, and
resizes, rescales and cuts an image into patches as the checkpoint's processor config says. A PNG is decoded without a
dependency beyond torch, any other format through Pillow where it is installed. A prompt with images is neither answered
from the prompt cache nor kept in it.

### Tool calls

`chat-tools-v1` supports up to 128 functions with unique names and 128 calls per reply. Assistant history carries
`tool_calls` with JSON-string `function.arguments`, and each call needs exactly one `role: "tool"` message with its
`tool_call_id` before the next turn. The API never executes tools itself.

A reply with calls has `message.tool_calls`, `finish_reason: "tool_calls"` and, without text, `content: null`. **Act
only on the calls of a `"tool_calls"` finish.** A reply `max_tokens` cuts inside a call returns it with the arguments
written so far and `finish_reason: "length"`. Unknown functions, invalid JSON arguments and replies violating
`tool_choice` fail rather than come back as usable calls. `parallel_tool_calls: false` permits at most one call.

With `chat-tool-stream-v1`, a stream sends each call's `index`, id, type and name once, then its arguments in
fragments; calls may interleave by index. Without it, tool calls arrive as a single delta when the reply ends. Deltas
are provisional until the finish chunk: an invalid final call ends the stream with an error.

`strict: true` requires `chat-tools-strict-v1` and `parameters` in Core's [supported subset](#structured-output),
`additionalProperties: false` included; an unsupported schema is a 400 `unsupported_schema`. The arguments are then
constrained while they are written, as compact JSON in the schema's declaration order. Core's adapter does not declare
it: under `auto` its reply is free text, which no grammar of calls covers.

Stop strings are matched in the reply's text, never in a call's arguments. One that completes ends the turn there: the
reply keeps the text and the whole calls written before it. While calls may be made a stop therefore needs
`chat-tool-stream-v1`. `response_format` and `structured_outputs` apply to a request with tools only under
`tool_choice: "none"`.

### Tool calls from the chat template

Core's adapter needs no model-specific code for tools: it renders `tools` and the tool history with the model's own chat
template, splits the reply into content and calls with `crit_core.text.ToolCallParser`, and streams each call as the
model writes it. A block that names no offered function, or a second call under `parallel_tool_calls: false`, stays in
the content as written; one that has begun streaming as a call and closes without parsing fails the reply.

The call syntax is the one the template teaches when crit registers it (`crit_core.text.templates_tool_format`). crit
registers only syntaxes several model families share: Qwen3-Coder style `<function=...>` blocks, Hermes-style JSON in
`<tool_call>`, the Mistral tokenizer family's `[TOOL_CALLS]NAME[ARGS]{...}` and the Gemma models'
`<|tool_call>call:NAME{key:VALUE}<tool_call|>`. For another one the engine package carries the parser, never crit: a
`crit_core.text.ToolFormat` as `ResidentChat.tool_format`, with a `stream` function if its calls should stream.

A marker that is a single special token in the tokenizer is matched as that token, so ordinary text spelling it stays
content; other markers are matched as text. `ToolFormat(..., delimiters="text")` and `ReasoningFormat(...,
delimiters="text")` match every marker as text.

#### Forced calls

Core's adapter forces calls (`tool_choice` `required` or a named function, Anthropic's `any` and `tool`) for every
engine whose tokenizer's bytes Core can match (`crit_core.engine.constrains`), when crit registers the call syntax and
the tokenizer spells its markers as text (`crit_core.serving.forces_calls`); such a package declares
`chat-tool-choice-v1`, and any other answers these choices with a 400. The reply is then kept to a grammar
(`crit_core.text.tools.call_grammar`) of nothing but calls, in the template's syntax:

- calls to an offered function, or only to the named one; one call, or with `parallel_tool_calls` one or more;
- arguments shaped by the function's `parameters` as far as their structure goes: declared properties in their order
  (the required ones always, no others), their types, `enum` and `const`, array items, and any JSON value where the
  schema says no more (`$ref`, `anyOf`). For `<function=...>` blocks a parameter's value is text unless its schema
  declares another type;
- no text or string holding the marker that would end the block early (`</tool_call>`, `</parameter>`);
- reasoning first, in the template's markers, when the tokenizer spells them as text. Where the prompt opens the
  reasoning and no grammar can write its closing marker, the request is refused.

### Reasoning

Reasoning models write their thinking between markers before the reply. crit serve returns it apart: as the message's
`reasoning_content`, and as `delta.reasoning_content` chunks before the content when streaming. The markers are those of
the model's chat template (`crit_core.text.reasoning`: `<think>...</think>`, which several model families share, and the
Mistral tokenizer family's `[THINK]...[/THINK]`); a package whose model writes others sets
`ResidentChat.reasoning_format` to a `crit_core.text.ReasoningFormat`, or `False` to leave the reasoning in the reply. A
model whose reply is a run of headed messages names the headers of its other messages as the format's `headers`, which
the reply text then drops.

Reasoning starts where the reply starts; a marker later in the reply is reply text. A reply cut before the closing
marker is all reasoning, a valid completion with empty content. Tool calls are parsed from the reply only.

In a conversation an assistant message may give its reasoning back as `reasoning_content` or `reasoning`; both with
different text is a 400. `--reasoning-alias` returns it as `reasoning` too. It is off by default, since a client that
reads both fields, as crit Eval does, would read the reasoning twice.

### Thinking controls

Hybrid reasoning models turn thinking on or off, or set its effort, through a variable of their chat template:
`enable_thinking` (Qwen3, GLM) or `thinking` (DeepSeek-V3.1, Granite), booleans, and `reasoning_effort` (gpt-oss,
Qwen3.8), `low`, `medium` or `high` and, where the template takes them, `minimal`, `xhigh`, `max` or `no_think`. Core's adapter
declares `chat-template-kwargs-v1` and a capability for each variable the templates read. Each dialect's control then
sets them for one request, over the variables the candidate's configuration freezes:

| Dialect | Control | Sets |
| --- | --- | --- |
| OpenAI | `chat_template_kwargs` | The variables it names, each a declared one with a value it takes |
| OpenAI | `reasoning_effort` | `none` turns thinking off; `minimal` (as `low`), `low`, `medium`, `high` and `xhigh` (as `high`) turn it on at that effort |
| OpenAI Responses | `reasoning.effort` | As `reasoning_effort`, which it becomes |
| Anthropic | `thinking.type` | `enabled` and `adaptive` turn thinking on, `disabled` and `between_tools` off; with thinking on, `budget_tokens` is the [thinking budget](#thinking-budget) for packages declaring `chat-thinking-budget-v1`. Otherwise it and the other fields are not applied and are listed in `X-Crit-Ignored-Parameters` |
| Anthropic | `output_config.effort` | `low`, `medium`, `high`, `xhigh` and `max` (both as `high`) turn thinking on at that effort |
| `/api/chat` | `think` | `true` and `false` turn thinking on and off; `low`, `medium` and `high` turn it on at that effort |

An effort sets `reasoning_effort` when the template reads it, and the switch. Turning thinking off sets the switch, or
`reasoning_effort` to `no_think` where the template takes that (Hy4.1-flash). A template with neither always thinks, so turning thinking off there is a 400, as is a variable the package does not declare, a value it
or the table does not take, and two fields setting one variable differently. For a package without
`chat-template-kwargs-v1`, OpenAI's two fields are a 400 and the Anthropic and `/api/chat` controls are ignored and
listed. [`--lenient`](#lenient-requests) ignores and lists the ones a package cannot apply in every dialect. A request
without controls sets no variable.

### Chat templates

An engine renders a conversation with the model's chat template (for a family whose checkpoints carry none, the one crit
ships). `crit serve --chat-template FILE` renders every chat request with another Jinja template, and a request's own
`chat_template` wins over both. That template then decides the prompt, the formats [tool
calls](#tool-calls-from-the-chat-template) and [reasoning](#reasoning) are parsed in, and what `/tokenize` and
`/apply-template` render. The capabilities and variables on `/v1/models` stay those of the model's own templates: a
variable only another template reads cannot be set, and a template that teaches calls on a model whose own does not
offers no tools. A file that does not compile stops crit serve's start; a request's is a 400. A package without
`chat-request-template-v1` refuses chat requests that carry a template, and all of them under `--chat-template`.

Eval's measurements never depend on the template crit serve renders with: to a server whose model declares
`chat-request-template-v1`, crit Eval sends every chat request with the template its data was prepared with.

### Thinking budget

A reasoning model can think until `max_tokens` runs out and never answer. OpenAI's `thinking_budget_tokens` (an
extension) and Anthropic's `thinking.budget_tokens`, with thinking on, cap the reasoning for packages declaring
`chat-thinking-budget-v1`, which Core's adapter does where its chat templates teach a reasoning format. At the budget
the reply gets the format's closing marker, as the model would write it, and the engine goes on from there. The answer
still counts toward `max_tokens`, so leave it room, and the continuation reads the reply so far again, which its decode
time includes. A budget with images, `logprobs` or a forced tool call is refused. Eval sends no budget.

### Token log-probabilities

With `logprobs: true` a reply's `choices[0].logprobs.content` lists every token the model generated, reasoning and
tool-call tokens included, the stop token that ended the reply left out. Each entry is OpenAI's `{token, logprob, bytes,
top_logprobs}` with `crit_token_id`, the token's id in the model's tokenizer; `top_logprobs` holds the 0 to 20 most
likely tokens at that position. `bytes` are the token's UTF-8 bytes; `token` is their text, with U+FFFD where a token
ends inside a character. Values are natural-log, of the raw logits before temperature, penalties, bias and constraints;
a zero probability reads as -9999. In a stream the entries arrive with the finish chunk. A request with `stop` strings
is refused, since its turn is cancelled before the engine reports its tokens.

### Fixed-text scores

`POST /v1/crit/score` scores fixed text through the engine's own serving paths, for packages declaring `chat-score-v1`.
Eval's quality gate uses it ([crit Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md)). A score runs
alone on the engine and is not streamed.

| Field | Meaning |
| --- | --- |
| `model`, `prompt_ids`, `continuation_ids` | The model, and the text as the model's tokenizer numbers it |
| `top_logprobs` | Alternatives per row, 0 to 20 |
| `prompt_rows` | `false`: `prompt` comes back empty, and the engine only prefills the prompt, as for a reply |
| `format` | `"packed"`: each part as `{"count", "alternatives", "tokens", "logprobs", "top_tokens", "top_logprobs"}`, base64 of little-endian arrays, tokens int32, log-probabilities float32, alternatives row by row |
| `decode_via_prompt` | Debug, for an engine with that [fact](#engine-facts-and-plain-decoding): each continuation row is computed as a one-token prompt chunk with the prompt rows' arithmetic, never in a captured round |
| `prefill_continuation` | Debug, for an engine with that fact: the continuation rows come from one prefill of prompt and continuation, chunked as a `decode_via_prompt` decode runs it. Not together with it |

The reply's `prompt` holds one row per prompt position after the first, from one prefill as the engine prefills a
request, and `continuation` one row per continuation token, decoded after that prefill with every step forced to the
continuation (a speculative engine accepts a draft only while it equals the continuation). The first continuation row
comes from the prefill's last position. Rows are `[token, logprob, [[token, logprob], ...]]` with ranked alternatives,
natural-log, of the raw logits; `crit_telemetry` holds `prefill_ms` and `decode_ms`. Where decoding and prefilling
disagree, crit smoke uses the two debug options to tell rounding between two arithmetics from a fault ([rounding or
fault](../smoke/README.md#rounding-or-fault)).

### Raw-prompt completions

`POST /v1/completions` is OpenAI's legacy completions endpoint, for packages declaring `completion-v1` (Core's adapter
does for any text-only decoder): the engine continues the prompt without the chat template, a system message or tools.
The reply is all the text the model writes, with no reasoning split from it, and may be empty.

| Field | Behavior |
| --- | --- |
| `prompt` | One prompt: a string, encoded with the tokenizer's special tokens (the BOS its post-processor adds, once when the text already starts with it; control-token text reads as those tokens), or a list of token ids, sent as given; either may come as a list of one. Several prompts are a 400 |
| `max_tokens`, `stop`, `include_stop_str_in_output`, sampling fields, `crit`, `priority` | As in [chat](#endpoints), a `max_tokens` at or above `context_length` [fitted](#fitted-output) for packages declaring `chat-fit-output-v1` |
| `stream`, `stream_options.include_usage` | SSE of `text_completion` chunks: text chunks, finish chunk, optional usage chunk, `[DONE]`; `: ping` comments while the engine is quiet ([keep-alive pings](#keep-alive-pings)) |
| `logprobs` | An integer, 0 to 20, for packages declaring `chat-logprobs-v1`: the choice's `logprobs` is `{tokens, token_logprobs, top_logprobs, text_offset}`, with alternatives as `{text: logprob}`. Unlike chat, the stop token that ended the reply is listed too, though its text is not in the choice's. When streaming they arrive with the finish chunk. Not with `stop` |
| `echo` | The choice's text starts with the prompt's. With `logprobs` the prompt's tokens come first, the first with `null` values, the others from the engine's [score path](#fixed-text-scores), so the package must also declare `chat-score-v1`. This is how lm-eval's `local-completions` scores a continuation (`echo`, `logprobs: 1`, `max_tokens: 1`). Not with `stream` or `stop` |
| `suffix` | 400 `unsupported_parameter`: crit has no fill-in-the-middle |
| `n`, `best_of` | Must be 1; omitted or null keeps 1 |

Other fields, `messages` and `response_format` among them, are unknown parameters. The rest (usage, telemetry, context
errors, request ids, the queue) is as in chat.

### Engine facts and plain decoding

While an engine is loaded, its `/v1/models` card carries `engine_facts`, what the engine reports about itself, each only
when it is in a valid form; `null` when the model is not loaded or reports none:

| Fact | Meaning |
| --- | --- |
| `speculative`, `plain` | Whether it drafts, and can also decode without drafting |
| `draft_width`, `draft_bytes_per_step`, `drafts_per_pass`, `draft_ms` | Its draft width, and a draft step's bytes, drafts (1 by default, a block drafter's whole block) and time |
| `bytes_per_pass`, `host_bytes_per_pass` | Bytes one model pass reads, and the part from host memory (`{"link", "cpu"}`) |
| `kv_bytes_per_token` | Device bytes one more token of context takes in the KV pools |
| `prompt_activations` | The activation format of the quantized matrices' prompt GEMMs, `bf16`, `fp16_acc`, `fp8`, `stored` or `pair` (each row the sum of two in the stored format): for all, per stored format, or as shares of a format's FLOPs |
| `prompt_cache` | `false` when the engine keeps no prompt cache |
| `plugins`, `kernels` | The plugin filling each slot; each kernel with how it was built (`tuned`, `built` or `fallback`), its tuning file and, for a fallback, why ([kernels and plugins](PLUGINS.md#kernels-and-plugins)) |
| `exactness` | The [exactness](PLUGINS.md#exactness) levels the configuration asks per phase, and the lowest its plugins keep |
| `matrices`, `spec_prices` | The matrix shapes the projections loaded, which `crit kernels sweep --matrices` tunes for; the prices crit Eval sizes the engine by |
| `plain_steps` | The paths (`rounds`, `prompts`, `canvases`) that run through `step()` on a GPU where a captured graph would, with the reasons: a [fallback](RUN_RECORDS.md#fallbacks) |
| `decode_via_prompt`, `prefill_continuation` | Whether [scores](#fixed-text-scores) take these debug options |

`"crit": {"decode": "plain"}` decodes one token per target pass on an engine declaring `chat-plain-v1`, which is how
Eval compares speculative output with plain greedy on the served engine. `"crit": {"prompt_cache": false}`
(`chat-prompt-cache-v1`) is how Eval, crit smoke and `crit run measure` time an engine that keeps a
[prompt cache](PLUGINS.md#the-prompt-cache).

### Continuing the final message

A conversation may end with an assistant message that the model continues: a prefilled start, or a reply a client wants
to resume. OpenAI requests ask for it with `continue_final_message: true` and `add_generation_prompt: false`; an
[Anthropic](#other-api-dialects) prefill and an `/api/chat` request ending with an assistant message are continued
without a flag, as those APIs do. It needs `chat-continue-v1`, which Core's adapter declares. The chat template renders
the message left open, the response holds only the continuation, which may be empty, and the continued message counts as
prompt tokens. A continuation cannot carry `tools`, `response_format` or `structured_outputs`, which apply from the
start of a reply; a template that changes or drops the final message refuses it.

### Tokenizing

Packages declaring `chat-tokenize-v1`, as Core's adapter does, expose the engine's own tokenizer and chat template, so a
client can check a prompt against `context_length` before sending it:

| Endpoint | Body | Reply |
| --- | --- | --- |
| `POST /tokenize` | `prompt` with `add_special_tokens` (default true: the tokenizer's own special tokens, such as a BOS), or `messages` with the chat request's `tools`, `tool_choice`, `parallel_tool_calls`, `chat_template_kwargs`, `reasoning_effort`, `continue_final_message` and `add_generation_prompt` | `{"tokens", "count", "max_model_len"}`, as other servers answer |
| `POST /detokenize` | `tokens` | `{"prompt"}`, special tokens included |
| `POST /apply-template` | `messages` and the same chat request fields | `{"prompt"}`, the chat template's text, as other servers answer |
| `POST /v1/messages/count_tokens` | An Anthropic Messages request's `model`, `system`, `messages`, `tools`, `tool_choice` and `thinking` | `{"input_tokens"}`, which Claude Code reads |

Messages, tools, thinking controls and a continued final message are validated and rendered as a chat request's, so a
count is the prompt tokens that request would report. Image parts are refused. These requests run beside any generation,
never queued behind it; one for a model that is not loaded waits in the queue and loads it. A refused input is a 400, an
adapter failure a 500, and the engine stays loaded either way. A response is at most 16 MiB.

## Other API dialects

The same engine answers three more APIs, so the tools people already run need only a base URL. Every request is
translated into the chat request above and validated the same way, so the package's capabilities gate it in every
dialect, and the API keys guard every endpoint except `/health`, `/` and `/api/version`.

<a id="browsers-and-other-machines"></a>

**Browsers and other machines.** A server bound to loopback (the default) answers only a `Host` that names loopback,
so a web page whose DNS name is rebound to 127.0.0.1 cannot reach it, and a request carrying an `Origin` header other
than `--cors-origin`'s (any with `*`) is a 403: browsers send one with every cross-site request, other clients none.
A key is checked before the body is read, a body that is not JSON is a 400, and a connection that sends or reads
nothing for 120 seconds is closed. `--host ::1` listens on IPv6 loopback.

### Anthropic Messages

`POST /v1/messages` ([crit_api/anthropic.py](../api/crit_api/anthropic.py)) is the API Claude Code and the Anthropic
SDKs speak. Point them at the server (`ANTHROPIC_BASE_URL`, or the SDK's `base_url`) with the key in `x-api-key` or as a
Bearer token.

| Anthropic | Becomes |
| --- | --- |
| `system` | The leading system message |
| `text`, `image` blocks | Text and image parts |
| `thinking` blocks | The assistant turn's `reasoning_content` (signatures are ignored, `redacted_thinking` blocks dropped) |
| `tool_use`, `tool_result` blocks | Tool calls and tool messages, results before the turn's text; a result's images stay on it, and `is_error: true` puts `Error: ` before its text |
| `tools` with an `input_schema` | Functions, `strict` included |
| `tool_choice` `auto`, `any`, `tool`, `none` | `auto`, `required`, the named function, `none`; `disable_parallel_tool_use` sets `parallel_tool_calls` |
| `stop_sequences`, `temperature`, `top_p`, `top_k` | `stop` and the sampling fields |
| `output_config.format` of type `json_schema` | `response_format` |
| `thinking`, `output_config.effort` | [Thinking controls](#thinking-controls) |
| A final assistant message | Prefill, which the reply [continues](#continuing-the-final-message) |
| `max_tokens` (required) | `max_tokens`, [fitted](#fitted-output) at or above the context |

`cache_control` is dropped. `metadata`, `service_tier`, `betas` and the other service settings are ignored and listed in
`X-Crit-Ignored-Parameters`. `mcp_servers`, `container`, document blocks and Anthropic-defined tools (web search, code
execution) are a 400.

The reply is a Messages response: `thinking` (with an empty `signature`), `text` and `tool_use` blocks, `stop_reason`
`end_turn`, `max_tokens`, `stop_sequence` or `tool_use`, and `usage` with the prompt tokens the engine computed as
`input_tokens` and the ones its prompt cache served as `cache_read_input_tokens`. With `stream: true` it is the Messages
event stream, one block open at a time; `message_start`'s usage is zero, since the engine reports its token counts when
it finishes. Errors use Anthropic's shape and the type it gives each status, in a response and an `error` event alike.
A prompt over the context is an `invalid_request_error` "prompt is too long: P tokens > N maximum", the words Claude
Code compacts on. `/v1/messages/count_tokens` [counts a prompt](#tokenizing).

### OpenAI Responses

`POST /v1/responses` ([crit_api/responses.py](../api/crit_api/responses.py)) is the API Codex CLI, the OpenAI Agents SDK
and the Responses modes of LangChain and LibreChat speak, served statelessly.

| Responses | Becomes |
| --- | --- |
| `instructions` | The leading system message |
| `input`, a string or `message` items | The conversation, with `input_text`, `input_image` (by `image_url`) and `output_text` parts |
| `function_call`, `function_call_output` items | The assistant's tool calls and their results |
| `reasoning` items | The next assistant turn's `reasoning_content` (their `reasoning_text` content, else their summary) |
| Function `tools`, `tool_choice` | The same; `strict` only when the tool sets it (OpenAI's default of `true` is not assumed) |
| `text.format` | `response_format` |
| `max_output_tokens` | `max_tokens`, [fitted](#fitted-output) at or above the context |
| `reasoning.effort` | `reasoning_effort`, a [thinking control](#thinking-controls) |

`parallel_tool_calls`, `temperature` and `top_p` pass through. `store`, `metadata`, `include`, `truncation`, `user`,
`prompt_cache_key`, `prompt_cache_retention`, `safety_identifier`, `service_tier`, `stream_options`, `max_tool_calls`
and `reasoning.summary` are ignored and listed. crit serve keeps no responses: `previous_response_id`, `conversation`,
`prompt`, `background: true` and `item_reference` items are a 400, as are OpenAI's built-in tools, `input_file` parts,
`text.verbosity` and `top_logprobs`; `GET`, `DELETE` and `POST .../cancel` on `/v1/responses/{id}` are a 404
`not_supported`.

The reply is a Response with `status` `completed`, or `incomplete` with `incomplete_details.reason`
`max_output_tokens`. Its `output` holds a `reasoning` item (its `summary` is the engine's reasoning text), a `message`
item and a `function_call` item per call; `usage` counts the cached prompt tokens, and reasoning tokens and cache writes
as 0, since engines report neither. With `stream: true` it is the Responses event stream, ending in
`response.completed`, `response.incomplete` or `response.failed`, whose `error.code` is `context_length_exceeded` for a
prompt over the context (the code Codex compacts on). Other errors use OpenAI's shape.

### The `/api/chat` API

`POST /api/chat`, `/api/generate`, `/api/show` and `GET /`, `/api/version`, `/api/tags`, `/api/ps`
([crit_api/api_chat.py](../api/crit_api/api_chat.py)) are the API local chat UIs look for. `/api/version` reports
`0.12.0`, which clients compare with the server version a feature needs, and crit's own as `crit_version`. Models are
listed under the ids `/v1/models` shows, each with its package's sha256 as `digest`; `/api/ps` lists the loaded one with
its `context_length`, `size_vram` (device bytes) and `expires_at`, far in the future unless `--idle-unload` is set.

- **Loading.** A request without a `prompt` (or `messages`) loads its model and answers `done_reason` `load`; with
  `keep_alive` 0 it [unloads](#unloading-the-engine) the engine. `keep_alive` 0 on a request with a prompt unloads it
  once the reply is sent; any other value is ignored and listed.
- **`/api/chat`** takes messages (`images` as bare base64; assistant `tool_calls` with arguments as objects; `tool`
  messages matched to the latest assistant's calls in order), `tools`, `format` (`"json"`, or a JSON schema; not with
  `tools`), `think` (a [thinking control](#thinking-controls)), `logprobs` with `top_logprobs`, and `options`. A chat
  that ends with an assistant message is [continued](#continuing-the-final-message).
- **`options`**: `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `repeat_penalty`, `presence_penalty`,
  `frequency_penalty` and `num_predict` (the output cap; -1 and -2, output until the context is full, are
  [fitted](#fitted-output)) apply. Server runtime settings (`num_ctx`, `num_gpu`, `num_thread`, `mirostat`, ...) are
  ignored and listed, and an unknown option is a 400.
- **`/api/generate`** renders `prompt` (and `system`) as one user turn through the chat template. With `raw: true` it
  continues the prompt as written, as a [raw-prompt completion](#raw-prompt-completions): `system`, `images` and
  `format` are then a 400. `suffix`, `template` and `context` are refused.
- **Replies** stream by default as newline-delimited JSON objects (`message.content`, `message.thinking`,
  `message.tool_calls`, or `response` for generate), the last with `done`, `done_reason` (`stop` or `length`),
  durations in nanoseconds from the engine's own phase times, `prompt_eval_count`, `prompt_eval_cached_count`,
  `eval_count` and the [token log-probabilities](#token-log-probabilities) asked for. `stream: false` returns one
  object. Errors are `{"error": message}`, as a stream's last line too.
- **`/api/show`** reports the context length as `model_info["crit.context_length"]`, the `capabilities` (`completion`,
  `tools`, `thinking`, `vision`) and the model card's `limits`. `/api/pull` and the other model-management endpoints
  are a 404, as are `/api/embed` and `/api/embeddings`.

## Metrics

`GET /metrics` serves the Prometheus text format (behind the API key when one is set;
[crit_api/metrics.py](../api/crit_api/metrics.py)). Counters start at zero when the server starts.

| Metric | Meaning |
| --- | --- |
| `crit_serve_requests_total` | Chat and `/v1/crit/score` requests whose key was accepted and body read, by dialect (`openai`, `responses`, `anthropic`, `api_chat`, `crit` for scores) and outcome: `completed`, `rejected` (a 4xx or a full queue), `cancelled`, `timed_out` or `error` |
| `crit_serve_requests_running`, `crit_serve_requests_waiting` | Requests in flight: in the engine, and queued for it |
| `crit_serve_engine_loaded`, `crit_serve_engine_start_seconds` | The loaded run, candidate and state; the last load's [start](#the-start), labelled `cold` |
| `crit_serve_engine_loads_total`, `crit_serve_model_switches_total` | Completed engine loads, and those that replaced another model's engine |
| `crit_serve_model_switch_seconds_total`, `crit_serve_last_switch_seconds` | Seconds in [switches](#switching-models), and the last one's, labelled `model` and `from` |

Beside them come the prompt, cached-prompt and completion tokens of completed chat requests, wall seconds in requests,
uptime, and the last chat request's prefill and decode rates, time to first token and tokens per round. Fixed-bucket
histograms give percentiles:

| Histogram | Each observation | Buckets |
| --- | --- | --- |
| `crit_serve_request_queue_time_seconds` | A chat or score request the engine started: from validation until its command went to the engine | 5 ms to 2,500 s |
| `crit_serve_time_to_first_token_seconds` | A completed chat request's `ttft_ms`, which the engine times from its own admission; a client also waits the queue time | 5 ms to 2,500 s |
| `crit_serve_time_per_output_token_seconds` | A completed chat request's `decode_ms` over `decode_tokens` | 0.5 ms to 2.5 s |
| `crit_serve_e2e_request_latency_seconds` | A chat or score request's wall time after validation, every outcome: the histogram of `crit_serve_request_seconds_total` | 5 ms to 2,500 s |
| `crit_serve_request_prompt_tokens`, `crit_serve_request_generation_tokens` | A completed chat request's prompt and completion tokens | 1 to 1,000,000 |

## Structured output

`response_format` restricts the reply's bytes with Core's
[structured-output service](../inference/core/src/constraints/README.md). It needs a package declaring
`chat-constraints-v1`, and with `tools` also `tool_choice: "none"`.

- `{"type": "json_object"}`: one JSON object (surrounding whitespace allowed).
- `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}, "strict": ...}}`: compact JSON in the schema's
  declaration order, always strict. The
  [supported subset](../inference/core/src/constraints/README.md#compiling-languages-python): closed objects
  (`additionalProperties: false`), typed arrays, strings with lengths or a `pattern`, booleans, null, numbers, integers
  with both bounds, `enum`, `const`, `anyOf`, type lists, provably disjoint `oneOf` and local `$ref`/`$defs`. Anything
  else (`format`, overlapping `oneOf`, `allOf`, open objects) is a 400 `unsupported_schema` with the reason.

`structured_outputs`, an extension (OpenAI dialect only), takes exactly one of:

- `regex`: Core's byte regex over the whole reply (optional `^` and `$`; groups, `|`, `?`, `*`, `+`, `{m,n}`, `\d`,
  `\w`, `\s`, `\xHH` and classes of ASCII characters; no lookaround, backreferences or flags). `.` and classes match one
  byte, not one character.
- `choice`: a list of strings; the reply is exactly one of them.
- `grammar`: Core's line EBNF, one `name ::= expression` per line with a required `root`: JSON-quoted literals, rule
  names, byte classes, groups, `|`, `?`, `*`, `+`, `{m,n}` and `#` comments. It reads like GBNF but is not GBNF (one
  line per rule, classes match bytes), so a top-level GBNF `grammar` field is an unknown parameter.
- `json`: a JSON schema, or its JSON text, compiled as `json_schema` above.

`regex`, `choice` and `grammar` also need `chat-constraints-grammar-v1`. A source Core cannot compile is a 400
`unsupported_constraint` with the field as `param` (`"structured_outputs.regex"`) and the compiler's reason. A request
takes one constraint, and cannot also [continue](#continuing-the-final-message) a message.

The engine applies the constraint while sampling. crit serve re-checks every reply the engine ended itself and answers
500 if it does not conform (when streaming, an error event); the engine stays loaded. Replies cut by the cap or a stop
string are returned as cut.

## Core's resident adapter

crit serve runs one kind of package: a plugin package, its `plugins/` and the `configuration.json` whose `plugins`
selection fills every slot an engine fills ([crit plugins](PLUGINS.md#the-engine)). A package writes no adapter and
declares nothing: the resident host hands it to `crit_core.engine.resident(context, package)`, which assembles the
selection through Core's loader, runs the model plugin on Core's concurrent runtime and serves it as chat-resident-v1.
What it serves follows from the selection and the model's chat templates (`crit_core.engine.capabilities`). A package
that does not assemble as a whole engine is refused before anything loads (`crit_core.engine.serving_problems`).
[Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/ADAPTER.md) reaches the same engine through Core's eval-v1
adapter (`crit eval run --package DIR`).

This section is the contract between crit serve's host and that adapter, for whoever works on either side. The adapter's
side is `crit_core.serving.ResidentChat`, whose module says how it meets each part.

### Factory and lifetimes

`context.configuration` is the frozen configuration, which Core's loader passes to every plugin with the model files and
device leases of the host's model pool (`context.serving`). The plugins load their weights when the engine is built.

| Method | Contract |
| --- | --- |
| `generate(request, cancellation)` | Return the response dictionary. Poll `cancellation.is_set()` or call `cancellation.check()`. Enforce token, context, headroom and deadline limits |
| `generate_stream(request, cancellation, emit)` | The same, calling `emit` on the generation thread with each piece of accepted text (never a speculative proposal). The pieces concatenate to the final response exactly, and each reaches the client the moment it is emitted |
| `reset()` | After every generation, failed and cancelled ones included: drain queues, graphs, borrowed pointers, writes and producers; reset turn state; keep weights |
| `close()` | Drain and release engine-private resources before a switch or unload; crit releases model leases and views afterwards |
| `effective_configuration()` | What the engine actually parsed. A key of `context.configuration` that is missing or differs fails the load |

The client owns the conversation (each request carries all of it). The engine owns its tokenizer, KV and recurrent
state, scratch and graphs until a switch or failure. The model pool owns the mapped model files, the device weights and
the host-side stores plugins keep (`context.keep`, `crit_core.kept`) until that model unloads.

Engines share one process, one after another: release views, mutable globals and workers on close, and link the CUDA
runtime dynamically (shared `libcudart`), since a static one fails after another engine's has loaded. A failure in
construction, reset or close can retire the process.

### Concurrent requests

Core's adapter declares `chat-concurrent-v1`. The loaded engine exposes `max_concurrent_requests` (1 to 1024), its safe
bound for the sealed configuration and memory limits, and `create_request(request)`, which returns a distinct object
with the same methods: it shares the tokenizer and model, and keeps KV, recurrent state, scratch, random state and
prepared images private. The host admits at most that many requests, each with its own cancellation, deadline and
stream, and `crit serve --max-concurrency N` caps it lower; the others wait in the [queue](#a-busy-engine).

Clients read the capacity as `max_concurrent_requests` on each `/v1/models` card and on `/health`: 1 for a package
without the capability, `null` until a concurrent engine has loaded, since it declares its capacity as it loads.
[crit Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md#concurrency) measures concurrent
requests only above 1, and `crit run measure` sends a case of `workload.concurrency` N as N requests at once
([measured benchmarks](RUN_RECORDS.md#measured-benchmarks)).

A cancelled request leaves its peers and the weights alone. A failed cleanup, an engine failure or a request that
ignores its cancellation retires the shared process, and the other active requests fail with it. A model plugin with
mixed batches also batches the arithmetic: one step runs every scheduled request's rows and reads each weight once
([serve concurrent requests](BUILDING_ENGINES.md#serve-concurrent-requests)).

### Model access and allocation

| API | Behavior |
| --- | --- |
| `context.host("relative/model/file")` | Read-only memoryview of the model file, mapped in place after a size check (pageable). With `--verify-model`, of a hashed private copy (needs temporary disk) |
| `context.model_file(name)` | Native-loader path of the model file when `chat-model-file-v1` is declared; no copy |
| `context.limits` | Context and RAM/VRAM headroom; `kv_tokens` is the built context, `context` (when present) Eval's [basis](https://github.com/crit-labs/crit-eval/blob/main/docs/CONTEXT.md) |
| `context.drafters` | Folders of an installed engine's drafter downloads, in card order ([crit pull](#installed-engines)); empty for a run's candidate, whose configuration names its drafter. An engine exported for crit-hub loads its drafter from here when it is given one: crit serve gives every `draft_folder` option the first of them |
| `context.device(compatibility, nbytes, allocate, inputs=())` | Generation-bound lease; `lease.buffer` valid for the engine lifetime. `inputs` lists non-model files whose bytes enter the allocation |

Model identity is the full frozen path/size/SHA-256 manifest; treat model files as immutable. Device keys describe the
complete representation:

```python
compatibility = {
    "device": "backend/device-uuid/context-identity",
    "representation": "weight-bundle-and-transform-version",
    "dtype": "encoded-scalar-type",
    "quantization": "exact-format-and-parameters",
    "layout": "packing-and-strides-version",
    "shape": [1024, 1024],
    "abi": "backend-runtime-and-allocation-ABI-version",
}
```

crit adds the model manifest digest and each `inputs` file's content hash. `allocate()` returns
`crit_api.models.DeviceAllocation(buffer, nbytes, wait, free)` once the upload settles; charge actual bytes with
padding, or `nbytes=None` if only the allocator knows. `wait()` proves asynchronous uses settled; `free()` releases. A
wait, free or accounting failure quarantines ownership and retires the host. The resident caps cover pool-owned model
bytes only; the engine budgets everything else.

### Request

A `chat_request` record: `schema_version` 1, the run, chat, request and candidate ids, `package_sha256`, the UTC
creation time, the model locator and frozen manifest, the package path, the configuration, `limits` and `messages` (or
`prompt`), plus the fields of the [capabilities](#capabilities) it uses.

- Tokenize the full templated input first and reject an overflow, never truncate: raise
  `crit_core.serving.ContextExceeded` before generating.
- `limits` holds `max_output_tokens`, `kv_tokens`, `vram_headroom_bytes`, `ram_headroom_bytes` and `timeout_seconds`.
- A `crit_core.serving.RequestRejected` (ContextExceeded is one) raised before generation starts refuses the request
  with a 400, and the engine stays loaded. Any other exception fails the turn and retires the host.
- Never change the candidate's configuration or the resident defaults for a request.

### Response and telemetry

Return real identities and measured values (numbers illustrative); the host writes the record. Replies are at most
65,536 characters, tool arguments included and reasoning apart, and responses UTF-8 JSON under 1 MiB, plus 1 KiB per
output token and alternative with log-probabilities.

```json
{
  "schema_version": 1,
  "record_kind": "chat_response",
  "request_id": "COPY_FROM_REQUEST",
  "candidate_id": "COPY_FROM_REQUEST",
  "package_sha256": "COPY_FROM_REQUEST",
  "assistant": "Reply text",
  "reasoning": "Optional thinking apart from the reply",
  "telemetry": {
    "prompt_tokens": 512, "output_tokens": 128,
    "prefill_tokens": 512, "prefill_ms": 256,
    "decode_tokens": 127, "decode_ms": 3175, "decode_rounds": 40,
    "ttft_ms": 290, "missing": {}
  }
}
```

| Field | Meaning |
| --- | --- |
| `assistant` | The reply; empty only beside reasoning or tool calls, or when it continues a message or raw prompt |
| `reasoning` | The thinking apart from it (optional) |
| `tool_calls` | The calls in OpenAI's shape, arguments as a JSON string (optional) |
| `finish` | `stop` or `length`; `length` needs `output_tokens` at the cap. Without it crit serve infers `length` from the cap |
| `max_output_tokens` | The cap applied, exactly when the request carries `limits.fit_output` |
| `prompt_tokens`, `output_tokens` | The full templated input, and all generated tokens |
| `prefill_*`, `decode_*` | Tokens actually timed per phase and their milliseconds, without a reused prefix, or the first token in the decode |
| `ttft_ms` | From admission to the first emitted token |
| `decode_rounds` | Target passes after prefill (optional) |
| `accepted`, `drafted` | Per round: drafts accepted, and made (optional) |
| `verify_ms`, `draft_ms`, `expert_reads`, `expert_hits`, `passes`, `prediction_drafted`, `prediction_accepted` | As in the reply's [`crit_telemetry`](#endpoints) (optional) |

Synchronize device work at phase boundaries, exclude startup and loading, and never estimate tokens from characters. A
phase without a measurement sets both its count and time to `null` with a reason in `missing.prefill` or
`missing.decode`; a missing TTFT is `ttft_ms: null` plus `missing.ttft`. A mismatched identity, malformed output,
changed artifact, failed cleanup or violated limit fails the turn.

### Capabilities

<a id="per-request-sampling-in-cores-adapter"></a>

`crit_core.serving.capabilities` declares what an engine serves, and crit serve refuses a request that needs more.
Core's adapter declares each one where its engine can keep it:

| Capability | The request carries | The adapter |
| --- | --- | --- |
| `chat-stream-v1` | | Streams through `emit`: text, or `{"reasoning": text}`. Without it a reply streams as one chunk |
| `chat-sampling-FIELD-v1` | `sampling`, the explicit overrides under their API names | Applies them for this request, speculative decoding included. One capability per field it applies |
| `chat-template-kwargs-v1`, `chat-template-VARIABLE-v1` | `template_kwargs` | Renders with them over the configured `chat_template_kwargs`, else the recon's `template_variables`. `VARIABLE` is `enable-thinking`, `thinking` or `reasoning-effort` |
| `chat-request-template-v1` | `chat_template` | Renders and parses with it in place of the model's own templates |
| `chat-fit-output-v1` | `limits.fit_output` | Caps the output at the room the prompt leaves, and returns that cap |
| `chat-thinking-budget-v1` | `limits.thinking_tokens` | Closes the reasoning there and goes on within the same output cap |
| `chat-prediction-v1` | `prediction` | Drafts from it when the engine sets `predicts`, else ignores it; the reply stays the one without it |
| `chat-continue-v1` | `continue_final_message` | Renders the final assistant message left open and returns only what follows |
| `chat-images-v1` | Image parts | Prepares them through the model plugin's `prepare` ([images](#images)) |
| `chat-tools-v1` | `tools`, `tool_choice`, `parallel_tool_calls` | Renders them, parses the calls and returns `tool_calls` |
| `chat-tool-stream-v1` | | Emits `{"tool_calls": [...]}` deltas: indices from zero, the id and whole name first, then nonempty argument suffixes, a call's arguments whole before any later text. The final response repeats every emitted call unchanged |
| `chat-tool-choice-v1` | `tool_choice` `required` or a function | [Forces the call](#forced-calls) by constraining decoding |
| `chat-tools-strict-v1` | `tool_grammars`, a compiled grammar per strict function | Constrains those arguments while decoding; a check afterwards is not enough. Core's adapter does not declare it |
| `chat-constraints-v1` | `response_format`: `json_object`, or `json_schema` with its compiled `grammar` | Applies `crit::core::JsonObjectMatcher` or `GrammarMatcher` to every token, reasoning included, and fails the request rather than generate unconstrained text |
| `chat-constraints-grammar-v1` | `response_format` of type `grammar`, with `language` and `source` for reference | The same `GrammarMatcher`, whatever language the grammar came from |
| `chat-logprobs-v1` | `logprobs`, the alternatives per token | One row per generated token but stop tokens (a raw prompt's rows keep them), every token named by its bytes. The engine sets `logprobs = True` |
| `chat-score-v1` | Prompt and continuation ids | `score_tokens` returns their rows and timing. The engine sets `scores = True` |
| `completion-v1` | `prompt` (`{"text"}` or `{"ids"}`) in place of `messages`, and `echo` | Encodes it with the tokenizer's special tokens and generates without the template; `echo` returns the prompt's text, and its rows with `logprobs` |
| `chat-tokenize-v1` | | `tokenize`, `render` and `detokenize`, called beside generation, so they read only the tokenizer and the template |
| `chat-plain-v1` | `decode: "plain"` | Decodes without drafting |
| `chat-prompt-cache-v1` | `prompt_cache: false` | Prefills every prompt token |
| `chat-concurrent-v1` | | [Concurrent requests](#concurrent-requests) |
| `chat-config-v1` | | `effective_configuration()` |
| `chat-model-file-v1` | | Reads model files by path (`context.model_file`) |

Sampling ranges: temperature `[0, 2]`, top-p `(0, 1]`, min-p `[0, 1]`, top-k and min-tokens unsigned 32-bit, seed
unsigned 64-bit, presence and frequency penalties `[-2, 2]`, repetition penalty above 0, and `logit_bias` at most 1024
token ids with biases in `[-100, 100]`. `crit_core.native.ResidentEngine` forwards them to Core's
`RequestOptions.sampling` and checks the model's `ModelInfo.sampling` ([engine
ABI](../inference/core/src/runtime/README.md#engine-abi)), whose `token_logprobs` with `max_top_logprobs` of at least 20
Core's loader requires of every engine.

A constraint's byte vocabulary is `crit_core.constraints.byte_vocabulary(tokenizer, eos)`, one per model. A constrained
request uses a fresh matcher, appends accepted tokens, rewinds rejected speculative ones and stops at EOS.

### Ownership and recovery

A per-user guard (`crit-runtime-USER` in the OS temp folder, or `CRIT_RUNTIME_DIRECTORY`) lets one runtime own the
machine. The engine runs in a Windows Job Object or POSIX process group, retired on stop, timeout, shutdown or client
death. After a crash, the next runtime recovers the guard itself once its owner is gone and its processes have settled,
and says so in one line. A live owner, or cleanup it cannot prove, keeps the guard, and
`crit serve --recover-runtime` names why. Never delete the guard, and never use `CRIT_RUNTIME_DIRECTORY` to get past an
owner.

A failed request's records (`requests/<request_id>/` in the runtime directory) stay for diagnosis, and an unexpected
exit reports the exit code and the diagnostic log's location. Nothing is written to the run folder. On Windows the
engine's process opts out of power throttling (`crit_core.machine.keep_full_speed`), so it keeps its speed while its
window is behind another one.
