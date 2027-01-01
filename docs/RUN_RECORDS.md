# Run records

A **run** fixes model, hardware, workload, correctness policy and objective; a **segment** is a bounded execution
window; a **candidate** freezes one engine's source and configuration, and benchmarks evaluate that exact package.
Failed gates leave measurements exploratory. Write records only through the coordinator (sequence in
[Building engines](BUILDING_ENGINES.md); code in [records.py](../cli/crit/run/records.py) and
[store.py](../cli/crit/run/store.py)).

## CLI actions

```text
crit run --project CRIT_ROOT --root RUN_ROOT --id RUN_ID ACTION ...
```

The default root is `CRIT_ROOT/runs/`. Global options precede the action; `create` omits `--id`. `CRIT_ROOT` is a crit
checkout, and a crit running from one refuses any other `--project`. An installed crit without a checkout takes any
folder instead, by default the one it runs in, for `settings.toml` and the default root. The run's brief
(`agent_request.md`) names the repository its agent follows: the checkout, or crit's repository at the installed
release's tag.

Optional, untracked `CRIT_ROOT/settings.toml` holds machine settings used when the request or a flag omits them;
unknown keys are an error. [settings.example.toml](../settings.example.toml) lists every key with its default and a
comment. In short:

```toml
wsl_run_root = "/srv/crit/runs"  # folder for work that must run under WSL; empty: none
device = "device.json"              # crit eval probe result (relative: from CRIT_ROOT)
ram_headroom_gib = 2                # host memory free at the engine's peak (default 2)
vram_headroom_gib = 0.25            # device memory free at the engine's peak (default 0.25)
context_reserve_gib = 3             # device memory kept out of the KV cache (default 3)
context_tokens = 200000             # the context wanted, prompt plus output (default 200,000)
eval_packages = "/srv/crit/packages" # reference package source, a folder or https URL; unset: none
gpu_lock = "/var/lock/gpu.lock"     # the machine's shared GPU lock, an flock file preflight's loads take; unset: none
trust_remote_code = false           # Eval's reference may run the modeling code a checkpoint ships (default false)
```

The context reserve holds activations, workspaces, graphs and speed techniques; a larger one trades context for that
room. `trust_remote_code` lets the reference score a model transformers has no modeling code for with the code its
checkpoint ships (crit-eval's
[reference](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#other-weight-formats-and-quantization-schemes)).
`crit run`, `crit bench` and `crit eval` name their project to crit-eval in `CRIT_PROJECT`, so Eval reads the same file.

| Action | Arguments / effect |
| --- | --- |
| `create` | `--record request.json [--from-engine ENGINE_DIR \| --onto ENGINE] [--exactness strict\|relaxed]`; new run and first segment (`--exactness` over the request's: the run's [exactness setting](#exactness-setting), frozen); with an engine folder of a crit-hub checkout, the run starts from that engine ([origin engine](#origin-engine)); with `--onto`, from a route of your own engine, which the run's result joins as a route ([onto engine](#onto-engine)) |
| `preflight` | `[--budget-minutes 15] [--gpu-lock FILE] [--plugin-tests]`; before the build, on a created run: cuts the run's own checkpoint, packages the library's plugins at their defaults for it and serves it as `serve --check` does, with the scenarios its facts make meaningful, every size from the run; keeps the report in `preflight/KEY/` and records nothing else ([preflight](#preflight)) |
| `resolve` | `--record inputs.json`; freezes verified model and input identities |
| `next` | Prints the run's one next step: where the run and its open candidate stand ([states](#states)), the command to run and why; before the first candidate, `preflight` while the run has no [preflight](#preflight) report for this crit and checkpoint, and the newest report's counts and failed scenarios beside every step |
| `plan` | `--record plan.json [--check \| --draft]`; records the next candidate's [plan](#plan) before any code, freezes the parent's Eval and computes the priorities; `--check` runs the same checks and records nothing; `--draft` writes the plan's skeleton to the `--record` file and prints the facts crit computes for it |
| `candidate` | `--source DIR --record proposal.json`; allocates an ID, retains source |
| `capture` | `[--case ID] [--text FILE] [--instruction TEXT] [--system TEXT] [--template-kwargs JSON] [--inputs INPUTS_JSON]`; before `resolve`, after `recon`: writes `captured/CASE/request.json`, a chat request whose messages render to the workload's `prompt_tokens` with recon's frozen `template_variables` under its own `chat_template_kwargs` (the given text or a neutral passage, cut to whole words and padded to the exact count), prints its manifest row and sets it in the inputs payload |
| `build` | `--candidate ID --record recipe.json [--seconds N] [--drop GLOB ...] [--no-package] [--no-decisions]`; reserves a build attempt, copies the retained source to `work/builds/ID-ATTEMPT`, runs the recipe's literal `build.command` there to the deadline (whole process tree; log `logs/build-ATTEMPT.log`), settles the attempt and, when it completed, packages that folder: each file the build added or changed bound as a dependency (`version` `built by ATTEMPT`) after the recipe's own; `--drop` removes intermediates first |
| `reserve` | `--operation discovery/build/check/benchmark [--candidate ID] [--seconds N]`; consumes an attempt before launch; only discovery omits the candidate |
| `settle` | `--reservation RUN_RELATIVE_PATH --record result.json`; exit, logs, cleanup |
| `package` | `--candidate ID --source DIR --record recipe.json [--no-decisions]`; runnable files and manifest |
| `check`, `benchmark` | `--candidate ID --record payload.json`; appends evidence. `check --candidate ID --from-eval [ATTEMPT]` instead records every case's arithmetic, functional and resources check from the candidate's retained Eval result (default its newest; [Check](#check)) |
| `measure` | `--candidate ID [--seconds N] [--exploratory]`; after `check --from-eval`: serves the packaged candidate through `crit serve` under a benchmark attempt, streams every resident case's chat request to it and records one benchmark per case ([measured benchmarks](#measured-benchmarks)) |
| `serve` | `--candidate ID [--host HOST] [--port 8000] [--seconds N] [--check [--data DATA]] [--no-smoke] [--no-plugin-tests]`; serves the packaged, not yet sealed candidate at `http://HOST:PORT/v1` under a check attempt, until Ctrl+C or its deadline; with `--check` it runs the [serving check](#serving-check) instead |
| `ablate` | `--candidate ID [--variant NAME ...] [--set ...] [--repetitions 3] [--rounds 1] [--data EVAL_DATA [--quality]] [--no-smoke] [--smoke-test TEST ...] [--seconds N]`; builds the packaged, not yet sealed candidate again with each variant of its plugins, benches and smoke-tests each, and keeps `logs/ablation-ATTEMPT.json` ([ablation](#ablation)) |
| `kernels` | `--candidate ID [--nvcc PATH] [--seconds N]`; an [external engine](#external-engines) only: traces the kernels each resident case launches per phase with crit-eval's CUPTI tracer (`logs/kernels-ATTEMPT.json`); a plugin package is traced in process with `crit eval kernels --package` |
| `profile` | `--candidate ID [--case ID] [--tokens 32] [--families JSON] [--nvcc PATH] [--hipcc PATH] [--seconds N]`; where a served engine's time goes per token, by kernel family ([profile](#profile)) |
| `eval` | `--candidate ID --data EVAL_DATA_DIR [--only PART] [--baseline RESULT\|CANDIDATE] [--label TEXT] [--seconds N] [--stage 1\|2\|3\|full] [--certify] [--budget-minutes N] [--reuse\|--fresh] [--resume [ATTEMPT]]`; serves the packaged candidate through `crit serve` under a benchmark attempt and runs Eval over the chat API with the run's quality terms and `kv_tokens`, as far as its rung on the [candidate ladder](#the-candidate-ladder) allows; retains `candidates/ID/eval/ATTEMPT.json` beside its journal ([Eval evidence](#eval-evidence)), writes the plan's [outcome](#outcome) and prints the priorities the result gives. `--resume` goes on from an attempt that stopped (default the newest with a journal); `--reuse` takes an Eval the workspace keeps for exactly this measurement; without `--certify` the fixed texts' scores of an earlier Eval of the same engine are carried, and `--fresh` scores them again ([reusable measurements](#reusable-measurements)); `--baseline` takes a result's path or a candidate's id (one without an Eval is measured by the generality gate alone); a candidate of this run is also the engine a certified Eval's [generality gate](https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md#held-out-prompts-and-generality) measures beside this one, and without one the gate says it was not measured |
| `seal` | `--candidate ID --lifecycle STATE [--failure TEXT]`; closes the candidate |
| `select` | `--candidate ID`; selects a sealed eligible candidate |
| `record-routes` | `--candidate ID --corpus FILE [--out PATH] [--routes N] [--max-tokens N] [--seconds N]`; serves an unsealed candidate with its routing plugin recording routes, answers every prompt of a general corpus (a JSON list of texts, `{"text"}` or `{"messages"}`, unrelated to Eval) once and keeps the trace, default `work/routes/CANDIDATE.json` |
| `switch-check` | `[--candidate ID] [--other ID] [--prompt TEXT] [--max-tokens N]`; after sealing, serves the candidate (default the selected one), switches to another sealed one (default the newest) and back, a greedy reply each, and fails where the candidate's two replies differ; written to `work/switch-check.json` |
| `stop` | `--record stop.json`; `--draft` writes the record's skeleton there instead, a new file, and prints the defaults nothing in the run tested and what limits the speed ([stop](#stop)) |
| `resume` | `--candidates N [--minutes N] [--attempt-limit N] [--external-agent-stopped]`; new segment for N more candidates on the ladder (`--minutes`: its safety window). `--quality-budget JSON`, `--exactness strict\|relaxed`, `--speculative-match reported\|required`, `--approved-by NAME` amend quality terms from this segment on, recorded as the segment's `amendment` |
| `cost` | `--transcript PATH [--transcript PATH ...] [--agent NAME] [--prices JSON] [--until TIMESTAMP]`; accounts the run's build cost from the agent's transcripts and writes `cost.json` ([cost](#cost)) |
| `replay` | `--at CANDIDATE` or `--before PLAN`, `--out DIR [--count N] [--agent CMD]`; copies the run as it stood at that point, for an agent to say what it would do next with today's crit and crit-eval ([replays](#replays)) |
| `show`, `recover` | Inspect (with the newest [preflight](#preflight) report's counts, `preflight`); or prove an abandoned lease's owner dead and [free the run](#recovery-and-resume) |

## Payloads

CLI input objects. The coordinator adds record headers, owner IDs and generated hashes; add them only where a field
below requires one.

### Request

| Field | Meaning / default |
| --- | --- |
| `model_path` | Required existing local model file/directory |
| `correctness_criteria` | Required fixed criteria; gates are `arithmetic`, `functional`, `resources` |
| `device` | A `crit eval probe` result. Without `kv_tokens`, `create` freezes Eval's [max context](https://github.com/crit-labs/crit-eval/blob/main/docs/CONTEXT.md) on it as `kv_tokens`, with the basis (limits, KV precision, memory, device file sha256) in `hardware_constraints.context` |
| `kv_tokens` | Capacity for prompt + output; overrides the max context. One of `kv_tokens`, `device` is required. With `device` beside it, `hardware_constraints.context` records the device file (`source` `given`, `device_file`, `device_sha256`), from which Eval prices the prefill ceiling and the TTFT floor |
| `context_tokens` | The context the user wants (default 200,000, from `settings.toml` when the request omits it). With `device`, `kv_tokens` is the smaller of it, the model's positions and the KV cache that fits; `hardware_constraints.context` records `requested`, the `bound` (`requested`, `model` or `device`) and a `note` when the model or device allow less |
| `ram_headroom_gib`, `vram_headroom_gib` | Physical free-memory requirements; defaults 2 and 0.25 |
| `context_reserve_gib` | Device memory kept out of the KV cache when deriving `kv_tokens` from `device`; default the protocol's 3 |
| `drafters` | Up to 8 companion drafter folders (EAGLE-3, DFlash, DSpark, a SoloSpec adapter) a candidate may load beside the model. With `device`, their stored weights are kept out of the KV cache too, so a speculating candidate still fits `kv_tokens`; `hardware_constraints.context` records `companion_drafter_bytes` and each drafter. Name the same folders to `recon --drafter` |
| (devices) | A `device` file of several GPUs (`crit eval probe --devices`) sizes `kv_tokens` from their memory together, and `hardware_constraints.context.devices` names them (`index`, `device`); `crit run measure` samples device memory on every one of them |
| `candidate_budget`, `attempt_limit` | Segment bounds: candidates on the [candidate ladder](#the-candidate-ladder) (default 3, 1–64; [budget counts](#budget-counts)) and attempts (default 64, 1–1000). `budget_minutes` is a safety window, default and maximum 43200 (30 days) |
| `workload` | Defaults: prompt 512, output 128, concurrency 1, repetitions 3, warmups 1, mode `resident` |
| `cases` | Optional 1–32 distinct `{case_id, workload}` objects with complete workloads |
| `benchmark_protocol` | Fixed protocol identity; default `crit-matched-v1` |
| `verification_level` | `reported` or `artifact_verified` (default) |
| `targets` | Optional positive `decode_tps`, `prefill_tps`, `request_ms` thresholds |
| `weights_policy` | Optional: what the engine may do to the stored target weights, the weights that compute every published token, a choice separate from the quality mode: `as_stored` (used as stored) or `transformable` (re-encoded or transformed, [below](#inputs-proposal-and-package)); omitted means `transformable` when `quality_mode` is `speed` (the default), else unspecified (no declaration required, no transform announced). Draft-only weights are outside it in every run |
| `quality_budget` | Optional drift budget against Eval's reference: any of `ppl_ratio_max` (≥ 1), `kld_mean_max`, `kld_p99_max` (≥ 0); defaults Eval's for the run's quality mode: 1.4, 0.4, 4.0 in `speed`, 1.05, 0.05, 0.5 in `preserve`. Agents spend it on speed |
| `exactness` | `relaxed` (the default) or `strict`: the run's [exactness setting](#exactness-setting), independent of the quality mode. `create` records it in every run |
| `speculative_match` | In a `relaxed` run, `reported` (default: speculative output may differ from plain greedy; the drift budget judges it) or `required` (any difference fails Eval's `speculative_match` gate). A `strict` run judges it `required` whatever it names |
| `quality_mode` | `speed` (the default) or `preserve`: how much output drift from the checkpoint the user selected the engine may trade for speed ([quality modes](#quality-modes)). The user's choice, from the request or `settings.toml`'s `quality_mode`; `create` records it in every run, and a run record that states none, or another mode, is refused. `crit run ... eval` judges in it |
| `eval_sampling` | Optional, the user's only: `{settings, approved_by}`, settings `temperature` (> 0, required) and any of `top_p`, `top_k`, `min_p`, as an object or `"temperature=0.6,top_p=0.95"`. Eval's sampled suite then measures at these settings instead of the model's `generation_config.json`: `crit run ... eval` requires data prepared with `crit eval prepare --sampling` and the same settings (and refuses overridden data without it), recon applies them to the served default, and results label them as an override |
| `origin_engine` | Written by `create --from-engine`, never by hand: the crit-hub engine the run starts from ([origin engine](#origin-engine)) |

Workload keys: `prompt_tokens`, `output_tokens` (1–1,000,000), `concurrency` (1–256), `repetitions` (1–100),
`warmup_runs` (0–100), `mode` (`resident`/`cold`). KV capacity is 1–2,000,000 tokens and must cover every case's
`concurrency` x (`prompt_tokens` + `output_tokens`), the KV its concurrent requests hold at once. With `device`,
`create` raises a wanted context below that to it, never past the model's positions or the device's KV.

Per-process ceilings, clipped to the segment's window: discovery 180 s, build 1800 s, check 3600 s, benchmark 1800 s,
configured agent 10800 s. An `eval` attempt has none but the segment's deadline; Eval bounds each request by the rates
the engine measured in the same attempt, so a hung engine ends it (`eval_failed`). Provider spend limits are the
caller's responsibility.

A run whose records follow an older version of these rules can still be shown, served and replayed; anything new in it
follows the current ones.

#### Quality modes

A quality mode says how much output drift from the checkpoint the user selected the engine may trade for speed. It
says nothing about how that checkpoint is quantized or stored. Both modes judge against the same reference, the
checkpoint's stored weights decoded exactly with exact activations
([Eval's quality](https://github.com/crit-labs/crit-eval/blob/main/docs/MEASUREMENTS.md#quality)).

| | `speed` (the default everywhere) | `preserve` |
| --- | --- | --- |
| Drift budget: perplexity ratio, mean KL, p99 KL | 1.4, 0.4, 4.0: only keeps out a broken engine | 1.05, 0.05, 0.5: close to the checkpoint's output |
| Prefill's limits priced at | The fastest prompt activations the mode admits (the stored format's own, FP8 or 16-bit), or a faster arithmetic quality shows passing; 16-bit matrices at FP8 | 16-bit prompt activations |
| Quantized matrices | The stored format's activations, on its own tensor cores: NVFP4 experts W4A4, FP8 ones W8A8 | As stored |
| 16-bit target matrices, where `weights_policy` allows | FP8; the output head NVFP4, weight only, where exactness is `relaxed` | As stored |
| KV pages | FP8; 16-bit ones are refused where exactness is `relaxed` | As stored |
| The MTP layer | NVFP4 matrices | As stored |

These are the starting [precision](PLUGINS.md#precision), judged together by the candidate's Eval: crit writes the mode
into every candidate's configuration as `quality_mode`, and a plugin's precision option left on `auto` follows it.
`speed` with `relaxed` is a build for the most tokens a second the model makes on the GPU: 4-bit is its default
precision, and anything kept wider is a choice a measurement justifies.

Every run record, Eval result and crit-hub result states its mode, and one that states none, or another, is refused.
Results compare only within one mode. The mode is a choice apart from `weights_policy`, which says what the engine may
do to the stored target weights, and it gives no exactness: that is the next setting.

#### Exactness setting

A run's exactness setting says what the engine's rows promise, apart from how far its output may drift
([exactness](PLUGINS.md#exactness)). The user chooses it in the request (`exactness`) or at `create --exactness`; it is
frozen there and changes only by a `resume --exactness ... --approved-by NAME` amendment. A request that names none is
`relaxed`; a run record that states none reads as `strict`.

| Setting | What it promises | What it costs |
|---|---|---|
| `strict` | Decode rows `row-exact` and prompt rows `exact`: each prompt row has the bits of the same token decoded, its operands as well as its order. crit smoke, `serve --check` and Eval hold decoding against prefilling, a prefix against its prompt, the prompt cache, the request history and batched replies without a tolerance, and Eval's honesty check to 1e-3 nats | Every prompt path that reorders or narrows the arithmetic: the chunked delta rule in prefill, FP8 prompt projections, decode without its per-row activation pass |
| `relaxed` (the default) | Repeatable rows: the same request gives the same output (a sampled one at the same [draft widths](PLUGINS.md#captured-rounds)), but a prompt row may round apart from its decode row and a decode row with its batch. A decode gap is priced by the drift budget once smoke shows it is rounding; Eval bounds its honesty check and passes output differences that part at near-ties | Bit-for-bit agreement of the served and the scored paths. A real fault (a stale state, a race, a wrong prefix) fails in either setting |

crit completes every candidate's `configuration.exactness` to a level for the decode rows and one for the prompt rows,
taking the configuration's own where it states one and the setting's otherwise. A strict run refuses a candidate that
asks less than strict, naming the phase, the level and how to amend the run; a relaxed run takes any levels,
`repeatable` where nothing is asked. The package carries the completed configuration, so the engine is held to the level
it was measured at wherever it is served. Eval, `check --from-eval`, ablations and smoke judge by the setting, and the
run's records, its summary and its hub export state it. A strict run judges the speculative match `required`, a
relaxed one by its own `speculative_match`.

#### Budget counts

A segment's `candidate_budget` counts the candidates on the [candidate ladder](#the-candidate-ladder), not the
candidates it creates. A candidate is on it once

- the segment reserved its first Eval attempt (`crit run ... eval`), or
- on a rung below the full Eval (on any rung with the [rung unreachable](#rung-unreachable)), it is sealed `built` or
  `completed` with a passed `crit run ... serve --check`.

Any other candidate is a draft: its build, its package or `serve --check` failed, or a fix was found before measuring
it. Seal it with what stopped it (`build_failed` or `check_failed` and the failure) and build the fix as a new candidate
that names the same `plan_id`: it costs no budget and keeps the draft's objective and rung, and the segment's
`attempt_limit` bounds its builds. Later Evals of a counted candidate cost nothing more. Once the budget is used, an
Eval of a candidate not yet counted is refused, and so is `candidate`, until a resume.

#### The candidate ladder

A candidate's number in the run (the candidates on the ladder so far plus one; a draft's fix keeps its number) is its
rung, which says how far its round goes and how far Eval measures it. crit records the rung in the plan's
`inputs.objective`: the objective's name and rule, and `eval`, the rung's Eval (`scope`, `rule`, and `stage` for a small
or medium one). `crit run ... next` names the step each rung takes next.

| Candidate | Objective | Eval (`scope`) | `crit run ... eval` |
| --- | --- | --- | --- |
| 1 | `proof_of_concept`: builds and passes `serve --check` (its plugins' tests included), in its placement scenario's starting design | `none`; `small` for an [origin engine](#origin-engine) | refused: seal it `built`; an origin engine's stage 1 is the run's baseline |
| 2 | `plugin_round`: every plugin crit's library and crit-hub offer that fits the checkpoint and the GPU (`crit plugins list --model MODEL --device cuda`), in the slots it fills, each plugin's tests passing; `ablate` says which pays. For an [external engine](#external-engines) `technique_round`: every Inference technique and kernel template that fits, taken into the engine's own code as levers named by technique or kernel and declared as options, which `ablate --set` measures | `small`, optional | Eval's stage 1 (`--stage 1`) |
| 3, 4 | `crit_round` | `medium`, optional | up to Eval's stage 2 (`--stage 1` or 2) |
| 5 | `crit_round` | `full` | certified (`--certify`) |
| 6 on | `critique_round` | `full` | certified |

The segment's last budgeted candidate gets the `full` Eval whatever its number, so every run ends on a certified
candidate (so does a plan that records `upgrade`, the engine route a `crit engine upgrade` candidate moves):

| `candidate_budget` | The rungs |
| --- | --- |
| 1 | Candidate 1 is certified |
| 2 | Candidate 1 builds and passes `serve --check`; candidate 2 is certified |
| 3 (the default) | The proof of concept, the plugin round, then a certified crit round |
| 4 | As 3, with one more crit round before the certified one |
| 5 or more | Every rung; candidates from 6 on are critique rounds |

`crit run ... eval` refuses `--certify`, `--stage full` and a stage above the rung's on a small or medium rung, and
`--stage` on the full one, which it certifies without `--certify`. Small and medium Evals are optional: a candidate that
skips its Eval is sealed `built` once `serve --check` passed, which puts it on the ladder. A plan starts from a parent
on the ladder: after its Eval, or, when it skipped it, after its seal, and then freezes no Eval (`inputs.eval` null). A
parent that went through Eval, or stands on the full rung, needs a completed Eval attempt. Only the full Eval measures
the required context and the lower-context gate, so the candidate a run proposes stands on the full rung.

#### Rung unreachable

When Eval refuses the run's model (crit-eval's reference cannot score it, for the reasons `create` already prints),
`crit run ... eval` records the state **rung unreachable: REASON** as the event `rung_unreachable` (the candidate, its
rung's `scope`, Eval's `reason`), reserves no attempt and refuses. A refusal the environment fixes (the transformers
version it names installed) is cleared (`rung_reachable`) by the next `crit run ... eval` that Eval no longer refuses,
as long as no candidate was sealed on the full rung because of it. Until then the ladder follows the builds:

- a candidate on any rung, the full one included, stands on the ladder once sealed `built` with a passed `serve
  --check`, and counts on the budget;
- a plan starts from the newest candidate on the ladder and freezes no Eval;
- no candidate qualifies or is certified: the stop selects none, and `crit run ... show` (`ladder`:
  `rung_unreachable`, `certified`) and the hand-off of `crit run ... next` say why, which `summary.md` repeats.

#### States

Where a run stands is stored nowhere. Every command works it out from the run's events and records (`crit.run.state`),
and `crit run ... next` names the one next step and its command. Each open candidate is in one state:

| State | Means | Next step | May also start |
| --- | --- | --- | --- |
| `created` | source retained, not built | `build` | |
| `build_failed` | its newest build failed | seal it `build_failed`; the fix is a new candidate from the same plan | `build` |
| `packaged` | built and packaged | `serve --check --data EVAL_DATA` | a check attempt (`serve`, `ablate`, `profile`, `record-routes`), as in every later state |
| `check_failed` | its newest `serve --check` failed | seal it `check_failed`; the fix is a new candidate from the same plan | |
| `serve_checked` | `serve --check` passed | rung 1: seal `built`; rungs 2 to 4: `eval`, or seal `built` to skip it; full rung: `eval`; any rung with the [rung unreachable](#rung-unreachable): seal `built` | |
| `eval_stopped` | its newest Eval attempt stopped | `eval --resume` | |
| `evaluated` | a completed Eval | `check --from-eval`, then `measure`, then seal `completed` | another `eval` |
| `running` | an attempt runs | wait, or settle it when its process is gone | nothing, a seal neither |
| `closing` | its outcome is recorded, its seal is not: a seal that ended early | the same seal again | nothing else |

One table (`crit.run.state.COMMANDS`) holds what every command asks of the run before it writes: an open segment with
attempts and candidate budget left, the candidate's state, attempts whose processes are gone. A command that it refuses
says why, `next` and `show` list each candidate's `allowed` operations by it, and `next` names no step that it refuses.
A plan recorded again while the same plan is still open is refused.

With every candidate sealed the next step is a candidate from a recorded plan, a new plan (`plan --draft`), or the stop.
After a stop it is the seal of each candidate still open, then the hand-off. A candidate **qualifies** when it is sealed
`completed` on the full rung, its certified Eval passed the gates, and its checks (`check --from-eval`) and every case's
benchmark were recorded and passed: `select` takes only such a candidate, and the run proposes one.

The run's own `phase` is the segment's state only: `awaiting_agent`, `discovering`, `building`, `expired` or `stopped`;
the stop's reason is `stopping_reason`.

### Inputs, proposal and package

| Payload | Fields |
| --- | --- |
| Inputs | Nonempty `hardware_manifest`, `environment_manifest`; `case_manifests` mapping **every** fixed case ID to an ordered nonempty list of `{path, bytes, sha256}` under the run's `captured/` |
| Proposal | `label`, `rationale`, `strategy`, `configuration`, `store_decisions` (Inference technique names to `{status, reason}`, status `implemented`, `inherited`, `rejected` or `untested`); `plan_id`; `lever_fates` (every lever of the plan to `{fate, detail}`, fate `built`, `pruned` or `deferred`, `detail` required unless built); optional `parent_candidate_id` (the plan's parent, and no other), `origin_candidate_id` (earlier retained candidates); `weights` (`as_stored` or `transformed`, required when `weights_policy` is `as_stored`); `lineage` (`origin-engine`: the candidate is the [origin engine](#origin-engine)'s source as imported) |
| Package recipe | `build: {toolchain: {...}, dependencies: [...], command: [...]}`, nothing else: Core's loader runs the package and says what it serves |

IDs are coordinator-assigned and never recycled. The plan must be a `build` plan, not superseded and not linked to
another candidate, other than a sealed draft that never reached the ladder. A run whose model is a folder needs
`work/recon.json` (`recon`) before its first candidate.

crit completes the configuration, and refuses one that states another value: `recon` (recon's `frozen` block),
`exactness` (a level per phase, from the [exactness setting](#exactness-setting) where it is left out), `quality_mode`,
`prompt_activations` (the plan's) and `vram_headroom_bytes` (the run's), which Core holds the engine to wherever it
loads.

**Weights.** In an `as_stored` run, a candidate declaring `transformed` weights (requantized, pruned or changed) is
measured but never eligible. In a `transformable` run, the engine re-encodes stored 16-bit matrices as it loads them and
names the matrix groups and formats in `configuration.re_encoding`; the quality budget judges them. crit cannot inspect
weights: declare honestly. Both fields cover the target weights that compute every published token. They do not cover
draft-only weights, which may use any encoding since the target verifies every token (record it in the configuration;
their values come from the checkpoint or a published companion, and are never trained by the agent), nor runtime state
such as KV and activation precision, which the quality gates judge.

**Package.** A candidate's source and its package are plugin packages, which `candidate` and `package` check with Core's
loader rules (`crit_core.engine.check_package`) without running any of its code
([crit plugins](PLUGINS.md#the-engine)). Package dependencies give `name`, `version`, package-relative `path` and
exact-byte `sha256`. Omit `manifest.json`, which crit generates, and keep dependencies, notices and build inputs in the
package. On POSIX, files identical to retained source are hard-linked, so changing either fails verification.

`build` and `package` first record what the engine's plugins time at load
([measured decisions](PLUGINS.md#measured-decisions)), where the package has no record that answers for it: they load the
engine on the device, `package` in a copy under `work/packages/ID`. An engine that does not load is packaged without a
record, and the reason is printed. `--no-decisions` leaves this out.

Candidates and packages are staged in scratch directories at the run root and published whole. Abandoned `.candidate-*`
and `.package-*` directories are unpublished copies; look at the run's candidates (`show`) before issuing another
`candidate`. Different package contents need a new candidate.

#### External engines

An external engine (the charter's vision A: an engine from elsewhere that takes crit's techniques and kernel templates
into its own code, never rebuilt as plugins) is a candidate of its own kind. Its configuration declares it in `engine`,
and its source and package hold its files and no `plugins/`:

```json
"engine": {
  "kind": "external",
  "launch": {"command": ["python", "server.py", "--port", "{port}", "--model", "{model}", "--context", "{context_tokens}"],
             "cwd": ".", "env": {}, "health": "/v1/models", "ready_seconds": 900},
  "capabilities": ["chat-tools-v1"],
  "max_concurrency": 8,
  "options": {"draft_width": {"flag": "--draft-width", "default": 4},
              "eager": {"flag": "--enforce-eager", "switch": true, "default": false}}
}
```

- `launch.command` starts its OpenAI-compatible server. crit fills `{port}` (required: crit picks a free one),
  `{host}`, `{model}` (the run's model folder), `{context_tokens}` and `{package}` in the command and in `env`. A
  command without `{context_tokens}` serves at the engine's own context, and the attempt's log says so. `cwd` is the
  package folder it starts in, `health` the path that answers 200 once it serves (default `/v1/models`) and
  `ready_seconds` how long it may take (default 900).
- `capabilities` are what it serves beside plain chat, in crit serve's names (default: its model card's
  `capabilities`); `max_concurrency` how many requests it runs at once when its `/health` and card do not say.
- `options` are the switches it exposes, each a flag of the launch command: `default` is the value as built, and a
  `switch` is a bare flag given when its value is true. They are what `ablate` varies.

`serve` (with `--check`), `eval`, `measure`, `ablate`, `kernels` and `profile` start it from its launch command in its
own process tree, run the same work against its URL as for a plugin package, and stop the whole tree when the work ends,
fails or passes the reservation's deadline. Its output is kept as `logs/engine-ATTEMPT.log`. A plan for it says
`"engine": "external"`, a child keeps its parent's kind, and its rungs name levers by technique or kernel (provider
`inference:ID` or `kernel:FAMILY/ID`) instead of plugin.

### Plan

`crit run ... plan --record plan.json` records the next candidate's plan after its parent stands on the
[candidate ladder](#the-candidate-ladder) and before any code. crit assigns `plan-0001`, `plan-0002`, ... (never
recycled), stores `plans/PLAN_ID/plan.json` and never changes it afterwards. `plan --draft --record plan.json` writes
the next plan's skeleton instead (TODO where the planner writes, the parent's scores as a flat forecast, the `review`
and `weakest` entries this plan owes) and prints what crit computes for it: the objective and rung, the priorities while
both families are needed, each KPI's score, limit and noise, Eval's gaps and the parent plan's outcome.

| Field | Content |
| --- | --- |
| `parent_candidate_id` | The candidate the plan starts from: the newest on the ladder; `null` only while the run has none |
| `supersedes` | Optional: the plan this one replaces ([revisions](#revisions)) |
| `retroactive` | Optional, `true` only: the plan was recorded after its change was already measured ([retroactive plans](#retroactive-plans)) |
| `decision` | `build` or `stop` |
| `needed` | `{"decode": {"needed": bool, "evidence": text}, "prefill": {...}}` |
| `gaps` | `[{kpi, gap, answer, detail}]` with optional `evidence` (a file in the run) and `cause_terms`. `gap` is an Eval gap's `name`, or one of crit's own: `limit` (why the rest of a family's limit is out of reach, answer `cause`), `activation:FORMAT` (a prompt activation format rejected on a quality measurement), `activation:served` (answer `cause`: what the parent served beside its plan's `prompt_activations`, none at `bf16`, and why) or `placement:cpu` (the CPU expert tier rejected). `answer` is `cause` (its physical cause) or `rejected` (measured and rejected) |
| `strategy` | `{current: {name, ceiling, evidence}, alternative: {name, ceiling, evidence, limits?}, choice, reason}`; `ceiling` is text: a number, its unit and where it comes from; `choice` is `current` or `alternative`; `limits` below |
| `levers` | `[{id, technique, description, changes, group, confidence, provider, yardstick?, kind?, serves?}]`. `changes` maps KPIs (`decode`, `prefill`, `ttft`, `context_decode`, `context_ttft`) to `{change, source}`: the projected relative change in the KPI's improving direction (0.12 = 12% better), its source `measured:PATH` (a file of the run that measured it, such as an ablation report of the lever as an option variant), `eval-gap:NAME` or `estimate`. `group` names levers that only pay together; `confidence` is `low`, `medium` or `high`. `provider` says what supplies a speed lever's code: `inference:ENTRY`, `hub:ORG/NAME`, `lib:NAME` ([Kernels' libraries](../kernels/README.md#libraries)) or `own: ...`, which carries `yardstick` `{evidence, detail}`: the measured best existing provider for the operation, or the providers checked and why none fits. `kind` `requirement` marks work a rule requires that Eval does not score, with `serves` naming it (`gate:NAME` or `check:NAME` for the repair of a gate or check the parent failed); its `changes` may be empty |
| `rejected` | `[{name, reason, bound_by?, evidence?}]`: alternatives considered and not planned; `bound_by` `{family, term}` names the round term that bound the measurement |
| `forecast` | `{KPI: {low, expected, high}}` in Eval's units (tok/s; ms for `ttft` and `context_ttft`) for `decode`, `prefill`, `ttft`, and `context_decode`, `context_ttft` when the parent's Eval measured them |
| `forecast_justification` | Optional: why a forecast that expects more gain on p2 than on p1, or lets a p1 KPI fall, is worth building |
| `gates` | How quality stays inside the budget and the required context is met |
| `estimated_limits` | Optional: `{KPI: {limit, derivation}}`, an estimate of a limit neither the parent's Eval gives nor crit computes |
| `prompt_activations` | `speed` runs: the formats the candidate's prompt GEMMs take per stored format, as the engine declares them to Eval; written into the candidate's configuration, where Core tells the plugins and refuses an engine that serves others |
| `kv_bytes_per_token` | The device bytes one more token of context takes in the planned engine's KV pools, as its plugins resolve them (`crit plugins resolve`). A plan that budgets the device states it; creating its candidate refuses a plan the candidate's engine does not match at the run's context, and `serve --check` fails `plan_kv` when the loaded engine is more than 1% off either way. Eval's capacity price in recon.md is the protocol's, not an engine's |
| `options` | Optional: the plugin options the candidate sets otherwise than its parent, `{plugin: {option: value}}`. crit projects the candidate's prompt step from the parent's records (`crit.run.projection`, kept in `inputs.step_projection`). A `prefill_chunk` whose full-context step passes this host's GPU watchdog (1.5 s under Windows or WSL) with no budget to shorten it is refused; one projected past the watchdog, the 1 s cancel grace or the memory left for its step arena is a warning naming the chunk that fits. Creating the candidate checks its configuration the same way |
| `fallbacks` | Optional: the fallbacks the planned candidate is built to take, each with why: `{"kernels": {KERNEL: why}, "plain_steps": {"rounds", "prompts" or "canvases": why}}`. `serve --check` fails `fallbacks` when the engine's facts record one the plan does not name ([fallbacks](#fallbacks)) |
| `upgrade` | Optional: the engine route (MODEL or MODEL:NAME) a `crit engine upgrade` candidate moves once it qualifies, which `crit engine upgrade` writes into its plan; the candidate takes the full Eval whatever its rung ([the candidate ladder](#the-candidate-ladder)) |
| `upgrade_id` | Optional, with `upgrade`: which upgrade of the route it is, by the id in the engine's `upgrades/` log; the upgrade's candidates are those built from this plan |
| `round` | Optional: the parent's measured round per family, `{total_ms, idle_ms, terms: [{term, ms, floor_ms}], evidence}`, which a `limit` gap rests on |
| `review` | The review of the parent's plan against its outcome, `{plan_id, kpis, levers, lesson}` (check 12) |
| `weakest` | Critique rounds: the parent's two weakest terms, `[{kpi, term, evidence, levers}]` (check 11) |

crit adds the record header (`plan_id`, `segment_id`, `created_at`, `request_sha256`) and:

- `inputs`: the parent's newest completed Eval attempt that measured decode and prefill (`eval`: path and SHA-256),
  `recon_sha256` and a frozen extract of that result's `status`: per KPI the `score`, `limit` and `fraction` of the
  limit, the relative `noise` per KPI, the `untiered` scores (greedy decode, held-out decode, follow-up time to first
  token) and the `gaps`. A missing field is unknown (null), never an error. An unknown noise takes the largest known
  noise of its own family (decode with `context_decode`, prefill with `context_ttft`, time to first token alone),
  else 5% (`inputs.noise_default`). Beside them: `objective` (the candidate's rung, below), `computed_limits`,
  `fraction_sources`, `alternative_limits`, the evidence each check recorded and `warnings`.
- `priorities`: `{p1, p2, p3, estimated, sources}` computed from `needed` and the frozen fractions, or null with
  `priorities_reason`. `context_decode` counts toward the decode family, `context_ttft` toward prefill; a family's
  fraction is the lower of its members', its noise the largest of theirs.

  | Needed | p1 | p2 | p3 |
  | --- | --- | --- | --- |
  | Both, fractions within noise of each other | decode, prefill | ttft | |
  | Both, prefill further from its limit | prefill | decode | ttft |
  | Both, decode further from its limit | decode | prefill | ttft |
  | Only decode | decode | ttft | |
  | Only prefill | prefill | ttft | |
  | Neither | the plan is a stop plan | | |

  Within noise: the fractions differ by at most the two families' noise bands combined in quadrature,
  `√((noise_decode × f_decode)² + (noise_prefill × f_prefill)²)`. Near the limit (both at 0.85 or above) the lower
  one is p1 alone. Priorities order the work and settle conflicts; they never leave a lever out.

#### Computed limits

Where the parent's Eval states no limit for `decode` or `context_decode`, crit computes one from the same attempt, with
Eval's cost model: per measured decode case the measured `tokens_per_round` over the round floor, the pass floor
`(bytes_per_pass + kv_bytes_per_token × (prompt_tokens + output_tokens / 2)) / bandwidth` plus the engine's draft width
at Eval's draft floor, geometric mean. Without a draft width or floor the pass floor alone stands, labelled an upper
bound. A limit below the measured score is kept with a note and not used. Where neither Eval nor crit gives a limit and
both families are needed, the plan states `estimated_limits`. A fraction comes from Eval's limit, then crit's, then the
estimate, and `priorities.sources` names which.

The priorities measure the distance to what is reachable, not to the current strategy's ceiling.
`strategy.alternative.limits` gives, for `decode` and `context_decode`, the alternative's `{tokens_per_round,
draft_steps, drafter, derivation}`; crit computes its round floor the same way and ranks the family by the higher of the
two. A claim is bounded: `draft_steps` at most the widest draft Eval projects (the parent's draft width or 8),
`tokens_per_round` at most `draft_steps + 1` and within the measured drafter's acceptance at those steps, `(1 - a^(k+1))
/ (1 - a)` per case. `drafter` is `measured` or `new`; a new drafter is assumed to accept like the measured one unless
`acceptance_evidence` cites another candidate's Eval attempt that measured it. A separate drafter no Eval measured is
priced from `recon --drafter`'s pass bytes (`companion` names one of several). Where crit cannot compute the floor,
leave the KPI out of `limits`.

#### Checks

crit checks completeness and consistency with the frozen facts, never whether the reasoning is good. A check that
fails refuses the plan with what to fix:

1. Fields, types and text limits; unknown keys are refused. `eval-gap:` sources and Eval-gap entries in `gaps` name
   gaps of the parent's Eval.
2. The parent is on the ladder; a parent that went through Eval, or stands on the full rung, has a completed Eval.
3. `stop` requires decode and prefill both not needed; `build` requires at least one needed.
4. A family marked not needed answers every Eval gap on it above its KPI's noise in `gaps`; below 0.85 of its limit
   it adds a `limit` entry with the physical cause; below half its limit every entry on it carries `evidence` and an
   Eval gap answers `rejected`, and for prefill every faster prompt activation format Eval prices is rejected by a
   crit-eval result that measured it outside the quality noise (`activation:FORMAT`), under the run's quality terms.
   A gap Eval states on a goal outside the priorities (`followup_ttft`, the follow-up turns' first token against its
   floor with a prompt cache; `concurrency`, the most clients' aggregate against its batched ceiling) has a fate in
   every plan after that Eval, whatever is needed: a lever whose `changes` improve that KPI, or an answer in `gaps`.
   Such a KPI is never ranked or forecast, and no candidate is built for it alone.
5. A build plan names at least one speed lever, each with a KPI change; one improves more than time to first token;
   every needed p1 family has one.
6. A lever whose changes are all within their KPIs' noise shares a `group` with a lever above it. Measure an option
   (`crit run ... ablate --data EVAL_DATA --set PLUGIN.OPTION=VALUE`, cited as `measured:PATH`) rather than raise an
   estimate.
7. The forecast covers every KPI the parent's Eval measured, `0 < low ≤ expected ≤ high`, and improves decode,
   prefill, `context_decode` or `context_ttft` beyond its noise. Where the parent's Eval has no long contexts (a small
   one), a lever's `measured:PATH` change on `context_decode` or `context_ttft` beyond the noise counts instead.
8. A forecast that gains more on p2 than on p1, or lets a p1 KPI fall, carries `forecast_justification`.
9. `strategy.current` and `strategy.alternative` are present; `limits` claims stay within their bounds (above).
10. Every speed lever names its `provider`, and an `own` one its `yardstick`.
11. Critique rounds (candidate 6 on) name the parent's two weakest terms in `weakest`, each with its evidence and
    the levers that improve it, and add other levers beside them.
12. Once the parent's plan has an outcome, `review` gives the cause and evidence of every KPI that missed its
    forecast, what each lever delivered and the lesson. The parent's largest p1 lever, pruned or deferred, is planned
    again or rejected on a measurement of another kernel structure or a vendor library at the same arithmetic.
13. `speed` runs declare `prompt_activations`; no quantized format starts at `bf16` without a rejection of the stored
    format (`activation:stored`), except `nvfp4` where the checkpoint stores no input scales outside its experts (an
    output head held in NVFP4 from 16 bits is weight only, and `bf16` is its own arithmetic; asked `stored`, it stays in
    FP8, which `inputs.head_activations` says); the parent served what its plan declared, or, serving no format at `bf16`, the
    plan states what it served and why (`activation:served`, answer `cause`; a format with no kernel for its
    stored activations, say).
14. A `limit` gap rests on the parent's `round` account: its terms and idle time add up to the measured round within
    10%, `cause_terms` names the terms that bind it, and every other term of 10% of the round or more runs at least
    at half its floor's rate (idle time too).
15. A rejection with `bound_by` is reopened once a later round shows that term 25% smaller: the lever is planned
    again or rejected again on new evidence.
16. Where recon's placement prices CPU-computed expert misses below link copies on a probe that measured the CPU
    expert lane and the turn to the host, candidate 1 plans the CPU expert tier (`inference:expert-offload`) or
    rejects it with a measurement (`placement:cpu`). Without those measurements the CPU's floors are lower bounds and
    ask nothing (expert-offload's `misses: auto` still times both ways at load).
17. `measured:PATH` sources and every `evidence` name files of the run; crit records their SHA-256.
18. `supersedes` names a plan of the same segment and parent, neither linked to a candidate nor superseded.

A gate repair is a requirement lever that `serves` `gate:NAME` for a gate the parent's Eval failed, or `check:NAME` for
a [check](#check) that a record of the parent failed (`check:resources` also for a parent whose benchmark kept less free
memory than the run's headroom). Its plan is built for the repair whatever it forecasts: checks 5, 6, 7's improvement,
11 and the warnings below do not apply to it. The run's first plan skips the checks that need a parent's Eval and may
import a baseline as is.

Two judgements rest on the forecast alone, so crit records them as `inputs.warnings` instead of refusing the plan: a
forecast whose high stays below half of a needed family's limit without a `limit` gap that measured the bound, and a
candidate from 2 to 5 that forecasts less than +10% on a p1 KPI. A warning says a lever may be missing. It is never a
reason to raise a forecast.

#### Retroactive plans

A plan comes before any code. When the change was built and measured in the work tree first, the plan says so with
`retroactive: true`. crit checks it like any other plan and keeps the flag in `state.plans`, the event and the plan's
[outcome](#outcome), since a forecast made after the measurement says nothing of the planning, and `crit run ... next`
names the run's retroactive plans at hand-off for `summary.md`. The flag is refused where a plan must come first: on a
stop plan, in a [replay](#replays), and as `replay --before PLAN`.

#### Fallbacks

A fallback is a slower path the engine takes where its built path is not available. It is correct, but a candidate
measured on one it did not plan is measured slow, and the fault behind it hides in a speed figure
([charter rule 7](CHARTER.md#shape-of-crit)). There are two kinds:

- a crit kernel that did not build or load here, or does not cover a shape (the engine facts' `kernels` with source
  `fallback` and the reason);
- a decode round, prompt chunk or canvas that runs through the model's `step()` on a GPU instead of a captured graph
  (the facts' `plain_steps`, with the round driver's reasons: a plugin without its `rounds:<slot>` or `prompts:<slot>`
  fact, or a reason a plugin gives in `round_problems()`).

`serve --check` fails `fallbacks` for every one the candidate's plan does not name. Fix the cause (`crit kernels build
NAME` shows a kernel's build errors; a plugin that runs inside a captured round provides the fact) or, where the
fallback is the candidate's design, name it in the plan's `fallbacks` with why. A kernel built with its default knobs on
request (`NAME:untuned`) is named by its id. An external engine's facts record none.

#### Revisions

When building shows the plan was wrong before the candidate exists, record a new plan with `supersedes`. The old plan
stays on disk and in `state.plans`; only the newest plan of a chain can be linked. After a candidate exists, a change of
course is a new candidate with a new plan.

#### Outcome

After `crit run ... eval` retains a completed attempt of a candidate built from a plan, crit writes
`plans/PLAN_ID/outcomes/ATTEMPT.json`, facts without a verdict:

| Field | Content |
| --- | --- |
| Per forecast KPI | The `forecast`, the `measured` score, whether it landed `inside` the range and the relative `error` of the expected value |
| `estimates` | Per estimated KPI: the `estimate`, the `measured` score, whether it `exceeded` the estimate, and the new result's `eval_limit` |
| `levers`, `requirements` | Each lever's forecast `changes` and its `fate`; what each requirement lever `serves` |
| `forecast_on_p2` | The expected gain per tier when most of it falls on p2 instead of p1 |
| `flags` | Greedy decode, held-out decode and follow-up time to first token, when they fell against the parent's Eval by more than their noise |
| `retroactive` | The plan's flag |

### Attempt result

Required: `outcome`, `ended_at`, `exit_code`, `cleanup_settled` (boolean), `logs` (`{path, sha256}` list, even when
empty), `failure` (message of at most 8000 characters, or null; required for an unsuccessful candidate attempt).
Outcomes: `completed`, `failed`, `cancelled`, `timed_out`, `interrupted`, `launch_failed`. Completion needs exit zero,
settled cleanup and an end within the reservation. Every attempt counts against the limit; the candidate's lifecycle
follows its latest attempt, and earlier failures stay recorded. Reservations only record deadlines: the caller
supervises processes and their cleanup. A published reservation must be settled before `seal`, `stop` or `resume`.
Invalid results are rejected before publication, and every reader applies the same validation, retained log hashes
included.

An attempt that ended without proof that its processes are gone (`cleanup_settled` false) keeps its candidate from
being sealed and the run from being resumed. Settle it again, with the same outcome and `cleanup_settled` true, once
they are: its result stays as it is, and `cleanup.json` adds the proof.

### Check

Required: `case_id`, `package_sha256`, `gate`, `criteria_sha256`, `status`,
`rationale`, `evidence` (retained `{path, sha256}` list), `evidence_level`,
`recorded_at`. `criteria_sha256` hashes the run's `correctness` object. Status is
`passed`, `failed`, `unverified` or `not_applicable`; passed checks need retained
evidence, and required failures disqualify. `artifact_verified` means evidence bytes
are bound, not that crit repeated the computation.

`check --from-eval` judges each gate by the Eval gates its criteria name, from the retained result of a `crit run eval`
attempt on the current package under the run's current quality terms (every resume's amendment applied):

| Gate | Judged by |
| --- | --- |
| `arithmetic` | `quality` and `sampling` |
| `functional` | `coverage`, `repeatable`, `request_history`, `prompt_cache`, `retrieval`, `lower_context` and `concurrency` (batched replies equal serial ones, and more clients serve more tokens a second), `exactness` where the result has it, and `speculative_match` when the run requires it |
| `resources` | `capacity`, and the device memory left free at the required context against `vram_headroom_bytes` (host memory comes from `measure`) |

A failed Eval gate fails the check, an unmeasured one leaves it `unverified`; the check cites the result at
`artifact_verified`.

### Serving check

`crit run ... serve --candidate ID --check` is the one check before a candidate's Eval or seal. It records a functional
check per case and keeps its report as `logs/serve-check-ATTEMPT.json`. It runs, in order:

1. The package's plugin tests (`crit plugins test`, cached; `--no-plugin-tests` leaves them out; an external engine has
   none).
2. A look at the engine's own plugins by the rules of crit's [first-class systems](SYSTEMS.md): `first_class_systems`
   counts, by system, the lines that go around one, and its `findings` in the report name each file, line and
   interface. It is a hint and never fails the check.
3. The standard serving checks: consecutive greedy requests, a system message, streaming, a stop string, a client
   cancelling, a tool call and its result, log-probabilities, a template switch, each where declared; the prompt
   activations, KV bytes and [fallbacks](#fallbacks) the plan declared against the ones the engine's facts give; the
   [start](SERVING.md#the-start) and the [full-context prompt step](SERVING.md#errors-and-cancellation); and stopping
   the engine.
4. [crit smoke](../smoke/README.md) at the run's context, and again with the engine reopened at a quarter of it
   (`--no-smoke` leaves it out).
5. With `--data`, crit-eval's gate pre-check. Its hints are reported and never fail the check, which the Eval's gates
   judge; a pre-check that cannot run fails it.

### Profile

`crit run ... profile --candidate ID` serves the packaged, not yet sealed candidate, or an external engine, with the
device's kernel profiler in its environment (crit-eval's tracer: CUPTI on `cuda`, rocprofiler-sdk on `hip`; Linux). It
sends one short request of a case (`--case`, default the first resident one, at `--tokens` output tokens) once to warm
and once traced, and prints per prompt token and per decode token the GPU time, share and launches by kernel family
(`matmul`, `attention`, `recurrence`, `norms`, `elementwise`, `routing`, `copies`, `other`), and the decode step's time
against recon's plain-pass floor. Kernel time is exclusive, so the families sum to the device's busy time. Families come
from kernel names (`crit.run.profile.FAMILIES`), after the rules `--families` gives (`[{"match": NAME_PART, "family":
FAMILY}]`, text or a file); names none classes are listed. It keeps `logs/profile-ATTEMPT.json` and records no check and
no benchmark. `profile` and `kernels` say why where tracing is not possible.

### Ablation

`crit run ... ablate --candidate ID` serves a packaged, unsealed candidate built from
[plugins](PLUGINS.md#ablation) and builds it again with each variant of its `configuration.plugins` (as built, at its
base, without each plugin, with each alone), each in a fresh host (`crit run --same-host` keeps one). Each variant sends
the run's resident cases (warmed until steady, then `--repetitions` 3) and runs crit smoke. The report,
`candidates/ID/logs/ablation-ATTEMPT.json`, holds each variant's per-case medians and smoke items, and per plugin its
change in the engine and alone, the smoke tests it breaks and a verdict. It records no check and no benchmark.

- With `--data`, prefill is scored over the long prompts Eval scores it on. With `--quality` too, each variant's Eval
  quality texts are scored against the reference by the run's drift budget in the first round, so an option that
  approximates the model is judged by its drift.
- Where both variants of a pair draft, a plugin outside the drafter and verifier slots is judged by the time per decode
  round, since a short bench's tokens per round move with what it samples; `judged` names the KPIs a verdict read.
- `--rounds N` serves every variant N times in alternating order. A KPI counts as changed only where every round's
  paired change is on the same side and their median beyond 0.5%, so a 1% change is measurable.

An [external engine](#external-engines) is served as built (`full`) and with `--set OPTION=VALUE[;...]` on the options
its configuration declares (without `--set`, each declared switch flipped), each started again and judged against
`full`. One that declares no option has no ablation, and the report says so.

### Benchmark

Required: `case_id`, `package_sha256`, `case_sha256`, `protocol_sha256`, `identities`, exact `workload`, `metrics`,
`missing_metrics`, `checks`, `outcome`, `started_at`, `ended_at`. `identities` holds `model_sha256`, `input_sha256`,
`hardware_sha256`, `environment_sha256`: canonical hashes of the frozen model manifest, the case's file list, and the
hardware and environment manifests.

`checks` lists the `{path, sha256}` records of the case's checks. When it is missing or empty, `benchmark` binds the
case's latest recorded check per gate for the same package, so publish a case's checks first. A benchmark qualifies only
when its cited checks pass every required gate at the run's evidence level; otherwise it stays `exploratory`, and one
exploratory benchmark keeps the candidate from ever being eligible. So does a required check that did not pass,
whatever follows it.

Each metric is `{unit, samples}` with exactly the declared repetitions; a per-request metric of a case of concurrency N
may instead hold one sample per request, N per repetition:

| Metric | Unit / boundary |
| --- | --- |
| `prefill_tps`, `decode_tps` | `tokens/second` |
| `request_ms`, `load_ms` | `milliseconds`; complete request and model load |
| `peak_ram_bytes`, `peak_vram_bytes` | `bytes` |
| `minimum_free_ram_bytes`, `minimum_free_vram_bytes` | `bytes`; worst free sample determines headroom |
| `ttft_ms` (optional) | `milliseconds`, admission to first emitted token |
| `startup_ms` (optional) | `milliseconds`, launch to ready |
| `perplexity` (optional) | `dimensionless`, ≥ 1; fixed corpus/tokenization/scoring |
| `kl_divergence` (optional) | `nats/token`, ≥ 0; mean KL from a fixed reference's next-token distributions over a fixed corpus |
| `accepted_tokens_per_round` (optional) | `tokens/round`, ≥ 1; emitted tokens per verify round |
| `aggregate_tps` (optional) | `tokens/second`; a repetition's concurrent requests' completion tokens over its wall time (concurrency above 1) |

Absent required metrics need reasons in `missing_metrics`; missing is never zero. Keep metrics paired and every sample.
The reader computes medians grouped by exact model, input, hardware, environment, case, protocol and correctness policy.
Target satisfaction checks all retained benchmarks across required cases, not the fastest series.

### Measured benchmarks

`crit run measure` measures the run's cases on a candidate as a client of `crit serve` gets it. It follows
`crit run ... eval` and `check --candidate ID --from-eval`, and comes before `seal`: its benchmarks bind the checks
recorded before them, and a sealed candidate takes no new benchmark. Before reserving anything it refuses a candidate
whose recorded checks would leave its benchmarks exploratory, and says why:

- a case with no check of a required gate, or whose latest passed one is `reported` where the run requires
  `artifact_verified` evidence: record the checks first;
- a required check that did not pass, or an earlier benchmark whose free memory fell below the run's headroom (or went
  unmeasured): no later record undoes it, and the fix is a new candidate (its plan repairs a failed check with a
  requirement lever serving `check:GATE`, [plan checks](#checks)).

`--exploratory` measures such a candidate anyway, for telemetry or memory during development.

**The request.** Each case keeps its chat request as a retained JSON file `{"messages": [...], "tools": [...]}`
(`tools` optional). Every warmup and repetition streams it to `/v1/chat/completions` at the run's `kv_tokens`, with the
sampling fields and `chat_template_kwargs` it names and the workload's `output_tokens` as `max_tokens`;
`extensions.sampling` and `extensions.chat_template_kwargs` record what was sent. Decode speed is sampled decode: a
request that names no temperature takes crit Eval's sampled-suite sampling for the run (recon.json's
`gathered.eval_sampling`, else temperature 1.0), each repetition with its own seed. One captured at temperature 0
carries `extensions.comparison_only`: a greedy decode compares texts and is never a speed. `ablate`, `profile` and
`kernels` send the same requests. The usage must count the workload's `prompt_tokens`, or the measurement fails. A reply
that ends before `output_tokens` is measured on the tokens it has (`extensions.output_tokens`).

**The metrics.** Times are client-observed from the streamed chunks, as in Eval: time to first token, prefill (the
prompt over it), decode (the tokens after the first over the time to the last) and the request to its last token.
`load_ms` is the time `crit serve` took to load the engine and capture its rounds, `accepted_tokens_per_round` its
telemetry's `tokens_per_round`. Memory is sampled during each request: host `MemAvailable` (Linux) or
`GlobalMemoryStatusEx` (Windows), the resident memory of the engine's host process, and free device memory from
`nvidia-smi`, the driver's whole-GPU view.

**Concurrency.** A case of `concurrency` N sends each warmup and repetition as N copies of its request started together,
to an engine declaring `chat-concurrent-v1` ([concurrent requests](SERVING.md#concurrent-requests)). Every request's
timings are samples of its metrics, and `aggregate_tps` is the repetition's completion tokens over its wall time.
`extensions.concurrency` records the clients, each repetition's `peak_concurrency` (below N, the requests did not
overlap) and the engine's `max_concurrent_requests`.

**The attempt.** The reservation includes time waiting for the machine's engine lock; completion after the deadline
records `timed_out` and publishes no benchmarks. Failures and interruptions settle the attempt too, with its log
(`logs/measure-ATTEMPT.log`). A failed engine cleanup settles it with `cleanup_settled` false, which blocks further
measurement, serving and sealing. An abrupt kill can leave the reservation pending: the next runtime releases the
machine ([ownership and recovery](SERVING.md#ownership-and-recovery)), and the attempt needs an explicit `crit run ...
settle` with the verified cleanup evidence.

### Eval evidence

[Eval](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md) result JSON is not a `check` or `benchmark`
payload and is never imported automatically. `eval` retains it under the candidate before sealing; reference its bytes
from a check's `evidence`. An Eval case cannot be relabelled as a run workload, and Eval's model identity differs from
the run's manifest hash. Report skipped cases and overrides. Eval does not measure physical memory, and an Eval pass
passes no run gate.

Every Eval attempt journals its round beside its result (`candidates/ID/eval/ATTEMPT.journal.jsonl`, crit-eval's
[journal](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#journal-and-resume)). An attempt that stops
for any reason (interrupted, failed, timed out, a disturbed device or a hung engine) is settled with its log, its
journal and what it measured (the result, marked `aborted`). Only a completed attempt's result judges gates.

`eval --resume [ATTEMPT]` measures in a new attempt from the journal of the candidate's newest stopped attempt (or
ATTEMPT's): the journal answers the requests it holds at their recorded times, and the candidate is served only for the
rest. It must be the same package, data and options. An attempt whose process ended without settling is settled
`interrupted` by `--resume` once the machine's engine lock is free and its journal has been untouched for a minute; with
the lock off, settle it first.

### Reusable measurements

A workspace keeps its runs' measurements by what they measured, in `measurements/<kind>/<key sha256>.json`
(`crit.measurements`): every completed Eval (`eval`), the journal of one that scored the fixed texts (`eval-scores`),
every `serve --check` report (`serve-check`) and each plugin's test outcome from it (`plugin-test`). A measurement's key
is its kind and:

- its subject: the package's manifest digest; for the fixed texts' scores the engine's own digest (its configuration and
  files, whichever candidate packages them); for a plugin test the SHA-256 of every file of `plugins/<id>`;
- the GPU: name and compute capability;
- the checkpoint: Eval's model identity, or the digest of the run's model manifest;
- the protocol: crit Eval's protocol, version and code, or crit's version;
- for `eval` and `eval-scores` the environment ([environment.py](../cli/crit/environment.py)): crit's code by content,
  Python and every installed library, the GPUs and their driver, the machine, nvcc, the environment variables crit and
  the device's libraries read, `settings.toml`, and the model folder's files (and a named drafter's) by size and time;
- every option that changes what is measured (parts, stage, context, quality terms, headroom, baseline, data, ...).

`eval --reuse` takes the Eval kept under the exact key instead of measuring: an attempt that copies the kept result
whole, with `reused` naming where it was measured, which the ladder and `check --from-eval` read as any completed Eval.
Any changed field refuses it, naming the fields in which the nearest kept Eval differs. Without `--reuse`, an Eval
whose key is kept says so in its log. Nothing is kept of an Eval during which the environment changed.

**Carried scores.** An Eval that does not certify scores no fixed text again that an earlier completed Eval of the same
engine scored under the same `eval-scores` key: crit-eval
[carries](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#carried-scores) the scores out of that Eval's
journal, once the engine served now scores the first of them the same, bit for bit. They are the one part that follows
from the engine's arithmetic alone; the speeds, memory, request history, long context and honesty check are measured
every time. The result lists each carried text with the attempt that scored it (`quality.carried`), and its summary
starts with a `CARRIED:` line. There is no finer rule: a change of any file, option or part of the environment scores
every text again, since nothing says beforehand which of them move no bit. `--certify`, `--stage full`, `--fresh`, an
external engine and a package without a decisions record score every text; the log names why.

### Stop

Supply `reason`, `critique` (the engine and remaining opportunities), `opportunities`
(ranked list), `cleanup` (`external`, `settled` or `unresolved`), optional `message` and
`headroom`. Reasons: `satisfied` (needs an eligible selected candidate meeting the
targets), `search_exhausted`, `blocked`, `budget_exhausted` (refused while fewer of the
segment's candidates than `candidate_budget` stand on the ladder; once it is used, `candidate`
is refused until a resume), `cancelled`, `interrupted`.

`headroom` is `{"kpis": [{kpi, start, reached, limit, built, cause}]}`, `kpi` one of
`decode`, `prefill`, `ttft`, `context_decode`, `context_ttft` (the last two when Eval
measured the required context), each at most once. `start` and `reached` are Eval
scores, `limit` the physical limit (decode ceiling, prefill compute ceiling, ttft floor
in ms, long-context ceiling and floor), each null when Eval lacks it; `built` is what
was built for the KPI, `cause` the physical cause of any remaining distance. Eval's
`status.stop_record_headroom` fills scores and limits (`start` from `--baseline`).
`search_exhausted` and `budget_exhausted` require decode, prefill and ttft, and
`context_decode` and `context_ttft` when the run's newest Eval measured the long-context curve. The
account is recorded in the `run_stopped` event.

A finished build (`satisfied`, `search_exhausted`, `budget_exhausted`) also says what it leaves open. crit finds the
options of its engine (the selected candidate, else the newest packaged one) left at a manifest's default that nothing in
the run tested: no [ablation](#ablation) served them at another value, and no candidate with a completed Eval set one.
`untested` maps each plugin with such options to why they were left (`kernel-orders` for the faster summation orders a
kernel sweep wrote apart and no candidate took); the stop is refused while one is missing. An option at `auto` or -1 is the
plugin's own choice at load and is listed apart, as `at_load`. What limits the speed is the newest Eval's: each KPI's
score, limit and fraction, and Eval's gaps, largest first. Both are recorded with the stop and shown by `crit run ...
show` (`state.left_open`). `stop --draft --record stop.json` writes the skeleton with every row there.

Stopping early is a plan: `search_exhausted` while the segment still has budgeted candidates requires that the segment's
newest unsuperseded plan is a stop plan whose `inputs` froze the newest completed Eval attempt of the newest candidate
that has one. With the budget used up, no stop plan is needed.

### Origin engine

`crit run create --record request.json --from-engine ENGINE_DIR` starts a run from an engine listed in crit-hub:
`ENGINE_DIR` is its `engines/<owner>/<name>/` folder in a crit-hub checkout (reading the card needs PyYAML). The
request's `origin_engine` then records the engine, the repository, commit and folder of its source, the card's and
lock's hashes, every checkpoint it was measured on with each file's size and SHA-256, its sealed provenance and its
published crit Eval results, each with its quality mode and, where the card states it, the
[exactness](PLUGINS.md#exactness) it was measured at. The results are copied into the run under `captured/origin/`, the
numbers before the run's work.

The agent request tells the agent to check the source out at that commit and make it the first candidate, with
`"lineage": "origin-engine"` in its proposal. Its rung takes a small Eval (stage 1), so the run has a baseline measured
in its own mode before any change: a result judged in another mode does not compare. The request also names a level the
engine was measured at that is below the run's exactness setting, which a strict run refuses. At `resolve`,
`inputs.json` gains `origin_checkpoint`: per checkpoint the files the run's model lacks or stores with other bytes, and
`matched`, the checkpoint the model is, or null. A different checkpoint is recorded, never refused, and `recon
--compare` shows what it changes. crit-hub's exporter writes the origin into the new engine's card as `derived_from`.

### Onto engine

`crit run create --record request.json --onto ENGINE` builds onto an
[engine of routes](ROUTES.md): `ENGINE` is its folder, or `OWNER/NAME` in `PROJECT/engines`. It
does not combine with `--from-engine`. The run is still one model, with its own recon, plans, candidates, Evals and stop
record.

- The request's `onto_engine` records the engine, every route's digest and the route the run starts from (`base`): the
  route of the run's model where the engine has one on this GPU (`own` true, and its candidate replaces the route
  through `crit engine add --replace`), else the newest route. `create` exports that route as a plain package to
  `captured/onto/package/`.
- The first candidate starts from it, a proof of concept like any other. It keeps the plugin versions, tuning and
  decisions the route pins where they apply, with the model plugin for this run's architecture. A change to a plugin
  the engine's routes pin is a new plugin extending it, so no other route's bytes change.
- Once a candidate is selected, `crit engine add ENGINE --workspace RUNS --run RUN` merges it as a route, whose origin
  records the engine it derives from (`derived_from`).
- A run on another GPU than the engine's sweeps and compiles its own kernels and records its own decisions. Where the
  engine has a route for the checkpoint on another GPU, the run is a port (`onto_engine.port`): it starts from the
  route's portable part (`crit engine port`), keeps the plugins as they are, and joins the engine as that GPU's version
  of the route, `MODEL[:NAME]#GPU`.

### Cost

`crit run ... cost` writes `cost.json`, the run's build cost: wall time, the agent's model requests and tokens, and
their API-equivalent price, per candidate and for the run. It reads the coding agent's transcripts (`--transcript`,
repeatable: a Claude Code session JSONL, a Codex rollout JSONL, or a plain JSONL of `{"timestamp", "model",
"input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"}`), counts each response once
and attributes it by time. A candidate's span runs from the previous candidate's seal (the run's creation for the first)
to its own, so its row is what it cost to reach it; requests after the last seal are `selection`, requests before the
run `before_run`, and the run ends at its stop, `--until`, or now. Tokens are priced at Anthropic's list prices per
million tokens; `--prices` adds a model or changes a rate. A model without a price keeps its tokens and makes the
bucket's `usd` null, with the priced part in `usd_priced`. `--agent` names who built the run. `start` states what the
run started from (`scratch`, `from-engine`, `onto` or `port`). The record is written again on each call, and crit-hub's
exporter copies its summary into the engine's card as `built`.

`crit runs starts [PATH ...]` compares the runs under the paths (four levels down) by start: per run its candidates, the
first qualifying one and how many candidates that took, the attempts' hours by operation, and from `cost.json` its
active hours, agent tokens and USD; per start their medians, against those from scratch. Facts, never a target.

### Feedback

What a run learned about crit is kept in `feedback.jsonl` at its root, one `feedback_item` per line: `kind`, `source`,
`summary`, and where it applies (`check`, `scenario`, `slot`, `plugin`, `kernel`, `gpu`, `architecture`,
`candidate_id`, `evidence`).

| Kind | Item |
| --- | --- |
| `preflight_failed` | A preflight scenario that failed on the library's defaults |
| `check_failed`, `fallback` | A `serve --check` item that failed, or a fallback that did not pass |
| `candidate_failed` | A candidate sealed failed or check_failed, with its cause |
| `own_plugin`, `changed_plugin` | A plugin the engine wrote, with the slot it fills; a library plugin it changed |
| `own_kernel` | A plan lever that is the engine's own code beside its yardstick |
| `opportunity` | One the stop record ranked |
| `toolkit` | The agent's own, from `crit run ... feedback --summary TEXT [--slot S] [--plugin P] [--kernel K] [--check C]` |

`serve --check` appends its items as it records them, and `stop` derives the rest from the run's records.
`crit runs backlog [PATH ...]` adds them up across runs, most frequent first, each with its runs (`--json`: every item
with its run); the kinds a run's file does not settle are derived from its records by the same code.

## Files and identities

```text
run-ID/
  run.json, inputs.json          fixed request and resolved inputs
  segments/segment-NNNN.json     bounds, counters and deadline
  segments/segment-NNNN/         agent_request.md and discovery attempts
  events/event-NNNN.json         what happened, in order; an event names its record by path and SHA-256
  captured/                     retained workload files
  captured/origin/              the origin engine's published Eval results (create --from-engine)
  captured/onto/package/        the onto engine's base route as a plain package (create --onto)
  work/                         mutable build scratch
  work/recon.json, recon.md     model recon: gathered facts with sources, frozen block, notes
  plans/plan-NNNN/plan.json     fixed candidate plan and its frozen inputs
  plans/plan-NNNN/outcomes/     ATTEMPT.json: the forecast next to each Eval of its candidate
  candidates/candidate-NNNN/
    candidate.json              fixed proposal/configuration
    source/, source.manifest.json
    package/manifest.json       the plugin package's files and build identities
    attempts/attempt-NNNN/      reservation.json, result.json, cleanup.json (settled again)
    checks/, benchmarks/, logs/
    eval/ATTEMPT.json           Eval results of crit run eval
    outcome.json, seal.json     final outcome and complete inventory
  cost.json                    build cost from the agent's transcripts (crit run cost)
  preflight/KEY/               preflight.json and preflight.md: a preflight's report (crit run preflight)
  .plugin-cache/               what the engines' plugins and the preflight build again at will (crit run stop removes it)
  chats/                       separate requests, replies and conversations
```

Records are UTF-8 JSON with unique keys, finite numbers, integer `schema_version: 1`, the correct `record_kind`, owner
IDs and timezone-aware UTC timestamps. Optional extensions go in `extensions`; invalid versions or fields are rejected.
Limits: **1 MiB per JSON record, 512 candidates per run, 100,000 files per inventory**; link larger evidence.

Paths are canonical forward-slash paths relative to the owning run (or source/package for its inventory); traversal and
symlink/reparse escapes are rejected. File hashes use exact bytes. Canonical JSON hashes use sorted keys, compact
separators, UTF-8 with `ensure_ascii=False` and `allow_nan=False`.

Benchmarks may repeat before sealing. Sealed `built` means runnable without a benchmark claim, and such a candidate can
never be selected: seal one with a passed Eval `completed`, which requires measurements; other lifecycles are `build_failed`, `check_failed`, `benchmark_failed`, `cancelled`, `timed_out`,
`interrupted`. A seal binds the full inventory; any source, flag, configuration, dependency or representation change, or
later evaluation, needs a new candidate. If sealing is interrupted after writing the
outcome, repeat `seal` with the same lifecycle and failure; a different outcome or damaged sealed artifact is rejected.

## Preflight

`crit run ... preflight` is the check before a build: crit's library at its defaults on the run's own checkpoint, in
minutes and without an agent, so a toolkit bug the checkpoint's geometry exposes (a head width no kernel takes, a cache
sized for another vocabulary) is seen before the build pays candidates for it. It needs a checkpoint folder of
safetensors weights and a GPU, and it takes the machine's GPU lock for each load (`--gpu-lock`, else `CRIT_GPU_LOCK`,
else `settings.toml`'s `gpu_lock`; empty: none) and crit's engine lock.

It cuts the checkpoint to its first layers up to the first of every layer kind, with the draft layer and the lookup
tables (`crit.preflight.cut`, into `.plugin-cache/preflight/REVISION/`), prepares crit-eval's data for the cut, and
packages one candidate of the library's plugins at their defaults for it (`crit.preflight.candidate`). A checkpoint no
finished model plugin serves gets a report saying so: the build writes that plugin first. Then, per quality mode the run
asks, it runs `serve --check` on that candidate with these scenarios inside, where they are meaningful
(`crit.preflight.plan`):

| Scenario | Planned where | Sized by |
| --- | --- | --- |
| `short_request`, `cancel_in_prefill` | always | a 64k prompt or the run's context less 1,024 tokens, the smaller |
| `prompt_32k` | the run's context holds it | 32,768 tokens |
| `reopen_at_NNk` | the run's context is above smoke's lower one | smoke's lower context; fails where a closed engine's elastic ranges outlive it |
| `concurrency` | always | the lanes the engine states: each request at once decodes what it decodes alone |
| `prompt_cache_followup` | always | a first turn past the sliding window's ring (twice the window, at least 4,096 tokens, at most half the context): the follow-up's prompt cache must serve half of it |
| `drafting_draft_layer`, `drafting_drafter_seam` | the checkpoint has a draft layer | the greedy reply through each drafter |
| `drafting_companion` | the run names a companion drafter (request `drafters`, `recon --drafter`) | hidden-state-drafters' greedy reply against the reply without it |
| a second load, `MODE/pressure` | routed experts the whole model keeps partly off the device at the run's context | a VRAM ballast leaves the cut its own room at the run's context and the whole model's share of its experts (crit-eval's placement on the run's device); the prompt ladder runs there |

Gates that judge a cut model's text against a whole model's (smoke's `fluent` and `recall`, a tool call's arguments, a
kept draft in `drafts_accepted`) are reported skipped; self-consistency gates stay. Where a prompt's prefix parts from the whole prompt on the cut model
(smoke's `causal` and `causal_long`), the preflight opens the same engine again in the strict exactness setting: if the
prefix matches there without a tolerance, the difference is rounding, which a cut model's near-tied choices amplify, and
the item is reported skipped with both results. The full model's own `crit run serve --check` still judges it. A
scenario the time budget (`--budget-minutes`, default 15) has no room for is left out, and the report says why.

The report, `preflight/KEY/preflight.json` and `preflight.md`, is keyed by crit's engine code and the checkpoint's
revision. `show` and `next` give its counts and failed scenarios. A failed scenario is toolkit feedback: what the build
will meet first, and may fix in its own candidate or report as a crit bug. It is never a gate a candidate must pass.

## Replays

A replay asks what an agent decides at one point of a finished run, without building anything: after a change to crit's
rules or to crit-eval's reports, replays of an old run show whether an agent now plans differently, in minutes instead
of a run.

```text
crit run --root RUN_ROOT --id RUN_ID replay --at CANDIDATE --out DIR --count 3
```

makes `DIR/replay-1` ... `DIR/replay-3`, each a run root holding a copy of `RUN_ID` as it stood when `CANDIDATE`'s
newest completed Eval attempt ended: every file written by then, nothing later. `--before PLAN` ends the copy where that
plan was recorded instead, so it holds the work its agent did after the parent's Eval toward the plan; before the run's
first plan it holds the recon and any work toward the first candidate. `work/` leaves out build products and drafts of
the next plan. Work the agent kept outside the run folder, or only in its session, is not in any replay. The run itself
is only read.

Each replay renders the Eval status of every copied candidate again with today's crit-eval
(`replay/status/CANDIDATE.json` and `.txt`), and `plan --check` there judges the parent's Eval by that status. While
`replay.json` exists, crit refuses every command that records or changes a record in the run. `replay/agent_request.md`
is the replay's brief: the agent studies the run, writes the plan it would record next to `replay/plan.json`, checks it
with `plan --record replay/plan.json --check` and says why in `replay/next.md`. Start one agent per replay, each with
nothing but its replay folder (no memory or notes of the original run), so they decide independently.

`--agent CMD` runs any harness's command once per replay, all at once, in the replay's run folder, with `{brief}`,
`{folder}`, `{root}` and `{number}` replaced (and `CRIT_REPLAY_BRIEF` and `CRIT_REPLAY_FOLDER` set), writes its output
to `replay/agent.log` and its exit to `replay/agent.json`, waits for all and collects:

```text
crit run --root RUN_ROOT --id RUN_ID replay --at CANDIDATE --out DIR --count 3 \
  --agent 'codex exec "Read {brief} and do what it asks."'
```

Agents started some other way are collected afterwards with

```text
crit run --root RUN_ROOT --id RUN_ID replay --collect --out DIR
```

which checks each replay's plan and lists its decision, priorities, levers with their KPI changes, rejections and
forecast.

## Recovery and Resume

A per-operation coordinator lease serializes writers; readers need none. A command publishes its record atomically and
exclusively, then the event that names it, and neither ever changes. The lease names the owner's PID, host and OS, and
excludes writers across OS instances. The `.coordinator.guard` file carries a kernel lock around lease acquisition,
dead-owner recovery and writes; never remove or replace it.

A terminated `crit run` (SIGTERM) releases its lease; a killed one leaves it for `recover`, which verifies a dead owner.
A record whose writer ended before its event gets the event from the next command that writes, `recover` included: what
the event says comes from the record, and a record that does not hold gets none. `recover` never rewrites seals, invents
records, resets counters or starts processes. Live or unproven owners and corrupt identities block it, and it must run
on the owner's host and OS (WSL and Windows process IDs differ).

Before sealing or resuming, settle every reservation and external process tree; a
vanished coordinator does not prove an agent stopped. `resume` keeps the request and
results, appends fresh bounds and requires sealed candidates plus cleanup confirmation.
After a resume, an Eval that stopped goes on with `eval --resume`; measure a sealed candidate from the start again
only when crit, crit-eval, the driver or the device changed since its Eval (the same package can measure several
percent differently in another session). Changing criteria, model or workload needs a new run.
