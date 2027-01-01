"""First-class run/candidate publication commands for local agents."""
import argparse
import json
from pathlib import Path
import signal
import sys

from crit.cli import default_project, named_project
from crit.settings import SETTINGS, device_path, load as load_settings  # noqa: F401 - the machine's settings, read in crit.settings

from .ladder import eval_refusal
from .records import EXACTNESS_SETTINGS, SPECULATIVE_MATCH, exploratory_reason, ineligibility, read_json, safe_path
from .state import RunState
from .store import RunStore


def warn_exploratory(store, run_id, candidate_id, benchmark_id):
    """A benchmark that does not qualify keeps the candidate ineligible; say so when it is recorded. The run view
    shows every series of an unsealed candidate as exploratory, so read the candidate's own projection."""
    candidate = RunState(store.directory(run_id)).projection(candidate_id)
    series = next((s for s in candidate["series"] if s["benchmark_id"] == benchmark_id), None)
    if series and series["qualification"] != "qualified":
        print(f"warning: {benchmark_id} is exploratory and cannot make {candidate_id} eligible: {exploratory_reason(series)}",
              file=sys.stderr)


def warn_ineligible(store, run_id, candidate_id):
    view = store.get(run_id)
    candidate = next((c for c in view["candidates"] if c["candidate_id"] == candidate_id), None)
    if candidate and not candidate["eligible"]:
        reasons = ineligibility(view["run"], candidate)
        print(f"warning: {candidate_id} is sealed but not eligible for select" + (": " + "; ".join(reasons) if reasons else ""),
              file=sys.stderr)


def json_argument(value, option):
    """An option's JSON text, or a file holding it."""
    if Path(value).is_file():
        return read_json(Path(value))
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{option} is neither a file nor JSON: {exc}") from None

def parser():
    """The arguments of crit run (crit mcp offers its tools from them)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=default_project(),
                        help="crit checkout the run follows, whose settings.toml it reads (default: this checkout); a "
                             "crit installed without a checkout takes any folder (default: the current one)")
    parser.add_argument("--root", type=Path, help="Run root; defaults to PROJECT/runs")
    parser.add_argument("--id", help="Existing run identity")
    parser.add_argument("--same-host", action="store_true",
                        help="Reload engines in one resident host (serve --check's reopens, ablate's variants, the "
                             "preflight's reopens, Eval's lower context) instead of one fresh host process an engine, "
                             "the default (crit.run.served.Served)")
    subs = parser.add_subparsers(dest="action", required=True)
    for name, text in (("create", "Create a run and its first segment from a request"),
                       ("resolve", "Freeze the verified model and input identities"),
                       ("plan", "Record the next candidate's plan"),
                       ("check", "Append a case's check evidence to a candidate"),
                       ("benchmark", "Append a case's benchmark evidence to a candidate"),
                       ("stop", "Stop the run with its reason, critique, headroom and cleanup")):
        sub = subs.add_parser(name, help=text)
        sub.add_argument("--record", type=Path, required=name != "check")
        if name in {"check", "benchmark"}:
            sub.add_argument("--candidate", required=True)
    subs.choices["check"].add_argument("--from-eval", nargs="?", const="newest", metavar="ATTEMPT",
                                       help="Instead of --record: record the arithmetic, functional and resources check "
                                            "of every case from the candidate's retained Eval result (default its newest)")
    subs.choices["plan"].add_argument("--check", action="store_true",
                                      help="Run the plan's checks and print the record crit would store, recording nothing "
                                           "(the plan command of a replay)")
    subs.choices["plan"].add_argument("--draft", action="store_true",
                                      help="Instead: write the next plan's skeleton to --record (a new file) and print "
                                           "the facts crit computes for it from the parent's Eval")
    subs.choices["stop"].add_argument("--draft", action="store_true",
                                      help="Instead: write the stop record's skeleton to --record (a new file) and print "
                                           "the engine's defaults nothing in the run tested and what limits its speed")
    subs.choices["plan"].description = ("Record the next candidate's plan after the parent's Eval and before any code: "
                                        "needed flags, strategy, levers, forecast and gates; crit freezes the parent's "
                                        "newest Eval and computes the priorities")
    subs.choices["create"].add_argument("--exactness", choices=EXACTNESS_SETTINGS,
                                        help="The run's exactness setting, frozen at create (default relaxed, or the "
                                             "request's exactness): strict holds a prompt row to the bits of the same "
                                             "token decoded and every serving check to zero tolerance; relaxed lets a "
                                             "candidate take the fastest arithmetic order, judged by the drift budget")
    subs.choices["create"].add_argument("--from-engine", type=Path, metavar="ENGINE_DIR",
                                        help="Start from a crit-hub engine: its engines/<owner>/<name>/ folder (card.yaml, "
                                             "card.lock.json, evidence/) is recorded as the run's origin_engine")
    subs.choices["create"].add_argument("--onto", metavar="ENGINE",
                                        help="Build onto an engine of routes (crit engine): its folder, or OWNER/NAME in "
                                             "PROJECT/engines. The run stays one model; its first candidate starts from "
                                             "the engine's newest route, and its route is recorded as derived")
    sub = subs.add_parser("candidate", help="Allocate a candidate ID and retain its source and proposal")
    sub.add_argument("--source", type=Path, required=True)
    sub.add_argument("--record", type=Path, required=True, help="label, rationale, strategy, configuration, store_decisions, parent/origin IDs")
    sub = subs.add_parser("recon", help="Gather the model's sampling, stop tokens, chat template and config into work/recon.json")
    sub.add_argument("--force", action="store_true", help="Gather again over an existing work/recon.json")
    sub.add_argument("--drafter", type=Path, action="append", metavar="PATH", help="A companion drafter to record "
                     "(EAGLE-3, DFlash or DSpark); repeatable")
    sub.add_argument("--data", type=Path, metavar="DATA", help="crit Eval's prepared data for the run's model with "
                     "its reference scores (crit eval reference): record smoke's reference from them, which crit "
                     "smoke's quality limits are relative to (on an existing recon.json, only that)")
    sub.add_argument("--compare", type=Path, metavar="MODEL", help="Instead: compare the run's model fingerprint with "
                     "another checkpoint's (architecture, weight layout, tokenizer, template) and print what differs")
    sub.add_argument("--copy-acceptance", type=Path, metavar="RECORDS", help="Instead: replay recorded replies (JSONL "
                     "of messages or prompt with output, or prompt_ids with output_ids) through mtp-decode's copy "
                     "drafts on the CPU and print each window and width's acceptance and estimated speedup; record "
                     "them on prompts like the ones served, never crit Eval's")
    sub.add_argument("--column-cost", type=float, default=0.05, metavar="C", help="With --copy-acceptance: what one "
                     "more verified position adds to a decode step, as a fraction of it (default: 0.05)")
    sub = subs.add_parser("capture", help="Write a case's chat request (captured/CASE/request.json) that renders to "
                                          "the workload's prompt tokens with the template variables candidates serve")
    sub.add_argument("--case", default="case-0001")
    sub.add_argument("--text", type=Path, help="File of the user message's text (default: a neutral passage); it is "
                                               "cut to whole words and padded to the exact count")
    sub.add_argument("--instruction", default=None, help="Line after the text (default: a summary request; '' for none)")
    sub.add_argument("--system", help="A leading system message")
    sub.add_argument("--template-kwargs", metavar="JSON", help="chat_template_kwargs the request renders with, over "
                                                               "recon's frozen template_variables (text or a file)")
    sub.add_argument("--inputs", type=Path, metavar="INPUTS_JSON", help="Set the case's manifest row in this resolve "
                                                                        "payload (created when missing)")
    sub = subs.add_parser("build", help="Build a candidate's retained source with the recipe's build.command under a "
                                        "build attempt (log kept, attempt settled), then package the result")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--record", type=Path, required=True, help="Recipe: build {toolchain, command[, dependencies]}; "
                     "the build's outputs are bound as dependencies, and the package is the plugin package Core's "
                     "loader runs")
    sub.add_argument("--seconds", type=float, help="Reservation length (default: the build process cap)")
    sub.add_argument("--drop", action="append", default=[], metavar="GLOB",
                     help="Remove these build-folder paths (intermediates) before packaging; repeatable")
    sub.add_argument("--no-package", action="store_true", help="Build and settle only")
    unrecorded = dict(action="store_true", help="Leave out the record of what the engine's plugins time at load, "
                      "which is made first where the package has none that answers for it (it loads the engine on the "
                      "device)")
    sub.add_argument("--no-decisions", **unrecorded)
    sub = subs.add_parser("package", help="Package a candidate's runnable files and manifest")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--source", type=Path, required=True)
    sub.add_argument("--record", type=Path, required=True, help="Recipe: build {toolchain, command[, dependencies]}")
    sub.add_argument("--no-decisions", **unrecorded)
    sub = subs.add_parser("reserve", help="Consume an attempt before a launch")
    sub.add_argument("--candidate", help="Candidate owner; omit only for discovery")
    sub.add_argument("--operation", choices=("discovery", "build", "check", "benchmark"), required=True)
    sub.add_argument("--seconds", type=float)
    sub = subs.add_parser("settle", help="Settle a reserved attempt: exit, logs, cleanup")
    sub.add_argument("--reservation", required=True, help="Reservation path relative to run")
    sub.add_argument("--record", type=Path, required=True)
    sub = subs.add_parser("measure", help="Benchmark the run's cases on a packaged candidate through crit serve, once "
                                          "its checks are recorded (check --from-eval)")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--seconds", type=float, help="Reservation length (default: the benchmark process cap)")
    sub.add_argument("--exploratory", action="store_true",
                     help="Measure even when the candidate's checks would leave its benchmarks exploratory (not "
                          "recorded, or a required one did not pass), for telemetry or memory: a benchmark that does "
                          "not qualify keeps the candidate from ever being eligible")
    sub = subs.add_parser("eval", help="Run Eval on a packaged candidate through crit serve, quality against the "
                                       "run's model's scores of the fixed texts (scored once into the data)")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--data", type=Path, required=True, help="Eval data directory prepared from the run's model")
    sub.add_argument("--only", action="append", choices=["speed", "quality", "speculative_match", "context", "heldout", "history", "followup", "generality"],
                     help="Run only these Eval parts (repeatable); default all")
    sub.add_argument("--baseline", metavar="RESULT", help="Earlier Eval result to show KPI changes against: a "
                     "candidate's id (its newest completed Eval; one without an Eval is measured by the generality gate "
                     "alone), a result's path in the run folder "
                     "(candidates/ID/eval/ATTEMPT.json) or any other path. A candidate of this run is also "
                     "the engine a certified Eval's generality gate measures beside this one, by turns; without one "
                     "the gate is unmeasured")
    sub.add_argument("--label")
    sub.add_argument("--seconds", type=float, help="Reservation length (default: to the segment's deadline; each "
                                                   "request is bounded by the rates the engine measured)")
    sub.add_argument("--stage", choices=["1", "2", "3", "full"],
                     help="How far Eval measures (crit-eval's protocol stages): by default as far as its budget allows "
                          "at the candidate's measured rates; 1, 2 or 3 at most that far; full every part as before "
                          "stages. On the candidate ladder the candidate's rung sets it: stage 1 on candidate 2, up "
                          "to stage 2 on candidates 3 and 4, a lower stage only below that")
    sub.add_argument("--reuse", action="store_true",
                     help="Take the Eval kept in the workspace's measurements/ under this Eval's exact key (the "
                          "package's bytes, the GPU, the checkpoint, crit Eval's protocol, version and code, crit's code, "
                          "the libraries, driver and settings, the parts, stage, context and quality terms) "
                          "instead of measuring: the result is labelled reused, with where it was measured; "
                          "refused, naming what differs, where any of the key changed")
    sub.add_argument("--fresh", action="store_true",
                     help="Score every fixed text. Without it an Eval that does not certify carries the scores an "
                          "earlier Eval of the same engine gave them, where neither the engine nor anything it runs on "
                          "changed; the result names each one it carried, and everything else is always measured")
    sub.add_argument("--certify", action="store_true",
                     help="The candidate that will ship: stage 3 whatever the budget, then one request at the run's "
                          "kv_tokens, which the resources check needs. On the candidate ladder the full Eval of "
                          "candidate 5 on and of the segment's last budgeted candidate, which crit run eval certifies "
                          "without it")
    sub.add_argument("--budget-minutes", type=float, metavar="MINUTES",
                     help="Eval's wall-clock budget, loads included (default: crit-eval's 45)")
    sub.add_argument("--resume", nargs="?", const=True, metavar="ATTEMPT",
                     help="Go on from an Eval attempt that stopped (interrupted, failed, timed out, a disturbed or hung "
                          "engine): its journal's requests are answered again, the engine loads for the requests left; "
                          "default the candidate's newest journal")
    sub = subs.add_parser("serve", help="Serve a packaged candidate before it is sealed through crit serve, under a "
                                        "check attempt, until Ctrl+C: for the checks a candidate passes before sealing")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--host", default="127.0.0.1")
    sub.add_argument("--port", type=int, default=8000)
    sub.add_argument("--seconds", type=float, help="Reservation length (default: the check process cap)")
    sub.add_argument("--check", action="store_true", help="Run the standard serving checks (consecutive requests, "
                     "system message, streaming, stop string, cancelling, tool call, logprobs, template switch, "
                     "stopping), keep their report and record a functional check per case, then stop; the command "
                          "exits 1 unless the check passed")
    sub.add_argument("--data", type=Path, help="With --check: crit-eval's prepared data for the run's model; the report "
                     "adds the gate pre-check (honesty of short replies and one long reply, request history, device "
                     "memory, the lower context), the gates whole Eval rounds most often fail on, in minutes")
    sub.add_argument("--no-smoke", action="store_true", help="With --check: leave out crit smoke, the quality "
                     "component tests --check runs at the run's context and at a quarter of it (smoke/README.md)")
    sub.add_argument("--no-plugin-tests", action="store_true", help="With --check: leave out the package's plugin "
                     "tests (crit plugins test), which --check runs first")
    sub = subs.add_parser("ablate", help="Serve a candidate built from plugins with each variant of its plugins (as "
                                         "built, at its base, without each and with each alone): a short bench of "
                                         "the run's cases and crit smoke per variant, and what each plugin adds, "
                                         "costs or breaks (docs/PLUGINS.md)")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--variant", action="append", help="Serve only this variant (repeatable), e.g. full, base, "
                     "without:ID, only:ID; crit plugins variants lists them")
    sub.add_argument("--repetitions", type=int, default=3, help="Repetitions per case and variant (default 3)")
    sub.add_argument("--rounds", type=int, default=1, help="Serve every variant this many times in alternating order "
                     "(as listed, then reversed) and compare variants round by round, as crit eval ab pairs two "
                     "engines: a KPI changed where every round's paired change is on the same side and their "
                     "median beyond 0.5%%, so a 1%% change is measurable (default 1: one pass, judged against 3%% "
                     "noise)")
    sub.add_argument("--data", type=Path, help="crit-eval's prepared data for the run's model: each variant also "
                     "decodes Eval's speed cases and held-out prompts at the model's sampling (--seeds seeds each), so "
                     "a plugin whose effect depends on the text is measured on the text Eval scores")
    sub.add_argument("--seeds", type=int, default=3, help="With --data: seeds per Eval case and variant (default 3)")
    sub.add_argument("--set", action="append", metavar="PLUGIN.OPTION=VALUE[;...]", help="An option variant "
                     "(repeatable): the full selection with these options set, served beside it on the same cases (an "
                     "in-process A/B); with --set only full and the option variants run, unless --variant names others. "
                     "exactness=LEVEL, exactness.prompt=LEVEL or exactness.decode=LEVEL among them asks that level of the engine's "
                     "rows (declared, exact, row-exact, repeatable). "
                     "An external candidate takes OPTION=VALUE[;...] on the options its configuration.engine declares")
    sub.add_argument("--quality", action="store_true", help="With --data: also score each variant's Eval quality "
                     "texts against the reference by the run's drift budget (first round), so an option that "
                     "approximates the model is judged by its drift as well as its speed")
    sub.add_argument("--no-smoke", action="store_true", help="Leave out crit smoke on each variant")
    sub.add_argument("--smoke-test", action="append", help="Run only this crit smoke test on each variant (repeatable)")
    sub.add_argument("--seconds", type=float, help="Reservation length (default: the check process cap)")
    sub = subs.add_parser("kernels", help="Trace an external candidate's own processes while it serves the run's cases "
                                          "(crit-eval's CUPTI tracer, Linux) and rank their kernels per phase; where "
                                          "tracing is not possible the report says why")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--nvcc", help="nvcc of a CUDA toolkit that ships CUPTI")
    sub.add_argument("--seconds", type=float, help="Reservation length (default: the check process cap)")
    sub = subs.add_parser("profile", help="Serve a packaged candidate with the kernel profiler its device has "
                                          "(crit-eval's tracer: CUPTI, or rocprofiler-sdk on HIP; Linux) and print "
                                          "per prompt and per decode token the GPU time and launches by kernel family "
                                          "of one short request, and its decode step against recon's plain-pass "
                                          "floor; where profiling is not possible the report says why")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--case", help="The resident case whose request is traced (default the run's first)")
    sub.add_argument("--tokens", type=int, default=32, help="Output tokens of the traced request (default 32)")
    sub.add_argument("--families", metavar="JSON", help="Kernel family rules ahead of the built-in ones, as JSON text or "
                     "a file: [{\"match\": NAME_PART, \"family\": FAMILY}]")
    sub.add_argument("--nvcc", help="nvcc of a CUDA toolkit that ships CUPTI")
    sub.add_argument("--hipcc", help="hipcc of a ROCm that ships rocprofiler-sdk")
    sub.add_argument("--seconds", type=float, help="Reservation length (default: the check process cap)")
    sub = subs.add_parser("seal", help="Close a candidate (sealed candidates are immutable)")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--lifecycle", required=True)
    sub.add_argument("--failure", help="Retained failure message")
    sub = subs.add_parser("select", help="Select a sealed eligible candidate")
    sub.add_argument("--candidate", required=True)
    sub = subs.add_parser("record-routes", help="Serve a candidate with its routing plugin recording routes (options "
                                                "record_routes and trace_path), answer every prompt of a general "
                                                "corpus once and keep the trace crit plugins offload --trace replays")
    sub.add_argument("--candidate", required=True)
    sub.add_argument("--corpus", type=Path, required=True, help="A JSON list of prompts: texts, {\"text\"} or "
                     "{\"messages\"}; general text unrelated to Eval")
    sub.add_argument("--out", type=Path, help="Where the trace goes (default: work/routes/CANDIDATE.json)")
    sub.add_argument("--routes", type=int, default=250000, help="Decode routes the plugin keeps (default 250000)")
    sub.add_argument("--max-tokens", type=int, default=384, help="Tokens of each reply (default 384)")
    sub.add_argument("--seconds", type=float, help="Reservation length (default: the check process cap)")
    sub = subs.add_parser("switch-check", help="After sealing: serve the selected candidate through crit serve, switch "
                                               "to another sealed candidate and back, and compare the selected one's "
                                               "greedy replies (AGENTS.md); written to work/switch-check.json")
    sub.add_argument("--candidate", help="The candidate served first and last (default: the run's selected one)")
    sub.add_argument("--other", help="The sealed candidate switched to (default: the newest other sealed one)")
    sub.add_argument("--prompt", help="The user message each greedy reply answers")
    sub.add_argument("--max-tokens", type=int, default=64, help="Tokens of each reply (default 64)")
    sub = subs.add_parser("resume", help="Open a new segment for more candidates, optionally amending the quality terms")
    sub.add_argument("--candidates", type=int, required=True, help="Candidates on the candidate ladder this segment "
                     "builds (no working time budget)")
    sub.add_argument("--minutes", type=int, help="The segment's safety window (default 30 days)")
    sub.add_argument("--attempt-limit", type=int, default=64)
    sub.add_argument("--external-agent-stopped", action="store_true")
    sub.add_argument("--quality-budget", metavar="JSON", help="Amend the drift budget: any of ppl_ratio_max, kld_mean_max, kld_p99_max")
    sub.add_argument("--exactness", choices=EXACTNESS_SETTINGS, help="Amend the run's exactness setting")
    sub.add_argument("--speculative-match", choices=SPECULATIVE_MATCH,
                     help="Amend whether a speculative engine's greedy output must equal plain greedy decoding")
    sub.add_argument("--approved-by", help="Who approved the amendment (required with --quality-budget, --exactness or "
                                           "--speculative-match)")
    sub = subs.add_parser("feedback", help="Add an item about crit itself to the run's feedback (feedback.jsonl, kind "
                                           "toolkit): what was missing, wrong or slow in crit for this build; crit "
                                           "runs backlog counts it across runs")
    sub.add_argument("--summary", required=True, help="What crit lacked or got wrong, in a sentence or two")
    sub.add_argument("--slot", help="The slot it concerns")
    sub.add_argument("--plugin", help="The plugin it concerns")
    sub.add_argument("--kernel", help="The kernel it concerns")
    sub.add_argument("--check", help="The check it concerns")
    sub = subs.add_parser("cost", help="Account the run's build cost from the agent's transcripts: wall time, tokens and "
                                       "API price per candidate, written to cost.json")
    sub.add_argument("--transcript", type=Path, action="append", required=True, metavar="PATH",
                     help="A Claude Code session, Codex rollout or plain usage JSONL (repeatable)")
    sub.add_argument("--agent", help="The agent and model that built the run, as the record names it")
    sub.add_argument("--prices", help="JSON object or file of {model: {input, cache_read, cache_write_5m, cache_write_1h, "
                                      "output}} in USD per million tokens, over the list prices")
    sub.add_argument("--until", help="Count requests up to this UTC timestamp (default: the run's stop, else now)")
    sub.add_argument("--idle", action="append", metavar="FROM..UNTIL", help="A stretch in which the build was idle "
                     "(the agent's session offline, nothing running), UTC timestamps (repeatable): left out of the "
                     "active hours the record gives beside the wall hours")
    sub = subs.add_parser("replay", help="Copy the run as it stood when a candidate's Eval finished, for an agent to say "
                                         "what it would do next with today's crit and crit-eval (records nothing)")
    sub.add_argument("--at", metavar="CANDIDATE", help="The candidate whose newest completed Eval the replays start from")
    sub.add_argument("--before", metavar="PLAN", help="Instead: the run as it stood just before this plan was recorded "
                     "(with the work done toward it since its parent's Eval, without drafts of the plan)")
    sub.add_argument("--out", type=Path, required=True, help="Folder of the replays: replay-1 ... replay-N, each a run root")
    sub.add_argument("--count", type=int, default=1, help="Replays to make, one per agent (default 1)")
    sub.add_argument("--agent", metavar="CMD", help="Start an agent on every replay at once with this command (any "
                     "harness; {brief}, {folder}, {root} and {number} name the replay's), wait for all, then collect")
    sub.add_argument("--collect", action="store_true", help="Instead: check and list the plans the replays under --out wrote")
    sub = subs.add_parser("preflight", help="Before the build: cut the run's own checkpoint (the first layer of every "
                                            "kind, the draft layer, the tables), package the library's plugins at "
                                            "their defaults for it and serve it as serve --check does, with the "
                                            "scenarios its facts make meaningful sized from the run; the report is "
                                            "kept in RUN/preflight/KEY/ (crit.preflight). A failed scenario is "
                                            "toolkit feedback at the library's defaults, not a gate")
    sub.add_argument("--budget-minutes", type=float, default=None, metavar="MINUTES",
                     help="The preflight's time budget, loads included: a scenario it has no room for is left out and "
                          "says so (default 15)")
    sub.add_argument("--gpu-lock", metavar="FILE", help="The machine's shared GPU lock, an flock file each load takes "
                     "(default: CRIT_GPU_LOCK, else settings.toml's gpu_lock; empty for none)")
    sub.add_argument("--plugin-tests", action="store_true", help="Also run the package's plugin tests first, as "
                     "serve --check does (they test the library's plugins on tiny checkpoints, not this one; the "
                     "release-time stress test runs them)")
    subs.add_parser("next", help="Print the run's one next step: where the run and its open candidate stand, the "
                                 "command to run and why (crit.run.state)")
    subs.add_parser("show", help="Print the run, its state and its candidates as JSON")
    subs.add_parser("recover", help="Release the lease of a crit command that died and add the events it left out; "
                                    "never resets attempts or deadlines")
    return parser


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    if hasattr(signal, "SIGTERM") and signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
        # A terminated command (for example a timeout) unwinds and releases its lease.
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    if args.action != "create" and not args.id:
        command.error("--id is required for an existing run")
    if args.same_host:
        from .served import Served
        Served.one_process = False
    # Eval reads the machine's settings from the settings.toml this run reads, the project's.
    with named_project(args.project):
        return act(command, args)


def act(command, args):
    """Run the parsed action: its result as JSON on stdout and 0, or the error on stderr and 1."""
    try:
        store = RunStore(args.root or args.project / "runs", args.project)
        payload = (read_json(args.record) if getattr(args, "record", None) and not getattr(args, "draft", False)
                   else None)
        if args.action == "create":
            settings = load_settings(args.project)
            if isinstance(payload, dict):
                # Request values win; the run records the headroom it actually used.
                filled = {key: settings[key] for key in ("ram_headroom_gib", "vram_headroom_gib", "context_reserve_gib",
                                                         "context_tokens", "quality_mode") if key in settings}
                device = device_path(args.project, settings)
                if device is not None:
                    # This machine's probe result: the run is built for Eval's max context on it.
                    filled["device"] = str(device)
                payload = {**filled, **payload}
            if args.exactness is not None:
                payload = {**(payload if isinstance(payload, dict) else {}), "exactness": args.exactness}
            if args.onto and args.from_engine:
                command.error("--from-engine and --onto are two starts; give one")
            onto = None
            if args.onto:
                from crit.engine.store import EngineStore
                onto = (args.onto, EngineStore(args.project / "engines").locate(args.onto))
            result = store.create(payload, args.from_engine, onto)
            refusal = eval_refusal(result["run"]["spec"]["model_path"])
            if refusal:
                print(f"crit run create: Eval cannot score this model: {refusal}. Its candidates cannot be measured, "
                      "qualified or certified until it can.", file=sys.stderr)
        elif args.action == "resolve":
            result = store.freeze_inputs(args.id, payload)
        elif args.action == "plan" and args.draft:
            if args.check:
                command.error("plan takes --draft or --check, not both")
            result = store.plan_draft(args.id, args.record)
        elif args.action == "plan":
            result = store.plan(args.id, payload, args.check)
        elif args.action == "next":
            from .state import render
            result = store.next(args.id)
            print(render(result), file=sys.stderr)
        elif args.action == "preflight":
            from ..preflight.plan import BUDGET_MINUTES
            from ..preflight.run import preflight, render
            result = preflight(store, args.id, args.budget_minutes or BUDGET_MINUTES, args.gpu_lock,
                               args.plugin_tests, log=lambda line: print(line, file=sys.stderr, flush=True))
            print(render(result), file=sys.stderr)
        elif args.action == "replay" and args.collect:
            from .replay import collect, render_collected
            result = collect(args.out, args.id, RunStore, args.project)
            print(render_collected(result), file=sys.stderr)
        elif args.action == "replay":
            if bool(args.at) == bool(args.before):
                command.error("replay needs --at CANDIDATE or --before PLAN (or --collect)")
            from .replay import collect, launch, make, render_collected
            result = make(store, args.id, args.at, args.out, args.count, args.before)
            if args.agent:
                result = launch(result, args.agent)
                result["collected"] = collect(args.out, args.id, RunStore, args.project)
                print(render_collected(result["collected"]), file=sys.stderr)
        elif args.action == "candidate":
            result = store.candidate(args.id, args.source, payload)
        elif args.action == "recon" and args.copy_acceptance:
            if args.compare or args.force or args.drafter or args.data:
                command.error("recon --copy-acceptance takes only --column-cost")
            result = store.recon_copy_acceptance(args.id, args.copy_acceptance, args.column_cost)
        elif args.action == "recon" and args.compare:
            result = store.recon_compare(args.id, args.compare)
        elif args.action == "recon":
            result = store.recon(args.id, args.force, args.drafter or (), args.data)
        elif args.action == "package":
            from .recorded import package
            result = package(store, args.id, args.candidate, args.source, payload, decisions=not args.no_decisions)
        elif args.action == "check" and args.from_eval:
            if args.record:
                command.error("check takes --record or --from-eval, not both")
            from .checks import from_eval
            result = from_eval(store, args.id, args.candidate, None if args.from_eval == "newest" else args.from_eval)
        elif args.action == "check" and not args.record:
            command.error("check needs --record or --from-eval")
        elif args.action == "capture":
            from .capture import INSTRUCTION, capture
            result = capture(store, args.id, args.case,
                             args.text.read_text(encoding="utf-8") if args.text else None,
                             INSTRUCTION if args.instruction is None else args.instruction, args.system,
                             json_argument(args.template_kwargs, "--template-kwargs") if args.template_kwargs else None,
                             args.inputs)
        elif args.action == "build":
            from .build import build
            result = build(store, args.id, args.candidate, payload, args.seconds, args.drop, not args.no_package,
                           decisions=not args.no_decisions)
        elif args.action in {"check", "benchmark"}:
            result = store.append(args.id, args.candidate, args.action, payload)
            if args.action == "benchmark":
                warn_exploratory(store, args.id, args.candidate, result["benchmark_id"])
        elif args.action == "reserve":
            result = store.reserve(args.id, args.candidate, args.operation, args.seconds)
        elif args.action == "settle":
            reservation = read_json(safe_path(store.directory(args.id), args.reservation))
            result = store.settle(args.id, reservation, payload)
        elif args.action == "measure":
            from .measure import measure
            result = measure(store, args.id, args.candidate, args.seconds, args.exploratory)
            for record in result:
                warn_exploratory(store, args.id, args.candidate, record["benchmark_id"])
        elif args.action == "eval":
            from .evaluation import baseline_package, baseline_result, evaluate, summary
            result = evaluate(store, args.id, args.candidate, args.data, args.only,
                              baseline_result(store, args.id, args.baseline) if args.baseline else None,
                              args.seconds, args.label,
                              stage=args.stage if args.stage in (None, "full") else int(args.stage),
                              certify=args.certify,
                              budget_seconds=args.budget_minutes * 60 if args.budget_minutes else None,
                              resume=args.resume, reuse=args.reuse, fresh=args.fresh,
                              baseline_package=baseline_package(store, args.id, args.baseline) if args.baseline else None)
            for line in summary(store, args.id, result):
                print(line, file=sys.stderr)
        elif args.action == "serve":
            from .served import serve
            result = serve(store, args.id, args.candidate, args.host, args.port, args.seconds, check=args.check,
                           data=args.data, smoke=not args.no_smoke, plugin_tests=not args.no_plugin_tests)
        elif args.action == "ablate":
            from .ablate import ablate
            result = ablate(store, args.id, args.candidate, args.seconds, args.variant, args.repetitions,
                            smoke=not args.no_smoke, smoke_tests=args.smoke_test, data=args.data, seeds=args.seeds,
                            sets=args.set, rounds=args.rounds, quality=args.quality)
        elif args.action == "kernels":
            from .external import kernels
            result = kernels(store, args.id, args.candidate, args.seconds, args.nvcc)
        elif args.action == "profile":
            from .profile import family_rules, profile, render
            result = profile(store, args.id, args.candidate, args.seconds, args.nvcc, args.hipcc, args.case,
                             args.tokens, family_rules(args.families))
            print(render(result), file=sys.stderr)
        elif args.action == "record-routes":
            from .routes import record_routes
            result = record_routes(store, args.id, args.candidate, args.corpus, args.out, args.routes, args.max_tokens,
                                   args.seconds)
        elif args.action == "switch-check":
            from .switch import PROMPT, switch_check
            result = switch_check(store, args.id, args.candidate, args.other, args.prompt or PROMPT, args.max_tokens,
                                  project=args.project, log=lambda line: print(line, file=sys.stderr, flush=True))
        elif args.action == "seal":
            failure = {"message": args.failure} if args.failure else None
            result = store.seal(args.id, args.candidate, args.lifecycle, failure)
            warn_ineligible(store, args.id, args.candidate)
        elif args.action == "select":
            result = store.select(args.id, args.candidate)
        elif args.action == "resume":
            amend = {key: value for key, value in (("quality_budget", json.loads(args.quality_budget) if args.quality_budget else None),
                                                   ("exactness", args.exactness),
                                                   ("speculative_match", args.speculative_match),
                                                   ("approved_by", args.approved_by)) if value is not None}
            result = store.resume(args.id, args.minutes, args.attempt_limit, args.external_agent_stopped, args.candidates,
                                  amend or None)
        elif args.action == "stop" and args.draft:
            result = store.stop_draft(args.id, args.record)
        elif args.action == "stop":
            result = store.stop(args.id, **payload)
        elif args.action == "feedback":
            result = store.feedback(args.id, args.summary, args.slot, args.plugin, args.kernel, args.check)
        elif args.action == "cost":
            result = store.cost(args.id, args.transcript, args.agent, args.prices, args.until, args.idle)
        elif args.action == "recover":
            result = store.recover(args.id)
        else:
            result = store.get(args.id)
            from ..preflight.records import brief
            result["preflight"] = brief(store.directory(args.id), result["run"]["spec"]["model_path"])
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.action == "serve" and args.check:
            # A check that did not pass fails the command, so a script that chains crit run's steps stops there.
            return 0 if all(c["status"] == "passed" for c in result["checks"]) else 1
        return 0
    except (ValueError, OSError, KeyError, TypeError, RecursionError) as exc:
        from ..errors import report
        report(exc, "ERROR: ", sys.stderr)
        return 1
