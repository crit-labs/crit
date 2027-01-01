"""crit run eval: Eval of a packaged candidate through crit serve, under one eval reservation.

crit serve's resident host loads the candidate's resident chat adapter, packaged and not yet sealed, and Eval
measures it over the chat API like any served engine (crit-eval's docs/README.md#engines-behind-a-server): speed, request
history, held-out prompts, the long-context curve, retrieval and quality, the engine's scores of the fixed quality
texts through its serving paths (chat-score-v1) against the reference scores of the run's model stored under the
data. When the data holds none yet, the run's model scores the texts first (crit eval reference), once, before the
candidate is served; an external engine is asked for its scoring call before that, and one without it is measured for
speed alone. The result is retained under the candidate's eval/ folder for checks to reference; it
publishes no check or benchmark.

Every part runs in one attempt on one loaded engine (the lower-context gate opens its own, at its context). The
attempt journals every engine it opens and every request served beside its result (eval/attempt-N.journal.jsonl,
crit-eval's crit_eval.run.journal), each line synced as it completes; an attempt that stops for any reason
(interrupted, failed, past its deadline, a disturbed or hung engine) keeps its journal and what it measured
(eval/attempt-N.json, `aborted`), and `--resume` measures in a new attempt from where it stopped: the journal's
requests are answered again at their recorded times, the engine loads only for the requests left. Eval
measures in stages (crit-eval's protocol stages): as far as its budget allows at the candidate's measured rates,
and the run's kv_tokens itself only with certify, for the candidate that will ship. On the candidate ladder
(crit.run.ladder) the candidate's rung sets how far: none on candidate 1, at most stage 1 (the small Eval) on candidate
2, at most stage 2 (the medium Eval) on candidates 3 and 4, and the certified Eval (the full one) from candidate 5 on
and on the segment's last budgeted candidate. When Eval refuses the run's model (crit-eval's reference cannot score
it), crit run ... eval records the rung unreachable on the run and reserves nothing. The attempt has no fixed process
cap, since Eval's work scales with the model and the device: it may run to the
segment's deadline, and each request is bounded by the rates the engine measured in it (crit_eval.run.deadline), so a
hung engine stops the attempt.

An Eval that does not certify scores no fixed text again that an earlier Eval of the same engine scored (scores_key):
crit-eval carries the scores out of that attempt's journal (crit_eval.run.carry), the result names each one, and
everything else is measured. `--fresh` scores them all again.
"""
import contextlib
import os
from pathlib import Path
import time

from . import ladder
from .attempt import Attempt, Expired, packaged, remaining, unsealed
from .records import (digest, file_sha, ident, load_run, now, quality_mode, quality_terms, read_json, safe_path,
                      user_quality_budget, write_json)
from .served import Served
from .store import amendments

# Allocator settings the reference may set for its own process (expandable segments) and that crit serve's resident
# host, started from this process, must not inherit: the engine runs under the allocator its user started crit with.
ALLOCATOR_ENV = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")


# Placement scenarios (crit_eval.limits.context.SCENARIOS) in which a pass reads weights from host memory.
OFF_DEVICE = ("sparse_device_host", "sparse_device_host_disk", "dense_device_host")


def summary(store, run_id, outcome):
    """What crit run ... eval prints once Eval has run (outcome: evaluate's, whose status it takes): Eval's status,
    the terms it was judged under (the exactness setting, the quality mode and the speculative match), the priorities
    the run's rule gives while decode and prefill are both needed, how far each KPI stands from its limit, and the
    host_bytes_warning."""
    from crit_eval.reports.status import render
    from .plans import extract, priorities, standing
    status = outcome.pop("status")
    lines = [render(status)]
    # Eval states the goals without an order; the run's priority rule orders them for the next plan.
    order, reason = priorities({"decode": {"needed": True}, "prefill": {"needed": True}}, extract(status))
    lines.append("priorities while decode and prefill are both needed: " + (
        "; ".join(f"{tier} {', '.join(order[tier])}" for tier in ("p1", "p2", "p3") if order[tier])
        if order else reason) + " (crit run ... plan computes them from the plan's needed flags)")
    # How far each prioritized KPI stands from its limit: a low fraction is the next plan's room, not a result.
    lines += ["  " + line for line in standing(status)]
    path = (outcome.get("result") or {}).get("path")
    root = store.directory(run_id)
    result = read_json(safe_path(root, path)) if path else None
    if result is not None:
        from crit_eval.quality.fixed import exactness_of, speculative_match_of
        required = result.get("requirements") or {}
        lines.append(f"judged in exactness {exactness_of(required)}, quality mode {required.get('quality_mode')}, "
                     f"speculative match {speculative_match_of(required)}")
    warning = host_bytes_warning(root, result) if result is not None else None
    return lines + ([warning] if warning else [])


def host_bytes_warning(root, result):
    """What crit run eval prints when recon's placement keeps weights off the device and the Eval result's engine
    declares no host_bytes_per_pass: a note when Eval priced its floors by the placement's memory tiers (crit-eval's
    headroom.tiers), at the engine's measured expert cache hit rate, or with the misses beyond the device's capacity
    unmeasured (an optimistic floor) while the engine reports no expert reads and hits, else a warning that Eval priced
    its pass floor as if every byte came from device memory, a floor it cannot reach. None otherwise."""
    from .recon import RECON_JSON
    facts = safe_path(root, RECON_JSON)
    scenario = (((read_json(facts).get("gathered") or {}).get("placement") or {}).get("scenario")
                if facts.is_file() else None)
    declared = ((result or {}).get("engine") or {}).get("host_bytes_per_pass")
    if scenario not in OFF_DEVICE or isinstance(declared, dict) and (declared.get("link") or declared.get("cpu")):
        return None
    priced = (((result or {}).get("headroom") or {}).get("host_pass") or {})
    if priced.get("source") == "placement":
        rate = priced.get("hit_rate")
        rate = f"a {rate:.0%}" if isinstance(rate, (int, float)) else "an unmeasured"
        return (f"NOTE: recon's placement is {scenario} and the candidate declares no host_bytes_per_pass, so Eval priced "
                f"its floors by the placement's memory tiers at {rate} expert cache hit rate "
                f"({priced.get('hit_rate_source')}). Report expert_reads and expert_hits in the decode telemetry for the "
                "cache's own hit rate, or host_bytes_per_pass ({\"link\", \"cpu\"} bytes per pass) for the engine's own "
                "path.")
    return (f"WARNING: recon's placement is {scenario} (weights read from host memory), but the candidate declares no "
            "host_bytes_per_pass, so Eval priced its pass floor as if every weight were on the device. Report "
            "{\"link\": bytes copied over the host link, \"cpu\": bytes the CPU computes from} per pass in the "
            "engine's facts: Eval then prices a reachable floor by source and keeps the all-on-device fraction "
            "(fixed_decode) beside it.")


@contextlib.contextmanager
def own_allocator_env():
    """Restore ALLOCATOR_ENV as it was when the block began: a reference that exports them (crit-eval before its
    allocator change) leaves the served engine's environment as it found it."""
    before = {key: os.environ.get(key) for key in ALLOCATOR_ENV}
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def check_sampling(run, prepared, data, model):
    """The data's sampled-suite sampling is the model's own unless the user overrode it for this run (eval_sampling at
    create); then the data must be prepared with exactly that override."""
    wanted = (run["spec"].get("eval_sampling") or {}).get("settings")
    source = prepared.get("sampling_source")
    if wanted is not None and (source != "override" or prepared.get("sampling") != wanted):
        flag = ",".join(f"{key}={value}" for key, value in wanted.items())
        raise ValueError(f"This run measures sampled decode at the user's sampling {wanted}: prepare the data with it "
                         f"(crit eval prepare --model {model} --data NEW_DIR --sampling {flag})")
    if wanted is None and source == "override":
        raise ValueError(f"{data} was prepared with a sampling override {prepared.get('sampling')}, which only the user "
                         "sets, for a run that declares it (eval_sampling at create): prepare the data again without "
                         "--sampling")


def resumable(store, run_id, root, folder, attempt=None):
    """The journal of the candidate's Eval attempt a new attempt resumes: `attempt`'s, else the newest that has one.
    An attempt that completed has nothing left to measure."""
    from crit_eval.run.journal import SUFFIX
    found = sorted((folder / "eval").glob("attempt-*" + SUFFIX))
    if attempt is not None:
        found = [p for p in found if p.name == ident(attempt, "attempt") + SUFFIX]
    if not found:
        raise ValueError(f"{folder.name} has no Eval journal" + (f" for {attempt}" if attempt else "")
                         + " to resume: run crit run ... eval without --resume")
    path = found[-1]
    name = path.name[:-len(SUFFIX)]
    outcome = folder / "attempts" / name / "result.json"
    if not outcome.is_file():
        settle_abandoned(store, run_id, root, folder, name, path)
    if read_json(outcome)["outcome"] == "completed":
        raise ValueError(f"{name} completed: its result stands, nothing is left to resume")
    return path


# How long a journal stays untouched before an unsettled attempt's process counts as gone (with the lock free).
QUIET_SECONDS = 60


def settle_abandoned(store, run_id, root, folder, name, journal):
    """Settle an Eval attempt whose process ended without settling it (killed, its session or the machine stopped) as
    interrupted, with its journal and what it measured as evidence. Eval holds the machine's engine lock while it
    measures: the lock free and the journal untouched for a minute prove no process measures for the attempt any more."""
    from crit_core.machine import engine_lock, lock_path
    if lock_path() is None:
        raise ValueError(f"{name} is not settled and the machine's engine lock is off, so nothing proves its process "
                         "ended: settle it (crit run ... settle) before resuming its journal")
    if time.time() - journal.stat().st_mtime < QUIET_SECONDS:
        raise ValueError(f"{name} is not settled and its journal was written in the last minute: its Eval may still "
                         "run; wait for it, or stop it")
    try:
        with engine_lock(f"crit run eval --resume {name}", wait=False):
            pass
    except RuntimeError as busy:
        raise ValueError(f"{name} is not settled and {busy}: its Eval may still run; stop it first") from None
    reservation = read_json(folder / "attempts" / name / "reservation.json")
    kept = [folder / "logs" / f"eval-{name}.log", journal, folder / "eval" / f"{name}.json"]
    store.settle(run_id, reservation, {
        "outcome": "interrupted", "ended_at": now(), "exit_code": None, "cleanup_settled": True,
        "logs": [{"path": p.relative_to(root).as_posix(), "sha256": file_sha(p)} for p in kept if p.is_file()],
        "failure": "The Eval process ended without settling its attempt (settled by --resume: the machine's engine "
                   "lock was free and the journal untouched)"})


def baseline_result(store, run_id, value):
    """The Eval result --baseline names: a candidate of the run (its newest completed Eval result), a path in the run
    folder (candidates/ID/eval/ATTEMPT.json, as crit prints them), or any other path, absolute or from the working
    directory. None for a packaged candidate without a completed Eval (sealed on its checks): the generality gate
    measures its package (baseline_package) beside this one and needs no result of it; nothing else compares with it."""
    from .checks import eval_results
    root = store.directory(run_id)
    text = str(value)
    if (root / "candidates" / text).is_dir() and "/" not in text and "\\" not in text:
        found = eval_results(root / "candidates" / text)
        if not found:
            if baseline_package(store, run_id, value) is None:
                raise ValueError(f"--baseline {text}: the candidate has no completed Eval result and no package the "
                                 "generality gate could measure")
            return None
        return read_json(found[-1])
    path = Path(text)
    if not path.is_absolute() and not path.is_file() and (root / path).is_file():
        path = safe_path(root, text)
    if not path.is_file():
        raise ValueError(f"--baseline {text}: no Eval result there, in the run folder or from the working directory; "
                         "give a candidate's id for its newest completed Eval")
    return read_json(path)


def baseline_package(store, run_id, value):
    """The package folder of the candidate whose result --baseline names (its id, or a path under its folder), which
    Eval's generality gate measures again beside this candidate: None for a result from elsewhere and for an external
    engine, which leave that gate unmeasured, saying so."""
    from .external import candidate_spec
    root = store.directory(run_id).resolve()
    path = root / "candidates" / str(value)
    if not path.is_dir():
        path = next((p for p in (Path(value), root / str(value)) if p.is_file()), Path(value)).resolve()
    if not path.is_relative_to(root / "candidates") or path == root / "candidates":
        return None
    folder = root / "candidates" / path.relative_to(root / "candidates").parts[0]
    package = folder / "package"
    return package if (package / "manifest.json").is_file() and candidate_spec(folder) is None else None


def eval_protocol():
    """crit Eval as a measurement's key names it: its version, protocol and code (a checkout changes
    between versions)."""
    import crit_eval
    from crit_eval import EVAL_DIR, load_json
    from crit_eval.run.carry import code_sha256
    return {"crit_eval": crit_eval.__version__, "protocol": load_json(EVAL_DIR / "protocol.json")["protocol"],
            "code_sha256": code_sha256()}


def scores_key(folder, configuration, device, prepared, environment, kv_tokens, one_process):
    """(key, why not) of the fixed texts' scores by the candidate packaged in `folder` (crit.measurements, eval-scores).
    The subject is what the engine is (package_digest): its configuration and files, not its candidate, so an engine
    packaged again is the same one. No key for an engine whose arithmetic the package does not settle: an external one,
    and one that times its choices when it loads."""
    from crit.engine.routes import gpu_of, package_digest
    from crit.measurements import measurement_key
    from .external import spec_of
    from .recorded import answers
    if spec_of(configuration) is not None:
        return None, "an external engine's code is not in its package"
    try:
        subject = {"engine_sha256": package_digest(folder / "package")}
    except ValueError as refused:
        return None, str(refused)
    if not answers(folder / "package", configuration, kv_tokens):
        return None, "the package holds no decisions record, so each load times its choices again"
    return measurement_key("eval-scores", subject, gpu_of(device), prepared["model"]["sha256"], eval_protocol(),
                           {"context_tokens": kv_tokens, "one_process": bool(one_process)}, environment), None


def kept_scores(measurements, key, log):
    """The journal of the kept Eval that scored the fixed texts under exactly `key`; None without one, the log
    saying why."""
    found = measurements.lookup(key)
    if "reuse" not in found:
        log(f"crit run eval: every fixed text is scored: {found['refused']}")
        return None
    kept = found["reuse"]["result"]
    path = measurements.root.parent / kept["path"]
    if not path.is_file() or file_sha(path) != kept["sha256"]:
        log(f"crit run eval: every fixed text is scored: the kept journal {kept['path']} is gone or changed")
        return None
    return path


def eval_key(package_sha, device, prepared, data, options, parts, environment):
    """The measurement key of an Eval (crit.measurements): the package it measured, the GPU, the checkpoint as Eval
    identifies it, crit Eval itself (eval_protocol), the environment (crit.environment) and every option that changes
    what it measures, the prepared data's sha256 among them (the baseline as the digest of the result it is). The label
    is a name, not a measurement, and stays out."""
    from crit_eval.quality.prepare import PREPARED
    from crit.engine.routes import gpu_of
    from crit.measurements import measurement_key
    chosen = {name: options.get(name) for name in (
        "stage", "certify", "budget_seconds", "context_tokens", "quality_budget", "exactness", "speculative_match",
        "quality_mode", "vram_headroom_bytes", "context_reserve_bytes")}
    # The baseline is the result --baseline resolved to (baseline_result): its content, not where it was read from.
    chosen["baseline"] = digest(options["baseline"]) if options.get("baseline") is not None else None
    chosen["context_basis"] = {k: v for k, v in (options.get("context_basis") or {}).items() if k != "device_file"}
    # The baseline's package, which the generality gate measures: another one, another Eval.
    if options.get("baseline_package") is not None:
        chosen["baseline_package"] = digest(read_json(Path(options["baseline_package"]) / "manifest.json"))
    return measurement_key("eval", {"package_sha256": package_sha}, gpu_of(device), prepared["model"]["sha256"],
                           eval_protocol(),
                           {**chosen, "parts": sorted(parts), "prepared_sha256": file_sha(Path(data) / PREPARED)},
                           environment)


def evaluate(store, run_id, candidate_id, data, parts=None, baseline=None, seconds=None, label=None, stage=None,
             certify=False, budget_seconds=None, resume=None, reuse=False, baseline_package=None, fresh=False):
    """Reserve, score the data's quality texts on the run's model unless stored, serve the candidate, run Eval on it
    over the chat API, stop the server and settle. baseline_package: the baseline
    engine's package folder (baseline_package()), for the generality gate. stage, certify and budget_seconds: how far Eval measures
    (crit_eval.run.runner.run). resume: True or an attempt id: go on from that Eval attempt's journal (the newest's
    with True), which must have measured this package with the same options. Returns the retained result (path
    relative to the run, sha256) and its status. Every completed Eval is kept in the workspace's measurements/ by its
    key (eval_key, crit.measurements); `reuse` takes the one kept under this Eval's exact key instead of measuring
    (an attempt that copies it, labelled `reused` with where and why), and is refused, naming the fields that differ,
    where the key changed. An Eval that does not certify takes the fixed texts' scores of an earlier one of the same
    engine (scores_key); `fresh` scores them again."""
    from crit_eval import load_json, machine_settings
    from crit_eval.quality.prepare import PREPARED, model_identity, prepared_template
    from crit_eval.run.journal import path_for
    from crit_eval.run.runner import PARTS
    from .external import candidate_spec
    if fresh and (reuse or resume):
        raise ValueError("--fresh measures everything; --reuse and --resume take what an earlier Eval measured: "
                         "give one")
    root = store.directory(run_id)
    run = load_run(root)
    folder = unsealed(root, candidate_id)
    parts = tuple(parts or PARTS)
    packaged(folder, "measuring", "Eval measures")
    if ladder.serve_check_failed(root, candidate_id):
        raise ValueError(f"{candidate_id}'s newest serve --check failed, so it is a draft: seal it check_failed with "
                         "what stopped it and build the fix as a new candidate from the same plan; an Eval of a draft "
                         "would count it on the ladder")
    # The candidate ladder: the rung says how far Eval measures the candidate, and refuses more.
    rung = ladder.scope_of(root, candidate_id)
    stage, certify = ladder.eval_options(rung, stage, certify, candidate_id)
    model, data = run["spec"]["model_path"], data.absolute()
    # Eval's refusal of the run's model reaches no rung's Eval: the run records the rung unreachable, and goes on
    # from the candidates sealed built, none of them certified.
    refusal = ladder.eval_refusal(model)
    if refusal:
        found = store.rung_unreachable(run_id, candidate_id, rung, refusal)
        raise ValueError(f"Eval cannot measure this run's model, so the run records {ladder.state_text(found)}. Seal "
                         f"{candidate_id} built (crit run ... seal --candidate {candidate_id} --lifecycle built) once "
                         "serve --check passed: it stands on the ladder, the next plan starts from it, and no "
                         "candidate is certified")
    # A refusal that no longer holds (the environment it named fixed) clears the record while it stands no candidate on
    # the ladder: the run certifies after all.
    store.rung_reachable(run_id, candidate_id)
    if not (data / PREPARED).is_file():
        raise ValueError(f"{data} holds no {PREPARED}: prepare it from the run's model first "
                         f"(crit eval prepare --model {model} --data {data})")
    prepared = load_json(data / PREPARED)
    if prepared["model"]["sha256"] != model_identity(model, prepared_template(prepared))["sha256"]:
        raise ValueError(f"{data} was prepared from another model than the run's")
    check_sampling(run, prepared, data, model)
    constraints = run["spec"]["hardware_constraints"]
    basis = constraints.get("context") or {}
    # The probe the run's context was derived from gives Eval its physical limits while its bytes are unchanged.
    probe = Path(basis["device_file"]) if basis.get("device_file") else None
    device = read_json(probe) if probe and probe.is_file() and file_sha(probe) == basis["device_sha256"] else None
    settings = machine_settings()
    reserve = settings.get("context_reserve_gib")
    earlier = resumable(store, run_id, root, folder, None if resume is True else resume) if resume else None
    from crit.environment import environment
    from crit.measurements import FOLDER, MeasurementStore, reused_label
    measurements = MeasurementStore(store.root / FOLDER)
    package_sha = digest(read_json(folder / "package" / "manifest.json"))
    # The terms in force now (the newest segment's amendments), which the attempt's reservation takes.
    latest = amendments(root, max(p.stem for p in (root / "segments").glob("segment-*.json")))
    _, latest_exactness, latest_match = quality_terms(run["spec"]["correctness"], latest)
    key_options = dict(device=device, baseline=baseline, baseline_package=baseline_package,
                       quality_budget=user_quality_budget(run["spec"]["correctness"], latest) or None,
                       exactness=latest_exactness, speculative_match=latest_match,
                       quality_mode=quality_mode(run["spec"]["correctness"]),
                       context_tokens=constraints["kv_tokens"], context_basis=basis,
        vram_headroom_bytes=constraints["vram_headroom_bytes"],
        context_reserve_bytes=round(reserve * (1 << 30)) if reserve is not None else None, stage=stage,
        certify=certify, budget_seconds=budget_seconds)
    configuration = read_json(folder / "candidate.json")["configuration"]
    around = environment(model, configuration, store.project)
    key = eval_key(package_sha, device, prepared, data, key_options, parts, around)
    scores, unkept = scores_key(folder, configuration, device, prepared, around, constraints["kv_tokens"],
                                Served.one_process)
    found = measurements.lookup(key)
    reused = None
    if reuse:
        if resume:
            raise ValueError("--reuse takes a whole kept Eval; --resume goes on from an attempt's journal: give one")
        if "reuse" not in found:
            raise ValueError(f"--reuse: refused, {found['refused']}; an Eval is reused only where its key is unchanged, "
                             "so run it without --reuse")
        reused = found["reuse"]
        kept = store.root / reused["result"]["path"]
        if not kept.is_file() or file_sha(kept) != reused["result"]["sha256"]:
            raise ValueError(f"--reuse: refused, the kept result {reused['result']['path']} is gone or changed")
    attempt = Attempt(store, run_id, candidate_id, "eval", seconds, "eval", "Eval", "Eval")
    reservation = attempt.reservation
    changes = amendments(root, reservation["segment_id"])
    _, exactness, match = quality_terms(run["spec"]["correctness"], changes)
    # Only the limits the user set: Eval applies its mode's own, and the checkpoint's stored allowance where none is set.
    budget = user_quality_budget(run["spec"]["correctness"], changes) or None
    options = dict(label=label, device=device, baseline=baseline, baseline_package=baseline_package,
                   # The generality gate opens both packages itself; an external engine has none to open.
                   package=folder / "package" if candidate_spec(folder) is None else None, quality_budget=budget, exactness=exactness,
                   speculative_match=match,
                   quality_mode=quality_mode(run["spec"]["correctness"]),
                   context_tokens=constraints["kv_tokens"], context_basis=basis,
                   # The run's VRAM headroom, which every candidate's configuration states and Core's loader leaves
                   # free: Eval judges the engine's memory by the headroom it was built and served with.
                   vram_headroom_bytes=constraints["vram_headroom_bytes"],
                   context_reserve_bytes=round(reserve * (1 << 30)) if reserve is not None else None,
                   stage=stage, certify=certify, budget_seconds=budget_seconds,
                   # What makes this attempt's measurements the ones a resumed attempt may answer from.
                   identity={"run_id": run_id, "candidate_id": candidate_id, "package_sha256": reservation["package_sha256"],
                             "parts": sorted(parts), "label": label},
                   resume=earlier, scores_key=scores)
    out = folder / "eval" / f"{attempt.id}.json"
    journal = path_for(out)
    store.eval_started(run_id, reservation, journal, earlier)
    with attempt.running() as log:
        out.parent.mkdir(parents=True, exist_ok=True)
        if reused is not None:
            result = read_json(store.root / reused["result"]["path"], max_bytes=256 << 20)
            result["reused"] = {**reused_label(reused, found["why"]), "parts": sorted(parts)}
            write_json(out, result, max_bytes=256 << 20)
            log(f"crit run eval: reused the Eval kept under key {reused['key_sha256'][:12]} ({found['why']}), measured "
                f"by {reused['source'].get('run_id')}/{reused['source'].get('candidate_id')} {reused['source'].get('attempt')}")
        else:
            if "reuse" in found:
                log(f"crit run eval: an Eval of this exact key is kept ({found['reuse']['key_sha256'][:12]}); "
                    "--reuse takes it instead of measuring")
            if "quality" in parts and not (certify or stage == "full" or fresh or resume):
                if scores is None:
                    log(f"crit run eval: every fixed text is scored: {unkept}")
                else:
                    options["carry"] = kept_scores(measurements, scores, log)
            result = _measure(store, run_id, candidate_id, attempt, attempt.deadline_at, model, data, out, parts,
                              options, log)
    # Eval and the server ran in this process; the resident host's exit is part of the cleanup. The journal and the
    # result (complete, or what an attempt that stopped measured) are evidence beside the log.
    settled = attempt.settle(evidence=(journal, out))
    if (settled.get("outcome") == "completed" and reused is None and out.is_file()
            and (result.get("status") or {}).get("gates") is not None
            # Changed while it measured (crit edited, a library installed): nobody can say which one it measured.
            and environment(model, configuration, store.project) == around):
        source = {"run_id": run_id, "candidate_id": candidate_id, "attempt": attempt.id}
        measurements.record(key, result={"path": out.relative_to(store.root).as_posix(), "sha256": file_sha(out)},
                            source=source)
        if scores is not None and (result.get("quality") or {}).get("status") == "scored" and journal.is_file():
            measurements.record(scores, result={"path": journal.relative_to(store.root).as_posix(),
                                                "sha256": file_sha(journal)}, source=source)
    attempt.finish(f"; its journal keeps what it measured: crit run --id {run_id} eval --candidate {candidate_id} "
                   f"--resume {attempt.id} goes on from there" if journal.is_file() else "")
    # A candidate created from a plan gets the plan's outcome: its forecast next to what Eval measured.
    planned = store.plan_outcome(run_id, candidate_id, attempt.id)
    return {"result": {"path": out.relative_to(root).as_posix(), "sha256": file_sha(out)}, "status": result["status"],
            **({"plan_outcome": f"plans/{planned['plan_id']}/outcomes/{attempt.id}.json"} if planned else {})}


class Opening:
    """Eval's engines for a packaged candidate (crit_eval.run.runner.run takes it as its adapter): every engine Eval opens
    is the candidate served at the context Eval asks for, the run's or the lower-context gate's, and stops when Eval
    closes it: through crit serve (EvalEngines), or from an external candidate's launch command (ExternalEngines)."""

    def create_eval_engine(self, context):
        from crit_eval.run import chat
        _, api, port = self.open(context["context_tokens"])
        served = chat.Server("http://127.0.0.1:%d/v1" % port, self.prepared, api.model).create_eval_engine(context)
        # Eval opens engines one after another: the next one is built in the same resident host (Served.open), or
        # an external engine started again at another context, and the server stops when Eval's attempt ends
        # (Served.until). Eval's close is the engine's close in the host, whose report it reads (close_report).
        served.close = self.close_report
        return served

    def close_report(self):
        """What Eval's close of an engine returns (crit-eval's docs/ADAPTER.md close()): None, an engine Eval cannot
        see close (an external candidate's)."""
        return None

    def release(self):
        """Give the device back before Eval's generality gate opens the candidate and the baseline itself (crit-eval's
        run/generality.py)."""
        self.stop()

    def scores_text(self, model, data, tokens):
        """Whether the engine can score fixed text, which the reference's scores are for. A plugin package is taken
        to: crit serve has the call, for any package that declares it."""
        return True


class EvalEngines(Opening, Served):
    def close_report(self):
        """The engine's close in the resident host (Served.close_engine) and Core's report of it ({returned, judged,
        message}): Eval's lower-context round records it and fails the gate where the close kept its memory."""
        return self.close_engine()

    def __init__(self, store, run_id, candidate_id, attempt, kv_tokens, prepared, log, deadline_at):
        # crit serve's own bound on a request is the attempt's deadline: Eval bounds each request by what it measured.
        super().__init__(store, run_id, candidate_id, attempt, kv_tokens, log, "Eval",
                         timeout=min(86400, max(1.0, remaining(deadline_at))))
        self.prepared = prepared


def eval_engines(store, run_id, candidate_id, attempt, kv_tokens, prepared, log, deadline_at):
    """Eval's engines for the candidate under `attempt` (attempt.Attempt), by its kind."""
    from .external import External, candidate_spec

    class ExternalEngines(Opening, External):
        def scores_text(self, model, data, tokens):
            """Whether the engine answers the scoring call (Eval asks it as it opens any server), asked before the
            reference scores data that holds no scores: that takes the device for minutes to hours, for nothing where
            the engine is measured for speed alone. Such an engine stays up for its Eval; one that scores is stopped,
            since the reference needs the device to itself."""
            from crit_eval.quality.fixed import STORE
            from crit_eval.run.adapters import open_engine
            if (data / STORE / "index.json").is_file():
                return True
            engine, _ = open_engine(self, model, {}, speculative=True, context_tokens=tokens)
            if callable(getattr(engine, "score", None)):
                self.stop()
                return True
            log("quality: the engine has no scoring call (POST /v1/crit/score), so the reference scores nothing and "
                "Eval measures speed alone")
            return False
    if candidate_spec(safe_path(store.directory(run_id), f"candidates/{candidate_id}")) is None:
        return EvalEngines(store, run_id, candidate_id, attempt.id, kv_tokens, prepared, log, deadline_at)
    served = ExternalEngines(store, run_id, candidate_id, attempt, kv_tokens, log, "Eval",
                             timeout=min(86400, max(1.0, remaining(deadline_at))))
    served.prepared, served.deadline_at = prepared, deadline_at
    return served


def _measure(store, run_id, candidate_id, attempt, deadline_at, model, data, out, parts, options, log):
    """Score the data's quality texts unless stored, then measure through crit serve; a failed engine cleanup raises
    with `settled` False."""
    from crit_core.machine import engine_lock
    from crit_eval import load_json
    from crit_eval.quality.prepare import PREPARED
    from crit_eval.quality.reference import score_data
    from crit_eval.run.runner import run as run_eval
    served = eval_engines(store, run_id, candidate_id, attempt, options["context_tokens"], load_json(data / PREPARED),
                          log, deadline_at)
    lock = engine_lock(f"crit run eval {run_id} {candidate_id}", deadline=time.monotonic() + remaining(deadline_at))
    with lock, served.until(deadline_at):
        if "quality" in parts and served.scores_text(model, data, options["context_tokens"]):
            def check():
                # Between the reference's layers and texts: scoring stops at the reservation's deadline.
                if remaining(deadline_at) <= 0:
                    raise Expired("Eval passed its reserved deadline while the reference scored the quality texts")
            from crit_eval.quality.fixed import STORE
            from crit_eval.quality.packages import fetch, source
            # A published package's scores, when the data holds none and the source has them. Both quality modes judge
            # against the same scores. Speed's limits also read the allowance (protocol quality.allowance), and every
            # run lists the checkpoint's 16-bit baseline beside its drift (protocol quality.baseline, reported): a
            # package carries both when it has them, and score_data measures each by default where the data holds
            # scores without it (the first scoring of new data runs the baseline pass too), so their absence is no
            # reason to fetch again.
            if source() is not None and not (data / STORE / "index.json").is_file():
                fetch(model, data, source(), log)
            with own_allocator_env():
                how = score_data(model, data, log, check)
            log(f"quality: reference scores of {how['positions']:,} positions {how['method']}"
                + (f" in {how['seconds']:.0f} s" if how["method"] == "scored" else ""))
        # Eval closes every engine it opens, also when a part fails.
        result = run_eval(served, model, data, out, {}, parts, log=log, **options)
        if result.get("aborted"):
            raise ValueError("Eval aborted the round: " + result["aborted"]["detail"])
    return result
