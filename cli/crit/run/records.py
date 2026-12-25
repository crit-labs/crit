"""Strict first-class run records and deterministic candidate projections."""
from datetime import timedelta
import functools
import hashlib
import json
from pathlib import Path
import re
import statistics

# The strict-record helpers every part of crit shares live in crit.records; run records name them from here as before.
from ..records import (GIB, HASH_PARALLEL_BYTES, MAX_FILES, MAX_JSON_BYTES, digest, file_sha, inventory,  # noqa: F401
                       keys, now, number, read_json, safe_path, sha, text, timestamp, verification_scope,
                       verify_inventory, write_json)

MAX_CANDIDATES = 512
# How far a record's time may read before one it follows when two processes stamped them (a segment's start and the
# candidate a later command created, a reservation and the attempt's end): a virtual machine's wall clock kept in step
# with its host's (WSL's) steps back by up to a second at times. Within one process crit's clock never steps back
# (crit.records.utc_now); the times a record must end by are kept exactly.
CLOCK_SLACK = timedelta(seconds=2)
WEIGHTS_POLICIES = {"as_stored", "transformable"}  # run: may candidates change stored weights?
# The limits of a quality budget, the drift a run allows against the Eval reference, spent on speed (Eval's
# thresholds by default: default_quality_budgets).
QUALITY_BUDGET_KEYS = ("ppl_ratio_max", "kld_mean_max", "kld_p99_max")
# A case's workload, which a run request may leave out in part: each count's default and bounds, and its modes.
WORKLOAD = (("prompt_tokens", 512, 1, 1_000_000), ("output_tokens", 128, 1, 1_000_000), ("concurrency", 1, 1, 256),
            ("repetitions", 3, 1, 100), ("warmup_runs", 1, 0, 100))
WORKLOAD_MODES = ("resident", "cold")
TARGETS = ("decode_tps", "prefill_tps", "request_ms")  # a run's speed objectives, each a positive number
VERIFICATION_LEVELS = ("reported", "artifact_verified")
SPECULATIVE_MATCH = ("reported", "required")  # must speculative output equal plain greedy?
# The quality modes (Core's, crit_plugins.exactness; crit Eval judges each by its budget): how much output drift from
# the checkpoint the user selected the engine may trade for speed, never how that checkpoint is quantized or stored.
# Both are judged against the same reference, that checkpoint's stored weights with exact activations. speed: a budget
# that only keeps out a broken engine, near-tie output differences allowed; preserve: a budget that keeps the output
# close to the checkpoint's, every precision change measured against it. Every run record states its mode.
from crit_plugins.exactness import QUALITY_MODES  # noqa: E402
# The quality mode of a run whose request (and settings.toml) names none.
from crit_plugins.exactness import DEFAULT_QUALITY_MODE   # noqa: E402 - Core's, one definition
# The exactness setting (Core's, crit_plugins.exactness), independent of the quality mode: strict, a prompt row the bits
# of the same token decoded and every serving check without a tolerance; relaxed, the levels' floor, the checks a level
# no longer promises judged by the drift budget. Every new run records its setting, strict unless the request names one.
from crit_plugins.exactness import (DEFAULT_EXACTNESS, EXACTNESS_SETTINGS,   # noqa: E402 - Core's, one definition
                                    UNRECORDED_EXACTNESS)
# Every run follows the current rules: a plan for every candidate, the plan rules of crit.run.plans, lever fates in
# every proposal and a candidate budget counted on the candidate ladder (crit.run.ladder). Runs created by earlier crit
# releases recorded which version of those rules they followed in these spec keys; crit still reads such runs (to
# show, serve or replay them) and ignores the keys.
LEGACY_SPEC_KEYS = {"plans", "plan_limits", "lever_fates", "plan_rules", "budget_counts"}
WEIGHTS = {"as_stored", "transformed"}             # candidate: did it change them?

RUN_ID = r"run-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}"
LIFECYCLES = {"queued", "building", "built", "checking", "benchmarking", "completed", "build_failed",
              "check_failed", "benchmark_failed", "eval_failed", "cancelled", "timed_out", "interrupted"}
# A candidate attempt's lifecycle while it runs. Eval (crit run eval) has no fixed process cap: its work scales with
# the model and the device, so it runs to the segment's deadline and bounds each request by the rates it measures.
RUNNING = {"build": "building", "check": "checking", "benchmark": "benchmarking", "eval": "benchmarking"}
UNCAPPED = {"eval"}
# What an attempt runs under a process cap: a discovery is the run's own, the others a candidate's.
OPERATIONS = {"discovery", "build", "check", "benchmark"}
STOP_REASONS = {"satisfied", "search_exhausted", "blocked", "budget_exhausted", "cancelled", "interrupted"}
METRICS = {"prefill_tps": "tokens/second", "decode_tps": "tokens/second", "request_ms": "milliseconds",
           "load_ms": "milliseconds", "peak_vram_bytes": "bytes", "peak_ram_bytes": "bytes",
           "minimum_free_vram_bytes": "bytes", "minimum_free_ram_bytes": "bytes"}
OPTIONAL_METRICS = {"ttft_ms": "milliseconds", "startup_ms": "milliseconds", "perplexity": "dimensionless",
                    "kl_divergence": "nats/token", "accepted_tokens_per_round": "tokens/round",
                    # Completion tokens of a repetition's concurrent requests over its wall time (concurrency above 1).
                    "aggregate_tps": "tokens/second"}
ALL_METRICS = METRICS | OPTIONAL_METRICS
# Metrics a benchmark samples per request: a case of concurrency N may record N samples per repetition.
PER_REQUEST_METRICS = {"prefill_tps", "decode_tps", "request_ms", "ttft_ms", "accepted_tokens_per_round"}
# Lowest valid sample: perplexity and accepted tokens per round are at least 1, rates are positive.
METRIC_MINIMUM = {"perplexity": 1, "accepted_tokens_per_round": 1}


def metric_minimum(key):
    return METRIC_MINIMUM.get(key, 0.000001 if key.endswith("tps") else 0)


# A candidate-budget segment has no working time budget; its deadline is only a safety window.
SAFETY_WINDOW_MINUTES = 43200
# A new run's candidates on the ladder (crit.run.ladder): proof of concept, plugin round, and a crit round that, as the
# segment's last budgeted candidate, takes the full Eval. A larger budget climbs the ladder's rungs (RUNGS) in between.
DEFAULT_CANDIDATE_BUDGET = 3
HEADROOM_REASONS = {"search_exhausted", "budget_exhausted"}
STOP_KPIS = ("decode", "prefill", "ttft")  # a stop's headroom accounts for each
CONTEXT_KPIS = ("context_decode", "context_ttft")  # and for these when Eval measured the required context
KV_TOKENS_MAX = 2_000_000
# A run started from a crit-hub engine (crit run create --from-engine) keeps the engine's published evidence here,
# and its first candidate declares this lineage to say it is the imported source re-measured.
ORIGIN_DIR = "captured/origin"
LINEAGE = "origin-engine"
# A run built onto an engine of routes (crit run create --onto) keeps the engine's newest route here, a plain package its
# first candidate starts from (crit.run.onto).
ONTO_DIR = "captured/onto"
COMMIT = r"[0-9a-f]{40}"
HTTPS_REPOSITORY = r"https://[A-Za-z0-9.-]+(/[A-Za-z0-9_.~-]+)+/?"


def validate_origin(value, stored=None):
    """A run's origin_engine (hub.describe_engine): the crit-hub engine it starts from. Evidence entries name the
    quality mode their result was judged in, and their source file before the run exists (`source`) and their copy
    under captured/origin/ once it does (`path`); `stored` True or False requires one form, None accepts either."""
    keys(value, {"engine", "title", "origin", "summary", "contributor", "source", "card", "lock", "checkpoints",
                 "provenance", "evidence"})
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", str(value["engine"])):
        raise ValueError("origin_engine.engine is <owner>/<name>, the engine's folder in crit-hub")
    text(value["title"], "origin_engine.title", 400)
    if value["origin"] not in ("crit", "external"):
        raise ValueError("origin_engine.origin is crit or external")
    if value["summary"] is not None:
        text(value["summary"], "origin_engine.summary", 400)
    keys(value["contributor"], {"name", "repository"})
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(value["contributor"]["name"])) \
            or not re.fullmatch(HTTPS_REPOSITORY, str(value["contributor"]["repository"])):
        raise ValueError("origin_engine.contributor needs a name and an https repository")
    keys(value["source"], {"repository", "revision", "path"})
    if not re.fullmatch(HTTPS_REPOSITORY, str(value["source"]["repository"])) or not re.fullmatch(COMMIT, str(value["source"]["revision"])):
        raise ValueError("origin_engine.source needs an https repository and a full commit revision")
    if value["source"]["path"] is not None:
        text(value["source"]["path"], "origin_engine.source.path", 512)
    for name in ("card", "lock"):
        keys(value[name], {"path", "sha256"})
        text(value[name]["path"], f"origin_engine.{name}.path")
        sha(value[name]["sha256"], f"origin_engine.{name}.sha256")
    if not isinstance(value["checkpoints"], dict) or not value["checkpoints"]:
        raise ValueError("origin_engine.checkpoints lists the checkpoints the engine was measured on")
    for model, entry in value["checkpoints"].items():
        text(model, "origin_engine checkpoint id", 200)
        keys(entry, {"repository", "revision", "files", "files_sha256"})
        if not isinstance(entry["files"], list) or not entry["files"]:
            raise ValueError(f"origin_engine.checkpoints.{model}.files lists the checkpoint's files")
        for row in entry["files"]:
            keys(row, {"path", "bytes", "sha256"})
            text(row["path"], "checkpoint file path", 1024)
            number(row["bytes"], "checkpoint file bytes", 0, 2 ** 53, integer=True)
            sha(row["sha256"], "checkpoint file sha256")
        if digest(entry["files"]) != entry["files_sha256"]:
            raise ValueError(f"origin_engine.checkpoints.{model}.files_sha256 does not match its files")
    if not isinstance(value["provenance"], dict):
        raise ValueError("origin_engine.provenance is an object")
    if not isinstance(value["evidence"], list):
        raise ValueError("origin_engine.evidence is a list")
    for ref in value["evidence"]:
        keys(ref, {"file", "sha256", "measured_with", "gpu", "model", "quality_mode"}, {"source", "path", "exactness"})
        text(ref["file"], "origin evidence file", 512)
        if ref["quality_mode"] not in QUALITY_MODES:
            raise ValueError(f"origin_engine.evidence quality_mode requires {' or '.join(QUALITY_MODES)}")
        if "exactness" in ref and row_exactness(ref["exactness"], "origin_engine.evidence exactness") != ref["exactness"]:
            raise ValueError("origin_engine.evidence exactness is written {decode, prompt}, the decode rows' exact as "
                             "row-exact")
        sha(ref["sha256"], "origin evidence sha256")
        has_path, has_source = "path" in ref, "source" in ref
        if has_path == has_source:
            raise ValueError("origin_engine.evidence entries name either their source file or their stored path")
        if stored is True and not has_path or stored is False and not has_source:
            raise ValueError("origin_engine.evidence is " + ("not yet " if stored else "already ") + "stored in the run")
        if has_path and not str(ref["path"]).startswith(ORIGIN_DIR + "/"):
            raise ValueError(f"origin_engine.evidence is kept under {ORIGIN_DIR}/")
    return value


def row_exactness(value, what):
    """The exactness an engine asks of its rows, as a crit-hub card's result or an origin's evidence states it: one
    level, or a level per phase, returned as {"decode": level, "prompt": level} (crit_plugins.exactness.setting; `what`
    names the value in the error)."""
    from crit_plugins.exactness import PHASES, setting
    if not isinstance(value, (str, dict)) or (isinstance(value, dict) and set(value) != set(PHASES)):
        raise ValueError(f"{what} is a level (declared, exact, row-exact, repeatable) or one each for decode and prompt")
    try:
        return setting(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: {exc}") from None


def quality_mode(correctness):
    """The run's quality mode (QUALITY_MODES), which every run record states (validate_spec)."""
    return correctness["quality_mode"]


@functools.cache
def default_quality_budgets():
    """Eval's quality thresholds by quality mode, a run's budget unless it sets its own: crit_eval/protocol.json's
    quality.thresholds for preserve and quality.mode_thresholds for the others (speed's are eight times
    preserve's: a floor that keeps out a broken engine, the same for every checkpoint however it is stored)."""
    try:
        from crit_eval import EVAL_DIR
    except ImportError:
        from ..cli import eval_install
        raise ValueError(f"A run's quality budget defaults to crit Eval's thresholds: install crit Eval ({eval_install()})"
                         ) from None
    quality = json.loads((EVAL_DIR / "protocol.json").read_text(encoding="utf-8"))["quality"]
    return {"preserve": quality["thresholds"],
            **{mode: limits for mode, limits in quality["mode_thresholds"].items() if isinstance(limits, dict)}}


def quality_budget(budget):
    """A requested or amended quality budget: any of QUALITY_BUDGET_KEYS, each a bound number."""
    keys(budget, set(), set(QUALITY_BUDGET_KEYS))
    for key, limit in budget.items():
        number(limit, key, 1 if key == "ppl_ratio_max" else 0, 1_000_000)
    return budget


def exactness_value(value, what):
    """The exactness setting `value` (strict or relaxed), or ValueError naming `what`. A record written before the
    setting used exactness for the speculative check (reported, required), which is now speculative_match: such a
    record is refused, as a quality mode no longer named is, so no value is read for another."""
    if value in SPECULATIVE_MATCH:
        raise ValueError(f"{what} {value!r} is the speculative check, which is now speculative_match (reported or "
                         "required); exactness is the run's exactness setting, strict or relaxed")
    if value not in EXACTNESS_SETTINGS:
        raise ValueError(f"{what} requires {' or '.join(EXACTNESS_SETTINGS)}")
    return value


def exactness_setting(correctness, amendments=()):
    """The run's exactness setting (strict or relaxed) with each resume's amendment applied in order: what every
    candidate's configuration is completed from and held to. A run recorded before the setting states none: it was
    built strict (UNRECORDED_EXACTNESS), whatever today's default for a new run."""
    found = correctness.get("exactness", UNRECORDED_EXACTNESS)
    for change in amendments:
        found = change.get("exactness", found)
    return found


def quality_terms(correctness, amendments=()):
    """The run's drift budget over its quality mode's defaults, its exactness setting and the speculative match mode
    it judges in, with each resume's amendment applied in order: (budget, exactness, speculative_match). A strict run
    judges the speculative match required whatever it chose (crit Eval's protocol speculative_match.settings: a
    strict engine's speculative greedy output is its plain greedy output); a relaxed run its own choice."""
    mode, budgets = quality_mode(correctness), default_quality_budgets()
    if mode not in budgets:
        from ..cli import eval_install
        raise ValueError(f"crit Eval's protocol has no budget for quality mode {mode}: install the crit Eval this crit "
                         f"works with ({eval_install()})")
    budget = {**budgets[mode], **correctness.get("quality_budget", {})}
    match = correctness.get("speculative_match", "reported")
    for change in amendments:
        budget |= change.get("quality_budget", {})
        match = change.get("speculative_match", match)
    from crit_eval.quality.fixed import judged_speculative_match
    exactness = exactness_setting(correctness, amendments)
    return budget, exactness, judged_speculative_match(exactness, match)


def user_quality_budget(correctness, amendments=()):
    """The drift limits the user set: the request's quality_budget with each resume's amendment applied in order, the
    quality mode's defaults left out. What crit run passes crit Eval as its quality budget: Eval applies the mode's
    limits itself, and a limit passed as the run's own wins over the checkpoint's stored allowance (protocol
    quality.allowance), so passing the defaults would turn the allowance off."""
    budget = dict(correctness.get("quality_budget", {}))
    for change in amendments:
        budget |= change.get("quality_budget", {})
    return budget


def amendment(value):
    """A resume's change to the run's quality terms, with who approved it."""
    keys(value, {"approved_by"}, {"quality_budget", "exactness", "speculative_match"})
    text(value["approved_by"], "Amendment approval", 400)
    if not {"quality_budget", "exactness", "speculative_match"} & set(value):
        raise ValueError("An amendment changes quality_budget, exactness or speculative_match")
    quality_budget(value.get("quality_budget", {}))
    if "exactness" in value:
        exactness_value(value["exactness"], "An amendment's exactness")
    if value.get("speculative_match", "reported") not in SPECULATIVE_MATCH:
        raise ValueError("speculative_match requires reported or required")
    return value


def headroom_record(value, reason):
    """Validate a stop record's account of each Eval goal: the KPI's score at the start, the score
    reached and its physical limit (tok/s for decode and prefill, ms for ttft), what was built for
    it and the physical cause of any distance left to the limit. search_exhausted and
    budget_exhausted need all three KPIs; the long-context goals (context_decode, context_ttft) may
    be added. crit checks that the account is complete, not what it concludes: the agent reasons,
    no threshold decides."""
    if value is None:
        if reason in HEADROOM_REASONS:
            raise ValueError(f"{reason} requires headroom: for each of decode, prefill and ttft the score at the start, "
                             "the score reached, the limit, what was built for it and the physical cause of what is left")
        return None
    keys(value, {"kpis"})
    rows = value["kpis"]
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Headroom kpis require a list of {kpi, start, reached, limit, built, cause}")
    seen = set()
    for row in rows:
        keys(row, {"kpi", "start", "reached", "limit", "built", "cause"})
        if row["kpi"] not in STOP_KPIS + CONTEXT_KPIS or row["kpi"] in seen:
            raise ValueError("Headroom kpis are decode, prefill, ttft, context_decode and context_ttft, each at most once")
        seen.add(row["kpi"])
        for key in ("start", "reached", "limit"):
            if row[key] is not None:
                number(row[key], f"{row['kpi']} {key}", 0, 1e9)
        text(row["built"], f"What was built for {row['kpi']}", 8000)
        text(row["cause"], f"The physical cause of the distance left between {row['kpi']} and its limit", 8000)
    if reason in HEADROOM_REASONS and not set(STOP_KPIS) <= seen:
        raise ValueError(f"{reason} requires an account of every KPI: " + ", ".join(STOP_KPIS))
    return value


def ident(value, kind):
    pattern = RUN_ID if kind == "run" else kind + r"-[0-9]{4,8}"
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"Invalid {kind} identity")
    return value


def record(kind, run_id, **fields):
    return {"schema_version": 1, "record_kind": kind, "run_id": run_id, **fields}


def header(value, kind, run_id, required, optional=()):
    keys(value, {"schema_version", "record_kind", "run_id"} | set(required), optional)
    if type(value["schema_version"]) is not int or value["schema_version"] != 1 or value["record_kind"] != kind:
        raise ValueError(f"Requires schema_version 1, record_kind {kind}")
    if value["run_id"] != ident(run_id, "run"):
        raise ValueError("Record belongs to a different run")
    return value


def eval_context(reserve_bytes=None):
    """crit Eval's context settings (its protocol.json's "context"), with reserve_bytes, where given, replacing the
    protocol's reserve (device memory kept out of the KV cache for workspaces and speed techniques). ImportError
    without crit Eval; ValueError for a crit Eval without its protocol (one not from a crit checkout)."""
    from crit_eval import EVAL_DIR
    protocol = EVAL_DIR / "protocol.json"
    if not protocol.is_file():
        raise ValueError("Deriving kv_tokens from a device needs Eval from a crit checkout; set kv_tokens explicitly")
    settings = json.loads(protocol.read_text(encoding="utf-8"))["context"]
    return settings if reserve_bytes is None else {**settings, "reserve_gib": reserve_bytes / GIB}


def eval_max_context(model, device, vram_headroom_bytes, reserve_bytes=None, requested=None, drafters=(),
                     quality_mode=None):
    """Eval's max context (crit_eval/limits/context.py) for MODEL on DEVICE, a `crit eval probe` result, capped at the
    requested context, sized by the EngineSpec of the engine a build starts from (crit.spec.library_spec, the
    library's defaults in the run's quality mode: its KV pools and held matrix bytes; Eval's reading of the config
    where the checkpoint has no finished model plugin). reserve_bytes replaces the protocol's reserve (device memory
    kept out of the KV cache for workspaces and speed techniques); drafters: companion drafter folders whose stored
    weights are kept out too."""
    from crit_eval.limits.context import max_context
    settings = eval_context(reserve_bytes)
    from crit.spec import library_spec
    return max_context(model, device, vram_headroom_bytes, settings, requested, drafters=drafters,
                       spec=library_spec(model, quality_mode=quality_mode))


def kv_need(workload):
    """The KV tokens a workload's requests hold at once: prompt plus output for each of its concurrent requests."""
    return workload.get("concurrency", 1) * (workload["prompt_tokens"] + workload["output_tokens"])


def cases_need(data, workload):
    """The most KV a request's cases (or its one workload) hold at once; 0 for cases its validation will refuse."""
    try:
        return max(kv_need(case["workload"]) for case in data["cases"]) if data.get("cases") else kv_need(workload)
    except (KeyError, TypeError, ValueError):
        return 0


def kv_capacity(data, model, vram_headroom_bytes, reserve_bytes=None, need=0, quality_mode=None):
    """The run's KV capacity in tokens of prompt plus output, and what it rests on. An explicit kv_tokens
    is taken as given. Otherwise the request names its device (a `crit eval probe` result) and the run is
    built for Eval's max context: the context the user wants (context_tokens, from settings.toml; default crit Eval's
    DEFAULT_CONTEXT_TOKENS, 200,000),
    capped by the model's positions and the KV cache that fits on the device next to the companion drafters the
    request names (drafters: folders a candidate may load beside the model). need: the KV the workload's concurrent
    requests hold at once (kv_need); a wanted context below it is raised to it, never past the model or device.
    A given kv_tokens beside a device file still records that file (source "given"): Eval reads its rates and
    limits from it (the prefill ceiling, the TTFT floor), as it does for a derived context."""
    if "kv_tokens" in data:
        tokens = number(data["kv_tokens"], "KV cache", 1, KV_TOKENS_MAX, integer=True)
        device = Path(text(data["device"], "Device file")).expanduser().resolve() if "device" in data else None
        if device is None or not device.is_file():
            return tokens, None
        probe = read_json(device)
        return tokens, {"source": "given", **({"device": probe["device"]} if probe.get("device") else {}),
                        "device_file": str(device), "device_sha256": file_sha(device)}
    if "device" not in data:
        raise ValueError("Request needs device (a crit eval probe result, so the run is built for Eval's max context) "
                         "or an explicit kv_tokens")
    device = Path(text(data["device"], "Device file")).expanduser().resolve()
    from crit_eval import DEFAULT_CONTEXT_TOKENS
    requested = number(data.get("context_tokens", DEFAULT_CONTEXT_TOKENS), "context_tokens", 1, KV_TOKENS_MAX, integer=True)
    wanted, requested = requested, max(requested, min(int(need), KV_TOKENS_MAX))
    drafters = data.get("drafters", [])
    if not isinstance(drafters, list) or len(drafters) > 8:
        raise ValueError("drafters is a list of up to 8 companion drafter folders")
    drafters = [Path(text(path, "Drafter folder")).expanduser().resolve() for path in drafters]
    for path in drafters:
        if not path.is_dir():
            raise ValueError(f"Drafter folder {path} does not exist on this computer")
    value = eval_max_context(model, read_json(device), vram_headroom_bytes, reserve_bytes, requested, drafters,
                             quality_mode)
    if not value["tokens"]:
        raise ValueError("Eval cannot derive the max context: " + (value["reason"] or "; ".join(value["missing"])))
    tokens, bound = min(value["tokens"], KV_TOKENS_MAX), value["bound"] if value["tokens"] <= KV_TOKENS_MAX else "crit"
    basis = value.get("basis") or {}
    context = {"source": "eval", "bound": bound, "requested": requested,
               **({"concurrency_tokens": requested, "context_tokens": wanted} if requested > wanted else {}),
               **({"note": value["note"]} if value.get("note") else {}), "model_limit": value["model_limit"],
               "model_limit_source": value["model_limit_source"], "device_limit": value["device_limit"],
               "kv_precision": value["kv_precision"], "kv_bytes_per_token": value["kv_bytes_per_token"],
               **{key: basis[key] for key in ("device", "memory_free_bytes", "memory_total_bytes", "reserve_bytes",
                                              "resident_weight_bytes", "expert_bytes", "fixed_state_bytes", "sized_by",
                                              "expert_bytes_in_device_memory_at_max", "companion_drafter_bytes",
                                              "companion_drafters") if key in basis},
               "device_file": str(device), "device_sha256": file_sha(device)}
    # A device file of several GPUs (crit eval probe --devices) names them: the engine runs on all of them.
    from crit_eval.limits.devices import members
    found = members(read_json(device))
    if len(found) >= 2:
        context["devices"] = [{"index": int(m.get("index", i)), "device": m.get("device")} for i, m in enumerate(found)]
    return number(tokens, "Eval's max context", 1, KV_TOKENS_MAX, integer=True), context


def request_spec(data):
    keys(data, {"model_path", "correctness_criteria"}, {"kv_tokens", "device", "vram_headroom_gib", "ram_headroom_gib",
         "context_reserve_gib", "context_tokens", "drafters",
         "budget_minutes", "workload", "cases", "benchmark_protocol", "targets", "verification_level", "attempt_limit",
         "weights_policy", "candidate_budget", "quality_budget", "exactness", "speculative_match", "quality_mode",
         "eval_sampling", "origin_engine", "onto_engine"})
    if "origin_engine" in data and "onto_engine" in data:
        raise ValueError("A run starts from a crit-hub engine (--from-engine) or builds onto an engine (--onto), not both")
    path = Path(text(data["model_path"], "Model path")).expanduser().resolve()
    if not path.exists():
        raise ValueError("Model path does not exist on this computer")
    workload = data.get("workload", {})
    keys(workload, set(), {name for name, *_ in WORKLOAD} | {"mode"})
    workload = validate_workload({**{name: default for name, default, *_ in WORKLOAD}, "mode": WORKLOAD_MODES[0],
                                  **workload})
    from crit.settings import RAM_HEADROOM_GIB, vram_headroom_gib
    headroom = {kind + "_headroom_bytes": round(number(data.get(kind + "_headroom_gib", default), kind + " headroom",
                                                       high=65536) * GIB)
                for kind, default in (("vram", vram_headroom_gib({})), ("ram", RAM_HEADROOM_GIB))}
    reserve = (round(number(data["context_reserve_gib"], "context reserve", 0, 65536) * GIB)
               if "context_reserve_gib" in data else None)
    capacity, context = kv_capacity(data, path, headroom["vram_headroom_bytes"], reserve, cases_need(data, workload),
                                    data.get("quality_mode", DEFAULT_QUALITY_MODE))
    if capacity < kv_need(workload):
        raise ValueError("KV capacity must cover prompt plus output" + (
            f" for each of the {workload['concurrency']} concurrent requests" if workload["concurrency"] > 1 else ""))
    targets = validate_targets(data.get("targets", {}))
    # Every new run records its quality mode, speed unless the request names one.
    mode = data.get("quality_mode", DEFAULT_QUALITY_MODE)
    if mode not in QUALITY_MODES:
        raise ValueError(f"quality_mode requires {' or '.join(QUALITY_MODES)}")
    # The weights policy is a separate choice: what the engine may do to the stored target weights. A run in quality
    # mode speed may re-encode them (one way to spend its budget) unless the user says otherwise.
    policy = data.get("weights_policy", "transformable" if mode == "speed" else None)
    level = validate_level(data.get("verification_level", "artifact_verified"))
    # Where each value came from (crit_core.spec's sources): the request's (its own or the machine's settings, which
    # crit run create fills in) is the user's; a headroom it leaves out is Core's default; a KV capacity it does not
    # give is Eval's max context.
    sources = {"vram_headroom_bytes": "user" if "vram_headroom_gib" in data else "default",
               "ram_headroom_bytes": "user" if "ram_headroom_gib" in data else "default",
               "kv_tokens": "user" if "kv_tokens" in data else "protocol"}
    spec = {"model_path": str(path), "hardware_constraints": {"kv_tokens": capacity, **headroom,
                                                              **({"context": context} if context else {}),
                                                              "sources": sources},
            "cases": data.get("cases", [{"case_id": "case-0001", "workload": workload}]),
            "benchmark_protocol": text(data.get("benchmark_protocol", "crit-matched-v1"), "Protocol", 200),
            "correctness": {"criteria": text(data["correctness_criteria"], "Correctness criteria", 8000),
                            "required_gates": ["arithmetic", "functional", "resources"],
                            **({"weights_policy": policy} if policy else {}),
                            **({"quality_budget": data["quality_budget"]} if "quality_budget" in data else {}),
                            **({"speculative_match": data["speculative_match"]}
                               if "speculative_match" in data else {}),
                            # The exactness setting, frozen at create (a resume may amend it, approved).
                            "exactness": exactness_value(data.get("exactness", DEFAULT_EXACTNESS), "exactness"),
                            "quality_mode": mode},
            "objectives": {"targets": targets, "verification_level": level},
            "resource_limits": resource_limits(data),
            **({"eval_sampling": eval_sampling(data["eval_sampling"])} if "eval_sampling" in data else {}),
            **({"origin_engine": validate_origin(data["origin_engine"])} if "origin_engine" in data else {}),
            **({"onto_engine": validate_onto(data["onto_engine"])} if "onto_engine" in data else {})}
    validate_spec(spec)
    return spec


def eval_sampling(value):
    """The user's override of the sampling Eval's sampled suite measures, for the whole run: {"settings": {temperature,
    and any of top_p, top_k, min_p} or "temperature=0.6,top_p=0.95", "approved_by": who asked for it}. Without it
    Eval measures at the model's own sampling; the engine builder never sets it."""
    keys(value, {"settings", "approved_by"})
    text(value["approved_by"], "eval_sampling approved_by", 400)
    from crit_eval.quality.prepare import sampling_override
    return {"settings": sampling_override(value["settings"]), "approved_by": value["approved_by"]}


def resource_limits(data):
    """A run is bounded by candidates on the candidate ladder, not minutes: budget_minutes is only a safety window."""
    limits = {"attempt_limit": number(data.get("attempt_limit", 64), "Attempt limit", 1, 1000, integer=True),
              # Eval at a long required context (curve, lower context, capacity) runs well past 10 minutes.
              "process_seconds": {"discovery": 180, "build": 1800, "check": 3600, "benchmark": 1800}}
    return {"budget_minutes": number(data.get("budget_minutes", SAFETY_WINDOW_MINUTES), "Safety window", 1, SAFETY_WINDOW_MINUTES, integer=True),
            "candidate_budget": number(data.get("candidate_budget", DEFAULT_CANDIDATE_BUDGET), "Candidate budget", 1, 64, integer=True),
            **limits}


def validate_limits(limits, name):
    """A segment's limits. Segments of runs created by earlier crit releases may have only a time budget (no
    candidate_budget); crit reads them, and opens new segments with a candidate budget only."""
    keys(limits, {"budget_minutes", "attempt_limit", "process_seconds"}, {"candidate_budget"})
    if "candidate_budget" in limits:
        number(limits["candidate_budget"], name + " candidate budget", 1, 64, integer=True)
        number(limits["budget_minutes"], name + " safety window", 1, SAFETY_WINDOW_MINUTES, integer=True)
    else:
        number(limits["budget_minutes"], name + " budget", 1, 180, integer=True)
    number(limits["attempt_limit"], name + " attempt limit", 1, 1000, integer=True)


def validate_workload(value):
    """A case's whole workload (WORKLOAD and its mode), without its extensions."""
    keys(value, {name for name, *_ in WORKLOAD} | {"mode"})
    workload = {name: number(value[name], name, low, high, integer=True) for name, _, low, high in WORKLOAD}
    if value["mode"] not in WORKLOAD_MODES:
        raise ValueError("Mode requires resident or cold")
    return workload | {"mode": value["mode"]}


def validate_targets(value):
    keys(value, set(), set(TARGETS))
    for key, target in value.items():
        if key != "extensions":
            number(target, key + " target", 0.000001, 1_000_000_000)
    return value


def validate_onto(value, stored=None):
    """A run's onto_engine (crit.run.onto): the engine of routes it builds onto, its routes and their digests, the route
    it starts from (`base`) and, once the run exists, that route exported as a package under captured/onto/ (`stored`
    True or False requires one form, None accepts either)."""
    keys(value, {"engine", "name", "folder", "gpu", "routes", "base"}, {"package", "routes_sha256", "port", "own"})
    if "own" in value and (value["own"] is not True or "port" in value):
        raise ValueError("onto_engine.own is true where the base is the run's model's own route on this GPU")
    text(value["engine"], "onto_engine.engine", 4096)
    text(value["name"], "onto_engine.name", 200)
    if not Path(text(value["folder"], "onto_engine.folder", 4096)).is_absolute():
        raise ValueError("onto_engine.folder is the engine's absolute folder")
    if value["gpu"] is not None and not isinstance(value["gpu"], dict):
        raise ValueError("onto_engine.gpu is the engine's GPU, or null")
    if not isinstance(value["routes"], dict) or not value["routes"]:
        raise ValueError("onto_engine.routes maps each of the engine's routes (MODEL or MODEL:NAME) to its digest")
    for route, found in value["routes"].items():
        text(route, "onto_engine route", 200)
        sha(found, f"onto_engine.routes.{route}")
    base = value["base"]
    keys(base, {"route", "model", "digest", "configuration_sha256"}, {"label"})
    if value["routes"].get(base["route"]) != base["digest"]:
        raise ValueError("onto_engine.base is one of the engine's routes, at its digest")
    sha(base["configuration_sha256"], "onto_engine.base.configuration_sha256")
    if "port" in value:
        port = value["port"]
        keys(port, {"from_gpu", "gpu"}, {"dropped", "becomes", "package_digest"})
        if not isinstance(port["gpu"], dict) or not port["gpu"].get("device") and not port["gpu"].get("compute_capability"):
            raise ValueError("onto_engine.port.gpu is the GPU the run ports the route to")
    has = "package" in value
    if stored is not None and has != stored:
        raise ValueError("onto_engine's base route is " + ("not yet " if has else "already ") + "stored in the run")
    if has and (value["package"] != ONTO_DIR + "/package" or value.get("routes_sha256") != digest(value["routes"])):
        raise ValueError(f"onto_engine's base route is kept at {ONTO_DIR}/package, with routes_sha256 its routes' digest")
    return value


def validate_level(value):
    if value not in VERIFICATION_LEVELS:
        raise ValueError("Verification level requires reported or artifact_verified")
    return value


def validate_spec(value):
    keys(value, {"model_path", "hardware_constraints", "cases", "benchmark_protocol", "correctness", "objectives", "resource_limits"},
         {"eval_sampling", "origin_engine", "onto_engine"} | LEGACY_SPEC_KEYS)
    if "eval_sampling" in value and eval_sampling(value["eval_sampling"]) != value["eval_sampling"]:
        raise ValueError("eval_sampling is not in its validated form")
    if "origin_engine" in value:
        validate_origin(value["origin_engine"])
    if "onto_engine" in value:
        validate_onto(value["onto_engine"])
    if not Path(text(value["model_path"], "model locator")).is_absolute():
        raise ValueError("Model locator requires an absolute local path")
    hardware = value["hardware_constraints"]
    keys(hardware, {"kv_tokens", "vram_headroom_bytes", "ram_headroom_bytes"}, {"context", "sources"})
    from crit_core.spec import SOURCES
    if "sources" in hardware and (not isinstance(hardware["sources"], dict) or any(
            key not in ("kv_tokens", "vram_headroom_bytes", "ram_headroom_bytes") or source not in SOURCES
            for key, source in hardware["sources"].items())):
        raise ValueError("hardware_constraints.sources maps kv_tokens and the headrooms to their sources "
                         f"({', '.join(SOURCES)})")
    number(hardware["kv_tokens"], "KV capacity", 1, KV_TOKENS_MAX, integer=True)
    if "context" in hardware and (not isinstance(hardware["context"], dict) or hardware["context"].get("source") not in ("eval", "given")):
        raise ValueError("A KV capacity basis is Eval's max context or a given capacity's device file")
    for key in ("vram_headroom_bytes", "ram_headroom_bytes"):
        number(hardware[key], key, 0, 65536 * GIB, integer=True)
    if not isinstance(value["cases"], list) or not 1 <= len(value["cases"]) <= 32:
        raise ValueError("Run requires 1 to 32 fixed cases")
    seen = set()
    for case in value["cases"]:
        keys(case, {"case_id", "workload"})
        ident(case["case_id"], "case")
        if case["case_id"] in seen:
            raise ValueError("Duplicate case ID")
        seen.add(case["case_id"])
        validate_workload(case["workload"])
        if hardware["kv_tokens"] < kv_need(case["workload"]):
            raise ValueError("Case exceeds requested KV capacity" + (
                " (prompt plus output for each of its concurrent requests)" if case["workload"]["concurrency"] > 1 else ""))
    text(value["benchmark_protocol"], "protocol", 200)
    keys(value["correctness"], {"criteria", "required_gates"}, {"weights_policy", "quality_budget", "exactness",
                                                                  "speculative_match", "quality_mode"})
    text(value["correctness"]["criteria"], "criteria", 8000)
    if value["correctness"].get("weights_policy", "as_stored") not in WEIGHTS_POLICIES:
        raise ValueError("weights_policy requires as_stored or transformable")
    quality_budget(value["correctness"].get("quality_budget", {}))
    if "exactness" in value["correctness"]:
        exactness_value(value["correctness"]["exactness"], "exactness")
    if value["correctness"].get("speculative_match", "reported") not in SPECULATIVE_MATCH:
        raise ValueError("speculative_match requires reported or required")
    if value["correctness"].get("quality_mode") not in QUALITY_MODES:
        raise ValueError(f"quality_mode requires {' or '.join(QUALITY_MODES)}: every run states its quality mode")
    if value["correctness"]["required_gates"] != ["arithmetic", "functional", "resources"]:
        raise ValueError("Fixed arithmetic, functional and resource gates required")
    keys(value["objectives"], {"targets", "verification_level"})
    validate_targets(value["objectives"]["targets"])
    validate_level(value["objectives"]["verification_level"])
    limits = value["resource_limits"]
    validate_limits(limits, "run")
    keys(limits["process_seconds"], OPERATIONS, {"agent"})   # "agent": the cap of a runner an earlier crit had
    for cap in limits["process_seconds"].values():
        number(cap, "process cap", 1, 10800, integer=True)
    return value


def load_run(root):
    run = read_json(safe_path(root, "run.json"))
    header(run, "run", root.name, {"created_at", "spec", "request_sha256"})
    timestamp(run["created_at"], "created_at")
    validate_spec(run["spec"])
    if digest(run["spec"]) != run["request_sha256"]:
        raise ValueError("Run request identity changed")
    return run


def segment(root, run, segment_id):
    value = read_json(safe_path(root, "segments/" + ident(segment_id, "segment") + ".json"))
    header(value, "segment", run["run_id"], {"segment_id", "action", "started_at", "deadline_at", "request_sha256", "limits", "dependency_scope"},
           {"amendment"})
    if "amendment" in value:
        amendment(value["amendment"])
    if value["segment_id"] != segment_id or value["request_sha256"] != run["request_sha256"]:
        raise ValueError("Segment request identity mismatch")
    if timestamp(value["deadline_at"], "deadline_at") <= timestamp(value["started_at"], "started_at"):
        raise ValueError("Segment deadline must follow start")
    if value["action"] not in {"start", "resume"}:
        raise ValueError("Invalid segment action")
    validate_limits(value["limits"], "segment")
    if value["limits"]["process_seconds"] != run["spec"]["resource_limits"]["process_seconds"]:
        raise ValueError("Segment process caps differ from fixed request")
    elapsed = (timestamp(value["deadline_at"], "deadline") - timestamp(value["started_at"], "start")).total_seconds()
    if elapsed != value["limits"]["budget_minutes"] * 60:
        raise ValueError("Segment deadline does not match authorized budget")
    return value


def inputs(root, run):
    value = read_json(safe_path(root, "inputs.json"))
    header(value, "run_inputs", run["run_id"], {"created_at", "request_sha256", "model_manifest", "hardware_manifest", "environment_manifest", "case_manifests", "manifest_sha256"},
           {"origin_checkpoint"})
    timestamp(value["created_at"], "input creation")
    if "origin_checkpoint" in value:
        if "origin_engine" not in run["spec"]:
            raise ValueError("origin_checkpoint belongs to a run started from a crit-hub engine")
        keys(value["origin_checkpoint"], {"matched", "checkpoints"})
        if value["origin_checkpoint"]["matched"] is not None and value["origin_checkpoint"]["matched"] not in run["spec"]["origin_engine"]["checkpoints"]:
            raise ValueError("origin_checkpoint names a checkpoint the origin engine does not have")
    if value["request_sha256"] != run["request_sha256"] or value["manifest_sha256"] != digest({k: v for k, v in value.items() if k != "manifest_sha256"}):
        raise ValueError("Resolved input identity mismatch")
    for key in ("hardware_manifest", "environment_manifest"):
        if not isinstance(value[key], dict) or not value[key]:
            raise ValueError(key + " requires a content manifest")
    if set(value["case_manifests"]) != {case["case_id"] for case in run["spec"]["cases"]}:
        raise ValueError("Resolved cases differ from fixed request")
    for rows in value["case_manifests"].values():
        if not isinstance(rows, list) or not rows:
            raise ValueError("Captured case identity requires retained files")
        for row in rows:
            keys(row, {"path", "bytes", "sha256"})
            if not row["path"].startswith("captured/"):
                raise ValueError("Case input must be retained under captured/")
            path = evidence(root, {"path": row["path"], "sha256": row["sha256"]})
            if path.stat().st_size != row["bytes"]:
                raise ValueError("Captured input extent changed")
    return value


def evidence(root, ref):
    keys(ref, {"path", "sha256"})
    path = safe_path(root, ref["path"])
    if not path.is_file() or file_sha(path) != sha(ref["sha256"], "evidence sha256"):
        raise ValueError("Missing or changed retained evidence")
    return path


def attempt_process_cap(bounds, candidate_id, operation):
    """Check the operation's owner and return its fixed process cap, None for an operation the segment's deadline
    alone bounds (UNCAPPED)."""
    if candidate_id is not None:
        ident(candidate_id, "candidate")
    if (not isinstance(operation, str) or operation not in OPERATIONS | UNCAPPED
            or (candidate_id is None) != (operation == "discovery")):
        raise ValueError("Invalid reservation operation/owner")
    return None if operation in UNCAPPED else bounds["limits"]["process_seconds"][operation]


def validate_attempt_reservation(root, run, value, *, bounds=None):
    """Common authority; callers may reuse a validated segment and additionally bind paths/artifacts."""
    header(value, "attempt_reservation", run["run_id"], {"segment_id", "candidate_id", "attempt_id",
           "operation", "reserved_at", "deadline_at", "inputs_manifest_sha256", "package_sha256", "cost"})
    ident(value["attempt_id"], "attempt")
    if bounds is None:
        bounds = segment(root, run, value["segment_id"])
    if value["segment_id"] != bounds["segment_id"]:
        raise ValueError("Reservation segment mismatch")
    cap = attempt_process_cap(bounds, value["candidate_id"], value["operation"])
    start = timestamp(value["reserved_at"], "reservation")
    deadline = timestamp(value["deadline_at"], "attempt deadline")
    if not (timestamp(bounds["started_at"], "segment start") - CLOCK_SLACK <= start <= deadline
            <= timestamp(bounds["deadline_at"], "segment deadline")):
        raise ValueError("Reservation exceeds fixed segment bounds")
    if cap is not None and (deadline - start).total_seconds() > cap:
        raise ValueError("Attempt exceeds its process cap")
    if digest(value["cost"]) != digest({"unit": "attempt", "amount": 1}):
        raise ValueError("Invalid attempt counter reservation")
    return value


def validate_attempt_result(root, run_id, reservation, value):
    """Validate a result against its reservation before publication or when rebuilding state."""
    header(value, "attempt_result", run_id, {"segment_id", "candidate_id", "attempt_id", "outcome",
           "ended_at", "exit_code", "cleanup_settled", "logs", "failure"})
    if any(value[key] != reservation[key] for key in ("segment_id", "candidate_id", "attempt_id")):
        raise ValueError("Attempt result owner mismatch")
    if (not isinstance(value["outcome"], str) or
            value["outcome"] not in {"completed", "failed", "cancelled", "timed_out", "interrupted", "launch_failed"}
            or type(value["cleanup_settled"]) is not bool):
        raise ValueError("Invalid attempt outcome/settlement")
    ended = timestamp(value["ended_at"], "ended_at")
    if ended < timestamp(reservation["reserved_at"], "reserved_at") - CLOCK_SLACK:
        raise ValueError("Attempt ended before reservation")
    if value["outcome"] == "completed" and ended > timestamp(reservation["deadline_at"], "deadline_at"):
        raise ValueError("Completed attempt exceeded deadline")
    if value["exit_code"] is not None:
        number(value["exit_code"], "exit_code", -(2 ** 31), 2 ** 32, integer=True)
    if value["outcome"] == "completed" and (value["exit_code"] != 0 or not value["cleanup_settled"]):
        raise ValueError("Completed attempt requires zero exit and settled cleanup")
    if not isinstance(value["logs"], list):
        raise ValueError("Logs require retained evidence references")
    for ref in value["logs"]:
        evidence(root, ref)
    # Candidate failures feed the lifecycle's failure message. A discovery's result may omit it.
    if value["failure"] is not None or (reservation["candidate_id"] is not None and value["outcome"] != "completed"):
        text(value["failure"], "failure", 8000)
    return value


def attempt_path(reservation):
    """An attempt's folder in the run: under its candidate, or, for the run's own (a discovery), under its segment."""
    owner = (f"candidates/{reservation['candidate_id']}" if reservation["candidate_id"]
             else f"segments/{reservation['segment_id']}")
    return f"{owner}/attempts/{reservation['attempt_id']}"


def attempts(root, run):
    """Every attempt of the run with its result, None until it is settled: [(reservation, result)], each owner's in
    order, checked against its segment, which holds no more of them than its cap."""
    records, found = _Records(root, None), []
    for owner in ("candidates/candidate-*", "segments/segment-*"):
        for path in sorted(Path(root).glob(owner + "/attempts/attempt-*/reservation.json")):
            relative = path.relative_to(root).as_posix()
            value = validate_attempt_reservation(root, run, read_json(safe_path(root, relative)))
            if relative != attempt_path(value) + "/reservation.json":
                raise ValueError("Reservation owner/path mismatch")
            found.append((value, _result(records, root, run, path.parent, value)))
    for segment_id in {value["segment_id"] for value, _ in found}:
        taken = sum(value["segment_id"] == segment_id for value, _ in found)
        if taken > segment(root, run, segment_id)["limits"]["attempt_limit"]:
            raise ValueError("Retained attempts exceed their authorized segment cap")
    return found


def _result(records, root, run, folder, reservation):
    """The result of the attempt in `folder`, None until it is settled. An attempt that ended without proof that its
    processes were gone (cleanup_settled false) is settled again once they are: its cleanup.json says so."""
    path, later = safe_path(folder, "result.json"), safe_path(folder, "cleanup.json")
    if not records.exists(path):
        return None
    result = validate_attempt_result(root, run["run_id"], reservation, records.read(path))
    if not records.exists(later):
        return result
    cleanup = records.read(later)
    owner = ("segment_id", "candidate_id", "attempt_id")
    header(cleanup, "attempt_cleanup", run["run_id"], {*owner, "settled_at"})
    if result["cleanup_settled"] or any(cleanup[key] != result[key] for key in owner):
        raise ValueError("Attempt cleanup owner mismatch")
    if timestamp(cleanup["settled_at"], "settled_at") < timestamp(result["ended_at"], "ended_at") - CLOCK_SLACK:
        raise ValueError("Attempt cleanup settled before the attempt ended")
    return result | {"cleanup_settled": True}


class _Records:
    """The retained records candidate_projection reads, by their path under the run folder `root`: from disk, or from
    `overlay` (run-relative path -> record) for records about to be published."""

    def __init__(self, root, overlay):
        self.root, self.overlay = root, overlay or {}

    def read(self, path):
        relative = path.relative_to(self.root).as_posix()
        return self.overlay[relative] if relative in self.overlay else read_json(path)

    def exists(self, path):
        return path.relative_to(self.root).as_posix() in self.overlay or path.exists()

    def byte_sha(self, path):
        relative = path.relative_to(self.root).as_posix()
        if relative in self.overlay:
            data = (json.dumps(self.overlay[relative], indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            return hashlib.sha256(data).hexdigest()
        return file_sha(path)

    def paths(self, directory, pattern):
        found = set(directory.glob(pattern))
        for relative in self.overlay:
            path = self.root / relative
            if directory.name == "attempts" and path.parent.parent == directory:
                found.add(path.parent)
            elif path.parent == directory and path.match(pattern):
                found.add(path)
        return sorted(found)


def candidate_projection(root, run, candidate_id, overlay=None, *, candidate_root=None, package_root=None):
    """Recompute from immutable retained artifacts/checks/benchmarks, never fastest samples. Each record kind is
    checked by its own function: the candidate, its source, package, attempts, checks, benchmark series and outcome."""
    records = _Records(root, overlay)
    folder = safe_path(root, "candidates/" + ident(candidate_id, "candidate"))
    if candidate_root is not None:
        folder = candidate_root
    candidate = _candidate(records, root, run, folder, candidate_id)
    bounds = segment(root, run, candidate["segment_id"])
    created = timestamp(candidate["created_at"], "candidate time")
    if not timestamp(bounds["started_at"], "segment start") - CLOCK_SLACK <= created <= timestamp(bounds["deadline_at"], "segment deadline"):
        raise ValueError("Candidate lies outside its segment")
    resolved = inputs(root, run)
    if candidate["inputs_manifest_sha256"] != resolved["manifest_sha256"]:
        raise ValueError("Candidate resolved inputs changed")
    _source(records, run, folder, candidate)
    artifacts = {"source": f"candidates/{candidate_id}/source", "source_manifest": f"candidates/{candidate_id}/source.manifest.json"}
    package_sha = _package(records, run, folder, package_root if package_root is not None else folder / "package", candidate)
    if package_sha is not None:
        artifacts["package"] = f"candidates/{candidate_id}/package"
        artifacts["package_manifest"] = f"candidates/{candidate_id}/package/manifest.json"
    attempts, lifecycle, failure, unresolved = _attempts(records, root, run, folder, candidate, bounds, resolved, created,
                                                         package_sha)
    checks, check_refs = _checks(records, root, run, folder, candidate, bounds, resolved, created, package_sha)
    series = [_series(records, root, run, path, folder, candidate, bounds, resolved, created, package_sha, checks, check_refs)
              for path in records.paths(folder / "benchmarks", "benchmark-*.json")]
    gates = candidate_gates(run, checks.values(), series)
    if any(v != "passed" for v in gates.values()):
        for item in series:
            item["qualification"] = "exploratory"
            item["target_met"] = False
    eligible = bool(package_sha) and not unresolved and all(v == "passed" for v in gates.values()) and all(any(s["case_id"] == c["case_id"] for s in series) and all(s["qualification"] == "qualified" for s in series if s["case_id"] == c["case_id"]) for c in run["spec"]["cases"])
    policy_violation = run["spec"]["correctness"].get("weights_policy") == "as_stored" and candidate.get("weights") != "as_stored"
    if policy_violation:
        eligible = False
    target_satisfied = eligible and all(all(s["target_met"] for s in series if s["case_id"] == c["case_id"]) for c in run["spec"]["cases"])
    closed = _outcome(records, run, folder, candidate_id, attempts, unresolved, package_sha, series)
    if closed is not None:
        lifecycle, failure = closed
        if lifecycle != "completed":
            eligible = target_satisfied = False
    return record("candidate_telemetry", run["run_id"], candidate_id=candidate_id, segment_id=candidate["segment_id"],
                  ordinal=candidate["ordinal"], parent_candidate_id=candidate["parent_candidate_id"], origin_candidate_id=candidate["origin_candidate_id"],
                  label=candidate["label"], rationale=candidate["rationale"], strategy=candidate["strategy"], configuration=candidate["configuration"],
                  store_decisions=candidate["store_decisions"], lifecycle=lifecycle, evidence_level="artifact_verified" if package_sha and checks and all(c["evidence_level"] == "artifact_verified" for c in checks.values()) else "reported",
                  artifacts=artifacts, series=series, gates=gates, eligible=eligible, target_satisfied=target_satisfied,
                  identities={"request_sha256": run["request_sha256"], "source_manifest_sha256": candidate["source_manifest_sha256"],
                    "inputs_manifest_sha256": candidate["inputs_manifest_sha256"], "package_sha256": package_sha, "configuration_sha256": digest(candidate["configuration"])},
                  attempts=attempts, extensions=candidate.get("extensions", {}) | ({"ineligible_reason":
                      "the run requires weights used as stored; this candidate declares " + candidate.get("weights", "no weights treatment")}
                      if policy_violation else {}),
                  logs=[ref for path in records.paths(folder / "attempts", "attempt-*") if records.exists(path / "result.json")
                        for ref in records.read(path / "result.json")["logs"]],
                  failure=failure, unresolved_cleanup=unresolved, attempt_count=len(attempts))


def _candidate(records, root, run, folder, candidate_id):
    """candidate.json: its fields, plan, weights and lineage, and its identity in the run."""
    candidate = records.read(safe_path(folder, "candidate.json"))
    required = {"candidate_id", "segment_id", "ordinal", "parent_candidate_id", "origin_candidate_id", "created_at", "label", "rationale", "strategy", "configuration", "store_decisions", "source_manifest_sha256", "inputs_manifest_sha256", "request_sha256"}
    header(candidate, "candidate", run["run_id"], required, {"weights", "lineage", "plan_id", "lever_fates"})
    if "lever_fates" in candidate and ("plan_id" not in candidate or not isinstance(candidate["lever_fates"], dict)):
        raise ValueError("Candidate lever_fates belong to the candidate's plan")
    if "plan_id" in candidate:
        ident(candidate["plan_id"], "plan")
    if "weights" in candidate and candidate["weights"] not in WEIGHTS:
        raise ValueError("Candidate weights declaration requires as_stored or transformed")
    if "lineage" in candidate and (candidate["lineage"] != LINEAGE or "origin_engine" not in run["spec"]):
        raise ValueError(f"Candidate lineage {LINEAGE} belongs to a run started from a crit-hub engine")
    if candidate["candidate_id"] != candidate_id or candidate["request_sha256"] != run["request_sha256"]:
        raise ValueError("Candidate request/identity mismatch")
    number(candidate["ordinal"], "candidate ordinal", 1, 99_999_999, integer=True)
    if candidate["ordinal"] != int(candidate_id.split("-")[1]):
        raise ValueError("Candidate ordinal mismatch")
    text(candidate["label"], "label", 160)
    text(candidate["rationale"], "rationale", 8000)
    text(candidate["strategy"], "strategy", 2000)
    if not isinstance(candidate["configuration"], dict) or not isinstance(candidate["store_decisions"], dict):
        raise ValueError("Configuration and Inference decisions require objects")
    for decision in candidate["store_decisions"].values():
        keys(decision, {"status", "reason"})
        if decision["status"] not in {"implemented", "inherited", "rejected", "untested"}:
            raise ValueError("Invalid Inference decision")
        text(decision["reason"], "Inference decision reason")
    for key in ("parent_candidate_id", "origin_candidate_id"):
        if candidate[key] is not None:
            ident(candidate[key], "candidate")
            if int(candidate[key].split("-")[1]) >= candidate["ordinal"] or not safe_path(root, f"candidates/{candidate[key]}/candidate.json").is_file():
                raise ValueError("Lineage must reference an earlier retained candidate")
    return candidate


def _source(records, run, folder, candidate):
    """source.manifest.json, which the source folder's bytes must match."""
    source = records.read(safe_path(folder, "source.manifest.json"))
    header(source, "source_manifest", run["run_id"], {"candidate_id", "files"})
    if source["candidate_id"] != candidate["candidate_id"] or digest(source) != candidate["source_manifest_sha256"]:
        raise ValueError("Candidate source manifest mismatch")
    verify_inventory(folder / "source", source["files"])


def _package(records, run, folder, package_root, candidate):
    """The package manifest's digest once the candidate has one (its bytes and build recipe checked), else None. A
    manifest of a run from before plugin packages names its launch entry and capabilities: it stays readable as
    history, and crit serve refuses to run it."""
    package_path = safe_path(folder, "package/manifest.json")
    if not records.exists(package_path):
        return None
    package = records.read(package_path)
    header(package, "package_manifest", run["run_id"], {"candidate_id", "source_manifest_sha256", "configuration_sha256", "files", "build"},
           {"launch", "capabilities"})
    if (package["candidate_id"] != candidate["candidate_id"] or package["source_manifest_sha256"] != candidate["source_manifest_sha256"] or
            package["configuration_sha256"] != digest(candidate["configuration"])):
        raise ValueError("Package identity differs from frozen source/configuration")
    verify_inventory(package_root, package["files"], {"manifest.json"})
    keys(package["build"], {"toolchain", "dependencies", "command"})
    if not isinstance(package["build"]["toolchain"], dict) or not package["build"]["toolchain"] or not isinstance(package["build"]["dependencies"], list):
        raise ValueError("Build recipe requires toolchain identity and dependency list")
    if not isinstance(package["build"]["command"], list) or not package["build"]["command"] or not all(isinstance(arg, str) for arg in package["build"]["command"]):
        raise ValueError("Build command requires literal arguments")
    for dependency in package["build"]["dependencies"]:
        keys(dependency, {"name", "version", "path", "sha256"})
        text(dependency["name"], "dependency name", 200)
        text(dependency["version"], "dependency version", 200)
        dependency_path = safe_path(package_root, dependency["path"])
        if not dependency_path.is_file() or file_sha(dependency_path) != dependency["sha256"]:
            raise ValueError("Package dependency must bind retained bytes")
    return digest(package)


def _attempts(records, root, run, folder, candidate, bounds, resolved, created, package_sha):
    """The candidate's attempts in order, each with its result once settled: (attempt views, the lifecycle and failure
    the latest attempt leaves, whether an attempt is unsettled or left cleanup unsettled)."""
    candidate_id = candidate["candidate_id"]
    unresolved = False
    lifecycle = "queued" if package_sha is None else "checking"
    failure = None
    attempts = []
    for attempt in records.paths(folder / "attempts", "attempt-*"):
        ident(attempt.name, "attempt")
        reservation = validate_attempt_reservation(root, run, records.read(safe_path(attempt, "reservation.json")), bounds=bounds)
        if reservation["candidate_id"] != candidate_id or reservation["segment_id"] != candidate["segment_id"] or reservation["attempt_id"] != attempt.name:
            raise ValueError("Attempt owner mismatch")
        if reservation["inputs_manifest_sha256"] != resolved["manifest_sha256"]:
            raise ValueError("Attempt input identity mismatch")
        if reservation["operation"] != "build" and reservation["package_sha256"] != package_sha:
            raise ValueError("Attempt package identity mismatch")
        if timestamp(reservation["reserved_at"], "reservation") < created - CLOCK_SLACK:
            raise ValueError("Attempt precedes candidate creation")
        attempt_view = {"attempt_id": attempt.name, "operation": reservation["operation"], "deadline_at": reservation["deadline_at"],
                        "reservation": f"candidates/{candidate_id}/attempts/{attempt.name}/reservation.json", "outcome": None}
        attempts.append(attempt_view)
        result = _result(records, root, run, attempt, reservation)
        if result is None:
            unresolved = True
            lifecycle = RUNNING[reservation["operation"]]
            continue
        attempt_view.update(outcome=result["outcome"], cleanup_settled=result["cleanup_settled"], ended_at=result["ended_at"], logs=result["logs"])
        unresolved |= not result["cleanup_settled"]
        if result["outcome"] != "completed":
            lifecycle = result["outcome"] if result["outcome"] in LIFECYCLES else reservation["operation"] + "_failed"
            failure = {"operation": reservation["operation"], "message": result["failure"]}
        else:
            # The latest attempt decides: a completed retry supersedes an earlier failed attempt.
            lifecycle, failure = ("queued" if package_sha is None else "checking"), None
    return attempts, lifecycle, failure, unresolved


def _checks(records, root, run, folder, candidate, bounds, resolved, created, package_sha):
    """The candidate's checks of its package, by check id, and the reference to each record a benchmark cites."""
    checks, check_refs = {}, {}
    for path in records.paths(folder / "checks", "check-*.json"):
        safe_path(folder, path.relative_to(folder).as_posix())
        check = records.read(path)
        header(check, "check", run["run_id"], {"candidate_id", "segment_id", "check_id", "case_id", "package_sha256", "gate", "criteria_sha256", "status", "rationale", "evidence", "evidence_level", "recorded_at"})
        ident(check["check_id"], "check")
        if (check["candidate_id"] != candidate["candidate_id"] or check["segment_id"] != candidate["segment_id"] or
                check["package_sha256"] != package_sha or package_sha is None or path.stem != check["check_id"]):
            raise ValueError("Check artifact/owner mismatch")
        if check["case_id"] not in resolved["case_manifests"] or check["gate"] not in run["spec"]["correctness"]["required_gates"]:
            raise ValueError("Check case or gate differs from request")
        if check["criteria_sha256"] != digest(run["spec"]["correctness"]):
            raise ValueError("Check criteria changed")
        if check["status"] not in {"passed", "failed", "unverified", "not_applicable"} or check["evidence_level"] not in {"reported", "artifact_verified"}:
            raise ValueError("Invalid check verdict/evidence level")
        text(check["rationale"], "check rationale", 8000)
        if not created - CLOCK_SLACK <= timestamp(check["recorded_at"], "check time") <= timestamp(bounds["deadline_at"], "segment deadline"):
            raise ValueError(f"Check outside segment: recorded at {check['recorded_at']}, the candidate created at "
                             f"{candidate['created_at']}, the segment's deadline {bounds['deadline_at']}")
        if not isinstance(check["evidence"], list) or (check["status"] == "passed" and not check["evidence"]):
            raise ValueError("Passed check requires retained evidence")
        for ref in check["evidence"]:
            evidence(root, ref)
        checks[check["check_id"]] = check
        check_refs[check["check_id"]] = {"path": path.relative_to(root).as_posix(), "sha256": records.byte_sha(path)}
    return checks, check_refs


def _series(records, root, run, path, folder, candidate, bounds, resolved, created, package_sha, checks, check_refs):
    """One benchmark record as a measurement series: its metrics with their medians, the gates of the checks it cites
    (series_gates), and whether it qualifies and meets the run's targets."""
    safe_path(folder, path.relative_to(folder).as_posix())
    bench = records.read(path)
    header(bench, "benchmark", run["run_id"], {"candidate_id", "segment_id", "benchmark_id", "case_id", "package_sha256", "case_sha256", "protocol_sha256", "identities", "workload", "metrics", "checks", "outcome", "started_at", "ended_at", "missing_metrics"})
    ident(bench["benchmark_id"], "benchmark")
    case = next((c for c in run["spec"]["cases"] if c["case_id"] == bench["case_id"]), None)
    if (case is None or bench["candidate_id"] != candidate["candidate_id"] or bench["segment_id"] != candidate["segment_id"] or
            bench["package_sha256"] != package_sha or package_sha is None or path.stem != bench["benchmark_id"]):
        raise ValueError("Benchmark case/artifact/owner mismatch")
    expected = {"model_sha256": digest(resolved["model_manifest"]), "input_sha256": digest(resolved["case_manifests"][case["case_id"]]),
                "hardware_sha256": digest(resolved["hardware_manifest"]), "environment_sha256": digest(resolved["environment_manifest"])}
    validate_workload(bench["workload"])
    if (bench["identities"] != expected or bench["workload"] != case["workload"] or bench["case_sha256"] != digest(case) or
            bench["protocol_sha256"] != digest(run["spec"]["benchmark_protocol"])):
        raise ValueError("Benchmark comparison identities changed")
    started, ended = timestamp(bench["started_at"], "benchmark start"), timestamp(bench["ended_at"], "benchmark end")
    if not (created - CLOCK_SLACK <= started and started - CLOCK_SLACK <= ended
            and ended <= timestamp(bounds["deadline_at"], "segment deadline")):
        raise ValueError(f"Benchmark outside segment: from {bench['started_at']} to {bench['ended_at']}, the candidate "
                         f"created at {candidate['created_at']}, the segment's deadline {bounds['deadline_at']}")
    if bench["outcome"] not in {"completed", "failed", "cancelled", "timed_out", "interrupted"}:
        raise ValueError("Invalid benchmark outcome")
    keys(bench["metrics"], set(), ALL_METRICS)
    missing = set(METRICS) - bench["metrics"].keys()
    keys(bench["missing_metrics"], missing, set(OPTIONAL_METRICS) - bench["metrics"].keys())
    for key in bench["missing_metrics"]:
        if key == "extensions":
            continue
        text(bench["missing_metrics"][key], key + " missing reason", 2000)
    metrics = {}
    for key, metric in bench["metrics"].items():
        if key == "extensions":
            continue
        keys(metric, {"samples", "unit"})
        # One sample per repetition, or for a per-request metric one per request of each repetition.
        counts = {case["workload"]["repetitions"]} | ({case["workload"]["repetitions"] * case["workload"]["concurrency"]}
                                                      if key in PER_REQUEST_METRICS else set())
        if metric["unit"] != ALL_METRICS[key] or not isinstance(metric["samples"], list) or len(metric["samples"]) not in counts:
            raise ValueError("Metric units or repetition count differ from protocol")
        for sample in metric["samples"]:
            number(sample, key, metric_minimum(key),
                   2 ** 60, integer=key.endswith("bytes"))
        metrics[key] = metric | {"median": statistics.median(metric["samples"])}
    if not isinstance(bench["checks"], list):
        raise ValueError("Benchmark checks require references")
    bound_checks = []
    for ref in bench["checks"]:
        check_path = evidence(root, ref)
        check = checks.get(check_path.stem)
        if not check or ref != check_refs[check_path.stem] or check["case_id"] != case["case_id"]:
            raise ValueError("Benchmark check binding mismatch")
        bound_checks.append(check)
    gates = series_gates(run, bound_checks, metrics)
    verified = bool(bound_checks) and all(c["evidence_level"] == "artifact_verified" for c in bound_checks)
    qualified = all(v == "passed" for v in gates.values()) and (verified or run["spec"]["objectives"]["verification_level"] == "reported") and bench["outcome"] == "completed"
    target_met = qualified and all(key in metrics and (metrics[key]["median"] <= target if key.endswith("ms") else metrics[key]["median"] >= target)
                for key, target in run["spec"]["objectives"]["targets"].items() if key != "extensions")
    group = digest({"identities": expected, "case": case, "protocol": run["spec"]["benchmark_protocol"], "correctness": run["spec"]["correctness"]})
    return {"benchmark_id": bench["benchmark_id"], "case_id": case["case_id"], "comparison_group_id": group,
            "qualification": "qualified" if qualified else "exploratory", "evidence_level": "artifact_verified" if verified else "reported",
            "metrics": metrics, "gates": gates, "target_met": target_met, "outcome": bench["outcome"],
            "record": path.relative_to(root).as_posix(), "record_sha256": records.byte_sha(path), "missing_metrics": bench["missing_metrics"], "extensions": bench.get("extensions", {})}


def _gate(checks, cases=None):
    """A gate's verdict from its checks: failed when one failed, passed when all passed (and with `cases`, when one
    covers each case), else unverified."""
    if any(c["status"] == "failed" for c in checks):
        return "failed"
    covered = cases is None or all(any(c["case_id"] == case["case_id"] for c in checks) for case in cases)
    return "passed" if checks and all(c["status"] == "passed" for c in checks) and covered else "unverified"


def memory_met(run, metrics):
    """Whether a benchmark's free device and host memory stayed at or above the run's headrooms."""
    return all(key in metrics and min(metrics[key]["samples"]) >= run["spec"]["hardware_constraints"][kind + "_headroom_bytes"]
               for kind, key in (("vram", "minimum_free_vram_bytes"), ("ram", "minimum_free_ram_bytes")))


def series_gates(run, bound_checks, metrics):
    """A benchmark series' gates: each required gate by the checks the benchmark cites, and resources failed too when
    its free memory fell below the run's headroom."""
    gates = {gate: _gate([c for c in bound_checks if c["gate"] == gate]) for gate in run["spec"]["correctness"]["required_gates"]}
    gates["resources"] = "failed" if not memory_met(run, metrics) else gates["resources"]
    return gates


def candidate_gates(run, checks, series):
    """The candidate's gates: each required gate by all its checks, which pass it only when they cover every case of
    the run (a series' gates take only the checks it cites), and resources failed when a series failed it."""
    checks = list(checks)
    gates = {gate: _gate([c for c in checks if c["gate"] == gate], run["spec"]["cases"])
             for gate in run["spec"]["correctness"]["required_gates"]}
    if any(s["gates"]["resources"] == "failed" for s in series):
        gates["resources"] = "failed"
    return gates


def _outcome(records, run, folder, candidate_id, attempts, unresolved, package_sha, series):
    """The (lifecycle, failure) outcome.json closes the candidate with, or None while it is open."""
    outcome_path = safe_path(folder, "outcome.json")
    if not records.exists(outcome_path):
        return None
    outcome = records.read(outcome_path)
    header(outcome, "candidate_outcome", run["run_id"], {"candidate_id", "lifecycle", "failure", "closed_at"})
    if outcome["candidate_id"] != candidate_id or outcome["lifecycle"] not in LIFECYCLES - {"queued", "building", "checking", "benchmarking"}:
        raise ValueError("Invalid candidate outcome")
    timestamp(outcome["closed_at"], "outcome closed_at")
    if outcome["failure"] is not None:
        keys(outcome["failure"], {"message"}, {"operation"})
        text(outcome["failure"]["message"], "outcome failure", 8000)
    if unresolved:
        pending = ", ".join(a["attempt_id"] for a in attempts if a["outcome"] is None or not a.get("cleanup_settled", True))
        raise ValueError(f"Unsettled attempt cannot be sealed ({pending}); record its actual outcome and cleanup with "
                         "`crit run ... settle` first")
    lifecycle, failure = outcome["lifecycle"], outcome["failure"]
    if lifecycle == "completed" and (not package_sha or not (series or _evaluated(records, folder, attempts))):
        raise ValueError("Completed candidate requires package and measurement (a benchmark series or a completed "
                         "Eval attempt)")
    if lifecycle == "built" and not package_sha:
        raise ValueError("Built candidate requires a runnable package")
    return lifecycle, failure


def _evaluated(records, folder, attempts):
    """Whether a completed Eval attempt of the candidate retained its result (`crit run ... eval`): Eval
    measures the packaged candidate as `measure` does, so a candidate measured only by Eval seals as completed
    (a closed segment refuses `measure`, and Resume needs every candidate sealed)."""
    return any(a["operation"] in ("eval", "benchmark") and a["outcome"] == "completed"
               and records.exists(safe_path(folder, f"eval/{a['attempt_id']}.json")) for a in attempts)


def exploratory_reason(item):
    """Why a benchmark series (telemetry `series` entry) does not qualify."""
    unbound = [g for g, v in item["gates"].items() if v == "unverified"]
    failed = [g for g, v in item["gates"].items() if v == "failed"]
    if item["outcome"] != "completed":
        return f"its outcome is {item['outcome']}"
    if failed:
        return "gate " + ", ".join(failed) + " failed" + (" (free memory below the run's headroom)" if "resources" in failed else "")
    if unbound:
        return ("it cites no passed check for " + ", ".join(unbound) +
                " (publish the case's checks first and list their records in the benchmark's checks)")
    return "its cited checks are reported, not artifact_verified"


def ineligibility(run, candidate):
    """Why a candidate (its view from RunStore.get) is not eligible, one entry per blocker, so seal and select can
    say what to fix."""
    if candidate["eligible"]:
        return []
    if not candidate.get("sealed"):
        return ["it is not sealed"]
    reasons = []
    if not candidate["identities"]["package_sha256"]:
        reasons.append("no package is retained")
    if candidate["unresolved_cleanup"]:
        reasons.append("an attempt's cleanup is unresolved")
    for gate, status in candidate["gates"].items():
        if status != "passed":
            reasons.append(f"required gate {gate} is {status}" + (" (some case has no check for it)" if status == "unverified" else ""))
    for case in run["spec"]["cases"]:
        mine = [s for s in candidate["series"] if s["case_id"] == case["case_id"]]
        if not mine:
            reasons.append(f"{case['case_id']} has no benchmark")
        for item in mine:
            if item["qualification"] != "qualified":
                reasons.append(f"{item['benchmark_id']} ({case['case_id']}) is exploratory: {exploratory_reason(item)}")
    # The weights policy is the one reason telemetry records itself.
    policy = (candidate.get("extensions") or {}).get("ineligible_reason")
    if policy:
        reasons.append(policy)
    if candidate["lifecycle"] != "completed":
        reasons.append(f"the candidate was sealed {candidate['lifecycle']}, not completed")
    return reasons


def evaluated_candidates(root):
    """candidate_id -> the segment of its first Eval attempt, for every candidate an Eval attempt was reserved for
    (each stands on the candidate ladder: crit.run.ladder.counted)."""
    found = {}
    for path in sorted(safe_path(root, "candidates").glob("candidate-*/attempts/attempt-*/reservation.json")):
        value = read_json(path)
        if value.get("operation") == "eval":
            found.setdefault(path.parents[2].name, value.get("segment_id"))
    return found
