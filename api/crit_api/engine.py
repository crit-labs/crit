"""Verified sealed candidates, bounded request admission and resident lifetimes."""
from collections import namedtuple
from pathlib import Path
import array
import hashlib
import json
import operator
import re
import sys
import threading
import time
import uuid

from crit.process.ownership import RuntimeOwnership
from crit.records import digest, keys, now, number, read_json, safe_path, text, verification_scope, write_json
from crit.run.records import attempts, record
from crit.run.store import ROOT, RunStore

from crit_core import clock
from crit_core.serving import (COMPLETION_CAPABILITY, CONCURRENT_CAPABILITY, CONSTRAINTS_CAPABILITY,
                               CONTINUE_CAPABILITY, FIT_OUTPUT_CAPABILITY, GRAMMAR_CAPABILITY, IMAGES_CAPABILITY,
                               PREDICTION_CAPABILITY,
                               MIN_LOGPROB, PLAIN_CAPABILITY, PROMPT_CACHE_CAPABILITY, REQUEST_FACTS,
                               REQUEST_TEMPLATE_CAPABILITY, SCORE_CAPABILITY, STREAM_CAPABILITY,
                               THINKING_BUDGET_CAPABILITY,
                               TOKENIZE_CAPABILITY, unpacked_scores)

from .residency import ResidentRuntime
from .admission import Admission, Refused
from .content import response_content, tool_size
from .logprobs import logprob_entries, logprob_options, prompt_entries, response_bytes
from .options import (MAX_CHAT_RECORD, RequestError, TOOL_STREAM_CAPABILITY, sampling_options, serving_capabilities,
                      template_options, tool_options as validate_tool_options, validate_tool_reply)

MAX_CONVERSATION = 8 * 1024 * 1024
LOAD_BYTES_PER_SECOND = 200e6  # model bytes per second assumed by the default load bound (the engine's own load)
# Past its bound a load goes on while the work its plugins report (LoadContext.working: a store being built) last
# advanced under this many seconds ago: a first load that builds tens of gigabytes is long, not hung.
LOAD_STALL_SECONDS = 300.0
VERIFY_BYTES_PER_SECOND = 50e6  # with --verify-model: read, hash and copy every model file, then the engine load
# The most a stop waits for the engine to close (the unload close() sends): a whole-checkpoint mixture of experts' close
# took more than the 5 s it had, and its host was killed after a cancel an unload cannot settle.
SHUTDOWN_UNLOAD_SECONDS = 120.0
# The most a measurement waits for what an engine's load left for after it opened (ServedEngine.warmed).
WARMING_SECONDS = 600.0
# What a tokenize request (chat-tokenize-v1) returns for each operation.
TOKENIZED = {"tokenize": ("tokens",), "render": ("prompt", "tokens"), "detokenize": ("prompt",)}


class EngineError(Exception):
    """The engine failed a request. `status` is the HTTP status the API reports."""
    def __init__(self, message, status=500):
        super().__init__(message)
        self.status = status


class RequestRejected(EngineError):
    """The engine refused the request before generating (crit_core.serving.RequestRejected): a 400 that leaves the
    engine loaded. `reason` names the adapter's rule and `details` its facts."""
    def __init__(self, message, reason, details=None):
        super().__init__(message, 400)
        self.reason, self.details = reason, details or {}


class Overloaded(EngineError):
    """The queue refused the request (admission.Refused) before the engine saw it: a full queue or an expired wait.
    crit serve answers 429 (Anthropic 529, /api/chat 503) with Retry-After."""
    def __init__(self, message):
        super().__init__(message, 429)


class ContextLengthError(RequestRejected):
    """The prompt plus the requested output exceeds the engine's context (crit_core.serving.ContextExceeded)."""
    def __init__(self, message, prompt_tokens, output_tokens, capacity):
        super().__init__(message, "context_exceeded", {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
                                                       "capacity": capacity})
        self.prompt_tokens, self.output_tokens, self.capacity = prompt_tokens, output_tokens, capacity


def rejected(result):
    """The RequestRejected for a host result of status "rejected"."""
    found, message = result["rejection"], result["error"] or "The engine rejected the request"
    counts = [found.get(key) for key in ("prompt_tokens", "output_tokens", "capacity")]
    if found["reason"] == "context_exceeded" and all(type(n) is int and n >= 0 for n in counts):
        return ContextLengthError(message, *counts)
    return RequestRejected(message, found["reason"], {k: v for k, v in found.items() if k != "reason"})


class _CommandStop:
    """Observe client cancellation and engine shutdown without changing either event."""
    def __init__(self, client, shutdown):
        self.client, self.shutdown = client, shutdown

    def is_set(self):
        return self.client.is_set() or self.shutdown.is_set()


def telemetry(value, request):
    """Rates use the engine's timed phase token counts, never string lengths. Optional decode_rounds, the target
    passes after prefill (a speculative engine's verify rounds), gives tokens_per_round: output tokens per round.
    Optional accepted (drafts accepted in each of those rounds), drafted (drafts made in each, for an engine whose
    draft width varies), verify_ms and draft_ms (device time in verify passes and draft steps) pass through for Eval's
    headroom, and so do expert_reads and expert_hits (the decode's routed expert reads and those the device's expert
    cache served), which Eval's memory tiers price an offloading engine's floor at. prediction_drafted and
    prediction_accepted, together and only for a request that carried a prediction: the drafts taken from it, and
    those of them the target accepted. passes: of a model that writes canvases, the passes each canvas took, whose sum
    is decode_rounds, which may exceed the reply's tokens."""
    keys(value, {"prompt_tokens", "output_tokens", "prefill_tokens", "prefill_ms",
                 "decode_tokens", "decode_ms", "ttft_ms", "missing"}, {"decode_rounds", *REQUEST_FACTS})
    prompt = number(value["prompt_tokens"], "prompt tokens", 1, request["limits"]["kv_tokens"], integer=True)
    output = number(value["output_tokens"], "output tokens", 1, request["limits"]["max_output_tokens"], integer=True)
    if prompt + output > request["limits"]["kv_tokens"]:
        raise ValueError("Reply exceeds the requested KV capacity")
    keys(value["missing"], set(), {"prefill", "decode", "ttft"})
    rates = {}
    for phase, maximum in (("prefill", prompt), ("decode", output)):
        tokens, ms = value[phase + "_tokens"], value[phase + "_ms"]
        if tokens is None and ms is None:
            text(value["missing"].get(phase), phase + " missing reason", 1000)
            rates[phase + "_tps"] = None
        else:
            number(tokens, phase + " tokens", 0, maximum, integer=True)
            number(ms, phase + " milliseconds", 0, request["limits"]["timeout_seconds"] * 1000)
            if tokens and not ms:
                raise ValueError("A measured token phase requires positive elapsed time")
            if phase in value["missing"]:
                raise ValueError("A measured phase cannot also be missing")
            rates[phase + "_tps"] = tokens * 1000 / ms if tokens else None
            if rates[phase + "_tps"] is not None:
                number(rates[phase + "_tps"], phase + " rate", 0, 1_000_000_000)
    if value["ttft_ms"] is None:
        text(value["missing"].get("ttft"), "TTFT missing reason", 1000)
    else:
        number(value["ttft_ms"], "first token milliseconds", 0, request["limits"]["timeout_seconds"] * 1000)
        if "ttft" in value["missing"]:
            raise ValueError("A measured TTFT cannot also be missing")
    if "decode_rounds" in value:
        if value["decode_tokens"] is None:
            raise ValueError("Decode rounds need a measured decode phase")
        most = 1 << 32 if "passes" in value else output
        rates["tokens_per_round"] = output / number(value["decode_rounds"], "decode rounds", 1, most, integer=True)
    if "passes" in value:
        passes = value["passes"]
        if (not isinstance(passes, list) or not all(type(p) is int and p > 0 for p in passes)
                or sum(passes) != value.get("decode_rounds")):
            raise ValueError("A canvas's passes are one count per canvas, together the decode rounds")
    if "accepted" in value:
        accepted = value["accepted"]
        if (value.get("decode_rounds") is None or not isinstance(accepted, list) or len(accepted) != value["decode_rounds"]
                or not all(type(a) is int and 0 <= a < output for a in accepted)):
            raise ValueError("Accepted drafts are one count per decode round")
    if "drafted" in value:
        drafted = value["drafted"]
        if (not isinstance(value.get("accepted"), list) or not isinstance(drafted, list) or len(drafted) != len(value["accepted"])
                or not all(type(d) is int and a <= d for a, d in zip(value["accepted"], drafted))):
            raise ValueError("Drafts made are one count per decode round, at least the drafts accepted")
    for key in ("verify_ms", "draft_ms"):
        if key in value:
            number(value[key], key.replace("_ms", " milliseconds"), 0, request["limits"]["timeout_seconds"] * 1000)
    if ("expert_reads" in value) != ("expert_hits" in value):
        raise ValueError("Expert reads and hits go together")
    if "expert_reads" in value:
        reads = number(value["expert_reads"], "expert reads", 0, 1 << 62, integer=True)
        number(value["expert_hits"], "expert hits", 0, reads, integer=True)
    if ("prediction_drafted" in value) != ("prediction_accepted" in value):
        raise ValueError("Prediction drafts and those accepted go together")
    if "prediction_drafted" in value:
        if "prediction" not in request:
            raise ValueError("Prediction drafts are reported for a request that carried a prediction")
        drafted = number(value["prediction_drafted"], "prediction drafts", 0, 1 << 62, integer=True)
        number(value["prediction_accepted"], "accepted prediction drafts", 0, min(drafted, output), integer=True)
    return value | rates


def reply(value, request):
    keys(value, {"schema_version", "record_kind", "request_id", "candidate_id", "package_sha256", "assistant", "telemetry"},
         {"tool_calls", "reasoning", "logprobs", "max_output_tokens", "prompt", "finish"})
    if type(value["schema_version"]) is not int or value["schema_version"] != 1 or value["record_kind"] != "chat_response":
        raise ValueError("Invalid engine chat response")
    if any(value[key] != request[key] for key in ("request_id", "candidate_id", "package_sha256")):
        raise ValueError("Reply belongs to a different request or engine")
    measured = telemetry(value["telemetry"], request)
    limit = request["limits"]["max_output_tokens"]
    if ("max_output_tokens" in value) != bool(request["limits"].get("fit_output")):
        raise ValueError("Reply max_output_tokens does not match the request")
    if "max_output_tokens" in value:
        # chat-fit-output-v1: the cap the engine applied, the room the prompt left in the context.
        limit = number(value["max_output_tokens"], "applied output tokens", measured["output_tokens"], limit,
                       integer=True)
        if measured["prompt_tokens"] + limit > request["limits"]["kv_tokens"]:
            raise ValueError("The applied output cap exceeds the requested KV capacity")
        measured = dict(measured, max_output_tokens=limit)
    if "finish" in value:
        # How the engine ended the reply: "stop" (a stop token, a finished grammar) or "length" (at the output cap).
        if value["finish"] not in ("stop", "length"):
            raise ValueError("Reply finish is not stop or length")
        if value["finish"] == "length" and measured["output_tokens"] != limit:
            raise ValueError("A reply that finishes as length ends at its output cap")
        measured = dict(measured, finish=value["finish"])
    calls = validate_tool_reply(value.get("tool_calls"), request, measured["output_tokens"] == limit)
    raw = "prompt" in request  # completion-v1: the text continues the prompt, which may echo back
    if raw and "reasoning" in value:
        raise ValueError("A raw prompt's reply has no reasoning")
    if ("prompt" in value) != bool(request.get("echo")):
        raise ValueError("Reply prompt does not match the request")
    assistant, reasoning = response_content(value, tool_size(calls),
                                            continued=bool(request.get("continue_final_message")), blank=raw,
                                            truncated=measured["output_tokens"] == limit)
    if calls:
        assistant = {"content": assistant, "tool_calls": calls}
    if reasoning:
        # Reasoning the model wrote apart from its reply (crit_core.text.reasoning); clients get reasoning_content.
        assistant = dict(assistant if isinstance(assistant, dict) else {"content": assistant}, reasoning=reasoning)
    if ("logprobs" in value) != (request.get("logprobs") is not None):
        raise ValueError("Reply logprobs do not match the request")
    if "logprobs" in value:
        entries = logprob_entries(value["logprobs"], request)
        if len(entries) > measured["output_tokens"]:
            raise ValueError("Reply logprobs exceed its output tokens")
        if request.get("echo"):
            prompt = prompt_entries(value["logprobs"], request)
            if len(prompt) != measured["prompt_tokens"]:
                raise ValueError("Reply prompt logprobs need one row per prompt token")
            entries = prompt + entries
        assistant = dict(assistant if isinstance(assistant, dict) else {"content": assistant}, logprobs=entries)
    if request.get("echo"):
        echo = value["prompt"]
        if (not isinstance(echo, str) or len(echo.encode("utf-8")) > MAX_CONVERSATION
                or ("text" in request["prompt"] and echo != request["prompt"]["text"])):
            raise ValueError("Reply prompt is not the request's prompt text")
        assistant = dict(assistant if isinstance(assistant, dict) else {"content": assistant}, prompt=echo)
    return assistant, measured


class PackedScores(namedtuple("PackedScores", "tokens logprobs top_tokens top_logprobs alternatives")):
    """Checked score rows as arrays (score_reply with `packed`): the tokens and alternative tokens array.array "i",
    the log-probabilities "d", the alternatives row by row, `alternatives` per row."""
    __slots__ = ()

    @classmethod
    def of(cls, rows, alternatives):
        """The arrays of [token, logprob, [[token, logprob], ...]] rows."""
        try:
                return cls(array.array("i", [row[0] for row in rows]), array.array("d", [row[1] for row in rows]),
                       array.array("i", [pair[0] for row in rows for pair in row[2]]),
                       array.array("d", [pair[1] for row in rows for pair in row[2]]), alternatives)
        except OverflowError:
            raise ValueError("Score token ids must be below 2**31") from None

    def rows(self):
        """The [token, logprob, [[token, logprob], ...]] rows they hold."""
        k, tops, values = self.alternatives, self.top_tokens.tolist(), self.top_logprobs.tolist()
        return [[token, logprob, [[t, v] for t, v in zip(tops[i * k:(i + 1) * k], values[i * k:(i + 1) * k])]]
                for i, (token, logprob) in enumerate(zip(self.tokens.tolist(), self.logprobs.tolist()))]


def _in_range(values):
    """Whether every log-probability of an array is a number in [MIN_LOGPROB, 0], without a call per value: a NaN
    anywhere makes the sum NaN, and without one min and max bound them all."""
    total = sum(values)
    return total == total and (not values or (min(values) >= MIN_LOGPROB and max(values) <= 0))


def score_reply(value, request, packed=False):
    """A score response record (chat-score-v1) checked against its request: one row per prompt position after the
    first and per continuation token, each naming its own token, with exactly the requested ranked, distinct
    alternatives and log-probabilities in [MIN_LOGPROB, 0]. A record in the packed format ("format": "packed",
    ResidentChat.score's answer to a request offering it) is checked on its arrays by the same rules. The parts come
    back as rows [token, logprob, [[token, logprob], ...]], or with `packed` as PackedScores."""
    form = value.get("format") if isinstance(value, dict) else None
    keys(value, {"schema_version", "record_kind", "request_id", "candidate_id", "package_sha256", "prompt",
                 "continuation", "telemetry"}, ("format",))
    if type(value["schema_version"]) is not int or value["schema_version"] != 1 or value["record_kind"] != "score_response":
        raise ValueError("Invalid engine score response")
    if "format" in value and form != "packed":
        raise ValueError("Score response format must be packed")
    if any(value[key] != request[key] for key in ("request_id", "candidate_id", "package_sha256")):
        raise ValueError("Score belongs to a different request or engine")

    def checked(logprob):
        if type(logprob) not in (int, float) or not MIN_LOGPROB <= logprob <= 0:
            raise ValueError(f"Score log-probabilities must be numbers in [{MIN_LOGPROB}, 0]")
        return float(logprob)

    def rows(found, tokens, part):
        if part == "prompt" and not request["prompt_rows"]:
            tokens = []
        if form == "packed":
            return arrays(found, tokens, part)
        if not isinstance(found, list) or len(found) != len(tokens):
            raise ValueError(f"Score {part} rows must number {len(tokens)}")
        out = []
        for row, token in zip(found, tokens):
            if not isinstance(row, list) or len(row) != 3 or row[0] != token or not isinstance(row[2], list):
                raise ValueError(f"Score {part} rows are [token, logprob, alternatives] for the scored tokens")
            top = [[pair[0], checked(pair[1])] for pair in row[2]
                   if isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and pair[0] >= 0]
            if (len(top) != len(row[2]) or len(top) != request["top_logprobs"] or len({p[0] for p in top}) != len(top)
                    or any(a[1] < b[1] for a, b in zip(top, top[1:]))):
                raise ValueError(f"Score {part} rows need {request['top_logprobs']} distinct, ranked alternatives")
            out.append([token, checked(row[1]), top])
        return PackedScores.of(out, request["top_logprobs"]) if packed else out

    def arrays(found, tokens, part):
        try:
            found_tokens, logprobs, top_tokens, top_logprobs, k = unpacked_scores(found)
        except ValueError as exc:
            raise ValueError(f"Score {part} rows are not packed arrays: {exc}") from None
        if len(found_tokens) != len(tokens):
            raise ValueError(f"Score {part} rows must number {len(tokens)}")
        if found_tokens.tolist() != list(tokens):
            raise ValueError(f"Score {part} rows are [token, logprob, alternatives] for the scored tokens")
        if not (_in_range(logprobs) and _in_range(top_logprobs)):
            raise ValueError(f"Score log-probabilities must be numbers in [{MIN_LOGPROB}, 0]")
        # Each row's alternatives distinct and ranked: row by row for the tokens, column against next column for the
        # log-probabilities (the arrays' strided slices compare without a Python loop over rows).
        if (k != request["top_logprobs"] or (top_tokens and min(top_tokens) < 0)
                or any(len(set(top_tokens[i:i + k])) != k for i in range(0, len(top_tokens), k or 1))
                or not all(all(map(operator.ge, top_logprobs[c::k], top_logprobs[c + 1::k])) for c in range(k - 1))):
            raise ValueError(f"Score {part} rows need {request['top_logprobs']} distinct, ranked alternatives")
        scores = PackedScores(found_tokens, logprobs, top_tokens, top_logprobs, k)
        return scores if packed else scores.rows()
    telemetry = value["telemetry"]
    if not isinstance(telemetry, dict) or set(telemetry) != {"prefill_ms", "decode_ms"} or not all(
            v is None or (type(v) in (int, float) and v >= 0) for v in telemetry.values()):
        raise ValueError("Score telemetry holds prefill_ms and decode_ms")
    return {"prompt": rows(value["prompt"], request["prompt_ids"][1:], "prompt"),
            "continuation": rows(value["continuation"], request["continuation_ids"], "continuation"),
            "telemetry": telemetry}


def tokenize_reply(value, request):
    """A tokenize response record (chat-tokenize-v1) checked against its request: the text's ids for tokenize, the
    prompt's text and ids for render, the ids' text for detokenize."""
    parts = TOKENIZED[request["operation"]]
    keys(value, {"schema_version", "record_kind", "request_id", "candidate_id", "package_sha256", *parts})
    if (type(value["schema_version"]) is not int or value["schema_version"] != 1
            or value["record_kind"] != "tokenize_response"):
        raise ValueError("Invalid engine tokenize response")
    if any(value[key] != request[key] for key in ("request_id", "candidate_id", "package_sha256")):
        raise ValueError("Tokens belong to a different request or engine")
    if "tokens" in parts and (not isinstance(value["tokens"], list)
                              or not all(type(t) is int and 0 <= t < 2**31 for t in value["tokens"])):
        raise ValueError("Tokens must be a list of token ids")
    if "prompt" in parts and not isinstance(value["prompt"], str):
        raise ValueError("A prompt must be text")
    return {part: value[part] for part in parts}


def package_signature(folder):
    result = []
    for path in sorted(Path(folder).rglob("*")):
        stat = path.stat()
        result.append((str(path), stat.st_size, stat.st_mtime_ns))
    return result


def single_run(store):
    runs = sorted(path.parent.name for path in store.root.glob("run-*/run.json"))
    if len(runs) != 1:
        raise ValueError("Choose a run with --run; the workspace holds " + (", ".join(runs) or "no runs"))
    return runs[0]


PLUGINS = "plugins"   # a plugin package's plugins folder (crit_core.engine.FOLDER)


def package_capabilities(package, model_path, configuration):
    """What crit serve offers for a package's engine: Core's capabilities for its plugin selection and the model
    (crit_core.engine.capabilities), the package first checked to be a whole engine without running its code. Only
    plugin packages serve: Core's loader is the one way an engine runs. An answer is kept in the host's cache
    (KEPT_CAPABILITIES) under everything it was read from, so a later start of the same engine on the same files and
    crit skips the second of loading the model's tokenizer and vocabulary it takes; a refusal is never kept."""
    from crit_core import engine as core_engine
    from crit_plugins import PluginError
    kept = _kept_capabilities(package, model_path, configuration)
    if kept is not None and kept.is_file():
        try:
            found = json.loads(kept.read_text(encoding="utf-8"))
            if isinstance(found, list) and all(isinstance(item, str) for item in found):
                return found
        except (OSError, ValueError):
            pass
    try:
        core_engine.check_package(package, model_path, configuration)
        found = serving_capabilities(core_engine.capabilities(package, model_path, configuration))
    except PluginError as exc:
        raise ValueError(f"crit serve runs plugin packages only, which Core's loader assembles: {exc}") from None
    if kept is not None:
        try:
            kept.parent.mkdir(parents=True, exist_ok=True)
            part = kept.with_suffix(f".{uuid.uuid4().hex}.part")
            part.write_text(json.dumps(found), encoding="utf-8")
            part.replace(kept)
        except OSError:
            pass
    return found


KEPT_CAPABILITIES = "serve-capabilities"   # package_capabilities' answers, under crit_core.cache_home


def _kept_capabilities(package, model_path, configuration):
    """The cache file of package_capabilities' answer for this package, model and configuration: named by the files
    it reads (the package's and the model folder's paths, sizes, modification times and inodes) and the code that
    answers (crit_core's and crit_api's sources, crit_plugins' loader and manifests), so any change asks again. None
    when a file cannot be read."""
    import crit_api
    import crit_core
    import crit_plugins
    try:
        from crit_core import cache_home
        def files(root, pattern="*"):
            root = Path(root)
            found = sorted(root.rglob(pattern)) if root.is_dir() else [root]
            return [(str(path), info.st_size, info.st_mtime_ns, info.st_ino)
                    for path in found if path.is_file() for info in (path.stat(),)]
        plugins = Path(crit_plugins.__file__).parent
        identity = (2, files(package), files(model_path), json.dumps(configuration, sort_keys=True, default=str),
                    files(Path(crit_core.__file__).parent, "*.py"), files(Path(crit_api.__file__).parent, "*.py"),
                    files(plugins / "assemble.py"), files(plugins / "manifest.py"))
        name = hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()
        return cache_home(KEPT_CAPABILITIES) / f"{name}.json"
    except OSError:
        return None


def switched_line(model, seconds, start):
    """The line crit serve prints when a request loads another model's engine (a switch): how long the request waited
    for it, and where the seconds went (crit_api.host.start_report: closing the engine it replaced, freeing that
    model's weights, its model files and Core's load, crit_core.start.summary)."""
    from crit_core.start import summary
    parts = []
    for key, name in (("close_seconds", "closed the last engine"), ("free_seconds", "freed its model"),
                      ("model_files_seconds", "model files")):
        if (start or {}).get(key) is not None:
            parts.append(f"{name} {start[key]:.1f} s")
    core = (start or {}).get("core")
    if core:
        parts.append("engine " + summary(core))
    return f"crit serve: switched to {model} in {seconds:.1f} s" + (": " + ", ".join(parts) if parts else "")


class ServedEngine:
    """Verifies sealed candidates of one run, keeps the requested one loaded in the resident host and runs requests
    within its declared capacity. Switching candidates reuses compatible model allocations.

    With `attempt` (crit run eval), it serves only `candidate_id`, packaged but not yet sealed, for Eval under that
    benchmark attempt of the candidate, whose reservation settles after the server stops; `kv_tokens` then serves it
    at a lower context than the run's (Eval's lower-context gate), and `configuration` with these keys of its
    configuration replaced (an ablation's variant of its plugins, crit run ... ablate).

    Requests the engine cannot take yet wait in its queue: `max_queue` of them at most, each for `queue_timeout`
    seconds at most (None: no bound); past either a request raises Overloaded. `max_concurrency` (crit serve
    --max-concurrency) caps the requests the engine holds at once below what it takes on its own: the host loads the
    engine with it (limits.max_concurrent_requests), and Core's runtime applies it, as it orders the requests it holds
    by their priority.

    The server owns the machine's crit runtime while it runs, also while its engine is unloaded: no other crit process
    can load an engine. With `idle_unload` (crit serve --idle-unload) the engine unloads after that many seconds
    without a request, and the next request loads it again. With `one_process` (crit serve --one-process) each engine
    runs in a host process of its own, which ends when the engine is unloaded or replaced (ResidentRuntime).
    `plugin_cache` and `variables` go into the environment the engine's host starts with, which decides how the engine
    loads (residency.host_environment): crit run names the run's cache folder and its own variables there.
    """
    def __init__(self, workspace, run_id=None, candidate_id=None, project=ROOT, runtime_directory=None,
                 host_limit=None, device_limit=None, timeout=600, load_timeout=None, verify_model=False, attempt=None,
                 kv_tokens=None, max_queue=None, queue_timeout=None, idle_unload=None, max_concurrency=None,
                 configuration=None, one_process=False, plugin_cache=None, variables=None):
        # No workspace: a subclass that serves engines from elsewhere (crit_api.routed) verifies its own.
        self.store = RunStore(workspace, project) if workspace is not None else None
        self.run_id = run_id or single_run(self.store)
        self.requested_candidate = candidate_id
        if attempt is not None and candidate_id is None:
            raise ValueError("Measuring under an attempt needs its candidate")
        if kv_tokens is not None and attempt is None:
            raise ValueError("Only a measurement serves a candidate at another context")
        if configuration is not None and (attempt is None or not isinstance(configuration, dict)):
            raise ValueError("Only a measurement serves a candidate with other configuration values, given as an object")
        self.attempt, self.context_tokens, self.configuration = attempt, kv_tokens, configuration
        self.default = None
        self.timeout = number(timeout, "request timeout", .01, 86400)
        self.load_timeout = None if load_timeout is None else number(load_timeout, "load timeout", .01, 7 * 86400)
        self.verify_model = bool(verify_model)
        self.idle_unload = None if idle_unload is None else number(idle_unload, "idle unload", .01, 7 * 86400)
        self.max_concurrency = (None if max_concurrency is None
                                else number(max_concurrency, "max concurrency", 1, 1024, integer=True))
        self.ownership = RuntimeOwnership(runtime_directory)
        self.runtime = ResidentRuntime(self.ownership, host_limit, device_limit, one_process, plugin_cache, variables)
        self.lock = Admission(
            None if max_queue is None else number(max_queue, "queue size", 0, 1_000_000, integer=True),
            None if queue_timeout is None else number(queue_timeout, "queue timeout", 0, 86400))
        self.runtime.on_retire = self.lock.invalidate
        self._stopping = threading.Event()
        self.specs = {}
        self.listed = None
        self.closed = False
        self.loads = self.switches = 0  # completed engine loads, and those that replaced another candidate's engine
        self.switch_seconds = 0.0   # the seconds those switches took, from the request's load to the engine loaded
        self.last_switch = None     # the last switch: {"model", "seconds", "close_seconds", "free_seconds", ...}
        self.last_load = None

    def _verify(self, candidate_id, *, store=None, run_id=None):
        """The candidate's retained bytes, seal, chat interface, model file and settled attempts."""
        store, run_id = store or self.store, run_id or self.run_id
        view = store.get(run_id)
        if view["errors"]:
            raise ValueError("Retained project verification failed: " + str(view["errors"]))
        candidate = next((c for c in view["candidates"] if c["candidate_id"] == candidate_id), None)
        if candidate is None or (self.attempt is not None and candidate_id != self.requested_candidate):
            raise EngineError("Unknown candidate: " + str(candidate_id), 404)
        if self.attempt is not None and candidate["sealed"]:
            raise ValueError("A sealed candidate is not measured again; allocate a new candidate")
        if not candidate["artifacts"].get("package") or not (candidate["sealed"] or self.attempt is not None):
            raise ValueError("Serving requires a sealed candidate with a runnable package")
        root = Path(view["folder"])
        package = safe_path(root, candidate["artifacts"]["package"])
        manifest = read_json(package / "manifest.json")
        model_path = view["run"]["spec"]["model_path"]
        if not Path(model_path).exists():
            raise ValueError("Model file is unavailable at its recorded path: " + model_path)
        configuration = {**candidate["configuration"], **(self.configuration or {})}
        capabilities = package_capabilities(package, model_path, configuration)
        # External agents cannot be stopped from here. Their recorded attempts must have settled cleanup.
        for reservation, result in attempts(root, view["run"]):
            if (reservation["candidate_id"], reservation["attempt_id"]) == (candidate_id, self.attempt):
                continue  # the attempt this engine is measured under settles after it stops
            if not (result or {}).get("cleanup_settled"):
                raise ValueError("Settle the external agent/build attempt and its cleanup before serving")
        limits = view["run"]["spec"]["hardware_constraints"]
        if self.context_tokens is not None:
            if type(self.context_tokens) is not int or not 1 < self.context_tokens <= limits["kv_tokens"]:
                raise ValueError("A measurement serves at most the run's context of %d tokens" % limits["kv_tokens"])
            limits = dict(limits, kv_tokens=self.context_tokens)
        return dict(run_id=run_id, candidate_id=candidate_id, selector=candidate_id, package_sha256=digest(manifest),
                    package_path=str(package), model_path=model_path,
                    model_manifest=read_json(safe_path(root, "inputs.json"))["model_manifest"],
                    configuration=configuration, capabilities=capabilities, limits=limits,
                    label=candidate["label"], signature=package_signature(package), verify_model=self.verify_model)

    def serves(self, candidate):
        """Sealed candidates; under an attempt only its packaged candidate."""
        if self.attempt is not None:
            return candidate["candidate_id"] == self.requested_candidate and not candidate["sealed"]
        return candidate["sealed"]

    def candidates(self, refresh=False):
        """Served candidates of the run whose packages are plugin packages, which Core's loader runs (listed once,
        then on refresh)."""
        if self.listed is not None and not refresh:
            return self.listed
        with verification_scope():
            view = self.store.get(self.run_id)
        result = []
        for candidate in view["candidates"]:
            if self.serves(candidate) and candidate["artifacts"].get("package"):
                package = safe_path(Path(view["folder"]), candidate["artifacts"]["package"])
                if (package / PLUGINS).is_dir():
                    result.append({"candidate_id": candidate["candidate_id"], "label": candidate["label"]})
        self.listed = result
        return result

    def spec(self, candidate_id=None):
        candidate_id = candidate_id or self.default
        if candidate_id not in self.specs:
            with verification_scope():
                self.specs[candidate_id] = self.hosted(self._verify(candidate_id))
        return self.specs[candidate_id]

    def model_id(self, candidate_id=None):
        return self.run_id + "/" + (candidate_id or self.default)

    def resolve_model(self, model):
        """Legacy single-run names permit arbitrary client aliases for the default."""
        if model is None:
            return self.default
        candidate = model.removeprefix(self.run_id + "/")
        if candidate == model and not re.fullmatch(r"candidate-\d+", model):
            return self.default
        known = lambda refresh=False: candidate in {c["candidate_id"] for c in self.candidates(refresh)}
        if not known() and not known(refresh=True):
            raise EngineError("Unknown model " + model + "; GET /v1/models lists the served candidates", 404)
        return candidate

    @property
    def kv_tokens(self):
        return self.spec()["limits"]["kv_tokens"]

    @property
    def package_sha256(self):
        return self.spec()["package_sha256"]

    def selected(self):
        """The candidate served when none is requested: the run's selected candidate, or None."""
        return self.store.get(self.run_id)["state"]["selected_candidate_id"]

    def open(self, stop=None):
        """Verify the default candidate, take runtime ownership and load the engine."""
        with self.lock:
            if self.closed or self._stopping.is_set():
                raise ValueError("Engine is closed")
            self.default = self.requested_candidate or self.selected()
            if self.default is None:
                raise ValueError("The run has no selected candidate; choose one with --candidate")
            spec = self.spec()
            self.candidates(refresh=True)
            self.ownership.acquire()
            try:
                self._load_default(spec, stop)
            except BaseException:
                self._release()
                raise
            if self.idle_unload is not None:
                threading.Thread(target=self._unload_idle, name="crit-idle-unload", daemon=True).start()

    def reopen(self, kv_tokens=None, stop=None, configuration=None):
        """Serve the measured candidate at `kv_tokens` of context (None: the run's) with `configuration`'s keys over
        its own (None: its own) on the loaded runtime: the resident host closes the engine and builds it again at the
        new limits in the same process, keeping the model's mapped files and device weights (and whatever host-side
        weights the adapter keeps in the process)."""
        if self.attempt is None:
            raise ValueError("Only a measurement serves a candidate at another context")
        if configuration is not None and not isinstance(configuration, dict):
            raise ValueError("configuration replaces keys of the candidate's configuration: an object")
        with self.lock:
            if self.closed or self._stopping.is_set():
                raise ValueError("Engine is closed")
            self.context_tokens, self.configuration = kv_tokens, configuration
            self.specs.clear()
            # The engine closes first, also where the new spec is the one loaded (a reopen at the same context and
            # configuration, which the host would otherwise keep as it is): Core judges that close, last_close reads it
            if self.runtime.status().get("engine"):
                self._close_loaded(stop)
            self._load_default(self.spec(), stop)

    def _load_default(self, spec, stop):
        """Load the default candidate's engine, as open and reopen do: ValueError when it does not load."""
        bound = self.load_seconds(spec)
        result = self.runtime.call("load", {"spec": spec}, _CommandStop(stop or threading.Event(), self._stopping),
                                   bound, stall=LOAD_STALL_SECONDS)
        if result["status"] == "timed_out":
            raise ValueError(self.load_timed_out(bound))
        if result["status"] != "completed":
            raise ValueError(result["error"] or "Engine loading failed")
        self._loaded(self.default, result)

    def hosted(self, spec):
        """A verified candidate's spec as the host gets it with every command: its limits with crit serve's cap on the
        requests the engine holds at once (--max-concurrency, limits.max_concurrent_requests), which Core's runtime
        applies as the host loads the engine."""
        if self.max_concurrency is None:
            return spec
        return {**spec, "limits": {**spec["limits"], "max_concurrent_requests": self.max_concurrency}}

    def capacity(self, candidate_id=None):
        """The max_concurrent_requests clients see for `candidate_id` (default: the default candidate): 1 for a package
        without chat-concurrent-v1; the loaded engine's declared capacity, capped by max_concurrency, while it is the
        one loaded; None while a concurrent package's engine is not loaded (it declares its capacity as it loads), or
        before a default candidate is chosen. Core applies --max-concurrency, so the engine reports the capped value."""
        if candidate_id is None and self.default is None:
            return None
        spec = self.spec(candidate_id)
        if CONCURRENT_CAPABILITY not in spec["capabilities"]:
            return 1
        status = self.runtime.status()
        if not self.loaded(candidate_id, status):
            return None
        return int(status.get("max_concurrent_requests", 1))

    def load_seconds(self, spec):
        """Bound on loading a candidate: --load-timeout, else 600 s plus the model's bytes at 200 MB/s, which the
        engine's own load reads. With --verify-model the host first reads and hashes every model file (copying it
        for engines without chat-model-file-v1), so the bound assumes 50 MB/s. Loading grows with the checkpoint;
        a fixed bound fails large models on ordinary disks."""
        if self.load_timeout is not None:
            return self.load_timeout
        rate = VERIFY_BYTES_PER_SECOND if spec.get("verify_model") else LOAD_BYTES_PER_SECOND
        return 600 + sum(row["bytes"] for row in spec["model_manifest"]) / rate

    def load_timed_out(self, bound):
        """What a load that ran out of time says: its bound, where it comes from and what the load last reported."""
        work = self.runtime.last_work
        from .residency import work_line
        within = f"{bound:,.0f}" if bound >= 10 else f"{bound:g}"
        return (f"The engine did not load within {within} s (--load-timeout, else 600 s plus the model's bytes at "
                f"{LOAD_BYTES_PER_SECOND / 1e6:.0f} MB/s; a load whose plugins report their work goes on while it "
                f"advances)" + (f"; it last reported: {work_line(work)}" if work else "; it reported no work"))

    def _release(self):
        try:
            if self.ownership.failed_tree:
                self.ownership.failed_tree.close()
                self.ownership.failed_tree = None
            self.runtime.announce("closed")
            self.runtime.close()
            if self.runtime.one_process:
                self.runtime.forget_kept_files()
        except BaseException as exc:
            self.ownership.block("Engine cleanup failed: " + str(exc))
            raise
        self.ownership.release(settled=True)

    def host_pid(self):
        """The process the engine runs in, crit serve's resident host, once it has connected."""
        return self.runtime.host_pid()

    def status(self):
        if self.ownership.blocked:
            return {"state": "blocked", "error": self.ownership.blocked}
        return self.runtime.status()

    def ready(self, status=None):
        """Whether a request for the loaded engine runs without loading one: the host has an engine ready or
        generating and no switch, reload or retire is under way. After a retire it stays false until a request loads
        the engine again."""
        status = status if status is not None else self.status()
        return (status.get("state") in {"ready", "generating"} and bool(status.get("engine"))
                and not self.lock.loading() and not self._stopping.is_set())

    def telemetry(self, candidate_id=None, timeout=5.0):
        """The loaded engine's work so far (its telemetry(): Core's StepEngine.telemetry, the plugins' and Core's
        counters), asked of the host when the call comes (crit serve's /health), or None: no engine loaded for
        `candidate_id` (default: the default candidate), none reported, or the host not answering within `timeout`."""
        candidate_id = candidate_id or self.default
        status = self.runtime.status()
        if self.ownership.blocked or not self.loaded(candidate_id, status):
            return None
        spec = self.spec(candidate_id)
        request = record("telemetry_request", spec["run_id"], request_id=uuid.uuid4().hex,
                         candidate_id=spec["candidate_id"], package_sha256=spec["package_sha256"], created_at=now())
        try:
            result = self.runtime.call("telemetry", {"spec": spec, "request": request}, threading.Event(), timeout,
                                       request=request)
        except (ValueError, OSError):
            return None
        if result.get("status") != "completed":
            return None
        found = (result.get("response") or {}).get("engine_telemetry")
        return found if isinstance(found, dict) else None

    def warmed(self, candidate_id=None, seconds=WARMING_SECONDS, poll=.5):
        """Wait until the loaded engine has done what its load left for after it opened: its round captures and the
        warm requests after them (its telemetry's load.warming; residency.host_environment). A measurement calls it
        after every load, so its requests find the engine as a served engine's later requests do. True once it has;
        at once for an engine that left nothing, and for one that cannot say (three reports in a row that say
        nothing). False where it still captures after `seconds`."""
        until, silent = time.monotonic() + seconds, 0
        while True:
            found = self.telemetry(candidate_id)
            silent = 0 if isinstance(found, dict) else silent + 1
            if silent >= 3 or (not silent and not (found.get("load") or {}).get("warming")):
                return True
            if time.monotonic() > until:
                return False
            time.sleep(poll)

    def facts(self, candidate_id=None):
        """The loaded engine's facts for Eval (crit_core.serving.engine_facts) when `candidate_id` (default: the
        default candidate) is the one loaded, else None."""
        status = self.runtime.status()
        return status.get("engine_facts") if self.loaded(candidate_id, status) else None

    def last_close(self):
        """How the resident host's last engine close went (crit_api.host's close_outcome: "returned" True, False or
        None where it was not judged, and the report's "message"), or None before any close in this host. A reload
        or a model switch closes the engine first, and Core refuses the next load beside a close that did not
        return its memory, so a check reads it right after a reopen."""
        found = self.runtime.status().get("last_close")
        if not isinstance(found, dict):   # one engine, one process: a closed engine's host ended with it
            found = getattr(self.runtime, "last_exit", None)
        return dict(found) if isinstance(found, dict) else None

    def loaded(self, candidate_id=None, status=None):
        """Whether the host's engine is `candidate_id`'s (default: the default candidate's) package: the same run,
        candidate and package digest, which a catalog name resolves to."""
        engine = (status if status is not None else self.runtime.status()).get("engine") or {}
        spec = self.spec(candidate_id)
        return all(engine.get(k) == spec[k] for k in ("run_id", "candidate_id", "package_sha256"))

    def generate(self, messages, max_tokens, stop, on_text=None, candidate_id=None, response_format=None,
                 sampling=None, tool_options=None, on_tools=None, on_reasoning=None, on_started=None, logprobs=None,
                 decode=None, template_kwargs=None, fit_output=False, on_admitted=None, priority=0, request_id=None,
                 timeout=None, continue_final_message=False, prompt=None, echo=False, thinking_tokens=None,
                 prompt_cache=None, prediction=None, chat_template=None):
        """Run one request. `on_text(text)` receives each piece of accepted text as the adapter streams it.
        `response_format` (from crit_api.server.response_format or structured_outputs) goes into the request record
        for adapters that declare chat-constraints-v1, and also chat-constraints-grammar-v1 for type grammar.
        Sampling and tool options are capability-gated request overrides; logprobs n asks a chat-logprobs-v1 adapter
        for every token's log-probability with n alternatives; decode "plain" asks a chat-plain-v1 adapter to decode
        one token per target pass; prompt_cache False asks a chat-prompt-cache-v1 adapter to prefill every prompt
        token, whatever its prompt cache holds; template_kwargs set the chat-template variables a chat-template-kwargs-v1 adapter
        declares; chat_template (a Jinja source) asks a chat-request-template-v1 adapter to render the prompt with it
        in place of the model's own; fit_output asks a chat-fit-output-v1 adapter to cut max_tokens to the room the prompt leaves in the
        context, and the telemetry then carries the cap it applied as max_output_tokens; continue_final_message asks
        a chat-continue-v1 adapter to continue the final assistant message, its reply only what follows it;
        thinking_tokens asks a chat-thinking-budget-v1 adapter to end the reply's reasoning after that many tokens.
        `prediction` (text: the reply the client predicts) goes to a chat-prediction-v1 adapter, which may draft from
        it and verifies every draft; another adapter never sees it. Either way the telemetry carries
        prediction_drafted and prediction_accepted (0 where nothing was drafted from it).
        `prompt`, {"text"} or {"ids"} in place of messages (None), asks a completion-v1 adapter to continue a raw
        prompt without the chat template; with `echo` the reply also returns the prompt, and with logprobs its rows
        (from a chat-score-v1 adapter's score path).
        `priority` orders the request among those waiting, lower first: in the engine's runtime (Core's scheduler,
        which the request record carries it to) and, while the engine holds all it takes, in crit serve's queue by the
        same rule (Admission.admit). `timeout`
        (seconds) bounds this request in place of the server's timeout, which caps it.
        `on_started(deadline)` receives the command's absolute monotonic deadline
        after dispatch, so response delivery can honor the same execution budget.
        `on_admitted()` runs once the request leaves the queue, before the engine loads or sees it. `request_id` (crit
        serve's id of the HTTP request; default a new one) is the request record's id, which names its records when it
        fails.

        Returns (status, assistant, telemetry): status is "completed", "cancelled" or "timed_out"; a cancelled
        or timed-out request has no reply or telemetry. Assistant is text, or {content, tool_calls, reasoning,
        logprobs (OpenAI's logprobs content, an echoed prompt's first), prompt (the echoed prompt)} with the parts the
        reply has. Raises EngineError when the engine fails.
        """
        image_input = any(isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
                          for m in messages or ())
        # The HTTP body's bound, in bytes: a character count would refuse a prompt that fits the model's context.
        sent = messages if prompt is None else prompt
        if len(json.dumps(sent, ensure_ascii=False).encode("utf-8")) > MAX_CONVERSATION:
            raise EngineError(("Conversation" if prompt is None else "Prompt") + " exceeds 8 MiB", 400)
        # A disconnected waiter must leave promptly without taking ownership of
        # the active turn or eventually loading/switching an engine for dead work.
        candidate_id = candidate_id or self.default
        needs_load = self._admit(candidate_id, stop, priority)
        if needs_load is None:
            return "cancelled", None, None
        try:
            if on_admitted:
                on_admitted()
            if stop.is_set():
                return "cancelled", None, None
            self._check_running()
            spec = self.spec(candidate_id)
            capabilities, limits = spec["capabilities"], spec["limits"]
            if not 1 <= max_tokens < limits["kv_tokens"]:
                raise EngineError("max_tokens must be between 1 and %d" % (limits["kv_tokens"] - 1), 400)
            # Each option the request uses needs the capability that declares it.
            for used, capability in ((image_input, IMAGES_CAPABILITY), (response_format is not None, CONSTRAINTS_CAPABILITY),
                                     ((response_format or {}).get("type") == "grammar", GRAMMAR_CAPABILITY),
                                     (decode is not None, PLAIN_CAPABILITY), (fit_output, FIT_OUTPUT_CAPABILITY),
                                     (prompt_cache is not None, PROMPT_CACHE_CAPABILITY),
                                     (continue_final_message, CONTINUE_CAPABILITY),
                                     (thinking_tokens is not None, THINKING_BUDGET_CAPABILITY),
                                     (prompt is not None, COMPLETION_CAPABILITY),
                                     (chat_template is not None, REQUEST_TEMPLATE_CAPABILITY),
                                     (echo and logprobs is not None, SCORE_CAPABILITY)):
                if used and capability not in capabilities:
                    raise EngineError("This engine package does not declare " + capability, 400)
            if decode not in (None, "plain"):
                raise EngineError("This engine package does not declare " + PLAIN_CAPABILITY, 400)
            if thinking_tokens is not None and (type(thinking_tokens) is not int or thinking_tokens < 1):
                raise EngineError("thinking_tokens must be a positive integer", 400)
            if timeout is not None and (type(timeout) not in (int, float) or not 0 < timeout < float("inf")):
                raise EngineError("timeout must be a positive number of seconds", 400)
            timeout = self.timeout if timeout is None else min(timeout, self.timeout)
            extra = {} if response_format is None else {"response_format": response_format}
            if decode is not None:
                extra["decode"] = decode
            if prompt_cache is not None:
                extra["prompt_cache"] = bool(prompt_cache)
            if continue_final_message:
                extra["continue_final_message"] = True
            if chat_template is not None:
                extra["chat_template"] = chat_template
            if prediction and PREDICTION_CAPABILITY in capabilities:
                extra["prediction"] = prediction
            try:
                applied = sampling_options(sampling or {}, spec["capabilities"])
                extra.update(validate_tool_options(tool_options or {}, spec["capabilities"]))
                if logprobs is not None:
                    extra["logprobs"] = logprob_options({"logprobs": True, "top_logprobs": logprobs},
                                                        spec["capabilities"])
                if template_kwargs:
                    extra["template_kwargs"] = template_options({"chat_template_kwargs": template_kwargs},
                                                                spec["capabilities"])
            except RequestError as exc:
                raise EngineError(str(exc), 400) from exc
            if applied:
                extra["sampling"] = applied
            if stop.is_set():
                return "cancelled", None, None
            self._check_stopping()
            if needs_load:
                loaded = self._load(spec, candidate_id, stop)
                if loaded is not None:
                    return loaded, None, None
            text = {"messages": messages} if prompt is None else {"prompt": prompt, **({"echo": True} if echo else {})}
            request = record("chat_request", spec["run_id"], chat_id="chat-" + uuid.uuid4().hex,
                request_id=request_id or uuid.uuid4().hex,
                candidate_id=spec["candidate_id"], package_sha256=spec["package_sha256"], created_at=now(),
                model_path=spec["model_path"], package_path=spec["package_path"],
                model_manifest=spec["model_manifest"], configuration=spec["configuration"], **text,
                **({"priority": priority} if priority else {}),
                limits={"max_output_tokens": max_tokens, "kv_tokens": limits["kv_tokens"], "timeout_seconds": timeout,
                        **{k: v for k, v in limits.items() if k.endswith("headroom_bytes")},
                        **({"fit_output": True} if fit_output else {}),
                        **({"thinking_tokens": thinking_tokens} if thinking_tokens is not None else {})}, **extra)
            streams = STREAM_CAPABILITY in capabilities
            status, replied = self._command("generate", spec, request, stop, timeout, reply,
                                            progress=on_text if streams and on_text else None,
                                            progress_tools=on_tools if TOOL_STREAM_CAPABILITY in capabilities else None,
                                            progress_reasoning=on_reasoning if streams else None, on_started=on_started)
            if status != "completed":
                return status, None, None
            assistant, measured = replied
            if prediction is not None:   # a hint the engine left unread counts no drafts
                measured = {"prediction_drafted": 0, "prediction_accepted": 0, **measured}
            return "completed", assistant, measured
        finally:
            self.lock.release()

    def _admit(self, candidate_id, stop, priority=0):
        """Wait in the queue (Admission.admit), lower priority values first: whether the request must load, None when
        its client cancelled; EngineError 503 when the engine stops meanwhile."""
        try:
            needs_load = self.lock.admit(candidate_id, _CommandStop(stop, self._stopping), priority)
        except Refused as exc:
            raise Overloaded(str(exc)) from None
        if needs_load is None:
            self._check_stopping()
        return needs_load

    def _check_stopping(self):
        if self._stopping.is_set():
            raise EngineError("Engine is stopping", 503)

    def _check_running(self):
        """EngineError 503 while the engine stops or its runtime's cleanup is unresolved."""
        self._check_stopping()
        if self.ownership.blocked:
            raise EngineError("Runtime cleanup is unresolved: " + self.ownership.blocked, 503)

    def _command(self, command, spec, request, stop, timeout, parse, **options):
        """Run a generate or score request on the host: ("completed", parse(response, request)), or (status, None) for
        a request cancelled or timed out. A failure keeps the request's records (_keep), retires the host process and
        raises EngineError; a request the host refused before running raises its RequestRejected."""
        try:
            result = self.runtime.call(command, {"spec": spec, "request": request}, _CommandStop(stop, self._stopping),
                                       timeout, request=request, **options)
        except BaseException as exc:
            # Once the supervisor unwinds, no observer remains to forward
            # cancellation. Retire even for consumer failures/interrupts,
            # while the request lock still excludes another command.
            self._keep(request)
            self._retire(exc)
            if isinstance(exc, (ValueError, OSError)):
                if self._stopping.is_set():
                    raise EngineError("Engine is stopping", 503) from exc
                raise EngineError("Engine host failed: " + str(exc)) from exc
            raise
        if result["status"] in {"cancelled", "timed_out"}:
            # Settled cooperative cancellation keeps the weights resident.
            self._check_stopping()
            if result.get("consumer_error") is not None:
                raise result["consumer_error"]   # a client gone mid-write: its turn is cancelled, the host kept
            return result["status"], None
        if result["status"] == "rejected":
            raise rejected(result)  # refused before running: the host settled and keeps the engine
        if result["status"] != "completed":
            self._keep(request)
            self._retire(result["error"])
            raise EngineError(result["error"] or "Engine failed the request")
        try:
            parsed = parse(result["response"], request)
            self._check_sealed(spec)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            self._keep(request, result["response"])
            self._retire(exc)
            raise EngineError("Engine returned an invalid response: " + str(exc)) from exc
        return "completed", parsed

    def _load(self, spec, candidate_id, stop):
        """Load the candidate's engine on the host: None once loaded, else "cancelled" or "timed_out"."""
        began = clock.now()
        try:
            loaded = self.runtime.call("load", {"spec": spec}, _CommandStop(stop, self._stopping),
                                       self.load_seconds(spec), stall=LOAD_STALL_SECONDS)
            if loaded["status"] in {"cancelled", "timed_out"}:
                self.lock.invalidate()
                self._check_stopping()
                return loaded["status"]
            if loaded["status"] != "completed":
                raise EngineError(loaded.get("error") or "Engine loading failed")
            self._loaded(candidate_id, loaded, clock.now() - began)
        except BaseException as exc:
            if not self._stopping.is_set():
                self._retire(exc)
            raise
        return None

    def _loaded(self, candidate_id, loaded, seconds=None):
        """A completed load: counted for GET /metrics, then admission hands the engine as many of the candidate's
        requests at once as it holds (its max_concurrent_requests, crit serve's cap applied by Core). A load that
        replaced another candidate's engine (a switch) prints where its `seconds` went, and /metrics and /health
        carry it (last_switch)."""
        if self.last_load not in (None, candidate_id):
            self.switches += 1
            if seconds is not None:
                start = self.runtime.status().get("start") or {}
                model = self.model_id(candidate_id)
                self.switch_seconds += seconds
                self.last_switch = {"model": model, "from": self.model_id(self.last_load), "seconds": round(seconds, 3),
                                    **{key: start.get(key) for key in ("close_seconds", "free_seconds",
                                                                         "model_files_seconds", "engine_seconds")}}
                print(switched_line(model, seconds, start), file=sys.stderr, flush=True)
        self.loads += 1
        self.last_load = candidate_id
        self.lock.configure(candidate_id, int(loaded.get("max_concurrent_requests", 1)))

    def load(self, stop, candidate_id=None):
        """Load the candidate's engine (default: the default candidate's) without generating, as a request would:
        "completed" once it is loaded, else "cancelled" or "timed_out"."""
        candidate_id = candidate_id or self.default
        needs_load = self._admit(candidate_id, stop)
        if needs_load is None:
            return "cancelled"
        try:
            self._check_running()
            loaded = self._load(self.spec(candidate_id), candidate_id, stop) if needs_load else None
            return loaded or "completed"
        finally:
            self.lock.release()

    def unload(self, candidate_id=None, idle=None):
        """Release the loaded engine's weights once the requests it runs drain, while later requests wait: the resident
        host closes the engine and frees the model's pool, as at shutdown, but keeps its process and the runtime's
        ownership, and the next request loads the engine again as a switch does. With `candidate_id`, only when its
        engine is the one loaded; with `idle` seconds (--idle-unload), only when no request has used the engine for
        that long and none is waiting. Returns whether an engine was unloaded."""
        if idle is None:
            self.lock.acquire()
        elif not self.lock.acquire(blocking=False):
            return False
        try:
            if self.closed:
                raise EngineError("Engine is stopping", 503)
            self._check_running()
            status = self.runtime.status()
            if (not status.get("engine") or (candidate_id is not None and not self.loaded(candidate_id, status))
                    or (idle is not None and time.monotonic() - self.lock.used < idle)):
                return False
            try:
                result = self.runtime.call("unload", {}, _CommandStop(threading.Event(), self._stopping), self.timeout)
            except BaseException as exc:
                self._retire(exc)  # retiring the host process releases the weights too
                if not isinstance(exc, (ValueError, OSError)):
                    raise
            else:
                if result["status"] != "completed":
                    self._retire(result["error"])
            if self.ownership.blocked:
                raise EngineError("Runtime cleanup is unresolved: " + self.ownership.blocked, 503)
            self.lock.invalidate()
            return True
        finally:
            self.lock.release()

    def _unload_idle(self):
        """--idle-unload: unload the engine once no request has used it for idle_unload seconds."""
        while not self._stopping.wait(min(1, self.idle_unload)):
            if time.monotonic() - self.lock.used >= self.idle_unload and self.runtime.status().get("engine"):
                try:
                    self.unload(idle=self.idle_unload)
                except EngineError:
                    pass  # the next request reports the runtime's state

    def close_engine(self):
        """Close the loaded engine as a reload closes it first (the resident host's close: the model's pool, its
        mapped files and device weights, stays for the next load), and return how the close went (last_close), or
        None where no engine was loaded. The next request or reopen loads the engine again."""
        with self.lock:
            if self.closed:
                raise EngineError("Engine is stopping", 503)
            self._check_running()
            if not self.runtime.status().get("engine"):
                return None
            self._close_loaded()
            self.lock.invalidate()
        return self.last_close()

    def _close_loaded(self, stop=None):
        """The resident host's close of the loaded engine (its model's pool stays); a host that fails it retires."""
        try:
            result = self.runtime.call("close", {}, _CommandStop(stop or threading.Event(), self._stopping),
                                       self.timeout)
        except BaseException as exc:
            self._retire(exc)
            if not isinstance(exc, (ValueError, OSError)):
                raise
        else:
            if result["status"] != "completed":
                self._retire(result["error"])

    def unloads_at(self):
        """With idle_unload, the time (seconds since the epoch) the loaded engine unloads unless a request uses it;
        else None."""
        if self.idle_unload is None:
            return None
        return time.time() + max(0, self.lock.used + self.idle_unload - time.monotonic())

    def score(self, prompt_ids, continuation_ids, top_logprobs, stop, candidate_id=None, prompt_rows=True,
              request_id=None, on_started=None, packed=False, decode_via_prompt=False, prefill_continuation=False):
        """Score fixed text through the engine's serving paths (chat-score-v1): every prompt position from its
        prefill (none with prompt_rows false) and every continuation token from its decode, forced to the
        continuation, each with the token's log-probability and top_logprobs ranked alternatives. Returns (status,
        scored, telemetry) as generate() does, scored {"prompt": rows, "continuation": rows} with rows
        [token, logprob, [[token, logprob], ...]], or with `packed` PackedScores; `request_id` is the request record's
        id and `on_started(deadline)` runs once the command goes to the engine, as for generate(). The request offers
        the engine the packed format, so a ResidentChat's rows cross the host's channel as arrays. decode_via_prompt
        (a debug option the request record carries only when set) asks the engine to decode the continuation through
        its model's prompt arithmetic, which an engine whose model plugin does not refuses; prefill_continuation (one
        too) takes the continuation rows from one prefill chunked as that decode runs, on an engine that says
        prefill_continuation."""
        candidate_id = candidate_id or self.default
        needs_load = self._admit(candidate_id, stop)
        if needs_load is None:
            return "cancelled", None, None
        try:
            if stop.is_set():
                return "cancelled", None, None
            self._check_running()
            spec = self.spec(candidate_id)
            if SCORE_CAPABILITY not in spec["capabilities"]:
                raise EngineError("This engine package does not declare " + SCORE_CAPABILITY, 400)
            limits = spec["limits"]
            if len(prompt_ids) < 1 or len(prompt_ids) + len(continuation_ids) > limits["kv_tokens"]:
                raise EngineError("prompt_ids and continuation_ids must hold 1 to %d tokens" % limits["kv_tokens"], 400)
            if needs_load:
                loaded = self._load(spec, candidate_id, stop)
                if loaded is not None:
                    return loaded, None, None
            request = record("score_request", spec["run_id"], request_id=request_id or uuid.uuid4().hex,
                             candidate_id=spec["candidate_id"], package_sha256=spec["package_sha256"], created_at=now(),
                             prompt_ids=list(prompt_ids), continuation_ids=list(continuation_ids),
                             top_logprobs=top_logprobs, prompt_rows=bool(prompt_rows), format="packed",
                             limits={"kv_tokens": limits["kv_tokens"], "timeout_seconds": self.timeout},
                             **({"decode_via_prompt": True} if decode_via_prompt else {}),
                             **({"prefill_continuation": True} if prefill_continuation else {}))
            status, scored = self._command("score", spec, request, stop, self.timeout,
                                           lambda response, request: score_reply(response, request, packed),
                                           on_started=on_started)
            if status != "completed":
                return status, None, None
            return "completed", {"prompt": scored["prompt"], "continuation": scored["continuation"]}, scored["telemetry"]
        finally:
            self.lock.release()

    def tokenize(self, operation, fields, stop, candidate_id=None):
        """Run a tokenize request (chat-tokenize-v1) on the candidate's engine: "tokenize" a text ({"prompt",
        "add_special_tokens"}), "render" a conversation as a reply would prefill it ({"messages"}, the tool options
        and any "template_kwargs", "chat_template" and "continue_final_message") or "detokenize" ids ({"tokens"}). While the
        candidate's engine is loaded it runs at once, beside any generation and outside admission; otherwise it is
        admitted and loads the engine as a reply would (a full queue refuses it as one, Overloaded), and `stop` (the
        client's disconnect) cancels that wait and load as a reply's, a 499. Returns TOKENIZED[operation]:
        {"tokens"}, {"prompt", "tokens"} or {"prompt"}."""
        candidate_id = candidate_id or self.default
        self._check_stopping()
        spec = self.spec(candidate_id)
        if TOKENIZE_CAPABILITY not in spec["capabilities"]:
            raise EngineError("This engine package does not declare " + TOKENIZE_CAPABILITY, 404)
        request = record("tokenize_request", spec["run_id"], request_id=uuid.uuid4().hex,
                         candidate_id=spec["candidate_id"], package_sha256=spec["package_sha256"], created_at=now(),
                         operation=operation, **fields)
        if not self.ownership.blocked and self.loaded(candidate_id):
            found = self._tokenize(spec, request)
            if found is not None:
                return found
        # Not loaded, or switched away meanwhile: admitted and loaded as for a reply, never for a client that left; a
        # full queue refuses it as a reply (Overloaded).
        needs_load = self._admit(candidate_id, stop)
        if needs_load is None:
            raise EngineError("Request cancelled", 499)
        try:
            if stop.is_set():
                raise EngineError("Request cancelled", 499)
            self._check_running()
            loaded = self._load(spec, candidate_id, stop) if needs_load else None
            if loaded == "timed_out":
                raise EngineError("The engine did not load within its load timeout", 504)
            if loaded is not None:
                raise EngineError("Request cancelled", 499)
            found = self._tokenize(spec, request)
            if found is None:
                raise EngineError("The resident host has not loaded the request's engine")
            return found
        finally:
            self.lock.release()

    def _tokenize(self, spec, request):
        """The host's checked answer to a tokenize request, or None when it has not loaded the candidate's engine. A
        tokenize leaves the engine loaded whatever its outcome; the client's disconnect does not cancel it."""
        try:
            result = self.runtime.call("tokenize", {"spec": spec, "request": request}, threading.Event(),
                                       self.timeout, request=request)
        except (ValueError, OSError) as exc:
            raise EngineError("Engine host failed: " + str(exc)) from exc
        if result["status"] == "rejected":
            if result["rejection"]["reason"] == "unloaded":   # crit_api.host.Unloaded
                return None
            raise rejected(result)
        if result["status"] == "timed_out":
            raise EngineError("The engine did not finish within the request timeout", 504)
        if result["status"] != "completed":
            raise EngineError(result["error"] or "Engine failed the request")
        try:
            return tokenize_reply(result["response"], request)
        except (ValueError, KeyError, TypeError) as exc:
            raise EngineError("Engine returned an invalid response: " + str(exc)) from exc

    def _check_sealed(self, spec):
        """The package must still be the sealed one after the engine ran. Unchanged file metadata skips rehashing;
        any change verifies the candidate's retained bytes again."""
        if package_signature(spec["package_path"]) == spec["signature"]:
            return
        selector = spec["selector"]
        self.specs.pop(selector, None)
        if self.spec(selector)["package_sha256"] != spec["package_sha256"]:
            raise ValueError("Engine artifacts changed during the request")

    def _keep(self, request, response=None):
        """A failed request's records stay in the runtime directory for diagnosis."""
        try:
            folder = self.runtime.root / "requests" / request["request_id"]
            write_json(folder / "request.json", request, immutable=True, max_bytes=MAX_CHAT_RECORD)
            if response is not None:
                write_json(folder / "response.json", response, immutable=True, max_bytes=response_bytes(request))
        except (OSError, ValueError, TypeError):
            pass  # diagnostics never mask the failure

    def _retire(self, error):
        """A failed request retires the host process; the next request loads the engine again."""
        self.runtime.announce(f"retired after an error, its weights released: {error}")
        try:
            self.runtime.close()
        except BaseException as exc:  # noqa: BLE001 - a failed cleanup blocks the host, saying why
            self.ownership.block("Engine cleanup failed after an error (%s): %s" % (error, exc))

    def close(self):
        # Publish before waiting for the request lock: its owner must be able to
        # cancel and settle, and queued requests must not dispatch behind it.
        self._stopping.set()
        with self.lock:
            if self.closed:
                return
            if self.ownership.token:
                try:
                    if self.runtime.tree and not self.ownership.blocked:
                        try:
                            # The engine closes as an unload closes it (its plugins, its device leases), within the
                            # same bound: a large engine's close (a mixture of experts' host tier, tens of gigabytes
                            # of pinned memory) takes longer than a few seconds, and an unload cut short retires
                            # the host instead of closing it.
                            self.runtime.call("unload", {}, threading.Event(), min(self.timeout, SHUTDOWN_UNLOAD_SECONDS))
                        except (ValueError, OSError):
                            pass  # Retiring the whole process below also proves release.
                finally:
                    self._release()
            # A failed release leaves shutdown requested and ownership blocked,
            # but allows a later close to retry physical retirement.
            self.closed = True
