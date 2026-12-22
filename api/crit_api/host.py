"""Resident host with bounded request isolation and exclusive model lifecycle work."""
import time

BEGAN = time.monotonic()   # the host's start, before its imports: a load's start counts the process's seconds from here

import json   # noqa: E402 - after the clock
from pathlib import Path   # noqa: E402
import os   # noqa: E402
import sys   # noqa: E402
import threading   # noqa: E402
import traceback   # noqa: E402

if __package__ in {None, ""}:
    # Launched by path: make crit_api and, in a checkout, crit, crit_core, crit_kernels and the crit Eval checkout
    # beside it importable (crit Eval gives Core the GGUF config rules a lone GGUF's model text needs; crit_kernels
    # the exactness levels a configuration asks and the kernels its plugins build).
    root = Path(__file__).resolve().parents[2]
    for folder in (Path(__file__).resolve().parents[1], root / "cli", root / "inference" / "core" / "python", root / "kernels",
                   root.parent / "crit-eval"):
        if any((folder / name).is_dir() for name in ("crit_api", "crit", "crit_core", "crit_kernels", "crit_eval")):
            sys.path.insert(0, str(folder))
from crit.records import MAX_JSON_BYTES, digest, read_json
from crit_api import channel
from crit_api.logprobs import RESPONDING, response_bytes
from crit_api.models import ModelContext, ModelPool
from crit_api.stream import StreamWriter
from crit_api.options import MAX_CHAT_RECORD
from crit_core import engine as core_engine
from crit_core.engine import full_speed
from crit_core.serving import (CONCURRENT_CAPABILITY, CONFIG_CAPABILITY, LOGPROBS_CAPABILITY, SCORE_CAPABILITY, STREAM_CAPABILITY,
                               STRICT_TOOLS_CAPABILITY, TOKENIZE_CAPABILITY, TOOL_CHOICE_CAPABILITY,
                               TOOL_STREAM_CAPABILITY, TOOLS_CAPABILITY, RequestRejected, engine_facts)


def close_outcome(report, number=None):
    """An engine close's report in brief for crit serve's status ("last_close"): {"returned": True, False or None
    (not judged), "judged", "message", "close": the host's close count at it}; None for an engine that reports none
    (one not built by Core's loader)."""
    if not isinstance(report, dict):
        return None
    return {"returned": report.get("returned"), "judged": bool(report.get("judged")),
            "message": str(report.get("message") or "")[:4000], "close": number}


def start_report(process, files, engine_seconds, engine, model_reused, close_seconds=None, free_seconds=None):
    """A load's start as crit serve reports it: its seconds (the host process's own start where this was its first
    load, its model files read and its engine's load), and Core's account of the engine's load (crit_core.start:
    phases, plugins, what it built, cold), read from the engine's telemetry (load.start); None where it has none.
    A load that replaced an engine also says what making room took, outside its seconds: close_seconds, closing the
    engine it replaced, and free_seconds, freeing the other model's weights (a model switch); None where it did
    neither."""
    core = None
    try:
        report = getattr(engine, "telemetry", None)
        found = report() if callable(report) else None
        core = ((found or {}).get("load") or {}).get("start")
        core = json.loads(json.dumps(core)) if isinstance(core, dict) else None
    except Exception:  # noqa: BLE001 - a report never fails the load
        traceback.print_exc(file=sys.stderr)
    seconds = (process or 0.0) + files + engine_seconds
    return {"seconds": round(seconds, 3), "process_seconds": None if process is None else round(process, 3),
            "model_files_seconds": round(files, 3), "engine_seconds": round(engine_seconds, 3),
            "model_reused": bool(model_reused), "cold": bool((core or {}).get("cold")), "core": core,
            "close_seconds": None if close_seconds is None else round(close_seconds, 3),
            "free_seconds": None if free_seconds is None else round(free_seconds, 3)}


def effective_configuration_problem(engine, configuration):
    """chat-config-v1: the engine reports the configuration it actually applied.
    Every frozen configuration key must be present with an equal value."""
    report = getattr(engine, "effective_configuration", None)
    if not callable(report):
        return CONFIG_CAPABILITY + " requires effective_configuration()"
    effective = report()
    if not isinstance(effective, dict):
        return "effective_configuration() must return a dictionary"
    ignored = sorted(k for k in configuration if k not in effective)
    changed = sorted(k for k in configuration if k in effective and effective[k] != configuration[k])
    if ignored or changed:
        return ("Engine did not apply its frozen configuration (ignored: %s; changed: %s)"
                % (", ".join(ignored) or "none", ", ".join(changed) or "none"))
    return None


def device_free_bytes():
    """The device memory this process can still allocate on its current CUDA device (cudaMemGetInfo, through torch
    when an engine in this host initialized it), or None. Under the Windows display driver (native Windows, WSL)
    nvidia-smi counts only memory already resident, so allocations an engine holds but has not touched read as free
    there; the process's own figure is what it can still allocate."""
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_initialized():
            return None
        return int(torch.cuda.mem_get_info()[0])
    except Exception:  # noqa: BLE001 - a memory reading never fails the host
        return None


class Cancelled(Exception):
    pass


class Unloaded(RequestRejected):
    """A tokenize request for an engine the host has not loaded (or is loading, closing or quarantined): crit serve
    then admits it and loads the candidate as for a reply."""
    reason = "unloaded"


class Cancellation:
    """Set when crit serve cancels the command."""
    def __init__(self, event=None):
        self.event = event or threading.Event()

    def is_set(self):
        return self.event.is_set()

    def check(self):
        if self.is_set():
            raise Cancelled("Stopped")


class Host:
    def __init__(self, root, host_limit, device_limit, send):
        self.root, self.send = root, send
        self.pool = ModelPool(root / "models", host_limit, device_limit)
        self.pools = {}
        self.host_limit, self.device_limit = self.pool.host_limit, self.pool.device_limit
        self.engine = self.context = self.identity = None
        self.facts = None  # the loaded engine's facts for Eval (crit_core.serving.engine_facts)
        self.limits = None  # the loaded engine's limits: the same candidate at other limits is built again
        self.configuration = None  # and its configuration: another one (an ablation's variant) is built again too
        self.blocked = False
        self.loads = 0
        self.capacity = 1
        self.concurrent = False
        self.active = 0
        self.requests = set()
        self.state_lock = threading.RLock()
        self.texts = 0  # tokenize requests running on the engine (chat-tokenize-v1)
        self.settled = threading.Condition(self.state_lock)
        # The last engine close's outcome (crit_plugins.lifetime's report, in brief: returned, judged, message): crit
        # serve's status carries it, so a reload, a model switch or a check reads whether the closed engine gave its
        # memory back. Core refuses the next load in this process beside a close that did not.
        self.last_close = None
        self.closes = 0   # engine closes so far: last_close's "close", by which a reader tells a new one
        # The last load's start (start_report): crit serve's status carries it, its log line and crit run serve
        # --check read it.
        self.start = None
    def telemetry(self, request):
        """A telemetry request (crit serve's /health), on its own thread beside any generation: the loaded engine's work
        so far (its telemetry(): Core's StepEngine.telemetry, the plugins' and Core's counters) as JSON values, None
        when it reports none or its report fails (logged: a report never fails the host or a request). Unloaded
        unless the host has loaded the request's engine; closing the engine waits for a running one."""
        with self.state_lock:
            if self.blocked or self.identity != {k: request[k] for k in ("run_id", "candidate_id", "package_sha256")}:
                raise Unloaded("The resident host has not loaded the request's engine")
            engine = self.engine
            self.texts += 1
        found = None
        try:
            report = getattr(engine, "telemetry", None)
            if callable(report):
                value = report()
                found = json.loads(json.dumps(value)) if isinstance(value, dict) else None
        except Exception:  # noqa: BLE001 - a plugin's report fails alone
            traceback.print_exc(file=sys.stderr)
            found = None
        finally:
            with self.state_lock:
                self.texts -= 1
                self.settled.notify_all()
        return {"schema_version": 1, "record_kind": "telemetry_response",
                **{k: request[k] for k in ("request_id", "candidate_id", "package_sha256")}, "engine_telemetry": found}

    def status(self, state, **extra):
        free = device_free_bytes() if state == "ready" else None
        with self.state_lock:
            if self.active and state in {"ready", "draining"}:
                state = "generating"
            self.send({"kind": "status", "status": {"schema_version": 1, "state": state,
                "engine": self.identity, "model_id": self.pool.model_id, "model_generation": self.pool.generation,
                "host_bytes": sum(p.host_bytes for p in self.pools.values()),
                "device_bytes": sum(p.device_bytes for p in self.pools.values()),
                "engine_loads": self.loads, "active_requests": self.active,
                **({"last_close": self.last_close} if self.last_close is not None else {}),
                **({"start": self.start} if self.start is not None else {}),
                "max_concurrent_requests": self.capacity, "engine_facts": self.facts,
                **({"device_free_bytes": free} if free is not None else {}), **extra}})

    def detach(self):
        if self.engine is not None:
            self.status("draining")
            with self.state_lock:
                self.identity = None  # no tokenize starts on the engine being closed; running ones finish first
                while self.texts:
                    self.settled.wait()
            self.closes += 1
            try:
                self.last_close = close_outcome(self.engine.close(), self.closes)
                self.context.close()
            except BaseException as exc:
                report = getattr(exc, "report", None)   # a close that did not return its memory, raised
                if isinstance(report, dict):
                    self.last_close = close_outcome(report, self.closes)
                self.blocked = True
                raise
            self.engine = self.context = self.identity = self.facts = self.limits = self.configuration = None

    def attach(self, spec):
        if self.blocked:
            raise ValueError("Resident host is quarantined")
        identity = {k: spec[k] for k in ("run_id", "candidate_id", "package_sha256")}
        if (identity == self.identity and spec.get("limits", {}) == self.limits
                and spec.get("configuration") == self.configuration):
            self.pool.verify_sources()
            return
        # Another candidate, or the same one at other limits (a measurement's lower context) or with another
        # configuration (an ablation's variant): the engine is closed and built again; the model's pool, its mapped
        # files and device weights, stays.
        closing = self.engine is not None
        made_room = time.monotonic()
        self.detach()
        closed = time.monotonic()
        close_seconds = closed - made_room if closing else None
        # The process's own start counts toward its first load only: a later load in this host starts with it running.
        process = closed - BEGAN if self.loads == 0 and self.closes == 0 else None
        model_id = digest(spec['model_manifest'])
        free_seconds = None
        if self.pool.model_id is not None and self.pool.model_id != model_id:
            # One model at a time: settle leases and free old weights before any
            # new model allocation. A failed fence/free quarantines the host.
            try:
                for pool in self.pools.values():
                    pool.close()
                self.pools.clear()
            except BaseException:
                self.blocked = True
                raise
            free_seconds = time.monotonic() - closed
        began = time.monotonic()
        if model_id not in self.pools:
            self.pools[model_id] = ModelPool(self.root / 'models' / model_id, self.host_limit, self.device_limit)
        self.pool = self.pools[model_id]
        self.pool.host_limit = self.host_limit - sum(p.host_bytes for k, p in self.pools.items() if k != model_id)
        self.pool.device_limit = self.device_limit - sum(p.device_bytes for k, p in self.pools.items() if k != model_id)
        self.status("loading_model")
        loaded = self.pool.load(spec["model_path"], spec["model_manifest"],
                       native_files='chat-model-file-v1' in spec.get('capabilities', []),
                       verify=bool(spec.get('verify_model')),
                       progress=lambda value: self.status("loading_model", progress=value))
        files = time.monotonic() - began
        def loading(state, **extra):
            self.status(state, model_reused=not loaded, model_bytes=self.pool.host_bytes,
                        model_device_bytes=self.pool.device_bytes, **extra)
        loading("loading_engine")
        package = Path(spec["package_path"])
        # A sealed package keeps its bytes: importing its plugins must not write a __pycache__ into it. crit serve
        # launches the host with -B; a host run in-process (a test, an embedding) may not have been.
        sys.dont_write_bytecode = True
        self.context = ModelContext(self.pool, spec["configuration"], progress=loading)
        self.context.limits = spec.get('limits', {})
        self.context.drafters = tuple(spec.get('drafters') or ())
        try:
            capabilities = spec.get("capabilities", [])
            if ({STRICT_TOOLS_CAPABILITY, TOOL_STREAM_CAPABILITY, TOOL_CHOICE_CAPABILITY} & set(capabilities)
                    and TOOLS_CAPABILITY not in capabilities):
                raise ValueError("Strict, streaming or forced tools require chat-tools-v1")
            if TOOL_STREAM_CAPABILITY in capabilities and STREAM_CAPABILITY not in capabilities:
                raise ValueError("chat-tool-stream-v1 requires chat-stream-v1")
            # The one way an engine runs: Core's loader assembles the package's plugins (crit_core.engine).
            self.engine = core_engine.resident(self.context, package)
            if not all(callable(getattr(self.engine, name, None)) for name in ("generate", "reset", "close")):
                raise ValueError("Resident engine must implement generate, reset and close")
            if STREAM_CAPABILITY in spec.get("capabilities", []) and not callable(getattr(self.engine, "generate_stream", None)):
                raise ValueError("chat-stream-v1 requires generate_stream(request, cancellation, emit)")
            self.concurrent = CONCURRENT_CAPABILITY in capabilities
            self.capacity = getattr(self.engine, "max_concurrent_requests", 1) if self.concurrent else 1
            if type(self.capacity) is not int or not 1 <= self.capacity <= 1024:
                raise ValueError("max_concurrent_requests must be an integer in [1, 1024]")
            if self.concurrent and not callable(getattr(self.engine, "create_request", None)):
                raise ValueError("chat-concurrent-v1 requires create_request(request)")
            if LOGPROBS_CAPABILITY in capabilities and getattr(self.engine, "logprobs", False) is not True:
                raise ValueError(LOGPROBS_CAPABILITY + " requires an engine that reports log-probabilities (logprobs "
                                 "True)")
            if SCORE_CAPABILITY in capabilities and (getattr(self.engine, "scores", False) is not True
                                                     or not callable(getattr(self.engine, "score", None))):
                raise ValueError(SCORE_CAPABILITY + " requires an engine that scores fixed text (scores True, "
                                 "score(request, cancellation))")
            if TOKENIZE_CAPABILITY in capabilities and not all(callable(getattr(self.engine, name, None))
                                                               for name in ("tokenize", "render", "detokenize")):
                raise ValueError(TOKENIZE_CAPABILITY + " requires tokenize(text, add_special_tokens), render(request) "
                                 "and detokenize(ids)")
        except BaseException:
            self.blocked = True  # Partial construction may own native work.
            raise
        finally:
            self.context.progress = None  # Loading updates must not replace generation state.
        if CONFIG_CAPABILITY in spec.get("capabilities", []):
            problem = effective_configuration_problem(self.engine, spec["configuration"])
            if problem:
                self.detach()  # close the constructed engine and its context before rejecting
                raise ValueError(problem)
        self.identity, self.limits, self.configuration = identity, spec.get("limits", {}), spec.get("configuration")
        self.facts = engine_facts(self.engine)
        self.start = start_report(process, files, time.monotonic() - began - files, self.engine, not loaded,
                                  close_seconds, free_seconds)
        self.loads += 1
        self.status("ready")

    def score(self, spec, request, cancellation):
        """A score request (chat-score-v1): alone on the engine, as Core runs scores, then reset like a turn."""
        if SCORE_CAPABILITY not in spec.get("capabilities", []):
            raise ValueError("This engine package does not declare " + SCORE_CAPABILITY)
        with self.state_lock:
            self.active += 1
        self.status("generating")
        try:
            cancellation.check()
            response = self.engine.score(request, cancellation)
            cancellation.check()
            self.pool.verify_sources()
        finally:
            self.status("draining")
            try:
                self.engine.reset()
                self.pool.verify_sources()
            except BaseException:
                self.blocked = True
                raise
            finally:
                with self.state_lock:
                    self.active -= 1
        self.status("ready")
        return response

    def tokenize(self, spec, request):
        """A tokenize request (chat-tokenize-v1) on its own thread, beside any generation: the loaded engine's
        tokenize, render or detokenize, which read only its tokenizer and chat template. Unloaded unless the host has
        loaded the request's engine; closing the engine waits for running ones."""
        if TOKENIZE_CAPABILITY not in spec.get("capabilities", []):
            raise ValueError("This engine package does not declare " + TOKENIZE_CAPABILITY)
        with self.state_lock:
            if self.blocked or self.identity != {k: request[k] for k in ("run_id", "candidate_id", "package_sha256")}:
                raise Unloaded("The resident host has not loaded the request's engine")
            engine = self.engine
            self.texts += 1
        try:
            if request["operation"] == "tokenize":
                found = {"tokens": list(engine.tokenize(request["prompt"], request["add_special_tokens"]))}
            elif request["operation"] == "render":
                prompt, tokens = engine.render(request)
                found = {"prompt": prompt, "tokens": list(tokens)}
            elif request["operation"] == "detokenize":
                found = {"prompt": engine.detokenize(request["tokens"])}
            else:
                raise ValueError("Unknown tokenize operation")
        finally:
            with self.state_lock:
                self.texts -= 1
                self.settled.notify_all()
        response = {"schema_version": 1, "record_kind": "tokenize_response",
                    **{k: request[k] for k in ("request_id", "candidate_id", "package_sha256")}, **found}
        try:
            channel.encode(response, response_bytes(request))
        except ValueError:
            # Refused here: a larger result would break the channel and retire the host.
            raise RequestRejected(f"The response exceeds {response_bytes(request)} bytes; send less text") from None
        return response

    def handle(self, command, cancellation):
        """Run one command; a generation returns its response."""
        action, payload = command["action"], command["payload"]
        if action == "tokenize":
            return self.tokenize(payload["spec"], payload["request"])
        if action == "telemetry":
            return self.telemetry(payload["request"])
        if self.blocked:
            raise ValueError("Resident host is quarantined")
        if action == "unload":
            self.detach()
            for pool in self.pools.values():
                pool.close()
            self.pools.clear()
            self.status("unloaded")
            return None
        if action == "close":   # the engine alone, as a reload closes it first: the model's pool stays
            self.detach()
            return None
        self.attach(payload["spec"])
        if action == "load":
            return None
        if action not in ("generate", "score"):
            raise ValueError("Unknown resident command")
        request = payload["request"]
        if any(request[key] != self.identity[key] for key in self.identity):
            raise ValueError("Resident request engine identity mismatch")
        if action == "score":
            return self.score(payload["spec"], request, cancellation)
        stream = (StreamWriter(self.send, command["command_id"], request, cancellation,
                               tools=TOOL_STREAM_CAPABILITY in payload["spec"].get("capabilities", []))
                  if STREAM_CAPABILITY in payload["spec"].get("capabilities", []) else None)
        target = self.engine
        owned = False
        with self.state_lock:
            self.active += 1
        self.status("generating")
        try:
            cancellation.check()
            if self.concurrent:
                target = self.engine.create_request(request)
                with self.state_lock:
                    if target is self.engine or id(target) in self.requests:
                        raise ValueError("create_request must return a distinct request object")
                    if not all(callable(getattr(target, name, None)) for name in
                               ("generate", "reset", "close", *(("generate_stream",) if stream else ()))):
                        raise ValueError("Request object must implement generation, reset and close")
                    self.requests.add(id(target))
                    owned = True
            try:
                if stream:
                    response = target.generate_stream(request, cancellation, stream.emit)
                    stream.finish(response)
                else:
                    response = target.generate(request, cancellation)
            except Exception:
                cancellation.check()
                raise
            cancellation.check()
            self.pool.verify_sources()
        finally:
            if stream:
                stream.close()
            self.status("draining")
            try:
                if not self.concurrent:
                    self.engine.reset()
                elif target is not self.engine:
                    # Creation/validation failures must never reset a peer's object.
                    if owned:
                        # A failed reset has not proved settlement. Quarantine
                        # and retire instead of freeing possibly borrowed state.
                        target.reset()
                        target.close()
                        with self.state_lock:
                            self.requests.remove(id(target))
                self.pool.verify_sources()
            except BaseException:
                self.blocked = True
                raise
            finally:
                with self.state_lock:
                    self.active -= 1
        self.status("ready")
        return response


def main():
    # No core file from a crash: importing crit_core limits it for every process that uses crit.
    # The engine runs in this process: it keeps its speed while crit serve's or crit run eval's window is behind
    # another one (Core's load opts every loading process out; here before the first load, so the host's own work
    # before it runs at full speed too).
    full_speed()
    config = read_json(Path(sys.argv[1]))
    link = channel.connect(config["port"], config["token"])
    host = Host(Path(config["root"]), config["host_limit"], config["device_limit"], link.send)
    host.status("unloaded")
    lock, wake = threading.Lock(), threading.Event()
    pending, running, cancels, closed = [], set(), {}, []

    def receive():
        """Queue commands and set cancellations as crit serve sends them; a tokenize runs at once on its own thread,
        never queued behind the engine's work. Any failure ends the host."""
        try:
            while True:
                message = link.receive(MAX_CHAT_RECORD + MAX_JSON_BYTES)
                if message["kind"] == "command" and message["action"] in ("tokenize", "telemetry"):
                    threading.Thread(target=execute, args=(message,), daemon=True).start()
                    continue
                with lock:
                    if message["kind"] == "command":
                        pending.append(message)
                    elif message["kind"] == "cancel":
                        cancels.setdefault(message["command_id"], Cancellation()).event.set()
                    else:
                        raise ValueError("Unknown resident message")
                wake.set()
        except BaseException as exc:  # noqa: BLE001 - the reader's end closes the host's loop with it
            closed.append(exc)
            wake.set()

    def execute(command):
        cid = command["command_id"]
        # Beside the engine's work: no status, and a failure keeps the engine.
        beside = command["action"] in ("tokenize", "telemetry")
        with lock:
            cancellation = cancels.setdefault(cid, Cancellation())
        status, error, response, rejection = "completed", None, None, None
        try:
            response = host.handle(command, cancellation)
        except Cancelled as exc:
            status, error = "cancelled", str(exc)
        except RequestRejected as exc:
            if command["action"] not in RESPONDING:
                status, error = "failed", str(exc)
                host.blocked = True
            else:
                # Refused before generation: the engine settled and stays loaded.
                status, error, rejection = "rejected", str(exc), exc.record()
        except BaseException as exc:  # noqa: BLE001 - the command's failure is its reply, with the traceback in the log
            # The exception's type and the traceback in the host's log: a KeyError's message alone is only the key
            # ("'request_id'"), which says nothing about where an engine or its adapter failed.
            status, error = "failed", (str(exc) if isinstance(exc, (ValueError, RuntimeError)) and str(exc)
                                       else f"{type(exc).__name__}: {exc}")
            traceback.print_exc(file=sys.stderr)
            host.blocked = host.blocked or not beside
        if not beside:
            host.blocked = host.blocked or host.pool.blocked
            host.status("blocked" if host.blocked else ("ready" if host.engine else "unloaded"), error=error)
        link.send({"kind": "result", "command_id": cid, "status": status, "error": error,
                   "max_concurrent_requests": host.capacity, "cleanup_settled": not host.blocked,
                   **({"rejection": rejection} if rejection is not None else {}),
                   **({"response": response} if command["action"] in RESPONDING and status == "completed" else {})})
        with lock:
            cancels.pop(cid, None)
            running.discard(cid)
        wake.set()

    threading.Thread(target=receive, name="crit-host-receive", daemon=True).start()
    while not closed:
        wake.clear()
        with lock:
            queued = list(pending)
        for command in queued:
            parallel = command["action"] == "generate" and host.concurrent
            identity = {k: command["payload"].get("spec", {}).get(k)
                        for k in ("run_id", "candidate_id", "package_sha256")}
            with lock:
                if running and (not parallel or identity != host.identity or len(running) >= host.capacity):
                    continue
                pending.remove(command)
                if parallel:
                    running.add(command["command_id"])
            if parallel:
                threading.Thread(target=execute, args=(command,), daemon=True).start()
            else:
                execute(command)
        wake.wait()
    # crit serve closed the channel: it is retiring this host.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
