"""A packaged candidate served through crit serve under one of its attempts, for crit run eval, crit run measure and
crit run serve: crit serve's resident host loads the candidate's resident chat adapter, packaged and not yet sealed,
behind its chat API. One engine is served at a time, and the reservation's deadline stops it, cancelling the request
in flight.
"""
from contextlib import contextmanager
import os
import threading
import time

from crit_core.serving import (JSON_CAPABILITY, LOGPROBS_CAPABILITY, RESIDENT_CAPABILITY, SCORE_CAPABILITY,
                               STREAM_CAPABILITY)

from .attempt import Attempt, Expired, packaged, remaining, unsealed
from .records import exactness_setting, file_sha, load_run, now, quality_mode, read_json

# What a measurement needs crit serve to offer, which Core's contract gives every engine (crit_core.engine): a resident
# chat engine that streams.
SERVED = (JSON_CAPABILITY, RESIDENT_CAPABILITY, STREAM_CAPABILITY)
# What Eval's quality needs beside them: the score call and, for its honesty check, every served token's
# log-probability.
QUALITY = (SCORE_CAPABILITY, LOGPROBS_CAPABILITY)


def run_cache(root):
    """The run's folder for files its engines' plugins can build again (crit_core.engine.PLUGIN_CACHE, read by the
    engine's host process, which inherits this one's environment): .plugin-cache in the run's folder, outside its
    records and its work, so a candidate's later loads reopen what its first one built (an expert store of tens of
    gigabytes takes minutes to build from the checkpoint). crit run stop removes it. A value the environment holds
    already is the user's and stays, an empty one for no cache."""
    from crit_core.engine import PLUGIN_CACHE
    if os.environ.get(PLUGIN_CACHE) in (None, run_cache.given):
        os.environ[PLUGIN_CACHE] = run_cache.given = str(root / ".plugin-cache")


run_cache.given = None


@contextmanager
def environment(values):
    """The block run with `values` in this process's environment, which the engine's host process inherits as it
    starts, and the environment as it was after it."""
    before = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


# The most Served waits for an engine's captures and warm requests after it opened (Served.warmed).
WARMING_SECONDS = 600.0


class Served:
    """The candidate served through crit serve. `name` names the measurement in its deadline's message, and `log`
    receives a line when an engine loads and stops; `timeout` bounds each request. `variables`: crit's own
    environment variables for the engine's host process (crit run profile: the kernel tracer).

    One engine, one process (crit serve --one-process, ResidentRuntime one_process) is the default wherever crit run
    reloads engines (serve --check's reopens, ablate's variants, the preflight's reopens, Eval's lower context): each
    engine loads in a fresh host process, so nothing a closed engine kept (its CUDA context, allocator caches, a leak)
    reaches the next, and a reopen's close is the old host's exit, which returns everything (last_close reads it). A
    kept store outlasts its host as a file the next host reopens. `crit run --same-host` reloads in the one host,
    keeping the model's mapped files and device weights between engines."""

    one_process = True   # crit run --same-host sets it False for the command
    def __init__(self, store, run_id, candidate_id, attempt, kv_tokens, log, name, timeout=600, address=("127.0.0.1", 0),
                 variables=None):
        self.store, self.run_id, self.candidate_id, self.attempt = store, run_id, candidate_id, attempt
        self.kv_tokens, self.log, self.name, self.timeout = kv_tokens, log, name, timeout
        self.address = address  # where the chat API listens: a free loopback port unless given
        self.variables = dict(variables or {})
        self.server = f"crit serve {run_id}/{candidate_id}"
        self.lock = threading.Lock()
        self.current = None  # (ServedEngine, HTTP server) while one is served
        self.expired = False
        self.failure = None  # a cleanup that failed, also on the deadline's thread
        # Each load's start as crit serve's status reports it (crit_api.host.start_report): checks.start_item
        self.starts = []
        # Core's counters of each load served before the current one (checks.core_counts), read before a reopen
        # replaces them: what the engine compiled after its loads and how its drafts fared, across every context.
        self.counted = []
        # How each engine close in the host went (crit serve's last_close: returned, judged, message), one a reload
        # and the check's own close (checks.close_item): Core refuses a reload beside a close that kept its memory.
        self.closes = []

    def closed(self, engine, tokens=None):
        """Read how the host's last engine close went (ServedEngine.last_close) into `closes`, with the context the
        engine was opened at next; a close that did not return its memory is logged with its report. Returns it."""
        try:
            found = engine.last_close()
        except Exception:  # noqa: BLE001 - a host that does not answer says nothing about its close
            found = None
        if found is None or (self.closes and found.get("close") is not None
                             and found.get("close") == self.closes[-1].get("close")):
            return None   # no close, or the one read already (a reload that failed before closing the engine)
        found = {**found, "reopened_at": tokens}
        self.closes.append(found)
        if found.get("returned") is False:
            self.log(f"crit serve: the closed engine did not return its memory: {found.get('message')}")
        return found

    def close_engine(self):
        """Close the engine served now in its resident host (ServedEngine.close_engine: the model's pool stays, so
        the next open builds it again as a reload does) and return how the close went, as `closed` records it: the
        report a caller that closes an engine (Eval's lower-context round) reads. None where none is served."""
        with self.lock:
            current = self.current
        if current is None or current[1] is None:
            return None
        engine = current[0]
        try:
            engine.close_engine()
        finally:
            found = self.closed(engine)
        return found

    def open(self, tokens=None, configuration=None):
        """Serve the candidate at `tokens` of context (default the run's), with `configuration`'s keys over its
        configuration (an ablation's variant; default its own). Returns the ServedEngine, crit serve's Api and the
        loopback port it listens on. An engine already served is built again at the new context and configuration in
        the same resident host, which keeps the model's files, device weights and the adapter's host-side weights."""
        from crit_api.engine import ServedEngine
        from crit_api.server import Api, Server
        tokens = tokens or self.kv_tokens
        self.opened_at = tokens   # the context the engine is open at (or opening at) now
        with self.lock:
            current = self.current
        if current is not None and current[1] is not None and not self.expired:
            engine, server = current
            from .checks import core_counts
            self.counted.append(core_counts(engine))
            self.log(f"crit serve: reloading {self.candidate_id} at {tokens:,} tokens of context "
                     + ("in a fresh host (one engine, one process)" if self.one_process else "in the same host"))
            try:
                with environment(self.variables):   # a fresh host starts as the engine reloads
                    engine.reopen(None if tokens == self.kv_tokens else tokens, configuration=configuration)
            except BaseException:
                self.closed(engine, tokens)   # a close that kept its memory refuses the reload: said here first
                self.stop()
                raise
            self.closed(engine, tokens)
            self.started(engine)
            self.warmed(engine)
            return engine, server.api, server.server_address[1]
        self.stop()  # an engine that failed to open
        run_cache(self.store.directory(self.run_id))
        engine = ServedEngine(self.store.root, self.run_id, self.candidate_id, project=self.store.project,
                              timeout=self.timeout, attempt=self.attempt,
                              kv_tokens=None if tokens == self.kv_tokens else tokens, configuration=configuration,
                              one_process=self.one_process)
        with self.lock:
            if self.expired:
                raise Expired(f"{self.name} passed its reserved deadline")
            self.current = (engine, None)
        self.log(f"crit serve: loading {self.candidate_id} at {tokens:,} tokens of context")
        with environment(self.variables):   # the host process starts as the engine loads
            engine.open()
        self.started(engine)
        self.warmed(engine)
        api = Api(engine)
        server = Server(self.address, api)
        with self.lock:
            self.current = (engine, server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return engine, api, server.server_address[1]

    def warmed(self, engine, seconds=WARMING_SECONDS, poll=.5):
        """Wait while the engine runs what its load left for after it opened (its telemetry's load.warming: the
        round captures and warm requests of an engine that captures in the background, crit serve's way), at most
        `seconds`: the measurement's requests then find the engine as a served engine's first requests do, after
        them, and a reopen counts what they compiled as the load's (crit_core.engine). An engine that captured in its
        load returns at once, and so does one that cannot report (three reports in a row that say nothing)."""
        until, silent = time.monotonic() + seconds, 0
        while True:
            try:
                found = engine.telemetry()
            except Exception:   # noqa: BLE001 - an engine that cannot report is not waited for
                return
            silent = silent + 1 if not isinstance(found, dict) else 0
            if silent >= 3 or (silent == 0 and not (found.get("load") or {}).get("warming")):
                return
            if time.monotonic() > until:
                self.log(f"crit serve: the engine still captures its rounds {seconds:.0f} s after it opened; "
                         "measuring anyway")
                return
            time.sleep(poll)

    def started(self, engine):
        """Keep the start of the load just served (its status's `start`; an external engine reports none)."""
        try:
            start = (engine.status() or {}).get("start")
        except Exception:   # noqa: BLE001 - a status that cannot be read reports no start
            start = None
        if isinstance(start, dict):
            self.starts.append(start)

    @contextmanager
    def until(self, deadline_at):
        """Run the block with the reservation's deadline stopping the served engine, and stop it when the block ends.
        Raises Expired when the deadline stopped it, and an error with `settled` False when its cleanup failed."""
        timer = threading.Timer(max(0.0, remaining(deadline_at)), self.expire)
        timer.daemon = True
        timer.start()
        try:
            yield self
        except BaseException as exc:
            if self.expired and getattr(exc, "settled", True):
                raise Expired(f"{self.name} passed its reserved deadline") from exc
            raise
        finally:
            timer.cancel()
            timer.join()  # an expiry stopping the engine finishes first
            self.stop()  # an engine the block did not stop
        if self.failure:
            error = ValueError("Engine cleanup failed: " + self.failure)
            error.settled = False
            raise error
        if self.expired:
            raise Expired(f"{self.name} passed its reserved deadline")

    def expire(self):
        """At the reservation's deadline: stop the engine, which cancels its request in flight."""
        with self.lock:
            self.expired = True
        self.stop()

    def stop(self):
        """Stop the served engine, if one is; a failed cleanup raises with `settled` False."""
        with self.lock:
            current, self.current = self.current, None
        if current is None:
            return
        engine, server = current
        if server is not None:
            server.shutdown()
            server.server_close()
        try:
            engine.close()
            if engine.ownership.blocked:
                raise ValueError("Engine cleanup failed: " + engine.ownership.blocked)
        except BaseException as exc:
            self.failure = f"{type(exc).__name__}: {exc}"
            exc.settled = False
            raise
        self.log("crit serve: stopped")


class Reopening:
    """crit-eval's engines (its adapter) for the gate pre-check on the engine crit run serve serves: the engine at
    the run's context is the one already listening; another context reloads it in the same resident host."""

    def __init__(self, served, prepared, port):
        self.served, self.prepared = served, prepared
        self.port, self.tokens = port, served.kv_tokens
        self.server = served.server

    def create_eval_engine(self, context):
        from crit_eval.run import chat
        tokens = context["context_tokens"]
        if tokens != self.tokens:
            _, _, self.port = self.served.open(tokens)
            self.tokens = tokens
        engine = chat.Server("http://127.0.0.1:%d/v1" % self.port, self.prepared, None).create_eval_engine(context)
        engine.close = lambda: None   # the engine stays served; crit run serve stops it
        return engine


def serve(store, run_id, candidate_id, host="127.0.0.1", port=8000, seconds=None, ready=None, stop=None, check=False,
          data=None, smoke=True, plugin_tests=True):
    """crit run serve: the packaged candidate, not yet sealed, served through crit serve under a check attempt until
    Ctrl+C, `stop` (a threading.Event) or the reservation's deadline, for the checks a candidate passes before it is
    sealed (streaming, stop strings, tool calls, cancellation, Ctrl+C). `ready(port)` runs once the API listens.
    With `check`, crit first runs the package's plugin tests (crit plugins test, cached by files and environment;
    `plugin_tests` False leaves them out), then the standard serving checks (crit.run.checks.serve_checks), stops the
    engine, keeps their report as candidates/ID/logs/serve-check-ATTEMPT.json and records a functional check per case:
    the one check a candidate passes before its rung's Eval or its seal. With
    `smoke` (the default) the report adds crit smoke (_smoke): the engine's quality components at the run's context
    and at a quarter of it, in a minute or two each. With `data` too (crit-eval's prepared data for the run's model), the report adds crit-eval's gate pre-check
    (crit_eval.run.precheck): honesty of short replies and of one long reply, the request history around them, the
    device memory after the load and the speed cases at the lower context, the gates whole Eval rounds most often
    fail on, in minutes: hints, as crit-eval states them (reported, marked, never failing the check; the Eval's
    gates judge them), unless the pre-check cannot run.
    An external candidate (crit.run.external) is started from its launch command instead, in its own process tree,
    and has no plugin tests; every other check is the same.
    Settles the attempt and returns its result; crit serve serves the candidate once it is sealed."""
    from .external import candidate_spec, serving
    root = store.directory(run_id)
    folder = unsealed(root, candidate_id, "The candidate is sealed and takes no attempt: crit serve serves it "
                      f'(crit serve --workspace "{store.root}" --run {run_id} --project "{store.project}" '
                      f"--candidate {candidate_id})")
    if data is not None and not check:
        raise ValueError("--data is for crit run serve --check: the gate pre-check runs beside the serving checks")
    manifest = packaged(folder, "serving", "crit run serve serves")
    run = load_run(root)
    kv_tokens = run["spec"]["hardware_constraints"]["kv_tokens"]
    # The engine is served until the reservation's deadline: reaching it is how a serve without --check ends.
    attempt = Attempt(store, run_id, candidate_id, "check", seconds, "serve", "crit run serve", "crit run serve",
                      deadline=False)
    report = None
    external = candidate_spec(folder) is not None
    with attempt.running() as log:
        tested = _plugin_tests(folder, log) if check and plugin_tests and not external else []
        # With --check crit serve's own bound on a request is the attempt's deadline, as for Eval: the full-context
        # check's prefill can outlast any fixed one, and each check bounds its own requests (checks.CHECK_SECONDS).
        # The engine loads as crit serve loads it (crit_api.cli.captures): ready before its round captures, which
        # Served waits for before any request (Served.warmed), its first request's check answers kept for its later
        # starts (crit_core.engine.kept_checks). Loaded with the captures in the load (Eval's way), every start ran
        # all its warm requests again, and start_time judged a start no served engine makes: 47 s for an engine crit
        # serve starts in 25.
        served = serving(store, run_id, candidate_id, attempt, kv_tokens, log, "crit run serve",
                         environment={"CRIT_CAPTURES": os.environ.get("CRIT_CAPTURES") or "background"},
                         **({"timeout": min(86400, max(1.0, remaining(attempt.deadline_at)))} if check else {}),
                         address=(host, port))
        # Every host the check starts probes its Core steps (a warm start's and a reload's too): the full-context
        # check reads the probe of the host it serves on, and a check whose first start was cold serves on the second.
        with served.until(attempt.deadline_at), _probed(check and not external):
            engine, _, bound = served.open()
            log(f"Serving {run_id}/{candidate_id} (not sealed, {attempt.id}) at http://{host}:{bound}/v1; Ctrl+C stops")
            if ready is not None:
                ready(bound)
            if check and not external and served.starts and served.starts[-1].get("cold"):
                # The first start built kernels or plugin files: one more in a fresh host is the warm start every
                # later one is, which the check judges (checks.start_item).
                log("crit run serve --check: the start built kernels or plugin files; starting the engine again to "
                    "time a warm start")
                engine, _, bound = served.open()
            if check:
                from .checks import CHECK_SECONDS, full_context_checks, serve_checks
                candidate = read_json(folder / "candidate.json")
                variables = (candidate["configuration"].get("recon") or {}).get("template_variables") or {}
                planned = planned_kv = planned_fallbacks = None   # what the candidate's plan declared, if it has one
                if candidate.get("plan_id") and not external:
                    from . import plans
                    stated = plans.load(root, run, candidate["plan_id"])
                    planned, planned_kv = stated.get("prompt_activations"), stated.get("kv_bytes_per_token")
                    planned_fallbacks = stated.get("fallbacks")
                report = tested + serve_checks(bound, engine.spec()["capabilities"], variables, CHECK_SECONDS, log,
                                               planned_activations=planned, planned_kv=planned_kv,
                                               planned_fallbacks=planned_fallbacks)
                # Smoke's pass at the run's context while the engine has served only the serving checks' short
                # requests, as a freshly opened engine would be (its pools are elastic: after the full context's
                # prompt it holds more), then the full context and the pre-check (the run's context, then the lower
                # one), then smoke's pass at the lower context, where the pre-check left the engine: one reopen for
                # both, the engine never opened at the run's context again.
                if smoke:
                    from .recon import smoke_reference_of
                    reference = smoke_reference_of(root)
                    from .store import amendments
                    setting = exactness_setting(run["spec"]["correctness"],
                                                amendments(root, attempt.reservation["segment_id"]))
                    report += _smoke(served, bound, log, reference, lower=False, exactness=setting)
                if not external:
                    from crit_api.residency import CANCEL_GRACE_SECONDS
                    report += full_context_checks(bound, engine, kv_tokens,
                                                  run["spec"]["hardware_constraints"]["vram_headroom_bytes"],
                                                  CANCEL_GRACE_SECONDS, CHECK_SECONDS, log,
                                                  left=lambda: remaining(attempt.deadline_at))
                if data is not None:
                    report += _precheck(served, run, root, data, bound, log)
                if smoke and not _smoke_skipped(report):
                    report += _smoke(served, bound, log, reference, full=False, exactness=setting)
                if not external:   # what Core counted over every load the check served (checks.core_items)
                    from .checks import core_counts, core_items, start_item
                    report += core_items(served.counted + [core_counts(engine)], log)
                    report.append(start_item(served.starts, log))
                    report.append(_close_check(served, engine, log))
                log("crit run serve --check: stopping the engine")
            try:
                while not check and not served.expired and not (stop is not None and stop.wait(.25)):
                    if stop is None:
                        time.sleep(.25)
            except KeyboardInterrupt:
                log("crit run serve: interrupted, stopping the engine")
    if report is not None:
        completed = attempt.outcome == "completed"
        report.append({"name": "stop_engine", "state": "passed" if completed else "failed",
                       "detail": ("the engine's whole process tree stopped, as on Ctrl+C" if external else
                                  "the engine stopped and its resident host exited, as on Ctrl+C") if completed
                       else f"stopping the engine: {attempt.failure}"})
    result = attempt.settle()
    if report is not None:
        result = {"attempt": result, "checks": _record_serve_checks(store, run_id, candidate_id, root, folder, attempt.id,
                                                                     manifest, report, result["logs"])}
        _keep_measurements(store, run_id, candidate_id, root, run, manifest, attempt.id, report,
                           smoke=smoke, data=data, plugin_tests=plugin_tests and not external)
        # What the check taught about crit, as it comes (crit.runs.backlog): its failed items and fallbacks.
        from crit.runs import backlog
        from crit.runs.survey import RunView
        view = RunView(root)
        checked = f"candidates/{candidate_id}/logs/serve-check-{attempt.id}.json"
        backlog.append(root, backlog.check_items(run_id, candidate_id, report, checked, view.architecture(),
                                                 (view.device() or {}).get("device"))
                       + [backlog.recorded_check(run_id, checked)])
    attempt.finish()
    return result


def _keep_measurements(store, run_id, candidate_id, root, run, manifest, attempt_id, report, smoke, data, plugin_tests):
    """Keep the serve --check report and each plugin's test outcome in the workspace's measurements/ by their keys
    (crit.measurements): the check by the package's bytes, GPU, checkpoint, crit's version and the check's options; a
    plugin test by the plugin's closure, so a later package that changes other plugins knows this one's still holds."""
    from crit import __version__
    from crit.engine.routes import gpu_of
    from crit.measurements import FOLDER, MeasurementStore, measurement_key, plugin_closures
    from pathlib import Path
    from .records import digest, inputs
    measurements = MeasurementStore(store.root / FOLDER)
    basis = run["spec"]["hardware_constraints"].get("context") or {}
    device = read_json(Path(basis["device_file"])) if basis.get("device_file") and Path(basis["device_file"]).is_file() else None
    checkpoint = digest(inputs(root, run)["model_manifest"])
    source = {"run_id": run_id, "candidate_id": candidate_id, "attempt": attempt_id}
    protocol = {"crit": __version__}
    path = f"{run_id}/candidates/{candidate_id}/logs/serve-check-{attempt_id}.json"
    from .checks import verdict
    status, _ = verdict(report)
    key = measurement_key("serve-check", {"package_sha256": digest(manifest)}, gpu_of(device), checkpoint, protocol,
                          {"kv_tokens": run["spec"]["hardware_constraints"]["kv_tokens"], "smoke": bool(smoke),
                           "precheck": data is not None, "plugin_tests": bool(plugin_tests)})
    measurements.record(key, result={"path": path, "sha256": file_sha(store.root / path)}, summary={"status": status},
                        source=source)
    if not plugin_tests:
        return
    closures = plugin_closures([{"path": row["path"], "sha256": row["sha256"]}
                                for row in manifest.get("files") or [] if "sha256" in row])
    for item in report:
        name = item["name"][len("plugin_test_"):] if item["name"].startswith("plugin_test_") else None
        part = f"plugins/{name}" if name else None
        if part in closures:
            measurements.record(measurement_key("plugin-test", {"plugin": part, "closure": closures[part]},
                                                gpu_of(device), None, protocol),
                                summary={"state": item["state"], "detail": item.get("detail", "")[:2000]}, source=source)


def _close_check(served, engine, log):
    """The check's own close: the resident host closes the engine as a reload or a model switch would (crit serve's
    unload) and Core measures whether it returned its memory; close_returns_memory judges it with every reload's
    close before it (Served.closes)."""
    from .checks import close_item
    log("crit run serve --check: closing the engine, to see that it returns its memory")
    try:
        engine.unload()
    except Exception as error:  # noqa: BLE001 - a close that fails is the item's failure
        served.closed(engine)
        return {"name": "close_returns_memory", "state": "failed",
                "detail": f"closing the engine failed: {type(error).__name__}: {error}"[:2000]}
    served.closed(engine)
    return close_item(served.closes, log)


@contextmanager
def _probed(on):
    """With `on`, the engine host started in the block probes its Core steps (crit_core.native.STEP_PROBE): the host
    process inherits the environment it starts with."""
    from crit_core.native import STEP_PROBE
    before = os.environ.get(STEP_PROBE)
    if on:
        os.environ[STEP_PROBE] = "1"
    try:
        yield
    finally:
        if on:
            if before is None:
                os.environ.pop(STEP_PROBE, None)
            else:
                os.environ[STEP_PROBE] = before


def _plugin_tests(folder, log):
    """The packaged plugins' own tests against their references (crit plugins test, one plugin per process, cached by
    files and environment), as serving-check items plugin_test_ID; a plugin that failed beside other test processes
    and was run again alone keeps both outcomes (`beside`, run_tests)."""
    from crit_plugins.testing import run_tests
    plugins = folder / "package" / "plugins"
    if not plugins.is_dir():
        return [{"name": "plugin_tests", "state": "failed", "detail": "the package holds no plugins/ folder"}]
    log("crit run serve --check: running the package's plugin tests (crit plugins test)")
    try:
        items = run_tests(plugins, log=lambda line: log("crit plugins test: " + str(line).strip()), cache=True)
    except Exception as error:  # noqa: BLE001 - a registry that does not load is the check's failure, not the attempt's
        return [{"name": "plugin_tests", "state": "failed", "detail": f"{type(error).__name__}: {error}"[:2000]}]
    return [{"name": f"plugin_test_{item['name']}", "state": item["state"], "detail": item.get("detail", ""),
             **({"beside": item["beside"]} if item.get("beside") else {})}
            for item in items]


# crit smoke's second pass opens the engine at crit-eval's lower context, a quarter of the run's (lower_fraction,
# rounded down to its 1024-token granularity), where buckets, graphs and caches sized for a smaller context run; never
# below what the suite's longest prompt (4096 tokens) needs.
SMOKE_LOWER_FRACTION, SMOKE_GRANULARITY, SMOKE_LOWER_FLOOR = 0.25, 1024, 5120


def smoke_lower(kv_tokens):
    """The lower context of smoke's second pass for a run's context (SMOKE_LOWER_FRACTION)."""
    return max(int(kv_tokens * SMOKE_LOWER_FRACTION) // SMOKE_GRANULARITY * SMOKE_GRANULARITY, SMOKE_LOWER_FLOOR)


def _smoke_skipped(report):
    """Whether smoke's items in the report all skipped: the package offers none of what the suite reads, so it skips
    at every context."""
    found = [item for item in report if item["name"].startswith("smoke_")]
    return bool(found) and all(item["state"] == "skipped" for item in found)


def _smoke(served, port, log, reference=None, full=True, lower=True, exactness=None):
    """crit smoke (smoke/README.md) on the served engine at the run's context (`full`) and at the lower context
    (`lower`, smoke_lower()), reopened in the same resident host, its items in the serving checks' shape: smoke_TEST,
    and smoke_TEST@TOKENS at the lower context. It starts at the context the engine is open at and leaves the engine at
    the last context it ran at (it is not opened again only to go back). A package that offers none of what the suite
    reads skips it at once, without reopening. `reference`: the checkpoint's smoke reference recon recorded
    (recon.smoke_reference_of), which fluent is judged against; None judges it by smoke's absolute limit.
    `exactness`: the run's exactness setting, in which smoke judges an engine that states no levels and a decode gap
    (crit_smoke.run's exactness)."""
    try:
        from crit_smoke import Client, run
    except ImportError:   # a checkout installed before smoke/ existed
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "smoke"))
        from crit_smoke import Client, run
    below = smoke_lower(served.kv_tokens)
    at = getattr(served, "opened_at", None) or served.kv_tokens
    contexts = ([served.kv_tokens] if full else []) + ([below] if lower and below < served.kv_tokens else [])
    if len(contexts) == 2 and at == below:
        contexts.reverse()   # where the engine is open first
    items = []
    for tokens in contexts:
        suffix = "" if tokens == served.kv_tokens else f"@{tokens}"
        try:
            if tokens != at:
                log(f"crit smoke: reopening at {tokens:,} tokens of context")
                _, _, port = served.open(tokens)
                at = tokens
            found = run(Client(f"http://127.0.0.1:{port}", timeout=min(served.timeout, 120)),
                        log=lambda line: log("crit smoke" + suffix + ": " + line.strip()), reference=reference,
                        exactness=exactness)
        except Exception as error:  # noqa: BLE001 - an engine that cannot open or answer fails the suite's item
            found = [{"name": "open", "state": "failed",
                      "detail": f"at {tokens:,} tokens: {type(error).__name__}: {error}"[:2000]}]
        items += [dict(item, name=f"smoke_{item['name']}{suffix}") for item in found]
        if all(item["state"] == "skipped" for item in found):
            break   # the package offers none of what the suite reads: it skips at every context
    return items


def _precheck(served, run, root, data, port, log):
    """crit-eval's gate pre-check on the served engine (Reopening), its items in the serving checks' shape: the
    quality texts judged by the run's drift budget, the honesty replies and the request history's forks by its
    exactness setting, every resume's amendment applied (as crit run eval judges them)."""
    from pathlib import Path
    from crit_eval import load_json
    from crit_eval.quality.prepare import PREPARED
    from crit_eval.run.precheck import run_precheck
    from .records import user_quality_budget
    from .store import amendments
    data = Path(data).absolute()
    if not (data / PREPARED).is_file():
        raise ValueError(f"{data} holds no {PREPARED}: prepare it from the run's model first (crit eval prepare)")
    headroom = run["spec"]["hardware_constraints"]["vram_headroom_bytes"]   # every run records it (records.request_spec)
    latest = max(p.stem for p in (root / "segments").glob("segment-*.json"))
    budget = user_quality_budget(run["spec"]["correctness"], amendments(root, latest)) or None   # as crit run eval
    exactness = exactness_setting(run["spec"]["correctness"], amendments(root, latest))
    try:   # its verdicts are hints (crit_eval.run.precheck), never a gate: reported, the status left alone
        return [{**item, "hint": True} for item in run_precheck(
            Reopening(served, load_json(data / PREPARED), port), run["spec"]["model_path"], data, served.kv_tokens,
            quality_mode(run["spec"]["correctness"]), log=log, vram_headroom_bytes=headroom, quality_budget=budget,
            exactness=exactness)]
    except Exception as error:  # noqa: BLE001 - a pre-check that cannot run is a failed check with its cause
        return [{"name": "precheck", "state": "failed", "detail": f"{type(error).__name__}: {error}"[:2000]}]


def _record_serve_checks(store, run_id, candidate_id, root, folder, attempt, manifest, report, logs):
    """Keep the serving checks' report and record a functional check per case citing it and the serve log."""
    from .checks import verdict
    from .records import digest, write_json
    path = folder / "logs" / f"serve-check-{attempt}.json"
    write_json(path, {"attempt_id": attempt, "checks": report}, immutable=True)
    status, rationale = verdict(report)
    run = load_run(root)
    evidence = [{"path": path.relative_to(root).as_posix(), "sha256": file_sha(path)}] + logs
    return [store.append(run_id, candidate_id, "check", {
        "case_id": case["case_id"], "package_sha256": digest(manifest), "gate": "functional",
        "criteria_sha256": digest(run["spec"]["correctness"]), "status": status, "rationale": rationale[:8000],
        "evidence": evidence, "evidence_level": "artifact_verified", "recorded_at": now(),
        "extensions": {"recorded_by": "crit run serve --check"}}) for case in run["spec"]["cases"]]
