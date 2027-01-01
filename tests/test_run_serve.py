"""crit run serve: a packaged candidate served through crit serve before it is sealed, under a check attempt that
settles when the server stops."""
import json
import os
import threading
import unittest
import urllib.request
from types import SimpleNamespace
from unittest.mock import patch

from test_run_measure import ADAPTER, MeasureFixture
from crit.run import measure, served
from crit.run.records import read_json
from crit_api.engine import ServedEngine
from crit_core.engine import PLUGIN_CACHE
from crit_core.native import STEP_PROBE
from crit_plugins.rounds import CAPTURES

# The scripted engine, which also writes what decides how its host loads an engine beside the model.
TELLING = ADAPTER.replace(
    "        Path(request['model_path']).with_name('host.pid').write_text(str(os.getpid()))\n",
    "        Path(request['model_path']).with_name('host.pid').write_text(str(os.getpid()))\n"
    "        Path(request['model_path']).with_name('host.json').write_text(json.dumps(\n"
    f"            [os.environ.get(name) for name in {(CAPTURES, PLUGIN_CACHE, STEP_PROBE)!r}]))\n")


class LoadedAlikeTests(MeasureFixture, unittest.TestCase):
    """The commands that serve a candidate start its host with crit serve's environment
    (crit_api.residency.host_environment), and leave their own process's alone."""

    def host(self):
        return json.loads(self.model.with_name("host.json").read_text(encoding="utf-8"))

    def test_a_measured_engine_and_a_served_one_load_alike(self):
        self.resolve()
        candidate = self.served(adapter=TELLING)
        expected = ["background", str(self.directory / ".plugin-cache"), None]
        with patch.dict(os.environ):
            for name in (CAPTURES, PLUGIN_CACHE, STEP_PROBE):
                os.environ.pop(name, None)
            before = dict(os.environ)
            measure.measure(self.store, self.run_id, candidate)
            self.assertEqual(self.host(), expected)

            def ready(engine, port):
                self.assertEqual(engine.candidate_id, candidate)
                measure._request(port, {**self.case, "max_tokens": 4, "stream": True,
                                        "stream_options": {"include_usage": True}}, 60)
                stop.set()
            stop = threading.Event()
            served.serve(self.store, self.run_id, candidate, port=0, ready=ready, stop=stop)
            self.assertEqual(self.host(), expected)
            served.serve(self.store, self.run_id, candidate, port=0, ready=ready, stop=stop,
                         variables={PLUGIN_CACHE: "", STEP_PROBE: "1"})   # the preflight's own
            self.assertEqual(self.host(), ["background", "", "1"])
            self.assertEqual(dict(os.environ), before)


class RunServeTests(MeasureFixture, unittest.TestCase):
    evaluated = False   # serving takes a check attempt on a packaged candidate
    def serve_in_thread(self, candidate):
        ready, stop, out = threading.Event(), threading.Event(), {}

        def bound(engine, port):
            out["port"] = port
            ready.set()

        def run():
            try:
                out["result"] = served.serve(self.store, self.run_id, candidate, port=0, ready=bound, stop=stop)
            except BaseException as exc:  # noqa: BLE001 - reported by the test
                out["error"] = exc
                ready.set()
        thread = threading.Thread(target=run)
        thread.start()
        self.assertTrue(ready.wait(120), "the server never listened")
        self.assertNotIn("error", out)
        return thread, stop, out

    def chat(self, port, content, stream=False):
        body = json.dumps({"messages": [{"role": "user", "content": content}], "max_tokens": 4,
                           "stream": stream}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read().decode()

    def test_serves_the_unsealed_candidate_until_stopped_and_settles_its_check_attempt(self):
        candidate = self.served()
        thread, stop, out = self.serve_in_thread(candidate)
        try:
            reply = json.loads(self.chat(out["port"], "hello"))
            self.assertEqual(reply["choices"][0]["message"]["content"], "xxxx")
            self.assertIn("data:", self.chat(out["port"], "hello again", stream=True))
        finally:
            stop.set()
            thread.join(120)
        self.assertNotIn("error", out)
        reservation = read_json(self.folder / "attempts/attempt-0001/reservation.json")
        self.assertEqual(reservation["operation"], "check")
        result = self.attempt()
        self.assertEqual((result["outcome"], result["cleanup_settled"]), ("completed", True))
        self.assertEqual(out["result"], result)
        log = self.directory / result["logs"][0]["path"]
        self.assertIn("not sealed", log.read_text(encoding="utf-8"))

    def test_a_terminated_serve_settles_as_interrupted_and_exits(self):
        """crit run turns SIGTERM into SystemExit (run/cli.py): the check attempt settles as interrupted."""
        candidate = self.served()
        with patch.object(served.Served, "open", side_effect=SystemExit(143)):
            with self.assertRaises(SystemExit):
                served.serve(self.store, self.run_id, candidate, port=0)
        result = self.attempt()
        self.assertEqual((result["outcome"], result["cleanup_settled"]), ("interrupted", True))

    def test_refuses_a_sealed_or_unpackaged_candidate(self):
        unpackaged = self.candidate()["candidate_id"]
        with self.assertRaisesRegex(ValueError, "Package the candidate"):
            served.serve(self.store, self.run_id, unpackaged, port=0)
        candidate = self.served()
        self.store.seal(self.run_id, candidate, "built")
        with self.assertRaisesRegex(ValueError, "sealed and takes no attempt: crit serve serves it .crit serve "
                                                "--workspace .* --candidate candidate-"):
            served.serve(self.store, self.run_id, candidate, port=0)

    def test_a_check_and_its_plugin_tests_are_kept_by_their_keys(self):
        from crit.measurements import FOLDER, MeasurementStore, invalidated
        from crit.run.records import load_run, write_json
        candidate = self.served()
        folder = self.directory / "candidates" / candidate
        manifest = read_json(folder / "package" / "manifest.json")
        plugin = next(row["path"].split("/")[1] for row in manifest["files"] if row["path"].startswith("plugins/"))
        (folder / "logs").mkdir(exist_ok=True)
        write_json(folder / "logs" / "serve-check-attempt-0009.json", {"checks": []})
        report = [{"name": f"plugin_test_{plugin}", "state": "passed"}, {"name": "streaming", "state": "passed"}]
        served._keep_measurements(self.store, self.run_id, candidate, self.directory, load_run(self.directory),
                                  manifest, "attempt-0009", report, smoke=True, data=None, plugin_tests=True)
        kept = MeasurementStore(self.store.root / FOLDER)
        check = list(kept.entries("serve-check"))
        from crit.run.checks import verdict
        self.assertEqual((len(check), check[0]["summary"]["status"]), (1, verdict(report)[0]))
        tests = list(kept.entries("plugin-test"))
        self.assertEqual([t["key"]["subject"]["plugin"] for t in tests], [f"plugins/{plugin}"])
        files = [{"path": r["path"], "sha256": r["sha256"]} for r in manifest["files"]]
        other = [dict(r, sha256="0" * 64) if r["path"].startswith(f"plugins/{plugin}/") else r for r in files]
        changed = invalidated(files, other, "a", "b")
        self.assertEqual(changed["plugin_tests_invalidated"], [f"plugins/{plugin}"])
        self.assertEqual(changed["route_measurements"], "invalidated")



class CoreItemsTests(unittest.TestCase):
    """crit run serve --check's items from Core's counters over every load the check served: a compile after load
    fails, and so does a drafting engine that kept none of its drafts."""

    def items(self, *counts):
        from crit.run.checks import core_items
        return {item["name"]: item for item in core_items(list(counts), lambda line: None)}

    def test_a_compile_after_load_fails_the_check(self):
        clean = {"compiles_after_load": {"count": 0, "first": []}}
        self.assertEqual(self.items(clean, clean)["compiles_after_load"]["state"], "passed")
        compiled = {"compiles_after_load": {"count": 2, "first": ["Triton compile of k.prompt(x: *bf16) constexprs "
                                                                  "BLOCK=64", "Triton compile of k.prompt(...)"]}}
        item = self.items(clean, compiled)["compiles_after_load"]
        self.assertEqual(item["state"], "failed")
        self.assertIn("2 kernel compiles or extension builds after load", item["detail"])
        self.assertIn("k.prompt(x: *bf16) constexprs BLOCK=64", item["detail"])
        self.assertEqual(self.items({})["compiles_after_load"]["state"], "unverified")   # an engine Core did not load

    def test_a_reopened_engine_that_decides_otherwise_fails_the_check(self):
        def report(*rows):
            return {"decisions": {"record": None, "decisions": [
                {"plugin": plugin, "name": name, "key": {"device": "gpu", "width": 3}, "choice": choice,
                 "source": source} for plugin, name, choice, source in rows]}}
        # The first open at the run's context and the reopen at the lower one measured the misses path again, and a
        # near-tie went the other way: the reopened engine serves at another speed
        first = report(("expert-offload", "misses", "cpu", "measured"), ("rounds", "width-costs:rate", [1, 2], "measured"))
        reopened = report(("expert-offload", "misses", "link", "measured"),
                          ("rounds", "width-costs:rate", [1, 2], "measured"))
        item = self.items(first, reopened)["decisions_alike"]
        self.assertEqual(item["state"], "failed")
        self.assertIn('expert-offload.misses chose "cpu" at load 1 and "link" at load 2', item["detail"])
        self.assertIn("crit plugins decisions PACKAGE", item["detail"])
        # Alike, but measured, at these loads or by an earlier start here: another machine may part
        kept = report(("expert-offload", "misses", "cpu", "kept"), ("rounds", "width-costs:rate", [1, 2], "recorded"))
        for loads, count, named in (((first, first), 2, "expert-offload.misses (load 1, 2)"),
                                    ((first, kept), 2, "expert-offload.misses (load 1, 2)"),
                                    ((kept, kept), 1, "expert-offload.misses (load 1, 2)")):
            alike = self.items(*loads)["decisions_alike"]
            self.assertEqual(alike["state"], "unverified")
            self.assertIn(f"{count} decisions measured on this machine, not in the package's record: {named}",
                          alike["detail"])
        # A package that has a record hears why it did not answer
        stale = report(("expert-offload", "misses", "cpu", "measured"))
        stale["decisions"]["decisions"][0]["stale"] = "recorded for another engine"
        self.assertIn("The package's record did not answer: recorded for another engine.",
                      self.items(stale, stale)["decisions_alike"]["detail"])
        recorded = report(("expert-offload", "misses", "cpu", "recorded"))
        self.assertEqual(self.items(recorded, recorded)["decisions_alike"]["state"], "passed")
        self.assertEqual(self.items({"decisions": {"decisions": []}})["decisions_alike"]["state"], "passed")
        self.assertEqual(self.items({})["decisions_alike"]["state"], "unverified")
        # A decision keyed otherwise at the lower context (spans: keyed by the context) is no parting
        lower = {"decisions": {"decisions": [{"plugin": "model-template", "name": "spans", "key": {"context": 49152},
                                              "choice": {"c": 0.4}, "source": "recorded"}]}}
        upper = {"decisions": {"decisions": [{"plugin": "model-template", "name": "spans", "key": {"context": 200000},
                                              "choice": {"c": 0.5}, "source": "recorded"}]}}
        self.assertEqual(self.items(upper, lower)["decisions_alike"]["state"], "passed")

    def test_a_decision_that_parts_at_two_contexts_is_named_at_both(self):
        def load(context, choice):
            return {"decisions": {"decisions": [{"plugin": "model-template", "name": "spans",
                                                 "key": {"context": context}, "choice": choice, "source": "measured"}]}}
        item = self.items(load(49152, 1), load(200000, 2), load(49152, 3), load(200000, 4))["decisions_alike"]
        self.assertEqual(item["state"], "failed")
        for said in ("1 at load 1 and 3 at load 3", "2 at load 2 and 4 at load 4"):
            self.assertIn(said, item["detail"])

    def test_a_drafting_engine_that_keeps_none_of_its_drafts_fails_the_check(self):
        def drafts(rounds, accepted, drafted=None):
            return {"drafts": {"requests": 3, "rounds": rounds, "accepted": accepted, "drafted": drafted}}
        self.assertEqual(self.items({})["drafts_accepted"]["state"], "passed")   # no request drafted
        dead = self.items(drafts(200, 0, 600), drafts(85, 0, 255))["drafts_accepted"]
        self.assertEqual(dead["state"], "failed")
        self.assertIn("none of the drafts of 285 decode rounds was accepted (855 proposed)", dead["detail"])
        self.assertEqual(self.items(drafts(10, 0))["drafts_accepted"]["state"], "unverified")   # too few to judge
        working = self.items(drafts(100, 81, 300))["drafts_accepted"]
        self.assertEqual(working["state"], "passed")
        self.assertIn("81 drafts accepted over 100 decode rounds (27% of 300 proposed)", working["detail"])
        self.assertIn("81 drafts accepted over 140 decode rounds",
                      self.items(drafts(100, 81, 300), drafts(40, 0))["drafts_accepted"]["detail"])


    def test_a_step_past_the_arena_or_the_headroom_fails_the_check(self):
        def steps(**counts):
            return {"steps": {"arena": 800 << 20, "steps": 40, "refused": 0, "overflows": 0, "breaches": 0,
                              "least_free": 600 << 20, **counts}}
        self.assertEqual(self.items({})["step_memory"]["state"], "unverified")
        self.assertEqual(self.items(steps(unaccounted="no Core allocator here"))["step_memory"]["state"],
                         "unverified")
        clean = self.items(steps(), steps())["step_memory"]
        self.assertEqual(clean["state"], "passed")
        self.assertIn("80 steps, arena 800 MiB, least free 600 MiB", clean["detail"])
        broken = self.items(steps(), steps(overflows=2, breaches=1, least_free=100 << 20))["step_memory"]
        self.assertEqual(broken["state"], "failed")
        self.assertIn("2 segments past the step arena", broken["detail"])
        self.assertIn("1 segments that left less free than the VRAM headroom", broken["detail"])
        self.assertIn("least free 100 MiB", broken["detail"])
        self.assertIn("refused", self.items(steps(refused=1))["step_memory"]["detail"])
        # A step past the arena names the most each kind of step took, largest first, over every load.
        kinds = self.items(steps(overflows=1, most={"decode": 100 << 20, "prompt": 900 << 20}),
                           steps(most={"prompt": 1200 << 20, "score": 300 << 20}))["step_memory"]["detail"]
        self.assertIn("the most a step took, by kind: prompt 1,200 MiB, score 300 MiB, decode 100 MiB", kinds)
        self.assertNotIn("by kind", clean["detail"])
        # It names what sizes the arena (the warm requests' steps, the model's step_bytes: prefill_chunk rows), and
        # that activations_mib does not
        self.assertIn("Steps past the arena are larger than any step of the load's warm requests", kinds)
        self.assertIn("prefill_chunk rows", kinds)
        self.assertIn("activations_mib is the device memory the load plans for activations before Core measures",
                      kinds)

    def test_a_shortfall_with_every_step_within_the_arena_is_named_outside_it(self):
        # A build raised activations_mib 512 -> 1024: the arena stayed 572 MiB and the least free memory fell 245 ->
        # 126 MiB with no step past the arena. The failure says the memory short is outside the arena.
        outside = self.items({"steps": {"arena": 572 << 20, "steps": 779, "refused": 0, "overflows": 0,
                                        "breaches": 3, "least_free": 185 << 20, "retired": 96 << 20}})["step_memory"]
        self.assertEqual(outside["state"], "failed")
        self.assertIn("Every step stayed within the arena, so the shortfall is outside it", outside["detail"])
        self.assertIn("pools retired with tensors still alive: 96 MiB", outside["detail"])
        self.assertNotIn("Steps past the arena", outside["detail"])

    def test_step_memory_sets_aside_memory_other_programs_took(self):
        # Another program took 200 MiB of the card while the engine served: the device read 237 MiB left after a
        # segment, under the 256 MiB headroom, but by the engine's own use it left 437 MiB.
        mib = 1 << 20

        def steps(segments, at_serve=300 * mib, breaches=None):
            return {"steps": {"headroom": 256 * mib, "arena": 800 << 20, "steps": 40, "refused": 0, "overflows": 0,
                              "breaches": sum(1 for left, _ in segments if left < 256 * mib) if breaches is None
                              else breaches, "least_free": min(left for left, _ in segments),
                              "segment_memory": [[left, other] for left, other in segments],
                              "outside_at_serve": at_serve}}
        other_program = self.items(steps([(600 * mib, 300 * mib), (237 * mib, 500 * mib)]))["step_memory"]
        self.assertEqual(other_program["state"], "passed", other_program["detail"])
        self.assertIn("least free 437 MiB", other_program["detail"])
        self.assertIn("memory outside the engine held 300 to 500 MiB", other_program["detail"])
        self.assertIn("1 segments left less than the headroom by the device's reading", other_program["detail"])
        # the outside memory flat: the engine's own segment broke the headroom, as before
        own = self.items(steps([(600 * mib, 300 * mib), (237 * mib, 300 * mib)]))["step_memory"]
        self.assertEqual(own["state"], "failed")
        self.assertIn("1 segments that left less free than the VRAM headroom", own["detail"])
        self.assertIn("least free 237 MiB", own["detail"])
        # a Core that keeps no readings (or cut them): judged by the device's counts
        old = steps([(237 * mib, 500 * mib)])
        old["steps"].pop("segment_memory")
        self.assertEqual(self.items(old)["step_memory"]["state"], "failed")
        cut = steps([(237 * mib, 500 * mib)])
        cut["steps"]["segment_memory_cut"] = True
        self.assertEqual(self.items(cut)["step_memory"]["state"], "failed")


class StartItemTests(unittest.TestCase):
    """start_time: every engine start the check served, as crit serve's status reports it (crit_api.host's
    start_report), read into Served.starts once per load."""

    @staticmethod
    def start(seconds, cold):
        core = {"seconds": seconds - 1, "phases": {"plugins": seconds - 2, "warm": 1.0},
                "plugins": {"model-template": seconds - 3}, "built": {"triton": 3 if cold else 0}, "cold": cold}
        return {"seconds": seconds, "process_seconds": 1.0, "model_files_seconds": 0.0, "engine_seconds": seconds - 1,
                "model_reused": False, "cold": cold, "core": core}

    def test_a_warm_start_past_its_budget_fails_and_a_cold_one_is_only_reported(self):
        from crit.run.checks import start_item
        logged = []
        item = start_item([self.start(240.0, True), self.start(12.0, False)], logged.append)
        self.assertEqual(item["state"], "passed")
        self.assertEqual((item["cold"]["seconds"], item["warm"]["seconds"]), (240.0, 12.0))
        self.assertIn("cold start 240.0 s from launch (239.0 s loading), cold, built 3 triton", item["detail"])
        self.assertIn("within the 30 s budget", item["detail"])
        self.assertTrue(logged[0].startswith("serve check start_time: passed"))
        slow = start_item([self.start(12.0, False), self.start(61.0, False)], logged.append)   # the slowest judged
        self.assertEqual((slow["state"], slow["warm"]["seconds"]), ("failed", 61.0))
        self.assertIn("over its 30 s budget", slow["detail"])
        self.assertEqual(start_item([self.start(61.0, False)], logged.append, budget=90)["state"], "passed")

    def test_a_start_with_much_to_read_is_judged_by_the_budget_core_gave_it(self):
        from crit.run.checks import start_item
        large = self.start(65.0, False)
        large["core"].update(file_bytes=63 << 30, budget_seconds=77.0)
        item = start_item([large], lambda line: None)
        self.assertEqual((item["state"], item["budget_seconds"]), ("passed", 77.0))
        self.assertIn("within the 77 s budget (63 GiB read from files)", item["detail"])
        both = start_item([large, self.start(40.0, False)], lambda line: None)   # past its own budget, not the longest
        self.assertEqual((both["state"], both["warm"]["seconds"], both["budget_seconds"]), ("failed", 40.0, 30.0))

    def test_without_a_warm_start_the_time_is_unverified(self):
        from crit.run.checks import start_item
        self.assertEqual(start_item([], lambda line: None)["state"], "unverified")
        only_cold = start_item([self.start(240.0, True)], lambda line: None)
        self.assertEqual(only_cold["state"], "unverified")
        self.assertIn("cold start 240.0 s", only_cold["detail"])

    def test_served_keeps_each_load_s_start(self):
        found = served.Served.__new__(served.Served)
        found.starts = []

        class Engine:
            def __init__(self, status):
                self.status = lambda: status
        found.started(Engine({"start": self.start(9.0, False)}))
        found.started(Engine({}))   # an external engine reports none
        found.started(Engine(None))
        self.assertEqual([start["seconds"] for start in found.starts], [9.0])


class WarmedTests(unittest.TestCase):
    """ServedEngine.warmed: a served engine (its round captures and some warm requests after it opened, telemetry
    load.warming) is measured once they are done, as a user's later requests find it."""

    def warmed(self, telemetry, **options):
        """ServedEngine.warmed of an engine whose telemetry reports are telemetry()'s."""
        engine = ServedEngine.__new__(ServedEngine)
        engine.telemetry = lambda candidate_id=None: telemetry()
        return engine.warmed(**{"poll": 0, **options})

    def test_waits_while_the_engine_warms_and_not_for_one_that_cannot_say(self):
        reports = [{"load": {"warming": True}}, {"load": {"warming": True}}, {"load": {"warming": False}},
                   {"load": {"warming": True}}]

        self.assertTrue(self.warmed(lambda: reports.pop(0)))
        self.assertEqual(len(reports), 1, "it read until the engine had warmed, and no further")
        silent = []
        self.assertTrue(self.warmed(lambda: silent.append(None)))
        self.assertEqual(len(silent), 3)
        self.assertTrue(self.warmed(lambda: {"load": {}}))   # an engine that captured in its load

    def test_an_engine_that_never_ends_warming_is_measured_at_the_bound(self):
        self.assertFalse(self.warmed(lambda: {"load": {"warming": True}}, seconds=0))
        found = served.Served.__new__(served.Served)
        logged = []
        found.log = logged.append
        found.warmed(SimpleNamespace(warmed=lambda: False))
        self.assertIn("still captures its rounds", logged[0])


class CloseItemTests(unittest.TestCase):
    """close_returns_memory: every engine close a check made in the resident host, as crit serve reports each one
    (last_close), read into Served.closes once per close."""

    def test_a_close_that_kept_memory_fails_the_check_and_one_judged_close_passes_it(self):
        from crit.run.checks import close_item
        passed = {"returned": True, "judged": True, "message": "returned", "close": 1}
        kept = {"returned": False, "judged": True, "close": 2,
                "message": "4 captured graph(s) alive (core/graphs), held by StepEngine.rounds"}
        self.assertEqual(close_item([passed], lambda line: None)["state"], "passed")
        item = close_item([passed, kept], lambda line: None)
        self.assertEqual(item["state"], "failed")
        self.assertIn("1 of 2 engine closes did not return their memory; the first: 4 captured graph(s)", item["detail"])
        unjudged = {"returned": None, "judged": False, "message": "not judged: 1 other engine(s) are open", "close": 1}
        self.assertEqual(close_item([unjudged], lambda line: None)["state"], "unverified")
        self.assertEqual(close_item([], lambda line: None)["state"], "unverified")

    def test_served_reads_each_close_once_and_logs_one_that_kept_memory(self):
        logged = []
        found = served.Served.__new__(served.Served)
        found.closes, found.log = [], logged.append

        class Engine:
            close = None

            def last_close(self):
                return self.close
        engine = Engine()
        self.assertIsNone(found.closed(engine))   # no close yet
        engine.close = {"returned": True, "judged": True, "message": "returned", "close": 1}
        found.closed(engine, 8192)
        found.closed(engine, 4096)   # a reload that failed before it closed the engine: the same close
        engine.close = {"returned": False, "judged": True, "message": "elastic range a/b is open", "close": 2}
        found.closed(engine)
        self.assertEqual([(c["close"], c["reopened_at"]) for c in found.closes], [(1, 8192), (2, None)])
        self.assertEqual(logged, ["crit serve: the closed engine did not return its memory: elastic range a/b is open"])


class HostTests(unittest.TestCase):
    def test_crit_run_reloads_each_engine_in_a_host_of_its_own_unless_asked_for_one_host(self):
        # one engine, one process where crit run reloads engines; --same-host keeps one host for the command
        from unittest import mock
        from crit.run import cli
        self.assertIs(served.Served.one_process, True)
        self.addCleanup(setattr, served.Served, "one_process", True)
        with mock.patch.object(cli, "act", lambda command, args: 0):
            cli.main(["--same-host", "--id", "run-x", "show"])
        self.assertIs(served.Served.one_process, False)


class ReopenTests(unittest.TestCase):
    def test_a_reopen_closes_the_engine_first_also_at_the_same_context(self):
        # The host keeps an engine whose spec it already holds, so a reopen at the same context and configuration
        # (the preflight's reopen_same_context) closes it first: Core judges that close, and the reload builds it again.
        import threading
        from crit_api.engine import ServedEngine
        calls = []

        class Runtime:
            def status(self):
                return {"engine": {"candidate_id": "c"}}

            def call(self, action, payload, stop, timeout, **_):
                calls.append(action)
                return {"status": "completed", "error": None}
        engine = ServedEngine.__new__(ServedEngine)
        engine.lock, engine.closed, engine._stopping = threading.RLock(), False, threading.Event()
        engine.attempt, engine.specs, engine.runtime, engine.timeout = "attempt-0001", {}, Runtime(), 5
        engine.context_tokens = engine.configuration = None
        engine.spec = lambda candidate_id=None: {"candidate_id": "c"}
        engine._load_default = lambda spec, stop: calls.append("load")
        engine.reopen(None)
        self.assertEqual(calls, ["close", "load"])


class EvalCloseTests(unittest.TestCase):
    def test_evals_close_of_a_served_engine_closes_it_in_the_host_and_returns_cores_report(self):
        # crit run eval: Eval's lower-context round reads the close of the engine it opened (context.lower.close),
        # which crit serve's host makes and Core judges; an external candidate's close says nothing.
        import threading
        from crit.run.evaluation import EvalEngines, Opening
        logged = []
        found = EvalEngines.__new__(EvalEngines)
        found.closes, found.log, found.lock = [], logged.append, threading.Lock()
        kept = {"returned": False, "judged": True, "message": "4 captured graph(s) alive", "close": 1}

        class Engine:
            closed_in_host = 0

            def close_engine(self):
                self.closed_in_host += 1
                return kept

            def last_close(self):
                return kept if self.closed_in_host else None
        engine = Engine()
        found.current = (engine, object())
        report = found.close_report()
        self.assertEqual(engine.closed_in_host, 1)
        self.assertEqual((report["returned"], report["message"]), (False, "4 captured graph(s) alive"))
        self.assertEqual(found.closes, [report])
        self.assertIn("did not return its memory", logged[-1])
        found.current = None
        self.assertIsNone(found.close_report())   # nothing served: nothing closed
        self.assertIsNone(Opening.close_report(found))


class PlanKvTests(unittest.TestCase):
    """A plan's kv_bytes_per_token is checked against the engine's facts at its first serve check."""

    def test_a_plan_that_budgets_another_kv_is_refused_and_a_plan_states_a_positive_figure(self):
        from crit.run import plans
        from crit.run.checks import plan_kv
        required = dict.fromkeys(plans.FIELDS)
        for wrong in (0, 12288.5, "12288"):
            with self.assertRaisesRegex(ValueError, "kv_bytes_per_token is the device bytes"):
                plans._fields({**required, "kv_bytes_per_token": wrong})
        # The build's recon priced FP8 at 12,288 bytes a token; the engine served BF16 and indexer keys at 29,952.
        state, detail = plan_kv(12288, {"kv_bytes_per_token": 29952})
        self.assertEqual(state, "failed")
        self.assertIn("29,952 bytes a token, the candidate's plan budgeted 12,288 (2.44x)", detail)
        self.assertEqual(plan_kv(29952, {"kv_bytes_per_token": 29952})[0], "passed")
        self.assertEqual(plan_kv(29952, {})[0], "failed")



class FallbackTests(unittest.TestCase):
    """serve --check refuses a candidate whose engine facts record a fallback its plan does not name."""

    FACTS = {"kernels": {"grouped-experts": {"source": "fallback", "reason": "RuntimeError: nvcc not found"},
                         "row-ops:untuned": {"source": "fallback", "reason": "a shape it does not cover"},
                         "decode-gemv": {"source": "tuned"}},
             "plain_steps": {"rounds": ["moe-experts in experts does not provide rounds:experts"]}}

    def test_an_unplanned_fallback_fails_and_a_named_one_passes(self):
        from crit.run.checks import fallbacks
        state, detail = fallbacks(None, self.FACTS)
        self.assertEqual(state, "failed")
        self.assertIn("kernel grouped-experts runs its fallback (RuntimeError: nvcc not found)", detail)
        self.assertIn("kernel row-ops:untuned runs its fallback", detail)
        self.assertIn("the rounds run through the model's step() (moe-experts", detail)
        self.assertNotIn("decode-gemv", detail)
        # Naming the kernel (by its id, the untuned record too) and the path passes, and says what it takes.
        planned = {"kernels": {"grouped-experts": "no kernel for this format yet", "row-ops": "a shape it lacks"},
                   "plain_steps": {"rounds": "the experts' file tier cannot be captured"}}
        state, detail = fallbacks(planned, self.FACTS)
        self.assertEqual(state, "passed", detail)
        self.assertIn("kernel grouped-experts", detail)
        # One left out still fails, naming only it.
        state, detail = fallbacks({"kernels": planned["kernels"]}, self.FACTS)
        self.assertEqual(state, "failed")
        self.assertNotIn("grouped-experts", detail)
        self.assertEqual(fallbacks(None, {"kernels": {"decode-gemv": {"source": "built"}}})[0], "passed")
        self.assertEqual(fallbacks(None, {})[0], "passed")

    def test_a_plan_names_its_fallbacks_each_with_why(self):
        from crit.run import plans
        required = dict.fromkeys(plans.FIELDS)
        # A well-formed field passes its own check: the next check refused is the empty skeleton's decision.
        with self.assertRaisesRegex(ValueError, "decision is build or stop"):
            plans._fields({**required, "fallbacks": {
                "kernels": {"grouped-experts": "no kernel for MXFP4 yet"},
                "plain_steps": {"prompts": "the indexer plans a chunk on the host"}}})
        for wrong in ({}, {"kernel": {"a": "b"}}, {"kernels": {}}, {"plain_steps": {"decode": "why"}},
                      {"kernels": {"grouped-experts": ""}}, ["grouped-experts"]):
            with self.assertRaisesRegex(ValueError, "fallbacks", msg=wrong):
                plans._fields({**required, "fallbacks": wrong})


if __name__ == "__main__":
    unittest.main()
