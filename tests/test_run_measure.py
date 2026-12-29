"""crit run measure: the run's cases measured on a packaged candidate through crit serve, under a benchmark
reservation."""
import contextlib
from datetime import timedelta
import ctypes
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from support.runs import RunFixture, timestamp_for_test
from support.serve import RECIPE, scripted_package, scripted_serving
from support.runs import ROOT
from crit.process.ownership import process_identity
from crit.run import attempt as run_attempt, measure
from crit.run.records import candidate_projection, digest, file_sha, now, read_json

# A resident chat adapter whose prompt is one token per character of its messages and whose greedy reply is one "x"
# per token, three tokens per decode round. A message starting "early" ends after 40 tokens, one starting "hold"
# decodes until it is cancelled. Every request writes the host's process id and the sampling it got next to the model.
ADAPTER = r'''
import json
import os
import time
from pathlib import Path

class Engine:
    def __init__(self, context):
        self.weights = context.host('model.fixture')

    def generate(self, request, cancellation):
        return self.generate_stream(request, cancellation, lambda piece: None)

    def generate_stream(self, request, cancellation, emit):
        Path(request['model_path']).with_name('host.pid').write_text(str(os.getpid()))
        Path(request['model_path']).with_name('sampling.json').write_text(json.dumps(request.get('sampling')))
        content = request['messages'][-1]['content']
        n = request['limits']['max_output_tokens']
        n = min(n, 40) if content.startswith('early') else n
        for i in range(1 << 30 if content.startswith('hold') else n):
            cancellation.check()
            time.sleep(.002)
            emit('x')
        prompt = sum(len(m['content']) for m in request['messages'])
        return dict(schema_version=1, record_kind='chat_response',
                    **{k: request[k] for k in ('request_id', 'candidate_id', 'package_sha256')}, assistant='x' * n,
                    telemetry=dict(prompt_tokens=prompt, output_tokens=n, prefill_tokens=prompt, prefill_ms=1,
                                   decode_tokens=n - 1, decode_ms=2 * n, ttft_ms=1, missing={},
                                   decode_rounds=-(-(n - 1) // 3)))

    def reset(self):
        pass

    def close(self):
        pass

def create_engine(context):
    return Engine(context)
'''
SERVED = ["prefill", "decode", "chat-json-v1", "chat-resident-v1", "chat-stream-v1", "chat-sampling-temperature-v1"]


class MeasureFixture(RunFixture):
    # served() leaves the candidate with a passed serve --check and a completed Eval, where a measurement starts;
    # a test that runs serve --check or Eval itself sets it False
    evaluated = True

    content = "x" * 512  # the case's message: the workload's 512 prompt tokens

    def setUp(self):
        super().setUp()
        self.runtime = self.root / "runtime"
        environment = patch.dict(os.environ, {"CRIT_ENGINE_LOCK": "off", "CRIT_RUNTIME_DIRECTORY": str(self.runtime)})
        environment.start()
        self.addCleanup(environment.stop)
        self.case = {"messages": [{"role": "user", "content": self.content}]}

    def resolve(self):
        path = self.directory / "captured/case-0001/request.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.case), encoding="utf-8")
        self.resolved = self.store.freeze_inputs(self.run_id, {"hardware_manifest": {"device": "host fixture"},
            "environment_manifest": {"benchmark": "synthetic"}, "case_manifests": {"case-0001": [
                {"path": "captured/case-0001/request.json", "bytes": path.stat().st_size, "sha256": file_sha(path)}]}})

    def served(self, adapter=ADAPTER, capabilities=SERVED, checks=True):
        """A packaged candidate whose package serves `adapter`; with `checks`, its checks recorded and passed, as
        crit run ... check --from-eval leaves them before measure."""
        earlier = getattr(self, "record", None)   # a later candidate plans from the one whose Eval it follows
        self.record = self.candidate(**({"parent_candidate_id": earlier["candidate_id"]} if earlier else {}))
        candidate = self.record["candidate_id"]
        scripted_serving(self, capabilities)
        package = scripted_package(self.root / ("package-" + candidate), adapter)
        self.manifest = self.store.package(self.run_id, candidate, package, RECIPE)
        if self.evaluated:   # a measurement starts on a completed Eval (crit.run.state)
            self.eval_completed(candidate)
        if checks:
            self.checks(self.record, self.manifest)
        self.folder = self.directory / "candidates" / candidate
        return candidate

    def attempts(self):
        """The operations of the candidate's attempts, in order."""
        return [read_json(path).get("operation") for path in sorted(self.folder.glob("attempts/*/reservation.json"))]

    def attempt(self):
        """The candidate's newest attempt's result (a measurement's follows the Eval served() leaves before it)."""
        return read_json(sorted(self.folder.glob("attempts/attempt-*"))[-1] / "result.json")

    def benchmarks(self):
        return list((self.folder / "benchmarks").glob("*.json"))


class RunMeasureTests(MeasureFixture, unittest.TestCase):
    def test_measure_serves_the_candidate_and_records_one_benchmark_per_case(self):
        candidate = self.served()
        pids, sample = set(), measure.process_rss

        def rss(pid):
            pids.add(pid)
            return sample(pid)
        with patch.object(measure, "process_rss", rss):
            (record,) = measure.measure(self.store, self.run_id, candidate)
        workload = self.run["spec"]["cases"][0]["workload"]
        for key in ("prefill_tps", "decode_tps", "request_ms", "ttft_ms", "load_ms", "accepted_tokens_per_round"):
            self.assertEqual(len(record["metrics"][key]["samples"]), workload["repetitions"], key)
        # crit serve's telemetry: 128 output tokens over 43 decode rounds.
        self.assertEqual(record["metrics"]["accepted_tokens_per_round"]["samples"], [128 / 43] * 3)
        self.assertEqual(record["extensions"], {"measured_by": "crit run measure", "served_by": "crit serve",
                                                "attempt_id": "attempt-0002", "output_tokens": [128] * 3,
                                                "sampling": {"temperature": 1.0}})
        for key in ("peak_vram_bytes", "minimum_free_vram_bytes", "peak_ram_bytes", "minimum_free_ram_bytes"):
            self.assertTrue(key in record["metrics"] or key in record["missing_metrics"], key)
        if sys.platform.startswith("linux") or os.name == "nt":
            self.assertIn("peak_ram_bytes", record["metrics"])
        # Memory is the resident host's, where the engine runs, not this process's.
        host = int((self.root / "host.pid").read_text())
        self.assertNotEqual(host, os.getpid())
        self.assertEqual(pids, {host})
        attempt = self.attempt()
        self.assertEqual((attempt["outcome"], attempt["cleanup_settled"]), ("completed", True))
        log = attempt["logs"][0]
        self.assertEqual(log["path"], f"candidates/{candidate}/logs/measure-attempt-0002.log")
        logged = (self.directory / log["path"]).read_text()
        self.assertIn(f"crit serve: loading {candidate} at 8,192 tokens of context", logged)
        self.assertIn("case-0001 rep 3: ttft", logged)
        self.assertTrue(logged.endswith("crit serve: stopped\n"))
        self.assertFalse((self.runtime / "owner.json").exists())
        view = self.store.get(self.run_id)
        self.assertEqual(view["errors"], [])
        self.assertEqual([s["benchmark_id"] for s in view["candidates"][0]["series"]], [record["benchmark_id"]])

    def test_a_captured_requests_sampling_is_sent_and_recorded(self):
        self.case.update(temperature=0.7, top_p=0.9, seed=3)
        candidate = self.served(capabilities=SERVED + ["chat-sampling-top-p-v1", "chat-sampling-seed-v1"])
        (record,) = measure.measure(self.store, self.run_id, candidate)
        self.assertEqual(record["extensions"]["sampling"], {"temperature": 0.7, "top_p": 0.9, "seed": 3})
        self.assertEqual(json.loads((self.root / "sampling.json").read_text()),
                         {"temperature": 0.7, "top_p": 0.9, "seed": 3})

    def test_a_request_without_sampling_decodes_at_the_runs_eval_sampling(self):
        # Decode speed is sampled decode: a captured request that names no temperature takes the sampled suite's
        # sampling recon.json records for the run, never temperature 0.
        self.assertEqual(measure.run_sampling(self.directory), {"temperature": 1.0})   # no recon.json
        candidate = self.served(capabilities=SERVED + ["chat-sampling-top-p-v1"])
        with patch.object(measure, "read_json", side_effect=lambda path, **kw: (
                {"gathered": {"eval_sampling": {"settings": {"temperature": 0.6, "top_p": 0.95}}}}
                if Path(path).name == "recon.json" else read_json(path, **kw))):
            (record,) = measure.measure(self.store, self.run_id, candidate)
        self.assertEqual(record["extensions"]["sampling"], {"temperature": 0.6, "top_p": 0.95})
        self.assertNotIn("comparison_only", record["extensions"])

    def test_a_greedy_captured_request_is_recorded_comparison_only(self):
        self.case.update(temperature=0)
        candidate = self.served()
        (record,) = measure.measure(self.store, self.run_id, candidate)
        self.assertEqual(record["extensions"]["sampling"], {"temperature": 0})
        self.assertEqual(record["extensions"]["comparison_only"], measure.GREEDY_COMPARISON_ONLY)
        logged = (self.directory / self.attempt()["logs"][0]["path"]).read_text()
        self.assertIn("recorded comparison-only", logged)

    def test_a_captured_requests_template_variables_are_sent_and_recorded(self):
        self.case.update(chat_template_kwargs={"enable_thinking": True})
        adapter = ADAPTER.replace("Path(request['model_path']).with_name('sampling.json').write_text(json.dumps(request.get('sampling')))",
                                  "Path(request['model_path']).with_name('template.json').write_text(json.dumps(request.get('template_kwargs')))")
        candidate = self.served(adapter, SERVED + ["chat-template-kwargs-v1", "chat-template-enable-thinking-v1"])
        (record,) = measure.measure(self.store, self.run_id, candidate)
        self.assertEqual(record["extensions"]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(json.loads((self.root / "template.json").read_text()), {"enable_thinking": True})

    def test_a_sealed_candidate_is_refused_before_any_reservation(self):
        candidate = self.served()
        self.store.seal(self.run_id, candidate, "built")
        with self.assertRaisesRegex(ValueError, "Sealed candidate is immutable"):
            measure.measure(self.store, self.run_id, candidate)
        self.assertEqual(self.attempts(), ["eval"])   # no measurement was reserved

    def test_the_deadline_stops_the_served_engine_and_settles_a_timeout(self):
        self.case["messages"][0]["content"] = "hold" + "x" * 508
        candidate = self.served()
        with self.assertRaisesRegex(ValueError, "Measurement timed_out: The measurement passed its reserved deadline"):
            measure.measure(self.store, self.run_id, candidate, seconds=3)
        self.assertEqual((self.attempt()["outcome"], self.attempt()["cleanup_settled"]), ("timed_out", True))
        self.assertEqual(self.benchmarks(), [])
        self.assertFalse((self.runtime / "owner.json").exists())

    def test_waiting_for_the_engine_lock_consumes_the_reservation_without_serving(self):
        from test_machine_lock import HOLD
        candidate = self.served()
        with patch.dict(os.environ, {"CRIT_ENGINE_LOCK": str(self.root / "engine.lock"),
                                     "CRIT_ENGINE_LEASE": "off", "CRIT_ENGINE_LOCK_HELD": ""}):
            holder = subprocess.Popen([sys.executable, "-B", "-c", HOLD, "3", str(ROOT / "inference/core/python")],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(holder.stdout.readline().strip(), "held")
                with patch("crit_api.engine.ServedEngine.open", side_effect=AssertionError("served while waiting")):
                    with self.assertRaisesRegex(ValueError, "Measurement timed_out: Engine lock acquisition"):
                        measure.measure(self.store, self.run_id, candidate, seconds=.1)
            finally:
                holder.stdin.close()   # the holder releases the lock and exits (test_machine_lock.HOLD)
                holder.wait(timeout=10)
                holder.stdout.close()
        self.assertEqual((self.attempt()["outcome"], self.attempt()["cleanup_settled"]), ("timed_out", True))

    def test_an_interruption_is_settled_and_propagated(self):
        candidate = self.served()
        with patch.object(measure, "_request", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                measure.measure(self.store, self.run_id, candidate)
        self.assertEqual((self.attempt()["outcome"], self.attempt()["cleanup_settled"]), ("interrupted", True))
        self.assertFalse((self.runtime / "owner.json").exists())

    def test_a_failed_engine_cleanup_is_never_recorded_as_settled(self):
        from crit_api.engine import ServedEngine
        candidate = self.served()
        close = ServedEngine.close

        def failing(engine):
            close(engine)
            raise RuntimeError("synthetic cleanup failure")
        with patch.object(ServedEngine, "close", failing):
            with self.assertRaisesRegex(ValueError, "Measurement failed: .*synthetic cleanup failure"):
                measure.measure(self.store, self.run_id, candidate)
        attempt = self.attempt()
        self.assertEqual((attempt["outcome"], attempt["cleanup_settled"], attempt["logs"]), ("failed", False, []))
        self.assertEqual(self.benchmarks(), [])
        self.assertTrue((self.folder / "logs/measure-attempt-0002.log").is_file())

    def test_a_late_completion_settles_as_a_timeout_and_records_no_benchmark(self):
        candidate = self.served()

        def after_deadline():
            reservation = read_json(self.folder / "attempts/attempt-0002/reservation.json")
            return (timestamp_for_test(reservation["deadline_at"])
                    + timedelta(seconds=1)).isoformat()
        with patch.object(run_attempt, "now", after_deadline):   # the attempt settles at this time
            with self.assertRaisesRegex(ValueError, "timed_out"):
                measure.measure(self.store, self.run_id, candidate)
        self.assertEqual((self.attempt()["outcome"], self.attempt()["cleanup_settled"]), ("timed_out", True))
        self.assertEqual(self.benchmarks(), [])

    def test_the_command_prints_the_recorded_benchmarks(self):
        from crit.run.cli import main
        candidate = self.served()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = main(["--root", str(self.store.root), "--id", self.run_id, "measure", "--candidate", candidate])
        self.assertEqual(code, 0)
        (printed,) = json.loads(out.getvalue())
        self.assertEqual(printed["extensions"]["served_by"], "crit serve")


class MeasureChecksTests(MeasureFixture, unittest.TestCase):
    """measure measures a candidate whose recorded checks let its benchmarks qualify and refuses the others before any
    reservation: a benchmark binds the checks recorded before it, and one that does not qualify keeps the candidate
    from ever being eligible."""

    def check(self, gate, status="passed", evidence_level="artifact_verified"):
        """A check of the case, as crit run ... check --from-eval records it."""
        path = self.folder / "checks/raw" / f"{gate}-{status}-{evidence_level}.fixture"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic {gate} result", encoding="utf-8")
        return self.store.append(self.run_id, self.record["candidate_id"], "check", {
            "case_id": "case-0001", "package_sha256": digest(self.manifest), "gate": gate,
            "criteria_sha256": digest(self.run["spec"]["correctness"]), "status": status,
            "rationale": "Synthetic fixture outcome",
            "evidence": [{"path": path.relative_to(self.directory).as_posix(), "sha256": file_sha(path)}],
            "evidence_level": evidence_level, "recorded_at": now()})["check_id"]

    def refused(self, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            measure.measure(self.store, self.run_id, self.record["candidate_id"])
        self.assertEqual(self.attempts(), ["eval"])   # the Eval it was measured after, and no measurement
        self.assertEqual(self.benchmarks(), [])

    def test_measure_refuses_a_candidate_until_its_checks_are_recorded(self):
        candidate = self.served(checks=False)
        self.refused("^crit run measure refuses candidate-0001: its benchmarks would stay exploratory, since case-0001 "
                     "has no arithmetic check; case-0001 has no resources check\\. "
                     "Record its checks first: crit run \\.\\.\\. check --candidate candidate-0001 --from-eval records "
                     "the arithmetic, functional and resources checks of every case from its completed Eval \\(crit run "
                     "\\.\\.\\. eval --candidate candidate-0001\\), then measure\\. To measure it anyway \\(telemetry, "
                     "memory\\), pass --exploratory: a benchmark that does not qualify keeps candidate-0001 from ever "
                     "being eligible$")
        self.check("arithmetic")
        self.check("functional")
        self.refused("since case-0001 has no resources check\\. Record its checks first")
        # A benchmark binds each gate's latest check: a reported one, in a run that requires artifact_verified evidence,
        # until a verified one follows it.
        self.check("resources", evidence_level="reported")
        self.refused("since resources check check-0004 \\(case-0001\\) is reported, the run requires artifact_verified "
                     "evidence\\. Record its checks first")
        self.check("resources")
        (record,) = measure.measure(self.store, self.run_id, candidate)
        self.assertEqual([Path(ref["path"]).stem for ref in record["checks"]], ["check-0002", "check-0003", "check-0005"])
        series = candidate_projection(self.directory, self.run, candidate)["series"][0]
        self.assertEqual((series["gates"]["arithmetic"], series["gates"]["functional"]), ("passed", "passed"))

    def test_a_check_that_did_not_pass_keeps_the_candidate_from_eligibility(self):
        self.served(checks=False)
        self.check("arithmetic", "failed")
        self.check("functional")
        self.check("resources", "unverified")
        lasting = ("since arithmetic check check-0002 \\(case-0001\\) failed; resources check check-0004 \\(case-0001\\) "
                   "unverified\\. No later record undoes that, so candidate-0001 cannot become eligible: seal it built "
                   "\\(crit run \\.\\.\\. seal --candidate candidate-0001 --lifecycle built\\) and build the fix "
                   "as a new candidate \\(its plan repairs a failed check with a requirement lever serving "
                   "check:arithmetic\\)\\. To measure it anyway")
        self.refused(lasting)
        self.check("arithmetic")   # a later pass undoes neither
        self.check("resources")
        self.refused(lasting)

    def test_an_earlier_benchmark_below_the_headroom_keeps_later_ones_exploratory(self):
        candidate = self.served()
        data = self.benchmark_data(self.manifest, [])
        data["metrics"]["minimum_free_vram_bytes"]["samples"] = [0, 0, 0]
        self.store.append(self.run_id, candidate, "benchmark", data)
        with self.assertRaisesRegex(ValueError, "since benchmark-0001 \\(case-0001\\) failed resources: its free memory "
                                                "is below the run's headroom or unmeasured\\. No later record undoes "
                                                "that, so candidate-0001 cannot become eligible: seal it built "
                                                "\\(crit run \\.\\.\\. seal --candidate candidate-0001 --lifecycle "
                                                "built\\) and build the fix as a new candidate\\. To measure"):
            measure.measure(self.store, self.run_id, candidate)

    def test_exploratory_measures_anyway_and_its_benchmarks_stay_exploratory(self):
        from crit.run.cli import main
        candidate = self.served(checks=False)
        command = ["--root", str(self.store.root), "--id", self.run_id, "measure", "--candidate", candidate]
        errors = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
            self.assertEqual(main(command), 1)
        self.assertIn("ERROR: crit run measure refuses candidate-0001", errors.getvalue())
        self.assertIn("crit run ... check --candidate candidate-0001 --from-eval", errors.getvalue())
        (record,) = measure.measure(self.store, self.run_id, candidate, exploratory=True)
        # it binds the one check recorded before it: serve --check's functional check
        self.assertEqual([Path(ref["path"]).stem for ref in record["checks"]], ["check-0001"])
        (series,) = candidate_projection(self.directory, self.run, candidate)["series"]
        self.assertEqual(series["qualification"], "exploratory")
        logged = (self.folder / "logs/measure-attempt-0002.log").read_text()
        self.assertIn("crit run measure --exploratory: the benchmarks stay exploratory, since case-0001 has no "
                      "arithmetic check", logged)
        errors = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
            self.assertEqual(main(command + ["--exploratory"]), 0)
        self.assertIn("warning: benchmark-0002 is exploratory and cannot make candidate-0001 eligible", errors.getvalue())


class EarlyReplyTests(MeasureFixture, unittest.TestCase):
    content = "early" + "x" * 507

    def test_a_reply_that_ends_early_is_measured_on_its_tokens(self):
        candidate = self.served()
        (record,) = measure.measure(self.store, self.run_id, candidate)
        self.assertEqual(record["extensions"]["output_tokens"], [40] * 3)
        self.assertEqual(record["metrics"]["accepted_tokens_per_round"]["samples"], [40 / 13] * 3)
        self.assertEqual(len(record["metrics"]["decode_tps"]["samples"]), 3)
        logged = (self.folder / "logs/measure-attempt-0002.log").read_text()
        self.assertIn("the reply ended after 40 of 128 tokens", logged)


class PromptMismatchTests(MeasureFixture, unittest.TestCase):
    content = "x" * 500

    def test_a_prompt_crit_serve_counts_differently_fails_naming_both_counts(self):
        candidate = self.served()
        with self.assertRaisesRegex(ValueError, "Measurement failed: ValueError: case-0001: crit serve rendered the "
                                                "case's messages as 500 prompt tokens, the workload has 512"):
            measure.measure(self.store, self.run_id, candidate)
        self.assertEqual((self.attempt()["outcome"], self.attempt()["cleanup_settled"]), ("failed", True))
        self.assertEqual(self.benchmarks(), [])


class UncapturedCaseTests(MeasureFixture, unittest.TestCase):
    def test_a_case_without_a_chat_request_is_refused_before_any_reservation(self):
        self.case = {"ids": list(range(512))}
        candidate = self.served()
        with self.assertRaisesRegex(ValueError, "No retained chat request for the case"):
            measure.measure(self.store, self.run_id, candidate)
        self.assertEqual(self.attempts(), ["eval"])   # no measurement was reserved


class HostMemoryTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux") or os.name == "nt", "no process memory reader here")
    def test_another_process_resident_memory_is_read_until_it_exits(self):
        child = subprocess.Popen([sys.executable, "-B", "-c", "import sys; print(flush=True); sys.stdin.read()"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            child.stdout.readline()  # the interpreter has started
            self.assertGreater(measure.process_rss(child.pid), 1 << 20)
        finally:
            child.stdin.close()
            child.wait(timeout=10)
            child.stdout.close()
        self.assertIsNone(measure.process_rss(child.pid))  # Popen still holds its handle to the exited child


class MeasureCliTests(MeasureFixture, unittest.TestCase):
    def test_cli_interrupt_retires_the_resident_host_and_settles_the_attempt(self):
        signals = ("CTRL_C_EVENT",) if os.name == "nt" else (signal.SIGINT, signal.SIGTERM)
        for signum in signals:
            with self.subTest(signal=signum):
                marker = self.root / f"loading-{len(list(self.root.glob('loading-*')))}.json"
                # The engine never finishes loading: the command is interrupted while crit serve loads it.
                candidate = self.served("import json, os, time\nfrom pathlib import Path\n"
                                        "def create_engine(context):\n"
                                        # Written whole, then renamed: the test reads it the moment it exists.
                                        f"    Path({str(marker) + '.part'!r}).write_text(json.dumps({{'pid': os.getpid()}}))\n"
                                        f"    os.replace({str(marker) + '.part'!r}, {str(marker)!r})\n"
                                        "    time.sleep(60)\n")
                options = {}
                if os.name == "nt":
                    # Children inherit an ignored Ctrl+C even with a new console, and CI
                    # runners start tests that way, so re-enable it before the launch.
                    ctypes.WinDLL("kernel32").SetConsoleCtrlHandler(None, False)
                    startup = subprocess.STARTUPINFO()
                    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                    startup.wShowWindow = subprocess.SW_HIDE
                    options.update(creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup)
                with (self.root / "cli.log").open("wb") as log:
                    process = subprocess.Popen([sys.executable, "-B", str(ROOT / "tests/run_crit.py"), "run",
                        "--root", str(self.store.root), "--id", self.run_id, "measure", "--candidate", candidate],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **options)
                    try:
                        # Starting the CLI and crit serve up to the engine's loader takes seconds; a loaded machine (CI's
                        # two-core runners at four jobs) can take longer than 15, and the wait ends when the marker appears.
                        end, pid = time.monotonic() + 60, None
                        while pid is None and process.poll() is None and time.monotonic() < end:
                            try:
                                pid = json.loads(marker.read_text())["pid"]
                            except (OSError, ValueError):   # not there yet, or Windows still holds the rename
                                time.sleep(.01)
                        self.assertIsNotNone(pid, (self.root / "cli.log").read_text())
                        if os.name == "nt":
                            helper = """
import ctypes,sys,time
api = ctypes.WinDLL("kernel32", use_last_error=True)
api.FreeConsole()
if not api.AttachConsole(int(sys.argv[1])):
    raise ctypes.WinError(ctypes.get_last_error())
try:
    if not api.SetConsoleCtrlHandler(None, True) or not api.GenerateConsoleCtrlEvent(0, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    time.sleep(.2)
finally:
    api.FreeConsole()
"""
                            sent = subprocess.run([sys.executable, "-B", "-c", helper, str(process.pid)],
                                creationflags=subprocess.CREATE_NO_WINDOW, capture_output=True, text=True, timeout=5)
                            self.assertEqual(sent.returncode, 0, sent.stderr)
                        else:
                            process.send_signal(signum)
                        self.assertNotEqual(process.wait(timeout=60), 0)
                        self.assertEqual((self.attempt()["outcome"], self.attempt()["cleanup_settled"]),
                                         ("interrupted", True))
                        self.assertIsNone(process_identity(pid))
                        self.assertFalse((self.runtime / "owner.json").exists())
                    finally:
                        if process.poll() is None:
                            process.kill()
                        process.wait(timeout=10)


class DeviceMemoryTests(unittest.TestCase):
    def test_without_nvidia_smi_an_amdgpu_cards_vram_counters_are_sampled(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(measure.amdgpu_vram(root))
            device = Path(root) / "card1" / "device"
            device.mkdir(parents=True)
            (device / "mem_info_vram_used").write_text(str(6 << 30))
            (device / "mem_info_vram_total").write_text(str(16 << 30))
            (Path(root) / "card0").mkdir()   # a card without VRAM counters (an integrated or other vendor's GPU)
            with patch.object(measure, "nvidia_smi", return_value=None), \
                    patch.object(measure, "amdgpu_vram", return_value=measure.amdgpu_vram(root)):
                sampler = measure.Sampler(None)
                try:
                    sampler.reset()
                    window = sampler.window()
                finally:
                    sampler.stop()
        self.assertEqual(window["minimum_free_vram_bytes"], 10 << 30)
        self.assertEqual(window["peak_vram_bytes"], 6 << 30)

    def test_device_memory_is_sampled_on_every_gpu_the_run_names_and_summed(self):
        class Smi:
            stdout = io.StringIO("0, 1000, 32000\n1, 3000, 32000\n0, 2000, 32000\n")   # read, then closed, as a pipe
            killed = False

            def kill(self):
                Smi.killed = True

            def wait(self):
                return 0
        with patch.object(measure, "nvidia_smi", return_value="nvidia-smi"), \
                patch.object(measure.subprocess, "Popen", return_value=Smi()) as popen:
            sampler = measure.Sampler(None, gpus=[0, 1])
            try:
                time.sleep(.2)
                window = sampler.window()
            finally:
                sampler.stop()
        self.assertEqual(popen.call_args[0][0][1:3], ["--id=0,1", "--query-gpu=index,memory.used,memory.total"])
        mib = 1 << 20
        # The sum counts once both GPUs are read: (32000 - 1000) + (32000 - 3000), then (32000 - 2000) + 29000.
        self.assertEqual(window["minimum_free_vram_bytes"], (30000 + 29000) * mib)
        self.assertEqual(window["peak_vram_bytes"], 5000 * mib)


# The same engine serving four requests at once: each request object shares the parent's weights.
CONCURRENT_ADAPTER = ADAPTER + r'''
import threading

# A request answers once all four of its wave are in the engine: requests sent one after another never get an answer.
WAVE = threading.Barrier(4, timeout=60)

class Request(Engine):
    def __init__(self, parent):
        self.weights = parent.weights

    def generate_stream(self, request, cancellation, emit):
        WAVE.wait()
        return super().generate_stream(request, cancellation, emit)

Engine.max_concurrent_requests = 4
Engine.create_request = lambda self, request: Request(self)
'''


class ConcurrentMeasureTests(MeasureFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        # A run whose case sends four requests at once: 4 x (512 + 64) tokens of KV within the run's 8,192.
        self.view = self.store.create(self.data | {"workload": {"repetitions": 2, "warmup_runs": 0, "concurrency": 4,
                                                                "output_tokens": 64}})
        self.run, self.run_id = self.view["run"], self.view["run"]["run_id"]
        self.directory = self.store.directory(self.run_id)

    def test_a_concurrent_case_sends_each_repetition_as_requests_at_once(self):
        candidate = self.served(CONCURRENT_ADAPTER, SERVED + ["chat-concurrent-v1"])
        (record,) = measure.measure(self.store, self.run_id, candidate)
        for key in ("prefill_tps", "decode_tps", "request_ms", "ttft_ms", "accepted_tokens_per_round"):
            self.assertEqual(len(record["metrics"][key]["samples"]), 2 * 4, key)   # every request of each repetition
        aggregate = record["metrics"]["aggregate_tps"]
        self.assertEqual((aggregate["unit"], len(aggregate["samples"])), ("tokens/second", 2))
        self.assertEqual(len(record["metrics"]["load_ms"]["samples"]), 2)
        # The wave's rate is its tokens over its wall time, which holds each of its requests. That they ran at once is the
        # engine's to say (WAVE) and peak_concurrency's below: how far they overlap depends on how busy the machine is.
        requests = record["metrics"]["request_ms"]["samples"]
        for index, rate in enumerate(aggregate["samples"]):
            wall_ms = 4 * 64 / rate * 1000
            wave = requests[4 * index:4 * index + 4]
            self.assertGreaterEqual(wall_ms * 1.001, max(wave))
        self.assertEqual(record["extensions"]["concurrency"],
                         {"clients": 4, "peak_concurrency": [4, 4], "max_concurrent_requests": 4})
        self.assertEqual(record["extensions"]["output_tokens"], [64] * 8)
        self.assertEqual(self.store.get(self.run_id)["errors"], [])

    def test_a_concurrent_case_needs_kv_for_every_request(self):
        with self.assertRaisesRegex(ValueError, "each of the 16 concurrent requests"):
            self.store.create(self.data | {"workload": {"concurrency": 16}})
        with self.assertRaisesRegex(ValueError, "prompt plus output for each of its concurrent requests"):
            self.store.create(self.data | {"cases": [{"case_id": "case-0001", "workload": {
                "prompt_tokens": 512, "output_tokens": 128, "concurrency": 16, "repetitions": 1, "warmup_runs": 0,
                "mode": "resident"}}]})


if __name__ == "__main__":
    unittest.main()
