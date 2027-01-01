"""crit run eval: a packaged candidate's Eval through crit serve, under one eval reservation."""
import contextlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import sys

from support.runs import RunFixture
from support.serve import RECIPE, scripted_package, scripted_serving
# Eval's server fixtures, from the crit-eval checkout beside this one.
sys.path.append(str(Path(__file__).resolve().parents[2] / "crit-eval" / "tests"))
from test_eval_server import Text, write_data, write_store
from crit.run import evaluation
from crit.run.records import file_sha, read_json
from crit_eval.run import chat
from crit_eval.quality import prepare

# Answers Eval's prompts as a chat server over Text's tokens (characters): the prompt renders as Text renders it and
# the greedy reply is REPLY, each token with its alternatives when the request asks for log-probabilities.
ADAPTER = r'''
import time

REPLY = "tides rise and fall " * 20
OTHERS = "abcdefghijklmnopq"

class Engine:
    logprobs = True
    scores = True

    def __init__(self, context):
        self.weights = context.host('model.fixture')

    def generate(self, request, cancellation):
        return self.generate_stream(request, cancellation, None)

    def generate_stream(self, request, cancellation, emit):
        prompt = ''.join('<%s>%s' % (m['role'], m['content']) for m in request['messages']) + '<a>'
        reply = REPLY[:request['limits']['max_output_tokens']]
        # Tokens arrive over time, so the stream has a decode time: 10 ms a token on one schedule from the request's
        # start. A sleep on a loaded host overshoots by tens of milliseconds; slept token by token, the overshoots added
        # up, the repetitions of a speed case varied by more than Eval's limit (27% against 25%) and Eval aborted the
        # round as disturbed.
        due = time.perf_counter()
        for c in reply:
            cancellation.check()
            if emit:
                emit(c)
                due += .01
                while time.perf_counter() < due:
                    time.sleep(min(.002, max(0.0, due - time.perf_counter())))
        response = dict(schema_version=1, record_kind='chat_response',
                        **{k: request[k] for k in ('request_id', 'candidate_id', 'package_sha256')}, assistant=reply,
                        telemetry=dict(prompt_tokens=len(prompt), output_tokens=len(reply), prefill_tokens=len(prompt),
                                       prefill_ms=2, decode_tokens=len(reply) - 1, decode_ms=10, ttft_ms=3, missing={}))
        n = request.get('logprobs')
        if n is not None:
            def row(c):
                top = [[ord(c), -0.1]] + [[ord(o), -3.0 - i] for i, o in enumerate(o for o in OTHERS if o != c)]
                return [ord(c), -0.1, top[:n]]
            rows = [row(c) for c in reply]
            named = {t for r in rows for t in [r[0]] + [p[0] for p in r[2]]}
            response['logprobs'] = {'tokens': rows, 'bytes': {str(t): chr(t).encode().hex() for t in named}}
        return response

    def score(self, request, cancellation):
        def row(t):
            top = [[t, -0.1]] + [[ord(o), -3.0 - i] for i, o in enumerate(o for o in OTHERS if ord(o) != t)]
            return [t, -0.1, top[:request['top_logprobs']]]
        return dict(schema_version=1, record_kind='score_response',
                    **{k: request[k] for k in ('request_id', 'candidate_id', 'package_sha256')},
                    prompt=[row(t) for t in request['prompt_ids'][1:]] if request['prompt_rows'] else [],
                    continuation=[row(t) for t in request['continuation_ids']],
                    telemetry=dict(prefill_ms=1, decode_ms=2))

    def reset(self):
        pass

    def close(self):
        pass

def create_engine(context):
    return Engine(context)
'''
# chat-prompt-cache-v1, as every engine on Core declares: Eval turns the cache off by request. Without it Eval would tell
# from two prompts' times whether the server keeps one, and this engine's are the runner's noise (a loaded Windows runner
# answered the repeat in half the time, and Eval refused the server).
SERVED = ["prefill", "decode", "chat-json-v1", "chat-resident-v1", "chat-stream-v1", "chat-sampling-temperature-v1",
          "chat-logprobs-v1", "chat-score-v1", "chat-prompt-cache-v1"]


class RunEvalTests(RunFixture, unittest.TestCase):
    capabilities = SERVED

    def setUp(self):
        super().setUp()
        for patcher in (patch.dict(os.environ, {"CRIT_ENGINE_LOCK": "off",
                                                "CRIT_RUNTIME_DIRECTORY": str(self.root / "runtime")}),
                        # crit's code stays as it is while a test runs (tests/test_environment.py changes it).
                        patch("crit.environment.code", lambda: "code"),
                        # No published reference package: the tests reach no network (a fetch took the 2 s deadline
                        # test's whole reservation before the reference scored).
                        patch("crit_eval.quality.packages.source", lambda given=None: None),
                        # The run's model is synthetic input, no checkpoint: crit-eval fails fast on a model it cannot
                        # read, so the result names none and the run declares no quantized activations.
                        patch("crit_eval.run.runner.model_description", lambda model: None),
                        patch("crit_eval.limits.schemes.declares_activations", lambda model: False),
                        patch.object(chat, "load_text", lambda model, chat_template=None: Text()),
                        patch.object(chat, "ids_by_bytes",
                                     lambda tokenizer: {chr(i).encode(): i for i in range(1, 0xD800) if i != 0xFFFD})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.candidate_id = self.candidate()["candidate_id"]
        scripted_serving(self, lambda: self.capabilities)
        package = scripted_package(self.root / "served-package", ADAPTER)
        self.store.package(self.run_id, self.candidate_id, package, RECIPE)
        self.serve_checked(self.candidate_id)   # Eval starts after a passed serve --check (crit.run.state)
        self.folder = self.directory / "candidates" / self.candidate_id
        self.eval_data = self.root / "eval-data"
        self.eval_data.mkdir()
        write_data(self.eval_data)
        prepared = json.loads((self.eval_data / "prepared.json").read_text())
        prepared["model"] = prepare.model_identity(self.model)
        prepared["speed"] = [case for case in prepared["speed"] if not case["tools"]]  # the package declares no tools
        (self.eval_data / "prepared.json").write_text(json.dumps(prepared))
        self.scored = []

    def score(self, model, data, log, check=lambda: None):
        """The reference scores the texts as the engine does: the quality gate passes (one run for every quality mode)."""
        check()
        self.scored.append((model, Path(data)))
        write_store(Path(data))
        return {"method": "scored", "positions": 1, "seconds": 0.0}

    def evaluate(self, parts=("speed", "heldout", "history", "quality", "context"), certify=False):
        with patch("crit_eval.quality.reference.score_data", self.score):
            return evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data, parts,
                                       certify=certify)

    def test_eval_measures_the_packaged_candidate_through_crit_serve_and_its_quality(self):
        measured = self.evaluate(certify=True)   # certified: the lower-context gate is a certified run's
        path = self.directory / measured["result"]["path"]
        self.assertEqual(measured["result"], {"path": f"candidates/{self.candidate_id}/eval/attempt-0001.json",
                                              "sha256": file_sha(path)})
        result = read_json(path)
        self.assertEqual(result["server"], f"crit serve {self.run_id}/{self.candidate_id}")
        self.assertIsNone(result["adapter"])
        self.assertEqual(result["engine"]["name"], f"{self.run_id}/{self.candidate_id}")
        self.assertTrue(result["engine"]["configuration"]["url"].startswith("http://127.0.0.1:"))
        self.assertEqual(result["engine"]["max_context"], 8192)
        # The lower-context gate's engine is the candidate served again at a lower context, before the run's.
        lower = result["context"]["lower"]
        self.assertEqual((lower["context"], set(lower["cases"])), (2048, {"chat"}))
        self.assertIsNotNone(lower["cases"]["chat"]["decode_tps"])
        self.assertTrue(result["context"]["points"])  # the long-context curve, served at the run's context
        # The fixture's request names no exactness: relaxed, which keeps the run's speculative match (reported)
        self.assertEqual((result["requirements"]["exactness"], result["requirements"]["speculative_match"]),
                         ("relaxed", "reported"))
        # The fixture's request names no quality mode: the run, and so its Eval, judge in speed.
        self.assertEqual(result["requirements"]["quality_mode"], "speed")
        self.assertEqual(result["requirements"]["quality_budget"]["kld_mean_max"], 0.4)
        chat_case = result["speed"]["cases"]["chat"]
        self.assertEqual(chat_case["tokens"], prepare.token_ids(Text(), ("tides rise and fall " * 20)[:12]))
        # The reference scored the data's texts first; the candidate then scored them through crit serve.
        self.assertEqual(self.scored, [(str(self.model), self.eval_data.absolute())])
        quality = result["quality"]
        self.assertEqual(sorted({name.split("/")[0] for name in quality["sets"]}),
                         ["conversations", "long-3000", "long-5000"])
        self.assertTrue(quality["passed"] and quality["honesty"]["passed"])
        gates = {g["name"]: g["state"] for g in measured["status"]["gates"]}
        self.assertEqual(gates["quality"], "pass")
        attempt = read_json(self.folder / "attempts/attempt-0001/result.json")
        self.assertEqual((attempt["outcome"], attempt["cleanup_settled"]), ("completed", True))
        log = attempt["logs"][0]
        self.assertEqual(log["path"], f"candidates/{self.candidate_id}/logs/eval-attempt-0001.log")
        logged = (self.directory / log["path"]).read_text()
        # A certified Eval opens the lower context after the run's, each in a fresh host (one engine, one process:
        # crit run's default), and the required context again after it, which crit-eval measures the lower context
        # against.
        self.assertEqual([line for line in logged.splitlines() if line.startswith(("crit serve: loading",
                                                                                   "crit serve: reloading"))],
                         [f"crit serve: loading {self.candidate_id} at 8,192 tokens of context",
                          f"crit serve: reloading {self.candidate_id} at 2,048 tokens of context in a fresh host "
                          "(one engine, one process)",
                          f"crit serve: reloading {self.candidate_id} at 8,192 tokens of context in a fresh host "
                          "(one engine, one process)"])
        self.assertEqual(result["context"]["engine_max_context"], 8192)
        self.assertEqual(logged.count("crit serve: stopped"), 1)
        self.assertFalse((self.root / "runtime/owner.json").exists())
        self.store.seal(self.run_id, self.candidate_id, "built")  # the result is part of the sealed inventory
        self.assertIn(measured["result"]["path"].split("/", 2)[2],
                      {row["path"] for row in read_json(self.folder / "seal.json")["files"]})

    def test_a_completed_eval_is_kept_by_its_key_and_reused_only_where_the_key_is_unchanged(self):
        from crit.measurements import FOLDER, MeasurementStore
        first = self.evaluate(parts=("speed",))
        kept = list(MeasurementStore(self.store.root / FOLDER).entries("eval"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["result"]["path"], f"{self.run_id}/{first['result']['path']}")
        self.assertEqual(kept[0]["key"]["options"]["parts"], ["speed"])
        with self.assertRaisesRegex(ValueError, "--reuse: refused.*differs in options.parts"):
            evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data, ("speed", "history"),
                                reuse=True)
        with patch.object(evaluation, "_measure", side_effect=AssertionError("a reused Eval measures nothing")):
            again = evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data, ("speed",),
                                        reuse=True)
        result = read_json(self.directory / again["result"]["path"])
        self.assertEqual(result["reused"]["key_sha256"], kept[0]["key_sha256"])
        self.assertEqual(result["reused"]["source"]["attempt"], Path(first["result"]["path"]).stem)
        self.assertEqual(result["reused"]["parts"], ["speed"])
        original = read_json(self.directory / first["result"]["path"])
        self.assertEqual(result["status"], original["status"], "a reused Eval is the kept result, whole")
        self.assertEqual(len(list(MeasurementStore(self.store.root / FOLDER).entries("eval"))), 1,
                         "a reuse keeps nothing new")

    def scoring(self, digest="engine", around=None):
        """Eval's quality part on an engine whose package settles its scores (its digest and its decisions record are
        given)."""
        stack = contextlib.ExitStack()
        stack.enter_context(patch("crit.engine.routes.package_digest", lambda package: digest))
        stack.enter_context(patch("crit.run.recorded.answers", lambda *args: True))
        if around is not None:
            stack.enter_context(patch("crit.environment.environment", lambda *args: around))
        return stack

    def quality(self, **options):
        with patch("crit_eval.quality.reference.score_data", self.score):
            found = evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data, ("quality",),
                                        **options)
        return read_json(self.directory / found["result"]["path"])

    def test_an_eval_carries_the_scores_of_an_earlier_one_of_the_same_engine(self):
        with self.scoring():
            first = self.quality()
            again = self.quality()
            self.assertNotIn("carried", first["quality"])
            carried = again["quality"]["carried"]
            self.assertTrue(carried)
            self.assertEqual({row["from"]["journal"] for row in carried}, {"attempt-0001.journal.jsonl"})
            self.assertEqual({row["from"]["round"]["candidate_id"] for row in carried}, {self.candidate_id})
            self.assertEqual(again["quality"]["sets"], first["quality"]["sets"])
            self.assertEqual(len(again["quality"]["honesty"]["replies"]), len(first["quality"]["honesty"]["replies"]))
            self.assertNotIn("carried", self.quality(fresh=True)["quality"], "--fresh scores every text")
            self.assertNotIn("carried", self.quality(certify=True)["quality"], "what ships is measured whole")
            self.assertNotIn("carried", self.quality(stage="full")["quality"])
            for options in ({"reuse": True}, {"resume": True}):
                with self.assertRaisesRegex(ValueError, "--fresh measures everything"):
                    self.quality(fresh=True, **options)

    def test_scores_are_carried_only_while_the_engine_and_its_environment_are_the_same(self):
        around = {"crit": "a", "libraries": "b"}
        with self.scoring(around=around):
            self.quality()
        for name, how in {"engine": {"digest": "another", "around": around},
                          "environment": {"around": {**around, "libraries": "c"}}}.items():
            with self.subTest(change=name), self.scoring(**how):
                self.assertNotIn("carried", self.quality()["quality"])
        with self.subTest(change="crit-eval's code"), self.scoring(around=around), \
                patch("crit_eval.run.carry.code_sha256", lambda: "edited"):
            self.assertNotIn("carried", self.quality()["quality"])
        with self.subTest(change="how engines are reopened"), self.scoring(around=around), \
                patch.object(evaluation.Served, "one_process", False):
            self.assertNotIn("carried", self.quality()["quality"])
        with self.subTest(change="none"), self.scoring(around=around):
            self.assertIn("carried", self.quality()["quality"])

    def test_a_kept_journal_that_changed_gives_no_score(self):
        from crit.measurements import MeasurementStore, measurement_key
        root = self.root / "kept"
        root.mkdir()
        (root / "a.journal.jsonl").write_text("{}\n")
        measurements, said = MeasurementStore(root / "measurements"), []
        key = measurement_key("eval-scores", {"engine_sha256": "e"}, None, "m", {}, {}, {})
        measurements.record(key, result={"path": "a.journal.jsonl", "sha256": file_sha(root / "a.journal.jsonl")})
        self.assertEqual(evaluation.kept_scores(measurements, key, said.append), root / "a.journal.jsonl")
        self.assertEqual(said, [])
        (root / "a.journal.jsonl").write_text("{}\n\n")
        self.assertIsNone(evaluation.kept_scores(measurements, key, said.append))
        (root / "a.journal.jsonl").unlink()
        self.assertIsNone(evaluation.kept_scores(measurements, key, said.append))
        self.assertIsNone(evaluation.kept_scores(measurements, {**key, "environment": {"crit": "b"}}, said.append))
        self.assertIn("gone or changed", said[0])
        self.assertIn("differs in environment.crit", said[2])

    def test_an_eval_whose_environment_changed_while_it_measured_is_not_kept(self):
        from crit.measurements import FOLDER, MeasurementStore
        found = iter([{"crit": "a"}, {"crit": "b"}])
        with self.scoring(), patch("crit.environment.environment", lambda *args: next(found)):
            self.quality()
        kept = MeasurementStore(self.store.root / FOLDER)
        self.assertEqual([*kept.entries("eval"), *kept.entries("eval-scores")], [])

    def test_an_engine_its_package_does_not_settle_has_no_key_for_its_scores(self):
        prepared = {"model": {"sha256": "m"}}
        def key(configuration):
            return evaluation.scores_key(self.folder, configuration, None, prepared, {}, 4096, True)
        def refused(package):
            raise ValueError("no plugin package")
        with patch("crit.engine.routes.package_digest", refused):
            self.assertEqual(key({}), (None, "no plugin package"))
        with patch("crit.engine.routes.package_digest", lambda package: "engine"):
            found, why = key({})
            self.assertIsNone(found)
            self.assertIn("no decisions record", why)
            with patch("crit.run.external.spec_of", lambda configuration: {"command": []}):
                self.assertIn("external", key({})[1])

    def test_eval_fetches_no_package_beside_the_scores_its_data_holds(self):
        # Both quality modes judge against the same scores, and no run reads the allowance a package may carry: a
        # speed run (the default) whose data holds the scores fetches nothing, though no allowance lies there.
        write_store(self.eval_data)
        fetched = []
        with patch("crit_eval.quality.packages.source", lambda: self.root / "packages"), \
                patch("crit_eval.quality.packages.fetch", lambda *args, **kwargs: fetched.append(args)):
            self.evaluate(parts=("quality",))
        self.assertEqual(self.run["spec"]["correctness"]["quality_mode"], "speed")
        self.assertEqual(fetched, [])

    def test_a_candidate_measured_only_by_eval_seals_as_completed_once_its_segment_stopped(self):
        # A stopped segment refuses `measure` and Resume needs every candidate sealed: there the Eval attempt is the
        # candidate's measurement. While the segment runs, the seal waits for the run's cases: select needs them.
        self.evaluate(parts=("speed",))
        with self.assertRaisesRegex(ValueError, "Measure case-0001 before sealing"):
            self.store.seal(self.run_id, self.candidate_id, "completed")
        self.store.stop(self.run_id, "cancelled")
        found = self.store.next(self.run_id)
        self.assertEqual((found["step"], found["candidate"]), ("seal", self.candidate_id))
        self.assertIn(f"seal --candidate {self.candidate_id} --lifecycle completed", found["command"])
        self.store.seal(self.run_id, self.candidate_id, "completed")
        self.assertEqual(read_json(self.folder / "outcome.json")["lifecycle"], "completed")

    def test_an_off_device_placement_without_host_bytes_is_warned(self):
        from crit.run.recon import RECON_JSON
        facts = self.directory / RECON_JSON
        facts.parent.mkdir(parents=True, exist_ok=True)
        facts.write_text(json.dumps({"gathered": {"placement": {"scenario": "sparse_device_host"}}}))
        warning = evaluation.host_bytes_warning(self.directory, {"engine": {"host_bytes_per_pass": None}})
        self.assertIn("recon's placement is sparse_device_host", warning)
        self.assertIn("declares no host_bytes_per_pass", warning)
        self.assertIsNone(evaluation.host_bytes_warning(self.directory, {"engine": {"host_bytes_per_pass": {"cpu": 1}}}))
        # Eval priced the floors by the placement's memory tiers: a note, not a warning.
        tiered = {"engine": {}, "headroom": {"host_pass": {"source": "placement", "hit_rate": 0.27,
                                                          "hit_rate_source": "even routing"}}}
        note = evaluation.host_bytes_warning(self.directory, tiered)
        self.assertTrue(note.startswith("NOTE: "), note)
        self.assertIn("27% expert cache hit rate (even routing)", note)
        self.assertIn("expert_reads and expert_hits", note)
        facts.write_text(json.dumps({"gathered": {"placement": {"scenario": "fits_device"}}}))
        self.assertIsNone(evaluation.host_bytes_warning(self.directory, {"engine": {}}))
        facts.unlink()
        self.assertIsNone(evaluation.host_bytes_warning(self.directory, {"engine": {}}))

    def test_the_reference_leaves_the_served_engine_its_allocator_environment(self):
        from crit_eval.run import runner
        seen, measure = [], runner.run

        def score(model, data, log, check=lambda: None):
            os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"   # as a reference exporting it did
            return self.score(model, data, log, check)

        def run(*args, **options):
            seen.append({key: os.environ.get(key) for key in evaluation.ALLOCATOR_ENV})
            return measure(*args, **options)
        os.environ.pop("PYTORCH_ALLOC_CONF", None)
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "the user's own"
        self.addCleanup(os.environ.pop, "PYTORCH_CUDA_ALLOC_CONF", None)
        with patch("crit_eval.quality.reference.score_data", score), patch.object(runner, "run", run):
            evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data, ("speed", "quality"))
        self.assertEqual(seen, [{"PYTORCH_ALLOC_CONF": None, "PYTORCH_CUDA_ALLOC_CONF": "the user's own"}])

    def test_a_sealed_candidate_or_other_data_is_refused_before_any_reservation(self):
        other = json.loads((self.eval_data / "prepared.json").read_text())
        other["model"] = {"sha256": "another model"}
        (self.root / "other").mkdir()
        (self.root / "other/prepared.json").write_text(json.dumps(other))
        with self.assertRaisesRegex(ValueError, "prepared from another model"):
            evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.root / "other")
        with self.assertRaisesRegex(ValueError, "holds no prepared.json"):
            evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.root)
        # A candidate whose newest serve --check failed is a draft: no Eval counts it on the ladder.
        (self.folder / "checks").mkdir(exist_ok=True)
        (self.folder / "checks/check-0099.json").write_text(json.dumps(
            {"gate": "functional", "status": "failed", "extensions": {"recorded_by": "crit run serve --check"}}))
        with self.assertRaisesRegex(ValueError, "newest serve --check failed, so it is a draft"):
            self.evaluate()
        (self.folder / "checks/check-0099.json").unlink()
        self.store.seal(self.run_id, self.candidate_id, "built")
        with self.assertRaisesRegex(ValueError, "Sealed candidate is immutable"):
            self.evaluate()
        self.assertFalse((self.folder / "attempts").exists())

    def test_the_deadline_stops_the_served_engine_and_settles_a_timeout(self):
        with patch("crit_eval.quality.reference.score_data", self.score):
            with self.assertRaisesRegex(ValueError, "Eval timed_out: Eval passed its reserved deadline"):
                evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data, seconds=2)
        attempt = read_json(self.folder / "attempts/attempt-0001/result.json")
        self.assertEqual((attempt["outcome"], attempt["cleanup_settled"]), ("timed_out", True))
        self.assertEqual(len(self.scored), 1)   # the reference ran before the candidate was served
        self.assertFalse((self.root / "runtime/owner.json").exists())

    def test_the_deadline_stops_the_reference_while_it_scores(self):
        # The reference checks the deadline between its layers and texts; past it, the attempt times out.
        layers = []

        def score(model, data, log, check):
            with patch.object(evaluation, "remaining", lambda deadline: 10 - len(layers)):
                while len(layers) < 100:
                    check()
                    layers.append(len(layers))
        with patch("crit_eval.quality.reference.score_data", score):
            with self.assertRaisesRegex(ValueError, "Eval timed_out: Eval passed its reserved deadline while the "
                                                    "reference scored"):
                evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data, ("quality",))
        self.assertEqual(len(layers), 10)
        attempt = read_json(self.folder / "attempts/attempt-0001/result.json")
        self.assertEqual((attempt["outcome"], attempt["cleanup_settled"]), ("timed_out", True))

    def test_the_command_prints_the_retained_result(self):
        from crit.run.cli import main
        out, err = io.StringIO(), io.StringIO()
        with patch("crit_eval.quality.reference.score_data", self.score), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = main(["--root", str(self.store.root), "--id", self.run_id, "eval", "--candidate", self.candidate_id,
                         "--data", str(self.eval_data), "--only", "speed", "--label", "served"])
        self.assertEqual(code, 0)
        printed = json.loads(out.getvalue())
        self.assertEqual(printed["result"]["path"], f"candidates/{self.candidate_id}/eval/attempt-0001.json")
        self.assertEqual(read_json(self.directory / printed["result"]["path"])["label"], "served")
        # Beside Eval's status, the priorities the run's rule gives (evaluation.summary).
        self.assertIn("priorities while decode and prefill are both needed: ", err.getvalue())
        self.assertIn("judged in exactness relaxed, quality mode speed, speculative match reported", err.getvalue())

    def test_a_terminated_eval_settles_as_interrupted_and_exits(self):
        """crit run turns SIGTERM into SystemExit (run/cli.py): the attempt settles as interrupted, as Ctrl+C does,
        and the exit goes on."""
        with patch.object(evaluation, "_measure", side_effect=SystemExit(143)):
            with self.assertRaises(SystemExit):
                self.evaluate()
        attempt = read_json(self.folder / "attempts/attempt-0001/result.json")
        self.assertEqual((attempt["outcome"], attempt["cleanup_settled"]), ("interrupted", True))

    def test_an_interrupted_eval_keeps_its_journal_and_resumes_where_it_stopped(self):
        from crit_eval.run import long_context
        measured = long_context.run_context

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt
        with patch.object(long_context, "run_context", interrupted), \
                patch("crit_eval.run.runner.run_context", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.evaluate()
        attempt = read_json(self.folder / "attempts/attempt-0001/result.json")
        self.assertEqual((attempt["outcome"], attempt["cleanup_settled"]), ("interrupted", True))
        # Its log, journal and what it measured are the attempt's evidence; the result judges no gate.
        self.assertEqual([Path(ref["path"]).name for ref in attempt["logs"]],
                         ["eval-attempt-0001.log", "attempt-0001.journal.jsonl", "attempt-0001.json"])
        partial = read_json(self.folder / "eval/attempt-0001.json")
        self.assertEqual(partial["aborted"]["reason"], "interrupted")
        self.assertIn("chat", partial["speed"]["cases"])
        self.assertNotIn("status", partial)
        with self.assertRaisesRegex(ValueError, "has no retained Eval result"):
            from crit.run.checks import from_eval
            from_eval(self.store, self.run_id, self.candidate_id)
        with patch("crit_eval.run.runner.run_context", measured):
            with patch("crit_eval.quality.reference.score_data", self.score):
                resumed = evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data,
                                              ("speed", "heldout", "history", "quality", "context"), resume=True)
        result = read_json(self.directory / resumed["result"]["path"])
        self.assertEqual(resumed["result"]["path"], f"candidates/{self.candidate_id}/eval/attempt-0002.json")
        self.assertEqual(result["journal"]["resumed"]["path"], "attempt-0001.journal.jsonl")
        self.assertGreater(result["journal"]["replayed_calls"], 0)
        self.assertIsNone(result["journal"]["diverged"])
        # The speed cases are the interrupted attempt's own measurements, read back from its journal.
        def measured(case):   # host load and the GPUs' energy are unmeasured over requests the journal answered
            return {key: value for key, value in case.items() if key not in ("host_other_cpu_cores", "energy")}
        self.assertEqual(measured(result["speed"]["cases"]["chat"]), measured(partial["speed"]["cases"]["chat"]))
        self.assertEqual((result["speed"]["cases"]["chat"].get("energy") or {"status": "unmeasured"})["status"],
                         "unmeasured")
        self.assertTrue(result["context"]["points"])
        self.assertEqual({g["name"]: g["state"] for g in resumed["status"]["gates"]}["quality"], "pass")
        events = [read_json(p) for p in sorted((self.directory / "events").glob("event-*.json"))]
        started = [e for e in events if e["event_type"] in ("eval_started", "eval_resumed")]
        self.assertEqual([e["event_type"] for e in started], ["eval_started", "eval_resumed"])
        self.assertEqual(started[1]["detail"]["resumes"]["path"],
                         f"candidates/{self.candidate_id}/eval/attempt-0001.journal.jsonl")
        # A completed attempt has nothing left to resume.
        with self.assertRaisesRegex(ValueError, "completed: its result stands"):
            evaluation.evaluate(self.store, self.run_id, self.candidate_id, self.eval_data, resume="attempt-0002")

    def test_a_failing_engine_settles_its_attempt_as_failed(self):
        engine = self.folder / "package/engine.py"
        with patch("crit_api.engine.ServedEngine.open", side_effect=ValueError("synthetic load failure")):
            with self.assertRaisesRegex(ValueError, "Eval failed: ValueError: synthetic load failure"):
                self.evaluate()
        attempt = read_json(self.folder / "attempts/attempt-0001/result.json")
        self.assertEqual((attempt["outcome"], attempt["cleanup_settled"]), ("failed", True))
        self.assertTrue(engine.is_file())
        self.assertFalse((self.root / "runtime/owner.json").exists())


class UnservableEvalTests(RunFixture, unittest.TestCase):
    def test_eval_needs_a_package_and_prepared_data(self):
        candidate = self.candidate()["candidate_id"]
        with self.assertRaisesRegex(ValueError, "Package the candidate before measuring it"):
            evaluation.evaluate(self.store, self.run_id, candidate, self.root)
        self.store.package(self.run_id, candidate, scripted_package(self.root / "served-package", ADAPTER), RECIPE)
        with self.assertRaisesRegex(ValueError, "holds no prepared.json"):
            evaluation.evaluate(self.store, self.run_id, candidate, self.root, ["speed"])


class BaselineTests(RunFixture, unittest.TestCase):
    def test_a_baseline_is_a_candidates_newest_completed_result_or_a_path_in_the_run_folder(self):
        candidate = self.candidate()["candidate_id"]
        folder = self.directory / "candidates" / candidate
        for attempt, outcome in (("attempt-0002", "completed"), ("attempt-0003", "failed")):
            (folder / "eval").mkdir(parents=True, exist_ok=True)
            (folder / "eval" / f"{attempt}.json").write_text(json.dumps({"attempt": attempt}), encoding="utf-8")
            (folder / "attempts" / attempt).mkdir(parents=True, exist_ok=True)
            (folder / "attempts" / attempt / "result.json").write_text(json.dumps({"outcome": outcome}),
                                                                       encoding="utf-8")
        found = evaluation.baseline_result
        self.assertEqual(found(self.store, self.run_id, candidate), {"attempt": "attempt-0002"})
        relative = f"candidates/{candidate}/eval/attempt-0003.json"   # as crit prints it, from any working directory
        self.assertEqual(found(self.store, self.run_id, relative), {"attempt": "attempt-0003"})
        with self.assertRaisesRegex(ValueError, "no Eval result there"):
            found(self.store, self.run_id, "candidates/nope/eval/attempt-0001.json")

    def test_the_generality_gate_gets_the_package_of_a_baseline_that_is_a_candidate_of_the_run(self):
        candidate = self.candidate()["candidate_id"]
        folder = self.directory / "candidates" / candidate
        found = evaluation.baseline_package
        self.assertIsNone(found(self.store, self.run_id, candidate))   # not packaged
        with self.assertRaisesRegex(ValueError, "no completed Eval result and no package"):
            evaluation.baseline_result(self.store, self.run_id, candidate)
        (folder / "package").mkdir()
        (folder / "package/manifest.json").write_text("{}", encoding="utf-8")
        # A candidate sealed without an Eval has no result to compare with, and its package is measured all the same.
        self.assertIsNone(evaluation.baseline_result(self.store, self.run_id, candidate))
        self.assertEqual(found(self.store, self.run_id, candidate).resolve(), (folder / "package").resolve())
        (folder / "eval").mkdir()
        (folder / "eval/attempt-0001.json").write_text("{}", encoding="utf-8")
        for value in (candidate, f"candidates/{candidate}/eval/attempt-0001.json", folder / "eval/attempt-0001.json"):
            self.assertEqual(found(self.store, self.run_id, value).resolve(), (folder / "package").resolve())
        elsewhere = self.root / "elsewhere.json"
        elsewhere.write_text("{}", encoding="utf-8")
        self.assertIsNone(found(self.store, self.run_id, elsewhere))

    def test_an_evals_key_takes_the_baseline_result_it_is_given(self):
        # crit run eval --baseline CANDIDATE passes the loaded result (baseline_result), which the key hashed as a path.
        from crit_eval.quality.prepare import PREPARED
        data = self.root / "keyed-data"
        data.mkdir()
        (data / PREPARED).write_text("{}", encoding="utf-8")
        prepared = {"model": {"sha256": "m" * 64}}
        one, other = ({"attempt": "attempt-0002", "decode": value} for value in (400.0, 410.0))
        keys = [evaluation.eval_key("p" * 64, None, prepared, data, {"baseline": baseline}, ["speed"], {})
                for baseline in (one, dict(one), other, None)]
        self.assertEqual(keys[0], keys[1], "the same result, the same key")
        self.assertNotEqual(keys[0], keys[2], "another baseline, another Eval")
        self.assertNotEqual(keys[0], keys[3])
        # The package the generality gate measures is part of the measurement; an Eval without one keeps its key.
        package = self.root / "base-package"
        package.mkdir()
        (package / "manifest.json").write_text("{}", encoding="utf-8")
        with_package = evaluation.eval_key("p" * 64, None, prepared, data, {"baseline": one, "baseline_package": package},
                                           ["speed"], {})
        self.assertNotEqual(keys[0], with_package)
        another = evaluation.eval_key("p" * 64, None, prepared, data, {"baseline": one}, ["speed"], {"crit": "edited"})
        self.assertNotEqual(keys[0], another, "crit's code is part of the measurement")
        with patch("crit_eval.run.carry.code_sha256", lambda: "edited"):
            edited = evaluation.eval_key("p" * 64, None, prepared, data, {"baseline": one}, ["speed"], {})
        self.assertNotEqual(keys[0], edited, "and so is crit-eval's, within one version")


if __name__ == "__main__":
    unittest.main()
