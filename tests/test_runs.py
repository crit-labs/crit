"""crit runs: the backlog runs add up to and whether starting from an engine pays, read from run folders as they stand,
an older run's too (synthetic run folders: only the records each fact is read from)."""
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "../crit-eval", "kernels", "cli", "tests"):
    sys.path.insert(0, str(ROOT / _folder))
from crit.runs import backlog, starts
from crit.runs.cli import main
from crit.runs.survey import RunView, run_folders


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class Runs(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def run_folder(self, name, spec=None, lifecycles=(), cost=None, minutes=None):
        folder = self.root / "session" / "runs" / name
        write(folder / "run.json", {"run_id": name, "spec": {"model_path": "/models/m",
                                                            "hardware_constraints": {"context": {"device": "GPU X"}},
                                                            **(spec or {})}})
        for number, life in enumerate(lifecycles, 1):
            candidate = f"candidate-{number:04d}"
            write(folder / "candidates" / candidate / "outcome.json", {"lifecycle": life,
                                                                       **({"failure": {"message": "it broke"}} if life == "check_failed" else {})})
            for attempt, (operation, spent) in enumerate((minutes or {}).items(), 1):
                at = folder / "candidates" / candidate / "attempts" / f"attempt-{attempt:04d}"
                write(at / "reservation.json", {"candidate_id": candidate, "attempt_id": at.name, "operation": operation,
                                                "reserved_at": "2026-12-20T10:00:00Z"})
                write(at / "result.json", {"outcome": "completed", "ended_at": f"2026-12-20T10:{spent:02d}:00Z"})
        if cost:
            write(folder / "cost.json", cost)
        return folder

    @staticmethod
    def cost(hours, usd, upto):
        return {"record_kind": "run_cost", "run": {"hours": hours, "tokens": {"total": 1000}, "usd": usd},
                "candidates": [{"candidate_id": c, "cumulative": {"hours": h, "tokens": 10, "usd": u}} for c, h, u in upto]}


class StartsTests(Runs):
    def test_no_runs_and_no_engine_starts_say_so(self):
        self.assertEqual(starts.compare([self.root])["verdict"], "No runs found under the given paths.")
        self.run_folder("run-a", lifecycles=["completed"])
        self.assertIn("No run here started from an engine", starts.compare([self.root])["verdict"])

    def test_onto_runs_compared_with_scratch_runs(self):
        self.run_folder("run-scratch", lifecycles=["check_failed", "built", "completed"], minutes={"build": 30, "eval": 6},
                        cost=self.cost(6.0, 30.0, [("candidate-0001", 1, 5), ("candidate-0003", 4.0, 20.0)]))
        self.run_folder("run-onto", spec={"onto_engine": {"engine": "me/grown", "base": {"route": "a@BF16"}}},
                        lifecycles=["completed"], minutes={"build": 6},
                        cost=self.cost(2.0, 10.0, [("candidate-0001", 1.0, 5.0)]))
        self.run_folder("run-port", spec={"onto_engine": {"engine": "me/grown", "base": {"route": "a@BF16"},
                                                          "port": {"gpu": {"device": "Y"}}}}, lifecycles=["built"])
        report = starts.compare([self.root / "session"])
        self.assertEqual({k: v["runs"] for k, v in report["starts"].items()}, {"scratch": 1, "onto": 1, "port": 1})
        scratch = next(r for r in report["runs"] if r["run_id"] == "run-scratch")
        self.assertEqual((scratch["candidates_to_qualifying"], scratch["cost"]["to_qualifying"]["usd"]), (3, 20.0))
        self.assertEqual(scratch["attempt_hours"], {"build": 1.5, "eval": 0.3})
        self.assertIn("onto: median hours_to_qualifying 1.0 against 4.0 from scratch (25%)", report["verdict"])
        port = next(r for r in report["runs"] if r["run_id"] == "run-port")
        self.assertEqual((port["start"]["kind"], port["cost"], port["first_qualifying"]), ("port", None, None))
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["starts", str(self.root)]), 0)
        self.assertIn("run-port [port me/grown] 1 candidates, first qualifying none; no cost.json", out.getvalue())

    def test_start_of_a_request(self):
        self.assertEqual(starts.start_of({}), {"kind": "scratch"})
        self.assertEqual(starts.start_of({"origin_engine": {"engine": "o/e"}}), {"kind": "from-engine", "engine": "o/e"})


class BacklogTests(Runs):
    def old_run(self):
        """A run from before feedback records: a failed preflight scenario, a serve --check report with a failed item
        and a fallback, a candidate sealed check_failed, a plan lever of its own code and its stop's opportunities."""
        folder = self.run_folder("run-old", lifecycles=["check_failed"])
        write(folder / "preflight" / "k" / "preflight.json", {"facts": {"model_plugin": "toy-model"}, "items": [
            {"scenario": "long-prompt", "state": "failed", "detail": "OOM on the library default"},
            {"scenario": "decode", "state": "passed"}]})
        write(folder / "candidates" / "candidate-0001" / "logs" / "serve-check-attempt-0001.json", {"checks": [
            {"name": "tool_call", "state": "failed", "detail": "grammar"}, {"name": "streaming", "state": "passed"},
            {"name": "fallbacks", "state": "unverified", "detail": "attention fell back to torch"},
            {"name": "plugin_test_toy-sampler", "state": "failed", "detail": "mismatch"}]})
        write(folder / "plans" / "plan-0001" / "plan.json", {"levers": [
            {"id": "own-gemv", "yardstick": {"evidence": "x", "detail": "beats the library gemv by 8%"}}, {"id": "lib"}]})
        write(folder / "events" / "event-0009.json", {"event_type": "run_stopped",
                                                       "detail": {"opportunities": [{"summary": "a fused router"}]}})
        (folder / "events" / "event-0010.json").write_text("{not json", encoding="utf-8")
        return folder

    def test_an_old_run_answers_from_its_records_and_says_what_it_could_not_read(self):
        folder = self.old_run()
        found, derived = backlog.items_of(RunView(folder))
        kinds = sorted(row["kind"] for row in found)
        self.assertEqual(kinds, ["candidate_failed", "check_failed", "check_failed", "fallback", "opportunity",
                                 "own_kernel", "preflight_failed"])
        self.assertIn("own_plugin", derived)
        report = backlog.aggregate([self.root])
        self.assertEqual(report["groups"]["kind"][0], {"value": "check_failed", "count": 2, "runs": [str(folder)]})
        self.assertEqual([row["value"] for row in report["groups"]["architecture"]], ["toy-model"])
        self.assertEqual({row["value"] for row in report["groups"]["plugin"]}, {"toy-sampler"})
        self.assertEqual(report["unreadable"][0]["record"], "events/event-0010.json")

    def test_feedback_records_count_once_and_settle_their_kinds(self):
        folder = self.old_run()
        backlog.toolkit(folder, "run-old", "crit plugins test has no filter by slot", slot="attention")
        report = "candidates/candidate-0001/logs/serve-check-attempt-0001.json"
        backlog.append(folder, backlog.check_items("run-old", "candidate-0001", [
            {"name": "tool_call", "state": "failed", "detail": "grammar"}], report)
            + [backlog.recorded_check("run-old", report)])
        settled = backlog.settle(folder, "run-old")
        self.assertEqual(sorted({row["kind"] for row in settled}),
                         ["candidate_failed", "opportunity", "own_kernel", "preflight_failed"])
        found, derived = backlog.items_of(RunView(folder))
        self.assertEqual(derived, ["check_failed", "fallback"], "serve --check's kinds are settled per report")
        self.assertEqual(sorted(row["kind"] for row in found),
                         ["candidate_failed", "check_failed", "opportunity", "own_kernel", "preflight_failed", "toolkit"],
                         "the serve --check items the file holds are not derived again")
        with self.assertRaisesRegex(ValueError, "kind is one of"):
            backlog.item("run-old", "nonsense", "x", "y")
        with self.assertRaisesRegex(ValueError, "says where it applies by"):
            backlog.item("run-old", "toolkit", "x", "y", colour="red")

    def test_the_command_and_runs_found_under_a_path(self):
        self.old_run()
        self.assertEqual([p.name for p in run_folders([self.root])], ["run-old"])
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["backlog", str(self.root), "--json"]), 0)
        self.assertEqual(json.loads(out.getvalue())["runs"][0]["run_id"], "run-old")
        out = io.StringIO()
        with redirect_stdout(out):
            main(["backlog", str(self.root / "nothing")])
        self.assertEqual(out.getvalue().strip(), "No runs found under the given paths.")


if __name__ == "__main__":
    unittest.main()
