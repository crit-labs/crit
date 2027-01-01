"""Whole runs driven by the step crit run ... next names, whatever came of the step before: builds, serve checks and
Evals that pass, fail, time out or leave their processes behind, writers that end early, windows that pass, budgets
that run out. No command that next names is refused, none that show lists for a candidate is, and every run comes to
its hand-off."""
from datetime import timedelta
import random
import re
import shlex
import unittest
from unittest.mock import patch

from test_run_plans import PlanFixture, lever, limit_causes, plan, status
from crit import records
from crit.run import cli, events, ladder, state
from crit.run.attempt import Attempt
from crit.run.measure import unqualified
from crit.run.records import HEADROOM_REASONS, digest, file_sha, now, read_json

ACCOUNT = {"kpis": [{"kpi": kpi, "start": 1.0, "reached": 1.0, "limit": 2.0, "built": "fixture", "cause": "fixture"}
                    for kpi in ("decode", "prefill", "ttft")]}
# The steps that need a checkpoint crit can cut and study, which the fixture's model is not; and the step that says
# that nothing starts, which no walk may meet.
ABSENT = {"preflight", "recon", "finish_recon", "repair"}


class WalkTests(PlanFixture, unittest.TestCase):
    ladder_scopes = True

    def setUp(self):
        super().setUp()
        self.late = timedelta(0)   # how far the clock was put forward, for a window to pass
        clock = records.utc_now
        for module in ("records", "run.attempt", "run.state", "run.store"):
            patched = patch(f"crit.{module}.utc_now", lambda: clock() + self.late)
            patched.start()
            self.addCleanup(patched.stop)

    def test_every_run_reaches_its_hand_off_on_the_steps_next_names(self):
        named, steps = set(), set(state.STEPS) - ABSENT
        for seed in range(24):
            named |= self.walk(seed)
            if seed >= 2 and named >= steps:   # a few walks meet every step there is
                break
        self.assertEqual(named, steps)

    def walk(self, seed):
        """One run from its creation to the hand-off of its last segment; returns the steps next named on the way."""
        self.random = random.Random(seed)
        self.segments = self.random.choice((1, 2, 3))
        self.recreate(candidate_budget=self.random.choice((1, 2, 4, 6)), attempt_limit=self.random.choice((5, 12, 64)))
        steps, named = [], {"done"}
        while (found := self.store.next(self.run_id))["step"] != "done" or self.segments > 1:
            steps.append(f"{found['step']} {found['candidate'] or ''}")
            named.add(found["step"])
            self.assertLess(len(steps), 400, f"the run does not end: {steps[-20:]}")
            try:
                self.parse(found["command"])
                getattr(self, "take_" + found["step"])(found)
                self.meanwhile(steps)
            except Exception as error:
                raise AssertionError(f"walk {seed}, after {steps[-12:]}: {error}") from error
        self.assertEqual(self.store.get(self.run_id)["errors"], [])
        return named

    def chance(self, probability):
        return self.random.random() < probability

    def parse(self, command):
        """The line next prints is one crit run takes, with the reader's own words in the places it leaves open."""
        if command is not None:
            words = shlex.split(command.replace("--candidates N", "--candidates 1"))
            self.assertEqual(words[:2], ["crit", "run"])
            cli.parser().parse_args(words[2:])

    # What an agent does for each step.

    def take_capture(self, found):
        folder = self.directory / "captured" / re.search(r"--case (\S+)", found["command"]).group(1)
        folder.mkdir()
        (folder / "request.json").write_text("{}", encoding="utf-8")

    def take_resolve(self, found):
        self.resolve()

    def take_plan(self, found):
        at = state.RunState(self.directory)
        self.store.plan_draft(self.run_id, self.directory / "work" / f"plan-{len(at.events)}.json")
        self.store.plan(self.run_id, self.planned(at, stop=self.chance(.15)))

    def planned(self, at, stop=False):
        """The next plan from the newest candidate on the ladder: a stop, where asked and it has an Eval, or a build
        at its rung."""
        parent = max(at.counted, default=None)
        if parent is None:
            return plan(levers=[], forecast=None)
        if stop and any(at.root.glob(f"candidates/{parent}/eval/*.json")):
            return plan(parent, decision="stop", decode=False, prefill=False, levers=[], forecast=None,
                        gaps=limit_causes("decode", "prefill"))
        evidence = at.root / "work" / "terms.json"
        evidence.write_text("{}", encoding="utf-8")
        weakest = [{"kpi": kpi, "term": "fixture", "evidence": "work/terms.json", "levers": [name]}
                   for kpi, name in (("prefill", "chunked-prefill"), ("decode", "graphs"))]
        more = lever("fused-norms", {"decode": {"change": 0.1, "source": "estimate"}})
        return plan(parent, levers=plan()["levers"] + [more], weakest=weakest,
                    gates=f"the plan of event {len(at.events)}")

    def take_candidate(self, found):
        plan_id, parent = re.search(r"name plan_id (\S+) \(parent (\S+)\)", found["why"]).groups()
        self.candidate(plan_id=plan_id, **({} if parent == "None" else {"parent_candidate_id": parent}))

    def take_build(self, found):
        if self.chance(.3) or self.attempt(found["candidate"], "build"):   # .3: a source that needs no build
            self.package({"candidate_id": found["candidate"]})

    def take_serve_check(self, found):
        if self.attempt(found["candidate"], "check"):
            self.check(found["candidate"], "functional", ladder.SERVE_CHECK, .8)

    def take_eval(self, found):
        if self.chance(.1):
            self.store.rung_unreachable(self.run_id, found["candidate"], "small", "fixture: no modeling code")
        else:
            self.attempt(found["candidate"], "eval", self.evaluate)

    take_eval_resume = take_eval

    def evaluate(self, attempt):
        path = attempt.root / "candidates" / attempt.reservation["candidate_id"] / "eval" / f"{attempt.id}.json"
        path.parent.mkdir(exist_ok=True)
        records.write_json(path, {"status": status()})

    def take_record_checks(self, found):
        for gate in ("arithmetic", "functional", "resources"):
            self.check(found["candidate"], gate, state.FROM_EVAL, .9)

    def take_measure(self, found):
        cid = found["candidate"]
        kept = unqualified(self.directory, self.run, cid)
        self.assertEqual(kept["lasting"] + kept["missing"], [], "crit run measure refuses the candidate")
        if self.attempt(cid, "benchmark"):
            package = read_json(self.directory / "candidates" / cid / "package" / "manifest.json")
            data = self.benchmark_data(package, [])
            if self.chance(.2):   # it left less memory free than the run asks
                data["metrics"]["minimum_free_ram_bytes"]["samples"] = [0] * 3
            self.store.append(self.run_id, cid, "benchmark", data)

    def take_seal(self, found):
        failed = {"message": "fixture"} if "--failure" in found["command"] else None
        self.store.seal(self.run_id, found["candidate"], re.search(r"--lifecycle (\w+)", found["command"]).group(1),
                        failed)

    def take_wait(self, found):
        """The attempt named, now that its processes are gone: how it ended, or, where that is recorded, the proof."""
        folder = self.directory / found["why"].split()[0]
        result = read_json(folder / "result.json") if (folder / "result.json").is_file() else None
        self.store.settle(self.run_id, read_json(folder / "reservation.json"), {
            "outcome": result["outcome"] if result else "interrupted", "ended_at": now(), "exit_code": None,
            "cleanup_settled": True if result else self.chance(.7), "logs": [], "failure": "fixture"})

    def take_stop(self, found):
        for candidate in self.store.get(self.run_id)["candidates"]:
            if candidate["eligible"]:
                self.store.select(self.run_id, candidate["candidate_id"])
        self.stop(re.search(r"then stop with (\w+)", found["why"]).group(1))

    def stop(self, reason):
        self.store.stop(self.run_id, reason, critique="fixture", cleanup=self.random.choice(("external", "settled")),
                        headroom=ACCOUNT if reason in HEADROOM_REASONS else None, untested=self.untested())

    def take_hand_off(self, found):
        (self.directory / "summary.md").write_text("fixture", encoding="utf-8")

    def take_resume(self, found):
        self.segments -= 1
        self.store.resume(self.run_id, attempt_limit=self.random.choice((3, 20)), external_cleanup_confirmed=True,
                          candidates=self.random.choice((1, 2)))

    take_done = take_resume   # the user asks for more

    # What else happens to a run.

    def attempt(self, candidate_id, operation, work=lambda attempt: None):
        """An attempt as crit runs one (crit.run.attempt), with its `work`, or ended early in one of the ways one ends.
        Returns whether it completed."""
        end = self.random.choices((None, RuntimeError("fixture"), TimeoutError(), KeyboardInterrupt(), "killed"),
                                  (16, 1, 1, 1, 1))[0]
        attempt = Attempt(self.store, self.run_id, candidate_id, operation, None, operation, operation, operation)
        if end == "killed":   # its writer is gone, and the attempt stays reserved
            return False
        with attempt.running(tee=False):
            if end is not None:
                end.settled = self.chance(.5)
                raise end
            work(attempt)
        attempt.settle()
        return attempt.outcome == "completed"

    def check(self, candidate_id, gate, recorded_by, passes):
        folder = self.directory / "candidates" / candidate_id
        path = folder / "logs" / f"{gate}-{len(events.read(self.directory))}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        self.store.append(self.run_id, candidate_id, "check", {
            "case_id": "case-0001", "package_sha256": digest(read_json(folder / "package" / "manifest.json")),
            "gate": gate, "criteria_sha256": digest(self.run["spec"]["correctness"]),
            "status": "passed" if self.chance(passes) else self.random.choice(("failed", "unverified")),
            "rationale": "fixture", "evidence_level": "artifact_verified", "recorded_at": now(),
            "evidence": [{"path": path.relative_to(self.directory).as_posix(), "sha256": file_sha(path)}],
            "extensions": {"recorded_by": recorded_by}})

    def meanwhile(self, steps):
        """Now and then something next did not name: the run's window passes, the user stops it, a writer ends before
        its record's event, or the agent takes another operation that show lists, or the next plan while a candidate
        is still open."""
        at = state.RunState(self.directory)
        event = self.random.choices((None, "late", "stop", "lost", "operation", "plan"), (60, 4, 2, 6, 8, 8))[0]
        if event == "late" and at.open:
            self.late += timedelta(seconds=at.remaining + 1)
        elif event == "stop" and at.open and at.refusal("stop", reason="cancelled") is None:
            self.stop("cancelled")
        elif event == "lost" and events.kind(events.subject(at.events[-1]) or "") and len(at.events) > 2:
            lost = self.directory / "events" / f"{at.events[-1]['event_id']}.json"
            lost.chmod(0o600)
            lost.unlink()
        elif event == "operation" and at.ids:
            cid = at.ids[-1]
            allowed = self.store.get(self.run_id)["candidate_states"][cid]["allowed"]
            operation = self.random.choice(allowed or [None])
            if operation == "seal":
                self.store.seal(self.run_id, cid, "cancelled", {"message": "fixture"})
            elif operation is not None:
                self.attempt(cid, operation, self.evaluate if operation == "eval" else lambda attempt: None)
        elif (event == "plan" and at.counted and at.candidate(max(at.counted))["state"] in ("evaluated", "sealed")
              and at.refusal("candidate") is None):
            recorded = self.store.plan(self.run_id, self.planned(at))
            self.candidate(plan_id=recorded["plan_id"], parent_candidate_id=recorded["parent_candidate_id"])
        else:
            return
        steps.append(f"({event})")


if __name__ == "__main__":
    unittest.main()
