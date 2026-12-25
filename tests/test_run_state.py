"""The run's explicit state: crit run ... next names the one next step from the records, and plan --draft writes the
next plan's skeleton with the facts crit computes for it."""
import contextlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from support.runs import RunFixture
from crit.run import state
from crit.run.cli import main
from crit.run.records import digest, file_sha, now, read_json


class NextStepTests(RunFixture, unittest.TestCase):
    ladder_scopes = True

    def step(self):
        return self.store.next(self.run_id)

    def test_next_walks_candidate_1_up_its_rung_and_drafts_the_next_plan(self):
        self.assertEqual(self.step()["step"], "capture")
        self.resolve()
        found = self.step()
        self.assertEqual((found["step"], found["command"].split(f"--id {self.run_id} ")[1]),
                         ("plan", "plan --draft --record plan.json"))
        plan_id = self.first_plan()
        self.assertEqual(self.step()["step"], "candidate")
        self.assertIn(plan_id, self.step()["why"])
        candidate = self.candidate(plan_id=plan_id, lever_fates={})
        cid = candidate["candidate_id"]
        self.assertEqual((self.step()["step"], self.step()["candidate"]), ("build", cid))
        package = self.package(candidate)
        self.assertEqual(self.step()["step"], "serve_check")
        path = self.directory / "candidates" / cid / "logs" / "serve-check-fixture.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"checks": []}', encoding="utf-8")
        self.store.append(self.run_id, cid, "check", {
            "case_id": "case-0001", "package_sha256": digest(package), "gate": "functional",
            "criteria_sha256": digest(self.run["spec"]["correctness"]), "status": "passed", "rationale": "fixture",
            "evidence": [{"path": path.relative_to(self.directory).as_posix(), "sha256": file_sha(path)}],
            "evidence_level": "artifact_verified", "recorded_at": now(),
            "extensions": {"recorded_by": "crit run serve --check"}})
        found = self.step()
        self.assertEqual((found["step"], found["command"].split(f"--id {self.run_id} ")[1]),
                         ("seal", f"seal --candidate {cid} --lifecycle built"))
        self.assertEqual(found["state"]["candidates"][0]["state"], "serve_checked")
        # Rung 1 is sealed without an Eval: its seal step says to sweep and record routes first, as a seal ends both.
        self.assertIn(f"ablate --candidate {cid} --set", found["why"])
        self.assertIn(f"record-routes --candidate {cid}", found["why"])
        self.store.seal(self.run_id, cid, "built")
        self.assertEqual(self.step()["step"], "plan")
        # plan --draft writes the skeleton of candidate 2's plan, the plugin round from candidate 1.
        target = self.root / "plan.json"
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            code = main(["--root", str(self.store.root), "--id", self.run_id, "plan", "--draft", "--record",
                         str(target)])
        self.assertEqual(code, 0)
        drafted = json.loads(output.getvalue())
        self.assertEqual(read_json(target), drafted["plan"])
        self.assertEqual(drafted["plan"]["parent_candidate_id"], cid)
        self.assertEqual((drafted["facts"]["objective"]["candidate"], drafted["facts"]["objective"]["name"]),
                         (2, "plugin_round"))
        with self.assertRaisesRegex(ValueError, "exists"):
            self.store.plan_draft(self.run_id, target)
        # The CLI prints the step on stderr and the JSON on stdout.
        errors, output = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            self.assertEqual(main(["--root", str(self.store.root), "--id", self.run_id, "next"]), 0)
        self.assertTrue(errors.getvalue().startswith("next: plan"))
        self.assertEqual(json.loads(output.getvalue())["step"], "plan")

    def test_a_failed_build_is_a_draft_to_seal(self):
        self.resolve()
        cid = self.candidate(plan_id=self.first_plan(), lever_fates={})["candidate_id"]
        reservation = self.store.reserve(self.run_id, cid, "build")
        self.assertEqual(self.step()["step"], "wait")
        self.store.settle(self.run_id, reservation, {"outcome": "failed", "ended_at": now(), "exit_code": 1,
                                                     "cleanup_settled": True, "logs": [], "failure": "fixture"})
        found = self.step()
        self.assertEqual((found["step"], found["state"]["candidates"][0]["state"]), ("seal", "build_failed"))
        self.assertIn("--lifecycle build_failed", found["command"])


class ReadyPlanTests(unittest.TestCase):
    """Which recorded plans a candidate can still be built from (RunState.ready), the newest of which next names: a
    plan whose candidates never reached the ladder is behind the run once a plan recorded after it has put its
    candidate there (a run that changed course from the same parent)."""

    def at(self, plans, counted=(), stopped=None):
        """A run whose plans are (id, candidate, changes over a build plan of the open segment)."""
        at = state.RunState("run")
        vars(at).update(
            plans=[{"plan_id": plan_id, "segment_id": "segment-0002", "parent_candidate_id": None, "decision": "build",
                    "superseded_by": None, "candidate_id": cid, "candidate_ids": [cid] if cid else [], **changes}
                   for plan_id, cid, changes in plans],
            counted=dict.fromkeys(counted, "segment-0002"), standing={"stopping_reason": stopped},
            bounds={"segment_id": "segment-0002", "deadline_at": "2999-01-01T00:00:00.000Z",
                    "limits": {"candidate_budget": 9}})
        return at

    def test_a_plan_is_ready_until_it_or_a_later_one_has_a_candidate_on_the_ladder(self):
        first, second, third = ("plan-0001", "candidate-0001", {}), ("plan-0002", "candidate-0002", {}), \
            ("plan-0003", None, {})
        for plans, counted, ready in (
                ([first, second, third], ["candidate-0001"], ["plan-0002", "plan-0003"]),   # a draft's plan: its fix
                ([first, second, third], ["candidate-0002"], ["plan-0003"]),
                ([first, second], ["candidate-0002"], []),
                ([first, ("plan-0002", None, {"decision": "stop"})], [], []),
                ([("plan-0002", None, {"superseded_by": "plan-0003"}), third], [], ["plan-0003"]),
                ([("plan-0001", None, {"segment_id": "segment-0001"}), third], [], ["plan-0003"])):
            with self.subTest(plans=plans, counted=counted):
                self.assertEqual([plan["plan_id"] for plan in self.at(plans, counted).ready], ready)
        self.assertEqual(self.at([third], stopped="budget_exhausted").ready, [], "a stopped run builds nothing")

    def test_next_builds_the_newest_ready_plan_or_plans(self):
        with patch("crit.run.ladder.uncertified", lambda root: None), \
                patch.object(state.RunState, "refusal", lambda *args, **asked: None):
            # plan-0002's candidate failed its checks; plan-0003, from the same parent, reached the ladder.
            passed = self.at([("plan-0002", "candidate-0004", {}), ("plan-0003", "candidate-0009", {})],
                             ["candidate-0009"])
            self.assertEqual(next(state._planning(passed)).name, "plan")
            found = next(state._planning(self.at([("plan-0001", "candidate-0002", {}), ("plan-0002", None, {})],
                                                 ["candidate-0002"])))
        self.assertEqual(found.name, "candidate")
        self.assertIn("plan-0002", found.why)


class CommandTableTests(RunFixture, unittest.TestCase):
    """The one table of commands (crit.run.state.COMMANDS): every state of a candidate has a legal action, next names
    only commands the table lets start, and every operation refuses outside its states with the table's reason; an
    interrupted attempt (an ablate's, unsettled) holds every other operation until it is settled."""

    def test_every_state_has_a_legal_action_and_each_step_is_a_command_of_the_table(self):
        for name in state.CANDIDATE_STATES:
            with self.subTest(state=name):
                legal = [op for op, states in state.OPERATIONS.items() if name in states]
                # running waits or settles, sealed plans from it: neither starts an operation on the candidate
                self.assertTrue(legal or name in {"running", "sealed"}, name)
                self.assertIn(name, state.WHY)
                at = SimpleNamespace(candidate=lambda cid: {"candidate": cid, "state": name, "detail": "fixture"})
                for op in state.OPERATIONS:
                    self.assertIn(state._state_takes, state.COMMANDS[op])
                    refused = state._state_takes(at, state.Asked(op, "candidate-0009"))
                    self.assertEqual(refused is None, name in state.OPERATIONS[op], (op, name))
                    if refused:
                        self.assertIn(state.WHY[name].split(":")[0].format(cid="candidate-0009", detail="fixture"),
                                      refused)
        for step, command in state.STEPS.items():
            self.assertIn(command, {None, *state.COMMANDS}, step)

    def test_next_names_a_command_the_table_allows_on_the_open_candidate(self):
        self.resolve()
        cid = self.candidate(plan_id=self.first_plan(), lever_fates={})["candidate_id"]
        found = self.store.next(self.run_id)
        row = found["state"]["candidates"][0]
        self.assertEqual((found["step"], row["state"]), ("build", "created"))
        self.assertIsNone(state.RunState(self.directory).refusal(state.STEPS[found["step"]], candidate=cid))
        # show lists the same state and the operations the table allows in it
        self.assertEqual(self.store.get(self.run_id)["candidate_states"][cid],
                         {"state": "created", "allowed": ["build", "seal"]})
        # A plugin package with no build step is packaged from its retained source, as the step's why says.
        import re
        source = re.search(r'package --candidate \S+ --source "([^"]+)"', found["why"]).group(1)
        self.store.package(self.run_id, cid, source,
                           {"build": {"toolchain": {"identity": "host fixture"}, "dependencies": [], "command": ["none"]}})
        self.assertEqual(self.store.next(self.run_id)["step"], "serve_check")

    def test_reserve_holds_every_caller_to_the_phase_order(self):
        # No Eval before a passed serve --check, no measurement before a completed Eval, for every caller of reserve
        self.resolve()
        cid = self.candidate(plan_id=self.first_plan(), lever_fates={})["candidate_id"]
        with self.assertRaisesRegex(ValueError, "is created, where crit run's eval does not start: it is not built"):
            self.store.reserve(self.run_id, cid, "eval")
        self.package({"candidate_id": cid})
        with self.assertRaisesRegex(ValueError, "is packaged, where crit run's eval does not start: its serve --check "
                                                "has not passed"):
            self.store.reserve(self.run_id, cid, "eval")
        self.serve_checked(cid)
        with self.assertRaisesRegex(ValueError, "is serve_checked, where crit run's benchmark does not start: it has "
                                                "no completed Eval"):
            self.store.reserve(self.run_id, cid, "benchmark")
        self.eval_completed(cid)
        self.store.reserve(self.run_id, cid, "benchmark")   # evaluated: a measurement starts

    def test_an_unsettled_attempt_holds_every_operation_with_the_tables_reason(self):
        # 2026-11-23: an ablation interrupted before it settled left its attempt reserved; nothing may start beside
        # it, and next says to wait for it or settle it.
        self.resolve()
        cid = self.candidate(plan_id=self.first_plan(), lever_fates={})["candidate_id"]
        reservation = self.store.reserve(self.run_id, cid, "build")
        self.assertEqual(self.store.next(self.run_id)["step"], "wait")
        for op in ("build", "check", "eval", "benchmark"):
            with self.subTest(operation=op), self.assertRaisesRegex(ValueError, "is running, where crit run's "
                                                                                f"{op} does not start: .*settle"):
                self.store.reserve(self.run_id, cid, op)
        with self.assertRaisesRegex(ValueError, "is running, where crit run's seal does not start"):
            self.store.seal(self.run_id, cid, "build_failed", failure="fixture")
        self.store.settle(self.run_id, reservation, {"outcome": "interrupted", "ended_at": now(), "exit_code": 130,
                                                     "cleanup_settled": True, "logs": [], "failure": "fixture"})
        self.store.reserve(self.run_id, cid, "build")   # settled: the table's build starts again


class EvaluatedStepTests(unittest.TestCase):
    """An evaluated candidate's next step is one its command takes: where its checks keep its benchmarks exploratory,
    measure refuses it and a completed seal needs them, so next names seal built, and the refusals name it too."""

    def test_an_evaluated_candidate_whose_benchmarks_cannot_qualify_is_sealed_built(self):
        from test_run_plans import PlanFixture, plan, status

        class Fixture(PlanFixture, unittest.TestCase):
            def runTest(self):
                pass
        f = Fixture()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.resolve()
        cid = f.candidate(plan_id=f.store.plan(f.run_id, plan(levers=[], forecast=None))["plan_id"])["candidate_id"]
        package = f.package(read_json(f.directory / "candidates" / cid / "candidate.json"))
        path = f.directory / "candidates" / cid / "logs" / "check-fixture.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"checks": []}', encoding="utf-8")

        def check(status_, by):
            f.store.append(f.run_id, cid, "check", {
                "case_id": "case-0001", "package_sha256": digest(package), "gate": "functional",
                "criteria_sha256": digest(f.run["spec"]["correctness"]), "status": status_, "rationale": "fixture",
                "evidence": [{"path": path.relative_to(f.directory).as_posix(), "sha256": file_sha(path)}],
                "evidence_level": "artifact_verified", "recorded_at": now(), "extensions": {"recorded_by": by}})
        check("passed", "crit run serve --check")
        f.evaluated(cid, status())
        self.assertEqual(f.store.next(f.run_id)["step"], "record_checks")
        check("unverified", "crit run check --from-eval")   # Eval could not verify its functional check
        found = f.store.next(f.run_id)
        self.assertEqual((found["step"], found["state"]["candidates"][-1]["state"]), ("seal", "evaluated"))
        self.assertIn(f"seal --candidate {cid} --lifecycle built", found["command"])
        self.assertIn("cannot qualify", found["why"])
        from crit.run.measure import refusal, unqualified   # what crit run measure refuses it with
        said = refusal(cid, unqualified(f.directory, f.run, cid))
        self.assertRegex(said, f"seal it built .*seal --candidate {cid} --lifecycle built")
        with self.assertRaisesRegex(ValueError, "seal it built"):
            f.store.seal(f.run_id, cid, "completed")
        f.store.seal(f.run_id, cid, "built")   # the step next named is one the store takes
        self.assertEqual(f.store.next(f.run_id)["step"], "plan")


if __name__ == "__main__":
    unittest.main()
