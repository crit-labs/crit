"""A run's event log (crit.run.events), the one account of where the run stands: every record tells its own event
again when a writer ended before it did, and a log or a record that does not hold is never read as if it did."""
import unittest

from test_run_plans import PlanFixture, plan, status
from crit.run import events, state
from crit.run.records import now, read_json, write_json


class EventLogTests(PlanFixture, unittest.TestCase):
    def log(self):
        return sorted((self.directory / "events").glob("event-*.json"))

    def lose(self, count=1):
        """The run as a writer left it that ended before the newest `count` events. Returns those events."""
        lost = [(path, read_json(path)) for path in self.log()[-count:]]
        for path, _ in lost:
            path.chmod(0o600)
            path.unlink()
        return [event for _, event in lost]

    def heals(self, count=1):
        """The newest `count` events, each a record's, are told again by their records alone, and the run stands where
        it did. Returns their types."""
        stood = events.standing(events.read(self.directory))
        lost = self.lose(count)
        records = [events.subject(event) for event in lost]
        self.assertEqual(events.missing(self.directory), records)
        self.assertEqual(state.complete(self.directory), records)
        self.assertEqual([{**read_json(path), "recorded_at": None} for path in self.log()[-count:]],
                         [{**event, "recorded_at": None} for event in lost])
        self.assertEqual(events.standing(events.read(self.directory)), stood)
        self.assertEqual(state.complete(self.directory), [])   # told once
        return {event["event_type"] for event in lost}

    def settle(self, reservation, outcome="failed", cleanup=True):
        return self.store.settle(self.run_id, reservation, {
            "outcome": outcome, "ended_at": now(), "exit_code": None, "cleanup_settled": cleanup, "logs": [],
            "failure": "fixture"})

    def test_every_record_tells_the_event_its_writer_left_out(self):
        run, told = self.run_id, self.heals()
        discovery = self.store.reserve(run, None, "discovery")
        told |= self.heals()
        self.settle(discovery)
        told |= self.heals()
        self.resolve()
        told |= self.heals()
        plan_id = self.store.plan(run, plan(levers=[], forecast=None))["plan_id"]
        told |= self.heals()
        cid = self.candidate(plan_id=plan_id)["candidate_id"]
        told |= self.heals()
        build = self.store.reserve(run, cid, "build")
        told |= self.heals()
        self.settle(build, cleanup=False)
        told |= self.heals()
        self.settle(build)
        told |= self.heals()
        package = self.package({"candidate_id": cid})
        told |= self.heals()
        self.serve_checked(cid)
        told |= self.heals()
        self.store.plan_outcome(run, cid, self.evaluated(cid, status()))
        told |= self.heals()
        self.store.append(run, cid, "benchmark", self.benchmark_data(package, []))
        told |= self.heals()
        self.store.seal(run, cid, "completed")
        told |= self.heals(2)   # the outcome and the seal
        self.store.stop(run, "cancelled")
        self.store.resume(run, external_cleanup_confirmed=True, candidates=1)
        told |= self.heals()
        self.assertEqual(told, {event_type for _, event_type, _ in events.RECORDS})
        self.assertEqual(self.store.get(run)["errors"], [])

    def test_a_record_is_published_once(self):
        self.resolve()
        inputs, log = read_json(self.directory / "inputs.json"), self.log()
        self.assertEqual(events.publish(self.directory, "inputs.json", inputs), inputs)
        self.assertEqual(self.log(), log)
        with self.assertRaisesRegex(ValueError, "inputs.json exists with other content"):
            events.publish(self.directory, "inputs.json", {**inputs, "created_at": now()})

    def test_events_of_an_earlier_crit_name_their_records_by_id(self):
        cid = self.first()["candidate_id"]
        self.store.seal(self.run_id, cid, "built")
        self.store.stop(self.run_id, "cancelled")
        self.store.resume(self.run_id, external_cleanup_confirmed=True, candidates=1)
        by_id = {"run_created", "segment_resumed", "candidate_created", "candidate_sealed"}
        for path in self.log():
            event = read_json(path)
            if event["event_type"] in by_id:
                by_id.remove(event["event_type"])
                write_json(path, {**event, "reference": None})
        self.assertEqual(by_id, set())
        self.assertEqual(events.missing(self.directory), [])
        self.assertEqual(self.store.get(self.run_id)["errors"], [])

    def test_a_log_with_a_gap_is_refused(self):
        self.resolve()
        self.log()[0].unlink()
        with self.assertRaisesRegex(ValueError, "events/event-0001.json is missing: the run's log has event-0002.json "
                                                "in its place"):
            self.store.next(self.run_id)

    def test_a_damaged_record_tells_no_event(self):
        cid = self.first()["candidate_id"]
        self.store.append(self.run_id, cid, "check", read_check(self.directory, cid))
        self.lose()
        log, newest = self.log(), sorted((self.directory / "candidates" / cid / "checks").glob("*.json"))[-1]
        write_json(newest, {**read_json(newest), "status": "perhaps"})
        self.assertEqual(state.complete(self.directory), [])
        self.assertEqual(self.log(), log)
        found = self.store.get(self.run_id)
        self.assertEqual(([error["file"] for error in found["errors"]], found["candidates"]),
                         ([f"candidates/{cid}"], []))

    def test_a_record_changed_after_its_event_takes_its_candidate_out(self):
        cid = self.first()["candidate_id"]
        path = sorted((self.directory / "candidates" / cid / "checks").glob("*.json"))[-1]
        write_json(path, {**read_json(path), "rationale": "another story"})
        found = self.store.get(self.run_id)
        self.assertEqual(found["candidates"], [])
        self.assertIn(f"candidates/{cid}/checks/{path.name} changed after the run recorded it",
                      found["errors"][0]["error"])

    def test_an_attempt_is_settled_again_once_its_processes_are_gone(self):
        self.resolve()
        plan_id = self.store.plan(self.run_id, plan(levers=[], forecast=None))["plan_id"]
        cid = self.candidate(plan_id=plan_id)["candidate_id"]
        build = self.store.reserve(self.run_id, cid, "build")
        folder = self.directory / "candidates" / cid / "attempts" / build["attempt_id"]
        self.settle(build, "interrupted", cleanup=False)
        kept = (folder / "result.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "Unsettled attempt cannot be sealed"):
            self.store.seal(self.run_id, cid, "cancelled", {"message": "fixture"})
        self.assertIn("settle it again", self.store.next(self.run_id)["why"])
        for outcome, cleanup in (("failed", True), ("interrupted", False)):   # it adds the proof, nothing else
            with self.assertRaisesRegex(ValueError, "is settled as interrupted"):
                self.settle(build, outcome, cleanup)
        proof = self.settle(build, "interrupted")
        self.assertEqual(self.settle(build, "interrupted"), proof)   # proven once
        self.assertEqual((folder / "result.json").read_bytes(), kept)
        self.store.seal(self.run_id, cid, "cancelled", {"message": "fixture"})


def read_check(root, candidate_id):
    """The payload of the candidate's newest check, to record it again."""
    check = read_json(sorted((root / "candidates" / candidate_id / "checks").glob("check-*.json"))[-1])
    return {key: value for key, value in check.items() if key not in ("record_kind", "schema_version", "run_id",
                                                                      "candidate_id", "segment_id", "check_id")}


if __name__ == "__main__":
    unittest.main()
