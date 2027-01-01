"""What a finished build leaves open (crit.run.untested): the defaults nothing in the run tested and what limits its
speed, computed from the run's records, and the stop that answers for them."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support.engines import write_package
from support.runs import RunFixture
from crit.run import plans, untested

OPTIONS = {"chunk": {"type": "int", "default": 512, "description": "tokens a prompt chunk holds"},
           "policy": {"type": "choice", "choices": ["recent", "ranked"], "default": "recent", "description": "victims"},
           "graphs": {"type": "bool", "default": True, "description": "captured rounds"},
           "tier": {"type": "choice", "choices": ["auto", "ram"], "default": "auto", "description": "where"},
           "workers": {"type": "int", "default": -1, "description": "-1: the plugin's"},
           "store": {"type": "str", "default": "", "description": "a path"}}


class UntestedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.candidate("candidate-0001")

    def candidate(self, name, **options):
        folder = self.root / "candidates" / name
        package = write_package(folder / "package")
        manifest = package / "plugins" / "toy-model" / "plugin.json"
        value = json.loads(manifest.read_text(encoding="utf-8"))
        manifest.write_text(json.dumps({**value, "options": OPTIONS}), encoding="utf-8")
        configuration = json.loads((package / "configuration.json").read_text(encoding="utf-8"))
        if options:
            configuration["plugins"].setdefault("options", {})["toy-model"] = options
        (folder / "candidate.json").write_text(json.dumps({"configuration": configuration}), encoding="utf-8")

    def names(self, **found):
        found = found or untested.defaults(self.root)
        return [row["option"] for row in found["options"].get("toy-model", [])]

    def test_a_default_nothing_served_at_another_value_is_untested(self):
        found = untested.defaults(self.root)
        self.assertEqual(found["candidate"], "candidate-0001")
        self.assertEqual(self.names(), ["chunk", "graphs", "policy"])          # no path, and none the plugin picks
        self.assertEqual(found["at_load"], {"toy-model": ["tier", "workers"]})
        self.assertEqual(found["options"]["toy-model"][0], {"option": "chunk", "default": 512, "type": "int",
                                                            "what": "tokens a prompt chunk holds"})

    def test_an_ablation_and_an_evaluated_candidate_test_an_option(self):
        logs = self.root / "candidates/candidate-0001/logs"
        logs.mkdir()
        (logs / "ablation-attempt-0001.json").write_text(json.dumps({"variants": [
            {"name": "full"}, {"name": "set:toy-model.chunk=2048;toy-model.tier=ram"},
            {"name": "set:toy-model.graphs=false", "state": "refused"}]}), encoding="utf-8")
        self.assertEqual(self.names(), ["graphs", "policy"])                    # a refused variant measured nothing
        self.candidate("candidate-0002", policy="ranked")
        self.assertEqual(self.names(**untested.defaults(self.root, "candidate-0001")), ["graphs", "policy"])
        with mock.patch.object(plans, "completed_evals", lambda root, name: ["an eval"]):
            self.assertEqual(self.names(**untested.defaults(self.root, "candidate-0001")), ["graphs"])
        self.assertEqual(self.names(), ["graphs"])                              # what the configuration sets is no default

    def test_a_faster_summation_order_no_candidate_took_is_listed(self):
        apart = self.root / "work/sweep/orders"
        apart.mkdir(parents=True)
        (apart / "some-kernel.json").write_text(json.dumps({"orders": {"lanes": 4}}), encoding="utf-8")
        found = untested.defaults(self.root)
        self.assertEqual([(row["kernel"], row["orders"]) for row in found["orders"]], [("some-kernel", {"lanes": 4})])
        self.assertIn(untested.ORDERS, untested.owed(found))
        taken = self.root / "candidates/candidate-0001/package/plugins/toy-model/tuning"
        taken.mkdir()
        (taken / "some-kernel.json").write_text(json.dumps({"orders": {"lanes": 4}}), encoding="utf-8")
        self.assertEqual(untested.defaults(self.root)["orders"], [])

    def test_the_record_answers_for_every_plugin_that_leaves_defaults(self):
        found = untested.defaults(self.root)
        for given in (None, {}, {"toy-model": "TODO: why these were left"}):
            with self.assertRaisesRegex(ValueError, r"toy-model \(chunk, graphs, policy\)"):
                untested.check(found, given)
        with self.assertRaisesRegex(ValueError, "names other, which leaves no default"):
            untested.check(found, {"toy-model": "no prompt is longer", "other": "x"})
        self.assertEqual(untested.check(found, {"toy-model": "no prompt is longer"}), {"toy-model": "no prompt is longer"})

    def test_the_draft_lists_them_with_what_limits_the_speed(self):
        value = untested.draft(self.root)
        self.assertEqual(list(value["stop"]["untested"]), ["toy-model"])
        self.assertEqual([row["kpi"] for row in value["stop"]["headroom"]["kpis"]], ["decode", "prefill", "ttft"])
        self.assertIsNone(value["facts"]["limits"])
        status = {"kpis": {"decode": {"score": 60.0, "ceiling": 120.0, "fraction_of_ceiling": 0.5}},
                  "gaps": [{"kpi": "decode", "name": "host", "projected_gain": 0.1},
                           {"kpi": "decode", "name": "misses", "projected_gain": 0.4}]}
        with (mock.patch.object(plans, "newest_eval", lambda root: root / "candidates/candidate-0001/eval/a.json"),
              mock.patch.object(plans, "read_status", lambda path: status)):
            value = untested.draft(self.root)
        self.assertEqual([gap["name"] for gap in value["facts"]["limits"]["gaps"]], ["misses", "host"])
        self.assertEqual((value["stop"]["headroom"]["kpis"][0]["reached"], value["stop"]["headroom"]["kpis"][0]["limit"]),
                         (60.0, 120.0))


class StopTests(RunFixture, unittest.TestCase):
    def test_a_finished_build_answers_and_the_run_keeps_both_lists(self):
        run = self.store.create({**self.data, "candidate_budget": 1})["run"]["run_id"]
        found = {"candidate": "candidate-0001", "options": {"toy-model": [{"option": "chunk"}]}, "at_load": {}, "orders": []}
        account = {"kpis": [{"kpi": kpi, "start": 1.0, "reached": 1.0, "limit": 2.0, "built": "x", "cause": "x"}
                            for kpi in ("decode", "prefill", "ttft")]}
        with (mock.patch.object(untested, "defaults", lambda *a: found),
              mock.patch("crit.run.state._reason_holds", lambda *a: None),
              mock.patch.object(plans, "stop_plan_missing", lambda *a: None)):
            with self.assertRaisesRegex(ValueError, "toy-model \\(chunk\\)"):
                self.store.stop(run, "search_exhausted", critique="c", headroom=account)
            state = self.store.stop(run, "search_exhausted", critique="c", headroom=account,
                                    untested={"toy-model": "no prompt is longer"})["state"]
        self.assertEqual(state["left_open"], {**found, "untested": {"toy-model": "no prompt is longer"}, "limits": None})

    def test_the_draft_never_overwrites(self):
        run = self.store.create(self.data)["run"]["run_id"]
        path = self.root / "stop.json"
        self.assertIn("facts", self.store.stop_draft(run, path))
        self.assertIn("untested", json.loads(path.read_text(encoding="utf-8")))
        with self.assertRaisesRegex(ValueError, "exists: stop --draft writes a new skeleton"):
            self.store.stop_draft(run, path)


if __name__ == "__main__":
    unittest.main()
