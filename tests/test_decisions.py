"""Measured decisions (crit_plugins.decisions): a recorded choice is replayed, another key measures again."""
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference/core/python"))
sys.path.insert(0, str(ROOT / "cli"))

from crit_plugins import decisions, policy  # noqa: E402


class Decisions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(decisions.use_record, None)
        self.path = Path(self.tmp.name) / "decisions.json"
        decisions.use_record(None)
        decisions.use_record(None)          # the process's second load: what it measures is a warm load's
        self.calls = 0

    def settle(self, cpu, key=None, share=0.8):
        def measure():
            self.calls += 1
            return {"cpu": cpu, "link": 100.0}
        return decisions.settle("offload", "misses", key=key or {"device": "a", "hidden": 8}, measure=measure,
                                decide=lambda found: "cpu" if found["cpu"] < share * found["link"] else "link")

    def test_a_near_tie_measured_twice_can_part_and_a_record_holds_it(self):
        self.assertEqual(self.settle(79.0), "cpu")
        first = decisions.report()
        self.assertEqual((first["measured"], first["decisions"][0]["source"]), (1, "measured"))
        decisions.write(self.path)
        decisions.use_record(None)                      # another process, no record: the tie falls the other way
        self.assertEqual(self.settle(81.0), "link")
        self.assertNotEqual(decisions.report()["digest"], first["digest"])
        decisions.use_record(self.path)                 # another process with the record
        self.assertEqual(self.settle(81.0), "cpu")
        again = decisions.report()
        self.assertEqual((again["measured"], again["decisions"][0]["source"], again["digest"]),
                         (0, "recorded", first["digest"]))
        self.assertEqual(again["decisions"][0]["measurement"], {"cpu": 79.0, "link": 100.0})
        self.assertEqual(self.calls, 2)                 # the recorded load timed nothing

    def test_a_record_for_another_key_is_measured_again_and_says_so(self):
        self.settle(50.0)
        decisions.write(self.path)
        decisions.use_record(self.path)
        self.assertEqual(self.settle(90.0, key={"device": "b", "hidden": 8}), "link")
        row = decisions.settled("offload", "misses")
        self.assertEqual(row["source"], "measured")
        self.assertIn("another key", row["stale"])

    def test_a_record_holds_a_decision_once_a_key_and_replays_each(self):
        # A decision keyed by the context (a prompt-span calibration) recorded at the run's context and at the lower
        # one the checks reopen at: each load replays its own, neither measures.
        small, large = {"device": "a", "context": 49152}, {"device": "a", "context": 200000}
        self.settle(50.0, key=large)
        at_large = decisions.report()["decisions"]
        decisions.use_record(None)
        self.settle(90.0, key=small)
        at_small = decisions.report()["decisions"]
        rows = decisions.merge(at_large, at_small, at_large)
        self.assertEqual([row["key"]["context"] for row in rows], [200000, 49152])
        decisions.write(self.path, rows)
        calls = self.calls
        for key, choice in ((small, "link"), (large, "cpu")):
            decisions.use_record(self.path)
            self.assertEqual(self.settle(70.0, key=key), choice)
            self.assertEqual(decisions.settled("offload", "misses")["source"], "recorded")
        self.assertEqual(self.calls, calls)
        decisions.use_record(self.path)
        self.settle(70.0, key={"device": "a", "context": 8192})   # a context recorded at neither is measured
        self.assertIn("another key", decisions.settled("offload", "misses")["stale"])
        value = json.loads(self.path.read_text(encoding="utf-8"))
        value["decisions"].append(value["decisions"][0])
        self.path.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaises(decisions.DecisionError):
            decisions.read(self.path)

    def test_the_record_command_measures_at_the_checks_lower_context_too(self):
        from crit.decisions import contexts_of
        self.assertEqual(contexts_of(None), [None])
        self.assertEqual(contexts_of(200000), [200000, 49152])
        self.assertEqual(contexts_of(4096), [4096])   # below the lower context's floor: one context

    def test_a_first_loads_measurement_is_not_replayed_and_a_warm_loads_is(self):
        with mock.patch.object(policy, "_LOADS", itertools.count(1)):
            decisions.use_record(None)                  # a process's first load: stores built, pages read cold
            self.settle(50.0)
            self.assertEqual(decisions.settled("offload", "misses")["conditions"], {"load": 1, "first_load": True})
            decisions.write(self.path)
            decisions.use_record(self.path)             # its second load reads the record and measures again
            self.assertEqual(self.settle(90.0), "link")
            row = decisions.settled("offload", "misses")
            self.assertEqual((row["source"], row["conditions"]), ("measured", {"load": 2, "first_load": False}))
            self.assertIn("first load", row["stale"])
            decisions.write(self.path)
            decisions.use_record(self.path)             # the warm load's record answers
            self.assertEqual(self.settle(10.0), "link")
            self.assertEqual(decisions.settled("offload", "misses")["source"], "recorded")
        self.assertEqual(self.calls, 2)

    def test_a_record_that_does_not_say_how_it_was_measured_is_measured_again(self):
        self.settle(50.0)
        decisions.write(self.path)
        record = json.loads(self.path.read_text(encoding="utf-8"))
        for row in record["decisions"]:
            del row["conditions"]                       # a record written before decisions carried conditions
        self.path.write_text(json.dumps(record), encoding="utf-8")
        decisions.use_record(self.path)
        self.assertEqual(self.settle(90.0), "link")
        self.assertIn("does not say how", decisions.settled("offload", "misses")["stale"])

    def test_a_later_start_decides_from_what_an_earlier_one_measured_and_a_record_answers_before_it(self):
        # What an engine measured is its later starts' (known(), follow(); crit_core.start_record keeps it), and they
        # choose from it again, since what a choice follows beside the measurement may be another one now.
        self.assertEqual(self.settle(50.0), "cpu")
        rows = json.loads(json.dumps(policy.current().decisions.known()))   # through the file
        decisions.write(self.path)
        decisions.use_record(None)
        policy.current().decisions.follow(rows)
        self.assertEqual(self.settle(90.0), "cpu")
        row = decisions.settled("offload", "misses")
        self.assertEqual((row["source"], row["measurement"]), ("kept", {"cpu": 50.0, "link": 100.0}))
        self.assertEqual(decisions.report()["measured"], 0)
        decisions.use_record(None)
        policy.current().decisions.follow(rows)
        self.assertEqual(self.settle(90.0, share=0.4), "link")
        self.assertEqual(self.settle(95.0, key={"device": "b", "hidden": 8}), "link")   # another key, another decision
        known = policy.current().decisions.known()
        self.assertEqual([(row["key"]["device"], row["choice"]) for row in known], [("a", "cpu"), ("b", "link")])
        self.assertEqual(self.calls, 2)

        decisions.use_record(self.path)                                  # the package's record answers first
        policy.current().decisions.follow([{**rows[0], "measurement": {"cpu": 90.0, "link": 100.0}}])
        self.assertEqual(self.settle(90.0), "cpu")
        self.assertEqual(decisions.settled("offload", "misses")["source"], "recorded")
        decisions.use_record(self.path)
        policy.current().decisions.follow([{**rows[0], "key": {"device": "c"}}])
        self.assertEqual(self.settle(90.0, key={"device": "c"}), "cpu")   # and the earlier start where it does not
        row = decisions.settled("offload", "misses")
        self.assertEqual(row["source"], "kept")
        self.assertIn("another key", row["stale"])
        self.assertEqual(self.calls, 2)
        with self.assertRaises(decisions.DecisionError):
            policy.current().decisions.follow([{"plugin": "offload", "name": "misses"}])

    def test_a_process_settles_a_decision_once(self):
        self.assertEqual(self.settle(50.0), "cpu")
        self.assertEqual(self.settle(95.0), "cpu")
        self.assertEqual(self.calls, 1)

    def test_tuples_and_lists_are_one_key(self):
        decisions.settle("p", "n", key={"shape": (2, 3)}, measure=dict, decide=lambda _: [1, 2])
        decisions.write(self.path)
        decisions.use_record(self.path)
        choice = decisions.settle("p", "n", key={"shape": [2, 3]}, measure=lambda: self.fail("measured"),
                                  decide=lambda _: None)
        self.assertEqual(choice, [1, 2])

    def test_what_is_not_a_record_or_not_json_is_refused(self):
        self.path.write_text(json.dumps({"version": 0, "decisions": []}), encoding="utf-8")
        decisions.use_record(self.path)
        with self.assertRaises(decisions.DecisionError):
            self.settle(50.0)
        decisions.use_record(None)
        with self.assertRaises(decisions.DecisionError):
            decisions.settle("p", "n", key={"a": 1}, measure=lambda: {"x": float("nan")}, decide=lambda _: 1)
        with self.assertRaises(decisions.DecisionError):
            decisions.settle("p", "n", key=["a"], measure=dict, decide=lambda _: 1)

    def test_a_record_made_for_another_engine_is_measured_again_and_says_so(self):
        # A record keeps the identity of the engine it was measured on (engine_identity: its configuration, tuning
        # tables and plugins): a candidate that changed its kernel tables or KV options and kept its parent's record
        # replayed decisions timed on another engine, and its serve --check failed decisions_alike and step_memory.
        self.settle(50.0)
        decisions.write(self.path, identity="a" * 64)
        decisions.use_record(self.path, identity="a" * 64)
        self.assertEqual(self.settle(90.0), "cpu")
        self.assertEqual(decisions.settled("offload", "misses")["source"], "recorded")
        decisions.use_record(self.path, identity="b" * 64)
        self.assertEqual(self.settle(90.0), "link")
        row = decisions.settled("offload", "misses")
        self.assertEqual(row["source"], "measured")
        self.assertIn("another engine", row["stale"])
        decisions.write(self.path)                       # a record that names no engine (written before) still answers
        decisions.use_record(self.path, identity="b" * 64)
        self.settle(90.0)
        self.assertEqual(decisions.settled("offload", "misses")["source"], "recorded")

    def test_an_engines_identity_is_what_its_measurements_depend_on(self):
        package = Path(self.tmp.name) / "package"
        (package / "plugins" / "p").mkdir(parents=True)
        (package / "plugins" / "p" / "plugin.py").write_text("x = 1\n", encoding="utf-8")
        (package / "tuning").mkdir()
        (package / "tuning" / "table.json").write_text("{}", encoding="utf-8")
        configuration = {"plugins": {"use": {"model": "p"}}, "kernel_tuning": "tuning"}
        first = decisions.engine_identity(package, configuration)
        # The record itself, the kernels' record, compiled kernels and the configuration's record name are no part.
        (package / "decisions.json").write_text("{}", encoding="utf-8")
        (package / "kernel-record.json").write_text("{}", encoding="utf-8")
        (package / "compiled").mkdir()
        (package / "compiled" / "compiled.json").write_text("{}", encoding="utf-8")
        (package / "plugins" / "p" / "build.so").write_bytes(b"binary")
        self.assertEqual(decisions.engine_identity(package, {**configuration, "decisions": "decisions.json"}), first)
        (package / "tuning" / "table.json").write_text('{"x": 1}', encoding="utf-8")
        self.assertNotEqual(decisions.engine_identity(package, configuration), first, "a kernel table changed")
        tuned = decisions.engine_identity(package, configuration)
        options = {**configuration, "plugins": {**configuration["plugins"], "options": {"p": {"kv": "fp8:row"}}}}
        self.assertNotEqual(decisions.engine_identity(package, options), tuned, "an option changed")

    def test_a_candidates_completed_configuration_is_the_engine_its_source_recorded(self):
        # crit run completes a candidate's configuration with Core's resolved values and its records (recon,
        # provenance): the source the decisions were recorded in, which leaves them to the defaults, loads the same
        # engine, so its record answers in the candidate's package; a value that changes the engine does not.
        from crit_core.engine import engine_identity_of
        from crit_plugins.memory import HEADROOM
        source, package = Path(self.tmp.name) / "source", Path(self.tmp.name) / "package"
        configuration = {"plugins": {"use": {"model": "p"}}, "quality_mode": "speed"}
        completed = {**configuration, "exactness": {"decode": "repeatable", "prompt": "repeatable"},
                     "vram_headroom_bytes": HEADROOM, "provenance": {"vram_headroom_bytes": "user"},
                     "recon": {"sampling": {"temperature": 1.0}}}
        for folder, value in ((source, configuration), (package, completed)):
            (folder / "plugins" / "p").mkdir(parents=True)
            (folder / "plugins" / "p" / "plugin.py").write_text("x = 1\n", encoding="utf-8")
            (folder / "configuration.json").write_text(json.dumps(value), encoding="utf-8")
        self.assertEqual(engine_identity_of(package, completed), engine_identity_of(source, configuration))
        for changed in ({"exactness": "strict"}, {"vram_headroom_bytes": HEADROOM * 2}, {"quality_mode": "preserve"}):
            (package / "configuration.json").write_text(json.dumps({**completed, **changed}), encoding="utf-8")
            self.assertNotEqual(engine_identity_of(package, completed), engine_identity_of(source, configuration),
                                changed)

    def test_a_package_names_its_record(self):
        from crit_core.engine import package_decisions
        from crit_plugins import PluginError
        package = Path(self.tmp.name)
        self.assertIsNone(package_decisions(package, {}))
        with self.assertRaises(PluginError):
            package_decisions(package, {"decisions": "decisions.json"})     # the file is not there
        self.settle(50.0)
        decisions.write(self.path)
        self.assertEqual(package_decisions(package, {"decisions": "decisions.json"}), self.path.resolve())
        self.assertEqual(decisions.record_file(), self.path.resolve())
        with self.assertRaises(PluginError):
            package_decisions(package, {"decisions": "../decisions.json"})  # outside the package
        # A configuration that names none takes the package's decisions.json (a sealed configuration's record), and
        # "decisions": null none at all
        self.assertEqual(package_decisions(package, {}), self.path.resolve())
        self.assertIsNone(package_decisions(package, {"decisions": None}))

    def test_the_record_command_names_its_record_in_the_configuration(self):
        from crit.decisions import name_record
        from crit_core.engine import package_decisions, read_configuration
        package = Path(self.tmp.name) / "package"
        package.mkdir()
        (package / "configuration.json").write_text(json.dumps({"plugins": {}}), encoding="utf-8")
        self.assertFalse(name_record(package, Path(self.tmp.name) / "elsewhere.json"))   # outside the package
        self.assertNotIn("decisions", read_configuration(package))
        self.settle(50.0)
        decisions.write(package / "decisions.json")
        self.assertTrue(name_record(package, package / "decisions.json"))
        configuration = read_configuration(package)
        self.assertEqual(configuration, {"plugins": {}, "decisions": "decisions.json"})
        self.assertEqual(package_decisions(package, configuration), (package / "decisions.json").resolve())
        self.assertFalse(name_record(package, package / "other.json"))   # a named record stays the user's
        self.assertEqual(read_configuration(package)["decisions"], "decisions.json")


if __name__ == "__main__":
    unittest.main()
