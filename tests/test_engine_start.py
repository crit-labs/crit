"""crit_core.start: an engine's start timed phase by phase, cold when it built anything a later start reopens."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "cli"): sys.path.insert(0, str(ROOT / _folder))
from crit_core.start import HELD_BYTES, NESTED, READ_RATE, WARM_BUDGET_SECONDS, Start, budget_of, cache_folders  # noqa: E402
from crit_core.start import over_budget, slowed, summary, warm_budget  # noqa: E402


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class StartTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.environment = mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": str(self.root / "kernels"),
                                                        "TRITON_CACHE_DIR": str(self.root / "triton"),
                                                        "TORCH_EXTENSIONS_DIR": str(self.root / "extensions"),
                                                        "CRIT_CACHE_HOME": str(self.root / "home")})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_laps_are_the_phases_and_sum_to_the_start(self):
        clock = Clock()
        start = Start(clock=clock)
        for name, seconds in (("resolve", .5), ("plugins", 20.0), ("warm", 3.25)):
            clock.now += seconds
            start.lap(name)
        start.plugin("model-template", 12.0)
        start.plugin("token-sampling", 7.5)
        report = start.report()
        self.assertEqual(report["phases"], {"resolve": .5, "plugins": 20.0, "warm": 3.25})
        self.assertEqual(report["seconds"], 23.75)
        self.assertEqual(list(report["plugins"]), ["model-template", "token-sampling"])   # longest first
        self.assertEqual(report["built"], {"crit_kernels": 0, "triton": 0, "torch_extensions": 0, "load_checks": 0})
        self.assertFalse(report["cold"])

    def test_a_start_that_adds_to_a_cache_is_cold(self):
        (self.root / "triton" / "old").mkdir(parents=True)
        (self.root / "plugins" / "grouped-experts").mkdir(parents=True)
        start = Start(self.root / "plugins")
        (self.root / "kernels" / "token-sampling-ab12").mkdir(parents=True)
        (self.root / "triton" / "new1").mkdir()
        (self.root / "triton" / "new2").mkdir()
        # The plugin cache keeps a folder per plugin: a new file in one is a new entry.
        (self.root / "plugins" / "grouped-experts" / "packed.store").write_bytes(b"x")
        report = start.report()
        self.assertEqual(report["built"], {"crit_kernels": 1, "triton": 2, "torch_extensions": 0, "load_checks": 0,
                                           "plugin_cache": 1})
        self.assertTrue(report["cold"])
        self.assertTrue(slowed(report))
        self.assertIn("plugin_cache", NESTED)

    def test_a_start_that_keeps_its_check_answers_for_the_first_time_is_cold(self):
        # A load with no kept answers runs the sizing requests every later start of the engine skips
        # (crit_core.start_record): the engine's first start at those sizes, not the warm one serve --check judges.
        start = Start()
        start.load_checks = 1
        report = start.report()
        self.assertEqual(report["built"]["load_checks"], 1)
        self.assertTrue(report["cold"])
        self.assertFalse(slowed(report), "its plugins timed the engine every later start is")
        self.assertFalse(Start().report()["cold"], "a start that reads the kept answers again builds nothing")

    def test_entries_copied_from_the_packages_compiled_kernels_are_carried_not_built(self):
        start = Start()
        (self.root / "kernels" / "token-sampling-ab12").mkdir(parents=True)
        (self.root / "kernels" / "row-ops-cd34").mkdir(parents=True)
        (self.root / "triton" / "new1").mkdir(parents=True)
        copied = {"crit_kernels": {"token-sampling-ab12"}, "triton": {"new1"}}
        with mock.patch("crit_plugins.kernels.carried", return_value=copied):
            report = start.report()
        self.assertEqual(report["built"], {"crit_kernels": 1, "triton": 0, "torch_extensions": 0, "load_checks": 0})
        self.assertEqual(report["carried"], {"crit_kernels": 1, "triton": 1})
        self.assertTrue(report["cold"])
        self.assertIn("cold, built 1 crit_kernels, carried 1 crit_kernels, 1 triton", summary(report))
        (self.root / "kernels" / "row-ops-cd34").rmdir()
        with mock.patch("crit_plugins.kernels.carried", return_value=copied):
            report = start.report()
        self.assertFalse(report["cold"], "a start that only copied what its package carries built nothing")

    def test_the_caches_follow_their_variables(self):
        folders = cache_folders(self.root / "plugins")
        self.assertEqual(folders["crit_kernels"], self.root / "kernels")
        self.assertEqual(folders["triton"], self.root / "triton")
        self.assertEqual(folders["torch_extensions"], self.root / "extensions")
        self.assertEqual(folders["plugin_cache"], self.root / "plugins")
        self.assertNotIn("plugin_cache", cache_folders(None))

    def test_only_a_warm_start_past_the_budget_is_over_it(self):
        self.assertFalse(over_budget(None))
        self.assertFalse(over_budget({"seconds": WARM_BUDGET_SECONDS, "cold": False}))
        self.assertTrue(over_budget({"seconds": WARM_BUDGET_SECONDS + 1, "cold": False}))
        self.assertFalse(over_budget({"seconds": 600, "cold": True}))   # a cold start builds: judged apart
        self.assertTrue(over_budget({"seconds": 12, "cold": False}, budget=10))

    def test_a_start_that_reads_much_has_a_second_more_for_each_gib_past_what_the_budget_holds(self):
        for held in (0, 1, HELD_BYTES):   # an engine whose files fit the plain budget keeps it
            self.assertEqual(warm_budget(held), WARM_BUDGET_SECONDS)
        self.assertEqual(warm_budget(HELD_BYTES + 47 * READ_RATE), WARM_BUDGET_SECONDS + 47)
        report = {"seconds": 65.0, "cold": False, "budget_seconds": 77.0}
        self.assertFalse(over_budget(report))
        self.assertTrue(over_budget({**report, "seconds": 78.0}))
        self.assertTrue(over_budget(report, budget=60))
        self.assertEqual((budget_of(report), budget_of({}), budget_of(None)), (77.0, 30.0, 30.0))

    def test_a_start_counts_the_bytes_read_from_files_since_it_began(self):
        from crit_plugins.host.files import FileReads
        path = self.root / "weights.bin"
        path.write_bytes(bytes(9000))
        files = FileReads(1, direct=False)
        self.addCleanup(files.close)
        files.read([(path, 0, bytearray(9000))])   # before the start
        start = Start(self.root / "plugins")
        files.read([(path, 100, bytearray(5000)), (path, 0, bytearray(1000))])
        report = start.report()
        self.assertEqual((report["file_bytes"], report["budget_seconds"]), (6000, WARM_BUDGET_SECONDS))

    def test_the_summary_names_the_longest_phases_plugins_and_what_was_built(self):
        line = summary({"seconds": 61.0, "phases": {"plugins": 40.0, "open": 14.0, "warm": 6.0, "resolve": .01},
                        "plugins": {"model-template": 30.0, "token-sampling": 8.0, "a": 1.0, "b": .5},
                        "built": {"triton": 3, "crit_kernels": 0}, "cold": True})
        self.assertEqual(line, "61.0 s, cold, built 3 triton; plugins 40.0 s, open 14.0 s, warm 6.0 s; plugins: "
                               "model-template 30.0 s, token-sampling 8.0 s, a 1.0 s")
        self.assertTrue(summary({"seconds": 5.0, "built": {}}, total=7.5).startswith("7.5 s from launch (5.0 s "
                                                                                    "loading), warm"))
        self.assertEqual(summary(None), "no start measured")


class ServeLineTests(unittest.TestCase):
    def test_crit_serve_says_how_long_its_start_took_and_where_the_seconds_went(self):
        from crit_api.cli import started_line
        self.assertEqual(started_line(None, 2.25), "Ready in 2.2 s")
        core = {"seconds": 50.0, "phases": {"plugins": 41.0, "open": 9.0}, "plugins": {"model-template": 40.0},
                "built": {"triton": 0}, "cold": False}
        start = {"seconds": 58.0, "process_seconds": 3.0, "model_files_seconds": 5.0, "core": core}
        line = started_line(start, 58.5)
        self.assertTrue(line.startswith("Ready in 58.5 s, process 3.0 s, model files 5.0 s; engine 50.0 s, warm; "
                                        "plugins 41.0 s, open 9.0 s; plugins: model-template 40.0 s"), line)
        self.assertIn(f"A warm start (nothing built) over {WARM_BUDGET_SECONDS:.0f} s", line)
        large = started_line({**start, "core": {**core, "budget_seconds": 77.0}}, 58.5)   # 63 GiB to read
        self.assertNotIn("A warm start", large)
        cold = started_line({**start, "core": {**core, "built": {"triton": 4}, "cold": True}}, 58.5)
        self.assertIn("cold, built 4 triton", cold)
        self.assertNotIn("A warm start", cold)


if __name__ == "__main__":
    unittest.main()
