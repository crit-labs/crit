"""crit_core.start_record: what an engine's starts find out is kept once and taken over by its later starts."""
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "tests", "kernels", "cli"):
    sys.path.insert(0, str(ROOT / _folder))
from core_text_fixtures import llama_files, write_files  # noqa: E402
from support.engines import STEP_LIBRARY, write_package  # noqa: E402
from crit_core import start_record as records  # noqa: E402
from crit_core.start_record import StartRecord, start_record  # noqa: E402
from crit_plugins.policy import Policy  # noqa: E402

ROW = {"plugin": "toy", "name": "way", "key": {"device": "cpu"}, "choice": "a", "measurement": {"a": 1.0, "b": 2.0},
       "conditions": {"load": 1, "first_load": True}}
READS = [("a.safetensors", 4096, records.READS, False), ("b.bin", 0, 5, True), ("a.safetensors", 0, 8, False)]


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": str(self.root / "cache")})
        environment.start()
        self.addCleanup(environment.stop)


class StartRecordTests(Folder):
    def test_a_start_finds_what_the_earlier_ones_kept(self):
        path = self.root / "engine.json"
        first = StartRecord(path)
        self.assertEqual((first.most("4096"), first.decisions), (None, []))
        first.keep_decisions([])
        self.assertFalse(path.exists(), "nothing was found out, so nothing is written")
        first.keep_most("4096", {"prompt": 1 << 20, "score": 1 << 21})
        second = StartRecord(path)
        self.assertEqual(second.most("4096"), {"prompt": 1 << 20, "score": 1 << 21})
        second.keep_decisions([ROW])
        third = StartRecord(path)   # other sizes: their steps are not known, the decisions are
        self.assertEqual((third.most("8192"), third.decisions), (None, [ROW]))
        third.keep_most("8192", {})
        third.keep_reads("cache", READS)
        last = StartRecord(path)
        self.assertEqual((last.most("4096"), last.most("8192"), last.decisions, last.reads("cache")),
                         (second.most("4096"), {}, [ROW], READS))
        with mock.patch.object(Path, "write_text", side_effect=AssertionError("nothing changed")):
            last.keep_decisions([ROW])
            last.keep_most("8192", {})
            last.keep_reads("cache", READS)
        last.keep_reads("cache", READS[1:])   # a load that takes little is read as fast without
        self.assertEqual((StartRecord(path).reads("cache"), StartRecord(path).decisions), ([], [ROW]))

    def test_an_order_is_that_of_the_starts_that_read_the_same_files(self):
        path, other = self.root / "engine.json", [("other", 0, records.READS, True)]
        record = StartRecord(path)
        record.keep_reads("a", READS)
        record.keep_reads("b", other)
        self.assertEqual([StartRecord(path).reads(start) for start in "abc"], [READS, other, []])
        for at in range(records.ORDERS - 1):   # tools that start with a new folder each time leave no more than these
            record.keep_reads(str(at), READS)
        self.assertEqual([len(StartRecord(path).reads(start)) for start in "ab"], [0, 1])
        starts = [records.load_files(types.SimpleNamespace(cache=cache, speculative=drafts))
                  for cache in (None, Path("one"), Path("two")) for drafts in (True, False)]
        self.assertEqual(len(set(starts)), 6)

    def test_a_file_that_does_not_read_is_a_first_start(self):
        path = self.root / "engine.json"
        whole = {"version": records.VERSION, "most": {"4096": {"prompt": 5}}, "decisions": [ROW],
                 "reads": {"cache": [["a"], [[0, 0, 4, 0]]]}}
        for wrong in ("no json", [], {**whole, "version": 0}, {**whole, "most": [1]}, {**whole, "most": {"4096": 3}},
                      {**whole, "decisions": [{"plugin": "toy"}]}, {**whole, "decisions": [ROW, ROW]},
                      {**whole, "decisions": 3}, {**whole, "reads": []}, {**whole, "reads": {"cache": []}},
                      {**whole, "reads": {"cache": [["a"], [[1, 0, 4, 0]]]}},
                      {**whole, "reads": {"cache": [["a"], [[0, 0]]]}}, {"version": records.VERSION}):
            with self.subTest(wrong=wrong):
                path.write_text(wrong if isinstance(wrong, str) else json.dumps(wrong), encoding="utf-8")
                found = StartRecord(path)
                self.assertEqual((found.most("4096"), found.decisions, found.reads("cache")), (None, [], []))
        path.write_text(json.dumps(whole), encoding="utf-8")
        self.assertEqual(StartRecord(path).most("4096"), {"prompt": 5})
        path.unlink()
        path.mkdir()   # a file that cannot be written keeps nothing, and the load goes on
        for record in (StartRecord(path), StartRecord(None)):
            record.keep_most("4096", {"prompt": 1})
            record.keep_decisions([ROW])
        self.assertTrue(path.is_dir())

    def test_the_records_last_used_stay(self):
        with mock.patch.object(records, "FILES", 3):
            for number in range(5):
                path = self.root / f"{number}.json"
                StartRecord(path).keep_most("", {"prompt": number})
                os.utime(path, (1000 + number, 1000 + number))
                StartRecord(self.root / "0.json")   # read at every start, so never the oldest
        self.assertEqual(sorted(path.name for path in self.root.glob("*.json")), ["0.json", "3.json", "4.json"])


class EngineTests(Folder):
    def setUp(self):
        super().setUp()
        self.package, self.model = self.root / "package", self.root / "model"
        for folder in (self.package, self.model):
            folder.mkdir()
        (self.package / "configuration.json").write_text("{}")
        (self.model / "config.json").write_text("{}")

    def record(self, configuration=None, tuning=None):
        return start_record(self.package, self.model, configuration or {},
                            types.SimpleNamespace(device="cpu", policy=Policy(tuning=tuning, load=0)))

    def test_an_engine_is_its_files_its_code_its_device_and_the_switches_it_runs_under(self):
        first = self.record()
        self.assertEqual(first.path.parent, self.root / "cache" / records.START_RECORDS)
        (self.package / "__pycache__").mkdir()
        (self.package / "__pycache__" / "plugin.pyc").write_bytes(b"python wrote it")
        self.assertEqual(self.record().path, first.path)
        self.assertNotEqual(self.record({"other": 1}).path, first.path)
        for name, value in (("CRIT_PDL", "0"), ("CRIT_VRAM_BALLAST", "leave:2GiB")):
            with self.subTest(name), mock.patch.dict(os.environ, {name: value}):
                self.assertNotEqual(self.record().path, first.path)
        with mock.patch.dict(os.environ, {"CRIT_PLUGIN_CACHE": str(self.root)}):
            self.assertEqual(self.record().path, first.path)
        kernels = self.root / "kernels"
        kernels.mkdir()
        with mock.patch.dict(os.environ, {"CRIT_KERNEL_PATH": str(kernels)}):
            bare = self.record().path
            (kernels / "kernel.cu").write_text("// edited")
            self.assertNotEqual(self.record().path, bare)
        tuning = self.root / "tuning"
        tuning.mkdir()
        bare = self.record(tuning=tuning).path
        (tuning / "kernel.json").write_text("{}")
        self.assertNotEqual(self.record(tuning=tuning).path, bare)
        for changed in (self.package / "plugin.py", self.model / "config.json"):
            before = self.record().path
            changed.write_text("changed")
            self.assertNotEqual(self.record().path, before)

    def test_the_sizes_of_a_load_name_all_its_steps_depend_on(self):
        def sizes(context_tokens=4096, cap=3, speculative=True, headroom=1 << 28, largest=2048):
            return records.load_sizes(types.SimpleNamespace(
                context_tokens=context_tokens, speculative=speculative, memory=types.SimpleNamespace(headroom=headroom),
                steps=types.SimpleNamespace(cap=cap, largest=lambda: largest)))
        others = [sizes(context_tokens=8192), sizes(cap=4), sizes(speculative=False), sizes(headroom=0),
                  sizes(largest=512)]   # a prompt chunk chosen smaller, where less memory was free
        self.assertEqual(sizes(), sizes())
        self.assertEqual(len({sizes(), *others}), 6)


@unittest.skipUnless(STEP_LIBRARY, "needs Core's crit_core_steps library")
class LoadTests(Folder):
    """A toy engine whose projections plugin takes a decision as it is made, and builds a file its first start lacks."""

    def setUp(self):
        super().setUp()
        self.model = write_files(self.root / "model", llama_files(**{"config.json": {
            "model_type": "llama", "eos_token_id": 1, "text_config": {"eos_token_id": 4, "vocab_size": 420}}}))
        self.package = write_package(self.root / "package")
        plugin = self.package / "plugins" / "toy-projections" / "plugin.py"
        created = "def create(context, options, parts):\n    return Projections()"
        source = plugin.read_text(encoding="utf-8")
        self.assertIn(created, source)
        plugin.write_text(source.replace(created, (
            "def create(context, options, parts):\n"
            "    from crit_plugins import decisions\n"
            f"    measured = {str(self.root / 'measured.txt')!r}\n"
            "    def measure():\n"
            "        with open(measured, 'a') as out:\n"
            "            out.write('x')\n"
            "        with open(measured) as out:\n"
            "            return {'times': len(out.read())}\n"
            "    context.way = decisions.settle('toy-projections', 'way', key={'device': 'cpu'}, measure=measure,\n"
            "                                   decide=lambda found: found['times'])\n"
            "    store = context.cache / 'toy-projections' / 'store.bin'\n"
            "    store.parent.mkdir(parents=True, exist_ok=True)\n"
            "    store.write_bytes(b'built once')\n"
            "    return Projections()")), encoding="utf-8")

    def start(self, configuration=None):
        """(whether the start was cold, the decision's source, its choice) of one start."""
        from crit_core.engine import load, read_configuration
        engine = load(self.package, self.model, {**read_configuration(self.package), **(configuration or {})},
                      device="cpu", cache=self.root / "plugin-cache")
        try:
            found = engine.telemetry()
            row, = found["decisions"]["decisions"]
            return found["load"]["start"]["cold"], row["source"], row["choice"]
        finally:
            engine.close()

    def test_a_decision_is_measured_until_a_start_that_builds_nothing_and_kept_from_then_on(self):
        with mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": str(self.root / "kernels"),
                                          "TRITON_CACHE_DIR": str(self.root / "triton")}):
            self.assertEqual(self.start(), (True, "measured", 1))    # builds the store
            self.assertEqual(self.start(), (False, "measured", 2))
            self.assertEqual(self.start(), (False, "kept", 2))
            self.assertEqual(self.start(), (False, "kept", 2))
            self.assertEqual(self.start({"decisions": None}), (False, "measured", 3))   # asks for a measurement
            self.assertEqual(self.start({"decisions": None}), (False, "measured", 4))
            self.assertEqual(self.start(), (False, "kept", 2))


if __name__ == "__main__":
    unittest.main()
