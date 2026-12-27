"""crit's first-class systems hold: the list (cli/crit/systems.toml) against crit's source.

Each system is the one way crit does its job. Its rules find code that goes around it, the finding says which system
owns the job, the interface to use and where a missing part goes, and each rule finds the bypasses planted for it. An
exception names a file, its reason and how many lines go around: a line more fails, and so does a line fewer until the
exception is lowered. Read from the source tree: nothing of crit is imported but crit.systems, by its path, so CI's
lint job runs this with Python alone.

    python -B tests/test_systems.py            the check
    python -B tests/test_systems.py --write    docs/SYSTEMS.md written from the list
"""
import ast
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/SYSTEMS.md"
_spec = importlib.util.spec_from_file_location("crit_systems", ROOT / "cli/crit/systems.py")
systems = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(systems)


def functions(path, names):
    """The source text of the module-level functions `names` of a Python file."""
    source = path.read_text(encoding="utf-8")
    return {node.name: ast.get_source_segment(source, node) for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name in names}


class ListTests(unittest.TestCase):
    def test_the_page_is_the_lists(self):
        self.assertEqual(PAGE.read_text(encoding="utf-8"), systems.page(),
                         "docs/SYSTEMS.md is written from cli/crit/systems.toml: python tests/test_systems.py --write")

    def test_every_entry_is_whole(self):
        found = systems.systems()
        self.assertEqual(len({s.id for s in found}), len(found))
        for system in found:
            for key in systems.TOLD:
                self.assertTrue(getattr(system, key), (system.id, key))
            self.assertTrue(system.rules, f"{system.id}: a system joins the list with a rule that finds a bypass")
            for rule in system.rules:
                self.assertTrue(rule.planted, (system.id, rule.what))
            for path in system.held_by:
                self.assertTrue((ROOT / path).is_file(), f"{system.id} is held by {path}, which is not there")
            for entry in system.exceptions:
                self.assertTrue(entry.reason and entry.hits > 0, (system.id, entry.path))
            self.assertEqual(len({e.path for e in system.exceptions}), len(system.exceptions), system.id)


class SourceTests(unittest.TestCase):
    def test_no_code_goes_around_a_system(self):
        found = systems.check(ROOT)
        self.assertGreater(found["read"], 1000)   # the folders are where they were
        self.assertEqual(found["problems"], [], "\n" + "\n".join(found["problems"]))
        self.assertEqual(found["stale"], [], "exceptions only shrink")

    def test_every_rule_reads_files(self):
        paths = [path for path, _ in systems.source_files(ROOT)]
        for system in systems.systems():
            for rule in system.rules:
                self.assertTrue(any(rule.covers(path) for path in paths), (system.id, rule.what))
                for glob in rule.home:
                    self.assertTrue(any(systems._matches((glob,), path) for path in paths), (system.id, rule.what, glob))


class PlantedTests(unittest.TestCase):
    """Each way past a system is found where it would stand, and named with the system and its interface."""

    def test_each_planted_bypass_is_found(self):
        for system in systems.systems():
            for rule in system.rules:
                for path in self.places(rule):
                    for code in rule.planted:
                        hits = [(s, r, line) for s, r, line in systems.bypasses(path, f"\n{code}\n", system.id) if r == rule]
                        self.assertEqual([line for _, _, line in hits], [2] * len(hits), (system.id, rule.what, code))
                        self.assertTrue(hits, (system.id, rule.what, path, code))
                        said = systems.message(*hits[0][:2], path, 2)
                        for part in (f"{path}:2 ", system.name, system.interface, rule.use, system.new_parts):
                            self.assertIn(part, said)
                    for code in rule.fine:
                        self.assertEqual([r.what for _, r, _ in systems.bypasses(path, code, system.id)], [], code)

    @staticmethod
    def places(rule):
        """A file name under each of a rule's folders, of each kind it reads."""
        for glob in rule.files:
            for kind in rule.kinds:
                for suffix in systems.FILE_KINDS[kind]:
                    yield re.sub(r"\*+$", "planted", glob) + suffix

    def test_a_bypass_in_the_tree_fails_the_check_and_an_exception_counts(self):
        """The whole check over a tree of its own: a plugin's bypass is a problem, an excepted file's is one only
        past its count, and an exception whose file goes around no longer is stale."""
        system = next(s for s in systems.systems() if s.id == "plugin-slots")
        entry, planted = system.exceptions[0], system.rules[0].planted[0] + "\n"
        with tempfile.TemporaryDirectory() as folder:
            excepted, plugin = Path(folder, entry.path), Path(folder, "inference/techniques/memory/new/plugin.py")
            for file in (excepted, plugin):
                file.parent.mkdir(parents=True, exist_ok=True)
            excepted.write_text(planted * entry.hits, encoding="utf-8")
            plugin.write_text(planted, encoding="utf-8")
            found = systems.check(folder)
            self.assertEqual(len(found["problems"]), 1)
            self.assertTrue(found["problems"][0].startswith("inference/techniques/memory/new/plugin.py:1 "))
            own = f"{entry.path} goes around {system.id} "   # another system may except the same file
            self.assertFalse(any(own in line for line in found["stale"]))
            excepted.write_text(planted * (entry.hits + 1), encoding="utf-8")
            plugin.unlink()
            self.assertEqual(len(systems.check(folder)["problems"]), entry.hits + 1)
            excepted.write_text("", encoding="utf-8")
            self.assertTrue(any(own in line for line in systems.check(folder)["stale"]))


class EngineTests(unittest.TestCase):
    """The same rules over the plugins an engine package carries: a report."""

    def package(self, files):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, text in files.items():
            file = Path(folder.name, name)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
        return folder.name

    def test_an_engines_plugin_that_goes_around_a_system_is_named_with_it(self):
        planted = next(s for s in systems.systems() if s.id == "graph-capture").rules[0].planted[0]
        manifest = json.dumps({"id": "mine", "provides": ["attention"]})
        for place in ("mine", "attention/mine", "_sources/attention/mine"):
            package = self.package({f"plugins/{place}/plugin.json": manifest,
                                    f"plugins/{place}/plugin.py": planted + "\n",
                                    f"plugins/{place}/tests/test_plugin.py": planted + "\n"})
            found = systems.of_engine(package)
            self.assertEqual(found["plugins"], [f"plugins/{place}"])
            self.assertEqual([(f["system"], f["file"], f["line"]) for f in found["findings"]],
                             [("Graph capture", f"plugins/{place}/plugin.py", 1)])

    def test_a_systems_own_files_are_its_home_in_an_engine_too_and_another_plugins_are_not(self):
        rule = next(s for s in systems.systems() if s.id == "expert-offload").rules[0]
        files = {f"plugins/experts/{name}/{file}": text for name in ("expert-offload", "mine")
                 for file, text in (("plugin.json", json.dumps({"id": name})), ("code/cache.py", rule.planted[0] + "\n"))}
        self.assertEqual([f["file"] for f in systems.of_engine(self.package(files))["findings"]],
                         ["plugins/experts/mine/code/cache.py"])

    def test_a_copy_of_the_library_as_it_is_reports_nothing(self):
        files = {}
        for top, place in (("inference/techniques", "plugins"), ("models/techniques", "plugins/_sources/models/techniques")):
            for file in (ROOT / top).rglob("*"):
                if file.is_file() and file.suffix in (".py", ".json", ".cpp", ".cu", ".h", ".cuh"):
                    files[f"{place}/{file.relative_to(ROOT / top).as_posix()}"] = file.read_text(encoding="utf-8")
        self.assertEqual(systems.of_engine(self.package(files))["findings"], [])

    def test_an_engine_without_plugins_reports_nothing(self):
        self.assertEqual(systems.of_engine(self.package({"run.py": ""})), {"plugins": [], "findings": []})


class CoreRuleTests(unittest.TestCase):
    """Core's rules that no line of text shows."""

    def test_the_model_declares_which_step_settings_it_takes_and_core_sets_them(self):
        manifest = json.loads((ROOT / "models/core/model-template/plugin.json").read_text(encoding="utf-8"))
        for name in ("concurrency", "pending", "activations_mib", "span_seconds"):
            self.assertEqual(manifest["options"][name]["default"], -1, name)   # crit_plugins.steps.CORE: Core decides

    def test_summation_order_rules_count_the_orders_multiprocessors(self):
        rules = {"kernels/techniques/attention/paged-kv-attention/torch-ext/paged_kv_attention/__init__.py":
                 ("partitions", "_cuda_chunk_rule"),
                 "kernels/techniques/attention/latent-attention/torch-ext/latent_attention/__init__.py":
                 ("partitions",),
                 "kernels/techniques/projections/fixed-tile-gemm/torch-ext/fixed_tile_gemm/__init__.py":
                 ("split_tile",)}
        device = re.compile(r"multi_processor_count|_multiprocessors\(|_sms\(|_capability\([^)]*\)\[1\]")
        for path, names in rules.items():
            found = functions(ROOT / path, names)
            self.assertEqual(sorted(found), sorted(names), path)
            for name, source in found.items():
                self.assertIsNone(device.search(source), f"{path} {name}: ORDER_MULTIPROCESSORS, never the device's")
        for path in ("kernels/techniques/projections/gguf-rows/gguf_rows_cuda/binding.cu",
                     "kernels/techniques/projections/exl3-rows/exl3_rows_cuda/binding.cpp"):
            self.assertNotIn("cudaDevAttrMultiProcessorCount", (ROOT / path).read_text(encoding="utf-8"), path)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        PAGE.write_text(systems.page(), encoding="utf-8", newline="\n")
    else:
        unittest.main()
