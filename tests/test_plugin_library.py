"""crit's library of plugins, its Inference folder: every technique that fills a slot is one plugin of its id and passes
its own tests against its reference, each slot's plain plugin sits in its category beside them, every entry is a
plugin, lends one its code or is an engine service, and crit plugins add copies plugins into an engine where their tests
pass again (offline, CPU)."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[1]


def source_files(name):
    """The files called `name` in the checkout's source: a walk that never enters build/ (build output, and CI's
    temporary folder, build/ci-temp, where other tests' runs come and go), a dot-folder (.git, a virtual environment)
    or __pycache__."""
    found = []
    for folder, folders, files in os.walk(ROOT):
        folders[:] = sorted(f for f in folders if not (f.startswith(".") or f == "__pycache__"
                                                         or (folder == str(ROOT) and f == "build")))
        found += [Path(folder) / name] if name in files else []
    return found
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))
sys.path.insert(0, str(ROOT / "cli"))
sys.path.insert(0, str(ROOT / "kernels"))
# The plugins' own tests run in subprocesses (crit_plugins.testing), which see PYTHONPATH, not this sys.path: Core's
# kernel settings (crit_plugins.kernels) import crit_kernels, and it crit: an installed crit has both beside crit_core.
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / folder) for folder in ("kernels", "cli", "inference/core/python")]
                                           + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))

from crit_plugins import PluginError, Registry  # noqa: E402

from crit_plugins.testing import run_tests  # noqa: E402
from crit.plugins import ENGINE_SERVICES, SOURCES, add, library, main, status, update  # noqa: E402

INFERENCE = ROOT / "inference" / "techniques"
MODELS_CORE = ROOT / "models" / "core"
ENTRIES = sorted(p.parent.name for p in INFERENCE.glob("*/*/entry.json"))
FACTORY = "def create(context, options, parts):\n    return None\n"   # a tiny plugin's plugin.py
BASE = ["chain-verifier", "device-placement", "expert-tensors", "experts-reference", "greedy-head-drafter",
        "memory-table-rows", "projections-dense", "sequential-recurrence", "softmax-attention", "topk-router",
        "torch-norms"]


def kernel_requests(paths):
    """What Python modules can ask crit_plugins.kernels.load_kernel for: whether any calls it, and the string
    constants of the modules' code (not their docstrings or comments), where a kernel's name must be."""
    calls, strings = False, set()
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                      if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                      and node.body and isinstance(node.body[0], ast.Expr)
                      and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                calls |= (f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)) == "load_kernel"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                strings.add(node.value)
    return calls, strings


def tests_of(manifest):
    """A plugin's test code, less the lines that only expect an error message."""
    return "\n".join(line for path in sorted(Path(manifest["tests"]).glob("*.py"))
                     for line in path.read_text(encoding="utf-8").splitlines() if "assertRaisesRegex" not in line)


tests_of.__test__ = False   # a helper, not a test (pytest collects module functions named test*)


def harness_of(manifest):
    """crit_models.testing, where a model plugin's tests run on it (whole engines over library plugins the harness
    names, held to Core's model interface there), else None."""
    if "from crit_models import testing" not in tests_of(manifest):
        return None
    from crit_models import testing
    return testing


class LibraryTests(unittest.TestCase):
    maxDiff = None   # a failing plugin's whole test output, not a diff cut to its first characters
    @classmethod
    def setUpClass(cls):
        cls.registry = library()

    def test_every_plugin_fills_slots_crit_names_and_is_held_to_their_interface(self):
        for manifest in self.registry:
            with self.subTest(plugin=manifest["id"]):
                self.assertTrue(set(manifest["fills"]) <= set(self.registry.contracts.slots), manifest["fills"])
                self.assertTrue(set(manifest["fills"]) <= set(self.registry.contracts.host), manifest["fills"])
                self.assertTrue(manifest["description"])
                if not manifest["fills"]:
                    continue   # a core other plugins extend: no engine part by itself
                harness = harness_of(manifest)
                held = tests_of(manifest) if harness is None else Path(harness.__file__).read_text(encoding="utf-8")
                self.assertIn("assertImplements", held)
                if harness is not None:   # its engine classes take the harness's checks
                    self.assertRegex(tests_of(manifest), r"class \w+\(t\.Layout\):")

    def test_a_plugin_with_a_reference_is_compared_with_it(self):
        compared = [m for m in self.registry if m["reference"]]
        self.assertGreater(len(compared), 10)
        for manifest in compared:
            with self.subTest(plugin=manifest["id"]):
                self.assertRegex(tests_of(manifest), r"assertMatchesReference\(|self\.reference\(")
        for slot in self.registry.contracts.cases:
            with self.subTest(slot=slot):
                self.assertTrue(any(slot in m["fills"] for m in self.registry), f"no library plugin fills {slot}")

    def test_test_with_names_every_other_library_plugin_a_plugins_tests_use(self):
        ids = set(self.registry.manifests)
        for manifest in self.registry:
            with self.subTest(plugin=manifest["id"]):
                named = {m for m in re.findall(r'"([a-z0-9][a-z0-9-]*)"', tests_of(manifest)) if m in ids}
                harness = harness_of(manifest)
                named |= set(harness.PLUGINS) if harness is not None else set()
                expected = named - {manifest["id"]} - set(manifest["reference"] or [])
                self.assertEqual(set(manifest["test_with"]), expected)

    def test_a_technique_is_its_entry_and_builds_on_its_own_code(self):
        for manifest in self.registry:
            folder = Path(manifest["folder"])
            if not (folder / "entry.json").is_file():   # a slot's plain plugin, a model plugin or the models core
                continue
            with self.subTest(plugin=manifest["id"]):
                self.assertEqual(folder.parent.parent, INFERENCE)
                self.assertEqual(json.loads((folder / "entry.json").read_text(encoding="utf-8"))["category"],
                                 folder.parent.name)
                self.assertEqual(json.loads((folder / "entry.json").read_text(encoding="utf-8"))["id"], manifest["id"])
                paths = [source["path"] for source in manifest["sources"].values()]
                self.assertEqual(paths[0], "code", "a technique's first source is its own code")
                for source in manifest["sources"].values():
                    code = Path(source["folder"])
                    self.assertEqual((code.parent.parent.parent, code.name), (INFERENCE, "code"), source["path"])

    def test_every_declared_kernel_is_one_the_plugin_loads_and_one_of_crits(self):
        """plugin.json "kernels" lists what the plugin's code asks crit_plugins.kernels.load_kernel for, by name
        (crit_plugins.kernels refuses an undeclared one at run time), and each is one of crit's kernels
        (kernels/techniques/<family>/<id>/kernel.json). The plugin's modules (its tests aside) must call load_kernel and hold each
        declared name as a string of their code, a docstring or a comment naming it not counting; which call takes which
        name is the plugin's tests' to show (they run on the kernel's path and on the fallback)."""
        declared = 0
        for manifest in self.registry:
            folders = [Path(manifest["folder"])] + [Path(s["folder"]) for s in manifest["sources"].values()]
            code = [p for folder in folders for p in folder.rglob("*.py")
                    if Path(manifest["tests"]) not in p.parents]
            calls, strings = kernel_requests(code)
            for kernel in manifest["kernels"]:
                declared += 1
                with self.subTest(plugin=manifest["id"], kernel=kernel["name"]):
                    self.assertTrue(calls, "declares kernels, but the plugin's code never calls load_kernel")
                    self.assertIn(kernel["name"], strings, "declared, but the plugin's code never asks for it")
                    self.assertTrue(kernel["fallback"].strip())
        self.assertGreater(declared, 0)
        from crit_kernels.build import manifests
        library = manifests()
        for manifest in self.registry:
            for kernel in manifest["kernels"]:
                with self.subTest(plugin=manifest["id"], kernel=kernel["name"]):
                    self.assertIn(kernel["name"], library, "a declared kernel is one of crit's (kernels/techniques/<family>/<id>)")
        self.assertEqual([p.relative_to(ROOT).as_posix() for p in source_files("build.toml")],
                         [], "crit's kernels are described by kernel.json, not kernel-builder projects")

    def test_a_kernel_name_in_a_docstring_or_comment_is_not_a_request(self):
        with tempfile.TemporaryDirectory() as directory:
            module = Path(directory) / "code.py"
            module.write_text('"""Uses "a" (docs)."""\nfrom crit_plugins.kernels import load_kernel\n'
                              '# b\nNAME = "c"\n\n\ndef f():\n    """d"""\n'
                              '    return load_kernel(NAME, folder=None)\n', encoding="utf-8", newline="\n")
            self.assertEqual(kernel_requests([module]), (True, {"c"}))
            module.write_text('NAME = "c"\n', encoding="utf-8", newline="\n")
            self.assertEqual(kernel_requests([module]), (False, {"c"}))

    def test_every_slot_with_cases_has_one_base_plugin_and_it_has_no_entry(self):
        base = [m for m in self.registry if Path(m["folder"]).is_relative_to(INFERENCE)
                and not (Path(m["folder"]) / "entry.json").is_file()]   # a slot's plain plugin: no technique entry
        self.assertEqual(sorted(m["id"] for m in base), BASE)
        slots = [slot for m in base for slot in m["fills"]]
        self.assertEqual(len(slots), len(set(slots)), "one base plugin per slot")
        self.assertTrue(set(self.registry.contracts.cases) - {"sampler", "kv_cache"} <= set(slots))
        # A layer part's slot is its base plugin's to define (crit_plugins.contracts), with its cases beside it.
        defined = {slot for m in base for slot in m["defines"].get("slots", {})}
        with_cases = {slot for m in base for slot, spec in m["defines"].get("slots", {}).items() if spec.get("cases")}
        self.assertTrue(with_cases <= set(slots))   # a slot's cases come with the base plugin that fills it
        self.assertEqual(defined & {"model", "placement", "kv_cache", "sampler", "drafter", "verifier"}, set())
        for manifest in base:
            with self.subTest(plugin=manifest["id"]):
                self.assertIsNone(manifest["reference"])
                self.assertFalse((Path(manifest["folder"]) / "entry.json").exists())
                for source in manifest["sources"].values():
                    self.assertEqual(Path(source["folder"]).parent.parent.parent, INFERENCE, source["path"])

    def test_every_inference_entry_is_a_plugin_or_lends_one_code_or_is_an_engine_service(self):
        techniques = {Path(m["folder"]).name for m in self.registry if (Path(m["folder"]) / "entry.json").is_file()}
        sourced = {Path(s["folder"]).parent.name for m in self.registry for s in m["sources"].values()
                   if Path(s["folder"]).parent.parent.parent == INFERENCE}
        self.assertEqual(set(ENGINE_SERVICES) & (techniques | sourced), set())
        self.assertEqual(sorted(techniques | sourced | set(ENGINE_SERVICES)), ENTRIES)
        self.assertEqual(sorted(sourced - techniques), ["async-expert-contributions", "checkpoint-storage",
                                                        "expert-streamed-prefill"])
        self.assertEqual((len(techniques), len(ENTRIES)), (23, 29))
        self.assertEqual(list(INFERENCE.glob("*/*/plugins/*/plugin.json")), [])


class PluginRuns:
    """The library's plugins' own tests, one part of the library a class (every PARTS-th plugin of the registry from
    `part`): each class is a unit tests/run_parallel.py runs in its own process, so the library's tests, the longest
    unit of the suite while one test ran them all, spread over the shards."""
    maxDiff = None   # a failing plugin's whole test output, not a diff cut to its first characters
    PARTS = 4
    part = 0

    def test_every_library_plugin_of_this_part_passes_its_own_tests(self):
        # Where Core's runtime is not built (a checkout before `crit core build`), a plugin whose tests skip only for
        # it fails crit plugins test but not this suite, which has its own tests gate on the runtime; CI builds it, so
        # there every unchecked skip fails here too.
        from crit_core.native import step_library
        from crit_plugins.testing import NO_CORE_RUNTIME
        built = step_library() is not None
        registry = library()
        mine = [manifest["id"] for index, manifest in enumerate(registry) if index % self.PARTS == self.part]
        items = run_tests(registry, only=mine, log=lambda line: None)
        failed = {i["name"]: i["detail"] for i in items if i["state"] != "passed"
                  and (built or not i.get("unchecked") or any(s["reason"] != NO_CORE_RUNTIME for s in i["unchecked"]))}
        self.assertEqual(failed, {})
        self.assertEqual(sorted(i["name"] for i in items), sorted(mine))


class LibraryPluginTestsA(PluginRuns, unittest.TestCase):
    part = 0


class LibraryPluginTestsB(PluginRuns, unittest.TestCase):
    part = 1


class LibraryPluginTestsC(PluginRuns, unittest.TestCase):
    part = 2


class LibraryPluginTestsD(PluginRuns, unittest.TestCase):
    part = 3


def tiny(plugin_id, slot, **sources):
    """A tiny plugin's plugin.json: one that fills `slot` and imports the folders `sources` names."""
    return json.dumps({"schema": "crit-plugin-v1", "id": plugin_id, "title": plugin_id, "fills": [slot],
                       "sources": sources, "entry": "plugin.py:create"})


class PluginPartsTests(unittest.TestCase):
    def test_the_parts_hold_every_library_plugin_once(self):
        parts = [cls.part for cls in PluginRuns.__subclasses__()]
        self.assertEqual(sorted(parts), list(range(PluginRuns.PARTS)))

class AddTests(unittest.TestCase):
    maxDiff = None   # a failing plugin's whole test output, not a diff cut to its first characters
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / "engine" / "plugins"

    def library_of(self, files):
        """A library of its own in a git checkout, with `files` ({path: text}): (its folder, commit), where
        commit(files) writes more of them and commits all there is."""
        root = Path(self.dest).parents[1] / "library"
        inference = root / "inference" / "techniques"
        inference.mkdir(parents=True)

        def git(*args):
            subprocess.run(["git", "-C", str(root), "-c", "user.name=crit tests", "-c", "user.email=tests@crit.invalid",
                            "-c", "core.autocrlf=false", *args], check=True, capture_output=True)

        def commit(files):
            for path, text in files.items():
                (inference / path).parent.mkdir(parents=True, exist_ok=True)
                (inference / path).write_text(text, encoding="utf-8")
            git("add", "-A")
            git("commit", "-q", "-m", "the library changes")

        git("init", "-q")
        commit(files)
        return inference, commit

    def test_an_update_copies_the_code_its_plugins_import_again(self):
        add(self.dest, ["heterogeneous-expert-dispatch"])
        stale = self.dest / SOURCES / "experts" / "host-expert-tier" / "code"
        files = sorted(p for p in stale.rglob("*.py"))
        self.assertTrue(files)
        files[0].write_text("# a stale copy\n", encoding="utf-8")
        report = add(self.dest, ["heterogeneous-expert-dispatch"], update=True)
        self.assertIn(f"{SOURCES}/experts/host-expert-tier/code", report["sources"])
        self.assertNotEqual(files[0].read_text(encoding="utf-8"), "# a stale copy\n")

    def test_added_plugins_bring_their_references_tests_and_code_and_pass_there(self):
        report = add(self.dest, ["heterogeneous-expert-dispatch", "host-expert-arithmetic", "softmax-attention"])
        added = dict(report["added"])
        self.assertEqual(added["heterogeneous-expert-dispatch"], "named")
        self.assertEqual(added["experts-reference"], "the reference of heterogeneous-expert-dispatch")
        self.assertEqual(added["device-expert-cache"], "the tests of heterogeneous-expert-dispatch use it")
        self.assertEqual(added["quantized-projections"], "the reference of host-expert-arithmetic")
        self.assertEqual(added["projections-dense"], "the reference of quantized-projections")
        self.assertEqual(added["attention-state"], "the tests of softmax-attention use it")
        self.assertEqual(sorted(report["sources"]), [f"{SOURCES}/experts/async-expert-contributions/code",
                                                     f"{SOURCES}/experts/expert-streamed-prefill/code",
                                                     f"{SOURCES}/experts/grouped-experts/code",
                                                     f"{SOURCES}/experts/host-expert-tier/code",
                                                     f"{SOURCES}/memory/lookup-table-rows/code"])   # memory-table-rows' rows
        engine = Registry.discover(self.dest)
        self.assertEqual(set(engine.manifests), set(added))
        self.assertTrue((self.dest / "experts" / "host-expert-arithmetic" / "README.md").is_file())   # a technique comes whole
        self.assertTrue((self.dest / "attention" / "softmax-attention" / "plugin.json").is_file())

        def sources(folder):
            return json.loads((self.dest / folder / "plugin.json").read_text(encoding="utf-8"))["sources"]

        lent = f"../../{SOURCES}/experts"   # code no plugin of the engine holds, at its place in the library
        self.assertEqual(sources("experts/heterogeneous-expert-dispatch"), {
            "dispatch": "code", "contributions": f"{lent}/async-expert-contributions/code",
            "prefill": f"{lent}/expert-streamed-prefill/code", "tier": f"{lent}/host-expert-tier/code",
            "arithmetic": "../host-expert-arithmetic/code", "quantized": "../../projections/quantized-projections/code",
            "split": "../device-expert-cache/code",
            "grouped": f"{lent}/grouped-experts/code"})
        self.assertEqual(sources("experts/host-expert-arithmetic"), {
            "arithmetic": "code", "quantized": "../../projections/quantized-projections/code"})
        self.assertEqual(sources("attention/softmax-attention"), {"state": "../attention-state/code"})
        self.assertEqual(sources("experts/experts-reference"), {"prefill": f"{lent}/expert-streamed-prefill/code"})
        for manifest in engine:
            for source in manifest["sources"].values():
                Path(source["folder"]).relative_to(self.dest.resolve())
        self.assertFalse(list(self.dest.rglob("__pycache__")))
        items = run_tests(engine, log=lambda line: None)
        self.assertEqual({i["name"]: i["detail"] for i in items if i["state"] != "passed"}, {})

    def test_the_engines_own_plugins_and_code_are_kept(self):
        add(self.dest, ["attention-state"])
        (self.dest / "attention" / "attention-state" / "plugin.py").write_text("# the engine's own\n" + (
            self.dest / "attention" / "attention-state" / "plugin.py").read_text(encoding="utf-8"), encoding="utf-8")
        report = add(self.dest, ["softmax-attention"])
        self.assertEqual(report["added"], [("softmax-attention", "named")])
        self.assertEqual(report["kept"], [("attention-state", "the tests of softmax-attention use it")])
        self.assertEqual(report["sources"], [])    # it reads the engine's attention-state code
        own = (self.dest / "attention" / "attention-state" / "plugin.py").read_text(encoding="utf-8")
        self.assertTrue(own.startswith("# the engine"))
        with self.assertRaisesRegex(PluginError, "has attention-state already"):
            add(self.dest, ["attention-state"])
        with self.assertRaisesRegex(PluginError, "no plugin no-such-plugin"):
            add(self.dest, ["no-such-plugin"])

    def test_update_replaces_a_library_copy_an_engine_plugin_reads(self):
        add(self.dest, ["softmax-attention"])
        own = self.dest / "attention" / "attention-state" / "plugin.py"
        own.write_text("# an old copy\n" + own.read_text(encoding="utf-8"), encoding="utf-8")
        # an engine plugin of its own that reads attention-state's code and names it as its reference
        mine = self.dest / "my-attention"
        mine.mkdir()
        (mine / "plugin.json").write_text(json.dumps({
            "schema": "crit-plugin-v1", "id": "my-attention", "title": "The engine's attention",
            "description": "Reads attention-state's code.", "fills": ["attention"], "needs": [["kv:rows", "kv:pages"]],
            "devices": ["cuda"], "reference": ["softmax-attention"], "sources": {"state": "../attention/attention-state/code"},
            "entry": "plugin.py:create"}), encoding="utf-8")
        (mine / "plugin.py").write_text("def create(context, options, parts):\n    return None\n", encoding="utf-8")
        report = add(self.dest, ["attention-state"], update=True)
        self.assertEqual(report["replaced"], ["attention-state"])
        self.assertFalse(own.read_text(encoding="utf-8").startswith("# an old copy"))
        self.assertIn("my-attention", Registry.discover(self.dest))
        with self.assertRaisesRegex(PluginError, "my-attention is the engine's own plugin"):
            add(self.dest, ["my-attention"], update=True)

    def test_status_says_how_each_copy_stands_to_the_library(self):
        add(self.dest, ["softmax-attention"])
        rows = {row["name"]: row for row in status(self.dest)}
        self.assertEqual({row["state"] for row in rows.values()}, {"current"})
        self.assertEqual(set(rows), {"softmax-attention", "attention-state"})
        # A copy the engine changed, and a plugin of its own.
        own = self.dest / "attention" / "attention-state" / "plugin.py"
        own.write_text("# the engine's change\n" + own.read_text(encoding="utf-8"), encoding="utf-8")
        mine = self.dest / "my-sampler"
        mine.mkdir()
        (mine / "plugin.json").write_text(json.dumps({
            "schema": "crit-plugin-v1", "id": "my-sampler", "title": "The engine's sampler", "fills": ["sampler"],
            "entry": "plugin.py:create"}), encoding="utf-8")
        (mine / "plugin.py").write_text("def create(context, options, parts):\n    return None\n", encoding="utf-8")
        rows = {row["name"]: row for row in status(self.dest)}
        self.assertEqual({name: row["state"] for name, row in rows.items()},
                         {"softmax-attention": "current", "attention-state": "changed", "my-sampler": "own"})
        self.assertEqual(rows["attention-state"]["files"], ["plugin.py"])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["status", str(self.dest)]), 0)
        self.assertRegex(out.getvalue(), r"changed +attention-state +the engine changed it.*plugin\.py")
        self.assertIn("1 current, 1 changed", out.getvalue())

    @unittest.skipUnless(shutil.which("git"), "git")
    def test_status_finds_the_library_version_a_copy_that_is_behind_came_from(self):
        # One plugin that imports another technique's code.
        inference, commit = self.library_of({
            "tiny-sampler/plugin.json": tiny("tiny-sampler", "sampler", lent="../lent/code"),
            "tiny-sampler/plugin.py": FACTORY, "lent/code/rows.py": "ROWS = 1\n"})
        add(self.dest, ["tiny-sampler"], inference=inference)
        self.assertEqual({row["name"]: row["state"] for row in status(self.dest, inference)},
                         {"tiny-sampler": "current", f"{SOURCES}/lent/code": "current"})
        # The library moves on twice; the engine's copy stays as it was copied.
        for change in ("# faster\n", "# faster still\n"):
            commit({"tiny-sampler/plugin.py": change + FACTORY})
        (inference / "lent" / "code" / "rows.py").write_text("ROWS = 2\n", encoding="utf-8")   # not committed yet
        rows = {row["name"]: row for row in status(self.dest, inference)}
        self.assertEqual((rows["tiny-sampler"]["state"], rows["tiny-sampler"]["changes"],
                          rows["tiny-sampler"]["files"]), ("behind", 2, ["plugin.py"]))
        self.assertEqual((rows[f"{SOURCES}/lent/code"]["state"], rows[f"{SOURCES}/lent/code"]["changes"]),
                         ("behind", 0))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["status", str(self.dest), "--inference", str(inference)]), 0)
        self.assertRegex(out.getvalue(), r"behind +tiny-sampler +the library's of \d{4}-\d\d-\d\d \(\w{8}\); 2 library "
                                         r"changes since: plugin\.py")
        self.assertIn("crit plugins update", out.getvalue())
        # A copy the engine changed equals no library version; the update brings the library's.
        copy = self.dest / "tiny-sampler" / "plugin.py"
        copy.write_text("# the engine's\n" + copy.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertEqual({row["name"]: row["state"] for row in status(self.dest, inference)}["tiny-sampler"], "changed")
        add(self.dest, ["tiny-sampler"], inference=inference, update=True)
        self.assertEqual({row["state"] for row in status(self.dest, inference)}, {"current"})
        # crit plugins update brings a copy that is behind up to the library and leaves a changed one.
        add(self.dest, ["tiny-sampler"], inference=inference, update=True)
        commit({"tiny-sampler/plugin.py": "# faster again\n" + FACTORY})   # and the lent code
        self.assertEqual(update(self.dest, inference, dry_run=True)["updated"], ["tiny-sampler"])
        self.assertEqual({row["name"]: row["state"] for row in status(self.dest, inference)},
                         {"tiny-sampler": "behind", f"{SOURCES}/lent/code": "current"})
        lent = self.dest / SOURCES / "lent" / "code" / "rows.py"
        lent.write_text("ROWS = 3   # the engine's\n", encoding="utf-8")
        report = update(self.dest, inference)
        self.assertEqual(report["updated"], [])
        self.assertRegex(dict(report["kept"])["tiny-sampler"], "code with _sources/lent/code, which the engine changed")
        lent.write_text("ROWS = 2\n", encoding="utf-8", newline="\n")   # as it was copied
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["update", str(self.dest), "--inference", str(inference)]), 0)
        self.assertIn("updated tiny-sampler", out.getvalue())
        self.assertEqual({row["state"] for row in status(self.dest, inference)}, {"current"})
        self.assertEqual(update(self.dest, inference)["updated"], [])
        # A library that is no checkout cannot say which of the two it is.
        loose = Path(self.dest).parents[1] / "loose"
        shutil.copytree(inference, loose / "inference")
        copy.write_text("# another\n" + copy.read_text(encoding="utf-8"), encoding="utf-8")
        with unittest.mock.patch("crit.plugins._checkout", return_value=None):
            found = {row["name"]: row["state"] for row in status(self.dest, loose / "inference")}
        self.assertEqual(found["tiny-sampler"], "differs")

    @unittest.skipUnless(shutil.which("git"), "git")
    def test_an_update_leaves_what_shares_code_with_a_copy_that_stays(self):
        # A core with two folders of code beside its own, one of which imports the core's; a plugin that reads the
        # core's code; one that shares none.
        inference, commit = self.library_of({
            "core/plugin.json": tiny("core", "sampler", rows="code", scale="../scale/code", shift="../shift/code"),
            "core/plugin.py": FACTORY, "core/code/blocks.py": "ROWS = 1\n",
            "scale/code/scale.py": "from ..rows.blocks import ROWS\n", "shift/code/shift.py": "SHIFT = 1\n",
            "reader/plugin.json": tiny("reader", "verifier", rows="../core/code"), "reader/plugin.py": FACTORY,
            "alone/plugin.json": tiny("alone", "router"), "alone/plugin.py": FACTORY})
        add(self.dest, ["core", "reader", "alone"], inference=inference)
        scale, shift = f"{SOURCES}/scale/code", f"{SOURCES}/shift/code"
        commit({"core/code/blocks.py": "ROWS = 1\nMORE = 2\n",
                "scale/code/scale.py": "from ..rows.blocks import MORE\n", "shift/code/shift.py": "SHIFT = 2\n",
                "reader/plugin.py": "# reads MORE\n" + FACTORY, "alone/plugin.py": "# faster\n" + FACTORY})

        def because(other, how):
            return f"it is behind, but it shares code with {other}, which {how}"

        # The library's scale imports MORE, which the core the engine changed has not.
        blocks = self.dest / "core" / "code" / "blocks.py"
        blocks.write_text("ROWS = 3   # the engine's\n", encoding="utf-8")
        report = update(self.dest, inference)
        self.assertEqual(report["updated"], ["alone"])
        self.assertEqual(dict(report["kept"]), {"core": "the engine changed it", **{
            name: because("core", "the engine changed") for name in (scale, shift, "reader")}})
        # A changed scale holds the core it imports, and that one what shares code with it.
        blocks.write_text("ROWS = 1\n", encoding="utf-8")
        own = self.dest / SOURCES / "scale" / "code" / "scale.py"
        own.write_text("from ..rows.blocks import ROWS   # the engine's\n", encoding="utf-8")
        report = update(self.dest, inference)
        self.assertEqual(report["updated"], [])
        self.assertEqual(dict(report["kept"]), {
            scale: "the engine changed it", "core": because(scale, "the engine changed"),
            shift: because("core", "stays"), "reader": because("core", "stays")})
        # Beside a core that is the library's, a changed scale holds only the code that imports it, or that it imports.
        add(self.dest, ["core", "reader"], inference=inference, update=True)
        own.write_text("from ..rows.blocks import MORE   # the engine's\n", encoding="utf-8")
        commit({"shift/code/shift.py": "SHIFT = 3\n"})
        self.assertEqual(update(self.dest, inference)["updated"], [shift])
        commit({"shift/code/shift.py": "from ..scale.scale import MORE\n"})
        report = update(self.dest, inference)
        self.assertEqual(report["updated"], [])
        self.assertEqual(dict(report["kept"])[shift], because(scale, "the engine changed"))
        # A plugin whose library version comes to import code that an engine changed in _sources, whoever else has it.
        other = self.dest.parent / "other"
        add(other, ["reader"], inference=inference)
        add(other, ["core", "alone"], inference=inference)
        (other / SOURCES / "core" / "code" / "blocks.py").write_text("ROWS = 4\n", encoding="utf-8")
        commit({"alone/plugin.json": tiny("alone", "router", rows="../core/code"),
                "alone/plugin.py": "from .rows import blocks\n" + FACTORY})
        report = update(other, inference)
        self.assertEqual(report["updated"], [])
        self.assertEqual(dict(report["kept"])["alone"], because(f"{SOURCES}/core/code", "the engine changed"))

    def test_needs_no_plugin_of_the_engine_provides_are_reported(self):
        report = add(self.dest, ["draft-trees", "experts-reference"])
        # the model's: the finished model plugins whose layout has a draft layer (Gemma 4's: its companion), or whose
        # residual gives its running row (a published hidden-state drafter's taps), provide it
        self.assertEqual(report["unmet"]["draft:head"], ["deepseek-v3-model", "gemma4-model", "glm5-next-model",
                                                         "inkling2-loop-model", "llama-qwen3-model",
                                                         "muse-glimmer-model", "nemochonk-model", "nemotron-h-model",
                                                         "qwen3-5-model", "qwen4-exp-model"])
        self.assertNotIn("experts:source", report["unmet"])    # its tests bring expert-tensors
        report = add(self.dest, ["heterogeneous-expert-dispatch"])
        self.assertEqual(report["unmet"], {})

    def test_the_library_lists_what_fits_a_checkpoint_and_a_device(self):
        # An NVFP4 checkpoint: dense projections cannot load it, quantized ones only on a GPU with FP4 tensor cores.
        model = Path(self.dest).parent / "nvfp4-model"
        model.mkdir(parents=True)
        (model / "config.json").write_text(json.dumps({"model_type": "llama", "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "NVFP4"}}), encoding="utf-8")
        device = Path(self.dest).parent / "device.json"
        for capability, fits in (("12.0", True), ("8.6", False)):
            device.write_text(json.dumps({"compute_capability": capability}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = main(["list", "--model", str(model), "--device", "cuda", "--device-file", str(device), "--all"])
            text = out.getvalue()
            self.assertEqual(code, 0, text)
            with self.subTest(capability=capability):
                self.assertIn("stored:nvfp4", text.splitlines()[0])
                self.assertIn("not projections-dense: conflicts with stored:nvfp4", text)
                fitting = next(line for line in text.splitlines() if line.startswith("projections (required)"))
                fitted = [plugin.strip() for plugin in fitting.split(":", 1)[1].split(",")]
                self.assertEqual("quantized-projections" in fitted, fits, text)
                self.assertEqual("not quantized-projections: needs cuda:fp4" in text, not fits, text)
                # The finished model plugin that serves llama; the models core fills no slot.
                fitting = next(line for line in text.splitlines() if line.startswith("model (required)"))
                self.assertEqual(fitting.split(":", 1)[1].strip(), "llama-qwen3-model", text)

    def test_the_cli_lists_the_library_and_adds_from_it(self):
        def run(*args):
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                code = main([str(a) for a in args])
            return code, out.getvalue() + err.getvalue()

        code, out = run("list")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"recurrent-state-recovery +technique +recurrence ")
        self.assertRegex(out, r"sequential-recurrence +plain +recurrence ")
        self.assertIn("(reference sequential-recurrence)", out)
        self.assertRegex(out, r"draft-trees +technique +drafter, verifier .*\(fused; reference greedy-head-drafter, "
                              r"chain-verifier\)")
        code, out = run("add", self.dest, "draft-trees")
        self.assertEqual(code, 0, out)
        self.assertIn("added   chain-verifier", out)
        self.assertIn(f"copied  {SOURCES}/speculation/mtp-decode/code", out)
        code, out = run("add", self.dest, "draft-trees")
        self.assertEqual(code, 1)
        self.assertIn("has draft-trees already", out)
        manifest = json.loads((self.dest / "speculation" / "draft-trees" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["sources"], {"trees": "code", "mtp": f"../../{SOURCES}/speculation/mtp-decode/code"})
        manifest = json.loads((self.dest / "speculation" / "chain-verifier" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["sources"], {"mtp": f"../../{SOURCES}/speculation/mtp-decode/code"})


if __name__ == "__main__":
    unittest.main()
