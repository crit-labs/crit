"""Navigation, CLI and Inference regressions using temporary host fixtures."""
import ast
import copy
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cli"))
sys.path.insert(0, str(ROOT / "mcp"))
from crit import inference as store
LAUNCHER = str(ROOT / "tests/run_crit.py")
PRODUCT_FOLDERS = ("inference", "kernels", "eval", "api", "mcp", "smoke", "tests", "docs", "cli",
                   ".github")


class ProductTests(unittest.TestCase):
    def fixture(self, root):
        entry = copy.deepcopy(store.load()["entries"][0])
        page = (ROOT / entry["path"]).with_name("TECHNIQUE.md").read_text(encoding="utf-8")
        entry.update(id="example", category="attention", path="inference/techniques/attention/example/README.md", code_path="inference/techniques/attention/example/code",
                     summary="Generic contract </script><img src=x>",
                     code_files=[{"path": "inference/techniques/attention/example/code/implementation.py", "purpose": "Never executed by navigation"}])
        feature = root / "inference/techniques/attention/example"
        (feature / "code").mkdir(parents=True)
        (feature / "entry.json").write_text(json.dumps(entry), encoding="utf-8")
        (feature / "TECHNIQUE.md").write_text(page, encoding="utf-8")
        (feature / "README.md").write_text("# Scoped contract\n\n[The page](TECHNIQUE.md)\n", encoding="utf-8")
        (feature / "code/implementation.py").write_text("raise RuntimeError('must never import during navigation')\n", encoding="utf-8")
        return entry

    def test_navigation_and_checks_work_without_generated_files_or_code_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.fixture(root)
            before = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())
            self.assertEqual(store.check(root), [])
            self.assertEqual(store.load(root)["entries"], [entry])
            self.assertEqual(sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file()), before)

    def test_queries_see_authored_metadata_changes_without_rendering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.fixture(root)
            self.assertEqual(store.load(root)["entries"][0]["summary"], entry["summary"])
            entry["summary"] = "Newly authored search guidance"
            (root / "inference/techniques/attention/example/entry.json").write_text(json.dumps(entry), encoding="utf-8")
            self.assertEqual(store.load(root)["entries"][0]["summary"], entry["summary"])
            self.assertEqual(store.check(root), [])

    def test_metadata_only_feature_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.fixture(root)
            (root / entry["code_files"][0]["path"]).unlink()
            errors = store.check(root)
            self.assertTrue(any("no actual implementation" in error for error in errors))

    def test_agent_guidance_must_distinguish_code_from_engine_responsibilities(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = self.fixture(root)
            for field, value in (("provides", []), ("engine_supplies", "backend"),
                                 ("preserve", [None]), ("adapt", [""]), ("use_when", " ")):
                with self.subTest(field=field):
                    entry = copy.deepcopy(original)
                    entry["agent_guidance"][field] = value
                    (root / "inference/techniques/attention/example/entry.json").write_text(json.dumps(entry), encoding="utf-8")
                    self.assertTrue(any("agent_guidance." + field in error for error in store.check(root)))
            entry.pop("agent_guidance")
            (root / "inference/techniques/attention/example/entry.json").write_text(json.dumps(entry), encoding="utf-8")
            self.assertTrue(any("agent selection" in error for error in store.check(root)))

    def test_category_is_required_from_the_fixed_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = self.fixture(root)
            for value in (None, "", "Attention", "kernels", ["attention"]):
                with self.subTest(category=value):
                    entry = copy.deepcopy(original)
                    if value is None:
                        entry.pop("category")
                    else:
                        entry["category"] = value
                    (root / "inference/techniques/attention/example/entry.json").write_text(json.dumps(entry), encoding="utf-8")
                    self.assertTrue(any("category must be one of" in error for error in store.check(root)))

    def test_list_groups_entries_by_category(self):
        entries = store.load()["entries"]
        self.assertEqual({e["category"] for e in entries}, set(store.CATEGORIES))
        listed = subprocess.run([sys.executable, "-B", LAUNCHER, "inference", "list"],
                                capture_output=True, text=True, timeout=20, check=True).stdout.splitlines()
        headers = [line[:-1] for line in listed if not line.startswith(" ")]
        self.assertEqual(headers, list(store.CATEGORIES))
        current = None
        for line in listed:
            if not line.startswith(" "):
                current = line[:-1]
            else:
                ident = line.strip().split(":", 1)[0]
                self.assertEqual(next(e["category"] for e in entries if e["id"] == ident), current)
        self.assertEqual(sum(line.startswith("  ") for line in listed), len(entries))

    def test_external_bundle_metadata_and_nonlocal_code_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = self.fixture(root)
            entry["donors"] = ["external-source"]
            entry["code_files"][0]["path"] = "research/implementation.py"
            (root / "inference/techniques/attention/example/entry.json").write_text(json.dumps(entry), encoding="utf-8")
            errors = store.check(root)
            self.assertTrue(any("source-bundle" in error for error in errors))
            self.assertTrue(any("inside the feature" in error for error in errors))

    def test_paths_cannot_escape_or_address_external_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in ("../private", "/private", "C:/private", "a\\b", "a//b", "a/../b", "https://example.invalid/source"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    store.under(root, path)


    def test_whole_folders_include_unknown_extensions_and_exclude_local_roots(self):
        allowed = ["README.md", "CLAUDE.md", "inference/example/code/new.extension", "inference/core/deep/data.json",
                   "tests/fixture.raw", "docs/new.record", "cli/new.extension", "api/new.extension", "mcp/new.extension", "kernels/new.extension", "models/new.extension", ".github/workflows/ci.yml"]
        ignored = ["scratch.txt", "tools/deep/source.anything", "private/source.py", "archive/history.json", "evidence/result.json", "build/output.cpp",
                   "dist/package.json", "runs/ledger.json", ".idea/workspace.xml", "research/source.cpp",
                   "temp/new-ui.py", "other-ui-proposal/source.py", "ui/radar.py"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
            subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
            result = subprocess.run(["git", "-c", "core.excludesfile=", "check-ignore", "--no-index", "--stdin", "-z"],
                                    cwd=root, input=b"\0".join(p.encode() for p in allowed + ignored) + b"\0", capture_output=True)
            self.assertIn(result.returncode, (0, 1))
            actual = {p.decode() for p in result.stdout.split(b"\0") if p}
            self.assertEqual(actual, set(ignored))

    def test_operations_json_states_each_operation_s_contract_and_lists_no_kernels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            (root / "inference/techniques/attention/example/code/reference.py").write_text("def ref():\n    return 0\n", encoding="utf-8")
            good = {"kind": "crit-technique-operations", "technique": "example",
                    "operations": [{"id": "op", "what": "an operation", "verify": "against ref on the target, within 1e-5",
                                    "invariance": "a row's bits independent of the rows beside it",
                                    "reference": {"path": "inference/techniques/attention/example/code/reference.py", "symbol": "ref"}}]}
            self.assertEqual(store.check_operations(root, "example", good), [])
            qualified = copy.deepcopy(good)
            qualified["operations"][0]["reference"]["symbol"] = "example::ref (exact), code.ref"
            self.assertEqual(store.check_operations(root, "example", qualified), [])
            for change, expected in (
                    (lambda d: d["operations"][0].update(kernels=[{"provider": "lib:FlashInfer"}]), "no kernel lists"),
                    (lambda d: d["operations"][0].update(local="hub-kernels/x"), "kernel source paths"),
                    (lambda d: d.update(as_of="2026-11-02"), "unknown fields as_of"),
                    (lambda d: d["operations"][0].update(invariance=""), "invariance is a line"),
                    (lambda d: d["operations"][0]["reference"].update(path="cli/crit/inference.py"), "file of the technique"),
                    (lambda d: d["operations"][0]["reference"].update(symbol="ref, other_ref (the FP64 twin)"),
                     "reference symbols other_ref are not in"),
                    (lambda d: d["operations"][0]["reference"].update(symbol="re"), "reference symbols re are not in"),
                    (lambda d: d["operations"][0]["reference"].update(line=3), "reference is {path, symbol}"),
                    (lambda d: d["operations"][0].pop("verify"), "verify required"),
                    (lambda d: d.update(technique="other"), "technique example required")):
                bad = copy.deepcopy(good)
                change(bad)
                with self.subTest(expected=expected):
                    self.assertTrue(any(expected in e for e in store.check_operations(root, "example", bad)),
                                    store.check_operations(root, "example", bad))
            (root / "inference/techniques/attention/example/kernels.json").write_text("{}", encoding="utf-8")
            self.assertTrue(any("keeps no kernel lists" in e for e in store.check(root)), store.check(root))
            (root / "inference/techniques/attention/example/kernels.json").unlink()
            (root / "inference/techniques/attention/dense").mkdir(parents=True)
            (root / "inference/techniques/attention/dense/kernels.json").write_text("{}", encoding="utf-8")
            self.assertTrue(any(e.startswith("attention/dense/kernels.json: a plugin keeps no kernel lists")
                                for e in store.check(root)), store.check(root))

    def test_real_inference_entries_are_generic_local_implementations(self):
        self.assertEqual(store.check(), [])
        entries = store.load()["entries"]
        self.assertEqual(len(entries), 22)
        for entry in entries:
            self.assertNotIn("donors", entry)
            self.assertNotIn("code_locations", entry)
            self.assertTrue(all(c["path"].startswith(entry["code_path"] + "/") for c in entry["code_files"]))
            self.assertTrue(entry["validation"]["native"].strip())

    def test_cli_queries_only_the_current_product(self):
        result = subprocess.run([sys.executable, "-B", LAUNCHER, "inference", "show",
                                 "expert-offload", "--json"], capture_output=True, timeout=20, check=True)
        entry = json.loads(result.stdout)
        self.assertEqual(entry["id"], "expert-offload")
        self.assertIn("ExpertOffload", entry["symbols"])
        shown = subprocess.run([sys.executable, "-B", LAUNCHER, "inference", "show",
                                "expert-offload"], capture_output=True, text=True, timeout=20, check=True)
        self.assertIn("Engine supplies:", shown.stdout)
        self.assertIn(entry["agent_guidance"]["provides"][0], shown.stdout)
        self.assertIn(entry["agent_guidance"]["engine_supplies"][0], shown.stdout)
        self.assertIn(entry["path"], shown.stdout)
        self.assertIn("Plugins (crit plugins add ENGINE/plugins ID copies one into an engine):\n"
                      "  expert-offload (this technique): ", shown.stdout)
        searched = subprocess.run([sys.executable, "-B", LAUNCHER, "inference", "search",
                                   "state reconciliation", "--json"], capture_output=True, timeout=20, check=True)
        self.assertIn("mtp-decode", [item["id"] for item in json.loads(searched.stdout)])
        contracts = subprocess.run([sys.executable, "-B", LAUNCHER, "contracts"],
                                   capture_output=True, timeout=20, check=True)
        self.assertIn(b"inference/core/include/crit/core.h", contracts.stdout)
        with tempfile.TemporaryDirectory() as directory:
            kernels = subprocess.run([sys.executable, "-B", "-S", LAUNCHER, "kernels"],
                                   cwd=directory, capture_output=True, text=True, timeout=10, check=True)
            self.assertIn("build and sweep compile crit's kernel sources here", kernels.stdout)
            self.assertIn("kernels/README.md", kernels.stdout)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_native_build_source_and_test_paths_exist(self):
        cmake = (ROOT / "inference/core/CMakeLists.txt").read_text(encoding="utf-8")
        for path in ("src/runtime/engine.cpp", "src/memory/resources.cpp", "src/backends/cuda/driver_rounds.cpp",
                     "../../tests/core/request_options_tests.cpp", "../../tests/core/concurrency_tests.cpp"):
            self.assertIn(path, cmake)
            self.assertTrue((ROOT / "inference" / "core" / path).is_file())

    def test_core_never_builds_or_includes_inference_code(self):
        for path in (ROOT / "inference" / "core").rglob("*"):
            if path.is_file() and path.suffix in {".txt", ".cmake", ".in", ".h", ".hpp", ".cpp", ".cu", ".py"}:
                self.assertNotRegex(path.read_text(encoding="utf-8").lower(), r"inference/techniques|crit_inference|crit::inference", path)
        for path in (ROOT / "tests/core").rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:   # bytecode the suites leave
                self.assertNotIn("inference/techniques", path.read_text(encoding="utf-8"), path)
        cmake = (ROOT / "inference/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/core"', cmake)
        for source in re.findall(r"\$\{FIXTURES\}/([\w./]+)", cmake):
            self.assertTrue((ROOT / "tests/inference" / source).is_file(), source)

    def test_cli_only_package_has_one_entrypoint_and_no_browser_sources(self):
        package = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(package["project"]["scripts"], {"crit": "crit.cli:main"})
        # The wheel holds every package of the code folders and the plugin library, inference/techniques/, as package data.
        setuptools = package["tool"]["setuptools"]
        folders = {name: ROOT / path for name, path in setuptools["package-dir"].items()}
        self.assertEqual(folders.pop("crit.library.inference.techniques"), ROOT / "inference" / "techniques")
        # Model support, models/ as package data of crit.library.models (crit.plugins.Library).
        self.assertEqual(folders.pop("crit.library.models"), ROOT / "models")
        # crit's kernel templates, kernels/ as package data of crit.library.kernels (crit_kernels.build.library).
        self.assertEqual(folders.pop("crit.library.kernels"), ROOT / "kernels")
        # Core's C++ source, which crit core build builds, as package data of crit.library.core (crit_core.native.core_source).
        self.assertEqual(folders.pop("crit.library.core"), ROOT / "inference" / "core")
        # crit mcp's guides, from the checkout's root as crit.library.guides' package data: exactly its GUIDES.
        self.assertEqual(folders.pop("crit.library.guides"), ROOT)
        # Read from server.py's source, as this test runs without crit_core, which importing the server needs.
        server = ast.parse((ROOT / "mcp/crit_mcp/server.py").read_text(encoding="utf-8"))
        GUIDES = next(ast.literal_eval(node.value) for node in server.body if isinstance(node, ast.Assign)
                      and [target.id for target in node.targets if isinstance(target, ast.Name)] == ["GUIDES"])
        self.assertEqual(setuptools["package-data"]["crit.library.guides"],
                         list(GUIDES))
        self.assertEqual(sorted(folder.parent.name for folder in folders.values()),
                         sorted(["cli", "api", "kernels", "mcp", "smoke"]))
        found = {".".join((name, *init.parent.relative_to(folder).parts))
                 for name, folder in folders.items() for init in folder.rglob("__init__.py")}
        self.assertEqual(sorted(setuptools["packages"]),
                         sorted(found | {"crit.library.inference.techniques", "crit.library.models", "crit.library.kernels", "crit.library.core", "crit.library.guides"}))
        self.assertEqual({p.name for p in (ROOT / "cli").iterdir() if p.is_dir()}, {"crit"})
        self.assertEqual({p.name for p in (ROOT / "api").iterdir() if p.is_dir()}, {"crit_api"})
        self.assertEqual({p.name for p in (ROOT / "mcp").iterdir() if p.is_dir()}, {"crit_mcp"})
        self.assertEqual({p.name for p in (ROOT / "kernels").iterdir() if p.is_dir()},
                         {"crit_kernels", "core", "techniques", "starters"})
        self.assertEqual({p.name for p in (ROOT / "kernels/techniques").iterdir() if p.is_dir()},
                         {"attention", "experts", "norms", "projections", "recurrence", "sampling"})
        self.assertEqual({p.name for p in (ROOT / "smoke").iterdir() if p.is_dir()}, {"crit_smoke"})
        self.assertEqual({p.name for p in (ROOT / "inference/core/python").iterdir()
                          if p.is_dir() and not p.name.endswith(".egg-info")}, {"crit_core", "crit_plugins"})
        assets = [p for folder in PRODUCT_FOLDERS for p in (ROOT / folder).rglob("*")
                  if p.is_file() and p.suffix in {".html", ".css", ".js"}]
        self.assertEqual(assets, [])
        rejected = subprocess.run([sys.executable, "-S", "-B", LAUNCHER, "gui", "--help"],
                                  capture_output=True, timeout=10)
        self.assertEqual(rejected.returncode, 2)

    def test_core_python_package_ships_its_native_sources(self):
        # Core's native code builds on the machine at first use, from the installed package: a source left out of
        # package-data works from a checkout and fails on an installed crit-core (round_steps.cu, which the 0.29 release left out).
        import fnmatch
        with open(ROOT / "inference/core/python/pyproject.toml", "rb") as f:
            patterns = tomllib.load(f)["tool"]["setuptools"]["package-data"]["crit_plugins"]
        package = ROOT / "inference/core/python/crit_plugins"
        sources = sorted(p.relative_to(package).as_posix() for p in package.rglob("*")
                         if p.suffix in {".cu", ".cuh", ".cpp", ".h"})
        self.assertTrue(sources)
        self.assertEqual([s for s in sources if not any(fnmatch.fnmatchcase(s, pattern) for pattern in patterns)], [])

    def test_core_python_package_ships_the_root_license(self):
        self.assertEqual((ROOT / "inference/core/python/LICENSE").read_bytes(), (ROOT / "LICENSE").read_bytes())

if __name__ == "__main__":
    unittest.main()
