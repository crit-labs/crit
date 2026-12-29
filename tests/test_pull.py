"""crit pull and crit serve --engine: a crit-hub engine installed from its card, its pinned source and its locked
checkpoint, then served from the store without a run."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "../crit-eval", "kernels", "cli", "tests"): sys.path.insert(0, str(ROOT / _folder))
from crit.pull import requirements as machine
from crit.pull.cli import main, pull
from crit.engine.routes import Engine
from crit.engine.routes import given_drafters, remove_tree
from crit.engine.store import EngineStore
from crit.run.records import digest, file_sha, inventory, read_json, write_json
from support.engines import selection
from support.runs import with_plugins
from support.serve import ADAPTER, SCRIPTED, scripted_serving

try:
    import yaml
except ImportError:  # crit-hub cards are YAML
    yaml = None

CAPABILITIES = ["prefill", "decode", "chat-json-v1", "chat-resident-v1", "chat-sampling-temperature-v1"]
ENGINE = "someone/fast-engine"
DEVICE = {"device": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0", "cuda_runtime": 13010,
          "memory_total_bytes": 34190458880}
# The fixture engine answers "drafters" with the drafter.fixture of every drafter folder crit serve gave it.
DRAFTERS = r'''
_generate = Engine.generate
def generate(self, request, cancellation):
    if request['messages'][-1]['content'] == 'drafters':
        return self.response(request, json.dumps([open(os.path.join(d, 'drafter.fixture')).read()
                                                  for d in self.context.drafters]))
    return _generate(self, request, cancellation)
Engine.generate = generate
'''
PYTHON = f"{sys.version_info[0]}.{sys.version_info[1]}"


def git(folder, *arguments):
    return subprocess.run(["git", "-C", str(folder), *arguments], check=True, capture_output=True, text=True).stdout.strip()


@unittest.skipIf(yaml is None, "PyYAML is not installed")
class PullTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: self.root.exists() and remove_tree(self.root))   # read-only pool files too
        toolkit = patch("crit.pull.requirements.toolkit", return_value="13.1")
        toolkit.start()
        self.addCleanup(toolkit.stop)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "model.fixture").write_text("synthetic input, not a model", encoding="utf-8")
        (self.model / "README.md").write_text("# Fixture model\n", encoding="utf-8")
        self.configuration = {"batch": 1, "plugins": selection()}
        scripted_serving(self, CAPABILITIES)
        self.revision = self.engines_repository()
        self.hub = self.root / "hub"
        self.card = self.hub_card()
        self.device = self.root / "device.json"
        write_json(self.device, DEVICE)
        self.store = EngineStore(self.root / "store")

    def engines_repository(self):
        """A crit-engines checkout with fast-engine/: a plugin package (the toy engine's plugins and the configuration
        that selects them), the scripted engine its resident host runs in these tests, and a build script."""
        repository = self.root / "crit-engines"
        engine = repository / "fast-engine" / "engine"
        engine.mkdir(parents=True)
        with_plugins(engine)
        (engine / SCRIPTED).write_text(ADAPTER + DRAFTERS, encoding="utf-8")
        (engine / "configuration.json").write_text(json.dumps(self.configuration, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf-8")
        (engine / "build.py").write_text("from pathlib import Path\nPath('built.txt').write_text('built')\n",
                                         encoding="utf-8")
        (repository / "fast-engine" / "THIRD_PARTY.md").write_text("# Credits\n", encoding="utf-8")
        git(repository.parent, "init", "--quiet", str(repository))
        # the bytes this test wrote are the ones committed (Git for Windows converts line endings by default)
        git(repository, "config", "core.autocrlf", "false")
        git(repository, "add", "-A")
        git(repository, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "--quiet", "-m", "fixture")
        return git(repository, "rev-parse", "HEAD")

    def hub_card(self, lock_downloads=None, **changes):
        folder = self.hub / "engines" / ENGINE
        folder.mkdir(parents=True, exist_ok=True)
        card = {
            "title": "fast-engine", "summary": "A fixture engine", "origin": "crit",
            "contributor": {"name": "someone", "repository": "https://github.com/someone/crit"}, "license": "Apache-2.0",
            "features": ["openai-api"],
            "source": {"repository": "https://github.com/crit-labs/crit-engines", "revision": self.revision, "path": "fast-engine"},
            "requirements": {"platforms": [machine.platform()], "gpu_arch": ["sm_120a"], "gpu_memory_gb": 32, "cuda": "13.1"},
            "build": {"command": ["python", "build.py"]},
            "checkpoints": {"fixture@BF16": {"repository": "fixture/model", "revision": "f" * 40}},
            "results": [{"gpu": "rtx5090", "model": "fixture@BF16", "measured_with": "crit-eval-v0.2.1",
                         "quality_mode": "preserve", "stats": {"decode_tok_s": 100.0, "context_tokens": 4096},
                         "evidence": []}],
            "readme": {"intro": "An engine."},
        } | changes
        (folder / "card.yaml").write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
        rows = inventory(self.model)
        write_json(folder / "card.lock.json", {
            "checkpoints": {"fixture@BF16": {"repository": "fixture/model", "revision": "f" * 40, "files": rows}},
            "provenance": {"run_id": "run-20261023T011625Z-3141e655", "candidate_id": "candidate-0007",
                           "configuration_sha256": digest(self.configuration)},
            **({"downloads": lock_downloads} if lock_downloads is not None else {})})
        return card

    def drafter(self):
        """A drafter folder, its card download (a folder of a Hugging Face repository) and its card.lock.json rows."""
        folder = self.root / "drafter"
        folder.mkdir(exist_ok=True)
        (folder / "drafter.fixture").write_text("synthetic drafter", encoding="utf-8")
        download = {"kind": "drafter", "repository": "someone/drafter", "revision": "d" * 40, "path": "eagle"}
        rows = {"repository": "someone/drafter", "revision": "d" * 40, "path": "eagle", "files": inventory(folder)}
        return folder, download, rows

    def artifact(self, files=None, **toolchain):
        """A prebuilt artifact: a tar.gz of what the build adds to engine/, and its card download."""
        import tarfile
        archive = self.root / "prebuilt.tar.gz"
        staged = Path(tempfile.mkdtemp(dir=self.root))
        with tarfile.open(archive, "w:gz") as tar:
            for name, text in (files or {"built.txt": "prebuilt", "lib/kernels.so": "binary"}).items():
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                tar.add(path, arcname=name)
        built = {"platforms": [machine.platform()], "gpu_arch": ["sm_120a"], "cuda": "13.1", "python": PYTHON}
        return archive, {"kind": "artifact", "repository": "someone/prebuilt", "revision": "a" * 40,
                         "file": "fast-engine-sm120a.tar.gz", "sha256": file_sha(archive),
                         "toolchain": built | toolchain}

    def install(self, **options):
        defaults = dict(hub=self.hub, checkout=self.root / "crit-engines", model=self.model, device=self.device,
                        project=ROOT)
        return pull(ENGINE, self.store, **(defaults | options))

    def test_pull_installs_the_built_engine_without_absolute_paths(self):
        record = self.install()
        folder = self.store.folder(ENGINE)
        self.assertEqual(record["source"], {"repository": "https://github.com/crit-labs/crit-engines",
                                            "revision": self.revision, "path": "fast-engine", "route": "engine"})
        self.assertEqual(record["model"], "fixture@BF16")
        self.assertNotEqual(record["source_digest"], record["digest"], "the build's outputs are part of the route")
        self.assertEqual(record["checkpoint"]["folder"], f"models/fixture--model@{'f' * 40}")
        self.assertEqual(record["checkpoint"]["from"], "local folder")
        self.assertEqual(record["limits"]["kv_tokens"], 4096, "the context the card measured")
        self.assertTrue(all(row["met"] for row in record["requirements"]["checks"]))
        self.assertEqual(record["build"]["outputs"], ["built.txt"])
        package = Engine(folder).materialise("fixture@BF16")
        self.assertEqual((package / "built.txt").read_text(), "built")
        self.assertTrue((folder / "THIRD_PARTY.md").is_file())
        self.assertTrue((folder / "routes/fixture@BF16/logs/build.log").is_file())
        self.assertFalse((package / "manifest.json").exists(), "a route pins the package, not its record of itself")
        self.assertTrue((package / "plugins/toy-model/plugin.json").is_file())
        self.assertEqual(file_sha(self.store.root / record["checkpoint"]["folder"] / "model.fixture"),
                         file_sha(self.model / "model.fixture"))
        for path in folder.rglob("*.json"):
            text = path.read_text(encoding="utf-8")
            for local in (str(self.root), self.root.as_posix(), json.dumps(str(self.root))[1:-1]):
                self.assertNotIn(local, text, f"{path.name} names a local path")
        self.assertEqual([row["engine"] for row in self.store.list()], [ENGINE])

    def test_the_installed_engine_serves_and_still_serves_after_the_store_moves(self):
        self.install()
        from crit_api.routed import RoutedEngine
        environment = patch.dict("os.environ", {"CRIT_RUNTIME_DIRECTORY": str(self.root / "runtime-owner")})
        environment.start()
        self.addCleanup(environment.stop)
        moved = self.root / "elsewhere"
        shutil.move(str(self.store.root), str(moved))
        engine = RoutedEngine(EngineStore(moved).open(ENGINE), reference=ENGINE,
                              host_limit=1 << 20, device_limit=1 << 20)
        self.addCleanup(engine.close)
        engine.open()
        self.assertEqual(engine.model_id(), ENGINE)
        self.assertEqual(engine.resolve_model("anything"), "fixture@BF16", "one route serves any model name")
        self.assertEqual(engine.candidates(), [{"candidate_id": "fixture@BF16", "label": "fast-engine"}])
        status, assistant, _ = engine.generate([{"role": "user", "content": "hello"}], 16, threading.Event())
        self.assertEqual(status, "completed")
        self.assertEqual(json.loads(assistant)["weights"], "synthetic input, not a model")
        self.assertEqual(engine.spec()["limits"]["kv_tokens"], 4096)

    def test_a_second_pull_keeps_a_sound_install_and_repairs_a_damaged_one(self):
        first = self.install()
        self.assertEqual(self.install()["installed_at"], first["installed_at"])
        engine = Engine(self.store.folder(ENGINE))
        removed = engine.materialise("fixture@BF16") / SCRIPTED
        removed.chmod(0o644)   # a hard link of a read-only pool file, which Windows deletes only once that is cleared
        removed.unlink()
        self.assertTrue((engine.materialise("fixture@BF16") / SCRIPTED).is_file(), "rebuilt from the pool")
        row = next(r for r in engine.route("fixture@BF16")["files"] if r["path"] == SCRIPTED)
        blob = engine.blob(row["sha256"])
        blob.chmod(0o644)
        blob.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "the engine is damaged"):
            engine.materialise("fixture@BF16")
        again = self.install()
        self.assertNotEqual(again["installed_at"], first["installed_at"], "a broken install is pulled again")
        self.assertEqual(again["digest"], first["digest"])
        engine.materialise("fixture@BF16")

    def two_routes(self, source_digest=None):
        """A card measured on two checkpoints whose card.lock.json publishes a route for each (the routes form)."""
        from crit.engine.routes import package_digest
        other = self.root / "other-model"
        other.mkdir()
        (other / "model.fixture").write_text("another synthetic input", encoding="utf-8")
        self.hub_card(checkpoints={"fixture@BF16": {"repository": "fixture/model", "revision": "f" * 40},
                                   "other@NVFP4": {"repository": "fixture/other", "revision": "e" * 40}})
        lock_path = self.hub / "engines" / ENGINE / "card.lock.json"
        lock = read_json(lock_path)
        exported = source_digest or package_digest(self.root / "crit-engines" / "fast-engine" / "engine")
        lock["checkpoints"]["other@NVFP4"] = {"repository": "fixture/other", "revision": "e" * 40,
                                              "files": inventory(other)}
        lock["routes"] = {model: {"path": "engine", "source_digest": exported, "provenance": lock["provenance"]}
                          for model in ("fixture@BF16", "other@NVFP4")}
        write_json(lock_path, lock)
        return other

    def test_a_pull_of_another_checkpoint_adds_its_route_to_the_same_engine(self):
        other = self.two_routes()
        with self.assertRaisesRegex(ValueError, "name one with --checkpoint"):
            self.install()
        first = self.install(checkpoint="fixture@BF16")
        second = self.install(checkpoint="other@NVFP4", model=other, context=2048)
        engine = Engine(self.store.folder(ENGINE))
        self.assertEqual(engine.route_keys(), ["fixture@BF16", "other@NVFP4"])
        self.assertEqual(engine.route("fixture@BF16")["digest"], first["digest"], "the growth rule kept the first route")
        self.assertEqual(second["checkpoint"]["repository"], "fixture/other")
        self.assertEqual(self.store.list()[0]["routes"], ["fixture@BF16", "other@NVFP4"])

    def test_a_route_other_than_the_one_the_card_publishes_is_refused(self):
        self.two_routes(source_digest="0" * 64)
        with self.assertRaisesRegex(ValueError, "not the route the card publishes"):
            self.install(checkpoint="fixture@BF16")
        self.assertEqual(self.store.list(), [])

    def legacy_install(self):
        """The folder an older crit pull left: install.json beside one package, the card it read, and the checkpoint
        in the store's models/ (made here from a current install, then its engine files removed)."""
        record = self.install()
        folder = self.store.folder(ENGINE)
        engine = Engine(folder)
        old = self.root / "old"
        engine.export("fixture@BF16", old / "package")
        for name in ("card.json", "card.lock.json", "THIRD_PARTY.md"):
            shutil.copy2(folder / name, old / name)
        checkpoint = {k: v for k, v in record["checkpoint"].items() if k != "files_sha256"}
        lock = read_json(folder / "card.lock.json")
        write_json(old / "install.json", {
            "schema_version": 1, "record_kind": "engine_install", "engine": ENGINE, "title": "fast-engine",
            "installed_at": "2026-12-13T12:37:44Z", "crit_version": "0.29.0", "card": record["card"],
            "source": record["source"],
            "checkpoint": checkpoint | {"files_sha256": digest(lock["checkpoints"]["fixture@BF16"]["files"])},
            "package": {"sha256": "0" * 64, "files": 3}, "limits": record["limits"],
            "requirements": {"checks": [{"requirement": "gpu_arch", "required": ["sm_120a"], "met": True,
                                         "found": "NVIDIA GeForce RTX 5090 (compute capability 12.0)"}],
                             "ignored": False},
            "build": None, "downloads": []})
        remove_tree(folder)   # its pool files are read-only (Windows deletes them only once that is cleared)
        shutil.copytree(old, folder)
        return folder

    def test_an_engine_an_older_crit_installed_is_converted_in_place(self):
        folder = self.legacy_install()
        package = (folder / "package" / "configuration.json").read_bytes()
        with self.assertRaisesRegex(ValueError, f"crit engine migrate {ENGINE} converts it in place"):
            self.store.open(ENGINE)
        self.assertIn("crit engine migrate", self.store.list()[0]["error"])
        from crit.engine.migrate import migrate
        result = migrate(self.store, ENGINE, self.device, day="2026-12-21")
        engine = self.store.open(ENGINE)
        self.assertEqual(engine.route_keys(), ["fixture@BF16"])
        self.assertEqual(engine.gpu, {"device": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0"})
        route = engine.route("fixture@BF16")
        self.assertEqual(route["origin"]["converted"]["from"], "install.json")
        self.assertEqual(route["origin"]["crit_version"], "0.29.0")
        self.assertEqual(route["checkpoint"]["folder"], f"models/fixture--model@{'f' * 40}")
        self.assertTrue((folder / "card.lock.json").is_file())
        kept = self.store.root / ".legacy-installs" / "2026-12-21" / ENGINE
        self.assertEqual(Path(result["kept"]), kept)
        self.assertEqual((kept / "package" / "configuration.json").read_bytes(), package, "the old folder is kept whole")
        self.assertTrue((kept / "install.json").is_file())
        serving = engine.serving("fixture@BF16")
        self.assertEqual(serving["model_path"], str(self.store.root / route["checkpoint"]["folder"]))
        self.assertEqual([row["engine"] for row in self.store.list()], [ENGINE], "the kept folder is no engine")
        with self.assertRaisesRegex(ValueError, "an engine of routes already"):
            migrate(self.store, ENGINE, self.device)

    def test_a_conversion_downloads_nothing_and_leaves_a_folder_it_cannot_convert(self):
        folder = self.legacy_install()
        shutil.rmtree(self.store.root / "models")
        from crit.engine.migrate import migrate
        with self.assertRaisesRegex(ValueError, "not in the store.*downloads nothing"):
            migrate(self.store, ENGINE, self.device)
        self.assertTrue((folder / "install.json").is_file(), "the old install is untouched")
        self.assertFalse((self.store.root / ".legacy-installs").exists())
        self.assertEqual([p.name for p in self.store.root.iterdir() if p.name.startswith(".migrate-")], [])

    def test_crit_pull_converts_an_older_install_before_it_installs(self):
        folder = self.legacy_install()
        record = self.install()
        self.assertFalse((folder / "install.json").exists())
        self.assertEqual(record["model"], "fixture@BF16")
        self.assertTrue((self.store.root / ".legacy-installs").is_dir())
        self.assertEqual(self.store.open(ENGINE).route_keys(), ["fixture@BF16"])

    def test_a_machine_that_misses_the_requirements_installs_nothing_unless_asked(self):
        write_json(self.device, DEVICE | {"compute_capability": "8.9", "memory_total_bytes": 24 * 10**9})
        with self.assertRaisesRegex(ValueError, r"gpu_arch: needs \['sm_120a'\].*\n.*gpu_memory_gb"):
            self.install()
        self.assertEqual(self.store.list(), [])
        record = self.install(ignore_requirements=True)
        self.assertTrue(record["requirements"]["ignored"])
        self.assertEqual([r["requirement"] for r in record["requirements"]["checks"] if not r["met"]],
                         ["gpu_arch", "gpu_memory_gb"])

    def test_a_checkpoint_that_differs_from_the_lock_is_refused(self):
        (self.model / "README.md").write_text("# Finetune\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "README.md: (SHA-256 differs|missing)"):
            self.install()
        self.assertEqual(self.store.list(), [])

    def test_a_configuration_other_than_the_sealed_runs_is_refused(self):
        lock = self.hub / "engines" / ENGINE / "card.lock.json"
        value = read_json(lock)
        value["provenance"]["configuration_sha256"] = "0" * 64
        write_json(lock, value)
        with self.assertRaisesRegex(ValueError, "not the configuration its sealed run measured"):
            self.install()

    def test_an_engine_written_for_an_earlier_crit_is_refused_before_anything_is_downloaded(self):
        plugin = self.root / "crit-engines" / "fast-engine" / "engine" / "plugins" / "toy-model" / "plugin.py"
        plugin.write_text(plugin.read_text(encoding="utf-8") + "\n\ndef old(sequence, device):\n"
                          "    from crit_plugins import StepBatch\n"
                          "    return StepBatch.build([(sequence, 0, 4)], device)\n", encoding="utf-8")
        repository = self.root / "crit-engines"
        git(repository, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "commit", "--quiet", "-am",
            "outdated")
        self.revision = git(repository, "rev-parse", "HEAD")
        self.hub_card()
        with patch("crit.pull.cli.fetch_checkpoint") as checkpoint, patch("crit.pull.cli.fetch_drafters") as drafters, \
                patch("crit.pull.cli.fetch_artifact") as artifact, patch("crit.pull.cli.build") as build, \
                self.assertRaisesRegex(ValueError, r"another version of crit .* plugins/toy-model/plugin.py:\d+: "):
            self.install(model=None)
        for fetch in (checkpoint, drafters, artifact, build):
            fetch.assert_not_called()
        self.assertEqual(self.store.list(), [])

    def test_a_failed_build_keeps_its_log_tail_and_installs_nothing(self):
        self.hub_card(build={"command": ["python", "-c", "import sys; print('no compiler'); sys.exit(3)"]})
        with self.assertRaisesRegex(ValueError, r"(?s)The build failed \(3\).*no compiler"):
            self.install()
        self.assertEqual(self.store.list(), [])

    def test_the_card_can_come_from_crit_hubs_index(self):
        card = dict(self.card)
        lock = read_json(self.hub / "engines" / ENGINE / "card.lock.json")
        index = self.root / "index.json"
        write_json(index, {"engines": [{
            "path": f"engines/{ENGINE}", "name": "fast-engine", **{k: card[k] for k in (
                "summary", "origin", "contributor", "license", "features", "source", "requirements", "build")},
            "downloads": [], "lock": lock,
            "pairs": [{"gpu": "rtx5090", "model": "fixture@BF16", "status": "measured", "result": card["results"][0],
                       "checkpoint": card["checkpoints"]["fixture@BF16"]}]}]})
        record = self.install(hub=None, index=str(index))
        self.assertEqual(record["card"]["from"], str(index))
        self.assertEqual(record["build"]["outputs"], ["built.txt"])

    def serve(self, engine):
        environment = patch.dict("os.environ", {"CRIT_RUNTIME_DIRECTORY": str(self.root / "runtime-owner")})
        environment.start()
        self.addCleanup(environment.stop)
        self.addCleanup(engine.close)
        engine.open()
        return engine

    def test_drafter_downloads_are_checked_into_the_store_and_reach_the_engine(self):
        folder, download, rows = self.drafter()
        self.hub_card(downloads=[download], lock_downloads=[rows])
        record = self.install(downloads={"someone/drafter": folder})
        self.assertEqual(record["downloads"], [{
            "repository": "someone/drafter", "revision": "d" * 40,
            "folder": f"models/someone--drafter@{'d' * 40}/eagle"}])
        from crit_api.routed import RoutedEngine, route_spec
        folder = self.store.folder(ENGINE)
        self.assertEqual(route_spec(Engine(folder), "fixture@BF16", False)["drafters"],
                         [str(self.store.root / record["downloads"][0]["folder"])])
        engine = self.serve(RoutedEngine(folder, reference=ENGINE, host_limit=1 << 20, device_limit=1 << 20))
        status, assistant, _ = engine.generate([{"role": "user", "content": "drafters"}], 16, threading.Event())
        self.assertEqual((status, json.loads(assistant)), ("completed", ["synthetic drafter"]))

    def test_a_drafter_that_differs_from_the_lock_or_is_not_locked_is_refused(self):
        folder, download, rows = self.drafter()
        self.hub_card(downloads=[download], lock_downloads=[rows])
        (folder / "drafter.fixture").write_text("another drafter", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "drafter.fixture: (SHA-256 differs|missing)"):
            self.install(downloads={"someone/drafter": folder})
        self.hub_card(downloads=[download])
        with self.assertRaisesRegex(ValueError, "card.lock.json lists no files of the drafter someone/drafter"):
            self.install(downloads={"someone/drafter": folder})
        with self.assertRaisesRegex(ValueError, "--download names other/repo, which"):
            self.install(downloads={"other/repo": folder})
        self.assertEqual(self.store.list(), [])

    def test_a_prebuilt_artifact_that_matches_this_machine_replaces_the_build(self):
        archive, download = self.artifact()
        self.hub_card(downloads=[download])
        with patch("crit.pull.requirements.driver_cuda", return_value="13.2"):
            record = self.install(downloads={"someone/prebuilt": archive})
            folder = self.store.folder(ENGINE)
            self.assertEqual((Engine(folder).materialise("fixture@BF16") / "built.txt").read_text(), "prebuilt")
            self.assertFalse((folder / "routes/fixture@BF16/logs/build.log").exists(), "nothing was built")
            self.assertEqual(record["build"]["artifact"], {k: download[k] for k in ("repository", "revision", "file", "sha256")}
                             | {"from": "local file"})
            self.assertEqual(record["build"]["outputs"], ["built.txt", "lib/kernels.so"])
            self.assertTrue(all(row["met"] for row in record["build"]["toolchain"]))
            record = self.install(force=True, from_source=True, downloads={"someone/prebuilt": archive})
            self.assertEqual(record["build"]["command"], ["python", "build.py"])
            self.assertEqual((Engine(folder).materialise("fixture@BF16") / "built.txt").read_text(), "built")

    def test_an_artifact_for_another_toolchain_is_left_for_the_build(self):
        for built, driver in (({"gpu_arch": ["sm_90a"]}, "13.1"), ({}, "12.8"), ({"python": "3.9"}, "13.1")):
            with self.subTest(built=built, driver=driver):
                archive, download = self.artifact(**built)
                self.hub_card(downloads=[download])
                with patch("crit.pull.requirements.driver_cuda", return_value=driver), patch("sys.stderr"):
                    record = self.install(force=True)
                self.assertEqual(record["build"]["command"], ["python", "build.py"])
                built = Engine(self.store.folder(ENGINE)).materialise("fixture@BF16") / "built.txt"
                self.assertEqual(built.read_text(), "built")

    def test_an_artifact_is_checked_by_its_sha256_and_never_replaces_the_source(self):
        archive, download = self.artifact()
        self.hub_card(downloads=[download | {"sha256": "0" * 64}])
        with patch("crit.pull.requirements.driver_cuda", return_value="13.1"):
            with self.assertRaisesRegex(ValueError, "not the artifact the card pins"):
                self.install(downloads={"someone/prebuilt": archive})
            archive, download = self.artifact({SCRIPTED: "replaced"})
            self.hub_card(downloads=[download])
            with self.assertRaisesRegex(ValueError, f"{SCRIPTED} would replace a file of the engine's pinned source"):
                self.install(downloads={"someone/prebuilt": archive})
        self.assertEqual(self.store.list(), [])

    def test_a_model_catalog_serves_an_installed_engine_by_name(self):
        self.install()
        from crit_api.catalog import ModelCatalog
        catalog = self.root / "models.json"
        write_json(catalog, {"models": [{"name": "fast", "engine": ENGINE, "store": "store", "aliases": ["gpt-*"],
                                         "display_name": "Fast engine"}]})
        engine = self.serve(ModelCatalog(catalog, host_limit=1 << 20, device_limit=1 << 20))
        self.assertEqual(engine.resolve_model("gpt-4o"), "fast")
        self.assertEqual(engine.candidates(), [{"candidate_id": "fast", "label": "fast-engine", "display_name": "Fast engine"}])
        status, assistant, _ = engine.generate([{"role": "user", "content": "hello"}], 16, threading.Event(),
                                               candidate_id="fast")
        self.assertEqual((status, json.loads(assistant)["weights"]), ("completed", "synthetic input, not a model"))
        write_json(catalog, {"models": [{"name": "other", "engine": "someone/missing", "store": "store"}]})
        with self.assertRaisesRegex(ValueError, "someone/missing is not installed"):
            ModelCatalog(catalog)
        write_json(catalog, {"models": [{"name": "other", "engine": ENGINE, "run": "run-0001"}]})
        with self.assertRaisesRegex(ValueError, "run"):
            ModelCatalog(catalog)

    def test_an_engine_built_elsewhere_is_not_pulled(self):
        self.hub_card(origin="external")
        with self.assertRaisesRegex(ValueError, "crit pull installs engines exported from crit"):
            self.install()

    def test_the_command_line_installs_and_lists(self):
        arguments = [ENGINE, "--hub", str(self.hub), "--engines", str(self.root / "crit-engines"), "--model",
                     str(self.model), "--device", str(self.device), "--store", str(self.store.root), "--context", "2048"]
        with patch("sys.stdout"), patch("sys.stderr"):
            self.assertEqual(main(arguments), 0)
        self.assertEqual(Engine(self.store.folder(ENGINE)).route("fixture@BF16")["limits"]["kv_tokens"], 2048)
        with patch("sys.stderr"):
            self.assertEqual(main(["other/engine", "--hub", str(self.hub), "--store", str(self.store.root),
                                   "--device", str(self.device)]), 1)


class DraftFolderTests(unittest.TestCase):
    def test_a_draft_folder_is_the_routes_drafter_download_even_where_the_builders_folder_exists(self):
        # A sealed configuration names the folder its drafter was read from on the builder's machine (a session
        # folder that may be deleted, or hold something else, later): the route's own drafter download, verified as
        # the route's, is what every load reads.
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp) / "drafter"
            here.mkdir()
            configuration = {"plugins": {"use": {"model": "m"}, "options": {
                "m": {"draft_folder": "/builder/session/models/drafter", "width": 15},
                "kept": {"draft_folder": str(here)}, "other": {"width": 3}}}}
            given = given_drafters(configuration, ["/store/models/drafter", "/store/models/second"])
            self.assertEqual(given["plugins"]["options"]["m"], {"draft_folder": "/store/models/drafter", "width": 15})
            self.assertEqual(given["plugins"]["options"]["kept"], {"draft_folder": "/store/models/drafter"})
            self.assertEqual(given["plugins"]["options"]["other"], {"width": 3})
            self.assertEqual(given["plugins"]["use"], {"model": "m"})
            self.assertEqual(configuration["plugins"]["options"]["m"]["draft_folder"], "/builder/session/models/drafter")
            self.assertIs(given_drafters(configuration, []), configuration)


class SourcePathTests(unittest.TestCase):
    """A card's source path names a folder in the engine's repository and is never read as an option of git."""

    def test_a_path_that_is_not_a_relative_folder_is_refused(self):
        from crit.card import check_source
        base = {"repository": "https://github.com/crit-labs/crit-engines", "revision": "a" * 40}
        for path in (None, ".", "fast-engine", "engines/fast-engine/"):
            self.assertEqual(check_source({"source": {**base, "path": path}}, "card")["path"], path)
        for path in ("--output=/tmp/x", "--remote=https://example.com/x", "-x", "../x", "engines/../x", "./x",
                     "/engines", "engines//x", "engines\\x", 3):
            with self.assertRaisesRegex(ValueError, "source path"):
                check_source({"source": {**base, "path": path}}, "card")


class RequirementTests(unittest.TestCase):
    def test_architectures(self):
        self.assertTrue(machine.arch_runs("sm_120a", "12.0"))
        self.assertFalse(machine.arch_runs("sm_120a", "12.1"))
        self.assertTrue(machine.arch_runs("sm_120", "12.1"))
        self.assertFalse(machine.arch_runs("sm_120", "8.9"))
        self.assertTrue(machine.arch_runs("sm_90a", "9.0"))
        self.assertTrue(machine.arch_runs("sm_86", "8.9"))

    def test_toolkits_and_platforms(self):
        self.assertTrue(machine.at_least("13.2", "13.1"))
        self.assertFalse(machine.at_least("12.9", "13.1"))
        self.assertFalse(machine.at_least(None, "13.1"))
        rows = machine.check({"platforms": ["wsl2"], "gpu_arch": ["sm_120a"], "gpu_memory_gb": 32, "cuda": "13.1"},
                             DEVICE, cuda="13.1", here="linux")
        self.assertEqual(machine.unmet(rows), [])
        self.assertEqual(rows[0]["note"], "measured on wsl2")
        rows = machine.check({"platforms": ["wsl2"], "gpu_arch": ["sm_120a"], "gpu_memory_gb": 32, "cuda": "13.1"},
                             DEVICE, cuda="13.1", here="windows")
        self.assertEqual(machine.unmet(rows), ["platform: needs ['wsl2'], this machine has windows"])

    def test_an_artifacts_toolchain_needs_its_architecture_a_driver_as_new_and_its_python(self):
        built = {"platforms": ["linux"], "gpu_arch": ["sm_120a"], "cuda": "13.1", "python": "3.12"}
        self.assertEqual(machine.unmet(machine.toolchain(built, DEVICE, driver="13.1", here="wsl2", python="3.12")), [])
        self.assertEqual(machine.unmet(machine.toolchain(built, DEVICE, driver="14.0", here="linux", python="3.12")), [])
        self.assertEqual(machine.unmet(machine.toolchain(built, DEVICE, driver="13.0", here="linux", python="3.13")),
                         ["cuda: needs 13.1, this machine has 13.0", "python: needs 3.12, this machine has 3.13"])
        self.assertEqual(machine.unmet(machine.toolchain(built, DEVICE | {"compute_capability": "12.1"}, driver="13.1",
                                                         here="windows", python="3.12")),
                         ["platform: needs ['linux'], this machine has windows",
                          "gpu_arch: needs ['sm_120a'], this machine has NVIDIA GeForce RTX 5090 (compute capability 12.1)"])
        self.assertTrue(machine.unmet(machine.toolchain({}, DEVICE, driver="13.1", here="linux")), "no toolchain, no match")

    def test_a_hip_card_needs_a_hip_device_of_its_architecture_and_rocm(self):
        card = {"platforms": ["linux"], "backend": "hip", "gpu_arch": ["gfx1201"], "gpu_memory_gb": 16, "rocm": "6.4"}
        rdna4 = {"backend": "hip", "device": "AMD Radeon RX 9070 XT", "arch": "gfx1201", "runtime_version": 60443483,
                 "memory_total_bytes": 17_163_091_968}
        self.assertEqual(machine.hip_version(60443483), "6.4")
        self.assertEqual(machine.unmet(machine.check(card, rdna4, here="linux")), [])
        older = rdna4 | {"runtime_version": 60342134}
        self.assertEqual(machine.unmet(machine.check(card, older, here="linux")), ["rocm: needs 6.4, this machine has 6.3"])
        self.assertIn("gpu_arch", machine.unmet(machine.check(card, DEVICE, here="linux"))[0])   # a CUDA device
        metal = machine.check(card | {"backend": "metal", "metal": "3.2"}, rdna4, here="linux")
        self.assertEqual([row["requirement"] for row in metal if not row["met"]], ["backend"])


if __name__ == "__main__":
    unittest.main()
