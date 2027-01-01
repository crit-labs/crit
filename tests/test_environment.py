"""crit.environment: a change of anything an engine runs on beside its package is another environment, by name."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "models/core/python", "tests", "kernels", "cli", "api"):
    sys.path.insert(0, str(ROOT / _folder))
from crit import environment as env  # noqa: E402
from crit.measurements import differences, measurement_key  # noqa: E402

GPU = {"name": "GPU", "memory_total_bytes": 32 << 30, "driver": "600.1"}


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.model, self.drafter = self.root / "model", self.root / "drafter"
        for folder in (self.model, self.drafter, self.root / "code"):
            folder.mkdir()
            (folder / "file").write_text("one")
        self.gpus = [dict(GPU)]
        for patcher in (patch("crit_eval.run.host.gpus", lambda: self.gpus),
                        patch.object(env, "code", lambda: "code")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def read(self):
        return env.environment(self.model, {"plugins": [{"options": {"draft_folder": str(self.drafter)}}]}, self.root)

    def changed(self, before):
        keys = [measurement_key("eval-scores", {"engine_sha256": "e"}, None, "m", {}, {}, found)
                for found in (before, self.read())]
        return differences(*keys)

    def test_nothing_changed_is_the_same_environment(self):
        self.assertEqual(self.changed(self.read()), [])

    def test_each_change_is_another_environment_and_names_itself(self):
        before = self.read()
        with patch.object(env, "code", lambda: "edited"):
            self.assertEqual(self.changed(before), ["environment.crit"])
        with patch.object(env, "libraries", lambda: [["torch", "9.9"]]):
            self.assertEqual(self.changed(before), ["environment.libraries"])
        with patch("platform.python_version", lambda: "4.0"):
            self.assertEqual(self.changed(before), ["environment.python"])
        with patch("crit_eval.run.host.cpu", lambda: {"model": "another"}):
            self.assertEqual(self.changed(before), ["environment.machine"])
        with patch.object(env, "compiler", lambda: "another"):
            self.assertEqual(self.changed(before), ["environment.compiler"])
        for name in ("CRIT_PDL", "CUDA_VISIBLE_DEVICES", "PYTORCH_ALLOC_CONF", "OMP_NUM_THREADS"):
            with self.subTest(variable=name), patch.dict(os.environ, {name: "7"}):
                self.assertEqual(self.changed(before), ["environment.variables"])
        self.gpus[0]["driver"] = "600.2"
        self.assertEqual(self.changed(before), ["environment.gpus"])
        self.gpus[0].update(GPU)
        (self.root / "settings.toml").write_text("vram_headroom_gib = 1\n")
        self.assertEqual(self.changed(before), ["environment.settings"])

    def test_only_paths_that_exist_are_named(self):
        options = {"a": "/", "b": [str(self.drafter), str(self.root / "gone")], "c": "drafter", "d": 4, "e": None}
        self.assertEqual(env.named_paths({"options": options}), [self.drafter])

    def test_the_checkpoints_and_a_named_folders_files_are_part_of_it(self):
        for folder in (self.model, self.drafter):
            with self.subTest(folder=folder.name):
                before = self.read()
                (folder / "file").write_text("other")
                self.assertEqual(self.changed(before), ["environment.files"])
                before = self.read()
                (folder / "new").write_text("")
                self.assertEqual(self.changed(before), ["environment.files"])
                before, stat = self.read(), (folder / "file").stat()
                os.utime(folder / "file", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                self.assertEqual(self.changed(before), ["environment.files"], "the same size, written again")


class CodeTests(unittest.TestCase):
    def test_a_changed_file_of_crit_or_of_the_kernels_changes_the_code(self):
        with tempfile.TemporaryDirectory() as directory:
            kernels = Path(directory) / "kernels"
            kernels.mkdir()
            (kernels / "a.cuh").write_text("one")
            shutil.copy(kernels / "a.cuh", Path(directory) / "library")
            with patch.object(env, "PACKAGES", ("crit_kernels",)), \
                    patch("crit_kernels.build.search_roots", lambda: [kernels]), \
                    patch("crit_core.native.step_library", lambda: str(Path(directory) / "library")):
                found = [env.code()]
                self.assertEqual(env.code(), found[0])
                (kernels / "a.cuh").write_text("two")
                found.append(env.code())
                (kernels / "b.cuh").write_text("")
                found.append(env.code())
                (Path(directory) / "library").write_text("rebuilt")
                found.append(env.code())
                self.assertEqual(len(set(found)), 4)

    def test_every_package_of_crit_is_read(self):
        read = []
        with patch.object(env, "_files", lambda root: read.append(root.name) or []):
            env.code()
        self.assertLessEqual({"crit", "crit_core", "crit_plugins", "crit_api", "kernels", "crit_models"}, set(read))


if __name__ == "__main__":
    unittest.main()
