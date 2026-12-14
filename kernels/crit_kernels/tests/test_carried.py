"""crit_kernels.build: a build a package carries (CRIT_KERNEL_CARRIED) is copied in place of compiling it, under its
name alone, and given() names the builds a process was given."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crit_kernels import build  # noqa: E402

KERNEL = "row-ops"   # a Triton kernel: staged, not compiled


class CarriedTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        with mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": str(self.root / "made")}):
            self.made, _, _ = build.build(KERNEL)   # the build machine's, which a package carries
        (self.made / "__pycache__").mkdir(exist_ok=True)
        (self.made / "__pycache__" / "x.pyc").write_bytes(b"bytecode")
        self.carried = self.root / "package" / "compiled" / "kernels"
        shutil.copytree(self.made, self.carried / self.made.name)

    def environment(self, carried=True):
        return mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": str(self.root / "here"),
                                            build.CARRIED_VARIABLE: str(self.carried) if carried else ""})

    def test_a_carried_build_of_its_name_is_copied_instead_of_built(self):
        with self.environment(), mock.patch.object(build, "_build_package", side_effect=AssertionError("compiled")):
            self.assertTrue(build.built(KERNEL))
            out, _, _ = build.build(KERNEL)
        self.assertEqual(out, self.root / "here" / self.made.name)
        self.assertTrue((out / "complete").is_file())
        self.assertFalse((out / "__pycache__").exists(), "its bytecode is this Python's to write")
        self.assertIn(out.name, build.copied())
        self.assertIn(out, build.given())
        self.assertEqual(sorted(p.name for p in out.parent.iterdir() if not p.name.startswith(".")), [out.name],
                         "no scratch folder left")

    def test_a_carried_build_of_another_name_is_not_read(self):
        # another machine's build: its key (sources, tuning, torch, CUDA, Python, OS, GPU) differs from this one's
        (self.carried / self.made.name).rename(self.carried / f"{KERNEL}-0000000000000000")
        with self.environment(), mock.patch.object(build, "_build_package", side_effect=build._build_package) as made:
            self.assertFalse(build.built(KERNEL))
            out, _, _ = build.build(KERNEL)
        made.assert_called_once()   # compiled here
        self.assertTrue((out / "complete").is_file())
        self.assertFalse((self.root / "here" / f"{KERNEL}-0000000000000000").exists())

    def test_without_the_variable_nothing_is_copied(self):
        with self.environment(carried=False), mock.patch.object(build, "_build_package") as compiled:
            self.assertFalse(build.built(KERNEL))
            build.build(KERNEL)
        compiled.assert_called_once()


if __name__ == "__main__":
    unittest.main()
