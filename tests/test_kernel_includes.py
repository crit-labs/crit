"""crit_kernels.build's Core header folders: a crit installed from its wheel, whose kernels folder has no inference/
beside it, builds a kernel that includes Core's headers from the source `crit core build` fetched, and one that
includes the host's headers from the installed crit_plugins.host."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "cli", "kernels"):
    sys.path.insert(0, str(ROOT / _folder))
from crit_kernels import build  # noqa: E402


class IncludeTests(unittest.TestCase):
    def test_a_checkout_builds_with_its_own_headers(self):
        self.assertEqual(build.core_sdk_include({"core_include": True}), ROOT / "inference" / "core" / "include")
        self.assertEqual(build.host_include({"host_include": True}),
                         ROOT / "inference" / "core" / "python" / "crit_plugins" / "host")

    def test_an_installed_crit_builds_with_the_fetched_core_source_and_the_installed_host_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            installed = Path(folder) / "crit" / "library" / "kernels"   # a wheel's kernels: no inference/ beside them
            installed.mkdir(parents=True)
            fetched = Path(folder) / "core-cache" / "source" / "inference" / "core"
            with mock.patch.object(build, "library", return_value=installed), \
                    mock.patch("crit_core.native.core_source", return_value=fetched), \
                    mock.patch.dict("os.environ", {"CRIT_CORE_INCLUDE": "", "CRIT_HOST_INCLUDE": ""}):
                self.assertEqual(build.core_sdk_include({"core_include": True}), fetched / "include")
                from crit_plugins.host import INCLUDE
                self.assertEqual(build.host_include({"host_include": True}), Path(INCLUDE))
                self.assertIsNone(build.core_sdk_include({}))

    def test_the_environment_names_the_folders_first(self):
        with mock.patch.dict("os.environ", {"CRIT_CORE_INCLUDE": "/x/include", "CRIT_HOST_INCLUDE": "/y/host"}):
            self.assertEqual(build.core_sdk_include({"core_include": True}), Path("/x/include"))
            self.assertEqual(build.host_include({"host_include": True}), Path("/y/host"))


if __name__ == "__main__":
    unittest.main()
