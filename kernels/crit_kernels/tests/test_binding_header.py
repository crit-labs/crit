"""crit_kernels.build.binding_header: torch's headers precompiled once for kernels' bindings, used by GCC where valid."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crit_kernels import build  # noqa: E402


class BindingHeaderTests(unittest.TestCase):
    def setUp(self):
        build._binding_headers.clear()
        self.addCleanup(build._binding_headers.clear)

    def test_off_on_windows_and_when_asked(self):
        with mock.patch.object(build.platform, "system", return_value="Windows"):
            self.assertEqual(build.binding_header(["/O2"]), [])
        with mock.patch.dict(os.environ, {"CRIT_KERNEL_PCH": "0"}):
            self.assertEqual(build.binding_header(["-O3"]), [])

    @unittest.skipIf(platform.system() == "Windows" or not shutil.which("g++"), "needs GCC")
    def test_a_binding_compiled_with_it_reads_the_precompiled_headers(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("needs torch")
        if build._host_flags(build.HOST_FLAGS) is None:
            self.skipTest("torch's extension builder gives no host flags here (a CPU torch without the CUDA toolkit)")
        cxx = ["-O3", "-DCUDA_KERNEL"]
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": cache}):
            given = build.binding_header(cxx)
            self.assertEqual(given[0], "-include")
            header = Path(given[1])
            self.assertTrue(header.is_file())
            self.assertEqual(build.binding_header(cxx), given, "once a process")
            deadline = time.time() + 300
            while not Path(f"{header}.gch").is_file() and time.time() < deadline:
                time.sleep(0.5)
            self.assertTrue(Path(f"{header}.gch").is_file(), "the precompile finishes")
            source = Path(cache) / "binding.cpp"
            source.write_text("#include <torch/library.h>\nint f(const at::Tensor& t) { return int(t.dim()); }\n")
            flags = build._host_flags(cxx)
            done = subprocess.run(["g++", *flags, "-DTORCH_EXTENSION_NAME=x", *given, "-Winvalid-pch", "-H",
                                   "-fsyntax-only", str(source)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            self.assertIn(f"! {header}.gch", done.stderr, "GCC reads the precompiled header, not the text")
            self.assertNotIn("invalid", done.stderr.lower())

    @unittest.skipIf(platform.system() == "Windows" or not shutil.which("g++"), "needs GCC")
    def test_precompile_bindings_waits_for_the_precompiled_headers(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("needs torch")
        if build._host_flags(build.HOST_FLAGS) is None:
            self.skipTest("torch's extension builder gives no host flags here (a CPU torch without the CUDA toolkit)")
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": cache}):
            header = build.precompile_bindings()
            self.assertIsNotNone(header)
            self.assertTrue(Path(f"{header}.gch").is_file(), "made before it returns")
            made = Path(f"{header}.gch").stat().st_mtime_ns
            self.assertEqual(build.precompile_bindings(), header)
            self.assertEqual(Path(f"{header}.gch").stat().st_mtime_ns, made, "made once")
            self.assertEqual(build.binding_header(build.HOST_FLAGS), ["-include", str(header)])

    def test_precompile_bindings_is_none_where_there_is_nothing_to_precompile(self):
        with mock.patch.dict(os.environ, {"CRIT_KERNEL_PCH": "0"}):
            self.assertIsNone(build.precompile_bindings())


if __name__ == "__main__":
    unittest.main()
