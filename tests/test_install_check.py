"""crit from a checkout runs on that checkout's Core: a crit-core installed from elsewhere is refused with the install
that fixes it, and Core's loader finds the crit_core_steps library `crit core build` builds in the checkout."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))
sys.path.insert(0, str(ROOT / "cli"))

from crit_core import native  # noqa: E402


class CoreOfTheCheckoutTests(unittest.TestCase):
    def run_crit(self, folder, *arguments):
        code = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; from crit.cli import main; "
                "raise SystemExit(main(sys.argv[3:]))")
        return subprocess.run([sys.executable, "-B", "-c", code, folder, str(ROOT / "cli"), *arguments],
                              capture_output=True, text=True, timeout=120, cwd=folder)

    def test_a_core_installed_from_elsewhere_is_refused_with_the_fix(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "crit_core").mkdir()
            Path(folder, "crit_core", "__init__.py").write_text('__version__ = "0.0.0"\n', encoding="utf-8")
            result = self.run_crit(folder, "plugins", "list")
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("runs on its own Core", result.stderr)
            self.assertIn("pip install -e " + str((ROOT / "inference" / "core" / "python").resolve()), result.stderr)
            self.assertEqual(self.run_crit(folder, "--version").returncode, 0)

    def test_the_checkouts_own_core_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_crit(folder, "--version")
            self.assertEqual(result.returncode, 0, result.stderr)
            import crit.cli
            self.assertIsNone(crit.cli.core_mismatch())


class StepLibraryTests(unittest.TestCase):
    def test_the_variable_wins(self):
        with patch.dict(os.environ, {native.STEP_LIBRARY: "/somewhere/libcrit_core_steps.so"}):
            self.assertEqual(native.step_library(), "/somewhere/libcrit_core_steps.so")

    def test_without_the_variable_the_checkouts_build_is_found(self):
        environment = {k: v for k, v in os.environ.items() if k != native.STEP_LIBRARY}
        with patch.dict(os.environ, environment, clear=True):
            found = native.step_library()
        built = [ROOT / folder / native.STEP_LIBRARY_FILE for folder in native.STEP_LIBRARY_FOLDERS
                 if (ROOT / folder / native.STEP_LIBRARY_FILE).is_file()]
        if built:
            self.assertEqual(found, str(built[0]))
        elif found is not None:   # none in the checkout: Core's cache's, still this OS's file
            self.assertEqual(Path(found).name, native.STEP_LIBRARY_FILE)

    def test_another_oses_library_is_never_taken(self):
        # A checkout two OSes share (Windows and WSL) holds both builds; each loader takes only the file it can open.
        with tempfile.TemporaryDirectory() as folder:
            checkout = Path(folder)
            (checkout / "inference" / "core" / "include" / "crit").mkdir(parents=True)
            (checkout / "inference" / "core" / "include" / "crit" / "core.h").write_text("")
            names = ("libcrit_core_steps.so", "crit_core_steps.dll", "libcrit_core_steps.dylib")
            for platform in ("linux", "win32", "darwin"):
                for sub in (f"build/core-steps/{platform}", f"build/core-steps/{platform}/Release"):
                    (checkout / sub).mkdir(parents=True)
                    for name in names:
                        (checkout / sub / name).write_text("")
            environment = {k: v for k, v in os.environ.items() if k != native.STEP_LIBRARY}
            with patch.dict(os.environ, environment, clear=True), \
                    patch.object(native, "__file__", str(checkout / "inference" / "core" / "python" / "crit_core" / "native.py")):
                found = Path(native.step_library())
        self.assertEqual(found.name, native.STEP_LIBRARY_FILE)
        self.assertEqual(found.parent, checkout / native.STEP_BUILD)

    def test_crit_core_where_names_it_or_says_how_to_build_it(self):
        environment = {k: v for k, v in os.environ.items() if k != native.STEP_LIBRARY}
        result = subprocess.run([sys.executable, "-B", "-c", "import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; "
                                 "from crit.core import main; raise SystemExit(main(['where']))",
                                 str(ROOT / "inference" / "core" / "python"), str(ROOT / "cli")],
                                capture_output=True, text=True, timeout=60, env=environment)
        if result.returncode:
            self.assertIn("crit core build", result.stderr)
        else:
            self.assertTrue(Path(result.stdout.strip()).is_file())


class CoreBuildBindingsTests(unittest.TestCase):
    """crit core build precompiles the torch headers kernels' bindings include, and goes on without them."""

    def test_the_build_makes_them_and_says_where(self):
        from crit import core
        sys.path.insert(0, str(ROOT / "kernels"))
        from crit_kernels import build
        header = Path("/cache/.binding-pch/abc/crit_binding.h")
        with patch.object(build, "precompile_bindings", return_value=header), patch("sys.stderr") as err:
            self.assertEqual(core.bindings(), header)
        self.assertIn("crit_binding.h.gch", "".join(c.args[0] for c in err.write.call_args_list))
        with patch.object(build, "precompile_bindings", side_effect=RuntimeError("no torch")):
            self.assertIsNone(core.bindings())
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(core, "source", return_value=(Path(folder), Path(folder))), \
                patch.object(core.shutil, "which", return_value="cmake"), \
                patch.object(core.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(core, "library", return_value=Path(folder) / "lib"), \
                patch.object(core, "runtime", return_value=([], [])), patch.object(core, "bindings") as made:
            core.build()
        made.assert_called_once_with()


class CoreBuildRuntimeTests(unittest.TestCase):
    """crit core build builds Core's other native pieces for this machine (its host libraries, its CUDA extensions),
    says which, and goes on without those that do not build here."""

    def test_the_build_makes_them_and_says_which(self):
        from crit import core
        from crit_plugins import extensions, host, native
        with patch.object(native, "core_libraries", return_value={"crit_host": None, "crit_alloc": "no compiler"}), \
                patch.object(extensions, "core_extensions", return_value={"crit_round_clock": None,
                                                                          "crit_round_steps": "no toolkit"}), \
                patch.object(host, "handoff_module") as handoff, patch("sys.stderr") as err:
            self.assertEqual(core.runtime(), (["crit_host", "crit_round_clock", "crit_host_handoff"],
                                              ["crit_alloc (no compiler)", "crit_round_steps (no toolkit)"]))
        handoff.assert_called_once_with()
        self.assertIn("crit_round_clock", "".join(c.args[0] for c in err.write.call_args_list))
        with patch.object(native, "core_libraries", side_effect=RuntimeError("no compiler")), \
                patch.object(extensions, "core_extensions", side_effect=RuntimeError("no torch")):
            found, left = core.runtime()
        self.assertEqual((found, len(left)), ([], 2))
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(core, "source", return_value=(Path(folder), Path(folder))), \
                patch.object(core.shutil, "which", return_value="cmake"), \
                patch.object(core.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(core, "library", return_value=Path(folder) / "lib"), \
                patch.object(core, "bindings"), \
                patch.object(core, "runtime", return_value=([], ["crit_alloc (no compiler)"])) as made:
            self.assertEqual(core.build(), (Path(folder) / "lib", ["crit_alloc (no compiler)"]))
        made.assert_called_once_with()

    def test_a_build_that_leaves_pieces_out_says_so_last(self):
        from crit import core
        for torch, said in ((None, "PyTorch is not installed"), (object(), "An engine's load builds them")):
            out = io.StringIO()   # both streams, as a terminal shows them
            with self.subTest(torch=torch), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), \
                    patch.object(core, "build", return_value=(Path("lib"), ["crit_round_clock (no CUDA device)"])), \
                    patch.object(core.importlib.util, "find_spec", return_value=torch):
                self.assertEqual(core.main(["build"]), 0)
            path, *rest = out.getvalue().splitlines()
            self.assertEqual(path, "lib")
            self.assertEqual("INCOMPLETE" in out.getvalue(), torch is None)
            self.assertIn("crit_round_clock (no CUDA device)", rest[0])
            self.assertIn(said, rest[-1])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err, \
                patch.object(core, "build", return_value=(Path("lib"), [])):
            self.assertEqual(core.main(["build"]), 0)
        self.assertEqual(err.getvalue(), "")


class StepSourceTests(unittest.TestCase):
    """A crit_core_steps library carries the digest of the Core source it was built from (crit_core_steps_source);
    Core refuses one built from other source, or from source before the stamp, with what to rebuild."""

    CORE = ROOT / "inference" / "core"

    def library(self, stamp=None):
        """A stand-in for a loaded library: the stamp export returning `stamp`, or no export where stamp is None."""
        lib = type("Library", (), {})()
        if stamp is not None:
            def export():
                return stamp.encode("ascii")
            lib.crit_core_steps_source = export   # restype and argtypes are set on it as on a ctypes function
        return lib

    def test_a_library_built_from_this_source_loads(self):
        native.check_source(self.library(native.source_digest(self.CORE)), "/built/libcrit_core_steps.so", self.CORE)

    def test_a_library_built_from_other_source_is_refused_with_the_rebuild(self):
        expected = native.source_digest(self.CORE)
        with self.assertRaises(native.NativeError) as refused:
            native.check_source(self.library("0" * 64), "/elsewhere/libcrit_core_steps.so", self.CORE)
        message = str(refused.exception)
        for part in ("/elsewhere/libcrit_core_steps.so", "source stamp " + "0" * 64, expected, str(self.CORE),
                     "crit core build", "--target crit_core_steps"):
            self.assertIn(part, message)

    def test_a_library_without_the_stamp_is_refused(self):
        with self.assertRaisesRegex(native.NativeError, "no source stamp .*crit core build"):
            native.check_source(self.library(), "/old/libcrit_core_steps.so", self.CORE)

    def test_the_variable_naming_a_refused_library_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / native.STEP_LIBRARY_FILE)
            with patch.dict(os.environ, {native.STEP_LIBRARY: path}), \
                    self.assertRaisesRegex(native.NativeError, native.STEP_LIBRARY + " names this library"):
                native.check_source(self.library("1" * 64), path, self.CORE)

    def test_the_digest_follows_every_source_file(self):
        # A changed, added or removed file under include/ or src/, or a changed step_settings.json, is other source;
        # documentation beside them is not.
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            core = Path(folder) / "core"
            for part in native.STEP_SOURCE_FOLDERS:
                shutil.copytree(self.CORE / part, core / part)
            for part in native.STEP_SOURCE_FILES:
                (core / part).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.CORE / part, core / part)
            seen = {native.source_digest(core)}
            self.assertEqual(seen, {native.source_digest(self.CORE)})   # the bytes alone, wherever they are
            header = core / "include" / "crit" / "core.h"
            header.write_bytes(header.read_bytes() + b"\n")
            seen.add(native.source_digest(core))
            (core / "src" / "added.cpp").write_bytes(b"")
            seen.add(native.source_digest(core))
            (core / "src" / "added.cpp").unlink()
            (core / "src" / "notes.md").write_bytes(b"documentation")   # no build reads it: the same source
            self.assertIn(native.source_digest(core), seen)
            settings = core / native.STEP_SOURCE_FILES[0]
            settings.write_bytes(settings.read_bytes() + b" ")
            seen.add(native.source_digest(core))
            self.assertEqual(len(seen), 4)

    def test_the_checkouts_built_library_carries_its_source(self):
        # CMakeLists.txt computes the stamp the way source_digest does: a library built from this checkout matches.
        import ctypes
        built = [ROOT / folder / native.STEP_LIBRARY_FILE for folder in native.STEP_LIBRARY_FOLDERS] + \
            ([Path(os.environ[native.STEP_LIBRARY])] if os.environ.get(native.STEP_LIBRARY) else [])
        built = [path for path in built if path.is_file()]
        if not built:
            self.skipTest("no crit_core_steps library is built from this checkout")
        native.check_source(ctypes.CDLL(str(built[-1])), built[-1], self.CORE)


if __name__ == "__main__":
    unittest.main()
