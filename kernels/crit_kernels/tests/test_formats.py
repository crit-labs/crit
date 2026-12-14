"""crit_kernels.build's weight formats (kernel.json "formats"): a build compiles the formats its engine asked for and
leaves the others' files out, and a call of another format gets a build of every one with the same tuning."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crit_kernels import build  # noqa: E402

KERNEL = "decode-gemv"   # a file a format, no shipped table


def _fake_compile(seen):
    """cpp_extension.load as the build calls it, without a compiler: records its sources, leaves a library."""
    def load(name, sources, build_directory, **kwargs):
        seen.append([Path(s).name for s in sources])
        (Path(build_directory) / f"{name}.so").write_bytes(b"")
    return load


class BuiltFormatsTests(unittest.TestCase):
    def test_the_engines_formats_of_the_declared_ones_else_every_one(self):
        _, manifest = build.find(KERNEL)
        engine = json.dumps({KERNEL: ["nvfp4", "bf16", "fp4-of-another-kernel"]})
        with mock.patch.dict(os.environ, {build.FORMATS_VARIABLE: engine}):
            self.assertEqual(build.built_formats(manifest), ["bf16", "nvfp4"])
            self.assertEqual(build.built_formats(manifest, ["fp8"]), ["fp8"])
            self.assertEqual(build.built_formats(manifest, []), [], "loaded for its other calls: no format")
            self.assertIsNone(build.built_formats(manifest, build.EVERY_FORMAT))
            self.assertIsNone(build.built_formats(manifest, sweep=True), "a sweep times every format")
            self.assertIsNone(build.built_formats(manifest, archs=["120a"]), "a build check of every architecture")
            self.assertIsNone(build.built_formats(build.find("row-ops")[1]), "a kernel that declares none")
        with mock.patch.dict(os.environ, {build.FORMATS_VARIABLE: json.dumps({"mma-rows": ["nvfp4"]})}):
            self.assertIsNone(build.built_formats(manifest), "the engine names other kernels")
        with mock.patch.dict(os.environ, {build.FORMATS_VARIABLE: "not json"}):
            self.assertIsNone(build.built_formats(manifest))
        with mock.patch.dict(os.environ, {build.FORMATS_VARIABLE: ""}):
            self.assertIsNone(build.built_formats(manifest), "outside an engine")

    def test_the_header_says_each_declared_format_compiled_or_not_by_a_c_name(self):
        declared = {"nvfp4": [], "fp8:block": ["x.cu"]}
        self.assertIn("#define CRIT_FORMAT_fp8_block 0\n#define CRIT_FORMAT_nvfp4 1\n",
                      build.formats_header(declared, ["nvfp4"]))
        self.assertIn("#define CRIT_FORMAT_fp8_block 1\n#define CRIT_FORMAT_nvfp4 1\n",
                      build.formats_header(declared))

    def test_every_declared_formats_files_are_the_kernels_sources(self):
        for kernel in ("decode-gemv", "mma-rows", "grouped-experts"):
            _, manifest = build.find(kernel)
            declared = build.weight_formats(manifest)
            self.assertTrue(declared, kernel)
            for files in declared.values():
                self.assertTrue(set(files) <= set(manifest["sources"]), kernel)


class FormatBuildTests(unittest.TestCase):
    def test_a_build_leaves_out_the_files_of_the_formats_its_engine_did_not_ask_for(self):
        seen = []
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": folder, "CRIT_BUILD_CAPABILITY": "12.0",
                                             build.FORMATS_VARIABLE: json.dumps({KERNEL: ["nvfp4"]})}), \
                mock.patch("torch.utils.cpp_extension.load", _fake_compile(seen)), \
                mock.patch.object(build, "binding_header", return_value=[]):
            some, package, _ = build.build(KERNEL)
            self.assertTrue(build.built(KERNEL))
            self.assertIn("gemv_nvfp4.cu", seen[0])
            self.assertIn("decode_gemv.cu", seen[0])
            self.assertFalse({"gemv_fp8.cu", "gemv_mxfp8.cu", "gemv_bf16.cu", "gemv_int4.cu"} & set(seen[0]))
            header = (some / "include" / "crit_formats.h").read_text()
            self.assertIn("#define CRIT_FORMAT_nvfp4 1", header)
            self.assertIn("#define CRIT_FORMAT_int4_zp 0", header)
            self.assertIn("BUILT = ('nvfp4',)", (some / package / "_crit_formats.py").read_text())
            none = build.build(KERNEL, formats=[])[0]
            self.assertIn("declared_rows.cu", seen[1])
            self.assertFalse([s for s in seen[1] if s.startswith("gemv_")])
            self.assertIn("BUILT = ()", next(none.glob("*/_crit_formats.py")).read_text())
            every, every_package, _ = build.build(KERNEL, formats=build.EVERY_FORMAT)
            self.assertNotEqual(every, some, "its own key")
            self.assertEqual(len(seen[2]), len(build.find(KERNEL)[1]["sources"]))
            self.assertIn("BUILT = None", (every / every_package / "_crit_formats.py").read_text())
            with mock.patch.dict(os.environ, {build.FORMATS_VARIABLE: ""}):
                self.assertEqual(build.build(KERNEL)[0], every, "every format's build keeps the key it had")
            self.assertEqual(len(seen), 3)

    def test_a_build_of_every_format_made_already_serves_the_formats_an_engine_asks_for_next(self):
        seen = []
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": folder, "CRIT_BUILD_CAPABILITY": "12.0",
                                             build.FORMATS_VARIABLE: ""}), \
                mock.patch("torch.utils.cpp_extension.load", _fake_compile(seen)), \
                mock.patch.object(build, "binding_header", return_value=[]):
            every = build.build(KERNEL)[0]   # an engine's first start: nothing recorded
            with mock.patch.dict(os.environ, {build.FORMATS_VARIABLE: json.dumps({KERNEL: ["nvfp4"]})}):
                self.assertTrue(build.built(KERNEL))
                self.assertEqual(build.build(KERNEL)[0], every, "the next start compiles nothing")
            self.assertEqual(len(seen), 1)


class OpsForTests(unittest.TestCase):
    def _package(self, folder, built):
        pkg = Path(folder) / "fake_formats_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "_ops.py").write_text("ops = 'own'\n")
        (pkg / "_crit_formats.py").write_text(
            build._FORMATS_MODULE.replace("__KERNEL__", repr(KERNEL)).replace("__ROOT__", "None")
            .replace("__BUILT__", repr(built)))
        sys.path.insert(0, folder)
        self.addCleanup(sys.path.remove, folder)
        for name in ("fake_formats_pkg", "fake_formats_pkg._ops", "fake_formats_pkg._crit_formats"):
            self.addCleanup(sys.modules.pop, name, None)
        import importlib
        return importlib.import_module("fake_formats_pkg._crit_formats")

    def test_a_format_the_build_lacks_gets_one_build_of_every_format(self):
        with tempfile.TemporaryDirectory() as folder:
            formats = self._package(folder, ("nvfp4",))
            with mock.patch.object(build, "every_format", return_value="every") as every:
                self.assertEqual(formats.ops_for("nvfp4"), "own")
                self.assertEqual(formats.ops_for("fp8"), "every")
                self.assertEqual(formats.ops_for("bf16"), "every")
            every.assert_called_once_with("fake_formats_pkg", "fp8")
            self.assertEqual(formats.used(), ["bf16", "fp8", "nvfp4"])

    def test_a_build_of_every_format_runs_them_all(self):
        with tempfile.TemporaryDirectory() as folder:
            formats = self._package(folder, None)
            with mock.patch.object(build, "every_format", side_effect=AssertionError("built already")):
                self.assertEqual(formats.ops_for("int4_zp"), "own")

    def test_every_format_builds_the_same_tuning_with_every_format(self):
        tuning = {"schema": build.TUNING_SCHEMA, "kernel": KERNEL, "structures": {}}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out"
            (out / "pkg").mkdir(parents=True)
            (out / "tuning.json").write_text(json.dumps(tuning))
            package = types.ModuleType("pkg_formats_test")
            package.__file__ = str(out / "pkg" / "__init__.py")
            formats = types.SimpleNamespace(KERNEL=KERNEL, BUILT=("nvfp4",), ROOT=None)
            every_ops = types.SimpleNamespace(ops="every")
            modules = {"pkg_formats_test": package, "pkg_formats_test._crit_formats": formats,
                       "every_pkg._ops": every_ops}
            said = io.StringIO()
            with mock.patch.dict(sys.modules, modules), \
                    mock.patch.object(build, "load", return_value=types.SimpleNamespace(__name__="every_pkg")) as load, \
                    contextlib.redirect_stderr(said):
                self.assertEqual(build.every_format("pkg_formats_test", "fp8"), "every")
            load.assert_called_once_with(KERNEL, tuning=tuning, shipped=False, root=None, formats=build.EVERY_FORMAT)
            self.assertIn("(nvfp4), not fp8: building it with every format", said.getvalue())


if __name__ == "__main__":
    unittest.main()
