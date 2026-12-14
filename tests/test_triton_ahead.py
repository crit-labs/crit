"""crit_plugins.ahead: the Triton compiles an engine's earlier loads made are compiled again on threads, each once its
kernel's module is imported; Core's compile recording keeps them (none made ahead) and crit_plugins.kernels records
them for the next load. Stand-ins for Triton's registry, driver and kernels: nothing compiles."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))

from crit_plugins import ahead, compiles  # noqa: E402

TARGET = {"backend": "cuda", "arch": 120, "warp_size": 32}
ATTENTION = "paged_kv_attention_d28f712f58a85f73._kernels:_sparse_kernel"
ROWS = "row_ops_b901f6e643a4babb._triton:scaled_add_kernel"


def specialization(key, target=TARGET, **extra):
    return {"key": key, "target": target, "signature": {"x": "*fp32", "n": "i32"}, "constant_keys": [],
            "constant_vals": [], "attrs_keys": [], "attrs_vals": [], "options": {"num_warps": 4}, **extra}


class Kernel:
    """A @triton.jit function's preload: what it was given, and on which thread."""

    def __init__(self, fail=False):
        self.loaded, self.threads, self.fail = [], [], fail

    def preload(self, text):
        self.threads.append(threading.current_thread().name)
        if self.fail:
            raise RuntimeError("out of resources")
        self.loaded.append(json.loads(text))


def triton(registry, target=TARGET):
    """Triton's modules as crit_plugins.ahead reads them: its kernels' registry and its driver's target."""
    jit = types.ModuleType("triton.runtime.jit")
    jit._triton_jit_function_registry = registry
    driver = types.ModuleType("triton.runtime.driver")
    current = types.SimpleNamespace(get_current_target=lambda: types.SimpleNamespace(**target))
    driver.driver = types.SimpleNamespace(active=current)
    return {"triton.runtime.jit": jit, "triton.runtime.driver": driver}


def until(check, seconds=10):
    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        time.sleep(0.01)
    return check()


class RecordTests(unittest.TestCase):
    def test_a_record_names_a_kernel_without_its_package_tag_and_triton_s_libdevice(self):
        self.assertEqual(ahead.name(ATTENTION), "paged_kv_attention._kernels:_sparse_kernel")
        self.assertEqual(ahead.name("crit_plugin_model_0123456789ab.code.rows:k"), "crit_plugin_model.code.rows:k")
        self.assertEqual(ahead.name("plain.module:k"), "plain.module:k")
        libdevice = ["libdevice", "/venv/triton/backends/nvidia/lib/libdevice.10.bc"]
        data = specialization("k1", name="paged_kv_attention_d28f712f58a85f73._kernels._sparse_kernel",
                              constant_vals=[64, {"jit_function": ROWS}],
                              options={"num_warps": 4, "extern_libs": [libdevice, ["mine", "/kernels/mine.bc"]]})
        with mock.patch.dict(sys.modules, {"triton": types.SimpleNamespace(__file__="/venv/triton/__init__.py")}):
            found = ahead.entry(ATTENTION, json.dumps(data))
            only = ahead.entry(ATTENTION, json.dumps(specialization("k2", options={"extern_libs": [libdevice]})))
        self.assertEqual(found["kernel"], "paged_kv_attention._kernels:_sparse_kernel")
        kept = json.loads(found["data"])
        self.assertNotIn("name", kept, "the loading process's own name goes in")
        self.assertEqual(kept["constant_vals"], [64, {"jit_function": "row_ops._triton:scaled_add_kernel"}])
        self.assertEqual(kept["options"]["extern_libs"], [["mine", "/kernels/mine.bc"]])
        self.assertIsNone(json.loads(only["data"])["options"]["extern_libs"],
                          "the compiling machine's libdevice goes in")


class AheadTests(unittest.TestCase):
    def test_each_specialization_compiles_once_its_kernel_is_imported_for_the_engine_s_gpu(self):
        attention, rows = Kernel(), Kernel()
        registry = {ATTENTION: attention}
        entries = [ahead.entry(ATTENTION, json.dumps(specialization("a1"))),
                   ahead.entry(ATTENTION, json.dumps(specialization("a2", constant_vals=[{"jit_function": ROWS}]))),
                   ahead.entry(ROWS, json.dumps(specialization("r1"))),
                   ahead.entry(ROWS, json.dumps(specialization("r2", target=dict(TARGET, arch=89)))),   # another GPU's
                   ahead.entry("gone_0123456789abcdef.k:kernel", json.dumps(specialization("g1")))]
        with mock.patch.dict(sys.modules, triton(registry)):
            started = ahead.start(entries, workers=2)
            self.assertTrue(until(lambda: len(attention.loaded) == 1), "a1 needs nothing more")
            time.sleep(0.3)
            self.assertEqual(len(attention.loaded), 1, "a2 names a kernel whose module is not imported yet")
            registry[ROWS] = rows   # its module is imported now (another build's tag: the same kernel)
            self.assertTrue(until(lambda: len(attention.loaded) == 2 and len(rows.loaded) == 1))
            self.assertEqual(started.finish(), {"compiled": 3, "failed": 0, "dropped": 2})
            self.assertEqual(started.finish(), {"compiled": 3, "failed": 0, "dropped": 2}, "idempotent")
        names = {d["key"]: d["name"] for d in attention.loaded}
        self.assertEqual(names["a1"], "paged_kv_attention_d28f712f58a85f73._kernels._sparse_kernel")
        second = next(d for d in attention.loaded if d["key"] == "a2")
        self.assertEqual(second["constant_vals"], [{"jit_function": ROWS}])
        self.assertEqual([d["key"] for d in rows.loaded], ["r1"])
        self.assertTrue(all(t.startswith(ahead.PREFIX) for t in attention.threads + rows.threads))

    def test_the_compiles_begin_once_the_kernel_builds_are_done(self):
        kernel, built = Kernel(), threading.Event()
        with mock.patch.dict(sys.modules, triton({ATTENTION: kernel})):
            started = ahead.start([ahead.entry(ATTENTION, json.dumps(specialization("a1")))], workers=1,
                                  after=built.is_set)
            time.sleep(0.3)
            self.assertEqual(kernel.loaded, [], "the builds have the cores first")
            built.set()
            self.assertTrue(until(lambda: kernel.loaded))
            self.assertEqual(started.finish()["compiled"], 1)

    def test_a_compile_that_fails_is_left_to_the_kernel_s_first_call(self):
        failing = Kernel(fail=True)
        with mock.patch.dict(sys.modules, triton({ATTENTION: failing})):
            started = ahead.start([ahead.entry(ATTENTION, json.dumps(specialization("a1")))], workers=1)
            self.assertTrue(until(lambda: failing.threads))
            self.assertEqual(started.finish(), {"compiled": 0, "failed": 1, "dropped": 0})
        self.assertIsNone(ahead.start([]), "nothing recorded: nothing started")

    def test_a_pool_that_cannot_start_leaves_every_kernel_to_its_call(self):
        kernel = Kernel()
        entries = [ahead.entry(ATTENTION, json.dumps(specialization(key))) for key in ("a1", "a2")]
        with mock.patch.dict(sys.modules, triton({ATTENTION: kernel})), \
                mock.patch.object(ahead, "_on_device", side_effect=RuntimeError("no device")):
            started = ahead.start(entries, device="cuda:0", workers=1)
            time.sleep(0.3)
            found = started.finish()
        self.assertEqual((found["compiled"], found["failed"] + found["dropped"]), (0, 2))
        self.assertEqual(kernel.threads, [])

    def test_the_engine_s_device_index(self):
        self.assertEqual([ahead._index(d) for d in ("cuda", "cuda:1", "cpu", None)], [None, 1, None, None])
        self.assertEqual(ahead._index(types.SimpleNamespace(index=2)), 2)
        self.assertIsNone(ahead._index(types.SimpleNamespace(index=None)))


class CarriedTests(unittest.TestCase):
    """A package's Triton compiles: collected from this process's kernels, copied into Triton's cache elsewhere."""

    def test_the_compiles_of_every_kernel_run_are_collected_by_their_cache_folders(self):
        made = types.SimpleNamespace(metadata_group={"k.json": "/cache/HASH1/k.json", "k.cubin": "/cache/HASH1/k.cubin"})
        other = types.SimpleNamespace(metadata_group={"j.json": "/cache/HASH2/j.json"})
        kernel = types.SimpleNamespace(device_caches={0: ({"a": made, "b": other}, {}, None, None, None)})
        idle = types.SimpleNamespace(device_caches={})
        with mock.patch.dict(sys.modules, triton({"m:k": kernel, "m:idle": idle})):
            self.assertEqual(ahead.compiled(), [Path("/cache/HASH1"), Path("/cache/HASH2")])
        with mock.patch.dict(sys.modules, {"triton.runtime.jit": None}):
            self.assertEqual(ahead.compiled(), [], "no Triton: none")

    def test_seeded_entries_name_their_files_where_they_now_are(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            entry = root / "package" / "triton" / "HASH1"
            entry.mkdir(parents=True)
            for name in ("k.json", "k.cubin"):
                (entry / name).write_text(name)
            (entry / "__grp__k.json").write_text(json.dumps({"child_paths": {
                name: f"/elsewhere/.triton/cache/HASH1/{name}" for name in ("k.json", "k.cubin")}}))
            (root / "cache" / "HASH2").mkdir(parents=True)
            (root / "package" / "triton" / "HASH2").mkdir()
            self.assertEqual(ahead.seed(root / "package" / "triton", root / "cache"), ["HASH1"],
                             "an entry the cache holds stays as it is")
            group = json.loads((root / "cache" / "HASH1" / "__grp__k.json").read_text())
            self.assertEqual(group["child_paths"], {name: str(root / "cache" / "HASH1" / name)
                                                    for name in ("k.json", "k.cubin")})
            self.assertTrue(all(Path(path).is_file() for path in group["child_paths"].values()))
            self.assertEqual(ahead.seed(root / "package" / "triton", root / "cache"), [], "once")
            self.assertEqual(sorted(p.name for p in (root / "cache").iterdir()), ["HASH1", "HASH2"])
            self.assertEqual(ahead.seed(root / "none", root / "cache"), [])


class BuildProcessTests(unittest.TestCase):
    """A kernel's build compiles the record's specializations of its own package in its process, which asks no
    device: Triton's driver there answers the GPU they were recorded on, and they land in Triton's cache folder."""

    def test_a_kernel_s_entries_are_the_ones_of_its_package_for_this_gpu(self):
        mine = [ahead.entry(ATTENTION, json.dumps(specialization("a1"))),
                ahead.entry(ATTENTION.replace("_kernels", "_other"), json.dumps(specialization("a2")))]
        others = [ahead.entry(ROWS, json.dumps(specialization("r1"))),
                  ahead.entry(ATTENTION, json.dumps(specialization("a3", target=dict(TARGET, arch=89)))),
                  {"kernel": "paged_kv_attention._kernels:k", "data": "not json"}, {"kernel": 3}]
        self.assertEqual(ahead.of_package(mine + others, "paged_kv_attention", "12.0"), mine)
        self.assertEqual(ahead.of_package(mine + others, "paged_kv_attention", "8.9"), [others[1]])
        self.assertEqual(ahead.of_package(None, "paged_kv_attention", "12.0"), [])

    def test_a_build_s_process_compiles_its_kernel_s_entries_for_the_recorded_gpu(self):
        modules = triton({})
        registry = modules["triton.runtime.jit"]._triton_jit_function_registry
        active = []
        modules["triton.runtime.driver"].driver = types.SimpleNamespace(set_active=active.append)
        compiler = types.ModuleType("triton.backends.compiler")
        compiler.GPUTarget = lambda backend, arch, warp_size: (backend, arch, warp_size)
        modules["triton.backends.compiler"] = compiler
        build = modules["crit_kernels.build"] = types.ModuleType("crit_kernels.build")

        def import_build(folder, package):   # crit_kernels.build's, without a library or kernel core to load
            sys.path.insert(0, str(folder))
            return __import__(package)
        build.import_build = import_build
        package = "fake_kernel_0123456789abcdef"
        entries = [ahead.entry(f"{package}._triton:k", json.dumps(specialization(key))) for key in ("k1", "k2")]
        entries.append(ahead.entry(f"{package}._triton:k", json.dumps(specialization(
            "k3", constant_vals=[{"jit_function": ROWS}]))))   # another package's kernel: the engine compiles it
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, modules):
            (Path(folder) / package).mkdir()
            (Path(folder) / package / "__init__.py").write_text("")
            (Path(folder) / package / "_triton.py").write_text(
                "import sys\nfrom test_triton_ahead import Kernel\n"
                f"sys.modules['triton.runtime.jit']._triton_jit_function_registry[{package + '._triton:k'!r}] = "
                "Kernel()\n")
            self.addCleanup(sys.modules.pop, f"{package}._triton", None)
            self.addCleanup(sys.modules.pop, package, None)
            self.addCleanup(lambda: sys.path.remove(folder) if folder in sys.path else None)
            sys.modules.setdefault("test_triton_ahead", sys.modules[__name__])
            self.assertEqual(ahead.compile_built(folder, package, entries, workers=2), 2)
            kernel = registry[f"{package}._triton:k"]
        self.assertEqual(sorted(d["key"] for d in kernel.loaded), ["k1", "k2"])
        self.assertEqual({d["name"] for d in kernel.loaded}, {f"{package}._triton.k"})
        self.assertEqual([a.get_current_target() for a in active], [("cuda", 120, 32)])
        self.assertEqual(active[0].get_current_device(), 0)
        self.assertEqual(ahead.compile_built("/nowhere", package, []), 0, "nothing recorded: nothing to compile")


class RecordingTests(unittest.TestCase):
    def test_core_s_recording_keeps_each_triton_compile_once_and_none_made_ahead(self):
        runtime = types.SimpleNamespace(jit_cache_hook=None)
        knobs = types.SimpleNamespace(runtime=runtime, cache=types.SimpleNamespace(dir=None))
        fake = types.SimpleNamespace(knobs=knobs)
        text = json.dumps(specialization("a1"))
        kernel = types.SimpleNamespace(module="paged_kv_attention_d28f712f58a85f73._kernels",
                                       fn=types.SimpleNamespace(__qualname__="_sparse_kernel"), params=[])
        call = {"fn": types.SimpleNamespace(module=kernel.module, name="_sparse_kernel", jit_function=kernel),
                "compile": {"specialization_data": text, "signature": {}}}
        with mock.patch.dict(sys.modules, {"triton": fake}):
            compiles.record(False)   # no earlier test's recorder holds Triton's hook
            self.addCleanup(compiles.record, False)
            recorder = compiles.record()
            self.assertIsNotNone(runtime.jit_cache_hook, "Core's hook is in")
            runtime.jit_cache_hook(**call)
            runtime.jit_cache_hook(**call)   # the same specialization again (another device's cache): kept once
            made = threading.Thread(target=lambda: runtime.jit_cache_hook(**dict(call, compile={
                "specialization_data": json.dumps(specialization("a2"))})), name=ahead.PREFIX + "_0")
            made.start()
            made.join()
            self.assertEqual(recorder.triton, [(ATTENTION, text)], "a compile made ahead is the load's own")
            compiles.record(False)


class KernelRecordTests(unittest.TestCase):
    def test_a_load_records_its_triton_compiles_and_the_next_load_compiles_them_ahead(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.forget)
        self.addCleanup(kernels.use_model, None)
        attention, rows = Kernel(), Kernel()
        made = [(ATTENTION, json.dumps(specialization("a1"))), (ATTENTION, json.dumps(specialization("a1")))]
        earlier = [ahead.entry(ROWS, json.dumps(specialization("r1"))),
                   ahead.entry("gone_0123456789abcdef.k:kernel", json.dumps(specialization("g1")))]
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": folder}), \
                mock.patch.dict(sys.modules, triton({ATTENTION: attention, ROWS: rows})):
            model, package = Path(folder) / "model", Path(folder) / "package"
            package.mkdir()
            kernels.use_model(model, package)
            import concurrent.futures
            build = concurrent.futures.Future()
            build.set_result(0)
            self.assertIsNone(kernels.compile_ahead(), "a warm start: Triton's cache holds its compiles")
            kernels._finishing.append(build)   # a start that builds a kernel
            self.assertIsNone(kernels.compile_ahead(), "nothing recorded")
            # the package carries an earlier record: the first load compiles its specializations ahead
            (package / kernels.CARRIED).write_text(json.dumps({"capability": "12.0", "triton": earlier}),
                                                   encoding="utf-8")
            kernels.use_model(model, package)
            started = kernels.compile_ahead()
            self.assertTrue(until(lambda: rows.loaded))
            self.assertEqual(started.finish(), {"compiled": 1, "failed": 0, "dropped": 1})
            # the load records its own compiles, then the package's whose kernel it has
            kernels.current().kernels["paged-kv-attention"] = {"source": "built"}
            kernels.record_kernels(triton=made)
            recorded = kernels._kernels_record()["triton"]
            self.assertEqual([(e["kernel"], json.loads(e["data"])["key"]) for e in recorded],
                             [("paged_kv_attention._kernels:_sparse_kernel", "a1"),
                              ("row_ops._triton:scaled_add_kernel", "r1")])
            kernels.use_model(model, package)   # the next load: its own record
            started = kernels.compile_ahead()
            self.assertTrue(until(lambda: attention.loaded and len(rows.loaded) == 2))
            self.assertEqual(started.finish()["compiled"], 2)
        # the record is written with sorted keys: a kernel's arguments keep their order (x before n)
        self.assertEqual([list(d["signature"]) for d in attention.loaded + rows.loaded], [["x", "n"]] * 3)


if __name__ == "__main__":
    unittest.main()
