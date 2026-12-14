"""crit_kernels.build.built and crit_plugins.kernels.prebuild: a kernel's build is known built without building it, and
an engine's kernels not yet built are built at once, apart, before the plugins ask for them."""
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))
sys.path.insert(0, str(ROOT / "kernels"))
sys.path.insert(0, str(ROOT / "cli"))   # crit_kernels reads its records through crit.records

KERNEL = "sparse-indexer"   # a Triton kernel: its build stages the package, nothing compiles


class BuiltTests(unittest.TestCase):
    def test_a_build_is_known_built_once_built_and_not_before(self):
        from crit_kernels import build
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": folder, "CRIT_BUILD_CAPABILITY": "12.0"}):
            self.assertFalse(build.built(KERNEL))
            out, _, _ = build.build(KERNEL)
            self.assertTrue((out / "complete").exists())
            self.assertTrue(build.built(KERNEL))
            self.assertEqual(build.device_arch(), ("120a", "12.0"))
            # the capability the shipped tables are picked by: a build apart picks the table the device would
            self.assertEqual(build.device_capability(), "12.0")


class PrebuildTests(unittest.TestCase):
    def test_kernels_not_built_are_built_apart_and_load_kernel_waits_for_them(self):
        from crit_kernels import build
        from crit_plugins import kernels
        self.addCleanup(kernels.forget)
        started = []

        def apart(name, data, env, model=None, nice=0):
            started.append((name, env["CRIT_BUILD_CAPABILITY"], env["CUDA_VISIBLE_DEVICES"],
                            env["CRIT_KERNEL_TUNING"]))
            build.build(name, tuning=data)
            return 0
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": folder, "CRIT_BUILD_CAPABILITY": "12.0"}), \
                mock.patch.object(kernels, "_build_apart", apart):
            self.assertEqual(kernels.prebuild([KERNEL, KERNEL]), 1)
            kernels._building[(KERNEL, "None")].result()
            self.assertEqual(started, [(KERNEL, "12.0", "", "")], "no tuning folder: the alias targets' defaults")
            self.assertTrue(build.built(KERNEL))
            self.assertEqual(kernels.prebuild([KERNEL]), 0, "built already, or its build still known")
            kernels.forget()
            self.assertEqual(kernels.prebuild([KERNEL]), 0, "built: nothing to start")


    def test_a_load_waits_for_a_kernels_package_and_not_for_the_variants_compiled_after_it(self):
        import threading
        from crit_plugins import kernels
        self.addCleanup(kernels.forget)
        variant = {"B": 0, "D": 256}
        started, compiling = [], threading.Event()

        def apart(name, data, env, model=None, nice=0):
            started.append((name, (model or {}).get("variants"), nice))
            if (model or {}).get("variants"):   # the variants' compile: still going when the load takes the package
                compiling.wait(10)
            return 0
        with mock.patch.object(kernels, "_build_apart", apart), \
                mock.patch.object(kernels, "_model_args", lambda name=None, capability=None:
                                  {"variants": [variant]} if name else {}), \
                mock.patch("crit_kernels.build.built", return_value=False), \
                mock.patch("crit_kernels.build.device_arch", return_value=("120a", "12.0")):
            self.assertEqual(kernels.prebuild(["paged-kv-attention"], workers=1), 1)
            self.assertEqual(kernels._building[("paged-kv-attention", "None")].result(timeout=10), 0)
            import time
            for _ in range(100):
                if len(started) == 2:
                    break
                time.sleep(0.05)
            self.assertEqual(started, [("paged-kv-attention", None, 0), ("paged-kv-attention", [variant], 19)])
            compiling.set()

    def triton_after(self, idle):
        """prebuild() of three kernels whose last package (fused-norms) holds until released, two with recorded Triton
        specializations, _idle answering idle(); (started builds, release, release the compiles, entries)."""
        import threading
        from crit_plugins import kernels
        self.addCleanup(kernels.forget)
        entries = {"paged-kv-attention": [{"kernel": "paged_kv_attention._kernels:k", "data": "{}"}],
                   "row-ops": [{"kernel": "row_ops._triton:k", "data": "{}"}]}
        started, slow, compiling = [], threading.Event(), threading.Event()
        self.addCleanup(slow.set)
        self.addCleanup(compiling.set)

        def apart(name, data, env, model=None, nice=0, triton=()):
            started.append((name, nice, triton))
            if name == "fused-norms" and not triton:
                slow.wait(10)
            if triton:
                compiling.wait(10)
            return 0
        for patch in (mock.patch.object(kernels, "_build_apart", apart),
                      mock.patch.object(kernels, "_idle", lambda seconds=1.0: idle()),
                      mock.patch.object(kernels, "_triton_of", lambda name, capability: entries.get(name, [])),
                      mock.patch("crit_kernels.build.built", return_value=False),
                      mock.patch("crit_kernels.build.device_arch", return_value=("120a", "12.0"))):
            patch.start()
            self.addCleanup(patch.stop)
        self.assertEqual(kernels.prebuild(["paged-kv-attention", "row-ops", "fused-norms"], workers=3), 3)
        return started, slow, compiling, entries

    def compiled(self, started, count):
        import time
        for _ in range(200):
            if len([s for s in started if s[2]]) >= count:
                break
            time.sleep(0.02)
        return sorted((n, nice, t) for n, nice, t in started if t)

    def test_the_triton_specializations_compile_apart_once_the_cores_are_idle(self):
        # Each kernel's recorded Triton specializations compile in a process of its own at the lowest priority once
        # every build has begun and the cores are idle, here while a package still builds; compile_ahead waits for
        # them.
        import threading
        import time
        from crit_plugins import kernels
        quiet = threading.Event()
        started, slow, compiling, entries = self.triton_after(lambda: 0.6 if quiet.is_set() else 0.1)
        time.sleep(0.3)
        self.assertEqual(self.compiled(started, 0), [], "not while the builds fill the cores")
        quiet.set()
        self.assertEqual(self.compiled(started, 2), [("paged-kv-attention", 19, entries["paged-kv-attention"]),
                                                     ("row-ops", 19, entries["row-ops"])])
        self.assertFalse(kernels._building[("fused-norms", "None")].done(), "a package still building")
        self.assertFalse(kernels._finishing[-1].done(), "compile_ahead waits for them")
        compiling.set()
        self.assertEqual(kernels._finishing[-1].result(timeout=10), 0)

    def test_where_the_cores_cannot_be_read_they_compile_once_every_package_is_built(self):
        import time
        from crit_plugins import kernels
        started, slow, compiling, entries = self.triton_after(lambda: None)
        time.sleep(0.3)
        self.assertEqual(self.compiled(started, 0), [])
        slow.set()
        self.assertEqual(len(self.compiled(started, 2)), 2)
        compiling.set()
        self.assertEqual(kernels._finishing[-1].result(timeout=10), 0)

    def test_the_cores_idle_share_is_read_where_the_os_says_it(self):
        from crit_plugins import kernels
        share = kernels._idle(0.05)
        if os.path.exists("/proc/stat"):
            self.assertTrue(0.0 <= share <= 1.0)
        else:
            self.assertIsNone(share)


@unittest.skipUnless(os.name == "posix", "make's jobserver is a FIFO: POSIX only")
class JobserverTests(unittest.TestCase):
    def test_the_builds_share_one_pool_of_compiler_slots_that_goes_when_they_are_done(self):
        from crit_kernels import build
        from crit_plugins import kernels
        if kernels._ninja_folder() is None:
            self.skipTest("no ninja that joins a jobserver (1.13 or later) here")
        self.addCleanup(kernels.forget)
        seen = []

        def apart(name, data, env, model=None, nice=0):
            seen.append(dict(env))
            return 0
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": folder, "CRIT_BUILD_CAPABILITY": "12.0"}), \
                mock.patch.dict(os.environ, {"MAKEFLAGS": ""}), mock.patch.object(kernels, "_build_apart", apart), \
                mock.patch.object(os, "cpu_count", lambda: 8):
            os.environ.pop("MAX_JOBS", None)
            self.assertEqual(kernels.prebuild([KERNEL, "row-ops"]), 2)
            for future in list(kernels._building.values()):
                future.result()
            self.assertEqual(len(seen), 2)
            env = seen[0]
            self.assertNotIn("MAX_JOBS", env, "a ninja given -j does not join the jobserver")
            self.assertEqual(env["CRIT_KERNEL_SPLIT"], "1", "the slots are files, not nvcc's threads")
            auth = env["MAKEFLAGS"].split("--jobserver-auth=fifo:")[1]
            self.assertEqual(Path(auth).parent, build.cache_root() / ".jobserver")
            self.assertTrue(env["PATH"].startswith(str(kernels._ninja_folder())))
            # 8 cores, both builds at a time (up to half the cores, each running one compile of its own): 6 slots
            self.assertEqual(env["MAKEFLAGS"].split()[0], "-j7")
            import time
            for _ in range(100):   # the FIFO goes with the last build's callback
                if not Path(auth).exists():
                    break
                time.sleep(0.05)
            self.assertFalse(Path(auth).exists())

    def test_a_jobserver_holds_its_slots_until_closed(self):
        from crit_plugins import kernels
        if kernels._ninja_folder() is None:
            self.skipTest("no ninja that joins a jobserver (1.13 or later) here")
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": folder, "MAKEFLAGS": ""}):
            env, close = kernels._jobserver(3)
            path = env["MAKEFLAGS"].split("--jobserver-auth=fifo:")[1]
            reader = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                self.assertEqual(os.read(reader, 16), b"+++")
            finally:
                os.close(reader)
            close()
            self.assertFalse(Path(path).exists())
            given = " -j4 --jobserver-auth=fifo:/somewhere"
            with mock.patch.dict(os.environ, {"MAKEFLAGS": given}):
                env, close = kernels._jobserver(3)
                self.assertEqual(env, {"MAKEFLAGS": given}, "a make above shares its own slots")
                close()


class CompiledTests(unittest.TestCase):
    """A package's compiled kernels (kernels.COMPILED): written from what a load used, read at the next first start."""

    def package(self, folder, triton="3.8.0", capability="12.0"):
        import json
        compiled = Path(folder) / "engine" / "compiled"
        (compiled / "kernels" / "row-ops-ab12").mkdir(parents=True)
        (compiled / "triton" / "HASH1").mkdir(parents=True)
        (compiled / "triton" / "HASH1" / "k.cubin").write_bytes(b"x")
        (compiled / "compiled.json").write_text(json.dumps({"triton": triton, "capability": capability}))
        return compiled

    def test_a_package_with_compiled_kernels_has_its_builds_copied_and_its_compiles_seeded(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_model, None)
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": folder}):
            compiled = self.package(folder)
            seeded = []
            fake = types.ModuleType("triton")
            fake.__version__ = "3.8.0"
            fake.knobs = types.SimpleNamespace(cache=types.SimpleNamespace(dir=str(Path(folder) / "triton-cache")))
            with mock.patch.dict(sys.modules, {"triton": fake}), \
                    mock.patch("crit_kernels.build.device_arch", return_value=("120a", "12.0")), \
                    mock.patch("crit_plugins.ahead.seed", side_effect=lambda *a: seeded.append(a) or ["HASH1"]):
                kernels.use_model(Path(folder) / "model", Path(folder) / "engine")
                self.assertEqual(os.environ[kernels.CARRIED_BUILDS], str(compiled / "kernels"))
                self.assertEqual(seeded, [(compiled / "triton", str(Path(folder) / "triton-cache"))])
                self.assertEqual(kernels.carried()["triton"], {"HASH1"})
                seeded.clear()
                fake.__version__ = "3.9.0"
                kernels.use_model(Path(folder) / "model", Path(folder) / "engine")
                self.assertEqual(seeded, [], "another Triton's compiles are not this one's")
            kernels.use_model(Path(folder) / "model", Path(folder) / "another engine")
            self.assertNotIn(kernels.CARRIED_BUILDS, os.environ, "a package without compiled kernels")

    def test_a_load_writes_the_builds_and_compiles_it_used(self):
        import json
        from crit_plugins import kernels
        with tempfile.TemporaryDirectory() as folder:
            build = Path(folder) / "cache" / "row-ops-ab12"
            (build / "__pycache__").mkdir(parents=True)
            (build / "complete").write_text("{}")
            (build / "__pycache__" / "x.pyc").write_bytes(b"x")
            entry = Path(folder) / "triton" / "HASH1"
            entry.mkdir(parents=True)
            (entry / "k.cubin").write_bytes(b"x")
            out = Path(folder) / "engine" / "compiled"
            (out / "old").mkdir(parents=True)
            with mock.patch("crit_kernels.build.given", return_value=[build]), \
                    mock.patch("crit_kernels.build.device_arch", return_value=("120a", "12.0")), \
                    mock.patch("crit_plugins.ahead.compiled", return_value=[entry]), \
                    mock.patch("torch.cuda.get_device_name", return_value="a GPU"):
                made = kernels.carry_compiled(out)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["compiled.json", "kernels", "triton"],
                             "the folder replaced")
            self.assertTrue((out / "kernels" / "row-ops-ab12" / "complete").is_file())
            self.assertFalse((out / "kernels" / "row-ops-ab12" / "__pycache__").exists())
            self.assertTrue((out / "triton" / "HASH1" / "k.cubin").is_file())
            self.assertEqual(json.loads((out / "compiled.json").read_text()), made)
            self.assertEqual((made["capability"], made["kernels"], made["triton_entries"]), ("12.0", ["row-ops-ab12"], 1))
            self.assertEqual(sorted(p.name for p in out.parent.iterdir()), ["compiled"], "no scratch folder left")


class ShapesRecordTests(unittest.TestCase):
    def test_a_load_records_its_matrices_and_the_next_builds_take_them(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_model, None)
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": folder}):
            kernels.use_model(Path(folder) / "model", Path(folder) / "engine")
            self.assertEqual(kernels._model_args(), {}, "a first load: the whole tables")
            loaded = [{"N": 64, "K": 2048, "format": "fp8"}, {"N": 2048, "K": 512, "format": "nvfp4"}]
            kernels.record_shapes(loaded + loaded[:1])
            kernels.use_model(Path(folder) / "model", Path(folder) / "engine")
            args = kernels._model_args()
            self.assertEqual(args["model"], str(Path(folder) / "model"))
            import json
            self.assertEqual(sorted(json.loads(Path(args["matrices"]).read_text()), key=str), sorted(loaded, key=str))
            from crit_kernels.model import loaded_matrices
            self.assertEqual(len(loaded_matrices(args["matrices"])), 2)
            kernels.use_model(Path(folder) / "model", Path(folder) / "another engine")
            self.assertEqual(kernels._model_args(), {}, "another engine of the model records its own")


class KernelRecordTests(unittest.TestCase):
    def test_a_load_records_its_kernels_order_and_cuda_variants_and_the_next_start_builds_by_them(self):
        import json
        import types
        from crit_plugins import kernels
        self.addCleanup(kernels.forget)
        self.addCleanup(kernels.use_model, None)
        one = {"B": 0, "D": 128, "SMEM": 101376}
        two = {"B": 1, "D": 64, "SMEM": 101376}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": folder}):
            kernels.use_model(Path(folder) / "model", Path(folder) / "engine")
            self.assertNotIn("variants", kernels._model_args("paged-kv-attention"), "nothing recorded yet")
            package = types.ModuleType("fake_attention")
            library = types.ModuleType("fake_attention._crit_cuda")
            library.used = lambda: [dict(one)]
            with mock.patch.dict(sys.modules, {"fake_attention": package, "fake_attention._crit_cuda": library}):
                kernels._modules[("paged-kv-attention", "None")] = package
                kernels._modules[("row-ops", "None")] = None   # a fallback: nothing to record
                kernels.current().kernels["row-ops"] = {"source": "fallback"}   # asked for first
                kernels.current().kernels["paged-kv-attention"] = {"source": "built"}
                names, model = kernels.record_kernels()
                self.assertEqual(kernels._model_args("paged-kv-attention")["variants"], [one])
                self.assertEqual(kernels._asked_order(), ["row-ops", "paged-kv-attention"])
                # a later call outside the load (the engine's close), with a variant first used while serving: the
                # record keeps both
                library.used = lambda: [dict(one), dict(two)]
                kernels.use_model(None)
                kernels.record_kernels(names, model)
            kernels.use_model(Path(folder) / "model", Path(folder) / "engine")
            recorded = kernels._model_args("paged-kv-attention")["variants"]
            self.assertEqual(sorted(json.dumps(v, sort_keys=True) for v in recorded),
                             sorted(json.dumps(v, sort_keys=True) for v in (one, two)))
            self.assertNotIn("variants", kernels._model_args("row-ops"))
            # the next start builds them in that order, and not the kernels the record lacks (a load that asks for
            # one builds it then: load_kernel)
            started = []
            kernels._modules.clear()   # another process: nothing loaded yet
            with mock.patch.object(kernels, "_build_apart", lambda name, *args: started.append((name, args[-1])) or 0), \
                    mock.patch("crit_kernels.build.built", return_value=False), \
                    mock.patch("crit_kernels.build.device_arch", return_value=("120a", "12.0")):
                kernels.prebuild(["token-sampling", "paged-kv-attention", "mma-rows", "row-ops"], workers=1)
                for future in list(kernels._building.values()):
                    future.result()
                import time
                for _ in range(100):   # its variants compile once its package is built
                    if len(started) == 3:
                        break
                    time.sleep(0.05)
            # each later one a few steps below in priority, so the cores go to the one a plugin waits for first; the
            # variants at the lowest
            self.assertEqual(started, [("row-ops", 0), ("paged-kv-attention", 3), ("paged-kv-attention", 19)])
            self.assertNotIn(("mma-rows", "None"), kernels._building)

    def test_a_load_records_the_weight_formats_its_kernels_ran_and_the_next_start_builds_those(self):
        import json
        import types
        from crit_plugins import kernels
        self.addCleanup(kernels.forget)
        self.addCleanup(kernels.use_model, None)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": folder, kernels.FORMATS_VARIABLE: "{}"}):
            kernels.use_model(Path(folder) / "model", Path(folder) / "engine")
            self.assertNotIn(kernels.FORMATS_VARIABLE, os.environ, "nothing recorded: every format")
            gemv = types.SimpleNamespace(__name__="fake_gemv._crit_formats", KERNEL="decode-gemv", used=lambda: ["nvfp4"])
            idle = types.SimpleNamespace(__name__="fake_mma._crit_formats", KERNEL="mma-rows", used=lambda: [])
            with mock.patch.dict(sys.modules, {gemv.__name__: gemv, idle.__name__: idle}):
                kernels.current().kernels["decode-gemv"] = {"source": "built"}
                names, model = kernels.record_kernels()
                gemv.used = lambda: ["bf16", "nvfp4"]   # one first called while serving: recorded at the close
                kernels.use_model(None)
                self.assertNotIn(kernels.FORMATS_VARIABLE, os.environ)
                kernels.record_kernels(names, model)
            kernels.use_model(Path(folder) / "model", Path(folder) / "engine")
            # mma-rows was loaded and called with none: its build compiles no format's code
            self.assertEqual(json.loads(os.environ[kernels.FORMATS_VARIABLE]),
                             {"decode-gemv": ["bf16", "nvfp4"], "mma-rows": []})
            carried = Path(folder) / "carried.json"
            kernels.record_shapes([{"N": 512, "K": 2048, "format": "nvfp4"}])   # carry() needs the load's matrices
            self.assertEqual(kernels.carry(carried, capability="12.0"), carried)
            self.assertEqual(json.loads(carried.read_text(encoding="utf-8"))["formats"],
                             {"decode-gemv": ["bf16", "nvfp4"], "mma-rows": []})
            # a first start of a package that carries them builds those
            package = Path(folder) / "package"
            package.mkdir()
            (package / kernels.CARRIED).write_text(carried.read_text(encoding="utf-8"), encoding="utf-8")
            kernels.use_model(Path(folder) / "other-model", package)
            self.assertEqual(json.loads(os.environ[kernels.FORMATS_VARIABLE]),
                             {"decode-gemv": ["bf16", "nvfp4"], "mma-rows": []})

    def test_a_build_compiles_variants_side_by_side_without_a_device(self):
        from crit_kernels import build
        kernel = "paged-kv-attention"   # a mixed kernel: Triton modules beside CUDA sources compiled a variant a time
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": folder, "CRIT_BUILD_CAPABILITY": "12.0"}):
            out, package, _ = build.build(kernel)
            module = build._cuda_module(out, package)
            config = module.CONFIG
            variant = {k: v[0] for k, v in config["variant"].items()}
            first = dict(variant, **{k: 1024 for k in config["device"]})
            field = next(k for k, values in config["variant"].items() if len(values) > 1)
            second = dict(first, **{field: config["variant"][field][1]})
            self.assertFalse(build.built(kernel, variants=[first, second]))
            import threading
            lock, seen = threading.Lock(), []
            barrier = threading.Barrier(2, timeout=10)

            def compile_variant(v, archs=None):   # two compiles that must overlap to pass the barrier
                with lock:
                    seen.append(v)
                barrier.wait()
                module.path(v).parent.mkdir(parents=True, exist_ok=True)
                module.path(v).write_bytes(b"")
                return module.path(v)
            with mock.patch.object(module, "compile_variant", compile_variant), \
                    mock.patch.object(module, "device_fields", side_effect=AssertionError("no device is asked")):
                build.build(kernel, variants=[first, second])
            self.assertEqual(sorted(map(str, seen)), sorted(map(str, (first, second))))
            self.assertTrue(build.built(kernel, variants=[first, second]))

    @unittest.skipUnless(os.name == "posix", "the lock is flock's: POSIX only")
    def test_a_variant_another_process_is_compiling_is_waited_for_not_compiled_again(self):
        import fcntl
        import threading
        from crit_kernels import build
        kernel = "paged-kv-attention"
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": folder, "CRIT_BUILD_CAPABILITY": "12.0"}):
            out, package, _ = build.build(kernel)
            module = build._cuda_module(out, package)
            config = module.CONFIG
            variant = dict({k: v[0] for k, v in config["variant"].items()}, **{k: 1024 for k in config["device"]})
            library = module.path(variant)
            library.parent.mkdir(parents=True, exist_ok=True)
            other = os.open(str(library.with_name(library.name + ".lock")), os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(other, fcntl.LOCK_EX)   # another process's compile of it
            found = []
            with mock.patch.object(module, "_compile_variant", side_effect=AssertionError("compiled twice")):
                asking = threading.Thread(target=lambda: found.append(module.compile_variant(variant)))
                asking.start()
                asking.join(0.3)
                self.assertTrue(asking.is_alive(), "waits for the other compile")
                library.write_bytes(b"")
                os.close(other)
                asking.join(10)
            self.assertEqual(found, [library])


class CarriedRecordTests(unittest.TestCase):
    def test_a_first_start_builds_for_the_record_its_package_carries(self):
        import contextlib
        import io
        import json
        from crit_plugins import kernels
        self.addCleanup(kernels.use_model, None)
        matrices = [{"N": 512, "K": 2048, "format": "nvfp4"}, {"N": 2048, "K": 512, "format": "bf16"}]
        variant = {"B": 0, "D": 128, "SMEM": 101376}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": folder}):
            model, package = Path(folder) / "model", Path(folder) / "package"
            package.mkdir()
            kernels.use_model(model, package)
            self.assertEqual(kernels._model_args("paged-kv-attention", "12.0"), {}, "no record anywhere")
            carried = package / kernels.CARRIED
            # as carry() writes it: keys sorted (a matrix's K before its N)
            carried.write_text(json.dumps({"capability": "12.0", "matrices": matrices[::-1],
                                           "order": ["paged-kv-attention"],
                                           "variants": {"paged-kv-attention": [variant]}}, sort_keys=True),
                               encoding="utf-8")
            kernels.use_model(model, package)
            self.assertEqual(kernels._model_args(), {"model": str(model), "matrices": str(carried)})
            self.assertEqual(kernels._model_args("paged-kv-attention", "12.0")["variants"], [variant])
            self.assertNotIn("variants", kernels._model_args("paged-kv-attention", "8.9"), "another GPU's fields")
            self.assertEqual(kernels._asked_order(), ["paged-kv-attention"])
            said = io.StringIO()
            with contextlib.redirect_stderr(said):
                kernels.record_shapes(matrices)   # the carried matrices: built for them, nothing to say
            self.assertEqual(said.getvalue(), "")
            kernels.use_model(model, package)   # the next start: its own record
            self.assertEqual(kernels._model_args()["matrices"], str(kernels._shapes_record(model, package)))
            with contextlib.redirect_stderr(said):
                kernels.record_shapes(matrices[:1])
            self.assertIn("not built for", said.getvalue())
            # carry writes the engine's records into a package
            other = Path(folder) / "other.json"
            self.assertEqual(kernels.carry(other, capability="12.0"), other)
            written = json.loads(other.read_text(encoding="utf-8"))
            self.assertEqual(written["matrices"], matrices[:1])
            self.assertEqual((written["capability"], written["order"], written["variants"]), ("12.0", [], {}))


if __name__ == "__main__":
    unittest.main()
