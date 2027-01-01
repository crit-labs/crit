"""expert-offload's host form against the reference, and its decision tree on given sizes, rates and quotas."""
from pathlib import Path
import sys

from crit_plugins.testing import PluginTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offload_code  # noqa: E402

USE = {"expert_source": "expert-tensors"}
offload = offload_code.module("offload")
decide = offload_code.module("decide")
file_store = offload_code.module("file_store")
store_files = offload_code.module("store_files")
GB = 10 ** 9


class ExpertOffloadTests(PluginTestCase):
    def test_it_has_the_experts_interface(self):
        self.assertImplements(self.assemble(USE))

    def test_its_host_form_is_the_reference(self):
        self.assertMatchesReference(USE, {}, atol=0.0, rtol=0.0)

    def test_prompt_arithmetic_auto_follows_the_level_the_engine_asks_of_its_prompt_rows(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)
        for asked, arithmetic in ((None, "declared"), ("repeatable", "tensor"), ("row-exact", "tensor"),
                                  ("exact", "declared"), ("declared", "declared")):
            kernels.use_exactness(asked and {"decode": "row-exact", "prompt": asked})
            experts = self.assemble(USE)["experts"]
            self.assertEqual(experts._asked_arithmetic(), arithmetic, asked)
            # before open() its rows are the host form's, a token at a time
            self.assertEqual(experts.exactness(), {"decode": "row-exact", "prompt": "exact"})
        kernels.use_exactness("exact")   # an option set to one arithmetic is that arithmetic, whatever is asked
        self.assertEqual(self.assemble(USE, {"prompt_arithmetic": "tensor"})["experts"]._asked_arithmetic(), "tensor")
        self.assertEqual(self.assemble(USE, {"prompt_arithmetic": "fp4-row"})["experts"]._asked_arithmetic(), "tensor")

    def test_weight_only_prompt_rows_take_4_bit_activations_only_where_the_option_names_them(self):
        # NVFP4 experts without input scales: no calibration fitted 4-bit activations to them, so quality mode speed
        # keeps their prompts on 16-bit ones, and prompt_arithmetic fp4-row is the engine's own choice
        from types import SimpleNamespace
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        kernels.use_quality_mode("speed")
        kernels.use_exactness({"decode": "row-exact", "prompt": "row-exact"})
        cores = SimpleNamespace(fp4_available=lambda device=None: True)
        for option, arithmetic, level in (("auto", "tensor", "exact"), ("tensor", "tensor", "exact"),
                                          ("fp4-row", "fp4-row", "row-exact")):
            experts = self.assemble(USE, {"prompt_arithmetic": option})["experts"]
            experts.kernel, experts.shape, experts.a4, experts.misses = cores, (2, 4, "nvfp4", 256, 128), False, "link"
            self.assertEqual(experts._tensor(0, True), arithmetic, option)
            self.assertEqual(experts._tensor(0), "tensor", option)          # decode rows keep 16 bits
            self.assertEqual(experts.exactness()["prompt"], level, option)
            experts.a4 = True                                               # calibrated experts take their own cores
            self.assertEqual(experts._tensor(0, True), "fp4", option)

    def test_the_tier_follows_the_memory_each_holds(self):
        tier = decide.choose_tier
        self.assertEqual(tier(20 * GB, 32 * GB, 6 * GB, 90 * GB, GB, 2 * GB), "device")
        self.assertEqual(tier(68 * GB, 32 * GB, 6 * GB, 90 * GB, GB, 2 * GB), "ram")
        self.assertEqual(tier(68 * GB, 32 * GB, 6 * GB, 60 * GB, GB, 2 * GB), "disk")
        self.assertEqual(tier(20 * GB, None, 0, 90 * GB, GB, 2 * GB), "ram")      # no device memory to read
        self.assertEqual(tier(20 * GB, 32 * GB, 6 * GB, 90 * GB, GB, 2 * GB, "disk"), "disk")

    def test_the_store_is_keyed_by_the_code_that_packs_it_not_by_every_plugin(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            plugins = Path(temp) / "plugins"

            def plugin(folder, name, sources=None, code="x = 1\n"):
                folder = plugins / folder
                (folder / "code").mkdir(parents=True)
                (folder / "plugin.json").write_text(json.dumps({"id": name, "sources": sources or {}}), "utf-8")
                (folder / "code" / "main.py").write_text(code, encoding="utf-8")
                (folder / "tests").mkdir()
                (folder / "tests" / "test_it.py").write_text("# a test\n", encoding="utf-8")
            plugin("toy-model", "toy-model")
            plugin("toy-experts", "toy-experts", {"offload": "code", "cache": "../toy-cache/code"})
            plugin("toy-cache", "toy-cache")
            plugin("base/toy-source", "toy-source")
            plugin("toy-sampler", "toy-sampler")
            use = {"plugins": {"use": {"model": "toy-model", "experts": "toy-experts",
                                       "expert_source": "toy-source", "sampler": "toy-sampler"}}}
            folders = store_files.packing_folders(plugins, use)
            self.assertEqual([f.relative_to(plugins.resolve()).as_posix() for f in folders],
                             ["toy-model", "base/toy-source", "toy-experts", "toy-experts/code", "toy-cache/code"])
            context = type("Context", (), {"package": temp, "configuration": use})()
            experts = offload.ExpertOffload.__new__(offload.ExpertOffload)
            experts.context = context
            before = store_files.code_digest(experts.context)
            (plugins / "toy-sampler" / "code" / "main.py").write_text("x = 2\n", encoding="utf-8")
            (plugins / "toy-experts" / "tests" / "test_it.py").write_text("# changed\n", encoding="utf-8")
            self.assertEqual(store_files.code_digest(experts.context), before)    # another slot's plugin, a test: the same store
            (plugins / "toy-cache" / "code" / "main.py").write_text("x = 3\n", encoding="utf-8")
            self.assertNotEqual(store_files.code_digest(experts.context), before)  # code the experts plugin packs with: another store
            # a selection that does not name the three: every plugin's code, as before
            self.assertIsNone(store_files.packing_folders(plugins, {"plugins": {"use": {"model": "toy-model"}}}))

    def test_closing_the_engine_writes_the_recorded_routes_to_trace_path(self):
        # A serve stopped after a corpus, its telemetry never read, still leaves the trace crit plugins offload
        # --trace replays.
        import json
        import tempfile

        class Cache:
            def routes(self):
                return [(1, [3, 5])]

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp) / "routes.json"
            experts = offload.ExpertOffload.__new__(offload.ExpertOffload)
            experts.settings, experts.options = {}, {"trace_path": str(trace), "profile_save": ""}
            experts.cache, experts.store, experts.dispatch, experts._scratch = Cache(), None, None, None
            experts.memory, experts.part = None, None
            experts._elastic = lambda: False
            experts.save_profile = lambda: None
            experts.close()
            self.assertEqual(json.loads(trace.read_text(encoding="utf-8")), [[1, [3, 5]]])

    def test_the_cache_takes_every_byte_past_the_margin(self):
        self.assertEqual(decide.cache_slots(24 * GB + 1000, 2 * GB, 2780176), (22 * GB + 1000) // 2780176 - 1)
        self.assertEqual(decide.cache_slots(GB, 2 * GB, 2780176), 0)

    def test_misses_go_to_the_cpu_only_where_it_computes_them(self):
        choose = decide.choose_misses
        self.assertEqual(choose("nvfp4", True), "cpu")
        self.assertEqual(choose("nvfp4", False), "link")          # no native tier or join here
        self.assertEqual(choose("fp8:block", True), "link")       # not a CPU tier format
        self.assertEqual(choose("int4", True, "cpu"), "cpu")
        self.assertEqual(choose("int4", True, "link"), "link")
        # auto with both timed at load: the CPU tier where it takes under CPU_WINS of the link's time a missed expert
        self.assertEqual(choose("nvfp4", True, "auto", {"cpu": 110.0, "link": 105.0}), "link")
        self.assertEqual(choose("nvfp4", True, "auto", {"cpu": 60.0, "link": 105.0}), "cpu")
        self.assertEqual(choose("nvfp4", True, "cpu", {"cpu": 110.0, "link": 105.0}), "cpu")     # pinned
        self.assertEqual(choose("nvfp4", False, "auto", {"cpu": 60.0, "link": 105.0}), "link")   # no tier here

    def test_the_disk_tiers_store_keeps_each_expert_once_and_reads_the_file_at_a_depth(self):
        import tempfile
        import torch
        layers, experts, size = 2, 10, 5000                           # bundles that end off a block of the file
        g = torch.Generator().manual_seed(2)
        bundles = torch.randint(0, 256, (layers * experts, size), dtype=torch.uint8, generator=g)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for host_slots in (4, 0):
                with self.subTest(host_slots=host_slots):
                    store = file_store.FileStore({"bundle_bytes": size}, layers, experts, Path(folder) / f"e{host_slots}.bin",
                                              host_bytes=host_slots * size + 17)
                    self.addCleanup(store.close)
                    for key in range(layers * experts):
                        store.put(key // experts, key % experts, bundles[key])
                    self.assertEqual((store.slots, store.retains, store.mapped), (host_slots, host_slots > 0, False))
                    into = torch.empty(6, size, dtype=torch.uint8)
                    keys = [0, 7, 19, 3, 11, 12]
                    store.read(keys, into)                             # six reads of the file, at once
                    self.assertTrue(torch.equal(into, bundles[keys]))
                    seen = store.stats()
                    self.assertEqual((seen["file_reads"], seen["host_hits"]), (6, 0))
                    self.assertEqual((seen["reads"]["reads"], seen["reads"]["depth"]), (6, 8))
                    if not host_slots:
                        self.assertFalse(seen["reads"]["direct"])      # the page cache is the host copy
                        store.retain([0], bundles[[0]])                # nothing to keep them in
                        self.assertEqual(store.stats()["host_held"], 0)
                        store.close()
                        continue
                    # The device cache evicts five: four fit, the one kept longest leaves for the fifth.
                    store.retain([0, 7, 19, 3, 11], bundles[[0, 7, 19, 3, 11]])
                    seen = store.stats()
                    self.assertEqual((seen["retained"], seen["dropped"], seen["host_held"]), (5, 1, 4))
                    two = torch.empty(2, size, dtype=torch.uint8)
                    store.read([7, 0], two)                            # 7 from the host tier, 0 from the file again
                    self.assertTrue(torch.equal(two, bundles[[7, 0]]))
                    seen = store.stats()
                    self.assertEqual((seen["host_hits"], seen["file_reads"], seen["host_held"]), (1, 7, 3))
                    store.read([19], two[:1], keep=True)               # a prompt's ring slot: the host copy stays
                    self.assertTrue(torch.equal(two[0], bundles[19]))
                    self.assertEqual(store.stats()["host_held"], 3)
                    store.retain([19], bundles[[19]])                  # held already
                    self.assertEqual(store.stats()["retained"], 5)
                    store.put(0, 5, bundles[9])                        # a load after reads: the readers open again
                    store.read([5], two[:1])
                    self.assertTrue(torch.equal(two[0], bundles[9]))
                    store.close()

    def test_the_disk_tiers_file_is_kept_whole_and_reopened_without_loads(self):
        import tempfile
        import torch
        rows = torch.arange(6 * 5000).remainder(251).to(torch.uint8).view(6, 5000)

        def opened(folder, identity="checkpoint"):
            store = file_store.FileStore({"bundle_bytes": 5000}, 2, 3, Path(folder) / "experts.bin", identity=identity)
            self.addCleanup(store.close)
            return store
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            store = opened(folder)
            self.assertFalse(store.complete)
            with self.assertRaisesRegex(ValueError, "open as another"):
                opened(folder)
            for key in range(5):
                store.put(key // 3, key % 3, rows[key])
            into = torch.empty(1, 5000, dtype=torch.uint8)
            store.read([4], into)
            self.assertFalse(store.complete)                           # one expert is missing: no index
            self.assertIsNone(store.peek(0, 0))
            store.put(1, 2, rows[5])
            store.read([5], into)
            self.assertTrue(store.complete)
            store.close()
            again = opened(folder)
            self.assertTrue(again.complete)
            self.assertTrue(torch.equal(again.peek(1, 1), rows[4]))
            index = file_store.FileStore.index({"bundle_bytes": 5000}, 2, 3, "checkpoint")
            store_files.check_named(again.path, index, 6 * 8192)       # store_path: this store and no other
            with self.assertRaisesRegex(ValueError, "holds another store"):
                store_files.check_named(again.path, dict(index, identity="another"), 6 * 8192)
            with self.assertRaisesRegex(ValueError, "laid out for the tier disk.*on the tier ram .90 GB available"):
                store_files.check_named(again.path, {k: v for k, v in index.items() if k != "pitch"}, 6 * 5000,
                                        "90 GB available")
            again.put(0, 0, rows[1])                                   # its bytes change: it is not complete any more
            again.close()
            self.assertFalse(opened(folder).complete)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            store = opened(folder)
            for key in range(6):
                store.put(key // 3, key % 3, rows[key])
            store.read([0], into)
            store.close()
            other = opened(folder, "another checkpoint")
            self.assertFalse(other.complete)
            other.close()

    def test_the_diagnosis_names_the_hit_rate_and_the_next_lever(self):
        line = decide.diagnosis({"tier": "ram", "misses": "cpu", "expert_cache": {"reads": 1000, "hits": 620,
                                  "slots": 6000, "fills": 40}, "cpu_routes": {"routes": 300}})
        self.assertIn("hits 62.0%", line)
        self.assertIn("300 routes on the CPU", line)
        self.assertIn("next lever", line)
        self.assertNotIn("GiB", line)                              # no device shares given: none claimed
        shared = decide.diagnosis({"tier": "ram", "misses": "cpu", "expert_cache": {"reads": 1000, "hits": 900,
                                    "slots": 7000, "fills": 90}, "cpu_routes": {"routes": 100},
                                    "device": {"total": 32 << 30, "cache": 19 << 30, "model": 9 << 30,
                                               "free": 1 << 30, "bundle": 1 << 21,
                                               "holders": [["projections", 6 << 30], ["the-model", 3 << 29]],
                                               "tensors": [{"plugin": "the-model", "bytes": 3 << 29,
                                                            "shape": [250000, 3072], "dtype": "bfloat16"}]}})
        self.assertIn("of the device's 32.0 GiB the cache holds 19.0, the model's weights, pools and workspaces 9.0 "
                      "(projections 6.0, the-model 1.5), 1.0 are free (a GiB more for the cache is 512 slots)", shared)
        self.assertIn("its largest tensors: [250000][3072] bfloat16 1.5 of the-model", shared)   # a table, by shape
        self.assertNotIn("next lever", shared)                     # 90% hits: the shares say enough
        self.assertIn("device", decide.diagnosis({"tier": "device"}))


gguf_experts = offload_code.module("gguf_experts")


class GgufBundleTests(PluginTestCase):
    """GGUF experts' bundles: each layer's formats, the down rows at the layer's 64-byte boundary after its gate-up rows,
    the slot the bundle most layers need, a few wide layers (a sixteenth of the bytes at most) in pieces of a slot."""

    def test_the_slot_leaves_only_a_few_wide_layers_outside(self):
        self.assertEqual(gguf_experts.slot_bytes({0: 100, 1: 100, 2: 300}), 300)          # a third of the bytes: no
        self.assertEqual(gguf_experts.slot_bytes({i: 100 for i in range(31)} | {31: 150}), 100)
        self.assertEqual(gguf_experts.slot_bytes({i: 100 + i for i in range(20)}), 118)  # the widest outside
        formats = {i: ("IQ2_XXS", "Q2_0") for i in range(20)}
        formats[20] = ("IQ2_S", "Q2_0")
        found = gguf_experts.layout(formats, 256, 128)
        self.assertEqual((found["bundle_bytes"], found["sizes"][20]), (26112, 30208))
        self.assertEqual((found["pieces"], found["store_layers"]), ({20: [21]}, 22))
        import torch
        bundle = torch.arange(30208, dtype=torch.int64).to(torch.uint8)
        cut = gguf_experts.pieces(bundle, found, 20)
        self.assertEqual([(where, piece.numel()) for where, piece in cut], [(20, 26112), (21, 26112)])
        self.assertTrue(torch.equal(torch.cat([piece for _, piece in cut])[:30208], bundle))
        formats[20] = ("Q8_0", "Q8_0")   # a sixth of the bytes: every slot that layer's size
        self.assertEqual(gguf_experts.layout(formats, 256, 128)["pieces"], {})

    def test_a_gguf_experts_gate_is_the_tables_formula_clamped_ones_included(self):
        # On the device (GgufRoutes) and in the CPU tier (GgufCpuTier) a GGUF block's gate is the table's formula:
        # silu, gelu_tanh and clamped_silu with its caps (a clamped SwiGLU's experts written as GGUF); a capped tanh
        # gate no converter writes is refused.
        import torch
        from crit_plugins.primitives import gate_product
        found = gguf_experts.layout({0: ("Q8_0", "Q8_0")}, 64, 32)
        both = torch.randn(5, 64, generator=torch.Generator().manual_seed(0)) * 4
        for name, caps in (("silu", None), ("gelu_tanh", None), ("clamped_silu", (1.5, 2.0))):
            with self.subTest(activation=name):
                part = gguf_experts.GgufRoutes(None, found, activation=name, caps=caps)
                want = gate_product(name, both[:, :32], both[:, 32:], caps).to(torch.bfloat16)
                self.assertTrue(torch.equal(part._gate(both), want))
                gguf_experts.GgufCpuTier(found, 4, {}, activation=name, caps=caps)
        self.assertFalse(torch.equal(gguf_experts.GgufRoutes(None, found, "clamped_silu", (1.5, 2.0))._gate(both),
                                     gguf_experts.GgufRoutes(None, found)._gate(both)))
        for name, caps, said in (("softcapped_silu", (1.0, 1.0), "not 'softcapped_silu'"),
                                 ("clamped_silu", None, "positive caps")):
            with self.subTest(refused=name), self.assertRaisesRegex(ValueError, said):
                gguf_experts.GgufRoutes(None, found, activation=name, caps=caps)

    def test_only_routes_with_a_slot_read_it_on_the_device(self):
        # The gathered gemv reads any slot it is given: a route the CPU tier computes (slot -2) and one to no expert
        # (id -1) read slot 0, the others the slot the table names.
        import torch
        found = gguf_experts.layout({0: ("Q8_0", "Q8_0")}, 64, 32)
        read = []

        class Kernel:
            MAX_ROWS = 64

            @staticmethod
            def GgufMatrix(blocks, type_id, k):
                return blocks.shape[1]

            @staticmethod
            def gemv(x, rows, slot):
                read.append(slot.tolist())
                return torch.zeros(len(slot), rows, dtype=torch.bfloat16)
        part = gguf_experts.GgufRoutes(Kernel, found)
        store = torch.zeros(6, found["bundle_bytes"], dtype=torch.uint8)
        slots = torch.tensor([-1, 5, -2, 3], dtype=torch.int32)
        part.route_outputs(0, torch.zeros(1, 64), torch.tensor([[1, 2, 3, -1]]), store, slots)
        self.assertEqual(read, [[5, 0, 3, 0]] * 2)

    def test_the_layout_holds_every_layers_formats_in_bundles_of_one_size(self):
        found = gguf_experts.layout({0: ("IQ2_XXS", "Q2_0"), 1: ("IQ2_S", "IQ4_NL")}, 2560, 640)
        gate_up = {0: 2 * 640 * 660, 1: 2 * 640 * 820}            # 2560 values a row: 10 blocks of 66 / 82 bytes
        down = {0: 2560 * 180, 1: 2560 * 360}                      # 640 values a row: 10 Q2_0 / 20 IQ4_NL blocks
        self.assertEqual(found["offsets"], {k: -(-v // 64) * 64 for k, v in gate_up.items()})
        self.assertEqual(found["bundle_bytes"], max(found["offsets"][k] + -(-down[k] // 64) * 64 for k in down))
        self.assertEqual(found["formats"], {0: ["IQ2_XXS", "Q2_0"], 1: ["IQ2_S", "IQ4_NL"]})
        self.assertEqual(found["bundle_bytes"] % 16, 0)   # a bundle store's rows are whole 16-byte units

    def test_a_bundle_is_the_stored_rows_at_their_offsets(self):
        import torch
        found = gguf_experts.layout({0: ("Q8_0", "Q2_0"), 1: ("Q4_K", "Q8_0")}, 256, 128)
        g = torch.Generator().manual_seed(2)
        gate_up = torch.randint(0, 256, (256, 272), dtype=torch.uint8, generator=g)     # Q8_0: 8 blocks of 34
        down = torch.randint(0, 256, (256, 36), dtype=torch.uint8, generator=g)         # Q2_0: 2 blocks of 18
        bundle = gguf_experts.pack({"weight": gate_up, "type": "Q8_0"}, {"weight": down, "type": "Q2_0"}, found, 0)
        self.assertEqual(bundle.numel(), found["bundle_bytes"])
        self.assertTrue(torch.equal(bundle[:gate_up.numel()], gate_up.reshape(-1)))
        at = found["offsets"][0]
        self.assertTrue(torch.equal(bundle[at:at + down.numel()], down.reshape(-1)))
        with self.assertRaisesRegex(ValueError, "layer 1's experts are Q4_K / Q8_0"):
            gguf_experts.pack({"weight": gate_up, "type": "Q8_0"}, {"weight": down, "type": "Q2_0"}, found, 1)
        with self.assertRaisesRegex(ValueError, r"is \[256\]\[36\] bytes"):
            gguf_experts.pack({"weight": gate_up, "type": "Q8_0"}, {"weight": down[:, :20], "type": "Q2_0"}, found, 0)

    def test_a_store_folder_not_there_yet_is_made(self):
        import os
        import tempfile
        if os.name == "nt":
            self.skipTest("the ram tier's store is anonymous host memory through libc, which Windows does not have")
        with tempfile.TemporaryDirectory() as folder:
            store_dir = Path(folder) / "not" / "there"
            experts = self.assemble(USE, {"store_dir": str(store_dir), "tier": "ram"})["experts"]
            experts.begin(2, 4, "gguf", 256, 128, formats={0: ("Q8_0", "Q8_0"), 1: ("Q8_0", "Q8_0")}, device="cpu")
            self.assertEqual(Path(experts.store.path).parent, store_dir)
            experts.close()

    def test_the_tier_leaves_the_host_memory_the_models_tables_will_take(self):
        # A model whose lookup tables live off the device (host memory, or their files read in place) takes that host
        # memory after the experts' tier is chosen: begin() counts it, so the experts do not take it first.
        import os
        import sys
        import tempfile
        from unittest import mock
        if os.name == "nt":
            self.skipTest("the ram tier's store is anonymous host memory through libc, which Windows does not have")
        for tables, tier in ((0, "ram"), (8 << 20, "disk")):
            with tempfile.TemporaryDirectory() as folder:
                experts = self.assemble(USE, {"store_dir": folder, "ram_headroom_mib": 1})["experts"]
                code = sys.modules[type(experts).__module__]   # the plugin's own module, as the engine loads it
                with mock.patch.object(code, "host_available_bytes", return_value=8 << 20):
                    experts.begin(2, 4, "bf16", 256, 128, device="cpu", host_bytes=tables)
                self.assertEqual(experts.tier, tier, experts.reasons)   # 0.5 MB of experts, 1 MiB of headroom
                if tables:
                    self.assertIn("still to come for the model's tables", experts.reasons["tier"])
                experts.close()

    def test_begin_takes_every_layers_formats(self):
        experts = self.assemble(USE)["experts"]
        with self.assertRaisesRegex(ValueError, "formats of every layer 0 .. 1"):
            experts.begin(2, 4, "gguf", 256, 128, formats={0: ("Q8_0", "Q8_0")}, device="cpu")
        with self.assertRaisesRegex(ValueError, "formats are a GGUF checkpoint's"):
            self.assemble(USE)["experts"].begin(2, 4, "bf16", 256, 128, formats={}, device="cpu")


class MixedBundleTests(PluginTestCase):
    """Experts a checkpoint stores in several formats (format mixed): each layer's bundles in its own format's layout, a
    wider one in whole rows of the narrowest's."""
    FORMATS = {0: "nvfp4", 1: "nvfp4", 2: "mxfp8"}

    def matrices(self, format, hidden=256, inter=128):
        import torch
        def matrix(rows, columns):
            if format == "bf16":
                return torch.randn(rows, columns).bfloat16()
            if format == "mxfp8":
                return {"weight": torch.randn(rows, columns).to(torch.float8_e4m3fn),
                        "scale": torch.randint(120, 130, (rows, columns // 32), dtype=torch.uint8)}
            return {"weight": torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8),
                    "scale": torch.randint(0x28, 0x48, (rows, columns // 16), dtype=torch.uint8),
                    "global_scale": torch.tensor(80.0), "input_scale": torch.tensor(4.0)}
        return matrix(2 * inter, hidden), matrix(hidden, inter)

    def folder(self):
        """A stores' folder, removed after the stores made in it are closed (Windows removes no open file)."""
        import tempfile
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return folder.name

    def begun(self, folder, formats=None, **options):
        experts = self.assemble(USE, {"store_dir": folder, "tier": "disk", **options})["experts"]
        self.addCleanup(experts.close)
        formats = formats or self.FORMATS
        experts.begin(len(formats), 4, "mixed", 256, 128, formats=formats, device="cpu", identity="a checkpoint")
        return experts

    def test_each_layer_is_packed_in_its_own_format_and_reopened(self):
        import torch
        folder = self.folder()
        experts = self.begun(folder)
        found = experts.bundle_layout
        unit = found["unit"]
        narrow, wide = (found["layouts"][name]["bundle_bytes"] for name in ("nvfp4", "mxfp8"))
        self.assertTrue(narrow <= unit < narrow + 64 and wide <= found["bundle_bytes"])
        self.assertEqual(found["sizes"], {0: unit, 1: unit, 2: 2 * unit})
        for layer, format in self.FORMATS.items():
            with self.assertRaisesRegex(ValueError, f"of layer {layer} were begun as {format}, not bf16"):
                experts.load(layer, 0, *self.matrices("bf16"))
            for expert in range(4):
                gate_up, down = self.matrices(format)
                alone = offload_code.module("formats").Tensors(format, experts.code)
                want = alone.pack(gate_up, down, layer, None, True).view(-1).cpu()
                experts.load(layer, expert, gate_up, down, format)
                kept = torch.empty(1, found["bundle_bytes"], dtype=torch.uint8)
                experts.store.read([layer * 4 + expert], kept)
                self.assertTrue(torch.equal(kept[0, :want.numel()], want), (layer, expert))
        self.assertEqual(experts.a4_layers, {0: True, 1: True})
        facts = experts.facts()["expert_offload"]
        self.assertEqual((facts["format"], facts["formats"]), ("mixed", {"nvfp4": [0, 1], "mxfp8": [2]}))

    def test_another_division_of_the_formats_is_another_store(self):
        folder = self.folder()
        first, second = self.begun(folder), self.begun(folder, {0: "nvfp4", 1: "mxfp8", 2: "nvfp4"})
        self.assertNotEqual(first.store.path, second.store.path)
        with self.assertRaisesRegex(ValueError, "the format of every layer 0 .. 2"):
            self.assemble(USE)["experts"].begin(3, 4, "mixed", 256, 128, formats={0: "nvfp4"}, device="cpu")

    def test_the_kernel_reads_a_layer_at_its_format_over_the_rows_it_is_given(self):
        grouped = offload_code.module("bundles", "grouped")
        layouts = {0: grouped.layout("nvfp4", 256, 128), 1: grouped.layout("mxfp8", 256, 128)}
        routes = offload_code.module("device_dispatch").KernelRoutes(None, {}, grouped.kernel_layout, "mixed", 256, 128,
                                                                     a4=True, layouts=layouts)
        for layer, own in layouts.items():
            plain = grouped.kernel_layout(own)
            self.assertEqual(routes.layout_of(layer, own["bundle_bytes"]), plain)
            self.assertEqual(routes.layout_of(layer, 4096), [plain[0], 4096, *plain[2:]])   # the stride alone


class StoreCacheTests(PluginTestCase):
    def test_a_checkpoints_other_stores_stay_for_the_ledger_and_an_unfinished_build_goes(self):
        # Two candidates whose model plugins differ key two stores of one checkpoint: each reopens its own, where
        # removing the other at every new build rebuilt both from the checkpoint by turns.
        import tempfile
        from unittest import mock
        from crit_plugins import disk_cache
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, folder, True)
        other, unfinished = folder / "experts-aaaa.bin", folder / "experts-bbbb.bin"
        for path in (other, unfinished):
            path.write_bytes(b"x")
        Path(str(other) + ".json").write_text('{"identity": {"model": "m"}}', encoding="utf-8")
        with mock.patch.object(disk_cache, "admit", return_value=(True, "")), \
                mock.patch.object(store_files, "_filesystem", return_value="ext4"):
            self.assertTrue(store_files.keep_at(folder / "experts-cccc.bin", 1)[0])
        self.assertTrue(other.is_file() and Path(str(other) + ".json").is_file())
        self.assertFalse(unfinished.exists())
