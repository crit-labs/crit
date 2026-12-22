"""grouped-experts' device form against an FP64 reference of the same decoded weights in every format, through crit's
kernel grouped-experts where it builds and through the torch fallback (option kernel false): a route's bits the same
alone and batched, in decode rows and prompt-sized calls, on a repeat, over a slot store with a slot table, and in
a captured CUDA graph whose workspace outlives later prompt shapes; a load after a forward; E8M0 bytes 0 and 255
decoded alike on both paths; a model whose layers declare W4A4 and W4A16 run each as declared; what it cannot compute
refused (formats, casts, bundles and stores that do not carry what their layer declares, the declared arithmetic
without the kernel).

Tolerances: max |out - FP64| <= 5e-3 x max |FP64| for 16-bit activations (the BF16 intermediate is what the
reference rounds too; FP32 sums), 3e-2 for W4A4 (an FP32 intermediate a rounding away from an E2M1 boundary takes the
other code)."""
from pathlib import Path
import sys

from crit_plugins.testing import PluginTestCase

KERNEL = "grouped-experts"

USE = {"expert_source": "expert-tensors"}
CASES = [("bf16", "bf16"), ("fp8:channel", "bf16"), ("fp8:block", "bf16"), ("nvfp4", "bf16"), ("nvfp4", "nvfp4"),
         ("int4", "bf16"), ("mxfp4", "bf16")]
H, I = 256, 128


def stored(fmt, rows, cols, g, inputs=None):
    """A random matrix as a checkpoint stores it, by role (what load() takes)."""
    import torch
    if fmt == "bf16":
        return (torch.randn(rows, cols, generator=g) * 0.05).bfloat16()
    if fmt.startswith("fp8"):
        weight = (torch.randn(rows, cols, generator=g) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
        if fmt == "fp8:channel":
            scale = torch.rand(rows, generator=g) * 0.01 + 0.0005
        else:
            scale = torch.rand(-(-rows // 128), -(-cols // 128), generator=g) * 0.01 + 0.0005
        return {"weight": weight, "scale": scale}
    weight = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g)
    if fmt == "mxfp4":
        return {"weight": weight, "scale": torch.randint(120, 127, (rows, cols // 32), dtype=torch.uint8, generator=g)}
    scale = (torch.randint(5, 9, (rows, cols // 16), generator=g) * 8
             + torch.randint(0, 8, (rows, cols // 16), generator=g)).to(torch.uint8).view(torch.float8_e4m3fn)
    found = {"weight": weight, "scale": scale, "global_scale": torch.rand((), generator=g) * 40 + 20}
    if inputs is not None:
        found["input_scale"] = torch.tensor(inputs)
    return found


def stacked(gate, up):
    """gate and up stacked by rows as a model plugin stacks an expert's two (model-template's Matrices._stack): rows
    and scales gate's first, each row's global scale its matrix's, the input scale where both carry the same one."""
    import torch
    if not isinstance(gate, dict):
        return torch.cat([gate, up])
    found = {"weight": torch.cat([gate["weight"], up["weight"]]), "scale": torch.cat([gate["scale"], up["scale"]])}
    if "global_scale" in gate:
        found["global_scale"] = torch.cat([part["global_scale"].expand(part["weight"].shape[0]) for part in (gate, up)])
    inputs = [gate.get("input_scale"), up.get("input_scale")]
    if all(i is not None for i in inputs) and float(inputs[0]) == float(inputs[1]):
        found["input_scale"] = inputs[0]
    return found


def quantize_fp8(v):
    """crit's declared FP8 group quantizer as values: each 128 values of a row in E4M3 at amax / 448."""
    import torch
    rows, cols = v.shape
    g = v.float().reshape(rows, cols // 128, 128)
    scale = g.abs().amax(-1, keepdim=True) / 448.0
    codes = torch.where(scale > 0, g / torch.where(scale > 0, scale, torch.ones_like(scale)), torch.zeros_like(g))
    return (codes.clamp(-448, 448).to(torch.float8_e4m3fn).double() * scale.double()).reshape(rows, cols)


def quantize_int8(v, block=32):
    """crit's declared INT8 quantizer (host_int quantize_int8) as values: per `block` values d = amax / 127, each value
    rint(v / d) clamped to 127, times d."""
    import torch
    rows, cols = v.shape
    blocks = v.float().reshape(rows, cols // block, block)
    d = torch.nan_to_num(blocks.abs(), nan=0.0).amax(-1, keepdim=True) / 127.0
    q = torch.where(d > 0, torch.round(blocks / d.clamp(min=1e-38)).clamp(-127, 127), torch.zeros_like(blocks))
    return (q * d).reshape(rows, cols)


def on(found, device):
    """Stored tensors on the device (the bundles land where their tensors are when the engine names no device)."""
    if isinstance(found, dict):
        return {k: v.to(device) for k, v in found.items()}
    return found.to(device)


class DeviceExpertsTests(PluginTestCase):
    def setUp(self):
        self.torch = __import__("torch") if self.device() else None

    def experts(self, fmt, activations="bf16", kernel=True, E=6, seed=0, arithmetic="tensor", layer=3, inputs=True,
                into=None, where=None, prompt_routes="auto"):
        """A plugin (or `into`) with E experts of `fmt` loaded in `layer`, their matrices carrying input_scale (each
        expert's pair kept in self.inputs) unless inputs is False."""
        torch = self.torch
        experts = into or self.assemble(USE, {"activations": activations, "kernel": kernel,
                                              "arithmetic": arithmetic, "prompt_routes": prompt_routes})["experts"]
        g = torch.Generator().manual_seed(seed)
        self.inputs = {}
        for e in range(E):
            ins = (float(torch.rand(1, generator=g)) * 200 + 300, float(torch.rand(1, generator=g)) * 40 + 20)
            self.inputs[e] = ins
            experts.load(layer, e, on(stored(fmt, 2 * I, H, g, ins[0] if inputs else None), where or self.device()),
                         on(stored(fmt, H, I, g, ins[1] if inputs else None), where or self.device()), fmt)
        return experts

    def routes(self, T, top, E, seed, holes=True):
        torch = self.torch
        g = torch.Generator().manual_seed(seed)
        ids = torch.stack([torch.randperm(E, generator=g)[:top] for _ in range(T)])
        if holes:
            ids[torch.rand(T, top, generator=g) < 0.1] = -1
        x = torch.randn(T, H, generator=g).bfloat16()
        device = self.device()
        return x.to(device), ids.to(device), torch.rand(T, top, generator=g).to(device)

    def reference(self, experts, fmt, x, ids, w, a4, int8=False, layer=3, fp8=False):
        """The FP64 block over the bundles' decoded weights, x in BF16 and h rounded as the plugin rounds them."""
        torch = self.torch
        module = sys.modules[type(experts).__module__]
        bundles, fallback = module.bundles, module.fallback
        store, _ = experts._own(layer)
        found = bundles.layout(fmt, H, I)
        store = store.cpu()
        gate_up, down = bundles.matrices(store, found)
        gate_up, down = gate_up.double().cpu(), down.double().cpu()
        xs, out = x.double().cpu(), torch.zeros(x.shape[0], H, dtype=torch.float64)
        # All tokens routed to an expert at once (the quantizers work row by row, so a row's operand is the one it
        # gets alone); a Python loop over tokens and slots made this reference most of the folder's run time.
        ids, w = ids.cpu(), w.double().cpu()
        for e in sorted({int(v) for v in ids.flatten().tolist() if int(v) >= 0}):
            t, j = (ids == e).nonzero(as_tuple=True)
            g_in, g_dn = self.inputs[e]
            rows = xs[t]
            xin = (fallback.quantize(rows.float(), torch.full((len(t),), float(g_in))).double() / g_in if a4
                   else quantize_int8(rows.float()).double() if int8 else quantize_fp8(rows) if fp8 else rows)
            gu = xin @ gate_up[e].T
            h = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
            h = (fallback.quantize(h.float(), torch.full((len(t),), float(g_dn))).double() / g_dn if a4
                 else quantize_int8(h.float()).double() if int8
                 else quantize_fp8(h.float().bfloat16().double()) if fp8 else h.float().bfloat16().double())
            out.index_add_(0, t, w[t, j][:, None] * (h @ down[e].T))
        return out

    def paths(self):
        return (True, False) if self.device() == "cuda" else (False,)

    def with_kernel(self):
        """A skip where the kernel is not here."""
        if self.device() != "cuda":
            self.skipTest("the kernel runs on CUDA")
        if self.assemble(USE)["experts"].kernel is None:
            self.skipTest(f"crit's kernel {KERNEL} does not build here")

    def test_every_format_matches_the_fp64_reference(self):
        for kernel in self.paths():
            for fmt, activations in CASES:
                with self.subTest(fmt=fmt, activations=activations, kernel=kernel):
                    experts = self.experts(fmt, activations, kernel)
                    x, ids, w = self.routes(11, 3, 6, 1)
                    out = experts.forward(3, x, ids, w).double().cpu()
                    ref = self.reference(experts, fmt, x, ids, w, activations == "nvfp4")
                    err = float((out - ref).abs().max() / ref.abs().max())
                    self.assertLess(err, 3e-2 if activations == "nvfp4" else 5e-3, (fmt, activations, kernel))

    def test_a_kept_store_is_restored_whole_for_the_same_key_only(self):
        # keep() writes a loaded layer's store into the host's cache (context.cache); a later plugin restores the same
        # bytes, format and declared activations for the same key, and nothing for another key or without a cache.
        import os
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from unittest import mock
        torch = self.torch
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {
                "CRIT_PLUGIN_CACHE_LEDGER": str(Path(folder) / "ledger.json"), "CRIT_DISK_FLOOR_GIB": "0"}):
            context = SimpleNamespace(cache=Path(folder) / "cache", device=self.device())
            options = {"activations": "nvfp4", "kernel": False}
            first = self.assemble(USE, options, context=context)["experts"]
            self.experts("nvfp4", "nvfp4", False, into=first)
            key = {"tensors": [["layers.3.mlp.experts.0.gate_proj.weight", "model.safetensors", 1, 2, 3, 4]]}
            self.assertTrue(first.keep(3, key, {"draft_experts": "stored bf16"}))
            first.kept_written()   # written on the plugin's own thread
            store, fmt = first._own(3)
            again = self.assemble(USE, options, context=context)["experts"]
            self.assertIsNone(again.restore(3, {**key, "count": 7}))
            self.assertEqual(again.restore(3, key), {"draft_experts": "stored bf16"})
            restored, restored_fmt = again._own(3)
            self.assertEqual(restored_fmt, fmt)
            self.assertTrue(torch.equal(restored.cpu(), store.cpu()))
            self.assertEqual(again.declared, first.declared)
            x, ids, w = self.routes(5, 3, 6, 2)
            self.assertTrue(torch.equal(again.forward(3, x, ids, w), first.forward(3, x, ids, w)))
            none = self.assemble(USE, options, context=SimpleNamespace(cache=None, device=self.device()))["experts"]
            self.assertIsNone(none.restore(3, key))
            self.assertFalse(none.keep(3, key))

    def test_keep_writes_a_layer_packed_into_a_staging_buffer_from_there(self):
        # _own() packs a host-packed layer into a staging buffer on its way to the device; keep() writes the layer's
        # file from that buffer (no copy of it), and says the buffer is free again once the file is written.
        import os
        import threading
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from unittest import mock
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {
                "CRIT_PLUGIN_CACHE_LEDGER": str(Path(folder) / "ledger.json"), "CRIT_DISK_FLOOR_GIB": "0"}):
            context = SimpleNamespace(cache=Path(folder) / "cache", device=self.device())
            experts = self.assemble(USE, {"activations": "nvfp4", "kernel": False}, context=context)["experts"]
            self.experts("nvfp4", "nvfp4", False, into=experts)
            store, _ = experts._own(3)
            staged = store.cpu().clone()
            staged[0, 0] ^= 1   # other bytes than the store's: the file comes from here
            written = threading.Event()
            written.set()
            experts.layers[3]["host"] = staged, written
            key = {"tensors": [["layers.3.mlp.experts.0.gate_proj.weight", "model.safetensors", 1, 2, 3, 4]]}
            self.assertTrue(experts.keep(3, key))
            experts.kept_written()
            self.assertTrue(written.is_set())
            self.assertEqual(experts._kept_path(key).read_bytes(), staged.numpy().tobytes())

    def test_a_staging_buffer_is_given_out_again_once_keeps_write_of_it_is_done(self):
        import threading
        import time
        from types import SimpleNamespace
        from unittest import mock
        experts = self.assemble(USE, {"activations": "nvfp4", "kernel": False},
                                context=SimpleNamespace(cache=None, device=self.device()))["experts"]

        class Event:   # a copy's event, done at once
            def record(self):
                pass

            def synchronize(self):
                pass
        with mock.patch("crit_plugins.memory.lock_host", return_value=True), \
                mock.patch("crit_plugins.memory.unlock_host"), mock.patch("torch.cuda.Event", Event):
            first, second = experts._stage(64), experts._stage(64)
            self.assertNotEqual(first[1].data_ptr(), second[1].data_ptr())
            first[3].clear()   # keep() handed it to its writer
            got = []
            waiting = threading.Thread(target=lambda: got.append(experts._stage(64)))
            waiting.start()
            time.sleep(0.3)
            self.assertEqual(got, [], "not while its write is pending")
            first[3].set()
            waiting.join(5)
            self.assertEqual(got[0][1].data_ptr(), first[1].data_ptr())
            experts._drop_staging()

    def test_experts_given_on_the_host_make_the_store_device_tensors_make(self):
        # packs_on_host: host tensors are packed on the host and the layer's store crosses to the device whole, the
        # same bytes, on the same device, as the bundles packed from device tensors.
        torch = self.torch
        if not str(self.device()).startswith("cuda"):
            self.skipTest("host packing is for a CUDA device's store")
        from types import SimpleNamespace
        context = SimpleNamespace(cache=None, device=self.device())   # the engine names the store's device
        for fmt, activations in CASES:
            with self.subTest(fmt=fmt, activations=activations):
                made = [self.assemble(USE, {"activations": activations, "kernel": False, "arithmetic": "tensor"},
                                      context=context)["experts"] for _ in range(2)]
                there = self.experts(fmt, activations, False, into=made[0])
                here = self.experts(fmt, activations, False, into=made[1], where="cpu")
                a, b = there._own(3)[0], here._own(3)[0]
                self.assertEqual((a.device, a.shape), (b.device, b.shape))
                self.assertTrue(torch.equal(a.cpu(), b.cpu()), fmt)
                self.assertEqual(there.declared, here.declared)

    def test_gate_and_up_given_apart_pack_the_bundle_of_the_two_stacked(self):
        # A (gate, up) pair packs gate_up stacked by rows as a model plugin stacks it: rows and scales gate's first,
        # each row's global scale its own matrix's, the input scale where both carry the same one (else none). A
        # bundle packed into a row of a store is the bundle packed alone: the bytes no component writes are zero
        # whatever the row held.
        torch = self.torch
        bundles = sys.modules[type(self.assemble(USE)["experts"]).__module__].bundles
        g = torch.Generator().manual_seed(4)
        for fmt in ("bf16", "fp8:channel", "fp8:block", "nvfp4", "int4", "mxfp4"):
            for same in (True, False):
                with self.subTest(fmt=fmt, same=same):
                    gate, up = stored(fmt, I, H, g, 300.0), stored(fmt, I, H, g, 300.0 if same else 301.0)
                    down = stored(fmt, H, I, g, 25.0)
                    want = bundles.pack(stacked(gate, up), down, fmt)
                    self.assertTrue(torch.equal(bundles.pack((gate, up), down, fmt), want))
                    row = torch.full_like(want, 0xA5)
                    self.assertIs(bundles.pack((gate, up), down, fmt, out=row), row)
                    self.assertTrue(torch.equal(row, want))
                    self.assertEqual(bundles.bundle_layout((gate, up), down, fmt)["bundle_bytes"], want.numel())
        self.assertTrue(bundles._gaps(bundles.layout("fp8:block", H, I)))   # a layout with bytes no component writes
        with self.assertRaisesRegex(ValueError, "written into uint8"):
            bundles.pack((gate, up), down, "mxfp4", out=torch.zeros(7, dtype=torch.uint8))
        with self.assertRaisesRegex(ValueError, "stack by rows"):
            bundles.pack((gate, stored("mxfp4", I, 2 * H, g)), down, "mxfp4")

    def test_a_layer_loaded_at_once_is_the_store_its_experts_loaded_one_by_one_make(self):
        # load_layer: a new layer's host tensors for a device's store are packed straight into the locked buffer
        # that crosses to the device whole, gate and up given apart, the store load() of each expert makes, its bytes
        # left for keep(); elsewhere (no device named, a layer loaded already) load() of each expert, in place.
        torch = self.torch
        from unittest import mock
        g = torch.Generator().manual_seed(5)
        layer = [((stored("nvfp4", I, H, g, 300.0), stored("nvfp4", I, H, g, 300.0)), stored("nvfp4", H, I, g, 25.0))
                 for _ in range(4)]
        made = [self.assemble(USE, {"activations": "nvfp4", "kernel": False})["experts"] for _ in range(4)]
        for e, (pair, down) in enumerate(layer):
            made[0].load(3, e, stacked(*pair), down, "nvfp4")
        want = made[0]._own(3)[0].cpu()
        made[1].load_layer(3, layer, "nvfp4")
        self.assertTrue(torch.equal(made[1]._own(3)[0].cpu(), want))

        class Event:   # a copy's event, done at once
            def record(self, stream=None):
                pass

            def synchronize(self):
                pass
        import contextlib
        empty_like = torch.empty_like
        at_once = made[2]
        at_once.device = made[3].device = "cuda:0"   # a device's store, made here in host memory
        with mock.patch("crit_plugins.memory.lock_host", return_value=True), \
                mock.patch("crit_plugins.memory.unlock_host"), mock.patch("torch.cuda.Event", Event), \
                mock.patch("torch.cuda.current_stream", lambda device=None: None), \
                mock.patch("torch.cuda.stream", lambda stream: contextlib.nullcontext()), \
                mock.patch("torch.empty_like", lambda tensor, device=None: empty_like(tensor)):
            # later: packed on the plugin's thread; the store is whole once settled (its next load, _own, forward)
            later = made[3]
            later.load_layer(3, layer, "nvfp4", later=True)
            self.assertIsNotNone(later._packing)
            import os
            import tempfile
            folder = Path(tempfile.mkdtemp())
            self.addCleanup(__import__("shutil").rmtree, folder, True)
            later.cache = folder
            with mock.patch.dict(os.environ, {"CRIT_PLUGIN_CACHE_LEDGER": str(folder / "ledger.json"),
                                              "CRIT_DISK_FLOOR_GIB": "0"}):
                self.assertTrue(later.keep(3, {"tensors": "k"}))
                self.assertIsNotNone(later._packing, "keep() writes the store once it is packed, not waiting here")
                later.kept_written()
            self.assertEqual(next(folder.rglob("*.store")).read_bytes(), want.numpy().tobytes())
            self.assertTrue(torch.equal(later._own(3)[0], want))
            self.assertIsNone(later._packing)
            packing = sys.modules[type(later).__module__].bundles
            with mock.patch.object(packing, "pack", side_effect=ValueError("a bundle that does not pack")):
                later.load_layer(5, layer, "nvfp4", later=True)   # packing fails on the thread: raised by settle()
                with self.assertRaisesRegex(RuntimeError, "layer 5's experts were not packed: a bundle that does not"):
                    later.settle()
            self.assertNotIn(5, later.layers)
            later.settle()   # settled once
            later._drop_staging()
            at_once.load_layer(3, layer, "nvfp4")
            found = at_once.layers[3]
            self.assertTrue(torch.equal(found["store"], want))
            self.assertTrue(torch.equal(found["host"][0], want))
            self.assertEqual(found["host"][0].data_ptr(), at_once._staging[0][1].data_ptr())
            self.assertEqual((found["format"], found["bytes"], at_once.declared), ("nvfp4", want.shape[1], {3: True}))
            # again: loaded in place, expert by expert
            again = [((pair[1], pair[0]), down) for pair, down in layer]
            at_once.load_layer(3, again, "nvfp4")
            self.assertIs(at_once.layers[3]["store"], found["store"])
            self.assertFalse(torch.equal(found["store"], want))
            at_once._drop_staging()
        with self.assertRaisesRegex(ValueError, "both carry input_scale"):   # gate and up of two input scales
            made[1].load_layer(4, [((layer[0][0][0], stored("nvfp4", I, H, g, 301.0)), layer[0][1])], "nvfp4")

    def test_stores_read_ahead_are_the_stores_restore_reads(self):
        # restore_ahead() reads the kept stores of the layers it is given on a thread of its own; restore() then takes
        # each as read (the same bytes, format and facts), and a layer whose key differs is restored as before.
        import os
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from unittest import mock
        torch = self.torch
        if not str(self.device()).startswith("cuda"):
            self.skipTest("reads ahead go to a CUDA device")
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {
                "CRIT_PLUGIN_CACHE_LEDGER": str(Path(folder) / "ledger.json"), "CRIT_DISK_FLOOR_GIB": "0"}):
            context = SimpleNamespace(cache=Path(folder) / "cache", device=self.device())
            options = {"activations": "nvfp4", "kernel": False}
            first = self.assemble(USE, options, context=context)["experts"]
            self.experts("nvfp4", "nvfp4", False, into=first)
            keys = {layer: {"tensors": [[f"layers.{layer}.mlp.experts.0.gate_proj.weight", "m.safetensors", 1, 2, 3,
                                         4]]} for layer in (3, 4)}
            self.assertTrue(first.keep(3, keys[3], {"draft_experts": None}))
            first.kept_written()
            store, fmt = first._own(3)
            again = self.assemble(USE, options, context=context)["experts"]
            self.assertEqual(again.restore_ahead([(3, keys[3]), (4, keys[4])]), 2)
            self.assertIsNone(again.restore(4, keys[4]), "no store was kept for layer 4")
            self.assertEqual(again.restore(3, keys[3]), {"draft_experts": None})
            restored, restored_fmt = again._own(3)
            self.assertEqual(restored_fmt, fmt)
            self.assertTrue(torch.equal(restored.cpu(), store.cpu()))
            x, ids, w = self.routes(5, 3, 6, 2)
            self.assertTrue(torch.equal(again.forward(3, x, ids, w), first.forward(3, x, ids, w)))
            other = self.assemble(USE, options, context=context)["experts"]
            other.restore_ahead([(3, {**keys[3], "count": 7})])
            self.assertIsNone(other.restore(3, {**keys[3], "count": 7}))
            self.assertEqual(other.restore(3, keys[3]), {"draft_experts": None}, "another key: read as before")
            other.close()
            again.close()

    def test_the_declared_arithmetic_matches_the_fp64_reference_and_keeps_its_bits(self):
        torch = self.torch
        self.with_kernel()
        for fmt in ("nvfp4", "int4"):
            with self.subTest(fmt=fmt):
                experts = self.experts(fmt, "nvfp4" if fmt == "nvfp4" else "bf16", True, E=8, seed=14,
                                       arithmetic="declared")
                x, ids, w = self.routes(9, 3, 8, 15)
                out = experts.forward(3, x, ids, w)
                ref = self.reference(experts, fmt, x, ids, w, fmt == "nvfp4", fmt == "int4")
                self.assertLess(float((out.double().cpu() - ref).abs().max() / ref.abs().max()), 3e-2)
                alone = experts.forward(3, x[4:5].clone(), ids[4:5].clone(), w[4:5].clone())
                self.assertTrue(torch.equal(alone[0], out[4]))
                self.assertEqual(experts.facts()["experts"]["arithmetic"], "declared")
                self.assertEqual(experts.exactness(), {"decode": "declared", "prompt": "declared"})

    def test_the_fp4_arithmetic_matches_the_fp64_reference_and_keeps_its_bits_in_prompt_calls(self):
        # NVFP4 W4A4 on the FP4 tensor cores: within the W4A4 tolerance of the FP64 block, a route's bits the same
        # alone, batched and in a prompt-sized call (prompt items), and the facts and level say so.
        torch = self.torch
        self.with_kernel()
        if not self.assemble(USE)["experts"].kernel.fp4_available():
            self.skipTest("no block-scaled FP4 tensor cores here")
        experts = self.experts("nvfp4", "nvfp4", True, E=8, seed=16, arithmetic="fp4")
        x, ids, w = self.routes(300, 4, 8, 17)
        out = experts.forward(3, x, ids, w)
        ref = self.reference(experts, "nvfp4", x[:12], ids[:12], w[:12], True)
        self.assertLess(float((out[:12].double().cpu() - ref).abs().max() / ref.abs().max()), 3e-2)
        for first, count in ((4, 1), (40, 9)):
            part = experts.forward(3, x[first:first + count].clone(), ids[first:first + count].clone(),
                                   w[first:first + count].clone())
            self.assertTrue(torch.equal(part, out[first:first + count]), (first, count))
        self.assertEqual(experts.facts()["experts"]["arithmetic"], "fp4")
        self.assertEqual(experts.exactness(), {"decode": "row-exact", "prompt": "exact"})

    def test_the_fp8_arithmetic_keeps_a_routes_bits_in_prompt_calls_and_refuses_other_formats(self):
        # FP8 W8A8 on the E4M3 tensor cores: within FP32 sums of the FP64 block over the same quantized operands
        # (crit's declared group quantizer), a route's bits the same alone, batched and in a prompt-sized call; other
        # formats refused.
        torch = self.torch
        self.with_kernel()
        if not self.assemble(USE)["experts"].kernel.fp8_available():
            self.skipTest("no E4M3 tensor cores here")
        for fmt in ("fp8:channel", "fp8:block"):
            with self.subTest(fmt=fmt):
                experts = self.experts(fmt, "bf16", True, E=8, seed=19, arithmetic="fp8")
                x, ids, w = self.routes(300, 4, 8, 20)
                out = experts.forward(3, x, ids, w)
                ref = self.reference(experts, fmt, x[:12], ids[:12], w[:12], False, fp8=True)
                self.assertLess(float((out[:12].double().cpu() - ref).abs().max() / ref.abs().max()), 1e-2)
                for first, count in ((4, 1), (40, 9)):
                    part = experts.forward(3, x[first:first + count].clone(), ids[first:first + count].clone(),
                                           w[first:first + count].clone())
                    self.assertTrue(torch.equal(part, out[first:first + count]), (fmt, first, count))
                self.assertEqual(experts.exactness(), {"decode": "row-exact", "prompt": "exact"})
        g = torch.Generator().manual_seed(21)
        other = self.assemble(USE, {"arithmetic": "fp8"})["experts"]
        with self.assertRaisesRegex(ValueError, "fp8 runs FP8 experts W8A8"):
            other.load(0, 0, on(stored("bf16", 2 * I, H, g), self.device()), on(stored("bf16", H, I, g), self.device()),
                       "bf16")

    def test_auto_runs_each_layer_on_its_formats_own_tensor_cores_in_quality_mode_speed_and_tensor_otherwise(self):
        # auto: in speed NVFP4 experts W4A4 on the FP4 tensor cores and FP8 ones W8A8 on the E4M3 ones, the bits of
        # the arithmetic named; a layer that takes neither (BF16, W4A16) runs tensor; in preserve or with no mode stated
        # tensor on 16-bit activations.
        from crit_plugins import kernels
        torch = self.torch
        self.addCleanup(kernels.use_quality_mode, None)
        self.with_kernel()
        probe = self.assemble(USE)["experts"].kernel
        x, ids, w = self.routes(40, 4, 8, 23)
        for mode in (None, "preserve"):
            kernels.use_quality_mode(mode)
            plain = self.assemble(USE)["experts"]
            self.assertEqual((plain.activations, plain.own_cores), ("bf16", frozenset()))
        kernels.use_quality_mode("speed")
        cases = [("nvfp4", True, "fp4", probe.fp4_available()), ("fp8:channel", True, "fp8", probe.fp8_available()),
                 ("nvfp4", False, "tensor", True), ("bf16", True, "tensor", True)]
        for fmt, inputs, named, here in cases:
            with self.subTest(fmt=fmt, inputs=inputs):
                auto = self.experts(fmt, "auto", True, E=8, seed=21, arithmetic="auto", inputs=inputs)
                self.assertEqual(auto.activations, "nvfp4")
                got = auto.forward(3, x, ids, w)
                runs = named if here else "tensor"
                self.assertEqual(auto.facts()["experts"]["layers"]["3"]["arithmetic"], runs)
                same = self.experts(fmt, "nvfp4", True, E=8, seed=21, arithmetic=runs, inputs=inputs)
                self.assertTrue(torch.equal(got, same.forward(3, x, ids, w)))
                # an NVFP4 layer without input scales: its prompt rows on the FP4 tensor cores at each route's own
                # scale (fp4-row) where the GPU has them and nothing asks the prompt rows exact; decode rows tensor
                split = fmt == "nvfp4" and not inputs and probe.fp4_available()
                prompt = auto.forward(3, x, ids, w, prompt=True)
                rows = self.experts(fmt, "nvfp4", True, E=8, seed=21, arithmetic="fp4-row" if split else runs,
                                    inputs=inputs)
                self.assertTrue(torch.equal(prompt, rows.forward(3, x, ids, w)))
                self.assertEqual(auto.exactness(), {"decode": "row-exact", "prompt": "row-exact" if split else "exact"})

    def test_prompt_routes_in_16_bits_keep_a_prompt_rows_own_bits_and_say_so(self):
        # Where the engine asks its prompt rows less than exact, their routes stay in BF16 until the combine: close to the
        # FP32 routes, the same bits at every row count, and the plugin states row-exact; prompt_routes fp32 keeps exact.
        from crit_plugins import kernels
        torch = self.torch
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        self.with_kernel()
        probe = self.assemble(USE)["experts"].kernel
        kernels.use_quality_mode("speed")
        x, ids, w = self.routes(300, 4, 8, 23)
        for fmt, here in (("nvfp4", probe.fp4_available()), ("fp8:channel", probe.fp8_available())):
            if not here:
                continue
            for asked in ("row-exact", "repeatable", "exact"):
                with self.subTest(fmt=fmt, asked=asked):
                    kernels.use_exactness({"decode": "row-exact", "prompt": asked})
                    auto = self.experts(fmt, "auto", True, E=8, seed=21, arithmetic="auto")
                    full = self.experts(fmt, "auto", True, E=8, seed=21, arithmetic="auto", prompt_routes="fp32")
                    half = asked != "exact"
                    got, want = (e.forward(3, x, ids, w, prompt=True) for e in (auto, full))
                    self.assertEqual(torch.equal(got, want), not half)
                    self.assertLess(float((got - want).abs().max() / want.abs().max()), 5e-3)
                    self.assertTrue(torch.equal(auto.forward(3, x, ids, w), want))   # a decoded row keeps FP32 routes
                    for first, count in ((0, 1), (7, 60), (100, 200)):
                        cut = slice(first, first + count)
                        self.assertTrue(torch.equal(auto.forward(3, x[cut].clone(), ids[cut].clone(), w[cut].clone(),
                                                                 prompt=True), got[cut]), (first, count))
                    self.assertEqual(auto.exactness(), {"decode": "row-exact", "prompt": "row-exact" if half else "exact"})
                    self.assertEqual(full.exactness(), {"decode": "row-exact", "prompt": "exact"})

    def test_the_fp4_arithmetic_refuses_what_it_does_not_compute(self):
        self.with_kernel()
        if not self.assemble(USE)["experts"].kernel.fp4_available():
            self.skipTest("no block-scaled FP4 tensor cores here")
        torch = self.torch
        g = torch.Generator().manual_seed(18)
        experts = self.assemble(USE, {"arithmetic": "fp4", "activations": "nvfp4"})["experts"]
        with self.assertRaisesRegex(ValueError, "fp4 runs NVFP4 experts W4A4"):
            experts.load(0, 0, on(stored("bf16", 2 * I, H, g), self.device()), on(stored("bf16", H, I, g), self.device()),
                         "bf16")
        with self.assertRaisesRegex(ValueError, "needs each matrix's input_scale"):
            experts.load(0, 0, on(stored("nvfp4", 2 * I, H, g), self.device()),
                         on(stored("nvfp4", H, I, g), self.device()), "nvfp4")
        with self.assertRaisesRegex(ValueError, "fp4 runs only on crit's kernel"):
            self.assemble(USE, {"arithmetic": "fp4", "activations": "nvfp4", "kernel": False})

    def test_the_declared_arithmetic_is_refused_without_the_kernel(self):
        with self.assertRaisesRegex(ValueError, f"declared runs only on crit's kernel {KERNEL}.*kernel is false"):
            self.assemble(USE, {"arithmetic": "declared", "activations": "nvfp4", "kernel": False})

    def test_a_route_keeps_its_bits_alone_batched_and_in_a_prompt_call(self):
        torch = self.torch
        for kernel in self.paths():
            for fmt, activations in (("nvfp4", "nvfp4"), ("bf16", "bf16"), ("fp8:block", "bf16")):
                with self.subTest(fmt=fmt, kernel=kernel):
                    experts = self.experts(fmt, activations, kernel, E=16, seed=2)
                    x, ids, w = self.routes(300 if kernel else 40, 4, 16, 3)   # 1200 routes: a prompt-sized call
                    whole = experts.forward(3, x, ids, w)
                    for first, count in ((0, 1), (5, 1), (9, 8), (20, 13)):
                        part = experts.forward(3, x[first:first + count].clone(), ids[first:first + count].clone(),
                                               w[first:first + count].clone())
                        self.assertTrue(torch.equal(part, whole[first:first + count]), (fmt, first, count))
                    self.assertTrue(torch.equal(experts.forward(3, x, ids, w), whole))

    def test_a_slot_store_with_a_slot_table_and_another_tiers_rows(self):
        torch = self.torch
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                experts = self.experts("nvfp4", "bf16", kernel, E=8, seed=4)
                x, ids, w = self.routes(9, 3, 8, 5, holes=False)
                base = experts.forward(3, x, ids, w)
                own, _ = experts._own(3)
                perm = torch.randperm(8, generator=torch.Generator().manual_seed(6)).to(own.device)
                store = torch.zeros(11, own.shape[1], dtype=torch.uint8, device=own.device)
                store[perm + 3] = own
                slots = (perm + 3).int()
                self.assertTrue(torch.equal(experts.forward_bundles(3, x, ids, w, store, slots, "nvfp4"), base))
                rows = experts.route_outputs(3, x, ids, store, slots, "nvfp4").clone()
                slots[5] = -2   # expert 5 on the CPU tier: skipped here, its rows joined in route order
                skipped = experts.forward_bundles(3, x, ids, w, store, slots, "nvfp4")
                tier = ids.reshape(-1) == 5
                y = experts.route_outputs(3, x, ids, store, slots, "nvfp4").clone()
                y[tier] = rows[tier]
                self.assertTrue(torch.equal(experts.combine(y, ids, w), base))
                if bool(tier.any()):
                    self.assertFalse(torch.equal(skipped, base))

    def test_a_captured_call_replays_new_routes(self):
        torch = self.torch
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        for kernel in self.paths():
            for tokens in (1, 8, 300):
                with self.subTest(kernel=kernel, tokens=tokens):
                    experts = self.experts("nvfp4", "nvfp4", kernel, E=32, seed=7)
                    x, ids, w = self.routes(tokens, 4, 32, 8)
                    out = experts.forward(3, x, ids, w)   # the shape's first call, outside the capture
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out = experts.forward(3, x, ids, w)
                    for seed in (9, 10):
                        nx, nids, nw = self.routes(tokens, 4, 32, seed)
                        x.copy_(nx)
                        ids.copy_(nids)
                        w.copy_(nw)
                        graph.replay()
                        eager = experts.forward(3, x.clone(), ids.clone(), w.clone())
                        self.assertTrue(torch.equal(out, eager))

    def test_a_fused_gated_add_gives_the_norms_gated_adds_bits_whole_in_parts_and_captured(self):
        # forward(epilogue=("gated_add", rows, activation, dtype)): the shared rows joined in the combine's launch
        # (crit_plugins.fused), the bits of fused-norms' gated_add over the plain forward's rows; off without the
        # kernel or with option fusion off
        torch = self.torch
        self.with_kernel()
        experts = self.experts("nvfp4", "nvfp4", True, E=32, seed=7)
        self.assertTrue(experts.fuses(3, "gated_add"))
        self.assertFalse(experts.fuses(3, "silu_gates"))
        self.assertFalse(self.experts("nvfp4", "bf16", False).fuses(3, "gated_add"))
        norms = self.assemble({**USE, "norms": "fused-norms"})["norms"]
        if "gated_add" not in norms.fusable:
            self.skipTest("fused-norms' kernel does not list gated_add as fusable here")
        for tokens, activation in ((1, "sigmoid"), (8, "none"), (300, "sigmoid"), (8, None)):
            with self.subTest(tokens=tokens, activation=activation):
                x, ids, w = self.routes(tokens, 4, 32, 8)
                g = torch.Generator().manual_seed(tokens)
                shared = torch.randn(tokens, H, generator=g).bfloat16().to(x.device)
                gate = None if activation is None else torch.randn(tokens, 1, generator=g).bfloat16().to(x.device)
                calls = []

                def rows():
                    calls.append(1)
                    return shared, gate
                epilogue = ("gated_add", rows, activation or "none", torch.bfloat16)
                found = experts.forward(3, x, ids, w, epilogue=epilogue)
                self.assertEqual(len(calls), 1)
                want = norms.gated_add(experts.forward(3, x, ids, w), shared, gate,
                                       activation=activation or "none", out_dtype=torch.bfloat16)
                self.assertTrue(torch.equal(found, want))
                if tokens == 8:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out = experts.forward(3, x, ids, w, epilogue=epilogue)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out, want))

    def test_routes_handed_over_join_and_norm_with_the_fused_gated_adds_bits(self):
        # forward(epilogue=("routes", ...)): a decode call hands its routes over uncombined (crit_plugins.fused's
        # Routes); join() is the gated_add epilogue's rows, and fused-norms' stream_add_norm of the Routes the bits of
        # stream_add_norm of those rows, the streams included; a prompt call is not asked
        from crit_plugins.fused import Routes
        torch = self.torch
        self.with_kernel()
        experts = self.experts("nvfp4", "nvfp4", True, E=32, seed=7)
        self.assertTrue(experts.fuses(3, "routes"))
        self.assertFalse(experts.fuses(3, "routes", True))
        norms = self.assemble({**USE, "norms": "fused-norms"})["norms"]
        if "routes" not in norms.fusable:
            self.skipTest("fused-norms' kernel does not list routes as fusable here")
        for tokens, activation in ((1, "sigmoid"), (4, "none"), (64, "sigmoid")):
            with self.subTest(tokens=tokens, activation=activation):
                x, ids, w = self.routes(tokens, 4, 32, 8)
                g = torch.Generator().manual_seed(tokens)
                shared = torch.randn(tokens, H, generator=g).bfloat16().to(x.device)
                gate = torch.randn(tokens, 1, generator=g).bfloat16().to(x.device)
                rows = lambda: (shared, gate)  # noqa: E731
                want = experts.forward(3, x, ids, w, epilogue=("gated_add", rows, activation, torch.bfloat16))
                found = experts.forward(3, x, ids, w, epilogue=("routes", rows, activation, torch.bfloat16))
                self.assertIsInstance(found, Routes)
                streams = torch.randn(tokens, 4, H, generator=g).bfloat16().to(x.device)
                sw = torch.rand(tokens, 4, generator=g).to(x.device)
                weight = torch.randn(4, H, generator=g).to(x.device)
                kept = streams.clone()
                expected, _ = norms.stream_add_norm(kept, want, sw, weight, 1e-6, 1.0)
                normed, _ = norms.stream_add_norm(streams, found, sw, weight, 1e-6, 1.0)
                self.assertTrue(torch.equal(normed, expected) and torch.equal(streams, kept))
                self.assertTrue(torch.equal(found.join(), want))

    def test_a_decode_call_routes_its_tokens_in_the_layer_launch_and_others_through_select(self):
        # forward(route=(logits, bias, rule, top, select)): a decode call the one-launch layer runs routes its tokens
        # there (select not called) and gives forward's bits over the ids and weights it wrote; a prompt call, and a
        # call past the layer's routes, take select()'s routes (the kernel test holds the routes to the route
        # launch's bits).
        torch = self.torch
        self.with_kernel()
        probe = self.assemble(USE)["experts"]
        if not probe.kernel.fp4_available() or not hasattr(probe.kernel, "routes_in_layer"):
            self.skipTest("no block-scaled FP4 tensor cores or no routed layer launch here")
        experts = self.experts("nvfp4", "nvfp4", True, E=64, seed=21, arithmetic="fp4")
        self.assertTrue(experts.takes_routes)
        for tokens, prompt, routed in ((1, False, True), (4, False, True), (4, True, False), (9, False, False)):
            with self.subTest(tokens=tokens, prompt=prompt):
                x, _, _ = self.routes(tokens, 8, 64, 22)
                g = torch.Generator().manual_seed(tokens)
                logits = torch.randn(tokens, 64, generator=g).bfloat16().to(x.device)
                calls = []

                def select():
                    calls.append(1)
                    return torch.topk(logits.float(), 8).indices, torch.full((tokens, 8), 0.125, device=x.device)
                rule = (True, False, True, 0.0, 0.0, 1.0, 1)
                out = experts.forward(3, x, None, None, prompt=prompt, route=(logits, None, rule, 8, select))
                self.assertEqual(len(calls), 0 if routed else 1)
                if routed:
                    from crit_kernels.build import load
                    ids, w = load("topk-routing").route(logits, 8, None, True, False, True,
                                                         weights_dtype=torch.bfloat16)
                    self.assertTrue(torch.equal(out, experts.forward(3, x, ids, w)))
                else:
                    ids, w = select()
                    self.assertTrue(torch.equal(out, experts.forward(3, x, ids, w, prompt=prompt)))

    def test_an_ungated_relu2_block_matches_the_fp64_reference_on_every_path(self):
        # relu2 blocks hold the up rows alone (crit_plugins.primitives: gated false); the torch fallback took them
        # through the gated split before the table's tier test named it
        torch = self.torch
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                experts = self.assemble(USE, {"kernel": kernel})["experts"]
                experts.activate("relu2")
                g = torch.Generator().manual_seed(5)
                ups = {e: torch.randn(I, H, generator=g).bfloat16() for e in range(4)}
                downs = {e: torch.randn(H, I, generator=g).bfloat16() for e in range(4)}
                for e in range(4):
                    experts.load(3, e, on(ups[e], self.device()), on(downs[e], self.device()), "bf16")
                x, ids, w = self.routes(5, 2, 4, 9, holes=False)
                found = experts.forward(3, x, ids, w).double().cpu()
                expected = torch.zeros(5, H, dtype=torch.float64)
                for t in range(5):
                    for j in range(2):
                        e = int(ids[t, j])
                        u = ups[e].double() @ x[t].double().cpu()
                        h = (torch.relu(u) ** 2).float().bfloat16().double()
                        expected[t] += float(w[t, j]) * (downs[e].double() @ h)
                self.assertLess(float((found - expected).abs().max() / expected.abs().max()), 2e-2)

    def test_the_kernel_and_the_fallback_agree_within_their_sums(self):
        if self.device() != "cuda":
            self.skipTest("the kernel runs on CUDA")
        a, b = self.experts("nvfp4", "nvfp4", True), self.experts("nvfp4", "nvfp4", False)
        if a.kernel is None:
            self.skipTest(f"crit's kernel {KERNEL} does not build here")
        x, ids, w = self.routes(7, 3, 6, 11)
        fa, fb = a.forward(3, x, ids, w), b.forward(3, x, ids, w)
        self.assertLess(float((fa - fb).abs().max() / fb.abs().max()), 3e-2)
        self.assertEqual(a.facts()["experts"]["path"], "kernel")
        self.assertEqual(b.facts()["experts"]["path"], "torch")
        # What the rows keep: a prompt row has the bits of the same route decoded, on the kernel (its prompt
        # structures have the decode structure's bits) and in torch (one computation for both).
        self.assertEqual(a.exactness(), {"decode": "row-exact", "prompt": "exact"})
        self.assertEqual(b.exactness(), {"decode": "row-exact", "prompt": "exact"})

    def test_a_workspace_a_capture_used_outlives_later_prompt_shapes(self):
        torch = self.torch
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                experts = self.experts("bf16", "bf16", kernel, E=32, seed=21)
                x, ids, w = self.routes(300, 4, 32, 22)   # 1,200 routes: a prompt-sized workspace
                experts.forward(3, x, ids, w)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = experts.forward(3, x, ids, w)
                graph.replay()
                expected = out.clone()
                key = next(k for k in experts.workspaces if k[:2] == (300, 4))
                for tokens in (400, 500, 600):   # more prompt shapes than the plugin keeps
                    experts.forward(3, *self.routes(tokens, 4, 32, tokens))
                self.assertIn(key, experts.workspaces)
                torch.cuda.synchronize()
                victims = [torch.full((300 * 4, H), 7.0, device="cuda") for _ in range(8)]
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(all(bool((v == 7.0).all()) for v in victims))
                self.assertTrue(torch.equal(out, expected))
                g = torch.Generator().manual_seed(23)
                with self.assertRaisesRegex(ValueError, "captured"):   # a new expert would move the captured store
                    experts.load(3, 32, stored("bf16", 2 * I, H, g).cuda(), stored("bf16", H, I, g).cuda())

    def test_a_load_after_a_forward_keeps_the_layers_other_experts(self):
        torch = self.torch
        device = self.device()
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                experts = self.experts("nvfp4", "bf16", kernel, E=6, seed=31)
                x, ids, w = self.routes(7, 3, 6, 32)
                experts.forward(3, x, ids, w)
                fresh = self.experts("nvfp4", "bf16", kernel, E=6, seed=31)
                g = torch.Generator().manual_seed(33)
                for e in (2, 6):   # in place, then a new expert (the store rebuilt with every expert)
                    gate_up, down = on(stored("nvfp4", 2 * I, H, g), device), on(stored("nvfp4", H, I, g), device)
                    experts.load(3, e, gate_up, down, "nvfp4")
                    fresh.load(3, e, gate_up, down, "nvfp4")
                    routed = ids.clone()
                    routed[0, 0] = e
                    self.assertTrue(torch.equal(experts.forward(3, x, routed, w), fresh.forward(3, x, routed, w)), e)

    def test_a_mixed_model_runs_each_layer_as_its_stored_matrices_declare(self):
        # One W4A4 layer (its NVFP4 matrices carry input_scale) and one W4A16 layer (they do not), as a checkpoint
        # whose main experts declare W4A4 beside MTP experts that do not: each against FP64, loaded and from a store.
        torch = self.torch
        device = self.device()
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                experts = self.experts("nvfp4", "nvfp4", kernel, E=6, seed=36, layer=1)
                w4a4_inputs = dict(self.inputs)
                self.experts("nvfp4", "nvfp4", kernel, E=6, seed=37, layer=2, inputs=False, into=experts)
                x, ids, w = self.routes(9, 3, 6, 38)
                outs = {}
                for layer, a4 in ((1, True), (2, False)):
                    self.inputs = w4a4_inputs if a4 else {e: (0.0, 0.0) for e in range(6)}
                    outs[layer] = experts.forward(layer, x, ids, w)
                    ref = self.reference(experts, "nvfp4", x, ids, w, a4, layer=layer)
                    err = float((outs[layer].double().cpu() - ref).abs().max() / ref.abs().max())
                    self.assertLess(err, 3e-2 if a4 else 5e-3, (layer, a4))
                self.assertEqual(experts.facts()["experts"]["layers"],
                                 {"1": {"format": "nvfp4", "activations": "nvfp4"},
                                  "2": {"format": "nvfp4", "activations": "bf16"}})
                # The same two layers from one residency store: bundles packed per layer, a slot table per layer.
                cache = self.assemble(USE, {"activations": "nvfp4", "kernel": kernel})["experts"]
                rows = [experts._own(1)[0], experts._own(2)[0]]
                store = torch.cat(rows)
                for layer, first in ((1, 0), (2, 6)):
                    slots = torch.arange(first, first + 6, dtype=torch.int32, device=device)
                    got = cache.forward_bundles(layer, x, ids, w, store, slots, "nvfp4")
                    self.assertTrue(torch.equal(got, outs[layer]), layer)
                self.assertEqual(cache.facts()["experts"]["layers"]["2"]["activations"], "bf16")

    def test_a_prompt_call_in_parts_keeps_its_bits_whatever_its_last_part_and_the_decode_before_it(self):
        # A prompt call longer than a part (the workspace's route rows) runs in parts; its last part may be a few
        # tokens (a 513-token prompt at 512-token parts: one) whose shape decode rows already made a workspace for
        torch = self.torch
        from crit_plugins import kernels
        if self.device() != "cuda":
            self.skipTest("the kernel's workspaces")
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        E, top = 16, 8
        experts = self.experts("nvfp4", "nvfp4", True, E=E, seed=46, layer=1, arithmetic="auto")
        experts.workspace_bytes = 1 << 20
        fresh = self.experts("nvfp4", "nvfp4", True, E=E, seed=46, layer=1, arithmetic="auto")
        fresh.workspace_bytes = 1 << 20
        arithmetic = experts._arithmetic("nvfp4", True, H, I, True)
        if arithmetic not in ("fp4", "fp4-row"):
            self.skipTest(f"no FP4 tensor-core arithmetic on this GPU ({arithmetic})")
        for tail in (1, 2, 7, 31, 32, 33, 64):
            step = experts._step(top, H, I, E, True, arithmetic, "nvfp4")
            T = step + tail
            x, ids, w = self.routes(T, top, E, 48 + tail)
            experts.forward(1, x[:tail], ids[:tail], w[:tail])   # decode rows of the tail's shape first
            torch.cuda.synchronize()
            found = experts.forward(1, x, ids, w, prompt=True)
            torch.cuda.synchronize()
            parts = [fresh.forward(1, x[t0:t0 + step], ids[t0:t0 + step], w[t0:t0 + step], prompt=True)
                     for t0 in range(0, T, step)]
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(found, torch.cat(parts)), f"tail {tail} of step {step}")

    def test_an_eager_call_of_a_captured_shape_leaves_the_captures_workspace_alone(self):
        # A capture's workspace lives in the graph memory pool the engine's captures share: an eager call of the same
        # shape (a score of a captured bucket's tokens) runs elsewhere, with the bits the capture gives, and keeps no
        # workspace of its own past the call
        from crit_plugins import kernels
        torch = self.torch
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        E, T, top = 16, 300, 8
        experts = self.experts("nvfp4", "nvfp4", True, E=E, seed=46, layer=1, arithmetic="auto")
        x, ids, w = self.routes(T, top, E, 50, holes=False)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = experts.forward(1, x, ids, w, prompt=True)
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        torch.cuda.synchronize()
        expected = out.clone()
        keys = set(experts.workspaces)
        captured = experts.workspaces[next(k for k in keys if k[0] == T)]
        captured.y.fill_(7.0)
        found = experts.forward(1, x, ids, w, prompt=True)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(found, expected))
        self.assertTrue(bool((captured.y == 7.0).all()))
        self.assertEqual(set(experts.workspaces), keys)

    def test_a_w4a16_layer_and_a_w4a4_layer_of_one_shape_keep_their_own_prompt_workspaces(self):
        # In quality mode speed a W4A4 layer's prompt rows run the FP4 tensor cores in 64-route tiles, while a W4A16
        # layer of the same shape (an MTP layer re-encoded without input scales) called with as many rows outside a
        # prompt (the MTP pass over a captured chunk's positions) runs tensor in the kernel's own items: the second
        # call must not run in the first one's workspace
        from crit_plugins import kernels
        torch = self.torch
        if self.device() != "cuda":
            self.skipTest("the kernel's workspaces")
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        if not self.assemble(USE)["experts"].kernel.fp4_available():
            self.skipTest("no FP4 tensor cores on this GPU")
        E, T, top = 16, 300, 8
        experts = self.experts("nvfp4", "auto", True, E=E, seed=46, layer=1, arithmetic="auto")
        self.experts("nvfp4", "auto", True, E=E, seed=47, layer=2, inputs=False, into=experts)
        fresh = self.experts("nvfp4", "auto", True, E=E, seed=46, layer=1, arithmetic="auto")
        x, ids, w = self.routes(T, top, E, 48, holes=False)
        expected = fresh.forward(1, x, ids, w, prompt=True)
        experts.forward(2, x, ids, w, prompt=False)
        found = experts.forward(1, x, ids, w, prompt=True)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(found, expected))
        self.assertEqual(len({k[-1] for k in experts.workspaces if k[0] == T}), 2)

    def test_w4a4_bundles_and_stores_must_carry_what_their_layer_declares(self):
        torch = self.torch
        device = self.device()
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                experts = self.assemble(USE, {"activations": "nvfp4", "kernel": kernel})["experts"]
                g = torch.Generator().manual_seed(34)
                with self.assertRaisesRegex(ValueError, "or neither does"):   # one matrix of an expert with, one without
                    experts.pack(stored("nvfp4", 2 * I, H, g, 300.0), stored("nvfp4", H, I, g), "nvfp4")
                with_scales = [experts.pack(stored("nvfp4", 2 * I, H, g, 300.0), stored("nvfp4", H, I, g, 30.0),
                                            "nvfp4", layer=0) for _ in range(4)]   # layer 0 declares W4A4
                bare = [experts.pack(stored("nvfp4", 2 * I, H, g), stored("nvfp4", H, I, g), "nvfp4", layer=7)
                        for _ in range(4)]                                        # layer 7 declares W4A16
                with self.assertRaisesRegex(ValueError, "layer 0 mixes"):
                    experts.pack(stored("nvfp4", 2 * I, H, g), stored("nvfp4", H, I, g), "nvfp4", layer=0)
                x, ids, w = self.routes(3, 2, 4, 35, holes=False)
                slots = torch.arange(4, dtype=torch.int32, device=device)
                with self.assertRaisesRegex(ValueError, "lack them"):   # a W4A4 layer's store packed without its scales
                    experts.forward_bundles(0, x, ids, w, torch.stack(bare).to(device), slots, "nvfp4")
                mixed = torch.stack(with_scales[:2] + bare[:2]).to(device)
                with self.assertRaisesRegex(ValueError, "mix input scales"):   # an undeclared layer's bundles disagree
                    experts.forward_bundles(5, x, ids, w, mixed, slots, "nvfp4")
                full = torch.stack(with_scales + [torch.zeros_like(bare[0])]).to(device)
                out = experts.forward_bundles(0, x, ids, w, full, slots, "nvfp4")   # slot 4, empty, is not named
                self.assertTrue(bool(torch.isfinite(out).all()) and bool(out.abs().max() > 0))
                plain = experts.forward_bundles(7, x, ids, w, torch.stack(bare).to(device), slots, "nvfp4")
                self.assertTrue(bool(torch.isfinite(plain).all()) and bool(plain.abs().max() > 0))
                loads = self.assemble(USE, {"activations": "nvfp4", "kernel": kernel})["experts"]
                loads.load(4, 0, stored("nvfp4", 2 * I, H, g, 300.0), stored("nvfp4", H, I, g, 30.0), "nvfp4")
                with self.assertRaisesRegex(ValueError, "layer 4 mixes"):
                    loads.load(4, 1, stored("nvfp4", 2 * I, H, g), stored("nvfp4", H, I, g), "nvfp4")

    def test_mxfp4_scale_bytes_0_and_255_decode_alike_on_both_paths(self):
        torch = self.torch
        device = self.device()
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                experts = self.assemble(USE, {"kernel": kernel})["experts"]
                g = torch.Generator().manual_seed(41)
                for e in range(2):
                    gate_up, down = stored("mxfp4", 2 * I, H, g), stored("mxfp4", H, I, g)
                    if e == 0:   # gate weights times 2^-127 (BF16 subnormals and their neighbours), up times 1
                        gate_up["scale"][:I], gate_up["scale"][I:] = 0, 127
                    else:        # one gate block NaN
                        gate_up["scale"][1, 1] = 255
                    experts.load(3, e, on(gate_up, device), on(down, device), "mxfp4")
                self.inputs = {0: (0.0, 0.0), 1: (0.0, 0.0)}
                x = (torch.randn(2, H, generator=g) * 2.0 ** 20).bfloat16().to(device)   # products of 2^-127 stay normal
                ids = torch.tensor([[0], [1]], device=device)
                w = torch.ones(2, 1, device=device)
                out = experts.forward(3, x, ids, w).double().cpu()
                ref = self.reference(experts, "mxfp4", x, ids, w, False)
                self.assertTrue(bool(ref[0].abs().max() > 0))
                self.assertLess(float((out[0] - ref[0]).abs().max() / ref[0].abs().max()), 5e-3)
                self.assertTrue(bool(torch.isnan(out[1]).all()) and bool(torch.isnan(ref[1]).all()))

    def test_a_long_chunk_in_parts_and_a_shorter_call_keep_their_bits_in_one_workspace(self):
        """A chunk past a part's tokens runs in parts combined as they go (never a row of every route at once), and a
        prompt-sized call of fewer tokens than a kept prompt workspace runs in its buffers: the same bits as one call,
        and one prompt workspace kept."""
        torch = self.torch
        if self.device() != "cuda":
            self.skipTest("the workspace memory is the device's")
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                whole = self.experts("bf16", "bf16", kernel, E=32, seed=41)
                x, ids, w = self.routes(3000, 4, 32, 42)
                expected = whole.forward(3, x, ids, w)                    # one call (a part holds all 3,000)
                parts = self.experts("bf16", "bf16", kernel, E=32, seed=41)
                parts.workspace_bytes = 512 * 4 * (H * 4 + I * 2 + 40)    # 512 tokens a part: 5 x 512 + 440
                self.assertEqual(parts._step(4, H, I, 32, False, False, "bf16"), 512)
                found = parts.forward(3, x, ids, w)
                self.assertTrue(torch.equal(found, expected))
                del found
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                found = parts.forward(3, x, ids, w)   # again, its workspaces made: what a call holds besides them
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(found, expected))
                if kernel:   # the kernel's call holds its output and the parts' sums, never a row of every route
                    self.assertLess(torch.cuda.max_memory_allocated() - before, 3000 * 4 * H * 4)
                prompts = [k for k in parts.workspaces if k[0] * k[1] > 1024]
                self.assertEqual([k[0] for k in prompts], [512])          # the 440-token part ran in the 512 one's
                found = parts.forward(3, x[:400].clone(), ids[:400].clone(), w[:400].clone())
                self.assertTrue(torch.equal(found, expected[:400]))
                self.assertEqual([k for k in parts.workspaces if k[0] * k[1] > 1024], prompts)

    def test_long_calls_split_within_the_kernels_items(self):
        experts = self.assemble(USE, {"workspace_mib": 65536})["experts"]
        for top, hidden, inter, count in ((1, 64, 64, 8), (8, 64, 64, 512), (10, 2560, 640, 4096), (2, 64, 64, 60000)):
            step = experts._step(top, hidden, inter, count, False, False, "bf16")
            routes = step * top
            self.assertLessEqual(-(-routes // 8) + min(count, routes), 65535, (top, count, step))

    def test_captured_prompt_buckets_give_the_unpadded_rows_and_their_padding_routes_nowhere(self):
        torch = self.torch
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        from crit_plugins.prompt_graphs import BUCKETS, PromptGraphs
        for kernel in self.paths():
            with self.subTest(kernel=kernel):
                experts = self.experts("nvfp4", "nvfp4", kernel, E=16, seed=51)
                g = torch.Generator().manual_seed(52)
                hidden = torch.randn(97, H, generator=g).bfloat16().cuda()   # each token's hidden row
                routes = torch.stack([torch.randperm(16, generator=g)[:4] for _ in range(97)]).cuda()
                weights = torch.rand(97, 4, generator=g).cuda()

                def forward(batch):   # a model's routed layer over a PromptBatch: its padding NaN, its ids masked
                    t = batch.tokens_t % 97
                    x = torch.where(batch.valid_t[:, None], hidden[t], torch.full_like(hidden[t], float("nan")))
                    ids = routes[t].masked_fill(~batch.valid_t[:, None], -1)
                    return experts.forward(3, x, ids, weights[t])

                prompts = PromptGraphs(forward, device="cuda", buckets=BUCKETS)
                self.assertEqual(prompts.prepare(), list(BUCKETS))
                for count in (5, 16, 40, 128, 300, 512):
                    tokens = [(7 * i + count) % 97 for i in range(count)]
                    out = prompts.run(0, 0, tokens).clone()
                    t = torch.tensor(tokens, device="cuda")
                    alone = experts.forward(3, hidden[t], routes[t], weights[t])
                    self.assertEqual(out.shape[0], min(b for b in BUCKETS if b >= count))
                    self.assertTrue(torch.equal(out[:count], alone), count)
                    self.assertTrue(bool((out[count:] == 0).all()), count)

    def test_formats_it_cannot_compute_are_refused(self):
        torch = self.torch
        experts = self.assemble(USE, {"activations": "nvfp4"})["experts"]
        g = torch.Generator().manual_seed(13)
        with self.assertRaisesRegex(ValueError, "computes"):
            experts.load(0, 0, torch.zeros(4, 64), torch.zeros(64, 2), "fp8:tensor")
        with self.assertRaisesRegex(ValueError, "or neither does"):
            experts.load(0, 0, stored("nvfp4", 2 * I, H, g), stored("nvfp4", H, I, g, 30.0), "nvfp4")
        with self.assertRaisesRegex(ValueError, "multiples of 64"):
            experts.load(0, 0, torch.zeros(2 * 40, 96).bfloat16(), torch.zeros(96, 40).bfloat16(), "bf16")
        plain = self.assemble(USE)["experts"]
        bad = stored("nvfp4", 2 * I, H, g)
        del bad["global_scale"]
        with self.assertRaisesRegex(ValueError, "global_scale"):
            plain.load(0, 0, bad, stored("nvfp4", H, I, g), "nvfp4")
        with self.assertRaisesRegex(KeyError, "no experts of layer 9"):
            plain.forward(9, torch.zeros(1, H), torch.zeros(1, 1, dtype=torch.int64), torch.ones(1, 1))
        with self.assertRaisesRegex(ValueError, "computes"):
            plain.forward_bundles(9, torch.zeros(1, H), torch.zeros(1, 1, dtype=torch.int64), torch.ones(1, 1),
                                  torch.zeros(1, 16, dtype=torch.uint8), None, "fp8:tensor")
        if self.device() == "cuda" and plain.kernel is not None:
            declared = self.assemble(USE, {"arithmetic": "declared"})["experts"]
            with self.assertRaisesRegex(ValueError, "declared computes"):
                declared.load(0, 0, stored("bf16", 2 * I, H, g), stored("bf16", H, I, g), "bf16")
            with self.assertRaisesRegex(ValueError, "activations nvfp4"):
                declared.load(0, 0, stored("nvfp4", 2 * I, H, g, 300.0), stored("nvfp4", H, I, g, 30.0), "nvfp4")

    def test_pack_casts_nothing_and_keeps_fp8_block_grids_apart(self):
        torch = self.torch
        experts = self.assemble(USE)["experts"]
        bundles = sys.modules[type(experts).__module__].bundles
        g = torch.Generator().manual_seed(16)
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            experts.pack(torch.zeros(2 * I, H, dtype=torch.float16), torch.zeros(H, I).bfloat16(), "bf16")
        wide = stored("nvfp4", 2 * I, H, g)
        wide["scale"] = wide["scale"].float()   # E4M3 values as FP32, which a cast to bytes would truncate
        with self.assertRaisesRegex(ValueError, "casts nothing"):
            experts.pack(wide, stored("nvfp4", H, I, g), "nvfp4")
        e5m2 = stored("fp8:channel", 2 * I, H, g)
        e5m2["weight"] = e5m2["weight"].float().to(torch.float8_e5m2)
        with self.assertRaisesRegex(ValueError, "casts nothing"):
            experts.pack(e5m2, stored("fp8:channel", H, I, g), "fp8:channel")
        hidden, inter = 256, 192   # inter 64 mod 128: gate's last block and up's first are halves of their grids
        gate, up = stored("fp8:block", inter, hidden, g), stored("fp8:block", inter, hidden, g)
        weight = torch.cat([gate["weight"].view(torch.uint8), up["weight"].view(torch.uint8)]).view(torch.float8_e4m3fn)
        bundle = experts.pack({"weight": weight, "scale": torch.cat([gate["scale"], up["scale"]])},
                              stored("fp8:block", hidden, inter, g), "fp8:block")
        gate_up, _ = bundles.matrices(bundle[None], bundles.layout("fp8:block", hidden, inter))

        def decoded(part, rows):
            return part["weight"].float() * part["scale"].repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows]

        self.assertTrue(torch.equal(gate_up[0], torch.cat([decoded(gate, inter), decoded(up, inter)])))
        fused = {"weight": weight, "scale": torch.rand(3, 2, generator=g)}   # one grid over the 384 fused rows
        with self.assertRaisesRegex(ValueError, "gate's 128 x 128 grid, then up's"):
            experts.pack(fused, stored("fp8:block", hidden, inter, g), "fp8:block")



class PromptItemsTests(PluginTestCase):
    """prompt_items auto: an FP4 prompt call's items from the engine's sweep report on this device (the faster of
    fp4-prompt and fp4-tile at the call's tokens, both passes added), fp4-tile without one; the option's choices
    as asked; decode-sized calls and other arithmetics keep the kernel's width."""

    def test_auto_follows_the_sweep_report_and_takes_fp4_tile_without_one(self):
        import sys
        experts = self.assemble(USE)["experts"]
        module = sys.modules[type(experts).__module__]

        def report(prompt_us, tile_us):
            entries = lambda us: [{"shape": {"gate_up": g, "hidden": 256, "inter": 128}, "rows": r, "tuned_us": us}  # noqa: E731
                                  for g in (1, 0) for r in (1024, 4096)]
            return {"structures": {"fp4-prompt": entries(prompt_us), "fp4-tile": entries(tile_us)}}
        real = module._report
        self.addCleanup(setattr, module, "_report", real)
        cases = ((None, (64, True)), (report(10.0, 7.0), (64, True)), (report(7.0, 10.0), (32, False)))
        for found, want in cases:
            module._report = lambda device, found=found: found
            self.assertEqual(experts._prompt_items(4096, 8, 128, 256, 128, "fp4-row"), want, found)
        module._report = lambda device: report(10.0, 7.0)
        self.assertEqual(experts._prompt_items(4096, 8, 128, 256, 128, "tensor"), (None, False))   # BF16: the kernel's
        self.assertEqual(experts._prompt_items(4, 8, 128, 256, 128, "fp4-row"), (None, False))       # decode rows
        self.assertEqual(experts._prompt_items(4096, 8, 128, 256, 128, "fp4-row"), (64, True))
        self.assertEqual(experts.facts()["experts"]["prompt_items"]["256x128@4096"],
                         {"structure": "fp4-tile", "by": "the sweep report's fastest at these tokens"})
        for asked, want in (("fp4-prompt", (32, False)), ("fp4-tile", (64, True)), ("fp4-wide", (64, True))):   # inter 128
            chosen = self.assemble(USE, {"prompt_items": asked})["experts"]
            self.assertEqual(chosen._prompt_items(4096, 8, 128, 256, 128, "fp4"), want, asked)
        # experts fp4-wide takes: the fp4 arithmetic, hidden and inter multiples of 256, from 16 routes an expert
        module._report = lambda device: None
        if experts.kernel is not None:
            for tokens, inter, arithmetic, want in ((256, 512, "fp4", (128, False)), (255, 512, "fp4", (64, True)),
                                                    (4096, 384, "fp4", (64, True)), (4096, 512, "fp4-row", (64, True))):
                self.assertEqual(experts._prompt_items(tokens, 8, 128, 256, inter, arithmetic), want)
        with self.assertRaisesRegex(Exception, "prompt_items"):
            self.assemble(USE, {"prompt_items": "wide"})
