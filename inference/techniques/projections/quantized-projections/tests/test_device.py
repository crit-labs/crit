"""quantized-projections' device form: stored BF16, FP8 and NVFP4 matrices multiply as their decoded values do, the
NVFP4 codes and scales round trip, and each row's result is the same alone and in a batch, on crit's kernels' paths
(built on this GPU, with the engine's tuning or the default knobs) and on the torch fallbacks; draft-only re-encoding
gives the FP64 codec's codes."""
import struct
from pathlib import Path
import unittest
import unittest.mock

from crit_plugins.testing import PluginTestCase
from crit_plugins.testing import long_call


def torch_rows(torch, rows, width=256, seed=21):
    return torch.randn(rows, width, generator=torch.Generator().manual_seed(seed)).cuda().to(torch.bfloat16)


def fp32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


class DeviceMatrixTests(PluginTestCase):
    def setUp(self):
        self.torch = __import__("torch") if self.device() else None
        if self.device() != "cuda":
            self.skipTest("FP8 and NVFP4 matrices multiply on CUDA (cuBLASLt)")
        import importlib
        from crit_plugins.assemble import load_module
        self.quantizers = importlib.import_module(
            load_module(self.registry()["quantized-projections"]).device_matrices.__package__ + ".quantizers")
        self.plugin = self.assemble()["projections"]
        g = self.torch.Generator().manual_seed(5)
        self.w = self.torch.randn(96, 256, generator=g).cuda() * 0.1
        self.x = self.torch.randn(7, 256, generator=g).cuda()

    def nvfp4_weight(self):
        """The weight as an NVFP4 checkpoint stores it (the device codec's own quantization)."""
        from crit_plugins.assemble import load_module
        codec = load_module(self.registry()["quantized-projections"]).device_matrices
        global_scale = 448.0 * 6.0 / float(self.w.abs().max())
        codes, scales = self.quantizers.nvfp4_rows(self.w, global_scale)
        linear = self.quantizers.from_blocked(scales, 96, 16)
        return codec, {"weight": codes.view(self.torch.uint8), "scale": linear.view(self.torch.uint8),
                       "global_scale": self.torch.tensor(global_scale), "input_scale": self.torch.tensor(448.0 * 6.0 / 4.0)}

    def mxfp8_weight(self):
        """The weight as an MXFP8 checkpoint stores it: E4M3 codes and one E8M0 exponent per 32 inputs (the block's
        amax over 448, rounded up to a power of two)."""
        torch = self.torch
        blocks = self.w.view(96, -1, 32)
        exponent = torch.ceil(torch.log2(blocks.abs().amax(-1) / 448)).clamp(-127, 127)
        codes = (blocks / torch.exp2(exponent)[..., None]).to(torch.float8_e4m3fn).view(96, 256)
        return {"weight": codes, "scale": (exponent + 127).to(torch.uint8)}

    def test_bf16_and_fp8_matrices_multiply_as_their_values(self):
        torch = self.torch
        bf16 = self.plugin.load({"weight": self.w}, "bf16")
        self.assertClose(self.plugin.matmul(self.x, bf16,
                                            prompt=long_call(self.x, self.plugin)).float().flatten().tolist(),
                         (self.x @ self.w.t()).flatten().tolist(), atol=0.05, rtol=0.02)
        scale = self.w.abs().amax(dim=1) / 448
        stored = (self.w / scale[:, None]).to(torch.float8_e4m3fn)
        x = torch.randn(40, 256, generator=torch.Generator().manual_seed(2)).cuda()
        exact = x.to(torch.bfloat16).double() @ (stored.double() * scale.double()[:, None]).t()
        for decode in ("prompt", "bf16"):
            plugin = self.assemble(options={"decode_activations": decode})["projections"]
            fp8 = plugin.load({"weight": stored, "scale": scale}, "fp8:channel")
            # Decode rows (up to 16): the prompt rows' E4M3 activations (at most a relative step of 1/16 per product),
            # or W8A16 (exact products in FP32 sums). Prompt rows: the E4M3 activations through cuBLASLt.
            prompt = plugin.matmul(x, fp8, torch.float32, prompt=long_call(x, plugin)).double()
            for rows, bound in ((7, 1e-5 if decode == "bf16" else 0.06), (16, 1e-5 if decode == "bf16" else 0.06),
                                (40, 0.06)):
                found = plugin.matmul(x[:rows], fp8, torch.float32, prompt=long_call(x[:rows], plugin)).double()
                self.assertLess(float((found - exact[:rows]).abs().max() / exact[:rows].abs().max()), bound,
                                (decode, rows))
                if decode == "prompt":   # the same quantized activations: decode and prompt rows differ in order only
                    self.assertLess(float((found - prompt[:rows]).abs().max() / prompt[:rows].abs().max()), 1e-5, rows)
            tensor = plugin.load({"weight": stored, "scale": scale.max()}, "fp8:tensor")
            self.assertEqual(tuple(plugin.matmul(self.x, tensor, prompt=long_call(self.x, plugin)).shape), (7, 96))
            self.assertEqual(plugin.facts()["decode_activations"], {"fp8": "fp8" if decode == "prompt" else "bf16"})
            self.assertIn(plugin.facts()["decode_paths"]["fp8"][0], ("mma_fp8", "mma", "dot", "gemv", "cublaslt", "torch"))

    def test_mxfp8_matrices_multiply_as_their_exact_values_in_decode_and_prompt_rows(self):
        torch = self.torch
        stored = self.mxfp8_weight()
        plugin = self.assemble()["projections"]
        m = plugin.load(stored, "mxfp8")
        from crit_plugins.assemble import load_module
        values = load_module(self.registry()["quantized-projections"]).device_matrices.dense(m).double()
        self.assertLess(float((values - self.w.double()).abs().max()), float(self.w.abs().max()) / 16)
        x = torch.randn(40, 256, generator=torch.Generator().manual_seed(3)).cuda().to(torch.bfloat16)
        exact = x.double() @ values.t()
        for rows in (1, 9, 16, 40):   # decode rows (W8A16 GEMV) and prompt rows (exact BF16 values, torch's GEMM)
            found = plugin.matmul(x[:rows], m, torch.float32, prompt=long_call(x[:rows], plugin)).double()
            self.assertLess(float((found - exact[:rows]).abs().max() / exact[:rows].abs().max()), 1e-5, rows)
        self.assertEqual(plugin.facts()["prompt_activations"], {"mxfp8": "bf16"})
        with self.assertRaisesRegex(ValueError, "E8M0 scales"):
            plugin.load({**stored, "scale": stored["scale"][:, :4]}, "mxfp8")

    def test_fp8_block_matrices_multiply_as_stored_on_fp8_block_rows(self):
        """fp8:block (an FP8 block checkpoint's 128 x 128 FP32 scales, rows off the blocks) loads as stored: W8A8
        against activations per 128 inputs, decode and prompt rows within E4M3's step of the exact product; with
        prompt_gemm provider the declared staged GEMM, each prompt row the bits of the row decoded and of the row
        alone; with auto the tensor-core GEMM within FP32 accumulation of the declared one."""
        torch = self.torch
        g = torch.Generator().manual_seed(8)
        w = torch.randn(200, 256, generator=g).cuda() * 0.1
        padded = torch.zeros(256, 256, device="cuda")
        padded[:200] = w
        scale = padded.view(2, 128, 2, 128).abs().amax((1, 3)) / 448
        codes = (w / scale.repeat_interleave(128, 0)[:200].repeat_interleave(128, 1)).to(torch.float8_e4m3fn)
        stored = {"weight": codes, "scale": scale, "block": (128, 128)}
        x = torch.randn(40, 256, generator=torch.Generator().manual_seed(9)).cuda().to(torch.bfloat16)
        from crit_plugins.assemble import load_module
        codec = load_module(self.registry()["quantized-projections"]).device_matrices
        found = {}
        for gemm in ("provider", "auto"):
            plugin = self.assemble(options={"prompt_gemm": gemm})["projections"]
            m = plugin.load(stored, "fp8:block")
            exact = x.double() @ codec.dense(m).double().t()
            rows = {n: plugin.matmul(x[:n], m, torch.float32,
                                     prompt=long_call(x[:n], plugin)) for n in (1, 8, 9, 16, 40)}
            for n, y in rows.items():
                self.assertLess(float((y.double() - exact[:n]).abs().max() / exact[:n].abs().max()), 0.06, (gemm, n))
            found[gemm] = rows
            self.assertEqual(plugin.facts()["prompt_kernels"]["fp8"],
                             ["fp8-block-rows gemm-staged" if gemm == "provider" else
                              "fp8-block-rows gemm-native-blocks"])
        staged = found["provider"]
        self.assertTrue(torch.equal(staged[40][:16], staged[16]))   # prompt rows: the decode rows' bits
        self.assertTrue(torch.equal(staged[40][:1], staged[1]) and torch.equal(staged[16][:8], staged[8]))
        native = found["auto"][40].double()
        self.assertLess(float((native - staged[40].double()).abs().max() / staged[40].abs().max()), 1e-5)
        with self.assertRaisesRegex(ValueError, "FP32 scales"):
            self.plugin.load({**stored, "scale": scale[:1]}, "fp8:block")

    def test_fp8_block_layout_visit_keeps_every_rows_bits(self):
        """fp8_block_layout visit: an fp8:block matrix's codes stored once in the visit order give the plain layout's
        bits on its decode rows and its staged prompt GEMM; on the native prompt GEMM (prompt_gemm auto) the matrix
        stays plain."""
        torch = self.torch
        g = torch.Generator().manual_seed(18)
        scale = (torch.rand(2, 5, generator=g) * 1e-3 + 1e-4).cuda()   # 128 x 128 blocks, K of 20 blocks of 32
        codes = (torch.randn(200, 640, generator=g) * 50).clamp(-440, 440).cuda().to(torch.float8_e4m3fn)
        stored = {"weight": codes, "scale": scale, "block": (128, 128)}
        x = torch.randn(40, 640, generator=torch.Generator().manual_seed(19)).cuda().to(torch.bfloat16)
        outs = {}
        for layout in ("plain", "visit"):
            plugin = self.assemble(options={"prompt_gemm": "provider", "fp8_block_layout": layout})["projections"]
            m = plugin.load(stored, "fp8:block")
            self.assertEqual(m.layout, layout)
            outs[layout] = {n: plugin.matmul(x[:n], m, torch.float32,
                                             prompt=long_call(x[:n], plugin)) for n in (1, 8, 9, 40)}
        for n in outs["plain"]:
            self.assertTrue(torch.equal(outs["plain"][n].view(torch.int32), outs["visit"][n].view(torch.int32)), n)
        native = self.assemble(options={"prompt_gemm": "auto", "fp8_block_layout": "visit"})["projections"]
        self.assertEqual(native.load(stored, "fp8:block").layout, "plain")

    def test_prompt_gemm_auto_follows_the_sweeps_report_and_keeps_its_rule_without_one(self):
        """prompt_gemm auto (_auto_gemm on crit_kernels.select): without a report for the shape the measured rule
        (NATIVE_AUTO: native for every kind); with one, native where the native GEMM's tuned times are no slower than
        its yardstick library's over the counts both timed, provider where the library was faster; a matrix loads
        with what it picked."""
        torch = self.torch
        from crit_plugins.assemble import load_module
        codec = load_module(self.registry()["quantized-projections"]).device_matrices
        device = torch.device("cuda")
        kind = codec._auto_kind("fp8:channel", "nvfp4", "bf16", "fp8", "bf16")
        self.assertEqual(kind, "fp8_rows")
        saved = codec._report
        try:
            codec._report = lambda name: None
            self.assertEqual(codec._auto_gemm(kind, 96, 256, device), "native")
            for library, picked in ((50.0, "native"), (5.0, "provider")):
                report = {"structures": {"gemm-native-channel": [
                    {"shape": {"N": 96, "K": 256}, "rows": r, "tuned_us": 10.0, "library_us": library}
                    for r in (128, 512)]}}
                codec._report = lambda name, report=report: ({}, report) if name == "fp8-block-rows" else None
                self.assertEqual(codec._auto_gemm(kind, 96, 256, device), picked, library)
                self.assertEqual(codec._auto_gemm(kind, 192, 256, device), "native")   # another shape: the rule
            scale = self.w.abs().amax(dim=1) / 448
            stored = (self.w / scale[:, None]).to(torch.float8_e4m3fn)
            plugin = self.assemble(options={"prompt_gemm": "auto"})["projections"]
            m = plugin.load({"weight": stored, "scale": scale}, "fp8:channel")
            self.assertEqual(m.gemm, "provider")   # the last report: the library was faster at this shape
        finally:
            codec._report = saved

    def test_w4a4_decode_rows_take_the_prompt_rows_activations_unless_decode_bf16(self):
        torch = self.torch
        codec, stored = self.nvfp4_weight()
        x = torch.randn(40, 256, generator=torch.Generator().manual_seed(4)).cuda().to(torch.bfloat16)
        found = {}
        for decode in ("prompt", "bf16"):
            plugin = self.assemble(options={"decode_activations": decode})["projections"]
            m = plugin.load(stored, "nvfp4")
            self.assertNotIn("scale_rows", m.tensors)   # the decode GEMV reads the blocked scales: no second copy
            values = codec.dense(m).double()
            weight_only = x.double() @ values.t()
            found[decode] = [plugin.matmul(x[:rows], m, torch.float32,
                                           prompt=long_call(x[:rows], plugin)).double() for rows in (1, 16, 40)]
            self.assertEqual(plugin.facts()["decode_activations"], {"nvfp4": "nvfp4" if decode == "prompt" else "bf16"})
            self.assertEqual(plugin.facts()["prompt_activations"], {"nvfp4": "stored"})
        prompt = found["prompt"][2]
        for rows, a, b in zip((1, 16), found["prompt"], found["bf16"]):
            # prompt: the same NVFP4 activations as the prompt rows, the sums in another order; bf16: weight only
            self.assertLess(float((a - prompt[:rows]).abs().max() / prompt[:rows].abs().max()), 1e-5, rows)
            self.assertLess(float((b - weight_only[:rows]).abs().max() / weight_only[:rows].abs().max()), 1e-5, rows)
            self.assertGreater(float((a - weight_only[:rows]).abs().max() / weight_only[:rows].abs().max()), 1e-4)
        self.assertTrue(torch.equal(found["prompt"][2], found["bf16"][2]))   # prompt rows: W4A4 either way

    def test_nvfp4_codes_and_scales_round_trip_and_multiply_as_their_values(self):
        codec, stored = self.nvfp4_weight()
        m = self.plugin.load(stored, "nvfp4")
        values = codec.dense(m)
        self.assertLess(float((values - self.w).abs().max()), float(self.w.abs().max()) / 6 + 1e-6)
        # Prompt rows: the activations as matmul encodes them, decoded: the product of the two decoded operands.
        x = self.torch.randn(20, 256, generator=self.torch.Generator().manual_seed(7)).cuda().to(self.torch.bfloat16)
        codes, scales = self.quantizers.nvfp4_rows(x, m.tensors["input_scale"])
        decoded = (self.quantizers.decode_e2m1(codes.view(self.torch.uint8)).view(20, -1, 16)
                   * self.quantizers.from_blocked(scales, 20, 16).float()[..., None]).reshape(20, 256) / m.tensors["input_scale"]
        exact = decoded @ values.t()
        found = self.plugin.matmul(x, m, prompt=long_call(x, self.plugin)).float()
        self.assertLess(float((found - exact).abs().max() / exact.abs().max()), 0.01)

    def test_a_row_keeps_its_bits_alone_and_among_up_to_16_rows_in_every_format(self):
        torch = self.torch
        codec, stored = self.nvfp4_weight()
        scale = self.w.abs().amax(dim=1) / 448
        fp8 = (self.w / scale[:, None]).to(torch.float8_e4m3fn)
        weight_only = self.assemble(options={"activations": "bf16"})["projections"]
        stored_rows = self.assemble(options={"decode_activations": "bf16"})["projections"]
        matrices = [(self.plugin, self.plugin.load({"weight": self.w}, "bf16")),
                    (self.plugin, self.plugin.load({"weight": fp8, "scale": scale}, "fp8:channel")),
                    (self.plugin, self.plugin.load({"weight": fp8, "scale": scale.max()}, "fp8:tensor")),
                    (self.plugin, self.plugin.load(self.mxfp8_weight(), "mxfp8")),
                    (self.plugin, self.plugin.load(stored, "nvfp4")),
                    (weight_only, weight_only.load(stored, "nvfp4")),
                    (stored_rows, stored_rows.load({"weight": fp8, "scale": scale}, "fp8:channel")),
                    (stored_rows, stored_rows.load(stored, "nvfp4"))]
        x = torch.randn(16, 256, generator=torch.Generator().manual_seed(12)).cuda().to(torch.bfloat16)
        for plugin, m in matrices:
            most = min(16, plugin.facts()["row_invariance"]["rows"])   # past 16: test_tiles
            self.assertIn(most, (8, 16))
            for out_dtype in (None, torch.float32):
                alone = [plugin.matmul(x[r:r + 1].clone(), m, out_dtype,
                                       prompt=long_call(x[r:r + 1].clone(), plugin))[0] for r in range(most)]
                for rows in range(2, most + 1):
                    batch = plugin.matmul(x[:rows], m, out_dtype, prompt=long_call(x[:rows], plugin))
                    for r in range(rows):
                        self.assertTrue(torch.equal(batch[r], alone[r]),
                                        (m.format, m.activations, m.decode, rows, r, out_dtype))

    def test_fixed_tiles_keep_prompt_rows_bits_and_the_facts_say_so(self):
        torch = self.torch
        codec, stored = self.nvfp4_weight()
        plugin = self.assemble(options={"activations": "bf16", "prompt_gemm": "fixed_tiles"})["projections"]
        x = torch.randn(300, 256, generator=torch.Generator().manual_seed(13)).cuda().to(torch.bfloat16)
        loaded = plugin.load({"weight": self.w}, "bf16"), plugin.load(stored, "nvfp4")
        for m in loaded:
            whole = plugin.matmul(x, m, prompt=True)
            for first, rows in ((0, 17), (7, 40), (100, 200)):
                self.assertTrue(torch.equal(plugin.matmul(x[first:first + rows].clone(), m, prompt=True),
                                            whole[first:first + rows]), (m.format, first, rows))
        took = min(map(plugin.call_rows, loaded))   # 64 on mma-rows' tile
        self.assertEqual(plugin.facts()["row_invariance"], {"rows": took, "prompt_rows": True, "prompt_exact": False})
        # One matrix through cuBLAS for its prompt rows, and the facts no longer promise them.
        mixed = self.assemble(options={"activations": "bf16", "prompt_gemm": "fixed_tiles",
                                       "prompt_roles": "gate_up=fp8"})["projections"]
        mixed.load(stored, "nvfp4")
        self.assertTrue(mixed.facts()["row_invariance"]["prompt_rows"])
        mixed.load(stored, "nvfp4", role="gate_up")
        self.assertEqual(mixed.facts()["row_invariance"], {"rows": took, "prompt_rows": False, "prompt_exact": False})

    def test_a_matrix_of_the_wrong_shape_is_refused(self):
        with self.assertRaisesRegex(ValueError, "one scale per output row"):
            self.plugin.load({"weight": self.w.to(self.torch.float8_e4m3fn), "scale": self.torch.ones(3)}, "fp8:channel")
        with self.assertRaisesRegex(ValueError, "multiples of 16, not 40 x 256"):   # at load, not at the first matmul
            self.plugin.load({"weight": self.w[:40].to(self.torch.float8_e4m3fn), "scale": self.torch.ones(40)},
                             "fp8:channel")
        with self.assertRaisesRegex(ValueError, "is bf16, fp8:channel, fp8:tensor, mxfp8, nvfp4"):
            self.plugin.load({"weight": self.w}, "int3")
        codec, stored = self.nvfp4_weight()
        with self.assertRaisesRegex(ValueError, "one global scale or one per row, not 3"):
            self.plugin.load({**stored, "global_scale": self.torch.ones(3)}, "nvfp4")
        with self.assertRaisesRegex(ValueError, "one input scale, not 2"):
            self.plugin.load({**stored, "input_scale": self.torch.ones(2)}, "nvfp4")

    def test_matrices_land_on_the_engine_device_whatever_device_their_tensors_are_on(self):
        class Context:
            device = "cuda"
        plugin = self.assemble(context=Context())["projections"]
        codec, stored = self.nvfp4_weight()
        for m in (plugin.load({"weight": self.w.cpu()}, "bf16"),
                  plugin.load({k: v.cpu() for k, v in stored.items()}, "nvfp4")):
            self.assertTrue(all(t.is_cuda for t in m.tensors.values() if hasattr(t, "is_cuda")), m.format)
            self.assertEqual(tuple(plugin.matmul(self.x, m, prompt=long_call(self.x, plugin)).shape), (7, 96))

    def test_weight_only_nvfp4_multiplies_16_bit_activations_by_the_stored_values(self):
        # activations bf16: the GEMV (up to 8 rows) and the decoded GEMM (more) both give x times the stored values.
        plugin = self.assemble(options={"activations": "bf16"})["projections"]
        codec, stored = self.nvfp4_weight()
        m = plugin.load(stored, "nvfp4")
        values = codec.dense(m)
        x = self.torch.randn(20, 256, generator=self.torch.Generator().manual_seed(9)).cuda().to(self.torch.bfloat16)
        for rows in (1, 2, 5, 8, 9, 20):
            exact = x[:rows].float() @ values.t()
            found = plugin.matmul(x[:rows], m, prompt=long_call(x[:rows], plugin)).float()
            self.assertLess(float((found - exact).abs().max() / exact.abs().max()), 1e-2, rows)
        # A decode row is the same alone and among up to 8 (the GEMV's order does not depend on the row count).
        batch = plugin.matmul(x[:8], m, prompt=long_call(x[:8], plugin))
        for t in range(8):
            self.assertTrue(bool((plugin.matmul(x[t:t + 1], m,
                                                prompt=long_call(x[t:t + 1], plugin)) == batch[t:t + 1]).all()), t)

    def test_weight_only_nvfp4_prompt_rows_differ_from_decode_rows_in_summation_order_only(self):
        # The prompt rows multiply e2m1 x scale (exact in BF16) and apply the inverse global scale to the FP32 sums,
        # as the decode GEMV does: a row's FP32 result in a 17-row call is within FP32 rounding of the row alone.
        torch = self.torch
        codec, stored = self.nvfp4_weight()
        for options in ({"activations": "bf16"}, {"activations": "bf16", "prompt_gemm": "fixed_tiles"}):
            plugin = self.assemble(options=options)["projections"]
            m = plugin.load(stored, "nvfp4")
            x = torch.randn(17, 256, generator=torch.Generator().manual_seed(14)).cuda().to(torch.bfloat16)
            prompt = plugin.matmul(x, m, torch.float32, prompt=long_call(x, plugin))
            decode = torch.cat([plugin.matmul(x[r:r + 1], m, torch.float32,
                                              prompt=long_call(x[r:r + 1], plugin)) for r in range(17)])
            self.assertLess(float((prompt - decode).abs().max() / decode.abs().max()), 1e-5, options)

    def test_decode_rows_caps_the_rows_a_decode_call_takes_and_the_facts_promise(self):
        torch = self.torch
        codec, stored = self.nvfp4_weight()
        plugin = self.assemble(options={"decode_rows": 8, "gemv": "native"})["projections"]   # the tile: test_tiles
        m = plugin.load(stored, "nvfp4")
        self.assertEqual((plugin.call_rows(m), plugin.facts()["row_invariance"]["rows"]), (8, 8))
        for weight_only in (plugin.load({"weight": self.w}, "bf16"),
                            self.assemble(options={"decode_rows": 12, "activations": "bf16"})["projections"].load(
                                stored, "nvfp4")):
            self.assertEqual(weight_only.decode_rows, 8 if weight_only.format == "bf16" else 12)
        x = torch.randn(20, 256, generator=torch.Generator().manual_seed(15)).cuda().to(torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "a decode call of 9 rows, past the 8"):
            plugin.matmul(x[:9], m, prompt=False)
        from crit_plugins.assemble import load_module
        matrices = load_module(self.registry()["quantized-projections"]).device_matrices
        self.assertTrue(torch.equal(plugin.matmul(x, m, prompt=True), m.paths["prompt"][-1].run(x, m, None)))
        for rows in (7, 65):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "8 to 64 rows"):
                matrices.load(stored, "nvfp4", "cuda", decode_rows=rows)

    def test_fixed_tile_prompt_gemms_give_a_row_the_same_result_whatever_rows_share_them(self):
        plugin = self.assemble(options={"activations": "bf16", "prompt_gemm": "fixed_tiles"})["projections"]
        codec, stored = self.nvfp4_weight()
        m = plugin.load(stored, "nvfp4")
        values = codec.dense(m)
        torch = self.torch
        # 45,056 rows of a 96-row matrix fill 352 large tiles, the large one on a device of up to 176 multiprocessors;
        # the slices below fill too few and take the small one: the switch keeps every row's order.
        rows_all = 45056
        x = torch.randn(rows_all, 256, generator=torch.Generator().manual_seed(4)).cuda().to(torch.bfloat16)
        batch = plugin.matmul(x, m, prompt=long_call(x, plugin))
        exact = x.float() @ values.t()
        self.assertLess(float((batch.float() - exact).abs().max() / exact.abs().max()), 1e-2)
        for first, rows in ((0, 17), (17, 40), (300, 700), (rows_all - 17, 17)):
            self.assertTrue(torch.equal(plugin.matmul(x[first:first + rows], m,
                                                      prompt=long_call(x[first:first + rows], plugin)), batch[first:first + rows]),
                            (first, rows))
        with self.assertRaises(ValueError):
            self.assemble(options={"activations": "bf16", "prompt": "fp8", "prompt_gemm": "fixed_tiles"})

    def test_prompt_roles_pick_a_matrix_s_prompt_arithmetic_by_its_role(self):
        options = {"activations": "bf16", "prompt": "fp16_acc", "prompt_roles": "gate_up=fp8, down=bf16"}
        plugin = self.assemble(options=options)["projections"]
        codec, stored = self.nvfp4_weight()
        torch = self.torch
        x = torch.randn(20, 256, generator=torch.Generator().manual_seed(6)).cuda().to(torch.bfloat16)
        exact = x.float() @ codec.dense(plugin.load(stored, "nvfp4")).t()
        for role, arith in (("gate_up", "fp8"), ("down", "bf16"), ("qkv", "fp16_acc"), (None, "fp16_acc")):
            m = plugin.load(stored, "nvfp4", role=role)
            self.assertEqual(m.prompt, arith, role)
            found = plugin.matmul(x, m, prompt=long_call(x, plugin)).float()
            self.assertLess(float((found - exact).abs().max() / exact.abs().max()), 5e-2, role)
        self.assertEqual(plugin.facts()["prompt_activations"]["nvfp4_by_role"], {"gate_up": "fp8", "down": "bf16"})
        with self.assertRaises(ValueError):
            self.assemble(options={"activations": "bf16", "prompt_roles": "gate_up=fp4"})

    def native_module(self):
        import importlib
        from crit_plugins.assemble import load_module
        matrices = load_module(self.registry()["quantized-projections"]).device_matrices
        return importlib.import_module(matrices.__package__ + ".device_nvfp4")

    def paths(self):
        """The decode-row paths this machine has: crit's kernel decode-gemv's CUDA and Triton GEMVs where it builds
        here, and always the torch fallback."""
        device_nvfp4 = self.native_module()
        found = ["fallback"]
        if device_nvfp4.native("cuda") is not None:
            found += ["native", "triton"]
        return device_nvfp4, found

    def load_on(self, path, stored, options=None):
        """A weight-only NVFP4 matrix loaded on one decode-row path (the fallback: as if no crit kernel were here)."""
        device_nvfp4 = self.native_module()
        plugin = self.assemble(options={"activations": "bf16", "gemv": "triton" if path == "triton" else "native",
                                        **(options or {})})["projections"]
        if path != "fallback":
            return plugin, plugin.load(stored, "nvfp4")
        from unittest.mock import patch
        with patch.object(device_nvfp4, "kernel", lambda name: None):   # as if no crit kernel were here
            return plugin, plugin.load(stored, "nvfp4")

    def test_every_gemv_path_multiplies_by_the_stored_values_and_keeps_a_row_s_bits_alone_and_batched(self):
        torch = self.torch
        device_nvfp4, paths = self.paths()
        codec, stored = self.nvfp4_weight()
        x = torch.randn(16, 256, generator=torch.Generator().manual_seed(8)).cuda().to(torch.bfloat16)
        found = {}
        for path in paths:
            plugin, m = self.load_on(path, stored)
            self.assertEqual((m.native is not None, m.triton is not None), (path == "native", path == "triton"))
            self.assertEqual(m.decode_rows, 8 if path == "triton" else 16)
            exact = x[:8].float() @ codec.dense(m).t()
            for dtype in (None, torch.float32):
                batch = plugin.matmul(x[:8], m, dtype, prompt=long_call(x[:8], plugin))
                for rows in (1, 3, 8, *((12, 16) if path != "triton" else ())):
                    for r in range(rows):
                        alone = plugin.matmul(x[r:r + 1].clone(), m, dtype,
                                              prompt=long_call(x[r:r + 1].clone(), plugin))
                        self.assertTrue(torch.equal(alone[0], plugin.matmul(x[:rows], m, dtype,
                                                                            prompt=long_call(x[:rows], plugin))[r]), (path, rows, r))
                self.assertLess(float((batch.float() - exact).abs().max() / exact.abs().max()), 1e-2, path)
            found[path] = plugin.matmul(x[:8], m, torch.float32, prompt=long_call(x[:8], plugin))
            # 16-bit FP16 activations, a misaligned view and an output of another dtype take the same path.
            wide = torch.zeros(3, 260, dtype=torch.bfloat16, device="cuda")   # rows 8 bytes off 16-byte boundaries
            wide[:, 4:] = x[:3]
            t = m.tensors
            self.assertTrue(torch.equal(device_nvfp4.gemv(wide[:, 4:], t["codes"], t["scale"], t["inverse"],
                                                          native=m.native, triton=m.triton),
                                        device_nvfp4.gemv(x[:3], t["codes"], t["scale"], t["inverse"],
                                                          native=m.native, triton=m.triton)), path)
            half = device_nvfp4.gemv(x[:2].half(), t["codes"], t["scale"], t["inverse"], dtype=torch.float16,
                                     native=m.native, triton=m.triton)
            self.assertEqual(half.dtype, torch.float16)
        # All in FP32, in other orders: within FP32 rounding of each other.
        for path in paths[1:]:
            self.assertLess(float((found[path] - found["fallback"]).abs().max() / found["fallback"].abs().max()),
                            1e-5, path)

    def test_the_fallback_decoders_give_the_kernel_s_bits(self):
        torch = self.torch
        device_nvfp4, paths = self.paths()
        g = torch.Generator().manual_seed(5)
        codes = torch.randint(0, 256, (96, 128), generator=g, dtype=torch.uint8).cuda()
        scales = (torch.rand(96, 16, generator=g) * 4 + 0.01).to(torch.float8_e4m3fn).cuda()
        inverse = (torch.rand(96, generator=g) + 0.5).cuda() / 64
        factor = inverse / device_nvfp4.row_scales(scales, inverse)
        values = device_nvfp4._values(codes, scales, None, torch.float64) * inverse.double()[:, None]
        for dtype in (torch.bfloat16, torch.float16):
            out = device_nvfp4.decode(codes, scales, inverse, torch.empty(96, 256, dtype=dtype, device="cuda"))
            # e2m1 * scale * inverse rounded once: within half a 16-bit step of the exact value
            self.assertTrue(bool(((out.double() - values).abs() <= values.abs() * 2.0 ** -8 * 1.01 + 1e-7).all()), dtype)
        from unittest.mock import patch
        found = {}
        for path in ("kernel", "fallback")[0 if "native" in paths else 1:]:
            with patch.object(device_nvfp4, "kernel", device_nvfp4.kernel if path == "kernel" else lambda name: None):
                found[path] = (device_nvfp4.decode(codes, scales, inverse,
                                                   torch.empty(96, 256, dtype=torch.bfloat16, device="cuda")),
                               device_nvfp4.decode_fp8(codes, scales, factor,
                                                       torch.empty(96, 256, dtype=torch.float8_e4m3fn, device="cuda")))
        if "kernel" in found:
            for a, b in zip(found["kernel"], found["fallback"]):
                self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))

    def test_the_facts_name_the_load_kernels_and_where_they_came_from(self):
        from crit_plugins import kernels
        codec, stored = self.nvfp4_weight()
        plugin = self.assemble(options={"activations": "bf16", "prompt_gemm": "fixed_tiles"})["projections"]
        m = plugin.load(stored, "nvfp4")
        plugin.matmul(torch_rows(self.torch, 20), m, prompt=long_call(torch_rows(self.torch, 20), plugin))
        record = kernels.loaded()
        for name in ("decode-gemv", "fixed-tile-gemm"):
            self.assertIn(name, record)
            self.assertIn(record[name]["source"], ("tuned", "built", "fallback"))
            if record[name]["source"] != "fallback":   # built with the engine's tuning for the kernel or a shipped one
                tuning, shipped = kernels.tuning_file(name), record[name].get("shipped")
                self.assertEqual(record[name]["source"], "tuned" if tuning or shipped else "built", record[name])
                self.assertTrue(shipped is None or Path(shipped).is_file(), record[name])
                self.assertEqual(record[name].get("tuning"), str(tuning) if tuning else None)
            self.assertIn("quantized-projections", record[name]["plugins"])

    def test_weight_only_prompt_rows_run_in_the_chosen_arithmetic(self):
        # fp16_acc: FP16 values and sums (a relative step of 1/1024 per term); fp8: E4M3 weights and activation rows
        # (3 mantissa bits each, about 6% per product at worst); decode rows stay on the GEMV either way.
        codec, stored = self.nvfp4_weight()
        x = self.torch.randn(20, 256, generator=self.torch.Generator().manual_seed(9)).cuda().to(self.torch.bfloat16)
        for prompt, bound, dtype in (("fp16_acc", 1e-2, self.torch.float16), ("fp8", 0.08, self.torch.bfloat16)):
            plugin = self.assemble(options={"activations": "bf16", "prompt": prompt})["projections"]
            m = plugin.load(stored, "nvfp4")
            exact = x.float() @ codec.dense(m).t()
            found = plugin.matmul(x, m, prompt=long_call(x, plugin))
            self.assertEqual(found.dtype, dtype, prompt)
            self.assertLess(float((found.float() - exact).abs().max() / exact.abs().max()), bound, prompt)
            one = plugin.matmul(x[:1], m, prompt=long_call(x[:1], plugin)).float()
            self.assertLess(float((one - exact[:1]).abs().max() / exact[:1].abs().max()), 1e-2, prompt)

    def test_weight_only_fp8_prompt_rows_are_quantized_in_one_kernel_with_the_same_bits(self):
        codec, stored = self.nvfp4_weight()
        x = self.torch.randn(200, 256, generator=self.torch.Generator().manual_seed(9)).cuda().to(self.torch.bfloat16)
        x[3] = 0
        for gemm in ("native", "provider"):
            plugin = self.assemble(options={"activations": "bf16", "prompt": "fp8", "prompt_gemm": gemm})["projections"]
            m = plugin.load(stored, "nvfp4")
            found = plugin.matmul(x, m, prompt=long_call(x, plugin))
            with unittest.mock.patch.dict(m.modules, {"quantize": None}):   # torch's operations
                want = plugin.matmul(x, m, prompt=long_call(x, plugin))
            self.assertTrue(self.torch.equal(found, want), gemm)

    def test_it_reports_the_prompt_activations_of_what_it_loaded(self):
        codec, stored = self.nvfp4_weight()
        assembly = self.assemble(options={"activations": "bf16", "prompt": "fp16_acc"})
        plugin = assembly["projections"]
        facts = plugin.facts()
        self.assertTrue(facts.pop("fusion")["on"])   # the fused calls' hooks, on by default (option fusion)
        self.assertEqual(facts, {"row_invariance": {"rows": 16, "prompt_rows": False, "prompt_exact": False}})
        plugin.load(stored, "nvfp4")
        self.assertEqual(plugin.facts()["prompt_activations"], {"nvfp4": "fp16_acc"})
        self.assertEqual(assembly.facts()["prompt_activations"], {"nvfp4": "fp16_acc"})
        w4a4 = self.assemble()["projections"]
        w4a4.load(stored, "nvfp4")
        self.assertEqual(w4a4.facts()["prompt_activations"], {"nvfp4": "stored"})

    def test_a_matrix_stored_without_an_input_scale_beside_w4a4_ones_multiplies_weight_only(self):
        # a mixed checkpoint's W4A16 group: no calibrated activation scale, so its 16-bit activations multiply the
        # stored values, the activations it is stored for ("stored"); its role is named under nvfp4_weight_only
        codec, stored = self.nvfp4_weight()
        plugin = self.assemble()["projections"]
        plugin.load(stored, "nvfp4", role="gate_up")
        weight_only = {k: v for k, v in stored.items() if k != "input_scale"}
        m = plugin.load(weight_only, "nvfp4", role="qkv")
        x = self.torch.randn(5, 256, generator=self.torch.Generator().manual_seed(8)).cuda().to(self.torch.bfloat16)
        exact = x.float() @ codec.dense(m).t()
        for rows in (x[:1], x):
            found = plugin.matmul(rows, m, prompt=long_call(rows, plugin)).float()
            want = exact[:len(rows)]
            self.assertLess(float((found - want).abs().max() / want.abs().max()), 5e-2, len(rows))
        facts = plugin.facts()
        self.assertEqual((facts["prompt_activations"], facts["nvfp4_weight_only"]), ({"nvfp4": "stored"}, ["qkv"]))

    def test_matrices_stacked_by_rows_keep_each_ones_global_scale(self):
        codec, first = self.nvfp4_weight()
        second = {**first, "global_scale": first["global_scale"] * 4}
        stacked = {"weight": self.torch.cat([first["weight"], second["weight"]]),
                   "scale": self.torch.cat([first["scale"], second["scale"]]),
                   "global_scale": self.torch.cat([first["global_scale"].expand(96), second["global_scale"].expand(96)]),
                   "input_scale": first["input_scale"]}
        for activations in ("nvfp4", "bf16"):
            plugin = self.assemble(options={"activations": activations})["projections"]
            x = self.x.to(self.torch.bfloat16)
            together = plugin.matmul(x, plugin.load(stacked, "nvfp4"), prompt=long_call(x, plugin)).float()
            apart = self.torch.cat([plugin.matmul(x, plugin.load(first, "nvfp4"), prompt=long_call(x, plugin)),
                                    plugin.matmul(x, plugin.load(second, "nvfp4"),
                                                  prompt=long_call(x, plugin))], dim=1).float()
            self.assertLess(float((together - apart).abs().max()), float(apart.abs().max()) * 1e-2, activations)

    def test_a_projection_captures_in_a_cuda_graph(self):
        # No host copy per call: a step multiplying through the plugin replays from a graph.
        torch = self.torch
        codec, stored = self.nvfp4_weight()
        for activations in ("nvfp4", "bf16"):
            plugin = self.assemble(options={"activations": activations})["projections"]
            m = plugin.load(stored, "nvfp4")
            x = self.x[:1].to(torch.bfloat16).clone()
            eager = plugin.matmul(x, m, prompt=long_call(x, plugin))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                plugin.matmul(x, m, prompt=long_call(x, plugin))
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = plugin.matmul(x, m, prompt=long_call(x, plugin))
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(bool((out == eager).all()), activations)


class DraftEncodingTests(PluginTestCase):
    """Draft-only re-encoding: torch operations at load that give nvfp4.py's codes and scales exactly (on CUDA, or
    torch's CPU without it), the matrix multiplies as the codec's values, and the facts record each group."""

    def setUp(self):
        self.where = self.device()
        import torch
        from crit_plugins.assemble import load_module
        self.torch = torch
        module = load_module(self.registry()["quantized-projections"])
        self.matrices, self.reencoding, self.codec = module.device_matrices, module.reencoding, module.nvfp4

    def weight(self):
        """40 x 96 BF16 values: g = 2^10 exactly (amax 2.625), a block of E2M1 ties (6, then every midpoint, both
        signs), two blocks whose scale ties between E4M3 neighbours, a zero block with a negative zero, the rest
        random."""
        torch = self.torch
        unit = 2.0 ** -10
        w = torch.randn(40, 96, generator=torch.Generator().manual_seed(3)) * 0.05
        w[0, :16] = 0
        w[0, 5] = 2.625
        ties = [6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0]
        w[1, :16] = torch.tensor(ties) * unit
        w[2, :16] = torch.tensor([6.375] + [1.0] * 15) * unit    # scale 1.0625: ties 1.0 and 1.125, even code 56
        w[2, 16:32] = torch.tensor([7.125] + [-1.0] * 15) * unit  # scale 1.1875: ties 1.125 and 1.25, even code 58
        w[3, :16] = 0
        w[3, 7] = -0.0
        w = w.to(torch.bfloat16)
        self.assertEqual(float(w[2, 0]), 6.375 * unit)
        return w

    def rows(self, values):
        return [[float(v) for v in row] for row in values.double().cpu().tolist()]

    def test_nvfp4_re_encoding_gives_the_codec_s_codes_and_scales_from_bf16_and_fp8(self):
        torch = self.torch
        w = self.weight()
        scale = (w.float().abs().amax(dim=1) / 448).clamp(min=1e-8)
        fp8 = (w.float() / scale[:, None]).to(torch.float8_e4m3fn)
        for stored, format, values in (({"weight": w}, "bf16", w.double()),
                                       ({"weight": fp8, "scale": scale}, "fp8:channel",
                                        fp8.double() * scale.double()[:, None]),
                                       ({"weight": fp8, "scale": scale.max()}, "fp8:tensor",
                                        fp8.double() * float(scale.max()))):
            found, kind = self.reencoding.reencode(stored, format, "nvfp4", self.where)
            self.assertEqual(kind, "nvfp4")
            g = float(found["global_scale"])
            amax = float(values.abs().max())
            self.assertEqual(g, fp32(self.codec.global_scale([amax])), format)
            codes, scales = found["weight"].cpu().tolist(), found["scale"].cpu().tolist()
            for n, row in enumerate(self.rows(values)):
                want_codes, want_scales = self.codec.quantize_row(row, g)
                self.assertEqual(bytes(codes[n]), self.codec.pack(want_codes), (format, n))
                self.assertEqual(bytes(scales[n]), bytes(want_scales), (format, n))
            if format == "bf16":
                self.assertEqual(g, 1024.0)
                self.assertEqual(scales[1][0], 56)                       # 6 * 2^-10 * g / 6 = 1.0 exactly
                self.assertEqual(scales[2][:2], [56, 58])                # the E4M3 ties go to the even code
                self.assertEqual(codes[1][:8], list(self.codec.pack(
                    [7, 0, 2, 2, 4, 4, 6, 6, 0, 10, 10, 12, 12, 14, 14, 0])))  # E2M1 ties to even, both signs
                self.assertEqual(codes[3][:8], [0] * 8)                   # a zero block: no negative-zero codes

    def test_fp8_re_encoding_gives_e4m3_codes_and_a_row_scale(self):
        torch = self.torch
        w = self.weight()
        found, kind = self.reencoding.reencode({"weight": w}, "bf16", "fp8", self.where)
        self.assertEqual(kind, "fp8:channel")
        codes, scale = found["weight"].view(torch.uint8).cpu().tolist(), found["scale"].cpu().tolist()
        for n, row in enumerate(self.rows(w)):
            amax = max(abs(v) for v in row)
            self.assertEqual(scale[n], fp32(amax / 448) if amax else 1.0, n)
            self.assertEqual(codes[n], [self.codec.e4m3_encode(v / scale[n]) for v in row], n)

    def test_re_encoding_refuses_what_it_cannot_shrink(self):
        torch = self.torch
        w = self.weight()
        with self.assertRaisesRegex(ValueError, "does not re-encode to fp8"):
            self.reencoding.reencode({"weight": w[:, :32].to(torch.uint8), "scale": torch.ones(40, 2)}, "nvfp4", "fp8")
        with self.assertRaisesRegex(ValueError, "re-encodes to nvfp4, fp8, not 'int4'"):
            self.reencoding.reencode({"weight": w}, "bf16", "int4")
        with self.assertRaisesRegex(ValueError, "multiple of 16 columns"):
            self.reencoding.reencode({"weight": w[:, :40]}, "bf16", "nvfp4")
        bad = w.clone()
        bad[4, 4] = float("inf")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.reencoding.reencode({"weight": bad}, "bf16", "nvfp4")

    def test_a_draft_only_matrix_multiplies_as_its_codec_values_and_the_facts_record_the_group(self):
        torch = self.torch
        w = self.weight().to(self.where)
        plugin = self.assemble(options={"activations": "nvfp4"})["projections"]
        m = plugin.load({"weight": w}, "bf16", role="mtp.gate_up", encode="nvfp4")
        plugin.load({"weight": w}, "bf16", role="mtp.gate_up", encode="nvfp4")
        head = plugin.load({"weight": w[:32]}, "bf16", role="draft_head", encode="fp8")   # cuBLASLt: rows % 16
        self.assertEqual((m.format, m.activations), ("nvfp4", "bf16"))   # W4A16: no calibrated activation scale
        x = torch.randn(9, 96, generator=torch.Generator().manual_seed(2)).to(self.where).to(torch.bfloat16)
        exact = x.double() @ self.matrices.dense(m).double().t()
        found = plugin.matmul(x, m, prompt=long_call(x, plugin)).double()
        self.assertLess(float((found - exact).abs().max() / exact.abs().max()), 1e-2)
        for rows in (2, 5, 8):
            batch = plugin.matmul(x[:rows], m, prompt=long_call(x[:rows], plugin))
            for r in range(rows):
                self.assertTrue(torch.equal(batch[r], plugin.matmul(x[r:r + 1].clone(), m,
                                                                    prompt=long_call(x[r:r + 1].clone(), plugin))[0]), (rows, r))
        if self.where == "cuda":   # FP8 through torch's scaled matmul (cuBLASLt)
            self.assertEqual(tuple(plugin.matmul(x, head, prompt=long_call(x, plugin)).shape), (9, 32))
        facts = plugin.facts()
        self.assertEqual(facts["draft_encoding"], {
            "mtp.gate_up": {"stored": "bf16", "encoded": "nvfp4", "matrices": 2, "stored_bytes": 2 * 40 * 96 * 2,
                            "encoded_bytes": 2 * (40 * 48 + 40 * 6 + 4)},
            "draft_head": {"stored": "bf16", "encoded": "fp8:channel", "matrices": 1, "stored_bytes": 32 * 96 * 2,
                           "encoded_bytes": 32 * 96 + 32 * 4}})
        self.assertNotIn("prompt_activations", facts)    # the target's prompts are priced by the target's matrices
        with self.assertRaisesRegex(ValueError, "re-encodes bf16 to nvfp4, not bf16 to fp8:channel"):
            plugin.load({"weight": w[:32]}, "bf16", role="mtp.gate_up", encode="fp8")   # a shape FP8 takes
        # The same role's matrices stored in another format are a group of their own.
        fp8 = plugin.load(self.reencoding.reencode({"weight": w}, "bf16", "fp8")[0], "fp8:channel", role="mtp.gate_up",
                          encode="nvfp4")
        self.assertEqual(fp8.format, "nvfp4")
        self.assertEqual(plugin.facts()["draft_encoding"]["mtp.gate_up:fp8:channel"]["encoded"], "nvfp4")
        # A matrix whose shape the encoded format does not take stays as stored, and the facts say why: the rest of
        # its role re-encodes (a draft layer's 324 x 10240 matrix in FP8 failed the whole load).
        odd = plugin.load({"weight": w[:36]}, "bf16", role="mtp.down", encode="fp8")
        self.assertEqual(odd.format, "bf16")
        kept = plugin.facts()["draft_encoding"]["mtp.down:kept"]
        self.assertEqual((kept["encoded"], kept["asked"], kept["matrices"]), ("bf16", "fp8", 1))
        self.assertIn("multiples of 16, not 36 x 96", kept["kept"])
        stored = plugin.load({"weight": w}, "bf16", role="mtp.norm", encode="bf16")   # nothing to re-encode
        self.assertEqual(stored.format, "bf16")
        self.assertEqual(plugin.facts()["draft_encoding"]["mtp.norm"],   # draft-only all the same, as stored
                         {"stored": "bf16", "encoded": "bf16", "matrices": 1, "stored_bytes": 40 * 96 * 2,
                          "encoded_bytes": 40 * 96 * 2})

    def test_the_output_head_is_held_in_fp8_in_quality_mode_speed_and_as_stored_otherwise(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        torch = self.torch
        w = self.weight().to(self.where)[:32]   # cuBLASLt: rows % 16
        codes = self.reencoding.reencode({"weight": w}, "bf16", "fp8")[0]
        size = {"stored": "bf16", "encoded": "fp8:channel", "matrices": 1, "stored_bytes": 32 * 96 * 2,
                "encoded_bytes": 32 * 96 + 32 * 4}
        for mode, options, chosen in ((None, {}, None), ("preserve", {}, None), ("speed", {"head": "stored"}, None),
                                      ("speed", {}, "head auto in quality mode speed"),
                                      ("preserve", {"head": "fp8"}, "the head option"),
                                      (None, {"head": "fp8"}, "the head option")):
            with self.subTest(mode=mode, options=options):
                kernels.use_quality_mode(mode)
                plugin = self.assemble(options={"trunk": "stored", **options})["projections"]
                head = plugin.load({"weight": w}, "bf16", role="head")
                body = plugin.load({"weight": w}, "bf16", role="down")   # the head alone: no other role is touched
                self.assertEqual(body.format, "bf16")
                facts = plugin.facts()
                if chosen is None:   # as the checkpoint stores it
                    self.assertEqual(head.format, "bf16")
                    self.assertNotIn("head_encoding", facts)
                    continue
                # The FP64 encoder's codes and row scales, held as an FP8 target matrix like a stored one.
                self.assertEqual(head.format, "fp8:channel")
                self.assertTrue(torch.equal(head.tensors["weight"].view(torch.uint8),
                                            codes["weight"].view(torch.uint8)))
                self.assertEqual(facts["head_encoding"], {**size, "chosen": chosen})
                self.assertNotIn("draft_encoding", facts)
                self.assertIn("fp8", facts["prompt_activations"])
                if self.where == "cuda":   # the logits stay within FP8's rounding of the 16-bit head's
                    x = torch.randn(9, 96, generator=torch.Generator().manual_seed(2)).to(self.where).to(torch.bfloat16)
                    want = x.double() @ w.double().t()
                    got = plugin.matmul(x, head, torch.float32, prompt=long_call(x, plugin)).double()
                    self.assertLess(float((got - want).abs().max() / want.abs().max()), 5e-2)
                    for r in range(9):   # each decode row's bits are its own
                        self.assertTrue(torch.equal(plugin.matmul(x[r:r + 1].clone(), head, torch.float32,
                                                                  prompt=long_call(x[r:r + 1].clone(), plugin))[0],
                                                    plugin.matmul(x, head, torch.float32,
                                                                  prompt=long_call(x, plugin))[r]), r)
        # A head stored quantized stays as stored, and a draft-only head is the drafter's (encode) in every mode.
        kernels.use_quality_mode("speed")
        plugin = self.assemble()["projections"]
        self.assertEqual(plugin.load(codes, "fp8:channel", role="head").format, "fp8:channel")
        plugin.load({"weight": w}, "bf16", role="draft_head", encode="fp8")
        facts = plugin.facts()
        self.assertNotIn("head_encoding", facts)
        self.assertEqual(list(facts["draft_encoding"]), ["draft_head"])
        with self.assertRaisesRegex(Exception, "head"):
            self.assemble(options={"head": "fp4"})

    def test_a_kept_trunk_matrix_is_read_back_as_encoded_under_its_key(self):
        # A target matrix re-encoded at load is kept in the start's cache (context.prepared) under the key the model
        # plugin gives, and a later start takes it, byte for byte, from its shape alone: fetch, which reads the stored
        # tensors, is called only where they are encoded: for another key (another stored matrix), for no key and
        # without a cache folder, where nothing is kept.
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        torch, cache, w = self.torch, self.cache_folder(), self.weight().to(self.where)

        def loaded(key, cache=cache, after=None):
            start, fetched = self.started(cache, after), []
            plugin = self.assemble(options={"head": "fp8"}, context=start)["projections"]

            def matrix(role, rows, key):
                meta = {"weight": torch.empty(rows, w.shape[1], dtype=w.dtype, device="meta")}
                return plugin.load(meta, "bf16", role=role, key=key,
                                   fetch=lambda: fetched.append(role) or {"weight": w[:rows]})
            found = [matrix("o", 40, key), matrix("head", 32, key and [key, "head"])]   # 40 rows, padded to 48
            start.prepared.wait()   # written on a thread of its own
            return found, fetched, start.prepared.report().get("quantized-projections"), start
        first, fetched, kept, start = loaded(["o", 1])
        self.assertEqual((fetched, kept), (["o", "head"], {"kept": 2}))
        for after in (None, start):   # read on demand, and ahead in the first start's order
            again, fetched, found, _ = loaded(["o", 1], after=after)
            self.assertEqual((fetched, found), ([], {"found": 2}))
            for a, b in zip(first, again):
                self.assertEqual((a.format, a.rows, a.out_rows), (b.format, b.rows, b.out_rows))
                for name in a.tensors:
                    if hasattr(a.tensors[name], "view"):
                        self.assertEqual(a.tensors[name].device, b.tensors[name].device, name)
                        self.assertTrue(torch.equal(a.tensors[name].view(torch.uint8),
                                                    b.tensors[name].view(torch.uint8)))
        self.assertEqual(loaded(["o", 2])[1:3], (["o", "head"], {"kept": 2}))
        self.assertEqual(loaded(None)[1:3], (["o", "head"], None))
        self.assertEqual(loaded(["o", 1], cache=None)[1:3], (["o", "head"], {"no cache folder": 2}))

    def test_16_bit_trunk_matrices_are_held_in_fp8_in_quality_mode_speed_and_as_stored_otherwise(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        torch = self.torch
        w = self.weight().to(self.where)
        codes = self.reencoding.reencode({"weight": w[:32]}, "bf16", "fp8")[0]
        for mode, options, chosen in ((None, {}, None), ("preserve", {}, None), ("speed", {"trunk": "stored"}, None),
                                      ("speed", {}, "trunk auto in quality mode speed"),
                                      ("preserve", {"trunk": "fp8"}, "the trunk option")):
            with self.subTest(mode=mode, options=options):
                kernels.use_quality_mode(mode)
                plugin = self.assemble(options={"head": "stored", **options})["projections"]
                down = plugin.load({"weight": w[:32]}, "bf16", role="down")
                qkv = plugin.load({"weight": w[:32]}, "bf16", role="qkv")
                router = plugin.load({"weight": w[:32]}, "bf16", role="router")   # trunk_keep's default names it
                odd = plugin.load({"weight": w}, "bf16", role="o")   # 40 rows: FP8 takes it padded to 48
                narrow = plugin.load({"weight": w[:32, :90].contiguous()}, "bf16", role="gate")   # 90 columns: none
                head = plugin.load({"weight": w[:32]}, "bf16", role="head")   # the head is `head`'s alone
                facts = plugin.facts()
                self.assertEqual((router.format, narrow.format, head.format), ("bf16",) * 3)
                if chosen is None:
                    self.assertEqual((down.format, qkv.format, odd.format), ("bf16",) * 3)
                    self.assertIsNone(odd.out_rows)
                    self.assertNotIn("trunk_encoding", facts)
                    self.assertNotIn("trunk_kept", facts)
                    continue
                self.assertEqual((down.format, qkv.format, odd.format), ("fp8:channel",) * 3)
                self.assertTrue(torch.equal(down.tensors["weight"].view(torch.uint8),
                                            codes["weight"].view(torch.uint8)))
                # The padded matrix: its 40 rows' products, each the bits of the same row in a matrix of 48 rows
                padded = plugin.load({"weight": torch.cat([w, w.new_zeros(8, 96)])}, "bf16", role="o")
                self.assertEqual((odd.rows, odd.out_rows, padded.out_rows), (48, 40, None))
                for n in (3, 300):   # decode rows and prompt rows
                    x = torch.randn(n, 96, generator=torch.Generator().manual_seed(n)).to(self.where).to(w.dtype)
                    got = plugin.matmul(x, odd, prompt=long_call(x, plugin))
                    self.assertEqual(tuple(got.shape), (n, 40))
                    self.assertTrue(torch.equal(got, plugin.matmul(x, padded, prompt=long_call(x, plugin))[:, :40]), n)
                self.assertEqual(facts["trunk_encoding"],
                                 {"stored": "bf16", "encoded": "fp8:channel", "matrices": 3,
                                  "stored_bytes": 2 * 32 * 96 * 2 + 40 * 96 * 2,
                                  "encoded_bytes": 2 * (32 * 96 + 32 * 4) + 48 * 96 + 48 * 4,
                                  "chosen": chosen, "roles": ["down", "o", "qkv"]})
                self.assertEqual(list(facts["trunk_kept"]), ["gate"])
                self.assertIn("multiples of 16", facts["trunk_kept"]["gate"])
                self.assertNotIn("head_encoding", facts)
                self.assertNotIn("draft_encoding", facts)
        # Matrices stored quantized stay as stored; a draft-only one is the drafter's (encode); trunk_keep is the
        # option's list.
        kernels.use_quality_mode("speed")
        plugin = self.assemble(options={"trunk_keep": "down"})["projections"]
        self.assertEqual(plugin.load(codes, "fp8:channel", role="qkv").format, "fp8:channel")
        self.assertEqual(plugin.load({"weight": w[:32]}, "bf16", role="down").format, "bf16")
        self.assertEqual(plugin.load({"weight": w[:32]}, "bf16", role="router").format, "fp8:channel")
        plugin.load({"weight": w[:32]}, "bf16", role="mtp_fc", encode="nvfp4")
        facts = plugin.facts()
        self.assertEqual(facts["trunk_encoding"]["roles"], ["router"])
        self.assertEqual(list(facts["draft_encoding"]), ["mtp_fc"])
        with self.assertRaisesRegex(Exception, "trunk"):
            self.assemble(options={"trunk": "int8"})

    def test_16_bit_target_matrices_are_held_in_nvfp4_weight_only_in_speed_with_exactness_relaxed(self):
        # head and trunk auto in speed with exactness relaxed: NVFP4 codes the encoder makes, no padding, weight only
        # (no calibrated activation scale), the prompt activations the plugin's prompt arithmetic; beside stored
        # W4A4 matrices their roles are named under nvfp4_by_role
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        kernels.use_quality_mode("speed")
        kernels.use_exactness("relaxed")
        w = self.weight().to(self.where)
        plugin = self.assemble(options={"trunk": "nvfp4"})["projections"]   # head auto: nvfp4
        down = plugin.load({"weight": w[:32]}, "bf16", role="down")
        odd = plugin.load({"weight": w}, "bf16", role="o")   # 40 rows: NVFP4 takes them unpadded
        head = plugin.load({"weight": w[:32]}, "bf16", role="head")
        router = plugin.load({"weight": w[:32]}, "bf16", role="router")
        self.assertEqual((down.format, odd.format, head.format, router.format), ("nvfp4",) * 3 + ("bf16",))
        self.assertIsNone(odd.out_rows)
        codes = self.reencoding.reencode({"weight": w[:32]}, "bf16", "nvfp4")[0]
        self.assertTrue(self.torch.equal(down.tensors["codes"].view(self.torch.uint8),
                                         codes["weight"].view(self.torch.uint8)))
        facts = plugin.facts()
        self.assertEqual((facts["trunk_encoding"]["encoded"], facts["trunk_encoding"]["chosen"]),
                         ("nvfp4", "the trunk option"))
        self.assertEqual((facts["head_encoding"]["encoded"], facts["head_encoding"]["chosen"]),
                         ("nvfp4", "head auto in quality mode speed with exactness relaxed"))
        self.assertEqual(facts["prompt_activations"]["nvfp4"], plugin.prompt)   # weight only, not W4A4's stored
        self.assertEqual(plugin.decode_arithmetic("nvfp4"), "bf16")
        for n in (3, 300):
            x = self.torch.randn(n, 96, generator=self.torch.Generator().manual_seed(n)).to(self.where).to(w.dtype)
            self.assertEqual(tuple(plugin.matmul(x, odd, prompt=long_call(x, plugin)).shape), (n, 40))

    def test_stored_fp8_matrices_are_held_in_nvfp4_for_the_roles_fp8_nvfp4_names(self):
        torch = self.torch
        w = torch.randn(48, 128, generator=torch.Generator().manual_seed(7)).to(self.where).to(torch.bfloat16)
        fp8 = self.reencoding.reencode({"weight": w}, "bf16", "fp8")
        w4a4 = dict(self.reencoding.reencode({"weight": w}, "bf16", "nvfp4")[0], input_scale=torch.tensor(64.0))

        def held(prompt="nvfp4", **options):
            plugin = self.assemble(options={"prompt": prompt, **options})["projections"]
            plugin.load(dict(w4a4), "nvfp4", role="gate_up")
            return plugin, {role: plugin.load(dict(fp8[0]), fp8[1], role=role) for role in ("down", "o", "router", "head")}
        formats = lambda found: {role: m.format.split(":")[0] for role, m in found.items()}
        every = {"down": "fp8", "o": "fp8", "router": "fp8", "head": "fp8"}
        plugin, found = held()
        self.assertEqual((formats(found), "fp8_encoding" in plugin.facts()), (every, False))
        plugin, found = held(fp8_nvfp4="all")   # not the head, nor what trunk_keep names
        self.assertEqual(formats(found), {**every, "down": "nvfp4", "o": "nvfp4"})
        plugin, found = held(fp8_nvfp4="down,head")
        self.assertEqual(formats(found), {**every, "down": "nvfp4", "head": "nvfp4"})
        facts = plugin.facts()
        self.assertEqual((facts["fp8_encoding"]["matrices"], facts["fp8_encoding"]["roles"]), (2, ["down", "head"]))
        self.assertEqual(plugin.decode_arithmetic("nvfp4"), "nvfp4")   # the stored W4A4 matrix's
        self.assertEqual(facts["prompt_activations"], {"fp8": "stored", "nvfp4": "stored"})   # all NVFP4 rows alike
        self.assertEqual(plugin.held_bytes(fp8[1], 48, 128, 48 * 132, "o"), 48 * 132)
        self.assertLess(plugin.held_bytes(fp8[1], 48, 128, 48 * 132, "down"), 48 * 132)
        codes = self.reencoding.reencode(dict(fp8[0]), fp8[1], "nvfp4")[0]
        self.assertTrue(torch.equal(found["down"].tensors["codes"].view(torch.uint8), codes["weight"].view(torch.uint8)))
        x = torch.randn(40, 128, generator=torch.Generator().manual_seed(8)).to(self.where).to(w.dtype)
        exact = x.float() @ w.float().T
        for prompt in (False, True):
            got = plugin.matmul(x[:4] if not prompt else x, found["down"], torch.float32, prompt=prompt)
            want = exact[:4] if not prompt else exact
            self.assertLess(float((got - want).norm() / want.norm()), 0.3)
        for prompt, by_role in (("fp8", None), ("bf16", {"down": "bf16"})):   # FP8 rows are what an FP8 matrix stores
            facts = held(prompt, fp8_nvfp4="down")[0].facts()
            self.assertEqual(facts["prompt_activations"].get("nvfp4_by_role"), by_role)

    def test_prompt_copy_multiplies_prompt_rows_by_the_fp8_rows_a_call_decodes(self):
        # prompt_copy: the FP8 rows of a weight-only NVFP4 matrix, kept beside its codes; decode rows' bits stay, and
        # prompt rows multiply the same values (another GEMM may sum them in another order)
        torch, w = self.torch, self.weight().to(self.where)
        found = {}
        for copied in (False, True):
            plugin = self.assemble(options={"trunk": "nvfp4", "prompt": "fp8", "prompt_copy": copied})["projections"]
            m = plugin.load({"weight": w[:32]}, "bf16", role="down")
            draft = plugin.load({"weight": w[:32]}, "bf16", role="fc", encode="nvfp4")
            self.assertEqual((m.copy is not None, draft.copy), (copied, None))
            facts = plugin.facts()
            self.assertEqual(facts.get("prompt_copies"), {"matrices": 1, "bytes": 32 * 100} if copied else None)
            self.assertEqual(facts["prompt_activations"]["nvfp4"], "fp8")
            self.assertEqual(facts["prompt_arithmetic"]["nvfp4"]["weights"], "fp8_rows")
            self.assertEqual(plugin.held_bytes("bf16", 32, 96, 32 * 96 * 2, "down"),
                             32 * 96 // 2 + 32 * 96 // 16 + 4 + (32 * 100 if copied else 0))
            x = [torch.randn(n, 96, generator=torch.Generator().manual_seed(n)).to(self.where).to(w.dtype)
                 for n in (3, 40, 300)]
            found[copied] = [plugin.matmul(x[0], m, prompt=False), *(plugin.matmul(v, m, torch.float32, prompt=True)
                                                                     for v in x)]
        self.assertTrue(torch.equal(found[False][0], found[True][0]))
        for a, b in zip(found[False][1:], found[True][1:]):
            self.assertLess(float((a - b).abs().max() / a.abs().max()), 1e-5)

    def test_prompt_nvfp4_multiplies_the_codes_with_nvfp4_rows_under_their_own_scales(self):
        # prompt nvfp4: W4A4 prompts of a matrix without an input scale. Decode rows' bits stay; a prompt row's product
        # is its own NVFP4 values' with the matrix's, whatever its magnitude and the rows beside it
        import importlib
        torch, quantizers = self.torch, importlib.import_module(self.matrices.__package__ + ".quantizers")
        w = torch.randn(48, 128, generator=torch.Generator().manual_seed(5)).to(self.where).to(torch.bfloat16)
        x = torch.randn(300, 128, generator=torch.Generator().manual_seed(6)).to(self.where)
        x = (x * torch.logspace(-4, 4, 300, device=self.where)[:, None]).to(torch.bfloat16)
        x[7] = 0
        found = {}
        for prompt in ("fp8", "nvfp4"):
            plugin = self.assemble(options={"trunk": "nvfp4", "prompt": prompt})["projections"]
            m = plugin.load({"weight": w}, "bf16", role="down")
            found[prompt] = plugin.matmul(x[:3], m, prompt=False)
            facts = plugin.facts()
        self.assertTrue(torch.equal(found["fp8"], found["nvfp4"]))
        self.assertEqual(facts["prompt_activations"]["nvfp4"], "stored")
        self.assertEqual(facts["prompt_arithmetic"]["nvfp4"],
                         {"weights": "exact", "activations": "nvfp4", "sums": "fp32"})
        self.assertNotIn("prompt_copies", facts)
        self.assertEqual(plugin.held_bytes("bf16", 48, 128, 48 * 128 * 2, "down"), 48 * 128 // 2 + 48 * 128 // 8 + 4)
        values = plugin.matmul(torch.eye(128, device=self.where, dtype=torch.bfloat16)[:64], m, torch.float32,
                               prompt=False), plugin.matmul(
            torch.eye(128, device=self.where, dtype=torch.bfloat16)[64:], m, torch.float32, prompt=False)
        module = m.modules["quantize"]
        if hasattr(module, "quantize_nvfp4_rows"):   # the kernel's own codes: a block scale on a tie may round otherwise
            codes, blocked, scale = quantizers.own_scale_nvfp4_rows(x, module)
            blocks = quantizers.from_blocked(blocked.view(torch.float8_e4m3fn), 300, 8).float()[..., None]
            rows = (quantizers.decode_e2m1(codes).view(300, 8, 16) * blocks).view(300, 128) * scale[:, None]
        else:
            scale = quantizers.nvfp4_row_scales(x)[:, None]
            rows = quantizers.nvfp4_values(x.float() / scale, 1.0) * scale
        self.assertLess(float(((rows - x.float()).abs().amax(1) / (x.float().abs().amax(1) + 1e-30)).max()), 0.2)
        want = rows.double() @ torch.cat(values).double()
        for dtype in (torch.float32, None):
            y = plugin.matmul(x, m, dtype, prompt=True).double()
            self.assertLess(float(((y - want).abs().amax(1) / (want.abs().amax(1) + 1e-30)).max()), 0.005)
            self.assertFalse(bool(y[7].any()))

    def test_grouped_epilogues_give_the_separate_calls_bits(self):
        """projections:fused on the FP8 dot GEMV, the epilogues over a matrix's row parts: a gate|up product's gated
        product (act_mul), a mix's gated stream sum (stream_sum, asked with its streams) and a b|a product's decay and
        beta (softplus_decay), each output the bits of fused-norms' call after the plain product; a padded matrix,
        other stream counts and prompt rows take none."""
        if self.where != "cuda":
            self.skipTest("the fused calls run on the FP8 dot GEMV")
        from crit_kernels import build as kbuild
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        torch, norms = self.torch, kbuild.load("fused-norms")
        g = torch.Generator().manual_seed(19)
        plugin = self.assemble(options={"head": "stored", "decode_activations": "bf16"})["projections"]
        gate_up = plugin.load({"weight": (torch.randn(512, 256, generator=g) * 0.1).to(self.where).bfloat16()},
                              "bf16", role="gate_up")
        up = plugin.load({"weight": (torch.randn(1024, 64, generator=g) * 0.1).to(self.where).bfloat16()}, "bf16",
                         role="streams_up")
        padded = plugin.load({"weight": (torch.randn(40, 256, generator=g) * 0.1).to(self.where).bfloat16()}, "bf16",
                             role="o")
        paths = (getattr(gate_up, "path", None), getattr(up, "path", None))
        if paths != ("dot", "dot") or "act_mul" not in getattr(gate_up.dot, "GROUPED_EPILOGUES", ()):
            del plugin, gate_up, up, padded
            self.skipTest(f"no grouped epilogues on an FP8 dot GEMV here {paths}")
        self.assertFalse(plugin.fuses(padded, "act_mul", 1, False))
        self.assertFalse(plugin.fuses(up, ("stream_sum", 3), 1, False))
        self.assertFalse(plugin.fuses(up, ("stream_sum", 4), 1, True))
        self.assertFalse(plugin.fuses(up, "stream_sum", 1, False))   # its streams unsaid
        for n in (1, 3, 16):
            h = torch.randn(n, 256, generator=torch.Generator().manual_seed(n)).to(self.where).bfloat16()
            self.assertTrue(plugin.fuses(gate_up, "act_mul", n, False))
            both = plugin.matmul(h, gate_up, prompt=False)
            for act, want in (("silu", norms.silu_mul(both)), ("gelu_tanh", norms.gelu_mul(both, approximate="tanh"))):
                got = plugin.matmul(h, gate_up, prompt=False, epilogue=("act_mul", act))
                self.assertTrue(torch.equal(got, want), (n, act))
            a = torch.randn(n, 64, generator=torch.Generator().manual_seed(20 + n)).to(self.where).bfloat16()
            gate = plugin.matmul(a, up, prompt=False)
            for s in (2, 4, 8):
                streams = torch.randn(n, s, 1024 // s, generator=torch.Generator().manual_seed(s)).to(
                    self.where).bfloat16()
                self.assertTrue(plugin.fuses(up, ("stream_sum", s), n, False))
                want = norms.stream_sum(streams, gate=gate.view(n, s, 1024 // s), activation="sigmoid", scale=1.0 / s,
                                        out_dtype=torch.bfloat16)
                got = plugin.matmul(a, up, prompt=False, epilogue=("stream_sum", streams, "sigmoid", 1.0 / s))
                self.assertTrue(torch.equal(got.view(torch.int16), want.view(torch.int16)), (n, s))
            self.assertTrue(plugin.fuses(gate_up, "softplus_decay", n, False))
            bias = torch.randn(256, generator=torch.Generator().manual_seed(30 + n)).to(self.where) * 2
            rate = torch.rand(256, generator=torch.Generator().manual_seed(40 + n)).to(self.where) * 8
            want = norms.softplus_decay(both[:, 256:], bias, rate, both[:, :256])
            got = plugin.matmul(h, gate_up, prompt=False, epilogue=("softplus_decay", bias, rate))
            for found, expect in zip(got, want):
                self.assertTrue(torch.equal(found.view(torch.int32), expect.view(torch.int32)), n)
        self.assertFalse(plugin.fuses(padded, "softplus_decay", 1, False))
        with self.assertRaisesRegex(Exception, "fus"):
            plugin.matmul(h, gate_up, prompt=True, epilogue=("act_mul", "silu"))

    def test_fused_calls_give_the_separate_calls_bits(self):
        """projections:fused on the FP8 dot GEMV: a mix's gates in the down product's epilogue (a matrix padded at load
        among them), each output the bits of fused-norms' call after the plain product; no gated-product prologue,
        and prompt rows and the option fusion off take no hook."""
        if self.where != "cuda":
            self.skipTest("the fused calls run on the FP8 dot GEMV")
        from crit_kernels import build as kbuild
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        torch, norms = self.torch, kbuild.load("fused-norms")
        g = torch.Generator().manual_seed(9)
        options = {"head": "stored", "decode_activations": "bf16"}   # 16-bit decode rows: the dot GEMV
        plugin = self.assemble(options=options)["projections"]
        down = plugin.load({"weight": (torch.randn(96, 256, generator=g) * 0.1).to(self.where).bfloat16()}, "bf16",
                           role="down")
        mix = plugin.load({"weight": (torch.randn(40, 256, generator=g) * 0.1).to(self.where).bfloat16()}, "bf16",
                          role="o")   # 40 rows: FP8 takes it padded to 48
        paths = (getattr(down, "path", None), getattr(mix, "path", None))
        if paths != ("dot", "dot"):
            del plugin, down, mix   # a skip's traceback would keep them past the assembly's close
            self.skipTest(f"no FP8 dot GEMV here {paths}")
        self.assertEqual((mix.rows, mix.out_rows), (48, 40))
        for n in (1, 3, 16):
            both = torch.randn(n, 512, generator=torch.Generator().manual_seed(n)).to(self.where).bfloat16()
            for hook in ("silu_mul", "gelu_mul", "gelu_tanh_mul"):   # the GEMV's prologue: measured slower, not offered
                self.assertFalse(plugin.fuses(down, hook, n, False))
            x = torch.randn(n, 256, generator=torch.Generator().manual_seed(50 + n)).to(self.where).bfloat16()
            for rank in (32, 40):   # gates and weights, gates alone
                with self.subTest(rows=n, rank=rank):
                    act, weights = plugin.matmul(x, mix, prompt=False, epilogue=("silu_gates", rank, 4.0, 2.0))
                    low = plugin.matmul(x, mix, prompt=False)
                    want_act, want_weights = norms.silu_gates(low, rank, 4.0, 2.0, out_dtype=torch.bfloat16)
                    self.assertTrue(torch.equal(act, want_act))
                    if rank == 40:
                        self.assertIsNone(weights)
                    else:
                        self.assertEqual(tuple(weights.shape), (n, 8))
                        self.assertTrue(torch.equal(weights, want_weights))
        self.assertFalse(plugin.fuses(mix, "silu_gates", 3, True))
        self.assertFalse(plugin.fuses(mix, "rms_norm", 3, False))
        with self.assertRaisesRegex(Exception, "fus"):
            plugin.matmul(x, mix, prompt=True, epilogue=("silu_gates", 32, 4.0, 2.0))
        with self.assertRaisesRegex(Exception, "fus"):
            plugin.matmul(both, down, prompt=False, prologue="silu_mul")
        off = self.assemble(options={**options, "fusion": "off"})["projections"]
        self.assertFalse(off.fuses(off.load({"weight": torch.zeros(48, 256, device=self.where).bfloat16()}, "bf16",
                                            role="o"), "silu_gates", 3, False))

    def test_mxfp8_matrices_take_the_asked_activations_else_their_stored_ones_in_speed_and_16_bit_ones_otherwise(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_activations, None)
        asked_bf16 = "the configuration's prompt_activations (bf16)"
        for mode, asked, options, activations, by in (
                (None, None, {}, "bf16", None), ("preserve", None, {}, "bf16", None),
                ("speed", None, {}, "mxfp8", "quality mode speed"),
                ("speed", None, {"mxfp8_activations": "bf16"}, "bf16", None),
                ("preserve", None, {"mxfp8_activations": "mxfp8"}, "mxfp8", None),
                # what the plan declared (the configuration's prompt_activations) over the mode
                ("speed", {"mxfp8": "bf16"}, {}, "bf16", asked_bf16),
                ("preserve", "stored", {}, "mxfp8", "the configuration's prompt_activations (stored)"),
                ("speed", {"nvfp4": "stored"}, {}, "mxfp8", "quality mode speed")):
            with self.subTest(mode=mode, asked=asked, options=options):
                kernels.use_quality_mode(mode)
                kernels.use_activations(asked)
                plugin = self.assemble(options=options)["projections"]
                self.assertEqual((plugin.mx_activations, plugin.mx_by), (activations, by))
        with self.assertRaisesRegex(Exception, "mxfp8_activations"):
            self.assemble(options={"mxfp8_activations": "fp8"})

    def test_a_re_encoded_head_s_stored_copy_is_handed_back_at_the_next_call_after_its_holder_dropped_it(self):
        import gc
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        plugin = self.assemble(options={"trunk": "stored"})["projections"]
        stored = {"weight": self.weight().to(self.where)[:32]}   # as a model plugin holds it until its load returns
        self.assertEqual(plugin.load(stored, "bf16", role="head").format, "fp8:channel")
        self.assertEqual(len(plugin.stored_copies), 1)
        plugin.load({"weight": self.weight().to(self.where)}, "bf16", role="down")
        self.assertEqual(len(plugin.stored_copies), 1)   # still held: waited for
        del stored
        gc.collect()
        plugin.facts()
        self.assertEqual(plugin.stored_copies, ())
        # A head the plugin does not re-encode is not watched.
        kernels.use_quality_mode("preserve")
        plugin = self.assemble()["projections"]
        stored = {"weight": self.weight().to(self.where)[:32]}
        plugin.load(stored, "bf16", role="head")
        self.assertEqual(plugin.stored_copies, ())

    def test_a_re_encoded_head_leaves_none_of_its_load_s_memory_reserved(self):
        if self.where != "cuda":
            self.skipTest("torch's caching allocator on CUDA")
        import gc
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        torch = self.torch

        def cached():
            return torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

        kernels.use_quality_mode("speed")
        plugin = self.assemble()["projections"]
        plugin.load({"weight": self.weight().to(self.where)[:32]}, "bf16", role="head")   # the shared buffers exist
        gc.collect()
        torch.cuda.empty_cache()
        # A 64 MiB head on the device, as a model plugin holds it until its load call returns.
        stored = {"weight": (torch.randn(4096, 8192, generator=torch.Generator().manual_seed(4)) * 0.05)
                  .to(torch.bfloat16).to(self.where)}
        before = cached()   # partly used segments: what an empty cache still counts
        head = plugin.load(stored, "bf16", role="head")
        self.assertEqual(head.format, "fp8:channel")
        # The encoders' FP64 slices (three of 256 MiB for this head) and the load's warm-up went back to the device.
        self.assertLessEqual(cached(), before + 4 * 2 ** 20)
        del stored   # the model plugin's load call returns: the 16-bit copy has no holder
        gc.collect()
        reserved = torch.cuda.memory_reserved()
        # The plugin's next call (a load, or the facts) hands the copy's block back, before a matrix is cut from it.
        plugin.facts()
        self.assertLessEqual(torch.cuda.memory_reserved(), reserved - 48 * 2 ** 20)
        self.assertLessEqual(cached(), before + 4 * 2 ** 20)


if __name__ == "__main__":
    unittest.main()
