"""quantized-projections with prompt_gemm tile: every format's prompt rows through mma-rows' prompt tile with
the decode rows' activations and plan, so a prompt row's output has the bits of the same row decoded alone (a scored
token's log-probability is the served one's: preserve mode's exact honesty), in any chunk, into every output type, at
real widths; the facts say prompt_exact; a selection that cannot keep it says so or is refused."""
import itertools
import unittest
from unittest.mock import patch

from crit_plugins.testing import PluginTestCase
from crit_plugins.testing import long_call

SHAPES = ((10240, 5120), (5120, 17408))   # a wide projection and a down projection of a model of hidden size 5120
CASES = [("bf16", {}), ("fp8:channel", {}), ("fp8:channel", {"decode_activations": "bf16"}),
         ("fp8:channel", {"fp8_activations": "bf16"}), ("mxfp8", {}), ("mxfp8", {"mxfp8_activations": "mxfp8"}),
         ("mxfp8", {"mxfp8_activations": "mxfp8", "decode_activations": "bf16"}), ("nvfp4", {"activations": "bf16"}),
         ("nvfp4", {}), ("nvfp4", {"decode_activations": "bf16"}), ("nvfp4", {"decode_formats": "nvfp4=bf16"}),
         ("fp8:channel", {"decode_formats": "fp8=bf16"})]
TILE = {"prompt_gemm": "tile", "gemv": "mma"}   # every decode row on the tile (gemv auto takes other kernels)
WAYS = ({}, {"gemv": "native", "prompt_gemm": "pinned"}, {"gemv": "triton", "prompt_gemm": "pinned_cublaslt"},
        {"gemv": "fp4", "prompt_gemm": "tile"}, {"gemv": "mma", "prompt_gemm": "fixed_tiles", "tile_rows": "64"})


class OnCuda:
    device = "cuda"


class ExactPromptTests(PluginTestCase):
    def setUp(self):
        if self.device() != "cuda":
            self.skipTest("the prompt tile runs on CUDA")
        import importlib
        import torch
        from crit_plugins.assemble import load_module
        self.torch = torch
        module = load_module(self.registry()["quantized-projections"])
        self.nvfp4 = importlib.import_module(module.device_matrices.__package__ + ".device_nvfp4")
        mma = self.nvfp4.mma("cuda")
        if mma is None or getattr(mma, "mm_prompt", None) is None:
            self.skipTest("the prompt tile comes with mma-rows' prompt tile, not here")
        self.g = torch.Generator().manual_seed(23)

    def stored(self, format, n, k):
        torch, g = self.torch, self.g
        if format == "bf16":
            return {"weight": (torch.randn(n, k, generator=g) * 0.02).to(torch.bfloat16)}
        if format == "fp8:channel":
            codes = torch.randint(0, 0x7E, (n, k), generator=g, dtype=torch.uint8)
            codes |= torch.randint(0, 2, (n, k), generator=g, dtype=torch.uint8) << 7
            return {"weight": codes.view(torch.float8_e4m3fn), "scale": torch.rand(n, generator=g) / 100 + 1e-3}
        if format == "mxfp8":
            codes = torch.randint(0, 0x7E, (n, k), generator=g, dtype=torch.uint8)
            return {"weight": codes.view(torch.float8_e4m3fn),
                    "scale": torch.randint(118, 128, (n, k // 32), generator=g, dtype=torch.uint8)}
        if format == "fp8:block":
            return {"weight": torch.randint(0, 0x7E, (n, k), generator=g, dtype=torch.uint8), "block": (128, 128),
                    "scale": torch.rand(-(-n // 128), k // 128, generator=g) / 100 + 1e-3}
        return {"weight": torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8),
                "scale": (torch.rand(n, k // 16, generator=g) * 2 + 0.01).to(torch.float8_e4m3fn),
                "global_scale": torch.tensor(500.0), "input_scale": torch.tensor(300.0)}

    def test_every_path_computes_what_it_says(self):
        # what a matrix's routing, facts and level are read off, for every format on every kernel its rows can take
        for format, options in [*CASES, ("fp8:block", {})]:
            for way in WAYS:
                with self.subTest(format=format, options={**options, **way}):
                    plugin = self.assemble(options={**options, **way}, context=OnCuda())["projections"]
                    m = plugin.load(self.stored(format, 320, 4096), format)
                    self.assertPathsCompute(m.paths, m, m.columns)

    def test_every_format_s_prompt_rows_have_the_decode_rows_bits_at_real_widths(self):
        torch = self.torch
        for format, options in CASES:
            plugin = self.assemble(options={**options, **TILE}, context=OnCuda())["projections"]
            for n, k in SHAPES:
                with self.subTest(format=format, options=options, shape=(n, k)):
                    m = plugin.load(self.stored(format, n, k), format)
                    self.assertEqual((m.path, m.gemm), ("mma", "tile"))
                    x = torch.randn(300, k, generator=self.g).cuda().to(torch.bfloat16)
                    for out in (torch.float32, None):
                        alone = torch.cat([plugin.matmul(x[r:r + 1].clone(), m, out,
                                                         prompt=long_call(x[r:r + 1].clone(), plugin)) for r in range(300)])
                        for rows in (17, 64, 65, 129, 300):
                            self.assertTrue(torch.equal(plugin.matmul(x[:rows], m, out,
                                                                      prompt=long_call(x[:rows], plugin)), alone[:rows]),
                                            (format, options, (n, k), rows, out))
                        decode = torch.cat([plugin.matmul(x[r:r + 16], m, out,
                                                          prompt=long_call(x[r:r + 16], plugin)) for r in range(0, 288, 16)])
                        self.assertTrue(torch.equal(decode, alone[:288]), "decode calls of 16 rows")
                    del m
            facts = plugin.facts()
            self.assertEqual(facts["row_invariance"]["prompt_exact"], True, (format, options))
            self.assertEqual(facts["row_invariance"]["prompt_rows"], True)
            self.assertEqual(plugin.exactness(), {"decode": "row-exact", "prompt": "exact"}, (format, options))
            arithmetic = facts["prompt_arithmetic"][format.split(":")[0]]
            self.assertEqual(arithmetic["activations"], facts["decode_activations"][format.split(":")[0]]
                             if format != "bf16" else "bf16", (format, options, facts))

    def test_a_long_prompt_chunk_keeps_every_row_s_decode_bits(self):
        torch = self.torch
        plugin = self.assemble(options={"activations": "bf16", **TILE}, context=OnCuda())["projections"]
        m = plugin.load(self.stored("nvfp4", 5120, 17408), "nvfp4")
        x = torch.randn(2048, 17408, generator=self.g).cuda().to(torch.bfloat16)
        found = plugin.matmul(x, m, torch.float32, prompt=long_call(x, plugin))
        alone = torch.cat([plugin.matmul(x[r:r + 1].clone(), m, torch.float32,
                                         prompt=long_call(x[r:r + 1].clone(), plugin)) for r in range(2048)])
        self.assertTrue(torch.equal(found, alone))

    def test_a_quantized_prompt_past_the_scratch_s_rows_keeps_every_row_s_decode_bits(self):
        """W8A8 and W4A4 prompt rows past what the scratch holds (192 rows at K 10240) go through the workspace in
        fewer calls, a narrow matrix's splits of K in several CTAs: every row the bits of its decode rows."""
        torch = self.torch
        for format, options in (("fp8:channel", {}), ("nvfp4", {})):
            plugin = self.assemble(options={**options, **TILE}, context=OnCuda())["projections"]
            m = plugin.load(self.stored(format, 320, 10240), format)
            self.assertEqual((m.path, m.gemm), ("mma", "tile"))
            x = torch.randn(1000, 10240, generator=self.g).cuda().to(torch.bfloat16)
            decode = torch.cat([plugin.matmul(x[r:r + 16], m, torch.float32,
                                              prompt=long_call(x[r:r + 16], plugin)) for r in range(0, 1000, 16)])
            self.assertTrue(torch.equal(plugin.matmul(x, m, torch.float32,
                                                      prompt=long_call(x, plugin)), decode), format)
            self.assertTrue(torch.equal(plugin.matmul(x[:500], m, torch.float32,
                                                      prompt=long_call(x[:500], plugin)), decode[:500]), format)
            del m

    def test_w4a4_rows_on_the_fp4_mma_keep_their_decode_bits_in_prompts(self):
        """gemv fp4: W4A4 decode rows on the block-scaled FP4 MMA, their prompt rows through mma-rows' FP4 prompt tile
        with the same bits, in any chunk and past a scratch's rows; a matrix the FP4 MMA does not take keeps the tile."""
        torch = self.torch
        if not self.nvfp4.mma("cuda").fp4_mma(torch.device("cuda")):
            self.skipTest("the FP4 MMA runs on the sm_120 family")
        plugin = self.assemble(options={"prompt_gemm": "tile", "gemv": "fp4"}, context=OnCuda())["projections"]
        for n, k in SHAPES:
            with self.subTest(shape=(n, k)):
                m = plugin.load(self.stored("nvfp4", n, k), "nvfp4")
                self.assertEqual((m.path, m.gemm, m.prompt_kernel), ("mma_fp4", "tile", "mma-rows fp4-prompt-tile"))
                x = torch.randn(1100, k, generator=self.g).cuda().to(torch.bfloat16)
                for out in (torch.float32, None):
                    alone = torch.cat([plugin.matmul(x[r:r + 1].clone(), m, out,
                                                     prompt=long_call(x[r:r + 1].clone(), plugin)) for r in range(300)])
                    for rows in (17, 64, 65, 129, 300):
                        self.assertTrue(torch.equal(plugin.matmul(x[:rows], m, out,
                                                                  prompt=long_call(x[:rows], plugin)), alone[:rows]), ((n, k), rows, out))
                    decode = torch.cat([plugin.matmul(x[r:r + 16], m, out,
                                                      prompt=long_call(x[r:r + 16], plugin)) for r in range(0, 288, 16)])
                    self.assertTrue(torch.equal(decode, alone[:288]), "decode calls of 16 rows")
                long = plugin.matmul(x, m, prompt=long_call(x, plugin))
                self.assertTrue(torch.equal(long[:300], plugin.matmul(x[:300], m, prompt=long_call(x[:300], plugin))))
                self.assertTrue(torch.equal(long[1000:], torch.cat([plugin.matmul(x[r:r + 1].clone(), m,
                                                                                  prompt=long_call(x[r:r + 1].clone(), plugin))
                                                                    for r in range(1000, 1100)])))
                del m
        other = plugin.load(self.stored("fp8:channel", 1024, 2048), "fp8:channel")
        self.assertEqual((other.path, other.gemm), ("mma", "tile"))
        self.assertEqual(plugin.facts()["row_invariance"]["prompt_exact"], True)

    def test_rows_as_pairs_keep_their_decode_bits_in_prompts_and_are_near_the_16_bit_product(self):
        """activations nvfp4_pair, fp8_activations fp8_pair: each row the sum of two quantized rows on mma-rows' code
        tiles in both phases; a width they do not take multiplies 16-bit rows, and other GEMMs are refused."""
        torch = self.torch
        mma = self.nvfp4.mma("cuda")
        if not mma.pair_mma("nvfp4", torch.device("cuda")):
            self.skipTest("pairs run on the sm_120 family")
        options = {"activations": "nvfp4_pair", "fp8_activations": "fp8_pair", "prompt_gemm": "tile", "gemv": "fp4"}
        plugin = self.assemble(options=options, context=OnCuda())["projections"]
        exact = self.assemble(options={"activations": "bf16", "fp8_activations": "bf16", **TILE},
                              context=OnCuda())["projections"]
        for (format, near), (n, k) in itertools.product((("nvfp4", 2e-2), ("fp8:channel", 2e-3)), SHAPES):
            with self.subTest(format=format, shape=(n, k)):
                stored = self.stored(format, n, k)
                m, wide = (p.load(dict(stored), format) for p in (plugin, exact))
                self.assertEqual((m.path, m.gemm, m.prompt_kernel),
                                 ("mma_fp4_pair" if format == "nvfp4" else "mma_fp8_pair", "tile",
                                  "mma-rows fp4-prompt-tile"))
                x = torch.randn(1100, k, generator=self.g).cuda().to(torch.bfloat16)
                call = lambda p, m, rows, out=torch.float32: p.matmul(rows.clone(), m, out, prompt=long_call(rows, p))
                found = call(plugin, m, x)
                for step in (1, 16, 64):
                    self.assertTrue(torch.equal(found[:192], torch.cat([call(plugin, m, x[r:r + step])
                                                                        for r in range(0, 192, step)])), step)
                self.assertTrue(torch.equal(found[1000:], call(plugin, m, x[1000:])))
                want = call(exact, wide, x)
                self.assertLess(float((found - want).norm() / want.norm()), near)
                del m, wide
        facts = plugin.facts()
        self.assertEqual(facts["prompt_activations"], {"fp8": "pair", "nvfp4": "pair"})
        self.assertEqual(facts["row_invariance"]["prompt_exact"], True)
        narrow = plugin.load(self.stored("fp8:channel", 1024, 2080), "fp8:channel")
        self.assertEqual((narrow.activations, narrow.gemm), ("bf16", "tile"))
        with self.assertRaisesRegex(ValueError, "prompt_gemm tile and gemv fp4"):
            self.assemble(options={**options, "prompt_gemm": "pinned"}, context=OnCuda())["projections"].load(
                self.stored("fp8:channel", 1024, 2048), "fp8:channel")

    def test_an_engine_that_asks_exact_prompt_rows_gets_the_prompt_tile_by_auto(self):
        """prompt_gemm auto under the configuration's exactness: exact prompt rows run the prompt tile with the
        decode rows on the tile, row-exact ones the pinned GEMMs, and with nothing asked auto is the native GEMMs."""
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)
        torch = self.torch
        kept = {}
        for asked in ("exact", "row-exact", None):
            kernels.use_exactness(asked and {"decode": "row-exact", "prompt": asked})
            plugin = self.assemble(context=OnCuda())["projections"]
            m = plugin.load(self.stored("fp8:channel", 1024, 2048), "fp8:channel")
            kept[asked] = (m.gemm, plugin.exactness())
            if asked == "exact":
                x = torch.randn(40, 2048, generator=self.g).cuda().to(torch.bfloat16)
                alone = torch.cat([plugin.matmul(x[r:r + 1].clone(), m,
                                                 prompt=long_call(x[r:r + 1].clone(), plugin)) for r in range(40)])
                self.assertTrue(torch.equal(plugin.matmul(x, m, prompt=long_call(x, plugin)), alone))
            del m
        self.assertEqual(kept["exact"], ("tile", {"decode": "row-exact", "prompt": "exact"}))
        self.assertEqual(kept["row-exact"][1], {"decode": "row-exact", "prompt": "row-exact"})
        self.assertEqual(kept[None][1]["decode"], "row-exact")
        self.assertIn(kept[None][1]["prompt"], ("repeatable", "row-exact"))   # row-exact where the GEMM kernels are not here

    def test_without_the_prompt_tile_the_facts_say_prompt_rows_are_not_exact(self):
        torch = self.torch

        class Without:   # the module of an earlier mma-rows: the decode tile, no prompt tile
            def __init__(self, module):
                self.module = module

            def __getattr__(self, name):
                if name == "mm_prompt":
                    raise AttributeError(name)
                return getattr(self.module, name)
        real = self.nvfp4.mma("cuda")
        with patch.object(self.nvfp4, "mma", lambda device: Without(real)):
            plugin = self.assemble(options=TILE, context=OnCuda())["projections"]
            m = plugin.load(self.stored("fp8:channel", 1024, 2048), "fp8:channel")
        self.assertEqual((m.path, m.gemm), ("mma", "provider"))
        self.assertEqual(plugin.facts()["row_invariance"]["prompt_exact"], False)
        x = torch.randn(40, 2048, generator=self.g).cuda().to(torch.bfloat16)
        self.assertEqual(tuple(plugin.matmul(x, m, prompt=long_call(x, plugin)).shape), (40, 1024))

    def test_the_projections_contract_checks_the_claim(self):
        plugin = self.assemble(options=TILE, context=OnCuda())["projections"]
        self.assertKeepsRows(plugin)
        self.assertTrue(plugin.facts()["row_invariance"]["prompt_exact"])

    def test_a_selection_that_cannot_keep_the_decode_bits_is_refused(self):
        for gemv in ("auto", "native"):   # auto: W4A4 and FP8 W8A16 decode rows off the tile
            with self.assertRaisesRegex(ValueError, "gemv mma"):
                self.assemble(options={"prompt_gemm": "tile", "gemv": gemv}, context=OnCuda())
        with self.assertRaisesRegex(ValueError, "in bf16"):
            self.assemble(options={**TILE, "activations": "bf16", "prompt": "fp16_acc"},
                          context=OnCuda())



class ExactOperandTests(PluginTestCase):
    """Exact is a matter of the operands as well as the order (docs/PLUGINS.md#exactness): on the prompt tile a prompt
    row multiplies the decode rows' activations, never the prompt rows' own quantization, so a W8A16 decode
    (decode_activations bf16) over W8A8 prompts keeps its prompt rows exact only by giving them the decode's 16-bit
    rows. Read on the CPU from the matrices' paths alone, no kernel run."""

    def paths(self, tile_rows=0, pin_rows=None, native=None, **chosen):
        """{phase: paths} of a W8A8 matrix on mma-rows' tile (a stand-in), its prompt GEMM as given."""
        from types import SimpleNamespace
        from crit_plugins.assemble import load_module
        self.matrices = matrices = load_module(self.registry()["quantized-projections"]).device_matrices
        m = matrices.Matrix("fp8:channel", 64, 256, {}, "fp8")
        m.mma, m.splits, m.decode_rows = SimpleNamespace(QUANTIZED=("fp8_rows",)), 1, 64
        m.native_gemm = None if native is None else {"kind": native}
        m.tile_rows, m.pin_rows = tile_rows, pin_rows
        m.decode, m.gemm = chosen.pop("decode", "prompt"), chosen.pop("gemm", "native")
        rows = "bf16" if m.decode == "bf16" else "fp8_rows"
        m.mma_acts = {"decode": rows, "prompt": "fp8_rows"}
        prompt = matrices._prompt_paths(m)
        matrices._take(m, matrices._decode_paths(m, prompt[-1]), prompt)
        return m

    def test_the_prompt_tile_multiplies_the_decode_rows_activations(self):
        def kinds(m):
            return [path.arithmetic.activations for phase in ("decode", "prompt") for path in m.paths[phase]]
        for decode, acts, form in (("bf16", "bf16", None), ("prompt", "fp8", "fp8_rows")):
            m = self.paths(gemm="tile", decode=decode)
            self.assertEqual((kinds(m), m.levels["prompt"]), ([acts, acts], "exact"))
            self.assertEqual([self.matrices.activation_form(m, rows, True) for rows in (8, 100)], [form, form])
        # through the tile alone, W8A8 prompt rows beside 16-bit decode rows multiply other operands: not exact
        m = self.paths(gemm="provider", decode="bf16", tile_rows=64)
        self.assertEqual((kinds(m), m.levels["prompt"]), (["bf16", "fp8", "fp8"], "repeatable"))
        self.assertEqual(self.matrices.activation_form(m, 32, True), "fp8_rows")

    def test_the_native_prompt_gemm_reads_fp8_rows_as_codes(self):
        def forms(*rows, **chosen):
            m = self.paths(tile_rows=64, **chosen)
            return [self.matrices.activation_form(m, count, True) for count in rows]
        self.assertEqual(forms(64, 65, 4096, native="fp8_rows"), ["fp8_rows", "fp8_codes", "fp8_codes"])
        self.assertEqual(forms(4096, native="fp8_rows", pin_rows=256), ["fp8_codes"])   # each piece its own rows
        self.assertEqual(forms(4096, native="mx") + forms(4096), [None, None])


if __name__ == "__main__":
    unittest.main()
