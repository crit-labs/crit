import random

from crit_plugins.testing import PluginTestCase


def matrix(rows, cols, seed=1):
    rng = random.Random(seed)
    return [[rng.uniform(-1, 1) for _ in range(cols)] for _ in range(rows)]


class QuantizedProjectionsTests(PluginTestCase):
    # each format's options and how far its decoded weights may lie from the dense ones
    FORMATS = [({}, 0.1), ({"format": "int4"}, 0.1), ({"format": "int8", "group": 16}, 0.1),
               ({"format": "nvfp4"}, 0.2), ({"format": "nvfp4", "four_over_six": True}, 0.2)]

    def test_it_has_the_projections_interface(self):
        for options, _ in self.FORMATS:
            self.assertImplements(self.assemble(options=options))

    def test_it_projects_with_its_decoded_weights_as_the_dense_projection_does(self):
        dense = self.reference()["projections"]
        x = matrix(3, 64, seed=2)
        for options, _ in self.FORMATS:
            p = self.assemble(options=options)["projections"]
            w = p.prepare(matrix(5, 64))
            got, want = p.project(w, x), dense.project(dense.prepare(p.dense(w)), x)
            self.assertClose(got, want, atol=1e-9, rtol=1e-9)

    def test_its_draft_encoding_facts_are_the_encodings_load_makes(self):
        # projections:draft-<encoding> for each draft-only re-encoding load() makes (reencoding.ENCODINGS): a
        # model plugin's draft-precision auto takes one only where the plugin says so.
        from crit_plugins.assemble import load_module
        made = load_module(self.registry()[self.plugin_id()]).reencoding.ENCODINGS
        provided = {f.split("-", 1)[1] for f in self.registry()[self.plugin_id()]["provides"]
                    if f.startswith("projections:draft-")}
        self.assertEqual(provided, set(made))

    def test_its_decoded_weights_stay_near_the_dense_ones(self):
        for options, bound in self.FORMATS:
            p = self.assemble(options=options)["projections"]
            original = matrix(4, 64, seed=3)
            decoded = p.dense(p.prepare(original))
            error = max(abs(a - b) for ra, rb in zip(decoded, original) for a, b in zip(ra, rb))
            self.assertLess(error, bound, options)

    def test_prompt_gemm_auto_follows_the_level_the_engine_asks_of_its_prompt_rows(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)
        for asked, gemm, gemv in ((None, "auto", "auto"), ("repeatable", "auto", "auto"),
                                  ("row-exact", "pinned", "auto"), ("exact", "tile", "fp4"),
                                  ("declared", "tile", "fp4")):
            kernels.use_exactness(asked and {"decode": "row-exact", "prompt": asked})
            p = self.assemble()["projections"]
            self.assertEqual((p.gemm, p.gemv), (gemm, gemv), asked)
            # no matrix loaded: it computes no rows yet (None)
            self.assertEqual(p.exactness(), {"decode": None, "prompt": None})
        kernels.use_exactness("exact")
        # An option set to one way is that way (the loader then compares what it keeps with what is asked); a decode
        # kernel named with it is kept where the prompt tile takes it and refused, naming the level, where it cannot.
        self.assertEqual(self.assemble(options={"prompt_gemm": "native"})["projections"].gemm, "native")
        p = self.assemble(options={"gemv": "mma"})["projections"]
        self.assertEqual((p.gemm, p.gemv), ("tile", "mma"))
        with self.assertRaisesRegex(ValueError, "prompt_gemm tile \\(auto, for the exact prompt rows the "
                                                "configuration's exactness asks\\) gives prompt rows the decode "
                                                "tile's bits: gemv mma or fp4, not triton"):
            self.assemble(options={"gemv": "triton"})
        kernels.use_exactness({"decode": "row-exact", "prompt": "row-exact"})
        with self.assertRaisesRegex(ValueError, "prompt_gemm pinned \\(auto, for the row-exact prompt rows the "
                                                "configuration's exactness asks\\) runs weight-only NVFP4 prompts "
                                                "in bf16, not fp8"):
            self.assemble(options={"activations": "bf16", "prompt": "fp8"})

    def test_fp8_block_prompt_rows_keep_the_level_the_engine_asks(self):
        # The GEMM each level's auto picks for an fp8:block matrix, and that Core's loader takes what it keeps. The
        # kernel is a stand-in (nothing multiplies): test_device.py checks its bits.
        from importlib import import_module
        from types import SimpleNamespace
        from unittest import mock
        from crit_plugins import kernels
        from crit_plugins.assemble import exactness_shortfalls, load_module
        torch = __import__("torch")
        self.addCleanup(kernels.use_exactness, None)
        nothing = lambda *args: None   # noqa: E731
        kernel = SimpleNamespace(PLAIN=0, VISIT=1, matrix_table=nothing, row_jobs=nothing)
        codec = load_module(self.registry()[self.plugin_id()]).device_matrices
        nvfp4 = import_module(codec.__package__ + ".device_nvfp4")
        stored = {"weight": torch.zeros(256, 256, dtype=torch.uint8), "scale": torch.ones(2, 2), "block": (128, 128)}
        for asked, gemm, kept in (("repeatable", "gemm-native-blocks", "repeatable"),
                                  ("row-exact", "gemm-staged", "declared"), ("exact", "gemm-staged", "declared")):
            with self.subTest(asked=asked):
                level = {"decode": "row-exact", "prompt": asked}
                kernels.use_exactness(level)
                p = self.assemble()["projections"]
                p.device = "cpu"
                with mock.patch.object(nvfp4, "fp8_block", lambda device: kernel):
                    p.load(stored, "fp8:block")
                self.assertEqual(p.prompt_kernels["fp8"], ["fp8-block-rows " + gemm])
                self.assertEqual(p.exactness(), {"decode": "declared", "prompt": kept})
                self.assertEqual(exactness_shortfalls({"asked": level, "plugins": {self.plugin_id(): p.exactness()}}), [])

    def test_head_auto_follows_the_quality_mode_the_engine_states(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        for mode, option, head, by in ((None, "auto", "stored", None), ("preserve", "auto", "stored", None),
                                       ("speed", "auto", "fp8", "speed"), ("speed", "stored", "stored", None),
                                       ("preserve", "fp8", "fp8", None), (None, "fp8", "fp8", None)):
            kernels.use_quality_mode(mode)
            p = self.assemble(options={"head": option})["projections"]
            self.assertEqual((p.head, p.head_by), (head, by), (mode, option))
        kernels.use_quality_mode("speed")   # auto is the default
        self.assertEqual(self.assemble()["projections"].head, "fp8")
        with self.assertRaisesRegex(ValueError, "quality mode 'fast' is not one of preserve, speed"):
            kernels.use_quality_mode("fast")

    def test_resolve_prices_the_checkpoints_16_bit_matrices_as_load_holds_them(self):
        # crit_plugins.assemble.PRICES: the stored and held bytes of every 16-bit target matrix (not a routed expert,
        # an embedding table or an expert tower), the head by its role, read from the headers alone
        import sys
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from crit_plugins import kernels
        torch = __import__("torch")
        from safetensors.torch import save_file
        self.addCleanup(kernels.use_quality_mode, None)
        module = sys.modules[type(self.assemble()["projections"]).__module__]
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(folder, ignore_errors=True))
        bf16 = lambda r, c: torch.zeros(r, c, dtype=torch.bfloat16)   # noqa: E731
        save_file({"model.layers.0.self_attn.q_proj.weight": bf16(32, 96),
                   "model.layers.0.mlp.experts.0.down_proj.weight": bf16(32, 96),   # the experts slot's
                   "model.embed_tokens.weight": bf16(40, 96),                        # a lookup table
                   "model.norm.weight": torch.zeros(96, dtype=torch.bfloat16),       # not a matrix
                   "lm_head.weight": bf16(40, 96)}, str(folder / "model.safetensors"))
        (folder / "config.json").write_text('{"model_type": "llama", "hidden_size": 96}', encoding="utf-8")
        context = SimpleNamespace(model=folder)
        options = {"head": "auto", "trunk": "auto", "trunk_keep": "router"}
        kernels.use_quality_mode("speed")
        found = module.resolve(context, options, None)
        pricer = self.assemble()["projections"]
        self.assertEqual(found["stored_matrix_bytes"], 2 * (32 * 96 + 40 * 96))
        self.assertEqual(found["held_matrix_bytes"], pricer.held_bytes("bf16", 32, 96, 32 * 96 * 2)
                         + pricer.held_bytes("bf16", 40, 96, 40 * 96 * 2, "head"))
        self.assertLess(found["held_matrix_bytes"], found["stored_matrix_bytes"])   # FP8 in speed
        kernels.use_quality_mode("preserve")   # stored in preserve: held as stored
        found = module.resolve(context, options, None)
        self.assertEqual(found["held_matrix_bytes"], found["stored_matrix_bytes"])
        # No head tensor: the head is tied to the embeddings, which the model plugin loads through the slot as a
        # matrix beside the table: held as the head is, stored nowhere else (the table stays a lookup table)
        tied = folder / "tied"
        tied.mkdir()
        save_file({"model.layers.0.self_attn.q_proj.weight": bf16(32, 96),
                   "model.embed_tokens.weight": bf16(40, 96)}, str(tied / "model.safetensors"))
        (tied / "config.json").write_text('{"model_type": "llama", "hidden_size": 96}', encoding="utf-8")
        kernels.use_quality_mode("speed")
        found = module.resolve(SimpleNamespace(model=tied), options, None)
        self.assertEqual(found["stored_matrix_bytes"], 2 * 32 * 96)
        self.assertEqual(found["held_matrix_bytes"], pricer.held_bytes("bf16", 32, 96, 32 * 96 * 2)
                         + pricer.held_bytes("bf16", 40, 96, 40 * 96 * 2, "head"))

    def test_resolve_refuses_stored_prompt_activations_the_prompt_tile_would_take_to_16_bits(self):
        # Exact prompt rows run on the prompt tile, with the decode rows' bits: an FP8 checkpoint's prompt rows then
        # multiply what its decode rows do. A plan asking the stored activations of a configuration whose decode rows
        # multiply 16-bit ones is refused before any build (the loader refused it only after one).
        import sys
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from crit_plugins import kernels
        torch = __import__("torch")
        from safetensors.torch import save_file
        self.addCleanup(kernels.use_exactness, None)
        self.addCleanup(kernels.use_activations, None)
        module = sys.modules[type(self.assemble()["projections"]).__module__]
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(folder, ignore_errors=True))
        save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(32, 96).to(torch.float8_e4m3fn),
                   "model.layers.0.self_attn.q_proj.weight_scale": torch.ones(32),
                   "lm_head.weight": torch.zeros(40, 96, dtype=torch.bfloat16)}, str(folder / "model.safetensors"))
        (folder / "config.json").write_text('{"model_type": "llama", "hidden_size": 96}', encoding="utf-8")
        context = SimpleNamespace(model=folder)
        options = {"head": "fp8", "trunk": "stored", "trunk_keep": "router", "decode_activations": "bf16"}
        kernels.use_activations("stored")
        kernels.use_exactness({"decode": "row-exact", "prompt": "exact"})
        with self.assertRaisesRegex(ValueError, "asks the fp8 matrices' prompt rows to multiply fp8 activations "
                                                ".* prompt_gemm tile \\(auto for the exact prompt rows .*decode_activations bf16"):
            module.resolve(context, options, None)
        for fine in ({**options, "decode_activations": "prompt"}, {**options, "prompt_gemm": "pinned"}):
            with self.subTest(options=fine):
                module.resolve(context, fine, None)
        kernels.use_activations({"fp8": "bf16"})   # asked 16-bit prompt rows: what the tile gives
        module.resolve(context, options, None)
        kernels.use_activations("stored")
        kernels.use_exactness({"decode": "row-exact", "prompt": "repeatable"})   # no tile: prompt rows keep fp8
        module.resolve(context, options, None)
        with self.assertRaisesRegex(ValueError, "decode_formats names fp8=bf16"):
            module.resolve(context, {**options, "decode_activations": "prompt", "decode_formats": "fp8=bf16",
                                     "prompt_gemm": "tile"}, None)
        with self.assertRaisesRegex(ValueError, "pairs of quantized rows: the fp8_activations option"):
            module.resolve(context, {**options, "decode_activations": "prompt", "fp8_activations": "fp8_pair",
                                     "prompt_gemm": "tile"}, None)
        kernels.use_activations({"fp8": "pair"})
        module.resolve(context, {**options, "decode_activations": "prompt", "fp8_activations": "fp8_pair",
                                 "prompt_gemm": "tile"}, None)
        kernels.use_activations("stored")
        # A 16-bit head re-encoded to NVFP4 is weight only: its prompt rows multiply 16-bit activations.
        with self.assertRaisesRegex(ValueError, "nvfp4 matrices' prompt rows .* weight only"):
            module.resolve(context, {**options, "decode_activations": "prompt", "head": "nvfp4",
                                     "prompt_gemm": "tile"}, None)

    def test_head_auto_is_4_bit_and_trunk_auto_fp8_in_speed_with_exactness_relaxed(self):
        # speed with exactness relaxed is built for the most tokens a second: auto starts from an NVFP4 head and FP8
        # trunk matrices (weight-only NVFP4 trunks measured slower, asked_trunk); speed in strict keeps both FP8,
        # preserve and no mode keep them as stored; an option set is that way
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        cases = (("speed", "relaxed", "nvfp4", "fp8"), ("speed", "strict", "fp8", "fp8"),
                 ("speed", None, "fp8", "fp8"), ("preserve", "relaxed", "stored", "stored"),
                 (None, "relaxed", "stored", "stored"))
        for mode, setting, head, trunk in cases:
            with self.subTest(mode=mode, setting=setting):
                kernels.use_quality_mode(mode)
                kernels.use_exactness(setting)
                p = self.assemble()["projections"]
                self.assertEqual((p.head, p.trunk), (head, trunk))
                if head == "nvfp4":
                    self.assertEqual(p.head_by, "speed with exactness relaxed")
        kernels.use_quality_mode("speed")
        kernels.use_exactness("relaxed")
        p = self.assemble(options={"head": "fp8", "trunk": "stored"})["projections"]
        self.assertEqual((p.head, p.trunk, p.head_by), ("fp8", "stored", None))
        kernels.use_quality_mode("preserve")
        p = self.assemble(options={"head": "nvfp4", "trunk": "nvfp4"})["projections"]
        self.assertEqual((p.head, p.trunk), ("nvfp4", "nvfp4"))

    def test_auto_options_serve_the_prompt_activations_the_configuration_asks(self):
        # A head re-encoded to NVFP4 from 16 bits is weight only: it cannot serve "stored" (W4A4) prompt rows, so
        # with stored asked of NVFP4 head auto keeps FP8 rows (a speed+relaxed engine of the library's defaults, as
        # crit run preflight builds it, was refused at load: its prompt rows multiply {"fp8": "stored", "nvfp4":
        # "bf16"}). A weight-only prompt arithmetic asked of NVFP4 (fp8, fp16_acc, bf16) is what prompt auto takes.
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        self.addCleanup(kernels.use_activations, None)
        kernels.use_quality_mode("speed")
        kernels.use_exactness("relaxed")
        for asked, head, prompt in (("stored", "fp8", "bf16"), ({"fp8": "stored", "nvfp4": "stored"}, "fp8", "bf16"),
                                    ({"fp8": "stored", "nvfp4": "fp8"}, "nvfp4", "fp8"),
                                    ({"nvfp4": "fp16_acc"}, "nvfp4", "fp16_acc"), (None, "nvfp4", "bf16")):
            with self.subTest(asked=asked):
                kernels.use_activations(asked)
                p = self.assemble()["projections"]
                self.assertEqual((p.head, p.prompt), (head, prompt))
                if head == "fp8" and asked:
                    self.assertIn("prompt_activations", p.head_by)
        kernels.use_activations("stored")
        p = self.assemble(options={"head": "nvfp4", "prompt": "bf16"})["projections"]
        self.assertEqual((p.head, p.prompt), ("nvfp4", "bf16"), "an option set is that way")

    def test_a_plan_prices_a_4_bit_matrix_at_the_bytes_its_encoding_takes(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        torch = __import__("torch")
        kernels.use_quality_mode("speed")
        kernels.use_exactness("relaxed")
        p = self.assemble(options={"trunk": "nvfp4"})["projections"]   # head auto: nvfp4
        codec = p.held_bytes.__globals__["reencoding"]
        w = torch.randn(40, 96, generator=torch.Generator().manual_seed(3), dtype=torch.float32).to(torch.bfloat16)
        encoded = codec.stored_bytes(*codec.reencode({"weight": w}, "bf16", "nvfp4"))
        stored = 40 * 96 * 2
        self.assertEqual(p.held_bytes("bf16", 40, 96, stored, "o"), encoded)   # no padding: rows are free
        self.assertEqual(p.held_bytes("bf16", 40, 96, stored, "head"), encoded)
        self.assertEqual(p.held_bytes("bf16", 40, 96, stored, "router"), stored)   # trunk_keep
        self.assertEqual(p.held_bytes("bf16", 40, 90, 40 * 90 * 2, "gate"), 40 * 90 * 2)   # 90 columns
        self.assertLess(encoded, 40 * 96 + 4 * 40)   # under FP8's bytes

    def test_a_plan_prices_each_matrix_at_the_bytes_load_holds_it_in(self):
        # quality mode speed: trunk and head auto are fp8, trunk_keep's default leaves the router as stored
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        torch = __import__("torch")
        kernels.use_quality_mode("speed")
        p = self.assemble()["projections"]
        codec = p.held_bytes.__globals__["reencoding"]
        w = torch.randn(40, 96, generator=torch.Generator().manual_seed(3), dtype=torch.float32).to(torch.bfloat16)

        def encoded(rows):   # the bytes of the codes and scales the encoder makes of `rows` zero-padded rows
            weight = torch.cat([w, w.new_zeros(rows - 40, 96)]) if rows > 40 else w[:rows]
            return codec.stored_bytes(*codec.reencode({"weight": weight}, "bf16", "fp8"))
        stored = lambda rows, columns=96: rows * columns * 2   # noqa: E731
        self.assertEqual(p.held_bytes("bf16", 32, 96, stored(32), "down"), encoded(32))
        self.assertEqual(p.held_bytes("bf16", 32, 96, stored(32)), encoded(32))   # a role the plan does not know
        self.assertEqual(p.held_bytes("bf16", 40, 96, stored(40), "o"), encoded(48))   # padded to 48 rows
        self.assertEqual(p.held_bytes("bf16", 32, 96, stored(32), "router"), stored(32))   # trunk_keep
        self.assertEqual(p.held_bytes("bf16", 32, 90, stored(32, 90), "gate"), stored(32, 90))   # 90 columns
        self.assertEqual(p.held_bytes("bf16", 32, 96, stored(32), "head"), encoded(32))
        self.assertEqual(p.held_bytes("bf16", 40, 96, stored(40), "head"), stored(40))   # the head is never padded
        self.assertEqual(p.held_bytes("nvfp4", 32, 96, 1234, "down"), 1234)   # stored quantized: as stored
        self.assertEqual(self.assemble(options={"trunk_keep": "down"})["projections"].held_bytes(
            "bf16", 32, 96, stored(32), "down"), stored(32))
        kernels.use_quality_mode("preserve")
        p = self.assemble()["projections"]
        self.assertEqual([p.held_bytes("bf16", 32, 96, stored(32), r) for r in ("down", "head")], [stored(32)] * 2)

    def test_the_formats_differ(self):
        w = matrix(2, 64, seed=4)
        decoded = {options.get("format", "int8"): self.assemble(options=options)["projections"]
                   for options, _ in self.FORMATS[:2] + self.FORMATS[3:4]}
        rows = {name: p.dense(p.prepare(w)) for name, p in decoded.items()}
        self.assertNotEqual(rows["int8"], rows["int4"])
        self.assertNotEqual(rows["int8"], rows["nvfp4"])
