from crit_plugins.testing import PluginTestCase, path_calls


class DenseProjectionsTests(PluginTestCase):
    def test_it_has_the_projections_interface(self):
        self.assertImplements()

    def test_its_device_form_gives_fp32_logits_on_the_cpu_too(self):
        # torch has no CPU kernel for a BF16 GEMM into FP32 (aten::mm.dtype): the CPU path multiplies the BF16 values
        # in FP32, the same products and FP32 sums.
        self.device()
        import torch
        p = self.assemble()["projections"]
        g = torch.Generator().manual_seed(3)
        m = p.load({"weight": torch.randn(24, 64, generator=g)}, "bf16")
        x = torch.randn(11, 64, generator=g).to(torch.bfloat16)
        for rows in (1, 5, 11):
            found = p.matmul(x[:rows], m, torch.float32, prompt=rows > 8)   # 11 rows: a prompt chunk
            self.assertEqual(found.dtype, torch.float32)
            self.assertClose(found.tolist(), (x[:rows].float() @ m.float().t()).tolist(), atol=1e-5, rtol=1e-5)

    def test_calls_are_captured_at_once(self):
        # captures:projections: a prompt chunk's GEMM and a decode row a call, in either dtype, none run before
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        import torch
        p = self.assemble()["projections"]
        m = p.load({"weight": torch.randn(24, 64, device="cuda")}, "bf16")
        x = torch.randn(64, 64, device="cuda").to(torch.bfloat16)
        self.assertCapturesAtOnce(*[
            lambda rows=rows, dtype=dtype: p.matmul(x[:rows], m, dtype, prompt=rows > 8)
            for rows in (64, 16, 3, 1) for dtype in (None, torch.float32)])

    def test_a_chunk_padded_into_a_captured_bucket_has_the_unpadded_chunks_rows(self):
        # prompts:projections through crit_plugins.prompt_graphs: the gemm path's rows follow the bucket's length (the
        # same values, rounded apart); the rows path says why it is not captured
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        import torch
        from crit_plugins.prompt_graphs import PromptGraphs
        p = self.assemble()["projections"]
        self.assertEqual(p.round_problems(prompt=True), [])
        rows = self.assemble(options={"prompt": "rows"})["projections"]
        self.assertIn("a launch a row", rows.round_problems(prompt=True)[0])
        self.assertEqual(rows.round_problems(), [])
        g = torch.Generator().manual_seed(4)
        table = torch.randn(97, 256, generator=g).cuda().bfloat16()
        matrix = p.load({"weight": torch.randn(32, 256, generator=g).cuda()}, "bf16")
        prompts = PromptGraphs(lambda batch: p.matmul(table.index_select(0, batch.tokens_t), matrix, prompt=True),
                               device="cuda", buckets=(16, 128))
        self.assertEqual(prompts.prepare(), [16, 128])
        tokens = [(7 * t) % 97 for t in range(128)]
        for count in (3, 16, 40, 128):
            got = prompts.run(0, 0, tokens[:count])[:count]
            torch.testing.assert_close(got, p.matmul(table[tokens[:count]], matrix, prompt=True), atol=0.3, rtol=1e-2)

    def test_it_says_it_re_encodes_no_draft_matrix_and_refuses_one(self):
        # Its facts name no projections:draft-<encoding>, so a model plugin's draft-precision auto keeps a drafter's
        # matrices as stored here; asked one anyway (an option set), load() refuses it.
        self.device()
        import torch
        self.assertFalse([f for f in self.registry()[self.plugin_id()]["provides"] if f.startswith("projections:draft-")])
        p = self.assemble()["projections"]
        weight = {"weight": torch.ones(4, 8)}
        self.assertEqual(p.load(weight, "bf16", encode="bf16").dtype, torch.bfloat16)
        for encode in ("nvfp4", "fp8"):
            with self.assertRaisesRegex(ValueError, "re-encoding to " + encode):
                p.load(weight, "bf16", encode=encode)

    def test_it_multiplies(self):
        p = self.assemble()["projections"]
        w = p.prepare([[1, 2], [3, 4], [0, -1]])
        self.assertEqual(p.project(w, [[1.0, 1.0], [2.0, 0.5]]), [[3.0, 7.0, -1.0], [3.0, 8.0, -0.5]])
        self.assertEqual(p.dense(w), [[1.0, 2.0], [3.0, 4.0], [0.0, -1.0]])

    def test_a_decode_rows_call_follows_its_phase(self):
        # Routing conformance: decode tokens one row a call (each its own bits) at every step of the grid, verify
        # windows past the decode rows too; a prompt chunk one GEMM of its rows (row_invariance prompt_rows false:
        # its kernel may follow the chunk's length).
        import torch
        p = self.assemble()["projections"]
        m = p.load({"weight": torch.zeros(8, 32)}, "bf16")
        found = self.assertProjectionsRouteByPhase(p, m, 32, path_calls(p))
        self.assertEqual(list(found["decode"]), [("rows",)])

    def test_its_prompt_path_follows_the_level_asked_and_keeps_the_level_it_states(self):
        # auto: one GEMM a prompt chunk (repeatable) unless the engine asks exact prompt rows, then one row a call as
        # a decode row is (exact); the rows path's prompt rows have the decode rows' bits, at every chunk length
        import torch
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)
        found = {}
        for asked, path in ((None, "gemm"), ("relaxed", "gemm"), ({"decode": "row-exact", "prompt": "row-exact"},
                                                                 "gemm"), ("strict", "rows")):
            kernels.use_exactness(asked)
            p = self.assemble()["projections"]
            self.assertEqual(p.prompt, path, asked)
            found[path] = p
        kernels.use_exactness(None)
        self.assertEqual(found["gemm"].exactness(), {"decode": "row-exact", "prompt": "repeatable"})
        self.assertEqual(found["rows"].exactness(), {"decode": "row-exact", "prompt": "exact"})
        weight = torch.randn(24, 64, generator=torch.Generator().manual_seed(1)).to(self.device())
        for p in found.values():
            self.assertPathsCompute(p.paths, p.load({"weight": weight}, "bf16"), 64)
        self.assertEqual(found["rows"].facts()["row_invariance"], {"rows": 8, "prompt_rows": True,
                                                                     "prompt_exact": True})
        self.assertEqual(self.assemble(options={"prompt": "rows"})["projections"].prompt, "rows")
        p = found["rows"]
        g = torch.Generator().manual_seed(2)
        m = p.load({"weight": torch.randn(48, 96, generator=g)}, "bf16")
        x = torch.randn(37, 96, generator=g).bfloat16()
        for out_dtype in (None, torch.float32):
            for first, count in ((0, 37), (5, 16), (30, 7)):
                prompt = p.matmul(x[first:first + count], m, out_dtype, prompt=True)
                for r in range(count):
                    decoded = p.matmul(x[first + r:first + r + 1], m, out_dtype, prompt=False)
                    self.assertTrue(torch.equal(prompt[r:r + 1], decoded), (out_dtype, first, r))
        with self.assertRaisesRegex(ValueError, "option prompt is one of"):   # the manifest refuses it
            self.assemble(options={"prompt": "tile"})
