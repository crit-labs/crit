import math
import sys

from crit_plugins.testing import cases_for
from crit_plugins.testing import PluginTestCase

CASES = cases_for(__file__)

USE = {"kv_cache": "attention-state"}


class SoftmaxAttentionTests(PluginTestCase):
    def test_it_has_the_attention_interface(self):
        self.assertImplements(self.assemble(USE))

    def test_it_takes_the_output_gate_only_where_its_kernels_fuse_it(self):
        # attention:fused: sigmoid_mul on decode rows and rounds through crit's kernels on CUDA, unless fusion is off;
        # a call fuses() refuses raises before it reads anything
        attention = self.assemble(USE)["attention"]
        cuda = attention.device_form.kernels is not None and self.device() == "cuda"
        self.assertEqual(attention.fuses("sigmoid_mul", False), cuda)
        self.assertFalse(attention.fuses("sigmoid_mul", True))
        self.assertFalse(attention.fuses("gated_add", False))
        self.assertFalse(self.assemble(USE, options={"fusion": "off"})["attention"].fuses("sigmoid_mul", False))
        if not cuda:
            with self.assertRaisesRegex(ValueError, "takes no fused sigmoid_mul"):
                attention.forward(0, None, None, None, epilogue=("sigmoid_mul", None))

    def test_one_visible_row_returns_its_value_and_masks_hold(self):
        parts = self.assemble(USE)
        kv, attention = parts["kv_cache"], parts["attention"]
        kv.open(1, 2, 2, 8)
        kv.stage(1, [[1.0, 0.0], [0.0, 1.0]], [[3.0, 4.0], [5.0, 6.0]])
        kv.commit(1)
        self.assertEqual(attention.attend(1, [[0.3, -0.2]], [0]), [[3.0, 4.0]])
        both = attention.attend(1, [[1.0, 0.0]], [1])[0]
        weight = 1 / (1 + math.exp(-1 / math.sqrt(2)))
        self.assertAlmostEqual(both[0], weight * 3 + (1 - weight) * 5)

    def test_the_attention_cases_run(self):
        out = CASES["attention"](self.assemble(USE))
        self.assertEqual([len(out[k]) for k in ("decode", "prefill", "scaled", "pending")], [1, 4, 2, 3])

    def test_memory_declares_exactly_what_the_device_form_allocates(self):
        from crit_plugins.assemble import load_module
        module = load_module(self.registry()["softmax-attention"])
        base = {"kernels": "auto", "workspace_mib": 4, "flashinfer": "auto", "flashinfer_mib": 16, "decode": "split",
                "prompt_reader": "prefill"}
        cuda = self.device() == "cuda"
        for change in ({}, {"decode": "flashinfer"}, {"flashinfer": "off"}, {"kernels": "torch"},
                       {"prompt_reader": "decode"}):
            options = dict(base, **change)
            declared = module.memory(None, options)
            torch = __import__("torch") if cuda else None
            if cuda:
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
            # attention-state's fresh buffer is its own declaration: here none, so only the attention's are counted
            form = self.assemble(USE, options=options, use_options={"attention-state": {"fresh_mib": 0}})[
                "attention"].device_form
            if not cuda:
                self.assertEqual(declared, {"device": 0, "host": 0})
                continue
            torch.cuda.synchronize()
            self.assertEqual(torch.cuda.memory_allocated() - before, declared["device"], change)
            pinned = sum(w._pin_memory_int_workspace_buffer.numel() for w in form._wrappers.values())
            self.assertEqual(pinned, declared["host"], change)
            if change.get("kernels") == "torch":
                self.assertEqual(declared, {"device": 0, "host": 0})
            form.close()

    def test_prompt_reader_auto_follows_the_level_the_engine_asks_of_its_prompt_rows(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)

        def made(asked, **options):
            kernels.use_exactness(asked and {"decode": "row-exact", "prompt": asked})
            return self.assemble(USE, options=options)["attention"]
        # crit's kernel reads the pages: reader split's own prompt reader keeps a token's bits at every chunk length,
        # and decode rows keep theirs beside any prompt reader (in torch beside none: row-exact decode rows are asked)
        kernel = made(None).device_form.kernels is not None and self.device() == "cuda"
        for asked, reader in ((None, "prefill"), ("repeatable", "prefill" if kernel else "decode"),
                              ("row-exact", "prefill" if kernel else "decode"), ("exact", "decode"),
                              ("declared", "decode")):
            self.assertEqual(made(asked).device_form.prompt_reader, reader, asked)
        self.assertEqual(made("row-exact", reader="flash").device_form.prompt_reader, "decode")   # a flash prompt chunk
        # What the rows keep, for Core to compare with what is asked.
        self.assertEqual(made("exact").exactness(), {"decode": "row-exact", "prompt": "exact"})
        # (torch reads a row's tokens in one product: repeatable)
        kept = "row-exact" if kernel else "repeatable"
        self.assertEqual(made(None).exactness(), {"decode": kept, "prompt": kept})
        self.assertEqual(made(None, reader="flash").exactness(), {"decode": kept, "prompt": "repeatable"})
        # An option set to one reader is that reader, whatever is asked.
        self.assertEqual(made("exact", prompt_reader="prefill").device_form.prompt_reader, "prefill")
        self.assertEqual(made("repeatable", prompt_reader="decode").device_form.prompt_reader, "decode")
        with self.assertRaisesRegex(ValueError, "prompt_reader decode \\(auto, for the exact prompt rows the "
                                                "configuration's exactness asks\\).*int8_qk"):
            made("exact", int8_qk=True)
        if not kernel:
            with self.assertRaisesRegex(ValueError, "for the row-exact decode rows .*ask repeatable decode rows"):
                made("repeatable", int8_qk=True)
            kernels.use_exactness({"decode": "repeatable", "prompt": "repeatable"})
            self.assertEqual(self.assemble(USE)["attention"].device_form.prompt_reader, "prefill")

    def test_an_engine_on_the_cpu_reads_its_prompts_as_torch_does_where_the_kernel_builds(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)
        reader = sys.modules[type(self.assemble(USE)["attention"].device_form).__module__].plugin_prompt_reader
        options = {"prompt_reader": "auto", "flashinfer": "off"}
        kernels.use_exactness({"decode": "row-exact", "prompt": "repeatable"})
        self.assertEqual(reader(options, True, "cuda:0"), "prefill")
        for loaded, device in ((True, "cpu"), (False, "cpu"), (False, "cuda:0")):
            self.assertEqual(reader(options, loaded, device), "decode", (loaded, device))

    def test_sparse_partitions_reach_the_device_form(self):
        """A decode row's block-sparse partitions (sparse_partitions, partitioned-attention's option too): 0 keeps
        attention-state's PIECE_PARTITIONS; another count reads decode rows apart from prompt rows."""
        made = lambda **options: self.assemble(USE, options=options)["attention"].device_form
        self.assertEqual(made().sparse_partitions, made(sparse_partitions=4).sparse_partitions)
        self.assertEqual(made(sparse_partitions=64).sparse_partitions, 64)

    def test_prompt_precision_is_quality_mode_speeds_and_off_by_default(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        form = self.assemble(USE)["attention"].device_form
        self.assertEqual(form.prompt_precision, "16-bit")
        self.assertNotIn("prompt_precision", self.assemble(USE)["attention"].facts())
        for mode in (None, "preserve"):
            kernels.use_quality_mode(mode)
            with self.assertRaisesRegex(ValueError, "prompt_precision int8-fp8 is quality mode speed's"):
                self.assemble(USE, options={"prompt_precision": "int8-fp8"})
        kernels.use_quality_mode("speed")
        attention = self.assemble(USE, options={"prompt_precision": "int8-fp8"})["attention"]
        self.assertEqual(attention.device_form.prompt_precision, "int8-fp8")
        self.assertRegex(attention.facts()["prompt_precision"], "^int8-fp8 \\(quality mode speed\\): prompt chunks")
        # Not with prompt rows read as decode rows (exact), asked or chosen by auto
        with self.assertRaisesRegex(ValueError, "prompt_reader decode reads prompt rows as decode rows"):
            self.assemble(USE, options={"prompt_precision": "int8", "prompt_reader": "decode"})
        kernels.use_exactness({"decode": "row-exact", "prompt": "exact"})
        with self.assertRaisesRegex(ValueError, "prompt_reader decode reads prompt rows as decode rows"):
            self.assemble(USE, options={"prompt_precision": "int8"})

    def test_a_low_prompt_chunk_where_the_kernel_serves_the_16_bit_reader_elsewhere(self):
        # A stand-in kernel: _chunk() sends a prompt chunk to prefill_low where low_prompt() serves the pool and the
        # call has no sliding window or distance bias, to the 16-bit prefill otherwise, and keeps why for the facts
        import types
        import torch
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        form = self.assemble(USE, options={"prompt_precision": "int8-fp8"})["attention"].device_form
        calls, refuse = [], {"why": None}

        def low_prompt(d, dv, dtype, kind, qk, pv, device, group):
            return refuse["why"]

        def prefill_low(q, k, v, kind, table, position, page, **kw):
            calls.append(("low", kw["qk"], kw["pv"], kw["group"]))

        def prefill(q, k, v, kind, table, position, page, **kw):
            calls.append(("16-bit", kw.get("sliding"), "bias" in kw))
        real = form.kernels

        class Stand(types.SimpleNamespace):
            def __getattr__(self, name):   # what the stand-in leaves out (the facts' tiles on a GPU): the kernel's
                return getattr(real, name)
        form.kernels = Stand(low_prompt=low_prompt, prefill_low=prefill_low, prefill=prefill,
                             cuda_prompt=lambda *a: False)
        pages = (torch.zeros(1), torch.zeros(1))
        pool = types.SimpleNamespace(head_dim=64, value_dim=64, dtype="bf16", page=16, layers={0: 0},
                                     layer_pages=lambda layer: pages)
        q = torch.zeros(4, 2, 64, dtype=torch.bfloat16)
        form._chunk(0, q, pool, None, 0, 0.125, torch.empty_like(q), None, None)
        form._sliding = 8
        form._chunk(0, q, pool, None, 0, 0.125, torch.empty_like(q), None, None)
        form._sliding = 0
        form._chunk(0, q, pool, None, 0, 0.125, torch.empty_like(q), None, None, bias=torch.zeros(1))
        form._chunk(0, q, pool, None, 0, 0.125, torch.empty(4, 2, 64), None, None)   # FP32 outputs
        self.assertEqual(calls, [("low", "int8", "fp8", 64), ("16-bit", 8, False), ("16-bit", 0, True),
                                 ("16-bit", 0, False)])
        self.assertEqual(form.facts()["prompt_precision_pools"], {"bf16 d64": "low-prefill"})
        refuse["why"] = "FP8 P V needs FP8 tensor cores"
        pool.dtype = "int8"
        calls.clear()
        form._chunk(0, q, pool, None, 0, 0.125, torch.empty_like(q), None, None)
        self.assertEqual(calls, [("16-bit", 0, False)])
        self.assertEqual(form.facts()["prompt_precision_pools"]["int8 d64"], "FP8 P V needs FP8 tensor cores")

    def test_stored_fp8_codes_as_they_are_where_a_chunk_brings_no_fresh_rows(self):
        import types
        import torch
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        kernels.use_quality_mode("speed")
        form = self.assemble(USE, options={"prompt_precision": "fp8-fp8"})["attention"].device_form
        self.assertRegex(form.facts()["prompt_precision"], "through paged-kv-attention's cuda-low-prefill")
        real, calls = form.kernels, []

        class Stand(types.SimpleNamespace):
            def __getattr__(self, name):
                return getattr(real, name)
        form.kernels = Stand(low_prompt=lambda *a: None, cuda_prompt=lambda *a: False,
                             prefill_low=lambda *a, **kw: calls.append((kw["qk"], kw["pv"], kw["group"])),
                             prefill=lambda *a, **kw: calls.append("16-bit"))
        pages = tuple(torch.zeros(1) for _ in range(4))
        pool = types.SimpleNamespace(head_dim=128, value_dim=128, dtype="fp8:row", page=16, layers={0: 0},
                                     layer_pages=lambda layer: pages)
        q = torch.zeros(4, 2, 128, dtype=torch.bfloat16)
        form._chunk(0, q, pool, None, 0, 0.1, torch.empty_like(q), None, None)
        form._chunk(0, q, pool, None, 0, 0.1, torch.empty_like(q), None, (q, q))
        self.assertEqual(calls, [("fp8", "fp8", 64), "16-bit"])
        self.assertEqual(form.facts()["prompt_precision_pools"], {"fp8:row d128": "cuda-low-prefill"})

    def test_its_facts_say_how_this_gpu_reads_wide_windows(self):
        attention = self.assemble(USE)["attention"]
        facts = attention.facts()
        self.assertEqual(facts["served_vs_scored"], "within the readers' rounding")   # prompt_reader prefill
        if attention.device_form.kernels is None or self.device() != "cuda":
            self.assertNotIn("split_kv_wide_windows", facts)
        else:
            self.assertRegex(facts["split_kv_wide_windows"], r"^(64-row 4-warp|32-row 2-warp) tiles")
