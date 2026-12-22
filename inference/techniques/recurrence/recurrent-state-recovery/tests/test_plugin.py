from crit_plugins.testing import PluginTestCase


class RecurrentStateRecoveryTests(PluginTestCase):
    def test_it_has_the_recurrence_interface(self):
        self.assertImplements()

    def test_it_equals_the_token_by_token_recurrence_for_every_chunk_size(self):
        for chunk_size in (1, 2, 3, 4, 7, 64):
            with self.subTest(chunk_size=chunk_size):
                self.assertMatchesReference(options={"chunk_size": chunk_size}, atol=1e-10, rtol=1e-9)

    def test_prompt_rows_auto_follows_the_level_the_engine_asks_of_its_prompt_rows(self):
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)
        for asked, prompt in ((None, "two_pass"), ("repeatable", "two_pass"), ("row-exact", "scan"), ("exact", "scan")):
            kernels.use_exactness(asked and {"decode": "row-exact", "prompt": asked})
            plugin = self.assemble()["recurrence"]
            self.assertEqual(plugin.prompt, prompt, asked)
            # no pool made: the host form's level, the two-pass chunked prefill
            self.assertEqual(plugin.exactness(), {"decode": "row-exact", "prompt": "repeatable"})
        # An option set to one way is that way, whatever is asked.
        self.assertEqual(self.assemble(options={"prompt_rows": "chunked"})["recurrence"].prompt, "two_pass")
        kernels.use_exactness("repeatable")
        self.assertEqual(self.assemble(options={"prompt_rows": "scan"})["recurrence"].prompt, "scan")

    def test_prefill_auto_takes_the_accurate_tensor_core_prefill(self):
        # tensor_cores rounds the operands to FP16, a precision lever a configuration names; auto keeps
        # every operand at FP32's accuracy (BF16 pairs).
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)
        kernels.use_exactness("repeatable")
        import importlib
        plugin = self.assemble()["recurrence"]
        device_states = importlib.import_module(type(plugin).__module__).device_states
        self.assertEqual(device_states.asked_prefill("auto"), "tensor_pairs")
        for named in ("tensor_pairs", "tensor_cores", "fp32"):
            self.assertEqual(device_states.asked_prefill(named), named)
        self.assertEqual(plugin.arithmetic, "auto")
        self.assertEqual(self.assemble(options={"prefill": "tensor_cores"})["recurrence"].arithmetic, "tensor_cores")

    def test_a_prompt_span_past_exact_rows_is_warned_of_once(self):
        # A pool whose long prompt rows reach the chunked kernel (a CUDA pool's record, as prompted() writes it): a
        # model whose prompt spans pass exact_rows hears that a long prompt's rows then follow its chunking.
        import contextlib
        import io
        plugin = self.assemble(options={"exact_rows": 1024})["recurrence"]
        record = {"decode": "scan", "chunked": "two_pass", "scan_rows": 1024}
        plugin.prompts.append(record)
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            self.assertIsNone(plugin.spans(1024))
            message = plugin.spans(2048)
            self.assertEqual(plugin.spans(4096).split(":")[0], "recurrent-state-recovery")
        self.assertIn("prompt spans of up to 2048 tokens pass exact_rows 1024", message)
        self.assertIn("Set exact_rows to 2048 or more, or the model's prefill_chunk to 1024 or less", message)
        self.assertEqual(said.getvalue().count("crit: recurrent-state-recovery: prompt spans"), 1)
        self.assertEqual(record["longest_span"], 4096)
        # Rows that never reach a chunked kernel (prompt_rows scan, or no kernel for the shape) keep the scan's bits.
        plugin.prompts[:] = [dict(record, chunked=None, scan_rows=None)]
        self.assertIsNone(plugin.spans(2048))

    def test_exact_rows_left_to_the_pairs_kernel_runs_every_prompt_row_there(self):
        # exact_rows -1 on a pool whose chunked kernel is the pairs': no prompt row runs the scan, whatever the spans,
        # and nothing is warned of (a token's bits do not follow the prompt's length); rows that are not BF16 run another
        # chunked kernel, whose crossover follows the spans as before.
        import importlib
        import types
        plugin = self.assemble()["recurrence"]
        module = importlib.import_module(type(plugin).__module__)
        states = module.device_states
        pool = types.SimpleNamespace(scan_rows=512, scan_rows_captured=512, pairs_always=True, discard=lambda: None)
        record = {"decode": "scan", "chunked": "tensor_pairs", "scan_rows": 0, "scan_rows_captured": 0,
                  "source": "exact_rows -1: every prompt row through the pairs' kernel"}
        plugin.made.append(pool)
        plugin.prompts.append(record)
        self.assertIsNone(plugin.spans(4096))
        self.assertEqual((record["scan_rows"], record["scan_rows_captured"], record["longest_span"]), (0, 0, 4096))
        for captured in (False, True):
            self.assertEqual(states.crossover(pool, "tensor_pairs", captured), 0)
            self.assertEqual(states.crossover(pool, "two_pass", captured), 4096)
        pool.pairs_always = False   # exact_rows names a length: the scan runs rows up to it
        self.assertEqual(states.crossover(pool, "tensor_pairs", True), 4096)

    def test_exact_rows_left_to_follow_the_spans_runs_every_span_through_the_scan(self):
        # exact_rows -1 (the default): the model's longest prompt span, so a prefix's rows equal the whole prompt's at
        # every span. A span of 1,024 tokens (a prefill_chunk a route pinned for another model) under a fixed 512 put
        # a 583-token prompt's rows on the chunked kernel and a 255-token prefix's on the scan: smoke's causal and
        # decode_matches_prefill compared rows of two summation orders.
        import contextlib
        import io
        import types
        plugin = self.assemble()["recurrence"]
        self.assertEqual(plugin.exact_rows, -1)
        pool = types.SimpleNamespace(scan_rows=512, scan_rows_captured=512, discard=lambda: None)
        record = {"decode": "scan", "chunked": "two_pass", "scan_rows": 512, "scan_rows_captured": 512}
        plugin.made.append(pool)
        plugin.prompts.append(record)
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            self.assertIsNone(plugin.spans(1024))
        self.assertEqual((pool.scan_rows, pool.scan_rows_captured), (1024, 1024))
        self.assertEqual((record["scan_rows"], record["scan_rows_captured"], record["source"]),
                         (1024, 1024, "exact_rows -1: the longest prompt span"))
        self.assertEqual(said.getvalue(), "")
        plugin.spans(256)   # a shorter span keeps the default's 512
        self.assertEqual(pool.scan_rows, 512)

    def test_no_steps_keep_the_state(self):
        geometry = {"keys": 2, "values": 1}
        self.assertEqual(self.assemble()["recurrence"].prefill((0.5, 0.25), [], geometry), ([], (0.5, 0.25)))
