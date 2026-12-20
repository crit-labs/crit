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

    def test_prefill_auto_takes_the_fp32_chunked_prefill(self):
        # tensor_cores rounds the operands to FP16, a precision lever a configuration names; auto sums in FP32.
        from crit_plugins import kernels
        self.addCleanup(kernels.use_exactness, None)
        kernels.use_exactness("repeatable")
        import importlib
        plugin = self.assemble()["recurrence"]
        device_states = importlib.import_module(type(plugin).__module__).device_states
        self.assertEqual(device_states.asked_prefill("auto"), "fp32")
        for named in ("tensor_cores", "fp32"):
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

    def test_no_steps_keep_the_state(self):
        geometry = {"keys": 2, "values": 1}
        self.assertEqual(self.assemble()["recurrence"].prefill((0.5, 0.25), [], geometry), ([], (0.5, 0.25)))
