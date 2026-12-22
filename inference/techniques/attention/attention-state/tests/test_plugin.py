from crit_plugins.testing import cases_for
from crit_plugins.testing import PluginTestCase

CASES = cases_for(__file__)


class AttentionStateTests(PluginTestCase):
    def test_it_has_the_kv_cache_interface(self):
        self.assertImplements()

    def test_commit_keeps_the_accepted_prefix_and_a_fork_shares_it(self):
        out = CASES["kv_cache"](self.assemble())
        self.assertEqual(len(out["pending"]), 5)
        self.assertEqual([row[0] for row in out["committed"]], [0, 1, 2, 3])
        self.assertEqual(len(out["fork"]), 6)
        self.assertEqual(out["fork"][:4], out["parent"])
        self.assertEqual(len(out["parent"]), 4)

    def test_in_speed_with_exactness_relaxed_kv_pages_are_8_bit_at_most(self):
        # The rule (docs/PLUGINS.md#precision): an engine built for the most tokens a second keeps its keys and values
        # in 8 bits at most. A pool of keys and values in 16 or 32 bits is refused there, naming the rule and the
        # setting; a pool of keys only (a block's index keys) and every pool in preserve or strict are as before.
        from crit_plugins import kernels
        self.addCleanup(kernels.use_quality_mode, None)
        self.addCleanup(kernels.use_exactness, None)
        kv = self.assemble()["kv_cache"]
        kernels.use_quality_mode("speed")
        kernels.use_exactness("relaxed")
        for dtype in ("bf16", "fp16", "fp32"):
            with self.assertRaisesRegex(ValueError, "8 bits at most.*quality mode speed with exactness relaxed"):
                kv.pool([0], 1, 16, 32, "cpu", dtype)
        kv.pool([0], 1, 16, 32, "cpu", "fp8:row")
        kv.pool([0], 1, 16, 32, "cpu", "bf16", value_dim=0)    # keys only: no KV pages
        kernels.use_exactness("strict")
        kv.pool([0], 1, 16, 32, "cpu", "bf16")
        kernels.use_exactness("relaxed")
        kernels.use_quality_mode("preserve")
        kv.pool([0], 1, 16, 32, "cpu", "bf16")

    def test_capacity_is_kept(self):
        kv = self.assemble()["kv_cache"]
        kv.open(1, 2, 2, 2)
        kv.stage(1, [[0.0, 1.0], [1.0, 0.0]], [[1.0, 1.0], [2.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "capacity"):
            kv.stage(1, [[0.0, 0.0]], [[0.0, 0.0]])

    def test_its_pages_compute_none_of_the_rows_numbers_without_the_fresh_buffer(self):
        # A pool's pages hold each row as written: they state None for both phases (the attention plugin states the
        # level of the rows it reads); only FP8 or INT8 pages with the fresh buffer (CUDA) make prompt rows read
        # their own chunk otherwise than a decode row does (repeatable).
        if not self.device():
            self.skipTest("torch")
        import torch
        from crit_plugins import StepBatch
        from crit_plugins.device import PREFILL
        kv = self.assemble()["kv_cache"]
        self.assertEqual(kv.exactness(), {"decode": None, "prompt": None})
        pool = kv.pool([0], 2, 8, 64, "cpu", "bf16", page=16)
        pool.open("a")
        keys, values = torch.randn(5, 2, 8).bfloat16(), torch.randn(5, 2, 8).bfloat16()
        pool.write(0, pool.reserve(StepBatch.build([("a", 0, 5, PREFILL)], "cpu")), keys, values)
        found = pool.gather(0, "a", 5)
        self.assertTrue(torch.equal(found[0], keys) and torch.equal(found[1], values))
        self.assertEqual(kv.exactness(), {"decode": None, "prompt": None})
