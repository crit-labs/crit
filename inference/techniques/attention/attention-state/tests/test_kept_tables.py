"""attention-state's kept device tables: a sequence's device page table lives in a buffer of its own across steps
(pages.py _kept_table), grown by powers of two, its old buffer and a closed sequence's kept as spares for others, so no
table a step makes outlives the step in Core's step pool."""
from crit_plugins import StepBatch
from crit_plugins.device import PREFILL
from crit_plugins.testing import PluginTestCase


class KeptTableTests(PluginTestCase):
    def pool(self, tokens=8192, page=16):
        self.torch = __import__("torch")
        device = self.device()
        kv = self.assemble(options={"page": page})["kv_cache"]
        return kv.pool([0], 2, 4, tokens, device, "fp32"), device

    def reserve(self, pool, device, rows):
        pool.reserve(StepBatch.build([(*row, PREFILL) for row in rows], device))

    def test_tables_grow_and_spares_are_reused_by_identity_not_by_value(self):
        pool, device = self.pool()
        for s in (1, 2, 3):
            pool.open(s)
        self.reserve(pool, device, [(1, 0, 16), (2, 0, 16)])
        first = pool._table_store[1]
        for done in range(16, 16 * 300, 1024):   # sequence 1 grows past the floor: its old buffer becomes a spare
            self.reserve(pool, device, [(1, done, 1024)])
        self.assertGreater(pool._table_store[1].numel(), first.numel())
        self.assertTrue(any(b is first for b in pool._table_spare))
        pool.close(2)   # a closed sequence's buffer is kept too: several spares of different sizes
        self.reserve(pool, device, [(3, 0, 16)])   # takes a spare by position, never comparing tensors elementwise
        for sequence in (1, 3):
            table = pool.device_tables[sequence]
            self.assertEqual(table.tolist(), pool._logical(pool.tables[sequence], table.numel()))
