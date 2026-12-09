"""softmax-attention and attention-state over a packed round (crit_plugins.rounds' ragged verify: each row a prefix of
its columns, RoundBatch.fill_packed): its tokens reserve the KV slots and read the attention of the same rows' columns
in the rectangular round, bit for bit, on every page type the device reads (crit's split-KV reader on a GPU, its torch
fallback elsewhere)."""
from crit_plugins import StepBatch
from crit_plugins.device import PREFILL, RoundBatch
from crit_plugins.testing import PluginTestCase

USE = {"kv_cache": "attention-state"}
HQ, HKV, D = 4, 2, 64


class PackedRoundTests(PluginTestCase):
    def setUp(self):
        self.torch = __import__("torch")
        self.dev = self.device()
        parts = self.assemble(USE)
        self.kv, self.attention = parts["kv_cache"], parts["attention"]
        self.types = ("bf16", "fp16", "fp8", "fp8:row", "int8") if self.dev == "cuda" else ("bf16", "int8")

    def values(self, positions, seed):
        torch = self.torch
        rows = [torch.randn(2, HKV, D, generator=torch.Generator().manual_seed(seed * 1_000_003 + int(p)))
                for p in positions]
        both = torch.stack(rows).to(self.dev)
        return both[:, 0], both[:, 1]

    def queries(self, positions, seed):
        torch = self.torch
        return torch.stack([torch.randn(HQ, D, generator=torch.Generator().manual_seed(seed * 7 + int(p)))
                            for p in positions]).to(self.dev).to(torch.bfloat16)

    def round(self, dtype, counts):
        """One round of rows a (at 40) and b (at 13), width 4: rectangular (counts None) or packed; returns its
        attention, each token's (row, column) and its KV slots."""
        torch = self.torch
        pool = self.kv.pool([0], HKV, D, 1024, self.dev, dtype, page=16)
        if dtype == "fp8":
            pool.set_scales(0, 0.02, 0.03)
        for sequence, n in (("a", 40), ("b", 13)):
            pool.open(sequence)
            batch = StepBatch.build([(sequence, 0, n, PREFILL)], self.dev)
            keys, values = self.values(range(n), 5)
            pool.write(0, pool.reserve(batch), keys, values)
            pool.keep(sequence, n)
        pool.bind(0, "a", 64)
        pool.bind(1, "b", 64)
        batch = RoundBatch(2, 4, self.dev)
        frontier = torch.tensor([40, 13], device=self.dev)
        columns = torch.zeros(2, 5, dtype=torch.int64, device=self.dev)
        if counts is None:
            batch.fill(2, 4, frontier, columns)
        else:
            batch.fill_packed(2, 4, frontier, columns, torch.tensor(counts, device=self.dev), sum(counts))
        positions = batch.positions_t.tolist()
        keys, values = self.values(positions, 5)
        slots = pool.reserve(batch)
        pool.write(0, slots, keys, values)
        out = self.attention.forward(0, self.queries(positions, 9), pool, batch)
        cells = list(zip(batch.rows_t.tolist(), [p - (40, 13)[r] for r, p in zip(batch.rows_t.tolist(), positions)]))
        return out, cells, slots.tolist()

    def test_a_packed_rounds_tokens_read_the_rectangular_rounds_bits(self):
        for dtype in self.types:
            rect, cells, slots = self.round(dtype, None)
            at = {cell: i for i, cell in enumerate(cells)}
            for counts in ([2, 5], [1, 1], [5, 3]):
                with self.subTest(dtype=dtype, counts=counts):
                    packed, packed_cells, packed_slots = self.round(dtype, counts)
                    self.assertEqual(packed_cells, [(r, c) for r, n in enumerate(counts) for c in range(n)])
                    index = [at[cell] for cell in packed_cells]
                    self.assertEqual(packed_slots, [slots[i] for i in index])
                    self.assertTrue(self.torch.equal(packed, rect[index]), (dtype, counts))
