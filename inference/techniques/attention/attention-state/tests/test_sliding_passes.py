"""The torch fallback over page tables (windows_torch) with a sliding window: rows far into a sequence read only the
passes their window reaches when the caller names the rows' first position (origin), with the same bits as a read of
every pass. Heads the split-KV reader does not take run this fallback at every step, so a row near position 200,000
read 196 passes for a 128-position window."""
from types import SimpleNamespace

from crit_plugins.assemble import load_module
from crit_plugins.testing import PluginTestCase


class SlidingPassesTests(PluginTestCase):
    def test_a_sliding_row_reads_only_the_passes_its_window_reaches_with_the_same_bits(self):
        torch = __import__("torch")
        module = load_module(self.registry()["attention-state"]).device_attention
        chunk, page, heads, dim, window = module.CHUNK, 16, 2, 8, 100
        length = 3 * chunk + 53   # the rows sit in the fourth pass; their window reaches back into the third
        g = torch.Generator().manual_seed(0)
        keys, values = torch.randn(length, 1, dim, generator=g), torch.randn(length, 1, dim, generator=g)
        read = []

        def rows_at(layer, slots):
            read.append(int(slots[0]))
            at = slots.clamp(max=length - 1)
            return keys[at], values[at]

        pool = SimpleNamespace(kv_heads=1, value_dim=dim, page=page, rows_at=rows_at)
        pages = -(-length // page)
        tables = torch.arange(pages, dtype=torch.int32)[None]
        first, columns = length - 3, 3   # a verify window of three tokens at the sequence's end
        meta = module.Windows(tables, torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32),
                              torch.full((1,), columns, dtype=torch.int32), torch.full((1,), first, dtype=torch.int32),
                              columns)
        q = torch.randn(columns, heads, dim, generator=g)
        outs = []
        for origin in (0, first):
            read.clear()
            out, found = torch.empty(columns, heads, dim), torch.empty(columns, heads)
            module.windows_torch(0, q, pool, meta, dim ** -0.5, None, None, None, out, found, length,
                                 sliding=window, origin=origin)
            outs.append((out, found, list(read)))
        (every, every_sums, every_read), (near, near_sums, near_read) = outs
        self.assertEqual(every_read, [0, chunk, 2 * chunk, 3 * chunk])
        self.assertEqual(near_read, [2 * chunk, 3 * chunk])   # the window starts at first - 99, inside the third pass
        self.assertTrue(torch.equal(every, near) and torch.equal(every_sums, near_sums))
