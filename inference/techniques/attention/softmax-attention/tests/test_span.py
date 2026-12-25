"""attention:span: forward_span's tokens see the sequence before their row and all of their own row, with and without a
sliding window, over a plain pool and a sliding ring, against FP64 sums; the pool keeps nothing of a span."""

from crit_plugins import StepBatch
from crit_plugins.device import PREFILL, SpanBatch
from crit_plugins.testing import PluginTestCase

USE = {"kv_cache": "attention-state"}


class SpanTests(PluginTestCase):
    def setUp(self):
        self.torch = __import__("torch")
        self.where = self.device() or "cpu"
        self.parts = self.assemble(USE)
        self.kv, self.attention = self.parts["kv_cache"], self.parts["attention"]
        g = self.torch.Generator().manual_seed(3)
        self.keys = {s: self.torch.randn(200, 2, 16, generator=g) for s in "abc"}
        self.values = {s: self.torch.randn(200, 2, 16, generator=g) for s in "abc"}

    def filled(self, lengths, dtype="fp32", ring=0):
        """A pool whose sequences hold their first `lengths` positions, written in chunks of up to 24."""
        extra = {"sliding": ring, "span": 24, "positions": 256} if ring else {}
        pool = self.kv.pool([0], 2, 16, 1024, self.where, dtype, page=16, **extra)
        for s, length in lengths.items():
            pool.open(s)
            for at in range(0, length, 24):
                count = min(24, length - at)
                batch = StepBatch.build([(s, at, count, PREFILL)], self.where)
                pool.write(0, pool.reserve(batch), self.keys[s][at:at + count].to(self.where),
                           self.values[s][at:at + count].to(self.where))
        return pool

    def spans(self, rows, dtype=None):
        torch = self.torch
        batch = StepBatch.build([(s, at, count, PREFILL) for s, at, count in rows], self.where, span=True)
        g = torch.Generator().manual_seed(7)
        q = torch.randn(batch.tokens, 4, 16, generator=g).to(self.where, dtype)
        k = torch.randn(batch.tokens, 2, 16, generator=g).to(self.where, dtype)
        v = torch.randn(batch.tokens, 2, 16, generator=g).to(self.where, dtype)
        return batch, q, k, v

    def check(self, pool, rows, window, tolerance=1e-5):
        torch = self.torch
        batch, q, k, v = self.spans(rows)
        before = {s: pool.length(s) for s, _, _ in rows}
        out = self.attention.forward_span(0, q, k, v, pool, batch, sliding=window)
        self.assertEqual({s: pool.length(s) for s, _, _ in rows}, before)   # nothing entered the pool
        for r in range(batch.rows):
            s, first, count, position = batch.row(r)
            start = max(0, position - window + 1) if window else 0
            keys = torch.cat([self.keys[s][start:position].to(self.where), k[first:first + count]]).double()
            values = torch.cat([self.values[s][start:position].to(self.where), v[first:first + count]]).double()
            for h in range(4):
                p = torch.softmax(q[first:first + count, h].double() @ keys[:, h // 2].T * 16 ** -0.5, -1)
                self.assertLess(float((out[first:first + count, h].double() - p @ values[:, h // 2]).abs().max()),
                                tolerance, (window, r, h))
        return out

    def test_a_span_sees_the_sequence_and_itself(self):
        pool = self.filled({"a": 70, "b": 3, "c": 0})
        rows = [("a", 70, 9), ("b", 3, 20), ("c", 0, 5)]
        out = self.check(pool, rows, 0)
        self.check(pool, rows, 24)
        self.check(pool, rows, 8)   # a window narrower than the span: the span still sees itself whole
        # A row's bits are its own, whatever rows share its step.
        batch, q, k, v = self.spans(rows)
        alone = StepBatch.build([("b", 3, 20, PREFILL)], self.where, span=True)
        self.assertTrue(self.torch.equal(
            self.attention.forward_span(0, q[9:29], k[9:29], v[9:29], pool, alone), out[9:29]))

    def test_a_sliding_ring_that_wrapped(self):
        pool = self.filled({"a": 190, "b": 5}, ring=24)
        self.check(pool, [("a", 190, 12), ("b", 5, 12)], 24)
        batch, q, k, v = self.spans([("a", 190, 12)])
        with self.assertRaisesRegex(ValueError, "a window of 30 positions"):
            self.attention.forward_span(0, q, k, v, pool, batch, sliding=30)

    def test_eight_bit_pages(self):
        for dtype, tolerance in (("bf16", 5e-2), ("fp8:row", 0.3)):
            with self.subTest(dtype=dtype):
                self.check(self.filled({"a": 40}, dtype), [("a", 40, 8)], 0, tolerance)

    def test_a_span_batch_replays_at_any_position(self):
        """A SpanBatch over the pool's prompt table: the gathered rows' numbers, eager and in one graph replayed at
        every position and sequence, whatever the pages hold."""
        torch = self.torch
        if str(self.where) == "cpu":
            self.skipTest("a captured graph needs a CUDA device")
        # heads of 64 read the CUDA prompt chunk, of 512 the Triton one
        for dtype, window, ring, dim in (("bf16", 0, 0, 64), ("bf16", 24, 24, 64), ("bf16", 8, 0, 64),
                                         ("fp8:row", 0, 0, 64), ("int8", 24, 24, 64), ("bf16", 8, 0, 512),
                                         ("fp8:row", 0, 0, 512), ("fp8:row", 24, 24, 512)):
            with self.subTest(dtype=dtype, window=window, ring=ring, dim=dim):
                pool = self.kv.pool([0], 2, dim, 1024, self.where, dtype, page=16, **(
                    {"sliding": ring, "span": 24, "positions": 256} if ring else {}))
                g = torch.Generator().manual_seed(5)
                keys, values = (torch.randn(200, 2, dim, generator=g).to(self.where, torch.bfloat16) for _ in range(2))
                for s, length in {"a": 190, "b": 5}.items():
                    pool.open(s)
                    for at in range(0, length, 24):
                        count = min(24, length - at)
                        step = StepBatch.build([(s, at, count, PREFILL)], self.where)
                        pool.write(0, pool.reserve(step), keys[at:at + count], values[at:at + count])
                q = torch.randn(40, 4, dim, generator=g).to(self.where, torch.bfloat16)
                k, v = (torch.randn(40, 2, dim, generator=g).to(self.where, torch.bfloat16) for _ in range(2))
                batch = SpanBatch(40, self.where)
                self.assertTrue(self.attention.captures_span(pool, 4, q.dtype))

                def run():
                    batch.derive()
                    return self.attention.forward_span(0, q, k, v, pool, batch, sliding=window)
                pool.stage_prompt(batch)
                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = run()
                before = {s: pool.length(s) for s in "ab"}
                for s, at in (("a", 190), ("b", 5), ("a", 190)):
                    pool.stage_prompt(batch.place(s, at))
                    graph.replay()
                    want = self.attention.forward_span(
                        0, q, k, v, pool, StepBatch.build([(s, at, 40, PREFILL)], self.where, span=True), sliding=window)
                    self.assertEqual({s: pool.length(s) for s in "ab"}, before)
                    self.assertLess(float((out.float() - want.float()).abs().max()), 0.1)
                    self.assertTrue(torch.equal(out, run()))

    def test_keys_of_another_shape_are_refused(self):
        pool = self.filled({"a": 4})
        batch, q, k, v = self.spans([("a", 4, 8)])
        with self.assertRaisesRegex(ValueError, "one row a query token"):
            self.attention.forward_span(0, q, k[:4], v[:4], pool, batch)
