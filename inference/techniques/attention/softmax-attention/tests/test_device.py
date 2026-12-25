"""softmax-attention's device form equals its host form over the same rows, and a batch equals its rows alone."""
from crit_plugins import StepBatch
from crit_plugins.device import DECODE, PREFILL
from crit_plugins.testing import PluginTestCase

USE = {"kv_cache": "attention-state"}


class DeviceAttentionTests(PluginTestCase):
    def setUp(self):
        self.torch = __import__("torch") if self.device() else None
        self.parts = self.assemble(USE)
        self.kv, self.attention = self.parts["kv_cache"], self.parts["attention"]
        self.pool = self.kv.pool([0], 2, 8, 512, self.device(), "fp32", page=16)
        g = self.torch.Generator().manual_seed(11)
        self.keys = {s: self.torch.randn(40, 2, 8, generator=g) for s in "abc"}
        self.values = {s: self.torch.randn(40, 2, 8, generator=g) for s in "abc"}
        for s in "abc":
            self.pool.open(s)
            self.kv.open(s, 8, 8, 64)

    def write(self, rows):
        """Write rows of (sequence, first position, count, phase) into the pool and the host form; returns the batch."""
        batch = StepBatch.build(rows, self.device())
        slots = self.pool.reserve(batch)
        keys = self.torch.cat([self.keys[s][p:p + n] for s, p, n, _ in rows]).to(self.device())
        values = self.torch.cat([self.values[s][p:p + n] for s, p, n, _ in rows]).to(self.device())
        self.pool.write(0, slots, keys, values)
        for s, p, n, _ in rows:
            # The host form keeps one head per sequence here: each kv head is a sequence of its own.
            for head in range(2):
                name = f"{s}{head}"
                if name not in self.kv.states:
                    self.kv.open(name, 8, 8, 64)
                self.kv.stage(name, self.keys[s][p:p + n, head].tolist(), self.values[s][p:p + n, head].tolist())
                self.kv.commit(name)
        return batch

    def test_the_device_form_equals_the_host_form_with_grouped_heads(self):
        batch = self.write([("a", 0, 13, PREFILL), ("b", 0, 1, PREFILL), ("c", 0, 7, PREFILL)])
        queries = self.torch.randn(batch.tokens, 4, 8, generator=self.torch.Generator().manual_seed(3))
        out = self.attention.forward(0, queries.to(self.device()), self.pool, batch).cpu()
        for r in range(batch.rows):
            sequence, first, count, position = batch.row(r)
            for t in range(count):
                for head in range(4):   # query heads 0, 1 read kv head 0; 2, 3 read kv head 1
                    host = self.attention.attend(f"{sequence}{head // 2}", [queries[first + t, head].tolist()],
                                                 [position + t])[0]
                    self.assertClose(out[first + t, head].tolist(), host, atol=1e-5, rtol=1e-4)

    def test_the_torch_path_states_its_levels_and_keeps_them(self):
        # Beside a prompt reader a row's tokens are one product (repeatable). With prompt_reader decode each is read
        # alone: a token has the same bits decoded, in a verify window (row-exact) and in a prompt chunk (exact).
        reader = self.assemble(USE, options={"kernels": "torch"})["attention"]
        self.assertEqual(reader.exactness(), {"decode": "repeatable", "prompt": "repeatable"})
        exact = self.assemble(USE, options={"kernels": "torch", "prompt_reader": "decode"})
        kv, attention = exact["kv_cache"], exact["attention"]
        self.assertEqual(attention.exactness(), {"decode": "row-exact", "prompt": "exact"})
        torch, device, g = self.torch, self.device(), self.torch.Generator().manual_seed(5)
        for latent in (0, 48):   # plain attention, then one KV head's latents of 48 and rotary keys of 16
            shape = (1, 64) if latent else (4, 64)
            keys, values = (torch.randn(64, *shape, generator=g).to(device) for _ in range(2))
            queries = torch.randn(64, 8, 64, generator=g).to(device)

            def read(phase, counts):
                """The 64 tokens' outputs, read in rows of these lengths."""
                pool = kv.pool([0], *shape, 512, device, "fp32", page=16, value_dim=0 if latent else None)
                pool.open("a")
                found, at = [], 0
                for count in counts:
                    batch, span = StepBatch.build([("a", at, count, phase)], device), slice(at, at + count)
                    pool.write(0, pool.reserve(batch), keys[span], None if latent else values[span])
                    found.append(attention.forward(0, queries[span], pool, batch, latent=latent))
                    at += count
                return torch.cat(found)
            alone = read(DECODE, [1] * 64)
            self.assertTrue(torch.equal(read(DECODE, [5, 16, 3, 40]), alone), f"windows, latent {latent}")
            self.assertTrue(torch.equal(read(PREFILL, [37, 27]), alone), f"prompt chunks, latent {latent}")

    def test_decode_rows_after_a_prefill_and_a_batch_equal_their_rows_alone(self):
        self.write([("a", 0, 20, PREFILL), ("b", 0, 9, PREFILL)])
        batch = self.write([("a", 20, 1, DECODE), ("b", 9, 3, DECODE), ("c", 0, 5, PREFILL)])   # a decode, a verify window, a prompt
        queries = self.torch.randn(batch.tokens, 4, 8, generator=self.torch.Generator().manual_seed(4)).to(self.device())
        together = self.attention.forward(0, queries, self.pool, batch)
        for r in range(batch.rows):
            sequence, first, count, position = batch.row(r)
            alone = StepBatch.build([(sequence, position, count, batch.phases[r])], self.device())
            single = self.attention.forward(0, queries[first:first + count], self.pool, alone)
            self.assertTrue(self.torch.equal(single, together[first:first + count]), sequence)
