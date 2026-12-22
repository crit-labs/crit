"""recurrent-state-recovery's device form against its reference's (sequential-recurrence): decode and verify rows give
the same bits, prompt rows (its chunked prefill where crit's kernel recurrent-scans builds, on tensor cores or in FP32
by the prefill option, the scan otherwise) agree with the float64 recurrence within 2e-3 + 2e-2 |x|, and its three
commit strategies keep a verify window's accepted prefix with the same bits, which continue as the base plugin's
serial decode."""
from crit_plugins import StepBatch
from crit_plugins.device import DECODE, PREFILL
from crit_plugins.device import RoundBatch
from crit_plugins.testing import PluginTestCase

PROMPT = dict(atol=2e-3, rtol=2e-2)


class View:
    def __init__(self, rows, width, n_emitted):
        self.rows, self.width, self.n_emitted = rows, width, n_emitted


class DeviceTests(PluginTestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.dev = self.device()
        g = torch.Generator().manual_seed(31)
        self.kh, self.h, self.dk, self.dv = (2, 6, 64, 64) if self.dev == "cuda" else (1, 2, 8, 4)
        T = 160
        self.inputs = {"q": torch.randn(T, self.kh, self.dk, generator=g), "k": torch.randn(T, self.kh, self.dk, generator=g),
                       "v": torch.randn(T, self.h, self.dv, generator=g), "g": -torch.rand(T, self.h, generator=g) * 0.5,
                       "b": torch.rand(T, self.h, generator=g), "x": torch.randn(T, 24, generator=g)}
        self.inputs = {k: v.to(self.dev) for k, v in self.inputs.items()}
        self.weight = torch.randn(24, 4, generator=g).to(self.dev)
        self.geometry = {"keys": self.dk, "values": self.dv, "epsilon": 1e-6, "query_scale": self.dk ** -0.5,
                         "normalize_keys": True, "normalize_queries": True}

    def pool(self, plugin, widest=0):
        pool = plugin.pool([0], self.h, self.dk, self.dv, self.dev, 4, widest, (24, 4), self.kh, 1)
        pool.open("a")
        return pool

    def rows(self, plugin, pool, batch, first, count, accept=True):
        span = slice(first, first + count)
        x = plugin.convolve(0, self.inputs["x"][span], self.weight, None, pool, batch)
        out = plugin.forward(0, *(self.inputs[n][span] for n in "qkvgb"), pool, batch, self.geometry)
        if accept and not batch.round:
            pool.accept("a", count)
        return out, x

    def step(self, plugin, pool, first, count):
        """A step of one row: a decode token (one token), else a prompt chunk."""
        phase = DECODE if count == 1 else PREFILL
        return self.rows(plugin, pool, StepBatch.build([("a", first, count, phase)], self.dev), first, count)

    def test_it_has_the_device_form_and_the_rounds_methods(self):
        self.assertImplements()

    def test_closing_the_plugin_gives_every_pools_range_back_to_the_device(self):
        # The Flash-Next build's leak: the device's registry of ranges kept a closed engine's state pools.
        from crit_plugins import memory
        if self.dev != "cuda" or not memory.of("cuda").elastic_ranges:
            self.skipTest("an elastic range is the CUDA driver's")
        plugin = self.assemble(options={"elastic": True})["recurrence"]
        ranges = [self.pool(plugin).elastic.range for _ in range(2)]
        device = memory.of("cuda")
        self.assertEqual(sum(made in ranges for made in device.ranges.values()), 2)
        plugin.close()
        self.assertFalse([key for key, made in device.ranges.items() if made in ranges])
        self.assertTrue(all(not made.base for made in ranges))

    def test_a_packed_rounds_rows_have_the_rectangular_rounds_bits(self):
        """A packed round (crit_plugins.rounds' ragged verify: each row a prefix of its columns) gives each row's
        columns, its accepted prefix's state and window and the decoding after it the bits of the rectangular round, at
        every commit strategy (recurrent-scans reads the rows from the round's starts, the torch formula at host
        offsets outside a capture)."""
        torch = self.torch
        width, cols = 3, 4

        def run(commit, counts, accepted):
            plugin = self.assemble(options={"commit": commit})["recurrence"]
            pool = plugin.pool([0], self.h, self.dk, self.dv, self.dev, 4, width, (24, 4), self.kh, 2)
            for slot, name in enumerate("ab"):
                pool.open(name)
                pool.bind(slot, name)
            batch = RoundBatch(2, width, self.dev)
            frontier = torch.tensor([0, 0], device=self.dev)
            columns = torch.zeros(2, cols, dtype=torch.int64, device=self.dev)
            if counts is None:
                batch.fill(2, width, frontier, columns)
                index = torch.arange(2 * cols, device=self.dev)
            else:
                batch.fill_packed(2, width, frontier, columns, torch.tensor(counts, device=self.dev), sum(counts))
                index = batch.rows_t * cols + batch.column_t
            x = plugin.convolve(0, self.inputs["x"][index], self.weight, None, pool, batch)
            out = plugin.forward(0, *(self.inputs[n][index] for n in "qkvgb"), pool, batch, self.geometry)
            pool.commit_round(View(2, width, torch.tensor(accepted, device=self.dev)))
            for slot in range(2):
                pool.unbind(slot)
            after = []
            for name, at in (("a", 100), ("b", 110)):
                step = StepBatch.build([(name, accepted["ab".index(name)], 1, DECODE)], self.dev)
                span = slice(at, at + 1)
                after.append((plugin.convolve(0, self.inputs["x"][span], self.weight, None, pool, step),
                              plugin.forward(0, *(self.inputs[n][span] for n in "qkvgb"), pool, step, self.geometry)))
                pool.accept(name, 1)
            return out, x, index, after, [(pool.state(0, n), pool.window(0, n)) for n in "ab"]

        for commit in ("deferred", "checkpoints", "recompute"):
            for counts, accepted in (([2, 4], [2, 3]), ([1, 3], [1, 1]), ([4, 1], [4, 1])):
                with self.subTest(commit=commit, counts=counts):
                    rect = run(commit, None, accepted)
                    packed = run(commit, counts, accepted)
                    self.assertTrue(torch.equal(packed[0], rect[0].index_select(0, packed[2])))
                    self.assertTrue(torch.equal(packed[1], rect[1].index_select(0, packed[2])))
                    for (px, po), (rx, ro) in zip(packed[3], rect[3]):
                        self.assertTrue(torch.equal(px, rx) and torch.equal(po, ro))
                    for (ps, pw), (rs, rw) in zip(packed[4], rect[4]):
                        self.assertTrue(torch.equal(ps, rs) and torch.equal(pw, rw))

    def test_decode_rows_have_the_bits_of_the_reference_plugins(self):
        torch = self.torch
        mine, base = self.assemble()["recurrence"], self.reference()["recurrence"]
        pools = (self.pool(mine), self.pool(base))
        for t in range(6):
            (a, xa), (b, xb) = (self.step(p, pool, t, 1) for p, pool in zip((mine, base), pools))
            self.assertTrue(torch.equal(a, b) and torch.equal(xa, xb))
        self.assertTrue(torch.equal(pools[0].state(0, "a"), pools[1].state(0, "a")))

    def test_a_steps_prompt_rows_together_have_each_rows_bits(self):
        """Two prompt rows in one step (one convolution launch for both) give each row's outputs, window and state
        the bits of its own step."""
        torch = self.torch
        plugin = self.assemble(options={"exact_rows": 16})["recurrence"]
        together = self.pool(plugin)
        together.open("b")
        batch = StepBatch.build([("a", 0, 40, PREFILL), ("b", 0, 70, PREFILL)], self.dev)
        q, k, v, g, b, x = (torch.cat([self.inputs[n][:40], self.inputs[n][40:110]]) for n in "qkvgbx")
        xo = plugin.convolve(0, x, self.weight, None, together, batch)
        out = plugin.forward(0, q, k, v, g, b, together, batch, self.geometry)
        together.accept("a", 40)
        together.accept("b", 70)
        for name, first, count in (("a", 0, 40), ("b", 40, 70)):
            alone = plugin.pool([0], self.h, self.dk, self.dv, self.dev, 4, 0, (24, 4), self.kh, 1)
            alone.open(name)
            one = StepBatch.build([(name, 0, count, PREFILL)], self.dev)
            span = slice(first, first + count)
            xa = plugin.convolve(0, x[span], self.weight, None, alone, one)
            oa = plugin.forward(0, q[span], k[span], v[span], g[span], b[span], alone, one, self.geometry)
            alone.accept(name, count)
            self.assertTrue(torch.equal(xa, xo[span]) and torch.equal(oa, out[span]), name)
            self.assertTrue(torch.equal(alone.window(0, name), together.window(0, name)), name)
            self.assertTrue(torch.equal(alone.state(0, name), together.state(0, name)), name)

    def test_both_scan_structures_give_the_same_bits(self):
        """The scan option (recurrent-scans' pool-delta or pool-delta-pipe) changes no bit: decode rows, verify rows
        committed deferred, a scanned prompt row, the state and the convolution window."""
        torch = self.torch
        plugins = [self.assemble(options={"scan": scan, "commit": "deferred"})["recurrence"]
                   for scan in ("pool-delta", "pool-delta-pipe")]
        pools = [self.pool(p) for p in plugins]
        for first, count in ((0, 12), (12, 1), (13, 1), (14, 3), (17, 1)):
            (a, xa), (b, xb) = (self.step(p, pool, first, count) for p, pool in zip(plugins, pools))
            self.assertTrue(torch.equal(a, b) and torch.equal(xa, xb), (first, count))
        self.assertTrue(torch.equal(pools[0].state(0, "a"), pools[1].state(0, "a")))

    def test_prompt_rows_follow_the_float64_recurrence_and_the_reference_plugin(self):
        for prefill in ("tensor_pairs", "tensor_cores", "fp32"):
            with self.subTest(prefill=prefill):
                self.prompt_rows(prefill)

    def prompt_rows(self, prefill):
        torch = self.torch
        pinned = {"exact_rows": 16, "prefill": prefill}   # 150 tokens through the chunked kernels
        mine = self.assemble(options=pinned)["recurrence"]
        base = self.reference(options={"sequential-recurrence": pinned})["recurrence"]
        found = {}
        for name, plugin in (("mine", mine), ("base", base)):
            pool = self.pool(plugin)
            out, _ = self.step(plugin, pool, 0, 150)
            found[name] = (out, pool.state(0, "a").clone())
        facts = mine.facts()["recurrence_prompts"]["pools"][-1]
        if self.dev == "cuda" and mine.kernels(self.dev, self.dk) is not None:   # the kernel built: its prefill ran
            self.assertEqual(facts["chunked"], "two_pass" if prefill == "fp32" else prefill)
            self.assertIs(facts["chunked_row_invariant"], False)
            self.assertIn({"tensor_pairs": "BF16", "tensor_cores": "FP16", "fp32": "FP32"}[prefill], facts["chunked_arithmetic"])
        d = {n: t[:150].double() for n, t in self.inputs.items()}
        normal = lambda x: x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)  # noqa: E731
        S = torch.zeros(self.h, self.dk, self.dv, dtype=torch.float64, device=self.dev)
        ratio, ref = self.h // self.kh, []
        for t in range(150):
            k = normal(d["k"][t]).repeat_interleave(ratio, 0)
            q = normal(d["q"][t]).repeat_interleave(ratio, 0) * self.dk ** -0.5
            e = torch.exp(d["g"][t])
            delta = d["b"][t][:, None] * (d["v"][t] - e[:, None] * torch.einsum("hk,hkv->hv", k, S))
            S = e[:, None, None] * S + k[:, :, None] * delta[:, None, :]
            ref.append(torch.einsum("hk,hkv->hv", q, S))
        ref = torch.stack(ref)
        for name in found:
            torch.testing.assert_close(found[name][0].double(), ref, **PROMPT)
            torch.testing.assert_close(found[name][1].double(), S, **PROMPT)
        torch.testing.assert_close(found["mine"][0], found["base"][0], **PROMPT)

    def test_a_state_copied_through_its_tier_views_continues_with_the_same_bits(self):
        # The prompt cache's tiers copy a kept place's tier_views() out (a flush first applies the deferred commit)
        # and into an opened sequence of another pool of the same storage format.
        torch = self.torch
        plugin = self.assemble()["recurrence"]
        pool = self.pool(plugin, widest=2)
        for t in range(3):
            self.step(plugin, pool, t, 1)
        self.step(plugin, pool, 3, 5)                       # a prompt chunk, then a deferred decode token
        self.step(plugin, pool, 8, 1)
        saved = [view.cpu().clone() for view in pool.tier_views("a")]
        other = self.pool(plugin, widest=2)
        self.assertEqual(other.export_identity(), pool.export_identity())
        other.close("a")
        other.open("a")
        views = other.tier_views("a")
        self.assertEqual([tuple(v.shape) for v in views], [tuple(v.shape) for v in saved])
        for view, found in zip(views, saved):
            view.copy_(found.to(view.device))
        self.assertTrue(torch.equal(other.state(0, "a"), pool.state(0, "a")))
        self.assertTrue(torch.equal(other.window(0, "a"), pool.window(0, "a")))
        for t in range(9, 12):
            mine, theirs = self.step(plugin, pool, t, 1), self.step(plugin, other, t, 1)
            self.assertTrue(torch.equal(mine[0], theirs[0]) and torch.equal(mine[1], theirs[1]))

    def test_every_strategy_keeps_the_accepted_prefix_with_the_same_bits(self):
        torch = self.torch
        width = 3
        serial_plugin = self.reference()["recurrence"]
        for n in range(width + 2):
            serial = self.pool(serial_plugin)
            expected = [self.step(serial_plugin, serial, t, 1) for t in range(2 + n + 2)]
            for commit in ("deferred", "checkpoints", "recompute"):
                with self.subTest(n=n, commit=commit):
                    plugin = self.assemble(options={"commit": commit})["recurrence"]
                    pool = self.pool(plugin, widest=width)
                    for t in range(2):
                        self.step(plugin, pool, t, 1)
                    pool.bind(0, "a")
                    batch = RoundBatch(1, width, self.dev).fill(
                        1, width, torch.tensor([2], device=self.dev), torch.zeros(1, width + 1, dtype=torch.int64, device=self.dev))
                    out, x = self.rows(plugin, pool, batch, 2, width + 1)
                    pool.commit_round(View(1, width, torch.tensor([n], device=self.dev)))
                    pool.unbind(0)
                    for c in range(n):
                        self.assertTrue(torch.equal(out[c:c + 1], expected[2 + c][0]))
                        self.assertTrue(torch.equal(x[c:c + 1], expected[2 + c][1]))
                    for t in range(2):
                        got = self.step(plugin, pool, 2 + n + t, 1)
                        self.assertTrue(torch.equal(got[0], expected[2 + n + t][0]))
                        self.assertTrue(torch.equal(got[1], expected[2 + n + t][1]))
                    self.assertTrue(torch.equal(pool.state(0, "a"), serial.state(0, "a")))
                    self.assertTrue(torch.equal(pool.window(0, "a"), serial.window(0, "a")))
