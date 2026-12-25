"""householder-recurrence against the plain pooled recurrence it runs over sub-tokens: a token of `steps` updates has
the bits of its steps sub-token rows run as one row of the plain pool (decode, a prompt chunk, a prompt chunk then
decoding), the convolution's window counts tokens (the plain window pool's bits), a captured round keeps its accepted
tokens' states and windows as decoding them does, a captured prompt chunk's padding changes neither, and without steps it
is the plain recurrence (the slot's reference over the token-by-token recurrence)."""
from crit_plugins import StepBatch
from crit_plugins.device import DECODE, PREFILL, PromptBatch, RoundBatch
from crit_plugins.testing import PluginTestCase

STEPS = 3


class View:
    def __init__(self, rows, width, n_emitted):
        self.rows, self.width, self.n_emitted = rows, width, n_emitted


class HouseholderTests(PluginTestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.dev = self.device()
        g = torch.Generator().manual_seed(7)
        self.kh, self.h, self.dk, self.dv = (2, 6, 64, 64) if self.dev == "cuda" else (1, 2, 8, 4)
        T = 128   # tokens
        n = STEPS * T
        # a token's sub-tokens: keys, values and betas of each update; the decay on the first, the query on the last
        first = (torch.arange(n) % STEPS == 0).float()[:, None]
        last = (torch.arange(n) % STEPS == STEPS - 1).float()[:, None, None]
        self.sub = {"q": torch.randn(n, self.kh, self.dk, generator=g) * last,
                    "k": torch.randn(n, self.kh, self.dk, generator=g),
                    "v": torch.randn(n, self.h, self.dv, generator=g),
                    "g": -torch.rand(n, self.h, generator=g) * 0.5 * first,
                    "b": torch.rand(n, self.h, generator=g)}
        self.sub = {k: v.to(self.dev) for k, v in self.sub.items()}
        self.x = torch.randn(T, 24, generator=g).to(self.dev)
        self.weight = torch.randn(24, 4, generator=g).to(self.dev)
        self.geometry = {"keys": self.dk, "values": self.dv, "epsilon": 1e-6, "query_scale": self.dk ** -0.5,
                         "normalize_keys": True, "normalize_queries": True}

    def plugins(self, widest=0, **options):
        """(householder plugin and pool, plain plugin and its pool of sub-tokens, plain window pool)."""
        mine = self.assemble(options=options)["recurrence"]
        mine.householder(STEPS)
        pool = mine.pool([0], self.h, self.dk, self.dv, self.dev, 4, widest, (24, 4), self.kh, 1)
        plain = self.assemble(options=options)["recurrence"]
        states = plain.pool([0], self.h, self.dk, self.dv, self.dev, 4, STEPS * (widest + 1) - 1, None, self.kh, 1)
        windows = plain.pool([0], 1, 1, 1, self.dev, 4, widest, (24, 4), None, 1)
        for p in (pool, states, windows):
            p.open("a")
        return mine, pool, plain, states, windows

    def sub_rows(self, first, count):
        return [self.sub[n][STEPS * first:STEPS * (first + count)] for n in "qkvgb"]

    def tokens(self, plugin, pool, first, count, phase):
        batch = StepBatch.build([("a", first, count, phase)], self.dev)
        x = plugin.convolve(0, self.x[first:first + count], self.weight, None, pool, batch)
        out = plugin.forward(0, *self.sub_rows(first, count), pool, batch, self.geometry)
        pool.accept("a", count)
        return out, x

    def plain_tokens(self, plugin, states, windows, first, count, phase):
        x = plugin.convolve(0, self.x[first:first + count], self.weight, None, windows,
                            StepBatch.build([("a", first, count, phase)], self.dev))
        out = plugin.forward(0, *self.sub_rows(first, count), states,
                             StepBatch.build([("a", STEPS * first, STEPS * count, phase)], self.dev), self.geometry)
        states.accept("a", STEPS * count)
        windows.accept("a", count)
        return out, x

    def assertSame(self, a, b):
        self.assertTrue(self.torch.equal(a, b), (a - b).abs().max().item() if a.shape == b.shape else (a.shape, b.shape))

    def test_it_has_the_recurrence_interface(self):
        self.assertImplements()

    def test_without_steps_it_is_the_token_by_token_recurrence(self):
        self.assertMatchesReference(atol=1e-10, rtol=1e-9)

    def test_decode_tokens_have_the_bits_of_their_sub_token_rows(self):
        mine, pool, plain, states, windows = self.plugins()
        for t in range(6):
            a, xa = self.tokens(mine, pool, t, 1, DECODE)
            b, xb = self.plain_tokens(plain, states, windows, t, 1, DECODE)
            self.assertSame(a, b)
            self.assertSame(xa, xb)
        self.assertSame(pool.state(0, "a"), states.state(0, "a"))
        self.assertSame(pool.window(0, "a"), windows.window(0, "a"))

    def test_prompt_chunks_then_decoding_have_the_bits_of_their_sub_token_rows(self):
        mine, pool, plain, states, windows = self.plugins()
        at = 0
        for count, phase in ((7, PREFILL), (5, PREFILL), (1, DECODE), (1, DECODE)):
            a, xa = self.tokens(mine, pool, at, count, phase)
            b, xb = self.plain_tokens(plain, states, windows, at, count, phase)
            self.assertSame(a, b)
            self.assertSame(xa, xb)
            at += count
        self.assertSame(pool.state(0, "a"), states.state(0, "a"))

    def test_a_round_keeps_its_accepted_tokens_as_decoding_them_does(self):
        """A captured round of width 2 (three tokens a row, nine sub-tokens) commits n_emitted tokens: the state and
        window after it, and the token decoded after it, are those of decoding the accepted tokens one by one."""
        torch = self.torch
        width = 2
        for accepted in (1, 2, 3):
            with self.subTest(accepted=accepted):
                mine, pool, *_ = self.plugins(widest=width)
                self.tokens(mine, pool, 0, 4, PREFILL)
                pool.bind(0, "a")
                batch = RoundBatch(1, width, self.dev)
                batch.fill(1, width, torch.tensor([4], device=self.dev),
                           torch.zeros(1, width + 1, dtype=torch.int64, device=self.dev))
                mine.convolve(0, self.x[4:4 + width + 1], self.weight, None, pool, batch)
                rows = mine.forward(0, *self.sub_rows(4, width + 1), pool, batch, self.geometry)
                pool.commit_round(View(1, width, torch.tensor([accepted], device=self.dev)))
                pool.unbind(0)
                after = self.tokens(mine, pool, 4 + accepted, 1, DECODE)

                serial, spool, *_ = self.plugins(widest=width)
                self.tokens(serial, spool, 0, 4, PREFILL)
                decoded = [self.tokens(serial, spool, 4 + i, 1, DECODE)[0] for i in range(accepted)]
                again = self.tokens(serial, spool, 4 + accepted, 1, DECODE)
                for i in range(accepted):   # each accepted token's last sub-token read
                    self.assertSame(rows[STEPS * i + STEPS - 1:STEPS * i + STEPS], decoded[i][STEPS - 1:STEPS])
                self.assertSame(after[0], again[0])
                self.assertSame(after[1], again[1])

    def test_a_captured_prompt_chunk_keeps_its_real_tokens_alone(self):
        """A chunk of fewer tokens than its bucket, whose padding rows hold values, replayed from a graph captured over
        padding alone: the eager chunk's outputs, state and window, and close to those of its tokens without padding."""
        torch = self.torch
        if self.dev != "cuda":
            self.skipTest("CUDA graphs")
        from crit_plugins.prompt_graphs import PromptGraphs

        def graphs(plugin, pool):
            return PromptGraphs(lambda batch: (
                plugin.convolve(0, self.x[:batch.bucket], self.weight, None, pool, batch),
                plugin.forward(0, *self.sub_rows(0, batch.bucket), pool, batch, self.geometry)),
                device=self.dev, buckets=(16, 128), pools=(pool,))
        for options in ({}, {"exact_rows": 16, "prefill": "fp32"}):   # the scan, and the chunked kernel, which masks
            mine, pool, *_ = self.plugins(**options)
            eager, epool, *_ = self.plugins(**options)
            plain, ppool, *_ = self.plugins(**options)
            captured, called = graphs(mine, pool), graphs(eager, epool)
            self.assertEqual(captured.prepare(), [16, 128])
            at = 0
            for bucket, count in ((16, 10), (128, 70), (16, 1), (128, 128)):
                with self.subTest(options=options, bucket=bucket, count=count):
                    x, y = (t.clone() for t in captured.run("a", at, [0] * count))
                    ex, ey = called.run_eager("a", at, [0] * count, bucket)
                    self.assertSame(x[:count], ex[:count])
                    self.assertSame(y[:STEPS * count], ey[:STEPS * count])
                    batch = StepBatch.build([("a", at, count, PREFILL)], self.dev)
                    plain.convolve(0, self.x[:count], self.weight, None, ppool, batch)
                    py = plain.forward(0, *self.sub_rows(0, count), ppool, batch, self.geometry)
                    ppool.accept("a", count)
                    self.assertTrue(torch.allclose(y[:STEPS * count], py, rtol=1e-3, atol=1e-3), "beside no padding")
                    self.assertSame(pool.state(0, "a"), epool.state(0, "a"))
                    self.assertSame(pool.window(0, "a"), epool.window(0, "a"))
                    self.assertTrue(torch.allclose(pool.state(0, "a"), ppool.state(0, "a"), rtol=1e-3, atol=1e-3))
                    at += count

    def test_rounds_and_prompt_chunks_are_captured_at_once(self):
        # captures:recurrence: a round's sub-token tables lie outside its graph, a chunk's flags go with its pass
        torch, width = self.torch, 2
        mine, pool, *_ = self.plugins(widest=width)
        batch, chunk = RoundBatch(1, width, self.dev), PromptBatch(128, self.dev)
        self.tokens(mine, pool, 0, 4, PREFILL)
        pool.bind(0, "a")
        frontier, columns = (torch.full(shape, 4, device=self.dev) for shape in ((1,), (1, width + 1)))

        def rounds(w):
            batch.fill(1, w, frontier, columns)
            found = (mine.convolve(0, self.x[4:5 + w], self.weight, None, pool, batch),
                     mine.forward(0, *self.sub_rows(4, w + 1), pool, batch, self.geometry))
            batch.release()
            return found

        def prompt():
            chunk.derive()
            found = (mine.convolve(0, self.x, self.weight, None, pool, chunk),
                     mine.forward(0, *self.sub_rows(0, 128), pool, chunk, self.geometry))
            chunk.release()
            return found
        self.assertCapturesAtOnce(prompt, lambda: rounds(2), lambda: rounds(0),
                                  ready=lambda: pool.stage_prompt(chunk.fill(128, None, 0, [], derive=False)))
