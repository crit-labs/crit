"""A pool that decays each key row by its own factor (decays_keys: Kimi delta attention's channel-wise forget gate)
against the float64 recurrence S = diag(exp(g)) S; S += k (beta (v - k . S)); o = q . S: decode rows, prompt rows
through the scan and through the chunked form (chunked_kind "kda"), a verify window's deferred commit and the decoding
after it."""
from crit_plugins import StepBatch
from crit_plugins.device import DECODE, PREFILL
from crit_plugins.testing import PluginTestCase

PROMPT = dict(atol=2e-4, rtol=2e-3)


def recurrence(torch, q, k, v, g, b, geometry, ratio, state=None):
    """Outputs [tokens][heads][values] and the state after them, float64, a token at a time."""
    eps, scale = geometry["epsilon"], geometry["query_scale"]
    q, k, v, g, b = (x.double().cpu() for x in (q, k, v, g, b))
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + eps) * scale
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + eps)
    q, k = q.repeat_interleave(ratio, 1), k.repeat_interleave(ratio, 1)
    heads, keys, values = v.shape[1], k.shape[-1], v.shape[-1]
    S = torch.zeros(heads, keys, values, dtype=torch.float64) if state is None else state.double().cpu()
    out = []
    for t in range(v.shape[0]):
        S = S * g[t].exp()[:, :, None]
        d = b[t][:, None] * (v[t] - (k[t][:, :, None] * S).sum(1))
        S = S + k[t][:, :, None] * d[:, None, :]
        out.append((q[t][:, :, None] * S).sum(1))
    return torch.stack(out), S


class DecayKeysTests(PluginTestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.dev = self.device()
        g = torch.Generator().manual_seed(7)
        self.kh, self.h, self.dk, self.dv = (2, 4, 32, 32) if self.dev == "cuda" else (1, 2, 8, 4)
        T = 200
        self.inputs = {"q": torch.randn(T, self.kh, self.dk, generator=g),
                       "k": torch.randn(T, self.kh, self.dk, generator=g),
                       "v": torch.randn(T, self.h, self.dv, generator=g),
                       "g": -5 * torch.sigmoid(torch.randn(T, self.h, self.dk, generator=g) - 3),
                       "b": torch.rand(T, self.h, generator=g), "x": torch.randn(T, 24, generator=g)}
        self.inputs = {k: v.to(self.dev) for k, v in self.inputs.items()}
        self.weight = torch.randn(24, 4, generator=g).to(self.dev)
        self.geometry = {"keys": self.dk, "values": self.dv, "epsilon": 1e-6, "query_scale": self.dk ** -0.5,
                         "normalize_keys": True, "normalize_queries": True}

    def plugin(self, **options):
        plugin = self.assemble(options=options)["recurrence"]
        plugin.decays_keys()
        return plugin

    def pool(self, plugin, widest=0):
        pool = plugin.pool([0], self.h, self.dk, self.dv, self.dev, 4, widest, (24, 4), self.kh, 1)
        pool.open("a")
        self.assertTrue(pool.decay_keys and pool.kernels is None)
        return pool

    def forward(self, plugin, pool, batch, first, count):
        span = slice(first, first + count)
        return plugin.forward(0, *(self.inputs[n][span] for n in "qkvgb"), pool, batch, self.geometry)

    def expected(self, first, count, state=None):
        span = slice(first, first + count)
        return recurrence(self.torch, *(self.inputs[n][span] for n in "qkvgb"), self.geometry, self.h // self.kh,
                          state)

    def test_decode_rows_follow_the_recurrence(self):
        torch = self.torch
        plugin = self.plugin()
        pool = self.pool(plugin)
        outs = []
        for t in range(12):
            outs.append(self.forward(plugin, pool, StepBatch.build([("a", t, 1, DECODE)], self.dev), t, 1))
            pool.accept("a", 1)
        want, state = self.expected(0, 12)
        torch.testing.assert_close(torch.cat(outs).double().cpu(), want, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(pool.state(0, "a").double().cpu(), state, atol=1e-5, rtol=1e-4)

    def test_prompt_rows_scanned_and_chunked_follow_the_recurrence(self):
        torch = self.torch
        for exact in (512, 0):   # 150 tokens through the scan, then through the chunked form
            with self.subTest(exact_rows=exact):
                plugin = self.plugin(exact_rows=exact)
                pool = self.pool(plugin)
                out = self.forward(plugin, pool, StepBatch.build([("a", 0, 150, PREFILL)], self.dev), 0, 150)
                pool.accept("a", 150)
                more = self.forward(plugin, pool, StepBatch.build([("a", 150, 1, DECODE)], self.dev), 150, 1)
                pool.accept("a", 1)
                want, state = self.expected(0, 151)
                torch.testing.assert_close(torch.cat([out, more]).double().cpu(), want, **PROMPT)
                torch.testing.assert_close(pool.state(0, "a").double().cpu(), state, **PROMPT)

    def test_a_chunked_prompt_continues_a_state(self):
        torch = self.torch
        plugin = self.plugin(exact_rows=0)
        pool = self.pool(plugin)
        self.forward(plugin, pool, StepBatch.build([("a", 0, 70, PREFILL)], self.dev), 0, 70)
        pool.accept("a", 70)
        out = self.forward(plugin, pool, StepBatch.build([("a", 70, 100, PREFILL)], self.dev), 70, 100)
        pool.accept("a", 100)
        want, state = self.expected(0, 170)
        torch.testing.assert_close(out.double().cpu(), want[70:], **PROMPT)
        torch.testing.assert_close(pool.state(0, "a").double().cpu(), state, **PROMPT)

    def test_a_verify_window_keeps_its_accepted_prefix(self):
        torch = self.torch
        plugin = self.plugin()
        pool = self.pool(plugin, widest=3)
        self.forward(plugin, pool, StepBatch.build([("a", 0, 20, PREFILL)], self.dev), 0, 20)
        pool.accept("a", 20)
        window = self.forward(plugin, pool, StepBatch.build([("a", 20, 4, DECODE)], self.dev), 20, 4)
        pool.accept("a", 2)   # two of the window's four tokens kept: the next token is the 23rd
        after = self.forward(plugin, pool, StepBatch.build([("a", 22, 1, DECODE)], self.dev), 22, 1)
        pool.accept("a", 1)
        want, state = self.expected(0, 23)
        torch.testing.assert_close(window[:2].double().cpu(), want[20:22], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(after.double().cpu(), want[22:], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(pool.state(0, "a").double().cpu(), state, atol=1e-5, rtol=1e-4)
