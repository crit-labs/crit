"""The step program (crit_plugins.program): a model's code over recorded calls gives the rows of the calls made one by
one, whatever Core joins, and launches what the plugins say they can do together in one call."""
import gc
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))

import torch  # noqa: E402

from crit_plugins import branches, graphs, memory  # noqa: E402
from crit_plugins.fused import Routes  # noqa: E402
from crit_plugins.program import Program  # noqa: E402
from crit_plugins.quantized import attach, carried  # noqa: E402
from crit_plugins.values import Value  # noqa: E402

BF16 = torch.bfloat16
TOKENS, HIDDEN, STREAMS, EXPERTS = 3, 8, 2, 4
DECODE, PROMPT = [(0, TOKENS, False)], [(0, TOKENS, True)]


def _sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x.float()))


class Slot:
    """A slot's plugin that notes its calls: (function, what the call was asked to do besides)."""

    def __init__(self, calls):
        self.calls = calls

    def note(self, name, *more):
        assert not any(isinstance(v, Value) for v in more)
        self.calls.append((name, *more) if more else name)


class PlainNorms(Slot):
    """The norms slot's functions, none of them made with another."""

    def _made(self, name, y, out_dtype, dtype):
        self.note(name)
        return y.to(out_dtype or dtype)

    def rms_norm(self, x, weight, eps, offset=0.0, residual=None, out_dtype=None, out=None):
        if residual is not None:
            residual.copy_(residual.float() + x.float())
        source = x if residual is None else residual
        y = self._made("rms_norm", self._norm(source, weight, eps, offset), out_dtype, source.dtype)
        return y if residual is None else (y, residual)

    @staticmethod
    def _norm(x, weight, eps, offset):
        rows = x.float()
        return rows / (rows.square().mean(-1, keepdim=True) + eps).sqrt() * (weight + offset)

    def rms_norm_rope(self, x, weight, eps, positions, freqs, offset=0.0, rotary_dim=None, style="half", scale=1.0,
                      out_dtype=None, out=None):
        return self._made("rms_norm_rope", self._rope(self._norm(x, weight, eps, offset), positions, freqs),
                          out_dtype, x.dtype)

    def rope(self, x, positions, freqs, rotary_dim=None, style="half", scale=1.0, out_dtype=None, out=None):
        return self._made("rope", self._rope(x.float(), positions, freqs), out_dtype, x.dtype)

    @staticmethod
    def _rope(x, positions, freqs):
        angle = positions[:, None, None] * freqs
        a, b = x.chunk(2, dim=-1)
        return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], dim=-1)

    def silu_mul(self, x, up=None, layout="halves", out_dtype=None, out=None):
        gate, up = x.float().chunk(2, dim=-1) if up is None else (x.float(), up.float())
        return self._made("silu_mul", gate * _sigmoid(gate) * up, out_dtype, x.dtype)

    def sigmoid_mul(self, x, gate, out_dtype=None, out=None):
        return self._made("sigmoid_mul", x.float() * _sigmoid(gate), out_dtype, x.dtype)

    def stream_sum(self, x, gate=None, activation="none", scale=1.0, out_dtype=None, out=None):
        gate = 1.0 if gate is None else _sigmoid(gate) if activation == "sigmoid" else gate.float()
        return self._made("stream_sum", (x.float() * gate).sum(1) * scale, out_dtype, x.dtype)

    def stream_add(self, streams, x, weights=None):
        self.note("stream_add")
        added = x.float()[:, None, :] * (1.0 if weights is None else weights[:, :, None])
        return streams.copy_(streams.float() + added)

    def softplus_decay(self, x, bias, rate, gate=None, out_dtype=None, out=None, gate_out=None):
        decay = torch.exp(-torch.log1p(torch.exp(x.float() + bias)) * rate).to(out_dtype or torch.float32)
        self.note("softplus_decay")
        return decay if gate is None else (decay, _sigmoid(gate).to(out_dtype or torch.float32))


class Norms(PlainNorms):
    """... with every form the program joins and the rows written quantized."""
    fusable = ("silu_gates", "gated_add", "act_mul", "stream_sum", "softplus_decay", "routes", "sigmoid_mul", "silu_mul")
    quantize = ("fp8_codes",)

    def _quantized(self, y, form):
        return y if form is None else attach(y, form, _codes(y))

    def rms_norm(self, x, weight, eps, offset=0.0, residual=None, out_dtype=None, out=None, quantize=None):
        found = super().rms_norm(x, weight, eps, offset, residual, out_dtype)
        self._quantized(found if residual is None else found[0], quantize)
        return found

    def stream_sum(self, x, *args, quantize=None, **kwargs):
        if hasattr(x, "normed"):   # its codes alone were written: the rows again, from the streams
            x = self._norm(*x.normed).to(x.dtype)
        return self._quantized(super().stream_sum(x, *args, **kwargs), quantize)

    def silu_mul(self, x, up=None, layout="halves", out_dtype=None, out=None, quantize=None):
        return self._quantized(super().silu_mul(x, up, layout, out_dtype), quantize)

    def silu_gates(self, x, rank, divisor=1.0, scale=1.0, out_dtype=None, quantize=None):
        low = x.float() / divisor
        self.note("silu_gates")
        act = (low[:, :rank] * _sigmoid(low[:, :rank])).to(out_dtype or x.dtype)
        return self._quantized(act, quantize), None if x.shape[1] == rank else scale * _sigmoid(low[:, rank:])

    def gated_add(self, x, y, gate=None, activation="none", out_dtype=None, out=None):
        y = y.float() if gate is None else _sigmoid(gate).view(-1, 1) * y.float()
        return self._made("gated_add", x.float() + y, out_dtype, x.dtype)

    def stream_add_norm(self, streams, x, weights, weight, eps, offset=0.0, out_dtype=None, out=None, quantize=None,
                        rows=True):
        self.note("stream_add_norm", *["routes"] * isinstance(x, Routes), *["codes alone"] * (not rows))
        x = x.join() if isinstance(x, Routes) else x
        streams.copy_(streams.float() + x.float()[:, None, :] * (1.0 if weights is None else weights[:, :, None]))
        y = self._quantized(self._norm(streams, weight, eps, offset).to(out_dtype or streams.dtype), quantize)
        if not rows:   # rows without memory, as fused-norms gives them
            codes, y = y.quantized[quantize], torch.full((1, 1, 1), float("nan"), dtype=y.dtype).expand(y.shape)
            attach(y, quantize, codes).normed = (streams, weight, eps, offset)
        return y, streams

    def rms_norm_rope_pair(self, q, k, q_weight, k_weight, eps, positions, freqs, offset=0.0, rotary_dim=None,
                           style="half", scale=1.0, out_dtype=None):
        self.note("rms_norm_rope_pair")
        return tuple(self._rope(self._norm(x, w, eps, offset), positions, freqs).to(out_dtype or x.dtype)
                     for x, w in ((q, q_weight), (k, k_weight)))

    def rope_pair(self, q, k, positions, freqs, rotary_dim=None, style="half", scale=1.0, out_dtype=None):
        self.note("rope_pair")
        return tuple(self._rope(x.float(), positions, freqs).to(out_dtype or x.dtype) for x in (q, k))


def _codes(y):
    rows = y.reshape(y.shape[0], -1).float()
    scale = rows.abs().amax(-1).clamp(min=1e-12) / 127
    return (rows / scale[:, None]).round().to(torch.int8), scale


class Projections(Slot):
    """Products of quantized rows where a matrix is one of `eights`."""

    def __init__(self, calls, norms=None):
        super().__init__(calls)
        self.norms, self.eights, self.refused = norms, set(), set()

    def activation_form(self, matrix, rows, prompt):
        return "fp8_codes" if id(matrix) in self.eights and not prompt else None

    def fuses(self, matrix, hook, rows, prompt):
        name = hook if isinstance(hook, str) else hook[0]
        return self.norms is not None and not prompt and name not in self.refused and not (
            name == "silu_mul" and id(matrix) in self.eights)   # it quantizes rows it is given

    def matmul(self, x, matrix, out_dtype=None, *, prompt, prologue=None, epilogue=None):
        did = [prologue or epilogue[0]] if prologue or epilogue else []
        if id(matrix) in self.eights and not prompt:
            found = carried(x, "fp8_codes")
            did += [] if found else ["quantizes"]
            codes, scale = found or _codes(x)
            rows = codes.float() * scale[:, None]
        else:
            rows = x.float()
        if prologue:
            gate, up = x.float().chunk(2, dim=-1)
            rows = (gate * _sigmoid(gate) * up).to(x.dtype).float()
        y = (rows @ matrix.T).to(out_dtype or x.dtype)
        self.note("matmul", *did)
        if epilogue is None:
            return y
        name, *asked = epilogue
        quiet = Norms([])
        if name == "silu_gates":
            return quiet.silu_gates(y, *asked)
        if name == "act_mul":
            return quiet.silu_mul(y)
        if name == "stream_sum":
            streams, activation, scale = asked
            return quiet.stream_sum(streams, y.view(streams.shape), activation, scale)
        beta, a = y.chunk(2, dim=-1)
        return quiet.softplus_decay(a, *asked, gate=beta)


class Router(Slot):
    typed = True

    def select(self, logits, top, bias=None, weights_dtype=None):
        self.note("select")
        weights, ids = logits.float().softmax(-1).topk(top, dim=-1)
        return ids, weights


class Experts(Slot):
    def __init__(self, calls, matrices, fused=True):
        super().__init__(calls)
        self.matrices, self.fused = matrices, fused

    def fuses(self, layer, hook, prompt=False):
        return self.fused and not (prompt and hook == "routes")

    def forward(self, layer, x, ids, weights, prompt=None, rows=None, epilogue=None):
        found = torch.stack([sum(w * (x[t].float() @ self.matrices[e]) for e, w in zip(ids[t], weights[t]))
                             for t in range(x.shape[0])])
        if epilogue is None:
            self.note("forward")
            return found
        name, asked, activation, dtype = epilogue
        self.note("forward", name)
        more, gate = asked()

        def combined():
            return Norms([]).gated_add(found, more, gate, activation, dtype)
        if name == "gated_add":
            return combined()
        return Routes(found, ids, weights, None, len(self.matrices), more, gate, activation, dtype, combined)


class Attention(Slot):
    def fuses(self, hook, prompt):
        return not prompt

    def forward(self, layer, queries, pool, batch, scale=None, epilogue=None, **options):
        keys, values = pool.rows
        scores = (queries.float().transpose(0, 1) @ keys.float().movedim(0, 2)).softmax(-1)
        out = (scores @ values.float().transpose(0, 1)).transpose(0, 1).to(queries.dtype)
        self.note("attend", *[] if epilogue is None else [epilogue[0]])
        return out if epilogue is None else Norms([]).sigmoid_mul(out, epilogue[1])


class Pool(Slot):
    def write(self, layer, slots, keys, values):
        self.note("write")
        self.rows = keys.contiguous().clone(), values.contiguous().clone()


FACTS = {"projections": ("projections:fused", "projections:lanes"), "norms": ("norms:fused", "norms:lanes"),
         "experts": ("experts:fused",), "attention": ("attention:fused",)}


class Model:
    """A layer of each kind over the program's faces, as a model's blocks call the slots."""

    def __init__(self, norms=Norms, facts=FACTS, dtype=BF16, joins=True, device="cpu", beside=False, **plugins):
        gen = torch.Generator().manual_seed(5)

        def matrix(rows, columns):
            return (torch.randn(rows, columns, generator=gen) / columns ** 0.5).to(device)

        def values(*shape):
            return torch.rand(shape, generator=gen).to(device)
        self.calls = calls = []
        norms = norms(calls)
        self.proj = Projections(calls, norms if isinstance(norms, Norms) else None)
        slots = {"projections": self.proj, "norms": norms, "router": Router(calls), "attention": Attention(calls),
                 "experts": Experts(calls, [matrix(HIDDEN, HIDDEN) for _ in range(EXPERTS)]), **plugins}
        self.program = Program(slots, lambda slot: facts.get(slot, ()), device, beside)
        self.program.joins, self.program.eager = joins, True
        for slot in ("norms", "router", "attention", "experts"):
            setattr(self, slot, self.program.faces[slot])
        self.pool = self.program.face("kv_cache", Pool(calls))
        wide = HIDDEN * STREAMS
        self.down, self.up = matrix(4 + STREAMS, wide), matrix(wide, 4)
        self.gate_up, self.back = matrix(16, HIDDEN), matrix(HIDDEN, 8)
        self.ba, self.qkv, self.gates = matrix(12, HIDDEN), matrix(3 * wide, HIDDEN), matrix(EXPERTS, HIDDEN)
        self.out, self.share = matrix(HIDDEN, wide), matrix(1, HIDDEN)
        self.weight, self.stream_weight = values(HIDDEN), values(STREAMS, HIDDEN)
        self.freqs, self.positions = values(HIDDEN // 2), torch.arange(TOKENS, device=device)
        self.bias, self.rate = values(6), values(6)
        self.rows = torch.randn(TOKENS, HIDDEN, generator=gen).to(device, dtype)
        self.groups = DECODE
        for name in ("down", "up", "gate_up", "back", "ba", "qkv", "gates", "out", "share"):
            self.program.loaded(getattr(self, name), getattr(self, name).shape[0])

    def mm(self, x, matrix, out_dtype=None):
        return self.program.matmul(x, matrix, self.groups, out_dtype)

    def run(self, function, *args, prompt=False):
        self.groups = PROMPT if prompt else DECODE
        del self.calls[:]
        return self.program.run(function, *args, prompt=prompt)

    # -- the blocks -------------------------------------------------------------------------------------------------------
    def gated_mlp(self, h):
        return self.mm(self.norms.silu_mul(self.mm(h, self.gate_up)), self.back)

    def decay(self, h):
        ba = self.mm(h, self.ba)
        return self.norms.softplus_decay(ba[:, 6:], self.bias, self.rate, ba[:, :6])

    def attend(self, h):
        t, n, dtype = h.shape[0], self.norms, h.dtype
        q, k, v = self.mm(h, self.qkv).split(HIDDEN * STREAMS, dim=-1)
        q, gate = q.reshape(t, STREAMS, HIDDEN), v.reshape(t, STREAMS, HIDDEN)
        q = n.rms_norm_rope(q, self.weight, 1e-6, self.positions, self.freqs)
        k = n.rms_norm_rope(k.reshape(t, STREAMS, HIDDEN), self.weight, 1e-6, self.positions, self.freqs)
        self.pool.write(0, None, k, gate)
        a = n.sigmoid_mul(self.attention.forward(0, q, self.pool, None), gate, out_dtype=dtype)
        return self.mm(a.reshape(t, -1).to(dtype), self.out)

    def moe(self, h):
        shared = self.program.beside(lambda h: (self.gated_mlp(h), self.mm(h, self.share)), h)
        ids, weights = self.router.select(self.mm(h, self.gates), 2)
        routed = self.experts.forward(0, h, ids, weights)
        return self.norms.gated_add(routed, *shared, activation="sigmoid", out_dtype=h.dtype)

    def mix(self, streams):
        """(a block's input row, its weights a stream) of the streams, each normed."""
        normed = self.norms.rms_norm(streams, self.stream_weight, 1e-6)
        low = self.mm(normed.reshape(normed.shape[0], -1), self.down)
        act, weights = self.norms.silu_gates(low, 4, STREAMS, 2.0)
        gate = self.mm(act, self.up).view(normed.shape)
        return self.norms.stream_sum(normed, gate=gate, activation="sigmoid", scale=1 / STREAMS), weights

    def layers(self, x, count=2):
        streams = x[:, None, :].repeat(1, STREAMS, 1)
        for _ in range(count):
            for block in (self.attend, self.moe):
                h, weights = self.mix(streams)
                self.norms.stream_add(streams, block(h), weights)
        return self.mix(streams)[0], streams.reshape(TOKENS, -1)


class ProgramTests(unittest.TestCase):
    def same(self, function, launches=None, prompt=False, **made):
        """The rows of the calls one by one, the calls joined, and no run at all are the same bits; `launches`: what the
        joined run launches."""
        found = []
        for joins in (False, True):
            model = Model(joins=joins, **made)
            rows = model.rows.clone()
            found.append(model.run(getattr(model, function), rows, prompt=prompt))
            self.assertTrue(torch.equal(rows, model.rows))   # a block writes only rows it made
            self.assertEqual(model.program.again, 0)
        plain = Model(**made)
        plain.groups = PROMPT if prompt else DECODE
        found.append(getattr(plain, function)(plain.rows))
        for other in found[1:]:
            self._equal(found[0], other)
        if launches is not None:
            self.assertEqual(model.calls, launches)
        return model

    def _equal(self, a, b):
        if isinstance(a, tuple):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self._equal(x, y)
        else:
            self.assertIsInstance(b, torch.Tensor)
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
            self.assertTrue(torch.equal(a, b) and not a.isnan().any())

    def test_a_product_finishes_what_reads_it(self):
        self.same("gated_mlp", [("matmul", "act_mul"), "matmul"])
        self.same("decay", [("matmul", "softplus_decay")])

    def test_a_layer_of_every_kind(self):
        attend = [("matmul"), "rms_norm_rope_pair", "write", ("attend", "sigmoid_mul"), "matmul"]
        self.same("attend", attend)
        moe = [("matmul", "act_mul"), "matmul", "matmul", "matmul", "select", ("forward", "gated_add")]
        self.same("moe", moe)
        mix = [("matmul", "silu_gates"), ("matmul", "stream_sum")]
        routes = [*moe[:-1], ("forward", "routes")]
        self.same("layers", ["rms_norm", *mix, *attend, "stream_add_norm", *mix, *routes,
                             ("stream_add_norm", "routes"), *mix, *attend, "stream_add_norm", *mix, *routes,
                             ("stream_add_norm", "routes"), *mix])

    def test_plugins_without_a_joined_form_get_the_separate_calls(self):
        for name in ("gated_mlp", "decay", "attend", "moe", "layers"):
            model = self.same(name, norms=PlainNorms, facts={})
            self.assertFalse([call for call in model.calls if isinstance(call, tuple)])

    def test_prompt_rows_and_other_dtypes(self):
        for name in ("gated_mlp", "decay", "attend", "moe", "layers"):
            self.same(name, prompt=True)
            self.same(name, dtype=torch.float32)

    # -- rows quantized as their products read them ------------------------------------------------------------------------
    def _of_eights(self, joins, prepass=None):
        """A layer of each kind whose every matrix reads quantized rows (`prepass`: the projections plugin's)."""
        model = Model(joins=joins)
        model.proj.eights = {id(getattr(model, name)) for name in (
            "down", "up", "gate_up", "back", "qkv", "gates", "out", "share")}
        if prepass is not None:
            model.proj.prepass = prepass
        return model, model.run(model.layers, model.rows, 1)

    def test_a_norm_writes_its_rows_as_the_products_read_them(self):
        run = self._of_eights
        apart, expected = run(False)
        self.assertEqual(sum("quantizes" in call for call in apart.calls), 12)   # every product
        joined, found = run(True)
        self._equal(expected, found)
        self.assertEqual(joined.program.again, 0)
        mix = ["matmul", "silu_gates", "matmul", "stream_sum"]   # apart: what reads their rows takes them quantized
        self.assertEqual(joined.calls, [
            "rms_norm", *mix, "matmul", "rms_norm_rope_pair", "write", ("attend", "sigmoid_mul"),
            ("matmul", "quantizes"),   # an attention writes no quantized rows
            ("stream_add_norm", "codes alone"), *mix, "matmul", "silu_mul", "matmul", "matmul", "matmul", "select",
            ("forward", "routes"), ("stream_add_norm", "routes"), "matmul", "silu_gates",
            ("matmul", "stream_sum")])   # the last sum's rows go to the head: joined, and it reads the normed rows

    def test_a_product_that_quantizes_its_rows_as_it_loads_them_gets_them_plain(self):
        plain, expected = self._of_eights(True, lambda matrix, rows, prompt: False)
        self._equal(self._of_eights(False)[1], expected)
        products = [call for call in plain.calls if (call if isinstance(call, str) else call[0]) == "matmul"]
        self.assertEqual(len(products), 12)
        self.assertTrue(all("quantizes" in call for call in products))
        self.assertEqual(sum("silu_gates" in call for call in products), 3)   # no launch to spare: joined
        one = Model()   # one of two products quantizes in a launch of its own: that one's rows are written for it
        one.proj.eights = {id(one.down), id(one.up)}
        one.proj.prepass = lambda matrix, rows, prompt: matrix is one.up
        one.run(one.mix, one.rows[:, None, :].repeat(1, STREAMS, 1))
        self.assertEqual(one.calls, ["rms_norm", ("matmul", "quantizes"), "silu_gates", ("matmul", "stream_sum")])

    # -- what a block may do with rows that are not there yet ---------------------------------------------------------------
    def test_taking_rows_apart_launches_nothing(self):
        def block(h):
            y = model.mm(h, model.ba)
            self.assertIsInstance(y, Value)
            self.assertNotIsInstance(y, torch.Tensor)
            a, b = y[:, :6], y.chunk(2, dim=-1)[1]
            parts = (a, b.reshape(TOKENS, 2, 3), y.view(TOKENS, 3, 4).transpose(1, 2).to(h.dtype), y[0], y[..., None],
                     torch.split(y.contiguous(), [4, 8], dim=-1)[1], y.mT, y.unbind(-1)[2])
            self.assertEqual([tuple(p.shape) for p in parts[:4]], [(3, 6), (3, 2, 3), (3, 4, 3), (12,)])
            self.assertEqual((y.dtype, y.ndim, len(y), y.numel(), y.size(-1), y.dim()), (BF16, 2, 3, 36, 12, 2))
            self.assertEqual((parts[2].dtype, parts[2].is_cuda), (BF16, False))
            self.assertEqual(model.calls, [])
            self.assertEqual((y.float().dtype, model.calls), (torch.float32, ["matmul"]))   # another dtype: a copy
            return parts
        model = Model()
        found = model.run(block, model.rows)
        y = model.proj.matmul(model.rows, model.ba, prompt=False)
        self._equal(found, (y[:, :6], y[:, 6:].reshape(3, 2, 3), y.view(3, 3, 4).transpose(1, 2), y[0], y[..., None],
                            y[:, 4:], y.mT, y[:, 2]))

    def test_an_operation_of_torchs_launches_what_was_recorded(self):
        def block(h):
            y = model.mm(h, model.gate_up)
            z = model.norms.silu_mul(y)
            seen = [list(model.calls)]
            total = torch.cat([y, h], dim=-1) + 1
            seen.append(list(model.calls))
            total += total.square().sum(-1, keepdim=True)
            total[:, 0] = 2.0
            return total, z, seen, bool((y == y).all()), 3 - y
        model = Model()
        total, z, seen, same, less = model.run(block, model.rows)
        self.assertEqual((seen[0], same), ([], True))
        self.assertEqual(seen[1], ["matmul", "silu_mul"])   # the product's rows are asked for: they stay apart
        plain = Model()
        plain.groups = DECODE
        self._equal((total, z, less), tuple(v for v in block_of(plain) if isinstance(v, torch.Tensor)))

    def test_rows_read_after_their_call_joined_another_are_made_again(self):
        def block(h):
            y = model.mm(h, model.gate_up)
            z = model.mm(model.norms.silu_mul(y), model.back)
            z = z + 1   # launches both, joined: y's rows are nowhere
            return z, y
        model = Model()
        z, y = model.run(block, model.rows)
        self.assertEqual((model.program.again, model.calls), (1, [("matmul", "act_mul"), "matmul", "matmul"]))
        self._equal(y, model.proj.matmul(model.rows, model.gate_up, prompt=False))

        def late(h):
            streams = h[:, None, :].repeat(1, STREAMS, 1)
            low = model.mm(streams.reshape(TOKENS, -1), model.down)
            act, _ = model.norms.silu_gates(low, 4, STREAMS)
            model.norms.stream_add(streams, h)
            act + 1
            return low
        model = Model()
        with self.assertRaisesRegex(RuntimeError, "projections.matmul.*was written"):
            model.run(late, model.rows)

    def test_calls_keep_their_order_around_a_write_in_place(self):
        def block(h):
            streams = h[:, None, :].repeat(1, STREAMS, 1)
            before = model.norms.rms_norm(streams, model.stream_weight, 1e-6)
            model.norms.stream_add(streams, h)
            between = model.norms.rms_norm(streams, model.stream_weight, 1e-6)
            y = model.mm(streams.reshape(TOKENS, -1), model.down)   # reads the streams as they are here
            model.norms.stream_add(streams, h)
            return before, between, model.norms.silu_gates(y, 4), streams
        found = []
        for joins in (True, False):
            model = Model(joins=joins)
            found.append(model.run(block, model.rows))
        self._equal(*found)
        model = Model()
        self._equal(found[0], (block(model.rows)))
        model.run(block, model.rows)
        self.assertEqual(model.calls, ["rms_norm", "stream_add_norm", "matmul", "stream_add", "silu_gates"])

    # -- a run ------------------------------------------------------------------------------------------------------------
    def test_a_run_ends_whatever_happens_in_it(self):
        model = Model()

        def fails(h):
            model.mm(h, model.gate_up)
            raise KeyError("a block's own")
        with self.assertRaisesRegex(KeyError, "a block's own"):
            model.run(fails, model.rows)
        self.assertFalse(model.program.open)
        self.assertEqual(model.calls, [])

        def wrong(h):
            return model.norms.silu_mul(model.mm(h, model.gate_up)[:, :5], h)
        with self.assertRaises(RuntimeError) as caught:
            model.run(wrong, model.rows)
        self.assertRegex(caught.exception.__notes__[0], r"in norms.silu_mul for norms.silu_mul, called at .*test_step_program")
        self.assertFalse(model.program.open)
        self._equal(model.run(model.gated_mlp, model.rows), model.gated_mlp(model.rows))

    def test_a_plugin_is_held_to_the_table(self):
        model = Model()
        model.program.slots["norms"].silu_mul = lambda x, **_: x
        with self.assertRaisesRegex(RuntimeError, r"silu_mul gave \(3, 16\).*expects \(3, 8\)"):
            model.program.joins = False
            model.run(model.gated_mlp, model.rows)

    def test_only_a_pass_that_a_graph_keeps_is_recorded(self):
        model, recorded = Model(), []

        def block(h):
            y = model.mm(h, model.gate_up)
            recorded.append(type(y) is Value)
            return model.norms.silu_mul(y)
        model.program.eager = False
        found = model.run(block, model.rows)
        self.assertEqual((recorded, model.calls), ([False], ["matmul", "silu_mul"]))   # each call as the block makes it
        with mock.patch("crit_plugins.program.capturing", lambda: True):
            self._equal(found, model.run(block, model.rows))
        self.assertEqual((recorded, model.calls), ([False, True], [("matmul", "act_mul")]))
        for said, program in ((None, (True, False)), ("0", (False, False)), ("1", (True, True))):
            with mock.patch.dict(os.environ, {} if said is None else {"CRIT_JOINS": said}):
                if said is None:
                    os.environ.pop("CRIT_JOINS", None)
                made = Program(model.program.slots, lambda slot: (), "cpu")
            self.assertEqual((made.joins, made.eager), program)

    def test_a_run_inside_a_run_is_part_of_it(self):
        model = Model()

        def outer(h):
            return model.norms.silu_mul(model.program.run(lambda h: model.mm(h, model.gate_up), h))
        found = model.run(outer, model.rows)
        self.assertEqual(model.calls, [("matmul", "act_mul")])
        self.assertIsInstance(found, torch.Tensor)

    def test_rows_go_as_soon_as_nothing_reads_them(self):
        model = Model()
        model.run(model.layers, model.rows)
        gc.collect()
        gc.disable()
        try:
            found = model.run(model.layers, model.rows)
            self.assertEqual(gc.collect(), 0)
        finally:
            gc.enable()
        self.assertEqual(len(found), 2)

    def test_the_log_names_every_launch(self):
        model = Model()
        model.program.log = []
        model.run(model.gated_mlp, model.rows)
        self.assertEqual(model.program.log, [
            ("projections", "matmul", ("matmul", "silu_mul"), model.gate_up, TOKENS, 0),
            ("projections", "matmul", ("matmul",), model.back, TOKENS, 0)])

    def test_a_matrix_has_its_outputs_from_its_load_or_its_first_product(self):
        model = Model()
        model.proj.load = lambda tensors, format, role=None, key=None: tensors[format]
        face, weight = model.program.faces["projections"], torch.ones(4, HIDDEN)
        import inspect
        self.assertIn("key", inspect.signature(face.load).parameters)
        for tensors, format in (({"weight": weight}, "weight"), ({"qweight": weight.clone()}, "qweight")):
            matrix = face.load(tensors, format, role="head")
            seen = []

            def block(h):
                y = model.mm(h, matrix)
                seen.append((y.shape, bool(model.calls)))
                return y
            model.run(block, model.rows)
            model.run(block, model.rows)
            self.assertEqual(seen, [((TOKENS, 4), format == "qweight"), ((TOKENS, 4), False)])

    def test_a_face_is_its_plugin(self):
        model, norms = Model(), Norms([])
        face = model.program.face("norms", norms)
        self.assertEqual((face.fusable, hasattr(face, "stream_add_norm"), hasattr(face, "nothing")),
                         (Norms.fusable, True, False))
        face.kept = 3
        self.assertEqual(norms.kept, 3)
        import inspect
        self.assertEqual(inspect.signature(face.rms_norm), inspect.signature(norms.rms_norm))
        self.assertIsNone(model.program.face("kernels", None))


class Stream:
    """A CUDA stream's part in the lanes, on the CPU."""

    def __init__(self, name, seen):
        self.name, self.seen = name, seen

    def wait_stream(self, other):
        self.seen.append(f"{self.name} waits for {other.name}")


class LaneTests(unittest.TestCase):
    """Work beside the step: which stream launches what, and who waits for whom, without a device."""

    def run_beside(self, function):
        model = Model()
        model.program.lanes, model.seen = True, model.calls   # the waits among the launches
        streams = Stream("main", model.seen), Stream("side", model.seen)
        with mock.patch.object(torch.cuda, "current_stream", lambda device: streams[0]), \
                mock.patch.object(branches, "side_stream", lambda device: streams[1]), \
                mock.patch.object(torch.cuda, "set_stream", lambda stream: model.seen.append(f"on {stream.name}")), \
                mock.patch.object(torch.Tensor, "record_stream", lambda tensor, stream: None):
            found = model.run(getattr(model, function) if isinstance(function, str) else
                              lambda h: function(model, h), model.rows)
        self.assertEqual((branches.lane(), model.program.open), (0, False))
        return found, model

    def test_an_experts_block_waits_for_the_shared_rows_as_it_adds_them(self):
        found, model = self.run_beside("moe")
        alone = Model()
        self.assertTrue(torch.equal(found, alone.run(alone.moe, alone.rows)))
        self.assertEqual(model.seen, [
            "on side", "side waits for main", ("matmul", "act_mul"), "matmul", "matmul", "on main", "matmul",
            "select", ("forward", "gated_add"), "main waits for side"])

    def test_a_write_in_place_and_the_end_of_a_run_wait_for_the_other_stream(self):
        def block(model, h):
            streams = h[:, None, :].repeat(1, STREAMS, 1)
            low = model.program.beside(lambda: model.mm(streams.reshape(TOKENS, -1), model.down))
            model.norms.stream_add(streams, h)   # writes rows the other stream may still be reading
            model.program.beside(lambda: model.mm(h, model.share))
            return streams, low
        found, model = self.run_beside(block)
        self.assertEqual(model.seen, [
            "on side", "side waits for main", "matmul", "on main", "main waits for side", "stream_add",
            "on side", "side waits for main", "matmul", "on main", "main waits for side"])
        plain = Model()
        plain.groups = DECODE
        self.assertTrue(torch.equal(found[1], block(plain, plain.rows)[1]))

    def test_work_beside_the_step_calls_the_projections_and_the_norms(self):
        with self.assertRaisesRegex(RuntimeError, "attention.forward beside the step"):
            self.run_beside(lambda model, h: model.program.beside(
                lambda: model.attention.forward(0, h, model.pool, None, lse=True)))
        with self.assertRaisesRegex(RuntimeError, "there are two streams"):
            self.run_beside(lambda model, h: model.program.beside(lambda: model.program.beside(lambda: h)))


class CaptureTests(unittest.TestCase):
    """The eager runs before a capture launch what the capture will, so whatever its calls ask for is there."""

    def test_the_runs_before_a_capture_are_recorded(self):
        model, opened = Model(), []
        model.program.eager = False   # as an engine's: only a pass that a graph keeps is recorded

        def block(h):
            opened.append(model.program.open)
            return model.gated_mlp(h)
        capturing = graphs.Capturing(torch.device("cpu"), "passes", backend=graphs.EagerCapture())
        capturing.capture("one", lambda: model.run(block, model.rows), lambda: None)
        # twice before a driver's first capture; EagerCapture stands in for the graph without a stream that captures
        self.assertEqual(opened, [True, True, False, False])
        model.run(block, model.rows)
        self.assertFalse(opened[-1])

    @unittest.skipUnless(torch.cuda.is_available(), "a CUDA device")
    def test_a_capture_finds_the_second_streams_scratch_where_nothing_gives_memory(self):
        model = Model(device="cuda", beside=True)
        model.program.eager = False
        held = memory.of(torch.device("cuda"))
        scratch = held.scratch("test", poison=False)
        self.addCleanup(scratch.close)
        matmul = model.proj.matmul

        def product(x, *args, **options):   # a product's activations, as quantized-projections takes them
            scratch.take(3 << 20).fill_(1)   # more than a scratch starts with
            return matmul(x, *args, **options)
        model.proj.matmul = product
        held.give("test", lambda nbytes: 0, keep=lambda: (   # short of memory inside a capture alone
            held.total if getattr(memory._MAKING, "captured", False) else 0))
        self.addCleanup(held.ungive, "test")
        capturing = graphs.Capturing(torch.device("cuda"), "passes", share_pool=True)
        def run():
            return model.run(lambda h: DeviceTests.block(model, h), model.rows)
        found = capturing.capture("one", run, lambda: None)
        self.assertEqual(sorted(scratch.lanes), [1])
        for made, right in zip(found.output, run()):
            self.assertTrue(torch.equal(made, right))


@unittest.skipUnless(torch.cuda.is_available(), "a CUDA device")
class DeviceTests(unittest.TestCase):
    """On the device: two streams, and a run inside a captured graph, give the rows of the separate calls on one."""

    @staticmethod
    def block(model, h):
        def side(h):
            for _ in range(3):
                h = model.gated_mlp(h)
            return h, model.mm(h, model.share)
        streams = h[:, None, :].repeat(1, STREAMS, 1)
        for _ in range(2):
            more, gate = model.program.beside(side, h)
            h, weights = model.mix(streams)
            h = model.norms.gated_add(model.attend(h), more, gate, "sigmoid")
            model.norms.stream_add(streams, h, weights)
        return h, streams

    def test_two_streams_and_a_captured_graph(self):
        alone = Model(device="cuda", joins=False)
        expected = alone.run(lambda h: self.block(alone, h), alone.rows)
        model = Model(device="cuda", beside=True)
        self.assertTrue(model.program.lanes)
        for _ in range(3):
            for found, right in zip(model.run(lambda h: self.block(model, h), model.rows), expected):
                self.assertTrue(torch.equal(found, right))
        rows, graph = model.rows.clone(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            found = model.run(lambda h: self.block(model, h), rows)
        for _ in range(3):
            rows.copy_(model.rows)
            graph.replay()
            for made, right in zip(found, expected):
                self.assertTrue(torch.equal(made, right))
            rows.zero_()
            graph.replay()
            self.assertFalse(torch.equal(found[1], expected[1]))


def block_of(model):
    h = model.rows
    y = model.mm(h, model.gate_up)
    z = model.norms.silu_mul(y)
    total = torch.cat([y, h], dim=-1) + 1
    total += total.square().sum(-1, keepdim=True)
    total[:, 0] = 2.0
    return total, z, 3 - y


if __name__ == "__main__":
    unittest.main()
