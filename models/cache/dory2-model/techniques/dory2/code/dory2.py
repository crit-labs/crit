"""Dory 2's sublayers, its loop and what conditions them: one block a sublayer behind one RMSNorm, gated DeltaProduct mixers with grouped key heads, attention without positions, relu^2 MLPs, and a state the loop's passes update.

A model technique of the dory2-model package (models/cache/README.md, a family's own pieces): its manifest mounts this
code as its source `dory2`, the blocks grouped-delta-product, conditioned-attention, conditioned-mlp and no-ffn, the
residual looped-sublayers and the seam state-update.

Every sublayer after the input block is conditioned on where the loop stands. With c the conditioning vector of
(progress, budget), a sublayer computes

    y = scale * norm(x) + shift;  y = y + up(rates * down(y));  x = x + gate * block(y)

scale, shift, rates and gate linear in c. A pass's c is fixed by the number of passes, a norm ends with a weight and a
block begins and ends with a matrix, so for each pass all of it folds into that pass's own ones (Conditioned):

    norm'  = the norm's weight times scale, and shift as its bias
    first' = first (I + up diag(rates) down)
    last'  = diag(gate) last

A step reads as many weight bytes as without the conditioning, and launches nothing for it."""
import math
from contextlib import contextmanager

from ..core.attention.attention import Attention
from ..core.pre_norm.pre_norm import PreNorm
from ..core.template.blocks import _tensor
from ..core.template.checkpoint import Made
from ..core.template.loop import Seam
from ..core.template.residual import _vector
from .one_loop import OneLoopDrafter


def _head(m, prefix, name, c):
    """A linear head of the conditioning vector, FP32 [rows]."""
    return _tensor(m, prefix + name + ".weight").float() @ c + _tensor(m, prefix + name + ".bias").float()


class Conditioned:
    """One sublayer's conditioning in one pass: its norm's weight and bias, and the matrices it makes of the block's
    first and last ones."""

    def __init__(self, m, prefix, step, c):
        p = prefix + "loop_conditioning."
        self.step, self.passes = step, m.residual.passes
        self.scale, self.shift = 1 + _head(m, p, "gamma_head", c), _head(m, p, "beta_head", c)
        self.gate = 1 + _head(m, p, "gate_head", c)
        self.up = _tensor(m, p + "up_proj.weight", False)
        self.names = [p + "gamma_head.weight", p + "gamma_head.bias", p + "beta_head.weight", p + "beta_head.bias",
                      p + "gate_head.weight", p + "gate_head.bias"]
        if self.up is not None:
            self.up, self.down = self.up.float(), _tensor(m, p + "down_proj.weight").float()
            self.rates = _head(m, p, "adapter_gate", c)
            self.names += [p + "up_proj.weight", p + "down_proj.weight", p + "adapter_gate.weight",
                           p + "adapter_gate.bias"]
        self.names += m.residual.conditioner

    def _first(self, values):
        if self.up is not None:
            values = values + ((values @ self.up) * self.rates) @ self.down
        return values

    def made(self, part):
        """What Matrices.load makes of the block's `part` ("first" or "last") matrix."""
        return Made(self._first if part == "first" else lambda values: self.gate[:, None] * values, self.names,
                    {"conditioned": part, "step": self.step, "passes": self.passes})


def matrix(m, layer, prefix, names, role, part):
    """The loaded matrix of layer application `layer`'s stacked matrices `names`: the block's first or last one, with
    the pass's conditioning in it."""
    found = m.residual.conditioned(layer)
    if found is None:
        return m.matrices.load(names, role)
    return m.matrices.load(names, role, m.residual.encode, made=found.made(part))


class LoopedSublayers(PreNorm):
    """One residual stream of sublayers: layer i's norm, its one block, the block's output added; the final norm
    norm_f. It keeps the conditioning vector of each step and gives every layer application its own
    (conditioned)."""

    name = "looped-sublayers"

    def __init__(self, model, spec):
        super().__init__(model, {**spec, "pre_norm": "norm", "post_norm": "norm"})
        self._vectors, self._last = {}, (None, None)
        self._passes, self.encode = None, None   # looping()'s: the model's own loops, its matrices the target's

    @property
    def passes(self):
        """The loops the conditioning made now is for: the model's."""
        return self._passes or self.m.loop.spans[0][2]

    @contextmanager
    def looping(self, passes, encode):
        """The layers and the seam loaded inside are the model's at `passes` loops, their conditioned matrices a
        drafter's in `encode` (None: as the target's)."""
        self._passes, self.encode, self._last = passes, encode, (None, None)
        try:
            yield
        finally:
            self._passes, self.encode, self._last = None, None, (None, None)

    def names(self, prefix):
        return [prefix + "norm_f.weight", prefix + "loop_conditioner.mlp.0.weight",
                prefix + "loop_conditioner.mlp.0.bias", prefix + "loop_conditioner.mlp.2.weight",
                prefix + "loop_conditioner.mlp.2.bias"]

    def load(self, prefix):
        m = self.m
        if m.loop is None or len(m.loop.spans) != 1:
            raise ValueError("dory2: the config states no loop, whose steps condition the sublayers")
        self.final = _vector(m, prefix + "norm_f.weight")
        self.mlp = [_vector(m, name) for name in self.names(prefix)[1:]]
        self.conditioner = self.names(prefix)[1:]

    def _sinusoids(self, value):
        torch, half = self.m.torch, self.mlp[0].shape[1] // 4
        freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=self.m.device, dtype=torch.float32) / half)
        args = value * freqs * 100.0
        return torch.cat([args.cos(), args.sin()])

    def vector(self, step):
        """The conditioning vector of pass `step` (step == passes: of the layers after the loop)."""
        key = (step, self.passes)
        if key not in self._vectors:
            torch, most = self.m.torch, int(self.m.setting("loop_conditioning_max_loops"))
            x = torch.cat([self._sinusoids(min((step + 1) / self.passes, 1.0)),
                           self._sinusoids(min(self.passes, most) / most)])
            w0, b0, w2, b2 = self.mlp
            self._vectors[key] = w2 @ torch.nn.functional.silu(w0 @ x + b0) + b2
        return self._vectors[key]

    def conditioned(self, layer):
        """The Conditioned of layer application `layer`, None ahead of the loop."""
        if self._last[0] != layer:
            m = self.m
            if m.loop.passed[layer] is not None:
                step = m.loop.passed[layer][0]
            else:
                step = self.passes if m.sources[layer] >= m.loop.spans[0][1] else None
            self._last = (layer, None if step is None else
                          Conditioned(m, m.layer_prefix(layer), step, self.vector(step)))
        return self._last[1]

    def copies(self, name):
        """How many matrices the engine holds of the checkpoint's tensor `name`: the loop's own a pass, and none of
        what is folded into them."""
        base, _, rest = name.partition("layers.")
        number, _, part = rest.partition(".")
        if not number.isdigit():
            return 1
        if part.startswith("loop_conditioning."):
            return 0
        start, end, passes = self.m.loop.spans[0]
        return passes if start <= int(number) < end and part.endswith("_proj.weight") else 1

    def layer(self, p):
        """The layer's norm: (weight, bias or None), the pass's conditioning in them."""
        weight, found = _vector(self.m, p + self.pre + ".weight"), self._last[1]
        self._last = (None, None)   # the layer's matrices are made
        return (weight, None) if found is None else (weight * found.scale, found.shift.contiguous())

    def _normed(self, layers, i, x, residual=None):
        """The rows as layer i reads them (i == len(layers): as the head does)."""
        weight, bias = layers[i].res if i < len(layers) else (self.final, None)
        return self.m._norm(x, weight, residual=residual, bias=bias)

    def replace(self, layers, i, x):
        return self._normed(layers, i, x), x

    def advance(self, layers, i, state, ctx):
        h, x = state
        return self._normed(layers, i + 1, layers[i].mixer.forward(h, ctx), residual=x)

    def draft_stored(self, p):
        return False   # the releases have no draft layer


class StateUpdate(Seam):
    """The loop's state between its passes. With x0 the row before the loop, a pass starts from r = state + x0 (every
    pass but the first from (1 + gamma) * norm(r) + beta + mix * x0) and its last row h moves the state:

        state = state + rate * (h - state);   rate = sigmoid(proj(r)) * softplus(base_alpha_raw) * exit

    gamma, beta, mix and exit (1 more in the first pass) linear in the pass's conditioning vector."""

    name = "state-update"
    tensors = 2   # x0 and the state

    def names(self, prefix):
        found = [prefix + "loop_seam." + n for n in (
            "entry_norm.weight", "entry_gamma.weight", "entry_gamma.bias", "entry_beta.weight", "entry_beta.bias",
            "exit_gate.weight", "exit_gate.bias", "input_mix.weight", "input_mix.bias")]
        return found + [prefix + "state_update." + n for n in ("proj.weight", "proj.bias", "base_alpha_raw")]

    def load(self, prefix):
        m, p = self.m, prefix + "loop_seam."
        torch = m.torch
        self.norm = _vector(m, p + "entry_norm.weight")
        alpha = torch.nn.functional.softplus(_vector(m, prefix + "state_update.base_alpha_raw"))
        mixed = bool(m.setting("loop_input_mixing"))
        self.steps = []
        for step in range(m.residual.passes):
            c = m.residual.vector(step)
            self.steps.append(((1 + _head(m, p, "entry_gamma", c)) * self.norm, _head(m, p, "entry_beta", c),
                               _head(m, p, "input_mix", c) if mixed else None,
                               alpha * ((step == 0) + _head(m, p, "exit_gate", c))))
        self.proj = m.matrices.load([prefix + "state_update.proj"], "state_gate")
        self.bias = m.matrices.bias([prefix + "state_update.proj"])

    def rows(self, x, held, crossing, ctx):
        torch, m = self.m.torch, self.m
        first, state = held
        if crossing.left is None:
            first = state = x.clone()
        else:
            start = (state.float() + first.float()).to(x.dtype)
            rate = torch.sigmoid(ctx.mm(start, self.proj).float() + self.bias) * self.steps[crossing.left][3]
            state = torch.addcmul(state.float(), rate, x.float() - state.float()).to(x.dtype)
        if crossing.entered is None:
            return state, (None, None)
        start = state.float() + first.float()
        if crossing.entered == 0:
            return start.to(x.dtype), (first, state)
        weight, shift, mix, _ = self.steps[crossing.entered]
        h = m.norms.rms_norm(start.to(x.dtype), weight, m.eps, out_dtype=torch.float32, bias=shift)
        if mix is not None:
            h = h + mix * first.float()
        return h.to(x.dtype), (first, state)


class GroupedDeltaProduct:
    """The gated DeltaProduct over the recurrence slot's pool "states": linear_num_householder delta-rule updates a
    token (the decay on the first, the query read after the last), linear_num_value_heads heads reading and writing by
    linear_num_key_heads heads of keys, the output gated and normed a key head's values together."""

    pool = "states"
    keeps_kv = False

    @staticmethod
    def sizes(m):
        """(value heads, key heads, key width, value width, updates a token, convolution kernel)."""
        return (int(m.setting("linear_num_value_heads")), int(m.setting("linear_num_key_heads")),
                int(m.setting("linear_key_head_dim")), int(m.setting("linear_value_head_dim")),
                int(m.setting("linear_num_householder") or 1), int(m.setting("linear_conv_kernel_dim") or 4))

    @classmethod
    def state_shape(cls, m):
        """(heads, keys, values, convolution channels, kernel, key heads): the convolution over the values and keys of
        every update and the query. The recurrence plugin learns the updates a token here, before its pools are
        made."""
        heads, kh, dk, dv, n, kernel = cls.sizes(m)
        counts = getattr(m.recurrence, "householder", None)
        if callable(counts):
            counts(n)
        elif n != 1:
            raise ValueError(f"dory2: a token takes {n} delta-rule updates, which the recurrence plugin "
                             f"{type(m.parts['recurrence']).__name__} does not count (householder-recurrence does)")
        return heads, dk, dv, n * heads * dv + (n + 1) * kh * dk, kernel, kh

    @staticmethod
    def geometry(m):
        _, _, dk, dv, _, _ = GroupedDeltaProduct.sizes(m)
        return {"keys": dk, "values": dv, "epsilon": 1e-6, "query_scale": dk ** -0.5, "normalize_keys": True,
                "normalize_queries": True}

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        self.layer = layer
        self.heads, self.kh, self.dk, self.dv, self.n, _ = self.sizes(m)
        h, kh, dk, dv, n = self.heads, self.kh, self.dk, self.dv, self.n
        self.widths = [h * dv, n * h * dv, n * kh * dk, kh * dk, h, n * h]   # output gate, v, k, q, decay, betas
        names = [prefix + w for w in ("z_proj", "v_proj", "k_proj", "q_proj", "a_proj", "b_proj")]
        rows = [m.matrices.rows(name) for name in names]
        if rows != self.widths:
            raise ValueError(f"dory2: {prefix}'s projections have {rows} rows, the config's heads take {self.widths}")
        self.proj = matrix(m, layer, prefix, names, "gdp_in", "first")
        self.out = matrix(m, layer, prefix, [prefix + "out_proj"], "linear_out", "last")
        self.conv = _tensor(m, prefix + "conv1d.weight")[:, 0].float().contiguous()
        # The decay of a token's first update, and none of its others: a rate of 0, whatever column the decay is made of
        self.rate, self.dt_bias = (m.torch.cat([_tensor(m, prefix + name).float(), m.torch.zeros(
            (n - 1) * h, device=m.device)]) for name in ("A_log", "dt_bias"))
        self.rate[:h] = self.rate[:h].exp()
        self.norm = _tensor(m, prefix + "norm.weight").float().view(kh, h // kh * dv).contiguous()

    def forward(self, h, ctx):
        torch, m, t = self.m.torch, self.m, h.shape[0]
        heads, kh, dk, dv, n = self.heads, self.kh, self.dk, self.dv, self.n
        projected = ctx.mm(h, self.proj)
        zd, vd, kd, qd, ad, bd = self.widths
        z, mixed, ab = torch.split(projected, [zd, vd + kd + qd, ad + bd], dim=-1)
        states = m.pools["states"]
        mixed = m.recurrence.convolve(self.layer, mixed, self.conv, None, states, ctx.batch)
        v, k, q = torch.split(mixed, [vd, kd, qd], dim=-1)
        # each token's n updates as n consecutive sub-tokens: the decay on the first (the others' columns times a rate
        # of 0), the query read after each, of whose outputs the last is the token's
        steps = t * n
        qs = q.reshape(t, 1, kh, dk).expand(t, n, kh, dk).reshape(steps, kh, dk)
        decay, beta = m.norms.softplus_decay(ab[:, :bd], self.dt_bias, self.rate, ab[:, ad:])
        out = m.recurrence.forward(self.layer, qs, k.reshape(steps, kh, dk), v.reshape(steps, heads, dv),
                                   decay.view(steps, heads), beta.view(steps, heads), states, ctx.batch, m.geometry)
        normed = m.norms.gated_rms_norm(out.view(t, n, kh, -1)[:, -1], z.reshape(t, kh, -1), self.norm, m.eps,
                                        out_dtype=h.dtype, first=True)
        return ctx.mm(normed.reshape(t, heads * dv), self.out)


class ConditionedAttention(Attention):
    """Grouped-query softmax attention without positions, its matrices the pass's own."""
    spans = trees = False

    def __init__(self, model, layer, prefix, spec):
        self.prefix = prefix
        super().__init__(model, layer, prefix, spec)

    def matrix(self, names, role):
        return matrix(self.m, self.layer, self.prefix, names, role, "first" if role == "qkv" else "last"), None

    def qkv_rows(self, h, ctx, positions=None):
        t, dim = h.shape[0], self.head_dim
        qkv = ctx.mm(h, self.qkv)
        q, k, v = self.m.torch.split(qkv, [self.heads * dim, self.kv_heads * dim, self.kv_heads * dim], dim=-1)
        return (q.reshape(t, self.heads, dim).contiguous(), k.reshape(t, self.kv_heads, dim).contiguous(),
                v.reshape(t, self.kv_heads, dim).contiguous(), None)


class ConditionedMLP:
    """down(relu(up(h)) ** 2)."""

    pool = None
    keeps_kv = False

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        if m.activation != "relu2":
            raise ValueError(f"dory2: the MLP squares a relu, and the checkpoint's activation is {m.activation}")
        self.up = matrix(m, layer, prefix, [prefix + "up_proj"], "up", "first")
        self.down = matrix(m, layer, prefix, [prefix + "down_proj"], "down", "last")

    def forward(self, h, ctx):
        return ctx.mm(self.m.norms.relu_square(ctx.mm(h, self.up)), self.down)


class NoFFN:
    """The FFN no sublayer has: each is one block, its layer kind's mixer."""

    def __init__(self, model, layer, prefix, spec):
        self.layer = layer


BLOCKS = {"grouped-delta-product": GroupedDeltaProduct, "conditioned-attention": ConditionedAttention,
          "conditioned-mlp": ConditionedMLP, "no-ffn": NoFFN}
RESIDUALS = {LoopedSublayers.name: LoopedSublayers}
SEAMS = {StateUpdate.name: StateUpdate}
DRAFTERS = {"one-loop": OneLoopDrafter}
