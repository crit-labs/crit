"""Several residual streams joined by hyper-connections: a block reads a sigmoid-weighted sum of the streams, and its output goes back into each by weights of its own.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `hyper_streams`
and composes the residual hyper-streams a layout names (README.md)."""
from ..template.blocks import _tensor, alone, alone_levels, sigmoid
from ..template.residual import _vector


class _Mix:
    """One hyper-connection: fn FP32 [values][S * hidden], base [values], its scales, the RMSNorm weight of the
    block's input row and, where the block's output is normed too, that norm's weight (else None)."""
    __slots__ = ("fn", "base", "scale", "norm", "after")

    def __init__(self, fn, base, scale, norm, after=None):
        self.fn, self.base, self.scale, self.norm, self.after = fn, base, scale, norm, after


class HyperStreams:
    """S residual streams, each a copy of the embedding row at the start. Ahead of each block the streams' flattened
    row, normed without a weight, times the connection's fn gives a few numbers (all in FP32):

        pre  = sigmoid(scale_0 x + base) + eps                     one a stream: the block reads
                                                                   RMSNorm(sum_s pre_s stream_s)
        post = magnitude * sigmoid(scale_1 x + base)               one a stream, its share of the block's output

    and the streams join by the layout's `join`:

        sinkhorn       stream_s = post_s out + sum_r comb_rs stream_r, comb = softmax(scale_2 x + base) + eps over a
                       row made doubly stochastic by Sinkhorn's iterations (a column pass, then hc_sinkhorn_iters - 1
                       row and column passes, each dividing by its sum + eps); the head reads the final norm of the
                       streams' mean (manifold-constrained hyper-connections)
        independent    stream_s = (post_s + eps) out + stream_s: every stream keeps itself, so nothing is mixed
                       between them but through the blocks

    Layout keys (beside `block`): count (the config key of S, hc_mult), mixer and ffn (the two connections' prefixes
    before fn, base and scale: hc_attn_, hc_ffn_), join (sinkhorn), magnitude (the config key of post's factor; 2
    without one), after (the names of the norms of the mixer's and the FFN's outputs, each used where the layer
    stores it) and head (hc_head_: the prefix of a last connection's fn, base and scale, whose pre weights sum the
    streams into the row the final norm reads; their mean where the checkpoint stores none). Blocks that add rows into the residual ahead of a layer read and
    return the streams, [tokens][S][hidden]."""

    name = "hyper-streams"
    JOINS = ("sinkhorn", "independent")

    def __init__(self, model, spec):
        m = self.m = model
        self.count = int(m.setting(spec.get("count", "hc_mult")) or 0)
        if self.count < 2:
            raise ValueError(f"model-template: hyper-connections join two streams or more, not {self.count}")
        self.join = spec.get("join", "sinkhorn")
        if self.join not in self.JOINS:
            raise ValueError(f"model-template: hyper-streams join by {' or '.join(self.JOINS)}, not {self.join!r}")
        self.mixes = self.join == "sinkhorn"   # whether the streams are mixed among themselves
        self.iterations = int(m.setting("hc_sinkhorn_iters") or 20) if self.mixes else 0
        self.epsilon = float(m.setting("hc_eps") or 1e-6)
        self.magnitude = float((m.setting(spec["magnitude"]) if spec.get("magnitude") else None) or 2.0)
        self.attn, self.ffn = spec.get("mixer", "hc_attn_"), spec.get("ffn", "hc_ffn_")
        self.head = spec.get("head", "hc_head_")
        self.after = tuple(spec.get("after") or (None, None))
        if len(self.after) != 2:
            raise ValueError("model-template: hyper-streams' `after` names two norms, of the mixer's output and the "
                             "FFN's")
        self.pre = m.layout.get("pre_norm", "input_layernorm")
        self.post = m.layout.get("post_norm", "post_attention_layernorm")
        self.width = m.hidden   # a draft feature: the final-normed row
        self.final = self.last = None

    def anchor(self):
        return self.pre + ".weight"

    def names(self, prefix):
        last = [prefix + self.head + part for part in ("fn", "base", "scale")]
        return [prefix + "norm.weight"] + [name for name in last if name in self.m.ck]

    def load(self, prefix):
        self.final = _vector(self.m, prefix + "norm.weight")
        if prefix + self.head + "fn" in self.m.ck:
            self.last = self._mix(prefix + self.head, None, None, self.count)

    def _mix(self, p, norm, after, values):
        m, s = self.m, self.count
        fn = _tensor(m, p + "fn").float().contiguous()
        if tuple(fn.shape) != (values, s * m.hidden):
            raise ValueError(f"model-template: {p}fn is {list(fn.shape)}, {s} streams of {m.hidden} joined by "
                             f"{self.join} take {[values, s * m.hidden]}")
        return _Mix(fn, _tensor(m, p + "base").float(), _tensor(m, p + "scale").float(), norm, after)

    def layer(self, p):
        m, values = self.m, (2 + (self.count if self.mixes else 0)) * self.count
        after = [_vector(m, p + name + ".weight") if name and p + name + ".weight" in m.ck else None
                 for name in self.after]
        return (self._mix(p + self.attn, _vector(m, p + self.pre + ".weight"), after[0], values),
                self._mix(p + self.ffn, _vector(m, p + self.post + ".weight"), after[1], values))

    def carry(self, itemsize):
        """The state's bytes a token: the streams."""
        return self.count * self.m.hidden * itemsize

    def _numbers(self, streams, mix):
        """The connection's numbers of the streams [tokens][S][hidden], before their scales and bases: FP32. The norm is
        the norms slot's, whose sum over a row has one order in any call: torch's own over a row this long takes another
        for a row alone, so a decode row's bits would follow the requests beside it."""
        m, t = self.m, streams.shape[0]
        normed = m.norms.rms_norm(streams.reshape(t, self.count * m.hidden), None, m.eps, out_dtype=m.torch.float32)
        return alone(lambda x: x @ mix.fn.T, normed)

    def weights(self, streams, mix):
        """(pre, post, comb) FP32 of the streams [tokens][S][hidden]: [tokens][S], [tokens][S], [tokens][S][S] (None
        where the streams are not mixed among themselves)."""
        torch, s, eps, t = self.m.torch, self.count, self.epsilon, streams.shape[0]
        mixed, base, scale = self._numbers(streams, mix), mix.base, mix.scale
        pre = sigmoid(mixed[:, :s] * scale[0] + base[:s]) + eps
        post = self.magnitude * sigmoid(mixed[:, s:2 * s] * scale[1] + base[s:2 * s])
        if not self.mixes:
            return pre, post + eps, None
        comb = torch.softmax(mixed[:, 2 * s:].view(t, s, s) * scale[2] + base[2 * s:].view(s, s), dim=-1) + eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        for _ in range(self.iterations - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        return pre, post, comb

    def _summed(self, streams, pre):
        """sum_s pre_s stream_s, in FP32 rounded once to the streams' dtype."""
        return (pre[..., None] * streams).sum(dim=1).to(streams.dtype)

    def _join(self, streams, out, post, comb):
        """The streams after a block. Independent: post_s * out + stream_s in FP32, rounded once. Sinkhorn: post_s *
        out + sum_r comb_rs stream_r, as the reference's BF16 product and matmul: each product of 16-bit values is
        exact in FP32, summed in FP32 and rounded once; the two terms rounded, then added."""
        dtype = streams.dtype
        if comb is None:
            return (post[:, :, None] * out.float()[:, None, :] + streams.float()).to(dtype)
        spread = post.to(dtype)[:, :, None] * out.to(dtype)[:, None, :]
        weights, rows = comb.to(dtype).float(), streams.float()
        mixed = weights[:, 0, :, None] * rows[:, 0, None, :]
        for r in range(1, self.count):
            mixed = mixed + weights[:, r, :, None] * rows[:, r, None, :]
        return spread + mixed.to(dtype)

    def _block(self, streams, mix, block, ctx, keep=None):
        pre, post, comb = self.weights(streams, mix)
        row = self._summed(streams, pre)
        if keep is not None:
            keep.append(row)
        out = block.forward(self.m._norm(row, mix.norm), ctx)
        if mix.after is not None:
            out = self.m._norm(out.to(streams.dtype), mix.after)
        return self._join(streams, out, post, comb)

    def begin(self, layers, x, ctx):
        return (x[:, None, :].repeat(1, self.count, 1),)

    def advance(self, layers, i, state, ctx, keep=None):
        layer, mixes, streams = layers[i], layers[i].res, state[0]
        for block in layer.before:   # rows a layer adds into the streams before it mixes them
            streams = block.forward(streams, ctx)
        streams = self._block(streams, mixes[0], layer.mixer, ctx, keep)
        return (self._block(streams, mixes[1], layer.ffn, ctx),)

    def advance_tapped(self, layers, i, state, ctx):
        """(the state after layer i, the row a hidden-state drafter taps on entry to it): the streams keep no single
        row, so the tap is the sum of them layer i's mixer reads, before its norm (residual.py)."""
        keep = []
        return self.advance(layers, i, state, ctx, keep), keep[0]

    def end(self, layers, state, ctx):
        """(h, feature): the final norm of the streams' mean, or of the head's own sum of them, each in FP32 and
        rounded; the feature is that row too."""
        streams = state[0]
        if self.last is None:
            row = streams.float().mean(dim=1).to(streams.dtype)
        else:
            row = self._summed(streams, sigmoid(self._numbers(streams, self.last) * self.last.scale
                                                + self.last.base) + self.epsilon)
        h = self.m._norm(row, self.final)
        return h, h

    def forward(self, layers, x, ctx):
        state = self.begin(layers, x, ctx)
        for i in range(len(layers)):
            state = self.advance(layers, i, state, ctx)
        return self.end(layers, state, ctx)

    # -- the draft layer (a checkpoint's MTP layer, without streams): eh_proj over [enorm(embedding of
    #    the next token), hnorm(the target's feature)], one pre-norm decoder layer of the model's own blocks,
    #    shared_head.norm, whose rows are the next step's feature and the draft head's input ---------------------------
    def draft_stored(self, p):
        return p + "eh_proj.weight" in self.m.ck

    def draft(self, p, encode):
        m, lp = self.m, p + "layers.0."
        return {"norm_e": _vector(m, p + "enorm.weight"), "norm_h": _vector(m, p + "hnorm.weight"),
                "fc": m.matrices.load([p + "eh_proj"], "mtp_fc", encode),
                "final": _vector(m, p + "shared_head.norm.weight"),
                "pre": _vector(m, lp + self.pre + ".weight"), "post": _vector(m, lp + self.post + ".weight")}

    def draft_input(self, d, embedded, feature, ctx):
        m = self.m
        joined = m.torch.cat([m._norm(embedded, d["norm_e"]), m._norm(feature, d["norm_h"])], dim=-1)
        return ctx.mm(joined, d["fc"])

    def draft_keys(self, d, x, ctx):
        """The draft layer's mixer input of rows whose KV alone is written (prompt positions)."""
        return self.m._norm(x, d["pre"])

    def draft_forward(self, d, layer, x, ctx):
        """(out, feature) of the draft layer over its input rows: the rows the draft head reads, the next step's
        feature."""
        m = self.m
        h = m._norm(x, d["pre"])
        h, x = m._norm(layer.mixer.forward(h, ctx), d["post"], residual=x)
        out, _ = m._norm(layer.ffn.forward(h, ctx), d["final"], residual=x)
        return out, out

    def exactness(self):
        """The level of its connections' products (blocks.alone)."""
        return alone_levels()


RESIDUALS = {HyperStreams.name: HyperStreams}
