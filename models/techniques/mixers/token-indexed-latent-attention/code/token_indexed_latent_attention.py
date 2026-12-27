"""Latent attention over the positions an indexer picks a token, layers that share picks, and a loop's later passes over the first pass's rows and their own window.

A model technique: the model plugin (models/core/model-template) mounts this code as its source
`token_indexed_latent_attention` and composes the block token-indexed-latent-attention a layout names (README.md)."""
import functools

from ..indexed_attention.indexed_attention import IndexedAttention
from ..latent_attention.latent_attention import LatentAttention
from ..template.blocks import _tensor, sigmoid


class TokenIndexedLatentAttention(LatentAttention, IndexedAttention):
    """Latent attention (its projections, absorbed queries and per-head maps) whose tokens read the index_topk
    positions an indexer scores highest, IndexedAttention's selection at blocks of one position:

        score(p) = sum_h w_h relu(q_h . k_p) / sqrt(dim) / sqrt(heads)    w = weights_proj(row), q of the queries'
                   low-rank row, k = layer_norm(wk(row)), their first qk_rope_head_dim values rotated

    A checkpoint may store them turned by an orthonormal transform (a Hadamard): the products are the same,
    so none is computed. The config's indexer_types says which layers have an indexer ("full"); a "shared" one reads
    what the last full layer before it picked. The picks travel in the step's shared values from the layer that made
    them to the last that reads them (`leaves`: their bytes a token, `until`: that layer). Where no sequence the
    engine serves passes index_topk positions, every token reads all of its own.

    In a later pass of a loop (loop.py) the layer reads two banks in one softmax: the rows its first pass kept, at
    the positions picked then, and, behind the layout's `window`, its own pass's (a position in both counts twice).
    The slot reads each bank and gives its log-sum-exp, so the one softmax is g * first + (1 - g) * own with
    g = sigmoid(lse_first - lse_own).

    A cached row [latent | rotary key] is LatentAttention's, in a pool of keys only: the first passes' (and an
    unlooped layer's) in one that holds every position, a later pass's in a ring of its window; the slot reads both as
    latent attention, with block lists or the window. Config keys: LatentAttention's, and index_n_heads,
    index_head_dim, index_topk, indexer_types."""

    trees, spans = False, False

    @classmethod
    def _config(cls, model, spec=None):
        mla = LatentAttention._config.__func__(cls, model)
        if spec is None:
            return mla
        found = {"heads": int(model.setting("index_n_heads") or 0), "dim": int(model.setting("index_head_dim") or 0),
                 "budget": int(model.setting("index_topk") or 0), "block": 1, "kv_heads": 1}
        kinds = model.setting("indexer_types")
        if min(found.values()) < 1 or not isinstance(kinds, (list, tuple)) or set(kinds) - {"full", "shared"} \
                or len(kinds) <= max(model.sources) or kinds[0] != "full":
            raise ValueError(f"model-template: an indexer of positions takes index_n_heads, index_head_dim and "
                             f"index_topk, positive, and indexer_types, full or shared a layer and the first full "
                             f"({found}, {kinds!r})")
        found["sparse"] = model.kv_tokens > found["budget"]
        found["kinds"] = tuple(kinds)
        return found

    @staticmethod
    def _picker(model, kinds, layer):
        """The layer application whose picks application `layer` reads: the last full layer's up to its own, its first
        pass's."""
        source = max(i for i in range(model.sources[layer] + 1) if kinds[i] == "full")
        return model.sources.index(source)

    @classmethod
    def pools(cls, model, spec, layers):
        found, window = cls._config(model, spec), model.window_of(spec)
        rows = super().pools(model, spec, layers)
        if window:
            rows[0].update(key=(rows[0]["key"], window), sliding=window)
        own = [i for i in layers if cls._picker(model, found["kinds"], i) == i]
        if not found["sparse"] or not own:
            return rows
        return rows + [{"key": "index", "kind": "keys", "layers": own, "heads": 1, "dim": found["dim"]}]

    def __init__(self, model, layer, prefix, spec):
        LatentAttention.__init__(self, model, layer, prefix, spec)
        m = self.m
        self.window, self.whole = m.window_of(spec), self.pool   # whole: the first passes' pool
        if self.window:
            self.pool = (self.whole, self.window)
        self.first = m.loop.first[layer] if m.loop is not None else layer
        if (self.first != layer) != bool(self.window):
            raise ValueError("model-template: token-indexed-latent-attention keeps a window in a loop's later passes "
                             "alone, and they need one (the layout's loop.later)")
        if self.window:
            missing = {"attention:sliding", "attention:lse"} - set(m.parts.facts("attention"))
            if missing:
                raise ValueError(f"model-template: layer {layer} joins its window with the first pass's rows, and the "
                                 f"attention plugin does not provide {', '.join(sorted(missing))}")
            self.beside = (self.whole,)   # beside its own pool: what a prompt's pass reserves for the layer
        found = self._config(m, spec)
        self.sparse, self.block, self.top = found["sparse"], 1, found["budget"]
        self.packs_rounds, self.captures_prompts = not self.sparse, True
        if not self.sparse:
            return
        self.picker = self._picker(m, found["kinds"], layer)
        self.until = max(i for i in range(m.layers) if self._picker(m, found["kinds"], i) == self.picker)
        if "attention:blocks" not in m.parts.facts("attention"):
            raise ValueError(f"model-template: layer {layer} attends the positions an indexer picks, and the "
                             "attention plugin does not provide attention:blocks")
        self.index_heads, self.index_dim = found["heads"], found["dim"]
        self.captures_prompts = m.device.type == "cuda" and self._kernel_shape()
        if self.picker != layer:
            return
        if "kv:keys" not in m.parts.facts("kv_cache"):
            raise ValueError(f"model-template: layer {layer} keeps index keys, and the kv_cache plugin does not "
                             "provide kv:keys")
        self.leaves = 4 * (self.top + 1)
        ip = prefix + spec.get("indexer", "indexer.")
        if m.matrices.rows(ip + "wq_b") != self.index_heads * self.index_dim:
            raise ValueError(f"model-template: {ip}wq_b has {m.matrices.rows(ip + 'wq_b')} rows, {self.index_heads} "
                             f"heads of {self.index_dim} take {self.index_heads * self.index_dim}")
        self.index_q = m.matrices.load([ip + "wq_b"], "index_qk")
        self.index_k = m.matrices.load([ip + "wk"], "index_qk")
        self.index_w = m.matrices.load([ip + "weights_proj"], "index_qk")
        self.k_norm = (_tensor(m, ip + "k_norm.weight").float(), _tensor(m, ip + "k_norm.bias").float())
        self.index = "index"
        self.index_scale = self.index_dim ** -0.5
        self.head_factor = self.index_heads ** -0.5
        self._selection()

    def _turned(self, x, ctx):
        """x [tokens][heads][dim] with its first qk_rope_head_dim values rotated at the tokens' positions."""
        turned = self._rotated(x[..., :self.rotary].contiguous(), ctx)
        return self.m.torch.cat([turned, x[..., self.rotary:]], dim=-1).contiguous()

    def _index_key(self, h, ctx):
        raw = ctx.mm(h, self.index_k)
        normed = self.m.torch.nn.functional.layer_norm(raw.float(), (self.index_dim,), *self.k_norm, 1e-6)
        return self._turned(normed.to(h.dtype)[:, None, :], ctx)

    def write(self, h, ctx):
        super().write(h, ctx)
        if self.sparse and self.picker == self.layer:
            self.m.pools[self.index].write(self.layer, ctx.slots[self.index], self._index_key(h, ctx), None)

    def _picks(self, h, low, ctx):
        """The positions each token reads, picked here or by the layer whose picks it shares."""
        key = ("picks", self.picker)
        if self.picker == self.layer:
            q = ctx.mm(low, self.index_q).reshape(h.shape[0], self.index_heads, self.index_dim)
            weights = ctx.mm(h, self.index_w).float() * self.head_factor
            ctx.shared[key] = self._select(self._turned(q, ctx), ctx, weights)
        return ctx.shared.pop(key) if self.until == self.layer else ctx.shared[key]

    def forward(self, h, ctx):
        m = self.m
        self.write(h, ctx)
        low = self.low(h, ctx)
        queries = self.queries(low, ctx)
        listed = {"blocks": self._picks(h, low, ctx), "block_size": 1} if self.sparse else {}
        read = functools.partial(m.attention.forward, scale=self.scale, latent=self.rank)
        if not self.window:
            mixed = read(self.layer, queries, m.pools[self.pool], ctx.batch, **listed)
        else:
            first, a = read(self.first, queries, m.pools[self.whole], ctx.batch, lse=True, **listed)
            own, b = read(self.layer, queries, m.pools[self.pool], ctx.batch, lse=True, sliding=self.window)
            g = sigmoid(a - b)[..., None]
            mixed = (g * first.float() + (1.0 - g) * own.float()).to(queries.dtype)
        return self.output(mixed, h, ctx)

    def exactness(self):
        """The lower of its per-head products' level (LatentAttention) and its picks' (IndexedAttention)."""
        from crit_plugins.exactness import PHASES, rank
        own = LatentAttention.exactness(self)
        if not self.sparse or self.picker != self.layer:
            return own
        picks = IndexedAttention.exactness(self)
        return {phase: (own[phase] if picks[phase] is None else min(own[phase], picks[phase], key=rank))
                for phase in PHASES}


BLOCKS = {"token-indexed-latent-attention": TokenIndexedLatentAttention}
