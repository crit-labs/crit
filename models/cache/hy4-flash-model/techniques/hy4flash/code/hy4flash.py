"""Hy4.1-flash's own pieces (transformers' hy_v4_flash): latent attention over the groups of positions a compressed
indexer picks, and the hashed n-gram memory (Engram) gated into the residual streams.

    hy4-indexed-latent-attention   latent attention (the technique latent-attention: its projections, absorbed queries,
                           sinks and output gate) whose tokens read the groups of `compressed_indexer_compress_ratio`
                           positions an indexer scores highest, and their own group up to themselves: indexed
                           attention's selection at blocks of one group (keeps_own: a token's own group is always
                           read, also where the token completes it, so it takes one of the budget's groups and is
                           never scored). A position's index key is k = rms_norm(wk(h)); a complete group's is

                               rms_norm(sum_j softmax_j(gate_proj(k_j) + position_bias_j) * value_proj(k_j))

                           a channel, in FP32 and rounded once, its last qk_rope_head_dim values rotated at the group's
                           first position; a token scores a group sum_h w_h relu(q_h . key) / sqrt(dim) / sqrt(heads),
                           q = wq_b(the queries' low-rank row), its last values rotated at the token's position, and
                           w = weights_proj(h)
    hy4-engram             rows of a hashed n-gram table added to every stream ahead of a layer. A token's n-grams of
                           2 .. size tokens ending at it hash to one row a head (the ids first mapped to a normalized
                           vocabulary; positions before the text read as the pad id); each row goes through an E4M3
                           round trip at a scale of its own, as the memory was trained, and an RMSNorm of its head.
                           With e the rows side by side and u the RMSNorm without a weight,

                               main = pre_gamma * u(value(e))
                               g_s  = sum(norm_key_s * norm_query_s * u(key_s(e)) * u(stream_s)) / sqrt(hidden)
                               stream_s += (sigmoid(sign(g_s) sqrt(max(|g_s|, 1e-6))) + scale_s) * main

                           and a pad token adds nothing

The reference: transformers' modeling_hy_v4_flash.py (HYV4FlashIndexer, HYV4FlashKeyCompressor and
HYV4FlashEngramLayer)."""
from ..core.indexed_attention.indexed_attention import IndexedAttention
from ..core.latent_attention.latent_attention import LatentAttention
from ..core.ngram_rows.reference import ngram_hash as hashed_rows
from ..core.template.blocks import _tensor, row_sum, sigmoid


class IndexedLatentAttention(LatentAttention, IndexedAttention):
    """Latent attention over the groups an indexer picks (module docstring). Its pools: LatentAttention's rows, and the
    index keys, a row a position (at a group's last position the group's key, which is all that reads that row).
    Config keys: LatentAttention's, and index_n_heads, index_head_dim, index_topk (the positions read, the token's own
    group's among them) and compressed_indexer_compress_ratio (a group's positions)."""

    keeps_own = True
    keeps_picks, picked = False, None   # a drafter that reads a round's picks after it (dfly-drafter)

    @classmethod
    def _config(cls, model, spec=None):
        mla = LatentAttention._config.__func__(cls, model)
        if spec is None:
            return mla
        found = {"heads": int(model.setting("index_n_heads") or 0), "dim": int(model.setting("index_head_dim") or 0),
                 "budget": int(model.setting("index_topk") or 0),
                 "block": int(model.setting("compressed_indexer_compress_ratio") or 0), "kv_heads": 1}
        if min(found.values()) < 1 or found["block"] < 2 or found["budget"] % found["block"] \
                or found["budget"] < 2 * found["block"] or found["dim"] < mla.qk_rope_head_dim:
            raise ValueError(f"hy4flash: the indexer takes index_n_heads, index_head_dim (qk_rope_head_dim or more), "
                             f"index_topk and compressed_indexer_compress_ratio, the budget two groups or more ({found})")
        if any(kind != "full" for kind in model.setting("indexer_types") or ()):
            raise ValueError(f"hy4flash: indexer_types {model.setting('indexer_types')}: a layer that reuses another "
                             "layer's picks is not computed here")
        found["sparse"] = model.kv_tokens // found["block"] > found["budget"] // found["block"]
        return found

    @classmethod
    def pools(cls, model, spec, layers):
        found, rows = cls._config(model, spec), super().pools(model, spec, layers)
        if not found["sparse"]:
            return rows
        return rows + [{"key": "index", "kind": "keys", "layers": list(layers), "heads": 1, "dim": found["dim"]}]

    def __init__(self, model, layer, prefix, spec):
        LatentAttention.__init__(self, model, layer, prefix, spec)
        m, found = self.m, self._config(model, spec)
        if self.window:
            raise ValueError("hy4flash: an indexed layer reads block lists, never a sliding window")
        self.sparse, self.block = found["sparse"], found["block"]
        self.top = found["budget"] // found["block"] - 1   # beside the token's own group
        self.packs_rounds, self.captures_prompts = not self.sparse, True
        if not self.sparse:
            return
        for slot, fact in (("attention", "attention:blocks"), ("kv_cache", "kv:keys")):
            if fact not in m.parts.facts(slot):
                raise ValueError(f"hy4flash: layer {layer} attends the groups an indexer picks, and the {slot} plugin "
                                 f"does not provide {fact}")
        self.index_heads, self.index_dim = found["heads"], found["dim"]
        ip = prefix + "indexer."
        if m.matrices.rows(ip + "wq_b") != self.index_heads * self.index_dim:
            raise ValueError(f"hy4flash: {ip}wq_b has {m.matrices.rows(ip + 'wq_b')} rows, {self.index_heads} heads of "
                             f"{self.index_dim} take {self.index_heads * self.index_dim}")
        self.index_q = m.matrices.load([ip + "wq_b"], "index_qk")
        self.index_k = m.matrices.load([ip + "wk"], "index_qk")
        self.index_w = m.matrices.load([ip + "weights_proj"], "index_qk")
        self.k_norm = _tensor(m, ip + "k_norm.weight").float()
        self.group_value = _tensor(m, ip + "key_compressor.value_proj.weight").float().T.contiguous()
        self.group_gate = _tensor(m, ip + "key_compressor.gate_proj.weight").float().T.contiguous()
        self.group_bias = _tensor(m, ip + "key_compressor.position_bias").float()
        self.group_norm = _tensor(m, ip + "key_compressor.norm.weight").float()
        if tuple(self.group_bias.shape) != (self.block, self.index_dim):
            raise ValueError(f"hy4flash: {ip}key_compressor.position_bias is {list(self.group_bias.shape)}, groups of "
                             f"{self.block} keys of {self.index_dim} take {[self.block, self.index_dim]}")
        self.index = "index"
        self.index_scale = self.index_dim ** -0.5
        self.head_factor = self.index_heads ** -0.5
        self._selection()

    def _turned(self, x, ctx, positions=None):
        """x [rows][heads][dim] with its last qk_rope_head_dim values rotated."""
        plain = self.index_dim - self.rotary
        turned = self._rotated(x[..., plain:].contiguous(), ctx, positions)
        return self.m.torch.cat([x[..., :plain], turned], dim=-1).contiguous()

    def _write_index(self, h, ctx):
        """The step's index keys at their positions, then at the last position of each group its tokens complete the
        group's key, the earlier positions' keys read back from the pool."""
        m, torch = self.m, self.m.torch
        pool, plan, size, dim = m.pools[self.index], self._plan(ctx), self.block, self.index_dim
        own = m._norm(ctx.mm(h, self.index_k), self.k_norm)
        pool.write(self.layer, ctx.slots[self.index], own.reshape(-1, 1, dim).contiguous(), None)
        n = plan.target.shape[0]
        if not n:
            return
        earlier, _ = pool.rows_at(self.layer, plan.previous, dtype=own.dtype)
        last = own if plan.at is None else own.index_select(0, plan.at)
        group = torch.cat([earlier.reshape(n, size - 1, dim), last[:, None, :]], dim=1).float()
        found = []
        # a group at a time where its key must not follow how many groups the call completes (blocks.alone's rule)
        apart = m.rows_alone or not ctx.prompt
        for one in (group.split(1) if apart else (group,)):
            weights = torch.softmax(one @ self.group_gate + self.group_bias, dim=1)
            found.append((weights * (one @ self.group_value)).sum(dim=1))
        pooled = found[0] if len(found) == 1 else torch.cat(found)
        key = (pooled * torch.rsqrt(row_sum(pooled * pooled) / dim + m.eps)[:, None] * self.group_norm).to(own.dtype)
        pool.write(self.layer, plan.target, self._turned(key[:, None, :], ctx, plan.starts), None)

    def write(self, h, ctx):
        super().write(h, ctx)
        if self.sparse:
            self._write_index(h, ctx)

    def forward(self, h, ctx):
        self.write(h, ctx)
        low, listed = self.low(h, ctx), {}
        queries = self.queries(low, ctx)
        if self.sparse:
            q = ctx.mm(low, self.index_q).reshape(h.shape[0], self.index_heads, self.index_dim)
            weights = (ctx.mm(h, self.index_w).float() * self.head_factor).contiguous()
            listed = {"blocks": self._select(self._turned(q, ctx), ctx, weights), "block_size": self.block}
            if self.keeps_picks and ctx.batch.round:
                self.picked = listed["blocks"]
        return self.output(self.read(self.layer, queries, self.m.pools[self.pool], ctx, **listed), h, ctx)

    def exactness(self):
        """The lower of its per-head products' level (LatentAttention) and its picks' (IndexedAttention)."""
        from crit_plugins.exactness import PHASES, rank
        own = LatentAttention.exactness(self)
        if not self.sparse:
            return own
        picks = IndexedAttention.exactness(self)
        return {phase: (own[phase] if picks[phase] is None else min(own[phase], picks[phase], key=rank))
                for phase in PHASES}


# -- the n-gram memory ------------------------------------------------------------------------------------------------
def multipliers(seed, layer, vocabulary, size):
    """The odd multipliers of a layer's n-gram hash (`layer` numbered from 1), as the reference draws them where the
    checkpoint does not store them: NumPy's default generator, below the bound that keeps a product inside 63 bits."""
    import numpy as np
    bound = max(1, np.iinfo(np.int64).max // vocabulary // 2)
    return (np.random.default_rng(seed + 10007 * layer).integers(0, bound, size=size, dtype=np.int64) * 2 + 1).tolist()


def fp8_round_trip(x):
    """Rows x through E4M3 codes and back at each row's own scale, its largest magnitude the format's (448), in x's
    dtype throughout."""
    import torch
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
    return (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(x.dtype) * scale


class Engram:
    """The n-gram memory (module docstring), a `before` block over hyper-streams. Its table is hundreds of millions of
    rows, planned as a lookup table and opened through the model's lookup_table wherever the plan puts it. A
    checkpoint stores a table, an id map and the projections a layer (the release), or as its GGUF does one table for
    every layer with the hashes' numbers beside it (model.engram.*), the key and value projections joined
    (key_value) and each key norm's weight multiplied into its query norm's (norm_key_query: the gate reads their
    product alone). Of one table for every layer a decode step reads all its layers' rows in the first one's lookup, so
    a table on disk costs a step one wait and not one a layer. Config keys: engram_layer_ids, engram_max_ngram_size,
    engram_n_head_per_ngram, engram_n_embed_per_ngram, engram_layer_head_vocab_sizes, engram_pad_id, engram_seed."""

    SHARED = "engram."      # one table for every layer, under the decoder's prefix
    OWN = "multi_head_embedding.embedding."
    EPS = 2.0 ** -23        # the reference's norms here take their dtype's default: FP32's

    @classmethod
    def _table(cls, model, prefix):
        shared = model.prefix + cls.SHARED + "embedding."
        return shared if shared + "weight" in model.ck else prefix + cls.OWN

    @classmethod
    def tables(cls, model, prefix, spec):
        at = cls._table(model, prefix)
        return {"tables." + at.rstrip("."): (model.ck.nbytes(at + "weight"), at)}

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        torch, setting, hidden = m.torch, m.setting, m.hidden
        self.count = getattr(m.residual, "count", 0)
        if not self.count:
            raise ValueError("hy4flash: the n-gram memory joins residual streams (the layout's residual: hyper-streams)")
        self.layer = layer
        self.token_window = self.size = int(setting("engram_max_ngram_size"))
        per, width = int(setting("engram_n_head_per_ngram")), int(setting("engram_n_embed_per_ngram"))
        self.heads, self.dim = (self.size - 1) * per, width // per
        ids = sorted(int(i) for i in setting("engram_layer_ids"))
        turn, pad = ids.index(m.sources[layer] + 1), int(setting("engram_pad_id"))
        at = self._table(m, prefix)
        self.shared = at.startswith(m.prefix + self.SHARED)
        long = dict(dtype=torch.int64, device=m.device)
        if self.shared:
            source = m.prefix + self.SHARED
            stored = lambda name, n: m.ck.get(source + name, "cpu").reshape(len(ids), n).tolist()  # noqa: E731
            factors, sizes, offsets = (stored(name, n) for name, n in (
                ("layer_multipliers", self.size), ("head_vocab_sizes", self.heads), ("head_offsets", self.heads)))
            vocabulary = m.ck.get(source + "token_map", "cpu").long()
        else:
            vocabulary = m.ck.get(prefix + "lookup_table", "cpu").long()
            listed = setting("engram_layer_head_vocab_sizes")[str(ids[turn])]
            sizes = [[int(n) for order in listed for n in order]]
            factors = [multipliers(int(setting("engram_seed") or 0), ids[turn], int(vocabulary.max()) + 1, self.size)]
            offsets = [[sum(sizes[0][:i]) for i in range(len(sizes[0]))]]
            turn, ids = 0, ids[turn:turn + 1]
        self.hashes = [tuple(torch.tensor(part, **long) for part in one) for one in zip(factors, sizes, offsets)]
        self.turn, self.first = turn, turn == 0
        rows = max(o + s for one in zip(offsets, sizes) for o, s in zip(*one))
        if any(len(one) != self.heads for one in sizes) or m.ck.shape(at + "weight")[0] < rows \
                or m.ck.shape(at + "weight")[1] != self.dim:
            raise ValueError(f"hy4flash: {at}weight is {list(m.ck.shape(at + 'weight'))}; the n-gram heads hash into "
                             f"{rows} rows of {self.dim}, {self.heads} heads a layer")
        self.pad, self.words = pad, int(vocabulary.shape[0])
        self.vocabulary = vocabulary.to(m.device)
        self.table = self._open(at)
        # The projections: every stream's key, then the value
        if m.matrices.has(prefix + "key_value"):
            self.key_value = [m.matrices.load([prefix + "key_value"], "ngram")]
            bias = _tensor(m, prefix + "key_value.bias")
        else:
            names = [f"{prefix}key_projs.{s}" for s in range(self.count)] + [prefix + "value_proj"]
            self.key_value = m.matrices.together(names, "ngram")
            bias = torch.cat([_tensor(m, name + ".bias").float() for name in names])
        self.bias = bias.float().reshape(self.count + 1, hidden).contiguous()
        self.lookup_norms = self._rows(prefix, "lookup_norms.weight", "lookup_per_head_norms.{}.weight", self.heads)
        if prefix + "norm_key_query.weight" in m.ck:
            self.gate = _tensor(m, prefix + "norm_key_query.weight").float()
        else:
            self.gate = (self._rows(prefix, None, "norm_key.{}.weight", self.count)
                         * self._rows(prefix, None, "norm_query.{}.weight", self.count))
        self.scales = self._rows(prefix, "stream_scales.weight", "unified_per_hc_scales.{}", self.count)
        self.gamma = _tensor(m, prefix + "unified_pre_gamma").float()
        self.root = hidden ** -0.5
        kernel = m.kernel("row-ops")
        self.hashed = hashed_rows if kernel is None else kernel.ngram_hash

    def _rows(self, prefix, joined, each, count):
        """[count][n] FP32: the tensor `joined` where the checkpoint stores it, else its rows' own tensors."""
        if joined is not None and prefix + joined in self.m.ck:
            return _tensor(self.m, prefix + joined).float()
        return self.m.torch.stack([_tensor(self.m, prefix + each.format(i)).float() for i in range(count)])

    def _open(self, at):
        """The table through the model's lookup_table, opened once for the layers that share it."""
        m, plan = self.m, "tables." + at.rstrip(".")
        opened = m.__dict__.setdefault("engram_tables", {})
        if plan not in opened:
            kind = m.ck.headers[at + "weight"]
            if getattr(kind, "stored", False):   # a GGUF's quantized rows, decoded on lookup
                opened[plan] = m.gguf_table([at + "weight"], self.dim, plan)
            else:
                dtypes = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}
                if kind.dtype not in dtypes:
                    raise ValueError(f"hy4flash: {at}weight stores {kind.dtype} rows; the table is {', '.join(dtypes)}")
                opened[plan] = m.lookup_table(plan, [at + "weight"], self.dim, getattr(m.torch, dtypes[kind.dtype]))
        return opened[plan]

    def _ids(self, windows, turn):
        """The table rows of each token, int64 [tokens][heads], in the `turn`-th of the layers' hashes."""
        torch = self.m.torch
        ids = torch.where((windows < 0) | (windows >= self.words), self.pad, windows)
        # -1 ends no n-gram: the ids are the map's, none below 0
        return self.hashed(self.vocabulary[ids], -1, *self.hashes[turn])

    def embedded(self, ctx):
        """The table's rows of the step's tokens, [tokens][heads][dim]."""
        torch, tokens = self.m.torch, ctx.windows.shape[0]
        ahead = ctx.shared.get("engram")
        if ahead is None and self.first and len(self.hashes) > 1 and not ctx.prompt:
            rows = torch.cat([self._ids(ctx.windows, turn) for turn in range(len(self.hashes))], dim=1)
            ahead = self.table.lookup(rows.reshape(-1)).reshape(tokens, len(self.hashes), self.heads, self.dim)
            ctx.shared["engram"] = ahead
        if ahead is not None:
            return ahead[:, self.turn]
        return self.table.lookup(self._ids(ctx.windows, self.turn).reshape(-1)).reshape(tokens, self.heads, self.dim)

    def _unit(self, x):
        """FP32 rows over their root mean square, a row's sums its own (row_sum)."""
        torch, x = self.m.torch, x.float()
        return x * torch.rsqrt(row_sum(x * x) / x.shape[-1] + self.EPS)[..., None]

    def forward(self, streams, ctx):
        torch, tokens, hidden = self.m.torch, streams.shape[0], self.m.hidden
        if ctx.windows is None:
            raise RuntimeError("hy4flash: the n-gram memory reads each token's window of ids, and this forward has none")
        e = self._unit(fp8_round_trip(self.embedded(ctx).to(streams.dtype))) * self.lookup_norms
        e = e.to(streams.dtype).reshape(tokens, self.heads * self.dim).contiguous()
        found = [ctx.mm(e, matrix) for matrix in self.key_value]
        projected = found[0] if len(found) == 1 else torch.cat(found, dim=-1)
        projected = self._unit(projected.reshape(tokens, self.count + 1, hidden).float() + self.bias)
        main = projected[:, self.count] * self.gamma
        g = row_sum(projected[:, :self.count] * self._unit(streams) * self.gate) * self.root
        g = sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
        kept = (ctx.windows[:, -1] != self.pad).to(torch.float32)[:, None, None]
        added = (g[:, :, None] + self.scales) * main[:, None, :] * kept
        return (streams.float() + added).to(streams.dtype)

    def exactness(self):
        """Its own sums are a row's own (row_sum), whatever shares the call."""
        from crit_plugins.arithmetic import ALONE, kept
        return kept(ALONE, ALONE)


BLOCKS = {"hy4-indexed-latent-attention": IndexedLatentAttention, "hy4-engram": Engram}
