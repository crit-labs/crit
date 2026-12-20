"""GLM-5.3-Flash's own pieces (transformers' glm5_next_text): a hybrid decoder over four residual streams mixed by
manifold-constrained hyper-connections, of Kimi delta attention layers and latent attention layers without positions
whose indexer picks pools of four positions.

    hyper-streams          the residual (mHC): S streams, each a copy of the embedding row at the start. Before each
                           block the streams' flattened row is normed without a weight (FP32) and multiplied by the
                           mix's fn (FP32) to (2 + S) S numbers: pre = sigmoid(scale_0 x + base) + eps, post =
                           2 sigmoid(scale_1 x + base), comb = softmax(scale_2 x + base) + eps over a row, made doubly
                           stochastic by Sinkhorn's iterations (a column pass, then hc_sinkhorn_iters - 1 row and
                           column passes, each dividing by its sum + eps). The block reads RMSNorm(sum_s pre_s
                           stream_s) (input_layernorm before the mixer, post_attention_layernorm before the FFN) and
                           the streams become post_s * out + sum_r comb_rs stream_r (in the streams' dtype). The head
                           reads the final norm of the streams' mean.
    kimi-delta             KDA over the recurrence slot (a decay a key row: the recurrence plugin's decays_keys): q, k
                           and v projections through one causal depthwise convolution (SiLU) of their three kernels,
                           the decay a channel g = lower_bound sigmoid(exp(A_log) (f_b(f_a(h)) + dt_bias)) (or
                           -exp(A_log) softplus(...) without a bound), beta = sigmoid(b_proj(h)), the delta rule with
                           L2-normed queries and keys, the output's per-head RMSNorm gated by sigmoid(g_b(g_a(h))),
                           o_proj
    glm5-latent-attention  multi-head latent attention without positions run as multi-query attention over the
                           latent: each position caches its normed latent c (kv_lora_rank) as its one key and value
                           head, the queries are q_b(rms_norm(q_a(h))) absorbed into the latent space per head (U_h^T
                           q_h), the attention slot attends with scale qk_nope_head_dim ** -0.5 and each head's mix of
                           latents goes through V_h, then o_proj. The indexer (DeepSeek's sparse attention with
                           k-pool compression) scores pools of index_kpool positions from position 0: a position's
                           index key LayerNorm(wk(h)) and gate scores compress_gate(h); a complete pool's key is
                           sum_j softmax_j(gate_j + ape_j) key_j a channel (the softmax over the pool's positions in
                           FP32, the weights rounded to the keys' dtype); a token scores a pool sum_h w_h relu(q_h .
                           key) / sqrt(dim) with q = wq_b(rms_norm(q_a(h))) and w = weights_proj(h) / sqrt(heads), and
                           reads its index_topk / index_kpool best complete pools and the positions after them up to
                           its own: crit's indexed attention at blocks of index_kpool positions (each block's key the
                           pooled key, written at its last position). The MTP layer's attends its whole pool.

The draft layer: the checkpoint's MTP layer (no streams), as DeepSeek's: eh_proj over [enorm(embedding of the next
token), hnorm(the target's final-normed row)], a pre-norm decoder layer of latent attention and experts,
shared_head.norm before the model's head. transformers has no code for it (its glm5_next ignores the layer): drafts
are verified by the target, so the form decides only how many are accepted.

The reference: transformers' modeling_glm5_next.py (Glm5NextTextHyperConnection, Glm5NextTextLinearAttention,
Glm5NextTextAttention and Glm5NextTextIndexer)."""
from ..core.template.blocks import _tensor, sigmoid
from ..core.template.residual import _vector
from ..core.indexed_attention.indexed_attention import IndexedAttention


def _alone(m, ctx, fn, x):
    """fn over rows x: decode rows (every row where the model's rows_alone) one at a time, so each has the bits it has
    alone; a prompt group in one call."""
    found = []
    for first, end, prompt in ctx.groups:
        if prompt and not m.rows_alone:
            found.append(fn(x[first:end]))
        else:
            found += [fn(x[i:i + 1]) for i in range(first, end)]
    return found[0] if len(found) == 1 else m.torch.cat(found)


def _levels(m):
    """The level of the products _alone makes (crit_plugins.exactness)."""
    return {"decode": "row-exact", "prompt": "exact" if m.rows_alone else "repeatable"}


# -- the residual -----------------------------------------------------------------------------------------------------
class _Mix:
    """One hyper-connection: fn FP32 [(2 + S) S][S * hidden], base [(2 + S) S], scale [3], and the RMSNorm weight of
    the block's input row."""
    __slots__ = ("fn", "base", "scale", "norm")

    def __init__(self, fn, base, scale, norm):
        self.fn, self.base, self.scale, self.norm = fn, base, scale, norm


class HyperStreams:
    """The mHC residual (module docstring). Layout keys (beside `block`): count (the config key of S, hc_mult), mixer
    and ffn (the two connections' prefixes before fn, base and scale: the release's hc_attn_, hc_ffn_)."""

    name = "hyper-streams"

    def __init__(self, model, spec):
        m = self.m = model
        self.count = int(m.setting(spec.get("count", "hc_mult")) or 0)
        if self.count < 2:
            raise ValueError(f"glm5next: hyper-connections join two streams or more, not {self.count}")
        self.iterations = int(m.setting("hc_sinkhorn_iters") or 20)
        self.epsilon = float(m.setting("hc_eps") or 1e-6)
        self.attn, self.ffn = spec.get("mixer", "hc_attn_"), spec.get("ffn", "hc_ffn_")
        self.pre = m.layout.get("pre_norm", "input_layernorm")
        self.post = m.layout.get("post_norm", "post_attention_layernorm")
        self.width = m.hidden   # a draft feature: the final-normed row
        self.final = None

    def anchor(self):
        return self.pre + ".weight"

    def names(self, prefix):
        return [prefix + "norm.weight"]

    def load(self, prefix):
        self.final = _vector(self.m, prefix + "norm.weight")

    def _mix(self, p, norm):
        m, s = self.m, self.count
        fn = _tensor(m, p + "fn").float().contiguous()
        if tuple(fn.shape) != ((2 + s) * s, s * m.hidden):
            raise ValueError(f"glm5next: {p}fn is {list(fn.shape)}, {s} streams of {m.hidden} take "
                             f"{[(2 + s) * s, s * m.hidden]}")
        return _Mix(fn, _tensor(m, p + "base").float(), _tensor(m, p + "scale").float(), norm)

    def layer(self, p):
        m = self.m
        return (self._mix(p + self.attn, _vector(m, p + self.pre + ".weight")),
                self._mix(p + self.ffn, _vector(m, p + self.post + ".weight")))

    def carry(self, itemsize):
        """The state's bytes a token: the streams."""
        return self.count * self.m.hidden * itemsize

    def weights(self, streams, mix, ctx):
        """(pre, post, comb) FP32 of the streams [tokens][S][hidden]: [tokens][S], [tokens][S], [tokens][S][S]."""
        m, torch, s, eps = self.m, self.m.torch, self.count, self.epsilon
        t = streams.shape[0]
        flat = streams.reshape(t, s * m.hidden).float()
        normed = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + m.eps)
        mixed = _alone(m, ctx, lambda x: x @ mix.fn.T, normed)
        pre_w, post_w, comb_w = mixed.split([s, s, s * s], dim=-1)
        base, scale = mix.base, mix.scale
        pre = sigmoid(pre_w * scale[0] + base[:s]) + eps
        post = 2 * sigmoid(post_w * scale[1] + base[s:2 * s])
        comb = torch.softmax(comb_w.view(t, s, s) * scale[2] + base[2 * s:].view(s, s), dim=-1) + eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        for _ in range(self.iterations - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        return pre, post, comb

    def _input(self, streams, pre, norm, block, ctx):
        """The block's input rows: RMSNorm(sum_s pre_s stream_s), the sum in FP32 rounded to the streams' dtype."""
        collapsed = (pre[..., None] * streams).sum(dim=1).to(streams.dtype)
        return self.m._norm(collapsed, norm, **ctx.quantize(*getattr(block, "reads", ())))

    def _join(self, streams, out, post, comb):
        """post_s * out + sum_r comb_rs stream_r, as the reference's BF16 product and matmul: each product of 16-bit
        values is exact in FP32, summed in FP32 and rounded once; the two terms rounded, then added."""
        dtype = streams.dtype
        spread = post.to(dtype)[:, :, None] * out.to(dtype)[:, None, :]
        weights, rows = comb.to(dtype).float(), streams.float()
        mixed = weights[:, 0, :, None] * rows[:, 0, None, :]
        for r in range(1, self.count):
            mixed = mixed + weights[:, r, :, None] * rows[:, r, None, :]
        return spread + mixed.to(dtype)

    def _block(self, streams, mix, block, ctx):
        pre, post, comb = self.weights(streams, mix, ctx)
        out = block.forward(self._input(streams, pre, mix.norm, block, ctx), ctx)
        return self._join(streams, out, post, comb)

    def begin(self, layers, x, ctx):
        if any(layer.before for layer in layers):
            raise ValueError("glm5next: hyper-streams add no rows before a layer")
        return (x[:, None, :].repeat(1, self.count, 1),)

    def advance(self, layers, i, state, ctx):
        layer, mixes = layers[i], layers[i].res
        streams = self._block(state[0], mixes[0], layer.mixer, ctx)
        return (self._block(streams, mixes[1], layer.ffn, ctx),)

    def end(self, layers, state, ctx):
        """(h, feature): the final norm of the streams' mean (in FP32, rounded), which is the feature too."""
        streams = state[0]
        h = self.m._norm(streams.float().mean(dim=1).to(streams.dtype), self.final)
        return h, h

    def forward(self, layers, x, ctx):
        state = self.begin(layers, x, ctx)
        for i in range(len(layers)):
            state = self.advance(layers, i, state, ctx)
        return self.end(layers, state, ctx)

    # -- the draft layer (the checkpoint's MTP layer, DeepSeek's form without streams): eh_proj over [enorm(embedding
    #    of the next token), hnorm(the target's feature)], one pre-norm decoder layer of the model's latent attention
    #    and experts, shared_head.norm, whose rows are the next step's feature and the draft head's input ------------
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
        return _levels(self.m)


# -- Kimi delta attention ---------------------------------------------------------------------------------------------
class KimiDelta:
    """KDA (module docstring) over the recurrence slot's pool "states"."""

    pool = "states"
    keeps_kv = False

    @staticmethod
    def sizes(m):
        """(heads, head width, convolution kernel) from the config's linear_* keys."""
        heads = int(m.setting("linear_num_heads") or m.heads)
        return heads, int(m.setting("linear_head_dim")), int(m.setting("linear_conv_kernel_dim") or 4)

    @classmethod
    def state_shape(cls, m):
        """(heads, keys, values, convolution channels, kernel, key heads): a head's state [width][width], the
        convolution over q|k|v. The recurrence plugin learns here, before its pools are made, that each key row of a
        state decays by its own factor."""
        heads, dim, kernel = cls.sizes(m)
        decays = getattr(m.recurrence, "decays_keys", None)
        if not callable(decays):
            raise ValueError(f"glm5next: KDA decays each key row of a state by its own factor, which the recurrence "
                             f"plugin {type(m.recurrence).__name__} does not (recurrent-state-recovery does)")
        decays()
        return heads, dim, dim, 3 * heads * dim, kernel, heads

    @staticmethod
    def geometry(m):
        _, dim, _ = KimiDelta.sizes(m)
        return {"keys": dim, "values": dim, "epsilon": 1e-6, "query_scale": dim ** -0.5, "normalize_keys": True,
                "normalize_queries": True}

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        self.layer = layer
        self.heads, self.dim, self.kernel = self.sizes(m)
        width = self.heads * self.dim
        self.qkv = m.matrices.together([prefix + n for n in ("q_proj", "k_proj", "v_proj")], "qkv")
        # The release's names (transformers' forget_gate module holds f_a, f_b, A_log and dt_bias, and one conv1d the
        # three kernels: its conversion maps them back)
        self.low = m.matrices.together([prefix + "f_a_proj", prefix + "g_a_proj"], "kda_low")
        self.beta = m.matrices.load([prefix + "b_proj"], "kda_beta")
        self.forget_up = m.matrices.load([prefix + "f_b_proj"], "kda_up")
        self.gate_up = m.matrices.load([prefix + "g_b_proj"], "kda_up")
        self.out = m.matrices.load([prefix + "o_proj"], "linear_out")
        self.reads = [*self.qkv, *self.low, self.beta]
        kernels = []
        for part in ("q", "k", "v"):
            kernel = _tensor(m, f"{prefix}{part}_conv1d.weight").float()
            if kernel.numel() != width * self.kernel:
                raise ValueError(f"glm5next: {prefix}{part}_conv1d is {list(kernel.shape)}, {width} channels with a "
                                 f"kernel of {self.kernel} take {[width, 1, self.kernel]}")
            kernels.append(kernel.reshape(width, self.kernel))
        self.conv = m.torch.cat(kernels).contiguous()
        self.rate = _tensor(m, prefix + "A_log").float().exp().view(1, self.heads, 1)
        self.dt_bias = _tensor(m, prefix + "dt_bias").float()
        self.norm = _tensor(m, prefix + "o_norm.weight").float()
        bound = m.setting("linear_lower_bound")
        self.bound = None if bound is None else float(bound)

    def _product(self, h, found, ctx):
        return self.m.torch.cat([ctx.mm(h, w) for w in found], -1) if len(found) > 1 else ctx.mm(h, found[0])

    def decay(self, f):
        """The log decay a channel, FP32 [tokens][heads][width], of the forget projection's rows f."""
        torch = self.m.torch
        g = (f.float() + self.dt_bias).view(f.shape[0], self.heads, self.dim)
        if self.bound is not None:
            return self.bound * sigmoid(self.rate * g)
        return -self.rate * torch.where(g > 20.0, g, torch.log(1.0 + torch.exp(g)))

    def forward(self, h, ctx):
        torch, m, t = self.m.torch, self.m, h.shape[0]
        heads, dim = self.heads, self.dim
        qkv = self._product(h, self.qkv, ctx)
        low = self._product(h, self.low, ctx)
        decay = self.decay(ctx.mm(low[:, :dim].contiguous(), self.forget_up))
        gate = ctx.mm(low[:, dim:].contiguous(), self.gate_up)
        beta = sigmoid(ctx.mm(h, self.beta).float()).contiguous()
        states = m.pools["states"]
        mixed = m.recurrence.convolve(self.layer, qkv, self.conv, None, states, ctx.batch)
        q, k, v = (x.reshape(t, heads, dim) for x in torch.split(mixed, [heads * dim] * 3, dim=-1))
        out = m.recurrence.forward(self.layer, q, k, v, decay.contiguous(), beta, states, ctx.batch, m.geometry)
        gated = m.norms.gated_rms_norm(out.reshape(t, heads, dim), gate.reshape(t, heads, dim), self.norm, m.eps,
                                       activation="sigmoid", out_dtype=h.dtype, **ctx.quantize(self.out))
        return ctx.mm(gated.reshape(t, heads * dim), self.out)


# -- latent attention and its pooled indexer ---------------------------------------------------------------------------
class LatentIndexed(IndexedAttention):
    """Latent attention without positions over the pools an indexer picks (module docstring). The latent is the KV
    pool's one key and value head (the spec's kv_heads and head_dim name config keys that give 1 and kv_lora_rank); the
    indexer's pool of keys holds two halves a position, its index key (at a pool's last position, once the pool is
    complete, the pool's key) and its gate scores, and the selection reads the first half in place. Config keys
    index_n_heads, index_head_dim, index_topk, index_kpool, index_kpool_always_select_tail and indexer_types (every
    layer an indexer of its own: "full")."""

    @classmethod
    def _config(cls, model, spec):
        found = {"heads": int(model.setting("index_n_heads") or 0), "dim": int(model.setting("index_head_dim") or 0),
                 "budget": int(model.setting("index_topk") or 0), "block": int(model.setting("index_kpool") or 0),
                 "kv_heads": 1}
        if min(found.values()) < 1 or found["budget"] % found["block"]:
            raise ValueError(f"glm5next: the indexer takes index_n_heads, index_head_dim, index_topk and index_kpool, "
                             f"positive, the budget a multiple of the pool ({found})")
        if any(kind != "full" for kind in model.setting("indexer_types") or ()):
            raise ValueError(f"glm5next: indexer_types {model.setting('indexer_types')}: a layer that reuses another "
                             "layer's picks is not computed here")
        if found["block"] > 1 and model.setting("index_kpool_always_select_tail") is False:
            raise ValueError("glm5next: a token reads the positions after its pools up to its own (the indexer's "
                             "index_kpool_always_select_tail)")
        found["sparse"] = model.kv_tokens // found["block"] > found["budget"] // found["block"]
        return found

    @classmethod
    def pools(cls, model, spec, layers):
        found = cls._config(model, spec)
        if not found["sparse"] or spec.get("pool") == "mtp":   # the draft layer attends its whole pool
            return []
        return [{"key": "index", "kind": "keys", "layers": list(layers), "heads": 1, "dim": 2 * found["dim"]}]

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        torch = m.torch
        self.layer = layer
        mla = m.config.mla
        if mla is None or mla.qk_rope_head_dim or not (mla.qk_nope_head_dim and mla.v_head_dim and mla.q_lora_rank):
            raise ValueError("glm5next: latent attention without positions takes the config's kv_lora_rank, "
                             "qk_nope_head_dim, v_head_dim and q_lora_rank, and qk_rope_head_dim 0")
        self.heads, self.rank, self.plain, self.values = m.heads, mla.kv_lora_rank, mla.qk_nope_head_dim, mla.v_head_dim
        self.kv_heads, self.head_dim = m.kv_shape(layer, spec)
        if (self.kv_heads, self.head_dim) != (1, self.rank):
            raise ValueError(f"glm5next: the latent is one key and value head of {self.rank}; the layout's spec gives "
                             f"{self.kv_heads} of {self.head_dim} (its kv_heads and head_dim)")
        self.gate, self.window, self.sinks, self.pool = None, 0, None, spec.get("pool", "kv")
        self.scale = self.plain ** -0.5
        self.q_a = m.matrices.load([prefix + "q_a_proj"], "q_a")
        self.q_a_norm = _tensor(m, prefix + "q_a_layernorm.weight").float()
        self.q_b = m.matrices.load([prefix + "q_b_proj"], "q_b")
        self.kv_a = m.matrices.load([prefix + "kv_a_proj_with_mqa"], "kv_a")
        if m.matrices.rows(prefix + "kv_a_proj_with_mqa") != self.rank:
            raise ValueError(f"glm5next: {prefix}kv_a_proj_with_mqa has {m.matrices.rows(prefix + 'kv_a_proj_with_mqa')}"
                             f" rows, a latent of {self.rank} without a rotary key takes {self.rank}")
        self.kv_norm = _tensor(m, prefix + "kv_a_layernorm.weight").float()
        up = _tensor(m, prefix + "kv_b_proj.weight").float()
        if tuple(up.shape) != (self.heads * (self.plain + self.values), self.rank):
            raise ValueError(f"glm5next: {prefix}kv_b_proj is {list(up.shape)}, {self.heads} heads of {self.plain} + "
                             f"{self.values} over a latent of {self.rank} take "
                             f"{[self.heads * (self.plain + self.values), self.rank]}")
        up = up.view(self.heads, self.plain + self.values, self.rank)
        self.keys_up, self.values_up = up[:, :self.plain].contiguous(), up[:, self.plain:].contiguous()
        self.o, self.o_bias = m.matrices.load([prefix + "o_proj"], "o"), None
        self.reads = [self.q_a]
        if m.kv_scales:
            raise ValueError("glm5next: the latent's pages take no static scales (choose kv bf16 or fp8:row)")
        found = self._config(m, spec)
        # the draft layer (pool mtp) reads every position of its pool: its picks change drafts alone, which the target
        # verifies, and it keeps no index pool
        found["sparse"] = found["sparse"] and self.pool != "mtp"
        self.sparse, self.block, self.top = found["sparse"], found["block"], found["budget"] // found["block"]
        self.index_heads, self.index_dim = found["heads"], found["dim"]
        self.captures_prompts = True
        self.packs_rounds = not self.sparse
        if not self.sparse:
            return
        for slot, fact in (("attention", "attention:blocks"), ("kv_cache", "kv:keys")):
            if fact not in m.parts.facts(slot):
                raise ValueError(f"glm5next: layer {layer} attends the pools an indexer picks, and the {slot} plugin "
                                 f"does not provide {fact}")
        ip = prefix + "indexer."
        if m.matrices.rows(ip + "wq_b") != self.index_heads * self.index_dim:
            raise ValueError(f"glm5next: {ip}wq_b has {m.matrices.rows(ip + 'wq_b')} rows, {self.index_heads} heads of "
                             f"{self.index_dim} take {self.index_heads * self.index_dim}")
        self.index_q = m.matrices.load([ip + "wq_b"], "index_qk")
        self.index_k = m.matrices.load([ip + "wk"], "index_qk")
        self.index_w = m.matrices.load([ip + "weights_proj"], "index_qk")
        self.k_norm = (_tensor(m, ip + "k_norm.weight").float(), _tensor(m, ip + "k_norm.bias").float())
        self.pool_gate = _tensor(m, ip + "index_kpool_compress_gate").to(torch.bfloat16).contiguous()
        self.pool_ape = _tensor(m, ip + "index_kpool_compress_ape").float()
        if tuple(self.pool_ape.shape) != (self.block, self.index_dim):
            raise ValueError(f"glm5next: {ip}index_kpool_compress_ape is {list(self.pool_ape.shape)}, pools of "
                             f"{self.block} keys of {self.index_dim} take {[self.block, self.index_dim]}")
        self.index = "index"
        self.index_scale = self.index_dim ** -0.5
        self.head_factor = self.index_heads ** -0.5
        self.kernel = m.kernel("sparse-indexer") if self._kernel_shape() else None
        self._own_block = getattr(self.kernel, "own_block", None)
        self._block_plan = getattr(self.kernel, "block_plan", None)
        self._pooled_keys = None
        self._own_selects = tuple(getattr(self.kernel, "OWN_BLOCK", ()))
        long = dict(dtype=torch.int64, device=m.device)
        self._back = torch.arange(self.block - 1, 0, -1, **long)
        self._block_ends = torch.arange(m.kv_tokens // self.block, **long) * self.block + (self.block - 1)
        self.full_scores = self.kernel is None and m.rows_alone
        self.captures_prompts = self.kernel is not None

    # -- the rows -----------------------------------------------------------------------------------------------------
    def _each(self, equation, x, weights, ctx):
        """The per-head products of rows x ([tokens][heads][n]) with a matrix a head, in FP32 (_alone)."""
        torch = self.m.torch
        return _alone(self.m, ctx, lambda rows: torch.einsum(equation, rows, weights), x.float())

    def _rows(self, h, ctx):
        """(queries [tokens][heads][rank] absorbed into the latent space, the latent [tokens][1][rank], the queries'
        low-rank row q_resid, which the indexer reads too)."""
        m, t = self.m, h.shape[0]
        resid = m._norm(ctx.mm(h, self.q_a), self.q_a_norm)
        q = ctx.mm(resid, self.q_b).reshape(t, self.heads, self.plain)
        queries = self._each("thd,hdr->thr", q, self.keys_up, ctx).to(h.dtype).contiguous()
        latent = m._norm(ctx.mm(h, self.kv_a), self.kv_norm).reshape(t, 1, self.rank).contiguous()
        return queries, latent, resid

    def _index_rows(self, h, resid, ctx):
        """(index queries [tokens][heads][dim], the pool's rows [tokens][2 dim]: each token's index key, then its gate
        scores, head weights FP32 [tokens][heads] times 1 / sqrt(heads))."""
        torch, m, t = self.m.torch, self.m, h.shape[0]
        q = ctx.mm(resid, self.index_q).reshape(t, self.index_heads, self.index_dim)
        raw = ctx.mm(h, self.index_k)
        k = torch.nn.functional.layer_norm(raw.float(), (self.index_dim,), self.k_norm[0], self.k_norm[1],
                                           1e-6).to(h.dtype)
        gate = _alone(m, ctx, lambda x: torch.nn.functional.linear(x, self.pool_gate), h.to(torch.bfloat16))
        w = ctx.mm(h, self.index_w).float() * self.head_factor
        return q.contiguous(), torch.cat([k, gate.to(h.dtype)], dim=-1).contiguous(), w.contiguous()

    def _write_index(self, rows, ctx):
        """The step's rows at their positions, then at the last position of each pool its tokens complete the pool's
        key (sum_j softmax_j(gate_j + ape_j) key_j a channel, the earlier rows read back from the pool) beside that
        position's gate scores."""
        m, torch = self.m, self.m.torch
        pool, plan, size, dim = m.pools[self.index], self._plan(ctx), self.block, self.index_dim
        pool.write(self.layer, ctx.slots[self.index], rows.reshape(-1, 1, 2 * dim), None)
        n = plan.target.shape[0]
        if not n:
            return
        earlier, _ = pool.rows_at(self.layer, plan.previous, dtype=rows.dtype)
        own = rows if plan.at is None else rows.index_select(0, plan.at)
        group = torch.cat([earlier.reshape(n, size - 1, 2 * dim), own[:, None, :]], dim=1)
        keys, gates = group[..., :dim], group[..., dim:]
        weights = torch.softmax(gates.float() + self.pool_ape[None], dim=1).to(rows.dtype)
        pooled = (weights * keys).float().sum(dim=1).to(rows.dtype)
        key = torch.cat([pooled, own[:, dim:]], dim=-1)
        pool.write(self.layer, plan.target, key[:, None, :].contiguous(), None)

    def _store(self, pool):
        """The pool's index keys in place for the kernel: [rows][dim], each row the first half of the pool's."""
        return pool.layer_pages(self.layer)[0].view(-1, 2 * self.index_dim)[:, :self.index_dim]

    def _keys(self, pool, slots):
        keys, _ = pool.rows_at(self.layer, slots)
        return keys.reshape(*slots.shape, 2 * self.index_dim)[..., :self.index_dim]

    def _scores(self, q, keys, weights=None):
        """FP32 [tokens][blocks]: sum_h w_h relu(q_h . k) / sqrt(dim), a token at a time, its heads in order."""
        torch = self.m.torch
        tokens = q.shape[0]
        run = tokens // keys.shape[0] if keys.dim() == 3 else 0
        q, keys = q.float(), keys.float()
        out = []
        for t in range(tokens):
            found = torch.relu(q[t] @ (keys[t // run] if run else keys).transpose(0, 1))
            total = found[0] * weights[t, 0]
            for head in range(1, found.shape[0]):
                total = total + found[head] * weights[t, head]
            out.append(total * self.index_scale)
        return torch.stack(out)

    def _select(self, q, ctx, weights=None):
        """The block list of every token of the step ([tokens][top + 1] int32): IndexedAttention's selection with the
        tokens' head weights."""
        from crit_plugins.device import topk_blocks
        m, torch, size = self.m, self.m.torch, self.block
        pool, plan, p = m.pools[self.index], self._plan(ctx), ctx.positions
        store = self._store(pool) if self.kernel is not None else None
        if ctx.batch.round:
            if self.kernel is not None:
                scores = self.kernel.scores(q, store, weights, plan.ends, slots=plan.keys, past=False)
                return self._picked(self.kernel.topk(scores, plan.ends, self.top, **self._own("topk", p)), p, "topk")
            return topk_blocks(self._scores(q, self._keys(pool, plan.keys), weights), self.top, p, size)
        if ctx.batch.prompt:
            if self.kernel is None:
                raise RuntimeError("glm5next: a captured prompt chunk's pools are scored by crit's kernel "
                                   "sparse-indexer, which this indexer's shape or device does not take")
            picked = self.kernel.select(q, store, weights, plan.ends, self.top, slots=plan.keys,
                                        workspace=self._workspace(q.device, int(plan.keys.shape[0])),
                                        **self._own("select", p))
            return self._picked(picked, p, "select")
        found = []
        for first, end, done, slots in plan.rows:
            positions = p[first:end]
            if slots is None:   # no more pools than the budget: every complete one
                zeros = torch.zeros(end - first, max(done, 1), dtype=torch.float32, device=q.device)
                found.append(topk_blocks(zeros, self.top, positions, size))
            elif self.kernel is not None:
                ends = ((positions + 1) // size).to(torch.int32)
                picked = self.kernel.select(q[first:end].contiguous(), store, weights[first:end].contiguous(), ends,
                                            self.top, slots=slots,
                                            workspace=self._workspace(q.device, int(slots.shape[0])),
                                            **self._own("select", positions))
                found.append(self._picked(picked, positions, "select"))
            else:
                keys = self._keys(pool, slots)
                group = max(1, self.score_bytes // (12 * slots.shape[0]))
                for at in range(first, end, group):
                    stop = min(at + group, end)
                    found.append(topk_blocks(self._scores(q[at:stop], keys, weights[at:stop]), self.top, p[at:stop],
                                             size))
        return found[0] if len(found) == 1 else torch.cat(found)

    def exactness(self):
        """The lower of its per-head products' level (_alone) and its selection's (IndexedAttention)."""
        from crit_plugins.exactness import PHASES, rank
        own, picks = _levels(self.m), super().exactness()
        return {phase: (own[phase] if picks[phase] is None else min(own[phase], picks[phase], key=rank))
                for phase in PHASES}

    # -- the forward ----------------------------------------------------------------------------------------------------
    def write(self, h, ctx):
        queries, latent, resid = self._rows(h, ctx)
        self.m.pools[self.pool].write(self.layer, ctx.slots[self.pool], latent, latent)
        if self.sparse:
            self._write_index(self._index_rows(h, resid, ctx)[1], ctx)
        return queries, None

    def forward(self, h, ctx):
        m, t = self.m, h.shape[0]
        queries, latent, resid = self._rows(h, ctx)
        m.pools[self.pool].write(self.layer, ctx.slots[self.pool], latent, latent)
        extra = {}
        if self.sparse:
            index_q, rows, weights = self._index_rows(h, resid, ctx)
            self._write_index(rows, ctx)
            extra = {"blocks": self._select(index_q, ctx, weights), "block_size": self.block}
        if getattr(ctx, "parents", None) is not None:
            extra["parents"] = ctx.parents
        mixed = m.attention.forward(self.layer, queries, m.pools[self.pool], ctx.batch, scale=self.scale, **extra)
        out = self._each("thr,hvr->thv", mixed, self.values_up, ctx).to(h.dtype)
        return ctx.mm(out.reshape(t, self.heads * self.values), self.o)


BLOCKS = {"kimi-delta": KimiDelta, "glm5-latent-attention": LatentIndexed}
RESIDUALS = {HyperStreams.name: HyperStreams}
