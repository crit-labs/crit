"""NemoChonk's own pieces (Mistral's mistral_large5 text decoder, NemoChonk-Nano): a decoder whose layers are the
checkpoint's sublayers, each one block, joined by three wide residual streams.

    wide-streams          the residual: three streams, each a copy of the embedding row at the start; a block reads
                          sum_s sigmoid(read_logit_s) * stream_s (each factor rounded to the streams' dtype, the sum in
                          FP32 and rounded) and its RMSNorm, and writes stream_s * (1 - max_forget sigmoid(-retention_s))
                          + update * 2 sigmoid(write_s) to every stream (FP32, one rounding); the head reads the
                          wide_residual_readout's mix through the final norm. A mixer sublayer followed by a mixture of
                          experts also reads the MoE's shortcut row from the streams before it runs
                          (shortcut_moe_reader, shortcut_moe_pre_norm), which the MoE sublayer routes and runs its
                          experts on. The checkpoint keeps a mixer's MoE under the mixer's index: the layout's names
                          rules move the MoE's own tensors to the MoE sublayer, and this residual reads its ffn_norm
                          and ffn_connection where they lie (the sublayer before).
    gated-delta-product   Mistral's gated DeltaProduct (GDP) over the recurrence slot: q, k, v (num_householder keys
                          and values a head) through one causal depthwise convolution (SiLU) of their three kernels,
                          the decay -exp(A_log) softplus(w_decay + dt_bias) and betas sigmoid(w_beta); each token is
                          num_householder gated delta-rule updates (the decay on the first, the query read on the last)
                          through a recurrence plugin that counts them (householder-recurrence); the output gated before
                          its per-head RMSNorm, norm(o * silu(wo_gate)), then wo
    nemochonk-mqa         multi-query softmax attention without positions (16 query heads, one KV head of 256) over the
                          positions a token-level indexer picks: index queries wq_b(LayerNorm(h)) of 4 heads, index keys
                          LayerNorm(wk(h)), a token's score of a position sum_h w_h relu(q_h . k) with w =
                          weights_proj(h) / sqrt(dim * heads); the top index_topk positions up to its own (indexed
                          attention at blocks of one position: crit's kernel sparse-indexer)
    nemochonk-mlp         the dense FFN: w2(clamped_relu2(w1(h))), clamped_relu2(x) = relu(s tanh(x / s))^2 with s the
                          config's activation_tanh_clamp_scale; nothing on a sublayer that stores none
    nemochonk-moe         the latent shortcut MoE: FP32 router logits gate(shortcut), sigmoid scores, the top k by score
                          + router_biases, weights the scores renormalized times routed_scaling_factor (the router slot);
                          routed_expert_down_proj(shortcut) to the latent width, the experts slot's relu^2 experts,
                          routed_expert_norm, routed_expert_up_proj; plus the shared clamped relu^2 MLP of the
                          sublayer's normed row; the two summed in FP32 into the streams' write
    nemochonk-none        the block a sublayer kind has not (an MoE or dense sublayer's mixer); never run

The reference: Mistral's vLLM fork (vllm/models/mistral/mistral_large5/nvidia: model.py, gdp.py, sparse_mqa.py,
indexer.py, moe.py, mlp.py, wide_residual.py) and this engine's port of it to transformers (the checkpoint's
modeling_nemochonk.py)."""
import re

from ..core.template.blocks import _tensor
from ..core.template.residual import _vector
from ..core.attention.attention import Attention
from ..core.indexed_attention.indexed_attention import IndexedAttention
from ..core.moe.moe import MoE


# -- the residual ------------------------------------------------------------------------------------------------------
class _Read:
    """A read of the streams: factors sigmoid(read_logit) rounded to the streams' dtype ([streams] FP32), and the
    norm's weight after the mix (None: the raw mix)."""
    __slots__ = ("factors", "norm")

    def __init__(self, factors, norm):
        self.factors, self.norm = factors, norm


class WideStreams:
    """Three residual streams (module docstring). layer(p) keeps each sublayer's reads and writes: for a mixer
    sublayer its attention read and write and, where an MoE sublayer follows, nothing of the MoE's (the MoE sublayer
    keeps its shortcut read); for an MoE or dense sublayer its ffn read and write."""

    name = "wide-streams"

    def __init__(self, model, spec):
        self.m = model
        self.count = int(model.setting("num_residual_streams"))
        self.forget = float(model.setting("wide_residual_max_forget"))
        self.width = model.hidden
        self.kinds = list(model.setting("layers_block_type") or ())
        self.final = self.readout = None

    def anchor(self):
        return "attention_connection.reader.read_logit"

    def names(self, prefix):
        return [prefix + "norm.weight", prefix + "wide_residual_readout.read_logit"]

    ROLES = {"ffn.w1": "up", "ffn.w2": "down", "shared_experts.w1": "up",
             "shared_experts.w2": "down", "routed_expert_down_proj": "latent_in", "routed_expert_up_proj": "latent_out"}
    MIXER = {"linear_attention": {"wo": "linear_out", **dict.fromkeys(
        ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"), "gdp_in")}}

    def role(self, base):
        """The role the target's matrix `base` loads with, for the device plan; None where no block here names it."""
        found = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", base)
        if found is None:
            return None
        layer, part = int(found.group(1)), found.group(2)
        kind = self.m.kinds[layer] if layer < len(self.m.kinds) else None
        if part.startswith("attention."):
            return self.MIXER.get(kind, {}).get(part[len("attention."):])
        return next((role for end, role in self.ROLES.items() if part.endswith(end)), None)

    def _factors(self, logit):
        torch = self.m.torch
        return torch.sigmoid(logit.float()).to(torch.bfloat16).float()   # the streams are BF16 rows

    def load(self, prefix):
        self.final = _vector(self.m, prefix + "norm.weight")
        self.readout = _Read(self._factors(_vector(self.m, prefix + "wide_residual_readout.read_logit")), self.final)

    def _write(self, p):
        torch, m = self.m.torch, self.m
        write = 2 * torch.sigmoid(_vector(m, p + "writer.write_logit"))
        retention = 1 - self.forget * torch.sigmoid(-_vector(m, p + "writer.discount.retention_logit"))
        return write, retention

    def layer(self, p):
        """{"attention" | "ffn": (read, write), "shortcut": read}: what sublayer p reads and writes."""
        m = self.m
        found = re.search(r"layers\.(\d+)\.$", p)
        source = int(found.group(1))
        kind = self.kinds[source] if source < len(self.kinds) else None
        parts = {}
        if kind in ("moe", "mlp"):
            # an MoE's norm and connection lie under its mixer's index, the sublayer before
            at = p[:found.start(1)] + f"{source - 1}." if kind == "moe" else p
            parts["ffn"] = (_Read(self._factors(_vector(m, at + "ffn_connection.reader.read_logit")),
                                  _vector(m, at + "ffn_norm.weight")), self._write(at + "ffn_connection."))
            if kind == "moe":
                parts["shortcut"] = _Read(self._factors(_vector(m, p + "shortcut_moe_reader.read_logit")),
                                          _vector(m, p + "shortcut_moe_pre_norm.weight"))
        elif kind is not None:
            parts["attention"] = (_Read(self._factors(_vector(m, p + "attention_connection.reader.read_logit")),
                                        _vector(m, p + "attention_norm.weight")),
                                  self._write(p + "attention_connection."))
        return parts

    def carry(self, itemsize):
        """The state's bytes a token: the streams and the shortcut row an MoE sublayer reads."""
        return (self.count + 1) * self.m.hidden * itemsize

    def read(self, streams, read):
        """The read's row of the streams [tokens][streams][hidden]: the mix rounded to the streams' dtype, normed."""
        m = self.m
        t = streams.shape[0]
        mixed = m.norms.stream_sum(streams, read.factors[None, :].expand(t, self.count), out_dtype=streams.dtype)
        return mixed if read.norm is None else m._norm(mixed, read.norm)

    def write(self, streams, update, write):
        """stream_s * retention_s + update * write_s, in FP32, rounded to the streams' dtype once, in place."""
        factor, retention = (f[None, :].expand(streams.shape[0], self.count) for f in write)
        return self.m.norms.stream_add(streams, update, factor, keep=retention)

    def begin(self, layers, x, ctx):
        """(streams, shortcut): every stream the embedding row; no shortcut yet (ShortcutMoE.ahead's)."""
        return x[:, None, :].repeat(1, self.count, 1), None

    def advance(self, layers, i, state, ctx):
        streams, shortcut = state
        layer = layers[i]
        res = layer.res
        if "ffn" in res:
            read, write = res["ffn"]
            h = self.read(streams, read)
            if "shortcut" in res:
                if shortcut is None:
                    raise RuntimeError(f"nemochonk: MoE sublayer {i} runs without its shortcut row")
                ctx.residual = shortcut
            try:
                update = layer.ffn.forward(h, ctx)
            finally:
                ctx.residual = None
            return self.write(streams, update, write), None
        if "attention" not in res:
            return streams, shortcut
        following = layers[i + 1].res.get("shortcut") if i + 1 < len(layers) else None
        if following is not None:   # the MoE after this mixer routes the streams as they are before it
            shortcut = layers[i + 1].ffn.ahead(self.read(streams, following), ctx)
        read, write = res["attention"]
        update = layer.mixer.forward(self.read(streams, read), ctx)
        return self.write(streams, update, write), shortcut

    def end(self, layers, state, ctx):
        h = self.read(state[0], self.readout)
        return h, h

    def forward(self, layers, x, ctx):
        state = self.begin(layers, x, ctx)
        for i in range(len(layers)):
            state = self.advance(layers, i, state, ctx)
        return self.end(layers, state, ctx)

    # -- the draft layer (mtp.py MistralLarge5MTP): one stream. Its input is mtp_linear over [norm_e(the next token's
    #    embedding), norm_h(the target's final-normed row)]; its layer a pre-norm sparse MQA and the latent shortcut
    #    MoE, which routes on shortcut_moe_pre_norm of the layer's input row; mtp_norm of the residual plus the MoE's
    #    output is the head's input and the next depth's feature. Each sum is rounded to BF16 once (vLLM's fused
    #    add-norm) -------------------------------------------------------------------------------------------------------
    def draft_stored(self, p):
        return p is not None and p + "fc.weight" in self.m.ck

    def draft(self, p, encode):
        m, lp = self.m, p + "layers.0."
        return {"norm_e": _vector(m, p + "pre_fc_norm_embedding.weight"),
                "norm_h": _vector(m, p + "pre_fc_norm_hidden.weight"),
                "fc": m.matrices.load([p + "fc"], "mtp_fc", encode), "final": _vector(m, p + "norm.weight"),
                "pre": _vector(m, lp + "attention_norm.weight"), "post": _vector(m, lp + "ffn_norm.weight"),
                "shortcut": _vector(m, lp + "shortcut_moe_pre_norm.weight")}

    def draft_input(self, d, embedded, feature, ctx):
        m = self.m
        joined = m.torch.cat([m._norm(embedded, d["norm_e"]), m._norm(feature, d["norm_h"])], dim=-1)
        return ctx.mm(joined, d["fc"])

    def draft_keys(self, d, x, ctx):
        """The draft layer's mixer input of rows whose keys alone are written (prompt positions)."""
        return self.m._norm(x, d["pre"])

    def draft_forward(self, d, layer, x, ctx):
        """(out, feature): mtp_norm(x + attention + MoE), which the draft head reads and the next depth's input
        takes as its feature."""
        m = self.m
        shortcut = layer.ffn.ahead(m._norm(x, d["shortcut"]), ctx)
        h, x = m._norm(layer.mixer.forward(m._norm(x, d["pre"]), ctx), d["post"], residual=x)
        ctx.residual = shortcut
        try:
            update = layer.ffn.forward(h, ctx)
        finally:
            ctx.residual = None
        out, _ = m._norm(update.to(x.dtype), d["final"], residual=x)
        return out, out


# -- the gated DeltaProduct --------------------------------------------------------------------------------------------
class GatedDeltaProduct:
    """The GDP mixer (module docstring) over the recurrence slot's pool "states"."""

    pool = "states"
    keeps_kv = False

    @staticmethod
    def sizes(m):
        """(heads, key width, value width, updates a token, convolution kernel) from the config's linear_* keys."""
        return (int(m.setting("linear_num_key_heads")), int(m.setting("linear_key_head_dim")),
                int(m.setting("linear_value_head_dim")), int(m.setting("linear_num_householder") or 1),
                int(m.setting("linear_conv_kernel_dim") or 4))

    @classmethod
    def state_shape(cls, m):
        """(heads, keys, values, convolution channels, kernel, key heads): a head's state [key width][value width],
        the convolution over q|k|v (the keys and values of every update). The recurrence plugin learns the updates a
        token here, before its pools are made."""
        heads, dk, dv, n, kernel = cls.sizes(m)
        if int(m.setting("linear_num_value_heads") or heads) != heads:
            raise ValueError("nemochonk: the GDP's value heads are its key heads")
        counts = getattr(m.recurrence, "householder", None)
        if callable(counts):
            counts(n)
        elif n != 1:
            raise ValueError(f"nemochonk: a GDP token takes {n} delta-rule updates, which the recurrence plugin "
                             f"{type(m.parts['recurrence']).__name__} does not count (householder-recurrence does)")
        return heads, dk, dv, heads * dk + heads * n * (dk + dv), kernel, heads

    @staticmethod
    def geometry(m):
        _, dk, dv, _, _ = GatedDeltaProduct.sizes(m)
        return {"keys": dk, "values": dv, "epsilon": 1e-6, "query_scale": dk ** -0.5, "normalize_keys": True,
                "normalize_queries": True}

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        torch = m.torch
        self.layer = layer
        self.heads, self.dk, self.dv, self.n, self.kernel = self.sizes(m)
        if m.setting("linear_decay_lower_bound") is not None:
            raise ValueError("nemochonk: a GDP decay lower bound is not computed here")
        h, dk, dv, n = self.heads, self.dk, self.dv, self.n
        self.widths = [h * dk, h * n * dk, h * n * dv, h * dv, h, h * n]   # q, k, v, output gate, decay, betas
        names = [prefix + w for w in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")]
        rows = sum(m.matrices.rows(name) for name in names)
        if rows != sum(self.widths):
            raise ValueError(f"nemochonk: {prefix}'s projections have {rows} rows, the GDP takes {sum(self.widths)}")
        self.proj = m.matrices.load(names, "gdp_in")
        self.out = m.matrices.load([prefix + "wo"], "linear_out")
        self.conv = torch.cat([_tensor(m, prefix + f"{x}_conv1d.weight").float().reshape(w, -1)
                               for x, w in zip("qkv", self.widths[:3])]).contiguous()
        if self.conv.shape[1] != self.kernel:
            raise ValueError(f"nemochonk: {prefix}'s convolutions have {self.conv.shape[1]} taps, the config "
                             f"{self.kernel}")
        self.rate = _tensor(m, prefix + "decay.A_log").float().exp()
        self.dt_bias = _tensor(m, prefix + "decay.dt_bias").float()
        self.norm = _tensor(m, prefix + "o_norm.weight").float().view(h, dv).contiguous()

    def forward(self, h, ctx):
        torch, m, t = self.m.torch, self.m, h.shape[0]
        heads, dk, dv, n = self.heads, self.dk, self.dv, self.n
        projected = ctx.mm(h, self.proj)
        qd, kd, vd, gd, ad, bd = self.widths
        conv = qd + kd + vd
        gate = projected[:, conv:conv + gd]
        a = projected[:, conv + gd:conv + gd + ad]
        b = projected[:, conv + gd + ad:]
        states = m.pools["states"]
        mixed = m.recurrence.convolve(self.layer, projected[:, :conv], self.conv, None, states, ctx.batch)
        q, k, v = torch.split(mixed, [qd, kd, vd], dim=-1)
        decay = m.norms.softplus_decay(a, self.dt_bias, self.rate)
        beta = torch.sigmoid(b.float())
        # each token's n updates as n consecutive sub-tokens: k and v of update j, the decay on the first, the query
        # on the last (zero queries before it, whose outputs nothing reads)
        qs = q.new_zeros(t, n, heads, dk)
        qs[:, -1] = q.reshape(t, heads, dk)
        ks = k.reshape(t, heads, n, dk).transpose(1, 2)
        vs = v.reshape(t, heads, n, dv).transpose(1, 2)
        gs = decay.new_zeros(t, n, heads)
        gs[:, 0] = decay
        bs = beta.view(t, heads, n).transpose(1, 2)
        steps = t * n
        out = m.recurrence.forward(self.layer, qs.reshape(steps, heads, dk), ks.reshape(steps, heads, dk),
                                   vs.reshape(steps, heads, dv), gs.reshape(steps, heads),
                                   bs.reshape(steps, heads).contiguous(), states, ctx.batch, m.geometry)
        y = out.view(t, n, heads, dv)[:, -1].to(h.dtype)
        gated = y.float() * torch.nn.functional.silu(gate.float()).view(t, heads, dv)
        rows = m.norms.rms_norm(gated.contiguous(), self.norm, m.eps, out_dtype=h.dtype)
        return ctx.mm(rows.reshape(t, heads * dv), self.out)


# -- sparse multi-query attention ---------------------------------------------------------------------------------------
class SparseMQA(IndexedAttention):
    """Multi-query attention without positions over the positions a token-level indexer picks (module docstring): an
    indexed attention whose blocks are one position, the indexer NemoChonk's (LayerNorms, per-token head weights, no
    rotation). Config keys index_n_heads, index_head_dim, index_topk; index_topk_pattern F for every attention
    sublayer (an indexer of its own)."""

    @classmethod
    def _config(cls, model, spec):
        found = {"heads": int(model.setting("index_n_heads") or 0), "dim": int(model.setting("index_head_dim") or 0),
                 "budget": int(model.setting("index_topk") or 0), "block": 1, "kv_heads": 1}
        if min(found.values()) < 1:
            raise ValueError(f"nemochonk: the indexer takes index_n_heads, index_head_dim and index_topk ({found})")
        pattern = model.setting("index_topk_pattern") or []
        if any(entry != "F" for entry in pattern):
            raise ValueError(f"nemochonk: index_topk_pattern {pattern}: an attention sublayer that shares another's "
                             "picks is not computed here")
        found["sparse"] = model.kv_tokens > found["budget"]
        return found

    def __init__(self, model, layer, prefix, spec):
        Attention.__init__(self, model, layer, prefix, {**spec, "matrices": ["wq", "wk", "wv"], "output": "wo"})
        m = self.m
        torch = m.torch
        found = self._config(m, spec)
        self.sparse, self.block, self.top = found["sparse"], 1, found["budget"]
        self.index_heads, self.index_dim = found["heads"], found["dim"]
        self.captures_prompts = True
        self.packs_rounds = not self.sparse
        if not self.sparse:
            return
        for slot, fact in (("attention", "attention:blocks"), ("kv_cache", "kv:keys")):
            if fact not in m.parts.facts(slot):
                raise ValueError(f"nemochonk: layer {layer} attends the positions an indexer picks, and the {slot} "
                                 f"plugin does not provide {fact}")
        ip = prefix + "indexer."
        self.index_q = m.matrices.load([ip + "wq_b"], "index_qk")   # the role trunk_keep keeps as stored: picks
        self.index_k = m.matrices.load([ip + "wk"], "index_qk")
        self.index_w = m.matrices.load([ip + "weights_proj"], "index_qk")
        if m.matrices.rows(ip + "wq_b") != self.index_heads * self.index_dim:
            raise ValueError(f"nemochonk: {ip}wq_b has {m.matrices.rows(ip + 'wq_b')} rows, {self.index_heads} heads "
                             f"of {self.index_dim} take {self.index_heads * self.index_dim}")
        self.q_input_norm = (_tensor(m, ip + "q_input_norm.weight").float(),
                             _tensor(m, ip + "q_input_norm.bias").float())
        self.k_norm = (_tensor(m, ip + "k_norm.weight").float(), _tensor(m, ip + "k_norm.bias").float())
        self.index_eps = float(m.setting("indexer_norm_eps") or 1e-6)
        self.index = "index" if self.pool == "kv" else f"{self.pool}-index"
        # a score: sum_h w_h relu(q_h . k) / sqrt(dim * heads); the kernel's scale is 1 / sqrt(dim), the head weights
        # carry 1 / sqrt(heads)
        self.index_scale = self.index_dim ** -0.5
        self.head_factor = self.index_heads ** -0.5
        self.kernel = m.kernel("sparse-indexer") if self._kernel_shape() else None
        self._own_block = getattr(self.kernel, "own_block", None)
        self._block_plan = getattr(self.kernel, "block_plan", None)
        self._pooled_keys = None
        self._own_selects = tuple(getattr(self.kernel, "OWN_BLOCK", ()))
        long = dict(dtype=torch.int64, device=m.device)
        self._back = torch.arange(0, 0, -1, **long)
        self._block_ends = torch.arange(m.kv_tokens, **long)
        self.full_scores = self.kernel is None and m.rows_alone
        self.captures_prompts = self.kernel is not None

    def qkv_rows(self, h, ctx, positions=None):
        """The queries, the one key and value head: no rotation, no norms."""
        t = h.shape[0]
        qkv = ctx.mm(h, self.qkv)
        width, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        q = qkv[:, :width].reshape(t, self.heads, self.head_dim)
        k = qkv[:, width:width + kv].reshape(t, self.kv_heads, self.head_dim)
        v = qkv[:, width + kv:].reshape(t, self.kv_heads, self.head_dim)
        return q.contiguous(), k.contiguous(), v.contiguous(), None

    def _layer_norm(self, x, norm):
        torch = self.m.torch
        return torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), norm[0], norm[1], self.index_eps).to(x.dtype)

    def _index_rows(self, h, ctx):
        """(queries [tokens][heads][dim], keys [tokens][dim], head weights FP32 [tokens][heads] times
        1 / sqrt(heads))."""
        t = h.shape[0]
        q = ctx.mm(self._layer_norm(h, self.q_input_norm), self.index_q).reshape(t, self.index_heads, self.index_dim)
        k = self._layer_norm(ctx.mm(h, self.index_k), self.k_norm)
        w = ctx.mm(h, self.index_w).float() * self.head_factor
        return q.contiguous(), k.contiguous(), w.contiguous()

    def _write_index(self, keys, ctx):
        """Each token's index key at its position (a block of one position is its key)."""
        self.m.pools[self.index].write(self.layer, ctx.slots[self.index], keys.reshape(-1, 1, self.index_dim), None)

    def _scores(self, q, keys, weights=None):
        """FP32 [tokens][positions]: sum_h w_h relu(q_h . k) / sqrt(dim), a token at a time, its heads in order."""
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

    def _workspace(self, q):
        """The selection's FP32 scores buffer, score_bytes whatever the step: one size, so every chunk's buffer is the
        block the last one freed. A buffer sized to the chunk's keys (the kernel's own, group x keys) grows with the
        position, chunk after chunk of a long prompt, and each larger one is a new segment of the step pool: a 30k
        token score held 1.08 GB of segments for 147 MB of tensors."""
        return self.m.torch.empty(self.score_bytes // 4, dtype=self.m.torch.float32, device=q.device)

    def _select(self, q, ctx, weights=None):
        """The picked positions of every token ([tokens][top + 1] int32): IndexedAttention's selection with the
        tokens' head weights."""
        from crit_plugins.device import every_block, topk_blocks
        m, torch, size = self.m, self.m.torch, self.block
        pool, plan, p = m.pools[self.index], self._plan(ctx), ctx.positions
        store = pool.layer_pages(self.layer)[0].view(-1, self.index_dim) if self.kernel is not None else None
        if ctx.batch.round:
            if self.kernel is not None:
                scores = self.kernel.scores(q, store, weights, plan.ends, slots=plan.keys, past=False)
                return self._picked(self.kernel.topk(scores, plan.ends, self.top, **self._own("topk", p)), p, "topk")
            keys, _ = pool.rows_at(self.layer, plan.keys)
            return topk_blocks(self._scores(q, keys.view(*plan.keys.shape, self.index_dim), weights), self.top, p,
                               size)
        if ctx.batch.prompt:
            if self.kernel is None:
                raise RuntimeError("nemochonk: a captured prompt chunk's positions are scored by crit's kernel "
                                   "sparse-indexer, which this indexer's shape or device does not take")
            picked = self.kernel.select(q, store, weights, plan.ends, self.top, slots=plan.keys,
                                        workspace=self._workspace(q), **self._own("select", p))
            return self._picked(picked, p, "select")
        found = []
        for first, end, done, slots in plan.rows:
            positions = p[first:end]
            if slots is None:   # no more positions than the budget: every one
                found.append(every_block(positions, self.top, size))
            elif self.kernel is not None:
                ends = (positions + 1).to(torch.int32)
                picked = self.kernel.select(q[first:end].contiguous(), store, weights[first:end].contiguous(), ends,
                                            self.top, slots=slots, workspace=self._workspace(q),
                                            **self._own("select", positions))
                found.append(self._picked(picked, positions, "select"))
            else:
                keys, _ = pool.rows_at(self.layer, slots)
                keys = keys.view(slots.shape[0], self.index_dim)
                group = max(1, self.score_bytes // (12 * slots.shape[0]))
                for at in range(first, end, group):
                    stop = min(at + group, end)
                    found.append(topk_blocks(self._scores(q[at:stop], keys, weights[at:stop]), self.top, p[at:stop],
                                             size))
        return found[0] if len(found) == 1 else torch.cat(found)

    def write(self, h, ctx):
        q, gate = Attention.write(self, h, ctx)
        if self.sparse:
            self._write_index(self._index_rows(h, ctx)[1], ctx)
        return q, gate

    def forward(self, h, ctx):
        if not self.sparse:
            return Attention.forward(self, h, ctx)
        q, gate = Attention.write(self, h, ctx)
        queries, keys, weights = self._index_rows(h, ctx)
        self._write_index(keys, ctx)
        return self.attend(q, gate, self.m.pools[self.pool], ctx.batch, ctx, h.shape[0], h.dtype,
                           blocks=self._select(queries, ctx, weights), block_size=1)


# -- the FFNs -------------------------------------------------------------------------------------------------------------
class ClampedMLP:
    """A dense clamped relu^2 MLP (mlp.py ClampedReLU2FeedForward) under `ffn.ffn.` (the spec's `at`); none where the
    sublayer stores none."""

    def __init__(self, model, layer, prefix, spec, at=None):
        m = self.m = model
        self.layer = layer
        at = prefix + (spec.get("at", "ffn.ffn.") if at is None else at)
        self.up = self.down = None
        self.scale = float(m.setting("activation_tanh_clamp_scale"))
        if not m.matrices.has(at + "w1"):
            return
        self.up = m.matrices.load([at + "w1"], "up")
        self.down = m.matrices.load([at + "w2"], "down")

    def forward(self, h, ctx):
        if self.up is None:
            raise RuntimeError(f"nemochonk: sublayer {self.layer} has no dense FFN")
        return ctx.mm(self.m.norms.relu_square(ctx.mm(h, self.up), out_dtype=h.dtype, cap=self.scale), self.down)


class ShortcutMoE(MoE):
    """The latent shortcut MoE (module docstring): routes and routed experts from the shortcut the residual hands over
    (ctx.residual: what ahead() made of the shortcut row), the shared MLP from the sublayer's normed row; the update
    FP32.

    The shortcut row is there before the mixer in front of the sublayer runs, so a decode step routes it then (ahead)
    where the experts plugin takes a layer's routes early (experts:ahead): experts it has to bring to the device come
    over the link while the mixer and the shared MLP compute."""

    at_layer = True

    def __init__(self, model, layer, prefix, spec):
        super().__init__(model, layer, prefix, {**spec, "weights": "fp32"})
        m = self.m
        self.latent_in = m.matrices.load([prefix + "routed_expert_down_proj"], "latent_in")
        self.latent_out = m.matrices.load([prefix + "routed_expert_up_proj"], "latent_out")
        self.expert_norm = _tensor(m, prefix + "routed_expert_norm.weight").float()
        self.shared_mlp = ClampedMLP(m, layer, prefix, spec, at="shared_experts.")
        self.routes_ahead = "experts:ahead" in m.parts.facts("experts")

    def _load_experts(self, device):
        """Every routed expert's up and down matrices (relu^2: no gate) into the experts slot, as stored."""
        m = self.m
        for e in range(self.count):
            p = f"{self.prefix}{e}."
            fmt, up = m.matrices.stacked([p + "up_proj"], device)
            _, down = m.matrices.stacked([p + "down_proj"], device)
            if fmt == "bf16":
                m.experts.load(self.slot, e, up["weight"], down["weight"])
            else:
                m.experts.load(self.slot, e, up, down, fmt)

    def ahead(self, shortcut, ctx):
        """The shortcut as the residual hands it to forward(): the row, and in a decode step where the experts plugin
        takes routes early (row, ids, weights), the routes handed to it here. A prompt's state is rows alone, which a
        span run layer by layer keeps between its chunks."""
        if ctx.prompt or not self.routes_ahead:
            return shortcut
        ids, weights = self._route(shortcut, ctx)
        self.m.experts.route_ahead(self.slot, ids, rows=ctx.batch.rows_t if ctx.batch.round else None)
        return shortcut, ids, weights

    def _route(self, shortcut, ctx):
        return self.routes(ctx.mm(shortcut, self.router, out_dtype=self.m.torch.float32), shortcut.dtype)

    def forward(self, h, ctx):
        torch, m = self.m.torch, self.m
        if ctx.residual is None:
            raise RuntimeError("nemochonk: the shortcut MoE reads the shortcut row its residual hands over")
        routed_ahead = isinstance(ctx.residual, tuple)
        shortcut, ids, weights = ctx.residual if routed_ahead else (ctx.residual, None, None)
        shared = ctx.beside(self.shared_mlp.forward, h, ctx)
        if not routed_ahead:
            ids, weights = self._route(shortcut, ctx)
        latent = ctx.mm(shortcut, self.latent_in)
        routed = self.routed(latent, ids, weights, ctx)
        routed = m.norms.rms_norm(routed.to(h.dtype), self.expert_norm, m.eps)
        routed = ctx.mm(routed, self.latent_out)
        return m.norms.gated_add(routed, shared, out_dtype=torch.float32)


class Nothing:
    """A block the sublayer kind has not; the residual never runs it."""

    pool = None
    keeps_kv = False

    def __init__(self, model, layer, prefix, spec):
        self.layer = layer

    def forward(self, h, ctx):
        raise RuntimeError(f"nemochonk: sublayer {self.layer} has no such block")


BLOCKS = {"gated-delta-product": GatedDeltaProduct, "nemochonk-mqa": SparseMQA, "nemochonk-mlp": ClampedMLP,
          "nemochonk-moe": ShortcutMoE, "nemochonk-none": Nothing}
RESIDUALS = {WideStreams.name: WideStreams}
