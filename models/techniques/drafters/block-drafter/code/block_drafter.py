"""A block drafter stored beside the model (the layout's draft {block: block-drafter, prefix, config, keys}): a few
bidirectional decoder layers that fill a whole block of drafts in one pass from the target's own hidden rows, and a
small recurrent head that orders the block's drafts token by token.

The drafter's config is the model config's entry the layout's draft `config` names, its keys read as `keys` maps them
(the drafter's name -> the config's; a key not mapped is read under its own name): hidden_size, num_hidden_layers,
num_attention_heads, num_key_value_heads, head_dim, intermediate_size, rms_norm_eps, rope_theta (a decoder's standard
keys), block_size, head_rank (the recurrent head's state width), tap_layers, local_layers and sliding_window. Its
tensors under the prefix are read under the names below; a checkpoint that spells them otherwise gets rules in its
layout's `names`. Its arithmetic, with `taps` the target's rows it reads (tap_layers: the running row on entry to
those layer applications, counted over every pass of a looped span, then the final-normed row):

    mix_i(t)     = rms(sum_j softmax(tap_weights)[i][j] * t_j) * tap_norm_i     a layer's (or the head's) view of taps t
    context      every committed position p of the sequence: per layer, k = rope(rms_head(context_k_proj(mix_i(t_p)))),
                 v = context_v_proj(mix_i(t_p)), kept in the drafter's own cache
    block        positions P .. P + B - 1 (P: the pending token's position): row 0 the pending token's embedding
                 (normed, by the residual's embedding norm where it has one), rows 1 .. B - 1 mask_embedding; each
                 layer a pre-norm decoder layer (q/k normed per head, RoPE, attention over the cache's positions and
                 the whole block, no causal mask inside it; local layers see the last sliding_window positions before
                 P), a dense SwiGLU, the final norm
    head         f = mix_last(t_{P-1}); per draft d (rows 1 .. B - 1, in order), with state s (zeros) and the token
                 before it (the pending token, then each draft), under recurrent_head.:
                     [gate | cand | out] = recurrent_proj([s, token_embedding[prev], hidden_d, f])
                     s = sigmoid(gate) * s + (1 - sigmoid(gate)) * tanh(cand)
                     logits = cap * tanh((head(hidden_d) + head(out_proj(tanh(out)))) / cap)
                 head(out_proj(.)) folded once at load into a [vocabulary][head_rank] matrix and its bias.

The drafter only proposes: the target verifies every draft, so its precision (BF16 weights, FP32 sums) changes which
drafts are kept, never what a request emits.

A model technique: the model plugin (models/core/model-template) mounts this code beside its own and finds the draft
block block-drafter in DRAFTERS (BlockDrafter: what the core asks a drafter technique). It reads the target's tapped
rows, which the models core keeps for any residual that gives its running row (residual.py: row(state)).

As the model's device draft head (draft:head-device) in Core's captured rounds: keep_features stores each verify
column's taps, catch_up writes the cache rows of the positions the round committed, logits(depth) runs the block pass
at depth 0 and one head step per depth. Each round slot keeps a full layer's rows of every position and a local
layer's of only the positions its block pass reads (its window and the block: a ring of R = window + block positions,
each written at p % R and p % R + R so any window reads as one span); a prompt's rows are written as its chunks run
(prompt), into the session, and copied into the slot it decodes in (seed_session)."""
import json
from collections.abc import Mapping

from ..template import draft_cache
from ..template.draft_cache import FeatureCache, columns, ring, spots, span   # noqa: F401 - the ring's helpers

# The tensors of the drafter under its prefix (its config names the shapes): each layer's, and the recurrent head's.
LAYER = ("tap_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight",
         "mlp.up_proj.weight", "mlp.down_proj.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
         "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.context_k_proj.weight",
         "self_attn.context_v_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
         "self_attn.context_k_norm.weight")
HEAD = ("tap_norm.weight", "token_embedding.weight", "recurrent_proj.weight", "recurrent_proj.bias", "out_proj.weight",
        "out_proj.bias")
# The drafter's config keys: a decoder's standard ones, and its own.
KEYS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
        "intermediate_size", "rms_norm_eps", "rope_theta", "block_size", "head_rank", "tap_layers", "local_layers",
        "sliding_window")


def stored(ck, prefix):
    """Whether the checkpoint stores a block drafter under `prefix`."""
    return f"{prefix}tap_weights" in ck and f"{prefix}recurrent_head.recurrent_proj.weight" in ck and \
        f"{prefix}layers.0.self_attn.context_k_proj.weight" in ck


def config_of(model, spec):
    """The drafter's config under its own keys (KEYS): the model config's entry the layout's draft `config` names,
    read through the draft's `keys` ({drafter's key: the config's})."""
    key = spec.get("config")
    if not key:
        raise ValueError("model-template: a block drafter's layout entry names the model config's key that holds the "
                         "drafter's config (draft.config)")
    found = model.setting(key)   # the text section's, else the root's
    if isinstance(found, str):
        found = json.loads(found)
    if isinstance(found, Mapping):
        found = dict(found)
    names = dict(spec.get("keys") or {})
    unknown = sorted(set(names) - set(KEYS))
    if unknown:
        raise ValueError(f"model-template: a block drafter's draft.keys maps {', '.join(unknown)}, which it does not "
                         f"read ({', '.join(KEYS)})")
    if not isinstance(found, dict):
        raise ValueError(f"model-template: the block drafter's config is the model config's {key}, which it lacks")
    cfg = {name: found.get(names.get(name, name)) for name in KEYS}
    missing = [name for name in ("block_size", "head_rank", "tap_layers", "hidden_size", "num_hidden_layers")
               if cfg[name] is None]
    if missing:
        raise ValueError(f"model-template: the block drafter's config ({key}) gives no "
                         f"{', '.join(names.get(n, n) for n in missing)}")
    return cfg


def taps_of(cfg, applications):
    """The layer applications whose entry row the drafter reads (tap_layers below `applications`), the last id the
    final-normed row (== applications)."""
    ids = [int(i) for i in cfg.get("tap_layers") or ()]
    if not ids or ids[-1] != applications or any(not 0 <= i < applications for i in ids[:-1]):
        raise ValueError(f"model-template: a block drafter's tap_layers {ids} are layer applications below "
                         f"{applications}, then {applications} (the final-normed row)")
    return tuple(ids[:-1])


def nbytes(ck, prefix, vocabulary, rank):
    """The device bytes of the drafter's weights and the folded head (BF16 [vocabulary][rank] and FP32 bias)."""
    return int(sum(ck.nbytes(n) for n in ck.names() if n.startswith(prefix)) + vocabulary * (2 * rank + 4))


def rings(cfg, tokens):
    """Per layer, the ring a local layer keeps (R = sliding window + block: the positions a block pass reads) where
    its doubled ring is smaller than `tokens` positions, else 0 (the layer keeps every position)."""
    window, local = int(cfg.get("sliding_window") or 0), set(int(i) for i in cfg.get("local_layers") or ())
    return [ring(window, cfg["block_size"], tokens) if i in local else 0 for i in range(int(cfg["num_hidden_layers"]))]


def cache_bytes(cfg, rows, tokens):
    """The drafter's cache: every layer's keys and values, a round slot's columns each (rings), BF16."""
    return draft_cache.cache_bytes(rings(cfg, tokens), rows, tokens, cfg["num_key_value_heads"], cfg["head_dim"])


class BlockHead(FeatureCache):
    """The block drafter as the model's draft head over round slots 0 .. rows - 1, at up to `widest` drafts a round
    (at most block_size - 1)."""

    def __init__(self, model, prefix, cfg, taps, rows, widest, tokens, head_matrix):
        torch = self.torch = model.torch
        self.m, self.rows, self.widest, self.cols = model, rows, widest, widest + 1
        self.cfg = cfg
        self.block, self.rank = int(cfg["block_size"]), int(cfg["head_rank"])
        if widest > self.block - 1:
            raise ValueError(f"model-template: the block drafter drafts {self.block - 1} a pass, not {widest}")
        self.layers, self.heads = int(cfg["num_hidden_layers"]), int(cfg["num_attention_heads"])
        self.kv_heads, self.head_dim = int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
        self.hidden, self.eps, self.theta = int(cfg["hidden_size"]), float(cfg["rms_norm_eps"]), float(cfg["rope_theta"])
        self.local = set(int(i) for i in cfg.get("local_layers") or ())
        self.window = int(cfg.get("sliding_window") or 0)
        self.taps = tuple(taps)
        self.width = (len(self.taps) + 1) * model.hidden   # the target's feature: its taps, then its final row
        self.tokens = tokens                                 # cache positions a slot
        dev, bf16 = model.device, torch.bfloat16
        ck = model.ck

        def get(name, dtype=bf16):
            return ck.get(prefix + name, dev).to(dtype).contiguous()

        self.w = [{n: get(f"layers.{i}.{n}", torch.float32 if "norm" in n else bf16) for n in LAYER}
                  for i in range(self.layers)]
        for w in self.w:   # k|v context projections as one product
            w["ctx"] = torch.cat([w.pop("self_attn.context_k_proj.weight"), w.pop("self_attn.context_v_proj.weight")])
            w["qkv"] = torch.cat([w.pop("self_attn.q_proj.weight"), w.pop("self_attn.k_proj.weight"),
                                  w.pop("self_attn.v_proj.weight")])
            w["gate_up"] = torch.cat([w.pop("mlp.gate_proj.weight"), w.pop("mlp.up_proj.weight")])
        self.h = {n: get(f"recurrent_head.{n}", torch.float32 if n != "token_embedding.weight" else bf16) for n in HEAD}
        self.alpha = torch.softmax(get("tap_weights", torch.float32), dim=-1).to(bf16)   # [layers + 1][taps + 1]
        self.layer_alpha = self.alpha[:-1].contiguous()                              # the layers' rows
        self.mask = get("mask_embedding", torch.float32)
        self.norm = get("norm.weight", torch.float32)
        rnn = self.h.pop("recurrent_proj.weight")
        self.rnn_state = rnn[:, :2 * self.rank].contiguous()      # over [state, token_embedding[prev]]
        self.rnn_rows = rnn[:, 2 * self.rank:].to(bf16).contiguous()   # over [hidden, f]
        # The head's own term folded through the target's head: head(out_proj(x)) = fold x + fold_bias.
        head = head_matrix(ck)                                     # [vocabulary][hidden] as stored (BF16)
        self.vocabulary = head.shape[0]
        out_w, out_b = self.h.pop("out_proj.weight"), self.h.pop("out_proj.bias")
        fold, fold_b = [], []
        for first in range(0, head.shape[0], 16384):
            part = head[first:first + 16384].to(dev).float()
            fold.append((part @ out_w).to(bf16))
            fold_b.append(part @ out_b)
        self.fold, self.fold_b = torch.cat(fold).contiguous(), torch.cat(fold_b).contiguous()
        del head
        # The matrices through the model's projections slot, draft-only (re-encoded where option mtp_encode asks:
        # the target verifies every draft), so their rows run on the slot's decode kernels.
        encode = None if model.options["mtp_encode"] == "bf16" else model.options["mtp_encode"]

        def held(t):
            return model.proj.load({"weight": t.contiguous()}, "bf16", role="draft", encode=encode)

        for w in self.w:
            for n in ("ctx", "qkv", "self_attn.o_proj.weight", "gate_up", "mlp.down_proj.weight"):
                w[n] = held(w[n])
        self.rnn_rows, self.fold = held(self.rnn_rows), held(self.fold)
        self.embed_norm = getattr(model.residual, "embed_norm", None)   # the residual's embedding norm, if any
        inv = self.theta ** (-torch.arange(0, self.head_dim, 2, device=dev, dtype=torch.float64) / self.head_dim)
        self.inv_freq = inv.float()
        # Device state, allocated once (captured rounds read and write it in place): the feature rows and the cache.
        FeatureCache.__init__(self, torch, dev, rows, self.cols, self.width, self.kv_heads, self.head_dim,
                              rings(cfg, tokens), tokens)
        self.base = torch.zeros(rows, self.block - 1, self.vocabulary, dtype=torch.float32, device=dev)
        self.context = torch.zeros(rows, self.block - 1, 3 * self.rank, dtype=torch.float32, device=dev)
        # The recurrent state before each draft, the first's zeros: a step reads one and writes the next
        self.states = torch.zeros(rows, self.block, self.rank, dtype=torch.float32, device=dev)
        self.offsets = torch.arange(self.block, device=dev)
        self.cap = float(model.softcap or 0.0)
        self.query_rows = max(16, 1 << (self.heads // self.kv_heads * self.block - 1).bit_length())
        self.ops = model.kernel("row-ops")   # crit's span attention on CUDA, None for torch's

    # -- arithmetic ----------------------------------------------------------------------------------------------------
    def _mm(self, x, matrix, prompt=False):
        """x [n][in] times a held matrix: FP32 [n][out] (draft_cache.matmul: a prompt chunk's rows one prompt call, a
        round's draft rows in decode calls)."""
        return draft_cache.matmul(self.m, x, matrix, prompt)

    def _rms(self, x, weight=None, out_dtype=None):
        """x's rows normed (times weight), FP32 or out_dtype: one call of the norms slot."""
        return self.m.norms.rms_norm(x, weight, self.eps, out_dtype=out_dtype or self.torch.float32)

    def _turned(self, x, weight, positions):
        """x [n][heads][dim] normed per head and turned to positions [n] (the halves rotated), BF16: one call."""
        return self.m.norms.rms_norm_rope(x, weight, self.eps, positions, self.inv_freq, style="half",
                                          out_dtype=self.torch.bfloat16)

    def _mix(self, taps, row, weight):
        """taps [n][taps + 1][hidden] -> [n][hidden] BF16: a layer's (row) weighted, normed view of them."""
        return self._rms(self.torch.matmul(self.alpha[row][None], taps.reshape(taps.shape[0], -1, self.hidden))[:, 0],
                         weight, self.torch.bfloat16)

    def _mixes(self, taps):
        """taps [n][width] -> [n][layers][hidden] BF16: every layer's weighted sum of the taps in one product (no FP32
        copy of the taps: a prompt chunk's taps are its widest tensor)."""
        return self.torch.matmul(self.layer_alpha, taps.reshape(taps.shape[0], -1, self.hidden))

    def cache_rows(self, taps, positions, prompt=False, tokens=None):
        """The cache rows of taps [n][width] at positions [n]: per layer (k [n][kv][dim] roped and normed, v); prompt:
        a prompt chunk's (_mm)."""
        found = []
        mixed = self._mixes(taps)
        for i, w in enumerate(self.w):
            c = self._rms(mixed[:, i], w["tap_norm.weight"], self.torch.bfloat16)
            kv = self._mm(c, w["ctx"], prompt).view(-1, 2, self.kv_heads, self.head_dim)
            found.append((self._turned(kv[:, 0], w["self_attn.context_k_norm.weight"], positions),
                          kv[:, 1].to(self.torch.bfloat16)))
        return found

    def _attend(self, i, q, frontier, rows):
        """q [rows][block][heads][dim] over slot r's cache positions up to frontier + block - 1 (local layers: the
        window before frontier on), every block row seeing the whole block."""
        torch = self.torch
        g = self.heads // self.kv_heads
        q = q.view(rows, self.block, self.kv_heads, g, self.head_dim).permute(0, 2, 3, 1, 4).reshape(
            rows, self.kv_heads, g * self.block, self.head_dim)
        last = frontier + self.block - 1
        first = (last - (self.window + self.block) + 1).clamp(min=0) if i in self.local and self.window \
            else torch.zeros_like(last)
        first, last = span(self.rings[i], first, last)
        if self.ops is not None:   # row-ops' span_attention: a power of two of queries, at least 16, a KV head
            wide = self.query_rows
            if wide > g * self.block:
                q = torch.nn.functional.pad(q, (0, 0, 0, wide - g * self.block))
            out = self.ops.span_attention(q, self.k[i][:rows], self.v[i][:rows], first, last)[:, :, :g * self.block]
        else:
            at = torch.arange(self.k[i].shape[2], device=q.device)[None, :]
            mask = ((at >= first[:, None]) & (at <= last[:, None]))[:, None, None, :]
            out = torch.nn.functional.scaled_dot_product_attention(q.to(torch.bfloat16), self.k[i][:rows],
                                                                   self.v[i][:rows], attn_mask=mask)
        return out.reshape(rows, self.kv_heads, g, self.block, self.head_dim).permute(0, 3, 1, 2, 4).reshape(
            rows * self.block, self.heads * self.head_dim)

    def _block(self, anchors, frontier, rows):
        """The block pass: [rows][block - 1][hidden] FP32 hidden rows of the drafts."""
        bf16 = self.torch.bfloat16
        x = self.mask.expand(rows, self.block, self.hidden).clone()
        x[:, 0] = self._rms(self.m.embed.lookup(anchors), self.embed_norm)
        x = x.reshape(rows * self.block, self.hidden)
        positions = (frontier[:, None] + self.offsets).reshape(-1)
        slots = self.slots[:rows, None].expand(rows, self.block).reshape(-1)
        qd, kd = self.heads * self.head_dim, self.kv_heads * self.head_dim
        for i, w in enumerate(self.w):
            h = self._rms(x, w["input_layernorm.weight"], bf16)
            qkv = self._mm(h, w["qkv"])
            q = self._turned(qkv[:, :qd].view(-1, self.heads, self.head_dim), w["self_attn.q_norm.weight"], positions)
            k = self._turned(qkv[:, qd:qd + kd].view(-1, self.kv_heads, self.head_dim), w["self_attn.k_norm.weight"],
                             positions)
            self.put(i, slots, positions, k,   # the block's own rows, rewritten at the catch-up
                      qkv[:, qd + kd:].view(-1, self.kv_heads, self.head_dim).to(bf16))
            a = self._attend(i, q.view(rows, self.block, self.heads, self.head_dim), frontier, rows)
            x = x + self._mm(a, w["self_attn.o_proj.weight"])
            h = self._rms(x, w["post_attention_layernorm.weight"], bf16)
            gated = self.m.norms.silu_mul(self._mm(h, w["gate_up"]), layout="halves", out_dtype=bf16)
            x = x + self._mm(gated, w["mlp.down_proj.weight"])
        return self._rms(x, self.norm).view(rows, self.block, self.hidden)[:, 1:]

    # -- the draft head (draft:head-device) ------------------------------------------------------------------------------
    def logits(self, depth, tokens, view, parents=None):
        torch = self.torch
        rows = view.rows
        if depth == 0:
            frontier = view.frontier[:rows]
            hidden = self._block(tokens[:rows], frontier, rows)                     # [rows][block - 1][hidden]
            last = (view.catch_up_count[:rows] - 1).clamp(min=0)[:, None, None]
            taps = self.features[:rows].gather(1, last.expand(rows, 1, self.width)).squeeze(1)
            f = self._mix(taps, self.layers, self.h["tap_norm.weight"])                # [rows][hidden]
            flat = hidden.reshape(-1, self.hidden).to(torch.bfloat16)
            self.base[:rows] = self.m.raw_logits(flat).view(rows, self.block - 1, -1)
            joined = torch.cat([flat, f[:, None].expand(rows, self.block - 1, self.hidden).reshape(-1, self.hidden)],
                               dim=-1)
            self.context[:rows] = (self._mm(joined, self.rnn_rows) + self.h["recurrent_proj.bias"]).view(
                rows, self.block - 1, -1)
        latent = self._step(self.context[:rows, depth], self.states[:rows, depth], tokens[:rows],
                            self.states[:rows, depth + 1])
        return self._capped(self.base[:rows, depth], self._mm(latent, self.fold))

    def _step(self, context, state, tokens, after):
        """One step of the recurrent head over the tokens before the drafts [rows]: the state after it written to
        `after`; the row its own logits read, BF16 [rows][head_rank]."""
        torch, r, table = self.torch, self.rank, self.h["token_embedding.weight"]
        if self.ops is not None:
            return self.ops.gated_step(context, state, table, tokens, self.rnn_state, state_out=after)[1]
        raw = context + torch.cat([state, table[tokens].float()], dim=-1) @ self.rnn_state.T
        g = torch.sigmoid(raw[:, :r])
        after.copy_(g * state + (1.0 - g) * torch.tanh(raw[:, r:2 * r]))
        return torch.tanh(raw[:, 2 * r:]).to(torch.bfloat16)

    def _capped(self, base, own):
        """The drafts' logits: the target head's of their hidden rows, the recurrent head's own and its bias, capped."""
        if self.ops is not None:
            return self.ops.capped_add(base, own, self.fold_b, self.cap)
        logits = base + own + self.fold_b
        return self.torch.tanh(logits / self.cap) * self.cap if self.cap else logits

    def commit_round(self, view):
        """Nothing beyond the next catch-up: it rewrites the positions the block pass wrote that were committed."""


class BlockDrafter:
    """The draft block block-drafter as the model core asks a drafter technique (DRAFTERS): whether a checkpoint stores
    it, the layer applications whose entry rows it reads, its device bytes, and its draft head (BlockHead), made at
    load while the checkpoint is open."""
    name = "checkpoint block drafter"   # the facts' drafter_kind

    @staticmethod
    def stored(ck, prefix):
        return stored(ck, prefix)

    def __init__(self, model, prefix, spec):
        if not callable(getattr(model.residual, "row", None)):
            raise ValueError(f"model-template: a block drafter reads the target's rows on entry to its tap layers, "
                             f"and the {model.residual.name} residual keeps no single row (residual.py: row)")
        self.m, self.prefix, self.cfg = model, prefix, config_of(model, spec)
        self.spare = int(self.cfg["block_size"])   # cache positions a block pass writes from the pending token on
        self.drafts_per_pass = int(self.cfg["block_size"]) - 1

    def taps(self, applications):
        return taps_of(self.cfg, applications)

    def weight_bytes(self, ck, vocabulary):
        return nbytes(ck, self.prefix, vocabulary, int(self.cfg["head_rank"]))

    def device_bytes(self, ck, vocabulary, rows, tokens):
        """Its weights, the folded head and every round slot's cache of `tokens` positions."""
        return self.weight_bytes(ck, vocabulary) + cache_bytes(self.cfg, rows, tokens)

    def head(self, taps, rows, widest, tokens, head_matrix):
        return BlockHead(self.m, self.prefix, self.cfg, taps, rows, widest, tokens, head_matrix)


DRAFTERS = {"block-drafter": BlockDrafter}
