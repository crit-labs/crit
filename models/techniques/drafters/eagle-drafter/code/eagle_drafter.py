"""The published EAGLE-3 drafter (a drafter folder whose config Core's reader describes as format eagle3:
crit_core.model.drafters.read_drafter, the speculators format or an Eagle3 architecture) as the model's device draft
head: one decoder layer over the target's fused taps and its own embedding of the next token, drafting one token a
step over a draft vocabulary that its d2t table maps to the target's. Any model plugin drafts from one through the
folder its option draft_folder names (models/core/model-template/code/companion.py: published).

Its arithmetic, as the EAGLE authors' reference implementation (SafeAILab's EAGLE, eagle/model/cnets.py: Model) and
the speculators format's (Eagle3Speculator) run it, with the layer's config the speculators config's
transformer_layer_config, else the config itself:

    input     position p: the target's taps at p (Core's taps, in the config's order), fused h = fc([taps_p]), and
              e = embed_tokens(the token at p + 1)
    layer     with norm_before_residual (the config's, default false): h = hidden_norm(h), the residual h; else the
              residual h and h = hidden_norm(h); x = [input_layernorm(e), h] (twice the width); attention of
              q = rope(q_proj(x)) over the drafter's own cache of k = rope(k_proj(x)), v = v_proj(x) at the positions up
              to p (causal); h = residual + o_proj(.); h += down(silu(gate(n)) * up(n)), n = post_attention_layernorm(h)
    logits    lm_head(norm(h)) over the draft vocabulary (target id = draft id + d2t[draft id])
    chain     the draft after a step's is the step at the next position fed the step's own h (no fc) and the drafted
              token's embedding

The drafter's cache at position p holds the layer's k and v of (taps_p, the token at p + 1), which depend on that pair
alone, so the prompt's chunks and each round's catch-up write them without attention; the round's first step reads
the last committed position, its own output the chain's start.

step() and logits_of() are that arithmetic over the operations they are handed (Ops): the device head's (the
projections slot's held matrices, its cache attention) and the host reference's in the technique's tests, so both run
the same code. The drafter only proposes: the target verifies every draft, so its precision (its matrices through the
projections slot's draft encoding, mtp_encode) changes which drafts are kept, never what a request emits."""
import weakref

from ..template.companion import entry_taps
from ..template.draft_cache import FeatureCache, cache_bytes, matmul, ring, rope_of, rotate, span

# The layer's tensors and the drafter's own, under the speculators format's names (a layout's `companions` names map
# another spelling, the EAGLE repository's `midlayer.` among them, onto them).
LAYER = ("hidden_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
         "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
         "mlp.up_proj.weight", "mlp.down_proj.weight")
TOP = ("fc.weight", "embed_tokens.weight", "norm.weight", "lm_head.weight")
MATRICES = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "fc.weight", "lm_head.weight")


def layer_config(config):
    """The decoder layer's config: the speculators format's transformer_layer_config, else the config itself."""
    return config.get("transformer_layer_config") or config


def settings(config):
    """The drafter's shape and flags as its references read them."""
    layer = layer_config(config)
    heads = int(layer["num_attention_heads"])
    hidden = int(layer["hidden_size"])
    return {"hidden": hidden, "heads": heads, "kv_heads": int(layer.get("num_key_value_heads") or heads),
            "head_dim": int(layer.get("head_dim") or hidden // heads), "eps": float(layer.get("rms_norm_eps") or 1e-6),
            "layers": int(layer.get("num_hidden_layers") or 1),
            "norm_before_residual": bool(config.get("norm_before_residual", False)),
            "bias": bool(layer.get("attention_bias")) or bool(layer.get("mlp_bias")),
            "act": layer.get("hidden_act") or "silu", "window": 0}


def weights(ck, load):
    """({name: tensor} of the layer, {top name: tensor}) read from `ck` (the companion's checkpoint) through
    load(name, tensor); d2t where the checkpoint stores one."""
    w = {name: load(name, ck.get(f"layers.0.{name}", "cpu")) for name in LAYER}
    top = {name: load(name, ck.get(name, "cpu")) for name in TOP}
    top["d2t"] = ck.get("d2t", "cpu") if "d2t" in ck else None
    return w, top


def arrange(w, top, stack, order):
    """The matrices as the arithmetic reads them: qkv (q, k, v stacked), o, gate_up, down; fc's inputs in the order of
    the target's feature (`order`: for each tap the feature keeps, in its order, its place among the drafter's)."""
    q, k, v = (w.pop(f"self_attn.{n}_proj.weight") for n in "qkv")
    w["qkv"], w["o"] = stack(q, k, v), w.pop("self_attn.o_proj.weight")
    w["gate_up"] = stack(w.pop("mlp.gate_proj.weight"), w.pop("mlp.up_proj.weight"))
    w["down"] = w.pop("mlp.down_proj.weight")
    fc = top.pop("fc.weight")
    width = fc.shape[1] // len(order)
    top["fc"] = stack(*[fc[:, j * width:(j + 1) * width] for j in order], dim=1) if list(order) != sorted(order) \
        else fc
    top["head"] = top.pop("lm_head.weight")
    return w, top


class Ops:
    """The operations the arithmetic runs on: mm(x, matrix) -> FP32 [n][out], rope(x, positions) x [n][heads][dim]
    turned at positions [n], attend(q, k, v) -> [n][heads x dim] (q, k, v [n][heads or kv heads][dim], each query
    over the cache's positions up to its own, its own row written there first)."""

    def __init__(self, mm, rope, attend=None):
        self.mm, self.rope, self.attend = mm, rope, attend


def rms(x, weight, eps):
    x = x.float()
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * weight


def layer_input(w, cfg, h, embedded):
    """(the attention's input x [n][2 hidden], the residual [n][hidden]) of fused or carried rows h and the next
    tokens' embeddings."""
    import torch
    if cfg["norm_before_residual"]:
        h = rms(h, w["hidden_norm.weight"], cfg["eps"])
        residual = h
    else:
        residual, h = h, rms(h, w["hidden_norm.weight"], cfg["eps"])
    return torch.cat([rms(embedded, w["input_layernorm.weight"], cfg["eps"]), h], dim=-1), residual


def keys(w, cfg, x, positions, ops, prompt=False):
    """The cache rows (k [n][kv][dim] roped, v [n][kv][dim]) of attention inputs x at positions."""
    n, heads, kv, d = x.shape[0], cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    qkv = ops.mm(x, w["qkv"], prompt)
    k, v = qkv[:, heads * d:].split([kv * d, kv * d], dim=-1)
    return ops.rope(k.reshape(n, kv, d), positions), v.reshape(n, kv, d)


def step(w, cfg, h, embedded, positions, ops):
    """One drafter step of rows h [n][hidden] (fused taps, or the last step's output) with the next tokens'
    embeddings at positions [n]: the step's output h [n][hidden] FP32 (its own k, v written by ops.attend)."""
    import torch
    n, heads, kv, d = h.shape[0], cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    x, residual = layer_input(w, cfg, h, embedded)
    q, k, v = ops.mm(x, w["qkv"]).split([heads * d, kv * d, kv * d], dim=-1)
    a = ops.attend(ops.rope(q.reshape(n, heads, d), positions), ops.rope(k.reshape(n, kv, d), positions),
                   v.reshape(n, kv, d))
    h = residual + ops.mm(a, w["o"])
    gate, up = ops.mm(rms(h, w["post_attention_layernorm.weight"], cfg["eps"]), w["gate_up"]).chunk(2, dim=-1)
    return h + ops.mm(torch.nn.functional.silu(gate) * up, w["down"])


def logits_of(top, cfg, h, ops):
    """The draft vocabulary's logits FP32 [n][draft vocabulary] of step outputs h."""
    return ops.mm(rms(h, top["norm.weight"], cfg["eps"]), top["head"])


class EagleHead(FeatureCache):
    """The drafter as the model's draft head over round slots 0 .. rows - 1 (draft:head-device), at up to `widest`
    drafts a round, one step each."""
    next_token = True   # a position's cache row pairs its taps with the token after it

    def __init__(self, model, companion, cfg, taps, order, rows, widest, tokens):
        torch = model.torch
        self.m, self.cfg = weakref.proxy(model), cfg
        dev = model.device
        encode = None if model.options["mtp_encode"] == "bf16" else model.options["mtp_encode"]

        def load(name, tensor):
            if name.endswith(MATRICES) or name == "embed_tokens.weight":
                return tensor.to(dev).to(torch.bfloat16)
            return tensor.to(dev).float()

        def held(t):
            return model.proj.load({"weight": t.contiguous()}, "bf16", role="draft", encode=encode)

        w, top = arrange(*weights(companion.ck, load), lambda *parts, dim=0: torch.cat(parts, dim=dim), order)
        self.vocabulary = top["head"].shape[0]   # the draft vocabulary's rows the head scores
        for name in ("qkv", "o", "gate_up", "down"):
            w[name] = held(w[name])
        top["fc"], top["head"] = held(top["fc"]), held(top["head"])
        d2t = top.pop("d2t")
        self.d2t = None if d2t is None else d2t.to(dev).long()   # hidden-state-drafters maps the drafts by it
        self.w, self.top = w, top
        self.freqs, self.rope_scale = rope_of(layer_config(companion.config), cfg["head_dim"], dev)
        self.taps_width = len(taps) * model.hidden
        rings = [ring(cfg["window"], widest + 1, tokens)]
        FeatureCache.__init__(self, torch, dev, rows, widest + 1, (len(taps) + 1) * model.hidden, cfg["kv_heads"],
                              cfg["head_dim"], rings, tokens)
        self.state = torch.zeros(rows, cfg["hidden"], dtype=torch.float32, device=dev)   # the chain's h
        self.ops = model.kernel("row-ops")   # crit's span attention on CUDA, None for torch's

    # -- the operations ------------------------------------------------------------------------------------------------
    def _mm(self, x, matrix, prompt=False):
        return matmul(self.m, x, matrix, prompt)

    def _rope(self, x, positions):
        return rotate(x, positions, self.freqs, self.rope_scale)

    def _attend(self, q, k, v, positions):
        """Each row's query q [rows][heads][dim] at its position over the slot's cache positions up to it (a sliding
        window's last ones), its own row k, v written there first."""
        torch, cfg, bf16 = self.torch, self.cfg, self.torch.bfloat16
        rows = q.shape[0]
        self.put(0, self.slots[:rows], positions, k.to(bf16), v.to(bf16))
        g = cfg["heads"] // cfg["kv_heads"]
        grouped = q.view(rows, cfg["kv_heads"], g, cfg["head_dim"]).to(bf16)
        first = (positions - cfg["window"] + 1).clamp(min=0) if cfg["window"] else torch.zeros_like(positions)
        a, b = span(self.rings[0], first, positions)
        keys, values = self.k[0][:rows], self.v[0][:rows]
        if self.ops is not None:   # row-ops' span attention: a power of two of queries, at least 16, a KV head
            padded = grouped.new_zeros(rows, cfg["kv_heads"], max(16, 1 << (g - 1).bit_length()), cfg["head_dim"])
            padded[:, :, :g] = grouped
            out = self.ops.span_attention(padded, keys, values, a, b)[:, :, :g]
        else:
            at = torch.arange(keys.shape[2], device=q.device)[None, :]
            mask = ((at >= a[:, None]) & (at <= b[:, None]))[:, None, None, :]
            out = torch.nn.functional.scaled_dot_product_attention(grouped, keys, values, attn_mask=mask)
        return out.reshape(rows, cfg["heads"] * cfg["head_dim"]).float()

    def _embedded(self, tokens):
        return self.top["embed_tokens.weight"][tokens].float()

    # -- the draft head (draft:head-device) ------------------------------------------------------------------------------
    def cache_rows(self, taps, positions, prompt=False, tokens=None):
        h = self._mm(taps[:, :self.taps_width], self.top["fc"], prompt)
        x, _ = layer_input(self.w, self.cfg, h, self._embedded(tokens))
        k, v = keys(self.w, self.cfg, x, positions, Ops(self._mm, self._rope), prompt)
        return [(k.to(self.torch.bfloat16), v.to(self.torch.bfloat16))]

    def catch_up(self, view):
        """The cache rows of the positions the last round committed, then the step at the last of them (frontier - 1:
        its taps and the pending token), whose output the round's chain starts from."""
        FeatureCache.catch_up(self, view)
        rows = view.rows
        last = (view.catch_up_count[:rows] - 1).clamp(min=0)
        feature = self.features[:rows].gather(1, last[:, None, None].expand(rows, 1, self.features.shape[-1]))[:, 0]
        token = view.catch_up_tokens[:rows].gather(1, last[:, None])[:, 0]
        positions = view.frontier[:rows] - 1
        h = self._mm(feature[:, :self.taps_width], self.top["fc"])
        ops = Ops(self._mm, self._rope, lambda q, k, v: self._attend(q, k, v, positions))
        self.state[:rows] = step(self.w, self.cfg, h, self._embedded(token), positions, ops)

    def logits(self, depth, tokens, view, parents=None):
        rows = view.rows
        if depth:
            positions = view.frontier[:rows] - 1 + depth
            ops = Ops(self._mm, self._rope, lambda q, k, v: self._attend(q, k, v, positions))
            self.state[:rows] = step(self.w, self.cfg, self.state[:rows], self._embedded(tokens[:rows]), positions, ops)
        return logits_of(self.top, self.cfg, self.state[:rows], Ops(self._mm, self._rope))

    def commit_round(self, view):
        """Nothing beyond the next catch-up: it rewrites the positions the chain wrote that were committed."""


class EagleDrafter:
    """The draft block eagle3 as the models core asks a drafter technique (DRAFTERS): a published companion (never
    stored in the checkpoint), the layer applications its taps read, its device bytes, and its draft head
    (EagleHead)."""
    name = "published EAGLE-3 drafter"   # the facts' drafter_kind
    spare = 0

    @staticmethod
    def stored(ck, prefix):
        """A published drafter is stored in a folder of its own, never in the checkpoint."""
        return False

    def __init__(self, model, prefix, spec):
        if not (callable(getattr(model.residual, "row", None))
                or callable(getattr(model.residual, "advance_tapped", None))):
            raise ValueError(f"model-template: an EAGLE drafter reads the target's rows at its taps, and the "
                             f"{model.residual.name} residual keeps no single row (residual.py: row, or "
                             f"advance_tapped)")
        self.m, self.companion = model, model.draft_companion
        self.cfg = cfg = settings(self.companion.config)
        if cfg["layers"] != 1 or cfg["bias"] or cfg["act"] not in ("silu", "swish"):
            raise ValueError("model-template: an EAGLE drafter is one decoder layer with a SiLU MLP and no biases "
                             f"(its config: {cfg['layers']} layers, biases {cfg['bias']}, hidden_act {cfg['act']})")
        self.drafter_taps = tuple(self.companion.drafter.taps)
        if len(set(self.drafter_taps)) != len(self.drafter_taps):
            raise ValueError(f"model-template: the EAGLE drafter's taps {list(self.drafter_taps)} repeat a layer")
        self.spare = int(model.options["width"])   # cache positions the chain writes from the pending token on

    def taps(self, applications):
        """The layer applications its taps read, in order (the core keeps them so; fc's inputs follow)."""
        return tuple(sorted(entry_taps(self.companion.drafter, applications)))

    def weight_bytes(self, ck, vocabulary):
        """The bytes a draft step reads: the companion's tensors as stored."""
        return int(self.companion.stored_bytes())

    def device_bytes(self, ck, vocabulary, rows, tokens):
        """Its weights and every round slot's cache of `tokens` positions."""
        cfg = self.cfg
        rings = [ring(cfg["window"], int(self.m.options["width"]) + 1, tokens)]
        return self.weight_bytes(ck, vocabulary) + cache_bytes(rings, rows, tokens, cfg["kv_heads"], cfg["head_dim"])

    def head(self, taps, rows, widest, tokens, head_matrix):
        order = [self.drafter_taps.index(t) for t in sorted(self.drafter_taps)]
        return EagleHead(self.m, self.companion, self.cfg, taps, order, rows, widest, tokens)


DRAFTERS = {"eagle3": EagleDrafter}
