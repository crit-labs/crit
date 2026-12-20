"""Grouped-query attention whose output gate is a projection of its own (gate_proj, beside q, k and v, stacked into
one product), query and key RMSNorms without weights (the normed queries then times the config's qk_scale_factor),
and rotary positions where the layout's kind has them (`rotary: false`: none, the family's full-attention layers).

    q, k, v, g = h @ [W_q | W_k | W_v | W_g]
    q = rope(rms(q)) * qk_scale_factor        k = rope(rms(k))       (no rope where rotary is false)
    out = (softmax(q k^T * scale) v * sigmoid(g)) @ W_o

A model technique of the muse-glimmer-model package (models/cache/README.md, a family's own pieces): its manifest
mounts this code as its source `split_gated_attention`, the block split-gated-attention."""
from ..core.attention.attention import Attention
from ..core.template.blocks import _tensor


class SplitGatedAttention(Attention):
    """Attention (the library block) with its output gate a projection of its own and unweighted query/key norms.

    The four projections are one stacked product, q | k | v | gate (the checkpoint's NVFP4 package shares one
    global scale across them). Spec keys beside Attention's: `gate` (the gate projection's name, gate_proj),
    `rotary` (false: no rotary positions on this kind's layers), `query_scale` (the config key of the factor the
    normed queries are multiplied by, qk_scale_factor)."""

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        torch = m.torch
        self.layer = layer
        self.heads = m.heads
        self.kv_heads, self.head_dim = m.kv_shape(layer, spec)
        self.gate = "sigmoid"
        names = [prefix + n for n in ("q_proj", "k_proj", "v_proj", spec.get("gate", "gate_proj"))]
        width = self.heads * self.head_dim
        for name, rows in zip(names, (width, self.kv_heads * self.head_dim, self.kv_heads * self.head_dim, width)):
            if m.matrices.rows(name) != rows:
                raise ValueError(f"split-gated-attention: {name} has {m.matrices.rows(name)} rows, the layout's "
                                 f"attention takes {rows}")
        self.shared_values = False
        self.value_norm = None
        self.qkv = m.matrices.load(names, "qkv")
        self.reads = [self.qkv]
        self.qkv_bias = m.matrices.bias(names)
        out = prefix + spec.get("output", "o_proj")
        self.o, self.o_bias = m.matrices.load([out], "o"), m.matrices.bias([out])
        for name in ("q_norm.weight", "k_norm.weight", "sinks"):
            if _tensor(m, prefix + name, False) is not None:
                raise ValueError(f"split-gated-attention: {prefix}{name} is stored; the family's query/key norms have "
                                 "no weights and its attention no sinks")
        factor = float(m.setting(spec.get("query_scale", "qk_scale_factor")) or 1.0)
        # Weights of the two norms at offset 0: the factor for the queries, one for the keys
        self.q_scale = torch.full((self.head_dim,), factor, dtype=torch.float32, device=m.device)
        self.k_scale = torch.ones(self.head_dim, dtype=torch.float32, device=m.device)
        self.q_norm = self.k_norm = None
        self.sinks = None
        window = spec.get("window")
        if window is None and spec.get("kind") == "sliding_attention":
            window = m.config.sliding_window
        self.window = int(window or 0)
        if self.window and "attention:sliding" not in m.parts.facts("attention"):
            raise ValueError(f"split-gated-attention: layer {layer} attends a sliding window and the attention plugin "
                             "does not provide attention:sliding")
        self.pool = spec.get("pool") or (("kv", self.window) if self.window else "kv")
        self.scale = float(spec["scale"]) if spec.get("scale") is not None else self.head_dim ** -0.5
        self.rotary = spec.get("rotary", True) is not False
        self.rope = m.rope_for(layer, self.head_dim) if self.rotary else None
        if m.kv_scales and self.pool != "mtp":
            self.kv_scales = tuple(float(_tensor(m, prefix + n).float()) for n in ("k_scale", "v_scale"))

    def qkv_rows(self, h, ctx, positions=None):
        m, t = self.m, h.shape[0]
        positions = ctx.positions if positions is None else positions
        qkv = ctx.mm(h, self.qkv)
        if self.qkv_bias is not None:
            qkv = (qkv.float() + self.qkv_bias).to(h.dtype)
        width, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        q = qkv[:, :width].reshape(t, self.heads, self.head_dim)
        k = qkv[:, width:width + kv].reshape(t, self.kv_heads, self.head_dim)
        v = qkv[:, width + kv:width + 2 * kv].reshape(t, self.kv_heads, self.head_dim)
        gate = qkv[:, width + 2 * kv:].reshape(t, self.heads, self.head_dim)
        norms = m.norms
        if self.rotary:
            rope = self.rope
            q = norms.rms_norm_rope(q.contiguous(), self.q_scale, m.eps, positions, rope.freqs, offset=0.0,
                                    scale=rope.scale)
            k = norms.rms_norm_rope(k.contiguous(), self.k_scale, m.eps, positions, rope.freqs, offset=0.0,
                                    scale=rope.scale)
        else:
            q = norms.rms_norm(q.contiguous(), self.q_scale, m.eps, offset=0.0)
            k = norms.rms_norm(k.contiguous(), self.k_scale, m.eps, offset=0.0)
        return q, k, v, gate

    def exactness(self):
        return {}   # element-wise glue around the slots' calls, as the library's attention


BLOCKS = {"split-gated-attention": SplitGatedAttention}
