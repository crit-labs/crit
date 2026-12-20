"""Nemotron-H's own pieces: a decoder whose every layer is one block (a Mamba-2 mixer, a mixture of experts or an
attention mixer) behind one RMSNorm, joined into one residual stream.

    nemotron-h        the residual: each layer's norm, its one block, its output added to the stream; a final norm
                      (norm_f). Its draft layer (the checkpoint's MTP) is one attention sublayer then one experts
                      sublayer, each behind its own norm, fed eh_proj([enorm(embedding), hnorm(feature)]) and ended by
                      final_layernorm
    mamba2            Mamba-2's mixer over the recurrence slot: in_proj to the gate z, the convolved x|B|C and dt;
                      the causal depthwise convolution (SiLU) through the slot's windows; the state-space scan as the
                      slot's linear rule (state [heads][state][head_dim], keys B and queries C grouped as n_groups
                      key heads, values x, beta = dt = softplus(dt + dt_bias) within the config's time_step_limit,
                      log decay = -exp(A_log) dt) plus D x; the gated RMSNorm norm(y silu(z)) over n_groups groups; out_proj
    nope-attention    grouped-query softmax attention without rotary positions (Nemotron-H's attention layers)
    latent-moe        the experts in a latent width: routes from the layer's normed row (sigmoid scores, a correction
                      bias, top k renormalized, the config's scaling), fc1_latent_proj down to moe_latent_size, the
                      ungated relu^2 experts (relu2: up and down, no gate) through the experts slot, fc2_latent_proj
                      back, plus the shared relu^2 MLP of the layer's normed row
    none              a layer part a layer kind does not have (a mixture-of-experts layer's mixer, an attention or
                      Mamba-2 layer's FFN); the residual never runs it

The reference is transformers' NemotronH (models/nemotron_h/modeling_nemotron_h.py): NemotronHBlock, NemotronHMamba2Mixer,
NemotronHAttention and NemotronHMoE. A model technique of the nemotron-h-model package (models/cache/README.md, a
family's own pieces): its manifest mounts this code as its source `nemotron_h`."""
from ..core.template.blocks import _tensor
from ..core.template.residual import _vector
from ..core.attention.attention import Attention
from ..core.moe.moe import MoE
from ..core.pre_norm.pre_norm import PreNorm


class NemotronResidual(PreNorm):
    """One residual stream: layer i's norm (layers.i.norm), its one block (the mixer of a Mamba-2 or attention layer,
    the FFN of a mixture-of-experts layer), the block's output added to the stream; the final norm norm_f."""

    name = "nemotron-h"

    def __init__(self, model, spec):
        super().__init__(model, {**spec, "pre_norm": spec.get("pre_norm", "norm"), "post_norm": "norm"})
        self.ffn_kinds = set(spec.get("ffn_kinds") or ("moe",))   # the layer types whose one block is the FFN

    def names(self, prefix):
        return [prefix + "norm_f.weight"]

    def load(self, prefix):
        self.final = _vector(self.m, prefix + "norm_f.weight")

    def layer(self, p):
        return (_vector(self.m, p + self.pre + ".weight"),)

    def _block(self, layers, i):
        layer = layers[i]
        if self.m.types[i] in self.ffn_kinds if i < len(self.m.types) else False:
            return layer.ffn
        return layer.mixer

    def advance(self, layers, i, state, ctx):
        m = self.m
        h, x = state
        following = layers[i + 1].res[0] if i + 1 < len(layers) else self.final
        return m._norm(self._block(layers, i).forward(h, ctx), following, residual=x)

    # -- the draft layer: eh_proj over [enorm(embedding of the next token), hnorm(the target's feature)], an attention
    #    sublayer (layers.0) and an experts sublayer (layers.1), each behind its norm, final_layernorm ----------------
    def draft_stored(self, p):
        return p is not None and p + "layers.0.eh_proj.weight" in self.m.ck

    def draft(self, p, encode):
        m = self.m
        return {"norm_e": _vector(m, p + "layers.0.enorm.weight"), "norm_h": _vector(m, p + "layers.0.hnorm.weight"),
                "fc": m.matrices.load([p + "layers.0.eh_proj"], "mtp_fc", encode),
                "final": _vector(m, p + "layers.1.final_layernorm.weight"),
                "pre": _vector(m, p + "layers.0.norm.weight"), "post": _vector(m, p + "layers.1.norm.weight")}


class Mamba2:
    """Mamba-2's mixer (NemotronHMamba2Mixer) over the recurrence slot's linear rule; spec keys none (the config's
    mamba_num_heads, mamba_head_dim, ssm_state_size, n_groups, conv_kernel, time_step_min and layer_norm_epsilon)."""

    pool = "states"
    keeps_kv = False

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        torch = m.torch
        self.layer = layer
        self.heads, self.head_dim, self.state, self.groups, self.kernel = self.sizes(m)
        self.inner = self.heads * self.head_dim
        self.channels = self.inner + 2 * self.groups * self.state
        self.in_proj = m.matrices.load([prefix + "in_proj"], "mamba_in")
        rows = m.matrices.rows(prefix + "in_proj")
        if rows != self.inner + self.channels + self.heads:
            raise ValueError(f"nemotron-h: {prefix}in_proj has {rows} rows, the mixer takes "
                             f"{self.inner + self.channels + self.heads} (z, x|B|C, dt)")
        self.out = m.matrices.load([prefix + "out_proj"], "linear_out")
        self.conv = _tensor(m, prefix + "conv1d.weight")[:, 0].float().contiguous()
        bias = _tensor(m, prefix + "conv1d.bias", False)
        self.conv_bias = None if bias is None else bias.float().contiguous()
        self.rate = _tensor(m, prefix + "A_log").float().exp()         # -A
        self.dt_bias = _tensor(m, prefix + "dt_bias").float()
        self.skip = _tensor(m, prefix + "D").float()
        self.norm = _tensor(m, prefix + "norm.weight").float()
        # dt within the config's time_step_limit ([0, inf] in the releases), as Mamba-2's own kernels take it (some
        # transformers mixers clamp at time_step_min instead, which makes long-memory heads forget)
        self.dt_min, self.dt_max = self.dt_limit(m)
        self.eps = float(m.setting("layer_norm_epsilon") or m.eps)
        self.unit = torch.ones(self.inner // self.groups, dtype=torch.float32, device=m.device)

    @staticmethod
    def dt_limit(m):
        """(lower, upper) of dt: the config's time_step_limit, else (0, inf)."""
        found = m.setting("time_step_limit")
        if not isinstance(found, (list, tuple)) or len(found) != 2:
            return 0.0, float("inf")

        def value(v, default):
            if isinstance(v, dict):   # transformers writes infinity as {"__float__": "Infinity"}
                v = v.get("__float__", default)
            try:
                return float(v)
            except (TypeError, ValueError):
                return default
        return value(found[0], 0.0), value(found[1], float("inf"))

    @staticmethod
    def sizes(m):
        return (int(m.setting("mamba_num_heads")), int(m.setting("mamba_head_dim")), int(m.setting("ssm_state_size")),
                int(m.setting("n_groups") or 1), int(m.setting("conv_kernel") or 4))

    @classmethod
    def state_shape(cls, m):
        """(heads, keys, values, convolution channels, kernel, key heads) of the state pool: a head's state is
        [ssm_state_size][mamba_head_dim], B and C its n_groups key heads, the convolution over x|B|C."""
        heads, head_dim, state, groups, kernel = cls.sizes(m)
        return heads, state, head_dim, heads * head_dim + 2 * groups * state, kernel, groups

    @staticmethod
    def geometry(m):
        """The recurrence slot's linear rule: keys B and queries C as stored (no normalization, scale 1)."""
        _, head_dim, state, _, _ = Mamba2.sizes(m)
        return {"keys": state, "values": head_dim, "epsilon": 1e-6, "query_scale": 1.0, "normalize_keys": False,
                "normalize_queries": False, "rule": "linear"}

    def forward(self, h, ctx):
        torch, m, t = self.m.torch, self.m, h.shape[0]
        projected = ctx.mm(h, self.in_proj)
        z, xbc, dt = torch.split(projected, [self.inner, self.channels, self.heads], dim=-1)
        states = m.pools["states"]
        mixed = m.recurrence.convolve(self.layer, xbc.contiguous(), self.conv, self.conv_bias, states, ctx.batch)
        x, b, c = torch.split(mixed, [self.inner, self.groups * self.state, self.groups * self.state], dim=-1)
        x = x.reshape(t, self.heads, self.head_dim)
        b, c = b.reshape(t, self.groups, self.state), c.reshape(t, self.groups, self.state)
        dt = torch.nn.functional.softplus(dt.float() + self.dt_bias)
        if self.dt_min > 0 or self.dt_max < float("inf"):
            dt = dt.clamp(min=self.dt_min, max=self.dt_max)
        log_decay = (-self.rate) * dt
        y = m.recurrence.forward(self.layer, c.contiguous(), b.contiguous(), x.contiguous(), log_decay.contiguous(),
                                 dt.contiguous(), states, ctx.batch, m.geometry)
        y = (y + self.skip[None, :, None] * x.float()).to(h.dtype)    # the scan's output in the hidden dtype
        gated = y.float().reshape(t, self.inner) * torch.nn.functional.silu(z.float())
        normed = m.norms.rms_norm(gated.view(t, self.groups, self.inner // self.groups).contiguous(), self.unit,
                                  self.eps, out_dtype=torch.float32)
        rows = (normed.reshape(t, self.inner) * self.norm).to(h.dtype)
        return ctx.mm(rows, self.out)


class NopeAttention(Attention):
    """Grouped-query softmax attention whose queries and keys take no rotary positions (NemotronHAttention): q, k, v
    projections stacked, the attention slot over the layer's KV pool, o_proj."""

    def qkv_rows(self, h, ctx, positions=None):
        m, t = self.m, h.shape[0]
        qkv = ctx.mm(h, self.qkv)
        if self.qkv_bias is not None:
            qkv = (qkv.float() + self.qkv_bias).to(h.dtype)
        width, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        q = qkv[:, :width].reshape(t, self.heads, self.head_dim)
        k = qkv[:, width:width + kv].reshape(t, self.kv_heads, self.head_dim)
        v = qkv[:, width + kv:].reshape(t, self.kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = m.norms.rms_norm(q.contiguous(), self.q_norm, m.eps)
            k = m.norms.rms_norm(k.contiguous(), self.k_norm, m.eps)
        return q.contiguous(), k.contiguous(), v.contiguous(), None


class LatentMoE(MoE):
    """NemotronHMoE: the router slot's routes of the layer's normed row (the layout's defaults give the rule's sigmoid
    scores; the correction bias, top k renormalized and routed_scaling_factor are the config's), fc1_latent_proj to the
    experts' latent width, the experts slot's ungated relu^2 experts (each an up and a down matrix), fc2_latent_proj
    back, plus the shared relu^2 MLP (shared_experts.up_proj, down_proj) of the normed row. A checkpoint without the
    latent projections (no moe_latent_size: the experts run in the hidden width) routes the normed row itself."""

    def __init__(self, model, layer, prefix, spec):
        super().__init__(model, layer, prefix, {**spec, "weights": spec.get("weights", "fp32")})
        m = self.m
        self.latent_in = self.latent_out = None
        if m.matrices.has(prefix + "fc1_latent_proj"):
            self.latent_in = m.matrices.load([prefix + "fc1_latent_proj"], "latent_in")
            self.latent_out = m.matrices.load([prefix + "fc2_latent_proj"], "latent_out")
        self.shared_up = self.shared_down = None
        if m.matrices.has(prefix + "shared_experts.up_proj"):
            self.shared_up = m.matrices.load([prefix + "shared_experts.up_proj"], "up")
            self.shared_down = m.matrices.load([prefix + "shared_experts.down_proj"], "down")

    def _load_experts(self, device):
        """Every routed expert's up and down matrices (no gate: relu2) into the experts slot, as stored; a draft
        layer's experts re-encoded to the slot's format where stored otherwise."""
        m = self.m
        from crit_plugins.encodings import SOURCES
        want = m.expert_want(self.layer)
        stored = m.matrices.format(f"{self.prefix}0.up_proj")
        if stored not in SOURCES:
            want = None
        if want is not None and stored != want:
            m.draft_experts = f"stored {stored}, re-encoded to {want}"
        for e in range(self.count):
            p = f"{self.prefix}{e}."
            if want is not None and stored != want:
                fmt, up = m.matrices.reformat(p + "up_proj", want)
                _, down = m.matrices.reformat(p + "down_proj", want)
            else:
                fmt, up = m.matrices.stacked([p + "up_proj"], device)
                _, down = m.matrices.stacked([p + "down_proj"], device)
            if fmt == "bf16":
                m.experts.load(self.slot, e, up["weight"], down["weight"])
            else:
                m.experts.load(self.slot, e, up, down, fmt)

    def forward(self, h, ctx):
        torch, m = self.m.torch, self.m
        ids, weights = m.router.select(ctx.mm(h, self.router).float(), self.top, bias=self.bias)
        if self.latent_in is None:
            out = self.routed(h, ids, weights, ctx).to(h.dtype)
        else:
            latent = ctx.mm(h, self.latent_in)
            routed = self.routed(latent, ids, weights, ctx)
            out = ctx.mm(routed.to(h.dtype), self.latent_out)
        if self.shared_up is None:
            return out
        up = torch.relu(ctx.mm(h, self.shared_up).float())
        shared = ctx.mm((up * up).to(h.dtype), self.shared_down)
        return (out.float() + shared.float()).to(h.dtype)


class Nothing:
    """A layer part the layer kind has not (a mixture-of-experts layer's mixer, a mixer layer's FFN): the residual
    never runs it."""

    pool = None
    keeps_kv = False

    def __init__(self, model, layer, prefix, spec):
        self.layer = layer

    def forward(self, h, ctx):
        raise RuntimeError(f"nemotron-h: layer {self.layer} has no such block (the residual runs one block a layer)")


BLOCKS = {"mamba2": Mamba2, "nope-attention": NopeAttention, "latent-moe": LatentMoE, "none": Nothing}
RESIDUALS = {NemotronResidual.name: NemotronResidual}
