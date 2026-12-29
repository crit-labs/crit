"""A mixture of experts over the router and experts slots (any experts plugin, expert-offload included), a shared expert and its gate; parallel-moe: a dense MLP and the experts side by side.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `moe`
and composes the block moe, parallel-moe a layout names (README.md)."""
from ..template.blocks import _tensor, scaled
from ..swiglu.swiglu import SwiGLU


def _mx_values(torch, stored):
    """An MXFP8 matrix's exact values in BF16: each E4M3 code times 2 ** (its E8M0 scale - 127), one scale a 32."""
    codes, scales = stored["weight"], stored["scale"]
    factors = torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)[..., :codes.shape[-1]]
    values = codes.float() * factors
    found = values.to(torch.bfloat16)
    if not torch.equal(found.float(), values):
        raise ValueError("model-template: an MXFP8 matrix's values do not fit BF16 exactly")
    return found.contiguous()


def _code_digest():
    """A digest of the code that reads and re-encodes a layer's stored experts (this module, the checkpoint's reads,
    Core's encodings and scale decoding): another of it reads another store."""
    if _CODE[0] is None:
        import hashlib
        import importlib
        from pathlib import Path
        h = hashlib.sha256()
        paths = [Path(__file__), Path(importlib.import_module("..template.checkpoint", __package__).__file__)] + [
            Path(importlib.import_module(name).__file__) for name in (
                "crit_plugins.encodings", "crit_plugins.device", "crit_core.model.schemes")]
        for path in paths:
            h.update(path.name.encode() + path.read_bytes())
        _CODE[0] = h.hexdigest()
    return _CODE[0]


_CODE = [None]


def router_rule(moe, defaults=None):
    """The routing rule a checkpoint's config states, in topk-router's option names; defaults: what the family's
    reference assumes where config.json is silent (the layout's `defaults`: norm_topk_prob)."""
    defaults = defaults or {}
    scoring = moe.scoring_func or defaults.get("scoring_func") or "softmax"
    renormalize = moe.norm_topk_prob if moe.norm_topk_prob is not None else defaults.get("norm_topk_prob")
    rule = {"scoring": scoring, "score_before_selection": True, "renormalize": bool(renormalize),
            "scaling": float(moe.routed_scaling_factor or 1.0)}
    if moe.n_group and moe.n_group > 1:
        rule.update(groups=moe.n_group, selected_groups=moe.topk_group or 1)
        if defaults.get("group_score_top"):   # a group's score: the sum of its this many best experts
            rule["group_score_top"] = int(defaults["group_score_top"])
    return rule


class MoE:
    """A mixture of experts: the router slot's selection over the router's logits (the config's rule, checked against
    the router plugin's), the experts slot's routed SwiGLU block over every expert the layer loads (per-expert gate,
    up and down matrices, or fused [experts] tensors), and the shared expert where the checkpoint has one (gated by
    sigmoid of its own projection where it stores that gate). The experts plugin may hold the experts anywhere
    (expert-offload: device, host memory or a file): with `experts:offload` the model plans no device bytes for them
    and calls begin() before the loads and open() after its pools.

    Experts of a latent width (the layout's expert_hidden) read the row through `pre_expert_proj` and their weighted
    sum returns through `post_expert_proj`, where the layer stores the two; the router and the shared expert read the
    row itself."""

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        self.layer = layer
        self.slot = m.expert_ids[layer]   # the experts slot's id of the layer
        moe = m.config.moe
        self.top, self.count = moe.experts_per_token, moe.experts
        self.router = m.matrices.load([prefix + spec.get("router", "gate")], "router")
        bias = _tensor(m, prefix + spec.get("router", "gate") + ".e_score_correction_bias", False)
        self.bias = None if bias is None else bias.float()
        self.shared = self.shared_gate = None
        for name in ("shared_expert.", "shared_experts."):
            if m.matrices.has(prefix + name + "gate_proj"):
                self.shared = SwiGLU(m, layer, prefix + name, {})
        if m.matrices.has(prefix + "shared_expert_gate"):
            self.shared_gate = m.matrices.load([prefix + "shared_expert_gate"], "shared_gate")
        latent = [m.matrices.load([prefix + name], role) if m.matrices.has(prefix + name) else None
                  for name, role in (("pre_expert_proj", "latent_in"), ("post_expert_proj", "latent_out"))]
        if (latent[0] is None) != (latent[1] is None):
            raise ValueError(f"model-template: {prefix} stores one of pre_expert_proj and post_expert_proj")
        self.latent_in, self.latent_out = latent
        self.prefix = self.experts_prefix(prefix, spec)
        # A gate_up stack that keeps each gate row beside its up row (the spec's gate_up: interleaved)
        self.interleaved = spec.get("gate_up") == "interleaved"
        # The routing weights at the hidden dtype, as most references round them, or FP32 (the spec's weights)
        self.fp32_weights = spec.get("weights") == "fp32"

    @staticmethod
    def experts_prefix(prefix, spec):
        """The checkpoint prefix of the routed experts of the layer whose FFN block reads `prefix` by `spec`."""
        return prefix + spec.get("experts", "experts.")

    def load_experts(self):
        """Every routed expert of the layer into the experts slot: per-expert matrices, or a fused gate_up_proj
        [experts][2 * inter][hidden] and down_proj [experts][hidden][inter]."""
        m = self.m
        settle = getattr(m.experts, "settle", None)
        if settle is not None:   # the layer before packed on the plugin's thread (later): done before its tensors go
            settle()
        # An experts plugin that packs its bundles on the host (host_loads: expert-offload) takes host tensors: on
        # the device first, every expert crossed the link twice on its way to host memory.
        device = "cpu" if getattr(m.experts, "host_loads", False) else m.device
        # An experts plugin that keeps its stores (restore, keep: grouped-experts) reopens the layer's store from the
        # host's cache where the stored tensors it was packed from are the same, instead of every expert's tensors
        key = self._kept_key(device)
        if key is not None:
            facts = m.experts.restore(self.slot, key)
            if facts is not None:
                if facts.get("draft_experts"):
                    m.draft_experts = facts["draft_experts"]
                if facts.get("decoded"):
                    m.__dict__.setdefault("experts_decoded", set()).add(self.layer)
                return
        # An experts plugin that packs host tensors for its device's store (packs_on_host: grouped-experts) is given
        # the target layers' experts on the host, and sends each layer's store across whole; a draft layer's experts,
        # re-encoded on the device, still come there.
        packs = device != "cpu" and getattr(m.experts, "packs_on_host", False) and self.layer != m.layers
        read = "cpu" if packs else device
        hold = getattr(m.ck, "hold", None)
        if hold is not None:   # the layer's experts, read once and packed elsewhere: past the page cache, at once
            hold(self.prefix, lend=packs)   # its packing copies them: they are lent, not copied for it
            # the next layer's experts read from the drive while this layer's pack: a load that packs one layer
            # (its stores not kept, or kept by other code) packs them all, as a rule
            following = getattr(m, "experts_prefix", None)
            after = following(self.layer + 1) if callable(following) else None
            if after is not None and hasattr(m.ck, "hold_next"):
                m.ck.hold_next(after)
        before = getattr(m, "draft_experts", None)
        try:
            self._load_experts(read)
        finally:
            if hold is not None:
                m.ck.release()
        if key is not None:
            draft = getattr(m, "draft_experts", None)
            m.experts.keep(self.slot, key, {"draft_experts": draft if draft != before else None,
                                            "decoded": self.layer in getattr(m, "experts_decoded", ())})

    def _kept_key(self, device):
        """What the layer's store is packed from, for an experts plugin that keeps stores: the stored tensors (each
        one's file, size, change time and span: Checkpoint.identity), how they are read (the format the slot asks of a
        draft layer, interleaved gate/up) and the code that reads them; None where the plugin keeps none, it packs on
        the host or the checkpoint cannot say (a GGUF)."""
        m, identity = self.m, getattr(self.m.ck, "identity", None)
        if (device == "cpu" or identity is None or getattr(m.experts, "restore", None) is None
                or getattr(m.experts, "keep", None) is None):
            return None
        tensors = identity(self.prefix)
        if not tensors:
            return None
        import hashlib
        import json
        return {"tensors": hashlib.sha256(json.dumps(tensors).encode()).hexdigest(),   # thousands of entries
                "count": self.count, "interleaved": self.interleaved, "want": m.expert_want(self.layer),
                "experts": sorted(m.parts.facts("experts")), "code": _code_digest()}

    def _load_experts(self, device):
        m, torch = self.m, self.m.torch
        fused = self.prefix + "gate_up_proj"
        if fused in m.ck:
            gate_up, down = m.ck.get(fused, device), m.ck.get(self.prefix + "down_proj", device)
            width = m.expert_hidden
            if gate_up.shape[1] == width != gate_up.shape[2]:   # stored [experts][width][2 * inter]: transposed
                gate_up, down = gate_up.transpose(1, 2), down.transpose(1, 2)
            # A draft layer's 16-bit stacks beside experts the slot holds in a format they re-encode to (nvfp4,
            # fp8:channel): re-encoded, as a draft layer's experts stored one matrix apart are (the stored target
            # verifies every draft).
            want = m.expert_want(self.layer)
            if want in ("nvfp4", "fp8:channel"):
                m.draft_experts = f"stored bf16, re-encoded to {want}"
                for e in range(self.count):
                    fmt, gu, dn = m.matrices.encoded_expert(gate_up[e], down[e], want, device, fused)
                    m.experts.load(self.slot, e, gu, dn, fmt)
                return
            for e in range(self.count):
                m.experts.load(self.slot, e, gate_up[e].contiguous().to(torch.bfloat16),
                               down[e].contiguous().to(torch.bfloat16))
            return
        if m.matrices.has(fused):   # two stacks as matrices (fused.weight with its scales): each expert as stored
            for e in range(self.count):
                fmt, gate_up, down = m.matrices.stacked_expert(fused, self.prefix + "down_proj", e, self.interleaved,
                                                               device)
                if fmt == "mxfp8" and "experts:mxfp8" not in m.parts.facts("experts"):
                    # an experts plugin without MXFP8 bundles: the values exactly, in BF16 (an E4M3 code times a
                    # power of two is a BF16 value)
                    fmt, gate_up, down = "bf16", _mx_values(torch, gate_up), _mx_values(torch, down)
                    m.__dict__.setdefault("experts_decoded", set()).add(self.layer)
                if fmt == "bf16":
                    m.experts.load(self.slot, e, gate_up, down)
                else:
                    m.experts.load(self.slot, e, gate_up, down, fmt)
            return
        # The draft layer's experts in the format the slot holds the others in, re-encoded where stored otherwise.
        from crit_plugins.encodings import SOURCES
        want = m.expert_want(self.layer)
        stored = m.matrices.format(f"{self.prefix}0.gate_proj")
        if stored not in SOURCES:   # read as its own format reads it (a GGUF's layers keep theirs)
            want = None
        if want is not None and stored != want:
            m.draft_experts = f"stored {stored}, re-encoded to {want}"
        parts, layer_load = getattr(m.matrices, "expert_parts", None), getattr(m.experts, "load_layer", None)
        if parts is not None and layer_load is not None and (want is None or stored == want):
            # an experts plugin that loads a layer at once (grouped-experts): each expert as stored, gate and up apart,
            # stacked as the plugin packs them, where a stack of each here, a bundle of each there and a stack of
            # the bundles copied every byte three times
            found = [parts(f"{self.prefix}{e}.gate_proj", f"{self.prefix}{e}.up_proj", f"{self.prefix}{e}.down_proj",
                           device) for e in range(self.count)]
            # packed on the plugin's thread while the model loads the next layer's other matrices, where the plugin
            # does (packs_later): the next layer's load_experts settles it before the held tensors go
            later = {"later": True} if getattr(m.experts, "packs_later", False) and hasattr(m.ck, "hold") else {}
            layer_load(self.slot, [(gate_up, down) for _, gate_up, down in found], found[0][0], **later)
            return
        for e in range(self.count):
            p = f"{self.prefix}{e}."
            fmt, gate_up, down = m.matrices.expert(p + "gate_proj", p + "up_proj", p + "down_proj", want, device)
            if fmt == "bf16":
                m.experts.load(self.slot, e, gate_up, down)
            else:
                m.experts.load(self.slot, e, gate_up, down, fmt)

    def _split(self, ctx):
        """Where the step's prompt rows start when the experts slot takes decode rows and prompt chunks apart (a
        decode row keeps its decode arithmetic whatever shares the step: a step's decode rows come first, StepLayout;
        experts:phases plugins may give prompt rows another), else None: one call over every row."""
        m = self.m
        if not (m.offload or m.phased_experts):
            return None
        split = next((first for first, _, prompt in ctx.groups if prompt), None)
        return split if ctx.prompt and split and not getattr(ctx.batch, "prompt", False) else None

    def routed(self, h, ids, weights, ctx):
        """The experts' block of rows h over their routes (FP32), through the experts slot."""
        torch, m = self.m.torch, self.m
        split = self._split(ctx)
        if split:
            return torch.cat([m.experts.forward(self.slot, h[:split], ids[:split], weights[:split], prompt=False),
                              m.experts.forward(self.slot, h[split:], ids[split:], weights[split:], prompt=True)])
        if m.offload or m.phased_experts:
            # Each token's row for the cache's per-row reads and hits, which a round's count_round hands to its
            # requests: a round's rows only (a step's rows are not round slots, and their counts would wait in the
            # cache for the next round's requests).
            return m.experts.forward(self.slot, h, ids, weights, prompt=ctx.prompt,
                                     rows=ctx.batch.rows_t if ctx.batch.round else None)
        return m.experts.forward(self.slot, h, ids, weights)

    def shared_rows(self, h, ctx):
        """The shared expert's rows of h and its gate's logits (None without a gate): the layer's work that reads h
        alone, which a decode step runs beside the router and the routed experts (Context.beside)."""
        shared = self.shared.forward(h, ctx)
        return shared, (ctx.mm(h, self.shared_gate) if self.shared_gate is not None else None)

    def forward(self, h, ctx):
        """The routed rows, and the shared expert's added to them, sigmoid(its gate) times each token's where the
        checkpoint gates it: in FP32, rounded once."""
        m = self.m
        shared, gate = (None, None) if self.shared is None else ctx.beside(self.shared_rows, h, ctx)
        ids, weights = self.routes(ctx.mm(h, self.router), h.dtype)
        if self.latent_in is None:
            routed = self.routed(h, ids, weights, ctx)
        else:
            routed = ctx.mm(self.routed(ctx.mm(h, self.latent_in), ids, weights, ctx).to(h.dtype), self.latent_out)
        if shared is None:
            return routed.to(h.dtype)
        return m.norms.gated_add(routed, shared, gate, "none" if gate is None else "sigmoid", out_dtype=h.dtype)

    def routes(self, logits, dtype):
        """(ids, weights FP32) of the router's rows, the weights rounded to the hidden dtype as most references round
        them, or not (the spec's weights)."""
        return self.m.router.select(logits, self.top, bias=self.bias, weights_dtype=None if self.fp32_weights else dtype)


class ParallelMoE(MoE):
    """A dense gated MLP and a mixture of experts side by side, each normed, summed:

        dense   = norm_1(mlp(h))                              h: the layer's normed input, as any FFN's
        r       = the residual the layer adds into            (Context.residual: a sandwich residual gives it)
        routes  = top-k of softmax(proj(rms_norm(r) * scale / sqrt(hidden))), renormalized by the router slot,
                  each weight times its expert's scale
        routed  = norm_3(experts(norm_2(r), routes))
        out     = dense + routed

    The block sits at its layer's prefix: the MLP under `mlp.`, the router's `proj`, `scale` and `per_expert_scale`
    under `router.`, the experts fused under `experts.`, the three norms `post_feedforward_layernorm_1`,
    `pre_feedforward_layernorm_2` and `post_feedforward_layernorm_2` (the spec's `dense`, `router`, `experts` and
    `norms` rename them). The MLP's and the experts' gate is the model's activation."""

    at_layer = True   # made with its layer's prefix, not the FFN's

    def __init__(self, model, layer, prefix, spec):
        spec = {**spec, "router": spec.get("router", "router.") + "proj"}
        super().__init__(model, layer, prefix, spec)
        m, torch = self.m, self.m.torch
        self.dense = SwiGLU(m, layer, prefix + spec.get("dense", "mlp."), {})
        at = prefix + spec["router"][:-len("proj")]
        self.route_scale = _tensor(m, at + "scale").float() * m.hidden ** -0.5
        self.expert_scale = _tensor(m, at + "per_expert_scale").float()
        names = spec.get("norms", ("post_feedforward_layernorm_1", "pre_feedforward_layernorm_2",
                                   "post_feedforward_layernorm_2"))
        self.norm_dense, self.norm_in, self.norm_out = (_tensor(m, prefix + n + ".weight").float() for n in names)
        self.unit = torch.ones(m.hidden, dtype=torch.float32, device=m.device)   # an RMSNorm without a weight

    def forward(self, h, ctx):
        m, r = self.m, ctx.residual
        if r is None:
            raise RuntimeError("model-template: a parallel-moe block reads the stream its layer adds into, which "
                               "this residual does not give (the layout's residual: sandwich)")
        dense = m._norm(self.dense.forward(h, ctx), self.norm_dense)
        scored = scaled(m.norms.rms_norm(r, self.unit, m.eps), self.route_scale)
        ids, weights = m.router.select(ctx.mm(scored, self.router), self.top, bias=self.bias)
        routed = self.routed(m._norm(r, self.norm_in), ids, weights * m.torch.take(self.expert_scale, ids), ctx)
        return m.norms.gated_add(dense, m._norm(routed.to(r.dtype), self.norm_out), out_dtype=h.dtype)


MoE.router_rule = staticmethod(router_rule)   # what the model checks the router plugin's options against
BLOCKS = {"moe": MoE, "parallel-moe": ParallelMoE}
