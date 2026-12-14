"""A mixture of experts over the router and experts slots (any experts plugin, expert-offload included), a shared expert and its gate; parallel-moe: a dense MLP and the experts side by side.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `moe`
and composes the block moe, parallel-moe a layout names (README.md)."""
from ..template.blocks import _tensor, sigmoid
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


def moe_count(m):
    """The routed experts a layer of the model has (its config's)."""
    return m.config.moe.experts


def _kept_key(m, layer, prefix, count, interleaved, device):
    """What a layer's store is packed from, for an experts plugin that keeps stores: the stored tensors (each one's
    file, size, change time and span: Checkpoint.identity), how they are read (the format the slot asks of a draft
    layer, interleaved gate/up) and the code that reads them; None where the plugin keeps none, it packs on the host
    or the checkpoint cannot say (a GGUF)."""
    identity = getattr(m.ck, "identity", None)
    if (device == "cpu" or identity is None or getattr(m.experts, "restore", None) is None
            or getattr(m.experts, "keep", None) is None):
        return None
    tensors = _identity_digest(m, prefix)
    if tensors is None:
        return None
    return {"tensors": tensors, "count": count, "interleaved": interleaved,
            "want": m.expert_format if layer == m.layers else None,
            "experts": sorted(m.parts.facts("experts")), "code": _code_digest()}


def _identity_digest(m, prefix):
    """A digest of the checkpoint's identity of the tensors named `prefix`... (Checkpoint.identity), or None where it
    has none: read once a load for each layer, which asks for its key twice and whose experts plugin hashes the key
    at each of three uses (a layer's thousands of entries through JSON each time: 1.4 s of a MoE model's first
    start)."""
    found = m.__dict__.setdefault("_identity_digests", {})
    if prefix not in found:
        import hashlib
        import json
        tensors = m.ck.identity(prefix)
        found[prefix] = hashlib.sha256(json.dumps(tensors).encode()).hexdigest() if tensors else None
    return found[prefix]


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
    and calls begin() before the loads and open() after its pools."""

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
        self.prefix = self.experts_prefix(prefix, spec)
        # A gate_up stack that keeps each gate row beside its up row (the spec's gate_up: interleaved)
        self.interleaved = spec.get("gate_up") == "interleaved"
        # The routing weights at the hidden dtype, as most references round them, or FP32 (the spec's weights)
        self.fp32_weights = spec.get("weights") == "fp32"
        self.reads = [self.router] + (self.shared.reads if self.shared is not None else []) + \
            ([self.shared_gate] if self.shared_gate is not None else [])

    @staticmethod
    def experts_prefix(prefix, spec):
        """The checkpoint prefix of the routed experts of the layer whose FFN block reads `prefix` by `spec`."""
        return prefix + spec.get("experts", "experts.")

    @staticmethod
    def ahead(m, layer, prefix, spec):
        """(the layer's experts slot id, the key its kept store has) for an experts plugin that restores stores, before
        the layer's block is made, so the plugin can read the stores ahead of the loads (restore_ahead); None where
        load_experts would not restore one."""
        if layer not in m.expert_ids:
            return None
        device = "cpu" if getattr(m.experts, "host_loads", False) else m.device
        key = _kept_key(m, layer, MoE.experts_prefix(prefix, spec), moe_count(m),
                        spec.get("gate_up") == "interleaved", device)
        return None if key is None else (m.expert_ids[layer], key)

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
        return _kept_key(self.m, self.layer, self.prefix, self.count, self.interleaved, device)

    def _load_experts(self, device):
        m, torch = self.m, self.m.torch
        fused = self.prefix + "gate_up_proj"
        if fused in m.ck:
            gate_up, down = m.ck.get(fused, device), m.ck.get(self.prefix + "down_proj", device)
            if gate_up.shape[1] == m.hidden != gate_up.shape[2]:   # stored [experts][hidden][2 * inter]: transposed
                gate_up, down = gate_up.transpose(1, 2), down.transpose(1, 2)
            # A draft layer's 16-bit stacks beside experts the slot holds in a format they re-encode to (nvfp4,
            # fp8:channel): re-encoded, as a draft layer's experts stored one matrix apart are (the stored target
            # verifies every draft).
            want = m.expert_format if self.layer == m.layers else None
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
        want = m.expert_format if self.layer == m.layers else None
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
        if not (m.offload or getattr(m, "phased_experts", False)):
            return None
        split = next((first for first, _, prompt in ctx.groups if prompt), None)
        return split if ctx.prompt and split and not getattr(ctx.batch, "prompt", False) else None

    def routed(self, h, ids, weights, ctx, epilogue=None, route=None):
        """The experts' block of rows h over their routes (FP32), through the experts slot; with an epilogue the
        experts plugin took (Context.experts_fuse), one call over every row, out the epilogue's. route: _route's (ids
        and weights then None), the experts slot routing the rows itself."""
        torch, m = self.m.torch, self.m
        split = self._split(ctx)
        extra = {} if epilogue is None else {"epilogue": epilogue}
        if route is not None:
            extra["route"] = route
        if split:
            return torch.cat([m.experts.forward(self.slot, h[:split], ids[:split], weights[:split], prompt=False),
                              m.experts.forward(self.slot, h[split:], ids[split:], weights[split:], prompt=True)])
        if m.offload or getattr(m, "phased_experts", False):
            # Each token's row for the cache's per-row reads and hits, which a round's count_round hands to its
            # requests: a round's rows only (a step's rows are not round slots, and their counts would wait in the
            # cache for the next round's requests).
            return m.experts.forward(self.slot, h, ids, weights, prompt=ctx.prompt,
                                     rows=ctx.batch.rows_t if ctx.batch.round else None, **extra)
        return m.experts.forward(self.slot, h, ids, weights, **extra)

    def shared_rows(self, h, ctx):
        """The shared expert's rows of h and its gate's logits (None without a gate): the layer's work that reads h
        alone, which a decode step runs beside the router and the routed experts (Context.beside)."""
        shared = self.shared.forward(h, ctx)
        return shared, (ctx.mm(h, self.shared_gate) if self.shared_gate is not None else None)

    def forward(self, h, ctx):
        m = self.m
        beside = ctx.beside(self.shared_rows, h, ctx) if self.shared is not None else None
        logits = ctx.mm(h, self.router)
        route = self._route(logits, h.dtype, ctx)
        ids, weights = (None, None) if route is not None else self.routes(logits, h.dtype)
        if beside is not None and not self._split(ctx) and ctx.experts_fuse(self.slot, "gated_add"):
            # routed + sigmoid(logits) * shared in the experts' combine (crit_plugins.fused: the norms' gated_add's
            # bits, one launch less), the shared rows joined as the combine needs them; a step whose rows the experts
            # take in two calls (decode rows and prompt chunks apart) adds them after. Where the call after the block
            # takes routes (ctx.takes_routes: a streams residual's stream_add_norm), the experts hand them over
            # uncombined and that call combines them in its own launch, the same bits again (one launch less still)
            activation = "none" if self.shared_gate is None else "sigmoid"
            takes = getattr(ctx, "takes_routes", False) and not ctx.prompt
            hook = "routes" if takes and ctx.experts_fuse(self.slot, "routes") else "gated_add"
            return self.routed(h, ids, weights, ctx, epilogue=(hook, beside.join, activation, h.dtype),
                               route=route)
        routed = self.routed(h, ids, weights, ctx, route=route)
        if beside is None:
            return routed.to(h.dtype)
        shared, logits = beside.join()
        fused = getattr(m.norms, "gated_add", None)
        if fused is not None:   # routed + sigmoid(logits) * shared in FP32, rounded: one launch, torch's bits
            return fused(routed, shared, logits, activation="none" if logits is None else "sigmoid", out_dtype=h.dtype)
        gate = None if logits is None else sigmoid(logits.float())   # the CPU's too a value's own (blocks.py)
        shared = shared.float()
        return (routed + (shared if gate is None else gate * shared)).to(h.dtype)

    def _route(self, logits, dtype, ctx):
        """The experts slot's route= for a decode call that hands it the router's logits instead of routes (its plugin
        routes them in its own launch where the call allows it, by the router plugin's rule bit for bit:
        topk-router's device_rule, grouped-experts' takes_routes), else None: a prompt call, rows the experts take
        through a cache (offload), or a router or experts plugin without the device form. Its fallback is routes()."""
        m = self.m
        if (ctx.prompt or m.offload
                or not getattr(m.experts, "takes_routes", False) or not getattr(m.router, "typed", False)
                or not hasattr(m.router, "device_rule")):
            return None
        found = m.router.device_rule(logits, self.top, bias=self.bias,
                                     weights_dtype=None if self.fp32_weights else dtype)
        if found is None:
            return None
        bias, rule = found
        return logits, bias, rule, self.top, lambda: self.routes(logits, dtype)

    def routes(self, logits, dtype):
        """(ids, weights FP32) of the router's rows: the weights at the hidden dtype, as most references round them
        (or FP32, the spec's weights), in the router's launch where its plugin reads the rows' dtype and rounds
        (typed), else with torch's casts around it: the same bits."""
        m = self.m
        if getattr(m.router, "typed", False):
            return m.router.select(logits, self.top, bias=self.bias,
                                   weights_dtype=None if self.fp32_weights else dtype)
        ids, weights = m.router.select(logits.float(), self.top, bias=self.bias)
        return ids, weights if self.fp32_weights else weights.to(dtype).float()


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
        self.reads = list(self.dense.reads)   # the layer's normed input goes to the MLP alone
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
        scored = (m.norms.rms_norm(r, self.unit, m.eps).float() * self.route_scale).to(r.dtype)
        ids, weights = m.router.select(ctx.mm(scored, self.router).float(), self.top, bias=self.bias)
        weights = weights.float() * self.expert_scale[ids]
        routed = self.routed(m._norm(r, self.norm_in), ids, weights, ctx)
        return (dense.float() + m._norm(routed.to(r.dtype), self.norm_out).float()).to(h.dtype)


MoE.router_rule = staticmethod(router_rule)   # what the model checks the router plugin's options against
BLOCKS = {"moe": MoE, "parallel-moe": ParallelMoE}
