"""The gated MLP: SiLU or tanh-GELU gate by the config's activation.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `swiglu`
and composes the block swiglu a layout names (README.md)."""


class SwiGLU:
    """The dense gated MLP: act(gate) * up through one stacked gate|up matrix, then down. The gate is the model's
    activation (ComposedModel.activation, the config's hidden_act or hidden_activation): SiLU (SwiGLU), or GELU in
    its tanh form; a gate with caps (ComposedModel.caps: softcapped_silu, clamped_silu) by crit_plugins.primitives'
    formula in FP32, unfused."""

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        self.gate_up = m.matrices.load([prefix + "gate_proj", prefix + "up_proj"], "gate_up")
        self.down = m.matrices.load([prefix + "down_proj"], "down")
        self.reads = [self.gate_up]

    def forward(self, h, ctx):
        m = self.m
        if m.activation not in ("silu", "gelu_tanh"):   # a gate with caps: the table's formula in FP32
            from crit_plugins.primitives import gate_product
            both = ctx.mm(h, self.gate_up)
            gate, up = both.float().chunk(2, dim=-1)
            return ctx.mm(gate_product(m.activation, gate, up, m.caps).to(both.dtype), self.down)
        quantize = ctx.quantize(self.down)
        # The gated product in the down projection's own launch where it takes it, else in the gate|up product's
        # (crit_plugins.fused): the same bits, one launch less
        hook = "silu_mul" if m.activation == "silu" else "gelu_tanh_mul"
        if not quantize and not ctx.fuses(self.down, hook) and ctx.fuses(self.gate_up, "act_mul"):
            activation = "silu" if m.activation == "silu" else "gelu_tanh"
            return ctx.mm(ctx.mm(h, self.gate_up, epilogue=("act_mul", activation)), self.down)
        both = ctx.mm(h, self.gate_up)
        if not quantize and ctx.fuses(self.down, hook):
            return ctx.mm(both, self.down, prologue=hook)
        gated = m.norms.silu_mul(both, **quantize) if m.activation == "silu" else \
            m.norms.gelu_mul(both, approximate="tanh", **quantize)
        return ctx.mm(gated, self.down)


BLOCKS = {"swiglu": SwiGLU}
