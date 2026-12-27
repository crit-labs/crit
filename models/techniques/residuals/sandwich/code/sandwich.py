"""One residual stream, each block between two norms, a scalar a layer.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `sandwich`
and composes the residual sandwich a layout names (README.md)."""
from ..template.blocks import scaled
from ..template.residual import _vector


class Sandwich:
    """One residual stream, each block between two norms:

        x += norm(mixer(norm(x)))        input_layernorm, post_attention_layernorm
        x += norm(ffn(norm(x)))          pre_feedforward_layernorm, post_feedforward_layernorm
        x *= layer_scalar                where the layer stores one

    The stream before the FFN's norm is the context's `residual` while the FFN runs, for an FFN that reads it beside
    its normed input (a router that scores the stream itself). Layout keys (beside `block`): norms, the four norms'
    names in that order, scalar, the scalar's name (layer_scalar), and span_scalar, the name of the scalar a layer
    stores apart for the rows of a span (StepBatch.span: a canvas's; none: the same scalar)."""

    name = "sandwich"

    def __init__(self, model, spec):
        self.m = model
        self.norms = tuple(spec.get("norms", ("input_layernorm", "post_attention_layernorm",
                                              "pre_feedforward_layernorm", "post_feedforward_layernorm")))
        if len(self.norms) != 4:
            raise ValueError("model-template: a sandwich residual has four norms a layer: before and after the mixer, "
                             "before and after the FFN")
        self.scalar, self.span_scalar = spec.get("scalar", "layer_scalar"), spec.get("span_scalar")
        self.width = model.hidden
        self.final = None

    def anchor(self):
        return self.norms[0] + ".weight"

    def names(self, prefix):
        return [prefix + "norm.weight"]

    def load(self, prefix):
        self.final = _vector(self.m, prefix + "norm.weight")

    def layer(self, p):
        m = self.m
        scalar = self._scalar(p + self.scalar, 1.0)
        span = scalar if self.span_scalar is None else self._scalar(p + self.span_scalar, scalar)
        return tuple(_vector(m, p + name + ".weight") for name in self.norms) + (scalar, span)

    def _scalar(self, name, otherwise):
        return float(self.m.ck.get(name, "cpu").float().reshape(-1)[0]) if name in self.m.ck else otherwise

    def carry(self, itemsize):
        """The state's bytes a token: the stream."""
        return self.m.hidden * itemsize

    def begin(self, layers, x, ctx):
        if any(layer.before for layer in layers):
            raise ValueError("model-template: a sandwich residual has no rows added before a layer (the layout's "
                             "`before` blocks join residual streams)")
        return (x,)

    def _added(self, x, y, weight):
        """The stream with a block's normed output added: summed in FP32, rounded once to the stream's dtype."""
        m = self.m
        return m.norms.gated_add(x, m._norm(y.to(x.dtype), weight), out_dtype=x.dtype)

    def row(self, state):
        """The row a layer reads on entry (the stream), which a drafter technique may tap (residual.py)."""
        return state[0]

    def replace(self, layers, i, x):
        """The state before layer i with the stream x (a loop's seam changed it: residual.py)."""
        return (x,)

    def advance(self, layers, i, state, ctx):
        layer = layers[i]
        before, after, pre, post, scalar, span = layer.res
        if getattr(ctx.batch, "span", False):
            scalar = span
        x = state[0]
        x = self._added(x, layer.mixer.forward(self.m._norm(x, before), ctx), after)
        ctx.residual = x
        x = self._added(x, layer.ffn.forward(self.m._norm(x, pre), ctx), post)
        ctx.residual = None
        if scalar != 1.0:
            x = scaled(x, scalar)
        return (x,)

    def end(self, layers, state, ctx):
        h = self.m._norm(state[0], self.final)
        return h, h

    def forward(self, layers, x, ctx):
        """(h, feature) of the embedding rows x through every layer: the final-normed rows."""
        state = self.begin(layers, x, ctx)
        for i in range(len(layers)):
            state = self.advance(layers, i, state, ctx)
        return self.end(layers, state, ctx)

    def draft_stored(self, p):
        return False   # a draft layer over this residual is not composed yet


RESIDUALS = {Sandwich.name: Sandwich}
