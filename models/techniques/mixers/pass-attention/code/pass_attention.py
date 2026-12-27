"""Attention of a loop's later passes: a token reads the keys and values the loop's first pass kept of every position and, behind a window, its own pass's, the two mixes joined by a gate.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `pass_attention`
and composes the block pass-attention a layout names for the later passes of its loop (README.md)."""
from ..attention.attention import Attention
from ..template.blocks import _tensor, row_sum, sigmoid


class PassAttention(Attention):
    """The attention block of a looped layer's later passes, whose keys and values of the whole text are the first
    pass's (loop.py: Loop.first). A pass writes its own rows into a window's ring and reads twice with one set of
    queries, the first pass's rows and its own last `window` ones,

        out = o_proj(g * first + (1 - g) * own),   g = sigmoid(w_h . q_h + b_h)   a head h, q_h its rotated query

    so a loop's cache grows with the text once, whatever its passes. The layer kind's own entry (attention's) runs the
    first pass; a layout names this one under its loop's `later`, with the `window`. Tensors beside attention's:
    pass_gate.weight [heads][head_dim] and pass_gate.bias [heads]."""
    trees = spans = False

    def __init__(self, model, layer, prefix, spec):
        super().__init__(model, layer, prefix, spec)
        first = model.loop.first[layer] if model.loop is not None else layer
        if first == layer or not self.window:
            raise ValueError("model-template: pass-attention is the mixer of a loop's later passes (the layout's "
                             "loop.later), behind a window of its own")
        self.first = first
        whole = model._window(first)
        self.whole, self.first_pool = whole, ("kv", whole) if whole else "kv"
        self.beside = (self.first_pool,)   # beside its own pool: what a prompt's pass reserves for the layer
        self.pass_gate = _tensor(model, prefix + "pass_gate.weight").float()
        self.pass_bias = _tensor(model, prefix + "pass_gate.bias").float()
        if tuple(self.pass_gate.shape) != (self.heads, self.head_dim):
            raise ValueError(f"model-template: {prefix}pass_gate.weight is {list(self.pass_gate.shape)}, a gate a head "
                             f"takes [{self.heads}, {self.head_dim}]")

    def attend(self, q, gate, pool, batch, ctx, t, dtype, **extra):
        first = self.read(self.first, q, self.m.pools[self.first_pool], batch, ctx, self.whole)
        own = self.read(self.layer, q, pool, batch, ctx, self.window)
        g = sigmoid(row_sum(q.float() * self.pass_gate) + self.pass_bias)[..., None]
        return self.output((g * first.float() + (1.0 - g) * own.float()).to(dtype), gate, ctx, t, dtype)


BLOCKS = {"pass-attention": PassAttention}
