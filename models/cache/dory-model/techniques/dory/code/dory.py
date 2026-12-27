"""Dory's layers on the unit sphere (nGPT) and its loop: norm-1 rows, queries, keys and block outputs, blocks that move the row by a learned rate a channel, and passes that start from the last one's row and the row before the loop.

A model technique of the dory-model package (models/cache/README.md, a family's own pieces): its manifest mounts this
code as its source `dory`, the blocks sphere-attention and sphere-swiglu, the residual sphere and the seam reinject.

Every norm here is x / |x| with 1e-6 under the root, which is the norms slot's RMS norm at that epsilon over the row's
width, times 1 / sqrt(width). A learned scale is stored near the config's initializer_range and stands for itself
over it, times what it starts at."""
from ..core.attention.attention import Attention
from ..core.template.blocks import _tensor, scaled
from ..core.template.loop import Seam
from ..core.template.residual import _vector

EPS = 1e-6   # under the root of a row's norm


class _Unit:
    """x -> x / |x| over rows of `width` values."""

    def __init__(self, model, width):
        self.m, self.eps = model, EPS / width
        self.weight = model.torch.full((width,), width ** -0.5, dtype=model.torch.float32, device=model.device)

    def __call__(self, x):
        return self.m.norms.rms_norm(x, self.weight, self.eps)


def _over(model):
    return 1.0 / float(model.setting("initializer_range"))


class SphereAttention(Attention):
    """Grouped-query attention with norm-1 queries and keys, the rotated queries scaled a channel by the square of
    sqk (its start: sqrt(head_dim) times the stored value over initializer_range), and an output gate,

        out = o_proj(unit(mix * sigmoid(gate_proj(h) * s_gate ** 2)))    s_gate's start: hidden ** (1 / 4)

    the norm over a token's heads together. A layer type has a rotary table of its own (rope_parameters by layer
    type), which the config must state."""
    trees = spans = False

    def __init__(self, model, layer, prefix, spec):
        super().__init__(model, layer, prefix, spec)
        m = self.m
        if not m.config.rope_by_layer_type:
            raise ValueError("dory: the config states no rope_parameters by layer type, and its sliding and full "
                             "layers turn by tables of their own")
        width = self.heads * self.head_dim
        unit = _Unit(m, self.head_dim)
        self.q_norm = self.k_norm = unit.weight
        self.eps, self.unit = unit.eps, _Unit(m, width)
        self.gate_proj = m.matrices.load([prefix + "gate_proj"], "gate")
        self.q_scale = (_tensor(m, prefix + "sqk").float() * (self.head_dim ** 0.5 * _over(m))).square() \
            .view(1, self.heads, self.head_dim)
        self.gate_scale = (_tensor(m, prefix + "s_gate").float() * (m.hidden ** 0.25 * _over(m))).square()

    def qkv_rows(self, h, ctx, positions=None):
        q, k, v, _ = super().qkv_rows(h, ctx, positions)
        return scaled(q, self.q_scale), k, v, scaled(ctx.mm(h, self.gate_proj), self.gate_scale)

    def output(self, a, gate, ctx, t, dtype):
        a = self.m.norms.sigmoid_mul(a.reshape(t, -1).to(dtype), gate, out_dtype=dtype)
        y = ctx.mm(self.unit(a), self.o)
        return y if self.o_bias is None else (y.float() + self.o_bias).to(dtype)


class SphereSwiGLU:
    """The gated MLP with learned scales a channel on its gate and up rows (suv_gate, suv_up, times sqrt(hidden)) and
    the product's row at norm 1 ahead of down_proj."""

    def __init__(self, model, layer, prefix, spec):
        m = self.m = model
        if m.activation != "silu":
            raise ValueError(f"dory: the MLP's gate is SiLU, not {m.activation}")
        self.gate_up = m.matrices.load([prefix + "gate_proj", prefix + "up_proj"], "gate_up")
        self.down = m.matrices.load([prefix + "down_proj"], "down")
        parts = [_tensor(m, prefix + name).float() for name in ("suv_gate", "suv_up")]
        self.scale = m.torch.cat(parts) * m.hidden ** 0.5
        self.unit = _Unit(m, parts[0].numel())

    def forward(self, h, ctx):
        both = scaled(ctx.mm(h, self.gate_up), self.scale)
        return ctx.mm(self.unit(self.m.norms.silu_mul(both)), self.down)


class Sphere:
    """One residual stream on the unit sphere: each block reads the stream at norm 1 and moves it toward its own
    output at norm 1,

        h = unit(x);  x = h + |rate| * (unit(block(h)) - h)

    rate a channel: lambda_1 (mixer) and lambda_2 (FFN), ngpt_alpha_init times the stored value over
    initializer_range. The head reads the last row at norm 1; the checkpoint stores no norm weights."""

    name = "sphere"

    def __init__(self, model, spec):
        self.m, self.width = model, model.hidden
        self.unit = None

    def anchor(self):
        return "lambda_1"

    def names(self, prefix):
        return []

    def load(self, prefix):
        self.unit = _Unit(self.m, self.m.hidden)

    def layer(self, p):
        start = float(self.m.setting("ngpt_alpha_init")) * _over(self.m)
        return tuple((_vector(self.m, p + name) * start).abs() for name in ("lambda_1", "lambda_2"))

    def carry(self, itemsize):
        """The state's bytes a token: the stream."""
        return self.m.hidden * itemsize

    def begin(self, layers, x, ctx):
        if any(layer.before for layer in layers):
            raise ValueError("dory: the sphere residual has no rows added before a layer")
        return (x,)

    def row(self, state):
        return state[0]

    def replace(self, layers, i, x):
        return (x,)

    def _moved(self, x, rate, block, ctx):
        h = self.unit(x)
        toward = self.unit(block.forward(h, ctx))
        return self.m.torch.addcmul(h.float(), rate, toward.float() - h.float()).to(x.dtype)

    def advance(self, layers, i, state, ctx):
        layer = layers[i]
        x = self._moved(state[0], layer.res[0], layer.mixer, ctx)
        return (self._moved(x, layer.res[1], layer.ffn, ctx),)

    def end(self, layers, state, ctx):
        h = self.unit(state[0])
        return h, h

    def forward(self, layers, x, ctx):
        state = self.begin(layers, x, ctx)
        for i in range(len(layers)):
            state = self.advance(layers, i, state, ctx)
        return self.end(layers, state, ctx)

    def draft_stored(self, p):
        return False   # a draft layer over this residual is not composed


class Reinject(Seam):
    """The seam of a loop whose every pass, the first included, starts from the running row and the row before the
    loop, each at norm 1: x = unit(x) + unit(x0)."""

    name = "reinject"
    tensors = 1   # unit(x0)

    def load(self, prefix):
        self.unit = _Unit(self.m, self.m.hidden)

    def rows(self, x, held, crossing, ctx):
        if crossing.entered is None:
            return x, (None,)
        h = self.unit(x)
        if crossing.left is None:
            held = (h,)
        return (h.float() + held[0].float()).to(x.dtype), held


BLOCKS = {"sphere-attention": SphereAttention, "sphere-swiglu": SphereSwiGLU}
RESIDUALS = {Sphere.name: Sphere}
SEAMS = {Reinject.name: Reinject}
