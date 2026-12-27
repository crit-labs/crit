"""Fused calls: a projection that does its neighbour's element-wise work in its own launch, so a decode layer runs one
kernel where it ran two.

A decode step multiplies a few rows by each matrix, and each product sits between small element-wise kernels: a
gated product makes its input (silu(gate) * up before a down projection), a low-rank mix's activation and gates
finish its output. Each of those kernels reads and writes a few kilobytes, so a layer's time goes to the launches
and the gaps between them, not to the work. A fusable kernel (kernels/TEMPLATES.md, "Kernels that fuse") is a core
loop between a prologue, which makes its operand as it loads it, and an epilogue, which finishes its outputs where
they are complete; each hook is the kernel core's one definition of what the separate kernel computes, applied to the
same rounded values, so a fused call gives every output the bits the separate calls give. A fused call is therefore
no numerics choice and no exactness level: the engine is the same engine with fewer launches.

The plugins on either side do not know each other; the step program between them asks both (crit_plugins.joins), as it
does for rows handed over quantized (crit_plugins.quantized):

- The producer, a norms plugin, lists in `fusable` (a tuple of HOOKS names) the calls whose arithmetic is the kernel
  core's definition (crit_kcore.epilogue), so a consumer's hook of that name gives its bits. A plugin computing the
  same operation another way (torch's own silu) lists nothing: a hook would give other bits than its call.
- The consumer, a projections plugin with the fact `projections:fused`, says per call whether it takes a hook,
  `fuses(matrix, hook, rows, prompt) -> bool`, and takes it as `matmul(x, matrix, prompt=..., prologue=NAME)` or
  `matmul(x, matrix, prompt=..., epilogue=(NAME, *arguments))`, refusing a call fuses() declines. A hook whose
  arguments' shape the consumer must know first is asked as (NAME, *shape) (SHAPED: stream_sum's streams); its
  arguments' tensors of the call's rows (ROW_ARGUMENTS) are cut with the rows where a product runs over row groups.
- The step program fuses where the hook is in the norms plugin's `fusable` and every call of the step's row groups
  takes it, and otherwise makes the separate calls. A fused call hands its rows over as they are: where a matrix that
  multiplies them would quantize them in a launch of its own and the norms call can write them quantized
  (crit_plugins.quantized), fusing trades one launch for another, and the calls stay apart. A projections plugin's
  option that turns its hooks off (an option such as `fusion off`) measures what the fusion is worth in an ablation.

HOOKS names each hook, where it sits and what the fused call computes, in the norms slot's words.

An experts plugin finishes its block the same way: its last launch, the combine of each token's routes, may do the
element-wise work that joins the block's rows to other rows (EXPERT_HOOKS). The producer is again the norms plugin
(`fusable`), the consumer an experts plugin with the fact `experts:fused`, which says per call whether it takes a hook,
`fuses(layer, hook, prompt) -> bool`, and takes it as `forward(..., epilogue=(NAME, *arguments))`.

An experts plugin may also hand its block's routes over uncombined (EXPERT_HOOKS' routes): its forward returns a
Routes, and the norms call that joins the block's rows to the residual combines them in its own launch (a routed
stream_add_norm) with the combine's bits, so the combine runs no launch of its own. The producer is the experts
plugin, the consumer the norms plugin, which lists `routes` in `fusable` where its stream_add_norm takes a Routes for
its row; a caller that needs the rows themselves (anything but that call) asks `routes.join()`, the experts' own
combine. The step program asks for routes only where that norms call reads the row.

An attention plugin finishes a gated attention's output the same way (ATTENTION_HOOKS: each head's output times
sigmoid of its gate, which the norms' sigmoid_mul computes apart): the consumer has the fact `attention:fused`, says
per phase whether its forward takes a hook, `fuses(hook, prompt) -> bool`, and takes it as `forward(...,
epilogue=(NAME, *arguments))`.
"""

HOOKS = {
    "silu_mul": ("prologue", "x [tokens][2K], gates then values (the halves layout): the product of "
                             "norms.silu_mul(x) and the matrix"),
    "gelu_mul": ("prologue", "as silu_mul, with norms.gelu_mul(x) (erf)"),
    "gelu_tanh_mul": ("prologue", "as silu_mul, with norms.gelu_mul(x, approximate='tanh')"),
    "silu_gates": ("epilogue", "epilogue=('silu_gates', rank, divisor, scale) -> (y, w): "
                               "norms.silu_gates(the product, rank, divisor, scale), y BF16, w FP32 or None at rank "
                               "== the matrix's rows"),
    "act_mul": ("epilogue", "epilogue=('act_mul', activation) -> y [tokens][rows / 2] BF16: the gated product of the "
                            "product's halves (gates | values, a gate|up stack): norms.silu_mul (activation silu) or "
                            "gelu_mul (gelu; gelu_tanh: approximate='tanh') of the product"),
    "stream_sum": ("epilogue", "epilogue=('stream_sum', x, activation, scale) -> y [tokens][dim] x's dtype (BF16): "
                               "norms.stream_sum(x [tokens][streams][dim], gate=the product as [tokens][streams][dim], "
                               "activation, scale, out_dtype=x.dtype); asked as ('stream_sum', streams)"),
    "softplus_decay": ("epilogue", "epilogue=('softplus_decay', bias, rate) -> (decay, beta), each [tokens][rows / 2] "
                                   "FP32: norms.softplus_decay(a, bias, rate, gate=b) of the product's halves b | a "
                                   "(a gated-delta layer's b|a stack: its decay and beta)"),
}

# The hooks asked with their arguments' shape: fuses(matrix, (NAME, *shape), ...).
SHAPED = {"stream_sum": "(streams,)"}

# The epilogue arguments that are tensors of the call's rows, by their place in the epilogue tuple (its NAME at 0):
# a product over row groups cuts them with the rows; every other argument (softplus_decay's bias and rate, one value
# a column) goes to each group's call whole.
ROW_ARGUMENTS = {"stream_sum": (1,)}

# An experts plugin's epilogues (its forward's epilogue=), in the norms slot's words.
EXPERT_HOOKS = {
    "gated_add": ("epilogue", "epilogue=('gated_add', rows, activation, out_dtype) -> [tokens][hidden] out_dtype: "
                              "norms.gated_add(the block's FP32 rows, y, gate, activation, out_dtype) with (y, gate) = "
                              "rows(), called when the block needs them (another stream's work is waited for there), "
                              "activation none or sigmoid (gate None: the rows plus y)"),
    "routes": ("handoff", "epilogue=('routes', rows, activation, out_dtype) -> Routes: the block's routes "
                          "uncombined, with gated_add's rows and gate (rows(), as gated_add's) and its activation, "
                          "which norms.stream_add_norm(streams, routes, ...) combines in its launch: the bits of the "
                          "experts' combine with that gated add, rounded to out_dtype, then stream_add_norm"),
}


class Routes:
    """An experts block's routes handed over uncombined (EXPERT_HOOKS' routes): y FP32 [tokens * top][hidden] (each
    route's rows, a token's routes together in route order), ids [tokens][top], weights FP32 [tokens][top], slots (an
    int32 slot table, or None) and experts (the id bound): the combine sums fmaf(weight, y row, sum) in route order over
    the routes whose id is in 0 .. experts - 1 (and slots[id] >= 0); then the gated add of rows (gate, activation), the
    result in dtype. `parts()` gives the tuple the norms plugin's routed calls take; `join()` the combined rows by the
    experts plugin's own combine (the same bits), for any caller but the fused norm. y may be the experts' workspace,
    which their next call overwrites: a Routes is used before the experts slot runs again."""

    __slots__ = ("y", "ids", "weights", "slots", "experts", "rows", "gate", "activation", "dtype", "_join")

    def __init__(self, y, ids, weights, slots, experts, rows, gate, activation, dtype, join):
        self.y, self.ids, self.weights, self.slots, self.experts = y, ids, weights, slots, experts
        self.rows, self.gate, self.activation, self.dtype, self._join = rows, gate, activation, dtype, join

    @property
    def shape(self):
        return (self.ids.shape[0], self.y.shape[-1])

    def parts(self):
        return (self.y, self.ids, self.weights, self.slots, self.experts, self.rows, self.gate, self.activation,
                self.dtype)

    def join(self):
        return self._join()


def joined(rows):
    """rows themselves: a Routes' combined rows, anything else as it is."""
    return rows.join() if isinstance(rows, Routes) else rows


# An attention plugin's epilogues (its forward's epilogue=), in the norms slot's words.
ATTENTION_HOOKS = {
    "sigmoid_mul": ("epilogue", "epilogue=('sigmoid_mul', gate) -> the output [tokens][heads][value dim] in the "
                                "queries' dtype: norms.sigmoid_mul(the plain output, gate, out_dtype=its dtype), gate "
                                "[tokens][heads][value dim] (a gated attention's output gate)"),
}

PROLOGUES = tuple(name for name, (where, _) in HOOKS.items() if where == "prologue")
EPILOGUES = tuple(name for name, (where, _) in HOOKS.items() if where == "epilogue")


def gated_hook(activation, approximate="none"):
    """The prologue that fuses a gated product of `activation` (silu or gelu, gelu's approximate none or tanh)."""
    if activation == "silu":
        return "silu_mul"
    return "gelu_tanh_mul" if approximate == "tanh" else "gelu_mul"


def hook_name(hook):
    """The name of a hook as fuses() is asked it: NAME or (NAME, *shape). Only the model template of crit 0.29
    to 0.33 calls this, and the engines built with it keep a copy."""
    return hook if isinstance(hook, str) else hook[0]


def kernel_bits(norms, name):
    """Whether the norms' function `name` gives the bits of the kernel core's definition of it (crit_kcore), so a
    kernel that computes it in a launch of its own gives the bits of the norms' call."""
    return name in (getattr(norms, "fusable", ()) or ())


def fusable(norms, projections_facts):
    """The hooks an engine may fuse: those its norms plugin lists in `fusable`, where its projections plugin provides
    `projections:fused` (its facts); () otherwise."""
    if "projections:fused" not in projections_facts:
        return ()
    return tuple(h for h in getattr(norms, "fusable", ()) or () if h in HOOKS)


def experts_fusable(norms, experts_facts):
    """The experts' epilogues an engine may fuse: those its norms plugin lists in `fusable`, where its experts plugin
    provides `experts:fused` (its facts); () otherwise."""
    if "experts:fused" not in experts_facts:
        return ()
    return tuple(h for h in getattr(norms, "fusable", ()) or () if h in EXPERT_HOOKS)


def attention_fusable(norms, attention_facts):
    """The attention's epilogues an engine may fuse: those its norms plugin lists in `fusable`, where its attention
    plugin provides `attention:fused` (its facts); () otherwise."""
    if "attention:fused" not in attention_facts:
        return ()
    return tuple(h for h in getattr(norms, "fusable", ()) or () if h in ATTENTION_HOOKS)
