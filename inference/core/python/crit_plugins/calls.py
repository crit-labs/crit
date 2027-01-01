"""The slot functions the step program records (crit_plugins.program), by what each of them gives.

CALLS[slot, name] has the function's own signature and says what a call gives without making it: (given, outs, written),
or None for a call that is launched at once (its output has a place already: out=; an argument the table does not know).

    given     the arguments by name: what the joins read (crit_plugins.joins)
    outs      each output's (shape, dtype, certain), None for an output the call leaves out; a shape of None: only the
              launch tells it. certain: whether the dtype is known before the launch
    written   the argument the call advances in place, which it returns after the outs; None for most

A slot's plugin may leave out a function that others, or torch, can compute (OPTIONAL): Core has its arithmetic, the
bits of the plugins' own, so a block calls it whatever plugin fills the slot.
"""
import torch

from .values import Value, stand_in

CALLS = {}
OPTIONAL = {}


def _records(slot):
    def add(function):
        CALLS[slot, function.__name__] = function
        return function
    return add


def expected(x):
    """(dtype, whether it is certain) of rows x."""
    if type(x) is Value:
        return stand_in(x).dtype, x._sure or x._cell.tensor is not None
    return x.dtype, True


def _like(x, dtype=None, shape=None):
    shape = x.shape if shape is None else torch.Size(shape)
    return (shape, dtype, True) if dtype is not None else (shape, *expected(x))


def _given(found, outs, written=None):
    """An entry's answer, or None where the caller passed what the table does not record."""
    if found.pop("more", None) or found.get("out") is not None or found.get("gate_out") is not None:
        return None
    return found, outs, written


# -- norms ----------------------------------------------------------------------------------------------------------------
@_records("norms")
def rms_norm(x, weight, eps, offset=0.0, residual=None, out_dtype=None, out=None, quantize=None, bias=None, **more):
    return _given(locals(), [_like(x if residual is None else residual, out_dtype)], residual)


@_records("norms")
def rms_norm_heads(x, weight, eps, offset=0.0, out_dtype=None, out=None, **more):
    return _given(locals(), [_like(x, out_dtype)])


@_records("norms")
def rms_norm_rope(x, weight, eps, positions, freqs, offset=0.0, rotary_dim=None, style="half", scale=1.0,
                  out_dtype=None, out=None, **more):
    return _given(locals(), [_like(x, out_dtype)])


@_records("norms")
def rope(x, positions, freqs, rotary_dim=None, style="half", scale=1.0, out_dtype=None, out=None, **more):
    return _given(locals(), [_like(x, out_dtype)])


@_records("norms")
def gated_rms_norm(x, z, weight, eps, offset=0.0, activation="silu", out_dtype=None, out=None, quantize=None,
                   first=False, **more):
    return _given(locals(), [_like(x, out_dtype)])


@_records("norms")
def l2_norm(x, eps=1e-6, out_dtype=None, out=None, **more):
    return _given(locals(), [_like(x, out_dtype)])


def _gated(x, up, out_dtype):
    return [_like(x, out_dtype, x.shape if up is not None else (*x.shape[:-1], x.shape[-1] // 2))]


@_records("norms")
def silu_mul(x, up=None, layout="halves", out_dtype=None, out=None, quantize=None, **more):
    return _given(locals(), _gated(x, up, out_dtype))


@_records("norms")
def gelu_mul(x, up=None, layout="halves", approximate="none", out_dtype=None, out=None, quantize=None, **more):
    return _given(locals(), _gated(x, up, out_dtype))


@_records("norms")
def sigmoid_mul(x, gate, out_dtype=None, out=None, quantize=None, **more):
    return _given(locals(), [_like(x, out_dtype, gate.shape)])


@_records("norms")
def relu_square(x, out_dtype=None, out=None, quantize=None, cap=0.0, **more):
    return _given(locals(), [_like(x, out_dtype)])


@_records("norms")
def stream_sum(x, gate=None, activation="none", scale=1.0, out_dtype=None, out=None, quantize=None, **more):
    return _given(locals(), [_like(x, out_dtype, (x.shape[0], x.shape[-1]))])


@_records("norms")
def stream_add(streams, x, weights=None, keep=None, **more):
    return _given(locals(), [], streams)


@_records("norms")
def softplus_decay(x, bias, rate, gate=None, out_dtype=None, out=None, gate_out=None, **more):
    decay = _like(x, out_dtype or torch.float32)
    return _given(locals(), [decay] if gate is None else [decay, decay])


@_records("norms")
def silu_gates(x, rank, divisor=1.0, scale=1.0, out_dtype=None, quantize=None, **more):
    columns = x.shape[-1]
    return _given(locals(), [_like(x, out_dtype, (x.shape[0], rank)),
                             None if columns == rank else _like(x, torch.float32, (x.shape[0], columns - rank))])


@_records("norms")
def gated_add(x, y, gate=None, activation="none", out_dtype=None, out=None, **more):
    return _given(locals(), [_like(x, out_dtype)])


# -- the other slots --------------------------------------------------------------------------------------------------------
def product(x, matrix, groups, out_dtype, rows, prompt):
    """What Program.matmul gives: the projections' matmul over the step's row groups. rows: the matrix's outputs, None where
    unknown; prompt: the step has prompt rows, whose product's dtype is their plugin's choice."""
    dtype, certain = expected(x)
    if out_dtype is not None:
        dtype, certain = out_dtype, True
    elif prompt and any(prompt for _, _, prompt in groups):
        certain = False
    shape = None if rows is None else torch.Size((x.shape[0], rows))
    return {"x": x, "matrix": matrix, "groups": groups, "out_dtype": out_dtype}, [(shape, dtype, certain)], None


@_records("attention")
def forward(layer, queries, pool, batch, scale=None, lse=False, **options):
    return None if lse else (locals(), [(None, None, False)], None)


def _experts(layer, x, ids, weights, prompt=None, rows=None, **more):
    return _given(locals(), [_like(x, torch.float32)])


CALLS["experts", "forward"] = _experts


@_records("router")
def select(logits, top, bias=None, weights_dtype=None, **more):
    shape = (logits.shape[0], top)
    return _given(locals(), [_like(logits, torch.int64, shape), _like(logits, torch.float32, shape)])


# -- Core's own arithmetic, for a plugin without the function -----------------------------------------------------------------
def _optional(slot, takes=None):
    def add(function):
        name = function.__name__.strip("_")
        OPTIONAL[slot, name] = function, takes or (lambda plugin: hasattr(plugin, name))
        return function
    return add


@_optional("norms")
def _gated_add(norms, x, y, gate=None, activation="none", out_dtype=None, out=None):
    """x + activation(gate) * y in FP32, rounded once. The CPU's sigmoid by its formula: torch's own computes a call's last
    values by another, so a row's would follow the row count."""
    y = y.float()
    if activation != "none":
        if activation != "sigmoid":
            raise ValueError(f"gated_add: activation {activation!r} without the norms plugin's own (sigmoid or none)")
        gate = gate.float()
        gate = torch.sigmoid(gate) if gate.is_cuda else 1.0 / (1.0 + torch.exp(-gate))
    found = (x.float() + (y if gate is None else gate.view(-1, 1) * y)).to(out_dtype or x.dtype)
    return found if out is None else out.copy_(found)


@_optional("norms")
def _silu_gates(norms, x, rank, divisor=1.0, scale=1.0, out_dtype=None, **quantize):
    """(silu(x[:, :rank] / divisor), scale * sigmoid(x[:, rank:] / divisor) in FP32 or None): silu(v) is v * sigmoid(v),
    the plugin's product."""
    down = x[:, :rank].float() / divisor
    act = norms.sigmoid_mul(down, down, out_dtype=out_dtype or x.dtype, **quantize)
    if x.shape[-1] == rank:
        return act, None
    raw = x[:, rank:].float() / divisor
    return act, norms.sigmoid_mul(torch.full_like(raw, scale), raw, out_dtype=torch.float32)


@_optional("router", takes=lambda plugin: getattr(plugin, "typed", False))
def _select(router, logits, top, bias=None, weights_dtype=None):
    """A router that reads FP32 logits and gives FP32 weights: the casts around it."""
    ids, weights = router.select(logits.float(), top, bias=bias)
    return ids, weights if weights_dtype is None else weights.to(weights_dtype).float()
