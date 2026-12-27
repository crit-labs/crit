"""How a composed model's blocks join its residual: the layout's `residual` names one of these.

    pre-norm   one residual stream: an RMSNorm before each block, the block's output added to the stream (the norm
               after a block's output and its add are one call of the norms slot), a final norm before the head
    sandwich   one residual stream with a norm on either side of each block: the stream's norm goes into the block,
               the block's output is normed again and then added, and the stream is scaled once a layer where the
               checkpoint stores a scalar for it; a final norm before the head
    streams    several residual streams (hyper-connections): each block reads one row mixed from the streams' norms by
               weights the streams compute themselves, and its output is added to every stream by weights of its
               own; a last mix, without a block, gives the row the head reads

A residual makes the per-layer parameters a decoder layer keeps beside its mixer and FFN (`layer`), runs the layers
over a step's rows (`forward`: the head's rows and the draft feature, what a draft layer reads of the target), and
runs the checkpoint's draft layer (`draft`, `draft_input`, `draft_keys`, `draft_forward`). Every reduction is the
norms slot's and every matmul goes through the step's row groups, so a row's bits never depend on the rows beside it.

The layers run one at a time over a state the residual defines: `begin(layers, x, ctx)` gives the state of the
embedding rows before the first layer, `advance(layers, i, state, ctx)` the state after layer i, `end(layers, state,
ctx)` the head's rows and the draft feature, and `forward` is the three in turn. The state is a tuple of tensors of
one row a token (None for what the first layer has not made yet), which is all a layer leaves the next: a prompt span
run layer by layer (passes.py) keeps each chunk's state between its layers and gets the bits of the chunk run through
every layer at once. `carry(itemsize)` is the state's bytes a token, for the memory such a span plans.

The residuals are model techniques (models/techniques/residuals), which blocks.library() finds among the plugin's
sources; a layout without a `residual` runs pre-norm.

A drafter technique that reads the target's rows on entry to some layer applications (its `taps`) gets them from any
residual through the functions below, which the core runs instead of the residual's own where the model has taps: the
state carries the tapped rows after the residual's own (one more tensor, so a layer-by-layer prompt keeps them as it
keeps the rest), and the feature is the tapped rows, then the head's rows. A residual gives its running row with
`row(state)` (the row a layer reads on entry: pre-norm's stream, sandwich's and block-attention's row); one that keeps
no single row (several streams) gives the row the layer reads as it runs it (`advance_tapped`), or none, and a
drafter that taps refuses it.

A looped decoder's seam (loop.py) goes through the same functions: it runs where a pass of the loop starts or ends,
on the residual's state, and its tensors travel between the residual's own and the tapped rows. A residual whose
running row a seam may change gives `replace(layers, i, row)`, its state before layer i with that row (i ==
len(layers): before the end); one whose layers take a seam's rows inside says `joins` and takes `join` in advance().
"""
DEFAULT = "pre-norm"


def tapped_row(model, state):
    row = getattr(model.residual, "row", None)
    if row is None:
        raise ValueError(f"model-template: the drafter reads the target's rows on entry to layers "
                         f"{list(model.taps)}, and the {model.residual.name} residual keeps no single row")
    return row(state)


def _plain(model):
    """Whether the residual's own state is all a layer leaves the next: no taps, and no seam between passes."""
    return not model.taps and (model.loop is None or model.loop.seam is None)


def _parts(model, state):
    """(the residual's state, the seam's tensors, the tapped rows) of a state."""
    seam = model.loop.seam if model.loop is not None else None
    end = len(state) - (1 if model.taps else 0)
    own = end - (seam.tensors if seam is not None else 0)
    return tuple(state[:own]), tuple(state[own:end]), state[end] if model.taps else None


def _joined(model, state, held, taps):
    return tuple(state) + tuple(held) + ((taps,) if model.taps else ())


def _crossed(model, layers, i, state, held, ctx):
    """The residual's state and the seam's tensors once the seam ran where a pass ends or starts ahead of layer i."""
    if model.loop is not None and model.loop.seam is not None:
        for crossing in model.loop.crossings.get(i, ()):
            state, held = model.loop.seam.cross(layers, state, held, crossing, ctx)
    return state, held


def begin(model, layers, x, ctx):
    """The state before layer 0: the residual's, and nothing yet of the seam's tensors and the tapped rows."""
    state = model.residual.begin(layers, x, ctx)
    if _plain(model):
        return state
    seam = model.loop.seam if model.loop is not None else None
    return _joined(model, state, (None,) * (seam.tensors if seam is not None else 0), None)


def advance(model, layers, i, state, ctx):
    """The state after layer i: the residual's, the seam's tensors where a pass started or ended ahead of the layer,
    and the entry row of a tapped layer beside the rows before it (the row the layer before left: a tap ahead of a
    seam)."""
    if _plain(model):
        return model.residual.advance(layers, i, state, ctx)
    inner, held, taps = _parts(model, state)
    tapped = i in model.taps
    if tapped and not hasattr(model.residual, "advance_tapped"):
        # A copy of the first tapped row: the residual may add into its stream in place (a fused add and norm) once
        # the layer has run, and the tap is the row on entry (each later row is copied by the cat).
        row = tapped_row(model, inner)
        taps = row.clone() if taps is None else model.torch.cat([taps, row], dim=-1)
    inner, held = _crossed(model, layers, i, inner, held, ctx)
    if tapped and hasattr(model.residual, "advance_tapped"):
        # a residual that keeps no single row (several streams) gives the row layer i reads as it runs the layer
        inner, row = model.residual.advance_tapped(layers, i, inner, ctx)
        taps = row.clone() if taps is None else model.torch.cat([taps, row], dim=-1)
    elif model.loop is not None and model.loop.joins:
        inner = model.residual.advance(layers, i, inner, ctx, join=model.loop.seam.join(layers[i], i, held, ctx))
    else:
        inner = model.residual.advance(layers, i, inner, ctx)
    return _joined(model, inner, held, taps)


def end(model, layers, state, ctx):
    """(h, feature): the head's rows, and the draft feature (with taps: the tapped rows, then the head's rows)."""
    if _plain(model):
        return model.residual.end(layers, state, ctx)
    inner, held, taps = _parts(model, state)
    inner, _ = _crossed(model, layers, len(layers), inner, held, ctx)
    h, feature = model.residual.end(layers, inner, ctx)
    return h, model.torch.cat([taps, h], dim=-1) if model.taps else feature


def forward(model, layers, x, ctx):
    """(h, feature) of the embedding rows x through every layer."""
    if _plain(model):
        return model.residual.forward(layers, x, ctx)
    state = begin(model, layers, x, ctx)
    for i in range(len(layers)):
        state = advance(model, layers, i, state, ctx)
    return end(model, layers, state, ctx)


def carry(model, itemsize):
    """The state's bytes a token: the residual's, the seam's and the tapped rows."""
    seam = model.loop.seam if model.loop is not None else None
    return (model.residual.carry(itemsize) + (seam.carry(itemsize) if seam is not None else 0)
            + len(model.taps) * model.hidden * itemsize)


def tensors(model):
    """The most tensors a state holds: the residual's two, the seam's and the taps', and room for four at least."""
    seam = model.loop.seam if model.loop is not None else None
    return max(4, 2 + (seam.tensors if seam is not None else 0) + 1)


def _vector(model, name):
    return model.ck.get(name, model.device).float()
