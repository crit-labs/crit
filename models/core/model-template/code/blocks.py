"""The blocks a composed model is made of: each the arithmetic of one kind of layer part over the other slots' plugins.

A block is made once per layer, `Block(model, layer, prefix, spec)`: `model` is the ComposedModel (its matrices,
norms, pools and the slots' plugins), `prefix` the layer's tensor prefix for the block ("model.layers.3.self_attn."),
`spec` the layout's entry for it. A mixer block (attention, gated-delta) has `pool`, the key of the pool its layer
state lives in ("kv", ("kv", window), "states"), and `forward(h, ctx)`; an FFN block (swiglu, moe) has
`forward(h, ctx)`. ctx is the step's Context: the batch, positions, row groups and each pool's slots. Every matmul goes
through ctx.mm (RowGroups: exact rows), every norm, rotary position and gated product through the norms slot, so a row's
bits never depend on the rows beside it.

A block says what it computes, one call of a slot after another, and nothing of how: which calls share a launch, which
rows a norm also writes quantized and what runs on a second stream is Core's (the step program, crit_plugins.program),
the same bits whatever it decides. The rows a call gives in a run (ctx.run) that a graph keeps are Values
(crit_plugins.values), used as the tensors they stand for, which a run outside a capture gives: their views, shapes and
dtypes cost nothing, and an operation of torch's on them ends what the calls before it may be joined with, so a block
leaves arithmetic to the slots' functions where they have it. A tensor of the block's own is not indexed by one
(torch.take, index_select). Code that wants tensors and nothing else (another library's module, a kernel of the block's
own) runs through ctx.compute; the kernels model.kernel() gives do by themselves.

A block reads what varies between checkpoints from the checkpoint and its config (biases, query/key norms, the
recurrence's projection layout, shared experts, the router's rule) and what a family fixes from the layout (the norm
offset, an attention output gate). An engine adds a kind of block by passing its class to compose() under a name its
layout uses (README: adding a block).

Exactness (crit_plugins.exactness). The model plugin states the level of the arithmetic its blocks do outside the
slots (ComposedModel.exactness): a block that computes rows' numbers itself (its own products, a module of its own)
states its levels in exactness() ({"decode": level, "prompt": level}, None for a phase it computes none of), and
where it has more than one way to compute them it takes its strict path where the model's rows_alone says the engine
asks more than relaxed's floor (each row on its own, as a decode row is) and its fast path otherwise. Everything else
a block does between the slots is element-wise glue: adds, products, casts, square roots and tanh, which give a value
the same bits whatever the call holds, so it states nothing. torch's CPU sigmoid, SiLU and softplus do not (a call's
last values take another formula): glue takes sigmoid() below, and the norms slot's calls for the others.

A block that keeps state of its own beside its layer's pool declares it before anything is made, so the model plans
its bytes with every other tensor: the class method `pools(model, spec, layers)` gives [{key, kind, layers, ...}] for
the layers that run it, kind "keys" (a pool of keys only, a row a position: heads, dim, and
`sliding`, the window whose positions alone it keeps) or "window" (the last inputs of a causal
depthwise convolution: channels, kernel, dilation), which the model makes and follows through steps,
rounds and the prompt cache as it does its KV and state pools; `tables(model, prefix, spec)` gives {plan name: bytes}
for lookup tables it reads rows of, which may lie off the device. A `before` block (the layout's `before`) has
`forward(residual, ctx)` and returns the residual with its rows added."""

# The blocks, residuals and seams of crit's library whose own arithmetic between the slots is element-wise glue (Exactness
# above): they state no level, the slots' plugins state their rows'. Every other one of the library
# states its levels in exactness(), on each of its paths; tests/test_plugin.py holds each to one or the other, so a new
# block is placed here or states its levels. Drafters' rows are drafts, which the target's verify rows decide.
GLUE = frozenset({"attention", "pass-attention", "gated-delta", "swiglu", "moe", "parallel-moe", "ngram-rows", "pre-norm", "sandwich",
                  "streams", "block-attention", "pass-norm", "damp"})


class Context:
    """One forward's step: batch (StepBatch, RoundBatch or PromptBatch), positions, row groups, the slots each pool
    reserved for the batch's tokens; ids, the tokens' ids where the forward has them (a draft layer's rows have
    none), and windows, each token's ids with the ones before it (model.py, _windows), for the blocks that read them;
    shared, what the blocks of one forward compute once for all of them (a step's block lists are every indexed
    layer's)."""

    def __init__(self, model, batch, groups, slots, ids=None, windows=None):
        self.model, self.batch, self.groups, self.slots = model, batch, groups, slots
        self.ids, self.windows, self.shared = ids, windows, {}
        # A draft pass's low-rank adapters ({id(matrix): (A [in][r], scaling * B [r][out])}, BF16): the batch's `lora`
        # (solospec-drafter's draft pass), added to those matrices' products; None for every target pass
        self.lora = getattr(batch, "lora", None)
        self.residual = None   # the stream a layer's FFN output is added to (a residual that gives it: sandwich)
        # A draft tree's rows (a tree verify, the MTP head's own tree): each node's rotary position and its parent
        # column, which attention reads as ancestor masks; else the batch's positions and no tree
        tree = getattr(batch, "tree_positions_t", None)
        self.positions = batch.positions_t if tree is None else tree
        self.parents = getattr(batch, "tree_parents_t", None)
        self.prompt = bool(getattr(batch, "prompt", False)) or (not batch.round and any(p for _, _, p in groups))

    def run(self, fn, *args):
        """fn(*args), the model's code over its blocks, as a run of the step program (crit_plugins.program)."""
        return self.model.program.run(fn, *args, prompt=self.prompt)

    def mm(self, x, matrix, out_dtype=None):
        """The product of rows x and matrix over the step's row groups. A matrix the batch adapts (lora) adds its
        low-rank term x A B, in FP32 where the product's dtype is not the adapter's."""
        y = self.model.program.matmul(x, matrix, self.groups, out_dtype)
        found = None if self.lora is None else self.lora.get(id(matrix))
        if found is not None:
            a, b = found
            low = x.to(a.dtype) @ a
            y = self.model.torch.addmm(y, low, b) if y.dtype == b.dtype else (y.float() + (low @ b).float()).to(y.dtype)
        return y

    def mm_each(self, x, matrix, out_dtype=None):
        """The matmul of x [tokens][n][in], n rows a token (its residual streams): [tokens][n][out], a prompt chunk's
        rows in one prompt call and one-token rows in calls of at most the invariant rows, as mm's."""
        tokens, n = x.shape[0], x.shape[1]
        program = self.model.program
        return program.matmul(x.reshape(tokens * n, -1), matrix, program.rows.each(self.groups, n),
                              out_dtype).view(tokens, n, -1)

    def compute(self, fn, *args):
        """fn(*args) with the tensors of the rows among the arguments, after every call recorded before it."""
        return self.model.program.compute(fn, args, {}, writes=True)

    def beside(self, fn, *args):
        """fn(*args), work that reads nothing the step computes after it: on a second stream beside what follows, where
        the engine takes branches and this is a decode step (Program.beside). fn calls only ctx.mm and the norms."""
        return self.model.program.beside(fn, *args)


def row_sum(x):
    """The sum of each last-dimension row of x in one fixed order whatever the row count: adjacent pairs added, then
    the pairs' sums, an odd value joining the next level. Elementwise adds only, where torch's own sum over a row
    takes another order in a call of other rows (the norms slot's reductions are the norms and the stream sums; this
    is a plain dot product's)."""
    import torch
    while x.shape[-1] > 1:
        n = x.shape[-1]
        pairs = x[..., 0:n - n % 2:2] + x[..., 1:n:2]
        x = torch.cat([pairs, x[..., n - 1:]], dim=-1) if n % 2 else pairs
    return x[..., 0]


def alone(model, ctx, fn, x):
    """fn over rows x, a block's own product of them: decode rows (every row where the model's rows_alone) one at a
    time, so each has the bits it has alone; a prompt group in one call. Its level is alone_levels()."""
    found = []
    for first, end, prompt in ctx.groups:
        if prompt and not model.rows_alone:
            found.append(fn(x[first:end]))
        else:
            found += [fn(x[i:i + 1]) for i in range(first, end)]
    return found[0] if len(found) == 1 else model.torch.cat(found)


def alone_levels(model):
    """The level of the products alone() makes (crit_plugins.exactness): decode rows a row at a time (row-exact),
    prompt rows the same where the model's rows_alone, else one product a chunk (repeatable)."""
    from crit_plugins.arithmetic import ALONE, CALL, kept
    return kept(ALONE, ALONE if model.rows_alone else CALL)


def scaled(x, factor):
    """x times a number or an FP32 tensor, each product computed in FP32 and rounded once to x's dtype: the bits of
    (x.float() * factor).to(x.dtype) in one operation."""
    import torch
    return torch.mul(x, factor, out=torch.empty_like(x))


def sigmoid(x):
    """sigmoid of a tensor in its dtype: torch's on CUDA, 1 / (1 + exp(-x)) on the CPU, where torch's own computes a
    call's last values by another formula, so a row's values would follow the row count (the module's exactness)."""
    import torch
    return torch.sigmoid(x) if x.is_cuda else 1.0 / (1.0 + torch.exp(-x))


def _tensor(model, name, required=True):
    if name in model.ck:
        return model.ck.get(name, model.device)
    if required:
        raise KeyError(f"model-template: the checkpoint has no {name}")
    return None


def sources():
    """{key: folder} of the sources the model plugin mounts (its manifest's `sources`, read from the plugin package
    this code is a source of, else from the plugin.json in that package's folder)."""
    import json
    from pathlib import Path
    import sys
    package = sys.modules[__package__.rsplit(".", 1)[0]]
    manifest = getattr(package, "__crit_manifest__", None)
    base = Path(package.__path__[0]) if getattr(package, "__path__", None) else None
    if manifest is None:
        manifest = json.loads((base / "plugin.json").read_text(encoding="utf-8"))
    return {key: (Path(source["folder"]) if isinstance(source, dict) else (base / source).resolve())
            for key, source in manifest.get("sources", {}).items()}


def core_folder():
    """The models core's folder (its plugin.json beside this code), or None where the code runs outside a package."""
    import sys
    from pathlib import Path
    package = sys.modules.get(__package__.rsplit(".", 1)[0])
    path = getattr(package, "__path__", None)
    return Path(path[0]) if path else None


def own_sources():
    """(package, {key: folder}): the sources of the model plugin that extends this core, in its own folder (a
    family's own techniques: models/cache/README.md, a family's own pieces), and the package they import under; (None,
    {}) where the core runs outside such a plugin (crit.models.mounted, the core's own tests). Its source that is the
    core itself, and any other plugin's folder, is not its own."""
    import sys
    from pathlib import Path
    core = __package__.rsplit(".", 1)[0]
    if "." not in core:
        return None, {}
    parent = core.rsplit(".", 1)[0]
    package = sys.modules.get(parent)
    manifest = getattr(package, "__crit_manifest__", None)
    if manifest is None or not getattr(package, "__path__", None):
        return None, {}
    base = Path(package.__path__[0]).resolve()
    found = {}
    for key, source in manifest.get("sources", {}).items():
        folder = (Path(source["folder"]) if isinstance(source, dict) else base / source).resolve()
        if key != core.rsplit(".", 1)[1] and folder.is_relative_to(base) and not (folder / "plugin.json").is_file():
            found[key] = folder
    return parent, found


def _mounted():
    """[(package, key)] of the model techniques the plugin's sources mount: the core's, then the own ones of the
    model plugin that extends it (library())."""
    parent = __package__.rsplit(".", 1)[0]
    mounted = [(parent, key) for key, folder in sources().items()
               if key != __package__.rsplit(".", 1)[1] and (folder / f"{key}.py").is_file()]
    package, own = own_sources()
    return mounted + [(package, key) for key, folder in own.items() if (folder / f"{key}.py").is_file()]


def _registered(kind, found):
    """`found` with every {name: class} the mounted techniques give under `kind` (BLOCKS, RESIDUALS, DRAFTERS,
    INPUTS, CANVASES, SEAMS); a name two techniques give is refused."""
    import importlib
    for where, key in _mounted():
        module = importlib.import_module(f"{where}.{key}.{key}")
        for name, cls in getattr(module, kind, {}).items():
            if name in found and found[name] is not cls:
                raise ValueError(f"model-template: two techniques give the {kind.lower()[:-1]} {name}")
            found[name] = cls
    return found


def input_blocks():
    """{name: class} of the input blocks the mounted techniques give (INPUTS): what a layout's `images` names, the
    rows a request's images take in its prompt (models/techniques/inputs)."""
    return _registered("INPUTS", {})


def canvas_blocks():
    """{name: class} of the canvas rules the mounted techniques give (CANVASES): what a layout's `canvas` names, how a
    canvas of output tokens computed together is started, read and settled (canvas.py; models/techniques/canvases)."""
    return _registered("CANVASES", {})


def seam_blocks():
    """{name: class} of the seams the mounted techniques give (SEAMS): what a layout's `loop` names, what happens to
    the rows between the passes of a looped decoder (loop.py; models/techniques/seams)."""
    return _registered("SEAMS", {})


def library():
    """(blocks, residuals, drafters): {name: class} of every model technique the plugin's sources mount. A technique's
    code is the source under a key, KEY.py in its folder, which gives BLOCKS, RESIDUALS or DRAFTERS (the draft blocks
    a layout's draft names beside the core's mtp; models/techniques/*/*: code/KEY.py and entry.json); the plugin is
    model-template, or an engine's own model plugin over compose() whose manifest mounts the techniques it composes
    the same way (README: an engine's own model plugin). The model plugin that extends the core mounts its own
    techniques the same way, from its own folder (own_sources: a family's techniques in its finished model plugin,
    models/cache/<family>/techniques), beside the core's; a name two techniques give is refused. The core's own
    block, transformers (fallback.py: a stateless block through the checkpoint's transformers module), is among
    them."""
    from .fallback import BLOCKS as CORE_BLOCKS   # the core's own: the transformers fallback (fallback.py)
    return _registered("BLOCKS", dict(CORE_BLOCKS)), _registered("RESIDUALS", {}), _registered("DRAFTERS", {})
