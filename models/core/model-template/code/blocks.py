"""The blocks a composed model is made of: each the arithmetic of one kind of layer part over the other slots' plugins.

A block is made once per layer, `Block(model, layer, prefix, spec)`: `model` is the ComposedModel (its matrices,
norms, pools and the slots' plugins), `prefix` the layer's tensor prefix for the block ("model.layers.3.self_attn."),
`spec` the layout's entry for it. A mixer block (attention, gated-delta) has `pool`, the key of the pool its layer
state lives in ("kv", ("kv", window), "states"), and `forward(h, ctx)`; an FFN block (swiglu, moe) has
`forward(h, ctx)`. ctx is the step's Context: the batch, positions, row groups and each pool's slots. Every matmul goes
through ctx.mm (RowGroups: exact rows), every norm, rotary position and gated product through the norms slot, so a row's
bits never depend on the rows beside it.

A block may name the matrices that multiply its input rows as `reads` (a list): the residual that makes those rows
then asks its norms call to write them also as those matrices' activations (`**ctx.quantize(*block.reads)`), and
the block does the same for the rows it makes for a matrix of its own, so the products launch no quantizing pre-pass.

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
the layers that run it, kind "keys" (a pool of keys only, a row a position: heads, dim) or "window" (the last inputs
of a causal depthwise convolution: channels, kernel, dilation), which the model makes and follows through steps,
rounds and the prompt cache as it does its KV and state pools; `tables(model, prefix, spec)` gives {plan name: bytes}
for lookup tables it reads rows of, which may lie off the device. A `before` block (the layout's `before`) has
`forward(residual, ctx)` and returns the residual with its rows added."""

# The blocks and residuals of crit's library whose own arithmetic between the slots is element-wise glue (Exactness
# above): they state no level, the slots' plugins state their rows'. Every other block and residual of the library
# states its levels in exactness(), on each of its paths; tests/test_plugin.py holds each to one or the other, so a new
# block is placed here or states its levels. Drafters' rows are drafts, which the target's verify rows decide.
GLUE = frozenset({"attention", "gated-delta", "swiglu", "moe", "parallel-moe", "ngram-rows", "pre-norm", "sandwich",
                  "streams"})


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
        # Whether the call the FFN's output goes to next takes an experts block's routes uncombined (crit_plugins.fused's
        # Routes): set by a residual around the FFN it adds that way (streams: the next stream_add_norm)
        self.takes_routes = False
        # A draft tree's rows (a tree verify, the MTP head's own tree): each node's rotary position and its parent
        # column, which attention reads as ancestor masks; else the batch's positions and no tree
        tree = getattr(batch, "tree_positions_t", None)
        self.positions = batch.positions_t if tree is None else tree
        self.parents = getattr(batch, "tree_parents_t", None)
        self.prompt = bool(getattr(batch, "prompt", False)) or (not batch.round and any(p for _, _, p in groups))

    def mm(self, x, matrix, out_dtype=None, **hook):
        """The product of rows x and matrix over the step's row groups; hook: prologue=NAME or epilogue=(NAME, *args)
        where fuses(matrix, NAME) said yes (crit_plugins.fused). A matrix the batch adapts (lora) adds its low-rank
        term x A B, in FP32 where the product's dtype is not the adapter's."""
        y = self.model.rows.matmul(x, matrix, self.groups, out_dtype, **hook)
        found = None if self.lora is None else self.lora.get(id(matrix))
        if found is not None:
            a, b = found
            low = x.to(a.dtype) @ a
            y = self.model.torch.addmm(y, low, b) if y.dtype == b.dtype else (y.float() + (low @ b).float()).to(y.dtype)
        return y

    def beside(self, fn, *args):
        """fn(*args) as a branch (crit_plugins.branches): on a second stream beside what the step queues next, where
        the model takes branches and this is a decode step; in line otherwise. join() on the result waits for it and
        returns fn's result. fn may call only the projections (ctx.mm) and the norms slots, which provide their lanes
        facts where the model takes branches."""
        from crit_plugins.branches import Branch, InLine
        if self.model.branches and not self.prompt:
            return Branch(self.model.torch, self.model.device, fn, *args)
        return InLine(fn, *args)

    def fuses(self, matrix, hook):
        """Whether this step's product with `matrix` does the hook's element-wise work in its own launch (a fused
        call, crit_plugins.fused): the norms plugin lists the hook as fusable and every group's call takes it. The
        fused call gives the separate calls' bits, so a block that asks here computes the same rows either way."""
        from crit_plugins.fused import hook_name
        if hook_name(hook) not in self.model.fusable or (self.lora is not None and id(matrix) in self.lora):
            return False   # an adapted matrix's hook runs apart: its low-rank term reads the hook's own rows
        key = ("fuses", hook, id(matrix))
        if key not in self.shared:
            self.shared[key] = self.model.rows.fuses(matrix, hook, self.groups)
        return self.shared[key]

    def experts_fuse(self, layer, hook):
        """Whether this step's call of the experts slot over `layer` (its slot id) finishes the block's rows with the
        hook's element-wise work in its own last launch (crit_plugins.fused's EXPERT_HOOKS): the norms plugin lists
        the hook as fusable and the experts plugin takes it for this step's rows. The same bits either way."""
        if hook not in self.model.experts_fusable:
            return False
        key = ("experts_fuse", hook, layer)
        if key not in self.shared:
            self.shared[key] = bool(self.model.experts.fuses(layer, hook, self.prompt))
        return self.shared[key]

    def attention_fuses(self, hook):
        """Whether this step's attention calls finish their output with the hook's element-wise work in their own last
        launch (crit_plugins.fused's ATTENTION_HOOKS): the norms plugin lists the hook as fusable and the attention
        plugin takes it for this step's phase. The same bits either way."""
        if hook not in getattr(self.model, "attention_fusable", ()):
            return False
        key = ("attention_fuses", hook)
        if key not in self.shared:
            self.shared[key] = bool(self.model.attention.fuses(hook, self.prompt))
        return self.shared[key]

    def quantize(self, *matrices):
        """The keyword a norms call takes to write its rows also in the form these matrices multiply them in
        ({"quantize": form}: the call's rows then carry it and ctx.mm launches no quantizing pre-pass,
        crit_plugins.quantized), or {} where no matrix of them reads one or the norms plugin writes none. The rows
        and the products have the same bits either way."""
        forms = self.model.quantize_forms
        if not forms or not matrices:
            return {}
        key = ("quantize", *map(id, matrices))
        if key not in self.shared:
            form = self.model.rows.form(matrices, self.groups, forms)
            self.shared[key] = {"quantize": form} if form else {}
        return self.shared[key]

    def mm_each(self, x, matrix, out_dtype=None):
        """The matmul of x [tokens][n][in], n rows a token (its residual streams): [tokens][n][out], a prompt chunk's
        rows in one prompt call and one-token rows in calls of at most the invariant rows, as mm's."""
        tokens, n = x.shape[0], x.shape[1]
        step, groups = self.model.rows.decode_rows, []
        for first, end, prompt in self.groups:
            if prompt:
                groups.append((first * n, end * n, True))
            else:
                groups += [(at, min(at + step, end * n), False) for at in range(first * n, end * n, step)]
        return self.model.rows.matmul(x.reshape(tokens * n, -1), matrix, groups, out_dtype).view(tokens, n, -1)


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
    INPUTS); a name two techniques give is refused."""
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
