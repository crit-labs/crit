"""A model plugin composed from blocks (models/techniques, blocks.library()) by a layout (a model plugin's layout.json: models/cache/*/, or
an engine's own), on the serving contracts every model plugin keeps (crit_plugins.row_groups, crit_plugins.steps), as
Core's step model.

The layout names a block for each layer kind of the config (layer_types: full_attention, sliding_attention,
linear_attention) and the FFN of each layer (`auto`: moe on the layers the config routes experts in,
crit_models.config.routed_layers, swiglu elsewhere); the residual stream runs RMSNorm (the layout's offset: 1 + weight
for zero-centred norms), mixer, RMSNorm with the residual add fused, FFN, the next layer's norm with its add fused.

Serving: a step of many sequences' rows is one batch, its matmuls in RowGroups (exact rows); a prompt chunk ends at
its span (Core's prompt-step budget, crit_plugins.steps: within the cancel grace at what such steps took, its peak within the device's room) or at a place the prompt cache marks;
decode rows run in Core's captured rounds (crit_plugins.rounds.Rounds: sampled mode, greedy a row at temperature 0,
drafted from the checkpoint's MTP layer when the selection drafts; a constrained row at width 0 where the sampler's
rounds mask, Core staging its allowed set between rounds); replays, other constrained rows and what rounds do not hold
run through step(); fixed-text scores run the prompt path in the same spans; Core's prompt cache keeps
ended requests' sequences in the pools. Every tensor kept on the device is planned through the placement plugin
first, the experts excepted where the experts plugin places them itself (experts:offload)."""
import contextlib
import math
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from crit_core.batch import DECODE, DEFERRED, PREFILL, READY, PageReservations, StepLayout, UsePages, step_item
from crit_core.native import Scores, StepResult
from crit_plugins import StepBatch
from crit_plugins.device import RoundBatch, free_device_bytes
from crit_plugins.memory import of as memory_of
from crit_plugins.host import memory_bytes
from crit_plugins.program import Program
from crit_plugins.prompt_cache import PromptCache
from crit_plugins.ranking import top_ranked

from . import residual
from .blocks import Context, canvas_blocks, input_blocks
from .checkpoint import Matrices, open_checkpoint, stop_tokens
from .passes import Pass, run as run_passes
from .shape import PAGE, Shape
from crit_plugins.steps import CHUNK, CHUNK_TIMED, CONTRACT, GRACE, PASS_TOKENS, QUANTUM, StepBudget, clocked, repeated
from . import shortlist as shortlists

BLOCK_SLOTS = ("projections", "norms", "attention", "recurrence", "router", "experts")   # what a step's blocks call
CORE_SAMPLING = ("temperature", "top_p", "top_k", "min_p", "seed")
CONTINUATION = 8192   # replayed tokens a round slot holds
STOPS = 8             # stop ids a row in a round slot holds
TOP = 20              # the alternatives a token's log-probabilities carry at most (max_top_logprobs)
PROMPT_TAIL = 8       # a prompt chunk ends this many tokens before the prompt's end, where the prompt cache marks
PROMPT_CUT = 256      # the fewest tokens a prompt computes that is cut there: fewer are computed again in about a step's time
SHARED_LEAST = 256    # a place two prompts part gets a mark where it lies this many tokens past the place resumed from
SCORE_SLICE = 128     # rows of logits a score holds at once at most (FP32 [rows][vocabulary])
# The bytes a score's slice holds at once at most (score_slice): its FP32 logits and their log-probabilities, the
# two copies a slice measured at its peak, 8 bytes a logit; 128 rows of a 131,072-token vocabulary.
SCORE_BYTES = 128 << 20
FILL = 8192           # positions of zero KV a calibration writes at once
PASS = "pass"         # a session's phase in a step of a pass that did not end it (passes.py)


def _via_prompt(request):
    """Whether the request asks its decode rows through the prompt path (StepRequest.decode_via_prompt)."""
    return bool(getattr(request, "decode_via_prompt", False))


def _kept_tail(session, row):
    """`row` (a step's feature row) copied into the session's tail buffer, made once a session: a tensor a step makes and
    keeps past it holds a segment of Core's step pool after the pool retires (crit_plugins.memory retire_pool)."""
    buffer = session.tail_buffer
    if buffer is None or buffer.shape != row.shape or buffer.dtype != row.dtype:
        buffer = session.tail_buffer = row.clone()
    else:
        buffer.copy_(row)
    return buffer


class Session:
    def __init__(self, handle, request):
        self.handle, self.request, self.prompt = handle, request, list(request.prompt)
        # A replay after Core preempted it (StepRequest.replayed): the prompt's last `replayed` tokens are its own
        # accepted output, so its next token is output position replayed + len(outputs)
        self.replayed = int(getattr(request, "replayed", 0) or 0)
        self.done, self.outputs, self.pending = 0, [], None    # rows committed; published outputs
        self.phase, self.produced, self.rows = None, [], 0
        self.slot, self.pages, self.last_hidden, self.mtp_done = None, 0, None, 0
        self.graphed = False   # its last step's prompt chunk ran as a captured graph (its pools settled already)
        self.reused = 0        # the prefix the prompt cache gave it, until its first prompt step reports it
        self.tail = None       # the target's hidden of its last prompt chunk's last row (the prompt cache's mark)
        self.tail_buffer = None   # where tail lives between a step and its commit (kept_tail)
        self.resume = None     # the same of the row before the prefix it resumed: the MTP pool's row there is owed
        self.constrained = False
        self.passing = None    # the pass its prompt is in (passes.py): a span run layer by layer over several steps
        self.settled = False   # its last step ended a pass: its pools took the span's state as its layers ran
        self.broken = False    # its pools stand past its rows (a pass or a captured chunk cut off): it is not kept
        # Its images as the model's prepare() made them (the layout's `images` block), and their rows once its first
        # prompt chunk computed them: (prompt positions, rows). Their placeholder tokens say nothing of the image, so
        # such a request neither resumes a kept prompt nor is kept.
        self.images, self.soft = getattr(request, "inputs", None) or None, None


class Scored:
    """A fixed text's scores as its rows of logits come, in the text's order: each scored token's log-probability, the
    argmax, the `top_k` most likely tokens and the log-probabilities `queries` ask (one list of ids a target)."""

    def __init__(self, queries, top_k):
        self.queries, self.top_k = queries, top_k
        self.target, self.argmax, self.top, self.query = [], [], [], [] if queries else None

    def add(self, logits, tokens):
        """Rows of logits [rows][vocabulary] and the token each scores."""
        import torch
        logp = torch.log_softmax(logits, -1)
        wanted = torch.tensor(tokens, dtype=torch.int64, device=logits.device)
        if self.queries:
            for r, row in enumerate(self.queries[len(self.target):len(self.target) + len(tokens)]):
                self.query.append(logp[r, torch.tensor(row, dtype=torch.int64, device=logits.device)].tolist()
                                  if row else [])
        self.target.extend(logp.gather(1, wanted[:, None])[:, 0].tolist())
        self.argmax.extend(logp.argmax(-1).tolist())
        if self.top_k:   # Core's order (equal values: the lower id first), without sorting the vocabulary
            ranked, order = top_ranked(logp, self.top_k)
            self.top.extend(list(zip(o, v)) for o, v in zip(order.tolist(), ranked.tolist()))

    def scores(self):
        return Scores(self.target, self.query, self.argmax, self.top or None)


class _MtpRows:
    """The MTP pool as the prompt cache keeps it: its row of a position is written from the token after it, so of a
    prefix it holds one row fewer than the target's pool (the last is written when the next token is known)."""

    def __init__(self, pool):
        self.pool = pool
        self.open, self.close, self.fork = pool.open, pool.close, pool.fork

    def keep(self, sequence, length):
        self.pool.keep(sequence, min(max(length - 1, 0), self.pool.length(sequence)))

    # The prompt cache's host and disk tiers (PromptTiers): the MTP pool's rows of a prefix sit one behind, its row
    # of position p written from token p + 1, so prefix positions [start, stop) are its rows [start - 1, stop - 1).
    def export_identity(self):
        return "mtp:" + self.pool.export_identity()

    def tier_rows(self, start, stop):
        return max(start - 1, 0), max(stop - 1, 0)

    def tier_stores(self):
        return self.pool.tier_stores()

    def tier_slots(self, sequence, start, stop):
        return self.pool.tier_slots(sequence, start, stop)

    def tier_take(self, sequence, length):
        self.pool.tier_take(sequence, max(length - 1, 0))

    def tier_reuse(self):
        return self.pool.tier_reuse()


class Rope:
    """The config's rotary table on the device: FP32 inverse frequencies (partial rotation: rotary_dim / 2 of them) and
    the attention factor cos and sin are scaled by."""

    def __init__(self, config, head_dim, device, rope=None):
        """rope: the rope parameters of one layer type (a config that keys its rope by layer type), the config's own
        by default."""
        import torch
        from ..rope.rope_table import rope_table   # attention-state's derivation from the config's rope parameters
        table = rope_table(config.rope if rope is None else rope, head_dim, config.max_positions)
        self.freqs = torch.tensor(table.inv_freq, dtype=torch.float32, device=device)
        self.scale = float(table.attention_factor)


class Layer:
    """A decoder layer: its mixer and FFN blocks, what the residual keeps for it (residual.py: a pre-norm stream's two
    norm weights, the streams' two mixes), the blocks that add rows into the residual before it and what a loop's seam
    keeps for it (loop.py)."""

    def __init__(self, kind, mixer, ffn, res, before=(), seam=None):
        self.kind, self.mixer, self.ffn, self.res, self.before = kind, mixer, ffn, res, list(before)
        self.seam = seam


def _gather_rows(torch, into, source, index):
    """into[r] = source[r, index[r]] (into [rows][w], source [rows][n][w], index [rows] int64): one gather, written
    in place where the dtypes agree."""
    rows, width = into.shape
    index = index[:, None, None].expand(rows, 1, width)
    if into.dtype == source.dtype:
        torch.gather(source, 1, index, out=into[:, None])
    else:
        into.copy_(source.gather(1, index).squeeze(1))


class MtpHead:
    """The model's device draft head (draft:head-device) over the checkpoint's MTP layer, for captured rounds of up to
    `rows` rows at up to `widest` drafts. features[r][c] is the target's draft feature (the residual's: its
    final-normed hidden state, or its streams) of the last round's verify column c of row r (the seed's: the prompt's
    last row), which the catch-up reads with the emitted token c at position frontier - n + c; hidden[r] is the
    chain's last MTP feature and out[r] the rows the draft head reads of it.

    With trees (draft:head-tree, a drafter that drafts trees in the selection), logits(depth, tokens [rows][F], view,
    parents [rows][F]) drafts a frontier of F entries a depth, each along its own path: the frontier entries so far
    are columns of the MTP layer's own tree (column c's KV at frontier + c, its rotary position frontier + depth - 1,
    its input the feature its parent entry's step gave, or the catch-up's for the root's children), run in one pass
    under the ancestor masks (attention:tree), so each entry's logits are those of the chain along its path. At most
    `widest` entries a round (the chain's own positions). The round's verify keeps every node's feature (verified);
    commit_round lays the accepted path's out as the next catch-up reads them, columns 0 .. n - 1."""
    trees = True   # draft:head-tree

    def __init__(self, model, rows, widest, trees=False):
        torch = model.torch
        self.m, self.torch, self.rows, self.widest, self.cols = model, torch, rows, widest, widest + 1
        bf16 = dict(dtype=torch.bfloat16, device=model.device)
        self.width = model.residual.width
        self.features = torch.zeros(rows, self.cols, self.width, **bf16)
        self.hidden = torch.zeros(rows, self.width, **bf16)
        self.out = torch.zeros(rows, model.hidden, **bf16)
        self.catch = RoundBatch(rows, widest, model.device)
        self.chain = RoundBatch(rows, 0, model.device)
        self.tree_mode = bool(trees)
        if self.tree_mode:   # a tree round's verified features and the MTP layer's own tree, allocated once
            long = dict(dtype=torch.int64, device=model.device)
            entries = max(widest, 1)
            self.verified = torch.zeros(rows, self.cols, self.width, **bf16)
            self.tree = RoundBatch(rows, entries - 1, model.device)
            self.tree_tokens = torch.zeros(rows, entries, **long)
            self.tree_parent = torch.full((rows, entries), -1, **long)
            self.tree_depth = torch.zeros(rows, entries, **long)
            self.tree_input = torch.zeros(rows, entries, self.width, **bf16)
            self.tree_feature = torch.zeros(rows, entries, self.width, **bf16)
            self.tree_positions = torch.zeros(rows * entries, **long)
            self.tree_parents = torch.zeros(rows * entries, **long)
            self.columns, self.previous = 0, 0   # the tree's entries so far and where the last depth's begin

    def seed_feature(self, slot, hidden):
        self.features[slot, 0].copy_(hidden)

    def move(self, source, target):
        self.features[target].copy_(self.features[source])
        self.hidden[target].copy_(self.hidden[source])
        self.out[target].copy_(self.out[source])

    def keep_features(self, view, hidden):
        rows, cols = view.rows, view.width + 1
        held = (view.hold[:rows] > 0)[:, None, None]
        kept = (self.verified if self.tree_mode else self.features)[:rows, :cols]
        if hidden.dtype == kept.dtype:   # in place: one launch
            self.torch.where(held, kept, hidden, out=kept)
        else:
            kept.copy_(self.torch.where(held, kept, hidden))

    def catch_up(self, view):
        rows, cols, w = view.rows, self.cols, self.width
        count = view.catch_up_count[:rows]
        base = view.frontier[:rows] - count
        # the previous round's tokens, which the round's advance rewrites only after the catch-up read them
        batch = self.catch.fill(rows, self.widest, base, view.catch_up_tokens[:rows], fresh=True)
        out, feature = self._pass(batch, self.features[:rows].reshape(rows * cols, w))
        last = (count - 1).clamp(min=0)
        _gather_rows(self.torch, self.hidden[:rows], feature.view(rows, cols, w), last)
        _gather_rows(self.torch, self.out[:rows], out.view(rows, cols, -1), last)

    def logits(self, depth, tokens, view, parents=None):
        rows = view.rows
        if parents is not None:
            return self._tree_logits(depth, tokens, view, parents)
        if depth:
            # depth 1 reads the frontier itself as its positions (no add): the round's advance moves it only later
            frontier = view.frontier[:rows] if depth == 1 else view.frontier[:rows] + (depth - 1)
            batch = self.chain.fill(rows, 0, frontier, tokens[:rows, None], fresh=True)
            self.out[:rows], self.hidden[:rows] = self._pass(batch, self.hidden[:rows])
        return self.m._logits_rows(self.out[:rows], draft=True)

    def _pass(self, batch, hidden):
        """The MTP layer over a batch, which is done with the call."""
        found = self.m._mtp(batch.tokens_t, hidden, batch)
        batch.release()
        return found

    def _tree_logits(self, depth, tokens, view, parents):
        """[rows][F][vocabulary]: the logits after each frontier entry (tokens [rows][F], parents [rows][F] its parent
        among the last depth's entries, -1 for the root's children), each along its own path."""
        rows, f = view.rows, tokens.shape[1]
        if not self.tree_mode:
            raise ValueError("model-template: the MTP head drafts trees where a drafter that drafts trees is in the "
                             "selection at load")
        if depth == 0:
            self.columns, self.previous = 0, 0
            return self.m._logits_rows(self.out[:rows], draft=True)[:, None]
        first, end = self.columns, self.columns + f
        if end > self.widest:
            raise ValueError(f"model-template: the tree's frontier entries reach {end} a round, and the MTP head "
                             f"writes at most the width ({self.widest}) a round: draft-trees' depth and beam ask more "
                             "than option width gives")
        self.tree_tokens[:rows, first:end] = tokens[:rows]
        self.tree_depth[:rows, first:end] = depth
        if depth == 1:   # the root's children: the catch-up's feature, no parent among the entries
            self.tree_parent[:rows, first:end] = -1
            self.tree_input[:rows, first:end] = self.hidden[:rows, None].expand(rows, f, self.width)
        else:
            parent = self.previous + parents[:rows]
            self.tree_parent[:rows, first:end] = parent
            self.tree_input[:rows, first:end] = self.tree_feature[:rows].gather(
                1, parent[:, :, None].expand(rows, f, self.width))
        n, frontier = end, view.frontier[:rows]
        batch = self.tree.fill(rows, n - 1, frontier, self.tree_tokens[:rows, :n])
        self.tree_positions[:rows * n].view(rows, n).copy_(frontier[:, None] + self.tree_depth[:rows, :n] - 1)
        self.tree_parents[:rows * n].view(rows, n).copy_(self.tree_parent[:rows, :n])
        batch.tree_positions_t, batch.tree_parents_t = self.tree_positions[:rows * n], self.tree_parents[:rows * n]
        try:
            out, feature = self._pass(batch, self.tree_input[:rows, :n].reshape(rows * n, self.width))
        finally:
            batch.tree_positions_t = batch.tree_parents_t = None
        self.tree_feature[:rows, :n] = feature.view(rows, n, self.width)
        self.columns, self.previous = end, first
        out = out.view(rows, n, -1)[:, first:end]
        return self.m._logits_rows(out.reshape(rows * f, -1), draft=True).view(rows, f, -1)

    def commit_round(self, view):
        """Chains: nothing beyond the MTP pool's own commit (its positions are rewritten by the next catch-up). Trees:
        the accepted path's verified features as columns 0 .. n - 1, which the next catch-up reads (idempotent: a
        truncation commits again; a held row keeps its features)."""
        if not self.tree_mode:
            return
        rows, cols = view.rows, view.width + 1
        path = getattr(view, "tree_path", None)
        if path is None:
            self.features[:rows, :cols] = self.verified[:rows, :cols]
            return
        along = self.verified[:rows, :cols].gather(
            1, path[:rows, :cols].clamp(min=0)[:, :, None].expand(rows, cols, self.width))
        held = (view.hold[:rows] > 0)[:, None, None]
        self.features[:rows, :cols] = self.torch.where(held, self.features[:rows, :cols], along)


def replay_exact(asked):
    """Whether rows of the asked exactness levels ({phase: level}, None: the relaxed setting) let Core replay a request
    (core/src/runtime/README.md "Preemption by replay"): its accepted tokens prefilled give the bits they were decoded
    with, prompt rows exact and decode rows row-exact (the strict setting's floor)."""
    from crit_plugins.exactness import LEVELS, SETTING_LEVELS
    floor = SETTING_LEVELS["strict"]
    return asked is not None and all(LEVELS.index(asked.get(phase, "repeatable")) >= LEVELS.index(level)
                                     for phase, level in floor.items())


def _tiers_asked(options):
    """Whether the options ask the prompt cache for a host or a disk tier."""
    return float(options.get("prompt_cache_host_share") or 0.0) > 0 or bool(options.get("prompt_cache_disk"))


def configured_options(parts):
    """The options the engine's configuration sets for the plugins filling its slots ({plugin: {option: value}}, the
    ones it leaves at their defaults left out): what a measured decision depends on besides the shapes (the spans'
    timings and the per-row bytes Core's step arena is sized by follow exact_rows, a prefill arithmetic, a tile). {}
    where no Core context gave the configuration (a test, a bench)."""
    configuration = getattr(getattr(parts, "context", None), "configuration", None) or {}
    if not isinstance(configuration.get("plugins"), dict):
        return {}
    from crit_plugins.assemble import normalize
    given = normalize(configuration["plugins"]).get("options") or {}
    used = {parts.plugin(slot) for slot in parts.slots()} - {None}
    return {plugin: dict(set_) for plugin, set_ in sorted(given.items()) if plugin in used and set_}


def _host_available():
    """The host memory a process can take without paging (Core's reading: Linux's MemAvailable, Windows'
    available physical memory)."""
    return memory_bytes()["available"]


class ComposedModel(Shape):
    canvas = None                             # the canvas rule of a model that decodes canvases (canvas.py)
    head_shortlist = draft_shortlist = None   # the heads' vocabulary shortlists (head_vocab, draft_vocab): none
    logit_scale = None                        # the layout's logit_scale: a learned factor a token of the vocabulary
    logit_multiplier = 1.0                     # the layout's logit_multiplier: the family's fixed factor on its logits
    shortlist_facts = {}

    def __init__(self, context, options, parts, layout, blocks=None, folder=None, residuals=None):
        import torch
        from crit_core.model import open_model, parse_model_config
        self.torch, self.parts = torch, parts
        self.folder = folder   # the plugin's folder, whose plugin.json declares the kernels its blocks load
        self.placed = {}       # where the placement plugin put each planned group (a block's lookup table)
        self._ropes = {}       # rotary tables of other head widths than the model's (rope_of)
        from crit_models.config import architecture
        config = architecture(parse_model_config(context.config))
        # What the blocks read of the whole checkpoint beside the decoder's tensors (`ck`): its config's root, and its
        # description files, each as an object (json(name): None where it has none; a GGUF's as Core derives them).
        described = open_model(context.model)
        self.whole = SimpleNamespace(config=context.config, json=described.json)
        self.device = torch.device(str(getattr(context, "device", None) or "cuda"))
        self.sampler, self.embeddings, self.drafter = parts["sampler"], parts["embeddings"], parts.get("drafter")
        # The step program (crit_plugins.program) over the slots the blocks call, and those slots' plugins as they call
        # them: Core launches what a block calls inside a run
        self.program = Program({slot: parts.get(slot) for slot in BLOCK_SLOTS}, parts.facts, self.device,
                               beside=bool(options["branches"]))
        self.proj, self.norms, self.attention, self.recurrence, self.router, self.experts = (
            self.program.faces.get(slot) for slot in BLOCK_SLOTS)
        self.rows = self.program.rows
        from crit_plugins.kernels import exactness as asked_exactness, quality_mode
        self.speed = quality_mode() == "speed"
        # The blocks' strict paths (blocks.py: exactness): each row computed on its own, as a decode row is, where the
        # engine asks its rows more than relaxed's floor; their fast paths where it asks nothing or relaxed
        asked = asked_exactness()
        self.rows_alone = asked is not None and any(level != "repeatable" for level in asked.values())
        # Preemption by replay (option admission): Core may preempt a request and replay its accepted tokens as a
        # prompt only where a prompt row has the bits of the same token decoded (strict exactness, prompt exact)
        self.replay = options["admission"] == "replay"
        if self.replay and not replay_exact(asked):
            raise ValueError(f"model-template: admission replay preempts requests and replays their output as a "
                             f"prompt, which gives the same text only where prompt rows are exact; this engine asks "
                             f"{asked or 'the relaxed setting'} (set exactness strict, or admission reserve)")
        # Speed mode: short convolutions read their 16-bit rows as they are (their outputs in 16 bits), not FP32 copies
        self.conv_rows_as_stored = self.speed
        self.offload = "experts:offload" in parts.facts("experts")
        # an experts plugin that computes decode rows and prompt rows apart (its prompt arithmetic may differ)
        self.phased_experts = "experts:phases" in parts.facts("experts")
        # The checkpoint's headers and tensors: the model folder's (its safetensors files, or a GGUF read under the same
        # names), or one the context hands over (a planner reading a checkpoint manifest, tests/support/dry_plan.py,
        # has headers and no weights).
        handed, reads = getattr(context, "checkpoint", None), getattr(context, "reads", None)
        ck, matrices = (handed, Matrices) if handed is not None else open_checkpoint(context.model, context.config,
                                                                                      layout, reads)
        self.matrices = matrices(ck, self.proj, described.quantization, self.device)
        # A GGUF's experts as stored where the experts plugin computes them so (experts:gguf), else their values
        self.matrices.stored_experts = "experts:gguf" in parts.facts("experts")
        # The model before its weights (shape.py): layer kinds, residual, draft layer, decoder prefix, KV pools. The
        # plugin's resolve() is the same Shape alone, so what the load makes is what it resolved.
        Shape.__init__(self, config, options, layout, blocks, ck, residuals=residuals,
                       context_tokens=context.context_tokens,
                       steps=getattr(context, "steps", None),
                       drafter=self.drafter is not None, facts=parts.facts)
        prefix = self.prefix
        # The rows a request's images take in its prompt (the layout's `images`: an input block, blocks.inputs()),
        # where this checkpoint carries what the block reads; images_reason: why it takes none.
        self.images, self.images_reason = None, "the layout names no images block"
        image_spec, image_block = layout.get("images"), None
        if image_spec is not None:
            image_block = input_blocks()[image_spec["block"]]
            unmet = [f"its config's {key} is {config.get(key)!r}, and the layout computes images where it is {want!r}"
                     for key, want in (image_spec.get("requires") or {}).items() if config.get(key) != want]
            self.images_reason = unmet[0] if unmet else image_block.serves(self, image_spec)
            if self.images_reason is not None:
                image_block = None
        if self.drafter is not None and not (self.mtp or self.draft_block is not None):
            if (layout.get("draft") or {}).get("companion"):
                raise ValueError(f"model-template drafts from a companion drafter ({layout['draft']['companion']}, "
                                 "the layout's draft): the selection has a drafter, so set option mtp and give its "
                                 "folder (option draft_folder, or a folder beside the checkpoint), or leave the "
                                 "drafter slot empty")
            raise ValueError("model-template drafts from the checkpoint's MTP layer: the selection has a drafter, so "
                             "set option mtp and give a checkpoint with its draft layer's tensors (the layout's draft "
                             "prefix), or leave the drafter slot empty")
        if getattr(self.drafter, "uses_head", True) is False:
            # A drafter that never asks the draft head (mtp-decode's copy drafts alone) would leave the draft layer
            # loaded, written at every prompt position and caught up every round, while none of its drafts is one.
            raise ValueError(f"model-template drafts from the checkpoint's MTP layer, and the drafter "
                             f"{parts.plugin('drafter')}, as configured, never asks the model's draft head (mtp-decode "
                             "at override 0 proposes prompt copies alone): select greedy-head-drafter for the draft "
                             "layer's chain, give mtp-decode an override of 1 or more (the chain, long copies over "
                             "it), or leave the drafter slot empty")
        for key, want in (layout.get("requires") or {}).items():   # parts of the family this layout does not compute
            found = config.get(key)
            if (found or type(want)()) != want:
                raise ValueError(f"model-template: the {layout.get('name')} layout computes checkpoints whose {key} is "
                                 f"{want!r}, and this one's is {found!r}: its layers have a part no block here computes")
        routed = set(config.routed_layers())   # checkpoint layers
        if layout.get("routed_if") and not self.setting(layout["routed_if"]):
            routed = set()   # the family's switch for its experts (a config key) is off: every layer is dense
        self.routed = {i for i, source in enumerate(self.sources) if source in routed}
        # The gate of the MLPs' and the experts' product: SiLU (SwiGLU), or GELU in its tanh form.
        from crit_models.checkpoint import CheckpointView
        act = CheckpointView(config).activation or "silu"   # its config_keys.json activation keys
        # The table's activation the config's name means (crit_plugins.primitives: relu2, an ungated block, relu(up)^2
        # of a family whose MLPs have no gate rows); softcapped_silu comes from the layout's caps below
        from crit_plugins import primitives
        self.activation = primitives.of_config(act)
        if self.activation is None:
            raise ValueError(f"model-template: the checkpoint's activation is {act}; its blocks compute "
                             + ", ".join(n for a in primitives.activations()
                                         for n in primitives.activation(a)["config_names"]))
        # Experts whose SwiGLU caps its linear gate factor and its up projection (the layout's expert_caps: the
        # config keys of the two caps)
        caps = tuple(float(self.setting(key)) for key in layout.get("expert_caps") or ())
        if caps and self.activation == "silu":
            self.activation = "softcapped_silu"
        # SwiGLU whose gate is clamped from above and its up into [-limit, limit], in the experts and the MLPs alike
        # (the layout's mlp_clamp: the config key of the limit; none, or a limit of 0, clamps nothing)
        limit = float(self.setting(layout["mlp_clamp"]) or 0) if layout.get("mlp_clamp") else 0.0
        if limit > 0:
            if self.activation != "silu" or caps:
                raise ValueError(f"model-template: the layout's mlp_clamp clamps a SwiGLU gate, and the checkpoint's "
                                 f"is {self.activation}")
            self.activation, caps = "clamped_silu", (limit, limit)
        self.caps = caps or None   # the activation's caps (gate, up): the experts' and the MLPs' (swiglu)
        # The routed experts' gate: the MLPs', or that one clamped as above in the experts alone (the layout's
        # expert_clamp: the config key of the limit)
        self.expert_activation = self.activation
        limit = float(self.setting(layout["expert_clamp"]) or 0) if layout.get("expert_clamp") else 0.0
        if limit > 0:
            if self.activation != "silu":
                raise ValueError(f"model-template: the layout's expert_clamp clamps a SwiGLU gate, and the checkpoint's "
                                 f"is {self.activation}")
            self.expert_activation, caps = "clamped_silu", (limit, limit)
        if self.routed and self.expert_activation != "silu" and self.experts is not None:
            if "experts:activations" not in parts.facts("experts"):
                raise ValueError(f"model-template: the checkpoint's experts are gated by {self.expert_activation}, and the "
                                 f"experts plugin {parts.plugin('experts')} computes SwiGLU blocks alone (it does not "
                                 "provide experts:activations)")
            try:
                if caps:
                    self.experts.activate(self.expert_activation, caps=caps)
                else:
                    self.experts.activate(self.expert_activation)
            except (TypeError, ValueError) as error:
                raise ValueError(f"model-template: the checkpoint's experts are gated by {self.expert_activation}"
                                 + (f" with caps {caps}" if caps else "") + f", which the experts plugin "
                                 f"{parts.plugin('experts')} does not compute ({error})") from None
        # The experts slot's layer ids: the routed checkpoint layers in order, then the draft layer's (every experts
        # plugin holds layers 0 .. n - 1); the layers that run one checkpoint layer share its experts.
        slot_of = {source: k for k, source in enumerate(sorted(routed))}
        self.expert_ids = {layer: slot_of[self.sources[layer]] for layer in sorted(self.routed)}
        # The routed experts' input width: the hidden size, or a latent one (the layout's expert_hidden names its config
        # key: experts that run between a down and an up projection of the hidden row; a config without that key runs
        # them in the hidden width)
        self.expert_hidden = int((self.setting(layout["expert_hidden"]) if layout.get("expert_hidden") else None)
                                 or self.hidden)
        self.expert_slots = len(slot_of)
        self._slots_needed()

        # The rule a canvas of output tokens is written by, where the layout decodes canvases (canvas.py: blocks
        # .canvas_blocks()): its weights beside the decoder's layers load with them
        canvas_spec = layout.get("canvas")
        canvas_block = canvas_blocks()[canvas_spec["block"]] if canvas_spec is not None else None

        # -- names -----------------------------------------------------------------------------------------------------
        # The output head: lm_head at the root, else beside the decoder under a leading part of its prefix (the
        # checkpoint view's rule); none stored: tied to the embeddings
        self.head_base = self.view.head_matrix(self.residual.anchor(), self.matrices.has)
        tied = self.head_base is None
        embed_name = prefix + "embed_tokens.weight"
        # Where a routed layer's experts are stored under its prefix: the FFN's prefix (none for a block made at
        # its layer's), then the experts' own.
        ffn = dict(layout.get("ffn") or {})
        routed_block = self._block(ffn.get("routed", "moe") if ffn.get("block", "auto") == "auto" else ffn["block"])
        self.experts_at = (("" if getattr(routed_block, "at_layer", False) else ffn.get("prefix", "mlp."))
                           + ffn.get("experts", "experts."))
        experts_prefixes = sorted({f"{self.layer_prefix(i)}{self.experts_at}".rstrip(".") for i in self.routed})
        if self.mtp:
            experts_prefixes.append(self._draft_experts())
        seam = self.loop.seam if self.loop is not None else None
        outside = set(self.residual.names(prefix)) | set(seam.names(prefix) if seam is not None else ())
        if canvas_block is not None:
            outside |= {n for n in ck.names() if n.startswith(prefix + canvas_spec["prefix"])}
        tables = {}   # the lookup tables the layout's blocks read rows of: plan name -> (bytes, tensor prefix)
        for i in range(self.layers):
            for spec in self._before(i):
                found = getattr(self._block(spec["block"]), "tables", None)
                if found is not None:
                    tables.update(found(self, self.layer_prefix(i) + spec.get("prefix", ""), spec))
        tabled = tuple(at for _, at in tables.values())
        kept = [n for n in ck.names() if (n.startswith(prefix + "layers.") or n in outside
                                          or (not tied and n.startswith(self.head_base + ".")) or (self.mtp and n.startswith(self.draft_prefix)))
                and not n.startswith(tabled)]
        offloaded = [n for n in kept if self.offload and any(n.startswith(p) for p in experts_prefixes)]

        # -- the plan ----------------------------------------------------------------------------------------------------
        linear = [i for i, k in enumerate(self.kinds) if k == "linear_attention"]
        # The KV pools' bytes as the kv_cache plugin prices a position (its position_bytes), whole pages of the
        # plugin's page (its `page` option: one definition, the pools made below take it too).
        self.page = int(getattr(parts["kv_cache"], "page", None) or PAGE)
        kv_bytes = self.kv_device_bytes(getattr(parts["kv_cache"], "position_bytes", None))
        self.page_bytes = max(1, int(kv_bytes or 0) // -(-self.kv_tokens // self.page))   # a KV page, every pool
        declared = self.declared
        state_bytes = self._state_bytes(linear)
        self.activations = self.step_plan.activations(int(options["activations_mib"]) << 20)
        away = set(offloaded)   # once: a checkpoint of routed experts names hundreds of thousands of tensors
        tensors = {name: ck.nbytes(name) for name in kept if name not in away}
        if self.routed and self.experts is not None and "experts:mxfp8" not in parts.facts("experts"):
            # MXFP8 expert stacks an experts plugin without MXFP8 bundles takes as their BF16 values (MoE): two bytes a
            # code where the checkpoint keeps one
            for base in experts_prefixes:
                for part in ("gate_up_proj", "down_proj"):
                    name = f"{base}.{part}.weight"
                    if name in tensors and self.matrices.has(f"{base}.{part}") \
                            and self.matrices.format(f"{base}.{part}") == "mxfp8":
                        tensors[name] *= 2
        # The token embeddings: a lookup table a placement may put off the device where they can be read in place,
        # else a device weight like any other.
        self.embed_plan = "tables.embed_tokens" if self._embed_in_place(embed_name) else "embed_tokens"
        tensors[self.embed_plan] = self._table_bytes([embed_name], ck.nbytes(embed_name))
        # A head of padded rows: in speed mode up to a multiple of 16 where the file stores that many (an FP8 head's
        # rows, quantized-projections' cuBLASLt shape), the logits cut back to the vocabulary
        head_name = self.head_base if not tied else prefix + "embed_tokens"
        self.head_rows = self.vocabulary
        if self.speed and self.vocabulary % 16:
            self.head_rows = min(-(-self.vocabulary // 16) * 16, self.matrices.rows(head_name))
        self._held_bytes(tensors, head_name, tied, tuple(experts_prefixes))
        copies = getattr(self.residual, "copies", None)   # a loop whose passes hold matrices of their own (Made)
        if copies is not None:
            tensors.update({name: nbytes * copies(name) for name, nbytes in tensors.items()})
        tensors.update({name: self._table_bytes(sorted(n for n in ck.names() if n.startswith(at) and n.endswith("weight")),
                                                nbytes) for name, (nbytes, at) in tables.items()})
        tensors.update({"kv": kv_bytes, "states": state_bytes, "activations": self.activations})
        if image_block is not None:
            tensors["images"] = image_block.device_bytes(self, image_spec)
        # A drafter technique's cache positions a round slot: the KV's, a round's width and the rows its pass writes
        # past the pending token (spare)
        self.draft_tokens = self.kv_tokens + self.width + (self.draft_block.spare if self.draft_block is not None else 0)
        if self.draft_block is not None:
            tensors["drafter"] = self.draft_block.device_bytes(ck, self.vocabulary, self.concurrency, self.draft_tokens)
        # The vocabulary shortlists (shortlist.py): each the head's rows of its ids, a copy beside the full head
        self.shortlist_asked = self._shortlists_asked(options, asked)
        if self._copies_draft_head(options):
            head_bytes = ck.nbytes(self.head_base + ".weight" if not tied else embed_name)
            tensors["draft_head"] = head_bytes // 2 if options["draft_head"] == "nvfp4" else head_bytes
        for key, size in self.shortlist_asked.items():
            stored = ck.nbytes(self.head_base + ".weight" if not tied else embed_name)
            tensors[key] = -(-stored * min(-(-size // shortlists.ROWS_MULTIPLE) * shortlists.ROWS_MULTIPLE,
                                           self.vocabulary) // max(self.vocabulary, 1))
        if self.mtp and self._draft_moe():
            self.expert_ids[self.layers] = self.expert_slots
            self.expert_slots += 1
        # The format the experts slot holds every layer's experts in: the first routed layer's. A draft layer's
        # experts stored otherwise are re-encoded to it (draft-only: the target verifies every draft).
        self.expert_format = None
        if self.routed:
            self.expert_format = self._stored_format(f"{self.layer_prefix(min(self.routed))}{self.experts_at}")
        # The target layers' experts re-encoded as they load (option experts_encode): the slot is begun with the format
        # they are held in, every expert block re-encodes to it (expert_want), and the plan counts them at its bytes.
        self.experts_encode = self._experts_encode(tensors, experts_prefixes)
        if self.offload:
            moe, fmt, stored = config.moe, self.expert_format, {}
            if fmt.startswith("gguf:") and not self.matrices.stored_experts:
                fmt = "bf16"
            if fmt.startswith("gguf:"):   # each layer's experts as the file stores them: its formats, a layer each
                fmt, stored["formats"] = "gguf", {
                    k: self.matrices.expert_formats(f"{self.layer_prefix(i)}{self.experts_at}" if i < self.layers
                                                    else self._draft_experts() + ".")
                    for i, k in self.expert_ids.items()}
            elif "experts:mixed" in parts.facts("experts"):   # layers stored in several formats: each as stored
                held = {k: self._held_format(i) for i, k in self.expert_ids.items()}
                if len(set(held.values())) > 1:
                    fmt, stored["formats"] = "mixed", held
            # what the slot is begun with; a GGUF's layers each keep their own formats
            if fmt != "mixed":   # (a mixed one's draft layer is re-encoded to its first layer's)
                self.expert_format = None if fmt == "gguf" else fmt
            # decode_rows and top: the most rows one decode round runs through a layer, the slots a layer whose misses
            # go over the link may take a round. A captured round's victims are listed once, so every plan of the
            # round counts: the draft layer runs each request's catch-up (width + 1 columns) and then its chain's
            # width - 1 steps (MtpHead), the decoder's layers a verify of width + 1 columns.
            rows = self.width + 1 + max(0, self.width - 1)
            self.experts.begin(self.expert_slots, moe.experts, fmt, self.expert_hidden, config.expert_width(),
                               device_bytes=kv_bytes + state_bytes + self.activations,
                               decode_rows=self.concurrency * rows, top=moe.experts_per_token,
                               host_bytes=self._host_tables(tensors), **stored)
        free = self._free()   # after the load's own temporaries go back to the device
        placed = self.placed = self._place_with_marks(tensors, free, linear)
        if any(place != "device" for name, place in placed.items() if not name.startswith("tables.")):
            raise ValueError("model-template keeps every weight, the KV and the states on the device (routed experts "
                             "off it through an experts plugin that places them: expert-offload)")

        # -- the weights, read ahead of the loads below (LoadContext.reads): what the engine's last start took, or at a
        # first one every kept tensor but the routed experts (their block reads them, or restores its packed store)
        # and the token embeddings a placement reads in place
        if reads is not None:
            if self.draft_companion is not None:
                self.draft_companion.ck.reads = reads
            if callable(getattr(ck, "spans", None)):
                reads.expect(self._trunk(ck, kept, tuple(experts_prefixes),
                                         {embed_name} if self.embed_plan.startswith("tables.") else ()))
        # an experts store reopened from its file is read in from here, beside the loads below
        read_ahead = getattr(self.experts, "read_ahead", None) if self.offload else None
        if callable(read_ahead):
            read_ahead()

        # -- the embedding rows (first, while the device has the room for the table in transit) ------------------------
        self.embed = self._embedding(embed_name)

        # -- the layers ------------------------------------------------------------------------------------------------
        self.residual.load(prefix)
        if seam is not None:
            seam.load(prefix)
        self.head = self.matrices.load([head_name], "head", rows=self.head_rows)
        self.rope = Rope(config, self.head_dim, self.device)
        scale = layout.get("embed_scale")
        if scale not in (None, "sqrt_hidden"):
            raise ValueError(f"model-template: the layout's embed_scale is sqrt_hidden, not {scale!r}")
        self.embed_scale = float(torch.tensor(self.hidden ** 0.5).to(torch.bfloat16)) if scale else None
        self.softcap = float(self.setting(layout["logit_softcap"]) or 0.0) if layout.get("logit_softcap") else 0.0
        if layout.get("logit_multiplier"):
            self.logit_multiplier = float(self.setting(layout["logit_multiplier"]) or 1.0)
        if layout.get("logit_scale"):   # a learned factor a token of the vocabulary: its tensor over a config value
            stated = layout["logit_scale"]
            self.logit_scale = (self.ck.get(stated["tensor"], self.device).float()[:self.vocabulary]
                                / float(self.setting(stated["over"]) if stated.get("over") else 1.0))
        # The recurrence's geometry, from the block that runs the linear-attention layers (gated-delta's geometry())
        geometry = next((cls.geometry for spec in (self.layout.get("mixers") or {}).values()
                         for cls in [self.blocks.get(spec.get("block"))] if callable(getattr(cls, "geometry", None))),
                        None) if linear else None
        self.geometry = geometry(self) if geometry else None
        self.decoder = []
        for i, kind in enumerate(self.kinds):
            p = self.layer_prefix(i)
            before = [self._block(spec["block"])(self, i, p + spec.get("prefix", ""), spec) for spec in self._before(i)]
            self.decoder.append(Layer(kind, self._mixer(i, p), self._ffn(i, p), self.residual.layer(p), before,
                                      self.loop.load_layer(i, self.sources[i], p) if self.loop is not None else None))
        # The ids some blocks read beside each token's own (hashed n-grams): each token's window of this many ids.
        self.window_tokens = max((getattr(block, "token_window", 0) for layer in self.decoder
                                  for block in layer.before), default=0)
        self._check_router()
        if image_block is not None:
            self.images = image_block(self, image_spec)
        if canvas_block is not None:
            self.canvas = canvas_block(self, prefix + canvas_spec["prefix"], canvas_spec)

        # -- the MTP layer (draft-only: its matrices may be re-encoded, the stored target verifies every draft) ----------
        self.mtp_layer, self.draft_matrix = None, self.head
        if self.mtp:
            encode = self.options["mtp_encode"]
            self.mtp_layer = self._draft_layer(p=self.draft_prefix, encode=None if encode == "bf16" else encode)
            if self._copies_draft_head(options):
                self.draft_matrix = self._head_slices(int(options["draft_head_slices"]), options["draft_head"],
                                                      head_name)
        settle = getattr(self.experts, "settle", None)
        if settle is not None:   # the last layer's experts, packed on the experts plugin's thread (moe: later)
            settle()
        self.draft_bytes = self._draft_bytes(tied, embed_name) if self.mtp else 0
        self.head_shortlist, self.draft_shortlist = self._shortlists(head_name)
        # A drafter technique's head (feature_head: it reads the prompts' feature rows, the residual's tapped rows
        # then the final-normed row): its weights and the head folded through ours, while the checkpoint is open
        self.feature_head = None
        if self.draft_block is not None:
            taps = self.taps = tuple(self.draft_block.taps(len(self.sources)))   # residual.py drives any residual
            self.feature_head = self.draft_block.head(taps, self.concurrency, self.width, self.draft_tokens,
                                                      lambda c: c.get(head_name + ".weight", "cpu")[:self.vocabulary])
            self.draft_bytes = self.draft_block.weight_bytes(ck, self.vocabulary)
            if getattr(self.draft_block, "target_pass", False):   # the target itself drafts: its pass reads the trunk
                self.draft_bytes += self._trunk_bytes(tied, embed_name)

        if reads is not None:   # every weight is loaded: nothing is read beside what is made and measured from here
            reads.finish()
        drop_holds = getattr(ck, "drop_holds", None)
        if drop_holds is not None:   # the layers are loaded: the memory their experts were read into goes now
            drop_holds()

        # -- the pools -------------------------------------------------------------------------------------------------
        kv = parts["kv_cache"]
        made_pools = self.made_pools = {}   # as the plugins made them, for Core's rounds, prompt graphs and prompt cache
        for spec in self.planned_pools():   # the KV pools Shape resolved, which the plugin's resolve() priced
            window = spec["sliding"]
            extra = dict(sliding=window, span=self.chunk + self.width + 1, positions=self.kv_tokens) if window else {}
            if spec["value_dim"] is not None:
                extra["value_dim"] = spec["value_dim"]
            if spec["stride"] > 1:
                extra["stride"] = spec["stride"]
            made = made_pools[spec["key"]] = kv.pool(spec["layers"], spec["kv_heads"], spec["head_dim"],
                                                     spec["tokens"], self.device, spec["dtype"], page=self.page, **extra)
            if spec["kind"] == "kv" and self.kv_scales:
                for i in spec["layers"]:
                    made.set_scales(i, *self.decoder[i].mixer.kv_scales)
        if linear:
            heads, keys, values, conv, kernel, key_heads = self.state_shape()
            # (rows: the rounds' slots, which a commit that keeps a state per slot sizes itself by)
            made_pools["states"] = self.recurrence.pool(linear, heads, keys, values, self.device,
                                                        self.state_sequences,
                                                        widest=self.width, conv=(conv, kernel),
                                                        key_heads=key_heads, rows=self.concurrency)
            if hasattr(self.recurrence, "spans"):   # a span past its exact_rows rounds by the prompt's chunking
                self.recurrence.spans(self.chunk)
        for d in declared:
            if d["kind"] == "window":   # a convolution's window (the pools of keys are KV pools, made above)
                if self.recurrence is None:
                    raise ValueError(f"model-template: the selection leaves recurrence empty, which keeps the "
                                     f"convolution window {d['key']}")
                made_pools[d["key"]] = self.recurrence.pool(
                    d["layers"], 1, 1, 1, self.device, self.state_sequences, widest=self.width,
                    conv=(d["channels"], d["kernel"], d.get("dilation", 1)), rows=self.concurrency)
        # The pools by what follows them: the draft layer's (a row behind the target's: written from the token after),
        # the state pools (a sequence's recurrent state and convolution windows), and the rest, KV and keys a position.
        windows_declared = {d["key"] for d in declared if d["kind"] == "window"}
        self.draft_keys = [k for k in made_pools if k == "mtp" or (isinstance(k, str) and k.startswith("mtp-"))]
        self.state_keys = [k for k in made_pools if k == "states" or k in windows_declared]
        aside = set(self.draft_keys) | set(self.state_keys)
        self.kv_keys = [k for k in made_pools if k not in aside]
        # The pool a kept sequence's length is read from and the prompt cache is priced against: a full one where any
        # holds every position (a sliding window's ring holds at most its ring of a sequence).
        self.pool = made_pools.get("kv") or next((made_pools[k] for k in self.kv_keys
                                                  if not getattr(made_pools[k], "sliding", 0)), made_pools[self.kv_keys[0]])
        self.kv_pools = [made_pools[k] for k in self.kv_keys]
        self.state_pools = [made_pools[k] for k in self.state_keys]
        self.draft_pools = [made_pools[k] for k in self.draft_keys]
        self.states = self.state_pools[0] if self.state_pools else None
        self.pools = {key: self.program.face("pool", pool) for key, pool in made_pools.items()}   # as the blocks call them
        pages = -(-self.kv_tokens // self.page)
        # Admission: every request's prompt, output and a round's verify rows reserved as it opens (a running request is
        # never preempted), or with option admission replay on actual use, Core preempting and replaying a request the
        # pages run short for (UsePages; pressure, held)
        self.reservations = (UsePages(pages, self.page, self.context, step_rows=self.width + 1) if self.replay else
                             PageReservations(pages, self.page, self.context, verify_rows=self.width + 1))
        self.stops = stop_tokens(self.whole)
        self.handles = 0
        if self.offload:
            self.experts.open()

        # -- passes: prompt spans run layer by layer where a layer's experts come to the device for a chunk ---------------
        # What a pass asks of a layer: the KV pools its blocks write (their slots are reserved for each chunk as it
        # runs the layer) or read beside them (a mixer's `beside`: a loop's first pass's), and the state pools that
        # follow it (they accept each chunk as it ran).
        self.layer_pools = [[key for key in dict.fromkeys((
            getattr(layer.mixer, "pool", None), getattr(layer.mixer, "index", None),
            *getattr(layer.mixer, "beside", ()))) if key in self.kv_keys] for layer in self.decoder]
        # The bytes a token its layers leave later ones beside the residual's state (Context.shared: a mixer's `leaves`,
        # until its layer `until`), at most: what a prompt's pass counts for each chunk it keeps between layers
        self.left_bytes = max(sum(getattr(mixer, "leaves", 0) for j, mixer in enumerate(
            layer.mixer for layer in self.decoder) if j <= i <= getattr(mixer, "until", j))
            for i in range(len(self.decoder)))
        self.layer_states = [[made_pools[key] for key in dict.fromkeys(
            [getattr(layer.mixer, "pool", None)] + [getattr(block, "pool", None) for block in layer.before]
            + list(getattr(layer.mixer, "windows", ())))
            if key in self.state_keys] for layer in self.decoder]
        self.passes, self.passes_reason = self._passes(options)
        self.pass_bytes = int(options["pass_mib"]) << 20
        # A step of a pass ends within the span budget and half the cancel grace: a cancel then also gives back
        # what the pass holds (its states, the pages it reserved), which costs the driver time by the gigabyte.
        self.pass_seconds = min(self.step_plan.seconds(options["span_seconds"]), GRACE / 2)
        self.passed = {"passes": 0, "tokens": 0, "steps": 0, "chunks": 0, "dropped": 0, "open": 0}

        # -- spans: every prompt step within the cancel grace and the device's room ----------------------------------------
        self.spans = self._spans(options)
        # The most prompt tokens a pass holds (Core's prefill_pass_tokens): those whose states its budget keeps, a
        # prefill chunk at least.
        self.pass_tokens = max(self.chunk, min(self.context, self.pass_bytes // residual.carry(self, 2))
                               // QUANTUM * QUANTUM)
        self.ck.close()
        self.ck = None   # the file handles go: every tensor is where its plan put it

        # -- the prompt cache --------------------------------------------------------------------------------------------
        # Made before the rounds and prompt chunks, so its host arena is touched on a thread of its own while they are
        # made; a load refused after it closes it, leaving no tiers' threads or pinned arena behind.
        self.cache, self.tiers_reason = None, None   # tiers_reason: why the options' host and disk tiers are off
        if self.kept:
            pools = list(self.kv_pools) + [_MtpRows(pool) for pool in self.draft_pools]
            tiers = self._tiers(context, options)
            self.cache = PromptCache(pools, states=list(self.state_pools), entries=self.kept,
                                     marks=self.prompt_marks, marking=1, tail=PROMPT_TAIL, tail_least=PROMPT_CUT,
                                     spread=PROMPT_TAIL if self.prompt_marks > 2 else 0,
                                     shared_least=SHARED_LEAST if self.prompt_marks > 2 else 0, tiers=tiers)
            self.tiers_reason = self.tiers_reason or self.cache.tiers_off
        elif _tiers_asked(options):
            self.tiers_reason = "the prompt cache is off (prompt_cache 0): the tiers copy what it keeps"
        try:
            self._rounds_and_chunks(parts, options)
        except BaseException:
            if self.cache is not None:
                self.cache.close()
            raise

    def _rounds_and_chunks(self, parts, options):
        """Core's captured rounds and the captured prompt chunks the options ask."""
        # -- rounds ------------------------------------------------------------------------------------------------------
        uses = ["projections", "attention", "kv_cache", "norms", "embeddings"] + [
            slot for slot, part in (("recurrence", self.recurrence), ("router", self.router),
                                    ("experts", self.experts)) if part is not None]
        self.uses = uses
        self.rounds, self.slots, self.draft_head, self.ring = None, [], None, None
        self.trees = False
        if options["rounds"]:
            from crit_plugins.rounds import TRIALS, Rounds, TokenRing, draft_widths, width_policy
            pools = list(self.made_pools.values())
            if self.window_tokens > 1:   # each round slot's last ids, which a verify's windows start from
                self.ring = TokenRing(self.concurrency, self.window_tokens - 1, self.device)
                pools.append(self.ring)
            drafting = {}
            if self.mtp or self.draft_block is not None:
                self.trees = self.drafter is not None and "draft:tree" in parts.facts("drafter")
                if self.trees:
                    self._check_trees(parts)
                    # each verify node's rotary position and parent column (_tree_batch), made before any capture
                    self.tree_rows = self.torch.zeros(2, self.concurrency * (self.width + 1), dtype=self.torch.int64,
                                                      device=self.device)
                self.draft_head = self.feature_head or MtpHead(self, self.concurrency, self.width, trees=self.trees)
                policy, widths = draft_widths(options["width_policy"],
                                              [w for w in str(options["widths"]).split(",") if w.strip()], self.width,
                                              misses=self.offload)
                drafting = dict(drafter=self.drafter, head=self.draft_head, widths=widths,
                                width_policy=width_policy(policy, **(TRIALS if policy == "load" and self.offload
                                                                     else {})))
            self.rounds = Rounds(self, self.sampler, rows=self.concurrency, widest=self.width, device=self.device,
                                 pools=pools, parts=parts, uses=uses, stops=STOPS, logprobs=TOP,
                                 vocabulary=self.vocabulary, sampled=True, continuation=CONTINUATION,
                                 packed=bool(options.get("ragged_verify")) and bool(drafting), **drafting)

        # -- captured prompt chunks ----------------------------------------------------------------------------------------
        self.prompts, self.prompts_refused, self.chunk_rows, self.chunk_drafts = None, None, False, False
        # An MTP layer over residual streams reads the streams of a prompt's rows: a captured chunk returns them beside
        # the head rows ([streams | head rows]) and the step splits them.
        self.chunk_streams = bool(self.mtp and self.feature_head is None and self.residual.width != self.hidden)
        from crit_plugins.prompt_graphs import buckets_of
        buckets = buckets_of(options["prompt_buckets"], self.chunk)
        eager = sorted({type(block).__name__ for layer in self.decoder for block in (layer.mixer, *layer.before)
                        if not getattr(block, "captures_prompts", True)})
        if buckets and eager:
            # A captured chunk's forward reads the batch's device tensors alone and gives the head's rows: a block
            # that plans a chunk on the host (its sequence's page table) keeps every chunk eager.
            self.prompts_refused = f"prompt chunks run eager: {', '.join(eager)} plan a chunk on the host"
            if self.device.type == "cuda":   # a fallback the engine's facts carry (plain_steps)
                from crit_plugins.policy import record_plain_steps
                record_plain_steps("prompts", [self.prompts_refused])
        elif buckets:
            from crit_plugins.prompt_graphs import PromptGraphs
            # A drafter technique's head that reads the feature rows and positions alone has its prompt rows computed
            # inside the chunk (draft_cache.py): no host work and no step memory between a replay and the next.
            self.chunk_rows = (self.pools.get("mtp") is None and callable(getattr(self.feature_head, "keep", None))
                               and not self.feature_head.next_token)
            # An MTP layer's keys and values of the chunk's positions too, from the tokens after them (_prompt_forward).
            self.chunk_drafts = self.pools.get("mtp") is not None and self.mtp_layer is not None \
                and getattr(self.mtp_layer["layer"].mixer, "captures_prompts", True)
            # The batch carries the ids before a chunk for the blocks that read token windows (its history).
            self.prompts = PromptGraphs(self._prompt_forward, device=self.device, buckets=buckets, parts=parts,
                                        uses=uses, history=max(self.window_tokens - 1, 0),
                                        pools=[p for k, p in self.made_pools.items() if k not in self.draft_keys],
                                        next_pools=self.draft_pools if self.chunk_drafts else None,
                                        needs=self.spans.bytes)
            if not self.prompts.problems:
                from crit_plugins.rounds import captures
                if captures() == "background" and self.rounds is not None:
                    # captured after the load, after the rounds, on their thread: chunks run eager until then
                    self.rounds.later_work = [lambda bucket=bucket: self.prompts.capture(bucket)
                                              for bucket in reversed(self.prompts.buckets)]
                else:
                    self.prompts.prepare()

    # -- composing -----------------------------------------------------------------------------------------------------
    def _tiers(self, context, options):
        """The prompt cache's host and disk tiers the options ask (prompt_cache_host_share, prompt_cache_disk within
        prompt_cache_disk_gib), keyed by Core's engine fingerprint (LoadContext.fingerprint, asked at the tiers' first
        use) and weighing a restore against the prefill the spans predict, or None: where the options ask none, and off
        with the reason in the facts where a pool cannot give its rows (a sliding window's ring), the load has no
        fingerprint or the device is no CUDA device (its pools are host memory already: only a disk tier asked runs
        there). The host tier is on by default (a share of 0.1); an explicit 0 turns it off."""
        if not _tiers_asked(options):
            return None
        share, folder = float(options.get("prompt_cache_host_share") or 0.0), str(options.get("prompt_cache_disk") or "")
        if share > 0 and getattr(self.device, "type", None) != "cuda":
            share = 0.0
            if not folder:
                self.tiers_reason = (f"the host tier copies a CUDA device's rows into pinned host memory: on "
                                     f"{self.device} the pools are host memory already")
                return None
        fingerprint = getattr(context, "fingerprint", None)
        ring = [k for k in self.kv_keys if getattr(self.pools[k], "sliding", 0)]
        if not callable(fingerprint):
            self.tiers_reason = "the load gives no engine fingerprint to key copies by"
        elif ring:
            self.tiers_reason = f"a sliding window's ring holds no prefix to copy: {', '.join(map(str, ring))}"
        if self.tiers_reason:
            return None
        from crit_plugins.prompt_tiers import PromptTiers
        disk = None
        if folder:
            import shutil
            from ..checkpoint_storage.raw_files import RawStore
            gib = float(options.get("prompt_cache_disk_gib") or 0.0)
            from pathlib import Path
            Path(folder).mkdir(parents=True, exist_ok=True)
            budget = int(gib * (1 << 30)) if gib > 0 else shutil.disk_usage(folder).free // 2   # half the free space
            disk = RawStore(folder, max(budget, 1 << 20))
        prefill = getattr(self.spans, "prefill_seconds", None)
        return PromptTiers.sized(share, disk, fingerprint, prefill=prefill)

    def _free(self):
        """The bytes the engine's device has free for a plan: the card's, or on the CPU the host's available memory."""
        return free_device_bytes(self.device) if self.device.type == "cuda" else _host_available()

    def _slots_needed(self):
        """The slots the layout's blocks call, refused here (naming the slot) when the selection leaves one empty."""
        missing = []
        if "linear_attention" in self.kinds and self.recurrence is None:
            missing.append("recurrence (the gated-delta layers)")
        if self.routed and (self.router is None or self.experts is None):
            missing.append("router and experts (the routed MLPs)")
        if missing:
            raise ValueError("model-template: the selection leaves " + " and ".join(missing) + " empty")

    def state_shape(self):
        """(heads, keys, values, convolution channels, convolution kernel, key heads) of the recurrence's state pool:
        the linear-attention block's own (its class's state_shape(model): Mamba-2's from its config keys), else the
        config's linear_* sizes (a gated delta net)."""
        found = next((cls.state_shape for spec in (self.layout.get("mixers") or {}).values()
                      for cls in [self.blocks.get(spec.get("block"))] if callable(getattr(cls, "state_shape", None))),
                     None)
        if found is not None:
            return tuple(int(v) for v in found(self))
        lin = self.config.linear
        conv = 2 * lin.num_key_heads * lin.key_head_dim + lin.num_value_heads * lin.value_head_dim
        return (lin.num_value_heads, lin.key_head_dim, lin.value_head_dim, conv, lin.conv_kernel_dim,
                lin.num_key_heads)

    def rope_for(self, layer, head_dim):
        """The rotary table of a layer's attention: its layer type's where the config keys its rope by layer type
        (each type its own base, type and rotated share, at heads of `head_dim`), else the model's."""
        kind = self.types[layer] if layer < len(self.types) else None
        rope = next((entry.rope for entry in self.config.rope_by_layer_type if entry.layer_type == kind), None)
        if rope is None:
            return self.rope_of(head_dim)
        found = self._ropes.get((kind, head_dim))
        if found is None:
            found = self._ropes[(kind, head_dim)] = Rope(self.config, head_dim, self.device, rope)
        return found

    def rope_of(self, dim):
        """The config's rotary table for heads of `dim` rotated values (the model's own where that is its head)."""
        if 2 * self.rope.freqs.numel() == dim or self.head_dim == dim:
            return self.rope
        found = self._ropes.get(dim)
        if found is None:
            found = self._ropes[dim] = Rope(self.config, dim, self.device)
        return found

    def kernel(self, name):
        """crit's kernel `name` for a block, built for this machine, its functions the step program's to launch (a
        crit_plugins.program Face), or None (the block then runs its torch form):
        the model plugin's plugin.json declares it, else the models core's (the kernels its techniques load). A kernel
        no folder declares is the plugin's error (PluginError); one that fails to load here is the declared torch
        form, recorded as a fallback with the error (crit_plugins.kernels.record_fallback), so the engine's facts say
        so."""
        if self.device.type != "cuda":
            return None
        from crit_plugins.kernels import load_kernel, record_fallback
        from crit_plugins.manifest import PluginError
        from .blocks import core_folder
        folders = [folder for folder in (self.folder, core_folder()) if folder is not None]
        for folder in folders:
            try:
                return self.program.face(name, load_kernel(name, folder=folder))
            except (PluginError, FileNotFoundError):   # not declared there: the next folder's declaration
                continue
            except Exception as error:  # noqa: BLE001 - the declared torch form, recorded with the error's cause
                text = str(error).strip()
                record_fallback(name, folder=folder,
                                reason=f"{type(error).__name__}: {text.splitlines()[-1] if text else ''}"[:300])
                return None
        raise PluginError(f"model-template: kernel {name} is declared by neither the model plugin's plugin.json nor "
                          "the models core's: add it to the plugin's \"kernels\" with its fallback")

    def _mixer(self, layer, p):
        spec = self._layer_spec(layer)
        return self._block(spec["block"])(self, layer, p + spec.get("prefix", ""), spec)

    def _ffn_block(self, layer, p, routed=None):
        """(the FFN block's class of the layer, the prefix it reads, its spec): the layout's block, auto the routed
        one (moe) for a routed layer and the dense one (swiglu) for another."""
        spec = dict(self.layout.get("ffn") or {"block": "auto"})
        name = spec.get("block", "auto")
        if name == "auto":
            name = (spec.get("routed", "moe") if (layer in self.routed if routed is None else routed)
                    else spec.get("dense", "swiglu"))
        made = self._block(name)
        return made, p if getattr(made, "at_layer", False) else p + spec.get("prefix", "mlp."), spec

    def experts_prefix(self, layer):
        """The prefix of decoder layer `layer`'s routed experts in the checkpoint, or None where it is no routed layer
        of the decoder (an experts block reads the next layer's ahead: Checkpoint.hold_next)."""
        if not 0 <= layer < len(self.kinds) or layer not in self.expert_ids:
            return None
        made, prefix, spec = self._ffn_block(layer, self.layer_prefix(layer))
        found = getattr(made, "experts_prefix", None)
        return found(prefix, spec) if callable(found) else None

    def _ffn(self, layer, p, routed=None):
        made, prefix, spec = self._ffn_block(layer, p, routed)
        block = made(self, layer, prefix, spec)
        if callable(getattr(block, "load_experts", None)):   # a block of routed experts (moe's)
            loaded = self.__dict__.setdefault("_experts_loaded", set())   # a looped layer's experts: once
            if block.slot not in loaded and not (self.offload and getattr(self.experts, "complete", False)):
                block.load_experts()
            loaded.add(block.slot)
        return block

    def _check_router(self):
        if self.router is None or not self.routed:
            return
        routing = getattr(self.router, "routing", None)
        if routing is None:
            return
        rule = next((getattr(cls, "router_rule", None) for cls in self.blocks.values()
                     if callable(getattr(cls, "router_rule", None))), None)
        if rule is None:
            return
        wanted = rule(self.config.moe, self.layout.get("defaults"))
        found = {k: getattr(routing, k) for k in wanted if hasattr(routing, k)}
        wrong = {k: v for k, v in wanted.items() if k in found and found[k] != v}
        if wrong:
            raise ValueError("model-template: the checkpoint routes its experts by " + ", ".join(
                f"{k}={v}" for k, v in wanted.items()) + "; set the router plugin's options to it (it has " + ", ".join(
                f"{k}={found[k]}" for k in wrong) + ")")

    def _draft_ffn_at(self):
        """The draft layer's prefix of its FFN's sublayer: its decoder layer's own (layers.0.), or the later sublayer
        the layout's draft ffn_at names (a draft layer of an attention sublayer, then an experts sublayer)."""
        return self.draft_prefix + ((self.layout.get("draft") or {}).get("ffn_at") or "layers.0.")

    def _draft_experts(self):
        """The draft layer's routed experts' prefix (no trailing dot)."""
        ffn = dict(self.layout.get("ffn") or {})
        return f"{self._draft_ffn_at()}{ffn.get('prefix', 'mlp.')}{ffn.get('experts', 'experts.')}".rstrip(".")

    def _draft_moe(self):
        if self.draft_prefix is None:
            return False
        ffn = dict(self.layout.get("ffn") or {})
        return f"{self._draft_ffn_at()}{ffn.get('prefix', 'mlp.')}gate.weight" in self.ck

    def _draft_layer(self, p, encode):
        """The checkpoint's MTP layer: the residual's input from the next token's embedding and the target's feature
        (residual.py), one full-attention decoder layer of the model's own blocks in its own KV pool (layer id
        `layers`), the residual's own end."""
        layer = self.layers
        lp = p + "layers.0."
        spec = self._spec("full_attention")
        mixer = self._block(spec["block"])(self, layer, lp + spec.get("prefix", ""),
                                           {**spec, "window": 0, "pool": "mtp"})
        ffn = self._ffn(layer, self._draft_ffn_at(), routed=self._draft_moe())
        return {"res": self.residual.draft(p, encode), "layer": Layer("full_attention", mixer, ffn, None)}

    def _stored_rows(self, name):
        """Whether `name` is a table of a GGUF block format the embeddings plugin decodes on lookup (embeddings:gguf):
        then the table is kept as the file stores its rows, never decoded whole."""
        return (getattr(self.ck.headers[name], "stored", False)
                and "embeddings:gguf" in self.parts.facts("embeddings"))

    def _embed_in_place(self, name):
        """Whether the token embeddings can be read where the checkpoint stores them (an embeddings plugin with
        embeddings:host reads rows from the checkpoint's file): BF16 rows, or a GGUF's stored rows the plugin decodes
        (embeddings:gguf), at a known place of a file."""
        info = self.ck.headers[name]
        rows = info.dtype == "BF16" and not getattr(info, "stored", False) or self._stored_rows(name)
        return (rows and hasattr(info, "data_begin") and len(info.shape) == 2
                and "embeddings:host" in self.parts.facts("embeddings"))

    def _table_bytes(self, names, nbytes):
        """The plan's bytes of a lookup table (its row tensors `names`, stored in `nbytes`): what the embeddings plugin
        holds it in (its held_bytes: lookup-table-rows' `rows` option, BF16 by default), else as stored."""
        held = getattr(self.parts["embeddings"], "held_bytes", None)
        if held is None or not names:
            return nbytes
        info = self.ck.headers[names[0]]
        if len(info.shape) != 2:
            return nbytes
        stored = "gguf" if getattr(info, "stored", False) else info.dtype
        return held(stored, sum(int(self.ck.shape(n)[0]) for n in names), int(info.shape[1]), nbytes)

    def _host_tables(self, tensors):
        """The bytes of the lookup tables (`tables.` groups) the load will hold in host memory off the device: where
        the embeddings plugin's `place` puts them there (`host`), or, at `auto`, where the placement's off_device names
        them (a resident table, held in registered memory or its file's registered pages). Tables at `files` count
        nothing: their rows are read a few a token with positioned reads, and the pages those reads leave are page cache
        the kernel takes back under pressure, not memory the host must keep for them (counting the whole table moved a
        21.5 GB n-gram table's model's 66 GB of experts from host memory to a file, at a twentieth of the speed). An
        experts plugin that places its experts in host memory counts them before it chooses (expert-offload's
        begin(host_bytes)). At auto, tables the experts' host memory sends to files (_tables_in_files) count nothing."""
        place = getattr(self.parts["embeddings"], "place", "auto") or "auto"
        tables = {name: size for name, size in tensors.items() if name.startswith("tables.")}
        if place in ("device", "files") or (place == "auto" and self._tables_in_files()):
            return 0
        if place == "host":
            return sum(tables.values())
        off = getattr(self.parts["placement"], "prefixes", ())
        return sum(size for name, size in tables.items() if any(name.startswith(prefix) for prefix in off))

    def _tables_in_files(self):
        """Whether the lookup tables a placement puts off the device at place auto are read from their files instead
        of held in host memory: where the routed experts are off the device too (experts:offload) and the embeddings
        plugin reads a table from its files (reads_files: lookup-table-rows). Host memory is then the experts': a
        table's few rows a token read from its files (page cache while memory is free) cost next to nothing, experts
        moved from host memory to a file most of the speed (a 21.5 GB n-gram table held in host memory left its
        model's 66 GB of experts the disk tier: about 5 instead of 127 tok/s)."""
        return bool(getattr(self, "offload", False)) and bool(getattr(self.parts["embeddings"], "reads_files", False))

    def _trunk(self, ck, names, experts, apart):
        """The spans (Checkpoint.spans) of the tensors `names` that are neither of the prefixes `experts` nor in
        `apart`, in the order the loads ask for them: what is of no layer, then layer by layer, each as its files hold
        it."""
        base, layers = f"{self.prefix}layers.", {}
        for layer, source in enumerate(self.sources):
            layers.setdefault(str(source), layer)

        def place(name):
            info = ck.headers[name]
            layer = layers.get(name[len(base):].partition(".")[0], len(layers)) if name.startswith(base) else -1
            return layer, str(info.shard), info.data_begin
        yield from ck.spans(sorted((n for n in names if not n.startswith(experts) and n not in apart), key=place))

    def _state_bytes(self, linear):
        """The state pools' bytes: the recurrent states of the layers `linear` and the declared convolution windows."""
        state_bytes = 0
        if linear:
            heads, keys, values, conv, kernel, key_heads = self.state_shape()
            n, cap = self.state_sequences + 1, self.width + 1
            # a pool whose key rows decay apart (the recurrence plugin's decay_keys) stashes a decay a key row
            decays = keys if getattr(self.recurrence, "decay_keys", False) else 1
            state_bytes = len(linear) * n * (heads * keys * values + conv * (kernel - 1) + 2 * conv * cap
                                             + 2 * cap * (key_heads * keys + heads * decays + heads * values)) * 4
            state_bytes = int(state_bytes * 1.05) + (32 << 20)
        for d in self.declared:
            if d["kind"] == "window":   # a convolution's window of each sequence and round row, FP32 (keys: KV)
                span = (d["kernel"] - 1) * d.get("dilation", 1) + 2 * (self.width + 1)
                rows = len(d["layers"]) * (self.state_sequences + 1)
                state_bytes += int(rows * d["channels"] * span * 4 * 1.05) + (8 << 20)
        return state_bytes

    def _place_with_marks(self, tensors, free, linear):
        """_place_groups, with fewer of the prompt cache's marks (option prompt_marks) where the states they take do not
        fit beside the rest: a request then recomputes more of a prompt it shares, and the engine still loads."""
        while True:
            try:
                return self._place_groups(dict(tensors), free)
            except MemoryError:
                if self.state_sequences <= self.sequences:
                    raise
                self.keep_marks(self.prompt_marks - 1)
                tensors["states"] = self._state_bytes(linear)

    def _place_groups(self, tensors, free):
        """Where each planned group lives: the placement plugin's plan, with every lookup table (a `tables.` group)
        where the embeddings plugin's `place` option puts them when it names a place (device, host or files): a table
        on the device is planned as a device group whatever the placement's off_device; one off it is left out of the
        device's plan, and in host memory must fit what the host has available. At auto, a table the plan puts in host
        memory is read from its files where the experts take host memory (_tables_in_files)."""
        place = getattr(self.parts["embeddings"], "place", "auto") or "auto"
        if place == "auto":
            placed = self.parts["placement"].plan(tensors, {"device": free, "host": _host_available()})
            if self._tables_in_files():
                placed.update({name: "files" for name, where in placed.items()
                               if name.startswith("tables.") and where == "host"})
            return placed
        if place not in ("device", "host", "files"):
            raise ValueError(f"model-template: the embeddings plugin places tables on the device, host or files, not "
                             f"{place!r}")
        tables = {name: tensors.pop(name) for name in [n for n in tensors if n.startswith("tables.")]}
        if place == "device":   # a name no off_device prefix matches, so the plan keeps it on the device
            tensors.update({"device-" + name: nbytes for name, nbytes in tables.items()})
        elif place == "host" and sum(tables.values()) > _host_available():
            raise MemoryError(f"model-template: the lookup tables need {sum(tables.values()) / 2**30:.2f} GiB of host "
                              f"memory (the embeddings plugin's place host), {_host_available() / 2**30:.2f} GiB is "
                              "available")
        placed = self.parts["placement"].plan(tensors, {"device": free, "host": _host_available()})
        if place == "device":
            for name in tables:
                placed[name] = placed.pop("device-" + name)
        else:
            placed.update(dict.fromkeys(tables, place))
        return placed

    def lookup_table(self, plan, names, width, dtype, format=None, scales=(), scale=1.0):
        """A lookup table (token embeddings, a block's hashed n-gram rows) through the embeddings slot, where the plan
        put `plan`: on the device (store), in host memory (open, resident) or read in place from the checkpoint's
        files (open). names: its row tensors in row order, as stored; scales: an NVFP4 table's scale tensors beside
        them; dtype: a 16 or 32-bit table's stored dtype, else the dtype its rows decode to. How the table is held
        (BF16, as stored, re-encoded) is the embeddings plugin's `rows` option, not the model's."""
        torch, ck = self.torch, self.ck
        gguf = format is not None and format.startswith("gguf:")
        if gguf and "embeddings:gguf" not in self.parts.facts("embeddings"):
            raise ValueError(f"model-template: {names[0]} is stored {format[5:]} (a GGUF block format), and the "
                             "embeddings plugin does not provide embeddings:gguf (lookup-table-rows decodes them)")
        place = self.placed.get(plan, "device")
        kind = {} if format is None else {"format": format, "scale": scale}
        if place == "device":
            def joined(tensors):
                if gguf:
                    return torch.cat([torch.from_numpy(ck.rows(n)) for n in tensors]).to(self.device)
                return torch.cat([ck.get(n, self.device) for n in tensors])
            if format is not None:
                kind["dtype"] = dtype
            if scales:
                kind["scales"] = joined(scales)
            return self._bf16_rows(self.embeddings.store(joined(names), **kind))
        if "embeddings:host" not in self.parts.facts("embeddings"):
            raise ValueError(f"model-template: the table {names[0]} lies off the device, and the embeddings plugin "
                             "does not provide embeddings:host (lookup-table-rows reads a table where the checkpoint "
                             "stores it)")

        def files(tensors):
            return {"paths": [str(ck.headers[n].shard) for n in tensors],
                    "offsets": [int(ck.headers[n].data_begin) for n in tensors],
                    "rows": [int(ck.shape(n)[0]) for n in tensors]}
        if scales:
            kind["scales"] = files(scales)
        return self._bf16_rows(self.embeddings.open(files(names), width, dtype, self.device, resident=place == "host",
                                                    **kind))

    def _bf16_rows(self, table):
        """A table whose lookups give rows of another dtype than BF16 (the rows option stored on an F32 or F16 table:
        its bytes kept as stored) gives them rounded to BF16, the dtype every block computes with (the Table's cast)."""
        if getattr(table, "format", True) is None and getattr(table, "dtype", None) not in (None, self.torch.bfloat16):
            table.cast = self.torch.bfloat16
        return table

    def gguf_table(self, names, width, plan):
        """A table of GGUF stored rows (one block format: `names` its parts, their rows in order) through the
        embeddings slot, which decodes the rows a lookup reads (embeddings:gguf): lookup_table's."""
        fmt = "gguf:" + self.ck.headers[names[0]].dtype
        return self.lookup_table(plan, names, width, self.torch.bfloat16, format=fmt)

    def _stored_format(self, at):
        """The format the checkpoint stores the routed experts under `at` in."""
        if at + "gate_up_proj" in self.ck:
            return "bf16"
        if self.matrices.has(at + "gate_up_proj"):   # stacks stored as matrices
            return self.matrices.format(at + "gate_up_proj")
        return self.matrices.format(at + ("0.gate_proj" if self.matrices.has(at + "0.gate_proj")
                                          else "0.up_proj"))   # ungated: up alone

    def _held_format(self, layer):
        """The format the experts slot holds the experts of `layer` in: as stored, or re-encoded as their block loads
        them (expert_want)."""
        from crit_plugins.encodings import SOURCES
        at = f"{self.layer_prefix(layer)}{self.experts_at}" if layer < self.layers else self._draft_experts() + "."
        found, want = self._stored_format(at), self.expert_want(layer)
        if want is None or self.matrices.has(at + "gate_up_proj"):   # stacks with scales of their own keep them
            return found
        if at + "gate_up_proj" in self.ck:
            return want if want in self.EXPERT_ENCODINGS.values() else found
        return want if found in SOURCES else found

    def expert_want(self, layer):
        """The format the experts of `layer` are re-encoded to as they load, None where they load as stored: the slot's
        format for the draft layer's experts stored otherwise (draft-only), and for every layer's where the target
        experts are re-encoded (option experts_encode)."""
        return self.expert_format if (layer == self.layers or self.experts_encode) else None

    # the experts_encode choices and the format each holds the experts in (crit_plugins.encodings' names)
    EXPERT_ENCODINGS = {"nvfp4": "nvfp4", "fp8": "fp8:channel"}

    def _experts_encode(self, tensors, prefixes):
        """The format the target layers' experts are re-encoded to (option experts_encode), None where they are held
        as stored; sets expert_format to it and counts the experts' planned bytes (tensors) at it: NVFP4 a 16-element
        block of half bytes and one FP8 scale, FP8 per channel a byte an element and an FP32 scale a row."""
        encode = self.options.get("experts_encode", "stored")
        if not self.routed or encode == "stored":
            return None
        from crit_plugins import encodings
        want = self.EXPERT_ENCODINGS[encode]
        if self.expert_format == want:
            return None
        if self.expert_format not in encodings.SOURCES:
            raise ValueError(f"model-template: experts_encode {encode} re-encodes experts stored in "
                             f"{', '.join(encodings.SOURCES)}; this checkpoint stores them {self.expert_format}")
        targets = tuple(p + "." for p in prefixes if not (self.mtp and p == self._draft_experts()))
        for name in list(tensors):
            if name.startswith(targets) and name.endswith(".weight"):
                shape = [int(size) for size in self.ck.shape(name)]
                elements = math.prod(shape)
                tensors[name] = elements // 2 + elements // 16 if want == "nvfp4" else elements + 4 * shape[0]
            elif name.startswith(targets):
                tensors[name] = 0   # a stored format's scales: the re-encoded matrix carries its own
        self.expert_format = want
        return want

    def _held_bytes(self, tensors, head_name, tied, experts):
        """The plan's bytes of each target matrix stored in 16 bits as the projections slot holds it (its held_bytes:
        quality mode speed's FP8 trunk and head, the roles it keeps, its row padding and the shapes it keeps as
        stored) instead of its stored bytes, and the head's own device copy where the head is the embedding table
        (tied): loaded through the slot, it is a matrix of its own beside the table, on the device or off it. A slot
        without held_bytes holds every matrix as stored. The plan does not know a trunk matrix's role before its block
        loads it, so each is priced as held_bytes prices a role it does not know, unless the layer loop names it
        (its role(base), a model technique's: a matrix trunk_keep keeps in 16 bits is then planned so); the routed
        experts are the experts slot's and a draft layer's matrices a drafter's (stored bytes)."""
        held = getattr(self.parts["projections"], "held_bytes", None)
        ck, draft = self.ck, (self.draft_prefix,) if self.mtp else ()
        role = getattr(getattr(self, "residual", None), "role", None) or (lambda base: None)

        def sixteen(base):   # a matrix stored in 16 bits under its .weight name, as the slot's load takes it (BF16)
            return self.matrices.has(base) and self.matrices.format(base) == "bf16" and base + ".weight" in ck                 and len(ck.shape(base + ".weight")) == 2

        def bytes_of(base, role, rows=None):
            stored_rows, columns = ck.shape(base + ".weight")
            rows = stored_rows if rows is None else min(rows, stored_rows)
            return held("bf16", rows, columns, rows * columns * 2, role)
        if held is not None:
            for name in list(tensors):
                base = name[:-len(".weight")] if name.endswith(".weight") else None
                if base is not None and base != head_name and not base.startswith(experts + draft) and sixteen(base):
                    tensors[name] = bytes_of(base, role(base))
        if not sixteen(head_name):   # a quantized head is held as stored: a tied one its stored tensors once more
            if tied:
                tensors["head"] = sum(ck.nbytes(n) for n in ck.names() if n.startswith(head_name + "."))
            return
        head = bytes_of(head_name, "head", self.head_rows) if held is not None else self.head_rows *             ck.shape(head_name + ".weight")[1] * 2
        if tied:
            tensors["head"] = head
        elif head_name + ".weight" in tensors:
            tensors[head_name + ".weight"] = head

    def _embedding(self, name):
        """The token embeddings through the embeddings slot: on the device where the plan put them, else read in
        place from the checkpoint's file (embeddings:host), as a lookup table the plan put off the device is. A GGUF's
        quantized embeddings stay its stored rows, decoded a lookup (embeddings:gguf)."""
        torch, ck = self.torch, self.ck
        if self._stored_rows(name):
            return self.gguf_table([name], int(ck.shape(name)[1]), self.embed_plan)
        dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}.get(ck.headers[name].dtype)
        table = getattr(self.matrices, "nvfp4_table", None)   # a GGUF's matrices have no NVFP4 tables
        nvfp4 = dtype is None and table is not None and name.endswith(".weight") and table(name[:-len(".weight")])
        if nvfp4:   # NVFP4 rows (a W4A16 group's embedding): the slot holds and decodes them as stored
            scales, scale = nvfp4
            return self.lookup_table(self.embed_plan, [name], 2 * int(ck.shape(name)[1]), torch.bfloat16,
                                     format="nvfp4", scales=[scales], scale=scale)
        if dtype is None or self.placed.get(self.embed_plan, "device") == "device" and \
                not hasattr(self.embeddings, "held_bytes"):
            # rows the slot cannot hold as stored (a quantized embedding read as BF16 values), or a plugin without
            # the rows option: BF16 on the device, as every model computes with them
            rows = ck.get(name, self.device).to(torch.bfloat16)
            found = self.embeddings.store(rows)
            del rows
            return found
        return self.lookup_table(self.embed_plan, [name], int(ck.shape(name)[1]), dtype)

    def _copies_draft_head(self, options):
        """Whether the draft steps' head is a whole re-encoded copy of the target's (draft_head): with a shortlist
        (draft_vocab) they read its rows alone, which _shortlists re-encodes, and a whole copy would only hold memory."""
        return bool(self.mtp) and options["draft_head"] != "shared" and "draft_vocab" not in self.shortlist_asked

    def _draft_bytes(self, tied, embed_name):
        """The bytes one draft step reads: the draft layer's tensors (its routed experts at the share a token routes
        to) and the head it predicts through, or that head's shortlist (draft_vocab)."""
        moe = self.config.moe
        share = (moe.experts_per_token / moe.experts) if moe else 1.0
        experts = self._draft_experts()
        total = sum(self.ck.nbytes(n) * (share if n.startswith(experts) else 1.0)
                    for n in self.ck.names() if n.startswith(self.draft_prefix))
        name = self.head_base + ".weight" if not tied else embed_name
        head, wide = self.ck.nbytes(name), self.ck.headers[name].dtype in ("BF16", "F16")
        if self.options["draft_head"] == "nvfp4":
            head //= 4 if wide else 2
        elif self.options["draft_head"] == "fp8" and wide:
            head //= 2
        listed = min(self.shortlist_asked.get("draft_vocab") or self.vocabulary, self.vocabulary)
        return int(total + head * listed / self.vocabulary)

    def _trunk_bytes(self, tied, embed_name):
        """The bytes a pass of the target reads, as stored: its decoder layers (their routed experts at the share a
        token routes to) and its head."""
        moe = self.config.moe
        share = (moe.experts_per_token / moe.experts) if moe else 1.0
        total = self.ck.nbytes(self.head_base + ".weight" if not tied else embed_name)
        for prefix in {self.layer_prefix(i) for i in range(self.layers)}:
            total += sum(self.ck.nbytes(n) * (share if moe and n.startswith(prefix + self.experts_at) else 1.0)
                         for n in self.ck.names() if n.startswith(prefix))
        return int(total)

    def _head_slices(self, count, encode, base):
        """The head as `count` row slices re-encoded to `encode` (draft-only matrices)."""
        fmt, tensors = self.matrices.stored(base)
        rows = tensors["weight"].shape[0]
        step = -(-rows // count)
        step = -(-step // 128) * 128
        found = []
        for first in range(0, rows, step):
            part = {k: (v[first:first + step] if getattr(v, "dim", lambda: 0)() and v.shape[0] == rows else v)
                    for k, v in tensors.items()}
            found.append(self.proj.load(part, fmt, role="draft_head", encode=encode))
            memory_of(self.device).release()
        del tensors
        return found

    # -- passes ----------------------------------------------------------------------------------------------------------
    def _passes(self, options):
        """(whether prompt spans run layer by layer, why): the option `passes`, auto where the experts plugin says a
        prompt chunk brings its layers' experts to the device (stages_prompts())."""
        asked = options["passes"]
        if asked not in ("auto", "on", "off"):
            raise ValueError(f"model-template: passes is auto, on or off, not {asked!r}")
        if asked == "off":
            return False, "off (the option passes)"
        if asked == "on":
            return True, "on (the option passes)"
        stages = getattr(self.experts, "stages_prompts", None)
        if callable(stages) and stages():
            return True, ("the experts plugin brings a prompt chunk's experts to the device: a span's chunks run "
                          "layer by layer, so each layer's cross the link once a span")
        return False, "nothing brings weights to the device for a prompt chunk"

    def _pass_counts(self, first, limit):
        """The chunks a pass would hold from position `first`: the spans up to `limit` or the pass's tokens, each a
        prompt row to every pool whatever its length (its phase, PREFILL: the state pools commit a prompt chunk by its
        phase, never by its size); [] where no pass pays: a single chunk whose routes are fewer than a layer's experts
        runs as any chunk does."""
        if not self.passes:
            return []
        at, counts = first, []
        while at < limit:
            rows = min(self.spans.rows(at), limit - at)
            if counts and at + rows - first > self.pass_tokens:
                break
            counts.append(rows)
            at += rows
        moe = self.config.moe if self.routed else None
        staged = moe is not None and counts and counts[0] * moe.experts_per_token >= moe.experts
        return counts if len(counts) > 1 or staged or (counts and self.options["passes"] == "on") else []

    def _passing(self, row):
        """Whether the row's prompt work is a pass's: one under way, or one that starts at its frontier here and
        runs to the place the prompt cache marks next, or the prompt's end."""
        s = row.session
        if row.prefill_complete or not self.passes or s.images:   # a prompt with images runs as prompt chunks
            return False
        if s.passing is None:
            counts = self._pass_counts(s.done, self._stop(s, len(s.prompt)))
            if not counts:
                return False
            if s.resume is not None:   # as a prompt chunk after a resumed prefix: the MTP pool's row there is owed
                if self.pools.get("mtp") is not None and s.mtp_done < s.done:
                    self._mtp_prompt([(s, s.mtp_done, 1, 0)], s.resume[None])
                    s.mtp_done = s.done
                s.resume = None
            s.passing = Pass(self, s.handle, s.prompt, s.done, counts, partial(self._chunk_done, s))
            self.passed["open"] += 1
        return True

    def _chunk_done(self, s, chunk, h, feature):
        """A chunk of session s's pass ran through its last layer: h, its head rows, and its draft feature."""
        if self.pools.get("mtp") is not None:   # the draft layer's keys of its positions, from the target's feature there
            count = min(chunk.first + chunk.count, len(s.prompt) - 1) - chunk.first
            if count > 0:
                self._mtp_prompt([(s, chunk.first, count, 0)], feature)
        if chunk.index + 1 == len(s.passing.chunks):
            s.passing.ended = (h[-1:].clone(), feature[-1].clone())

    def _pass_step(self, rows, deadline):
        """A step of the rows' passes: chunks through layers until `deadline`, all of them together (passes.run)."""
        run_passes([row.session.passing for row in rows], deadline)
        return [self._pass_result(row) for row in rows]

    def _pass_result(self, row):
        """What a step gives a row whose pass it worked on, or had wait for another's. Until the pass ends the row
        consumes nothing and reports the span (Core's prefill passes); the step that ends it consumes the span, and
        where the span ends the prompt, emits its first token."""
        s, made = row.session, row.session.passing
        reused, s.reused = s.reused, 0
        s.produced, s.graphed, s.settled = [], False, False
        # Core counts a pass's tokens past a step's grant only once a step reported the pass.
        if not made.done or (made.tokens > row.prefill_tokens and not made.reported):
            made.reported = True
            s.phase, s.rows = PASS, 0
            return StepResult(reused, [], False, reused, pass_tokens=made.tokens)
        s.passing = None
        s.phase, s.rows, s.settled = PREFILL, made.tokens, True
        head, feature = made.ended
        if self.cache is not None and self.pools.get("mtp") is not None:
            s.tail = feature
        self._passed(made)
        ends = s.done + made.tokens == len(s.prompt)
        logprobs = None
        if ends and self.canvas is None:
            (token, logprobs), = self._emit([(s, row.allowed)], self._logits_rows(head))
            s.produced = [token]
            if self.draft_head is not None:
                s.last_hidden = feature.clone()   # the seed's feature: the prompt's last row
        if ends:
            self.step_plan.release(self.device)   # a prompt ended: its temporaries leave room
        return StepResult(made.tokens + reused, s.produced, ends, reused, 0, logprobs)

    def _passed(self, made, ended=True, stepped=True):
        """A pass ended, or was dropped: the telemetry's counts. stepped: it ran in Core's steps (a score's pass
        runs in one call), so its longest step and its longest chunk through a layer are steps' times."""
        counted = self.passed
        counted["open"] -= 1
        counted["passes" if ended else "dropped"] += 1
        if stepped and made.step_seconds > counted.get("slowest_step_seconds", 0.0):
            counted["slowest_step_seconds"] = round(made.step_seconds, 4)
            counted["slowest_unit"] = list(made.slowest)   # seconds, layer, chunk
        if ended:
            counted["tokens"] += made.tokens
            counted["steps"] += made.steps
            counted["chunks"] += len(made.chunks)

    # -- spans -----------------------------------------------------------------------------------------------------------
    def _spans(self, options):
        # 0: every span the prefill chunk, untimed; CORE (the default) or a bound: Core's Steps.seconds
        seconds = 0.0 if float(options["span_seconds"]) == 0 else self.step_plan.seconds(options["span_seconds"])
        chosen = self.chunk_chosen and self.chunk > CHUNK
        if seconds <= 0 or not self.device.type == "cuda" or self.chunk <= QUANTUM:   # no shorter span to choose
            if chosen:   # and nothing timed to choose a chunk by
                self.chunk = CHUNK
            return self._budget(self.chunk)
        torch = self.torch
        key = {"device": torch.cuda.get_device_name(self.device), "layers": self.layers, "hidden": self.hidden,
               "kinds": sorted(set(self.kinds)), "chunk": self.chunk, "context": self.context,
               "vocabulary": self.vocabulary, "kv": self.kv_dtype,
               "plugins": {slot: self.parts.plugin(slot) for slot in self.parts.slots()},
               # The options the candidate sets: spans calibrated under a parent's options (a decisions record its
               # package carries) sized the step arena for steps the candidate's do not take.
               "options": configured_options(self.parts)}
        room = None
        if not self.offload:   # an experts plugin that gives memory back has the device make a step's room
            # The device keeps the run's headroom (crit_plugins.memory's, which Core's loader sets): a span's peak
            # leaves it free.
            memory = getattr(getattr(self.parts, "context", None), "memory", None) or memory_of(self.device)
            room = max(0, free_device_bytes() - int(memory.headroom))
        deepest = max(0, (self.kv_tokens - self.width - 1 - self.chunk) // QUANTUM * QUANTUM)
        # Where the configuration leaves prefill_chunk to Core, Core chooses it from the same three steps
        # (steps.chosen_chunk), where prompts run layer by layer from timed passes (steps.passed_chunks), and
        # everything made from here on (the captured buckets, Core's settings) follows it.
        choice = dict(chosen=True, memory=torch.cuda.get_device_properties(self.device).total_memory) if chosen else {}
        if chosen and self.passes:
            tokens = min(PASS_TOKENS, (self.kv_tokens - self.width - 1) // CHUNK * CHUNK)
            choice["passes"] = (self._measure_pass, max(CHUNK, tokens))
        # Core's prompt-step budget, calibrated by Core from the three steps the model times (Steps.calibrated): Core
        # times every prompt step and the spans follow what such steps take as the engine serves, unless a chunk's
        # boundaries change its rows' bits (prompt rows below row-exact), where they stay the calibration's.
        from crit_plugins.kernels import asks
        spans = self._plan().calibrated("model-template", self.chunk, key=key, measure=self._measure_spans,
                                        seconds=seconds, room=room, deepest=deepest,
                                        units=len(self.decoder) if self.passes else 1,
                                        adaptive=asks("prompt") not in (None, "repeatable"), **choice)
        self.chunk = spans.chunk
        return spans

    def _plan(self):
        """Core's step plan for this engine (LoadContext.steps), or Core's defaults where no Core context made it (a
        test, a bench)."""
        return self.step_plan

    def _budget(self, chunk, **options):
        """Core's prompt-step budget for this engine (LoadContext.steps), or one of the plugin's own where no Core
        context made it (a test, a bench)."""
        steps = getattr(getattr(self.parts, "context", None), "steps", None)
        return steps.budget(chunk, **options) if steps is not None else StepBudget(chunk, **options)

    def _measure_spans(self):
        """Three prompt steps on a sequence of its own: a short and a full chunk at position 0, a full chunk at the
        deepest position served (its earlier KV positions written with zeros); each run as Core's measured step
        (crit_plugins.memory: the step pool, so Core's arena holds it), once untimed and then until its fastest time
        repeats (crit_plugins.steps.repeated), its peak what its temporaries took from Core's allocator."""
        import time
        torch = self.torch
        memory = getattr(self.parts.context, "memory", None) if hasattr(self.parts, "context") else None
        if memory is None:
            from crit_plugins.memory import of
            memory = of(self.device)
        # (a chunk left to Core to choose is not run whole: the form carries the costs of CHUNK_TIMED rows further)
        full = min(self.chunk, CHUNK_TIMED) if self.chunk_chosen else self.chunk
        short = max(QUANTUM, (full // 4) // QUANTUM * QUANTUM)
        deep = max(0, (self.kv_tokens - self.width - 1 - full) // QUANTUM * QUANTUM)
        g = torch.Generator().manual_seed(0)
        timings, peaks = [], {}
        for number, (rows, position) in enumerate([(short, 0), (full, 0), (full, deep)]):
            sequence = ("model-template calibration", number)
            self._open(sequence)
            try:
                for key in self.kv_keys:
                    pool = self.pools[key]
                    # a sliding pool holds a ring: only its window's positions, a span at a time
                    window = key[1] if isinstance(key, tuple) else 0
                    step = self.chunk if window else FILL
                    for first in range(max(0, position - window - self.chunk) if window else 0, position, step):
                        count = min(step, position - first)
                        batch = StepBatch.build([(sequence, first, count, PREFILL)], self.device)
                        zeros = torch.zeros(count, pool.kv_heads, pool.head_dim, dtype=torch.bfloat16,
                                            device=self.device)
                        values = torch.zeros(count, pool.kv_heads, pool.value_dim, dtype=torch.bfloat16,
                                             device=self.device) if pool.value_dim else None
                        slots = pool.reserve(batch)
                        if getattr(pool, "stride", 1) > 1:   # a row a block of positions (kv:stride)
                            slots = pool.stored_rows(slots)
                        for layer in pool.layers:
                            pool.write(layer, slots, zeros, values)
                        pool.keep(sequence, first + count)
                ids = torch.randint(3, self.vocabulary, (rows,), generator=g).to(self.device)
                batch = StepBatch.build([(sequence, position, rows, PREFILL)], self.device)
                timed = {}

                def chunk():
                    started = time.perf_counter()
                    try:
                        h = self._hidden(ids, batch, windows=self._windows([([], ids.tolist())]))
                        self._logits_rows(h[-1:])
                        del h
                    finally:   # the experts' step ends however the chunk did: a chunk that ran out runs again
                        if self.offload:
                            self.experts.end_step(False)
                    torch.cuda.synchronize(self.device)
                    timed["seconds"] = time.perf_counter() - started

                def run():
                    nonlocal peak
                    torch.cuda.synchronize(self.device)
                    # Core's measured step: its temporaries come from the step pool and count as a prompt step's,
                    # so the step arena holds the deepest chunk (no warm request reaches that position); where an
                    # expert cache opened before it left no room, Core's givers make it and the chunk runs again
                    step = memory.measure(chunk, "prompt")
                    peak = step.took
                    return timed["seconds"]
                peak = 0
                run()
                timings.append([rows, position, repeated(run)])
                peaks[rows] = max(peaks.get(rows, 0), peak)
            finally:
                self._close(sequence)
        self.step_plan.release(self.device)
        return {"timings": timings, "peaks": [[r, b] for r, b in sorted(peaks.items())]}

    def _measure_pass(self, chunk, tokens):
        """(seconds, the longest a chunk took through a layer): a pass of `tokens` prompt tokens in chunks of `chunk`, on
        a sequence of its own and as Core's measured step (_measure_spans), the faster of two."""
        torch = self.torch
        memory = getattr(getattr(self.parts, "context", None), "memory", None) or memory_of(self.device)
        ids = torch.randint(3, self.vocabulary, (tokens,), generator=torch.Generator().manual_seed(0)).tolist()
        counts = [min(chunk, tokens - first) for first in range(0, tokens, chunk)]
        taken = []

        def run():
            sequence = ("model-template pass", chunk)
            self._open(sequence)
            passes = []

            def work():
                try:
                    passes.append(Pass(self, sequence, ids, 0, counts, lambda *_: None))
                    run_passes(passes, float("inf"))
                finally:   # as a step's: the experts' ends however the pass did
                    self.experts.end_step(False)
                torch.cuda.synchronize(self.device)
            try:
                torch.cuda.synchronize(self.device)
                seconds = clocked(work)
                # (a pass holds the chunks whose states the device had room for: its seconds are for `tokens`)
                taken.append((seconds * tokens / passes[0].tokens, passes[0].unit_seconds))
            finally:
                for made in passes:
                    made.close()
                self._close(sequence)
        for _ in range(2):
            memory.measure(run, "prompt")
        self.step_plan.release(self.device)
        return tuple(float(f"{value:.4g}") for value in min(taken))

    # -- Core's settings -------------------------------------------------------------------------------------------------
    def info(self):
        found = {"implementation": f"model-template {self.layout.get('name', '')} decoder (crit device plugins)",
                 "vocabulary": self.vocabulary, "context": self.context, "prefill_chunk": self.chunk,
                 "prefill_work_quantum": self.chunk, "max_concurrency": self.concurrency,
                 "max_pending": self.pending_max, "max_batch_tokens": self.chunk + self.concurrency * (self.width + 1),
                 "max_row_tokens": self.width + 1, "decode_token_work": self.width + 1, "stop_tokens": self.stops,
                 "sampling": dict.fromkeys(CORE_SAMPLING, True), "token_logprobs": True, "max_top_logprobs": TOP,
                 "scoring": True, "query_scoring": True, "score_paths": ["prefill", "decode"], "replay": True,
                 "speculative": self.mtp or self.draft_block is not None,
                 "plain": self.mtp or self.draft_block is not None,
                 "decode_via_prompt": True, "prefill_continuation": True, "step_contract": CONTRACT,
                 **({"prompt_cache": True} if self.cache is not None else {}),
                 **({"replay_exact": True} if self.replay else {})}
        if self.rounds is not None and self.rounds.counter_names:   # what the round's parts count (an expert cache)
            found["round_counters"] = list(self.rounds.counter_names)
        if self.rounds is not None and self.rounds.predicts:   # its drafter drafts from a request's predicted reply
            found["predicts"] = True
        if self.images is not None:   # a request's images become rows of its prompt (prepare)
            found["image_rows"] = self.images.facts()
        elif self.layout.get("images"):   # the layout takes images, and this checkpoint carries none (facts())
            found["images"] = False
        found["step_bytes"] = self.step_bytes()   # Core's step arena: the most one step takes
        if self.passes:   # Core's prefill passes: a pass runs a chunk through a layer a step at least
            # (its chunks are spans, QUANTUM rows at least, or the prefill chunk where that is shorter), and may wait for
            # the other lanes' passes to go through the layers with it (passes.run)
            found.update(prefill_pass_tokens=self.pass_tokens,
                         prefill_pass_steps=(self.concurrency + 1) * self.layers
                         * (self.pass_tokens // min(QUANTUM, self.chunk) + 2))
        # A sparse attention selects its blocks once a row's blocks pass the budget: Core serves a prompt past it at
        # load (two whole chunks past, so a chunk of rows that all select runs), and its kernels compile there.
        budgets = [layer.mixer.top * layer.mixer.block for layer in self.decoder if getattr(layer.mixer, "sparse", False)]
        if budgets:
            found["warm_prompts"] = [max(budgets) + 2 * self.chunk + 37]
        if self.mtp or self.draft_block is not None:
            # The widest width a round drafts (an engine fact: crit-eval prices a drafting engine's batched round, its
            # concurrency ceilings among them, at it; without it those ceilings are left unpriced)
            found["draft_width"] = self.width
            found["draft_bytes_per_step"] = self.draft_bytes
            # the drafts one draft step yields: a block drafter's whole block (crit-eval charges a round its steps)
            found["drafts_per_pass"] = int(getattr(self.draft_block, "drafts_per_pass", 1))
            found["drafter_kind"] = "checkpoint MTP layer" if self.mtp else self.draft_block.name
            if self.draft_companion is not None:   # a companion drafter's folder (companion.py)
                found["draft_folder"] = str(self.draft_companion.folder)
            if self.rounds is not None:
                found.update(self.rounds.width_facts())
        return found

    def facts(self):
        return {"kv_pages": self.kv_dtype, "kv_pool_tokens": self.kv_tokens,
                "state_sequences": self.state_sequences if self.states is not None else 0,
                "prompt_marks": self.prompt_marks if self.cache is not None else 0, "spans": self.spans.facts(),
                "passes": {"on": self.passes, "reason": self.passes_reason,
                           **({"tokens": self.pass_tokens, "state_bytes_per_token": residual.carry(self, 2)}
                              if self.passes else {})},
                "mtp": {"width": self.width, "kv": self.options["mtp_kv"], "encode": self.options["mtp_encode"],
                        "draft_head": self.options["draft_head"],
                        **({"experts": self.draft_experts} if getattr(self, "draft_experts", None) else {})}
                if self.mtp else None,
                "rounds": None if self.rounds is None else {"rows": self.rounds.rows, "problems": self.rounds.problems,
                                                            "packed": self.rounds.packed_facts()},
                # the engine's info states prompt_cache (a boolean), which a plugin's fact of that name would not
                # reach past: the cache's entries and its tiers under keys of their own
                "prompt_cache_entries": self.kept,
                "prompt_tiers": {"on": self.cache is not None and self.cache.tiers is not None,
                                 "reason": self.tiers_reason},
                "prompt_graphs": ({"buckets": sorted(self.prompts.graphs), "problems": self.prompts.problems}
                                  if self.prompts is not None else
                                  {"buckets": [], "problems": [self.prompts_refused]} if self.prompts_refused else None),
                "block_selection": next((("sparse-indexer" if layer.mixer.kernel is not None else "torch")
                                         for layer in self.decoder if getattr(layer.mixer, "sparse", False)), None),
                # the layer kinds whose mixer runs the layout's `otherwise` block, and why (Shape._spec)
                "mixers_instead": dict(self.instead) or None,
                # why the checkpoint takes no images, where the layout names an images block (None: it takes them)
                "images_refused": self.images_reason if self.layout.get("images") else None,
                # the heads' vocabulary shortlists (options head_vocab, draft_vocab), None for a full head
                "vocab_shortlists": {k: v for k, v in (("head", self.shortlist_facts.get("head_vocab")),
                                                       ("draft", self.shortlist_facts.get("draft_vocab"))) if v}
                or None}

    def exactness(self):
        """The level of the arithmetic the model's own blocks do outside the slots (crit_plugins.exactness): for each
        phase the lowest level a block of the target's layers states (its exactness(): latent attention's per-head
        products, relative attention's bias, an indexer's scores, a transformers module, a loop's gates),
        None where none computes that phase's numbers itself (element-wise glue only: blocks.py); with them the
        layout's images block, which computes the prompt rows an image takes. The slots' plugins state their own; a
        draft layer's and a drafter's rows are drafts, which the target's verify rows decide."""
        from crit_plugins.exactness import LEVELS, PHASES
        found = dict.fromkeys(PHASES)
        seam = self.loop.seam if self.loop is not None else None
        blocks = [self.residual, seam, self.images, self.canvas] + [
            block for layer in self.decoder for block in (layer.mixer, layer.ffn, *layer.before)]
        for block in {id(b): b for b in blocks if b is not None}.values():
            stated = getattr(block, "exactness", None)
            for phase, level in (stated() if callable(stated) else {}).items():
                if level is not None:
                    found[phase] = level if found[phase] is None else min(found[phase], level, key=LEVELS.index)
        return found

    def telemetry(self):
        found = self.rounds.telemetry() if self.rounds is not None else {}
        if self.passes:
            found = {**found, "prompt_passes": dict(self.passed)}
        if self.prompts is not None:
            found = {**found, "prompt_graphs": self.prompts.telemetry()}
        if self.cache is not None:
            found = {**found, **self.cache.telemetry()}
        return found

    def native_rounds(self, library):
        if self.rounds is None:
            return None
        return self.rounds.native_rounds(library, [self.width] * self.rounds.rows, mode="sampled", ahead=True)

    # -- the arithmetic --------------------------------------------------------------------------------------------------
    def _norm(self, x, weight, residual=None, **more):
        return self.norms.rms_norm(x, weight, self.eps, offset=self.norm_offset, residual=residual, **more)

    def _reserve(self, batch, pools):
        return {key: self.pools[key].reserve(batch) for key in pools}

    def _windows(self, rows):
        """Each token's window of ids ([tokens][window_tokens] int64, its own last, -1 before its sequence) for rows
        of (the sequence's ids before the row, the row's ids), in batch order; None where no block reads windows."""
        if not self.window_tokens:
            return None
        k, found = self.window_tokens - 1, []
        for before, inputs in rows:
            joined = [-1] * (k - min(k, len(before))) + list(before[len(before) - min(k, len(before)):]) + list(inputs)
            found += [joined[i:i + k + 1] for i in range(len(inputs))]
        return self.torch.tensor(found, dtype=self.torch.int64, device=self.device).view(len(found), k + 1)

    def _hidden(self, ids, batch, feature=False, windows=None, rows=None):
        """The hidden rows of the batch's tokens the head reads; with feature, also what a draft layer reads of them
        (the residual's: the same rows, or its streams). windows: _windows of the batch's rows (a round's come from
        its token ring, a captured prompt chunk's from its batch's history). rows: (the batch's tokens, their rows)
        of the tokens whose embedding rows are an input block's instead (an image's rows at its placeholders, which
        the family's embedding scale does not touch). Each row's arithmetic follows its phase (RowGroups.of)."""
        soft = getattr(batch, "soft", None)
        if soft is None:
            x = self.embedded(ids)       # the embedding rows the residual starts from
        else:   # a draft pass's soft inputs (RoundBatch.soft): each row the weighted sum of K tokens' embedding rows
            soft_ids, soft_w = soft
            e = self.embedded(soft_ids.reshape(-1))
            x = (e.view(*soft_ids.shape, -1).float() * soft_w[..., None]).sum(-2).to(e.dtype).view(-1, e.shape[-1])
        if rows is not None:
            x = x.index_copy(0, rows[0], rows[1].to(x.dtype))
        if self.window_tokens and windows is None:
            if getattr(batch, "prompt", False):
                windows = batch.windows(self.window_tokens)
            elif not batch.round or self.ring is None:
                raise RuntimeError("model-template: a step of a model whose blocks read token windows gives them")
            elif getattr(batch, "packed", False):   # a packed round: its columns' windows, packed as its tokens are
                windows = batch.pack(self.ring.windows(batch.columns_t, self.window_tokens))
            else:
                windows = self.ring.windows(ids.view(batch.rows, -1),
                                            self.window_tokens).reshape(-1, self.window_tokens)
        ctx = Context(self, batch, self.rows.of(batch),
                      self._reserve(batch, self.kv_keys), ids=ids, windows=windows)
        h, found = ctx.run(residual.forward, self, self.decoder, x, ctx)
        return (h, found) if feature else h

    def layer_rows(self, ids):
        """The residual's running row on entry to every layer application and the head's final-normed rows, for `ids`
        as one fresh prompt through the prompt path, in prompt chunks of at most `chunk` tokens one after another (each
        reading the earlier chunks' KV and recurrent states, as a prompt's chunks do): [(name, rows FP32
        [tokens][hidden])], name "layer N" (N the application's index) and "final", the chunks' rows joined in order.
        The layer localiser's tap (crit diff: each row against the reference's hidden state at the same place). A
        residual that keeps no single row (several streams) gives none: ValueError."""
        torch = self.torch
        ids = list(ids)
        taps = self.taps
        sequence = ("rows", self.handles)
        for key, pool in self.pools.items():
            if key not in self.draft_keys:
                pool.open(sequence)
        self.taps = tuple(range(self.layers))
        features = []
        try:
            for start in range(0, len(ids), self.chunk):
                end = min(start + self.chunk, len(ids))
                batch = StepBatch.build([(sequence, start, end - start, PREFILL)], self.device)
                before = ids[max(0, start - self.window_tokens):start]
                with torch.no_grad():
                    _, feature = self._hidden(torch.tensor(ids[start:end], dtype=torch.int64, device=self.device),
                                              batch, feature=True, windows=self._windows([(before, ids[start:end])]))
                features.append(feature.float())
                for states in self.state_pools:
                    states.accept(sequence, end - start)
                for pool in self.kv_pools:
                    pool.keep(sequence, end)
        finally:
            self.taps = taps
            for key, pool in self.pools.items():
                if key not in self.draft_keys:
                    pool.close(sequence)
            self.step_plan.release(self.device)
        feature = torch.cat(features) if len(features) > 1 else features[0]
        width = self.hidden
        names = [f"layer {i}" for i in range(self.layers)] + ["final"]
        return [(name, feature[:, i * width:(i + 1) * width]) for i, name in enumerate(names)]

    def layer_parts(self):
        """Each layer application's parts as layer_rows() names them: [{layer, kind, mixer, ffn}], the block
        classes the layer runs (its mixer and its FFN)."""
        return [{"layer": i, "kind": layer.kind, "mixer": type(layer.mixer).__name__,
                 "ffn": type(layer.ffn).__name__ if layer.ffn is not None else None}
                for i, layer in enumerate(self.decoder)]

    def embedded(self, ids):
        """The embedding rows of ids, scaled where the family scales them (the layout's `embed_scale`: sqrt_hidden,
        the square root of the hidden width at the rows' precision)."""
        x = self.embed.lookup(ids)
        if self.embed_scale is None:
            return x
        return (x.float() * self.embed_scale).to(x.dtype)

    def _prompt_forward(self, batch):
        """A captured prompt chunk's forward (crit_plugins.prompt_graphs): the final-normed hidden rows of the bucket,
        the same prompt arithmetic as the eager path; with a drafter technique's head its feature rows (the tapped
        rows, then the final-normed rows: the head reads their last hidden columns), which its prompt rows read, and
        (chunk_rows) those rows of the bucket's positions too: (feature rows, the head's cache_rows). An MTP layer's
        keys and values of the chunk's positions are written here too (chunk_drafts), from the driver's `next` batch."""
        if self.chunk_drafts:
            head_rows, streams = self._hidden(batch.tokens_t, batch, feature=True)
            self._mtp_write(self.prompts.next.tokens_t, streams, self.prompts.next)
            if not self.chunk_streams:
                return head_rows
        elif self.chunk_streams:
            head_rows, streams = self._hidden(batch.tokens_t, batch, feature=True)
        if self.chunk_streams:
            self.chunk_head_dtype = head_rows.dtype   # the split casts the head rows back (a widening: no change)
            common = self.torch.promote_types(streams.dtype, head_rows.dtype)
            return self.torch.cat((streams.to(common), head_rows.to(common)), dim=-1)
        if self.feature_head is None:
            return self._hidden(batch.tokens_t, batch)
        feature = self._hidden(batch.tokens_t, batch, feature=True)[1]
        if not self.chunk_rows:
            return feature
        return feature, self.feature_head.cache_rows(feature, batch.positions_t, prompt=True)

    def _mtp(self, tokens, feature, batch):
        """The MTP layer over a round batch (catch-up columns or a chain step) from the target's feature rows (or its
        own, a chain's): (out, feature), the rows the draft head reads and the next step's feature."""
        ctx = Context(self, batch, self.rows.rows(tokens.shape[0]), self._reserve(batch, self.draft_keys))
        return ctx.run(self._mtp_forward, self.embed.lookup(tokens), feature, ctx)

    def _mtp_forward(self, embedded, feature, ctx):
        b, residual = self.mtp_layer, self.residual
        return residual.draft_forward(b["res"], b["layer"], residual.draft_input(b["res"], embedded, feature, ctx), ctx)

    def _mtp_prompt(self, rows, hidden):
        """The MTP pool's keys and values of prompt positions (`rows`: (session, first position, count, first row of
        `hidden`, the target's feature rows)), each from the token after it and the target's feature there: the
        residual's input, the mixer's input rows and its k/v projections (no attention: a one-layer drafter's KV reads
        nothing else)."""
        torch = self.torch
        packed, tokens, index = [], [], []
        for s, first, count, at in rows:
            packed.append((s.handle, first, count, PREFILL))
            tokens += s.prompt[first + 1:first + 1 + count]
            index += range(at, at + count)
        self._mtp_write(torch.tensor(tokens, dtype=torch.int64, device=self.device),
                        hidden[torch.tensor(index, dtype=torch.int64, device=self.device)],
                        StepBatch.build(packed, self.device))

    def _mtp_write(self, tokens, feature, batch):
        """The MTP pool's rows of the batch's positions from the tokens after them and the target's feature rows there
        (_mtp_prompt's; a captured chunk's, whose batch is PromptGraphs' `next`)."""
        ctx = Context(self, batch, self.rows.of(batch), self._reserve(batch, self.draft_keys))
        ctx.run(self._mtp_keys, self.embed.lookup(tokens), feature, ctx)

    def _mtp_keys(self, embedded, feature, ctx):
        b, residual = self.mtp_layer, self.residual
        x = residual.draft_input(b["res"], embedded, feature, ctx)
        b["layer"].mixer.write(residual.draft_keys(b["res"], x, ctx), ctx)

    def _shortlists_asked(self, options, asked):
        """{option: rows} of the shortlists the options ask (head_vocab, draft_vocab; 0 asks none). head_vocab drops
        tokens the target could emit, so only an engine whose exactness setting is relaxed (both phases repeatable)
        takes it; draft_vocab changes drafts alone, which the full head verifies, and needs a draft head."""
        found = {k: int(options.get(k) or 0) for k in ("head_vocab", "draft_vocab") if int(options.get(k) or 0) > 0}
        if "head_vocab" in found and (asked is None or any(level != "repeatable" for level in asked.values())):
            raise ValueError(f"model-template: head_vocab {found['head_vocab']} scores a shortlist of the vocabulary "
                             "with the target's head, so a token off it is never emitted: only an engine whose "
                             "exactness setting is relaxed takes it (set exactness relaxed, or head_vocab 0); "
                             "draft_vocab shortlists the draft head alone, which strict keeps")
        if "draft_vocab" in found and not (self.mtp or self.draft_block is not None):
            raise ValueError(f"model-template: draft_vocab {found['draft_vocab']} shortlists the draft head, and the "
                             "engine has none (no MTP layer, no drafter technique): set draft_vocab 0")
        return found

    def _shortlists(self, head_name):
        """(head shortlist, draft shortlist) as shortlist.Shortlist or None: the asked rows of the head gathered
        once in its stored format and loaded through the projections slot, the head's role for the target's (its
        encoding) and the draft head's (shared: the target's encoding; fp8, nvfp4: re-encoded draft-only)."""
        self.shortlist_facts = {}
        asked = getattr(self, "shortlist_asked", {})
        if not asked:
            return None, None
        source = str(self.options.get("vocab_counts") or "")
        if source and not Path(source).is_absolute() and self.folder is not None and (Path(self.folder) / source).is_file():
            source = str(Path(self.folder) / source)   # a count file kept beside the engine's plugin
        counts = shortlists.read_counts(source, self.vocabulary) if source else None
        required = shortlists.special_ids(self.whole) | set(stop_tokens(self.whole))
        made = {}
        for key, size in asked.items():
            ids = shortlists.shortlist_rows(self.vocabulary, size, counts, required)
            draft = key == "draft_vocab" and self.options["draft_head"] != "shared"
            matrix = self._gathered_head(head_name, ids, "draft_head" if draft else "head",
                                         self.options["draft_head"] if draft else None)
            made[key] = shortlists.Shortlist(self.torch, ids, matrix, self.vocabulary, self.device)
            self.shortlist_facts[key] = made[key].facts(
                f"vocab_counts {source}" if source else "the lowest ids (no vocab_counts)", self.vocabulary)
            memory_of(self.device).release()
        return made.get("head_vocab"), made.get("draft_vocab")

    def _gathered_head(self, base, ids, role, encode=None):
        """The head's rows `ids` as one matrix in the projections slot: its stored codes and scales gathered by
        row (FP8 in blocks, which groups rows, through its BF16 values), loaded under `role` (re-encoded to `encode`
        for a draft-only copy)."""
        fmt, tensors = self.matrices.stored(base)
        rows = tensors["weight"].shape[0]
        shaped = shortlists.gatherable(fmt, tensors, rows)
        if shaped is None:
            fmt, tensors = self.matrices.reformat(base, "bf16")
            shaped = shortlists.gatherable(fmt, tensors, rows)
        index = self.torch.tensor(list(ids), dtype=self.torch.int64, device=tensors["weight"].device)
        part = {k: (v.index_select(0, index.to(v.device)).contiguous() if k in shaped else v)
                for k, v in tensors.items()}
        del tensors
        if encode is not None:
            return self.proj.load(part, fmt, role=role, encode=encode)
        return self.proj.load(part, fmt, role=role)

    def raw_logits(self, h):
        """FP32 head rows of h before the family's cap (a block drafter adds its own term first). Only drafter
        techniques ask it: over the draft shortlist where option draft_vocab gives one (-inf off it)."""
        groups = self.rows.rows(h.shape[0])
        if self.draft_shortlist is not None:
            return self.draft_shortlist.scatter(self.program.matmul(h, self.draft_shortlist.matrix, groups))
        return self.program.matmul(h, self.head, groups).float()[..., :self.vocabulary]

    def _logits_rows(self, h, draft=False, full=False):
        """FP32 logits of rows h, each multiplied as a decode row is; a draft head of row slices gives the slices'
        columns side by side. A head's shortlist (draft_vocab for draft=True, head_vocab for the target's emitted
        rows) scores its rows alone, -inf off it; full: the whole head (a prompt's scores)."""
        groups = self.rows.rows(h.shape[0])
        matrix = self.draft_matrix if draft else self.head
        short = None if full else self.draft_shortlist if draft else self.head_shortlist
        if short is not None:
            matrix = short.matrix
        if isinstance(matrix, list):
            logits = self.torch.cat([self.program.matmul(h, m, groups) for m in matrix], dim=-1).float()
        else:
            logits = self.program.matmul(h, matrix, groups).float()
        if short is None and logits.shape[-1] > self.vocabulary:
            logits = logits[..., :self.vocabulary]
        if self.logit_scale is not None:
            logits.mul_(self.logit_scale if short is None else self.logit_scale.index_select(0, short.ids))
        if self.logit_multiplier != 1.0:   # the family's fixed factor, ahead of its cap
            logits.mul_(self.logit_multiplier)
        if self.softcap:   # the family's cap on its logits: cap * tanh(logits / cap), one FP32 copy, not two
            logits = (logits / self.softcap).tanh_().mul_(self.softcap)
        return logits if short is None else short.scatter(logits)

    def step_bytes(self):
        """The most device bytes a step at a position no warm request reaches takes, for Core's step arena (info's
        step_bytes): a full prompt chunk at the deepest position served, at the bytes the calibration's
        measured steps took (the spans decision records them, so a load that replays it states the same). Core's
        warm requests measure the rest, a score's slices of logits among them. A drafter technique that keeps a
        prompt's cache rows in the session (draft_cache.FeatureCache) makes them in the prompt's first step, which no
        warm request's length shows: the longest prompt's come with the chunk."""
        held = getattr(self.feature_head, "session_bytes", None)
        return int(self.spans.bytes(self.chunk)) + (int(held(self.draft_tokens)) if held is not None else 0)

    def _logits_at(self, h, logit_rows):
        torch = self.torch
        if not logit_rows:   # a step of prompt chunks none of which ends its prompt
            return torch.zeros(0, self.vocabulary, dtype=torch.float32, device=self.device)
        rows = torch.tensor(logit_rows, dtype=torch.int64, device=self.device)
        return self._logits_rows(h[rows])

    def _check_trees(self, parts):
        """Why the model cannot verify draft trees, raised at load (Shape.check_trees, which the plugin's resolve()
        raises before a load from the layout alone): a tree's nodes are columns read under ancestor masks
        (attention:tree), each at its depth's rotary position, the accepted path's KV moved into place by the pools'
        commit; a recurrent state, a convolution window or a token window follows one chain, and the draft head must
        draft a frontier along its parents (draft:head-tree)."""
        head = None
        if self.feature_head is not None and not getattr(self.feature_head, "trees", False):
            head = f"its draft head ({self.draft_block.name}) drafts one chain a row"
        self.check_trees(parts.plugin("drafter"), parts.plugin("attention"), parts.facts("attention"), head=head,
                         token_window=bool(self.window_tokens),
                         mixers=[(type(layer.mixer), getattr(layer.mixer, "window", 0)) for layer in self.decoder])

    def _tree_batch(self, view, batch):
        """A tree round's verify batch: each node's rotary position (frontier + its depth) and its parent column, which
        the attention blocks read (blocks.Context: tree_positions_t, tree_parents_t); its KV at frontier + column."""
        rows, cols = view.rows, view.width + 1
        positions, parents = self.tree_rows
        positions[:rows * cols].view(rows, cols).copy_(view.frontier[:rows, None] + view.tree_depths[:rows, :cols])
        parents[:rows * cols].view(rows, cols)[:, 0] = -1
        if cols > 1:
            parents[:rows * cols].view(rows, cols)[:, 1:] = view.tree_parents[:rows, :cols - 1]
        batch.tree_positions_t, batch.tree_parents_t = positions[:rows * cols], parents[:rows * cols]

    def verify(self, view, batch):
        """The round's target pass (crit_plugins.rounds): logits of every column of the RoundBatch, [rows][width + 1]
        [vocabulary]; the recurrence and the KV follow the round slots their pools bind; the draft head keeps every
        column's hidden state for its next catch-up. A tree round's nodes are read under their ancestor masks
        (_tree_batch). A packed round (ragged verify) computes only its packed tokens, and its logits and features
        reach the driver and the head as [rows][width + 1] (RoundBatch.unpack: zero at the columns it did not pack,
        which the driver cuts and no catch-up reads)."""
        batch.tree_positions_t = batch.tree_parents_t = None
        if self.trees and getattr(view, "tree_parents", None) is not None:
            self._tree_batch(view, batch)
        if self.draft_head is None:
            h = self._hidden(batch.tokens_t, batch)
        else:
            h, feature = self._hidden(batch.tokens_t, batch, feature=True)
            self.draft_head.keep_features(view, batch.unpack(feature.reshape(feature.shape[0], -1)))
        logits = batch.unpack(self._logits_rows(h))
        keep = getattr(self.draft_head, "keep_logits", None)
        if keep is not None:   # a draft head that reads the verify's own predictions (solospec-drafter's carry)
            keep(view, logits)
        return logits

    def round_problems(self, packed=False):
        """Why this model's verify cannot run inside a captured round as configured (none: its slots' plugins say),
        and with packed, why it cannot verify a packed round's rows: a block of its layers that reads a round's rows
        as rows x (width + 1) (its class's packs_rounds False; crit_plugins.device.RoundBatch's packed form)."""
        if not packed:
            return []
        blocks = sorted({type(block).__name__ for layer in self.decoder for block in (layer.mixer, *layer.before)
                         if not getattr(block, "packs_rounds", True)})
        return [f"{name} reads a round's rows as rows x (width + 1), not as packed rows" for name in blocks]

    # -- Core's step model -----------------------------------------------------------------------------------------------
    def admission(self, request):
        prompt, output = len(request.prompt), int(request.output_tokens)
        found = self.reservations.admission(prompt, output)   # UsePages: on actual use (option admission replay)
        if found != READY:
            return found
        return READY if self._state() else DEFERRED

    def _state(self):
        """Whether the state pool has a free sequence, for a request or a score: the prompt cache's marks leave for
        one, the kept sequences' first and then the open ones'."""
        if self.states is None:
            return True
        while not self.states.free and self.cache is not None and (self.cache.evict() or self.cache.unmark()):
            pass
        return bool(self.states.free)   # every state pool holds the same sequences

    def _open(self, sequence):
        for pool in self.pools.values():
            pool.open(sequence)

    def _close(self, sequence):
        for pool in self.pools.values():
            pool.close(sequence)

    def prepare(self, ids, images, cancelled):
        """Core's prepare (crit_plugins.IMAGES), on the caller's thread: the prompt's ids with each image's
        placeholder made the positions its rows take, and the images as the input block reads them (the request's
        inputs: Session.images). The rows themselves are computed on the device as the prompt's first chunk runs."""
        if self.images is None:
            raise ValueError(f"model-template: this checkpoint takes no images ({self.images_reason})")
        return self.images.prepare(ids, images, cancelled)

    def _image_rows(self, s, first, count, at):
        """(the batch's tokens, their rows) of the image rows among the session's prompt positions first .. first +
        count, which stand at the batch's tokens from `at`; None where the chunk holds none."""
        if s.soft is None:
            s.soft = self.images.soft(s.images)
        places, rows = s.soft
        inside = (places >= first) & (places < first + count)
        if not bool(inside.any()):
            return None
        return places[inside] - first + at, rows[inside]

    def open(self, request):
        self.handles += 1
        session = Session(self.handles, request)
        if session.images and self.images is None:
            raise ValueError(f"model-template: this checkpoint takes no images ({self.images_reason})")
        prompt, output = len(request.prompt), int(request.output_tokens)
        if self.replay:
            self.reservations.open(session.handle, prompt, output)
        elif self.reservations.admission(prompt, output) == READY:
            session.pages = self.reservations.reserve(prompt, output)
        if self.cache is None:
            self._open(session.handle)
        else:
            self._state()
            session.done = session.reused = self.cache.open(session.handle, session.prompt,
                                                            False if session.images else request.prompt_cache)
            session.resume = self.cache.resumed(session.handle)
            session.mtp_done = max(session.done - 1, 0)
            self._trim()
        return session

    def _trim(self, tokens=0):
        """Kept sequences hold only pages no open request has reserved, less those a score of `tokens` takes: the
        least recently used leave first. Where every KV pool is a sliding window's ring, a kept sequence holds at most
        its ring and the pools' pages are not the reservations': the pools evict when they run short (on_exhausted)."""
        pool = self.pool
        if getattr(pool, "sliding", 0):
            return
        while self.cache.kept and (sum(-(-len(entry.tokens) // pool.page) for entry in self.cache.kept.values())
                                   > pool.pages - self.reservations.reserved - -(-tokens // pool.page)):
            self.cache.evict()

    def _stop(self, s, stop=None):
        """Where a prompt chunk of session s ends: its span (or `stop`), or before it a place the prompt cache marks."""
        stop = self.spans.stop(s.done) if stop is None else stop
        if self.cache is not None:
            marked = self.cache.stop(s.handle, s.done)
            if marked is not None and marked > s.done:
                stop = min(stop, marked)
        return stop

    def step(self, rows):
        started = time.perf_counter()
        results = [None] * len(rows)
        bound = [i for i, row in enumerate(rows) if row.session.slot is not None]
        if bound:
            scheduled = {rows[i].session.slot for i in bound}
            held = [slot for slot in range(len(self.slots)) if slot not in scheduled]
            width = self.rounds.width(len(self.slots))
            self.rounds.launch(len(self.slots), width, mode="sampled", hold=held)
            found = self.rounds.read()
            for i in bound:
                s = rows[i].session
                row = found[s.slot]
                logprobs = None
                if s.request.logprobs is not None:
                    asked = int(s.request.logprobs)
                    logprobs = [(value, top[:asked]) for value, top in zip(row["logprobs"], row["top"])]
                results[i] = StepResult(0, row["tokens"], True, logprobs=logprobs, drafted=width)
        rest = [i for i, row in enumerate(rows) if row.session.slot is None]
        passing = [i for i in rest if self._passing(rows[i])]
        rest = [i for i in rest if i not in passing]
        if rest:
            for i, result in zip(rest, self._plain([rows[i] for i in rest])):
                results[i] = result
        if passing:   # after the step's other rows: the passes take what is left of the step's time
            for i, result in zip(passing, self._pass_step([rows[i] for i in passing], started + self.pass_seconds)):
                results[i] = result
        return results

    def _plain(self, rows):
        torch = self.torch
        layout = StepLayout(step_item(row, len(row.session.prompt), row.session.done,
                                      stop=None if row.session.done >= len(row.session.prompt) else self._stop(row.session))
                            for row in rows)
        packed, ids, logit_rows, placed, prompts, graphed, tails, history = [], [], [], [], [], [], [], []
        image_rows = []   # (the step's tokens, their rows) of the prompt chunks' image rows
        heads = {}   # a captured chunk's head rows where it returns the streams beside them (chunk_streams)
        emits = self.canvas is None   # a prompt's last row gives the reply's first token, but where a canvas does
        mtp = self.pools.get("mtp")
        marking = self.cache is not None and mtp is not None
        # A request that asks decode_via_prompt (a debug option: crit smoke tells a decode gap's rounding from a fault
        # by it) has its decode rows computed as one-token prompt chunks, after the step's other decode rows, which
        # keep their decode arithmetic (an experts plugin splits a step's rows at its first prompt row).
        def via(placement):
            return placement.phase == DECODE and _via_prompt(rows[placement.item].session.request)
        for placement in sorted(layout.placements, key=lambda p: p.phase != DECODE or via(p)):
            s = rows[placement.item].session
            inputs = [s.pending] if placement.phase == DECODE else s.prompt[s.done:s.done + placement.rows]
            s.phase, s.rows, s.produced, s.graphed, s.settled = placement.phase, len(inputs), [], False, False
            if placement.phase == PREFILL:   # Core's budget hears the step's prompt chunks (it times the step)
                self.spans.ran(len(inputs), s.done)
            if placement.phase == PREFILL and s.resume is not None:
                if mtp is not None and s.mtp_done < s.done:
                    self._mtp_prompt([(s, s.mtp_done, 1, 0)], s.resume[None])
                    s.mtp_done = s.done
                s.resume = None
            if placement.phase == PREFILL and self.prompts is not None and self.prompts.graphs and not s.images:
                found = self.prompts.run(s.handle, s.done, inputs,   # the ids before the chunk: its prompt's
                                         s.prompt[max(0, s.done - self.window_tokens):s.done],
                                         after=next(iter(s.prompt[s.done + len(inputs):][:1]), None))
                if found is not None:   # the graph's output, overwritten by its next run
                    if self.chunk_rows:   # the head's rows into the session now; the last feature row for the logits
                        found, drafted = found
                        count = min(s.done + len(inputs), len(s.prompt) - 1) - s.done
                        if count > 0:
                            self.feature_head.keep(s, s.done, count, drafted)
                        hidden = found[len(inputs) - 1:len(inputs)].clone() if emits and placement.logits else None
                    elif self.chunk_drafts:   # the draft layer's rows are written: the last row, for the logits
                        hidden = found[len(inputs) - 1:len(inputs)].clone()
                    else:
                        hidden = found[:len(inputs)].clone()
                    if self.chunk_streams:
                        hidden, head_rows = hidden[:, :-self.hidden], hidden[:, -self.hidden:]
                        heads[id(s)] = head_rows[-1:].to(self.chunk_head_dtype)
                    s.graphed = True
                    if marking:
                        s.tail = _kept_tail(s, hidden[-1])
                    graphed.append((placement, s, hidden, inputs))
                    placed.append((placement, s, emits and bool(placement.logits)))
                    continue
            if placement.phase == PREFILL:
                count = min(s.done + len(inputs), len(s.prompt) - 1) - s.done
                if count > 0:
                    prompts.append((s, s.done, count, len(ids)))
            # The row's phase is its placement's; a decode row asked through the prompt path is a one-token prompt chunk.
            packed.append((s.handle, s.done, len(inputs), PREFILL if placement.phase == PREFILL or via(placement)
                           else DECODE))
            if self.window_tokens:   # the row's ids and the sequence's before it (its prompt, then its outputs)
                before = s.prompt[:s.done] if s.done <= len(s.prompt) else s.prompt + s.outputs[:s.done - len(s.prompt)]
                history.append((before[-self.window_tokens:], inputs))
            if placement.phase == PREFILL and s.images:
                found = self._image_rows(s, s.done, len(inputs), len(ids))
                if found is not None:
                    image_rows.append(found)
            ids += inputs
            if marking and placement.phase == PREFILL:
                tails.append((s, len(ids) - 1))
            if emits and placement.logits:
                logit_rows.append(len(ids) - 1)
            placed.append((placement, s, emits and bool(placement.logits)))
        eager_logits, hidden = None, None   # hidden: the eager rows' draft features (the head reads `head_rows`)
        if packed:
            batch = StepBatch.build(packed, self.device)
            given = (torch.cat([at for at, _ in image_rows]), torch.cat([r for _, r in image_rows])) if image_rows \
                else None
            head_rows, hidden = self._hidden(torch.tensor(ids, dtype=torch.int64, device=self.device), batch,
                                             feature=True, windows=self._windows(history), rows=given)
            eager_logits = self._logits_at(head_rows, logit_rows)
            del head_rows
            if mtp is not None and prompts:
                self._mtp_prompt(prompts, hidden)
            elif self.feature_head is not None and prompts:
                self.feature_head.prompt(prompts, hidden)
            for s, row in tails:
                s.tail = _kept_tail(s, hidden[row])
        last_hidden, rows_logits, e = {}, [], 0
        graphs = {id(s): (h, inputs) for _, s, h, inputs in graphed}
        for placement, s, has in placed:
            if not has:
                continue
            if id(s) in graphs:
                h, inputs = graphs[id(s)]
                head = heads[id(s)] if id(s) in heads else (h[-1:, -self.hidden:] if self.feature_head is not None
                                                             else h[-1:])   # feature rows: the last
                rows_logits.append(self._logits_rows(head))
                last_hidden[id(s)] = h[-1]
            else:
                rows_logits.append(eager_logits[e:e + 1])
                last_hidden[id(s)] = hidden[logit_rows[e]]
                e += 1
        for placement, s, h, inputs in graphed:
            count = min(s.done + len(inputs), len(s.prompt) - 1) - s.done
            if self.chunk_drafts:
                continue
            if mtp is not None and count > 0:
                self._mtp_prompt([(s, s.done, count, 0)], h)
            elif self.feature_head is not None and count > 0 and not self.chunk_rows:   # from the feature rows
                self.feature_head.prompt([(s, s.done, count, 0)], h)
        logits = torch.cat(rows_logits) if rows_logits else None
        emitted = iter(self._emit([(s, rows[placement.item].allowed) for placement, s, has in placed if has], logits))
        if any(placement.phase == PREFILL and placement.logits for placement, _, _ in placed):
            self.step_plan.release(self.device)   # a prompt ended: its temporaries leave room
        results = [None] * len(rows)
        for placement, s, has in placed:
            logprobs = None
            if has:
                token, logprobs = next(emitted)
                s.produced = [token]
                if placement.phase == PREFILL and self.draft_head is not None:
                    s.last_hidden = last_hidden[id(s)].clone()   # the seed's feature: the prompt's last row
            reused, s.reused = (s.reused, 0) if placement.phase == PREFILL else (0, s.reused)
            results[placement.item] = StepResult(placement.rows + reused if placement.phase == PREFILL else 0,
                                                 s.produced, bool(placement.logits), reused, placement.rows, logprobs)
        return results

    def _emit(self, sampled, logits):
        """The token each of `sampled` (a session and the tokens its constraint allows, None: any) emits from its row
        of `logits`, with its log-probability rows where its request asks for them: [(token, logprobs)]."""
        torch = self.torch
        for s, allowed in sampled:
            if allowed is not None:
                s.constrained = True
        params = [dict({k: s.request.sampling[k] for k in CORE_SAMPLING if k in s.request.sampling},
                       position=s.replayed + len(s.outputs), **({} if allowed is None else {"allowed": allowed}))
                  for s, allowed in sampled]
        tokens = self.sampler.sample(logits, params).tolist() if sampled else []
        found = []
        for j, (s, _) in enumerate(sampled):
            token, logprobs = s.request.replay[s.replayed + len(s.outputs)] if s.request.replay else tokens[j], None
            if s.request.logprobs is not None:
                row = torch.log_softmax(logits[j], -1)
                ranked, order = top_ranked(row, min(int(s.request.logprobs), TOP))
                logprobs = [(float(row[token]), list(zip(order.tolist(), ranked.tolist())))]
            found.append((token, logprobs))
        return found

    def _roundable(self, s):
        """Whether a request whose prompt is in decodes in round slots from here: rounds on and able to run, a free
        slot, no long replay, constrained decoding only where the rounds mask (Rounds.masks: Core stages its allowed
        set between rounds), no decode through the prompt path, its stops within a slot's, its log-probabilities within
        the driver's alternatives."""
        r, rounds = s.request, self.rounds
        return (rounds is not None and rounds.native is not None and not rounds.problems and not _via_prompt(r)
                and len(self.slots) < rounds.rows and (not r.replay or len(r.replay) <= CONTINUATION)
                and (not s.constrained or rounds.masks)
                and (not r.plain or float(r.sampling.get("temperature", 1.0)) == 0.0)
                and len(r.stop_tokens) <= STOPS and (r.logprobs is None or int(r.logprobs) <= rounds.top)
                and (self.draft_head is None or s.last_hidden is not None))

    def commit(self, decisions):
        mtp = self.pools.get("mtp")
        for d in decisions:
            s = d.session
            # A round has settled its rows' state itself: Core takes every token of a row that goes on, and retires one
            # that ends.
            if s.slot is not None or s.phase is None:
                continue
            if s.phase == PASS:   # a step inside a pass: its pools follow the pass, and nothing counts before its end
                s.phase = None
                continue
            completed = s.phase == PREFILL and s.done + s.rows == len(s.prompt)
            kept = not d.cancelled
            if kept:
                s.done += s.rows
                if d.accepted:
                    s.pending = s.produced[d.accepted - 1]
                    s.outputs += s.produced[:d.accepted]
            # A captured chunk and a pass settled their state pools as they ran: where the request was cancelled
            # meanwhile, its pools stand past the rows it committed, and its retirement keeps nothing of it.
            if s.graphed or s.settled:
                s.broken = s.broken or not kept
            else:
                for states in self.state_pools:
                    states.accept(s.handle, s.rows if kept else 0)   # the state and the convolution window
            for pool in self.kv_pools:
                pool.keep(s.handle, s.done)
            if mtp is not None:
                s.mtp_done = min(s.done, len(s.prompt) - 1) if kept and s.phase == PREFILL else s.mtp_done
                for pool in self.draft_pools:
                    pool.keep(s.handle, s.mtp_done)
            if self.cache is not None and kept and s.phase == PREFILL:
                self.cache.mark(s.handle, s.done, payload=None if s.tail is None else s.tail.clone())
            s.phase, s.produced = None, []
            if completed and kept and d.accepted and not d.terminal and self._roundable(s):
                self._bind(s)

    def _bind(self, s):
        s.slot = len(self.slots)
        self.slots.append(s)
        r = s.request
        params = {k: r.sampling[k] for k in CORE_SAMPLING if k in r.sampling}
        params.setdefault("temperature", 0.0)
        if self.draft_head is not None:
            self.draft_head.seed_feature(s.slot, s.last_hidden)
            s.last_hidden = None
            if self.feature_head is not None:
                self.feature_head.seed_session(s.slot, s)
        self.rounds.bind(s.slot, s.handle, len(s.prompt), s.pending, r.output_tokens - len(s.outputs),
                         self._capacity(s, len(s.prompt) + len(s.outputs)), stops=r.stop_tokens, params=params,
                         session=s, tokens=s.prompt + [s.pending], outputs=s.replayed + len(s.outputs),
                         logprobs=r.logprobs is not None, width=0 if r.plain else None,
                         continuation=list(r.replay or ()), follow="replay" if r.replay else None,
                         prediction=None if r.plain or r.replay else r.prediction)

    def _capacity(self, s, tokens):
        """The KV positions session s's round slot holds pages for while its sequence holds `tokens`: its prompt, its
        output limit and the widest round, or with option admission replay its next round's pages alone
        (UsePages.need), which pressure() grows between rounds."""
        full = len(s.prompt) + int(s.request.output_tokens) + self.width + 1
        if not self.replay:
            return full
        return min(full, self.reservations.need(len(s.prompt), int(s.request.output_tokens), tokens) * self.page)

    def retire(self, session, finish):
        session.draft_rows = None   # a block drafter's prompt rows of a request that never took a round slot
        if session.slot is not None:
            slot, last = session.slot, len(self.slots) - 1
            self.rounds.unbind(slot)
            if slot != last:   # the decoding rows stay packed at the front
                moved = self.slots[last]
                self.rounds.move(last, slot)
                if self.draft_head is not None:
                    self.draft_head.move(last, slot)
                moved.slot = slot
                self.slots[slot] = moved
            self.slots.pop()
            session.slot = None
        made, session.passing = session.passing, None
        if made is not None:   # a pass that did not end: its pools stand past the rows the session committed
            made.close()
            self._passed(made, ended=False)
            session.broken = True
            if self.offload:   # the layer the experts plugin held staged for it goes back to its cache
                self.experts.end_step(False)
        if self.cache is None:
            self._close(session.handle)
        elif finish == "failed" or session.broken:
            self.cache.retire(session.handle, None)
        else:
            # Kept to its prompt: rounds publish the reply through Core, and the state stands past it.
            held = min(self.pool.length(session.handle), len(session.prompt))
            for pool in self.kv_pools:
                pool.keep(session.handle, held)
            for pool in self.draft_pools:
                pool.keep(session.handle, min(pool.length(session.handle), max(held - 1, 0)))
            self.cache.retire(session.handle, session.prompt[:held], stands=False)
        session.last_hidden = session.tail = session.resume = session.soft = None
        if self.replay:
            self.reservations.close(session.handle)
        elif session.pages:
            self.reservations.release(session.pages)
            session.pages = 0
        if self.cache is not None:
            self._trim()

    # -- preemption by replay (option admission replay; core/src/runtime/README.md) -------------------------------------
    def pressure(self, open_):
        """The KV bytes the open sessions' next step lacks, given the tokens Core counts each holding: Core preempts a
        request while there are some. The prompt cache keeps only what they leave (_trim)."""
        lacking = self.reservations.lacking({s.handle: tokens for s, tokens in open_})
        if self.cache is not None:
            self._trim()
        if not lacking:   # the next step runs: each round slot takes the pages its next round may write
            for s, tokens in open_:
                if s.slot is not None:
                    self.rounds.grow(s.slot, self._capacity(s, tokens))
        return lacking * self.page_bytes

    def held(self, session):
        """The KV bytes preempting the session releases; none for one a replay could not rebuild the same way (a
        constrained request's matcher, a prompt's image rows)."""
        if session.constrained or session.images:
            return 0
        return self.reservations.pages_of(session.handle) * self.page_bytes

    def _score_rows(self, rows):
        """A score's eager prompt chunk of up to `rows` rows within the device memory free now: it runs outside the
        captured buckets' memory, beside whatever serving holds, at the spans' calibrated bytes (Core's step
        budget), the run's headroom kept, torch's cached blocks counted free. Only where a chunk's boundaries leave its
        rows' bits (prompt rows row-exact or more); else the spans' rows."""
        if not self.spans.per_row or self.device.type != "cuda" or rows <= QUANTUM:
            return rows
        from crit_plugins.kernels import asks
        if asks("prompt") in (None, "repeatable"):
            return rows
        memory = getattr(getattr(self.parts, "context", None), "memory", None) or memory_of(self.device)
        free = memory.free(release=True) - int(memory.headroom)
        fit = self.spans.rows_in(free) // QUANTUM * QUANTUM
        return max(QUANTUM, min(rows, fit))

    def score_slice(self):
        """The rows of logits score() holds at once: SCORE_SLICE, fewer where their two FP32 copies (the logits and
        their log-probabilities) would pass SCORE_BYTES (a 262,144-token vocabulary: 64 rows, where 128 rows with a
        logit cap took 384 MiB, a long score's allocation past the engine's headroom). A row's scores are its own
        whatever the slice (decode rows' arithmetic)."""
        return max(1, min(SCORE_SLICE, SCORE_BYTES // (2 * 4 * max(1, int(self.vocabulary)))))

    @contextlib.contextmanager
    def _scored(self, tokens):
        """A sequence of its own in the target's pools for a score of `tokens` tokens, closed when it is done."""
        sequence = ("score", self.handles)
        if self.cache is not None:   # the prompt cache makes room: the score's pages and its state
            self._trim(tokens)
            self._state()
        pools = [pool for key, pool in self.pools.items() if key not in self.draft_keys]
        for pool in pools:
            pool.open(sequence)
        try:
            yield sequence
        finally:
            for pool in pools:
                pool.close(sequence)
            self.step_plan.release(self.device)

    def score(self, ids, first_target, path="", queries=None, top_k=0):
        """A fixed text's scores through the prompt path, in the prompt's spans, each chunk's KV and recurrent state
        kept for the next; the logits of the scored rows score_slice() at a time. Path "decode" chunks the text as a
        request's decode runs it through the prompt path (decode_via_prompt): the prompt ids[:first_target] in its
        spans, its last chunk ending at first_target, then every later token a one-token chunk (crit smoke compares
        a decode's rows with the same tokens prefilled in the decode's own chunking: info's prefill_continuation)."""
        torch = self.torch
        wanted = range(first_target - 1, len(ids) - 1)
        found = Scored(queries, top_k)
        slice_rows = self.score_slice()

        def rows(start, end, h):
            """The scores of the scored positions among [start, end), from their head rows h."""
            for lo in range(max(start, wanted.start), end, slice_rows):
                hi = min(lo + slice_rows, end)
                found.add(self._logits_rows(h[lo - start:hi - start], full=True), ids[lo + 1:hi + 1])

        split = first_target if path == "decode" else len(ids)   # one-token chunks from here
        with self._scored(len(ids)) as sequence:
            start = 0
            while start < wanted.stop:   # the last token predicts nothing scored
                limit = min(wanted.stop, split) if start < split else start + 1
                counts = self._pass_counts(start, limit) if start < split else []
                if counts:   # the spans from here layer by layer (passes.py), each chunk scored as its layers end
                    made = Pass(self, sequence, ids, start, counts,
                                lambda chunk, h, feature: rows(chunk.first, chunk.first + chunk.count, h))
                    self.passed["open"] += 1
                    try:
                        run_passes([made], None)
                    finally:
                        made.close()
                        self._passed(made, ended=made.done, stepped=False)
                    start += made.tokens
                    for pool in self.kv_pools:
                        pool.keep(sequence, start)
                    continue
                end = min(start + self._score_rows(self.spans.stop(start) - start), limit)
                batch = StepBatch.build([(sequence, start, end - start, PREFILL)], self.device)
                before = ids[max(0, start - self.window_tokens):start]
                h = self._hidden(torch.tensor(ids[start:end], dtype=torch.int64, device=self.device), batch,
                                 windows=self._windows([(before, ids[start:end])]))
                for states in self.state_pools:
                    states.accept(sequence, end - start)
                for pool in self.kv_pools:
                    pool.keep(sequence, end)
                rows(start, end, h)
                start = end
        return found.scores()

    def close(self):
        if self.cache is not None:   # the prompt cache leaves the device's givers
            self.cache.close()
        if getattr(self, "draft_companion", None) is not None:   # a companion drafter's files
            self.draft_companion.close()
        self.decoder.clear()
