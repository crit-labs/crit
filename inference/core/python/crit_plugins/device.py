"""The device form of crit's slots: what a model plugin calls on the other slots' plugins with tensors on the engine's
device, inside its batched step.

A plugin that runs on a device (any of crit_plugins.DEVICES, the CPU too) keeps its slot's host form
(crit_plugins.slots.INTERFACES, rows of numbers), over the same arithmetic, so its tests compare it with the slot's host
reference on crit's cases; the model plugin calls its device form below. PluginTestCase.assertImplements checks it has
both, and Core's loader refuses an engine whose plugin in a computing slot lacks its slot's device form: the host form
is an oracle, and no engine serves one. Tensors are torch tensors on the engine's device and stream; nothing here imports torch until a
StepBatch is built.

A step's tokens are packed in row order: row r is a run of consecutive tokens of one sequence (a prompt chunk, a
decode token, a verify window), tokens StepBatch.starts[r] .. starts[r + 1] - 1, each at its own position in the
sequence. Every device plugin reads the same StepBatch, so a token's KV slot, its attention window and its recurrent
state all follow from it.
"""
import array
from dataclasses import dataclass, field

from crit_core.batch import DECODE, PREFILL

# The row count up to which every projections plugin's matmul keeps each row's bits whatever rows share the call (a
# step's decode rows, a verify window): DEVICE_INTERFACES["projections"]["matmul"]. A plugin may promise more in its
# facts (row_invariance rows); invariant_rows() reads it.
DECODE_ROWS = 8


def free_device_bytes(device="cuda"):
    """The device's free bytes for a placement plan or a pool's size, after handing back what torch's caching allocator
    holds and nothing uses (crit_plugins.memory: of(device).free(release=True)): a model plugin that re-encodes or
    converts weights at load leaves those temporaries cached, and the driver counts them as taken, so a KV pool
    planned from it comes out smaller than the device allows, or refuses to fit. None where the device's memory
    cannot be read."""
    from .memory import of
    return of(device).free(release=True)


def release_cached_under(free_below, device="cuda"):
    """Hand back what torch's caching allocator holds and nothing uses only when the device has fewer than
    `free_below` bytes free: for a model plugin where a request's temporaries end (a prompt's last chunk, a long
    score), so that blocks cached from one request leave room for the next one's allocations, the KV a longer prompt
    takes among them, without releasing after every step (each release waits for the device, and the allocations
    after it go back to the driver). Returns the bytes released (0 above the threshold), or None where the device's
    memory cannot be read (crit_plugins.memory: of(device).release(below=free_below))."""
    import torch
    from .memory import of
    if torch.device(device).type != "cuda" or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    return of(device).release(below=free_below)


def invariant_rows(projections):
    """The most rows one matmul call of this projections plugin takes as decode rows whatever the matrix, each row's bits
    those of the row alone: its facts' row_invariance rows, at least DECODE_ROWS. A model plugin that cuts a step's
    decode rows (verify windows included) itself makes calls of at most this many; Core's RowGroups cuts them for each
    matrix (projections:call-rows)."""
    facts = projections.facts() if callable(getattr(projections, "facts", None)) else {}
    rows = (facts.get("row_invariance") or {}).get("rows")
    return max(DECODE_ROWS, int(rows)) if rows else DECODE_ROWS

def decode_call(rows, limit, plugin):
    """Refuse a decode call (prompt False) of more than `limit` rows: the projections slot multiplies decode rows in
    calls of at most the rows its kernel takes (crit_plugins.row_groups cuts them so) and a prompt chunk, of any length,
    with prompt True; a longer call without its phase is a caller's error, never taken as a prompt chunk."""
    if rows > limit:
        raise ValueError(f"{plugin}: a decode call of {rows} rows, past the {limit} a decode call holds: a prompt "
                         "chunk is multiplied with prompt=True (crit_plugins.row_groups)")


# slot -> {method: what it takes and returns}: the device form a plugin running on a device adds to its host form.
DEVICE_INTERFACES = {
    "kv_cache": {
        "pool": "pool(layers, kv_heads, head_dim, tokens, device, dtype='bf16', *, value_dim=None) -> KVPool: the "
                "KV of every sequence (KV_POOL: its methods and attributes, which the attention slot's plugin "
                "reads); value_dim, a keyword, the values' width (the keys' by default; 0 for a pool of keys only, "
                "with kv:keys)",
    },
    "sampler": {
        "sample": "sample(logits, params) -> tokens: one token per logits row ([rows][vocabulary]), params one dict "
                  "per row as select()'s (temperature, top_p, top_k, min_p, seed, position, stream, allowed: the "
                  "row's Allowed, whose mask(device, width) is the tokens it may take)",
    },
}


# A kv_cache plugin's pool, which another slot's plugin (attention) reads: its methods and attributes. A pool of
# another kv_cache plugin serves any attention plugin that keeps to them.
KV_POOL = {
    "open": "open(sequence): a new sequence, no KV",
    "close": "close(sequence): the sequence and its KV go",
    "fork": "fork(sequence, new): a new sequence sharing the sequence's valid KV (copied when either writes into it)",
    "length": "length(sequence) -> its valid positions",
    "reserve": "reserve(batch) -> slots: the KV slot of each of the StepBatch's tokens at its position ([tokens] int64)",
    "write": "write(layer, slots, keys, values): a layer's keys [tokens][kv_heads][head_dim] and values "
             "[tokens][kv_heads][value_dim] at their slots, views of any strides (a projection's columns); a slot "
             "below 0 is skipped (no KV a sequence reads changes)",
    "keep": "keep(sequence, length): the valid KV after a step (a verify's accepted rows kept, the rest rolled back)",
    "gather": "gather(layer, sequence, count) -> (keys, values): the sequence's first count positions of a layer, "
              "keys [count][kv_heads][head_dim] and values [count][kv_heads][value_dim] in the compute dtype",
}
KV_POOL_ATTRIBUTES = ("kv_heads", "head_dim", "value_dim")

# Device forms a plugin offers beyond its slot's, each named by the fact it provides: fact -> {method: what it takes and
# returns}. A plugin that provides one of these facts has its methods (PluginTestCase.assertImplements checks them, and
# Core's loader refuses a plugin that provides the fact without them), and a plugin that needs the fact may call them.
# The methods of a "rounds:<slot>" fact live on the object the slot's device form returns where it returns one (the KV
# pool of a kv_cache plugin, the state pool of a recurrence plugin) and on the plugin otherwise.
DEVICE_EXTENSIONS = {
    # Captured decode rounds (crit_plugins.rounds): the slot's device form takes a RoundBatch capture-safely, and its
    # per-sequence state follows the round's slots. A plugin whose configuration can keep it out of a captured round
    # (a device expert cache over a file tier, a table read through Python) also has round_problems() -> [reason, ...]
    # ([] when it can be captured, no arguments), which the round driver asks before any capture (round_problems):
    # a reason refuses the round, and the model decodes through step(). Where it takes the keyword `prompt`, a captured
    # prompt chunk asks round_problems(prompt=True) instead: the reasons its prompt form cannot run in one.
    # A pool of a rounds:<slot> fact with a fixed number of round slots says how many as round_rows (an int);
    # crit_plugins.rounds.Rounds refuses rounds of more rows when it is built.
    # packed:<slot> (no methods of its own): the plugin's device form, and the pool it returns, also take a packed
    # round's RoundBatch (fill_packed: each row a prefix of its columns, read from starts_t and counts_t, never as
    # rows x (width + 1)); one configured so that it cannot says why through round_problems(packed=True). A driver
    # asked for packed rounds runs rectangular ones where a slot the model's verify calls lacks it
    # (crit_plugins.rounds.packed_problems).
    # captures:<slot> (no methods of its own; the model plugin's is captures:model): the plugin's calls, prompt chunks
    # and rounds alike, may be captured before any of them ran: what a call keeps for later ones it makes in a
    # crit_plugins.memory.lasting() block (crit_plugins.graphs).
    "rounds:kv_cache": {
        "bind": "bind(slot, sequence, capacity): round slot `slot` holds `sequence`; its pages are reserved up to "
                "`capacity` positions, so a captured round never allocates",
        "unbind": "unbind(slot): the slot holds no sequence",
        "commit_round": "commit_round(view): each bound slot's valid length becomes its frontier after the round "
                        "(view.frontier), on the device",
    },
    # A KV pool's static FP8 scales per layer (a checkpoint's k_scale and v_scale), on the pool.
    "kv:scales": {
        "set_scales": "set_scales(layer, key_scale, value_scale): the layer's stored = value / scale for its keys "
                      "and values (an fp8 pool), before the layer's first write",
    },
    # A pool of sliding-window layers: each sequence a ring of pages (its last positions), the attention reading it with
    # its window (attention:sliding).
    "kv:sliding": {
        "pool": "pool(..., sliding=W, span=None, positions=N): the layers' tokens see their last W positions; each "
                "sequence keeps a ring of about (W + span) / page pages whatever its length (span: the most positions "
                "a row writes in one step; positions: the most a sequence reaches), so the pool's `sliding`, `ring` "
                "and `table_pages`",
    },
    # A pool of keys only that stores one row for each block of positions: an indexer's block keys.
    "kv:stride": {
        "stored_rows": "stored_rows(slots) -> rows: on a pool made with pool(..., value_dim=0, stride=N), one row every "
                       "N positions, the stored rows of position slots (integers, any shape; below 0 stays below 0), "
                       "which its write(), rows_at() and layer_pages() take; sequences, lengths, page tables, reserve() "
                       "and slots_at() stay in positions; device work only",
    },
    # Rows at chosen positions, on the pool: a pool of keys only (pool(..., value_dim=0): an indexer's keys) and a
    # per-block row cache (a pool whose positions are block numbers: pooled block keys written once per block).
    "kv:keys": {
        "rows_at": "rows_at(layer, slots, dtype=None) -> (keys, values): the rows at KV slots (int64, any shape), "
                   "FP32 [..., kv_heads, dim] each (values [..., kv_heads, 0] in a pool of keys only), or the FP32 "
                   "values rounded to `dtype`; device work only",
        "slots_at": "slots_at(round_slots, positions, rows=None) -> slots: the KV slots of `positions` of the "
                    "sequences bound to `round_slots` (both int64, one shape, or round_slots of positions' leading "
                    "dimensions, each position taking the slot at its leading index; with rows, int64 of the leading "
                    "dimensions, that slot is round_slots[rows[i]]; a position outside its slot's capacity gets a slot "
                    "no sequence reads), for writing and reading rows inside a captured round; round_slots None: of the "
                    "sequence stage_prompt staged, inside a captured prompt chunk (a pool with prompts:kv_cache); "
                    "device work only",
    },
    "rounds:sampler": {
        "reserve": "reserve(rows, widest, vocab, device, logprobs=0): every buffer of rounds of up to `rows` rows at up "
                   "to `widest` drafts over `vocab` logits (with `logprobs` ranked alternatives), once, before any "
                   "stage or capture; the rules staged so far are kept",
        "stage": "stage(slot, params): the sampling rules of the request in round slot `slot` (select()'s params), "
                 "kept in device buffers the round reads; its draws are at the round's output positions "
                 "(view.out_count + column)",
        "laws": "laws(rows, widest) -> the laws a sampled round's drafts were drawn from (the driver's "
                "view.draft_laws): a draft without one (a copy) is verified by the target's own draw",
        "draft_device": "draft_device(view, logits, depth, targets=None) -> tokens: each row's draft at `depth` from "
                        "its draft logits ([rows][vocab] FP32): the argmax for greedy rows, a draw from the row's "
                        "processed law with Core's `draft` purpose for sampled ones, its law kept in view.draft_laws; "
                        "targets maps a draft vocabulary's columns to target ids; capture-safe",
        "predictions_device": "predictions_device(view, logits, draft_laws=None) -> predictions: the token each verify "
                              "column of the round predicts ([rows][width + 1], int64), logits [rows][width + 1][vocab] "
                              "FP32: the argmax for greedy rows, rejection sampling against draft_laws (the laws "
                              "draft_device kept; a draft without a law, or whose law gives it no mass, takes the "
                              "target's own draw) for sampled rows, by Core's law and draws as predictions(), "
                              "capture-safe",
        "logprobs_device": "logprobs_device(view, logits, tokens): the log-probabilities of the round's emitted tokens "
                           "[rows][width + 1] over the logits rows that predicted them, in the arithmetic of the "
                           "model's step and score paths (torch's FP32 log_softmax, as the driver's own), into "
                           "view.logprobs (and view.top_ids / view.top_logprobs in Core's order), capture-safe",
    },
    # Prompt chunks as captured graphs (crit_plugins.prompt_graphs): the slot's prompt form takes a PromptBatch
    # capture-safely: it reads the batch's device tensors only, its launches are fixed for the bucket whatever the
    # sequence's context, and its padding (the tokens past valid_t's real ones) changes no state: no KV but at scratch,
    # no recurrent step, no routed expert read. A slot whose plugin keeps per-sequence state stages the sequence into
    # its fixed buffers before each replay and settles it after; the methods live on the object the slot's device
    # form returns (the KV pool, the state pool) and on the plugin otherwise.
    "prompts:kv_cache": {
        "stage_prompt": "stage_prompt(batch): the PromptBatch's sequence (batch.sequence, None: padding only) in the "
                        "pool's fixed prompt buffers: its pages reserved to batch.frontier + batch.count, its real "
                        "tokens' KV slots, the padding's at scratch; outside the graph, before each replay",
        "commit_prompt": "commit_prompt(batch): the sequence's valid length becomes batch.frontier + batch.count; "
                         "outside the graph, after the replay",
    },
    # A drafter that drafts inside a captured round, from the model's device draft head (draft:head-device).
    "draft:device": {
        "draft": "draft(view, head, sampler) -> None: view.drafts[:, :width] and, for sampled rows, view.draft_laws "
                 "([rows][width][vocab], the law each draft was drawn from; one-hot for a greedy or copied draft), "
                 "capture-safe",
        "commit_round": "commit_round(view): the drafter's own state keeps the round's accepted prefix",
    },
    # A drafter that drafts from a request's predicted reply (the OpenAI field `prediction`, StepRequest.prediction):
    # the round driver hands it the tokens as it seeds the slot (crit_plugins.rounds.Rounds.bind's prediction), and
    # an engine whose drafter provides the fact says so in its info ("predicts"). The drafts are verified like any
    # other, so the reply's tokens are those of the request without a prediction.
    "draft:prediction": {
        "seed": "seed(slot, tokens, prediction=None, outputs=1): the round slot's tokens so far (positions 0 .. "
                "frontier, the last `outputs` of them output tokens, the pending one last) and the tokens of the reply "
                "its request predicts (None: none); outside a capture",
    },
    # A verifier that accepts inside a captured round.
    "verify:device": {
        "accept_device": "accept_device(view) -> None: each row's emitted tokens from view.predictions and "
                         "view.drafts (view.n_emitted, view.n_matched, view.emitted), ending after a stop token and "
                         "within the row's allowance, capture-safe",
    },
}


def _rank_of(value):
    """The order-preserving int32 rank of an FP32 value (its bits, negative ones mirrored), as topk_blocks ranks."""
    import struct
    bits = struct.unpack("<i", struct.pack("<f", value))[0]
    return bits ^ 0x7FFFFFFF if bits < 0 else bits


_NEGATIVE_INFINITY = _rank_of(float("-inf"))   # a score at or below it may not be read


JOB_ROWS = 4096   # the counts of the first table of prompt jobs
_JOBS = {}        # (device, a table's counts) -> the table


def prompt_job(device, tokens):
    """The job a prompt GEMM kernel that takes a list of jobs reads for one matrix and `tokens` activation rows (uint8
    [12]: matrix 0, first row 0, the count, each an int32). It is a row of a table the process keeps on the device, so
    that no product launches a kernel to write its count."""
    import torch
    counts = max(JOB_ROWS, 1 << int(tokens).bit_length())
    key = (str(device), counts)
    if key not in _JOBS:
        def table():
            jobs = torch.zeros(counts, 3, dtype=torch.int32)
            jobs[:, 2] = torch.arange(counts)
            return jobs.to(device).view(torch.uint8)
        from .memory import of
        _JOBS[key] = of(device).process("device", f"prompt jobs of up to {counts - 1} rows", table)
    return _JOBS[key][tokens]


def topk_blocks(scores, k, positions=None, block_size=None):
    """The KV blocks each query reads under block-sparse attention (DEVICE_INTERFACES["attention"] forward's blocks,
    fact attention:blocks), chosen canonically from an indexer's scores: scores [tokens][blocks] (FP32 or wider; -inf
    for a block the token may not read, NaN read as -inf) -> ids [tokens][k] int32, each token's k highest-scoring
    blocks, ties going to the lower block id, listed in ascending id order, -1 past the blocks it may read (fewer
    than k scores above -inf). The same scores give the same ids on any device and in any batch: each score of 32 bits
    or fewer and its block id become one distinct int64 key, so the order torch.topk leaves equal values in never
    matters; wider scores (FP64) are compared as they are, by a stable sort (no rounding to FP32 makes new ties).
    Device work only, so a captured round selects with it. It is the rule in torch operations, some forty launches a
    call: a sparse attention that scores its own index keys has crit's kernel sparse-indexer, which scores and selects
    in one launch with the same tie rule and order (kernels/techniques/attention/sparse-indexer).

    With positions ([tokens] int64, each query's position) and block_size (positions per block: an indexer's own
    block, not the KV page), only the blocks complete at the query's position compete, and the incomplete block
    holding the position (its tail) is always read: ids [tokens][k + 1], the tail listed after the chosen blocks in
    id order (-1 where the position ends a block). A query with k or fewer complete blocks so reads every position up
    to its own: plain causal attention below the budget."""
    import torch
    if positions is not None:
        if not block_size or block_size < 1:
            raise ValueError("selecting with positions takes the blocks' size in positions (block_size)")
        complete = (positions.long() + 1) // block_size
        ids = torch.arange(scores.shape[1], device=scores.device)
        open_ = ids[None, :] >= complete[:, None]
        chosen = topk_blocks(scores.masked_fill(open_, float("-inf")), k)
        tail = torch.where((positions.long() + 1) % block_size != 0, positions.long() // block_size, -1)
        both = torch.cat([chosen.long(), tail[:, None]], dim=1)
        big = torch.iinfo(torch.int64).max
        both = torch.where(both < 0, big, both).sort(dim=-1).values
        return torch.where(both == big, -1, both).to(torch.int32)
    tokens, blocks = scores.shape
    count = min(k, blocks)
    if scores.dtype == torch.float64:
        x = torch.where(torch.isnan(scores), torch.full_like(scores, float("-inf")), scores)
        # Descending and stable: equal scores keep their ascending ids, so the lower id goes first.
        top, order = torch.sort(x, dim=-1, descending=True, stable=True)
        ids = torch.where(top[:, :count] > float("-inf"), order[:, :count], blocks)
    else:
        x = scores.float()      # 16-bit scores become FP32 exactly
        x = torch.where(torch.isnan(x), torch.full_like(x, float("-inf")), x) + 0.0     # -0.0 ranks as +0.0
        bits = x.view(torch.int32)
        rank = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).long()                   # monotone in the score
        low = blocks - 1 - torch.arange(blocks, device=scores.device)                   # the lower id wins a tie
        kept = (rank * (1 << 32) + low).topk(count, dim=-1).values
        ids = torch.where((kept >> 32) > _NEGATIVE_INFINITY, blocks - 1 - (kept & 0xFFFFFFFF), blocks)
    ids = ids.sort(dim=-1).values
    ids = torch.where(ids == blocks, -1, ids).to(torch.int32)
    if k > blocks:
        ids = torch.cat([ids, ids.new_full((tokens, k - blocks), -1)], dim=1)
    return ids


def every_block(positions, k, block_size):
    """topk_blocks' selection where no query has more than k complete blocks, whatever the scores: ids [tokens][k + 1]
    int32, each query's blocks up to the one holding its position (positions [tokens] int64), -1 past it. Written
    down, not chosen: a ranking of a full prompt chunk's equal scores took nine buffers of 32 MiB."""
    import torch
    ids = torch.arange(k + 1, dtype=torch.int32, device=positions.device)
    last = (positions // block_size).to(torch.int32)
    return torch.where(ids[None, :] <= last[:, None], ids, -1)


def csf_decode(fixed, exceptions=None):
    """E4M3 scale bytes [rows][groups] (uint8) from ModelOpt's CSF encoding (crit_core.model.schemes.csf_scale_shape):
    fixed uint8 [rows / 16][16 * (1 + groups / 2)], per slab of 16 rows one base byte per row, then each row's 4-bit
    codes (the low nibble first), scale = base + code (mod 256); exceptions (int32 or uint32 words: position row *
    groups + col in the low 24 bits, the scale byte in the high 8) replace single scales. On fixed's device (torch), so
    a store builder decodes on the host and a fill on the device by the same rule; leading dimensions (stacked
    matrices) decode each."""
    import torch
    lead, (slabs, width) = tuple(fixed.shape[:-2]), tuple(fixed.shape[-2:])
    if width % 16 or width < 32:
        raise ValueError("CSF fixed rows are 16 * (1 + groups / 2) bytes")
    groups = (width // 16 - 1) * 2
    f = fixed.reshape(-1, slabs, width).view(torch.uint8)
    m, size = f.shape[0], slabs * 16 * groups
    base = f[:, :, :16].to(torch.int32)
    packed = f[:, :, 16:].reshape(m, slabs, 16, groups // 2).to(torch.int32)
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(m, slabs, 16, groups)
    out = ((base[..., None] + codes) & 255).to(torch.uint8).reshape(m * size)
    if exceptions is not None and exceptions.numel():
        words = exceptions.reshape(m, -1).contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        pos = words & 0xFFFFFF
        valid = (words != 0xFFFFFFFF) & (pos < size)   # -1: an unused word of a fixed-capacity list
        index = torch.where(valid, pos + torch.arange(m, device=f.device)[:, None] * size, m * size)
        padded = torch.cat([out, out.new_zeros(1)])
        padded.index_copy_(0, index.reshape(-1), (words >> 24).to(torch.uint8).reshape(-1))
        out = padded[:-1]
    return out.reshape(*lead, slabs * 16, groups)


# Step frames: what Core tells a plugin object, whatever its slot, when it has the method. A plugin whose memory or
# state follows the requests in flight (an elastic expert cache making room for a prompt step) needs no call from
# the model plugin for it. Core's native rounds run no Python: a frame is a step() or a score() the model runs.
# What a plugin takes once the load is over is the ledger's (crit_plugins.memory: Core calls serve()).
STEP_FRAMES = {
    "begin_step": "begin_step(prompt_tokens, score=False): Core is about to call the model's step() (prompt_tokens: "
                  "the prompt tokens its rows prefill, 0 for decode rows alone) or its score() (the text's tokens, "
                  "with score=True where the method takes it: a score also holds its rows' logits)",
    "end_step": "end_step(prompts_open): the call returned; prompts_open: whether a row of the step is still "
                "prefilling, so another prompt step follows",
}

# The DEVICE_EXTENSIONS facts whose methods live on an object a slot's device form returns: fact -> that slot (its
# pool). The assembly cannot see them before the model plugin makes one; PluginTestCase.assertImplements checks them.
# Core's facts whose methods live on the object a slot's device form returns (its pool); a defined fact says so as
# its "pool" (crit_plugins.contracts).
POOL_EXTENSIONS = {"rounds:kv_cache": "kv_cache", "prompts:kv_cache": "kv_cache", "kv:scales": "kv_cache",
                   "kv:keys": "kv_cache", "kv:stride": "kv_cache"}


def device_key(device):
    """One name a device, "cuda:0" for "cuda" where that is the current one: the key of what is kept once a device."""
    import torch
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return str(device)


def capturing():
    """Whether the current CUDA stream is capturing a graph: False where torch is not loaded or no CUDA device is
    (torch.cuda.is_current_stream_capturing raises without one), so device forms that also run on the CPU can ask."""
    import sys
    torch = sys.modules.get("torch")
    return bool(torch is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def extension_missing(fact, plugin, made=()):
    """The DEVICE_EXTENSIONS methods of `fact` that neither `plugin` nor any object of `made` (what its device form
    returned: a pool) has."""
    holders = [plugin, *made]
    return [name for name in DEVICE_EXTENSIONS.get(fact, {})
            if not any(callable(getattr(holder, name, None)) for holder in holders)]


def pool_missing(pool):
    """The KV_POOL methods and attributes a kv_cache plugin's pool lacks."""
    return ([name for name in KV_POOL if not callable(getattr(pool, name, None))]
            + [name for name in KV_POOL_ATTRIBUTES if not isinstance(getattr(pool, name, None), int)])


def device_missing(slot, plugin):
    """The device-form methods of `slot` that `plugin` lacks (none for a slot without a device form)."""
    return [name for name in DEVICE_INTERFACES.get(slot, {}) if not callable(getattr(plugin, name, None))]


ROW = ("sequence", "first position", "token count", "phase")   # a row as StepBatch.build takes it


@dataclass
class StepBatch:
    """One step's tokens for the device plugins: `sequences` (one per row), `starts` (the first token of each row,
    rows + 1 entries, the last the token count), `positions` (each token's position in its sequence) and `phases`
    (each row's phase: PREFILL, a prompt chunk however short, or DECODE, a decode token or a verify window), on the
    host as lists and on the device as tensors (`starts_t` int32, `positions_t` int64, `rows_t` int64: each token's
    row). A plugin reads a row's phase from here (prompt_row(), prompts), never from its length: a one-token prompt
    chunk is a prompt row, a verify window of any width a decode row (docs/PLUGINS.md, a row's phase).

    span: each row is a span, tokens computed together that all see each other (attention:span) and that the
    sequence's KV does not keep: a mixer block attends them through forward_span and writes nothing.

    shared: what a plugin's calls of one pass over the batch make for one another, under the plugin's own key (a table
    every layer reads). It goes with the pass: a batch filled again, or released, shares nothing."""
    sequences: list
    starts: list
    positions: list
    device: object = None
    starts_t: object = field(default=None, repr=False)
    positions_t: object = field(default=None, repr=False)
    rows_t: object = field(default=None, repr=False)
    phases: tuple = field(default=(), repr=False)
    span: bool = False
    shared: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def build(cls, rows, device, span=False):
        """A batch from rows of (sequence, first position, token count, phase), in the order the model packed them;
        phase is PREFILL or DECODE (crit_core.batch), the row's placement's: required, as no plugin may infer it."""
        import torch
        sequences, starts, positions, row_of, phases = [], [0], [], [], []
        for r, row in enumerate(rows):
            if len(row) != len(ROW):
                raise ValueError(f"a row is ({', '.join(ROW)}): its phase, PREFILL or "
                                 "DECODE, is the model's to give, never inferred from its length")
            sequence, first, count, phase = row
            if count < 1 or first < 0:
                raise ValueError("a row is one or more tokens at non-negative positions")
            if phase not in (PREFILL, DECODE):
                raise ValueError(f"a row's phase is {PREFILL!r} or {DECODE!r}, not {phase!r}")
            sequences.append(sequence)
            starts.append(starts[-1] + count)
            positions += range(first, first + count)
            row_of += [r] * count
            phases.append(phase)
        batch = cls(sequences, starts, positions, device, phases=tuple(phases), span=bool(span))
        batch.starts_t = torch.tensor(starts, dtype=torch.int32, device=device)
        batch.positions_t = torch.tensor(positions, dtype=torch.int64, device=device)
        batch.rows_t = torch.tensor(row_of, dtype=torch.int64, device=device)
        return batch

    def release(self):
        """The pass over the batch is done: what its calls shared goes, before a capture of the pass ends."""
        self.shared.clear()

    @property
    def rows(self):
        return len(self.sequences)

    @property
    def tokens(self):
        return self.starts[-1]

    def row(self, r):
        """(sequence, first token, token count, first position) of row r."""
        first = self.starts[r]
        return self.sequences[r], first, self.starts[r + 1] - first, self.positions[first]

    def prompt_row(self, r):
        """Whether row r is a prompt chunk (its phase PREFILL), whatever its length: a short prompt chunk keeps the
        prompt rows' arithmetic, the bits of the same rows in a longer chunk, and a verify window of any width the
        decode rows'."""
        return self.phases[r] == PREFILL

    @property
    def prompts(self):
        """The rows that are prompt chunks (frozenset of row indices)."""
        return frozenset(r for r in range(self.rows) if self.prompt_row(r))

    # A StepBatch is built on the host for one step; a RoundBatch (below) lives on the device for captured rounds and
    # a PromptBatch for captured prompt chunks.
    round = False
    prompt = False


class RoundBatch(StepBatch):
    """The tokens of a captured decode round (crit_plugins.rounds) at fixed device addresses: `rows` rows (the round's
    slots 0 .. rows - 1, packed at the front) of `width + 1` columns each, the pending token then the drafts, at positions
    frontier[r] + c. Its host lists (sequences, starts, positions) are None: a plugin reads the device tensors only
    (tokens_t, positions_t, rows_t, starts_t, slots_t, frontier_t, columns_t; counts_t and column_t in a packed round),
    and follows a sequence through the round slot its pools bound it to (DEVICE_EXTENSIONS "rounds:<slot>"). fill()
    runs inside the captured round; every buffer is allocated once, for up to rows_max rows at up to widest drafts.

    A packed round (fill_packed: crit_plugins.rounds' ragged verify) holds only a prefix of each row's columns: row r
    its first counts_t[r] (one or more), `total` tokens in all, row after row, so tokens_t, positions_t and rows_t are
    [total], starts_t is each row's first token, column_t each token's column and counts_t each row's count. A plugin
    that reads a row's tokens reads them from starts_t and counts_t (a window row of its own count), never as
    rows x (width + 1); unpack() gives a packed output back as [rows][width + 1] (zero at a column the round did not
    pack) and pack() a [rows][width + 1] tensor's packed tokens. columns_t is the round's [rows][width + 1] input
    tokens in either form. A plugin whose device form cannot read packed rows provides no packed:<slot>, or says why
    through its round_problems(packed=True) (crit_plugins.rounds.round_problems).

    A draft head that runs the target's own trunk over a round (SoloSpec's draft pass) marks its batch: `visible`, every
    column sees the whole row, the block's later columns too (the attention plugin reads each row to its last position);
    `lora`, low-rank terms the model adds to the products of the matrices it names ({id(matrix): (A [in][r], B [r][out])},
    the model plugin's, None: none); `soft`, the inputs as weighted sums of token embeddings ((ids [rows][width + 1][K],
    weights FP32 of the same shape), None: tokens_t's). A verify's batch has none of them."""

    round = True
    visible, lora, soft = False, None, None

    def __init__(self, rows_max, widest, device):
        import torch
        if rows_max < 1 or widest < 0:
            raise ValueError("a round batch holds one row or more at a width of zero or more")
        cols = widest + 1
        long = dict(dtype=torch.int64, device=device)
        super().__init__(None, None, None, device)
        self.torch = torch
        self.rows_max, self.widest, self.width, self._count = rows_max, widest, 0, 0
        self.packed, self.total = False, 0
        self._tokens = torch.zeros(rows_max * cols, **long)
        self._positions = torch.zeros(rows_max * cols, **long)
        self._columns = torch.arange(cols, **long)
        # Each width's row of every token and first token of every row: constants whose prefix is a round's at that
        # width (row r's tokens are r * (width + 1) on), so fill() launches nothing for them
        self._rows_at = [torch.arange(rows_max, **long).repeat_interleave(c) for c in range(1, cols + 1)]
        self._starts_at = [torch.arange(rows_max + 1, dtype=torch.int32, device=device) * c for c in range(1, cols + 1)]
        self._slots = torch.arange(rows_max, **long)
        # A packed round's tables, which the round computes once inside its graph and every plugin reads: its tokens
        # (apart from _tokens, which columns() lends as the round's [rows][width + 1] inputs), each token's row, each
        # row's first token, each token's column and place in the [rows][width + 1] layout, each row's last token + 1
        # and its count.
        self._packed_tokens = torch.zeros(rows_max * cols, **long)
        self._rows = torch.zeros(rows_max * cols, **long)
        self._starts = torch.zeros(rows_max + 1, dtype=torch.int32, device=device)
        self._column = torch.zeros(rows_max * cols, **long)
        self._place = torch.zeros(rows_max * cols, **long)
        self._ends = torch.zeros(rows_max, **long)
        self._counts = torch.zeros(rows_max, dtype=torch.int32, device=device)
        self._token_index = torch.arange(rows_max * cols, **long)
        self.tokens_t = self.frontier_t = self.slots_t = self.columns_t = self.counts_t = self.column_t = None

    def columns(self, rows, width):
        """The batch's own token buffer for a round of `rows` rows at `width` drafts ([rows][width + 1], row major):
        columns written there before fill() take no copy (fill's copy of a tensor onto itself launches nothing)."""
        if not 1 <= rows <= self.rows_max or not 0 <= width <= self.widest:
            raise ValueError(f"a round of 1..{self.rows_max} rows at width 0..{self.widest}")
        return self._tokens[:rows * (width + 1)].view(rows, width + 1)

    def fill(self, rows, width, frontier, columns, fresh=False):
        """The round of `rows` rows at `width` drafts: frontier [rows] (the position of each row's column 0) and
        columns [rows][width + 1] (its input tokens), both device tensors; capture-safe. Returns the batch. fresh: the
        frontier and the columns are the caller's own, which nothing changes while the batch is read (tensors made for
        the call, or a buffer written only after the batch's last reader), so the batch reads contiguous int64
        columns as its tokens and, one column a row, the frontier as its positions, with no launch; release() lets
        them go."""
        if not 1 <= rows <= self.rows_max or not 0 <= width <= self.widest:
            raise ValueError(f"a round of 1..{self.rows_max} rows at width 0..{self.widest}")
        cols = width + 1
        n = rows * cols
        self.shared.clear()
        self._count, self.width, self.packed, self.total = rows, width, False, n
        import torch
        given = columns[:rows, :cols]
        if fresh and given.dtype == torch.int64 and given.is_contiguous():
            self.tokens_t = given.reshape(n)
        else:
            self.tokens_t = self._tokens[:n]
            self.tokens_t.view(rows, cols).copy_(given)
        if fresh and cols == 1 and frontier.dtype == torch.int64 and frontier[:rows].is_contiguous():
            self.positions_t = frontier[:rows]
        else:
            self.positions_t = self._positions[:n]
            torch.add(frontier[:rows, None], self._columns[None, :cols], out=self.positions_t.view(rows, cols))
        self.rows_t = self._rows_at[width][:n]
        self.starts_t = self._starts_at[width][:rows + 1]
        self.columns_t = self.tokens_t.view(rows, cols)
        self.frontier_t = frontier[:rows]
        self.slots_t = self._slots[:rows]
        self.counts_t = self.column_t = None
        return self

    def release(self):
        """The pass over the batch is done: it holds the caller's own tensors (a fresh fill's) no longer."""
        super().release()
        self.tokens_t = self.positions_t = self.columns_t = self.frontier_t = None

    def fill_packed(self, rows, width, frontier, columns, counts, total):
        """A packed round of `rows` rows at `width` drafts and `total` tokens (a host int: the captured bucket): row r's
        first counts[r] columns ([rows] int64 on the device, each in 1 .. width + 1, together `total`) of columns
        [rows][width + 1], at positions frontier[r] + c; capture-safe. Returns the batch."""
        torch = self.torch
        cols, n = width + 1, int(total)
        if not 1 <= rows <= self.rows_max or not 0 <= width <= self.widest or not rows <= n <= rows * cols:
            raise ValueError(f"a packed round of 1..{self.rows_max} rows at width 0..{self.widest} holds rows .. "
                             f"rows x (width + 1) tokens, not {total}")
        self.shared.clear()
        self._count, self.width, self.packed, self.total = rows, width, True, n
        counts = counts[:rows]
        ends = self._ends[:rows]
        torch.cumsum(counts, 0, out=ends)
        starts = self._starts[:rows + 1]
        starts[1:].copy_(ends)
        starts[:1].zero_()
        row = self._rows[:n]
        torch.searchsorted(ends, self._token_index[:n], right=True, out=row)
        row.clamp_(max=rows - 1)
        column = self._column[:n]
        torch.sub(self._token_index[:n], (ends - counts).index_select(0, row), out=column)
        place = self._place[:n]
        torch.add(row * cols, column, out=place)
        self.columns_t = columns[:rows, :cols]
        self.tokens_t = self._packed_tokens[:n]
        torch.index_select(self.columns_t.reshape(-1), 0, place, out=self.tokens_t)
        self.positions_t = self._positions[:n]
        torch.add(frontier[:rows].index_select(0, row), column, out=self.positions_t)
        self.rows_t, self.column_t, self.starts_t = row, column, starts
        self.counts_t = self._counts[:rows]
        self.counts_t.copy_(counts)
        self.frontier_t = frontier[:rows]
        self.slots_t = self._slots[:rows]
        return self

    def unpack(self, x):
        """[rows][width + 1][...] of a tensor of one entry per token ([tokens][...]): a packed round's tokens at their
        rows and columns, zero at the columns it did not pack; a full round's a view. Capture-safe."""
        rows, cols = self._count, self.width + 1
        if not self.packed:
            return x.view(rows, cols, *x.shape[1:])
        out = x.new_zeros((rows * cols, *x.shape[1:]))
        out.index_copy_(0, self._place[:self.total], x)
        return out.view(rows, cols, *x.shape[1:])

    def pack(self, x):
        """[tokens][...] of a [rows][width + 1][...] tensor: a packed round's tokens; a full round's, a view."""
        rows, cols = self._count, self.width + 1
        flat = x.reshape(rows * cols, *x.shape[2:])
        return flat.index_select(0, self._place[:self.total]) if self.packed else flat

    @property
    def rows(self):
        return self._count

    @property
    def tokens(self):
        return self.total

    def row(self, r):
        raise ValueError("a round batch has no host rows: read its device tensors, and a sequence through its round slot")

    def prompt_row(self, r):
        """A round's rows are decode rows (a pending token and its drafts)."""
        return False


class PromptBatch(StepBatch):
    """One sequence's prompt chunk for a captured graph (crit_plugins.prompt_graphs) at fixed device addresses: a
    bucket of `bucket` tokens (one row), the chunk's `count` real tokens first, then padding (token 0), every token at
    position frontier + i (the padding's positions continue the chunk's). valid_t marks the real tokens, count_t /
    last_t / frontier_t hold the count, the last real token's index and the frontier on the device; a plugin's prompt
    form (DEVICE_EXTENSIONS "prompts:<slot>") reads those tensors only, and its padding changes no state. The host
    fields (sequence, frontier, count, and the StepBatch fields of the whole bucket) describe the chunk for the plugins'
    stage_prompt / commit_prompt, outside the graph.

    fill() writes the chunk's host values into pinned staging and moves them in one copy: count_t, last_t, frontier_t
    and tokens_t are views of one device buffer, side by side. derive() then makes positions_t and valid_t from them on
    the device; a captured chunk derives them inside its graph, so a replay needs that one copy only. Every buffer is
    allocated once, for buckets up to tokens_max; a bucket's tensors are the same views at the same addresses on every
    fill.

    history: the batch also carries the last `history` ids of the sequence before the chunk (fill's `before`; before_t,
    BEFORE where the sequence has fewer), in the same buffer ahead of the tokens and crossing in the same copy, for a
    model whose blocks read each token's ids with the ones before it (hashed n-gram rows): windows(count) gives them,
    a view."""

    prompt = True
    HEAD = 3      # count, last, frontier: the device buffer's first words, the history and the tokens after them
    BEFORE = -1   # a history entry before the sequence's first token

    def __init__(self, tokens_max, device, history=0):
        import torch
        if tokens_max < 1 or history < 0:
            raise ValueError("a prompt batch holds one token or more, and a history of zero ids or more")
        self.torch = torch
        long = dict(dtype=torch.int64, device=device)
        super().__init__([None], [0, 0], range(0), device)
        self.tokens_max, self.bucket, self.history = tokens_max, 0, int(history)
        self.sequence, self.frontier, self.count = None, 0, 0
        self._first = self.HEAD + self.history   # the first token's word
        self._packed = torch.zeros(self._first + tokens_max, **long)
        pinned = torch.device(device).type == "cuda"
        self._staging = torch.zeros(self._first + tokens_max, dtype=torch.int64, pin_memory=pinned)
        self._host = self._staging.numpy()
        self._copied = torch.cuda.Event() if pinned else None   # the last copy out of the staging
        self.count_t, self.last_t, self.frontier_t = self._packed[0:1], self._packed[1:2], self._packed[2:3]
        self.before_t = self._packed[self.HEAD:self._first]
        if self.history:
            self.before_t.fill_(self.BEFORE)
            self._host[self.HEAD:self._first] = self.BEFORE
        self._positions, self._valid = torch.zeros(tokens_max, **long), torch.zeros(tokens_max, dtype=torch.bool,
                                                                                    device=device)
        self._rows, self._index = torch.zeros(tokens_max, **long), torch.arange(tokens_max, **long)
        self._views = {}
        self.tokens_t = self.valid_t = self._columns = None

    def _use(self, bucket):
        views = self._views.get(bucket)
        if views is None:
            views = self._views[bucket] = (
                self._packed[self._first:self._first + bucket], self._positions[:bucket], self._valid[:bucket],
                self._rows[:bucket], self.torch.tensor([0, bucket], dtype=self.torch.int32, device=self.device),
                self._index[:bucket], [0, bucket])
        (self.tokens_t, self.positions_t, self.valid_t, self.rows_t, self.starts_t, self._columns,
         self.starts) = views
        self.bucket = bucket

    def fill(self, bucket, sequence, frontier, tokens, derive=True, before=()):
        """The chunk `tokens` (host ints; empty: padding only, as a capture's runs have it) of `sequence` from position
        `frontier`, padded to `bucket` tokens: one copy from pinned staging (it waits for the previous copy out of it
        to finish first), then derive() unless `derive` is false (a captured chunk derives inside its graph). before:
        the sequence's ids ahead of the chunk (host ints, oldest first; the last `history` of them are kept). Outside
        the graph."""
        count = len(tokens)
        if not 1 <= bucket <= self.tokens_max or count > bucket or frontier < 0:
            raise ValueError(f"a chunk of {count} tokens in a bucket of {bucket} (at most {self.tokens_max})")
        if bucket != self.bucket:
            self._use(bucket)
        self.shared.clear()
        self.sequence, self.frontier, self.count = sequence, frontier, count
        self.sequences[0] = sequence
        self.positions = range(frontier, frontier + bucket)
        if self._copied is not None:
            self._copied.synchronize()
        host, head, first = self._host, self.HEAD, self._first
        host[0], host[1], host[2] = count, max(count - 1, 0), frontier
        if self.history:
            kept = list(before[max(0, len(before) - self.history):])
            host[head:first - len(kept)] = self.BEFORE
            host[first - len(kept):first] = kept
        host[first:first + count] = tokens
        host[first + count:first + bucket] = 0
        self._packed[:first + bucket].copy_(self._staging[:first + bucket], non_blocking=True)
        if self._copied is not None:
            self._copied.record()
        if derive:
            self.derive()
        return self

    def derive(self):
        """positions_t (frontier + i) and valid_t (i < count) from frontier_t and count_t, on the device; capture-safe.
        A chunk's pass starts here: what a stage_prompt() before it shared was made from the last chunk's."""
        self.shared.clear()
        self.torch.add(self._columns, self.frontier_t, out=self.positions_t)
        self.torch.lt(self._columns, self.count_t, out=self.valid_t)

    def windows(self, count):
        """[bucket][count] int64: each token's id with the count - 1 ids before it in its sequence (its own last,
        BEFORE ahead of the sequence's first token), count at most history + 1. A view of the batch's buffer: no
        device work, so a captured chunk reads it as any other tensor of the batch. The padding's windows hold the
        padding's ids (0) after the chunk's last ones."""
        if not 1 <= count <= self.history + 1:
            raise ValueError(f"windows of 1 to {self.history + 1} ids (the batch's history is {self.history})")
        first = self._first - (count - 1)
        return self._packed[first:self._first + self.bucket].unfold(0, count, 1)

    def row(self, r):
        if r != 0:
            raise IndexError("a prompt batch has one row")
        return self.sequence, 0, self.bucket, self.frontier

    def prompt_row(self, r):
        """A prompt batch's one row is a prompt chunk, at every count."""
        return True


class SpanBatch(PromptBatch):
    """One sequence's span of `length` tokens (StepBatch.span) for a captured graph at fixed device addresses: a
    PromptBatch whose tokens are all real and all see each other, from position frontier_t on. place() names the
    sequence and the span's first position; the pools' stage_prompt then gives the attention the pages before the span
    and takes none for it (count is 0: nothing of a span enters the KV). tokens_t holds no ids: a model's tokens are its
    own, often known on the device alone."""

    def __init__(self, length, device):
        super().__init__(length, device)
        self.span, self.length = True, length
        self.count_t = self.torch.full((1,), length, dtype=self.torch.int64, device=device)
        self.last_t = self.count_t - 1
        self.place(None, 0)

    def place(self, sequence, frontier):
        """The span of `sequence` (None: no sequence, as a capture's runs have it) from position `frontier`, outside the
        graph; the pass derives its positions (derive()) inside it."""
        return self.fill(self.length, sequence, frontier, (), derive=False)


def row_groups(batch, decode_rows=None):
    """[(first, end, prompt)]: the tokens of a StepBatch, RoundBatch or PromptBatch a step's matrices multiply apart, by
    each row's phase (StepBatch.prompt_row), never its length: a prompt chunk alone with prompt=True (a one-token chunk
    too), decode tokens (decode rows, verify windows of any width, a round's columns) in runs with prompt=False. A run
    is as long as the step has decode tokens beside each other, which crit_plugins.row_groups.RowGroups cuts into calls
    for each matrix; with decode_rows (invariant_rows(projections)), of at most that many rows, the calls themselves
    for every matrix. Each row then has the bits it has alone, in a step as in a round (docs/PLUGINS.md, a row's
    phase)."""
    if getattr(batch, "prompt", False):   # a captured prompt chunk: one chunk, its bucket's rows
        return [(0, batch.tokens_t.shape[0], True)]
    decode_rows = decode_rows or batch.tokens
    if batch.round:
        return [(first, min(first + decode_rows, batch.tokens), False) for first in range(0, batch.tokens, decode_rows)]
    groups, run = [], None
    for r in range(batch.rows):
        first, end = batch.starts[r], batch.starts[r + 1]
        if batch.prompt_row(r):
            groups.append((first, end, True))
            run = None
            continue
        for token in range(first, end):
            if run is not None and run[1] == token and run[1] - run[0] < decode_rows:
                run = groups[-1] = (run[0], token + 1, False)
            else:
                run = (token, token + 1, False)
                groups.append(run)
    return groups


class Allowed:
    """The tokens a constrained request's row may take next (structured output, forced calls): Core's matcher of the
    request's constraint computes them before each step (crit_core.native), the row carries them as StepRow.allowed,
    and the model plugin hands them to the sampler as the row's params["allowed"], which masks every other token
    before its rules. Core checks each token a constrained row produces against them. `words` is a bitmask, bit t % 32
    of word t // 32 for token t (crit::core::TokenMatcher::allowed_bits), over `vocabulary` tokens. It reads as the
    sorted ids it allows (iteration, len, `in`), the host form's allowed set, and as a device mask (mask)."""

    __slots__ = ("words", "vocabulary", "_ids")

    def __init__(self, words, vocabulary):
        self.words = words if isinstance(words, array.array) and words.typecode == "I" else array.array("I", words)
        self.vocabulary = int(vocabulary)
        if len(self.words) != (self.vocabulary + 31) // 32:
            raise ValueError(f"an allowed set over {self.vocabulary} tokens is {(self.vocabulary + 31) // 32} words")
        self._ids = None

    @classmethod
    def of(cls, tokens, vocabulary):
        """The allowed set of exactly `tokens`."""
        words = array.array("I", bytes(4 * ((int(vocabulary) + 31) // 32)))
        for token in tokens:
            if not 0 <= token < vocabulary:
                raise ValueError(f"token {token} is outside the vocabulary of {vocabulary}")
            words[token // 32] |= 1 << (token % 32)
        return cls(words, vocabulary)

    def ids(self):
        """The allowed token ids, ascending."""
        if self._ids is None:
            found = []
            for w, word in enumerate(self.words):
                while word:
                    low = word & -word
                    found.append(32 * w + low.bit_length() - 1)
                    word ^= low
            self._ids = found
        return self._ids

    def __iter__(self):
        return iter(self.ids())

    def __len__(self):
        return len(self.ids())

    def __bool__(self):
        return any(self.words)

    def __contains__(self, token):
        return 0 <= token < self.vocabulary and bool(self.words[token // 32] >> (token % 32) & 1)

    def mask(self, device, width=None):
        """A bool tensor of `width` entries (the vocabulary by default) on `device`, True for the tokens allowed; the
        columns past the vocabulary are never allowed."""
        import torch
        width = self.vocabulary if width is None else int(width)
        if width < self.vocabulary and any(t >= width for t in self.ids()):
            raise ValueError(f"the allowed set has tokens past the {width} columns of the logits")
        words = torch.frombuffer(bytearray(self.words.tobytes()), dtype=torch.int32).to(device)
        bits = torch.arange(32, dtype=torch.int32, device=words.device)
        found = ((words.unsqueeze(1) >> bits) & 1).flatten().bool()
        if found.numel() >= width:
            return found[:width]
        return torch.cat([found, torch.zeros(width - found.numel(), dtype=torch.bool, device=found.device)])

    def __repr__(self):
        return f"Allowed({len(self)} of {self.vocabulary})"
