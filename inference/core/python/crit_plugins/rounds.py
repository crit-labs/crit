"""Captured decode rounds across plugins: Core's round driver, which a model plugin runs its decode and verify rows
through so that Core launches them natively, with no Python between rounds (crit_core.native.NativeRounds).

A round decodes `rows` rows (round slots 0 .. rows - 1, the decoding sequences packed at the front) at `width` drafts:
each row's pending token and its drafts are verified in width + 1 columns at positions frontier .. frontier + width, the
drafts the target agrees with are kept with the correction or bonus token after them, each row's state keeps what it
emitted, and one block of results reaches pinned host memory. Every tensor a round touches is allocated once, so a
round of (rows, width, mode) is one CUDA graph, captured at load.

Two drivers share that round:

- SpeculativeRounds runs it over three hooks an engine supplies (draft, verify, commit), for code that composes its own
  round (device-speculative-round's python_round adds rejection sampling and copied drafts for it).
- Rounds composes the library's device forms into it, each named by the fact its plugin provides
  (crit_plugins.device.DEVICE_EXTENSIONS):

    start    start_round(view) on every part that has it (below)
    draft    drafter.draft(view, head, sampler)                    draft:device (every width, 0 included: catch-up)
    verify   model.verify(view, batch) -> logits [rows][width + 1][vocabulary] FP32 over a RoundBatch
    predict  sampler.predictions_device(view, logits, draft_laws)  rounds:sampler (greedy argmax or rejection)
    accept   verifier.accept_device(view)                          verify:device; else the chain accept below
             (writes n_emitted, n_matched, emitted, and a tree's view.tree_path)
    score    in the log-probability form (Forms, below), each emitted token's in emitted order:
             sampler.logprobs_device(view, logits, tokens) over the logits rows that predicted them (a tree's gathered
             by view.tree_path), else the driver's own
    advance  the driver's own state from view.n_emitted and view.emitted (pending, frontier, allowance, out_count,
             catch-up)
    commit   model.commit_round(view), each pool's commit_round(view), drafter.commit_round(view),
             head.commit_round(view)
    count    count_round(view) on every part that has it: each adds its per-row counts into view.counters
    pack     the result block, rows of [n_emitted, n_matched, frontier, tokens (widest + 1), accepted, the engine's
             counters], to pinned host memory

A round's parts are the model, the sampler, the drafter, the head, the verifier, every pool, the plugins of the slots
the round uses (with parts: an experts plugin that caches) and the extra parts the model registers (extra_parts: a
device expert cache it made itself). Core's native rounds run no Python between rounds, so whatever
bookkeeping a part does each round runs inside the captured round, in its two optional capture-safe hooks:
start_round(view) at the round's start (before the draft) and count_round(view) after the commits (before the pack).

Rounds refuses to capture (RoundsRefused, naming the plugin) when a plugin a round calls lacks its fact: every slot the
model's verify calls (uses, by default every computing slot of the selection) provides rounds:<slot>, the sampler
rounds:sampler, the drafter draft:device; or when such a plugin, configured as it is, says it cannot run inside a
captured round (its optional round_problems(): an expert cache over a file tier, a table read through Python). The
model then decodes through step(), which is slower but just as correct.

Pools follow the round slots (bind, unbind, move, seed) and keep each row's accepted prefix (commit_round, idempotent
from the round's start, which start_round(view) may snapshot: a truncation commits a second time, over a view that
carries what the round's plugins set on its own, a tree's view.tree_path among them). A row a step
does not schedule sits the round out (view.hold): it emits nothing, and every commit_round keeps a row with
n_emitted == 0 as it was. A model computes inputs that depend on the tokens before each column (hashed n-gram ids)
inside verify from a TokenRing among its pools.

Widths: a driver captures rounds at several widths (widths=, each in 0 .. widest) and a width policy (width_policy=)
chooses each round's width from the rounds before it, inside the captured round: it writes the next round's width per
row count into the driver's width table, which each round's pack copies to host memory with its block, so Core's
native rounds read it before the next launch (crit_core.native.NativeRounds' widths) and a model's own launches ask
width(rows). FixedWidth (the default) never changes it; StepWidth steps one captured width up after a round that kept
every draft and one down after a round that kept fewer; RateWidth picks the width with the most tokens per unit of
round time from each draft depth's acceptance rate and the rounds' measured times (calibrate()); LoadWidth makes that
choice from each row's own acceptance, with round costs per context bucket corrected online from the rounds' device
times (RoundClock), and gives each row a width of its own (row_widths()). The width changes
which drafts are verified, never what a row emits: greedy rounds emit the target's own greedy tokens at any width, and
a sampled round's rejection sampling keeps the target's law at any width chosen from the rounds before it (each
position's draws are keyed by the position, and no draw a choice read is read again).

A row may have a width of its own (bind's and start_row's width): the chain accept keeps at most that many of its
drafts, so rows of several widths ride one round at the round's width, and a row at width 0, a request that does not
draft, emits one token a round, the target's own (a greedy row's is plain greedy decoding's). Only the drafts a row's
width keeps are offered in the acceptance counts, and the width policy judges a row only at widths it keeps. The next
round of a row count runs at the policy's width narrowed to the narrowest captured width that holds the widest own width
among its decoding rows, so rounds of requests that do not draft run the width-0 capture where one is captured (a row
bound later raises its row count's width before its first round).

Rows of a greedy or sampled round may follow a continuation of their own (start_row's follow, with a driver sized for
continuations): "replay" (the continuation is the row's prediction: its drafts are accepted while they equal it, a
request replaying a fixed output, as Eval's replay) or "forced" (the continuation is its drafts too, so the round keeps
width + 1 of its tokens: scoring a fixed text). Such a row rides the same captured graph as the others; a forced row's
acceptance is by construction, so it counts in neither the acceptance by depth nor the width policy.

Modes: "greedy" and "sampled" (the sampler predicts), "replay" (a fixed continuation is the prediction: Eval's replay,
which accepts a draft while it equals the continuation) and "forced" (the continuation is the draft too: scoring a fixed
text width + 1 positions per target pass).

Forms: a driver built with log-probabilities (logprobs=) or continuations (continuation=) captures each (rows, width,
mode) round twice, sharing one graph memory pool: the log-probability form scores every emitted token (the score step
above, into view.logprobs and the alternatives) and runs the rows that follow a continuation of their own; the plain form
does neither (its view's logprobs, top_ids and top_logprobs are None) and costs less. A round runs its log-probability
form when one of its rows (held rows aside) asks for log-probabilities (start_row's or bind's logprobs) or follows a
continuation, else its plain form; Core's native rounds choose the same way from their requests (a request asking for
log-probabilities, a replay). Both forms emit the same tokens for the same rows, and the telemetry counts the rounds of
each form; the device memory both captures take is measured (captured_bytes, by form in captured_bytes_by_form).

Packed rounds (ragged verify; packed=, off by default, rectangular rounds unchanged): a rectangular round verifies
width + 1 columns of every row, a row that keeps fewer drafts (its own width, a request that does not draft, a held
or finished row) included. A packed round of (rows, width) verifies `total` tokens instead, a bucket captured as a
graph of its own: each row its first counts[r] columns, one for a held or finished row and 1 + min(width, its draft
width) for a decoding one, the bucket's rest given to rows' further columns in slot order (computed and cut, as a
rectangular round computes and cuts a narrower row's). Only the model's verify is packed: the round computes the
counts and its RoundBatch's packed tables (fill_packed: each token's round slot, column and position) once, the
model computes those tokens and returns its logits as [rows][width + 1] (RoundBatch.unpack), the driver marks the
predictions of the columns it did not verify cut (-1), and the draft, sampler, accept, score, advance and commit steps
run on their rectangular views as before, each row keeping at most min(its draft width, counts - 1) drafts
(view.limit). A row's tokens therefore do not depend on the packing: each verified column is the rectangular
round's (crit's arithmetic keeps a column's bits whatever shares its pass), greedy and sampled (draws keyed by
position) alike. A bucket that holds fewer columns than the rows draft cuts drafts, which narrows a width and changes
no text. Each round's pack chooses the next round's bucket per row count and width (the cheapest captured round that
holds what its rows draft: use_buckets' tables), which Core's native rounds read with the widths (host_buckets) and
a model's own launches read through _total. pack_rounds() chooses the buckets from the measured round times and the
device memory the captures take; the load width policy prices a packed round by its packed rows and gives each row a
draft width of its own (LoadWidth, row_limits). The verify's slots provide packed:<slot> (packed_problems; a plugin
configured so that it cannot says why in round_problems(packed=True)), as does the model through its own
round_problems(packed=True); else, and for a verifier that accepts on the device (trees keep their own packing), the
driver runs rectangular rounds and names why (packed_refused, the facts' rounds.packed).
"""
import gc
import inspect
import os
import sys
import threading
import time
import warnings

from .device import RoundBatch
from .contracts import policy_slot
from .manifest import PluginError
from .memory import of as memory_of

MODES = ("greedy", "sampled", "replay", "forced")
FOLLOW = {None: 0, "replay": 1, "forced": 2}   # a row's own continuation inside a greedy or sampled round
WARM_SECONDS = 0.5                             # rounds replayed before calibrate() times any (times_in_turn)
FORMS = ("plain", "logprobs")                  # a round's forms, by its key's fourth entry (False, True)
PACKED = ("rounds", "columns", "full_columns")  # the packed rounds' telemetry: rounds, columns verified, rectangular's
# Each row of the result block: tokens emitted, drafts matched, the frontier after the round, then the emitted tokens
# (widest + 1 entries, -1 past the count), then the drafts it accepted and the engine's own counters of the round
# (counters=, named in the model's info as round_counters: crit_core.native.NativeRounds sums them into each request's
# facts under those names).
HEAD = ("n_emitted", "n_matched", "frontier")

_CAPTURE_STREAMS = {}   # device -> the one stream every round driver of the process captures on
_WORKSPACE_POOLS = {}   # device -> the memory pool the capture stream's cuBLAS workspaces are made in, for the process


def capture_stream(device):
    """The stream round drivers capture their rounds on, one per device for the process: a stream's first matrix
    multiply gives it cuBLAS workspaces of its own, which a new stream per capture would hold once per captured round."""
    import torch
    device = torch.device(device)
    if device not in _CAPTURE_STREAMS:
        _CAPTURE_STREAMS[device] = torch.cuda.Stream(device)
    return _CAPTURE_STREAMS[device]


FULL_COLLECTION_S = 30.0   # collect_before_capture: a full collection at most this often


def captures():
    """When Rounds.native_rounds captures the graphs Core launches: "load" (default), before the engine opens, or
    "background" (CRIT_CAPTURES; crit serve's default), after it opened: the rounds are held meanwhile and every
    decode step runs through the model's step(), its rounds eager, one capture at a time between the engine's
    callbacks, and Core runs native rounds once all are captured. The engine is ready sooner by the captures' time
    (40 rounds of a 35B MoE engine: about 10 s) and decodes slower until they are done."""
    found = os.environ.get("CRIT_CAPTURES", "load")
    if found not in ("load", "background"):
        raise PluginError(f"CRIT_CAPTURES is load or background, not {found!r}")
    return found
_FULL_COLLECTED = [None]


def warm_ups(captured):
    """The eager runs before a capture: two before a driver's first (what runs once at a first call, a kernel's
    compile or a library's handle, then the caching allocator's blocks for every intermediate settled), one after
    (each capture's own shapes once: a round's forms and row counts, a prompt bucket). A second run of each cost an
    engine's load seconds (a MoE engine: about 5 s of its rounds' captures) and gave the capture nothing the first
    did not."""
    return 1 if captured else 2


def collect_before_capture():
    """The garbage collection before a capture (gc is off inside it: a collection there frees what dead cycles held,
    pinned host memory among it, which breaks the next capture's flush of torch's host cache): a full collection
    where none ran within FULL_COLLECTION_S, else the young generations only. A full one walks every object of the
    process, about 150 ms beside an engine's load; a load captures dozens of graphs one after another, whose own
    garbage (their warm-ups') is young. A dead cycle in the old generation, left between two captures, is collected
    after them, never inside one."""
    now = time.monotonic()
    if _FULL_COLLECTED[0] is None or now - _FULL_COLLECTED[0] > FULL_COLLECTION_S:
        gc.collect()
        _FULL_COLLECTED[0] = time.monotonic()
    else:
        gc.collect(1)


def capture_workspaces(stream):
    """Give `stream` (the capture stream) fresh cuBLAS workspaces for the calling thread, made in a memory pool kept for
    them for the process: called just before each capture on it (a round's, a prompt chunk's), after its warm-ups.

    A captured graph keeps the address of the cuBLAS workspace its matrix products ran with (torch keeps one per handle,
    a thread's, and stream, and its cuBLASLt products use it too), and torch frees every workspace of a stream when a
    graph captured on that stream is destroyed (CUDAGraph.reset). Every capture shares the capture stream, so one
    engine's graphs going (an engine closed in a process that keeps another) freed the workspace the other engine's
    graphs still write: its memory went to other tensors, or back to the driver, and the next replay wrote there. Made
    in this pool, a workspace a reset frees goes back to the pool, where nothing is made but the next capture's
    workspaces (the same block again), so no graph's workspace is ever another tensor's memory, whichever graph goes
    first. The stream's workspaces are dropped first the way a reset drops them, by resetting an empty capture on it:
    torch's own clear (torch._C._cuda_clearCublasWorkspaces) frees every stream's, which graphs captured elsewhere may
    hold."""
    import torch
    device = stream.device
    pool = _WORKSPACE_POOLS.get(device)
    if pool is None:
        pool = _WORKSPACE_POOLS[device] = torch.cuda.MemPool()
        memory_of(device).pool("captures", "matrix workspaces", pool.id, process=True)
    empty = torch.cuda.CUDAGraph()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # torch warns that the capture is empty
        with torch.cuda.stream(stream):
            empty.capture_begin(capture_error_mode="thread_local")
            empty.capture_end()
    empty.reset()
    operand, product = torch.zeros(2, 2, device=device), torch.empty(2, 2, device=device)
    with torch.cuda.use_mem_pool(pool, device), torch.cuda.stream(stream):
        torch.mm(operand, operand, out=product)   # allocates nothing but the workspace
    return pool


# The slots a round driver holds in a role of its own (their plugins, or the pools they made, are its parts already).
# The slots whose plugins the round driver holds in roles of its own; beside them, every slot whose device form
# returns a pool a round fact lives on (a recurrence's state pool: pool_slots).
ROLE_SLOTS = ("model", "sampler", "drafter", "verifier", "kv_cache")


def pool_slots(parts):
    """The slots of the engine's contracts whose device form returns a pool (crit_plugins.contracts)."""
    registry = getattr(parts, "_registry", None)
    if registry is None:
        return set()
    from .contracts import Contracts
    return Contracts.of(registry).pool_slots()


# A round counter the driver fills itself when the model names it among its round_counters: each row's verify columns
# whose logits were not finite. Core fails the request (crit_core.native.StepEngine.generate).
NONFINITE = "nonfinite"


class RoundsRefused(PluginError):
    """A selection whose plugins cannot run inside a captured round: the model decodes through step()."""


def round_fact(slot):
    """The fact a slot's plugin provides when its device form runs inside a captured round."""
    return {"drafter": "draft:device", "verifier": "verify:device"}.get(slot, "rounds:" + slot)


def round_problems(parts, uses=None, drafts=True, packed=False):
    """Why a round over the plugins of `parts` (a factory's parts, crit_plugins.assemble) cannot be captured, or []:
    each slot of `uses` (the slots the model's verify calls; by default every filled computing slot) provides
    rounds:<slot>, the sampler rounds:sampler, and when the round drafts the drafter draft:device; and each of those
    plugins that has round_problems() (no arguments: the reasons its configuration keeps it out of a captured round, []
    when none) gives none. A tree drafter needs its verifier's accept_device (verify:device) and the attention
    plugin's ancestor masks (attention:tree); a chain needs neither, Core's chain accept stands in. packed: also why
    the verify cannot run packed rows (packed_problems)."""
    uses = _verify_slots(parts, uses)
    wanted = list(dict.fromkeys(list(uses) + ["sampler"] + (["drafter"] if drafts and parts.plugin("drafter") else [])))
    problems = []
    for slot in wanted:
        plugin = parts.plugin(slot)
        if plugin is None:
            problems.append(f"no plugin fills {slot}, which the round calls")
        elif round_fact(slot) not in parts.facts(slot):
            problems.append(f"{plugin} in {slot} does not provide {round_fact(slot)}: its device form is not known to "
                            "run inside a captured round")
        else:
            problems += [f"{plugin} in {slot} cannot run inside a captured round as configured: {reason}"
                         for reason in _own_problems(parts, slot, plugin)]
    if drafts and parts.plugin("drafter") and "draft:tree" in parts.facts("drafter") \
            and "verify:device" not in parts.facts("verifier"):
        problems.append(f"{parts.plugin('drafter')} drafts trees, and {parts.plugin('verifier') or 'no verifier'} "
                        "provides no verify:device to accept them on the device")
    if drafts and parts.plugin("drafter") and "draft:tree" in parts.facts("drafter") \
            and "attention:tree" not in parts.facts("attention"):
        problems.append(f"{parts.plugin('drafter')} drafts trees, and {parts.plugin('attention') or 'no attention'} "
                        "provides no attention:tree to verify them under ancestor masks")
    if packed:
        problems += packed_problems(parts, uses)
    return problems


def _verify_slots(parts, uses):
    """The slots the model's verify calls: `uses`, by default every filled computing slot."""
    if uses is not None:
        return list(uses)
    return [slot for slot in parts.slots() if parts.plugin(slot) and slot != "model" and not policy_slot(parts, slot)]


def packed_fact(slot):
    """The fact a slot's plugin provides when its device form verifies a packed round's rows (one per slot, as
    rounds:<slot>: an engine has each fact once)."""
    return "packed:" + slot


def packed_problems(parts, uses=None):
    """Why the model's verify cannot run a packed round's rows (the module's docstring, Packed rounds), or []: each
    slot of `uses` (as round_problems') whose plugin provides no packed:<slot> (its device form is not known to read
    rows of their own column counts), or says why not as configured through round_problems(packed=True)."""
    problems = []
    for slot in _verify_slots(parts, uses):
        plugin = parts.plugin(slot)
        if plugin is None or slot in ("sampler", "drafter", "verifier"):
            continue   # round_problems names a missing one; these run on the round's rectangular views
        if packed_fact(slot) not in parts.facts(slot):
            problems.append(f"{plugin} in {slot} does not provide {packed_fact(slot)}: its device form is not known to "
                            "verify packed rows")
        else:
            problems += [f"{plugin} in {slot} cannot verify packed rows as configured: {reason}"
                         for reason in _own_problems(parts, slot, plugin, packed=True)]
    return problems


def _own_problems(parts, slot, plugin, packed=False):
    """The reasons the plugin filling `slot` gives (its optional round_problems(); packed: round_problems(packed=True)
    where it takes the keyword, the reasons it cannot verify packed rows), asked of the plugin itself, past the
    loader's counting proxy."""
    from .observe import unwrap
    found = parts.get(slot) if callable(getattr(parts, "get", None)) else None
    ask = _method(unwrap(found) if found is not None else None, "round_problems")
    if ask is None:
        return []
    if packed:
        return _reasons(ask(packed=True), plugin) if _takes(ask, "packed") else []
    return _reasons(ask(), plugin)


def _reasons(reasons, plugin):
    if not isinstance(reasons, (list, tuple)) or not all(isinstance(r, str) and r for r in reasons):
        raise PluginError(f"{plugin}'s round_problems() returns a list of reasons, not {reasons!r}")
    return list(reasons)


def _takes(function, keyword):
    """Whether a callable takes the keyword argument `keyword`, read past the loader's counting proxy."""
    from .observe import unwrap
    try:
        parameters = inspect.signature(unwrap(function)).parameters
    except (TypeError, ValueError):
        return False
    return keyword in parameters or any(p.kind == p.VAR_KEYWORD for p in parameters.values())


def _arguments(function):
    """How many positional arguments a callable takes (None: any number), read past the loader's counting proxy."""
    from .observe import unwrap
    try:
        parameters = inspect.signature(unwrap(function)).parameters.values()
    except (TypeError, ValueError):
        return None
    if any(p.kind == p.VAR_POSITIONAL for p in parameters):
        return None
    return len([p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])


def _method(part, name):
    found = getattr(part, name, None) if part is not None else None
    return found if callable(found) else None


class RoundView:
    """One round's tensors, the driver's buffers cut to its rows and width, which the hooks and plugins read and
    write. `batch` (Rounds: the round's RoundBatch) is set before verify. A plain-form round's view (logprobs False:
    the module's docstring, Forms) has no log-probability buffers: logprobs, top_ids and top_logprobs are None."""

    def __init__(self, rounds, rows, width, mode, logprobs=True):
        self.rows, self.width, self.mode = rows, width, mode
        self.pending = rounds.pending[:rows]                # each row's input at column 0, its last emitted token
        self.frontier = rounds.frontier[:rows]              # the position of column 0
        self.allowance = rounds.allowance[:rows]            # output tokens the row may still emit (0: inactive)
        self.out_count = rounds.out_count[:rows]            # output tokens so far: column c predicts output out_count + c
        self.drafts = rounds.drafts[:rows]                  # [rows, widest]: the drafter writes [:, :width]
        laws = rounds.draft_laws                            # sampled rounds: the law each draft was drawn from
        self.draft_laws = laws[:rows] if getattr(laws, "dim", None) else laws
        self.predictions = rounds.predictions[:rows]        # [rows, widest + 1]: written [:, :width + 1]
        scored = logprobs and rounds.logprobs is not None
        self.logprobs = rounds.logprobs[:rows] if scored else None
        self.top_ids = rounds.top_ids[:rows] if scored and rounds.top_ids is not None else None   # [rows, cols, k]
        self.top_logprobs = rounds.top_logprobs[:rows] if scored and rounds.top_logprobs is not None else None
        self.catch_up_tokens = rounds.catch_up[:rows]       # [rows, widest + 1]: the previous round's tokens, 0 past
        self.catch_up_count = rounds.catch_up_count[:rows]  # how many of them it emitted
        self.n_emitted = rounds.n_emitted[:rows]            # this round's count, set by the accept
        self.n_matched = rounds.n_matched[:rows]            # drafts accepted, set by the accept
        self.emitted = rounds.emitted[:rows]                # this round's tokens, -1 past n_emitted, set by the accept
        self.stops = rounds.stops[:rows]                    # each row's stop token ids, -1 padded
        self.hold = rounds.hold[:rows]                      # 1: the row sits this round out (emits nothing)
        self.follow = rounds.follow[:rows]                  # FOLLOW: 1 the row's text is its prediction, 2 its drafts too
        self.counters = rounds.counters[:rows]              # [rows, counters]: zero at the round's start
        self.counter_names = rounds.counter_names
        self.slots = rounds.slot_index[:rows]               # == arange(rows): each row's round slot
        self.limit = rounds.row_width[:rows]                # the most drafts each row keeps this round
        self.counts = self.total = None                     # a packed round's columns per row and in all
        self.batch = None
        self.tree_path = None   # a tree verifier's accepted nodes ([rows, width + 1]): emitted j is node path[j]'s

    def counter(self, name):
        """The [rows] column of view.counters that counts `name` (one of the engine's round counters), to add into."""
        if name not in self.counter_names:
            raise PluginError(f"the round has no counter {name!r} (its counters: "
                              f"{', '.join(self.counter_names) or 'none'}): a part that adds to one in count_round "
                              "names it in its round_counters, or the model plugin gives the driver counters=")
        return self.counters[:, self.counter_names.index(name)]

    def columns(self):
        """The verify columns' input tokens: the pending token, then the drafts ([rows, width + 1]). A cut draft
        (-1, which no prediction matches) is token 0 here: every column holds an id a table has a row for."""
        import torch
        return torch.cat([self.pending[:, None], self.drafts[:, :self.width].clamp(min=0)], dim=1)


class FixedWidth:
    """Every round at the width it is launched at: Core's native rounds at the widths native_rounds() was given, a
    model's own launches at its own width (width(rows) gives `width`, by default the widest of the driver's widths).
    The default width policy."""
    name, adaptive = "fixed", False

    def __init__(self, width=None):
        self.width = width

    def start(self, widths):
        if self.width is not None and self.width not in widths:
            raise ValueError(f"the fixed width {self.width} is none of the round widths {list(widths)}")
        return widths[-1] if self.width is None else int(self.width)

    def reserve(self, rounds):
        pass

    def state(self):
        return {}

    def observe(self, rounds, view, judged):
        pass


class StepWidth:
    """One captured width up after a round whose judged rows (decoding rows whose allowance held the whole round) kept
    at least `up` of their drafts, one down after a round that kept less than `down` of them, else the same width,
    from the width the round ran at; one width for every row count, `start` (by default the narrowest) at first. The
    defaults (up 1, down 1) step up after a round that kept every draft and down after one that kept fewer; a batch of
    rows judges its drafts together (`down` below `up` leaves a band where the width stays)."""
    name, adaptive = "step", True

    def __init__(self, start=None, up=1.0, down=1.0):
        if not 0.0 <= down <= up <= 1.0:
            raise ValueError("0 <= down <= up <= 1: the kept fractions a round steps down below and up at")
        self.first, self.up, self.down = start, float(up), float(down)

    def start(self, widths):
        if self.first is not None and self.first not in widths:
            raise ValueError(f"the start width {self.first} is none of the round widths {list(widths)}")
        return widths[0] if self.first is None else int(self.first)

    def reserve(self, rounds):
        self.widths = rounds.round_widths
        self.values = rounds.torch.tensor(self.widths, dtype=rounds.torch.int32, device=rounds.device)

    def state(self):
        return {}

    def observe(self, rounds, view, judged):
        torch, width, rows = rounds.torch, view.width, view.rows
        if width not in self.widths:
            return   # a round at a width this policy never chooses: the next width stays as it was
        here = self.widths.index(width)
        count = judged.sum()
        kept = (rounds.n_matched[:rows].clamp(max=width) * judged).sum().double()
        offered = (count * width).double()
        up = kept >= self.up * offered
        down = (kept < self.down * offered) & ~up
        index = (up.long() - down.long() + here).clamp(0, len(self.widths) - 1)
        chosen = self.values.index_select(0, index.view(1))
        table = rounds.width_table
        table.copy_(torch.where((table >= 0) & (count > 0), chosen.expand_as(table), table))


class RateWidth:
    """For each row count, the captured width with the most tokens per unit of round time. Per draft depth d, c_d is
    the rate at which a draft there is accepted when the drafts before it were: decayed counts (`decay` a round) over
    the judged rows of every round (decoding rows whose allowance held the whole round), smoothed toward the depth
    before it with `weight` rows' worth of counts (c_1 toward `prior`). A row then emits 1 + sum over d <= w of
    c_1 ... c_d tokens a round at width w, and a round of r rows at width w costs costs[r - 1][w's index]: the captured
    rounds' measured times (Rounds.calibrate() calls set_costs), else 1 + column_cost * r * (w + 1). Ties go to the
    narrower width; `start` (by default the narrowest) at first. The default decay follows the text closely (a few
    rounds' memory): on a toy whose drafts are good and poor in stretches of 48 positions it beat 0.9 and 0.98, which
    settle on the width best on average."""
    name, adaptive = "rate", True

    def __init__(self, start=None, decay=0.7, weight=4.0, prior=0.5, column_cost=0.05):
        if not 0.0 < decay <= 1.0 or weight <= 0 or not 0.0 <= prior <= 1.0 or column_cost < 0:
            raise ValueError("decay in (0, 1], a positive weight, a prior in [0, 1] and a non-negative column cost")
        self.first, self.decay, self.weight, self.prior, self.column_cost = start, decay, weight, prior, column_cost

    def start(self, widths):
        if self.first is not None and self.first not in widths:
            raise ValueError(f"the start width {self.first} is none of the round widths {list(widths)}")
        return widths[0] if self.first is None else int(self.first)

    def reserve(self, rounds):
        torch = self.torch = rounds.torch
        double = dict(dtype=torch.float64, device=rounds.device)
        self.depths = max(rounds.widest, 1)
        self.reached = torch.zeros(self.depths, **double)
        self.accepted = torch.zeros(self.depths, **double)
        self.prior_rate = torch.full((), self.prior, **double)   # on the device: a capture copies nothing from the host
        self.values = torch.tensor(rounds.round_widths, dtype=torch.int32, device=rounds.device)
        self.index = self.values.long()
        rows = torch.arange(1, rounds.rows + 1, **double)
        self.costs = 1.0 + self.column_cost * rows[:, None] * (self.values.double()[None, :] + 1.0)
        self.depth = torch.arange(1, self.depths + 1, dtype=torch.long, device=rounds.device)

    def set_costs(self, costs):
        """costs [rows][widths]: each captured round's time (any unit; inf where a round of that row count and width
        is never run)."""
        costs = self.costs.new_tensor(costs)
        if tuple(costs.shape) != tuple(self.costs.shape) or not bool((costs > 0).all()):
            raise ValueError(f"a positive cost per row count and width, {list(self.costs.shape)}")
        self.costs.copy_(costs)

    def state(self):
        return {"reached": self.reached, "accepted": self.accepted}

    def rates(self):
        """c_d per depth ([depths] FP64): the smoothed acceptance rates the choice reads."""
        found, before = [], self.prior_rate
        for d in range(self.depths):
            before = (self.accepted[d] + self.weight * before) / (self.reached[d] + self.weight)
            found.append(before)
        return self.torch.stack(found)

    def observe(self, rounds, view, judged):
        torch, width, rows = rounds.torch, view.width, view.rows
        count = judged.sum()
        self.reached.mul_(torch.where(count > 0, self.decay, 1.0))
        self.accepted.mul_(torch.where(count > 0, self.decay, 1.0))
        if width:
            matched = rounds.n_matched[:rows].clamp(max=width)[:, None]
            depth = self.depth[None, :width]
            rows_judged = judged[:, None] > 0
            self.reached[:width] += ((matched >= depth - 1) & rows_judged).sum(0).double()
            self.accepted[:width] += ((matched >= depth) & rows_judged).sum(0).double()
        expected = torch.cat([self.reached.new_ones(1), 1.0 + torch.cumsum(torch.cumprod(self.rates(), 0), 0)])
        score = expected.index_select(0, self.index)[None, :] / self.costs
        chosen = self.values.index_select(0, torch.argmax(score, dim=1))   # the first best: the narrower on a tie
        table = rounds.width_table
        table.copy_(torch.where((table >= 0) & (count > 0), chosen, table))


CONTEXT_BUCKETS = 48   # log2 buckets of a round's deepest position: 2^47 positions and past share the last one


def context_bucket(positions):
    """Each position's context bucket (capture-safe, [n] long): floor(log2(position)), 0 for positions below 2, the
    last bucket past it. A structure of the cost table, not a tuning: a round's attention reads grow with its rows'
    positions, and doubling buckets cover every context an engine opens at with the same few entries."""
    return positions.clamp(min=1).double().log2().floor().long().clamp(0, CONTEXT_BUCKETS - 1)


class LoadWidth(RateWidth):
    """RateWidth's choice, made per stream, per context and per load: for each row count, the captured width with the
    most tokens per unit of round time, where

    - acceptance is counted per row (its slot's decayed counts, smoothed toward the pooled rates of every row with
      `weight` rows' worth), so a row whose drafts keep landing and one whose drafts keep failing weigh as they are,
      and a round of r rows at width w emits the sum over its decoding rows of 1 + sum over d <= min(w, own width) of
      c_r1 ... c_rd;
    - a round's cost is the calibrated (or default) cost of its row count and width times a correction for its
      context bucket (context_bucket of the deepest decoding row's position), learned online from the rounds actually
      run: each round's time on the device (RoundClock, where the device has one) over its table cost, decayed by
      `cost_decay` an observation, shrunk toward the mean of its row count's widths, of its bucket and of every round
      with `cost_weight` observations' worth;
    - each decoding row also gets a width of its own (row_widths()): the captured width with the most tokens per unit
      of round time for that row alone, at the round's row count and context. A rectangular round verifies every row
      at the round's width, so there the policy narrows no row's drafts itself;
    - a packed driver (ragged verify, the module's docstring) prices a round by its packed rows: for the row count of
      the rows that decode next, it offers every row's next draft depth by its chance of landing (c_r1 ... c_rd, a
      row's depths within its own width), adds them likeliest first while tokens per unit of round time rise, a
      round of t columns at width w costing the cheapest captured round of that row count and width that holds t
      (the driver's packed_cost: calibrated times, corrected as above), and gives each row the depths it took as its
      draft width (row_limits(), which the driver drafts and packs by) and the row count the widest of them. Rows that
      do not draft, and rows whose drafts keep failing, then cost one column each.

    Like every width policy it changes which drafts are verified, never what a row emits. Without a device clock (a
    CPU, a backend without one) the costs stay the calibrated ones and the rest holds."""
    name, adaptive, timed = "load", True, True

    def __init__(self, start=None, decay=0.7, weight=4.0, prior=0.5, column_cost=0.05, cost_decay=0.9,
                 cost_weight=1.0):
        super().__init__(start=start, decay=decay, weight=weight, prior=prior, column_cost=column_cost)
        if not 0.0 < cost_decay <= 1.0 or cost_weight <= 0:
            raise ValueError("a cost decay in (0, 1] and a positive cost weight")
        self.cost_decay, self.cost_weight = cost_decay, cost_weight

    def reserve(self, rounds):
        super().reserve(rounds)
        torch = self.torch
        double = dict(dtype=torch.float64, device=rounds.device)
        rows, widths = rounds.rows, len(rounds.round_widths)
        self.row_reached = torch.zeros(rows, self.depths, **double)
        self.row_accepted = torch.zeros(rows, self.depths, **double)
        # Observed round time over table cost, per (context bucket, row count, width): decayed sums and weights.
        self.observed = torch.zeros(CONTEXT_BUCKETS, rows, widths, **double)
        self.observations = torch.zeros(CONTEXT_BUCKETS, rows, widths, **double)
        self.own = torch.full((rows,), self.values[-1].item() if widths else 0, dtype=torch.int32,
                              device=rounds.device)
        self.row_numbers = torch.arange(rows, dtype=torch.long, device=rounds.device)
        self.width_index = {w: i for i, w in enumerate(rounds.round_widths)}

    def state(self):
        return {**super().state(), "row_reached": self.row_reached, "row_accepted": self.row_accepted,
                "observed": self.observed, "observations": self.observations, "own": self.own}

    def start_row(self, slot):
        """A new request in `slot`: its acceptance starts from the pooled rates again, and its width from the widest."""
        self.row_reached[slot].zero_()
        self.row_accepted[slot].zero_()
        self.own[slot] = self.values[-1]

    def row_limits(self):
        """Each slot's own width ([rows] long on the device), which a packed driver drafts and packs each row by."""
        return self.own.long()

    def move(self, source, target):
        for tensor in (self.row_reached, self.row_accepted, self.own):
            tensor[target] = tensor[source]
        self.row_reached[source].zero_()
        self.row_accepted[source].zero_()

    def corrections(self):
        """[buckets][rows][widths] FP64: the learned factor on each table cost (1 where nothing was observed)."""
        k, observed, weights = self.cost_weight, self.observed, self.observations
        overall = (observed.sum() + k) / (weights.sum() + k)
        bucket = (observed.sum((1, 2)) + k * overall) / (weights.sum((1, 2)) + k)
        rows = (observed.sum(2) + k * bucket[:, None]) / (weights.sum(2) + k)
        return (observed + k * rows[:, :, None]) / (weights + k)

    def row_rates(self):
        """c_rd per slot and depth ([rows][depths] FP64): each row's own counts, its first depth smoothed toward the
        pooled rate there and each depth after toward the row's own rate at the depth before."""
        found, before = [], self.rates()[:1].expand(self.row_reached.shape[0])
        for d in range(self.depths):
            before = (self.row_accepted[:, d] + self.weight * before) / (self.row_reached[:, d] + self.weight)
            found.append(before)
        return self.torch.stack(found, dim=1)

    def correct(self, rows, width, bucket, ms, cost=None):
        """One round of `rows` rows at `width` in context bucket `bucket` (tensors or ints) took `ms` (a [1] FP64
        tensor on the device, or a float) on the device: the correction of its table cost (`cost`, a packed round's
        entry of the driver's packed_cost; by default the round's in costs) learns from it (capture-safe with
        tensors)."""
        torch = self.torch
        if width not in self.width_index:
            return
        flat = (torch.as_tensor(bucket, device=self.observed.device).long().view(1) * self.observed.shape[1]
                + (rows - 1)) * self.observed.shape[2] + self.width_index[width]
        ratio = torch.as_tensor(ms, dtype=torch.float64, device=self.observed.device).view(1) \
            / (self.costs[rows - 1, self.width_index[width]] if cost is None else cost)
        seen = ratio > 0
        decay = torch.where(seen, self.cost_decay, 1.0)
        for table, value in ((self.observed, ratio), (self.observations, torch.ones_like(ratio))):
            entries = table.view(-1)
            entries.index_copy_(0, flat, entries.index_select(0, flat) * decay + torch.where(seen, value, 0.0))

    def observe(self, rounds, view, judged):
        torch, width, rows = rounds.torch, view.width, view.rows
        count = judged.sum()
        # The pooled rates, as RateWidth counts them (the rows' prior), then each row's own counts.
        self.reached.mul_(torch.where(count > 0, self.decay, 1.0))
        self.accepted.mul_(torch.where(count > 0, self.decay, 1.0))
        mine = judged[:, None] > 0
        self.row_reached[:rows].mul_(torch.where(mine, self.decay, 1.0))
        self.row_accepted[:rows].mul_(torch.where(mine, self.decay, 1.0))
        if width:
            matched = rounds.n_matched[:rows].clamp(max=width)[:, None]
            depth = self.depth[None, :width]
            reached, accepted = ((matched >= depth - 1) & mine).double(), ((matched >= depth) & mine).double()
            self.reached[:width] += reached.sum(0)
            self.accepted[:width] += accepted.sum(0)
            self.row_reached[:rows, :width] += reached
            self.row_accepted[:rows, :width] += accepted
        # This round's time against its table cost, in the bucket of its deepest decoding row at its start.
        decoded = (rounds.hold[:rows] == 0) & (rounds.start["allowance"][:rows] > 0)
        span = getattr(rounds, "round_ms", None)
        if span is not None:
            deepest = torch.where(decoded, rounds.start["frontier"][:rows], 0).max()
            packed = view.total is not None and getattr(rounds, "packed_cost", None) is not None
            self.correct(rows, width, context_bucket(deepest.view(1)),
                         torch.where(decoded.any(), span, torch.zeros_like(span)),
                         rounds.packed_cost[rows - 1, rounds.round_widths.index(width), view.total] if packed else None)
        # Next rounds: every slot's expected tokens at each captured width (its own width caps what it keeps), summed
        # over the first r decoding rows, over the cost of r rows at that width in their deepest row's bucket.
        decoding = (rounds.allowance > 0) & (rounds.follow < FOLLOW["forced"])
        expected = torch.cat([self.reached.new_ones(rounds.rows, 1),
                              1.0 + torch.cumsum(torch.cumprod(self.row_rates(), 1), 1)], dim=1)
        capped = torch.minimum(self.index[None, :], rounds.row_width[:, None])
        expected = expected.gather(1, capped) * decoding[:, None].double()
        buckets = context_bucket(torch.where(decoding, rounds.frontier, 0).cummax(0).values)
        costs = self.costs * self.corrections()[buckets, self.row_numbers, :]
        chosen = self.values.index_select(0, torch.argmax(torch.cumsum(expected, 0) / costs, dim=1))
        table = rounds.width_table
        table.copy_(torch.where((table >= 0) & (count > 0), chosen, table))
        # Each decoding row's own width at the round's row count (the decoding rows) and its own context bucket.
        n = (decoding.sum() - 1).clamp(min=0)
        own_costs = self.costs.index_select(0, n.view(1)) * \
            self.corrections()[context_bucket(torch.where(decoding, rounds.frontier, 0)), n.expand(rounds.rows), :]
        own = self.values.index_select(0, torch.argmax(expected / own_costs, dim=1))
        self.own.copy_(torch.where(decoding & (count > 0), own, self.own.long()).int())
        if getattr(rounds, "packed", False) and getattr(rounds, "packed_cost", None) is not None:
            self._packed_choice(rounds, decoding, decoded.any())

    def _packed_choice(self, rounds, decoding, ran):
        """A packed driver's next round for the rows that decode next (the class docstring; capture-safe): their
        draft depths likeliest first, the prefix with the most tokens per unit of the packed round's cost, each row's
        depths in it its own width and the widest the row count's width. A round with a forced row keeps the choice
        above (its columns are its text's)."""
        torch = self.torch
        slots, depths, widths = rounds.rows, self.depths, len(rounds.round_widths)
        top = rounds.packed_top
        n = decoding.sum()
        row = (n - 1).clamp(min=0)
        valid = decoding[:, None] & (self.depth[None, :] <= rounds.row_width[:, None])
        gains = torch.where(valid, torch.cumprod(self.row_rates(), 1), -1.0).reshape(-1)
        order = torch.sort(gains, descending=True, stable=True).indices
        gain = gains.index_select(0, order)
        ok = gain >= 0
        zero = gain.new_zeros(1)
        expected = n + torch.cat([zero, torch.cumsum(torch.where(ok, gain, 0.0), 0)])
        depth = torch.cat([order.new_zeros(1), torch.where(ok, order % depths + 1, 0).cummax(0).values])
        usable = torch.cat([ok.new_ones(1), ok])
        values = self.values.long()
        at = torch.searchsorted(values, depth).clamp(max=widths - 1)
        fits = values.index_select(0, at) >= depth
        totals = (n + torch.arange(order.numel() + 1, device=order.device)).clamp(max=top)
        cost = rounds.packed_cost.index_select(0, row.view(1))[0].reshape(-1).index_select(0, at * (top + 1) + totals)
        # Untimed rounds (packed_timed 0): the default cost of a round of that many columns (RateWidth's).
        cost = torch.where(rounds.packed_timed | ~torch.isfinite(cost), cost, 1.0 + self.column_cost * totals.double())
        bucket = context_bucket(torch.where(decoding, rounds.frontier, 0).max().view(1))
        correction = self.corrections().reshape(-1, widths).index_select(0, bucket * slots + row).reshape(widths)
        cost = cost * correction.index_select(0, at)
        score = torch.where(usable & fits & torch.isfinite(cost), expected / cost, -torch.inf)
        best = torch.argmax(score).view(1)
        taken = (torch.arange(order.numel(), device=order.device) < best).long()
        own = torch.zeros(slots, dtype=torch.long, device=order.device).index_add_(0, order // depths, taken)
        forced = ((rounds.allowance > 0) & (rounds.follow >= FOLLOW["forced"])).any()
        go = (n > 0) & ran & ~forced
        self.own.copy_(torch.where(go & decoding, own, self.own.long()).int())
        table = rounds.width_table
        entry = table.index_select(0, row.view(1))
        chosen = self.values.index_select(0, at.index_select(0, best))
        table.index_copy_(0, row.view(1), torch.where(go & (entry >= 0), chosen, entry))

    def row_widths(self):
        """Each slot's own width as last chosen (host ints; reads the device)."""
        return [int(w) for w in self.own.tolist()]


class RoundClock:
    """A timestamp on the device inside a captured round: stamp(0) at the round's start and stamp(1) before the width
    policy reads the round, so `ms` ([1] FP64 on the device) holds the round's draft, verify and accept time after each
    replay, with no host in between. It needs a device with a readable global timer: CUDA's %globaltimer, read by
    Core's one-thread kernel (round_clock.cu, built for the device by crit_plugins.native.extension); available()
    says whether this device has it, and a driver without it gives its policy no times."""

    def __init__(self, device):
        import torch
        self.torch = torch
        self.stamps = torch.zeros(2, dtype=torch.int64, device=device)
        self.ms = torch.zeros(1, dtype=torch.float64, device=device)
        self.module = _clock_module()

    @staticmethod
    def available(device):
        try:
            import torch
            if torch.device(device).type != "cuda" or getattr(torch.version, "hip", None):
                return False   # another backend's timer is its own: no clock here
            return _clock_module() is not None
        except Exception:   # noqa: BLE001 - no CUDA build here: no clock
            return False

    def stamp(self, index):
        self.module.stamp(self.stamps, self.ms, int(index))


_BUILT = {}


# Core's own CUDA extensions: name -> their sources beside this module, the kernels (.cu, the CUDA compiler) apart
# from the torch module (.cpp, the host compiler: torch's extension headers through the CUDA compiler took a minute).
CORE_EXTENSIONS = {"crit_round_clock": ("round_clock.cu", "round_clock_module.cpp"),
                   "crit_round_steps": ("round_steps.cu", "round_steps_module.cpp")}


def _core_extension(name):
    """One of Core's own CUDA extensions (CORE_EXTENSIONS), built once a process, or None where it does not build."""
    if name not in _BUILT:
        from pathlib import Path
        from .native import NativeUnavailable, extension
        here = Path(__file__).resolve().parent
        try:
            _BUILT[name] = extension(name, [here / source for source in CORE_EXTENSIONS[name]])
        except NativeUnavailable:
            _BUILT[name] = None
    return _BUILT[name]


def core_extensions():
    """Core's own CUDA extensions (CORE_EXTENSIONS) for this machine's device, built where they are not yet: {name:
    built here (or found built), else False}. They are Core's, the same for every engine on the machine, so crit core
    build builds them once an install; a load builds the ones it finds missing (build_core_extensions)."""
    return {name: _core_extension(name) is not None for name in CORE_EXTENSIONS}


def build_core_extensions():
    """Builds Core's own CUDA extensions (CORE_EXTENSIONS) on a thread of their own, beside the kernels a first start
    builds (crit_plugins.kernels.prebuild), so the first round does not wait for them; _core_extension then finds
    them built. The thread and its compilers run at the lowest priority (Linux: a thread's own): the round needs
    them once the weights are loaded, and the kernels the weights wait for have the CPU first. Returns the thread."""
    import threading

    def build():
        if hasattr(os, "nice"):
            try:
                os.nice(19)
            except OSError:
                pass
        for name in CORE_EXTENSIONS:
            try:
                _core_extension(name)
            except Exception:  # noqa: BLE001 - the round that asks for it builds it again and says why
                _BUILT.pop(name, None)
    thread = threading.Thread(target=build, name="crit-core-extensions", daemon=True)
    thread.start()
    return thread


def _clock_module():
    """Core's round clock extension (round_clock.cu), or None where it does not build."""
    return _core_extension("crit_round_clock")


ROUND_STEPS = "CRIT_ROUND_STEPS"   # "0": a round's bookkeeping in torch's steps (an ablation's switch)
STEPS_WIDEST = 63                  # the widest round RoundSteps keeps (round_steps.cu's kMaxDepths - 1)


class RoundSteps:
    """A round's bookkeeping in three launches of Core's round_steps.cu, where the torch steps take about a hundred
    small ones: start (the round's start state and its counters zeroed), end (the chain accept where the driver
    accepts, each row's advance, the acceptance counts and the rows the width policy judges) and pack (the readback
    block and each row count's next width). They compute what SpeculativeRounds' torch steps compute (_accept,
    _advance, _count, _judged, _block, _narrow), in integers alone: the same values. A driver runs the torch steps
    where these do not: off CUDA (ROCm included), past STEPS_WIDEST drafts a round, where the extension does not build,
    for a packed driver (ragged verify: its cut, per-row draft widths and next buckets are torch steps), and with
    CRIT_ROUND_STEPS=0 (read at each round, so one process can capture a round each way)."""

    def __init__(self, rounds, module):
        self.rounds, self.module = rounds, module
        self.judged = rounds.torch.zeros(rounds.rows, dtype=rounds.torch.long, device=rounds.device)
        self._start = (tuple(getattr(rounds, name) for name in rounds.start),
                       tuple(rounds.start.values()))

    @staticmethod
    def of(rounds):
        """The driver's round steps where they run (the class docstring), else None."""
        import os
        torch = rounds.torch
        if (os.environ.get(ROUND_STEPS, "1") == "0" or rounds.device.type != "cuda"
                or getattr(torch.version, "hip", None) or rounds.widest > STEPS_WIDEST
                or getattr(rounds, "packed", False)):
            return None
        if rounds._round_steps is None:
            module = _core_extension("crit_round_steps")
            rounds._round_steps = RoundSteps(rounds, module) if module is not None else False
        return rounds._round_steps or None

    def start(self, rows):
        """The round's start state (rounds.start) from the rows' state, their counters zeroed."""
        self.module.start(rows, list(self._start[0]), list(self._start[1]), self.rounds.counters)

    def end(self, view, logprobs, chain):
        """After the verify (and the verifier's own accept unless `chain`): the chain accept if `chain`, each row's
        advance, the round in the acceptance counts and the judged rows, which it returns ([rows] int64)."""
        r = self.rounds
        s = r.start
        self.module.end(view.rows, view.width, int(bool(chain)), int(bool(logprobs)), FOLLOW["forced"],
                        max(r.widest, 1), r.widest,
                        [r.predictions, r.drafts, r.stops, r.row_width, r.hold, r.follow, s["pending"], s["frontier"],
                         s["allowance"], s["out_count"], r.allowance, r.n_emitted, r.n_matched, r.emitted, r.pending,
                         r.frontier, r.out_count, r.catch_up, r.catch_up_count, r.draft_counts, self.judged])
        return self.judged[:view.rows]

    def pack(self, rows):
        """The readback block of the round's rows and every row count's next width (next_widths)."""
        r = self.rounds
        self.module.pack(rows, len(HEAD), r.words_at, len(r.counter_names), r.n_emitted, r.n_matched, r.frontier,
                         r.emitted, r.counters, r.block, r.allowance, r.row_width, r.width_values, r.width_table,
                         r.next_widths)


WIDTH_POLICIES = {"fixed": FixedWidth, "step": StepWidth, "rate": RateWidth, "load": LoadWidth}


UNCAPTURED = 1e30   # a recorded round time where no round of that row count and width is captured (JSON has no inf)


def _recorded(table):
    """A round-time table as a decision records it: inf as UNCAPTURED."""
    return [[UNCAPTURED if v == float("inf") else float(v) for v in row] for row in table]


def _timed(table):
    """A recorded round-time table back as times: UNCAPTURED as inf."""
    return [[float("inf") if float(v) >= UNCAPTURED else float(v) for v in row] for row in table]


def times_in_turn(rounds, span, trials, warm=WARM_SECONDS, clock=time.perf_counter):
    """The time of each of `rounds` (any keys), span(round) timing one: first every round in turn until `warm`
    seconds have passed, untimed, then `trials` passes over all of them in turn, the median per round. A device that
    was idle runs its first work slowly (an RTX 5090 ran a 7.9 ms round in 10.9 ms for its first 0.15 s after a
    pause), and timing one round after the other gave that to the round timed first: the narrowest width read as
    slow as the widest, differently in every load. In turn, what drift is left reaches every round alike."""
    rounds = list(rounds)
    if not rounds:
        return {}
    started = clock()
    while True:
        for key in rounds:
            span(key)
        if clock() - started >= warm:
            break
    found = {key: [] for key in rounds}
    for _ in range(max(1, trials)):
        for key in rounds:
            found[key].append(span(key))
    return {key: sorted(spans)[len(spans) // 2] for key, spans in found.items()}


def fitted_costs(table, widths):
    """A calibration table [rows][widths] (ms, inf where not captured) fitted per row count by least squares as
    a + b x (width + 1), floored at the smallest time measured for that row count: a round's cost grows with its
    columns, and the fit keeps two near-equal widths from swapping with a load's timing noise. A row count with one
    captured width keeps its time."""
    out = []
    for row in table:
        points = [(w + 1, t) for w, t in zip(widths, row) if t != float("inf")]
        if len(points) < 2:
            out.append(list(row))
            continue
        n = len(points)
        mx, my = sum(x for x, _ in points) / n, sum(y for _, y in points) / n
        sxx = sum((x - mx) ** 2 for x, _ in points)
        b = max(0.0, sum((x - mx) * (y - my) for x, y in points) / sxx) if sxx else 0.0
        a = my - b * mx
        low = min(y for _, y in points)
        out.append([max(low, a + b * (w + 1)) if t != float("inf") else t for w, t in zip(widths, row)])
    return out


def width_policy(name, **options):
    """The width policy `name` (fixed, step or rate) with its options: what a model plugin's option selects."""
    if name not in WIDTH_POLICIES:
        raise ValueError(f"width policies are {', '.join(WIDTH_POLICIES)}, not {name!r}")
    return WIDTH_POLICIES[name](**options)


class SpeculativeRounds:
    """Device state and rounds for up to `rows` rows with drafts up to `widest` wide on `device`, over `hooks`
    (draft(view), verify(view), commit(view), optionally reset_capture(), start_round(view) and count_round(view));
    `stops` stop ids per row at most, `continuation` tokens per row for replay and forced rounds, `logprobs` to pack
    each emitted column's log-probability (True: the verify hook writes view.logprobs; a count k: k alternatives too,
    ranked as Core ranks them, the lower id first among equals) and `counters` the names of the engine's per-row round
    counters (its info's round_counters). share_pool: the captured rounds share one CUDA graph memory pool: the
    engine's (Rounds, where Core's loader assembled the engine: its prompt chunks capture into it too), else one of
    the driver's own. Graphs never run at once, so each reuses the bytes of the others' temporaries and the pool
    holds the largest round's, not their sum. It asks one thing of the plugins: a tensor made inside a capture that
    anything reads later (another graph, the host after a replay) is kept for good, never dropped or replaced
    (dropped, its bytes become another capture's temporaries). None (the default) shares where the engine has a
    pool; False gives each (rows, width, mode) round its own, which its two forms share (the module's docstring,
    Forms: a driver with logprobs or continuation captures both). widths:
    the widths rounds run at (each captured where rounds are captured; by default widest alone) and width_policy the
    policy choosing each round's (FixedWidth by default; the module's docstring)."""

    def __init__(self, hooks, rows, widest, device, stops=4, continuation=0, logprobs=False, share_pool=None,
                 counters=(), widths=None, width_policy=None, packed=False):
        import torch
        if rows < 1 or widest < 0 or stops < 0 or continuation < 0:
            raise ValueError("at least one row, and non-negative widths, stop and continuation counts")
        found = sorted({int(w) for w in (widths if widths is not None else (widest,))})
        if not found or found[0] < 0 or found[-1] > widest:
            raise ValueError(f"round widths lie in 0 .. widest ({widest}), not {list(widths)}")
        self.round_widths = tuple(found)
        self.torch = torch
        self.hooks, self.rows, self.widest, self.device = hooks, rows, widest, torch.device(device)
        cols = self.cols = widest + 1
        long = dict(dtype=torch.long, device=self.device)
        self.pending, self.frontier, self.allowance, self.out_count = (torch.zeros(rows, **long) for _ in range(4))
        self.n_emitted, self.n_matched, self.catch_up_count, self.hold = (torch.zeros(rows, **long) for _ in range(4))
        self.counter_names = tuple(counters)
        if len(set(self.counter_names)) != len(self.counter_names) or not all(
                isinstance(name, str) and name for name in self.counter_names):
            raise ValueError("round counters are distinct names")
        self.counters = torch.zeros(rows, max(len(self.counter_names), 1), **long)
        self.slot_index = torch.arange(rows, **long)
        # The round's start, which a truncation goes back to.
        self.start = {name: torch.zeros(rows, **long) for name in ("pending", "frontier", "allowance", "out_count")}
        self.drafts = torch.zeros(rows, max(widest, 1), **long)
        self.predictions = torch.zeros(rows, cols, **long)
        self.emitted = torch.full((rows, cols), -1, **long)
        self.catch_up = torch.zeros(rows, cols, **long)
        self.stops = torch.full((rows, max(stops, 1)), -1, **long)
        self.continuation = torch.zeros(rows, max(continuation, 1), **long)
        self.following = continuation > 0   # rows may follow a continuation of their own (start_row's follow)
        self.follow = torch.zeros(rows, **long)
        # Each row's own width (start_row's width): it keeps at most that many of a round's drafts, so a row at width 0
        # emits the target's own next token inside a round of any width (a request that does not draft).
        self.row_width = torch.full((rows,), widest, **long)
        self.own_widths = [widest] * rows   # the same on the host
        # The forms rounds are captured in (the module's docstring, Forms): the plain one, and the log-probability one
        # when the driver scores tokens or rows may follow a continuation. Each slot's need of the latter (its request
        # asks for log-probabilities, or it follows a continuation), which a round of the model's own reads.
        self.forms = (False, True) if logprobs or self.following else (False,)
        self.scoring = [False] * rows
        self.top = 0 if isinstance(logprobs, bool) else int(logprobs)
        self.logprobs = torch.zeros(rows, cols, dtype=torch.float32, device=self.device) if logprobs else None
        self.top_ids = torch.zeros(rows, cols, max(self.top, 1), **long) if self.top else None
        self.top_logprobs = torch.zeros(rows, cols, max(self.top, 1), dtype=torch.float32, device=self.device) \
            if self.top else None
        self.draft_laws = None
        self.columns = torch.arange(cols, **long)
        # Acceptance by draft depth over every row of every round (held and finished rows not counted), on the
        # device: row rounds, then per depth the rows drafted there and those whose draft there was accepted, then
        # per width the rounds run there (with a decoding row), then per form (plain, log-probabilities) the rounds
        # run in it (with a decoding row), then the packed rounds' counts (PACKED: rounds, the columns they verified,
        # the columns their rectangular rounds would have). Each round's pack copies them to host memory, which
        # telemetry() reads.
        depths = max(widest, 1)
        self.draft_counts = torch.zeros(1 + 2 * depths + widest + 1 + len(FORMS) + len(PACKED), **long)
        self.row_rounds = self.draft_counts[:1]
        self.offered_by_depth = self.draft_counts[1:1 + depths]
        self.accepted_by_depth = self.draft_counts[1 + depths:1 + 2 * depths]
        self.rounds_by_width = self.draft_counts[1 + 2 * depths:1 + 2 * depths + widest + 1]
        self.rounds_by_form = self.draft_counts[1 + 2 * depths + widest + 1:1 + 2 * depths + widest + 1 + len(FORMS)]
        self.packed_counts = self.draft_counts[len(self.draft_counts) - len(PACKED):]
        # The readback block: n_emitted, n_matched, frontier after the round, the emitted tokens, accepted, counters.
        self.words_at = len(HEAD) + cols
        self.block = torch.zeros(rows, self.words_at + 1 + len(self.counter_names), **long)
        pinned = self.device.type == "cuda"
        self.host_counts = torch.zeros(self.draft_counts.shape, dtype=torch.long, pin_memory=True) if pinned else None
        self.host = torch.zeros(rows, self.block.shape[1], dtype=torch.long, pin_memory=pinned)
        self.host_logprobs = (torch.zeros(rows, cols, dtype=torch.float32, pin_memory=pinned) if logprobs else None)
        self.host_top_ids = torch.zeros(rows, cols, max(self.top, 1), dtype=torch.long, pin_memory=pinned) \
            if self.top else None
        self.host_top_logprobs = torch.zeros(rows, cols, max(self.top, 1), dtype=torch.float32, pin_memory=pinned) \
            if self.top else None
        # The form of the last round packed (1: log-probabilities), which each round's pack copies to host memory with
        # its block from a constant of its own: adopt() reads it after a native round, whichever form Core launched.
        self.form_values = torch.arange(len(FORMS), **long)
        self.host_form = torch.zeros(1, dtype=torch.long, pin_memory=pinned)
        # Each row count's width for the next round (-1: not run in rounds), which the width policy rewrites inside
        # each round and the pack copies to host memory (Core's native rounds read it there before each launch).
        self.width_policy = width_policy if width_policy is not None else FixedWidth()
        start = self.width_policy.start(self.round_widths)
        self.width_table = torch.full((rows,), start, dtype=torch.int32, device=self.device)
        self.host_widths = torch.full((rows,), start, dtype=torch.int32, pin_memory=pinned)
        # The captured widths, which a round's next widths come from: the policy's, narrowed to the narrowest captured
        # width that holds every decoding row's own width (rows that do not draft ride a narrower round).
        self.width_values = torch.tensor(self.round_widths, **long)
        self.next_widths = torch.zeros(rows, dtype=torch.int32, device=self.device)
        # Ragged verify (packed, the module's docstring, Packed rounds): each row's width the next round drafts (its
        # own, or the policy's narrower one for it), a packed round's columns per row and the most drafts each keeps,
        # the packed totals captured per (rows, width) and the tables the next round's total is chosen from.
        self.packed, self.packed_refused = bool(packed), []
        self.draft_width = torch.full((rows,), widest, **long)
        self.counts = torch.ones(rows, **long)
        self.limit = torch.full((rows,), widest, **long)
        self.buckets = {}         # (rows, width) -> the packed totals captured below rows x (width + 1), ascending
        self.packed_graphs = {}   # (rows, width, mode, logprobs, total) -> graph
        self.packed_times = {}    # (rows, width, total) -> the calibrated time of a packed round (ms), its mode's
        self.round_total = torch.full((1,), -1, **long)   # the total of the round packed last (-1: rectangular)
        self.host_total = torch.full((1,), -1, dtype=torch.long, pin_memory=pinned)
        self.next_buckets = torch.full((rows,), -1, dtype=torch.int32, device=self.device)
        self.host_buckets = torch.full((rows,), -1, dtype=torch.int32, pin_memory=pinned)
        self.next_bucket_table = torch.full((rows, len(found)), -1, dtype=torch.int32, device=self.device)
        self.host_bucket_table = torch.full((rows, len(found)), -1, dtype=torch.int32, pin_memory=pinned)
        # The tables use_buckets fills, allocated once: captured rounds read them at these addresses, so a calibration
        # after the captures (pack_rounds) reaches every graph. packed_timed: 1 where every cost is a measured time.
        self.packed_top = top = rows * (widest + 1)
        self.packed_cost = torch.full((rows, len(found), top + 1), float("inf"), dtype=torch.float64,
                                      device=self.device) if self.packed else None
        self.packed_choice = torch.full((rows, len(found), top + 1), -1, dtype=torch.int32,
                                        device=self.device) if self.packed else None
        self.packed_offsets = torch.arange(rows * len(found), **long).view(rows, -1) * (top + 1)
        self.packed_timed = torch.zeros((), dtype=torch.bool, device=self.device)
        self.use_buckets({})
        self.width_policy.reserve(self)
        # A policy that learns from round times (timed: LoadWidth) gets each round's device time where the device has
        # a clock (RoundClock), else none: round_ms None.
        self.clock = RoundClock(self.device) if getattr(self.width_policy, "timed", False)             and RoundClock.available(self.device) else None
        self.round_ms = self.clock.ms if self.clock is not None else None
        # A round's key: (rows, width, mode, logprobs), logprobs its form (the module's docstring, Forms).
        self.graphs = {}
        self.share_pool, self._pool, self._pools = share_pool, None, {}
        self._engine_pool = None   # Rounds: the engine's graph pool (its factory parts' context), where it has one
        self.captured_bytes, self.captured_bytes_by_form = 0, dict.fromkeys(FORMS, 0)
        self.event = torch.cuda.Event() if pinned else None
        self.kept = {}         # key -> what the round's plugins set on its view (a truncation's view)
        self.launched = None   # the key of the round in flight
        self.last = None       # the key of the last round read or adopted, which a truncation applies to
        self._held, self._last_held = False, None   # a hold staged for the round in flight; the last round's
        self._observer = None   # Rounds: the loader's call counter, which counts each replay (graph_calls)
        self.graph_calls = {}   # key -> the slots its capture called
        self._round_steps = None   # RoundSteps (False: its extension does not build here), made at the first round

    # Rows -----------------------------------------------------------------------------------------------------------

    def start_row(self, slot, frontier, token, allowance, stops=(), continuation=(), outputs=1, follow=None,
                  logprobs=False, width=None):
        """Row `slot` decodes from here: `token` is its pending token (the last output token it has, the prefill's
        first one after a prompt) at position `frontier`, `outputs` the output tokens it has so far (token included:
        Core's draw position of the next one), `allowance` the tokens it may still emit. The drafter's first catch-up
        ingests the pending token (a one-column seed). `stops` are its stop token ids; `continuation`, for replay and
        forced rounds, the fixed text its output follows, from the first output token on; `follow` ("replay" or
        "forced", the module's docstring) has the row follow it inside greedy and sampled rounds too. `logprobs`: its
        request asks for log-probabilities, so a round of it runs the log-probability form (as does one of a row that
        follows its continuation). `width`: the most drafts of a round the row keeps (None: every one; 0: none, so the
        row emits one token a round, and a greedy row emits plain greedy decoding's tokens)."""
        torch = self.torch
        stops, continuation = list(stops), list(continuation)
        if len(stops) > self.stops.shape[1] or len(continuation) > self.continuation.shape[1]:
            raise ValueError("more stop ids or continuation tokens than the driver was sized for")
        if follow not in FOLLOW:
            raise ValueError(f"a row follows its continuation as one of replay, forced, not {follow!r}")
        if follow is not None and not (self.following and continuation):
            raise ValueError("a row that follows a continuation needs one, in a driver sized for continuations")
        if logprobs and self.logprobs is None:
            raise ValueError("a row asking for log-probabilities needs a driver built with logprobs")
        if outputs < 1:
            raise ValueError("a decoding row has its pending token among its outputs")
        width = self.widest if width is None else int(width)
        if not 0 <= width <= self.widest:
            raise ValueError(f"a row's width lies in 0 .. widest ({self.widest}), not {width}")
        self.row_width[slot] = width
        self.own_widths[slot] = width
        self.draft_width[slot] = width
        self._unpack_from(slot)
        fresh = _method(self.width_policy, "start_row")
        if fresh is not None:
            fresh(slot)
        if any(w < self.widest for w in self.own_widths):
            # A narrowed round (_narrow) may be narrower than this row: its first round holds the row's width (the
            # packs after it narrow again); row counts that go to step() stay there.
            need = next((w for w in self.round_widths if w >= width), self.round_widths[-1])
            later = self.host_widths[slot:]
            later.copy_(self.torch.where(later < 0, later, later.clamp(min=need)))
        values = {"pending": token, "frontier": frontier, "allowance": allowance, "out_count": outputs,
                  "n_emitted": 1, "catch_up_count": 1, "n_matched": 0, "hold": 0}
        for name, value in values.items():
            getattr(self, name)[slot] = int(value)
        self.catch_up[slot].zero_()
        self.catch_up[slot, 0] = int(token)
        self.emitted[slot].fill_(-1)
        self.stops[slot].fill_(-1)
        if stops:
            self.stops[slot, :len(stops)] = torch.tensor(stops, dtype=torch.long)
        self.continuation[slot].zero_()
        if continuation:
            self.continuation[slot, :len(continuation)] = torch.tensor(continuation, dtype=torch.long)
        self.follow[slot] = FOLLOW[follow]
        self.scoring[slot] = bool(logprobs) or follow is not None

    def release(self, slot):
        """Row `slot` stops decoding: it emits nothing in later rounds until it starts again."""
        self.allowance[slot] = 0
        self.follow[slot] = 0
        self.row_width[slot] = self.widest
        self.own_widths[slot] = self.widest
        self.draft_width[slot] = self.widest
        self.scoring[slot] = False

    def move(self, source, target):
        """Row `source`'s state moves to slot `target` (to keep the decoding rows at the front)."""
        for tensor in (self.pending, self.frontier, self.allowance, self.out_count, self.n_emitted, self.n_matched,
                       self.catch_up_count, self.catch_up, self.emitted, self.stops, self.continuation, self.predictions,
                       self.drafts, self.hold, self.follow, self.row_width, self.draft_width, *self.start.values(),
                       *[t for t in (self.logprobs,) if t is not None]):
            tensor[target] = tensor[source]
        self.allowance[source] = 0
        self._unpack_from(min(source, target))
        self.own_widths[target], self.own_widths[source] = self.own_widths[source], self.widest
        self.scoring[target], self.scoring[source] = self.scoring[source], False
        follows = _method(self.width_policy, "move")
        if follows is not None:
            follows(source, target)

    def logprob_form(self, rows, hold=()):
        """Whether a round of the first `rows` rows runs its log-probability form: one of them not in `hold` asks for
        log-probabilities or follows a continuation (start_row), in a driver that has the form."""
        held = set(hold)
        return self.forms[-1] and any(self.scoring[row] for row in range(rows) if row not in held)

    # Rounds ---------------------------------------------------------------------------------------------------------

    def view(self, rows, width, mode, logprobs=True):
        """The round's view; logprobs False: its plain form's, without log-probability buffers."""
        return RoundView(self, rows, width, mode, logprobs)

    def _from_continuation(self, rows, out, count):
        """Each row's continuation from its output count on, `count` tokens, into `out` (clamped at its end)."""
        index = (self.out_count[:rows, None] + self.columns[None, :count]).clamp(max=self.continuation.shape[1] - 1)
        out.copy_(self.continuation[:rows].gather(1, index))

    def _follow(self, rows, out, count, level):
        """The rows that follow their continuation at `level` or past it (FOLLOW) take it into `out` (`count`
        columns): a greedy or sampled round's per-row replay or forced text (capture-safe)."""
        if not self.following or not count:
            return
        index = (self.out_count[:rows, None] + self.columns[None, :count]).clamp(max=self.continuation.shape[1] - 1)
        out.copy_(self.torch.where(self.follow[:rows, None] >= level, self.continuation[:rows].gather(1, index), out))

    # Packed rounds -------------------------------------------------------------------------------------------------

    def _unpack_from(self, slot):
        """Rows from `slot` on changed between rounds (a row bound or moved there may draft more than the next
        round's total holds): their row counts' next rounds run rectangular, and the pack after them packs again."""
        if self.packed:
            self.host_bucket_table[slot:].fill_(-1)
            self.host_buckets[slot:].fill_(-1)

    def use_buckets(self, buckets, tables=True):
        """The packed rounds a packed driver runs: buckets {(rows, width): totals}, each total in rows .. rows x
        (width + 1) - 1 (the rectangular round holds the full total), whose graphs capture(rows, width, mode, total)
        captures. The tables the next round's total is chosen from follow (capture-safe reads): for each row count,
        width and total a round needs, the cheapest round that holds it (packed_cost, packed_choice: the bucket's index,
        -1 the rectangular round), by the calibrated times where every round of that row count and width has one
        (calibrate(), packed_times), else by the columns each verifies."""
        torch = self.torch
        kept = {}
        for (rows, width), totals in dict(buckets).items():
            if not 1 <= rows <= self.rows or width not in self.round_widths:
                raise ValueError(f"packed rounds of {rows} rows at width {width}: the driver's rows and widths")
            found = sorted({int(t) for t in totals})
            if any(not rows <= t < rows * (width + 1) for t in found):
                raise ValueError(f"a packed round of {rows} rows at width {width} holds {rows} .. "
                                 f"{rows * (width + 1) - 1} tokens (the rectangular round holds the rest), not {found}")
            if found:
                kept[(rows, width)] = found
        self.buckets = kept
        if self.packed_cost is None or not tables:
            return
        top = self.packed_top
        rect = getattr(self, "rect_times", None)
        cost = [[[float("inf")] * (top + 1) for _ in self.round_widths] for _ in range(self.rows)]
        choice = [[[-1] * (top + 1) for _ in self.round_widths] for _ in range(self.rows)]
        timed = True   # every round's cost a calibrated time (else the policy prices columns itself)
        for rows in range(1, self.rows + 1):
            for index, width in enumerate(self.round_widths):
                full = rows * (width + 1)
                options = [(-1, full, rect[rows - 1][index] if rect else None)] + [
                    (k, t, self.packed_times.get((rows, width, t))) for k, t in enumerate(kept.get((rows, width), ()))]
                if any(time is None or time == float("inf") for _, _, time in options):
                    options = [(k, t, float(t)) for k, t, _ in options]   # untimed: by the columns verified
                    timed = False
                for total in range(full + 1):
                    k, _, time = min((o for o in options if o[1] >= total), key=lambda o: (o[2], o[1]))
                    cost[rows - 1][index][total], choice[rows - 1][index][total] = time, k
        self.packed_cost.copy_(torch.tensor(cost, dtype=torch.float64))
        self.packed_choice.copy_(torch.tensor(choice, dtype=torch.int32))
        self.packed_timed.fill_(timed)

    def _allocate(self, view, total):
        """A packed round's columns per row (capture-safe): each row one column, then the columns its width drafts
        (1 + min(width, its draft width) for a decoding row, 1 for a held or finished one) in slot order, then the
        rest of `total` (the captured bucket, at least the rows' columns when the driver chose it) to the rows' other
        columns in slot order, which the round computes and cuts as a rectangular round of a narrower row cuts them.
        A total below what the rows draft cuts their drafts in slot order: a narrower width, the same text. Sets
        view.counts, view.total and view.limit, the most drafts each row keeps: min(draft width, columns - 1)."""
        torch, rows, cols = self.torch, view.rows, view.width + 1
        decoding = (self.hold[:rows] == 0) & (self.allowance[:rows] > 0)
        need = torch.where(decoding, 1 + self.draft_width[:rows].clamp(max=view.width), 1)
        wants, extras = need - 1, cols - need
        rest = total - rows
        drafted = torch.minimum((rest - (torch.cumsum(wants, 0) - wants)).clamp(min=0), wants)
        left = (rest - wants.sum()).clamp(min=0)
        padded = torch.minimum((left - (torch.cumsum(extras, 0) - extras)).clamp(min=0), extras)
        self.counts[:rows] = 1 + drafted + padded
        self.limit[:rows] = torch.minimum(self.draft_width[:rows], self.counts[:rows] - 1)
        view.counts, view.limit, view.total = self.counts[:rows], self.limit[:rows], int(total)

    def _cut(self, view):
        """The predictions of the columns a packed round did not verify: -1, which no draft or stop matches."""
        cols = view.width + 1
        view.predictions[:, :cols].masked_fill_(self.columns[None, :cols] >= view.counts[:, None], -1)

    def _next_buckets(self):
        """The next round's packed bucket per row count and width (capture-safe): the cheapest round holding what the
        first r slots draft at each captured width (packed_choice), then each row count's at its next width."""
        torch = self.torch
        decoding = self.allowance > 0
        need = torch.where(decoding[:, None], 1 + torch.minimum(self.draft_width[:, None], self.width_values[None, :]),
                           1)
        totals = torch.cumsum(need, 0).clamp(max=self.packed_top)
        table = self.packed_choice.view(-1).index_select(0, (self.packed_offsets + totals).view(-1))
        self.next_bucket_table.copy_(table.view_as(self.next_bucket_table))
        at = torch.searchsorted(self.width_values, self.next_widths.long().clamp(min=0)).clamp(
            max=len(self.round_widths) - 1)
        self.next_buckets.copy_(self.next_bucket_table.gather(1, at[:, None]).squeeze(1))

    def _total(self, rows, width):
        """The total of the next packed round of (rows, width) as the last round chose it, or None (rectangular)."""
        if not self.packed or width not in self.round_widths:
            return None
        index = int(self.host_bucket_table[rows - 1, self.round_widths.index(width)])
        found = self.buckets.get((rows, width), ())
        return found[index] if 0 <= index < len(found) else None

    def _round(self, rows, width, mode, logprobs, total=None):
        """One round of (rows, width, mode) in its log-probability form (logprobs True: the emitted tokens scored,
        rows following their continuations) or its plain form (neither); `total`: a packed round's tokens (None: the
        rectangular round)."""
        view = self.view(rows, width, mode, logprobs)
        fresh = dict(vars(view))
        steps = RoundSteps.of(self)   # the bookkeeping in three kernels where they run, else in torch's steps
        if steps is not None:
            steps.start(rows)
        else:
            for name, tensor in self.start.items():
                tensor[:rows].copy_(getattr(self, name)[:rows])
            self.counters[:rows].zero_()
        if self.clock is not None:
            self.clock.stamp(0)
        self._start(view)
        if mode == "forced":
            self._from_continuation(rows, view.drafts[:, :width], width)
        else:
            self._draft(view)
            if logprobs:   # forced rows: their text is the draft
                self._follow(rows, view.drafts[:, :width], width, FOLLOW["forced"])
        if total is not None:
            self._allocate(view, total)
        self._verify(view)
        if mode in ("replay", "forced"):
            self._from_continuation(rows, view.predictions[:, :width + 1], width + 1)
        elif logprobs:   # rows that follow their text: it is their prediction
            self._follow(rows, view.predictions[:, :width + 1], width + 1, FOLLOW["replay"])
        if steps is not None:
            chain = self._chain_accepts()
            if not chain:
                self._accept_view(view)
            judged = steps.end(view, logprobs, chain)
            if logprobs:
                self._scored(view)   # reads the accept's emitted tokens alone, which the advance and counts keep
        else:
            if total is not None:
                self._cut(view)
            self._accept_view(view)
            if logprobs:
                self._scored(view)
            self._advance(rows, width)
            self._count(view, logprobs)
            judged = self._judged(view)
        if self.clock is not None:
            self.clock.stamp(1)
        self._choose(view, judged)
        self._commit(view)
        self._counted(view)
        self._pack(rows, logprobs, steps, total)
        # What the plugins set on the view (a tree verifier's tree_path, a tree drafter's parents): a truncation's
        # commit reads them again. Tensors a captured round made live in its graph's pool, rewritten by each replay.
        self.kept[(rows, width, mode, logprobs, total)] = {name: value for name, value in vars(view).items()
                                                           if name != "batch" and fresh.get(name, fresh) is not value}

    def _kept_view(self, rows, width, mode, logprobs, total=None):
        """The view of the last round of (rows, width, mode) in its form (and packed total) again, with what its
        plugins set on it."""
        view = self.view(rows, width, mode, logprobs)
        view.__dict__.update(self.kept.get((rows, width, mode, logprobs, total), {}))
        return view

    # The parts of a round a subclass composes otherwise: SpeculativeRounds calls its hooks.
    def _start(self, view):
        start = _method(self.hooks, "start_round")
        if start is not None:
            start(view)

    def _draft(self, view):
        self.hooks.draft(view)   # every width, 0 included: a stateful drafter catches up on every round

    def _verify(self, view):
        self.hooks.verify(view)

    def _scored(self, view):
        """Log-probabilities of the emitted tokens, in emitted order, after the accept (the hooks' verify writes them
        for its chain's columns, which are in emitted order)."""

    def _accept_view(self, view):
        self._accept(view.rows, view.width, view.limit)

    def _chain_accepts(self):
        """Whether the round's accept is the driver's chain accept (_accept), which RoundSteps' end computes too."""
        return True

    def _commit(self, view):
        self.hooks.commit(view)

    def _counted(self, view):
        count = _method(self.hooks, "count_round")
        if count is not None:
            count(view)

    def _reset(self):
        reset = _method(self.hooks, "reset_capture")
        if reset is not None:
            reset()

    def _count(self, view, logprobs):
        """The round's rows in the acceptance counters (capture-safe): rows that decoded (not held, not finished), and
        the round in its width's and its form's counts when one did."""
        rows, width = view.rows, view.width
        active = ((self.hold[:rows] == 0) & (self.start["allowance"][:rows] > 0)).long()
        self.row_rounds += active.sum()
        decoded = (active.sum() > 0).long()
        self.rounds_by_width[width] += decoded
        self.rounds_by_form[int(bool(logprobs))] += decoded
        if view.total is not None:   # a packed round: the columns it verified, and its rectangular round's
            self.packed_counts[0:1] += decoded
            self.packed_counts[1:2] += decoded * view.total
            self.packed_counts[2:3] += decoded * (rows * (width + 1))
        if width:
            drafted = active * (self.follow[:rows] < FOLLOW["forced"]).long()   # a forced row's drafts are its text
            # A row offers the drafts its own width keeps (start_row's width; a packed round's limit).
            offered = (view.limit[:, None] > self.columns[None, :width]).long() * drafted[:, None]
            kept = (self.n_matched[:rows, None] > self.columns[None, :width]).long() * offered
            self.accepted_by_depth[:width] += kept.sum(0)
            self.offered_by_depth[:width] += offered.sum(0)

    def _judged(self, view):
        """The round's judged rows ([rows] int64, capture-safe): those that decoded (not held, not finished) with
        allowance for every column, not forced, at the round's width or wider, so a row's last tokens do not count as
        rejected drafts."""
        rows, width = view.rows, view.width
        return ((self.hold[:rows] == 0) & (self.start["allowance"][:rows] > width)
                & (self.follow[:rows] < FOLLOW["forced"]) & (view.limit >= width)).long()

    def _choose(self, view, judged=None):
        """The width policy's choice of the next round's widths (capture-safe), from this round's judged rows (None:
        _judged's)."""
        self.width_policy.observe(self, view, self._judged(view) if judged is None else judged)

    def telemetry(self):
        """The rounds so far, for the engine's telemetry ({"drafts": ..., "rounds": ...}, docs/PLUGINS.md, Facts and
        telemetry): row rounds run, drafts made, and per draft depth the rows drafted there and those whose draft there
        was accepted; the rounds run in each form (plain, logprobs) and the device memory each form's captures took. It
        never waits on the device, so it may run on another thread while rounds run: on a GPU it reads the copy each
        round's pack leaves in host memory (as of the last round whose copy landed)."""
        counts = (self.host_counts if self.host_counts is not None else self.draft_counts).tolist()
        depths = max(self.widest, 1)
        offered = counts[1:1 + self.widest]
        accepted = counts[1 + depths:1 + depths + self.widest]
        by_width = counts[1 + 2 * depths:1 + 2 * depths + self.widest + 1]
        by_form = counts[1 + 2 * depths + self.widest + 1:1 + 2 * depths + self.widest + 1 + len(FORMS)]
        found = {"drafts": {"rounds": counts[0], "drafted": sum(offered), "offered_by_depth": offered,
                            "accepted_by_depth": accepted, "width_policy": self.width_policy.name,
                            "widths": list(self.round_widths),
                            "rounds_by_width": {str(w): by_width[w] for w in range(len(by_width)) if by_width[w]}},
                 "rounds": {"by_form": dict(zip(FORMS, by_form)), "forms": [FORMS[f] for f in self.forms],
                            "captured_bytes": dict(self.captured_bytes_by_form)}}
        if self.packed or self.packed_refused:
            found["rounds"]["packed"] = {**dict(zip(PACKED, counts[len(counts) - len(PACKED):])),
                                         **self.packed_facts()}
        return found

    def width(self, rows):
        """The width the policy chose for the next round of `rows` rows (as of the last round read; before any round
        its start width; -1 for a row count native_rounds() left to step())."""
        if not 1 <= rows <= self.rows:
            raise ValueError(f"1 .. {self.rows} rows")
        return int(self.host_widths[rows - 1])

    def width_facts(self):
        """The widths and policy for the engine's info (draft_widths, width_policy), and a driver asked for packed
        rounds its packing (ragged_verify: packed_facts())."""
        found = {"draft_widths": list(self.round_widths), "width_policy": self.width_policy.name}
        if self.packed or self.packed_refused:
            found["ragged_verify"] = self.packed_facts()
        return found

    def packed_facts(self):
        """Whether rounds run packed, why not (the parts that cannot, packed_refused), the packed totals captured per
        rows x width, and the device memory their captures took."""
        return {"on": self.packed, "refused": list(self.packed_refused),
                "buckets": {f"{rows}x{width}": list(totals) for (rows, width), totals in sorted(self.buckets.items())},
                "captured_bytes": int(getattr(self, "packed_bytes", 0))}

    def _accept(self, rows, width, limit=None):
        """Chain acceptance for every row on the device: the drafts that match the predictions, then the correction
        or bonus token, ending after the first predicted stop token and bounded by the allowance; a held row emits
        nothing. Writes n_emitted, n_matched and emitted, as a verifier's accept_device does. limit: the most drafts
        each row keeps (its own width: start_row's, by default; a packed round's view.limit)."""
        torch = self.torch
        predictions = self.predictions[:rows, :width + 1]
        if width:
            matched = (self.drafts[:rows, :width] == predictions[:, :width]).long().cumprod(1).sum(1)
            # each row keeps at most its own width's drafts
            matched = torch.minimum(matched, self.row_width[:rows] if limit is None else limit)
        else:
            matched = torch.zeros_like(self.n_emitted[:rows])
        stop = (predictions[:, :, None] == self.stops[:rows, None, :]).any(2)
        first_stop = torch.where(stop, self.columns[None, :width + 1], width + 1).min(1).values
        count = torch.minimum(torch.minimum(matched + 1, first_stop + 1), self.allowance[:rows]).clamp(min=0)
        count = torch.where(self.hold[:rows] > 0, torch.zeros_like(count), count)
        self.n_matched[:rows] = torch.minimum(matched, (count - 1).clamp(min=0))
        self.n_emitted[:rows] = count
        kept = self.columns[None, :width + 1] < count[:, None]
        self.emitted[:rows].fill_(-1)
        self.emitted[:rows, :width + 1] = torch.where(kept, predictions, -1)

    def _advance(self, rows, width):
        """Each row's state after the round from its accept (view.n_emitted and view.emitted), from the round's start:
        the pending token is its last emitted one. A held row keeps the catch-up it had, which the drafter ingests
        again next round (catch-up is by position, so ingesting it twice is the same)."""
        torch = self.torch
        count = self.n_emitted[:rows]
        held = self.hold[:rows] > 0
        last = self.emitted[:rows].gather(1, (count - 1).clamp(min=0)[:, None]).squeeze(1)
        self.pending[:rows] = torch.where(count > 0, last, self.start["pending"][:rows])
        self.frontier[:rows] = self.start["frontier"][:rows] + count
        self.allowance[:rows] = self.start["allowance"][:rows] - count
        self.out_count[:rows] = self.start["out_count"][:rows] + count
        self.catch_up[:rows] = torch.where(held[:, None], self.catch_up[:rows], self.emitted[:rows].clamp(min=0))
        self.catch_up_count[:rows] = torch.where(held, self.catch_up_count[:rows], count)

    def _narrow(self):
        """The next round's width per row count (capture-safe): the policy's (width_table), narrowed to the narrowest
        captured width that holds the widest own width of the decoding rows among that many slots, so a round whose
        rows keep fewer drafts (requests that do not draft) runs a narrower capture; no decoding row: the policy's.
        A packed driver first takes each row's draft width (the policy's own width for it where the policy gives one,
        row_limits(), within the row's own; a forced row its own) and narrows by those, then chooses each row count's
        next packed bucket (_next_buckets)."""
        torch = self.torch
        widths = self.row_width
        if self.packed:
            limits = _method(self.width_policy, "row_limits")
            if limits is not None:
                widths = torch.where(self.follow >= FOLLOW["forced"], self.row_width,
                                     torch.minimum(self.row_width, limits()))
            self.draft_width.copy_(widths)
        own = torch.where(self.allowance > 0, widths, -1).cummax(0).values
        at = torch.searchsorted(self.width_values, own.clamp(min=0)).clamp(max=len(self.round_widths) - 1)
        need = torch.where(own >= 0, self.width_values[at], self.width_values[-1])
        self.next_widths.copy_(torch.minimum(self.width_table.long(), need).int())
        if self.packed:
            self._next_buckets()

    def _block(self, rows):
        """The readback block of the round's rows (capture-safe)."""
        block = self.block[:rows]
        block[:, 0] = self.n_emitted[:rows]
        block[:, 1] = self.n_matched[:rows]
        block[:, 2] = self.frontier[:rows]
        block[:, len(HEAD):self.words_at] = self.emitted[:rows]
        block[:, self.words_at] = self.n_matched[:rows]
        if self.counter_names:
            block[:, self.words_at + 1:] = self.counters[:rows, :len(self.counter_names)]

    def _pack(self, rows, logprobs, steps=None, total=None):
        if steps is not None:
            steps.pack(rows)
        else:
            self._block(rows)
            self._narrow()
        # The copies to host memory last and together, after everything the round computes: in a captured round a
        # copy to host memory stops the device until the host has served it (about 45 us on an RTX 5090 under WSL,
        # and again before the next kernel), so one between the block and the next widths cost a second stop.
        block = self.block[:rows]
        self.host[:rows].copy_(block, non_blocking=True)
        self.host_widths.copy_(self.next_widths, non_blocking=True)
        if self.packed:   # the next rounds' buckets, and this round's total (adopt: the round Core launched)
            self.host_buckets.copy_(self.next_buckets, non_blocking=True)
            self.host_bucket_table.copy_(self.next_bucket_table, non_blocking=True)
            self.round_total.fill_(-1 if total is None else int(total))
            self.host_total.copy_(self.round_total, non_blocking=True)
        if self.host_counts is not None:
            self.host_counts.copy_(self.draft_counts, non_blocking=True)
        self.host_form.copy_(self.form_values[int(bool(logprobs)):int(bool(logprobs)) + 1], non_blocking=True)
        if logprobs and self.logprobs is not None:
            self.host_logprobs[:rows].copy_(self.logprobs[:rows], non_blocking=True)
            if self.top:
                self.host_top_ids[:rows].copy_(self.top_ids[:rows], non_blocking=True)
                self.host_top_logprobs[:rows].copy_(self.top_logprobs[:rows], non_blocking=True)

    def capture(self, rows, width, mode, total=None):
        """Capture the round of (rows, width, mode) as a CUDA graph in each of the driver's forms (the module's
        docstring, Forms; eager warm-ups first, every row held, so a bound sequence's state stays as it was:
        warm_ups()), the
        driver's buffers put back around each and the hooks' own by their reset_capture(). Each captured round gets
        its own memory pool, which its forms share, unless share_pool. The device memory the captures took (their
        warm-ups' lasting allocations, the pool, the capture stream's workspaces) is in self.captured_bytes, by form in
        self.captured_bytes_by_form (a packed driver's packed rounds' also in self.packed_bytes). `total`: a packed
        round of that many tokens (one of use_buckets' totals for (rows, width)). Returns the graphs, {logprobs: graph}
        by form."""
        if self.device.type != "cuda":
            raise ValueError("CUDA graphs need a CUDA device")
        self._check(rows, width, mode)
        self._check_total(rows, width, total)
        self._refuse()
        return {logprobs: self._capture(rows, width, mode, logprobs, total) for logprobs in self.forms}

    def _check_total(self, rows, width, total):
        if total is not None and (not self.packed or int(total) not in self.buckets.get((rows, width), ())):
            raise ValueError(f"no packed round of {rows} rows at width {width} holds {total} tokens: a packed driver's "
                             f"totals for it are {list(self.buckets.get((rows, width), ()))} (use_buckets)")

    def _capture(self, rows, width, mode, logprobs, total=None):
        torch = self.torch
        saved = {name: tensor.clone() for name, tensor in self._state().items()}

        def restore():
            for name, tensor in self._state().items():
                tensor.copy_(saved[name])
            self._reset()
        torch.cuda.synchronize(self.device)
        allocated, reserved = torch.cuda.memory_allocated(self.device), torch.cuda.memory_reserved(self.device)
        stream = capture_stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(warm_ups(bool(self.graphs or getattr(self, "packed_graphs", None)))):
                restore()
                self.hold.fill_(1)
                self._round(rows, width, mode, logprobs, total)
            stream.synchronize()
            restore()
            graph = torch.cuda.CUDAGraph()
            # One pool for every round (share_pool: the engine's where it has one), else one per (rows, width, mode)
            # round for its two forms: they never run at once, and what one form's capture makes is read only right
            # after its own replays (its kept view), never by the other's.
            memory = memory_of(self.device)
            if self.share_pool or (self.share_pool is None and self._engine_pool is not None):
                if self._pool is None:
                    self._pool = self._engine_pool or memory.pool("rounds", "every round")
                pool = self._pool
            else:
                if (rows, width, mode) not in self._pools:
                    self._pools[(rows, width, mode)] = memory.pool("rounds", f"{rows} rows, width {width}, {mode}")
                pool = self._pools[(rows, width, mode)]
            # No garbage collection while the round is captured: a collection there frees what dead cycles held (an
            # engine closed before this one: its pinned result buffers), and pinned host memory freed while its
            # stream captures leaves torch's host allocator a block it cannot settle, so the next capture's flush of
            # the host cache fails with CUDA's invalid argument. Collected first, so nothing dead outlives the capture.
            collecting = gc.isenabled()
            collect_before_capture()
            gc.disable()
            observed = self._observer.snapshot() if self._observer is not None else None
            try:
                capture_workspaces(stream)
                with memory.capturing(pool, graph), torch.cuda.graph(graph, pool=pool, stream=stream):
                    self._round(rows, width, mode, logprobs, total)
            finally:
                if collecting:
                    gc.enable()
            key = (rows, width, mode, logprobs) if total is None else (rows, width, mode, logprobs, int(total))
            self.graph_calls[key] = self._observer.called_since(observed) if observed is not None else []
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        restore()
        grown = max(torch.cuda.memory_allocated(self.device) - allocated,
                    torch.cuda.memory_reserved(self.device) - reserved, 0)
        self.captured_bytes += grown
        self.captured_bytes_by_form[FORMS[logprobs]] += grown
        if total is None:
            self.graphs[key] = graph
        else:
            self.packed_bytes = getattr(self, "packed_bytes", 0) + grown
            self.packed_graphs[key] = graph
        return graph

    def warm(self, mode, widths=None):
        """Compile at load what a round without a graph runs: one eager round, every row held (the capture's
        warm-ups), of each (rows, width) of `mode` the driver may launch but has not captured, in each of its forms
        (the module's docstring, Forms), rows 1 .. self.rows at `widths` (default the driver's round widths). A model's step() that launches the bound rows' round itself
        (a request Core's native rounds do not serve) then compiles nothing on a request. The driver's state is put
        back after them, so a bound sequence's stays as it was. Returns the rounds run."""
        torch = self.torch
        if self.device.type != "cuda":
            return 0
        chosen = sorted(set(self.round_widths if widths is None else widths))
        todo = [(rows, width, logprobs) for rows in range(1, self.rows + 1) for width in chosen
                for logprobs in self.forms if (rows, width, mode, logprobs) not in self.graphs]
        if not todo:
            return 0
        saved = {name: tensor.clone() for name, tensor in self._state().items()}

        def restore():
            for name, tensor in self._state().items():
                tensor.copy_(saved[name])
            self._reset()
        for rows, width, logprobs in todo:
            self._check(rows, width, mode)
            restore()
            self.hold.fill_(1)
            self._round(rows, width, mode, logprobs)
        torch.cuda.synchronize(self.device)
        restore()
        # Nothing of theirs stays: the views their plugins set (a truncation reads only a real round's) and the last
        # round's logits, then their intermediates back to the device, as the loader measures what the engine holds.
        for rows, width, logprobs in todo:
            self.kept.pop((rows, width, mode, logprobs, None), None)
        if getattr(self, "_logits", None) is not None:
            self._logits = None
        torch.cuda.empty_cache()
        return len(todo)

    def _refuse(self):
        """Raises RoundsRefused when the round cannot be captured (Rounds: a plugin lacks its round fact)."""

    def _state(self):
        names = ("pending", "frontier", "allowance", "out_count", "n_emitted", "n_matched", "catch_up_count", "catch_up",
                 "emitted", "drafts", "predictions", "hold", "counters", "width_table", "draft_counts") + (
                     ("draft_width", "counts", "limit") if self.packed else ())
        return {**{name: getattr(self, name) for name in names}, **{"start_" + k: v for k, v in self.start.items()},
                **{"width_policy_" + k: v for k, v in self.width_policy.state().items()}}

    def _check(self, rows, width, mode):
        if not 1 <= rows <= self.rows or not 0 <= width <= self.widest or mode not in MODES:
            raise ValueError(f"a round runs 1..{self.rows} rows at width 0..{self.widest} in one of {', '.join(MODES)}")

    def launch(self, rows, width, mode="greedy", hold=()):
        """Run one round of the first `rows` rows at `width` drafts: its graph when captured, else eagerly, in its
        log-probability form when a row not held asks for log-probabilities or follows a continuation (logprob_form),
        else in its plain form. `hold`: rows of those that sit this round out (emit nothing, keep their state), for a
        step that schedules only some of the bound rows."""
        self._check(rows, width, mode)
        if self.launched is not None:
            raise ValueError("read the round in flight before launching another")
        if hold:
            mask = [0] * rows
            for row in hold:
                mask[row] = 1
            self.hold[:rows].copy_(self.torch.tensor(mask, dtype=self.torch.long))
            self._held = True
        key = (rows, width, mode, self.logprob_form(rows, hold))
        # A packed driver's round runs packed at the total the last round chose for it (_total): its graph where
        # captured; else the rectangular graph where that one is; else eagerly, packed.
        total = self._total(rows, width)
        if total is not None and key + (total,) not in self.packed_graphs and (
                key in self.graphs or self.device.type == "cuda"):
            total = None   # a GPU runs a packed round from its graph only (warm() compiles the rectangular ones)
        graph = self.graphs.get(key) if total is None else self.packed_graphs.get(key + (total,))
        if graph is not None:
            graph.replay()
            if self._observer is not None:
                self._observer.replayed(self.graph_calls[key if total is None else key + (total,)])
        else:
            self._round(*key, total)
        if self.event is not None:
            self.event.record()
        self.launched = key + (total,)

    def read(self):
        """The round in flight's results, after one wait: per row {"tokens", "matched", "frontier", "accepted"}, its
        counters by name and, from a round in its log-probability form, "logprobs" (one per token) and with
        alternatives "top" (per token [(token, logprob), ...])."""
        if self.launched is None:
            raise ValueError("no round in flight")
        rows, scored = self.launched[0], self.launched[3]
        self.last, self.launched = self.launched, None
        if self.event is not None:
            self.event.synchronize()
        self._last_held = None
        if self._held:   # Core's native rounds never hold a row; a truncation of this round holds them again
            self._last_held = self.hold.clone()
            self.hold.zero_()
            self._held = False
        block = self.host[:rows].tolist()
        logprobs = self.host_logprobs[:rows].tolist() if scored and self.host_logprobs is not None else None
        ids = self.host_top_ids[:rows, :, :self.top].tolist() if scored and self.top else None
        values = self.host_top_logprobs[:rows, :, :self.top].tolist() if scored and self.top else None
        out = []
        for row, entries in enumerate(block):
            count = entries[0]
            found = {"tokens": entries[len(HEAD):len(HEAD) + count], "matched": entries[1], "frontier": entries[2],
                     "accepted": entries[self.words_at],
                     **{name: entries[self.words_at + 1 + i] for i, name in enumerate(self.counter_names)}}
            if logprobs is not None:
                found["logprobs"] = logprobs[row][:count]
            if ids is not None:
                found["top"] = [list(zip(ids[row][c], values[row][c])) for c in range(count)]
            out.append(found)
        return out

    def native_rounds(self, library, widths, mode="greedy", pending=False):
        """Core's native decode rounds over this driver's captured graphs of `mode` (crit_core.native.NativeRounds):
        a StepEngine model returns this from native_rounds(library), and Core then launches a decode step's round
        itself, reads self.host and commits the tokens, with no Python in between; the block's accepted drafts and
        counters go into the request's facts. widths[r - 1] is the width of the first round of r rows (None: r rows
        go to the model's step()), which an adaptive width policy then chooses round by round among the driver's
        widths (a start width must be one of them); every width a round may run needs its graph captured first
        (_native_graphs). Launch rounds on the stream that was current here only. After a native round Core calls the
        model's commit() only for rows it trims, ends or cancels; adopt(rows, width) before truncate()
        then. Core launches each round in its log-probability form when a row's request asks for log-probabilities
        or replays a continuation, else in its plain form (the module's docstring, Forms), each form's graph
        captured. Rounds whose sampler masks (Rounds.masks) take constrained requests: Core stages each one's next
        allowed set between rounds (stage_allowed), and commit() then follows every round that ran one. pending: the
        graphs not captured yet are launched from no graph (Rounds.native_rounds' captures after the engine opened:
        the rounds stay held until NativeRounds.reopen() gives them all)."""
        from crit_core.native import NativeRounds
        graphs = {logprobs: {(rows, width): graph.raw_cuda_graph_exec()
                             for (rows, width, graph_mode, form), graph in self.graphs.items()
                             if graph_mode == mode and form == logprobs} for logprobs in self.forms}
        needed = self._native_graphs(widths)
        for logprobs in self.forms:
            for rows, width in needed if not pending else ():
                if (rows, width) not in graphs[logprobs]:
                    raise ValueError(f"no {mode} graph captured for {rows} rows at width {width} in the "
                                     f"{FORMS[logprobs]} form")
        table = [-1 if w is None else int(w) for w in widths]
        self.width_table.copy_(self.torch.tensor(table, dtype=self.torch.int32))
        self.host_widths.copy_(self.width_table.cpu())
        self._native_mode = mode
        self._native_stream = self.torch.cuda.current_stream(self.device)
        stream = self._native_stream.cuda_stream
        # The rounds' log-probabilities of their emitted tokens (logprobs=), which Core gives the requests that ask.
        ranked = dict(logprobs=self.host_logprobs.data_ptr(), top=self.top,
                      top_ids=self.host_top_ids.data_ptr() if self.top else 0,
                      top_logprobs=self.host_top_logprobs.data_ptr() if self.top else 0) \
            if self.logprobs is not None else {}
        # A packed driver's packed rounds (pack_rounds): Core launches the bucket each round's pack chose for its row
        # count (host_buckets: an index into the totals of (rows, width), -1 the rectangular round).
        packed = {}
        if self.packed and self.packed_graphs:
            self.host_buckets.fill_(-1)
            packed = dict(buckets=self.host_buckets.data_ptr(),
                          max_buckets=max(len(totals) for totals in self.buckets.values()),
                          packed_graphs={logprobs: {(rows, width, self.buckets[(rows, width)].index(total)):
                                                    graph.raw_cuda_graph_exec()
                                                    for (rows, width, graph_mode, form, total), graph
                                                    in self.packed_graphs.items()
                                                    if graph_mode == mode and form == logprobs}
                                         for logprobs in self.forms})
        return NativeRounds.cuda(library, stream, graphs[False], self.host.data_ptr(), self.host.shape[1],
                                 self.host.element_size(), self.rows, self.widest, self.host_widths.data_ptr(),
                                 max([w for _, w in needed] or [0]), telemetry=self.words_at,
                                 counters=len(self.counter_names), logprob_graphs=graphs.get(True),
                                 stage=self.stage_allowed if self.masks else None, **ranked, **packed)

    # Whether the rounds mask a constrained request's slot (Rounds.masks); an engine's own hooks do not.
    masks = False

    def _native_graphs(self, widths):
        """The (rows, width) rounds native rounds over `widths` may run: each row count given a width at it and at
        every narrower width of the driver's (a round narrows to its rows' own widths), and with an adaptive width
        policy at every width of the driver's."""
        if len(widths) != self.rows:
            raise ValueError(f"one width per row count, {self.rows}")
        needed = []
        for rows, width in enumerate(widths, 1):
            if width is None:
                continue
            if self.width_policy.adaptive and width not in self.round_widths:
                raise ValueError(f"the start width {width} of {rows} rows is none of the round widths "
                                 f"{list(self.round_widths)}, which the {self.width_policy.name} policy chooses among")
            self._check(rows, width, "greedy")
            for w in (self.round_widths if self.width_policy.adaptive
                      else sorted({width} | {w for w in self.round_widths if w < width})):
                needed.append((rows, w))
        return needed

    def calibrate(self, mode="greedy", repeats=3, trials=5):
        """The time of every captured round of `mode` in its plain form, the one most rounds run (CUDA events around
        `repeats` replays, the median of `trials` such spans taken in turn over the rounds on a device warmed by them
        first, times_in_turn; every row held and the driver's state put back after),
        [rows][widths] in ms (inf where no round is captured), fitted per row count as a + b x (width + 1) over the
        widths captured (fitted_costs), and given to the width policy when it takes costs (set_costs). Returns the
        fitted table. A policy choosing from raw times chose differently from one load to the next where two widths'
        rates nearly tie, so an engine opened at another context decoded the same text at other widths."""
        torch = self.torch
        if self.device.type != "cuda":
            raise ValueError("calibrating times captured rounds: a CUDA device")
        # A measured decision (crit_plugins.decisions): the round times a width policy chooses from are recorded with
        # the package and replayed, so a reopen at another context decodes at the widths the package was measured at.
        from crit_plugins import decisions
        key = {"device": torch.cuda.get_device_name(self.device), "rows": self.rows, "widths": list(self.round_widths),
               "mode": mode, "graphs": sorted([r, w] for (r, w, m, lp) in self.graphs if m == mode and not lp)}
        table = decisions.settle("rounds", f"width-costs:{mode}", key=key,
                                 measure=lambda: {"table": _recorded(self._time_rounds(mode, repeats, trials))},
                                 decide=lambda found: _recorded(fitted_costs(_timed(found["table"]),
                                                                             self.round_widths)))
        table = _timed(table)
        costs = _method(self.width_policy, "set_costs")
        if costs is not None:
            costs(table)
        return table

    def _time_rounds(self, mode, repeats, trials):
        """The raw times of calibrate(): [rows][widths] in ms, inf where no round is captured."""
        torch = self.torch
        saved = {name: tensor.clone() for name, tensor in self._state().items()}
        table = [[float("inf")] * len(self.round_widths) for _ in range(self.rows)]
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timed = {(rows, width): graph for (rows, width, graph_mode, logprobs), graph in sorted(self.graphs.items())
                 if graph_mode == mode and not logprobs and width in self.round_widths}

        def span(key):
            start.record()
            for _ in range(repeats):
                timed[key].replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / repeats
        self.hold.fill_(1)
        for (rows, width), found in times_in_turn(timed, span, trials).items():
            table[rows - 1][self.round_widths.index(width)] = found
        for name, tensor in self._state().items():
            tensor.copy_(saved[name])
        self._reset()
        torch.cuda.synchronize(self.device)
        return table

    def pack_rounds(self, mode, widths):
        """A packed driver's packed rounds for Core's native rounds over `widths` (native_rounds'), chosen from the
        driver's measured round times and the device memory their captures take, no constant of the code's: the
        rectangular rounds' measured times (calibrate's) name the candidates, each packed total r x (w' + 1) of a narrower
        captured width w' of the same row count whose rectangular round measured cheaper than the round's own,
        best saving first; they are captured while the packed captures have taken less device memory than the
        rectangular ones took (the memory the engine already gave its rounds), then timed (a measured decision, as
        calibrate's), and the tables the next round's total is chosen from use those times (use_buckets). Returns the
        buckets {(rows, width): totals}."""
        from crit_plugins import decisions
        table = self.calibrate(mode)
        # The rounds' measured times, not the fit the width policy weighs: the packed rounds' times sit beside them.
        found = decisions.settled("rounds", f"width-costs:{mode}") or {}
        measured = (found.get("measurement") or {}).get("table")
        table = self.rect_times = _timed(measured) if measured else table
        budget, spent = self.captured_bytes, 0
        candidates = []
        for rows, width in self._native_graphs(widths):
            if not width:
                continue
            full = table[rows - 1][self.round_widths.index(width)]
            for narrower in (w for w in self.round_widths if w < width):
                cost = table[rows - 1][self.round_widths.index(narrower)]
                if cost < full:
                    candidates.append((full - cost, rows, width, rows * (narrower + 1)))
        chosen = {}
        for _, rows, width, total in sorted(candidates, key=lambda c: (-c[0], c[1], c[2], c[3])):
            if budget and spent >= budget:
                break
            if total in chosen.get((rows, width), ()):
                continue
            chosen.setdefault((rows, width), []).append(total)
            self.use_buckets(chosen, tables=False)
            before = self.captured_bytes
            self.capture(rows, width, mode, total)
            spent += self.captured_bytes - before
        self.use_buckets(chosen, tables=False)
        self.packed_times = self._calibrate_packed(mode)
        self.use_buckets(chosen)
        return dict(self.buckets)

    def _calibrate_packed(self, mode, repeats=3, trials=5):
        """The packed rounds' times {(rows, width, total): ms}, a measured decision as calibrate()'s (the same
        spans, every row held, the state put back), so a reopen chooses its packed totals by the recorded times."""
        torch = self.torch
        from crit_plugins import decisions
        graphs = sorted((r, w, t) for (r, w, m, lp, t) in self.packed_graphs if m == mode and not lp)
        if not graphs:
            return {}
        key = {"device": torch.cuda.get_device_name(self.device), "rows": self.rows, "widths": list(self.round_widths),
               "mode": mode, "packed": [list(g) for g in graphs]}

        def measure():
            saved = {name: tensor.clone() for name, tensor in self._state().items()}
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            found = []
            for rows, width, total in graphs:
                graph = self.packed_graphs[(rows, width, mode, False, total)]
                self.hold.fill_(1)
                graph.replay()
                spans = []
                for _ in range(max(1, trials)):
                    start.record()
                    for _ in range(repeats):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    spans.append(start.elapsed_time(end) / repeats)
                found.append([rows, width, total, sorted(spans)[len(spans) // 2]])
            for name, tensor in self._state().items():
                tensor.copy_(saved[name])
            self._reset()
            torch.cuda.synchronize(self.device)
            return {"table": found}
        found = decisions.settle("rounds", f"packed-costs:{mode}", key=key, measure=measure,
                                 decide=lambda found: found["table"])
        return {(int(r), int(w), int(t)): float(ms) for r, w, t, ms in found}

    def adopt(self, rows, width):
        """A native round of (rows, width) ran (NativeRounds.last): it is the round a truncate() applies to, in the
        form Core launched it in (the round's pack left its form in host memory). Native rounds hold no row."""
        mode = getattr(self, "_native_mode", "greedy")
        self._check(rows, width, mode)
        total = int(self.host_total[0]) if self.packed else -1
        self.last, self._last_held = (rows, width, mode, bool(self.host_form[0]), total if total >= 0 else None), None

    def truncate(self, keep):
        """Core kept fewer tokens of the last round than it emitted (a stop it did not know, an output limit): each
        row keeps at most keep[row] of its emitted tokens (a prefix: a verifier's accepted path too), and every state
        is selected again from the round's start."""
        if self.last is None:
            raise ValueError("no round read to truncate")
        rows, width, mode, logprobs, total = self.last
        torch = self.torch
        keep = torch.as_tensor(list(keep), dtype=torch.long, device=self.device)
        count = torch.minimum(self.n_emitted[:rows], keep.clamp(min=0))
        self.n_matched[:rows] = torch.minimum(self.n_matched[:rows], (count - 1).clamp(min=0))
        self.n_emitted[:rows] = count
        self.emitted[:rows].masked_fill_(self.columns[None, :] >= count[:, None], -1)
        held = self._last_held
        if held is not None:
            self.hold.copy_(held)
        self._advance(rows, width)
        self._recommit(rows, width, mode, logprobs, total)
        if held is not None:
            self.hold.zero_()

    def _recommit(self, rows, width, mode, logprobs, total=None):
        self._commit(self._kept_view(rows, width, mode, logprobs, total))


class Rounds(SpeculativeRounds):
    """The round of a model plugin over the library's device forms (the module's docstring): `model` has
    verify(view, batch) -> [rows][width + 1][vocabulary] FP32 and optionally commit_round(view), count_round(view) and
    reset_capture(); `sampler` the sampler slot's plugin (predictions_device, and where it has them stage, reserve,
    laws, logprobs_device); `drafter` and `head` (the model's draft head, draft:head-device) when the selection drafts,
    `verifier` when it accepts other than by a chain; `pools` a list of the per-sequence state the round's rows read (a
    KV pool, a recurrent state pool, a TokenRing), which follow the round slots through bind/unbind/move/seed and keep
    each row's accepted prefix in commit_round; `extra_parts` other objects the round calls only through the two
    hooks every part may have, start_round(view) and count_round(view) (a device expert cache: its per-round
    bookkeeping and per-row reads and hits). `parts` (the model factory's) and `uses` (the slots its
    verify calls) check the selection's round facts before any capture (round_problems); with parts, the driver plans
    the device memory its captures take through the placement plugin (an entry "rounds:captures"), so Core's loader
    counts it as planned. vocabulary (the logits' width; needed when the sampler or drafter has reserve()) sizes
    their round buffers, reserved here before the first capture. rows, widest, device, logprobs (the alternatives packed per token, 0: none), stops,
    continuation, counters, widths and width_policy as SpeculativeRounds'; sampled: rounds that draw (the sampler's
    laws() hold the drafts' laws).

    A part that adds to counters in its count_round names them in `round_counters` (an attribute: a tuple of names; an
    experts plugin with a cache names expert_reads and expert_hits), and the driver has them beside the model's own
    `counters`, in that order (self.counter_names), so a model plugin need not know what the plugins of its slots
    count.

    A model plugin serving its rows through it declares max_row_tokens and decode_token_work of widest + 1 in its info
    (a round emits and computes up to widest + 1 columns a row; Core counts a native round's work as its width + 1,
    and refuses an engine whose grants cannot hold its widths), and round_counters naming the driver's counter_names."""

    def __init__(self, model, sampler, *, rows, widest, device, drafter=None, verifier=None, head=None, pools=(),
                 extra_parts=(), parts=None, uses=None, logprobs=0, stops=4, continuation=0, vocabulary=None,
                 sampled=False, share_pool=None, counters=(), widths=None, width_policy=None, packed=False):
        if isinstance(pools, dict):
            raise ValueError("pools is a list of the round's pools")
        counters = self._counters(counters, (model, sampler, drafter, head, verifier, *pools, *extra_parts,
                                             *self._used(parts, uses)))
        super().__init__(None, rows, widest, device, stops=stops, continuation=continuation, logprobs=logprobs,
                         share_pool=share_pool, counters=counters, widths=widths, width_policy=width_policy,
                         packed=packed)
        self._engine_pool = getattr(getattr(parts, "context", None), "graphs", None)
        if drafter is not None and head is None:
            raise ValueError("a drafter drafts from the model's draft head (draft:head-device): give the head")
        self.model, self.sampler, self.drafter, self.verifier, self.head = model, sampler, drafter, verifier, head
        self.pools = [(pool, _arguments(pool.bind)) for pool in pools]
        for pool, _ in self.pools:
            # A pool with a fixed number of round rows (DEVICE_EXTENSIONS rounds:<slot>: a KV pool's round tables, a
            # state pool's rows) holds rounds of at most that many rows.
            slots = getattr(pool, "round_rows", None)
            if slots is not None:
                if isinstance(slots, bool) or not isinstance(slots, int):
                    raise ValueError(f"a pool's round_rows is the number of round rows it holds (an int); "
                                     f"{type(pool).__name__}'s is {type(slots).__name__}")
                if slots < rows:
                    raise ValueError(f"rounds of {rows} rows bind round slots 0 .. {rows - 1}, and a pool of the round "
                                     f"({type(pool).__name__}) has {slots} round rows: give it {rows} or more")
        self.extra_parts = list(extra_parts)
        self.batch = RoundBatch(rows, widest, device)
        self._checked = (parts, uses, drafter is not None)
        self.problems = self._problems()
        self._placement = parts.get("placement") if parts is not None and callable(getattr(parts, "get", None)) else None
        self._observer = getattr(parts, "observer", None) if parts is not None else None
        self._accepts = _method(verifier, "accept_device") is not None
        if self.packed:   # a part that cannot verify packed rows keeps the rounds rectangular, named in the facts
            self.packed_refused = self._packed_problems()
            self.packed = not self.packed_refused
            self.use_buckets({})
        self._logits = None
        self.vocabulary = vocabulary
        self.bound = {}         # slot -> (sequence, capacity, session, params)
        self.native = None      # the NativeRounds this driver handed Core
        self._planned = 0       # the captured bytes planned through the placement plugin so far
        for part, arguments in ((sampler, (rows, widest, vocabulary, self.device, self.top)),
                                (drafter, (rows, widest, vocabulary, self.device))):
            reserve = _method(part, "reserve")
            if reserve is None:
                continue
            if not vocabulary:
                raise ValueError("give the vocabulary (the logits' width): the sampler and drafter reserve their round "
                                 "buffers from it before the first capture")
            reserve(*arguments)
        laws = _method(sampler, "laws")
        if sampled:
            if laws is None:
                raise ValueError("sampled rounds keep each draft's law: the sampler gives them (laws(rows, width))")
            self.draft_laws = laws(rows, widest)
        self.sampled = bool(sampled)

    @staticmethod
    def _used(parts, uses):
        """The plugins of the slots the round uses that the driver holds in no role of its own."""
        if parts is None or not callable(getattr(parts, "get", None)):
            return []
        if uses is None and callable(getattr(parts, "slots", None)):
            uses = [slot for slot in parts.slots() if parts.plugin(slot) and not policy_slot(parts, slot)]
        roles = set(ROLE_SLOTS) | pool_slots(parts)
        return [parts.get(slot) for slot in (uses or ()) if slot not in roles]

    @staticmethod
    def _counters(counters, parts):
        """The model's counters, then those the round's parts name (round_counters), each once."""
        from .observe import unwrap
        found = list(counters)
        for part in parts:
            names = getattr(unwrap(part), "round_counters", None) if part is not None else None
            if names is None:
                continue
            if isinstance(names, str) or not all(isinstance(name, str) and name for name in names):
                raise PluginError(f"{type(unwrap(part)).__name__}'s round_counters is a tuple of counter names, not "
                                  f"{names!r}")
            found += list(names)
        return tuple(dict.fromkeys(found))

    def _parts(self):
        """Every part of the round once (a part in two roles is called once per hook): the driver's own, the model's
        extra parts, and the plugins of the slots the round uses that the driver holds in no role (an experts plugin
        with a cache of its own takes part without the model registering it)."""
        from .observe import unwrap
        found = {}
        parts, uses, _ = self._checked
        for part in (self.model, self.sampler, self.drafter, self.head, self.verifier, *(p for p, _ in self.pools),
                     *self.extra_parts, *self._used(parts, uses)):
            if part is not None:
                found.setdefault(id(unwrap(part)), part)
        return list(found.values())

    @property
    def predicts(self):
        """Whether the round's drafter drafts from a request's predicted reply (bind's prediction): its seed takes
        `prediction` and `outputs`."""
        seed = _method(self.drafter, "seed")
        return seed is not None and _takes(seed, "prediction") and _takes(seed, "outputs")

    # Slots ----------------------------------------------------------------------------------------------------------

    def bind(self, slot, sequence, frontier, token, allowance, capacity, *, stops=(), continuation=(), params=None,
             session=None, tokens=None, outputs=1, follow=None, logprobs=False, width=None, prediction=None):
        """Round slot `slot` decodes `sequence` from here (start_row's frontier, token, allowance, outputs, stops,
        continuation, follow: a replay or forced row, which needs the chain accept, and logprobs: its request asks for
        log-probabilities): every pool binds it (a KV pool reserves its pages up to `capacity` positions: the prompt,
        the output limit and the widest round), `tokens` (the sequence's tokens at positions 0 .. frontier: the prompt,
        the outputs so far, the pending token last) seed every pool and the drafter that have seed(slot, tokens), the
        sampler stages its rules (`params`, select()'s), the drafter binds it where it keeps state of its own, and
        Core's native rounds run `session` in the slot. `width`: the row's own width (start_row's; 0 for a request that
        does not draft), which the chain accept applies. `prediction`: the tokens of the reply the request predicts
        (StepRequest.prediction; None: none), which a drafter whose seed takes them drafts from (self.predicts,
        draft:prediction); any other round leaves them unread, and the target verifies every draft either way."""
        if width is not None and int(width) < self.widest and self._accepts:
            raise ValueError("a row of its own width is accepted by the chain: the selection's verifier accepts on the "
                             "device (a tree)")
        if follow is not None and self._accepts:
            raise ValueError("a row that follows its continuation is accepted by the chain: the selection's verifier "
                             "accepts on the device (a tree)")
        self.start_row(slot, frontier, token, allowance, stops, continuation, outputs, follow, logprobs, width)
        for pool, arguments in self.pools:
            pool.bind(slot, sequence, capacity) if arguments is None or arguments >= 3 else pool.bind(slot, sequence)
        bind = _method(self.drafter, "bind")
        if bind is not None:
            bind(slot, sequence)
        if tokens is not None:
            tokens = [int(t) for t in tokens]
            if len(tokens) != frontier + 1 or tokens[-1] != int(token):
                raise ValueError("tokens are the sequence's positions 0 .. frontier, the pending token last")
            for pool, _ in self.pools:
                seed = _method(pool, "seed")
                if seed is not None:
                    seed(slot, tokens)
            seed = _method(self.drafter, "seed")
            if seed is not None and prediction and self.predicts:
                seed(slot, tokens, prediction=[int(t) for t in prediction], outputs=int(outputs))
            elif seed is not None:
                seed(slot, tokens)
        stage = _method(self.sampler, "stage")
        if params is not None and stage is not None:
            stage(slot, params)
        self.bound[slot] = (sequence, capacity, session, params)
        if self.native is not None and session is not None:
            self.native.bind(slot, session)

    def unbind(self, slot):
        """Round slot `slot` holds no sequence: it emits nothing, and every pool lets it go."""
        self.release(slot)
        for pool, _ in self.pools:
            pool.unbind(slot)
        unbind = _method(self.drafter, "unbind")
        if unbind is not None:
            unbind(slot)
        self.bound.pop(slot, None)
        if self.native is not None:
            self.native.unbind(slot)

    def grow(self, slot, capacity):
        """Slot `slot`'s sequence takes its KV pages up to `capacity` positions now, past bind's: a model that admits
        on actual use (crit_core.batch.UsePages, preemption by replay) binds a slot to what its sequence holds and its
        next round, and grows it between rounds as its rows do, so no round writes past its pages. A capacity at or
        below the slot's leaves it. Outside a capture."""
        sequence, held, session, params = self.bound[slot]
        if capacity <= held:
            return
        for pool, arguments in self.pools:
            if arguments is None or arguments >= 3:
                grow = _method(pool, "grow")
                if grow is None:
                    raise ValueError(f"{type(pool).__name__} binds round slots to a capacity it cannot grow")
                grow(slot, capacity)
        self.bound[slot] = (sequence, capacity, session, params)

    def move(self, source, target):
        """The sequence in slot `source` moves to slot `target` (empty), so the decoding rows stay at the front."""
        sequence, capacity, session, params = self.bound[source]
        super().move(source, target)
        for pool, arguments in self.pools:
            if _method(pool, "move") is not None:
                pool.move(source, target)
            else:
                pool.unbind(source)
                pool.bind(target, sequence, capacity) if arguments is None or arguments >= 3 else \
                    pool.bind(target, sequence)
        stage = _method(self.sampler, "stage")
        if params is not None and stage is not None:
            stage(target, params)
        move = _method(self.drafter, "move")
        if move is not None:
            move(source, target)
        del self.bound[source]
        self.bound[target] = (sequence, capacity, session, params)
        if self.native is not None:
            self.native.unbind(source)
            if session is not None:
                self.native.bind(target, session)

    @property
    def masks(self):
        """Whether the rounds mask a constrained request's slot by its allowed set (the sampler's stage_mask), so a
        model plugin may bind constrained requests (plain, width 0) and Core runs them natively."""
        return _method(self.sampler, "stage_mask") is not None

    def stage_allowed(self, slot, allowed):
        """The allowed set (crit_plugins.Allowed) of the next token of the constrained request in slot `slot`, in the
        sampler's round buffers on the rounds' stream: Core's step engine calls it between rounds (NativeRounds'
        stage), after the request's matcher took the last round's token. The slot's params keep it, so a move()
        stages it in the target slot."""
        sequence, capacity, session, params = self.bound[slot]
        self.bound[slot] = (sequence, capacity, session, {**(params or {}), "allowed": allowed})
        stream = getattr(self, "_native_stream", None)
        if stream is not None and self.device.type == "cuda":
            with self.torch.cuda.stream(stream):
                self.sampler.stage_mask(slot, allowed)
        else:
            self.sampler.stage_mask(slot, allowed)

    # The round ------------------------------------------------------------------------------------------------------

    def _draft(self, view):
        if self.drafter is not None:
            self.drafter.draft(view, self.head, self.sampler)

    def _verify(self, view):
        rows, width = view.rows, view.width
        inputs = self.batch.columns(rows, width)   # written in place: fill copies nothing
        inputs[:, 0] = view.pending
        if width:
            # A cut draft (-1: no prediction matches it, so nothing past it is kept) is token 0 in the batch: the
            # model looks every column up, and a lookup inside a capture cannot check its ids.
            self.torch.clamp(view.drafts[:, :width], min=0, out=inputs[:, 1:])
        if view.total is None:
            view.batch = self.batch.fill(rows, width, view.frontier, inputs)
        else:   # a packed round: each row's first view.counts columns, view.total tokens (RoundBatch.fill_packed)
            view.batch = self.batch.fill_packed(rows, width, view.frontier, inputs, view.counts, view.total)
        logits = self._logits = self.model.verify(view, view.batch)
        if tuple(logits.shape[:2]) != (rows, width + 1) or logits.dim() != 3:
            raise ValueError(f"verify returns the logits of every column, [{rows}][{width + 1}][vocabulary] (a packed "
                             f"round's through RoundBatch.unpack), not {list(logits.shape)}")
        if NONFINITE in view.counter_names:
            # The engine counts the columns whose logits hold a NaN or +inf (a row's largest value is then not
            # finite): Core fails a request that saw one, since its tokens are not the model's. A packed round counts
            # the columns it verified.
            bad = ~self.torch.isfinite(logits.float().amax(-1))
            if view.total is not None:
                bad = bad & (self.columns[None, :width + 1] < view.counts[:, None])
            view.counter(NONFINITE).add_(bad.sum(1))
        if view.mode in ("greedy", "sampled"):
            laws = view.draft_laws if view.mode == "sampled" else None
            found = self.sampler.predictions_device(view, logits, laws)
            written = view.predictions[:, :width + 1]
            # A sampler that wrote view.predictions in place returns that slice (no copy: at one row narrower than the
            # widest, a view of it has other strides over the same elements, which copy_ refuses).
            if found is not None and found.data_ptr() != written.data_ptr():
                written.copy_(found.reshape(rows, width + 1))

    def _scored(self, view):
        """Each emitted token's log-probability (and ranked alternatives) in emitted order, after the accept: emitted
        token j was predicted by column j of a chain, by node view.tree_path[j] of a tree (its verifier sets the path),
        whose logits rows are gathered into emitted order. The sampler's logprobs_device computes them where it has it;
        otherwise the driver does: torch's FP32 log_softmax (a model's step and score arithmetic) in Core's tie
        order. Past n_emitted the values
        are of token 0 and Core reads none of them. A plain-form round (view.logprobs None) scores nothing."""
        if view.logprobs is None or self._logits is None:
            return
        width, logits = view.width, self._logits
        chosen = view.emitted[:, :width + 1].clamp(min=0)
        if view.tree_path is not None:
            index = view.tree_path[:, :width + 1].clamp(min=0)
            logits = logits.gather(1, index[..., None].expand(-1, -1, logits.shape[-1]))
        given = _method(self.sampler, "logprobs_device")
        if given is not None:
            given(view, logits, chosen)
            return
        values = logits.float().log_softmax(-1)
        view.logprobs[:, :width + 1] = values.gather(2, chosen[..., None]).squeeze(2)
        if self.top:
            # Core's ranking: higher first, the lower id first among equals (a stable sort, not topk's tie order).
            ranked, order = values.sort(dim=-1, descending=True, stable=True)
            view.top_ids[:, :width + 1] = order[..., :self.top]
            view.top_logprobs[:, :width + 1] = ranked[..., :self.top]

    def _accept_view(self, view):
        if self._accepts:
            self.verifier.accept_device(view)   # writes n_emitted, n_matched and emitted; the driver advances
        else:
            self._accept(view.rows, view.width, view.limit)

    def _chain_accepts(self):
        return not self._accepts

    def _start(self, view):
        for part in self._parts():
            start = _method(part, "start_round")
            if start is not None:
                start(view)

    def _commit(self, view):
        commit = _method(self.model, "commit_round")
        if commit is not None:
            commit(view)
        for pool, _ in self.pools:
            pool.commit_round(view)
        for part in (self.drafter, self.head):
            commit = _method(part, "commit_round")
            if commit is not None:
                commit(view)

    def _counted(self, view):
        for part in self._parts():
            count = _method(part, "count_round")
            if count is not None:
                count(view)

    def _recommit(self, rows, width, mode, logprobs, total=None):
        # A replayed graph's round left the batch's host attributes at the last eager fill: refill it as the round
        # had it (its tokens, which the round wrote in the batch's own buffer, and its start's frontier) before the
        # pools read it again. A commit reads the round's inputs as [rows][width + 1] (columns_t), the same in a packed
        # round (whose packed tokens live apart from that buffer).
        view = self._kept_view(rows, width, mode, logprobs, total)
        view.batch = self.batch.fill(rows, width, self.start["frontier"], self.batch.columns(rows, width))
        self._commit(view)

    def _reset(self):
        for part in self._parts():
            reset = _method(part, "reset_capture")
            if reset is not None:
                reset()

    def _problems(self):
        """Why the selection cannot run inside a captured round, asked again (a plugin's round_problems() reads its
        configuration as it is now)."""
        parts, uses, drafts = self._checked
        return [] if parts is None else round_problems(parts, uses, drafts=drafts)

    def _packed_problems(self):
        """Why the round's verify cannot run packed rows (the module's docstring, Packed rounds), each naming its
        part: a verifier that accepts on the device (a tree keeps its own packing), a slot the model's verify calls
        whose plugin provides no packed:<slot> or says why through round_problems(packed=True), and the model's own
        round_problems(packed=True)."""
        from .observe import unwrap
        found = []
        if self._accepts:
            found.append(f"{type(unwrap(self.verifier)).__name__} accepts on the device (a draft tree), and trees keep "
                         "their own packing")
        parts, uses, _ = self._checked
        if parts is not None:
            found += packed_problems(parts, uses)
        ask = _method(unwrap(self.model), "round_problems")
        if ask is not None and _takes(ask, "packed"):
            name = parts.plugin("model") if parts is not None and callable(getattr(parts, "plugin", None)) else None
            found += [f"{name or type(unwrap(self.model)).__name__} (the model) cannot verify packed rows: {reason}"
                      for reason in _reasons(ask(packed=True), name or "the model")]
        return found

    def _refuse(self):
        self.problems = self._problems()
        if self.problems:
            raise RoundsRefused("the round cannot be captured: " + "; ".join(self.problems))

    def capture(self, rows, width, mode, total=None):
        graphs = super().capture(rows, width, mode, total)
        self._plan()
        return graphs

    def _plan(self):
        """The device memory the captures took so far, planned through the placement plugin (the entry
        "rounds:captures"), so Core's loader counts it among the engine's planned bytes."""
        if self._placement is None or self.captured_bytes <= self._planned:
            return
        grown = self.captured_bytes - self._planned
        free = self.torch.cuda.mem_get_info(self.device)[0]
        placed = self._placement.plan({"rounds:captures": grown}, {"device": free + grown, "host": 0})
        if placed.get("rounds:captures") != "device":
            raise RoundsRefused("the placement plugin put the captured rounds' memory off the device")
        self._planned = self.captured_bytes

    def _check(self, rows, width, mode):
        super()._check(rows, width, mode)
        if mode == "sampled" and not self.sampled and width:
            raise ValueError("sampled rounds keep each draft's law: build the driver with sampled=True")

    # Core's native rounds -------------------------------------------------------------------------------------------

    def native_rounds(self, library, widths, mode="greedy"):
        """Core's native rounds (SpeculativeRounds.native_rounds) over graphs captured here for every width named,
        or None when the selection cannot run inside a captured round (self.problems) or the device is no GPU: the
        model then decodes every row through step(), recorded as a fallback with the problems (record_plain_steps). With an adaptive width policy every width of the driver's is
        captured for each row count given one, and a policy that weighs round times (RateWidth) gets the captured
        rounds' times (calibrate()). Each round is captured in each of the driver's forms. Core opens them before any
        request, so no slot is bound yet; bind() binds each session for Core from then on."""
        self.problems = self._problems()
        if self.device.type != "cuda":
            return None
        if self.problems:
            from .policy import record_plain_steps
            record_plain_steps("rounds", self.problems)
            return None
        if captures() == "background" and not self.packed:
            return self._native_later(library, widths, mode)
        for rows, width in self._native_graphs(widths):
            if any((rows, width, mode, logprobs) not in self.graphs for logprobs in self.forms):
                self.capture(rows, width, mode)
        if self.packed:
            self.pack_rounds(mode, widths)   # calibrates the rectangular rounds too
        elif _method(self.width_policy, "set_costs") is not None:
            self.calibrate(mode)   # a policy weighing the rounds' times gets them before the first round
        self.warmed = self.warm(mode)   # the rounds a model's step() may launch without a graph, compiled now
        self.native = super().native_rounds(library, widths, mode)
        if self.native is not None:   # Core launches them: the loader counts their runs as the captures' calls
            self.native.captured_slots = sorted({slot for key, slots in self.graph_calls.items() if key[2] == mode
                                                 for slot in slots})
        return self.native


    # Captures of the model's own the rounds' thread runs after theirs, each under the guard (a prompt chunk's graph:
    # PromptGraphs.capture), where the model left them for later (captures() "background").
    later_work = ()

    def _native_later(self, library, widths, mode):
        """native_rounds() with its captures after the engine opened (captures() "background"): the rounds open held,
        with no graph, and a thread of their own captures each round once the step engine gives it its guard
        (NativeRounds.later: the engine's callbacks wait while one captures), then calibrates and warms as
        native_rounds() does, gives Core the graphs and releases the rounds. A capture that fails leaves them held:
        every decode step then runs through step(), as without native rounds."""
        self.native = SpeculativeRounds.native_rounds(self, library, widths, mode, pending=True)
        if self.native is None:
            return None
        self.native.hold()
        stopping = threading.Event()
        torch, device = self.torch, self.device

        def run(guard, after):
            try:
                captured(guard)
            finally:
                if after is not None and not stopping.is_set():
                    try:
                        after()
                    except Exception as error:  # noqa: BLE001 - the engine serves all the same
                        print(f"crit: the load's work after the engine opened failed ({type(error).__name__}: "
                              f"{error})", file=sys.stderr, flush=True)

        def captured(guard):
            started = time.perf_counter()
            try:
                torch.cuda.set_device(torch.device(device).index or 0)   # this thread's device: the engine's
                for rows, width in self._native_graphs(widths):
                    if stopping.is_set():
                        return
                    with guard():
                        if any((rows, width, mode, logprobs) not in self.graphs for logprobs in self.forms):
                            self.capture(rows, width, mode)
                # The model's own captures left for later (prompt chunks), while the rounds are still held: Core
                # launches no native round meanwhile, which a capture in global mode would break (each under the
                # guard, as every step is)
                for work in list(self.later_work):
                    if stopping.is_set():
                        return
                    try:
                        with guard():
                            work()
                    except Exception as error:  # noqa: BLE001 - what it would have captured runs eager
                        print(f"crit: a capture after the engine opened failed ({type(error).__name__}: {error}); "
                              "what it would have captured runs eager", file=sys.stderr, flush=True)
                with guard():
                    if stopping.is_set():
                        return
                    if _method(self.width_policy, "set_costs") is not None:
                        self.calibrate(mode)
                    self.warmed = self.warm(mode)
                    graphs = {logprobs: {(rows, width): graph.raw_cuda_graph_exec()
                                         for (rows, width, graph_mode, form), graph in self.graphs.items()
                                         if graph_mode == mode and form == logprobs} for logprobs in self.forms}
                    self.native.reopen(graphs[False], graphs.get(True))
                    self.native.captured_slots = sorted({slot for key, slots in self.graph_calls.items()
                                                         if key[2] == mode for slot in slots})
                    self.native.release()
                print(f"crit: native rounds ready, {len(self.graphs)} graphs and {len(self.later_work)} more captured "
                      f"after the engine opened in "
                      f"{time.perf_counter() - started:.1f} s", file=sys.stderr, flush=True)
            except BaseException as error:  # noqa: BLE001 - the rounds stay held; step() serves every decode step
                self.native_failed = f"{type(error).__name__}: {error}"
                print(f"crit: the round captures after the engine opened failed ({self.native_failed}); decode steps "
                      "run through step()", file=sys.stderr, flush=True)

        def later(guard, after=None):
            thread = threading.Thread(target=run, args=(guard, after), name="crit round captures", daemon=True)
            self.native.stop = lambda: (stopping.set(), thread.join())
            thread.start()
        self.native.later = later
        return self.native


class TokenRing:
    """The last `size` tokens of each round slot's sequence before its pending token, on the device: for inputs a model
    computes inside a captured round from the tokens before each column (hashed n-gram ids, a token history), which its
    verify reads with windows(). A pool of the round (Rounds' pools): bind() empties a slot (every entry `fill`), seed()
    gives it the sequence's tokens (Rounds.bind's tokens: positions 0 .. frontier, the pending token last, which the
    ring leaves out), and each round keeps the inputs of the columns it accepted (commit_round, from the round's start:
    a truncation's second commit gives the same window). Every buffer is allocated once; windows() and commit_round are
    capture-safe."""

    def __init__(self, rows, size, device, fill=-1):
        import torch
        if rows < 1 or size < 1:
            raise ValueError("a token ring holds one row or more of one token or more")
        self.torch, self.size, self.fill = torch, int(size), int(fill)
        self.ring = torch.full((rows, self.size), self.fill, dtype=torch.long, device=device)
        self.start = self.ring.clone()
        self.offsets = torch.arange(self.size, dtype=torch.long, device=device)

    def bind(self, slot, sequence, capacity=None):
        self.ring[slot].fill_(self.fill)

    def seed(self, slot, tokens):
        """The sequence's tokens at positions 0 .. frontier (host ints, the pending token last): the ring holds the
        last `size` before the pending one."""
        tokens = list(tokens)[:-1][-self.size:]
        self.ring[slot].fill_(self.fill)
        if tokens:
            self.ring[slot, self.size - len(tokens):] = self.torch.tensor(tokens, dtype=self.torch.long)

    def unbind(self, slot):
        self.ring[slot].fill_(self.fill)

    def move(self, source, target):
        self.ring[target] = self.ring[source]
        self.ring[source].fill_(self.fill)

    def start_round(self, view):
        self.start[:view.rows] = self.ring[:view.rows]

    def commit_round(self, view):
        rows = view.rows
        inputs = view.batch.columns_t   # the round's [rows][width + 1] inputs, a packed round's too
        joined = self.torch.cat([self.start[:rows], inputs], dim=1)
        self.torch.gather(joined, 1, self.offsets[None, :] + view.n_emitted[:, None], out=self.ring[:rows])

    def windows(self, tokens, count):
        """[rows, k, count]: for each of `tokens` ([rows, k], the inputs that follow each row's ring: a round's columns,
        a draft step's token), the `count` tokens ending at it (count - 1 of history, `fill` before the sequence's
        start); count at most size + 1. A packed round's tokens' windows are its columns' (batch.columns_t), packed
        (batch.pack)."""
        if not 1 <= count <= self.size + 1:
            raise ValueError(f"windows of 1 to {self.size + 1} tokens")
        rows = tokens.shape[0]
        joined = self.torch.cat([self.ring[:rows, self.size - (count - 1):], tokens], dim=1)
        return joined.unfold(1, count, 1)


__all__ = ["CONTEXT_BUCKETS", "FORMS", "HEAD", "MODES", "WIDTH_POLICIES", "FixedWidth", "LoadWidth", "RateWidth",
           "RoundClock", "context_bucket", "RoundView", "Rounds", "RoundsRefused",
           "SpeculativeRounds", "StepWidth", "TokenRing", "capture_stream", "capture_workspaces", "round_fact",
           "packed_fact", "packed_problems", "round_problems", "width_policy"]
