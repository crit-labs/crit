"""A prompt step's budget: the rows a prompt chunk may take so that a step ends within the run's bound, learned from
the steps the engine runs, not fixed by a fit at load.

Core cancels a request between steps, and crit serve retires an engine whose cancel does not settle within its grace
(GRACE: one second): every prompt step must end well inside it, at every depth the engine serves. A model plugin that
chunks its prompts asks the engine's budget for a chunk's rows instead of sizing chunks itself:

    budget = context.steps.budget(chunk, prior=costs)   # in the model's factory: Core's LoadContext holds the budgets
    rows = budget.rows(position)        # the rows a prompt chunk that starts at `position` may take
    budget.ran(rows, position)          # in step(): this step ran such a chunk (each prompt chunk of the step)

Core's step engine times every step that ran prompt rows and tells the budgets (Steps.observe): on a GPU by two events
on its stream around the step's work, since a step returns with its work queued and the host's clock would put what a
prompt's earlier chunks still had to do in the step that waits for them. The model's
calibration at load (`prior`: {c, a, b}, three timed steps on zeroed KV) gives the form

    seconds = c + a * rows + b * rows * (position + rows)

and the budget corrects it by depth: per BUCKET positions it keeps the ratio of what the engine's steps there took to
what the form predicted (slower steps taken at once, faster ones averaged in, FOLLOW of each), and a chunk is sized by
the form times its depth's ratio (the nearest shallower depth's where none ran yet). So a step at a depth, a cache
state or a load the calibration never saw is measured as it runs, the next chunk at that depth is sized by what such
steps took, and a deep step that ran past the bound shrinks the deep chunks, never the shallow ones.

Where a prompt chunk's boundaries change its rows' bits (the engine asks prompt rows below row-exact: a GEMM whose
order follows the row count, a recurrence's two prompt paths), the spans must not depend on what ran before:
`adaptive` False keeps the prior's spans, and the budget still counts the steps that ran past the bound (facts'
`over_bound`), which the serving checks read. A model whose chunk runs over several of Core's steps (`units`: a pass
through its layers, a step a layer) says how many units a step ran (ran(..., units=)).

Each chunk's span is a multiple of QUANTUM rows (few distinct shapes), at most the model's prefill chunk, and within
`room` device bytes, a step taking the `fixed` bytes it needs whatever its rows and `row` bytes for each (or `per_row`, the
most a row took, alone), where those are given.

On a host whose GPU watchdog resets a GPU after a long step (Windows' TDR, native or WSL: `limit`,
crit_core.machine.step_time_limit(), which Steps.budget passes), no span is predicted to pass the limit, whether the
budget adapts or not: a span is predicted there at what the steps took over what the form said, learned per depth
in both modes (guard_ratio: the most seen at its depth or shallower, and where deeper steps took relatively longer,
that growth carried on to depths not run yet), and shortened until it fits. A reset loses the device until the machine restarts, so
an engine whose chunk boundaries change its rows' bits takes the shorter span too, and the facts count it
(`guarded`).
"""
import time
from collections import deque

# The step contract a model plugin states in its info ("step_contract"): 3, Core decides the engine's lanes, its
# waiting places, the prompt spans' bound, the activation reserve planned before Core measures its step arena and
# when cached device memory goes back (Steps; docs/PLUGINS.md#step-settings); the model plugin declares what it can
# take in its manifest (`steps`: the most lanes and waiting places, Steps.capable), and a configuration's option
# bounds them only where it names one (CORE, the options' default, leaves each to Core). 2: the model's options sent
# Core's values as bounds of their own; 1 (none stated): the model chose them itself, and Core still applies its
# runtime's cap over its info.
CONTRACT = 3
CORE = -1              # a model option's value that leaves the setting to Core (the options' default, contract 3)
LANES = 4              # the requests stepped at once where the model plugin bounds them no lower
PENDING = 2            # the requests that wait for a lane beside them, where the model bounds them no lower
ACTIVATIONS = 768 << 20   # the device bytes planned for a step's activations before Core measures its step arena
QUANTUM = 32           # spans are multiples of this many rows: few distinct shapes, the attention reader's tiles, the
                       # recurrence kernels' chunks (a prompt cut there keeps its rows' bits)
GRACE = 1.0            # the cancel grace in seconds, which crit serve's cancellation uses: a prompt step ends inside it
CHUNK = 512            # the shortest prefill chunk Core chooses
CHUNKS = (512, 1024, 2048, 4096)   # the prefill chunks Core chooses among (chosen_chunk)
CHUNK_HELD = 256 << 20   # the most device bytes the rows of a chunk past CHUNK take in pools that hold a chunk for every
                       # sequence (sliding windows' rings), whether or not a prompt runs
CHUNK_TIMED = 2048     # the most rows the calibration runs to choose one: the form carries its costs further
STALL = 0.3 * GRACE    # the most seconds the calibration may give a chosen chunk's step at position 0: what a cancel, or
                       # a reply decoding beside a long prompt, waits for
CHUNK_SHARE = 1 / 24   # the most of the device's memory a chosen chunk's step takes, and
CHUNK_ROOM = 1 / 4     # of what is free once the model and its pools are made (captured chunks hold as much again)
PASS_TOKENS = 8192     # the prompt a layer-by-layer pass is timed on, chunk by chunk (passed_chunks)
PASS_GAIN = 1.1        # a pass takes a longer chunk that computes it at least this much faster and
PASS_SHARE = 1 / 48    # whose temporaries add at most this share of the device's memory: the experts' cache gives them
SECONDS = 0.75 * GRACE   # the default bound of a prompt step: a quarter of the grace for what the fit does not see
BUCKET = 8192          # the depth a ratio holds for: positions [k * BUCKET, (k + 1) * BUCKET)
FOLLOW = 0.5           # a faster step's share of its depth's ratio: half the latest step, half what was learned


class StepBudget:
    """The rows of a prompt chunk by the position it starts at (the module's description)."""

    def __init__(self, chunk, prior=None, seconds=SECONDS, room=None, per_row=0.0, deepest=0, units=1,
                 adaptive=True, limit=None, fixed=0.0, row=None):
        self.chunk, self.seconds, self.room = int(chunk), float(seconds), room
        self.per_row, self.deepest, self.units = float(per_row or 0.0), int(deepest), max(1, int(units))
        # per_row alone is an upper bound, which the model plugins of packages made before `fixed` and `row` read
        self.fixed, self.row = float(fixed or 0.0), self.per_row if row is None else float(row)
        self.adaptive = bool(adaptive)
        self.prior = None if prior is None else {k: float(prior[k]) for k in ("c", "a", "b")}
        self.costs = None if prior is None else dict(self.prior)
        self.ratios = {}       # {depth bucket: what steps there took over what the form predicted}
        self._step = []        # the chunks the step in flight ran: (rows, position, units)
        self.observed = 0      # the steps that ran prompt chunks and were timed
        self.over_bound = 0    # of them, those that took longer than the bound
        self.slowest = 0.0     # the most seconds one took
        self.limit = None if limit is None else float(limit)   # the seconds no step may take: the GPU watchdog's
        self.seen = {}         # {depth bucket: the most a step there took over the form}: the guard's (guard_ratio)
        self.guarded = 0       # the spans the guard shortened
        self._rows = {}

    # -- the spans ------------------------------------------------------------------------------------------------------
    def predicted(self, rows, position):
        """The seconds a step that runs a chunk of `rows` rows at `position` takes, a unit of it: the form times what
        the engine's steps at that depth took over it (ratio)."""
        return self._form(rows, position) * self.ratio(position) / self.units

    def _form(self, rows, position):
        c = self.costs
        return c["c"] + c["a"] * rows + c["b"] * rows * (position + rows)

    def bytes(self, rows):
        """The device bytes a step that runs a chunk of `rows` rows takes; 0 without a calibration of them."""
        return self.fixed + self.row * rows

    def rows_in(self, nbytes):
        """The rows whose step takes at most `nbytes` of the device; None without a calibration of them."""
        if not self.per_row:
            return None
        left = nbytes - self.fixed   # `row` is 0 where a full chunk took no more than a short one
        return max(0, int(left // self.row)) if self.row else self.chunk if left >= 0 else 0

    def ratio(self, position):
        """What the engine's steps at `position`'s depth took over what the form predicted: the depth's own, else the
        nearest shallower depth's that ran, else 1."""
        bucket = int(position) // BUCKET
        if bucket in self.ratios:
            return self.ratios[bucket]
        shallower = [b for b in self.ratios if b < bucket]
        return self.ratios[max(shallower)] if shallower else 1.0

    def guard_ratio(self, position):
        """What the watchdog guard takes a step at `position` to take over the form: the most the steps at its depth or
        shallower took (the most at any depth where none ran that shallow, 1 where none ran); where two depths or more
        ran and the deeper took relatively longer, the line through them carried on to this depth where that is more
        (a deep step's cache misses grow with depth: a depth not run yet must not be judged by a shallower one)."""
        if not self.seen:
            return 1.0
        bucket = int(position) // BUCKET
        shallower = {b: r for b, r in self.seen.items() if b <= bucket}
        if not shallower:
            return max(self.seen.values())
        found = max(shallower.values())
        if len(self.seen) >= 2:
            points = sorted(self.seen.items())
            mean_b = sum(b for b, _ in points) / len(points)
            mean_r = sum(r for _, r in points) / len(points)
            spread = sum((b - mean_b) ** 2 for b, _ in points)
            slope = sum((b - mean_b) * (r - mean_r) for b, r in points) / spread
            if slope > 0:
                found = max(found, mean_r + slope * (bucket - mean_b))
        return found

    def rows(self, position):
        """The span at `position`: the prefill chunk without a fit; else the longest span (the chunk less a multiple
        of QUANTUM, QUANTUM at least) within the room whose predicted time is within the bound. Where none is, the
        span that prefills fastest by the fit, among those predicted to end inside the cancel grace where any does."""
        if self.costs is None:
            return self.chunk
        key = position // QUANTUM
        found = self._rows.get(key)
        if found is None:
            found = self._rows[key] = self._guard(self._span(position), position)
        return found

    def _guard(self, span, position):
        """`span`, or the longest shorter one (QUANTUM rows less at a time) predicted within `limit` at the guard's
        ratio (guard_ratio, or the depth's own ratio where more); the shortest where none is."""
        if self.limit is None or self.costs is None:
            return span
        ratio = max(self.guard_ratio(position), self.ratio(position))

        def guarded(rows):
            return self._form(rows, position) * ratio / self.units
        if guarded(span) <= self.limit:
            return span
        shorter = list(range((span - 1) // QUANTUM * QUANTUM, QUANTUM - 1, -QUANTUM)) or [span]
        found = next((rows for rows in shorter if guarded(rows) <= self.limit), shorter[-1])
        self.guarded += 1
        return found

    def _span(self, position):
        spans = list(range(self.chunk, QUANTUM, -QUANTUM)) + [min(self.chunk, QUANTUM)]   # longest first
        roomy = [r for r in spans if self.room is None or self.bytes(r) <= self.room] or spans[-1:]
        within = [r for r in roomy if self.predicted(r, position) <= self.seconds]
        if within:
            return within[0]
        if len(roomy) == 1:
            return roomy[0]
        graceful = [r for r in roomy if self.predicted(r, position) < GRACE] or roomy
        return max(graceful, key=lambda r: (r / max(self.predicted(r, position), 1e-12), r))

    def stop(self, position):
        """The position a prompt chunk starting at `position` does not pass (crit_core.batch.step_item's stop)."""
        return position + self.rows(position)

    def prefill_seconds(self, start, stop):
        """The seconds prefilling positions [start, stop) takes, chunk by chunk as rows() spans them, each at what the
        steps at its depth took over the form (predicted): what a prompt cache weighs a copy of those positions'
        state against. None without a fit (no calibration to predict from)."""
        if self.costs is None:
            return None
        position, total = int(start), 0.0
        while position < stop:
            rows = min(self.rows(position), int(stop) - position)
            total += self.predicted(rows, position) * self.units
            position += rows
        return total

    # -- the loop: what the steps took ----------------------------------------------------------------------------------
    def ran(self, rows, position, units=None):
        """The model ran a prompt chunk of `rows` rows at `position` in the step in flight (`units`: of its units,
        all by default)."""
        if int(rows) > 0:
            self._step.append((int(rows), int(position), self.units if units is None else max(1, int(units))))

    def taken(self):
        """The chunks the step in flight ran, for the observe() that tells what it took."""
        chunks, self._step = self._step, []
        return chunks

    def observe(self, seconds, chunks=None):
        """Core: the step in flight (or the one that ran `chunks`, taken() then) took `seconds`. Where the budget adapts, the ratio of its deepest chunk's depth
        moves toward what the step took over what the form predicted for its chunks, and the spans are sized again;
        a step past the bound is counted either way. A step of short chunks alone (a prompt's last tokens, under half
        its depth's span) teaches no ratio, to the spans or to the guard: what it takes beside its rows (an allocation,
        a path's first run) is many times its form and says nothing of a whole chunk's."""
        chunks = self.taken() if chunks is None else chunks
        if not chunks:
            return
        self.observed += 1
        self.slowest = max(self.slowest, float(seconds))
        if seconds > self.seconds:
            self.over_bound += 1
        if self.costs is None or all(2 * r < self.rows(p) for r, p, _ in chunks):
            return
        units = max(u for _, _, u in chunks)
        whole = float(seconds) * self.units / units   # the step's chunks through every unit
        c = self.costs
        form = c["c"] + sum(c["a"] * r + c["b"] * r * (p + r) for r, p, _ in chunks)
        if form <= 0:
            return
        found = whole / form
        bucket = max(p for _, p, _ in chunks) // BUCKET
        if self.limit is not None and found > self.seen.get(bucket, 0.0):   # the guard learns in both modes
            self.seen[bucket] = found
            self._rows.clear()
        if not self.adaptive:
            return
        known = self.ratios.get(bucket)
        # A step slower than its depth's ratio said sets the ratio: an average remembering the faster steps would size
        # the next chunk past the bound again. A faster one is averaged in, so one quick step does not grow them.
        self.ratios[bucket] = found if known is None or found > known else known + FOLLOW * (found - known)
        self._rows.clear()

    def facts(self):
        """The spans for the engine's facts: the load's calibration (costs) and the ratio per depth the steps taught,
        the steps timed and those past the bound, the slowest, and the span and its predicted seconds at position 0
        and at the deepest position."""
        if self.costs is None:
            return {"rows": self.chunk, "calibrated": False, "observed": self.observed, "over_bound": self.over_bound}
        found = {"rows": self.chunk, "calibrated": True, "seconds": self.seconds, "costs": self.costs,
                 "adaptive": self.adaptive, "observed": self.observed,
                 "ratios": {b * BUCKET: round(r, 3) for b, r in sorted(self.ratios.items())},
                 "over_bound": self.over_bound, "slowest_seconds": round(self.slowest, 4),
                 **({"room_bytes": int(self.room)} if self.room is not None else {}),
                 **({"row_bytes": int(self.row)} if self.per_row else {}),
                 **({"fixed_bytes": int(self.fixed)} if self.fixed else {}),
                 **({} if self.units == 1 else {"units": self.units}),
                 **({} if self.limit is None else {"limit_seconds": self.limit, "guard_ratios": {b * BUCKET: round(r, 3) for b, r in sorted(self.seen.items())},
                                                   "guarded": self.guarded})}
        steps = {position: (self.rows(position), self.predicted(self.rows(position), position))
                 for position in sorted({0, self.deepest})}
        found["steps"] = [{"position": p, "rows": r, "seconds": float(f"{s:.4g}"),
                           "tokens_per_second": float(f"{r / max(s * self.units, 1e-12):.4g}")}
                          for p, (r, s) in steps.items()]
        if any(s > self.seconds for _, s in steps.values()):
            found["over_budget"] = (f"a prompt step is predicted to take {max(s for _, s in steps.values()):.2f} s, "
                                    f"{self.costs['c']:.2f} s of it whatever its span: no span meets the bound "
                                    f"{self.seconds:g} s, so spans are the ones that prefill fastest")
        return found


def fit(timings, peaks):
    """The cost model of three timed prompt steps {(rows, position): seconds} (rows r1 < r2 at position 0, r2 at
    position p > 0) and their peaks {rows: bytes}: {c, a, b, m} (StepBudget's prior: seconds = c + a * rows + b *
    rows * (position + rows); m the most bytes a row took), each rounded to four significant figures so a recorded
    decision reads back as it was written. Peaks of two row counts that show a part a step takes whatever its rows
    (a workspace) give it as `f`, with `r` the bytes of a further row: a short step's bytes a row (m), carried to a
    full chunk, are several times what the chunk takes."""
    (r1, _), (r2, _), (_, p) = sorted(timings, key=lambda k: (k[1], k[0]))
    t1, t2, t3 = timings[(r1, 0)], timings[(r2, 0)], timings[(r2, p)]
    b = max(0.0, (t3 - t2) / (r2 * p))
    a = max(0.0, (t2 - t1) / (r2 - r1) - b * (r1 + r2))
    c = max(0.0, t1 - a * r1 - b * r1 * r1)
    m = max(v / r for r, v in peaks.items()) if peaks else 0.0
    found = {"c": c, "a": a, "b": b, "m": m}
    if len(peaks) > 1:
        (few, least), (many, most) = min(peaks.items()), max(peaks.items())
        row = max(0.0, (most - least) / (many - few))
        fixed = least - row * few
        if fixed > 0:
            found.update(f=fixed, r=row)
    return {k: float(f"{v:.4g}") for k, v in found.items()}


def bytes_of(costs):
    """The device bytes a calibration's costs (fit) give a step, as StepBudget takes them: {per_row, fixed, row}. Costs
    without the fixed part (a record from before crit measured it) have every row at the most a row took."""
    fixed, row = (costs["f"], costs["r"]) if "f" in costs else (0.0, costs["m"])
    return {"per_row": costs["m"], "fixed": fixed, "row": row}


def repeated(run, most=8, within=0.1):
    """The fastest of run()'s seconds, run until a second one comes within `within` of it (`most` runs at the most).
    What else the machine does only ever adds to a step's time, and one step of a calibration that stalled would settle
    the engine's prefill chunk and spans for as long as it serves."""
    times = []
    while len(times) < most:
        times.append(run())
        times.sort()
        if len(times) > 1 and times[1] <= times[0] * (1 + within):
            break
    return times[0]


def chosen_chunk(costs, most, memory=None, room=None):
    """The prefill chunk Core chooses from a calibration's costs (fit): the longest of CHUNKS up to `most` whose step
    at position 0 is predicted within STALL and whose temporaries take at most CHUNK_SHARE of the device's `memory`
    bytes and CHUNK_ROOM of its free `room`; the shortest where none is. A step's fixed part (its launches, the host's
    work between them) is paid once a chunk, so the longest chunk that fits prefills fastest."""
    chunks = [c for c in CHUNKS if c <= most] or [int(most)]
    held = bytes_of(costs)
    taken = {c: held["fixed"] + held["row"] * c for c in chunks}
    fits = [c for c in chunks if costs["c"] + costs["a"] * c + costs["b"] * c * c <= STALL
            and (memory is None or taken[c] <= CHUNK_SHARE * memory)
            and (room is None or taken[c] <= CHUNK_ROOM * room)]
    return max(fits, default=chunks[0])


def clocked(run):
    """The seconds run() took by the host's clock: a model times the work it waits for at its end here (a pass)."""
    started = time.perf_counter()
    run()
    return time.perf_counter() - started


def passed_chunks(costs, run, tokens, most, memory=None):
    """[[chunk, seconds, unit seconds], ...]: a pass of `tokens` prompt tokens timed at CHUNK rows a chunk and at each
    longer one of CHUNKS the device has room for (chosen_pass takes one). A pass runs a span layer by layer where a prompt brings the
    layers' experts to the device, once for all its chunks, so no step's costs (fit) tell what a longer chunk saves:
    run(chunk, tokens) runs the pass and gives its seconds and the longest a chunk took through a layer, which is what a
    cancel waits for. A longer chunk's temporaries (costs' bytes) take at most CHUNK_SHARE of the device's `memory` bytes
    and PASS_SHARE beyond the chunk before it: the step arena holds them for good, and the experts' cache is the smaller
    for it."""
    held = bytes_of(costs)
    taken = lambda chunk: held["fixed"] + held["row"] * chunk   # noqa: E731
    chunks = [c for c in CHUNKS if c <= min(most, tokens)] or [int(min(most, tokens))]
    found = [[chunks[0], *run(chunks[0], tokens)]]
    for chunk in chunks[1:]:
        before = found[-1][0]
        if memory is not None and (taken(chunk) > CHUNK_SHARE * memory
                                   or taken(chunk) - taken(before) > PASS_SHARE * memory):
            break
        found.append([chunk, *run(chunk, tokens)])
    return found


def chosen_pass(costs, passes):
    """The prefill chunk of a model whose prompts run layer by layer, from its timed passes (passed_chunks): the longest
    that computes the pass PASS_GAIN times as fast as the one taken before it, a layer of it within STALL. What a pass
    computes is its seconds less a step's fixed ones (costs' c: bringing the layers' experts to the device, which every
    chunk length pays once a pass and a long prompt's many chunks share), so a gain does not hide behind them."""
    computed = lambda seconds: max(seconds - costs["c"], 0.05 * seconds)   # noqa: E731
    taken, best = passes[0][0], computed(passes[0][1])
    for chunk, seconds, unit in passes[1:]:
        if unit <= STALL and computed(seconds) * PASS_GAIN <= best:
            taken, best = chunk, computed(seconds)
    return taken


class Steps:
    """An engine's step plan (LoadContext.steps): what Core decides of the engine's steps, which its model plugin
    follows (CONTRACT; docs/PLUGINS.md#step-settings), and its prompt-step budgets, which the model's factory makes and
    Core's step engine tells each prompt step's time.

    The model plugin states its limits (the most lanes it takes, what its steps' activations need) and asks: lanes()
    and pending() are the requests it sizes its states and captured rounds for, under the caller's cap on what Core's
    runtime holds (max_concurrent_requests: crit serve's --max-concurrency); seconds() bounds a prompt step;
    calibrated() times its prompt steps through Core (a decision recorded like any other) and gives the budget;
    activations() is what it plans for activations before Core measures the step arena; release() hands back
    torch's cached memory where free memory is below what the next step needs (threshold())."""

    def __init__(self, max_concurrent_requests=None, release_below=None, memory=None, device=None):
        self.budgets = []
        self.device = device     # the engine's: a GPU's steps are timed there (begin_step), others by the host's clock
        self._begun = None       # the event before the step in flight's work
        self._timing = deque()   # the steps whose work may still run: (begun, ended, [(budget, its chunks)])
        self.most = {}   # the model plugin's manifest's `steps`: {"lanes": n, "pending": n}, the most it takes
        self.cap = None if max_concurrent_requests is None else int(max_concurrent_requests)
        # The configuration's release_below_mib in bytes (0: never release), None: Core's threshold (threshold()).
        self.release_below = None if release_below is None else int(release_below)
        self.memory = memory   # the device's memory (crit_plugins.memory), where the engine has one

    def capable(self, steps=None):
        """What the model plugin declares it can take (its manifest's `steps`): {"lanes": the most requests it steps
        at once, "pending": the most that wait}; lanes() and pending() stay within it."""
        self.most = {key: int(value) for key, value in (steps or {}).items()}
        return self

    def lanes(self, bound=None):
        """The requests the engine steps at once, which the model sizes what each lane holds for (its states, a
        captured round's rows): LANES, or the configuration's bound where it names one (None or CORE: Core's), at
        most what the model plugin declares (capable) and at most the caller's cap on the requests Core holds (but 2:
        every engine batches; Core's runtime applies the cap itself)."""
        lanes = LANES if bound is None or int(bound) == CORE else max(1, int(bound))
        if "lanes" in self.most:
            lanes = min(lanes, max(1, self.most["lanes"]))
        return lanes if self.cap is None else min(lanes, max(2, self.cap))

    def pending(self, bound=None, lanes=None):
        """The requests that wait for a lane in Core's runtime beside the lanes: PENDING, or the configuration's
        bound (None or CORE: Core's), at most what the model plugin declares, and within the caller's cap less the
        lanes."""
        pending = PENDING if bound is None or int(bound) == CORE else max(0, int(bound))
        if "pending" in self.most:
            pending = min(pending, max(0, self.most["pending"]))
        if self.cap is not None:
            pending = min(pending, max(0, self.cap - (self.lanes() if lanes is None else int(lanes))))
        return pending

    def chunk(self, bound=None, least=False, held=0):
        """The longest prefill chunk the model sizes its pools for: the configuration's bound where it names one, else
        (None or CORE) the longest Core may choose, which calibrated(chosen=True) then settles for the device and model.
        least: CHUNK (a package's model plugin from before passes were timed asks it where experts are off the
        device). held: the bytes the model's pools hold for each row of a chunk whether or not a prompt runs
        (a sliding window's ring holds a chunk for every sequence): the longest whose rows past CHUNK hold at most
        CHUNK_HELD."""
        if bound is not None and int(bound) != CORE:
            return int(bound)
        return CHUNK if least else max(c for c in CHUNKS if c == CHUNK or held * (c - CHUNK) <= CHUNK_HELD)

    def seconds(self, bound=None):
        """The bound a prompt step ends inside: SECONDS (a share of the cancel grace), the model's bound where it is
        tighter; 0, None or CORE: SECONDS."""
        return SECONDS if not bound or float(bound) <= 0 else min(float(bound), SECONDS)

    def activations(self, need=None):
        """The device bytes the model plans for its steps' activations before Core measures them: its own need where
        it states one, else ACTIVATIONS. Once the warm requests ran, Core keeps its measured step arena free
        (crit_plugins.memory's size_arena) and the device's givers take the rest, whatever was planned."""
        return ACTIVATIONS if need is None or int(need) < 0 else int(need)

    def threshold(self):
        """The free device memory below which a prompt's or a request's end hands back what torch's allocator caches
        and nothing uses: the configuration's release_below_mib where it names one (0: never), else what the next
        step needs free, the device's headroom and Core's step arena; None where Core has no device memory."""
        if self.release_below is not None:
            return self.release_below or None
        if self.memory is None:
            return None
        return int(self.memory.headroom) + int(getattr(self.memory, "arena", 0) or 0)

    def release(self, device="cuda"):
        """Hand back torch's cached memory nothing uses where the device has less free than threshold()."""
        below = self.threshold()
        if below:
            from .device import release_cached_under
            return release_cached_under(below, device)
        return None

    def calibrated(self, plugin, chunk, *, key, measure, seconds=None, room=None, deepest=0, units=1,
                   adaptive=True, chosen=False, memory=None, passes=None):
        """The prompt-step budget of a model plugin's chunks, calibrated by Core: measure() runs its three timed
        prompt steps ({"timings": [[rows, position, seconds], ...], "peaks": [[rows, bytes], ...]}, a short and a full
        chunk at position 0 and a full chunk at `deepest`), settled as the plugin's decision "spans" (recorded like
        any other, crit_plugins.decisions: key names what the steps depend on), fitted (fit) and the budget's prior,
        its bound seconds(seconds), its rows a row's measured bytes within `room`. chosen: `chunk` is the most the
        model takes and Core chooses the prefill chunk from the costs (chosen_chunk, the device's `memory` bytes), in
        the same decision: the choice's "chunk", so a recorded one is replayed whatever is free then. The model
        follows the budget's chunk. passes: (run, tokens) of a model whose prompts run layer by layer: the
        chunk is chosen from timed passes instead (passed_chunks, chosen_pass); the measurement's "passes" keeps them."""
        from . import decisions
        fitted = lambda found: fit({(r, p): s for r, p, s in found["timings"]},   # noqa: E731
                                   {r: b for r, b in found["peaks"]})

        def measured():
            found = measure()
            if chosen and passes is not None:
                found = {**found, "passes": passed_chunks(fitted(found), *passes, chunk, memory)}
            return found

        def decide(found):
            costs = fitted(found)
            if not chosen:
                return costs
            return {**costs, "chunk": chosen_pass(costs, found["passes"]) if "passes" in found
                    else chosen_chunk(costs, chunk, memory, room)}
        most = dict(getattr(self.memory, "most", None) or {})
        if chosen:   # a pinned chunk's record holds no choice of one
            key = {**key, "chosen": True}
        costs = decisions.settle(plugin, "spans", key=key, measure=measured, decide=decide)
        if chosen:
            chunk = int(costs["chunk"])
            if most or getattr(self.memory, "most", None):   # the steps of chunks not taken do not size the arena
                held = bytes_of(costs)
                self.memory.most.clear()
                self.memory.most.update(most)
                self.memory.most["prompt"] = max(most.get("prompt", 0), int(held["fixed"] + held["row"] * chunk))
        return self.budget(chunk, prior=costs, seconds=self.seconds(seconds), room=room, deepest=deepest,
                           units=units, adaptive=adaptive, **bytes_of(costs))

    def budget(self, chunk, **options):
        """A prompt-step budget of the engine (StepBudget), its `limit` this host's GPU watchdog's where the model
        names none (crit_core.machine.step_time_limit)."""
        if "limit" not in options:
            from crit_core.machine import step_time_limit
            options["limit"] = step_time_limit()
        made = StepBudget(chunk, **options)
        self.budgets.append(made)
        return made

    def begin_step(self, prompt_tokens, score=False):
        """Core, before every step (a step frame): a prompt step's work on a GPU starts here."""
        self._begun = None
        if self._timing:
            self._settle()
        if prompt_tokens and not score and self.budgets and str(self.device).startswith("cuda"):
            self._begun = self._event()

    def observe(self, seconds):
        """Core: the step that just returned took `seconds` by the host's clock, which tells the budgets what a step
        took where no GPU timed it; else they hear the seconds between its two events once its work is done, at a later
        step where the prompt's chunks queue."""
        begun, self._begun = self._begun, None
        ran = [(budget, chunks) for budget in self.budgets if (chunks := budget.taken())]
        if begun is None:
            for budget, chunks in ran:
                budget.observe(seconds, chunks)
        elif ran:
            self._timing.append((begun, self._event(), ran))
            self._settle()

    def _event(self):
        """An event recorded on the engine's current stream."""
        import torch
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    def _settle(self):
        """Tells the budgets of the timed steps whose work is done, in their order."""
        while self._timing and self._timing[0][1].query():
            begun, ended, ran = self._timing.popleft()
            for budget, chunks in ran:
                budget.observe(begun.elapsed_time(ended) / 1e3, chunks)

    def largest(self):
        """The most rows a prompt step of the engine runs: its budgets' longest chunk (0 without a budget). Core's
        loader serves a prompt and a score that long, so the step arena holds what the largest steps take."""
        return max((int(b.chunk) for b in self.budgets), default=0)
