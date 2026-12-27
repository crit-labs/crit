"""What an expert cache keeps, as rules on the device: POLICIES, each a Residency, the one interface expert_cache.py
calls them through. A new rule is a class here under its name, its host twin beside the others (recent_residency.py,
ranked_residency.py), and its replay in trace_replay.py.

    clock    every miss a plan admits takes the clock's victim and is copied in before the layer reads it (the
             directory's own rule: nothing happens between rounds)
    recent   a miss is computed by the CPU tier and copied in beside the round; it takes the slot of the expert routed
             longest ago, or the one least likely to be routed again (victims "expected")
    ranked   every few rounds the decayed route counts of every key are ranked and the top keys swapped in

A placement is a function of the routes alone, never of when a copy landed."""
from crit_plugins.beside import Beside

from . import device_directory as dd
from . import recent_residency


class Residency:
    """The interface, and the clock's rule: the directory admits a plan's misses itself, so nothing is left to do.
    options: the cache's decay, period, max_swaps, burst_swaps, burst_fraction, side_swaps and victims."""

    counts_routes = False   # the directory counts every key's routes for this rule
    swapped = None          # the experts swapped in at boundaries ([1] int64 on the device), for a rule that swaps
    listed = True           # False: the next plan outside a capture starts a round first

    @classmethod
    def check(cls, options, cpu_tier):
        """ValueError where the rule cannot run on these options, or without a CPU tier."""

    @classmethod
    def swap_slots(cls, options):
        """The own slots a boundary's swaps may take beside a layer's experts."""
        return 0

    @classmethod
    def admission(cls, cpu_tier, quota, tables):
        """(admit quota, quota tables) of the directory under this rule."""
        return quota, tables

    def __init__(self, cache, options):
        self.cache = cache

    def round(self):
        """A round starts: the rule's work between rounds, capture-safe."""

    def mid_round(self):
        """Whether plans of the round under way already took from what round() listed."""
        return False

    def call(self):
        """What the directory plans one call by, (victims, state, pending, range), or None: it admits by the clock."""

    def fill(self, span, capturing):
        """The copies of a plan made by call()'s tensors."""

    def join(self):
        """Copies on a side stream land before anything later on the current stream."""

    def settle(self):
        """Before a host-driven change of the slots, between steps: copies under way land and are mapped."""

    def leave(self, want):
        """The slots from `want` on are about to go (a shrink)."""

    def rank(self, keys, last):
        """How much each slot's expert is worth keeping (float64), by its key and the round it was last routed in, or
        None: a shrink then moves nothing."""

    def pin(self, slots):
        """These slots (a tensor) are never victims again."""
        raise ValueError("a pinned core needs the recent policy: its rule lists victims among the other slots")


class Recent(Residency):
    """Recent residency on the device (the rule trace_replay.recent replays). A plan sends every miss to the CPU tier
    and gives it the next slot of the round's victim list that is still open and was not routed this round (the
    directory's plan); its bundle is copied into the slot on a side stream beside the round, the slot and the key
    reserved meanwhile. A round's start maps the copies of the round before (each expert stamped with the round it
    was missed in) and lists the victims: the `swaps` open slots whose expert was routed longest ago, empty slots
    first, ties to the lower slot; with victims "expected", the open slots whose expert is least likely to be routed
    again (Expected, from the directory's route counts), ties to the one routed longest ago, then to the lower slot.
    Fixed shapes, capture-safe; the copies need the directory's kernel in a capture."""

    counts_routes = True

    @classmethod
    def check(cls, options, cpu_tier):
        if not cpu_tier:
            raise ValueError("recent residency copies a miss in beside the round while the CPU tier computes it: give "
                             "cpu_tier=True with a CPU half beside the experts plugin")
        if options["victims"] not in ("recent", "expected"):
            raise ValueError(f"victims is recent or expected, not {options['victims']!r}")

    @classmethod
    def admission(cls, cpu_tier, quota, tables):
        return 0, None

    def __init__(self, cache, options):
        super().__init__(cache, options)
        torch = cache.torch
        d, dev = cache.directory, cache.device
        swaps, reserve, victims = options["max_swaps"], cache.link_slots, options["victims"]
        if int(swaps) < 1:
            raise ValueError("recent residency copies at least one miss a round (max_swaps)")
        S = d.slots
        # the round's victims: `swaps` for the CPU tier's copies beside the round, then the link layers' reserve
        R = self.swaps = min(int(swaps) + int(reserve), S)
        i32 = dict(dtype=torch.int32, device=dev)
        self.victims = torch.full((R + 1,), S, **i32)        # the last a dummy
        # the round, the next victim, the victims, the copies, the link layers' next victim (from the end), the reserve
        self.state = torch.zeros(6, **i32)
        self.state[5] = int(reserve)
        self.pending = torch.zeros(R + 1, 2, **i32)          # the round's copies (key, slot); the last a dummy
        self.ranges = torch.zeros(4 * cache.layers, 2, **i32)   # each plan call's range of pending (first, count)
        self.calls = 0
        fixed = set(cache.ring_slots) if cache.ring_mode == "fixed" else set()
        self.eligible = torch.tensor([s != cache.scratch and s not in fixed for s in range(S)], dtype=torch.bool,
                                     device=dev)
        self._ar_r = torch.arange(R, device=dev)
        self._ar_s = torch.arange(S, device=dev)
        self.side = Beside(dev)
        self.listed = False      # the victims are listed for the round under way
        self.expected = None
        if victims == "expected":
            self.expected = Expected(torch, d.keys, cache.experts, dev)
            self._counted = d.route_counts[:d.keys].clone()   # the route counts at the last round's start

    def mid_round(self):
        return self.listed and bool(self.calls)

    def leave(self, want):
        self.settle()

    def rank(self, keys, last):
        return last.double()

    def pin(self, slots):
        self.eligible[slots] = False

    def call(self):
        """The directory's recent tensors for one plan call: (victims, state, pending, this call's range)."""
        if self.calls >= self.ranges.shape[0]:
            raise ValueError(f"a round plans at most {self.ranges.shape[0]} times through a recent cache "
                             "(start_round() at each round's start)")
        span = self.ranges[self.calls]
        self.calls += 1
        return self.victims, self.state, self.pending, span

    def fill(self, span, capturing):
        """A plan call's copies, beside the round: on the side stream, after the plan that listed them."""
        cache, d = self.cache, self.cache.directory
        if cache._mapped() and d.kernel is not None:
            with self.side.fork():
                d.fill_counted(self.pending, span[1:2], cache.store, cache._region[1], cache.scratch, self.swaps,
                               cache.fill_blocks, cache.fill_vector, first=span[0:1])
            return
        if capturing:
            raise RuntimeError("recent residency copies its misses by the directory's kernel from a mapped store in a "
                               "captured round; here they are copied on the host")
        first, count = span.tolist()
        if count:
            cache._copy_bundles([tuple(job) for job in self.pending[first:first + count].tolist()])

    def join(self):
        """The side stream's copies land before anything later on the current stream."""
        self.side.join()

    def commit(self):
        """The copies that landed are mapped: each pending (key, slot) resident, stamped with the round it missed in."""
        torch, d = self.cache.torch, self.cache.directory
        K, S, R = d.keys, d.slots, self.swaps
        live = self._ar_r < self.state[3]
        keys = torch.where(live, self.pending[:R, 0].long(), K)
        slots = torch.where(live, self.pending[:R, 1].long(), S)
        d.slot_key.index_copy_(0, slots, keys.int())
        d.key_slot.index_copy_(0, keys, slots.int())
        d.slot_last.index_copy_(0, slots, self.state[0].expand(R).contiguous())
        d.key_slot[K:].fill_(dd.EMPTY)
        d.slot_key[S:].fill_(dd.EMPTY)
        d.slot_last[S:].fill_(dd.NEVER)
        self.state[3:4].zero_()

    def settle(self):
        """Before a host-driven change of the slots (a prompt's ring, a shrink, a preload): the copies under way land
        and are mapped; the next plan lists the victims again. Between steps, never captured."""
        self.join()
        self.commit()
        self.listed = False

    def round(self):
        torch, d = self.cache.torch, self.cache.directory
        S, R = d.slots, self.swaps
        self.join()
        self.commit()
        self.state[0:1].add_(1)
        open_slot = self.eligible & (d.slot_key[:S] >= dd.EMPTY)      # not reserved, reclaimed or a prompt's ring now
        stamp = (d.slot_last[:S].long() + (1 << 31)) * (1 << 21) + self._ar_s
        if self.expected is None:
            first = torch.sort(torch.where(open_slot, stamp, 1 << 62)).values[:R]
            found = first < (1 << 62)
            self.victims[:R].copy_(torch.where(found, first % (1 << 21), S).int())
        else:
            K = d.keys
            counts = d.route_counts[:K]
            self.expected.observe((counts != self._counted).double())   # the keys the round before routed
            self._counted.copy_(counts)
            held = d.slot_key[:S].long()
            score = torch.where(held >= 0, self.expected.rate(held.clamp(0, K - 1)), -1.0)   # an empty slot first
            score = torch.where(open_slot, score, float("inf"))
            by_age = torch.sort(torch.where(open_slot, stamp, 1 << 62)).indices
            order = by_age[torch.sort(score[by_age], stable=True).indices][:R]
            found = open_slot[order]
            self.victims[:R].copy_(torch.where(found, order, S).int())
        self.state[1:2].zero_()
        self.state[2:3].copy_(found.sum().int().view(1))
        self.state[4:5].copy_(self.state[2:3])   # the link layers take victims from the list's end
        self.calls = 0
        self.listed = True


class Expected:
    """recent_residency.ExpectedUses on the device, value for value (float64, its sort stable with the same ties): the
    rate at which each layer routes an expert at its place in the layer's history order, under the half-life that
    predicted the layer best. In place, fixed shapes, capture-safe."""

    def __init__(self, torch, keys, experts, device, half_lives=recent_residency.HALF_LIVES,
                 buckets=recent_residency.BUCKETS):
        self.torch = torch
        K, E = int(keys), int(experts)
        L = K // E
        B = min(int(buckets), E)
        f64 = dict(dtype=torch.float64, device=device)
        half = torch.tensor(half_lives, **f64)
        H = int(half.numel())
        self.K, self.E, self.L, self.B, self.H = K, E, L, B, H
        self.decay = (0.5 ** (1.0 / half)).view(H, 1)
        self.forget = float(0.5 ** (1.0 / max(half_lives)))
        self.layer = torch.arange(K, device=device) // E
        self.counts = torch.zeros(H, K, **f64)
        self.seen = torch.zeros(H * L * B, **f64)
        self.used = torch.zeros(H * L * B, **f64)
        self.loss = torch.zeros(H, L, **f64)
        self._ranks = torch.arange(E, device=device).expand(H * L, E).contiguous()
        self._rank = torch.empty(H * L, E, dtype=torch.int64, device=device)
        self._base = ((torch.arange(H, device=device).view(H, 1) * L + self.layer.view(1, K)) * B)
        self._ones = torch.ones(H * K, **f64)
        self.place = torch.empty(H, K, dtype=torch.int64, device=device)
        self._places()

    def _places(self):
        order = self.torch.sort(-self.counts.view(self.H * self.L, self.E), dim=1, stable=True).indices
        self._rank.scatter_(1, order, self._ranks)
        self.place.copy_(self._base + (self._rank * self.B // self.E).view(self.H, self.K))

    def observe(self, routed):
        """A round ended: routed, float64 [keys] (1.0 for the keys it routed)."""
        p = (self.used[self.place] + 0.5) / (self.seen[self.place] + 1.0)
        err = ((routed.view(1, -1) - p) ** 2).view(self.H, self.L, self.E).sum(dim=2)
        self.loss.mul_(self.forget).add_(err)
        flat = self.place.view(-1)
        self.seen.index_add_(0, flat, self._ones)
        self.used.index_add_(0, flat, routed.expand(self.H, self.K).reshape(-1))
        self.counts.mul_(self.decay).add_(routed.view(1, -1))
        self._places()

    def rate(self, keys):
        """float64 [n]: each key's rate under its layer's best half-life."""
        best = self.torch.argmin(self.loss, dim=0)[self.layer[keys]]
        cell = self.place[best, keys]
        return (self.used[cell] + 0.5) / (self.seen[cell] + 1.0)


class Ranked(Residency):
    """Ranked residency on the device (ranked_residency.RankedPolicy's rule, applied in the round): every round
    counts; at every `period`-th, each key's score decays and gains its routes since the last boundary, every key of
    every layer is ranked (ties to the lower key), and the top keys that are not resident are swapped into the slots
    that may take them (not the ring, not reclaimed or reserved ones): empty slots first in slot order, then the
    lowest-ranked resident keys (score, then key) while their score is lower, at most max_swaps (burst_swaps when more
    than burst_fraction of the slots' worth of top keys is missing). The swaps map at once and their bundles are copied
    in the round like misses. Torch ops: fixed shapes, capture-safe."""

    counts_routes = True

    @classmethod
    def swap_slots(cls, options):
        return max(options["burst_swaps"], options["max_swaps"])

    @classmethod
    def admission(cls, cpu_tier, quota, tables):
        return (0 if cpu_tier else -1), tables   # without a CPU tier the clock admits misses as well

    def __init__(self, cache, options):
        super().__init__(cache, options)
        torch = cache.torch
        d, dev = cache.directory, cache.device
        decay, period, max_swaps = options["decay"], options["period"], options["max_swaps"]
        burst_swaps, fraction, side = self.swap_slots(options), options["burst_fraction"], options["side_swaps"]
        if not 0 < decay <= 1 or period < 1 or max_swaps < 0 or not 0 <= fraction <= 1:
            raise ValueError("ranked residency: decay in (0, 1], a period, swaps and a burst fraction in [0, 1]")
        self.decay, self.period = float(decay), int(period)
        self.max_swaps, self.burst_swaps, self.fraction = int(max_swaps), int(burst_swaps), float(fraction)
        K, S = d.keys, d.slots
        self.scores = torch.zeros(K, dtype=torch.float64, device=dev)
        self.last = torch.zeros(K, dtype=torch.int64, device=dev)
        self.rounds = torch.zeros(1, dtype=torch.int64, device=dev)
        self.swapped = torch.zeros(1, dtype=torch.int64, device=dev)
        self.bursts = torch.zeros(1, dtype=torch.int64, device=dev)
        never = set(cache.ring_slots) | {cache.scratch}
        self.eligible = torch.tensor([s not in never for s in range(S)], dtype=torch.bool, device=dev)
        M = max(1, self.burst_swaps)
        self.jobs = torch.zeros(M + 1, 2, dtype=torch.int32, device=dev)
        self.count = torch.zeros(1, dtype=torch.int32, device=dev)
        self._ar_m = torch.arange(M, device=dev)
        self._ar_k = torch.arange(K, device=dev)
        self._ar_s = torch.arange(S, device=dev)
        # side: a boundary's bundles are copied on a side stream beside the round, the
        # victims unavailable meanwhile; the round joins it at its end (count_round) and the next round maps them.
        self.side = Beside(dev) if side and dev.type == "cuda" else None
        self.pending = torch.stack([torch.full((M + 1,), K, dtype=torch.int64, device=dev),
                                    torch.full((M + 1,), S, dtype=torch.int64, device=dev)], 1) if self.side else None

    def join(self):
        """The side stream's swap copies land before anything later on the current stream."""
        if self.side is not None:
            self.side.join()

    def leave(self, want):
        """The swaps copied on the side stream into slots that go now are dropped, never mapped."""
        if self.pending is None:
            return
        self.join()
        gone = self.pending[:, 1] >= want
        self.pending[:, 0].masked_fill_(gone, self.cache.directory.keys)
        self.pending[:, 1].masked_fill_(gone, self.cache.directory.slots)

    def rank(self, keys, last):
        return self.scores[keys.clamp(min=0)]

    def _apply_pending(self):
        """Last boundary's copied swaps mapped: each pending (key, slot) now resident, sentinels after."""
        d, K, S = self.cache.directory, self.cache.directory.keys, self.cache.directory.slots
        new, vs = self.pending[:, 0], self.pending[:, 1]
        d.slot_key.index_copy_(0, vs, self.cache.torch.where(new < K, new, dd.EMPTY).int())
        d.key_slot.index_copy_(0, new, vs.int())
        d.key_slot[K:].fill_(dd.EMPTY)
        d.slot_key[S:].fill_(dd.EMPTY)
        self.pending[:, 0].fill_(K)
        self.pending[:, 1].fill_(S)

    def round(self):
        torch, cache = self.cache.torch, self.cache
        d = cache.directory
        if self.side is not None:
            self.join()
            self._apply_pending()
        K, S, M = d.keys, d.slots, self.jobs.shape[0] - 1
        boundary = (self.rounds > 0) & (self.rounds % self.period == 0)          # [1]
        self.rounds.add_(1)
        counts = d.route_counts[:K]
        scores = torch.where(boundary, self.scores * self.decay + (counts - self.last).double(), self.scores)
        self.last.copy_(torch.where(boundary, counts, self.last))
        self.scores.copy_(scores)
        key = d.slot_key[:S].long()
        open_slot = self.eligible & (key >= dd.EMPTY)          # neither reclaimed, reserved, nor the ring or scratch
        n_slots = open_slot.sum()
        order = torch.sort(scores, descending=True, stable=True).indices    # ties: the lower key first
        wanted_sorted = (torch.arange(K, device=scores.device) < n_slots) & (scores[order] > 0)
        wanted = torch.zeros(K, dtype=torch.bool, device=scores.device)
        wanted[order] = wanted_sorted
        resident = d.key_slot[:K] >= 0          # anywhere: a key in a slot swaps may not take is still resident
        admit_sorted = wanted_sorted & ~resident[order]
        n_admit = admit_sorted.sum()
        admit_rank = torch.cumsum(admit_sorted.long(), 0) - 1
        admits = torch.full((M + 1,), K, dtype=torch.int64, device=scores.device)
        admits.scatter_(0, torch.where(admit_sorted & (admit_rank < M), admit_rank, M), order)
        admits = admits[:M]
        empty = open_slot & (key == dd.EMPTY)
        n_empty = empty.sum()
        empties = torch.full((M + 1,), S, dtype=torch.int64, device=scores.device)
        e_rank = torch.cumsum(empty.long(), 0) - 1
        empties.scatter_(0, torch.where(empty & (e_rank < M), e_rank, M), self._ar_s)
        empties = empties[:M]
        losing = open_slot & (key >= 0) & ~wanted[key.clamp(0, K - 1)]
        n_losing = losing.sum()
        lose_score = torch.where(losing, scores[key.clamp(0, K - 1)], float("inf"))
        by_key = torch.sort(torch.where(losing, key, K), stable=True).indices          # slots by key
        by_score = by_key[torch.sort(lose_score[by_key], stable=True).indices]       # then by score: (score, key)
        losers = by_score[:M] if S >= M else torch.cat([by_score, by_score.new_full((M - S,), S)])
        burst = n_admit.double() > self.fraction * n_slots.double()
        limit = torch.where(burst, self.burst_swaps, self.max_swaps)
        i = self._ar_m
        j = (i - n_empty).clamp(min=0)
        admit_score = scores[admits.clamp(max=K - 1)]
        loser = losers[j.clamp(max=M - 1)]
        loser_score = lose_score[loser.clamp(max=S - 1)]
        ok = (i < limit) & (i < n_admit) & ((i < n_empty) | ((j < n_losing) & (loser_score < admit_score)))
        ok = torch.cumprod(ok.long(), 0).bool() & boundary
        victim = torch.where(i < n_empty, empties, loser)
        found = ok.sum()
        # apply: the victims' keys unmapped, the admitted keys mapped, their bundles copied in the round
        vs = torch.where(ok, victim, S)
        new = torch.where(ok, admits, K)
        old = d.slot_key[vs].long()
        d.key_slot.index_fill_(0, torch.where(ok & (old >= 0), old, K), dd.EMPTY)
        if self.side is not None:   # the victims out of use until their new bundles land (the next round maps them)
            d.slot_key.index_copy_(0, vs, torch.where(ok, dd.UNAVAILABLE, dd.EMPTY).int())
            self.pending.index_copy_(0, torch.where(ok, i, M), torch.stack([new, vs], 1))
        else:
            d.slot_key.index_copy_(0, vs, torch.where(ok, new, dd.EMPTY).int())
            d.key_slot.index_copy_(0, new, vs.int())
        d.slot_ref.index_fill_(0, vs, 0)
        d.key_slot[K:].fill_(dd.EMPTY)
        d.slot_key[S:].fill_(dd.EMPTY)
        self.jobs.index_copy_(0, torch.where(ok, i, M), torch.stack([new, vs], 1).int())
        self.count.copy_(found.view(1))
        self.swapped.add_(found)
        self.bursts.add_((burst & boundary & (found > 0)).long())
        if cache._mapped() and self.side is not None:
            with self.side.fork():
                d.fill_counted(self.jobs, self.count, cache.store, cache._region[1], cache.scratch, M,
                               cache.fill_blocks, cache.fill_vector, cache.program)
        elif cache._mapped():
            d.fill_counted(self.jobs, self.count, cache.store, cache._region[1], cache.scratch, M,
                           cache.fill_blocks, cache.fill_vector, cache.program)
        elif not (cache.device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            g = int(found)
            if g:
                cache._copy_bundles([tuple(job) for job in self.jobs[:g].tolist()])
        else:
            raise RuntimeError("ranked swaps over a file tier read on the host: no captured rounds")


POLICIES = {"clock": Residency, "recent": Recent, "ranked": Ranked}
