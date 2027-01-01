"""The device expert cache, which offload.py plans every routed layer through:
slots of bundles on the device in one store tensor, the directory on the device (device_directory.py), misses filled
from a bundle store in device-readable host memory (expert_store.BundleStore), prompt chunks streamed through a staging
ring that never admits, and the slots of a KV pool's unused page tails lent to it.

    cache = ExpertCache(layers, experts, layout, slots, device, source, lend=kv_pool, policy="clock")
    slots = cache.plan(layer, ids)                 # decode / verify rows: admits by the policy, fills, capture-safe
    out = experts.forward_bundles(layer, x, ids, w, cache.store, slots, layout["format"])
    store, slots = cache.prompt(layer, ids)        # prompt chunks: never admits
    cache.end_prompt()                             # at the end of every step that called prompt()
    cache.telemetry()                              # {slots, resident, lent, reads, hits, fills, fill_bytes, ...}

The store holds every slot the experts forward reads: the cache's own slots, its prompt ring and, with a KV pool to
borrow from (lend=pool: attention-state's KVPool made with spare bytes for the own slots), the pool's pages no sequence
holds now. Slot table values: >= 0 a slot of store; -1 not routed; -2 the CPU tier computes it (an admission quota or
second touch sent it there, which needs cpu_tier). Without a CPU tier the cache keeps own slots for a layer's every
expert beside its ring and its swaps, so a plan always finds a victim (an eager plan raises if one did not). A row a
round holds (it emits nothing) has its ids set to -1 by the model before plan(), so it neither reads nor admits.

Where the store packs layers' bundles at sizes of their own (a GGUF's layers) and every miss goes over the link, the
slots are of a few sizes too (slot_sizes.py), and a slot table names an expert by where its slot lies: store is then the
memory in rows of the slots' unit (slot_sizes), an expert from the start of its row on.

A step plans every routed layer with plan() or every one with prompt(), on one stream. Prompt chunks: a chunk of at least
`stage_routes` routes (by default as many as the layer has experts) routes nearly every expert of a layer, so the host
stages every expert its residency snapshot (read once per prompt step) says is not resident, by the copy engine on a
side stream into ring slots, the next layer under the current one; a ring segment is reused only after the layer that
read it ran (events). A shorter chunk copies its routed misses into ring slots on the device, and one of a few
times stage_routes routes that leaves experts of its layer unrouted has only those it routes staged
(_routes_few, _partial_table). The ring is
borrowed from the own slots for a prompt step and given back by end_prompt() at its end (ring="borrow": the whole
ring for a staged chunk, as many slots as it has routes for a shorter one, so a short prompt costs the cache few
experts), or kept apart (ring="fixed"). A decode plan outside a capture ends a prompt step the model left open.

A staged layer serves every chunk that reads it. A model that runs a span of a prompt layer by layer calls
prompt(layer, ...) once a chunk for the same layer: the calls after the first read the layer's experts where the
first found them, and nothing is copied again, so the layer's experts cross the link once for the whole span instead
of once a chunk. Such a span takes several steps: end_prompt(hold=True) ends a step and keeps the ring and what is
staged in it, decode plans (captured rounds too) run meanwhile in the slots beside it, and the next step's first
prompt() reads the residency again and stages only what left the cache since. end_prompt() gives the ring back.

A short chunk's misses may go to the CPU tier instead (prompt_cpu(), with a CPU tier): its table marks the experts
that are not resident -2, as a plan's that sends a miss to the CPU tier, nothing is copied and no ring is borrowed.
The caller gives what it measured, a missed route on the CPU tier and a bundle over the link, and the chunk takes
the CPU where its missed routes cost less there than their experts over the link.

Rounds (crit_plugins.rounds): start_round(view) at a round's start keeps the policy's residency on the device;
count_round(view) adds each row's reads and hits into the round's counters. plan() outside a capture calls start_round
itself when it sees a new round. What the cache keeps (the clock, recent or ranked) is device_residency.py's.
"""
import bisect
from collections import deque

from crit_plugins.beside import Beside, Reading
from crit_plugins.host.mapped import copy_rows

from . import device_directory as dd
from . import residency_profile, slot_sizes
from .device_residency import POLICIES


# About the granules an elastic cache's range is made of: backing 20 GiB in the driver's 2 MiB granules takes 5 s, in
# these a tenth, and the cache gives memory back a piece at a time (32 MiB of a range of 60 GB)
PIECES = 1024
# A prompt chunk of stage_routes routes or more has every non-resident expert of its layer staged: a long chunk
# routes nearly all of them. One of fewer than ROUTED_CHECK times that many routes may still leave some unrouted
# (a few hundred tokens of ordinary text keep to the experts their topic uses), so its routes are looked at first:
# where it routes at most ROUTED_SHARE of the layer's non-resident experts, only the experts it routes are staged
# (_partial_table), and a later chunk of the span that reads the layer has the ones it routes beyond them staged
# beside. Staging a whole layer has the next layer's copies run under this layer's rows, which routes known a layer
# at a time cannot: that pays where the rows take as long as the copies they hide, so a chunk that routes nearly
# all the experts anyway is staged whole (a chunk this short computes in a fraction of its copies' time: the share
# is high), and so are the later layers of a span whose chunks together came to route more than that share.
ROUTED_CHECK = 8
ROUTED_SHARE = 0.85


def residency_profile_keys(path, layers, experts):
    """Every key a residency profile file names, hottest first (residency_profile.load_profile)."""
    return residency_profile.load_profile(path, layers, experts, layers * experts)


def ring_for(room, experts, keep=0, elastic=False):
    """The prompt ring a cache of `room` own slots gives itself: two layers' experts, or one's, or none, as far as
    `keep` slots stay beside it (and one more in an elastic cache)."""
    return next((r for r in (2 * experts, experts) if room - r >= keep and (not elastic or room > r)), 0)


class _Segment:
    """Ring slots holding one layer's staged bundles: positions in the ring, expert -> slot, the copy stream's event
    after its copies (staged) and the compute stream's event after the layer that read it (consumed)."""
    __slots__ = ("layer", "positions", "ring_of", "staged", "consumed")

    def __init__(self, layer, positions):
        self.layer, self.positions, self.ring_of = layer, positions, {}
        self.staged = self.consumed = None


class ExpertCache:
    # The round counters count_round adds to: the round driver has them without the model naming them
    # (crit_plugins.rounds.Rounds).
    round_counters = ("expert_reads", "expert_hits")

    def __init__(self, layers, experts, layout, slots, device, source, lend=None, policy="clock", admit_quota=-1,
                 quota_tables=None, second_touch=False, cpu_tier=False, ring_slots=None, ring="borrow",
                 stage_routes=None, fill_blocks=0, fill_vector=16, decay=0.85, period=3, max_swaps=96,
                 burst_swaps=384, burst_fraction=0.25, kernel=True, raw_chunk=32, rows=64, record_routes=0,
                 side_swaps=False, max_slots=0, owner="expert-offload", link_layers=(), link_slots=0,
                 victims="recent"):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        # A ring of the last `record_routes` decode routes, one row per token and layer: [layer, ids...] on the device,
        # written inside plan() (captured rounds too), read by routes() for crit plugins offload --trace.
        self._trace = self._trace_pos = None
        if record_routes:
            self._trace_rows = int(record_routes)
            self._trace_pos = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.layers, self.experts = int(layers), int(experts)
        self.bundle_bytes = int(layout["bundle_bytes"])
        if self.layers < 1 or self.experts < 1 or self.bundle_bytes < 16 or self.bundle_bytes % 16:
            raise ValueError("a cache has layers, experts and bundles of a multiple of 16 bytes")
        if policy not in POLICIES:
            raise ValueError(f"policy is {', '.join(sorted(POLICIES))}, not {policy!r}")
        rule = POLICIES[policy]
        rules = {"decay": decay, "period": period, "max_swaps": max_swaps, "burst_swaps": burst_swaps,
                 "burst_fraction": burst_fraction, "side_swaps": bool(side_swaps), "victims": victims}
        rule.check(rules, bool(cpu_tier))
        if victims != "recent" and policy != "recent":
            raise ValueError("the victims option is recent residency's (policy recent)")
        if ring not in ("borrow", "fixed"):
            raise ValueError(f"ring is borrow or fixed, not {ring!r}")
        if (admit_quota >= 0 or quota_tables or second_touch) and not cpu_tier:
            raise ValueError("an admission quota or second touch sends misses to the CPU tier: give cpu_tier=True with "
                             "a CPU half beside the experts plugin")
        self.policy, self.cpu_tier, self.ring_mode, self.victims = policy, bool(cpu_tier), ring, victims
        # Link layers: layers whose experts the CPU tier does not compute (a W4A16 draft layer beside W4A4 ones) in a
        # recent cache: their misses are admitted at once from a reserve of `link_slots` victims a round (what one
        # decode round can route in them) and copied before they are read, never sent to the CPU tier.
        self.link_layers = frozenset(int(layer) for layer in link_layers)
        self.link_slots = min(int(link_slots), int(experts)) if self.link_layers else 0
        if self.link_layers and (policy != "recent" or not self.link_slots):
            raise ValueError("link layers are a recent cache's (beside the CPU tier), with link_slots a round")
        # -- the source --------------------------------------------------------------------------------------------
        self.source = source
        if source.keys != self.layers * self.experts:
            raise ValueError(f"the store holds {source.keys} bundles, the cache {self.layers} x {self.experts}")
        self.program = dd.Program(source.layout, self.device) if "program" in source.layout else None
        slot_bytes = source.layout["slot_bytes"] if self.program is not None else source.bundle_bytes
        if slot_bytes != self.bundle_bytes:
            raise ValueError(f"the store's bundles fill slots of {slot_bytes} bytes, the cache's layout has "
                             f"{self.bundle_bytes}")
        if self.program is not None and cpu_tier:
            raise ValueError("a CPU tier reads bundles in place in the slot layout; a store in another layout (CSF "
                             "scales) needs a plain store for it")
        self._region = self._source_region(source)
        self.flat = self._region is not None and self._region[0].dim() == 1
        self._raw, self.raw_chunk = None, max(1, int(raw_chunk))   # prompt staging of a program store, by chunks
        B = self.bundle_bytes
        # -- slot memory: own slots (the ring among them), a scratch slot; lent page tails --------------------------
        self.lend = lend
        self._threshold = {}      # lent slot -> the floor up to which it is free (its first page)
        # max_slots: the slots live in an elastic range of the device's memory (crit_plugins.memory, listed there
        # as owner/slots) reserved for that many, backed for `slots` now; grow()/shrink() back more or fewer while
        # every slot's address stays. The scratch slot and the ring sit at the range's start, so the backed prefix
        # always holds them.
        self.elastic = None
        # layers of several bundle sizes, every miss a copy the clock places: slots of a few sizes (slot_sizes.py)
        self.geometry = None
        if self.flat and policy == "clock" and not cpu_tier and lend is None:
            self.geometry = self._sized(layout, int(slots), int(max_slots), ring_slots, kernel)
        if lend is None and int(max_slots) > int(slots):
            from crit_plugins.memory import of
            total = int(max_slots) + 1
            nbytes = total * B
            if self.geometry is not None:
                total, nbytes = len(self.geometry.kinds), self.geometry.bytes
            self.elastic = of(self.device).elastic(owner, "slots", nbytes, pieces=PIECES)
            self.memory = self.elastic.tensor
            base, own = 0, list(range(1, total)) + [0]   # the scratch slot is the last of own: slot 0
        elif self.geometry is not None:
            total = len(self.geometry.kinds)
            self.memory = torch.empty(self.geometry.bytes, dtype=torch.uint8, device=self.device)
            base, own = 0, list(range(1, total)) + [0]
        elif lend is None:
            total = int(slots) + 1
            self.memory = torch.empty(total * B, dtype=torch.uint8, device=self.device)
            base, own = 0, list(range(total))
        else:
            info = lend.lendable()
            self.memory = info["memory"]
            first, end = info["spare"]
            base = first % B          # the store's first byte: own slots start exactly at the spare bytes
            total = (self.memory.numel() - base) // B
            own = [s for s in range(total) if first <= base + s * B and base + (s + 1) * B <= end]
            self._pages = info["regions"][0][2] if info["regions"] else 0
            for begin, page_bytes, pages in info["regions"]:
                stop = begin + pages * page_bytes
                for s in range(max(0, -(-(begin - base) // B)), total):
                    if base + (s + 1) * B > stop:
                        break
                    self._threshold[s] = (base + s * B - begin) // page_bytes
            if len(own) < int(slots) + 1:
                raise ValueError(f"the pool's spare bytes hold {len(own)} bundles; the cache needs its {int(slots)} own "
                                 f"slots and a scratch slot there: make the pool with spare = (slots + 1) * bundle_bytes")
            own = own[:int(slots) + 1]
        if total < 2:
            raise ValueError("a cache needs at least one slot of its own")
        if self.geometry is None:
            self.store = self.memory[base:base + total * B].view(total, B)
        else:   # rows of a unit: a table names an expert by the row its slot starts at
            unit = self.geometry.unit
            usable = self.memory.numel() // unit
            self.store = self.memory[:usable * unit].view(usable, unit)
        self.total = total
        self.scratch, self.own = own[-1], own[:-1]
        if not self.own:
            raise ValueError("a cache needs at least one slot of its own")
        swaps = rule.swap_slots(rules)
        # own slots a plan may need beside the ring: a layer's experts without a CPU tier, the link layers' reserve
        keep = (self.link_slots if cpu_tier else self.experts + swaps)
        self.plan_slots = keep   # which a shrink leaves too: without a CPU tier a miss with no slot is a lost route
        # an elastic cache: the slots backed first (of the widest size, where they are of several)
        room = int(slots) if self.elastic is not None or self.geometry is not None else len(self.own)
        if ring_slots is None:
            ring_slots = ring_for(room, self.experts, keep, self.elastic is not None)
            if not ring_slots:   # a cache asked to serve prompts that could stage none fails at its first prompt
                need = self.experts + keep + (1 if self.elastic is not None else 0)
                raise ValueError(
                    f"a cache of {room} own slots holds no prompt ring: a ring takes a layer's {self.experts} experts "
                    + ((f"beside the {keep} slots its link layers' misses may take a round, "
                        if self.link_layers else
                        f"beside the {keep} slots a plan may need without a CPU tier (every miss takes a slot), ")
                       if keep else "")
                    + f"so prompts take {need} slots or more ({need * B / 2**30:.2f} GiB of bundles); give the "
                    "cache that much device memory"
                    + (", or the CPU tier the misses" if keep and not self.link_layers else "")
                    + ", or make a decode-only cache with ring_slots 0")
        ring_slots = int(ring_slots)
        if ring_slots and ring_slots < self.experts:
            raise ValueError(f"a prompt ring holds a layer's every expert: {self.experts} slots or more, not "
                             f"{ring_slots} (or 0: no prompts)")
        if self.link_layers and room - ring_slots < keep:
            raise ValueError(f"the link layers' misses take slots: the cache's {room} own slots less its ring of "
                             f"{ring_slots} leave fewer than the {keep} a round may route in them")
        if not cpu_tier and room - ring_slots < keep:
            raise ValueError(f"without a CPU tier every miss takes a slot: the cache's {room} own slots less "
                             f"its ring of {ring_slots} and {swaps} swaps leave fewer than the {self.experts} experts "
                             "of a layer")
        if self.elastic is not None or self.geometry is not None:   # the ring at the front, in the prefix that stays
            self.ring_slots = self.own[:ring_slots] if ring_slots else []
        else:
            self.ring_slots = self.own[len(self.own) - ring_slots:] if ring_slots else []
        admit_quota, quota_tables = rule.admission(bool(cpu_tier), admit_quota, quota_tables)
        tables = None
        if quota_tables:
            tables = quota_tables if isinstance(quota_tables, dict) else {1: quota_tables}
        self.directory = dd.DeviceDirectory(self.layers, self.experts, total, self.device, second_touch=second_touch,
                                            count_routes=rule.counts_routes, admit_quota=admit_quota, quota=tables,
                                            kernel=kernel, spans=source.spans if self.flat else None,
                                            geometry=self.geometry)
        # a store the device cannot read in place may serve the plans' copies inside the stream all the same
        self.exchange = (source.exchange(self.device, self.directory.kernel)
                         if self._region is None and self.program is None else None)
        if self.exchange is not None:   # its buffer, made outside any capture
            self.exchange.before(self.directory.slot_key)
        self.floor = info["floor"] if lend is not None else None
        available = set(self.own) | {s for s, t in self._threshold.items() if t >= (self.floor or 0)}
        if self.elastic is not None:   # backed: slot 0 (scratch), then `slots` own slots, the ring their first
            if int(slots) <= len(self.ring_slots):
                raise ValueError(f"an elastic cache of {int(slots)} slots holds no slot beside its ring of "
                                 f"{len(self.ring_slots)}")
            self.backed = self._fitting((1 + int(slots)) * B)
            self.elastic.grow(self._end(self.backed))
            available &= set(range(self.backed))
        if ring == "fixed":
            available -= set(self.ring_slots)
        self.directory.set_unavailable([s for s in range(total) if s not in available])
        self._lent = {s for s in self._threshold if s in available}
        self.fill_blocks, self.fill_vector = int(fill_blocks), int(fill_vector)
        self.stage_routes = int(stage_routes) if stage_routes else self.experts
        self.staging = Beside(self.device)          # a prompt's layers staged ahead of the one that computes
        self.copy_stream = self.staging.stream
        self.ahead = Beside(self.device)            # a decode layer's misses copied before its rows are there
        self._counters = Reading(self.device, len(dd.COUNTERS) + 4)
        self._row_counters = torch.zeros(max(1, int(rows)), 2, dtype=torch.int64, device=self.device)
        # prompt state
        self._prompt_open = ring == "fixed"
        self._ring_now = list(self.ring_slots) if ring == "fixed" else []   # the ring slots this prompt step holds
        self._snapshot = None
        self._prompt_layer = None
        self._table = None          # the staged slot table of _prompt_layer, which every chunk of that layer reads
        self.holding = False        # the ring is kept past a step's end (end_prompt(hold=True)): a span of many steps
        self._ring = deque()        # live segments, oldest first
        self._ring_head = self._ring_used = 0
        self._staged = {}           # layer -> segment staged ahead
        self._reading = []          # the segments the last prompt() call's table reads
        cuda = self.device.type == "cuda"
        self._tables = torch.full((4, self.experts), dd.NOT_ROUTED, dtype=torch.int32, device=self.device)
        self._pinned = [torch.zeros(self.experts, dtype=torch.int32, pin_memory=cuda) for _ in range(4)]
        self._table_events = [None] * 4
        self._table_next = 0
        self.staged_copies = 0
        self.prompt_cpu_routes = 0   # prompt routes whose missed expert the CPU tier was given (prompt_cpu)
        self._few = {}               # this prompt step's chunk sizes whose routed misses are copied alone (_routes_few)
        self._needed = None          # the layer staged for its chunks' routes alone: the experts they routed so far
        self._whole = False          # a span's chunks together came to route most of a layer: later layers whole
        self.routed_chunks = 0       # the prompt steps' chunk sizes decided so
        self._last_layer = None
        self.pinned = {}            # slot -> key: the pinned core (pin()), which no plan, shrink or preload takes
        self.residency = rule(self, rules)
        if lend is not None:
            lend.on_reserve(self._lend_changed)

    # -- the source ----------------------------------------------------------------------------------------------
    def _source_region(self, source):
        if not source.mapped:   # a file tier: misses go through read() on the host
            return None
        host, device = source.region()
        keys = self.layers * self.experts
        if device is None and self.device.type == "cpu":
            device = host
        if host.numel() != keys * source.bundle_bytes:   # each layer's bundles at their own size
            return host, device
        return host.view(keys, -1), (device.view(keys, -1) if device is not None else None)

    def _sized(self, layout, slots, max_slots, ring_slots, kernel):
        """The cache's slots in several sizes (slot_sizes.Slots), or None: one size serves as well, or the directory's
        kernel, which plans and fills them in a capture, is not here."""
        if self.device.type == "cuda" and (not kernel or dd._kernel(self.device) is None):
            return None
        sizes = {int(layer): int(size) for layer, size in (layout.get("sizes") or {}).items()
                 if size <= self.bundle_bytes}
        ring = ring_for(slots, self.experts, self.experts, True) if ring_slots is None else int(ring_slots)
        most = max_slots if max_slots > slots else 0
        return slot_sizes.plan(sizes, self.experts, self.bundle_bytes, slots, most, ring, self.experts,
                               unit=int(layout.get("unit") or slot_sizes.UNIT))

    def _end(self, slots):
        """The bytes the first `slots` slots take, the scratch slot among them."""
        return self.geometry.ends[slots - 1] if self.geometry is not None else slots * self.bundle_bytes

    def _fitting(self, nbytes):
        """The slots, the scratch slot among them, that lie wholly in the cache's first `nbytes` bytes."""
        if self.geometry is not None:
            return bisect.bisect_right(self.geometry.ends, int(nbytes))
        return min(self.total, int(nbytes) // self.bundle_bytes)

    def _slot(self, slot):
        """One slot's bytes on the device."""
        if self.geometry is None:
            return self.store[slot]
        at, size = self.geometry.bundle(slot)
        return self.memory[at:at + size]

    def _bundle(self, key):
        """One bundle in the mapped store's host memory."""
        host = self._region[0]
        return self.directory.bundle_of(host, key) if self.flat else host[key]

    def _mapped(self):
        return self._region is not None and self._region[1] is not None

    def backed_slots(self):
        """Own slots backed now (an elastic cache), else every own slot; the prompt ring's are among them."""
        return self.backed - 1 if self.elastic is not None else len(self.own)

    def slot_bytes(self):
        """What an own slot takes of the device, on average over those backed now."""
        slots = self.backed_slots()
        return self.bundle_bytes if self.geometry is None else self._end(slots + 1) / (slots + 1)

    def give(self, nbytes):
        """An elastic cache gives back `nbytes` or more, as far as shrink() goes. Returns the slots left."""
        return self.shrink(max(0, self._fitting(max(0, self._end(self.backed) - int(nbytes))) - 1))

    def take(self, nbytes):
        """An elastic cache grows by the slots that fit in `nbytes` more. Returns the slots backed."""
        return self.grow(self._fitting(self._end(self.backed) + max(0, int(nbytes))) - 1)

    def grow(self, slots):
        """An elastic cache backs `slots` own slots (more than now): the new ones come empty and available. Between
        steps, never captured. Returns the slots backed."""
        if self.elastic is None:
            return len(self.own)
        want = min(self.total, 1 + int(slots))
        if want <= self.backed:
            return self.backed_slots()
        got = self._fitting(self.elastic.grow(self._end(want)))
        new = [s for s in range(self.backed, min(want, got))]
        self.backed = self.backed + len(new)
        if new:
            self.directory.set_available(new)
            self._snapshot = None
        return self.backed_slots()

    def shrink(self, slots):
        """An elastic cache gives back own slots past `slots`. Under the ranked policy the experts in those slots
        that outrank the coldest experts kept first move into those experts' slots (device to device), so a shrink
        loses the coldest experts, not whatever the last slots held. It keeps its ring and, without a CPU tier, the
        own slots a plan may need beside it (a layer's every expert and its swaps: a miss finds a slot or the route
        is lost), so a cache asked for more than it can give gives what it can. Between steps."""
        if self.elastic is None:
            return len(self.own)
        least = (self.geometry.least if self.geometry is not None
                 else 1 + len(self.ring_slots) + max(1, self.plan_slots))
        want = max(least, 1 + int(slots), max(self.pinned, default=0) + 2)
        if want >= self.backed:
            return self.backed_slots()
        self.torch.cuda.synchronize(self.device)
        self.residency.leave(want)
        self._compact(want)
        self.directory.set_unavailable(list(range(want, self.backed)))
        self._snapshot = None      # a prompt step's residency names slots that are gone or hold another expert now
        granule = self.elastic.gran
        keep = -(-self._end(want) // granule) * granule   # whole granules: a slot past `want` may stay backed
        self.elastic.shrink(keep)
        self.backed = want
        return self.backed_slots()

    def _compact(self, want):
        """The experts in the slots from `want` on that outrank the coldest experts (or empty slots) below it take
        those slots: the hottest leaving expert against the coldest kept one, while it ranks higher (ranked: its
        score; recent: the round it was last routed in)."""
        torch, d = self.torch, self.directory
        keys = d.slot_key[:self.backed].long()
        last = d.slot_last[:self.backed]
        rank = self.residency.rank(keys, last)
        if rank is None:
            return 0
        rank = torch.where(keys >= 0, rank, torch.full_like(rank, float("-inf")))
        if self.pinned:   # the pinned core stays where it is
            rank[torch.tensor(sorted(self.pinned), device=self.device)] = float("inf")
        at = torch.arange(self.backed, device=self.device)
        leaving = torch.nonzero((at >= want) & (keys >= 0)).flatten()
        kept = torch.nonzero((at >= 1) & (at < want) & (keys >= dd.EMPTY)).flatten()   # slot 0 is the scratch slot
        if not leaving.numel() or not kept.numel():
            return 0
        leaving = leaving[torch.argsort(rank[leaving], descending=True, stable=True)]
        kept = kept[torch.argsort(rank[kept], stable=True)]
        n = min(leaving.numel(), kept.numel())
        moves = int(torch.cumprod((rank[leaving[:n]] > rank[kept[:n]]).long(), 0).sum())
        if not moves:
            return 0
        src, dst = leaving[:moves], kept[:moves]
        for i in range(0, moves, 32):
            self.store.index_copy_(0, dst[i:i + 32], self.store.index_select(0, src[i:i + 32]))
        d.assign(list(zip(keys[src].tolist(), dst.tolist())), last=last[src].tolist())
        return moves

    def round_problems(self):
        """Why a round that plans through this cache cannot be captured, or [] (crit_plugins.rounds)."""
        if self._mapped() or self.exchange is not None:
            return []
        return ["the expert source is a file tier whose misses are read on the host: "
                + (getattr(self.source, "why_not", None) or "it serves none inside the device's stream")]

    # -- decode --------------------------------------------------------------------------------------------------
    def plan(self, layer, ids, rows=None, decided=None, ahead=False):
        """The slot table of one routed layer ([experts] int32 on the device) for ids ([tokens][top], the router's):
        hits pinned, misses admitted by the policy and copied in before anything later on the stream reads the store.
        rows: the batch's row of each token ([tokens] int64, RoundBatch.rows_t), to count each row's reads and hits
        for count_round(). decided(slots), when given, runs between the plan and its copies (a dispatch posting the
        CPU tier's routes before the link is busy). ahead: the copies go on a stream beside the current one (from a
        mapped store by the directory's kernel; in line otherwise), and land() comes before the layer reads the store.
        Capture-safe with a mapped store, after one call at the shape outside capture."""
        torch = self.torch
        self.land()   # copies ahead nobody read (a step that failed): they take their slots before this plan does
        capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if not capturing:
            if self._prompt_open and self.ring_mode == "borrow" and not self.holding:
                self.end_prompt()
            if (self._last_layer is not None and layer <= self._last_layer) or not self.residency.listed:
                self.start_round(None)
            self._last_layer = layer
            self._snapshot = None
            if rows is not None and rows.numel() and int(rows.max()) >= self._row_counters.shape[0]:
                raise ValueError(f"a row past the cache's {self._row_counters.shape[0]} row counters (rows=)")
        top = ids.shape[-1] if ids.dim() > 1 else 1
        if self._trace_pos is not None:
            self._record(layer, ids.reshape(-1, top), capturing)
        recent = self.residency.call()
        # A store that keeps what the cache evicts (a file tier's host tier) is told which slots held what before
        # the plan gave them away.
        prior = None
        if self.exchange is not None:
            self.exchange.before(self.directory.slot_key)
        elif not capturing and self.program is None and self.source.retains:
            prior = self.directory.slot_key.clone()
        link = recent is not None and layer in self.link_layers
        self.directory.plan(layer, ids, top, rows, self._row_counters if rows is not None else None, recent=recent,
                            link=link)
        table = self.directory.tables[layer]
        if decided is not None:
            decided(table)
        if link:   # its misses copied in now, before the layer reads them: the CPU tier does not compute them
            self._fill(layer, min(ids.numel(), self.experts), capturing, prior, ahead=ahead)
            if not capturing and int(self.directory.state[2]) & 2:
                raise RuntimeError(f"a plan of link layer {layer} found no victim for a miss: the cache lost a route "
                                   f"(its reserve of {self.link_slots} slots a round is smaller than what it routed)")
            return table
        if recent is not None:
            self.residency.fill(recent[3], capturing)   # beside the round: the CPU tier computes these misses now
            return table
        self._fill(layer, min(ids.numel(), self.experts), capturing, prior, ahead=ahead)
        if not capturing and not self.cpu_tier and int(self.directory.state[2]) & 2:
            raise RuntimeError("a plan found no victim for a miss and no CPU tier computes it: the cache lost a route")
        return table

    def _record(self, layer, ids, capturing):
        torch = self.torch
        top = ids.shape[1]
        if self._trace is None:
            if capturing:
                raise RuntimeError("plan once outside a capture before capturing a recording cache")
            self._trace = torch.full((self._trace_rows, 1 + top), -1, dtype=torch.int32, device=self.device)
            self._trace_steps = {}
        if self._trace.shape[1] != 1 + top:
            raise ValueError(f"a recording cache records {self._trace.shape[1] - 1} routes a token, not {top}")
        n = ids.shape[0]
        step = self._trace_steps.get(n)
        if step is None:
            if capturing:
                raise RuntimeError(f"plan {n} tokens once outside a capture before capturing a recording cache")
            step = self._trace_steps[n] = torch.arange(n, dtype=torch.int64, device=self.device)
        at = (self._trace_pos + step) % self._trace_rows
        row = torch.cat([torch.full((n, 1), int(layer), dtype=torch.int32, device=self.device), ids.to(torch.int32)], 1)
        self._trace.index_copy_(0, at, row)
        self._trace_pos.add_(n)

    def routes(self):
        """The recorded decode routes, oldest first: [(layer, [experts])], one per token and routed layer (ids -1, rows a
        round holds, left out); synchronizes. Empty without record_routes."""
        if self._trace is None:
            return []
        total, rows = int(self._trace_pos.item()), self._trace_rows
        data = self._trace.cpu().tolist()
        order = range(total) if total <= rows else range(total - rows, total)
        out = []
        for i in order:
            layer, *ids = data[i % rows]
            kept = [e for e in ids if e >= 0]
            if kept:
                out.append((layer, kept))
        return out

    def land(self):
        """The copies of a plan made ahead land before anything later on the current stream."""
        self.ahead.join()

    def _fill(self, layer, limit, capturing, prior=None, ring=False, ahead=False):
        """The copies of the layer's plan. prior: the slots' keys before the plan (a store that retains evicted
        bundles gets them back first); ring: the copies go to a prompt's ring slots, which nothing keeps; ahead: on the
        stream beside the current one, where the directory's kernel copies them from a mapped store (it allocates
        nothing, so a captured round's memory is one stream's)."""
        if self._mapped():
            if ahead and self.directory.kernel is not None:
                with self.ahead.fork():
                    self._fill(layer, limit, capturing)
                return
            self.directory.fill(layer, self.store, self._region[1], self.scratch, limit, self.fill_blocks,
                                self.fill_vector, self.program)
            return
        if self.exchange is not None and not ring:   # the host brings each bundle and takes the evicted one, in stream
            d = self.directory
            self.exchange.fill(d.copies[layer], d.copy_count[layer:layer + 1], self.store, d.state)
            if not capturing:
                self.exchange.check()
            return
        if capturing:
            raise RuntimeError("the expert source has no device-readable region (a file tier): plan() reads its misses "
                               "on the host and cannot be captured (round_problems says why)")
        count = int(self.directory.copy_count[layer].item())
        if count:
            pairs = [tuple(job) for job in self.directory.copies[layer][:count].tolist()]
            if prior is not None:
                self._retain(pairs, prior)
            self._copy_bundles(pairs, keep=ring)

    def _retain(self, pairs, prior):
        """The bundles the plan's copies replace go back to the store on the host before their slots are written."""
        torch = self.torch
        slots = torch.tensor([slot for _, slot in pairs], dtype=torch.int64, device=self.device)
        held = prior[slots].tolist()
        evicted = [(key, slot) for key, (_, slot) in zip(held, pairs) if key >= 0]
        if evicted:
            rows = self.store[torch.tensor([slot for _, slot in evicted], dtype=torch.int64, device=self.device)]
            self.source.retain([key for key, _ in evicted], rows.cpu())

    def row_counters(self):
        """The per-row reads and hits plans with rows= add ([rows][2] int64 on the device: rows the constructor's)."""
        return self._row_counters

    def count_round(self, view):
        """A captured round's counters (crit_plugins.rounds; docs/PLUGINS.md, Captured rounds): each row's
        distinct expert reads and device hits of the round's plans (made with rows=) ADDED into
        view.counter("expert_reads") and view.counter("expert_hits"), and the cache's own row counters zeroed.
        Capture-safe."""
        reads, hits = view.counter("expert_reads"), view.counter("expert_hits")
        rows = reads.shape[0]
        if rows > self._row_counters.shape[0]:
            raise ValueError(f"the round has {rows} rows, the cache's row counters {self._row_counters.shape[0]}")
        reads.add_(self._row_counters[:rows, 0])
        hits.add_(self._row_counters[:rows, 1])
        self._row_counters.zero_()
        self.residency.join()   # a side stream's copies rejoin inside the round
        self.land()

    def start_round(self, view):
        """A decode or verify round starts (crit_plugins.rounds calls it inside the captured round; plan() outside a
        capture when it sees a new round): the residency's work between rounds, capture-safe."""
        self.residency.round()
        if not (self.device.type == "cuda" and self.torch.cuda.is_current_stream_capturing()):
            self._last_layer = None   # the round's first plan does not start another

    # -- prompts -------------------------------------------------------------------------------------------------
    def prompt(self, layer, ids, stream=None):
        """(store, slot table) for a prompt chunk's routes of one layer: resident experts read in place, the others from
        ring slots; nothing admitted. Host-driven, not captured; end_prompt() ends the step."""
        torch = self.torch
        if not self.ring_slots:
            raise ValueError("the cache has no prompt ring (ring_slots 0): it serves decode plans only")
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prompt() is host-driven (residency snapshots, ring segments, copy-engine staging) and "
                               "cannot be captured: a prompt forward that calls it runs eagerly")
        stream = stream or (torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None)
        if self._prompt_open and self._table is not None and layer == self._prompt_layer:
            # The layer is staged: another chunk of a span run layer by layer reads its experts where the first
            # chunk found them. After a step's end (a held ring) the residency is read again: decode plans ran
            # meanwhile, and what left the cache since is staged beside what the ring holds. A layer staged for its
            # chunks' routes alone has what this chunk routes beyond them staged beside.
            if self._needed is not None:
                self._table = self._partial_table(layer, ids, stream)
            elif self._snapshot is None:
                self._table = self._restaged(layer, stream)
            return self.store, self._table
        staged = ids.numel() >= self.stage_routes and self._region is not None and self.copy_stream is not None
        want = len(self.ring_slots) if staged else min(len(self.ring_slots), self.experts, max(1, ids.numel()))
        if self._prompt_open and want > len(self._ring_now):
            self.end_prompt()          # a longer chunk than the step began with: the ring is borrowed again, larger
        if not self._prompt_open:
            self._open_prompt(want)
        if self._prompt_layer is not None and layer <= self._prompt_layer:
            self._snapshot = None      # a new prompt step: rounds may have run since (captured ones too)
        self._prompt_layer, self._table = layer, None
        for segment in self._reading:  # the layer before read its segments: everything on the stream so far
            segment.consumed = self._event(stream) or True
        self._reading = []
        self._needed = None
        if (staged and ids.numel() < ROUTED_CHECK * self.stage_routes and not self._whole
                and self._routes_few(layer, ids, stream)):
            self._needed = [False] * self.experts
            self._table = self._partial_table(layer, ids, stream)
            return self.store, self._table
        if staged:
            self._table = self._prompt_staged(layer, stream)
            return self.store, self._table
        return self.store, self._prompt_routed(layer, ids, stream)

    def _routed(self, ids):
        """[experts] booleans on the host: the experts a chunk's routes name (an id below 0 names none)."""
        routed = self.torch.zeros(self.experts + 1, dtype=self.torch.bool, device=ids.device)
        routed[ids.reshape(-1).long().clamp(-1, self.experts - 1)] = True   # an id of -1: the spare last entry
        return routed[:self.experts].cpu().tolist()

    def _routes_few(self, layer, ids, stream):
        """Whether a prompt chunk of a few times stage_routes routes is one for which only the experts it routes
        are staged: it routes at most ROUTED_SHARE of the layer's experts that are not resident. Decided at a
        prompt step's first such layer for the chunks of that size in the step (a text routes its layers alike, and
        a staged layer's copies for the next would be thrown away where the next decided otherwise)."""
        size = int(ids.numel())
        found = self._few.get(size)
        if found is None:
            missing = self._missing(layer, self._residency(stream))
            routed = self._routed(ids)
            need = sum(1 for e in missing if routed[e])
            found = self._few[size] = bool(missing) and need <= ROUTED_SHARE * len(missing)
            self.routed_chunks += found
        return found

    def _partial_table(self, layer, ids, stream):
        """The slot table of a layer staged for its chunks' routes alone, with this chunk's: the experts the layer's
        chunks routed so far (_needed) each at its cache slot where resident, else at a ring slot it was staged
        into; what this chunk routes beyond them, and what left the cache since (a held ring: decode plans ran
        between a span's steps), is staged beside. An expert no chunk routed has no slot: no row reads it."""
        routed, needed = self._routed(ids), self._needed
        fresh = not any(needed)
        new = [e for e in range(self.experts) if routed[e] and not needed[e]]
        if not new and not fresh and self._snapshot is not None:
            return self._table   # nothing beyond what the layer's chunks before it had staged
        for e in new:
            needed[e] = True
        for segment in self._staged.values():   # staged ahead for a whole layer: this one reads its routes only
            stream.wait_event(segment.staged)
            segment.consumed = self._event(stream) or True
        self._staged.clear()
        if self._snapshot is None:
            self.residency.settle()
        snapshot = self._residency(stream)
        base, key_slot = layer * self.experts, snapshot[0]
        segments = [] if fresh else self._reading
        missing = [e for e in range(self.experts) if needed[e] and key_slot[base + e] < 0
                   and not any(e in s.ring_of for s in segments)]
        if missing:
            segment = self._stage(layer, missing)
            if segment is None:
                raise RuntimeError("the prompt ring is held by segments not yet read: give it twice the experts of a "
                                   "layer")
            segments.append(segment)
        table, away, staged = [], 0, 0
        for e in range(self.experts):
            slot = key_slot[base + e]
            if slot < 0:
                away += 1
                slot = next((s.ring_of[e] for s in segments if e in s.ring_of), dd.NOT_ROUTED)
                staged += slot != dd.NOT_ROUTED
            table.append(slot)
        if not fresh and staged > ROUTED_SHARE * away:   # a span's chunks together route them: later layers whole
            self._whole = True
        for segment in segments:
            stream.wait_event(segment.staged)
        self._reading = segments
        return self._upload(table, stream)

    def prompt_cpu(self, layer, ids, cpu_us, link_us, wins=1.0, stream=None):
        """The slot table of a short prompt chunk whose misses the CPU tier computes: each resident expert's slot and
        -2 for the others ([experts] int32, as a plan's that sends a miss to the CPU tier), nothing copied, nothing
        admitted, no ring borrowed. None where the link serves the chunk sooner, and the caller then asks prompt():
        cpu_us is a missed route on the CPU tier and link_us a bundle over the link, as the caller measured them, and
        the CPU takes the chunk where its missed routes cost under `wins` of their experts' copies (a route of an
        expert the tier has just read costs it less than the first, so the CPU's side is an upper bound). None also
        for a chunk of stage_routes routes or more (it routes nearly every expert of the layer, each for many rows:
        the link's), for a layer that is staged, for a link layer (the CPU tier does not compute its experts), and
        without a CPU tier. Host-driven, not captured."""
        torch = self.torch
        if (not self.cpu_tier or layer in self.link_layers or ids.numel() >= self.stage_routes
                or (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
                or (self._prompt_open and self._table is not None and layer == self._prompt_layer)):
            return None
        stream = stream or (torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None)
        if self._prompt_layer is None or layer <= self._prompt_layer:
            self._snapshot = None      # a new prompt step: rounds may have run since (captured ones too)
        if self._snapshot is None:
            self.residency.settle()
        snapshot = self._residency(stream)
        routes = [int(e) for e in ids.reshape(-1).tolist() if 0 <= int(e) < self.experts]
        missing = set(self._missing(layer, snapshot, sorted(set(routes))))
        missed = sum(1 for e in routes if e in missing)
        if missed * float(cpu_us) >= float(wins) * len(missing) * float(link_us) and missing:
            return None
        self._prompt_layer, self._table = layer, None
        for segment in self._reading:  # the layer before read its segments: everything on the stream so far
            segment.consumed = self._event(stream) or True
        self._reading = []
        base, key_slot = layer * self.experts, snapshot[0]
        self.prompt_cpu_routes += missed
        return self._upload([key_slot[base + e] if key_slot[base + e] >= 0 else dd.CPU for e in range(self.experts)],
                            stream)

    def _upload(self, table, stream):
        """A host-made slot table on the device, through a pinned buffer no copy still reads."""
        torch = self.torch
        if self.geometry is not None:   # by where each slot lies, as a plan's table
            places = self.geometry.places
            table = [places[slot] if slot >= 0 else slot for slot in table]
        if self.device.type != "cuda":
            return torch.tensor(table, dtype=torch.int32, device=self.device)
        i = self._table_next
        self._table_next = (i + 1) % len(self._pinned)
        if self._table_events[i] is not None:
            self._table_events[i].synchronize()
        self._pinned[i].copy_(torch.tensor(table, dtype=torch.int32))
        with torch.cuda.stream(stream):
            self._tables[i].copy_(self._pinned[i], non_blocking=True)
        self._table_events[i] = self._event(stream)
        return self._tables[i]

    def _event(self, stream):
        if stream is None:
            return None
        event = self.torch.cuda.Event()
        event.record(stream)
        return event

    def _open_prompt(self, count):
        """A prompt step borrows the ring's first `count` slots: their experts are dropped until end_prompt()."""
        self.residency.settle()
        self._ring_now = self.ring_slots[:count]
        self.directory.set_unavailable(self._ring_now)
        self._snapshot = None
        self._prompt_open = True
        self._few, self._needed, self._whole = {}, None, False

    def end_prompt(self, hold=False):
        """The prompt step is over (the model calls it at the end of every step that called prompt()): staged copies
        land before anything later on the stream, later staging waits for the layers that read the ring, a borrowed
        ring goes back to the cache. hold: the prompt goes on in a later step (a span run layer by layer over several
        steps), so the ring stays borrowed with what is staged in it; the residency is read again by the next step's
        first prompt(), since decode plans may run in the slots beside the ring meanwhile."""
        self._snapshot = None      # the next step reads the residency again, whatever this one read
        if not self._prompt_open:
            return
        cuda = self.device.type == "cuda"
        stream = self.torch.cuda.current_stream(self.device) if cuda else None
        for segment in list(self._ring):
            if segment.staged is not None and stream is not None:
                stream.wait_event(segment.staged)
        if cuda:
            self.copy_stream.wait_event(self._event(stream))
        self.holding = bool(hold) and self.ring_mode == "borrow"
        if self.holding:
            return
        self._table = self._needed = None
        self._ring.clear()
        self._staged.clear()
        self._reading = []
        self._ring_head = self._ring_used = 0
        self._prompt_layer = None
        self._snapshot = None
        if self.ring_mode == "borrow":
            self.directory.set_available(self._ring_now)
            self._ring_now = []
            self._prompt_open = False

    def _residency(self, stream):
        if self._snapshot is None:
            if stream is not None:
                stream.synchronize()
            self._snapshot = self.directory.snapshot()
        return self._snapshot

    def _allocate(self, layer, count, waiter):
        """A ring segment of `count` slots for `layer`, reusing the oldest consumed segments' slots (`waiter`, a stream,
        waits for the layers that read them). None when segments not yet read hold the room."""
        size = len(self._ring_now)
        if count > size:
            raise ValueError(f"{count} prompt misses of one layer do not fit the ring's {size} slots")
        while size - self._ring_used < count:
            if not self._ring or self._ring[0].consumed is None:
                return None
            old = self._ring.popleft()
            if waiter is not None and old.consumed is not True:
                waiter.wait_event(old.consumed)
            self._ring_used -= len(old.positions)
        positions = [(self._ring_head + i) % size for i in range(count)]
        self._ring_head = (self._ring_head + count) % size
        self._ring_used += count
        segment = _Segment(layer, positions)
        self._ring.append(segment)
        return segment

    def _stage(self, layer, missing):
        """The bundles of `missing` experts of `layer` copied into a new ring segment on the copy stream (consecutive
        keys into consecutive ring slots in one copy), or None when the ring has no room."""
        segment = self._allocate(layer, len(missing), self.copy_stream)
        if segment is None:
            return None
        ring = [self._ring_now[p] for p in segment.positions]
        keys = [layer * self.experts + e for e in missing]
        segment.ring_of = dict(zip(missing, ring))
        with self.staging.on():
            if self.program is not None:
                self._stage_by_program(keys, ring)
            else:
                i = 0
                while i < len(keys):
                    j = i + 1
                    while j < len(keys) and keys[j] == keys[j - 1] + 1 and ring[j] == ring[j - 1] + 1:
                        j += 1
                    self._copy_run(layer, keys[i] - layer * self.experts, ring[i], j - i)
                    i = j
            segment.staged = self._event(self.copy_stream)
        self.staged_copies += len(keys)
        return segment

    def _copy_run(self, layer, expert, slot, count):
        """`count` experts of a layer from `expert` on into as many ring slots from `slot` on, in one copy."""
        B, first = self.bundle_bytes, layer * self.experts + expert
        if self.geometry is None:
            rows = self.store[slot:slot + count]
        else:   # the ring's slots are of the widest kind, one after another
            at = self.geometry.bundle(slot)[0]
            rows = self.memory[at:at + count * B].view(count, B)
        if not self.flat:
            rows.copy_(self._region[0][first:first + count], non_blocking=True)
            return
        at, own = self.source.span(first)
        bundles = self._region[0][at:at + count * own].view(count, own)
        if self.copy_stream is not None:
            copy_rows(rows, bundles, own)
        else:
            rows[:, :own].copy_(bundles)

    def _stage_by_program(self, keys, ring):
        """A store in another layout (CSF scales), on the copy stream: chunks of its bundles copied by the copy engine
        into a device buffer (consecutive keys in one copy), each rebuilt into its ring slots by the program fill
        before the next chunk reuses the buffer (one stream: in order)."""
        torch = self.torch
        if self._raw is None:
            self._raw = torch.empty(self.raw_chunk, self.program.store_bytes, dtype=torch.uint8, device=self.device)
        host = self._region[0]
        for at in range(0, len(keys), self.raw_chunk):
            part, slots = keys[at:at + self.raw_chunk], ring[at:at + self.raw_chunk]
            i = 0
            while i < len(part):
                j = i + 1
                while j < len(part) and part[j] == part[j - 1] + 1:
                    j += 1
                self._raw[i:j].copy_(host[part[i]:part[i] + j - i], non_blocking=True)
                i = j
            self.directory.fill_jobs(list(enumerate(slots)), self.store, self._raw, self.scratch, self.program,
                                     self.fill_blocks)

    def _missing(self, layer, snapshot, experts=None):
        base, key_slot = layer * self.experts, snapshot[0]
        return [e for e in (range(self.experts) if experts is None else experts) if key_slot[base + e] < 0]

    def _prompt_staged(self, layer, stream):
        snapshot = self._residency(stream)
        missing = self._missing(layer, snapshot)
        segments = []
        staged = self._staged.pop(layer, None)
        for other in list(self._staged.values()):   # staged ahead for another layer than the one asked: let it go
            stream.wait_event(other.staged)
            other.consumed = self._event(stream)
        self._staged.clear()
        if staged is not None:
            segments.append(staged)
            missing = [e for e in missing if e not in staged.ring_of]   # not resident any more since it was staged
        if missing or staged is None:
            segment = self._stage(layer, missing)
            if segment is None:
                raise RuntimeError("the prompt ring is held by segments not yet read: give it twice the experts of a "
                                   "layer")
            segments.append(segment)
        table = self._layer_table(layer, snapshot, segments, stream)
        self._reading = segments
        following = layer + 1    # the next layer of this step, staged under this one
        if following < self.layers and following not in self._staged:
            ahead = self._stage(following, self._missing(following, snapshot))
            if ahead is not None:
                self._staged[following] = ahead
        return table

    def _layer_table(self, layer, snapshot, segments, stream):
        """The slot table of a staged layer on the device: each expert's cache slot where the snapshot has it
        resident, else its ring slot in `segments`, read once their copies landed."""
        base, key_slot = layer * self.experts, snapshot[0]
        table = []
        for e in range(self.experts):
            slot = key_slot[base + e]
            if slot < 0:
                slot = next(s.ring_of[e] for s in segments if e in s.ring_of)
            table.append(slot)
        for segment in segments:
            stream.wait_event(segment.staged)
        return self._upload(table, stream)

    def _restaged(self, layer, stream):
        """The staged layer's table after the residency moved (a held ring: decode plans ran since the layer was
        staged): the experts that left the cache meanwhile are staged beside the layer's segments, in the ring
        slots of the next layer, which was staged ahead and is staged again when its turn comes."""
        self.residency.settle()
        snapshot = self._residency(stream)
        segments = self._reading
        missing = [e for e in self._missing(layer, snapshot) if not any(e in s.ring_of for s in segments)]
        if missing:
            # The ring's newest segment is the next layer's, staged ahead, which nothing read: its slots are taken
            # back first, so the layer's own segments stay the ring's newest and what left the cache always finds
            # room beside them (the copy stream runs in order: what is staged there now lands after it).
            for other in self._staged.values():
                if self._ring and self._ring[-1] is other:
                    self._ring.pop()
                    self._ring_head = (self._ring_head - len(other.positions)) % len(self._ring_now)
                    self._ring_used -= len(other.positions)
            self._staged.clear()
            segment = self._stage(layer, missing)
            if segment is None:
                raise RuntimeError("the prompt ring has no room for the experts that left the cache while a layer "
                                   "was held staged: give it twice the experts of a layer")
            segments.append(segment)
        return self._layer_table(layer, snapshot, segments, stream)

    def _prompt_routed(self, layer, ids, stream):
        torch = self.torch
        for segment in self._staged.values():   # staged ahead for a long chunk; this step reads its routes only
            if stream is not None:
                stream.wait_event(segment.staged)
            segment.consumed = self._event(stream) or True
        self._staged.clear()
        snapshot = self._residency(stream)
        routed = sorted({int(e) for e in ids.reshape(-1).tolist() if 0 <= int(e) < self.experts})
        segment = self._allocate(layer, max(1, len(self._missing(layer, snapshot, routed))), stream)
        if segment is None:
            raise RuntimeError("the prompt ring is held by segments not yet read")
        ring = torch.tensor([self._ring_now[p] for p in segment.positions], dtype=torch.int32, device=self.device)
        context = torch.cuda.stream(stream) if stream is not None else _Nothing()
        with context:
            self.directory.plan(layer, ids, ids.shape[-1] if ids.dim() > 1 else 1, ring=ring)
            self._fill(layer, ring.numel(), False, ring=True)
        self._reading = [segment]
        return self.directory.tables[layer]

    # -- warm start ----------------------------------------------------------------------------------------------
    def preload(self, keys):
        """Maps keys (layer * experts + expert, a residency profile's order) to the available slots in slot order,
        copies their bundles and waits; the clock starts after the last. Between requests, never captured."""
        self.end_prompt()
        self.residency.settle()
        key_slot, slot_key = self.directory.snapshot()
        slots = [s for s in range(self.total) if slot_key[s] not in (dd.RESERVED, dd.UNAVAILABLE)
                 and s not in self.pinned]
        kinds = self.geometry.kinds if self.geometry is not None else [0] * self.total
        free = {kind: deque() for kind in set(kinds)}
        for s in slots:
            free[kinds[s]].append(s)
        pairs, seen, last = [], set(), {}
        for k in keys:
            if len(pairs) == len(slots):
                break
            k = int(k)
            if not 0 <= k < self.layers * self.experts or key_slot[k] >= 0 or k in seen:
                continue
            kind = self.directory._kind(k // self.experts)
            if not free[kind]:   # every slot of the layer's size is taken
                continue
            seen.add(k)
            last[kind] = free[kind].popleft()
            pairs.append((k, last[kind]))
        # recent residency: a preloaded expert leaves before any routed one, the profile's coldest first
        self.directory.assign(pairs, last=[-1 - i for i in range(len(pairs))])
        for kind, slot in last.items():
            self.directory.set_hand(slot + 1, kind)
        self._copy_bundles(pairs)
        if self.device.type == "cuda":
            self.torch.cuda.current_stream(self.device).synchronize()
        self._snapshot = None
        return pairs

    def pin(self, keys):
        """The pinned core: these keys' bundles in slots of their own for good. No plan lists such a slot as a
        victim, no shrink gives it back (the cache never shrinks below its core) and no preload or prompt ring
        takes it, so an expert of the core never misses and its bundle is never read from the store again: a store
        that left it out (leave()) holds each of them once, on the device. Under the recent policy, before anything
        is resident (right after the cache is made); each bundle is read with the store's read(). Returns the
        (key, slot) pairs."""
        torch = self.torch
        if self.policy != "recent":
            self.residency.pin(())   # refused: only the recent rule keeps slots out of its victims
        if self.pinned:
            raise ValueError("the cache has its pinned core already")
        keys = list(dict.fromkeys(int(k) for k in keys))
        if any(not 0 <= k < self.layers * self.experts for k in keys):
            raise ValueError("a key to pin is outside the cache's layers and experts")
        self.end_prompt()
        self.residency.settle()
        key_slot, slot_key = self.directory.snapshot()
        ring = set(self.ring_slots)
        slots = [s for s in range(self.total) if slot_key[s] == dd.EMPTY and s != self.scratch and s not in ring]
        if any(key_slot[k] >= 0 for k in keys) or len(keys) > len(slots) - 1:
            raise ValueError(f"a pinned core of {len(keys):,} experts needs as many empty slots beside the ring and "
                             f"one more for the experts that come and go: {len(slots):,} are empty (pin before any "
                             "preload)")
        pairs = list(zip(keys, slots))
        cuda = self.device.type == "cuda"
        for first in range(0, len(pairs), 64):   # through read(): a store that left them out reads its file
            part = pairs[first:first + 64]
            staging = torch.empty(len(part), self.bundle_bytes, dtype=torch.uint8, pin_memory=cuda)
            self.source.read([k for k, _ in part], staging)
            for i, (_, slot) in enumerate(part):
                self.store[slot].copy_(staging[i], non_blocking=True)
            if cuda:
                torch.cuda.current_stream(self.device).synchronize()   # the staging buffer is read before it goes
        self.directory.assign(pairs)
        self.pinned = {slot: key for key, slot in pairs}
        if pairs:
            self.residency.pin(torch.tensor([slot for _, slot in pairs], device=self.device))
        self._snapshot = None
        return pairs

    def pinned_intact(self):
        """Whether every slot of the pinned core still holds its key (synchronizes): a check for tests and reports."""
        if not self.pinned:
            return True
        slots = self.torch.tensor(sorted(self.pinned), device=self.device)
        keys = self.torch.tensor([self.pinned[s] for s in sorted(self.pinned)], dtype=self.directory.slot_key.dtype,
                                 device=self.device)
        return bool((self.directory.slot_key[slots] == keys).all())

    def warm(self, profile):
        """preload() from a residency profile: a list of keys, a dict with "keys", or a profile file
        (residency_profile.load_profile, checked against this cache's geometry)."""
        if isinstance(profile, (str, bytes)) or hasattr(profile, "__fspath__"):
            profile = residency_profile.load_profile(profile, self.layers, self.experts, len(self.own))
        keys = profile["keys"] if isinstance(profile, dict) else profile
        return self.preload(keys)

    def _copy_bundles(self, pairs, stream=None, keep=False):
        """(key, slot) bundles copied from the source by the copy engine on `stream` (the current one by default).
        keep: the slots are a prompt's ring, so a store with a host tier keeps its copy."""
        torch = self.torch
        if not pairs:
            return
        cuda = self.device.type == "cuda"
        stream = stream or (torch.cuda.current_stream(self.device) if cuda else None)
        if self.program is not None:
            self._copy_by_program(pairs, stream)
            return
        if self._region is None:
            staging = torch.empty(len(pairs), self.bundle_bytes, dtype=torch.uint8, pin_memory=cuda)
            self.source.read([k for k, _ in pairs], staging, keep=keep)
            with (torch.cuda.stream(stream) if cuda else _Nothing()):
                for i, (_, slot) in enumerate(pairs):
                    self.store[slot].copy_(staging[i], non_blocking=True)
            if cuda:
                stream.synchronize()   # the staging buffer is read before it goes
            return
        with (torch.cuda.stream(stream) if cuda else _Nothing()):
            for key, slot in pairs:
                bundle = self._bundle(key)
                self._slot(slot)[:bundle.numel()].copy_(bundle, non_blocking=True)

    def _copy_by_program(self, pairs, stream):
        """(key, slot) bundles of a store in another layout, rebuilt by the program on the device: from the mapped
        store, or (a file tier) read into memory and copied up first."""
        torch = self.torch
        cuda = self.device.type == "cuda"
        with (torch.cuda.stream(stream) if cuda else _Nothing()):
            if self._mapped():
                self.directory.fill_jobs(pairs, self.store, self._region[1], self.scratch, self.program,
                                         self.fill_blocks)
                return
            raw = torch.empty(len(pairs), self.program.store_bytes, dtype=torch.uint8, pin_memory=cuda)
            self.source.read([k for k, _ in pairs], raw)
            raw = raw.to(self.device, non_blocking=True)
            self.directory.fill_jobs([(i, s) for i, (_, s) in enumerate(pairs)], self.store, raw, self.scratch,
                                     self.program, self.fill_blocks)
            if cuda:
                stream.synchronize()   # the read buffer goes once the fill has used it

    # -- lent memory ---------------------------------------------------------------------------------------------
    def _lend_changed(self, floor):
        """The KV pool's floor moved (pages [0, floor) may hold KV): lent slots below it are reclaimed before those
        pages are written, slots above it lent again. Returns (low, high): call again once the floor falls to low or a
        page at or past high is handed out. Host work between steps, never inside a capture."""
        if self.device.type == "cuda" and self.torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the KV pool changed its pages inside a capture: lent slots are reclaimed between steps")
        self.residency.settle()
        reclaim = sorted(s for s in self._lent if self._threshold[s] < floor)
        relend = sorted(s for s, t in self._threshold.items() if t >= floor and s not in self._lent)
        if reclaim:
            self.directory.set_unavailable(reclaim)
            self._lent.difference_update(reclaim)
            if self._snapshot is not None:
                key_slot, slot_key = self._snapshot
                for s in reclaim:
                    if slot_key[s] >= 0:
                        key_slot[slot_key[s]] = -1
                    slot_key[s] = dd.UNAVAILABLE
        if relend:
            self.directory.set_available(relend)
            self._lent.update(relend)
            if self._snapshot is not None:
                for s in relend:
                    self._snapshot[1][s] = dd.EMPTY
        self.floor = floor
        return self._lend_bounds()

    def _lend_bounds(self):
        held = [self._threshold[s] for s in self._lent]
        free = [t for s, t in self._threshold.items() if s not in self._lent]
        return (max(free) if free else -1), (min(held) if held else self._pages)

    # -- telemetry -----------------------------------------------------------------------------------------------
    def telemetry(self, sync=False):
        """{slots, resident, lent, reads, hits, fills, fill_bytes, cpu, prompt_reads, prompt_hits, prompt_copies,
        failure, swaps, kernel}: decode plans' distinct experts read and hit, copies and their bytes (decode fills,
        swaps and prompt staging), misses sent to the CPU tier. Without sync it never waits for the device: the counters
        of the last snapshot that has landed (a copy on a stream of its own to pinned memory, started by the call
        before, in relaxed capture mode so a capture on another thread goes on; the first call waits for one; inside a
        capture on this thread, the last snapshot). sync: the counters now."""
        values = (self._counters.now if sync else self._counters.take)(self._gather)
        names = dd.COUNTERS + ("failure", "slots", "resident", "swaps")
        c = dict(zip(names, values)) if values else dict.fromkeys(names, 0)
        prompt_copies = c["prompt_copies"] + self.staged_copies
        fills = c["fills"] + c["swaps"] + prompt_copies
        return {"slots": c["slots"], "resident": c["resident"], "lent": len(self._lent), "reads": c["reads"],
                "hits": c["hits"], "fills": c["fills"], "fill_bytes": fills * self.bundle_bytes, "cpu": c["cpu"],
                "prompt_reads": c["prompt_reads"], "prompt_hits": c["prompt_hits"], "prompt_copies": prompt_copies,
                "prompt_cpu_routes": self.prompt_cpu_routes, "routed_chunks": self.routed_chunks,
                "failure": c["failure"], "swaps": c["swaps"], "kernel": self.directory.kernel is not None,
                "pinned": len(self.pinned)}

    def _gather(self):
        torch, d = self.torch, self.directory
        key = d.slot_key[:self.total]
        swaps = self.residency.swapped
        if swaps is None:
            swaps = torch.zeros(1, dtype=torch.int64, device=self.device)
        return torch.cat([d.counters, d.state[2:3].long(), (key >= dd.EMPTY).sum().view(1),
                          (key >= 0).sum().view(1), swaps.view(1)])

    def close(self):
        if getattr(self, "elastic", None) is not None:
            self.torch.cuda.synchronize(self.device)
            self.elastic.close()
            self.elastic = None
        if self.lend is not None:
            self.lend.on_reserve(None)
            self.lend = None
        self._staged.clear()
        self._ring.clear()
        self.residency.cache = None   # its rule refers back to it: the slots go with the cache, not at a later collection


class _Nothing:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
