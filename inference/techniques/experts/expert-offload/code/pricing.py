"""What a missed expert costs on this machine, on the CPU tier and over the link: the times open() settles as
decisions (crit_plugins.decisions) and choose_misses and the prompts' plan are made from."""
from . import expert_cache

PAGE = 4096
TRIAL_LAYERS = 16   # the layers of a round _miss_times prices: what a round does once is spread over many, as in a step


class _Trial:
    """One kind of an engine's decode rounds to price before the engine has its cache: `offload` with its misses on the
    CPU tier or over the link, a cache as small as that kind takes, and one token whose rows run through `served`
    layers. round(n) is a captured round that misses n experts in every layer: each layer's first routes are the same
    experts every time, and its last n the next ones of the layer (of held[layer], those the CPU tier computes), which
    left the cache long before their turn comes again."""

    def __init__(self, offload, misses, served, held, top, slots):
        import torch
        from crit_plugins.captures import Captures
        self.offload, self.misses, self.served, self.top = offload, misses, served, top
        self.held, self.at = held, 0   # at: the next of each layer's others to miss
        _, experts, format, hidden, inter = offload.shape
        cpu = misses == "cpu"
        self.dispatch = offload.dispatch if cpu else None
        self.part = offload._part(format, hidden, inter, declared=cpu)
        slots = slots if cpu else max(slots, experts)   # without a CPU tier a plan may take a slot for any expert
        self.cache = expert_cache.ExpertCache(
            offload.store_layers, experts, offload.bundle_layout, slots, offload.device, offload.store, None,
            policy="recent" if cpu else "clock", cpu_tier=cpu, ring_slots=0,
            max_swaps=min(slots, int(offload._option("swaps"))), fill_blocks=int(offload._option("fill_blocks")), rows=1,
            owner="expert-offload")
        generator = torch.Generator().manual_seed(0)
        self.x = torch.randn(1, hidden, generator=generator).to(offload.device, torch.bfloat16)
        self.weights = torch.full((1, top), 1.0 / top, device=offload.device)
        self.counters = {name: torch.zeros(1, dtype=torch.int64, device=offload.device)
                         for name in self.cache.round_counters}
        self.rows = torch.zeros(1, dtype=torch.int64, device=offload.device)
        self.ids = torch.zeros(len(served), 1, top, dtype=torch.int64, device=offload.device)
        self.rounds = Captures(self._run, device=offload.device, keys=(misses,), extra_parts=[self], name="price",
                               share_pool=False)

    def counter(self, name):
        """The round's view of count_round."""
        return self.counters[name]

    def reset_capture(self):
        """What a run of the capture routes: experts the cache holds, or takes at the first."""
        self._route(0)

    def _run(self, _):
        """One round through the engine's own forward(), the offload being of this kind meanwhile."""
        offload = self.offload
        kept = {name: getattr(offload, name) for name in ("misses", "dispatch", "part", "cache")}
        try:
            for name in kept:
                setattr(offload, name, getattr(self, name))
            offload.start_round(self)
            for i, layer in enumerate(self.served):
                offload.forward(layer, self.x, self.ids[i], self.weights, rows=self.rows, prompt=False)
            offload.count_round(self)
        finally:
            for name, value in kept.items():
                setattr(offload, name, value)

    def _route(self, misses):
        import torch
        rows = []
        for layer in self.served:
            found = self.held[layer]
            others = len(found) - self.top
            rows.append([found[:self.top - misses]
                         + [found[self.top + (self.at + i) % others] for i in range(misses)]])
        self.at += misses
        self.ids.copy_(torch.tensor(rows), non_blocking=True)

    def round(self, misses):
        """A way for price(): the next round of the kind with `misses` missed experts in every layer."""
        self.rounds.capture(self.misses)

        def one():
            self._route(misses)
            self.rounds.run(self.misses)
        return one

    def close(self):
        import torch
        torch.cuda.synchronize(self.offload.device)
        self.cache.close()
        self.rounds = self.cache = self.part = self.ids = None


def miss_times(offload, layers, experts, hidden, size, rounds=24):
    """{"cpu": us, "link": us, "compute": us, "handoff": us}: what a missed expert adds to a decode layer on this
    machine, on the CPU tier and over the link. The host prices whole decode rounds on the device's stream
    (crit_plugins.host's price()): forward() itself, captured, over a small cache of each kind (_Trial), one token
    through up to TRIAL_LAYERS layers. The round every other is measured against is the link's with every expert held.
    cpu and link: a round that misses one expert in each layer over that one, a layer. compute: one more missed expert of
    the same layer on the CPU tier. handoff: the rest of cpu: what a layer pays once, the declared order of its
    other rows and the copy beside the round included. None where the rounds cannot be made (no mapped store on a
    CUDA device, a CPU tier that joins after a synchronization, no room for the two caches in what the engine's own
    will take)."""
    if (not offload.link_trials or offload.dispatch is None or not offload.dispatch.in_stream
            or offload.store.region()[1] is None):
        return None
    from crit_plugins.host import current
    held = {}
    for key in sorted(offload.dispatch.tier.entries):   # the experts the tier computes: not a layer kept whole
        held.setdefault(key // experts, []).append(key % experts)
    asked = [n for n in (offload.top, int(offload.options.get("keep_routes") or 0)) if n]   # the routes decode serves
    top = min(asked, default=4)
    fewest = min(map(len, held.values()), default=0)
    several = min(top, 4, (fewest - top) // 2)   # as many again of a layer stay out of the caches
    served = sorted(held)[::max(1, len(held) // TRIAL_LAYERS)][:TRIAL_LAYERS]
    own = min(4 * top, fewest - several - 1)   # a layer's share of the small caches
    slots = len(served) * own
    if several < 2 or len(served) < 2 or offload.memory.free(release=True) < (max(experts, slots) + slots + 2) * size:
        return None
    # The experts the rounds route, twice what the caches hold, each read once by the host: its first read of a
    # store just loaded takes a virtual machine's memory half a millisecond, which a served expert pays once.
    held = {layer: held[layer][:top + 2 * own] for layer in served}
    with current().readers("expert-offload", "price", 8) as lane:
        list(lane.map(lambda key: offload.store.bundle(*divmod(key, experts))[::PAGE].sum(),
                      [layer * experts + expert for layer in served for expert in held[layer]]))
    trials = []
    try:
        for misses in ("link", "cpu"):
            trials.append(_Trial(offload, misses, served, held, top, slots))
        link, cpu = trials
        offload.miss_trials = found = current().price(offload.device, {
            "held": link.round(0), "link": link.round(1), "cpu_held": cpu.round(0), "cpu": cpu.round(1),
            "cpu_more": cpu.round(several)}, trials=rounds)
    finally:
        for trial in trials:
            trial.close()
        offload.dispatch.reset_stats()
        offload.memory.release()
    n = len(served)
    on_cpu, link = (max(0.1, (found[name]["us"] - found["held"]["us"]) / n) for name in ("cpu", "link"))
    compute = min(on_cpu, max(0.1, (found["cpu_more"]["us"] - found["cpu"]["us"]) / n / (several - 1)))
    return {"cpu": on_cpu, "link": link, "compute": compute, "handoff": on_cpu - compute}


def link_trials(offload, size, count=64, seconds=1.0, most=256):
    """The microseconds the link takes to bring one bundle from the store to the device on this machine, as
    the cache's fills read it: batches of the same `count` bundles spread over the store, one after another,
    the first counted in the list and never used (the bundles' first use brings the store's pages in for the
    host and for the device, which a served copy does not pay again). The link's time is the fastest of the
    others. A device left idle while the engine loaded has its link at its lowest speed and brings it up only
    under load, a fraction of a second later (an RTX 5090: 3.5 GiB/s for 0.2 to 0.4 s, then 25): its first
    batches agree with each other at a seventh of the rate it serves misses at, with the device at work. So
    the batches go on until four have run since the rate last doubled, for `seconds` after the first at
    most, `most` batches at most: no early agreement ends them. None without a store the device reads in
    place on a CUDA device."""
    import time
    import torch
    try:
        _, mapped = offload.store.region()
    except RuntimeError:   # a store the device cannot read in place (a file tier says so)
        return None
    if mapped is None or offload.device.type != "cuda":
        return None
    flat, total, store = mapped.view(-1), offload.shape[0] * offload.shape[1], offload.store
    left = offload.store.left   # held on the device alone: not in host memory
    keys = [key for key in (((7 + i) * 9973) % total for i in range(count)) if key not in left]
    if not keys:
        return None
    spans = [store.span(key) for key in keys]
    share = len(keys) * size / sum(own for _, own in spans)   # bundles of their layers' own bytes, told for a slot's
    target = torch.empty(len(keys), size, dtype=torch.uint8, device=offload.device)
    found, began, woke = [], None, None
    while len(found) < most and (began is None or len(found) < 5 or time.perf_counter() - began < seconds):
        torch.cuda.synchronize(offload.device)
        started = time.perf_counter()
        for i, (at, own) in enumerate(spans):
            target[i, :own].copy_(flat[at:at + own], non_blocking=True)
        torch.cuda.synchronize(offload.device)
        found.append((time.perf_counter() - started) * 1e6 / len(keys) * share)
        if began is None:
            began = time.perf_counter()   # the first batch brought the pages in: the clock starts after it
        elif 2 * found[-1] < max(found[1:]) and (woke is None or 2 * found[-1] < found[woke]):
            woke = len(found) - 1         # the link came up: four more batches at its speed
        if woke is not None and len(found) - woke > 4:
            break
    del target
    return found
