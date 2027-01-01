"""How a cache's slots lie in its memory where the layers' bundles are of several sizes (a GGUF's layers in formats of
their own): slots of a few kinds, each the size of the largest bundle of the layers it serves, so a small layer's
experts do not each take the largest layer's room.

    slots = plan({0: 2322432, 1: 3760128, ...}, experts, widest, room=5000, most=20992, ring=1024, keep=512)
    slots.sizes [bytes of each kind, the widest first], slots.layer_kind {layer: kind}
    slots.kinds [kind of each slot], slots.places [where each slot lies, in rows of slots.unit bytes], slots.ends [its
    end]

A layer's misses take slots of its own kind only, so each kind needs the slots one plan may ask for (`keep`: a layer's
every expert where misses go over the link), and it must still have them when the cache has given half its memory back
to the engine's pools. That bounds how few layers a kind may serve; among the ways to divide the layers by size that
keep the bound, the one with the least room lost is taken. Slot 0 is the scratch slot and the prompt ring's slots
follow, all of the widest kind (a ring holds any layer's experts); after them the kinds are mixed evenly, so the memory
the cache has at any time, always a prefix, holds about the same share of every layer's experts."""

UNIT = 64           # bytes: a slot lies at a multiple of it, as a bundle's own parts do (or of the layout's own `unit`)
WORTH = 0.98        # slots of several kinds are made where they take at most this share of one kind's room


class Slots:
    def __init__(self, sizes, layer_kind, kinds, ring, keep, unit=UNIT):
        self.unit = int(unit)
        self.sizes, self.layer_kind, self.kinds = list(sizes), dict(layer_kind), list(kinds)
        self.places, self.ends, at = [], [], 0
        for kind in self.kinds:
            self.places.append(at // self.unit)
            at += self.sizes[kind]
            self.ends.append(at)
        self.bytes = at
        self.least = self._least(ring, keep)   # the slots a shrink leaves

    def _least(self, ring, keep):
        """The shortest prefix with the scratch slot, the ring and `keep` slots more of every kind (or None)."""
        want = [max(1, keep)] * len(self.sizes)
        missing = sum(want)
        for slot, kind in enumerate(self.kinds[1 + ring:], 1 + ring):
            if want[kind]:
                want[kind] -= 1
                missing -= 1
                if not missing:
                    return slot + 1
        return None

    def bundle(self, slot):
        """(first byte, bytes) of one slot."""
        return self.places[slot] * self.unit, self.sizes[self.kinds[slot]]


def _divided(counts, least):
    """The kinds' sizes, ascending, that take the least room: `counts` [(size, layers of it)] ascending, cut into runs of
    at least `least` layers, each layer taking its run's largest size."""
    best = [(0, [])]                                  # best[i]: (bytes, sizes) over the first i sizes, or None
    for end in range(1, len(counts) + 1):
        found, layers = None, 0
        for first in range(end - 1, -1, -1):
            layers += counts[first][1]
            if layers >= least and best[first] is not None:
                size = counts[end - 1][0]
                cost = best[first][0] + layers * size
                if found is None or cost < found[0]:
                    found = (cost, best[first][1] + [size])
        best.append(found)
    return best[-1]


def plan(sizes, experts, widest, room, most, ring, keep, unit=UNIT):
    """Slots of several kinds for the layers' bundles `sizes` {layer: bytes, at most `widest`} in the memory of `room`
    slots of the widest size (and the scratch slot), or None where one kind serves as well. most: the slots the cache may
    ever have (an elastic range reserves them all), or 0 for a cache that keeps its size. unit: the bytes every size is
    a multiple of."""
    if not sizes or any(size % unit for size in sizes.values()) or widest % unit or max(sizes.values()) != widest:
        return None
    beside = room / 2 - ring                          # what half the memory holds beside the ring, at the least
    if beside <= 0:
        return None
    counts = sorted((size, sum(1 for s in sizes.values() if s == size)) for size in set(sizes.values()))
    found = _divided(counts, max(1, -(-keep * len(sizes) // beside)))
    if found is None or found[0] > WORTH * len(sizes) * widest:
        return None
    chosen = found[1][::-1]                           # the widest first
    layer_kind = {layer: max(k for k, size in enumerate(chosen) if size >= own) for layer, own in sizes.items()}
    held = [experts * sum(1 for k in layer_kind.values() if k == kind) for kind in range(len(chosen))]
    # Every kind the same share of its layers' experts, the ring's slots counted to the widest kind's (decode uses them),
    # which keeps twice a plan's need beside them
    memory = room * widest
    share = memory / sum(n * size for n, size in zip(held, chosen))
    rates = [share * n for n in held]
    rates[0] -= ring
    if rates[0] < 2 * keep:
        rates[0] = 2 * keep
        share = (memory - (ring + rates[0]) * widest) / sum(n * size for n, size in zip(held[1:], chosen[1:]))
        rates[1:] = [share * n for n in held[1:]]
    if min(rates) <= 0:
        return None
    limits = [held[0] - ring] + held[1:]
    kinds, placed, at = [0] * (1 + ring), [0] * len(chosen), (1 + ring) * widest
    while True:
        open_kinds = [k for k in range(len(chosen)) if placed[k] < limits[k]]
        if not open_kinds or (most and len(kinds) > most):
            break
        kind = min(open_kinds, key=lambda k: (placed[k] + 1) / rates[k])
        at += chosen[kind]
        if not most and at > memory + widest:
            break
        kinds.append(kind)
        placed[kind] += 1
    slots = Slots(chosen, layer_kind, kinds, ring, keep, unit)
    if slots.least is None or slots.ends[slots.least - 1] > 0.6 * (memory + widest):
        return None   # it could not give half its memory back
    return slots
