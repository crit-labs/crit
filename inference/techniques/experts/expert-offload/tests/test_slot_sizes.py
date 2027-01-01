"""Slots of several sizes in one memory (code/slot_sizes.py): how many kinds, what each holds, and what a prefix keeps."""
import random
import unittest

import offload_code

slot_sizes = offload_code.module("slot_sizes")
# Hy4.1-flash Q3_K_S: 41 routed layers of 512 experts in eight bundle sizes
HY4 = dict(enumerate([2322432] * 7 + [2562048] * 2 + [2322432] * 2 + [2562048] + [2322432] * 2 + [2562048]
                     + [3041280] * 2 + [3280896] * 2 + [3354624, 3041280, 2801664, 3520512, 3760128] + [3280896] * 2
                     + [3041280] + [3760128] * 2 + [3041280] * 2 + [3280896, 3520512, 3760128] + [3041280] * 2
                     + [2562048] + [3041280] * 3 + [3520512]))


class SlotSizesTests(unittest.TestCase):
    def plan(self, sizes=HY4, experts=512, room=5800, most=41 * 512, ring=1024, keep=512):
        return slot_sizes.plan(sizes, experts, max(sizes.values()), room, most, ring, keep)

    def test_a_model_of_eight_sizes_holds_a_fifth_more_experts(self):
        self.assertEqual(len(HY4), 41)
        slots, widest = self.plan(), 3760128
        self.assertEqual(slots.sizes[0], widest)
        self.assertEqual(slots.sizes, sorted(slots.sizes, reverse=True))
        here = sum(end <= 5801 * widest for end in slots.ends)
        self.assertGreater(here - 1, 1.18 * 5800)
        self.assertEqual(len(slots.kinds), 1 + 41 * 512)   # an elastic range reserves a slot for every expert
        for layer, size in HY4.items():                    # each layer the smallest kind that holds it
            kind = slots.layer_kind[layer]
            self.assertGreaterEqual(slots.sizes[kind], size)
            self.assertTrue(all(smaller < size for smaller in slots.sizes[kind + 1:]))

    def test_every_prefix_past_the_least_serves_a_plan_of_every_layer(self):
        slots = self.plan()
        self.assertEqual(slots.kinds[:1025], [0] * 1025)   # the scratch slot and the ring
        self.assertLessEqual(slots.ends[slots.least - 1], 0.6 * 5801 * 3760128)
        layers = [sum(k == kind for k in slots.layer_kind.values()) for kind in range(len(slots.sizes))]
        for count in (slots.least, 4000, 7000):
            held = [slots.kinds[1025:count].count(kind) for kind in range(len(slots.sizes))]
            self.assertGreaterEqual(min(held), 512, count)
        shares = [slots.kinds[1:7000].count(kind) / (512 * n) for kind, n in enumerate(layers)]
        self.assertLess(max(shares) - min(shares), 0.05)   # each layer's experts about as often in the cache

    def test_slots_lie_one_after_another_at_units(self):
        slots = self.plan()
        at = 0
        for slot, kind in enumerate(slots.kinds):
            self.assertEqual(slots.bundle(slot), (at, slots.sizes[kind]))
            at += slots.sizes[kind]
            self.assertEqual(slots.ends[slot], at)
        self.assertEqual(slots.bytes, at)

    def test_one_kind_where_several_do_not_pay_or_do_not_fit(self):
        self.assertIsNone(self.plan({layer: 4096 for layer in range(40)}))                      # one size
        self.assertIsNone(self.plan({layer: 6400 - 64 * (layer % 2) for layer in range(40)}))   # 1 % apart
        self.assertIsNone(self.plan(room=1600))                  # no room beside the ring for two kinds' plans
        self.assertIsNone(self.plan({0: 2048, 1: 4096}, experts=8, room=20, most=16, ring=8, keep=8))
        self.assertIsNone(slot_sizes.plan({}, 8, 256, 64, 0, 8, 8))
        self.assertIsNone(slot_sizes.plan({0: 64, 1: 128}, 8, 256, 64, 0, 8, 8))   # no layer of the widest size

    def test_slots_lie_at_the_layouts_own_unit(self):
        # Layers stored in two formats: a wide bundle takes whole rows of the narrow one's (formats.Mixed).
        unit = 2363456
        sizes = {layer: unit * (1 + layer % 2) for layer in range(24)}
        slots = slot_sizes.plan(sizes, 512, 2 * unit, 5800, 24 * 512, 1024, 512, unit=unit)
        self.assertEqual(slots.sizes, [2 * unit, unit])
        self.assertEqual([slots.bundle(slot)[0] for slot in range(2000)], [slots.places[slot] * unit for slot in range(2000)])
        self.assertIsNone(slot_sizes.plan({**sizes, 0: unit - 64}, 512, 2 * unit, 5800, 24 * 512, 1024, 512, unit=unit))

    def test_a_cache_that_keeps_its_size_stays_in_its_memory(self):
        rng = random.Random(3)
        for _ in range(200):
            layers, experts = rng.randrange(6, 60), rng.choice([8, 64, 256])
            sizes = {layer: 64 * rng.randrange(20, 80) for layer in range(layers)}
            widest, room, ring = max(sizes.values()), rng.randrange(experts * 3, experts * layers), 2 * experts
            slots = slot_sizes.plan(sizes, experts, widest, room, 0, ring, experts)
            if slots is not None:
                self.assertLessEqual(slots.bytes, (room + 1) * widest)
                self.assertLessEqual(len(slots.kinds), 1 + experts * layers)
                self.assertIsNotNone(slots.least)


if __name__ == "__main__":
    unittest.main()
