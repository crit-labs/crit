"""Recent residency's victims "expected" on the host: ExpectedUses measures each layer's rate by history place and
picks the half-life that predicted the layer best; the round's victims are the slots least likely to be routed again
(empty slots first, ties to the one routed longest ago); trace_replay.recent replays either victim order."""
from pathlib import Path
import sys
import unittest

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
import recent_residency as rr  # noqa: E402
import trace_replay  # noqa: E402


def _routed(keys, *on):
    u = np.zeros(keys, dtype=bool)
    u[list(on)] = True
    return u


class ExpectedUsesTests(unittest.TestCase):
    def test_a_fresh_measure_rates_every_expert_alike(self):
        e = rr.ExpectedUses(keys=16, experts=8)
        self.assertTrue(np.allclose(e.rate(np.arange(16)), 0.5))

    def test_whole_layers_only(self):
        with self.assertRaises(ValueError):
            rr.ExpectedUses(keys=10, experts=4)

    def test_an_expert_its_layer_routes_every_round_rates_above_one_it_never_routes(self):
        e = rr.ExpectedUses(keys=16, experts=8)
        for _ in range(20):
            e.observe(_routed(16, 3, 9))
        rate = e.rate(np.arange(16))
        self.assertTrue(np.all((rate > 0) & (rate < 1)))
        self.assertGreater(rate[3], 0.9)
        self.assertGreater(rate[9], 0.9)
        self.assertLess(rate[[0, 1, 2, 4, 5, 6, 7]].max(), 0.1)

    def test_rates_by_hand_one_half_life_one_part(self):
        # One half-life and one part per layer: every expert of a layer shares the layer's measured rate.
        e = rr.ExpectedUses(keys=8, experts=4, half_lives=(2,), buckets=1)
        e.observe(_routed(8, 0, 1))        # layer 0: 2 of 4 routed; layer 1: none
        e.observe(_routed(8, 0, 5))        # layer 0: 1 of 4; layer 1: 1 of 4
        rate = e.rate(np.arange(8))
        self.assertTrue(np.allclose(rate[:4], (3 + 0.5) / (8 + 1)))
        self.assertTrue(np.allclose(rate[4:], (1 + 0.5) / (8 + 1)))

    def test_each_layer_takes_the_half_life_that_predicted_it_best(self):
        # Layer 0 routes the same expert every round (a long memory predicts it), layer 1 a new one each round, the
        # one routed last again next round once in two (a short memory predicts that better).
        e = rr.ExpectedUses(keys=64, experts=32, half_lives=(1, 64), buckets=32)
        rng = np.random.default_rng(0)
        last = 32
        for r in range(400):
            nxt = last if r % 2 else 32 + int(rng.integers(32))
            e.observe(_routed(64, 5, nxt))
            last = nxt
        best = np.argmin(e.loss, axis=0)
        self.assertEqual(best[1], 0)


class ExpectedVictimTests(unittest.TestCase):
    def test_victims_by_rate_then_routed_longest_ago_then_lower_slot(self):
        r = rr.RecentResidency(keys=8, slots=4, swaps=4, victims="expected", experts=8)
        r.preload([0, 1, 2, 3])
        r.slot_last[:] = [5, 3, 4, 2]
        rates = {0: 0.2, 1: 0.2, 2: 0.1, 3: 0.9}
        r.expected.rate = lambda keys: np.array([rates[int(k)] for k in keys])
        r.start_round()
        self.assertEqual(r.slot_key[r.victims].tolist(), [2, 1, 0, 3])
        plain = rr.RecentResidency(keys=8, slots=4, swaps=4)
        plain.preload([0, 1, 2, 3])
        plain.slot_last[:] = [5, 3, 4, 2]
        plain.start_round()
        self.assertEqual(plain.slot_key[plain.victims].tolist(), [3, 1, 2, 0])

    def test_a_layer_that_routes_one_expert_steadily_keeps_it_over_one_offs(self):
        # Expert 0 every round beside a one-off (1..7 in turn) that does not come back soon: the expected victims keep
        # expert 0 and turn over the one-offs, so from the second round expert 0 always hits.
        r = rr.RecentResidency(keys=8, slots=2, swaps=1, victims="expected", experts=8)
        hits = []
        for i in range(40):
            r.start_round()
            hits.append(bool(r.plan(np.array([0, 1 + i % 7]))[0]))
        self.assertTrue(all(hits[2:]))

    def test_empty_slots_go_first(self):
        r = rr.RecentResidency(keys=8, slots=3, swaps=3, victims="expected", experts=8)
        r.start_round()
        r.plan(np.array([4]))
        r.start_round()
        self.assertEqual(r.slot_key[r.victims[-1]], 4)
        self.assertTrue(all(r.slot_key[v] == rr.EMPTY for v in r.victims[:2]))

    def test_noted_keys_count_as_routed(self):
        r = rr.RecentResidency(keys=8, slots=2, swaps=1, victims="expected", experts=8)
        r.start_round()
        r.note(np.array([6]))
        r.start_round()
        self.assertEqual(r.expected.counts[:, 6].min(), 1.0)

    def test_victims_need_a_known_option_and_expected_the_layer_size(self):
        with self.assertRaises(ValueError):
            rr.RecentResidency(keys=8, slots=2, victims="oldest")
        with self.assertRaises(ValueError):
            rr.RecentResidency(keys=8, slots=2, victims="expected")


class ReplayTests(unittest.TestCase):
    def test_recent_replays_either_victim_order(self):
        rng = np.random.default_rng(1)
        layers, experts = 2, 16
        hot = rng.choice(experts, 4, replace=False)
        rounds = [[(l, np.where(rng.random(3) < 0.7, rng.choice(hot, 3), rng.integers(experts, size=3)))
                   for l in range(layers)] for _ in range(60)]
        found = {v: trace_replay.recent(rounds, layers, experts, 10, swaps=2, warmup=6, victims=v)
                 for v in ("recent", "expected")}
        self.assertEqual(found["recent"]["reads"], found["expected"]["reads"])
        self.assertEqual(found["expected"]["victims"], "expected")
        self.assertGreater(found["expected"]["hit_rate"], 0.3)


if __name__ == "__main__":
    unittest.main()
