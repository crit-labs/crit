"""The cache's host side: the clock directory the device's plans are held to (device_cache), ranked residency, residency
profiles and the corpus a profile's routes come from."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import offload_code  # noqa: E402


class HostTwinTests(unittest.TestCase):
    def test_clock_pins_hits_and_uses_the_prefetch_pool(self):
        m = offload_code.module("device_cache")
        d = m.ClockDirectory(slots=4, groups=2, experts=8, pool_slots=2)
        first = d.plan(0, [1, 2, 3])
        self.assertEqual((first.hits, first.misses), (0, 3))
        self.assertEqual(first.fills, [("store", 1, 0), ("store", 2, 1), ("store", 3, 2)])
        self.assertEqual(d.prefetch(1, [5, 6]), [(13, 0), (14, 1)])
        self.assertEqual(d.prefetch(0, [1, 4]), [(4, 0)])  # resident expert 1 is not fetched nor given a slot
        p = d.plan(1, [5, 2])
        self.assertEqual(p.fills, [(("pool", 0), 13, 3), ("store", 10, 0)])
        # pool slots go to nonresident predictions in order: resident 5 and the repeat take none
        self.assertEqual(d.prefetch(1, [5, 3, 3, 4, 6]), [(11, 0), (12, 1)])
        self.assertEqual(d.pool_tags[1], [11, 12])
        again = d.plan(0, [1, 2])
        self.assertEqual((again.hits, again.misses), (1, 1))
        # hits are pinned before admissions: a plan never evicts its own experts
        for _ in range(50):
            q = d.plan(1, [0, 1, 2, 3])
            self.assertEqual(len(set(q.slots)), 4)
        self.assertGreater(m.simulate(m.ClockDirectory(8, 1, 12), [(0, [i % 6, (i + 1) % 6]) for i in range(40)]), 0.5)
        for bad in (lambda: d.plan(0, [1, 1]), lambda: d.plan(2, [0]), lambda: d.plan(0, [8]),
                    lambda: d.plan(0, list(range(5))), lambda: m.ClockDirectory(0, 1, 1)):
            with self.assertRaises(ValueError):
                bad()

    def test_admission_limits_bypass_misses_without_evicting(self):
        m = offload_code.module("device_cache")
        d = m.ClockDirectory(slots=8, groups=1, experts=16, admit_quota=1)
        p = d.plan(0, [1, 2, 3])
        self.assertEqual((p.misses, p.bypassed, p.slots), (3, 2, [0, "store", "store"]))
        self.assertEqual(p.fills, [("store", 1, 0)])
        self.assertEqual(d.plan(0, [1, 2]).hits, 1)  # the admitted miss is resident, the bypassed one is not
        table = [-1] * 33
        table[3] = 2
        t = m.ClockDirectory(slots=8, groups=1, experts=16, admit_by_misses=table)
        self.assertEqual(t.plan(0, [4, 5, 6]).slots, [0, 1, "store"])
        self.assertEqual(t.plan(0, [7]).slots, [2])  # one miss: no quota in the table, admitted
        s = m.ClockDirectory(slots=8, groups=1, experts=16, second_touch=True)
        self.assertEqual(s.plan(0, [1, 2]).slots, ["store", "store"])
        self.assertEqual(s.plan(0, [1, 3]).slots, [0, "store"])  # 1's second miss is admitted
        self.assertEqual(s.slot_key[:2], [1, None])
        with self.assertRaises(ValueError):
            m.ClockDirectory(8, 1, 16, admit_by_misses=[1, 2])

    def test_ranked_residency_swaps_at_boundaries_and_follows_a_topic_change(self):
        m = offload_code.module("device_cache")
        r = offload_code.module("ranked_residency")
        policy = r.RankedPolicy(keys=16, slots=4, options=r.RankedOptions(period=2, max_swaps=1, burst_swaps=3))
        self.assertEqual([policy.boundary(w) for w in range(5)], [False, False, True, False, True])
        counts = [0] * 16
        for k, c in ((5, 9), (6, 9), (7, 4), (2, 1)):
            counts[k] = c
        # ties rank by key; empty slots are taken first; three of four top keys missing is a burst
        self.assertEqual(policy.decide(counts, [None, 3, None, None]), [(0, 5), (2, 6), (3, 7)])
        self.assertEqual(policy.bursts, 1)
        later = list(counts)
        later[3] = 30          # key 3 (resident) jumps; key 2 decays below the top
        self.assertEqual(policy.decide(later, [5, 3, 6, 7]), [])
        twin = r.RankedPolicy(keys=16, slots=4, options=r.RankedOptions(period=2, max_swaps=1, burst_swaps=3))
        self.assertEqual(twin.decide(counts, [None, 3, None, None]), [(0, 5), (2, 6), (3, 7)])  # counts alone decide
        # the directory: reserved slots are never victims, a commit maps the key, a key resident meanwhile is kept
        d = m.ClockDirectory(slots=3, groups=1, experts=8, count_routes=True)
        d.plan(0, [0, 1, 2])
        self.assertEqual(d.begin_swaps([(0, 5)]), [(5, 0)])
        self.assertEqual(d.slot_key[0], m.RESERVED)
        self.assertNotIn(0, d.key_slot)
        p = d.plan(0, [0, 6])       # 0 misses now; the clock must not evict the reserved slot
        self.assertNotIn(0, p.slots)
        self.assertEqual(d.slot_key[0], m.RESERVED)
        d.commit_swaps([(0, 5)])
        self.assertEqual((d.slot_key[0], d.key_slot[5]), (5, 0))
        self.assertEqual(d.route_counts[0], 2)
        e = m.ClockDirectory(slots=2, groups=1, experts=8, count_routes=True)
        e.begin_swaps([(0, 4)])
        e.plan(0, [4])              # admitted into slot 1 meanwhile
        e.commit_swaps([(0, 4)])
        self.assertEqual((e.slot_key[0], e.key_slot[4]), (None, 1))
        # the schedule: no admission on the step's path, the hit rate recovers after a topic change
        rng = __import__("random").Random(3)
        directory = m.ClockDirectory(slots=24, groups=2, experts=32, admit_quota=0, count_routes=True)
        schedule = r.RankedSchedule(r.RankedPolicy(64, 24, r.RankedOptions(max_swaps=8, burst_swaps=24)), directory)
        rates = []
        for w in range(60):
            topic = range(0, 12) if w < 30 else range(16, 28)
            h0, m0 = schedule.hits, schedule.misses
            schedule.run_window([(g, rng.sample(list(topic), 4)) for _ in range(2) for g in range(2)])
            rates.append((schedule.hits - h0) / ((schedule.hits - h0) + (schedule.misses - m0)))
        self.assertGreater(sum(rates[22:30]) / 8, 0.6)
        self.assertLess(rates[30], 0.2)
        self.assertGreater(sum(rates[52:60]) / 8, 0.6)
        with self.assertRaises(ValueError):
            r.RankedSchedule(policy, m.ClockDirectory(4, 1, 8))

    def test_preload_fills_first_slots_and_keeps_adapting(self):
        m = offload_code.module("device_cache")
        d = m.ClockDirectory(slots=4, groups=2, experts=8)
        self.assertEqual(d.preload([3, 3, 99, 9, 12, 1, 2]), [(3, 0), (9, 1), (12, 2), (1, 3)])
        self.assertEqual((d.hand, d.slot_ref), (0, [0, 0, 0, 0]))
        p = d.plan(1, [1, 5])  # key 9 hits; 13 misses and evicts the first unreferenced slot (3)
        self.assertEqual((p.hits, p.slots), (1, [1, 0]))
        self.assertNotIn(3, d.key_slot)

    def test_residency_profile_build_check_and_load(self):
        m = offload_code.module("residency_profile")
        tuning = [(g, [0, 1, (i % 3) + 2]) for i in range(30) for g in (0, 1)]
        held = {"en": [(0, [0, 1, 4])] * 5, "de": [(1, [1, 0, 3])] * 5}
        profile = m.build_profile(tuning, 2, 8, 4, "general web text, en/de, 1M tokens", held)
        self.assertEqual(profile["keys"], [0, 1, 8, 9])
        for name in held:
            self.assertGreaterEqual(profile["held_out"][name]["profiled"], profile["held_out"][name]["cold"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            m.write_profile(path, profile)
            self.assertEqual(m.load_profile(path, 2, 8, 3), [0, 1, 8])
            with self.assertRaises(ValueError):
                m.load_profile(path, 2, 16, 4)
        for bad in (lambda: m.build_profile(tuning, 2, 8, 4, " ", held),
                    lambda: m.build_profile(tuning, 2, 8, 4, "corpus", {"en": held["en"]}),
                    lambda: m.build_profile([(0, [9])], 2, 8, 4, "corpus", held)):
            with self.assertRaises(ValueError):
                bad()

    def test_the_profile_corpus_fetches_pages_caches_and_states_its_revisions(self):
        m = offload_code.module("corpus")
        manifest = m.load_manifest()
        self.assertGreaterEqual(len(manifest["held_out"]), 2)
        tuned = {(s["dataset"], s["config"], s["split"], s["offset"]) for s in manifest["tuning"]}
        self.assertFalse(tuned & {(s["dataset"], s["config"], s["split"], s["offset"]) for s in manifest["held_out"]})
        small = {**manifest, "max_chars": 5, "tuning": [dict(manifest["tuning"][0], rows=150)]}
        asked = []

        class Response:
            def __init__(self, value):
                self.value = value

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(self.value).encode("utf-8")

        def opener(url):
            asked.append(url)
            if url.startswith(m.DATASETS):
                return Response({"sha": "abcdef1234567890"})
            length = int(url.split("length=")[1].split("&")[0])
            return Response({"rows": [{"row": {"text": "0123456789"}}] * length})
        with tempfile.TemporaryDirectory() as folder:
            found = m.fetch(small, folder, open_url=opener)
            self.assertEqual((len(found["web-en"]["texts"]), found["web-en"]["texts"][0]), (150, "01234"))
            self.assertEqual(len(asked), 3)   # the revision, then pages of 100 and 50
            self.assertIn("length=50", asked[-1])
            m.fetch(small, folder, open_url=opener)
            self.assertEqual(len(asked), 3)   # cached
            self.assertIn("web-en HuggingFaceFW/fineweb-edu/default/train rows 0+150 @ abcdef123456",
                          m.describe(small, found))
        failures, waits = [503, 429], []

        def flaky(url):   # the rows API under load: a 503, then a 429, then the answer
            if failures:
                import urllib.error
                raise urllib.error.HTTPError(url, failures.pop(0), "busy", {}, None)
            return Response({"sha": "abc"})
        self.assertEqual(m._get(m.DATASETS + "x", flaky, sleep=waits.append), {"sha": "abc"})
        self.assertEqual(waits, [2, 4])
        with self.assertRaises(Exception):   # a 404 is not retried
            import urllib.error
            m._get("u", lambda url: (_ for _ in ()).throw(urllib.error.HTTPError(url, 404, "no", {}, None)),
                   sleep=waits.append)
        self.assertEqual(waits, [2, 4])
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "corpus.json"
            bad.write_text(json.dumps({**manifest, "held_out": manifest["held_out"][:1]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                m.load_manifest(bad)


if __name__ == "__main__":
    unittest.main()
