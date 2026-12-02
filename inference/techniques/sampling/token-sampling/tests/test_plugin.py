import math

from crit_plugins.testing import PluginTestCase

ROW = [2.0, 1.0, 2.0, -1.0, 0.5, 1.5]


class TokenSamplingTests(PluginTestCase):
    def test_it_has_the_sampler_interface(self):
        self.assertImplements()

    def test_greedy_takes_the_best_token_and_the_lower_id_on_a_tie(self):
        sampler = self.assemble()["sampler"]
        self.assertEqual(sampler.select([ROW, [0.0, 3.0, 1.0]], {"temperature": 0.0}), [0, 1])
        self.assertEqual(sampler.law(ROW, {}), [(0, 1.0)])

    def test_a_draw_is_one_of_the_law_and_repeats_at_its_position(self):
        sampler = self.assemble()["sampler"]
        rule = {"temperature": 0.7, "top_p": 0.9, "seed": 3}
        law = sampler.law(ROW, rule)
        self.assertAlmostEqual(math.fsum(p for _, p in law), 1.0)
        draws = [sampler.select([ROW], dict(rule, position=i))[0] for i in range(40)]
        self.assertTrue(set(draws) <= {t for t, _ in law})
        self.assertGreater(len(set(draws)), 1)
        self.assertEqual(draws, [sampler.select([ROW], dict(rule, position=i))[0] for i in range(40)])

    def test_an_allowed_set_keeps_the_draw_inside_it(self):
        sampler = self.assemble()["sampler"]
        rule = {"temperature": 1.0, "allowed": [1, 3, 4]}
        self.assertEqual({t for t, _ in sampler.law(ROW, rule)}, {1, 3, 4})
        self.assertTrue(all(sampler.select([ROW], dict(rule, position=i))[0] in (1, 3, 4) for i in range(30)))

    def test_greedy_predictions_are_the_columns_argmax(self):
        sampler = self.assemble()["sampler"]
        rows = [ROW, [0.0, 3.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 4.0]]
        self.assertEqual(sampler.predictions(rows, [0, 2], {"temperature": 0.0}), [0, 1, 5])

    def test_the_race_draw_keeps_the_law_and_the_default_stays_the_walk(self):
        """The race (draw=race): each kept token wins at its law's probability (chi-square over 16,384 seeds), its
        draws are fixed by (seed, position, stream), and the default draw is still Core's inverse-CDF walk."""
        from crit_plugins.assemble import load_module
        host = load_module(self.registry()["token-sampling"]).sampling
        walking, racing = self.assemble()["sampler"], self.assemble(options={"draw": "race"})["sampler"]
        rule = {"temperature": 0.9, "top_k": 5}
        law = dict(walking.law(ROW, rule))
        n, seen = 16384, {}
        for seed in range(n):
            t = racing.select([ROW], dict(rule, seed=seed, position=7))[0]
            seen[t] = seen.get(t, 0) + 1
        self.assertTrue(set(seen) <= set(law))
        chi = sum((seen.get(t, 0) - n * p) ** 2 / (n * p) for t, p in law.items())
        self.assertLess(chi, 20.5)   # 4 degrees of freedom: p < 0.0005
        draws = [racing.select([ROW], dict(rule, seed=3, position=i))[0] for i in range(40)]
        self.assertEqual(draws, [racing.select([ROW], dict(rule, seed=3, position=i))[0] for i in range(40)])
        walked = [walking.select([ROW], dict(rule, seed=3, position=i))[0] for i in range(40)]
        kept = walking.law(ROW, rule)
        self.assertEqual(walked, [host.walk(kept, host.uniform(3, i) * math.fsum(w for _, w in kept)) for i in range(40)])
        self.assertNotEqual(draws, walked, "another draw: the same law, other text")
        self.assertEqual(racing.select([ROW], {"temperature": 0.0}), walking.select([ROW], {"temperature": 0.0}))

    def test_a_race_draft_drawn_with_the_targets_keys_stands_exactly_when_it_is_the_targets_draw(self):
        """Drafts raced from another law with the target's keys: verify predicts the target's own race at every
        column, so the emitted text is plain race sampling's, and the drafts land more often than independent draws
        from q would (sum p q) and at least at the coupling's bound (1 - TV) / (1 + TV)."""
        from crit_plugins.assemble import load_module
        host = load_module(self.registry()["token-sampling"]).sampling
        racing = self.assemble(options={"draw": "race"})["sampler"]
        target, draft = [1.2, 0.3, -0.4, 0.9, 0.0, -1.5], [0.2, 1.1, -0.2, 0.9, 0.4, -0.5]
        rule = {"temperature": 1.0}
        p, q = dict(racing.law(target, rule)), dict(racing.law(draft, rule))
        n, landed = 8192, 0
        for seed in range(n):
            d = racing.select([draft], dict(rule, seed=seed, position=0))[0]
            prediction = racing.predictions([target, target], [d], dict(rule, seed=seed, position=0))
            self.assertEqual(prediction, [racing.select([target], dict(rule, seed=seed, position=c))[0] for c in (0, 1)])
            landed += prediction[0] == d
        rate = landed / n
        tv = 0.5 * sum(abs(p.get(t, 0) - q.get(t, 0)) for t in range(6))
        independent = sum(p[t] * q.get(t, 0) for t in p)
        self.assertGreater(rate, independent + 4 * math.sqrt(independent / n))
        self.assertGreater(rate, (1 - tv) / (1 + tv) - 4 * math.sqrt(0.25 / n))
        self.assertLessEqual(rate, 1 - tv + 4 * math.sqrt(0.25 / n))
        self.assertEqual(host.race([(2, 0.0), (4, 1.0)], 1, 2), 4, "a token of no weight never wins")
