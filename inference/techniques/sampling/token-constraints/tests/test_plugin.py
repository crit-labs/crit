import math

from crit_plugins.testing import PluginTestCase

ROW = [2.0, 1.0, 2.0, -1.0, 0.5, 1.5]


class TokenConstraintsTests(PluginTestCase):
    def test_it_has_the_sampler_interface(self):
        self.assertImplements()

    def test_it_equals_core_sampler_on_the_slot_cases(self):
        self.assertMatchesReference(atol=1e-12, rtol=1e-9)

    def test_the_law_has_no_mass_outside_the_allowed_set(self):
        sampler = self.assemble()["sampler"]
        law = dict(sampler.law(ROW, {"temperature": 0.9, "allowed": [1, 3, 5]}))
        self.assertEqual(set(law), {1, 3, 5})
        self.assertAlmostEqual(math.fsum(law.values()), 1.0)
        self.assertEqual(sampler.select([ROW], {"temperature": 0.0, "allowed": [3, 4]}), [4])

    def test_its_rounds_compute_in_the_engines_scratch(self):
        # The round form must take the engine's scratch, which Core closes with the engine: a scratch of its own
        # outlives the engine, and a reopened engine finds its range still held.
        import sys
        import types
        sampler = self.assemble()["sampler"]
        module = sys.modules[type(sampler).__module__]
        scratch = object()
        made = module.create(types.SimpleNamespace(scratch=scratch), {"rounds": "torch"}, {})
        self.assertIs(made._round_sampling().inner.scratch, scratch)

    def test_a_rounds_mask_blocks_what_each_slots_staged_set_leaves_out_and_every_column_past_the_vocabulary(self):
        # The round form finds each column's block in the words alone (an open slot's words every token's): the
        # logits it masks are the ones the allowed sets and the vocabulary give, wider logits than the words too.
        import sys
        import types
        import torch
        from crit_plugins import Allowed
        module = sys.modules[type(self.assemble()["sampler"]).__module__]

        class Inner:
            def reserve(self, *args):
                return None
        vocabulary, sets = 70, {0: [3, 31, 32, 69], 2: [0, 64]}
        masks = module.RoundMasks(Inner())
        masks.reserve(4, 1, vocabulary, "cpu")
        for slot, tokens in sets.items():
            masks.stage_mask(slot, Allowed.of(tokens, vocabulary))
        masks.stage_mask(3, Allowed.of([5], vocabulary))
        masks.stage_mask(3, None)                       # staged, then cleared: open again
        for width in (vocabulary, 100):
            logits = torch.randn(4, 2, width, generator=torch.Generator().manual_seed(width))
            found = masks._masked(types.SimpleNamespace(rows=4), logits.reshape(8, width))
            want = logits.clone()
            want[:, :, vocabulary:] = float("-inf")
            for slot, tokens in sets.items():
                blocked = [t for t in range(vocabulary) if t not in tokens]
                want[slot, :, blocked] = float("-inf")
            self.assertTrue(torch.equal(found.view(4, 2, width), want), width)

    def test_a_rejected_draft_is_repaired_inside_the_language(self):
        sampler = self.assemble()["sampler"]
        rule = {"temperature": 1.0, "seed": 2, "allowed": [0, 2, 5]}
        repaired = set()
        for position in range(60):
            # A draft law that puts most mass on token 5: often rejected, and the repair stays allowed.
            out = sampler.predictions([ROW, ROW], [5], dict(rule, position=position), [{5: 0.9, 0: 0.05, 2: 0.05}])
            repaired.add(out[0])
        self.assertTrue(repaired <= {0, 2, 5})
        self.assertGreater(len(repaired), 1)

    def _sampler_drawing(self, draw):
        import sys
        import types
        module = sys.modules[type(self.assemble()["sampler"]).__module__]
        return module, module.create(types.SimpleNamespace(scratch=None), {"rounds": "torch", "draw": draw}, {})

    def test_the_race_draws_as_token_samplings_race_over_the_masked_row(self):
        # Unconstrained, the race is token-sampling's race; constrained, the race over the row masked to its set.
        module, sampler = self._sampler_drawing("race")
        sampling = module.sampling
        for position in range(40):
            for allowed in (None, [0, 2, 5]):
                rule = {"temperature": 0.8, "top_p": 0.95, "seed": 7, "position": position, "stream": 1}
                if allowed is not None:
                    rule["allowed"] = allowed
                masked = [v if allowed is None or t in allowed else -math.inf for t, v in enumerate(ROW)]
                want = sampling.select(masked, 0.8, 0.95, 0, 7, position, 1, 0.0, "race")
                self.assertEqual(sampler.select([ROW], rule), [want], (position, allowed))

    def test_under_the_race_every_column_predicts_the_targets_own_draw(self):
        # A draft drawn with the target's keys stands exactly when it equals the target's draw: the draft laws are
        # not read, and a constrained row's predictions stay inside its set.
        _, sampler = self._sampler_drawing("race")
        for position in range(30):
            rule = {"temperature": 1.0, "seed": 3, "position": position, "allowed": [0, 2, 5]}
            own = [sampler.select([ROW], dict(rule, position=position + c))[0] for c in range(3)]
            found = sampler.predictions([ROW, ROW, ROW], [5, 2], rule, [{5: 0.9, 0: 0.1}, {2: 1.0}])
            self.assertEqual(found, own)
            self.assertTrue(set(found) <= {0, 2, 5})

    def test_the_draw_reaches_the_round_and_staged_forms(self):
        _, sampler = self._sampler_drawing("race")
        self.assertEqual(sampler._round_sampling().inner.draw, "race")
        _, plain = self._sampler_drawing("inverse")
        self.assertEqual(plain._round_sampling().inner.draw, "inverse")
