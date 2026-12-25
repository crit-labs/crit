"""entropy-canvas: its code mounts beside model-template's and registers what entry.json says it provides, and its rule
(the temperatures, the positions a pass keeps, the stop) on numbers worked by hand. Whole engines hold it to the
reference (models/cache/*/tests of the model plugins whose layout names it)."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

HERE = Path(__file__).resolve().parents[1]


def technique():
    from crit.models import mounted   # crit's CLI: the technique as model-template mounts it
    entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
    return entry, mounted(entry["source"])


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        entry, module = technique()
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))


@unittest.skipIf(torch is None, "torch")
class RuleTests(unittest.TestCase):
    """The rule's own methods over a model of nothing but torch and a vocabulary."""

    def rule(self, **values):
        module = technique()[1]
        rule = object.__new__(module.EntropyCanvas)
        rule.m = SimpleNamespace(torch=torch, vocabulary=1000, device=torch.device("cpu"))
        rule.length, rule.passes, rule.at = 4, 8, torch.arange(4)
        rule.bound, rule.stable, rule.confident = 0.1, 1, 0.005
        for name, value in values.items():
            setattr(rule, name, value)
        return module, rule

    def test_a_pass_keeps_the_lowest_entropies_whose_sum_before_them_is_within_the_bound(self):
        _, rule = self.rule()
        kept = [([0.05, 3.0, 0.02, 0.2], [True, False, True, True]),    # 0, 0.02 and 0.07 before them, then 0.27
                ([3.0, 2.0, 5.0, 4.0], [False, True, False, False]),     # the surest position is always kept
                ([0.0, 0.0, 0.0, 0.0], [True] * 4)]
        for entropy, want in kept:
            self.assertEqual(rule.accepted(torch.tensor(entropy)).tolist(), want, entropy)

    def test_a_canvas_settles_once_its_choices_repeat_and_are_sure_or_at_the_last_pass(self):
        module, rule = self.rule()
        sure, unsure = torch.full((4,), 0.001), torch.full((4,), 0.1)
        a, b = torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 3, 5])

        def ends(rows, **values):
            canvas = module.Canvas(None, 0, 0)
            for name, value in values.items():
                setattr(rule, name, value)
            rule.next_ids, rule.expected = a, lambda count: torch.zeros(4, 2)
            rule.history = torch.zeros(rule.stable, 4, dtype=torch.int64)
            found = []
            for best, entropy in rows:
                canvas.passes += 1
                if canvas.history is not None:
                    rule.history.copy_(canvas.history)
                rule.best, rule.state = best, torch.stack([rule.sure(best, entropy).long(), torch.tensor(0)])
                found.append(rule.settled(canvas))
            return found
        self.assertEqual(ends([(a, sure), (b, sure), (b, unsure), (b, sure)]), [False, False, False, True])
        self.assertEqual(ends([(a, sure), (a, sure), (a, sure)], stable=2), [False, False, True])
        self.assertEqual(ends([(a, unsure), (a, sure)], stable=0), [False, True])
        self.assertEqual(ends([(a, unsure), (b, unsure)], stable=1, passes=2), [False, True])

    def test_laws_are_the_capped_rows_over_the_temperature(self):
        _, rule = self.rule(kernel=None, heat=torch.tensor([0.5]))
        rule.m.softcap = 30.0
        raw = torch.randn(3, 1000, generator=torch.Generator().manual_seed(1)) * 20
        weights = torch.empty(3, 1000)
        logits, best, entropy, total = rule._laws(raw.clone(), weights)
        want = 30.0 * torch.tanh(raw / 30.0) / 0.5
        law = torch.softmax(want.double(), -1)
        self.assertTrue(torch.allclose(logits, want))
        self.assertTrue(torch.equal(best, raw.argmax(-1)))
        self.assertTrue(torch.allclose((weights / total[:, None]).double(), law, atol=1e-6))
        self.assertTrue(torch.allclose(entropy.double(), -(law * law.log()).sum(-1), atol=1e-4))

    def test_expected_embeddings_leave_out_only_negligible_tokens(self):
        module, rule = self.rule(soft=torch.zeros(4, 8))
        make = torch.Generator().manual_seed(2)
        table = torch.randn(1000, 8, generator=make)
        looked = []
        rule.m.embed_scale = 3.0
        rule.m.embed = SimpleNamespace(device_table=table, lookup=lambda ids: looked.append(len(ids)) or table[ids])
        for spread, whole in ((60.0, False), (1.0, True)):   # sharp laws: few tokens; flat ones: the whole table
            rule.weights = torch.exp(-torch.rand(4, 1000, generator=make) * spread)
            rule.totals = rule.weights.sum(-1)
            if not whole:
                rule.weights[:, ::2] = module.NEGLIGIBLE / 2
                rule.totals = rule.weights.sum(-1)
            rule.tokens, rule.kept, rule.state = torch.arange(1000), torch.zeros(1001).long(), torch.zeros(2).long()
            rule.keep(rule.weights.amax(0))
            looked.clear()
            want = (rule.weights / rule.totals[:, None]) @ table * 3.0
            self.assertTrue(torch.allclose(rule.expected(int(rule.state[1])), want, atol=1e-3))
            self.assertEqual(looked, [] if whole else [int(rule.state[1])])
            self.assertEqual(rule.kept[:int(rule.state[1])].tolist(),
                             (rule.weights.amax(0) >= module.NEGLIGIBLE).nonzero()[:, 0].tolist())

    def test_noise_is_the_requests_own_whatever_the_canvas(self):
        module, rule = self.rule()
        seed = torch.tensor([-1])   # 2 ** 64 - 1
        noise = rule.noise(seed, 0, 3)
        self.assertTrue(bool(((noise >= 0) & (noise < 1000)).all()))
        self.assertEqual(noise[2:].tolist(), rule.noise(seed, 2, 3)[:2].tolist())   # by the output position
        self.assertNotEqual(noise.tolist(), rule.noise(seed, 0, 4).tolist())        # and the pass


if __name__ == "__main__":
    unittest.main()
