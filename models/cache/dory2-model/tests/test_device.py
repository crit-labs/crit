"""dory2-model's engines on small random Dory 2.0 checkpoints against a port of NVIDIA's vLLM implementation
(tests/reference: modeling_dory2.py, and tiny.py, the checkpoint builder), which computes each pass's conditioning as
the release states it, where the engine folds it into the pass's matrices. Two layouts: the release's own tensor
names, and another spelling which names rules map back. An engine drafting for itself at one loop emits what the plain one does."""
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from crit_models import testing as t

REFERENCE = Path(__file__).resolve().parent / "reference"


class Dory2Tests(t.Layout):
    plugin = Path(__file__).resolve().parents[1]
    use = {**t.USE, "recurrence": "householder-recurrence"}
    # as crit's other hybrid families: a rounding of the recurrent state moves a token's log-probability apart, so
    # scores are judged on average against an FP32 reference
    reference_fp32 = on_average = True
    changed = {}   # the config's keys a class changes

    @classmethod
    def checkpoint(cls, root):
        if t.transformers is None:
            return None
        if str(REFERENCE) not in sys.path:
            sys.path.insert(0, str(REFERENCE))
        import tiny
        return cls.save(tiny.build(**cls.changed), root)

    def test_each_pass_holds_its_own_matrices(self):
        model = self.engine.model
        applications = [i for i, source in enumerate(model.sources) if source == 4]   # a looped DeltaProduct
        self.assertEqual(len(applications), 3)
        self.assertEqual(len({id(model.decoder[i].mixer.proj) for i in applications}), 3)
        self.assertEqual(len({float(model.decoder[i].res[0].sum()) for i in applications}), 3)   # its own norm too
        self.assertIsNone(model.decoder[0].res[1])   # ahead of the loop: as stored


SPELLING = [["^model\\.", "backbone."], ["\\.mixer\\.", ".block."], ["\\.norm_f\\.", ".final_norm."]]
NAMES = [["\\.final_norm\\.", ".norm_f."], ["\\.block\\.", ".mixer."], ["^backbone\\.", "model."]]


class Drafting(Dory2Tests):
    """An engine drafting for itself at one loop beside the plain one."""
    devices = ("cuda",)   # drafting runs in captured rounds
    library = t.BASE + ["greedy-head-drafter"]

    @classmethod
    def setUpClass(cls):
        if cls is Drafting:
            raise unittest.SkipTest("the harness of the classes below")
        super().setUpClass()
        cls.drafting = cls.load(use={"drafter": "greedy-head-drafter"}, mtp=True, width=3)

    def replies(self, prompts, length=20):
        plain = [self.engine.generate(p, length, stop_tokens=[], sampling=t.GREEDY)[0] for p in prompts]
        found = [self.drafting.generate(p, length, stop_tokens=[], sampling=t.GREEDY) for p in prompts]
        self.assertEqual([tokens for tokens, _ in found], plain)
        return plain, [result for _, result in found]


class OneLoopDraftTests(Drafting):
    def test_drafted_greedy_replies_are_the_plain_ones(self):
        info = self.drafting.info()
        self.assertTrue(info["speculative"])
        self.assertEqual((info["draft_width"], info["drafter_kind"]), (3, "the model at one loop"))
        prompts = self.prompts(3, 13)
        plain, results = self.replies(prompts)
        for tokens, result in zip(plain, results):
            self.assertEqual(result["drafted"], [3] * result["rounds"])
            self.assertEqual(sum(result["accepted"]) + result["rounds"], len(tokens) - 1)
        with ThreadPoolExecutor(3) as pool:
            together = list(pool.map(lambda p: self.drafting.generate(p, 20, stop_tokens=[], sampling=t.GREEDY)[0],
                                     prompts))
        self.assertEqual(together, plain)

    def test_the_drafts_hold_matrices_of_their_own_past_the_input_block(self):
        model = self.drafting.model
        layers = model.feature_head.layers
        self.assertEqual(len(layers), len(model.config.layer_types))
        entry = model.loop.spans[0][0]
        for i, layer in enumerate(layers):
            self.assertEqual(layer is model.decoder[i], i < entry)


class OneLoopModelDraftTests(Drafting):
    """A checkpoint of one loop drafts with itself: its drafts are its own next tokens, so a round keeps them all (its
    states, windows, keys and values are read where the target left them, and left as the target wrote them)."""
    changed = {"n_recurrent_loops": 1}

    def test_each_pass_holds_its_own_matrices(self):
        self.skipTest("one pass")

    def test_every_draft_is_accepted(self):
        _, results = self.replies(self.prompts(3, 13), 25)
        for result in results:
            self.assertEqual(result["accepted"][:-1], [3] * (result["rounds"] - 1))


class RespelledDory2Tests(t.Respelled, Dory2Tests):
    """The same checkpoint under another spelling, which names rules map back."""
    spelling, names = SPELLING, NAMES


if __name__ == "__main__":
    unittest.main()
