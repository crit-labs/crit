"""nemochonk-model's engines on small random NemoChonk checkpoints against a transformers port of the architecture
(tests/reference: modeling_nemochonk.py, written from the reference implementation in Mistral's vLLM fork, and
tiny.py, the checkpoint builder). The checkpoints have every part the release ships: gated DeltaProduct, sparse MQA
whose indexer budget a prompt passes, dense and MoE sublayers in the release's arrangements, NVFP4 routed experts,
the FP8 block scales beside the trunk's matrices, the image encoder's tensors (unread) and the MTP layer, which the
drafting engine drafts from in captured rounds. Two layouts: the release's own tensor names, and transformers-style
names which names rules map back."""
import copy
from concurrent.futures import ThreadPoolExecutor
import sys
import unittest
from pathlib import Path

from crit_models import testing as t

REFERENCE = Path(__file__).resolve().parent / "reference"


def _builder():
    if t.transformers is None or t.torch is None:
        return None
    if str(REFERENCE) not in sys.path:
        sys.path.insert(0, str(REFERENCE))
    try:
        import tiny
    except ImportError:   # a transformers without the gated delta rule the port's prefill uses
        return None
    return tiny


class NemoChonkTests(t.Layout):
    plugin = Path(__file__).resolve().parents[1]
    use = {**t.USE, "recurrence": "householder-recurrence", "router": "topk-router", "experts": "grouped-experts",
           "expert_source": "expert-tensors"}
    plugin_options = {"topk-router": {"scoring": "sigmoid", "score_before_selection": True, "renormalize": True,
                                      "scaling": 3.16}}
    # as crit's other hybrid and routed families: a rounding of the recurrent state, a route or an indexer's pick
    # moves a token's log-probability apart, so scores are judged on average against an FP32 reference
    reference_fp32 = on_average = True
    # Two positions' index scores, or two route keys, tie within BF16's step: on this checkpoint the port's own BF16
    # picks other positions than its FP32 for 28 and 73 of a 150-token text's tokens (two attention sublayers, budget
    # 32) and other experts at 2 to 5 tokens of each MoE sublayer, and a route of two experts out of eight, its sum
    # normalized (routed_expert_norm), moves the token's update wholly. The engine is held to the port's own BF16
    # drift from the FP32 reference on the same text (assertScores), and to this share of misses at least.
    flips = 0.03

    @classmethod
    def checkpoint(cls, root):
        tiny = _builder()
        if tiny is None:
            raise unittest.SkipTest("the reference port needs torch and transformers")
        import torch
        model = tiny.build(root / "model")
        with torch.no_grad():
            model.output.weight.mul_(30)   # sharp logits: a greedy choice no rounding flips
        model.to(torch.bfloat16)
        tiny.keep_expert_dtypes(model)
        cls.model = tiny.save(model, root / "model")
        cls.reference_bf16 = copy.deepcopy(model).to(cls.device).eval()
        cls.reference = model.float().to(cls.device).eval()   # its experts' codes and scales decode alike in FP32
        return cls.model

    def assertScores(self, engine, ids, limit=0.25):
        """Engines.assertScores, its limits widened to the port's own BF16 drift on `ids` where that is larger: the
        mean difference from the FP32 reference at most 1.25 times the port's BF16 one, and at most twice as many
        positions missing the FP32 argmax as the port's BF16 misses, plus one: which near-ties flip is chance, the
        engine rounding at other places than the port (its sums in other orders, its kernels' accumulators)."""
        import torch
        with torch.no_grad():
            own = self.reference_bf16(torch.tensor([ids], device=self.device)).logits[0].float()
        logp = self.logits(ids)[:len(ids) - 1].log_softmax(-1)
        own = own[:len(ids) - 1].log_softmax(-1)
        rows, targets = torch.arange(len(ids) - 1), torch.tensor(ids[1:])
        drift = (own[rows, targets] - logp[rows, targets]).abs().mean().item()
        best, token = logp.max(-1)
        second = logp.topk(2, -1).values[:, 1]
        missed = int(((own.argmax(-1) != token) & (best - second >= 0.5)).sum())
        saved = (self.mean_limit, self.flips)
        self.mean_limit = max(self.mean_limit, 1.25 * drift)
        self.flips = max(self.flips, (2 * missed + 1) / (len(ids) - 1))
        try:
            super().assertScores(engine, ids, limit)
        finally:
            self.mean_limit, self.flips = saved

    def test_the_plan_knows_the_role_each_mixer_and_mlp_matrix_loads_with(self):
        # The device plan prices a matrix kept in 16 bits (trunk_keep) by its role before its block loads it.
        model = self.engine.model
        named = ("gdp_in", "linear_out", "up", "down", "latent_in", "latent_out")
        loaded = {base: key[2] for key in model.matrices._loaded for base in key[1]
                  if key[2] in named and "mtp_layers" not in base}
        self.assertEqual(set(loaded.values()), set(named))
        self.assertEqual({base: model.residual.role(base) for base in loaded}, loaded)


class NemoChonkDraftTests(NemoChonkTests):
    """The engine drafting from the checkpoint's MTP layer (mtp.py: one stream, sparse MQA and the latent shortcut MoE)
    in captured rounds: greedy drafted replies are the plain engine's, each round counting its drafts, and its first
    drafts are the port's MTP layer's choices."""
    devices = ("cuda",)   # drafting runs in captured rounds
    library = t.BASE + ["greedy-head-drafter"]

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.drafting = cls.load(use={"drafter": "greedy-head-drafter"}, mtp=True, width=3)

    def test_drafted_greedy_replies_are_the_plain_ones(self):
        info = self.drafting.info()
        self.assertTrue(info["speculative"])
        self.assertEqual(info["draft_width"], 3)
        prompts = self.prompts(3, 13)
        plain = [self.engine.generate(p, 20, stop_tokens=[], sampling=t.GREEDY)[0] for p in prompts]
        found = [self.drafting.generate(p, 20, stop_tokens=[], sampling=t.GREEDY) for p in prompts]
        self.assertEqual([tokens for tokens, _ in found], plain)
        for tokens, result in found:
            self.assertEqual(result["drafted"], [3] * result["rounds"])
            self.assertEqual(sum(result["accepted"]) + result["rounds"], len(tokens) - 1)
        with ThreadPoolExecutor(3) as pool:
            together = list(pool.map(lambda p: self.drafting.generate(p, 20, stop_tokens=[], sampling=t.GREEDY)[0],
                                     prompts))
        self.assertEqual(together, plain)

    def test_its_first_drafts_are_the_port_mtp_layers_choices(self):
        """A round's first draft is the MTP layer's argmax after the last emitted token, from the target's row at the
        token before: where the port's MTP layer (FP32) is sure of its choice (a margin of a nat), the engine's first
        drafts are accepted exactly where the port's MTP choice is the reply's next token."""
        import torch
        prompts = self.prompts(3, 13)
        for prompt in prompts:
            tokens, result = self.drafting.generate(prompt, 20, stop_tokens=[], sampling=t.GREEDY)
            ids = torch.tensor([list(prompt) + list(tokens)], device=self.device)
            with torch.no_grad():
                hidden = self.reference.hidden(ids)
                _, logits = self.reference.mtp(ids[:, 1:], hidden[:, :-1])
            logits = logits[0].float()   # row i: the MTP layer's choice for token i + 2, from the row at i
            top = logits.topk(2, -1)
            sure = top.values[:, 0] - top.values[:, 1]
            at, checked = len(prompt), 0   # the last emitted token's position: the prompt's reply token first
            for accepted in result["accepted"]:
                row = at - 1   # the MTP reads the token at `at` and the target's row before it: it drafts at + 1
                if sure[row] > 1.0 and at + 2 < ids.shape[1]:   # the reply's last round may stop short
                    port_first = int(top.indices[row, 0]) == int(ids[0, at + 1])
                    self.assertEqual(accepted > 0, port_first, (prompt, at, accepted))
                    checked += 1
                at += accepted + 1
            self.assertGreater(checked, 0)


# transformers-style names for the same checkpoint (the decoder under model., the head as lm_head, the mixer of a layer
# as mixer.), and the names rules a layout serving them would carry to map them back (the test's layout: Respelled)
HF_SPELLING = [["^layers\\.(\\d+)\\.", "model.layers.\\1."], ["^tok_embeddings\\.", "model.embed_tokens."],
               ["^norm\\.", "model.norm."], ["^output\\.", "lm_head."], ["\\.attention\\.", ".mixer."]]
HF_NAMES = [["\\.mixer\\.", ".attention."], ["^lm_head\\.", "output."], ["^model\\.norm\\.", "norm."],
            ["^model\\.embed_tokens\\.", "tok_embeddings."], ["^model\\.layers\\.", "layers."]]


class RespelledNemoChonkTests(t.Respelled, NemoChonkTests):
    """The same checkpoint under transformers-style names (HF_SPELLING), which names rules map back (HF_NAMES): every
    technique reads its tensors through the layout, so the engine keeps the reference."""
    spelling, names = HF_SPELLING, HF_NAMES


class NemoChonkManifestTests(t.Manifest):
    plugin = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    unittest.main()
