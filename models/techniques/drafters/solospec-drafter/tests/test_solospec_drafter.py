"""solospec-drafter on the host: its code mounts beside model-template's and registers what entry.json says it
provides; its carry follows the reference rollout's blocks (a verify column's top 8 tokens without the mask, softmax
weighted, at the column that predicted each next-block position); its adapter's tensor names map to layers; its mask
token comes from the target's tokenizer."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parents[1]


def technique():
    from crit.models import mounted
    return mounted("solospec_drafter")


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = technique()
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))

    def test_adapter_names_map_to_layers_and_strays_are_refused(self):
        d = technique()
        names = [f"base_model.model.model.layers.{i}.{p}.lora_{x}.weight"
                 for i, p in ((0, "linear_attn.out_proj"), (3, "self_attn.o_proj")) for x in "AB"]
        found = d.adapted(names, 4)
        self.assertEqual(sorted(found), [(0, "out_proj"), (3, "o_proj")])
        self.assertEqual(found[(3, "o_proj")][1], "base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight")
        with self.assertRaises(ValueError):
            d.adapted(names, 2)                                   # layer 3 is past the model's
        with self.assertRaises(ValueError):
            d.adapted(names[:1], 4)                               # lora_A without its lora_B

    def test_the_mask_token_is_the_tokenizers(self):
        d = technique()

        def whole(tokenizer):   # the target's description files, of which it has a tokenizer.json or none
            return SimpleNamespace(json={"tokenizer.json": tokenizer}.get)
        tokens = [{"id": 7, "content": "<|im_end|>"}, {"id": 99, "content": d.MASK_TOKEN}]
        self.assertEqual(d.mask_id(whole({"added_tokens": tokens})), 99)
        for tokenizer in ({"added_tokens": tokens[:1]}, {}, None):
            with self.assertRaisesRegex(ValueError, "no <.fim_pad.> token"):
                d.mask_id(whole(tokenizer))


class CarryTests(unittest.TestCase):
    def setUp(self):
        try:
            self.torch = __import__("torch")
        except ImportError:
            self.skipTest("torch")
        self.d = technique()

    def test_candidates_are_the_top_tokens_without_the_mask(self):
        torch, d, mask = self.torch, self.d, 5
        k = d.CARRY_K
        logits = torch.randn(2, 4, 40, generator=torch.Generator().manual_seed(3))
        logits[0, 1, mask] = 100                                   # the mask on top: dropped, the next 8 kept
        ids, p = d.carry_top(torch, logits, mask, torch.arange(k + 1))
        for r in range(2):
            for c in range(4):
                row = logits[r, c].clone()
                row[mask] = float("-inf")
                values, want = row.topk(k)
                kept = p[r, c] > 0
                self.assertEqual(int(kept.sum()), k)
                self.assertEqual(sorted(ids[r, c][kept].tolist()), sorted(want.tolist()))
                torch.testing.assert_close(p[r, c][kept].sort(descending=True).values, torch.softmax(values, -1))

    def test_the_next_block_reads_the_column_that_predicted_each_position(self):
        torch, d, mask = self.torch, self.d, 5
        rows, width, k = 4, 6, d.CARRY_K + 1
        cols = width + 1
        g = torch.Generator().manual_seed(1)
        top_ids = torch.randint(0, 40, (rows, cols, k), generator=g)
        top_p = torch.rand(rows, cols, k, generator=g)
        count = torch.tensor([1, 3, width + 1, 0])                 # emitted tokens: one, some, every, none (held)
        onehot = torch.zeros(k)
        onehot[0] = 1
        ids, w = d.carry_next(torch, top_ids, top_p, count, width, mask, onehot, torch.arange(cols))
        for r in range(rows):
            n = int(count[r])
            for i in range(cols):
                j = n + i - 1                                     # the verify column that predicted position P' + i
                if i >= 1 and n >= 1 and j <= width - 1:
                    self.assertTrue(torch.equal(ids[r, i], top_ids[r, j]) and torch.equal(w[r, i], top_p[r, j]), (r, i))
                else:
                    self.assertTrue(bool((ids[r, i] == mask).all()) and torch.equal(w[r, i], onehot), (r, i))


if __name__ == "__main__":
    unittest.main()
