"""latent-attention: its code mounts beside model-template's and registers what entry.json says it provides."""
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1]


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        from crit.models import mounted   # crit's CLI: the technique as model-template mounts it
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = mounted(entry["source"])
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))


class ExactnessTests(unittest.TestCase):
    """A strict engine (the model's rows_alone) takes the per-head products of a prompt chunk's rows a row at a time,
    so a prompt row has the bits of the same row decoded (exact); relaxed takes the chunk in one product."""

    def test_prompt_rows_have_the_bits_of_the_rows_decoded_where_the_model_asks_rows_alone(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        from types import SimpleNamespace
        from crit.models import mounted
        module = mounted("latent_attention")
        block = module.LatentAttention.__new__(module.LatentAttention)
        g = torch.Generator().manual_seed(0)
        x, weights = torch.randn(37, 8, 96, generator=g), torch.randn(8, 96, 80, generator=g)
        decoded = SimpleNamespace(groups=[(i, i + 1, False) for i in range(37)])
        chunk = SimpleNamespace(groups=[(0, 2, False), (2, 37, True)])
        for rows_alone, prompt in ((True, "exact"), (False, "repeatable")):
            with self.subTest(rows_alone=rows_alone):
                block.m = SimpleNamespace(torch=torch, rows_alone=rows_alone)
                self.assertEqual(block.exactness(), {"decode": "row-exact", "prompt": prompt})
                alone = block._each("thd,hdr->thr", x, weights, decoded)
                if rows_alone:
                    self.assertTrue(torch.equal(block._each("thd,hdr->thr", x, weights, chunk), alone))
                else:
                    torch.testing.assert_close(block._each("thd,hdr->thr", x, weights, chunk), alone)


if __name__ == "__main__":
    unittest.main()
