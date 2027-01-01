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
    """The per-head products give a prompt row the bits of the same row decoded, in a chunk of any length."""

    def test_prompt_rows_have_the_bits_of_the_rows_decoded(self):
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch")
        from types import SimpleNamespace
        from crit.models import mounted
        module = mounted("latent_attention")
        block = module.LatentAttention.__new__(module.LatentAttention)
        block.m = SimpleNamespace(torch=torch)
        self.assertEqual(block.exactness(), {"decode": "row-exact", "prompt": "exact"})
        g = torch.Generator().manual_seed(0)
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for heads, dim, rank in ((8, 96, 80), (64, 64, 512), (128, 512, 128)):
                x = torch.randn(150, heads, dim, generator=g).to(device)
                weights = torch.randn(heads, dim, rank, generator=g).to(device)

                def product(rows):
                    return block._each("thd,hdr->thr", rows, weights)
                alone = torch.cat([product(x[t:t + 1]) for t in range(150)])
                torch.testing.assert_close(alone, torch.einsum("thd,hdr->thr", x, weights), rtol=1e-4, atol=1e-4)
                for count in (2, 37, 64, 65, 150):
                    with self.subTest(device=device, heads=heads, rows=count):
                        self.assertTrue(torch.equal(product(x[150 - count:]), alone[150 - count:]))


if __name__ == "__main__":
    unittest.main()
