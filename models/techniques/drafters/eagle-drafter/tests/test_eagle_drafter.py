"""eagle-drafter on the host: its code mounts beside model-template's and registers what entry.json says it provides,
and its layer input follows norm_before_residual as the speculators format's published layer does. Its engine tests
against the official implementation, on tiny random checkpoints in two layouts, are the model plugin's that serves
them (its tests/checkpoints.json lists them: models/cache/*/tests/test_eagle_drafter.py)."""
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1]


def technique():
    from crit.models import mounted
    return mounted("eagle_drafter")


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = technique()
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))

    def test_norm_before_residual_is_the_speculators_layers(self):
        # A host reference written from the speculators format's published layer (Eagle3DecoderLayer): with
        # norm_before_residual the hidden norm comes before the residual is kept, else after.
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        d = technique()
        g = torch.Generator().manual_seed(1)
        w = {"hidden_norm.weight": 1 + torch.rand(8, generator=g), "input_layernorm.weight": 1 + torch.rand(8, generator=g)}
        h, e = torch.randn(3, 8, generator=g), torch.randn(3, 8, generator=g)

        def norm(x, weight):
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight
        for before in (False, True):
            cfg = {"norm_before_residual": before, "eps": 1e-6}
            x, residual = d.layer_input(w, cfg, h, e)
            self.assertTrue(torch.allclose(x, torch.cat([norm(e, w["input_layernorm.weight"]),
                                                         norm(h, w["hidden_norm.weight"])], dim=-1)))
            self.assertTrue(torch.allclose(residual, norm(h, w["hidden_norm.weight"]) if before else h))


if __name__ == "__main__":
    unittest.main()
