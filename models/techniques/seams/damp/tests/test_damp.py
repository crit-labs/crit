"""damp: its code mounts beside model-template's, registers what entry.json says, and damps every pass by its own gate."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

HERE = Path(__file__).resolve().parents[1]


class TechniqueTests(unittest.TestCase):
    def setUp(self):
        from crit.models import mounted   # crit's CLI: the technique as model-template mounts it
        self.entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        self.module = mounted(self.entry["source"])

    def test_it_registers_what_it_provides(self):
        self.assertEqual(sorted(self.module.SEAMS), sorted(self.entry["provides"]["seams"]))

    @unittest.skipIf(torch is None, "torch")
    def test_a_pass_keeps_the_share_its_gate_gives_of_its_change(self):
        def rms_norm(x, weight, eps):
            return x / torch.sqrt(x.square().mean(-1, keepdim=True) + eps)
        model = SimpleNamespace(config=SimpleNamespace(layer_passes=((1, 3, 2),)), hidden=4,
                                norms=SimpleNamespace(rms_norm=rms_norm))
        seam = self.module.Damp(model, {})
        self.assertEqual(seam.names("model."), [f"model.loop_damp_gates.{p}.{part}" for p in (0, 1)
                                                for part in ("weight", "bias")])
        g = torch.Generator().manual_seed(0)
        seam.gates = [(torch.randn(4, generator=g), torch.randn(1, generator=g)) for _ in range(2)]
        start, one, two = (torch.randn(3, 4, generator=g) for _ in range(3))

        def damped(before, after, p):
            weight, bias = seam.gates[p]
            share = torch.sigmoid(rms_norm(before, None, 2.0 ** -23) @ weight + bias)[:, None]
            return before + share * (after - before)

        def at(left, entered):
            return SimpleNamespace(at=0, left=left, entered=entered)
        x, held = seam.rows(start, (None,), at(None, 0), None)
        self.assertTrue(torch.equal(x, start))
        x, held = seam.rows(one, held, at(0, 1), None)
        first = damped(start, one, 0)
        torch.testing.assert_close(x, first)
        x, held = seam.rows(two, held, at(1, None), None)
        torch.testing.assert_close(x, damped(first, two, 1))
        self.assertEqual(held, (None,))


if __name__ == "__main__":
    unittest.main()
