"""sandwich: its code mounts beside model-template's and registers what entry.json says it provides."""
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

    def test_a_block_joins_the_stream_with_the_same_bits_in_one_call_or_in_torchs(self):
        import torch
        from types import SimpleNamespace
        from crit.models import mounted
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        residual = mounted(entry["source"]).RESIDUALS["sandwich"]
        g, calls = torch.Generator().manual_seed(5), []
        x, y = (torch.randn(7, 64, generator=g).to(torch.bfloat16) * s for s in (30, 1))

        def gated_add(x, y, gate, activation, out_dtype):
            calls.append((gate, activation))
            return (x.float() + y.float()).to(out_dtype)
        found = []
        for norms in (SimpleNamespace(), SimpleNamespace(gated_add=gated_add)):
            joined = residual.__new__(residual)
            joined.m = SimpleNamespace(norms=norms, _norm=lambda y, weight: y * weight)
            found.append(joined._added(x, y, 2.0))
        self.assertEqual((found[0].dtype, calls), (torch.bfloat16, [(None, "none")]))
        self.assertTrue(torch.equal(*found))
        self.assertTrue(torch.equal(found[0], (x.float() + (y * 2.0).float()).to(torch.bfloat16)))


if __name__ == "__main__":
    unittest.main()
