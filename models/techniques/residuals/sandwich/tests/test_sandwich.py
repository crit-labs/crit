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

    def test_a_blocks_normed_output_joins_the_stream_in_fp32_rounded_once(self):
        import torch
        from types import SimpleNamespace
        from crit.models import mounted
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        residual = mounted(entry["source"]).RESIDUALS["sandwich"]
        g = torch.Generator().manual_seed(5)
        x, y = (torch.randn(7, 64, generator=g).to(torch.bfloat16) * s for s in (30, 1))
        joined = residual.__new__(residual)
        joined.m = SimpleNamespace(_norm=lambda y, weight: y * weight, norms=SimpleNamespace(
            gated_add=lambda x, y, out_dtype: (x.float() + y.float()).to(out_dtype)))
        found = joined._added(x, y, 2.0)
        self.assertEqual(found.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(found, (x.float() + (y * 2.0).float()).to(torch.bfloat16)))

    def test_a_layers_scalar_multiplies_in_one_operation_with_the_fp32_products_bits(self):
        import torch
        from crit.models import mounted
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        scaled = mounted(entry["source"]).scaled
        every = torch.arange(1 << 16, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
        every = every[every.isfinite()]
        g = torch.Generator().manual_seed(6)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            x = every.to(device)
            for factor in (0.0123, 0.8671875, 1.7, torch.randn(x.numel(), generator=g).to(device)):
                self.assertTrue(torch.equal(scaled(x, factor), (x.float() * factor).to(x.dtype)), device)


if __name__ == "__main__":
    unittest.main()
