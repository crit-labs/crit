"""relative-attention: its code mounts beside model-template's and registers what entry.json says it provides."""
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
    def test_its_bias_is_exact_on_row_ops_or_a_row_at_a_time_and_repeatable_in_one_product(self):
        from types import SimpleNamespace
        from crit.models import mounted
        module = mounted("relative_attention")
        block = module.RelativeAttention.__new__(module.RelativeAttention)
        for ops, rows_alone, prompt in ((object(), False, "exact"), (None, True, "exact"), (None, False, "repeatable")):
            with self.subTest(ops=ops is not None, rows_alone=rows_alone):
                block.ops, block.m = ops, SimpleNamespace(rows_alone=rows_alone)
                decode = "row-exact" if prompt == "exact" else "repeatable"
                self.assertEqual(block.exactness(), {"decode": decode, "prompt": prompt})


if __name__ == "__main__":
    unittest.main()
