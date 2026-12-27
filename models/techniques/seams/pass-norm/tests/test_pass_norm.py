"""pass-norm: its code mounts beside model-template's, registers what entry.json says, and norms between passes alone."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parents[1]


class TechniqueTests(unittest.TestCase):
    def setUp(self):
        from crit.models import mounted   # crit's CLI: the technique as model-template mounts it
        self.entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        self.module = mounted(self.entry["source"])

    def test_it_registers_what_it_provides(self):
        self.assertEqual(sorted(self.module.SEAMS), sorted(self.entry["provides"]["seams"]))

    def test_the_final_norm_runs_between_two_passes_alone(self):
        config = {"skip": False}
        model = SimpleNamespace(setting=config.get, _norm=lambda x, weight: ("normed", x, weight),
                                residual=SimpleNamespace(final="final"))

        def rows(left, entered):
            seam = self.module.PassNorm(model, {"unless": "skip"})
            return seam.rows("x", (), SimpleNamespace(at=0, left=left, entered=entered), None)[0]
        self.assertEqual(rows(None, 0), "x")                      # into the loop
        self.assertEqual(rows(0, 1), ("normed", "x", "final"))    # between two passes
        self.assertEqual(rows(1, None), "x")                      # out of it: the layers after it, or the head's norm
        config["skip"] = True
        self.assertEqual(rows(0, 1), "x")


if __name__ == "__main__":
    unittest.main()
