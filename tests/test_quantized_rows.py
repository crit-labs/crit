"""Rows that carry themselves quantized (crit_plugins.quantized): the attribute is read only for the rows it was
written for, follows a model's reshapes and row slices, and is dropped once the rows are written in place."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))

from crit_plugins import quantized  # noqa: E402

try:
    import torch
except ImportError:   # the host tests run without torch
    torch = None


@unittest.skipIf(torch is None, "torch is not installed")
class CarriedRowsTests(unittest.TestCase):
    def rows(self, tokens=5, groups=2, width=8):
        y = torch.randn(tokens, groups, width)
        values, scale = torch.randn(tokens, groups * width), torch.rand(tokens)
        return quantized.attach(y, "fp8_rows", (values, scale)), values, scale

    def test_rows_carry_a_named_form_and_nothing_else(self):
        y, values, scale = self.rows()
        self.assertIn("fp8_rows", quantized.FORMS)
        found = quantized.carried(y, "fp8_rows")
        self.assertIs(found[0], values)
        self.assertIs(found[1], scale)
        self.assertIsNone(quantized.carried(y, "nvfp4"))
        self.assertIsNone(quantized.carried(torch.randn(5, 16), "fp8_rows"))

    def test_rows_written_in_place_carry_nothing(self):
        y, _, _ = self.rows()
        y.add_(1.0)
        self.assertIsNone(quantized.carried(y, "fp8_rows"))

    def test_a_reshape_and_a_row_slice_keep_their_rows(self):
        y, values, scale = self.rows()
        flat = quantized.carry(y, y.reshape(5, 16))
        self.assertIs(quantized.carried(flat, "fp8_rows")[0], values)
        part = quantized.rows(flat, 1, 4)
        got = quantized.carried(part, "fp8_rows")
        self.assertTrue(torch.equal(got[0], values[1:4]) and torch.equal(got[1], scale[1:4]))
        self.assertTrue(torch.equal(part, flat[1:4]))
        self.assertIsNone(getattr(quantized.rows(torch.randn(5, 16), 1, 4), "quantized", None))

    def test_tensors_of_other_rows_are_not_read(self):
        y, values, scale = self.rows()
        other = quantized.carry(y, y.reshape(5, 16))[:3]   # a plain slice has no attribute
        self.assertIsNone(quantized.carried(other, "fp8_rows"))
        wrong = torch.randn(3, 16)
        wrong.quantized = y.quantized                       # five rows' tensors on three rows
        self.assertIsNone(quantized.carried(wrong, "fp8_rows"))
        narrow = torch.randn(5, 4)
        narrow.quantized = y.quantized                      # rows of another width
        self.assertIsNone(quantized.carried(narrow, "fp8_rows"))


if __name__ == "__main__":
    unittest.main()
