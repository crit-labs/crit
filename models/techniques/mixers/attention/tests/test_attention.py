"""attention: its code mounts beside model-template's and registers what entry.json says it provides."""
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

    def test_the_output_gate_goes_into_the_attention_call_where_the_step_fuses_it(self):
        # Context.attention_fuses: the attention slot finishes the output with sigmoid_mul in its own last launch
        # (forward's epilogue=) where the queries are in the rows' dtype; else, or where it does not fuse, the norms'
        # sigmoid_mul after the call; no gate, no epilogue
        import torch
        from crit.models import mounted
        attention = mounted("attention")
        calls, gates = [], []

        class Attention:
            def forward(self, layer, q, pool, batch, scale=None, epilogue=None):
                calls.append(None if epilogue is None else epilogue[0])
                out = q + 1
                return out if epilogue is None else out * torch.sigmoid(epilogue[1].float()).to(out.dtype)

        class Norms:
            def sigmoid_mul(self, x, gate, out_dtype):
                gates.append(out_dtype)
                return (x.float() * torch.sigmoid(gate.float())).to(out_dtype)

        class Model:
            attention, norms = Attention(), Norms()
        Model.torch = torch

        class Context:
            parents = None

            def __init__(self, fuses):
                self.fuses = fuses

            def attention_fuses(self, hook):
                return self.fuses and hook == "sigmoid_mul"

            def mm(self, a, matrix):
                return a

        block = attention.Attention.__new__(attention.Attention)
        block.m, block.layer, block.window, block.sinks, block.scale = Model(), 0, 0, None, 1.0
        block.o, block.o_bias = None, None
        q = torch.zeros(3, 2, 4, dtype=torch.bfloat16)
        gate = torch.zeros(3, 2, 8, dtype=torch.bfloat16)[..., 4:]
        for fuses, dtype, g, want_calls, want_gates in (
                (True, torch.bfloat16, gate, ["sigmoid_mul"], []),
                (False, torch.bfloat16, gate, [None], [torch.bfloat16]),
                (True, torch.float32, gate, [None], [torch.float32]),
                (True, torch.bfloat16, None, [None], [])):
            calls.clear()
            gates.clear()
            y = block.attend(q, g, None, None, Context(fuses), 3, dtype)
            self.assertEqual((calls, gates), (want_calls, want_gates))
            self.assertTrue(torch.equal(y.float(), torch.full((3, 8), 0.5 if g is not None else 1.0)))


if __name__ == "__main__":
    unittest.main()
