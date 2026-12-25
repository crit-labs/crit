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

    def test_the_output_gate_goes_into_the_attention_call_where_its_plugin_takes_it(self):
        # In the step program (crit_plugins.program) the attention slot finishes its output with the gate in its own last
        # launch where the queries are in the rows' dtype, else the norms' sigmoid_mul does after the call.
        import torch
        from importlib import import_module
        from types import SimpleNamespace
        from crit.models import mounted
        from crit_plugins.program import Program
        attention = mounted("attention")
        blocks, calls, bf16 = import_module("..template.blocks", attention.__package__), [], torch.bfloat16

        class Projections:
            def matmul(self, x, matrix, out_dtype=None, prompt=False):
                return x

        class Attention:
            def __init__(self, fused):
                self.fused = fused

            def fuses(self, hook, prompt):
                return self.fused

            def forward(self, layer, q, pool, batch, scale=None, epilogue=None):
                calls.append("attend" if epilogue is None else ("attend", epilogue[0]))
                out = q + 1
                return out if epilogue is None else out * torch.sigmoid(epilogue[1].float()).to(out.dtype)

        class Norms:
            fusable = ("sigmoid_mul",)

            def sigmoid_mul(self, x, gate, out_dtype):
                calls.append("sigmoid_mul")
                return (x.float() * torch.sigmoid(gate.float())).to(out_dtype)

        q = torch.zeros(3, 2, 4, dtype=bf16)
        gate = torch.zeros(3, 2, 8, dtype=bf16)[..., 4:]
        for fused, dtype, g, want in ((True, bf16, gate, [("attend", "sigmoid_mul")]),
                                      (False, bf16, gate, ["attend", "sigmoid_mul"]),
                                      (True, torch.float32, gate, ["attend", "sigmoid_mul"]),
                                      (True, bf16, None, ["attend"])):
            del calls[:]
            slots = {"projections": Projections(), "norms": Norms(), "attention": Attention(fused)}
            program = Program(slots, lambda slot: ("attention:fused",), "cpu")
            program.eager = True   # recorded, as in a capture
            block = attention.Attention.__new__(attention.Attention)
            block.m = SimpleNamespace(torch=torch, program=program, attention=program.faces["attention"],
                                      norms=program.faces["norms"])
            block.layer, block.window, block.sinks, block.scale, block.o, block.o_bias = 0, 0, None, 1.0, None, None
            ctx = blocks.Context(block.m, SimpleNamespace(round=True, positions_t=None), [(0, 3, False)], None)
            y = ctx.run(block.attend, q, g, None, None, ctx, 3, dtype)
            self.assertEqual(calls, want)
            self.assertTrue(torch.equal(y.float(), torch.full((3, 8), 0.5 if g is not None else 1.0)))


if __name__ == "__main__":
    unittest.main()
