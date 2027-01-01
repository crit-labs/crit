"""hyper-streams: its code mounts beside model-template's and registers what entry.json says it provides."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parents[1]


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        from crit.models import mounted   # crit's CLI: the technique as model-template mounts it
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = mounted(entry["source"])
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))

    def test_a_rows_numbers_do_not_follow_the_rows_beside_it(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("torch's order of a long row's sum follows the row count on a GPU alone")
        from crit.models import mounted
        from crit_kernels.build import load   # what fused-norms, the engines' norms, runs on a GPU
        module = mounted(json.loads((HERE / "entry.json").read_text(encoding="utf-8"))["source"])
        streams = module.HyperStreams.__new__(module.HyperStreams)
        streams.m = SimpleNamespace(torch=torch, norms=load("fused-norms"), hidden=3072, eps=1e-6)
        streams.count = 4
        torch.manual_seed(0)
        rows = torch.randn(48, 4, 3072, device="cuda", dtype=torch.bfloat16)
        mix = SimpleNamespace(fn=torch.randn(8, 4 * 3072, device="cuda"))

        alone = torch.cat([streams._numbers(rows[t:t + 1], mix) for t in range(48)])
        for count in (2, 3, 8, 48):
            together = torch.cat([streams._numbers(rows[t:t + count], mix) for t in range(0, 48, count)])
            self.assertTrue(torch.equal(together, alone), f"{count} rows a call")


if __name__ == "__main__":
    unittest.main()
