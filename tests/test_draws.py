"""crit_core.draws: Core's Philox draw on the host against the generator's published vectors, and the tensors of draws
against the host's bit for bit."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))
from crit_core import draws  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


class DrawTests(unittest.TestCase):
    def test_the_published_vectors(self):   # Random123's known answers of philox4x32-10
        top = (1 << 64) - 1
        self.assertEqual(draws.philox4x32(0, 0, 0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8))
        self.assertEqual(draws.philox4x32(top, top, 0xffffffff, 0xffffffff),
                         (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd))

    @unittest.skipIf(torch is None, "needs torch")
    def test_tensors_of_draws_are_the_hosts(self):
        seeds, positions = [0, 7, (1 << 64) - 1], [0, 5, (1 << 40) + 3]
        for device in ["cpu"] + ["cuda"] * torch.cuda.is_available():
            found = draws.uniforms(torch.tensor([draws.signed(s) for s in seeds], device=device)[:, None],
                                   torch.tensor(positions, device=device)[None, :], 3, draws.USER)
            self.assertEqual(found.device.type, device)
            self.assertEqual(found.tolist(), [[draws.uniform(s, p, 3, draws.USER) for p in positions] for s in seeds])


if __name__ == "__main__":
    unittest.main()
