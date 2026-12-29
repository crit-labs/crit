"""crit Eval's reference scores a Dory 2.0 checkpoint with the port beside its weights (tests/reference, config.json's
auto_map), once the user trusts that code: transformers has no class for the architecture. On the small random
checkpoint (tiny.py) the reference's log-probabilities are the port's own FP32 ones."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REFERENCE = Path(__file__).resolve().parent / "reference"


def _modules():
    try:
        import torch
        import transformers  # noqa: F401
        from crit_eval.quality.checkpoints import REMOTE_CODE  # noqa: F401
    except ImportError:
        return None
    if str(REFERENCE) not in sys.path:
        sys.path.insert(0, str(REFERENCE))
    try:
        import tiny
    except ImportError:   # a transformers without the gated delta rule the port runs
        return None
    return torch, tiny


class EvalReferenceTests(unittest.TestCase):
    def test_the_reference_scores_the_checkpoint_with_its_own_code_as_the_port_does(self):
        found = _modules()
        if found is None:
            self.skipTest("needs torch, transformers and crit-eval")
        torch, tiny = found
        from crit_eval.quality.checkpoints import REMOTE_CODE, scoring_refusal
        from crit_eval.quality.reference import StreamingReference
        ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
                "HF_MODULES_CACHE": str(Path(temp) / "modules"), "HF_HUB_OFFLINE": "1"}):
            model, folder = tiny.build().to(torch.bfloat16), Path(temp) / "model"
            model.save_pretrained(folder, safe_serialization=True)
            tiny.code(folder)
            with patch.dict(os.environ, {REMOTE_CODE: "0"}):
                self.assertIn("ships its own (configuration_dory2.py, modeling_dory2.py)", scoring_refusal(folder))
            with patch.dict(os.environ, {REMOTE_CODE: "1"}):
                self.assertIsNone(scoring_refusal(folder))
                with tempfile.TemporaryDirectory(dir=temp) as scratch:
                    rows = StreamingReference(folder, device="cpu").score_texts([ids], 5, None, scratch, chunk=16,
                                                                                log=lambda *_: None)
            with torch.no_grad():
                logits = model.float()(input_ids=torch.tensor([ids])).logits[0].double()
        want = torch.log_softmax(logits, -1)[:-1].gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
        got = torch.as_tensor(rows[0][0])[-len(want):]
        self.assertLess((got - want).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
