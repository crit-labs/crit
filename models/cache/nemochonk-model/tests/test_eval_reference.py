"""crit Eval's reference scores a NemoChonk checkpoint with the modeling code it ships (modeling_nemochonk.py beside
its weights, config.json's auto_map), once the user trusts that code: transformers has no NemoChonk class, so before
crit-eval's trust_remote_code no NemoChonk engine could be certified. On the small random checkpoint (tests/reference
tiny.py) the reference's log-probabilities are the port's own FP32 ones, its NVFP4 experts loaded as stored codes and
its output head read beside a forward that ends at the final hidden state."""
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
    except ImportError:   # a transformers without the gated delta rule the port's prefill uses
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
            model = tiny.build(Path(temp) / "model")
            model.to(torch.bfloat16)
            tiny.keep_expert_dtypes(model)
            folder = tiny.save(model, Path(temp) / "model")
            with patch.dict(os.environ, {REMOTE_CODE: "0"}):
                self.assertIn("ships its own (configuration_nemochonk.py, modeling_nemochonk.py)",
                              scoring_refusal(folder))
            with patch.dict(os.environ, {REMOTE_CODE: "1"}):
                self.assertIsNone(scoring_refusal(folder))
                with tempfile.TemporaryDirectory(dir=temp) as scratch:
                    rows = StreamingReference(folder, device="cpu").score_texts([ids], 5, None, scratch,
                                                                                log=lambda *_: None)
            with torch.no_grad():
                logits = model.float()(input_ids=torch.tensor([ids])).logits[0].double()
        want = torch.log_softmax(logits, -1)[:-1].gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
        got = torch.as_tensor(rows[0][0])[-len(want):]
        self.assertLess((got - want).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
