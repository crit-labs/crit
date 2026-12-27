"""nanbeige-model as whole engines (crit_models.testing): a small looped Nanbeige checkpoint against the log-probabilities and
greedy choices of the release's rule over transformers' decoder layers."""
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers = t.torch, t.transformers


def between_norms(model, x, layer):
    """The stack once a pass, the final norm between two passes unless the config skips it, and once at the end."""
    for i in range(model.config.num_loops):
        if i and not model.config.skip_loop_final_norm:
            x = model.norm(x)
        for block in model.layers:
            x = layer(block, x)
    return model.norm(x)


@unittest.skipIf(torch is None, "torch")
class LoopedTests(t.Layout):
    """A pre-norm decoder of two layers run three times, the final norm between the passes."""
    plugin, skipped = HERE, False

    @classmethod
    def checkpoint(cls, root):
        return cls.save(t.looped("Llama", "nanbeige", between_norms, vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048, rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            num_loops=3, skip_loop_final_norm=cls.skipped), root)

    def test_every_pass_keeps_its_own_kv_over_weights_loaded_once(self):
        model = self.engine.model
        self.assertEqual(model.sources, (0, 1) * 3)
        self.assertEqual(sorted(model.pools["kv"].layers), list(range(6)))
        self.assertIs(model.decoder[0].mixer.qkv, model.decoder[4].mixer.qkv)
        self.assertEqual(self.engine.info()["kv_bytes_per_token"], 6 * 2 * 2 * 32 * 2)


@unittest.skipIf(torch is None, "torch")
class SkippedNormTests(LoopedTests):
    """The same loop with the norm between the passes switched off by the config (skip_loop_final_norm)."""
    skipped = True


# The checkpoint under another decoder prefix, its layers numbered from 1, other part names, and the names rules a
# layout serving such a release would carry to map it back (t.Respelled).
SPELLING = [["^model\\.layers\\.(\\d+)\\.", "decoder.block_\\1.", 1], ["^model\\.", "decoder."], ["^lm_head\\.", "output_head."],
            ["\\.self_attn\\.", ".attention."]]
NAMES = [["\\.attention\\.", ".self_attn."], ["^output_head\\.", "lm_head."],
         ["^decoder\\.block_(\\d+)\\.", "model.layers.\\1.", -1], ["^decoder\\.", "model."]]


@unittest.skipIf(torch is None, "torch")
class RespelledLoopedTests(t.Respelled, LoopedTests):
    """The same checkpoint under a release's own tensor names (SPELLING), which names rules map back (NAMES)."""
    spelling, names = SPELLING, NAMES


if __name__ == "__main__":
    unittest.main()
