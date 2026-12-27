"""dory-model as whole engines (crit_models.testing): a small Dory 1.0 checkpoint against the log-probabilities and
greedy choices of the release's rule over transformers' decoder layers."""
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers = t.torch, t.transformers


@unittest.skipIf(torch is None, "torch")
class SphereTests(t.Layout):
    """One layer before the loop, two run twice, one after it, sliding and full layers of their own rotary tables,
    against transformers' own dory; the prompts are longer than the window."""
    plugin = HERE
    reference_fp32 = True

    @classmethod
    def checkpoint(cls, root):
        if not hasattr(transformers, "DoryForCausalLM"):
            return None
        config = transformers.DoryConfig(
            vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=32, max_position_embeddings=2048, sliding_window=12,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            n_input_layers=1, n_recurrent_layers=2, n_output_layers=1, n_recurrent_loops=2,
            bos_token_id=1, eos_token_id=2, pad_token_id=0)
        model = transformers.DoryForCausalLM(config)
        with torch.no_grad():   # every learned scale a value of its own around where it starts
            for name, parameter in model.named_parameters():
                if name.rsplit(".", 1)[-1] in ("sqk", "s_gate", "suv_gate", "suv_up", "lambda_1", "lambda_2",
                                               "logit_scale"):
                    # the rates at 0.3 of the way a block, not 0.05: every layer and pass then moves the scores
                    around = 6.0 if "lambda" in name else 1.0
                    parameter.mul_(around * torch.empty_like(parameter).uniform_(0.6, 1.4))
        return cls.save(model, root)

    def test_the_release_counts_halves_and_crit_layers(self):
        import json
        model = self.engine.model
        stored = json.loads((Path(self.model) / "config.json").read_text(encoding="utf-8"))
        self.assertEqual((stored["num_hidden_layers"], stored["n_recurrent_layers"]), (8, 4))
        self.assertEqual(model.sources, (0, 1, 2, 1, 2, 3))
        self.assertEqual(sorted(model.pools["kv"].layers), [1, 3, 5])
        self.assertEqual(sorted(model.pools[("kv", 12)].layers), [0, 2, 4])


# The release's own names: a layer as two, its attention under 2n and its MLP under 2n + 1 (transformers reads them
# so and saves whole layers), which the plugin's own names rules read.
HALVES = [rule for i in reversed(range(4)) for rule in (
    [f"layers\\.{i}\\.mlp\\.", f"layers.{2 * i + 1}.mixer."], [f"layers\\.{i}\\.self_attn\\.", f"layers.{2 * i}.mixer."],
    [f"layers\\.{i}\\.lambda_2$", f"layers.{2 * i + 1}.mlp_alpha"],
    [f"layers\\.{i}\\.lambda_1$", f"layers.{2 * i}.attn_alpha"])]


@unittest.skipIf(torch is None, "torch")
class RespelledSphereTests(t.Respelled, SphereTests):
    """The same checkpoint under the release's own tensor names (HALVES), which the plugin's names rules read."""
    spelling = HALVES


if __name__ == "__main__":
    unittest.main()
