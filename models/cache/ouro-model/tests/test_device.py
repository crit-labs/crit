"""ouro-model as whole engines (crit_models.testing): a small Ouro checkpoint against the log-probabilities and
greedy choices of the release's rule over transformers' decoder layers."""
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers = t.torch, t.transformers


def normed_passes(model, x, layer):
    """The stack once a pass, the final norm after every pass."""
    for _ in range(model.config.total_ut_steps):
        for block in model.layers:
            x = layer(block, x)
        x = model.norm(x)
    return x


def sandwiched(block):
    """A Llama layer whose attention's and MLP's outputs are normed again before they are added."""
    size, eps = block.input_layernorm.weight.shape[0], block.input_layernorm.variance_epsilon
    norm = type(block.input_layernorm)
    block.input_layernorm_2, block.post_attention_layernorm_2 = norm(size, eps), norm(size, eps)

    def forward(x, **given):
        x = x + block.input_layernorm_2(block.self_attn(block.input_layernorm(x), **given)[0])
        return x + block.post_attention_layernorm_2(block.mlp(block.post_attention_layernorm(x)))
    block.forward = forward


@unittest.skipIf(torch is None, "torch")
class LoopedTests(t.Layout):
    """Two layers between two norms each, run three times, the final norm after every pass; the checkpoint's early
    exit gate is stored and never read."""
    plugin = HERE
    # Every norm after a block's output lifts its BF16 rounding to the row's size: the engine lies nearer the FP32
    # reference than transformers' own BF16 run of the same weights does, and is held to the former on average.
    reference_fp32 = on_average = True

    @classmethod
    def checkpoint(cls, root):
        model = t.looped("Llama", "ouro", normed_passes, vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048, rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            total_ut_steps=3, early_exit_threshold=1.0, layer_types=["full_attention"] * 2)
        for block in model.model.layers:
            sandwiched(block)
        with torch.no_grad():   # the reference starts every norm at one: weights of their own, so each one counts
            for name, parameter in model.named_parameters():
                if "norm" in name:
                    parameter.copy_(1.0 + 0.3 * torch.randn_like(parameter))
        model.model.early_exit_gate = torch.nn.Linear(128, 1)
        return cls.save(model, root)

    def test_every_pass_keeps_its_own_kv_over_weights_loaded_once(self):
        model = self.engine.model
        self.assertEqual(model.sources, (0, 1) * 3)
        self.assertEqual(sorted(model.pools["kv"].layers), list(range(6)))
        self.assertIs(model.decoder[0].mixer.qkv, model.decoder[4].mixer.qkv)

    def test_a_checkpoint_that_leaves_the_loop_early_is_refused(self):
        import json
        import shutil
        from crit_core.engine import load
        early = Path(self.temp.name) / "early"
        shutil.copytree(self.model, early)
        config = json.loads((early / "config.json").read_text(encoding="utf-8"))
        (early / "config.json").write_text(json.dumps({**config, "early_exit_threshold": 0.5}), encoding="utf-8")
        with self.assertRaisesRegex(Exception, "a loop whose early_exit_threshold is 1.0, and this checkpoint's is 0.5"):
            load(self.package, early, None, device=self.device)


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
