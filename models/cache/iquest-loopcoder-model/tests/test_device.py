"""iquest-loopcoder-model as whole engines (crit_models.testing): a small IQuest-Coder Loop checkpoint against the log-probabilities and
greedy choices of the release's rule over transformers' decoder layers."""
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers = t.torch, t.transformers


def gated_passes(model, x, layer):
    """The stack once a pass, nothing between: a first pass's attention is an ordinary one, whose keys and values the
    later passes read; a later pass's reads them and its own last positions with the same queries, joined by a gate a
    head over the rotated queries."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
    config, length = model.config, x.shape[1]
    at = torch.arange(length, device=x.device)[None]
    cos, sin = model.rotary_emb(x, at)
    causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
    window = causal & ~causal.tril(-config.loop_window_size)
    kept = {}

    def attention(block, i, h, passed):
        own = block.self_attn
        q, k, v = (p(h).view(1, length, -1, own.head_dim).transpose(1, 2) for p in (own.q_proj, own.k_proj, own.v_proj))
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        def read(keys, values, mask):
            keys, values = (repeat_kv(y, own.num_key_value_groups) for y in (keys, values))
            return torch.nn.functional.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        if not passed:
            kept[i] = (k, v)
            out = read(k, v, causal)
        else:
            gate = model.gate_projections[i]
            g = torch.sigmoid((q * gate.weight[None, :, None, :]).sum(-1) + gate.bias[None, :, None])[..., None]
            out = g * read(*kept[i], causal) + (1 - g) * read(k, v, window)
        return own.o_proj(out.transpose(1, 2).reshape(1, length, -1))
    for passed in range(config.loop_num):
        for i, block in enumerate(model.layers):
            x = x + attention(block, i, block.input_layernorm(x), passed)
            x = x + block.mlp(block.post_attention_layernorm(x))
    return model.norm(x)


@unittest.skipIf(torch is None, "torch")
class LoopedTests(t.Layout):
    """Two layers run three times, the later passes behind a window of 12 positions beside the first pass's rows of
    the whole text; the prompts are longer than the window."""
    plugin = HERE
    # Six layer applications round twice as often as the two-layer models of the other plugins' tests: the reference
    # is the FP32 model, not another BF16 run with roundings of its own.
    reference_fp32 = True

    @classmethod
    def checkpoint(cls, root):
        model = t.looped("Llama", "iquestloopcoder", gated_passes, vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048, rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            loop_num=3, loop_window_size=12)
        model.model.gate_projections = torch.nn.ModuleList(torch.nn.Linear(32, 4) for _ in range(2))
        with torch.no_grad():   # gates of their own a head and token, neither open nor shut
            for gate in model.model.gate_projections:
                gate.weight.normal_(0.0, 0.5)
                gate.bias.normal_(0.0, 0.5)
        return cls.save(model, root)

    def test_later_passes_keep_a_window_and_the_first_the_whole_text(self):
        model = self.engine.model
        self.assertEqual(model.sources, (0, 1) * 3)
        self.assertEqual(sorted(model.pools["kv"].layers), [0, 1])
        self.assertEqual(sorted(model.pools[("kv", 12)].layers), [2, 3, 4, 5])
        self.assertIs(model.decoder[0].mixer.qkv, model.decoder[4].mixer.qkv)
        self.assertEqual([layer.mixer.first for layer in model.decoder[2:]], [0, 1, 0, 1])
        self.assertEqual(self.engine.info()["kv_bytes_per_token"], 2 * 2 * 2 * 32 * 2)   # the first pass's alone
        config = model.config
        self.assertEqual(config.kv_elements_per_token() * 2, self.engine.info()["kv_bytes_per_token"])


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
