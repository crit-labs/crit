"""muse-glimmer-model as a whole engine (crit_models.testing): a Muse Glimmer checkpoint against transformers'
log-probabilities and greedy choices of the same checkpoint."""
from pathlib import Path
import unittest

from crit_models import testing as t

HERE = Path(__file__).resolve().parents[1]
torch, transformers = t.torch, t.transformers


@unittest.skipIf(torch is None, "torch")
class GlimmerTests(t.Layout):
    """Blocks between zero-centred RMSNorms (the norms after a block at their own epsilon), embedding rows normed
    without a weight, a final norm of plain weights; attention with a separate sigmoid gate projection, unweighted
    query and key norms (queries times qk_scale_factor), rotary positions on the sliding layers and none on the full
    ones; a SwiGLU MLP; logits times output_multiplier under a tanh cap. The window is shorter than the prompts."""
    plugin = HERE
    reference_fp32 = on_average = True
    sharp_attention = True

    @classmethod
    def checkpoint(cls, root):
        if not hasattr(transformers, "MuseGlimmerForConditionalGeneration"):
            return None
        text = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=32, sliding_window=12,
                    layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    layer_rope_theta=[10000.0, 10000.0, 10000.0, 0],
                    rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
                    max_position_embeddings=2048, rms_norm_eps=1e-5, post_norm_eps=1e-8,
                    final_logit_softcapping=20.0, qk_scale_factor=3.87, output_multiplier=0.25,
                    tie_word_embeddings=False, pad_token_id=0, eos_token_id=1, bos_token_id=2)
        vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      layer_types=["window_attention", "full_attention"])
        config = transformers.MuseGlimmerConfig(text_config=text, vision_config=vision, out_hidden_size=128,
                                                projector_hidden_size=64, image_token_id=255, video_token_id=254)
        model = transformers.MuseGlimmerForConditionalGeneration(config)
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "language_model" not in name or not name.endswith(".weight") or "norm" not in name:
                    continue
                if "post_" in name:
                    # zero-centred: the block's output leaves its norm at (1 + w), small so a layer's rounding is
                    # not the next layer's input error in full
                    parameter.copy_(-0.9 + torch.randn(parameter.shape, generator=g) * 0.02)
                elif name.endswith("language_model.norm.weight"):
                    parameter.copy_(1.0 + torch.randn(parameter.shape, generator=g) * 0.1)   # plain weights
                else:
                    parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.1)        # 1 + w, not all ones
        return cls.save(model, root)

    def test_the_layout_composes_gated_attention_without_rotary_on_the_full_layers(self):
        model = self.engine.model
        self.assertEqual(model.residual.name, "normed-sandwich")
        self.assertEqual([type(layer.mixer).__name__ for layer in model.decoder], ["SplitGatedAttention"] * 4)
        self.assertEqual([layer.mixer.window for layer in model.decoder], [12, 12, 12, 0])
        self.assertEqual([layer.mixer.rotary for layer in model.decoder], [True, True, True, False])
        self.assertAlmostEqual(float(model.decoder[0].mixer.q_scale[0]), 3.87, places=5)
        self.assertEqual(model.residual.post_eps, 1e-8)


# A release's own spelling of the Glimmer checkpoint (another decoder prefix, other part names; the vision tower's own
# names untouched), and the names rules a layout serving it would carry to map it back (the test's layout: Respelled).
RELEASE_SPELLING = [["\\.language_model\\.", ".text_model."], ["\\.self_attn\\.gate_proj\\.", ".self_attn.w_gate."],
                    ["\\.mlp\\.down_proj\\.", ".mlp.w_down."]]
RELEASE_NAMES = [["\\.mlp\\.w_down\\.", ".mlp.down_proj."], ["\\.self_attn\\.w_gate\\.", ".self_attn.gate_proj."],
                 ["\\.text_model\\.", ".language_model."]]


@unittest.skipIf(torch is None, "torch")
class RespelledGlimmerTests(t.Respelled, GlimmerTests):
    """The Glimmer checkpoint under a release's own tensor names (RELEASE_SPELLING), which names rules map back
    (RELEASE_NAMES): every technique reads its tensors through the layout, so the engine keeps the reference."""
    spelling, names = RELEASE_SPELLING, RELEASE_NAMES


if __name__ == "__main__":
    unittest.main()
