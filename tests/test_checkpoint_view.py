"""crit_models' reading of a checkpoint's conventions (crit_models.checkpoint's CheckpointView and the layout's names
rules, crit_models.names), held to an outside oracle: transformers' own configs and state dicts of tiny models, and
a published multimodal release's config and tensor names (tests/manifests)."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models" / "core" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_models.checkpoint import CheckpointView, open_view  # noqa: E402
from crit_models.config import FULL_ATTENTION, LINEAR_ATTENTION, OTHER  # noqa: E402
from crit_models.names import renamed  # noqa: E402

HAS_TRANSFORMERS = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors"))
# transformers' layer type names as Core's kinds ("moe" and "mlp": a block with no mixer of its own)
KINDS = {"full_attention": FULL_ATTENTION, "attention": FULL_ATTENTION, "linear_attention": LINEAR_ATTENTION,
         "mamba": LINEAR_ATTENTION, "moe": OTHER, "mlp": OTHER}


class NamesTests(unittest.TestCase):
    def test_the_rules_apply_in_order_to_every_name(self):
        rules = [["^language_model\\.(backbone|lm_head|mtp)\\.", "\\1."],
                 ["^backbone\\.embeddings\\.", "backbone.embed_tokens."]]
        found = renamed(["language_model.backbone.embeddings.weight", "language_model.mtp.layers.0.norm.weight",
                         "vision.blocks.0.weight"], rules)
        self.assertEqual(found, {"backbone.embed_tokens.weight": "language_model.backbone.embeddings.weight",
                                 "mtp.layers.0.norm.weight": "language_model.mtp.layers.0.norm.weight",
                                 "vision.blocks.0.weight": "vision.blocks.0.weight"})
        self.assertEqual(renamed(["a", "b"], None), {"a": "a", "b": "b"})

    def test_a_rule_with_a_shift_renumbers_its_first_group(self):
        found = renamed(["model.layers.0.mlp.weight", "model.layers.9.mlp.weight"],
                        [["^model\\.layers\\.(\\d+)\\.", "model.layers.\\1.", 1]])
        self.assertEqual(sorted(found), ["model.layers.1.mlp.weight", "model.layers.10.mlp.weight"])

    def test_two_names_the_rules_join_are_refused(self):
        with self.assertRaisesRegex(ValueError, "give a.x and b.x one name, x"):
            renamed(["a.x", "b.x"], [["^(a|b)\\.", ""]])

    def test_a_rule_divides_the_number_after_its_shift(self):
        rules = [["layers\\.(\\d*[02468])\\.mixer", "layers.\\1.attention", 0, 2],
                 ["layers\\.(\\d*[13579])\\.mixer", "layers.\\1.mlp", 0, 2]]
        found = renamed(["layers.0.mixer.q", "layers.1.mixer.up", "layers.10.mixer.q", "layers.11.mixer.up"], rules)
        self.assertEqual(list(found), ["layers.0.attention.q", "layers.0.mlp.up", "layers.5.attention.q",
                                       "layers.5.mlp.up"])


class ViewTests(unittest.TestCase):
    """The view on hand-written configs: what the rules decide where transformers is not the oracle."""

    def test_the_text_section_is_read_whatever_its_key(self):
        text = {"hidden_size": 64, "vocab_size": 100, "layers_block_type": ["mamba", "moe", "attention"],
                "mlp_hidden_act": "relu2", "moe_latent_size": 32, "n_routed_experts": 4, "num_experts_per_tok": 2,
                "num_nextn_predict_layers": 1}
        for key in ("text_config", "llm_config"):
            view = CheckpointView({"model_type": "wrapper", key: text, "vocab_size": 7})
            self.assertEqual(view.text_key, key)
            self.assertEqual((view.layers, view.config.hidden_size, view.config.vocab_size), (3, 64, 100))
            self.assertEqual(view.layer_kinds, (LINEAR_ATTENTION, OTHER, FULL_ATTENTION))
            self.assertEqual(view.routed_layers, (1,))
            self.assertEqual((view.activation, view.expert_hidden, view.draft_layers), ("relu2", 32, 1))
        flat = CheckpointView(text)
        self.assertIsNone(flat.text_key)
        self.assertEqual(flat.layers, 3)
        # a null text_config is absent; the mechanism reads the experts' other spellings (config_keys.json)
        view = CheckpointView({"text_config": None, "num_hidden_layers": 2, "hidden_size": 8, "num_experts": 4,
                               "moe_top_k": 2, "expert_intermediate_size": 16, "mtp_num_hidden_layers": 2})
        self.assertIsNone(view.text_key)
        self.assertEqual((view.experts_per_token, view.expert_width, view.expert_hidden, view.draft_layers),
                         (2, 16, 8, 2))

    def test_the_decoder_prefix_leaves_the_draft_layer_out_and_the_head_may_sit_beside_it(self):
        names = ["language_model.backbone.layers.0.norm.weight", "language_model.backbone.layers.1.norm.weight",
                 "language_model.mtp.layers.0.norm.weight", "language_model.lm_head.weight",
                 "vision_model.encoder.layers.0.norm.weight"]
        drafts = ("language_model.mtp.",)
        view = CheckpointView({"num_hidden_layers": 2}, names, draft_prefixes=drafts)
        self.assertEqual(view.decoder_prefix("norm.weight"), "language_model.backbone.")
        self.assertEqual(view.head_key("norm.weight"), "language_model.lm_head.weight")
        self.assertEqual(view.draft_prefix, "language_model.mtp.")
        # without the draft prefix, and with a vision tower's layers beside it, the decoder is the prefix holding as
        # many layers as the config states, not the shortest
        self.assertEqual(CheckpointView({"num_hidden_layers": 2}, names).decoder_prefix("norm.weight"),
                         "language_model.backbone.")
        # a hybrid decoder at the root whose layers of another kind hold no anchor (layer 1) or store nothing under the
        # prefix (layer 2): its highest layer index counts, so a vision tower whose every layer holds it does not win
        hybrid = ["layers.0.norm.weight", "layers.1.ffn.w1.weight", "layers.3.norm.weight",
                  *(f"vision_encoder.layers.{i}.norm.weight" for i in range(3))]
        self.assertEqual(CheckpointView({"num_hidden_layers": 4}, hybrid).decoder_prefix("norm.weight"), "")
        # a head tied to the embeddings: none stored
        tied = CheckpointView({"num_hidden_layers": 1}, ["model.layers.0.input_layernorm.weight"])
        self.assertEqual((tied.decoder_prefix(), tied.head_key()), ("model.", None))
        # a quantized head stores parts a reader tests for itself: head_matrix takes that test
        packed = CheckpointView({"num_hidden_layers": 1}, ["language_model.model.layers.0.input_layernorm.weight",
                                                           "language_model.lm_head.qweight"])
        self.assertIsNone(packed.head_matrix())
        self.assertEqual(packed.head_matrix(has=lambda base: base + ".qweight" in packed.stored),
                         "language_model.lm_head")
        with self.assertRaisesRegex(ValueError, "no decoder layer 0"):
            CheckpointView({"num_hidden_layers": 1}, ["mtp.layers.0.input_layernorm.weight"],
                           draft_prefixes=("mtp.",)).decoder_prefix()


@unittest.skipUnless(HAS_TRANSFORMERS, "torch, transformers and safetensors")
class TransformersOracleTests(unittest.TestCase):
    """The view against transformers' own reading of the same tiny checkpoints: its config objects (the text config
    get_text_config() gives, num_hidden_layers, the layer types) and the names its state dicts store."""

    def assertViewOf(self, model, anchor="input_layernorm.weight", save=True):
        import torch
        config = model.config
        text = config.get_text_config()
        names = list(model.state_dict())
        with tempfile.TemporaryDirectory() as folder:
            if save:
                with torch.no_grad():
                    model.save_pretrained(folder, safe_serialization=True)
                view = open_view(folder)
                self.assertEqual(sorted(view.names), sorted(_stored(folder)))
            else:
                config.save_pretrained(folder)
                view = CheckpointView(json.loads(Path(folder, "config.json").read_text()), names)
        self.assertEqual(view.layers, text.num_hidden_layers)
        self.assertEqual(view.config.hidden_size, text.hidden_size)
        self.assertEqual(view.config.vocab_size, text.vocab_size)
        types = getattr(text, "layer_types", None) or getattr(text, "layers_block_type", None)
        if types:
            self.assertEqual(view.layer_kinds, tuple(KINDS[kind] for kind in types))
        decoder = [n for n in names if n.endswith("layers.0." + anchor)]
        self.assertEqual(view.decoder_prefix(anchor), min((n[:-len("layers.0." + anchor)] for n in decoder), key=len))
        self.assertEqual(view.head_key(anchor), "lm_head.weight" if "lm_head.weight" in names else None)
        return view

    def test_a_dense_decoder(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
        view = self.assertViewOf(LlamaForCausalLM(config))
        self.assertEqual((view.text_key, view.activation, view.routed_layers, view.draft_layers),
                         (None, "silu", (), 0))
        # a family that states its draft layers in a section of the config (config_keys.json's section.key)
        self.assertEqual(CheckpointView({**json.loads(config.to_json_string()), "mtp_config": {"n_layers": 1}}).draft_layers,
                         1)

    def test_routed_experts(self):
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
        config = Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                                num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[1])
        view = self.assertViewOf(Qwen3MoeForCausalLM(config))
        self.assertEqual(view.routed_layers, (0, 2))
        self.assertEqual((view.experts_per_token, view.expert_width, view.expert_hidden), (2, 16, 32))

    def test_experts_whose_width_the_config_states_as_every_mlps(self):
        config = {"num_hidden_layers": 4, "hidden_size": 32, "intermediate_size": 48, "n_routed_experts": 8,
                  "num_experts_per_tok": 2}
        self.assertEqual(CheckpointView(config).expert_width, 48)   # every layer routes: it is the experts'
        self.assertIsNone(CheckpointView({**config, "first_k_dense_replace": 1}).expert_width)   # a dense layer's
        self.assertIsNone(CheckpointView({"num_hidden_layers": 4, "intermediate_size": 48}).expert_width)

    def test_a_hybrid_of_linear_attention_and_full_attention(self):
        from transformers import Qwen3NextConfig, Qwen3NextForCausalLM
        config = Qwen3NextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                                 num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                 linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
                                 linear_value_head_dim=8, num_experts=4, num_experts_per_tok=2,
                                 shared_expert_intermediate_size=16, full_attention_interval=2)
        view = self.assertViewOf(Qwen3NextForCausalLM(config), save=False)
        self.assertEqual(view.layer_kinds, (LINEAR_ATTENTION, FULL_ATTENTION) * 2)

    def test_layers_listed_by_their_block_type(self):
        from transformers import NemotronHConfig, NemotronHForCausalLM
        config = NemotronHConfig(vocab_size=64, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                                 head_dim=16, mamba_num_heads=4, mamba_head_dim=16, ssm_state_size=8, n_groups=2,
                                 intermediate_size=64, moe_intermediate_size=32, n_routed_experts=4,
                                 num_experts_per_tok=2, moe_latent_size=32,
                                 layers_block_type=["mamba", "moe", "attention", "moe"])
        view = self.assertViewOf(NemotronHForCausalLM(config), anchor="norm.weight", save=False)
        self.assertEqual(view.routed_layers, (1, 3))
        self.assertEqual((view.activation, view.expert_hidden), ("relu2", 32))

    def test_a_multimodal_wrapper_keeps_its_text_model_under_text_config(self):
        from transformers import Gemma3Config, Gemma3TextConfig, SiglipVisionConfig
        text = Gemma3TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                num_attention_heads=2, num_key_value_heads=1, head_dim=16)
        vision = SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                    image_size=28, patch_size=14)
        config = Gemma3Config(text_config=text.to_dict(), vision_config=vision.to_dict())
        with tempfile.TemporaryDirectory() as folder:
            config.save_pretrained(folder)
            view = CheckpointView(json.loads(Path(folder, "config.json").read_text()))
        self.assertEqual(view.text_key, "text_config")
        text = config.get_text_config()
        self.assertEqual((view.layers, view.config.hidden_size, view.config.vocab_size),
                         (text.num_hidden_layers, text.hidden_size, text.vocab_size))


def _stored(folder):
    from safetensors import safe_open
    names = []
    for path in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(str(path), "pt") as handle:
            names.extend(handle.keys())
    return names


class ReleaseLayoutTests(unittest.TestCase):
    """A published multimodal release's own config.json and tensor names (its manifest in tests/manifests): its text
    model's config nested under llm_config with its layers listed by block type, its weights under
    language_model., its draft layer under language_model.mtp. and its head beside the backbone."""

    def release(self):
        from support import manifests
        found = {name: path for name, path in manifests.available().items() if "Nemotron-3.5-Super-VL" in name}
        if not found:
            self.skipTest("the release's manifest")
        return manifests.load(next(iter(found.values())))

    def test_its_text_model_and_names(self):
        manifest = self.release()
        config = manifest["configs"]["config.json"]
        names = _manifest_names(manifest)
        view = CheckpointView(config, names, draft_prefixes=("language_model.mtp.",))
        text = config["llm_config"]
        self.assertEqual(view.text_key, "llm_config")
        self.assertEqual(view.layers, len(text["layers_block_type"]))
        self.assertEqual(view.config.hidden_size, text["hidden_size"])
        self.assertEqual(view.decoder_prefix("norm.weight"), "language_model.backbone.")
        self.assertEqual(view.head_key("norm.weight"), "language_model.lm_head.weight")
        self.assertEqual(view.draft_layers, text.get("num_nextn_predict_layers"))
        # under the model plugin's layout the blocks read it as the plugin's tests' own checkpoints store it
        layout = json.loads((Path(__file__).resolve().parents[1] / "models/cache/nemotron-h-model/layout.json")
                            .read_text(encoding="utf-8"))
        ruled = CheckpointView(config, names, layout["names"], (layout["draft"]["prefix"],))
        self.assertEqual(ruled.decoder_prefix("norm.weight"), "backbone.")
        self.assertEqual(ruled.head_key("norm.weight"), "lm_head.weight")
        self.assertEqual(ruled.draft_prefix, "mtp.")


class MadeTests(unittest.TestCase):
    """A matrix a model plugin makes (Made) is kept under what makes it: other code is another matrix."""

    def test_its_code_is_the_file_make_is_written_in(self):
        path = Path(__file__).resolve().parents[1] / "models/core/model-template/code/checkpoint.py"
        spec = importlib.util.spec_from_file_location("model_template_checkpoint", path)
        checkpoint = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checkpoint)
        with tempfile.TemporaryDirectory() as folder:
            codes = []
            for factor in (1, 2):
                path = Path(folder) / f"plugin{factor}.py"
                path.write_text(f"class Pass:\n    def make(self, values):\n        return values * {factor}\n"
                                f"plain = lambda values: values * {factor}\n", encoding="utf-8")
                space = {}
                exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), space)
                made = [checkpoint.Made(make, ["scale"], {"pass": 0}) for make in (space["Pass"]().make, space["plain"])]
                self.assertEqual(made[0].code, made[1].code)
                codes.append(made[0].code)
            self.assertNotEqual(*codes)


def _manifest_names(manifest):
    from support import manifests
    return list(manifests.tensors(manifest, root=Path(".")))


if __name__ == "__main__":
    unittest.main()
