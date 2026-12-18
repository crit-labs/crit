"""Hidden-state drafters: Core's reader of the published drafter formats (speculators EAGLE-3/DFlash/DSpark, native
EAGLE-3, native DFlash and DSpark) with one tap convention, and the drafting
reference's catch-up, block, mapping and truncation rules."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))

from crit_core.model.config import ConfigError  # noqa: E402
from crit_core.model.drafters import ADAPTER, BLOCK, EAGLE3, read_adapter, read_drafter, read_drafter_file  # noqa: E402


def drafting():
    name = "crit_test_hidden_drafters_drafting"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "inference" / "techniques" / "speculation" / "hidden-state-drafters" / "code" / "drafting.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class DrafterFormatTests(unittest.TestCase):
    def test_speculators_eagle3(self):
        d = read_drafter({
            "speculators_model_type": "eagle3", "draft_vocab_size": 32000, "target_hidden_size": 4096,
            "eagle_aux_hidden_state_layer_ids": [2, 18, 33],
            "transformer_layer_config": {"hidden_size": 4096, "num_hidden_layers": 1},
            "speculators_config": {"proposal_methods": [{"speculative_tokens": 3}], "verifier": {"name_or_path": "org/target"}},
        }, target_layers=36)
        self.assertEqual((d.kind, d.taps, d.draft_vocab_size, d.layers, d.speculative_tokens, d.verifier),
                         (EAGLE3, (2, 18, 33), 32000, 1, 3, "org/target"))
        self.assertEqual(d.drafts_per_pass, 1)

    def test_tap_conventions_agree_across_block_formats(self):
        # speculators spells taps; native DFlash and DSpark name the layer whose output is read (tap = id + 1)
        spec = read_drafter({"speculators_model_type": "dflash", "aux_hidden_state_layer_ids": [2, 18, 33],
                             "mask_token_id": 151669, "block_size": 16, "transformer_layer_config": {"num_hidden_layers": 5}})
        native = read_drafter({"architectures": ["DFlashDraftModel"], "block_size": 16, "num_hidden_layers": 5,
                               "dflash_config": {"target_layer_ids": [1, 17, 32], "mask_token_id": 151669}})
        dspark = read_drafter({"architectures": ["Qwen3DSparkModel"], "block_size": 7, "mask_token_id": 5,
                               "target_layer_ids": [1, 17, 32], "enable_confidence_head": True})
        self.assertEqual(spec.taps, (2, 18, 33))
        self.assertEqual(native.taps, spec.taps)
        self.assertEqual(dspark.taps, spec.taps)
        self.assertEqual((native.kind, native.block_size, native.mask_token_id, native.causal), (BLOCK, 16, 151669, False))
        self.assertEqual(native.drafts_per_pass, 15)
        # DFlash2 keeps block_size inside dflash_config, next to its taps and mask
        dflash2 = read_drafter({"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 3,
                                "dflash_config": {"block_size": 8, "mask_token_id": 0, "target_layer_ids": [1, 25, 49]}},
                               target_layers=52)
        self.assertEqual((dflash2.block_size, dflash2.mask_token_id, dflash2.taps), (8, 0, (2, 26, 50)))
        # the published format, the key a library drafter technique is registered under
        self.assertEqual([d.format for d in (spec, native, dspark, dflash2)], ["dflash", "dflash", "dspark", "dflash2"])
        # DSpine: a dflash_config and top-level block_size, DFlash layers with a code bridge, a format of its own
        dspine = read_drafter({"architectures": ["DSpineDraftModel"], "block_size": 16, "num_hidden_layers": 5,
                               "dflash_config": {"target_layer_ids": [1, 16, 31], "mask_token_id": 7}}, target_layers=64)
        self.assertEqual((dspine.format, dspine.kind, dspine.block_size, dspine.taps), ("dspine", BLOCK, 16, (2, 17, 32)))
        self.assertTrue(dspark.confidence_head)
        anchor = read_drafter({"speculators_model_type": "dspark", "aux_hidden_state_layer_ids": [3], "mask_token_id": 1,
                               "block_size": 7, "sample_from_anchor": True})
        self.assertEqual(anchor.drafts_per_pass, 7)

    def test_native_eagle3_defaults_and_rejections(self):
        d = read_drafter({"architectures": ["LlamaForCausalLMEagle3"], "draft_vocab_size": 32000}, target_layers=32)
        self.assertEqual(d.taps, (2, 16, 29))
        with self.assertRaises(ConfigError):
            read_drafter({"architectures": ["Eagle3LlamaForCausalLM"]})   # default taps need the target's depth
        with self.assertRaises(ConfigError):
            read_drafter({"speculators_model_type": "eagle3", "eagle_aux_hidden_state_layer_ids": [2, 40]}, target_layers=36)
        with self.assertRaises(ConfigError):
            read_drafter({"architectures": ["DFlashDraftModel"], "dflash_config": {"target_layer_ids": [1]}})  # no block
        self.assertIsNone(read_drafter({"architectures": ["LlamaForCausalLM"]}))
        self.assertIsNone(read_drafter({"speculators_model_type": "medusa"}))

    def test_reads_a_drafter_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "config.json").write_text(json.dumps({"architectures": ["Eagle3Qwen3ForCausalLM"],
                                                               "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 2, 3]}}))
            self.assertEqual(read_drafter_file(folder).taps, (1, 2, 3))


class AdapterTests(unittest.TestCase):
    SOLOSPEC = {"peft_type": "LORA", "r": 128, "lora_alpha": 256, "target_modules": ["o_proj", "out_proj"],
                "base_model_name_or_path": "org/target", "task_type": "CAUSAL_LM"}

    def test_a_lora_adapter_on_output_projections_is_a_self_drafting_adapter(self):
        d = read_adapter(self.SOLOSPEC)
        self.assertEqual((d.kind, d.taps, d.format, d.verifier, d.drafts_per_pass), (ADAPTER, (), "solospec", "org/target", None))

    def test_other_adapters_are_no_drafters_and_a_broken_one_is_refused(self):
        self.assertIsNone(read_adapter({**self.SOLOSPEC, "target_modules": ["q_proj", "v_proj"]}))
        self.assertIsNone(read_adapter({**self.SOLOSPEC, "peft_type": "IA3"}))
        self.assertIsNone(read_adapter({**self.SOLOSPEC, "target_modules": "o_proj"}))
        with self.assertRaises(ConfigError):
            read_adapter({**self.SOLOSPEC, "r": 0})
        with self.assertRaises(ConfigError):
            read_adapter({**self.SOLOSPEC, "lora_alpha": "256"})

    def test_reads_an_adapter_directory_and_config_json_comes_first(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "adapter_config.json").write_text(json.dumps(self.SOLOSPEC), encoding="utf-8")
            self.assertEqual(read_drafter_file(folder).format, "solospec")
            self.assertEqual(read_drafter_file(Path(folder) / "adapter_config.json").format, "solospec")
            (Path(folder) / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            self.assertIsNone(read_drafter_file(folder))


class DraftingRuleTests(unittest.TestCase):
    def test_rules(self):
        m = drafting()
        self.assertEqual(m.eagle_inputs([11, 12], 4), [(0, 11), (1, 12), (2, m.PAD), (3, m.PAD)])
        self.assertEqual(m.block_input(9, 99, 4), [9, 99, 99, 99])
        self.assertEqual(m.block_drafts([5, 6, 7, 8]), [6, 7, 8])
        self.assertEqual(m.block_drafts([5, 6, 7, 8], sample_from_anchor=True), [5, 6, 7, 8])
        self.assertEqual(m.map_tokens([0, 1, 2, -1], [0, 4, 7]), [0, 5, 9, -1])
        self.assertEqual(m.scatter_law([0.5, 0.25, 0.25], [0, 4, 7], 10), [0.5, 0, 0, 0, 0, 0.25, 0, 0, 0, 0.25])
        self.assertEqual(m.truncate([1, 2, 3, 4], [0.9, 0.6, 0.4, 0.8], 0.5), [1, 2, m.PAD, m.PAD])
        with self.assertRaises(ValueError):
            m.block_input(1, 2, 1)
        with self.assertRaises(ValueError):
            m.eagle_inputs([1, 2, 3], 2)


class ConfidenceCutTests(unittest.TestCase):
    def simulate(self, accept_of, rounds=3000, width=6, seed=3):
        """Rounds of a drafter whose draft at confidence c is accepted with probability accept_of(c), cut by the
        current threshold: the cut converges to where acceptance reaches the target."""
        import random
        m = drafting()
        rng, cut = random.Random(seed), m.ConfidenceCut(0.5)
        for _ in range(rounds):
            confidence = [rng.random() for _ in range(width)]
            drafts = list(range(1, width + 1))
            threshold = cut.threshold()
            kept = next((j for j, c in enumerate(confidence) if c < threshold), width)
            predictions = [d if rng.random() < accept_of(c) else 0 for d, c in zip(drafts, confidence)] + [0]
            cut.observe(drafts, confidence, kept, predictions)
            cut.decay_step()
        return cut.threshold()

    def test_the_cut_follows_the_drafters_own_calibration(self):
        self.assertAlmostEqual(self.simulate(lambda c: c), 0.5, delta=0.1)
        # A head that overstates its confidence (accepted with probability c^2) is cut higher, near sqrt(0.5).
        self.assertAlmostEqual(self.simulate(lambda c: c * c), 0.71, delta=0.1)

    def test_burn_in_bonus_labels_and_limits(self):
        m = drafting()
        cut = m.ConfidenceCut(0.6, burn_in=4, min_count=2)
        self.assertEqual(cut.threshold(), -math.inf)
        # Kept drafts up to the first mismatch are labelled, nothing after it.
        cut.observe([5, 6, 7], [0.9, 0.9, 0.2], 3, [5, 1, 7, 0])
        self.assertEqual(cut.total, 2.0)
        # Every kept draft accepted and the round cut: the first cut draft is judged by the bonus prediction.
        cut.observe([5, 6, 7], [0.9, 0.9, 0.12], 2, [5, 6, 7])
        self.assertEqual(cut.total, 5.0)
        self.assertEqual(cut.bins[2], [1.0, 1.0])
        self.assertEqual(cut.threshold(), 0.9)   # the 0.9 bin accepts 3 of 4; the low bin has too few labels
        for bad in ({"target": 0}, {"target": 1.5}, {"target": 0.5, "decay": 0}):
            with self.subTest(options=bad), self.assertRaises(ValueError):
                m.ConfidenceCut(**bad)
        with self.assertRaises(ValueError):
            cut.observe([1, 2], [0.5, 0.5], 2, [1, 2])   # one prediction short


if __name__ == "__main__":
    unittest.main()
