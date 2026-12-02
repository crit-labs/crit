"""dflash-drafter on the host: its code mounts beside model-template's and registers what entry.json says it provides,
and it reads a drafter's settings as the reference does. Its engine tests against the official implementations, on
tiny random checkpoints in two layouts, are the model plugin's that serves them (its tests/checkpoints.json lists
them: models/cache/*/tests/test_dflash_drafter.py)."""
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1]
SHAPE = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)


def technique():
    from crit.models import mounted
    return mounted("dflash_drafter")


class TechniqueTests(unittest.TestCase):
    def test_it_registers_what_it_provides(self):
        entry = json.loads((HERE / "entry.json").read_text(encoding="utf-8"))
        module = technique()
        for kind, names in entry["provides"].items():
            self.assertEqual(sorted(getattr(module, kind.upper())), sorted(names))

    def test_its_settings_are_the_reference_s(self):
        d = technique()
        second = d.settings(dict(SHAPE, layer_types=["sliding_attention"] * 2, sliding_window=5, is_causal=False,
                                 dflash_config={"block_size": 5, "mask_token_id": 4, "conv_kernel_size": 2,
                                                "conv_group_size": 8, "selector_top_k": 4,
                                                "input_embedding_scale": 1.25, "output_multiplier": 0.75,
                                                "final_logit_softcapping": 8.0}))
        self.assertEqual((second["block"], second["mask"], second["embed_scale"], second["multiplier"], second["cap"],
                          second["conv"], second["group"], second["top_k"]), (5, 4, 1.25, 0.75, 8.0, 2, 8, 4))
        # without is_causal a sliding layer is causal inside the block and a full one is not; is_causal decides else
        plain = d.settings(dict(SHAPE, layer_types=["sliding_attention", "full_attention"], sliding_window=6,
                                dflash_config={"block_size": 4, "mask_token_id": 3}))
        self.assertEqual([d.causal(plain, i) for i in range(2)], [True, False])
        self.assertEqual([d.causal(second, i) for i in range(2)], [False, False])
        self.assertEqual([d.window(plain, i) for i in range(2)], [6, 0])
        self.assertIsNone(plain["bridge"])

    def test_a_dspine_bridge_is_read_and_what_its_reference_does_not_serve_is_named(self):
        d = technique()
        config = dict(SHAPE, block_size=5, is_causal=True,
                      code_bridge_second_pass={"mode": "serial_table", "first_exact": 1, "head_topk": 4},
                      dflash_config={"mask_token_id": 4, "draft_block_causal": True,
                                     "selected_prefix_code_bridge": {"code_size": 16, "rank": 8, "eps": 1e-6},
                                     "selected_prefix_feature_layers": [1, 2], "selected_prefix_terminal": False,
                                     "selected_prefix_feature_write_mode": "independent",
                                     "selected_prefix_feature_writes": True,
                                     "selected_prefix_last_write_refine": {"head_topk": 4, "kind": "exact_sender"}})
        spine = d.settings(config)
        self.assertEqual((spine["block"], spine["bridge"]["active"], spine["bridge"]["head_topk"],
                          spine["bridge"]["problems"]), (5, (0, 1), 4, []))
        broken = json.loads(json.dumps(config))
        broken["dflash_config"]["selected_prefix_terminal"] = True
        broken["code_bridge_second_pass"]["head_topk"] = 8
        self.assertEqual(len(d.settings(broken)["bridge"]["problems"]), 2)


if __name__ == "__main__":
    unittest.main()
