"""Declared capabilities: a plugin's manifest lists the model's layer kinds and state kinds it can serve beside
(supports), and an engine's selection is refused when the model has another, naming the plugin, the kind and the
alternative. The model plugin states the model's kinds in its resolve() (model-template: its layers' kinds; kv,
recurrent and window states), and Core holds every selected plugin to them before any plugin exists, at candidate
creation (crit run's resolve of every new candidate) and at load alike. tests/test_model_template.py's
TreeRefusalTests run it on an engine: draft trees over a hybrid's recurrent layers."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference/core/python"))

from crit_plugins.manifest import PluginError, load_manifest, unsupported  # noqa: E402

TECHNIQUES = ROOT / "inference/techniques"


def manifest(supports):
    folder = Path(tempfile.mkdtemp()) / "toy-drafter"
    folder.mkdir()
    (folder / "plugin.json").write_text(json.dumps({
        "schema": "crit-plugin-v1", "id": "toy-drafter", "title": "t", "fills": ["drafter"], "entry": "plugin.py:create",
        "devices": ["cuda"], "supports": supports}))
    (folder / "plugin.py").write_text("def create(context, options, parts):\n    return None\n")
    return load_manifest(folder)


class SupportsTests(unittest.TestCase):
    def test_a_manifest_declares_known_kinds_and_the_alternative(self):
        found = manifest({"layers": ["full_attention"], "otherwise": "a chain"})["supports"]
        self.assertEqual(found, {"layers": ("full_attention",), "states": None, "otherwise": "a chain"})
        for wrong, said in (({"layers": ["attention"], "otherwise": "x"}, "supports.layers lists kinds of"),
                            ({"states": ["cache"], "otherwise": "x"}, "supports.states lists kinds of kv"),
                            ({"layers": ["full_attention"]}, "supports.otherwise names the alternative"),
                            ({"otherwise": "x"}, "lists layers, states or both"),
                            ({"layers": ["full_attention"], "otherwise": "x", "slots": []}, "supports is")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(PluginError, said):
                manifest(wrong)

    def test_a_model_of_another_kind_is_refused_naming_the_plugin_the_kind_and_the_alternative(self):
        trees = load_manifest(TECHNIQUES / "speculation/draft-trees")
        self.assertIsNone(unsupported(trees, ["full_attention"], ["kv"]))
        self.assertEqual(unsupported(trees, ["full_attention", "sliding_attention"], ["kv", "window"]),
                         "draft-trees (drafter, verifier) serves layers of full_attention and states of kv; the model "
                         "has sliding_attention layers and window states. Otherwise: greedy-head-drafter with "
                         "chain-verifier drafts one chain a row, which every layer kind and state verifies")
        partitioned = load_manifest(TECHNIQUES / "attention/partitioned-attention")
        self.assertIsNone(unsupported(partitioned, ["full_attention", "linear_attention"], ["kv", "recurrent"]))
        self.assertIn("the model has sliding_attention layers. Otherwise: softmax-attention attends sliding windows",
                      unsupported(partitioned, ["sliding_attention", "full_attention"], ["kv"]))
        # a plugin that declares nothing serves every kind
        self.assertIsNone(unsupported(load_manifest(TECHNIQUES / "attention/softmax-attention"),
                                      ["sliding_attention", "linear_attention"], ["recurrent", "window"]))


if __name__ == "__main__":
    unittest.main()
