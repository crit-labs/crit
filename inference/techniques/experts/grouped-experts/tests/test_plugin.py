"""grouped-experts' host form is the FP64 routed SwiGLU block its reference computes, and the plugin has the experts
slot's device form, its bundles and its route rows."""
from crit_plugins.testing import cases_for
from crit_plugins.testing import PluginTestCase

CASES = cases_for(__file__)
expert_weights = cases_for(__file__).module("experts").expert_weights

USE = {"expert_source": "expert-tensors"}


class GroupedExpertsTests(PluginTestCase):
    def test_it_has_the_experts_interface_and_its_extensions(self):
        self.assertImplements(self.assemble(USE))
        # no layer loaded: it computes no rows yet (None)
        self.assertEqual(self.assemble(USE)["experts"].exactness(), {"decode": None, "prompt": None})

    def test_its_host_form_is_its_reference_on_the_cases(self):
        self.assertMatchesReference(USE, atol=1e-12, rtol=0.0)

    def test_a_token_without_routes_is_zero(self):
        experts = self.assemble(USE)["experts"]
        self.assertEqual(experts.run(0, [[1.0, 2.0]], [[-1]], [[1.0]]), [[0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "same number"):
            experts.run(0, [[1.0], [2.0]], [[-1], [-1, -1]], [[1.0], [1.0, 1.0]])

    def test_the_cases_run(self):
        parts = self.assemble(USE)
        out = CASES["experts"](parts)
        self.assertEqual(out["again"], out["layer0"][2:])
        self.assertEqual(len(expert_weights(0, 0)[0]), 8)

    def test_a_padded_expert_is_the_same_matrices_with_zeros_past_its_width(self):
        import torch
        bundles = self.assemble(USE)["experts"].pack.__globals__["bundles"]
        g, hidden, inter = torch.Generator().manual_seed(3), 256, 192

        def stored(rows, cols, count=None):
            return {"weight": torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g),
                    "scale": torch.randint(0x28, 0x48, (rows, cols // 16), dtype=torch.uint8, generator=g),
                    "global_scale": torch.rand(count or 1, generator=g) + 1, "input_scale": torch.tensor(2.0)}
        self.assertEqual([bundles.padded_inter("nvfp4", *w) for w in ((256, 192), (256, 256), (192, 192))],
                         [256, 256, 192])
        self.assertEqual(bundles.padded_inter("bf16", 256, 192), 192)
        down = stored(hidden, inter, hidden)
        for gate_up in (stored(2 * inter, hidden, 2 * inter), stored(2 * inter, hidden),
                        (stored(inter, hidden), stored(inter, hidden))):
            def decoded(matrices):
                found = bundles.bundle_layout(*matrices, "nvfp4")
                return found["inter"], bundles.matrices(bundles.pack(*matrices, "nvfp4")[None], found)
            _, (gu, dn) = decoded((gate_up, down))
            wide, (wgu, wdn) = decoded(bundles.padded(gate_up, down, 256))
            self.assertEqual(wide, 256)
            keep = torch.cat([torch.arange(inter), 256 + torch.arange(inter)])
            rest = torch.cat([torch.arange(inter, 256), torch.arange(256 + inter, 512)])
            self.assertTrue(torch.equal(wgu[:, keep], gu) and torch.equal(wdn[:, :, :inter], dn))
            self.assertFalse(bool(wgu[:, rest].any() or wdn[:, :, inter:].any()))
