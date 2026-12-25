"""Routing conformance (crit_plugins.testing): every step of the phase x length grid multiplied as a model multiplies
it, a decode row's kernel never follows its length or the rows beside it, and a prompt row's follows its chunk's length
only where the facts do not say row_invariance prompt_rows. On CUDA: the kernels it chooses among run there."""
from crit_plugins.testing import PluginTestCase, path_calls


class RoutingTests(PluginTestCase):
    def setUp(self):
        if self.device() != "cuda":
            self.skipTest("quantized-projections' kernels run on CUDA")
        import torch
        self.torch = torch

    def test_a_rows_kernel_follows_its_phase(self):
        torch = self.torch
        for options in ({}, {"prompt_gemm": "fixed_tiles"}, {"gemv": "mma"}):
            with self.subTest(options=options):
                plugin = self.assemble(options=options)["projections"]
                weight = torch.randn(256, 512, generator=torch.Generator().manual_seed(3)) * 0.05
                matrix = plugin.load({"weight": weight.cuda()}, "bf16")
                found = self.assertProjectionsRouteByPhase(plugin, matrix, 512, path_calls(matrix), device="cuda")
                self.assertEqual(len(found["decode"]), 1, (options, found["decode"]))
