"""torch-norms' device form against its FP64 host form: every method within FP32 rounding, each row's bits the same
whatever rows share the call, strided views as their copies, out= and in-place rope, and on CUDA a captured graph
replaying to the eager bits; on CUDA and on the CPU."""
import importlib

from crit_plugins.assemble import load_module
from crit_plugins.testing import PluginTestCase


def conformance(test):
    """fused-norms' code/conformance.py, imported through the plugin's sources (its subpackage .norms)."""
    module = load_module(test.registry()[test.plugin_id()])
    return importlib.import_module(module.__name__.rsplit(".", 1)[0] + ".norms.conformance")


class TorchNormsDeviceTests(PluginTestCase):
    def setUp(self):
        self.device()   # skips without torch
        self.norms = self.assemble()["norms"]
        self.conformance = conformance(self)

    def devices(self):
        return ["cpu"] + (["cuda"] if self.device() == "cuda" else [])

    def test_every_method_follows_the_host_form(self):
        for device in self.devices():
            with self.subTest(device=device):
                self.conformance.against_rows(self, self.norms, device)

    def test_a_row_has_its_bits_alone_and_beside_others(self):
        for device in self.devices():
            with self.subTest(device=device):
                self.conformance.rows_alone(self, self.norms, device)
                self.conformance.odd_layouts(self, self.norms, device)

    def test_views_outputs_and_dtypes(self):
        for device in self.devices():
            with self.subTest(device=device):
                self.conformance.strided(self, self.norms, device)
                self.conformance.outputs(self, self.norms, device)

    def test_prompt_chunks_in_padded_buckets_keep_the_real_rows_bits(self):
        for device in self.devices():
            with self.subTest(device=device):
                self.conformance.prompt_chunks(self, self.norms, device)

    def test_the_fused_forms_give_the_separate_calls_bits(self):
        for device in self.devices():
            with self.subTest(device=device):
                self.conformance.fused_forms(self, self.norms, device)

    def test_it_states_exact_prompt_rows_and_a_prompt_row_has_the_decoded_rows_bits(self):
        # exactness() states strict's levels: every row of a prompt call has the bits of that row computed alone, as
        # a decode row is (one row a call), whatever its place in the chunk
        self.assertEqual(self.norms.exactness(), {"decode": "row-exact", "prompt": "exact"})
        import torch
        n, width, heads, dim = 37, 384, 4, 64
        g = torch.Generator().manual_seed(7)

        def normal(*shape, dtype=torch.bfloat16):
            return torch.randn(*shape, generator=g).to(dtype)
        x, z, r, w = normal(n, width), normal(n, width), normal(n, width, dtype=torch.float32), normal(width) + 1
        q, positions = normal(n, heads, dim), torch.arange(100, 100 + n)
        freqs = 1e4 ** (-torch.arange(0, dim, 2).float() / dim)
        streams, bias, rate = normal(n, 3, width), normal(width, dtype=torch.float32), normal(width).float().abs()
        calls = {
            "rms_norm": lambda i: self.norms.rms_norm(x[i], w, 1e-6),
            "rms_norm residual": lambda i: torch.cat(self.norms.rms_norm(x[i], w, 1e-6, residual=r[i].clone(),
                                                                         out_dtype=torch.float32), -1),
            "gated_rms_norm": lambda i: self.norms.gated_rms_norm(x[i], z[i], w, 1e-6),
            "rms_norm_rope": lambda i: self.norms.rms_norm_rope(q[i], None, 1e-6, positions[i], freqs),
            "silu_mul": lambda i: self.norms.silu_mul(x[i], z[i]),
            "gelu_mul": lambda i: self.norms.gelu_mul(x[i], z[i], approximate="tanh"),
            "l2_norm": lambda i: self.norms.l2_norm(x[i]),
            "stream_sum": lambda i: self.norms.stream_sum(streams[i], z[i, None].expand(-1, 3, -1).contiguous(),
                                                          "sigmoid"),
            "softplus_decay": lambda i: self.norms.softplus_decay(x[i].float(), bias, rate),
        }
        for name, call in calls.items():
            prompt = call(slice(0, n))
            for row in range(n):
                self.assertTrue(torch.equal(prompt[row:row + 1], call(slice(row, row + 1))), f"{name} row {row}")

    def test_a_captured_graph_replays_the_eager_bits(self):
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        self.conformance.captured(self, self.norms)
