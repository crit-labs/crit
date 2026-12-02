"""The reader a pool's window rows take (DeviceAttention._flash_of), on the CPU with a stand-in kernel: nvfp4 pools read
through the CUDA tile wherever the kernel says its tile takes them (cuda_prompt), as every other page kind, and never
through the Triton flash structures (they read byte-wide codes): reader flash takes the split reader for them."""
from types import SimpleNamespace

from crit_plugins.assemble import load_module
from crit_plugins.testing import PluginTestCase


class Kernels:
    """The kernel's cuda_prompt and DecodeBuffer as stand-ins: the tile takes 64-, 128- and 256-wide heads of one
    width."""

    class DecodeBuffer:
        def __init__(self, nbytes, take=None):
            self.nbytes, self.take = nbytes, take

    def __init__(self):
        self.asked = []

    def cuda_prompt(self, head_dim, value_dim, dtype, kind, device):
        self.asked.append(kind)
        return head_dim == value_dim and head_dim in (64, 128, 256)


class ReaderChoiceTests(PluginTestCase):
    def reader(self, flash, dtype, head_dim=128):
        torch = __import__("torch")
        module = load_module(self.registry()["attention-state"]).device_attention
        attention = object.__new__(module.DeviceAttention)
        attention.flash, attention.kernels, attention._readers = flash, Kernels(), {}
        pool = SimpleNamespace(dtype=dtype, head_dim=head_dim, value_dim=head_dim)
        q = SimpleNamespace(is_cuda=True, device="cuda:0", dtype=torch.bfloat16)
        return attention._flash_of(pool, q), attention.kernels.asked

    def test_an_nvfp4_pool_reads_through_the_cuda_tile_as_the_other_kinds(self):
        for dtype in ("bf16", "fp8:row", "int8", "nvfp4"):
            with self.subTest(dtype=dtype):
                self.assertEqual(self.reader("auto", dtype), ("cuda", [dtype]))
                self.assertEqual(self.reader("cuda", dtype)[0], "cuda")
                self.assertIs(self.reader("auto", dtype, head_dim=96)[0], False)   # a width the tile does not take
                self.assertIs(self.reader(False, dtype)[0], False)   # reader split

    def test_reader_flash_takes_the_split_reader_for_nvfp4(self):
        self.assertIs(self.reader(True, "nvfp4")[0], False)
        self.assertIs(self.reader(True, "fp8:row")[0], True)

    def test_an_nvfp4_pools_cuda_prompt_chunks_decode_into_the_planned_scratch(self):
        # The kernel's decode_nvfp4 into the engine's scratch, at most the planned partials' bytes (longer ranges in
        # segments); other kinds and readers, or an attention without the planned scratch, take none.
        module = load_module(self.registry()["attention-state"]).device_attention
        attention = object.__new__(module.DeviceAttention)
        taken = []
        attention.kernels, attention._decode_buffer = Kernels(), None
        attention.partial_bytes = 64 << 20
        attention.scratch = SimpleNamespace(take=lambda *sizes: taken.append(sizes) or sizes)
        nvfp4 = SimpleNamespace(dtype="nvfp4", device="cuda:0")
        found = attention._decoded(nvfp4, "cuda")["decoded"]
        self.assertEqual(found.nbytes, 64 << 20)
        self.assertEqual(found.take(10, 20), (10, 20))   # from the scratch
        self.assertEqual(taken, [(10, 20)])
        self.assertIs(attention._decoded(nvfp4, "cuda")["decoded"], found)   # kept
        self.assertEqual(attention._decoded(SimpleNamespace(dtype="fp8:row", device="cuda:0"), "cuda"), {})
        self.assertEqual(attention._decoded(nvfp4, False), {})
        attention._decode_buffer, attention.partial_bytes = None, 0
        self.assertEqual(attention._decoded(nvfp4, "cuda"), {})   # no planned scratch: the nvfp4 form
