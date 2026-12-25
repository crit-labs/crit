"""A captured graph's copies and fills as launches (crit_plugins.graphs.new_graph, graph_copies.cu): a replay writes the
bytes the captured nodes wrote, for every size and alignment, chains that depend on one another and copies that follow
one another; host copies land in host memory; what a kernel cannot copy stays a node; and the switch leaves a graph as
it was captured."""
import ctypes
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))

try:
    import torch
except ImportError:
    torch = None

CUDA = torch is not None and torch.cuda.is_available() and not getattr(torch.version, "hip", None)


def built():
    """Whether the pass's extension builds here (a CUDA toolkit and compiler for this device)."""
    from crit_plugins.extensions import core_extension
    return core_extension("crit_graph_passes") is not None


def memset(tensor, value, nbytes):
    """The driver's memset on the current stream, as a kernel's own launch code calls it (torch fills by a kernel)."""
    driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    code = driver.cuMemsetD8Async(ctypes.c_uint64(tensor.data_ptr()), ctypes.c_ubyte(value), ctypes.c_size_t(nbytes),
                                  ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if code:
        raise RuntimeError(f"cuMemsetD8Async: {code}")


@unittest.skipUnless(CUDA, "Core's extensions need a CUDA device")
class ExtensionTests(unittest.TestCase):
    def test_core_s_extensions_build_where_the_cuda_toolkit_is(self):
        """An engine runs without an extension that does not build, so a source of Core's own that no longer compiles
        would only cost speed, in silence."""
        from torch.utils.cpp_extension import CUDA_HOME
        if not CUDA_HOME or int(torch.version.cuda.split(".")[0]) < 13:
            self.skipTest("needs the CUDA 13 toolkit")
        from crit_plugins import extensions, native
        for name in extensions.CORE_EXTENSIONS:
            with self.subTest(name):
                self.assertIsNotNone(extensions.core_extension(name), native.built().get(name))


@unittest.skipUnless(CUDA, "captured graphs need a CUDA device")
class GraphCopiesTests(unittest.TestCase):
    def setUp(self):
        if not built():
            self.skipTest("the pass's extension does not build here")

    def captured(self, run, env=None):
        """(graph, what the pass did) of run() captured; a hook beside the pass's own reads the counts."""
        from crit_plugins import extensions, graphs
        found = []
        module = extensions.core_extension("crit_graph_passes")

        class Counting:
            @staticmethod
            def launches(raw):
                found.append(module.launches(raw))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with mock.patch.dict(os.environ, env or {}), mock.patch.dict(extensions._BUILT, {"crit_graph_passes": Counting}):
            graph = graphs.new_graph()
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        return graph, found[0] if found else None

    def test_every_size_and_alignment(self):
        source = torch.randint(0, 256, (3 << 20,), dtype=torch.uint8, device="cuda")
        cases = [(n, a, b) for n in (1, 3, 4, 15, 16, 17, 4095, 4096, 1 << 20, (2 << 20) + 5)
                 for a, b in ((0, 0), (4, 8), (8, 4), (1, 0), (3, 7))]
        out = [torch.zeros(n + 32, dtype=torch.uint8, device="cuda") for n, _, _ in cases]
        graph, did = self.captured(lambda: [o[b:b + n].copy_(source[a:a + n]) for o, (n, a, b) in zip(out, cases)])
        self.assertEqual((did["copies"], did["fills"], did["kept"]), (len(cases), 0, 0))
        self.assertLess(did["launches"], len(cases), "copies that follow one another share launches")
        for _ in range(2):
            source.random_(0, 256)
            graph.replay()
            for o, (n, a, b) in zip(out, cases):
                self.assertTrue(torch.equal(o[b:b + n], source[a:a + n]), f"{n} bytes, from +{a} to +{b}")
                self.assertEqual(int(o[:b].sum()) + int(o[b + n:].sum()), 0, f"{n} bytes, from +{a} to +{b}: outside")

    def test_fills_write_their_bytes(self):
        cases = [(1, 0), (5, 1), (16, 0), (4099, 4), (1 << 20, 0)]
        out = [torch.full((n + 16,), 7, dtype=torch.uint8, device="cuda") for n, _ in cases]
        graph, did = self.captured(lambda: [memset(o[a:], 0xA5, n) for o, (n, a) in zip(out, cases)])
        self.assertEqual((did["copies"], did["fills"], did["kept"]), (0, len(cases), 0))
        graph.replay()
        for o, (n, a) in zip(out, cases):
            self.assertTrue(bool((o[a:a + n] == 0xA5).all()) and bool((o[:a] == 7).all()) and bool((o[a + n:] == 7).all()))

    def test_a_chain_keeps_its_order(self):
        a, b, c = (torch.zeros(1000, dtype=torch.int64, device="cuda") for _ in range(3))
        total = torch.zeros(1000, dtype=torch.int64, device="cuda")

        def run():
            a.add_(1)          # a kernel before the copies
            b.copy_(a)         # each copy reads what the one before it wrote
            c.copy_(b)
            a.copy_(c)
            a.mul_(2)          # and one after them
            total.copy_(a)
        graph, did = self.captured(run)
        self.assertEqual((did["copies"], did["launches"], did["kept"]), (4, 4, 0))
        expected = 0
        for _ in range(20):
            graph.replay()
            expected = (expected + 1) * 2
            self.assertTrue(bool((total == expected).all()))

    def test_host_copies_land_in_host_memory(self):
        values = torch.arange(50, dtype=torch.int64, device="cuda")
        host = [torch.zeros(n, dtype=torch.int64, pin_memory=True) for n in (1, 9, 50)]
        large = torch.zeros(1 << 18, dtype=torch.int64, device="cuda")
        landed = torch.zeros(1 << 18, dtype=torch.int64, pin_memory=True)

        def run():
            values.add_(1)
            for h in host:
                h.copy_(values[:len(h)], non_blocking=True)
            landed.copy_(large, non_blocking=True)
        graph, did = self.captured(run)
        self.assertEqual((did["copies"], did["launches"], did["kept"]), (3, 1, 1), "2 MiB to the host stays a copy node")
        for step in range(1, 4):
            large.fill_(step)
            graph.replay()
            torch.cuda.synchronize()
            for h in host:
                self.assertEqual(h.tolist(), [i + step for i in range(len(h))])
            self.assertTrue(bool((landed == step).all()))

    def test_the_switch_leaves_a_graph_as_captured(self):
        a, b = torch.ones(8, device="cuda"), torch.zeros(8, device="cuda")
        graph, did = self.captured(lambda: b.copy_(a), {"CRIT_GRAPH_COPIES": "0"})
        self.assertIsNone(did)
        graph.replay()
        self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
