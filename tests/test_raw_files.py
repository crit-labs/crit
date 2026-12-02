"""checkpoint-storage's RawStore (code/raw_files.py): raw extents behind a small header, written and read with direct
I/O where the OS has it, within a budget that drops the least recently used first."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def raw_store(root, budget):
    path = ROOT / "inference" / "techniques" / "memory" / "checkpoint-storage" / "code" / "raw_files.py"
    spec = importlib.util.spec_from_file_location("checkpoint_storage_raw_files", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RawStore(root, budget)


class RawStoreTests(unittest.TestCase):
    """checkpoint-storage's RawStore: raw extents behind a small header, within a budget, least recently used out."""

    def test_an_extent_reads_back_and_the_budget_drops_the_least_recently_used(self):
        with tempfile.TemporaryDirectory() as root:
            store = raw_store(root, budget=3 * 8192)
            data = bytes(range(256)) * 20                 # 5,120 bytes: one header page and two data pages a file
            self.assertEqual(store.put("a", {"kind": "block", "n": 1}, data), [])
            self.assertEqual(store.put("b", {"kind": "block", "n": 2}, data), [])
            into = bytearray(8192)
            self.assertEqual(store.read("a", into), ({"kind": "block", "n": 1}, len(data)))
            self.assertEqual(bytes(into[:len(data)]), data)
            self.assertEqual(store.put("c", {"n": 3}, data[:100]), ["b"], "b was used longest ago")
            self.assertEqual(sorted(store.names()), ["a", "c"])
            again = raw_store(root, budget=3 * 8192)       # a restart finds the files
            self.assertEqual(sorted(again.names()), ["a", "c"])
            self.assertEqual(again.header("c"), ({"n": 3}, 100))
            with self.assertRaises(ValueError):
                again.put("d", {}, bytes(3 * 8192))        # past the whole budget
            path = Path(root) / "a.raw"
            raw = bytearray(path.read_bytes())
            raw[30] ^= 0xFF                                # the header's text
            path.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                again.header("a")

    def test_an_aligned_buffer_round_trips_through_direct_io_and_a_short_one_buffered(self):
        import mmap
        with tempfile.TemporaryDirectory() as root:
            store = raw_store(root, budget=1 << 20)
            aligned = mmap.mmap(-1, 3 * 4096)             # page-aligned, as the tiers' arena is
            aligned[:5000] = bytes(range(250)) * 20
            store.put("x", {"n": 1}, aligned, 5000)       # 5,000 bytes of a buffer that reaches the aligned length
            into = mmap.mmap(-1, 2 * 4096)
            self.assertEqual(store.read("x", into), ({"n": 1}, 5000))
            self.assertEqual(into[:5000], aligned[:5000])
            self.assertEqual((Path(root) / "x.raw").stat().st_size, 3 * 4096)
            short = bytearray(5000)
            store.read("x", short)                        # a buffer direct I/O cannot take: read buffered
            self.assertEqual(bytes(short), aligned[:5000])
            store.remove("x")
            self.assertEqual(store.names(), [])
            for buffer in (aligned, into):
                buffer.close()


if __name__ == "__main__":
    unittest.main()
