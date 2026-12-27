"""The tensors a plugin makes from the checkpoint and keeps for later starts (crit_plugins.prepared): on the CPU, and on
a CUDA device where there is one."""
import os
import random
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference/core/python"))

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from crit_plugins import disk_cache, prepared
    from crit_plugins.load_reads import LoadReads
    from crit_plugins.prepared import Prepared

KEY = {"stored": [["layers.0.o_proj.weight", "model.safetensors", 1, 2, 3, 4]], "code": "abc"}


class Starts(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        if torch is None:
            self.skipTest("torch is not installed")
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "model.safetensors"
        self.source.write_bytes(random.Random(3).randbytes(4000))
        environment = mock.patch.dict(os.environ, {disk_cache.LEDGER_ENV: str(self.root / "ledger.json"),
                                                   disk_cache.FLOOR_ENV: "0"})
        environment.start()
        self.addCleanup(environment.stop)
        self.addCleanup(disk_cache.flush_touches)

    def start(self, after=None, folder="cache"):
        """One start of the engine: its reader, which follows the order the start `after` took, and its store."""
        from crit_plugins.memory import of
        reads = LoadReads(self.device, of(self.device))
        self.addCleanup(reads.finish)
        if after is not None:
            reads.follow(after.reads.order())
        store = Prepared(folder and self.root / folder, reads)
        self.addCleanup(store.close)
        return SimpleNamespace(reads=reads, store=store)

    def tensors(self):
        random_bytes = torch.randint(0, 256, (64, 48), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
        return {"codes": random_bytes, "scale": torch.tensor(2.5), "columns": random_bytes.float().t(),
                "weight": random_bytes[:8, :16].to(torch.bfloat16), "flags": random_bytes[0, :5] > 99,
                "fp8": random_bytes[:16, :32].float().to(torch.float8_e4m3fn), "none": torch.empty(0, 4),
                "index": torch.arange(3)}

    def assertSame(self, found, tensors):
        self.assertEqual(list(found), list(tensors))
        for name, tensor in tensors.items():
            self.assertEqual((found[name].dtype, found[name].shape), (tensor.dtype, tensor.shape), name)
            self.assertTrue(torch.equal(found[name].cpu().contiguous().reshape(-1).view(torch.uint8),
                                        tensor.cpu().contiguous().reshape(-1).view(torch.uint8)), name)


class PreparedTests(Starts):
    def test_what_a_start_keeps_a_later_one_finds_under_its_key_alone(self):
        first, tensors = self.start(), self.tensors()
        self.assertIsNone(first.store.find("packer", KEY))
        self.assertTrue(first.store.keep("packer", KEY, tensors, {"format": "nvfp4", "declared": None}))
        first.store.wait()
        self.assertEqual(first.store.report(), {"packer": {"kept": 1}})
        later = self.start()
        found, facts = later.store.find("packer", dict(reversed(KEY.items())))   # the same JSON value
        self.assertSame(found, tensors)
        self.assertEqual(facts, {"format": "nvfp4", "declared": None})
        self.assertIsNone(later.store.find("packer", {**KEY, "code": "abd"}))
        self.assertIsNone(later.store.find("encoder", KEY))
        self.assertEqual(later.store.report(), {"packer": {"found": 1}})

    def test_the_file_is_one_that_any_reader_of_safetensors_opens(self):
        try:
            from safetensors import safe_open
        except ImportError:
            self.skipTest("safetensors is not installed")
        start = self.start()
        tensors = {name: tensor for name, tensor in self.tensors().items() if name != "fp8"}   # newer than some
        start.store.keep("packer", KEY, tensors, {"rows": 8})
        start.store.wait()
        with safe_open(str(start.store.path("packer", KEY)), "pt") as file:
            self.assertSame({name: file.get_tensor(name) for name in tensors}, tensors)
            self.assertEqual(file.metadata(), {"crit": '{"facts": {"rows": 8}, "host": []}'})

    def test_a_file_that_does_not_read_whole_is_made_again(self):
        path, tensors = self.start().store.path("packer", KEY), self.tensors()

        def cut():
            path.write_bytes(path.read_bytes()[:-1])

        def other():
            path.write_bytes(b"not a header")

        def bare():   # a safetensors file that no store wrote
            from crit_core.model import safetensors
            path.write_bytes(safetensors.header([("codes", "U8", (2,), 2)]) + b"ab")
        for damage in (cut, other, bare):
            with self.subTest(damage.__name__):
                start = self.start()
                start.store.keep("packer", KEY, tensors)
                start.store.wait()
                damage()
                start = self.start()
                self.assertIsNone(start.store.find("packer", KEY))
                self.assertTrue(start.store.keep("packer", KEY, tensors))
                start.store.wait()
                self.assertSame(self.start().store.find("packer", KEY)[0], tensors)
        start, take, taken = self.start(), LoadReads.take, []

        def failing(reads, *arguments, **options):   # the drive gives the first tensor and not the second
            if taken:
                raise OSError("unreadable")
            taken.append(arguments)
            return take(reads, *arguments, **options)
        with mock.patch.object(LoadReads, "take", failing):
            self.assertIsNone(start.store.find("packer", KEY))
        self.assertEqual(len(start.reads.order()), 1)
        start.store.keep("packer", KEY, tensors)
        self.assertEqual(len(start.reads.order()), len(tensors) - 1)   # each once, and none for the empty one

    def test_the_next_start_reads_the_files_ahead_and_not_what_they_were_made_from(self):
        first, tensors, codes = self.start(), self.tensors(), self.tensors()["codes"]
        first.reads.take(self.source, 0, 100)
        for layer in range(3):
            self.assertIsNone(first.store.find("packer", [KEY, layer]))
            first.reads.take(self.source, 1000 * layer, 500)
            first.reads.take(self.source, 1000 * layer + 500, 500)
            first.store.keep("packer", [KEY, layer], tensors if layer else {"codes": codes}, host=["scale"])
        first.reads.take(self.source, 200, 100)
        first.store.wait()
        order = first.reads.order()
        self.assertEqual([span[:3] for span in order if span[0] == str(self.source)],
                         [(str(self.source), 0, 100), (str(self.source), 200, 100)])
        later = self.start(after=first)
        later.reads.take(self.source, 0, 100)
        for layer in range(3):
            self.assertSame(later.store.find("packer", [KEY, layer])[0], tensors if layer else {"codes": codes})
        later.reads.take(self.source, 200, 100)
        self.assertEqual(later.reads.order(), order)
        with mock.patch.dict(os.environ, {disk_cache.CAP_ENV: "0"}):   # not kept: the next start makes them again
            start = self.start(folder="another")
            start.store.find("packer", KEY)
            start.reads.take(self.source, 0, 500)
            self.assertFalse(start.store.keep("packer", KEY, tensors))
            self.assertEqual([span[:3] for span in start.reads.order()], [(str(self.source), 0, 500)])

    def test_a_tensor_in_host_memory_is_written_once_it_is_whole_and_free_again_after(self):
        start, whole, free = self.start(), threading.Event(), threading.Event()
        store = torch.zeros(1000, dtype=torch.uint8)
        path = start.store.path("packer", KEY)

        def ready():
            self.assertTrue(whole.wait(30))
            store.fill_(7)

        def done():
            self.assertTrue(path.is_file())
            free.set()
        self.assertTrue(start.store.keep("packer", KEY, {"store": store}, ready=ready, done=done))
        self.assertFalse(free.wait(.05))
        whole.set()
        start.store.wait()
        self.assertTrue(free.is_set())
        self.assertTrue(bool((self.start().store.find("packer", KEY)[0]["store"] == 7).all()))

    def test_what_is_not_kept_is_told_why_and_its_memory_is_free(self):
        def never():
            raise RuntimeError("not packed")
        tensors = {"store": torch.ones(100)}
        for name, folder, cap, ready, reason in (
                ("no folder", None, "1", None, "no cache folder"),
                ("no room", "cache", "0", None, "exceeds the plugin cache's 0 GiB cap"),
                ("never whole", "cache", "1", never, "not written: not packed")):
            with self.subTest(name), mock.patch.dict(os.environ, {disk_cache.CAP_ENV: cap}):
                start, done = self.start(folder=folder), []
                self.assertIsNone(start.store.find("packer", KEY))
                kept = start.store.keep("packer", KEY, tensors, ready=ready, done=lambda: done.append(True))
                self.assertEqual(kept, ready is not None)   # it was to be written, and could not be
                start.store.wait()
                self.assertEqual(done, [True])
                (found, files), = start.store.report()["packer"].items()
                self.assertIn(reason, found)
                self.assertEqual(files, 1)
                self.assertIsNone(self.start(folder=folder).store.find("packer", KEY))

    def test_a_file_of_a_plugins_own_layout_is_whole_or_not_there(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, folder, True)
        index = folder / "kept" / "rows.json"
        file = prepared.File(folder / "kept" / "rows.bin", [index])
        ledger = {disk_cache.LEDGER_ENV: str(folder / "ledger.json"), disk_cache.FLOOR_ENV: "0"}
        with mock.patch.dict(os.environ, ledger):

            def whole(rows, about):
                rows.write(b"rows")
                about.write(b"{}")
            self.assertEqual(file.write(4, whole), (True, None))
            self.assertEqual((file.path.read_bytes(), index.read_bytes(), file.held()), (b"rows", b"{}", True))
            index.unlink()
            self.assertFalse(file.held(), "its index is gone")
            fd = file.opened(6)   # in place: what was there stays
            self.addCleanup(os.close, fd)
            self.assertEqual(os.read(fd, 9), b"rows\0\0")

            other = prepared.File(folder / "kept" / "other.bin")

            def ends_early(rows):
                rows.write(b"ro")
                raise OSError("the disk is gone")
            with self.assertRaisesRegex(OSError, "the disk is gone"):
                other.write(4, ends_early)
            self.assertEqual(list((folder / "kept").iterdir()), [file.path])
            with mock.patch.dict(os.environ, {disk_cache.CAP_ENV: "0"}):
                kept, why = other.write(4, ends_early)
            self.assertEqual((kept, disk_cache.CAP_ENV in why), (False, True))
            disk_cache.flush_touches()

    def test_keep_waits_where_too_many_bytes_wait_to_be_written(self):
        start, whole, kept = self.start(), threading.Event(), []
        tensors = {"store": torch.ones(100)}

        def second():
            kept.append(start.store.keep("packer", 2, tensors))
        with mock.patch.object(prepared, "WAITING", 1000):
            start.store.keep("packer", 1, tensors, ready=lambda: self.assertTrue(whole.wait(30)))
            thread = threading.Thread(target=second)
            thread.start()
            thread.join(.05)
            self.assertEqual((thread.is_alive(), kept), (True, []))
            whole.set()
            thread.join(30)
        self.assertEqual(kept, [True])
        with mock.patch.object(prepared, "WAITING", 10):   # one larger than all that may wait goes alone
            self.assertTrue(start.store.keep("packer", 3, tensors))
        start.store.close()
        self.assertEqual(start.store.report(), {"packer": {"kept": 3}})
        self.assertEqual(start.store._waiting, 0)


class DeviceTests(Starts):
    device = "cuda:0"

    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")

    def test_each_tensor_comes_back_where_it_belongs(self):
        first = self.start()
        tensors = {name: tensor if name in ("scale", "codes") else tensor.to(self.device)
                   for name, tensor in self.tensors().items()}
        self.assertIsNone(first.store.find("packer", KEY))
        first.store.keep("packer", KEY, tensors, host=["scale"])   # codes: packed on the host, for the device
        first.store.wait()
        for after in (None, first):
            found, _ = self.start(after=after).store.find("packer", KEY)
            self.assertSame(found, tensors)
            self.assertEqual({name: tensor.device.type for name, tensor in found.items()},
                             {name: "cpu" if name == "scale" else "cuda" for name in tensors})


if __name__ == "__main__":
    unittest.main()
