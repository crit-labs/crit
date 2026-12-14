"""crit_plugins.disk_cache: the machine-wide ledger of files plugins keep, its cap, its free-space floor and its
least-recently-used eviction."""
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_plugins import disk_cache  # noqa: E402

GIB = disk_cache.GIB


class DiskCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.env = patch.dict(os.environ, {disk_cache.LEDGER_ENV: str(self.root / "ledger.json"),
                                           disk_cache.CAP_ENV: "3", disk_cache.FLOOR_ENV: "0"})
        self.env.start()
        self.free = 100 * GIB
        self.usage = patch("shutil.disk_usage", side_effect=lambda _: SimpleNamespace(free=self.free))
        self.usage.start()

    def tearDown(self):
        self.usage.stop()
        self.env.stop()

    def keep(self, name, gib):
        path = self.root / name
        admitted, reason = disk_cache.admit(path, gib * GIB, [str(path) + ".json"])
        if admitted:
            path.write_bytes(b"x")
            Path(str(path) + ".json").write_text("{}")
        return admitted, reason

    def test_the_cap_evicts_the_least_recently_used_file_and_its_index(self):
        self.assertEqual(self.keep("a.bin", 1), (True, None))
        time.sleep(0.01)
        self.assertTrue(self.keep("b.bin", 1)[0])
        time.sleep(0.01)
        disk_cache.touch(self.root / "a.bin")   # a reopened: b is now the oldest
        self.assertTrue(self.keep("c.bin", 2)[0])
        self.assertTrue((self.root / "a.bin").exists())
        self.assertFalse((self.root / "b.bin").exists() or (self.root / "b.bin.json").exists())

    def test_touches_are_entered_at_once_by_the_timer_or_the_ledgers_next_use(self):
        import json
        self.assertTrue(self.keep("a.bin", 1)[0])
        ledger = Path(os.environ[disk_cache.LEDGER_ENV])
        used = json.loads(ledger.read_text())[str((self.root / "a.bin").resolve())]["used"]
        time.sleep(0.01)
        with patch.object(disk_cache, "_Ledger", side_effect=AssertionError("a touch read the ledger")):
            for _ in range(50):
                disk_cache.touch(self.root / "a.bin")
        disk_cache.flush_touches()
        self.assertGreater(json.loads(ledger.read_text())[str((self.root / "a.bin").resolve())]["used"], used)
        self.assertEqual(disk_cache._touched, {})

    def test_the_floor_evicts_and_then_refuses(self):
        os.environ[disk_cache.FLOOR_ENV] = "10"
        self.assertTrue(self.keep("a.bin", 1)[0])
        self.free = 10.5 * GIB   # a 1 GiB file would leave 9.5 GiB: a goes, and the disk still is short
        admitted, reason = self.keep("b.bin", 1)
        self.assertFalse(admitted)
        self.assertIn("floor", reason)
        self.assertFalse((self.root / "a.bin").exists())

    def test_every_cache_lives_under_one_home(self):
        from crit_core import cache_home
        from crit_plugins import native, testing
        home = self.root / "home"
        with patch.dict(os.environ, {"CRIT_CACHE_HOME": str(home)}):
            for name in (disk_cache.LEDGER_ENV, "CRIT_NATIVE_CACHE", "TORCH_EXTENSIONS_DIR", "CRIT_PLUGIN_TEST_CACHE"):
                os.environ.pop(name, None)
            self.assertEqual(disk_cache.ledger_path(), home / "plugin-cache.json")
            self.assertEqual((native.cache_root(), testing.cache_folder()), (home / "native", home / "plugin-tests"))
            self.assertEqual(cache_home("kernels"), home / "kernels")

    def test_the_ledger_this_process_wrote_is_not_read_again_and_files_gone_count_once_room_is_short(self):
        import json
        self.assertTrue(self.keep("a.bin", 1)[0])
        with patch.object(Path, "read_text", side_effect=AssertionError("read again")), \
                patch.object(Path, "is_file", side_effect=AssertionError("swept again")):
            self.assertTrue(self.keep("b.bin", 1)[0])
        ledger = Path(os.environ[disk_cache.LEDGER_ENV])
        self.assertEqual(len(json.loads(ledger.read_text())), 2)
        (self.root / "a.bin").unlink()   # gone behind the ledger's back, and old enough not to be pending
        entries = json.loads(ledger.read_text())
        entries[str((self.root / "a.bin").resolve())]["used"] -= disk_cache.PENDING_S + 1
        disk_cache._known[str(ledger)] = (disk_cache._identity(ledger), entries)
        self.assertTrue(self.keep("c.bin", 2)[0])   # 1 + 1 + 2 is over the cap of 3: a.bin's entry is swept first
        self.assertTrue((self.root / "b.bin").exists())
        self.assertEqual(sorted(Path(key).name for key in json.loads(ledger.read_text())), ["b.bin", "c.bin"])

    def test_a_ledger_another_process_wrote_is_read_again(self):
        import json
        self.assertTrue(self.keep("a.bin", 1)[0])
        ledger = Path(os.environ[disk_cache.LEDGER_ENV])
        other = json.loads(ledger.read_text())
        other[str((self.root / "x.bin").resolve())] = {"bytes": GIB, "used": time.time(), "files": []}
        temporary = ledger.with_suffix(".other")
        temporary.write_text(json.dumps(other))
        os.replace(temporary, ledger)
        self.assertTrue(self.keep("b.bin", 1)[0])
        self.assertEqual(sorted(Path(key).name for key in json.loads(ledger.read_text())), ["a.bin", "b.bin", "x.bin"])

    @unittest.skipUnless(hasattr(os, "posix_fadvise") and os.path.isdir("/proc/self/fd"), "advice the OS takes")
    def test_files_written_leave_the_page_cache_synced_once_nothing_is_queued(self):
        from unittest import mock
        writes = disk_cache.Writes("test-writes", queued=2)
        self.addCleanup(writes.close)
        synced, dropped, real = [], [], os.fdatasync
        from crit_plugins import files

        def name(fd):
            return Path(os.readlink(f"/proc/self/fd/{fd}")).name
        with mock.patch.object(disk_cache.os, "fdatasync", side_effect=lambda fd: (synced.append(name(fd)), real(fd))), \
                mock.patch.object(files, "uncache", side_effect=lambda fd, *a: dropped.append(name(fd))):
            for name_ in ("a.bin", "b.bin"):
                self.assertTrue(disk_cache.admit(self.root / name_, 10)[0])
                writes.put(self.root / name_, lambda temporary: temporary.write_text("kept"))
            writes.close()
        self.assertEqual(sorted(synced), ["a.bin", "b.bin"], "synced first: dirty pages would stay")
        self.assertEqual(sorted(set(dropped)), ["a.bin", "b.bin"])
        self.assertGreaterEqual(len(dropped), 4, "write-back started as each was written, dropped once idle")

    def test_writes_replace_their_file_whole_in_turn_and_a_failed_one_is_forgotten(self):
        import threading
        writes = disk_cache.Writes("test-writes", queued=1)
        self.addCleanup(writes.close)
        order, failures, gate = [], [], threading.Event()
        for name in ("a.bin", "b.bin", "c.bin"):
            self.assertTrue(disk_cache.admit(self.root / name, 10)[0])

        def write(text, wait=False):
            def run(temporary):
                if wait:
                    gate.wait(10)
                self.assertFalse((self.root / temporary.with_suffix(".bin").name).exists(), "the file appears whole")
                if text is None:
                    temporary.write_text("half")
                    raise OSError("the disk is full")
                temporary.write_text(text)
                order.append(text)
            return run
        writes.put(self.root / "a.bin", write("a", wait=True))
        done = threading.Event()
        putting = threading.Thread(target=lambda: (writes.put(self.root / "b.bin", write(None),
                                                              done=done.set, failed=failures.append),
                                                   writes.put(self.root / "c.bin", write("c"))))
        putting.start()
        putting.join(0.2)
        self.assertTrue(putting.is_alive(), "put() waits while `queued` writes are pending")
        gate.set()
        putting.join(10)
        writes.wait()
        self.assertEqual(order, ["a", "c"])
        self.assertTrue(done.is_set())
        self.assertEqual([str(error) for error in failures], ["the disk is full"])
        self.assertEqual(sorted(path.name for path in self.root.iterdir() if path.suffix in (".bin", ".tmp")),
                         ["a.bin", "c.bin"])
        import json
        ledger = json.loads(Path(os.environ[disk_cache.LEDGER_ENV]).read_text())
        self.assertEqual(sorted(Path(key).name for key in ledger), ["a.bin", "c.bin"])
        writes.close()
        self.assertNotIn(writes, disk_cache._writes)

    def test_a_file_over_the_cap_is_refused_without_evicting(self):
        self.assertTrue(self.keep("a.bin", 1)[0])
        self.assertFalse(self.keep("big.bin", 4)[0])
        self.assertTrue((self.root / "a.bin").exists())


if __name__ == "__main__":
    unittest.main()
