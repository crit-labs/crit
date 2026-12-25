"""What a load takes from files, read ahead of it (crit_plugins.load_reads), with small slots: on the CPU, and on a CUDA
device where there is one."""
import errno
import gc
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference/core/python"))

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from crit_plugins import load_reads
    from crit_plugins.host.files import FileReads
    from crit_plugins.load_reads import LoadReads

KB = 1024


class Files(unittest.TestCase):
    """Files of random bytes and small slots to read them through."""

    def setUp(self):
        if torch is None:
            self.skipTest("torch is not installed")
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root, self.data = Path(folder.name), {}
        rng = random.Random(7)
        for name, size in (("a", 700 * KB + 123), ("b", 90 * KB), ("c", 5)):
            path = str(self.root / name)
            self.data[path] = rng.randbytes(size)
            Path(path).write_bytes(self.data[path])
        for name, value in (("SLOT", 64 * KB), ("PIECE", 16 * KB), ("GAP", 4 * KB), ("HOST_AHEAD", 256 * KB),
                            ("ROOM", 0)):
            patch = mock.patch.object(load_reads, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def reader(self, *arguments):
        reads = LoadReads(*arguments)
        self.addCleanup(reads.finish)
        return reads

    def spans(self, count, seed, largest=20 * KB):
        """Random spans of the files, some of them longer than a slot, some asked twice."""
        rng, found = random.Random(seed), []
        for _ in range(count):
            path = rng.choice(sorted(self.data))
            size = rng.randint(1, min(len(self.data[path]), 200 * KB if rng.random() < .05 else largest))
            offset = rng.randint(0, len(self.data[path]) - size)
            found.append((path, offset, size))
            if rng.random() < .1:
                found.append(rng.choice(found))
        return found

    def assertTakes(self, reads, spans, device="cpu"):
        for path, offset, size, *host in spans:
            taken = reads.take(path, offset, size, *host)
            self.assertEqual((taken.dtype, taken.device.type), (torch.uint8, "cpu" if host and host[0] else device))
            self.assertEqual(taken.cpu().numpy().tobytes(), self.data[path][offset:offset + size])

    def no_collection(self):
        """Python's collector rests until the test ends: what only it would free stays."""
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)

    def alive(self, size):
        return [found for found in gc.get_objects() if type(found) is torch.Tensor and found.numel() == size]

    def wait(self, true, seconds=10):
        end = time.monotonic() + seconds
        while not true():
            self.assertLess(time.monotonic(), end, "waited too long")
            time.sleep(.001)


class LoadReadsTests(Files):
    def test_what_a_load_takes_is_the_files_bytes_and_its_order_brings_the_next_loads_ahead(self):
        spans = self.spans(200, 1)
        first = self.reader()
        self.assertTakes(first, spans)
        order = first.order()
        self.assertEqual(order, [(*span, True) for span in spans])   # on the CPU every take is the host's
        self.assertEqual(first.counts["ahead"], 0)
        second = self.reader()
        second.follow(order)
        self.wait(lambda: second._idle)   # the reading goes as far as the window, then with the load
        self.assertTakes(second, spans)
        self.assertEqual((second.order(), second.counts["taken"]), (order, len(spans)))
        self.assertGreater(second.counts["ahead"], 0)
        self.assertEqual(second.counts["bytes"], sum(size for _, _, size in spans))
        self.assertEqual(second._held, {False: 0, True: 0})

    def test_a_span_longer_than_a_slot_or_than_what_may_wait_comes_whole(self):
        path = str(self.root / "a")
        for size in (64 * KB, 64 * KB + 1, 300 * KB, len(self.data[path])):
            for ahead in (False, True):
                with self.subTest(size=size, ahead=ahead):
                    reads = self.reader()
                    if ahead:
                        reads.follow([(path, 0, size, True)])
                    self.assertTakes(reads, [(path, 0, size)])

    def test_an_order_that_no_longer_holds_costs_time_and_nothing_else(self):
        spans, other = self.spans(120, 2), self.spans(60, 3)
        rng = random.Random(4)
        for name, taken in (("shuffled", rng.sample(spans, len(spans))), ("half of it", spans[::2]),
                            ("backwards", spans[::-1]), ("others among them", rng.sample(spans + other, 180)),
                            ("none of it", other)):
            with self.subTest(name):
                reads = self.reader()
                reads.follow([(*span, True) for span in spans])
                self.assertTakes(reads, taken)
                self.assertEqual(reads.order(), [(*span, True) for span in taken])
                reads.finish()
                self.assertEqual(reads._held, {False: 0, True: 0})

    def test_what_waits_for_the_load_stays_within_its_bound(self):
        most, bring = [0], LoadReads._bring

        def bringing(reads, *arguments):
            most[0] = max(most[0], reads._held[True])
            return bring(reads, *arguments)
        spans = self.spans(200, 5)
        with mock.patch.object(LoadReads, "_bring", bringing):
            reads = self.reader()
            reads.follow([(*span, True) for span in spans])
            self.wait(lambda: reads._idle)
            self.assertTakes(reads, spans)
        self.assertGreater(most[0], 64 * KB)
        self.assertLessEqual(most[0], 256 * KB + 200 * KB)   # one long span may wait alone

    def test_an_earlier_loads_order_is_followed_and_an_expected_one_only_without_it(self):
        spans = self.spans(20, 6)
        reads = self.reader()
        reads.expect(spans)
        self.assertEqual(len(reads._plan), len(spans))
        self.assertTakes(reads, spans)
        reads = self.reader()
        reads.follow([])   # an engine's first start has none
        reads.expect(spans)
        self.assertEqual(len(reads._plan), len(spans))
        reads = self.reader()
        reads.follow([(*spans[0], True)])
        reads.expect(spans)
        self.assertEqual(len(reads._plan), 1)
        self.assertTakes(reads, spans)

    def test_a_file_a_load_makes_takes_the_place_of_what_it_was_made_from(self):
        path, made, other = (str(self.root / name) for name in ("a", "b", "c"))
        reads = self.reader()
        self.assertTakes(reads, [(path, 0, 10)])
        mark = reads.mark()
        self.assertTakes(reads, [(path, 100, 50), (path, 300, 50)])
        reads.replace(mark, [(made, 0, 64, False), (made, 64, 0, False), (made, 64, 8, True)])
        self.assertTakes(reads, [(path, 10, 10)])
        order = [(path, 0, 10, True), (made, 0, 64, True), (made, 64, 8, True), (path, 10, 10, True)]
        self.assertEqual(reads.order(), order)
        self.assertTakes(reads, [(path, 20, 10)] if reads.mark() else [])   # a mark alone changes nothing
        order.append((path, 20, 10, True))
        self.assertEqual(reads.order(), order)
        first, second = reads.mark(), reads.mark()   # two files begun, then both made: each in the order they are made
        self.assertTakes(reads, [(path, 400, 50), (path, 500, 50)])
        reads.replace(first, [(made, 0, 9, True)])
        reads.replace(second, [(other, 0, 5, True)])
        order += [(made, 0, 9, True), (other, 0, 5, True)]
        self.assertEqual(reads.order(), order)
        reads.finish()   # what comes after it is not read ahead
        self.assertIsNone(reads.mark())
        self.assertTakes(reads, [(path, 30, 10)])
        reads.replace(None, [(other, 0, 5, True)])
        self.assertEqual(reads.order(), order)

    def test_a_file_that_cannot_be_read_fails_its_own_takes_alone(self):
        good, gone, cut = str(self.root / "a"), str(self.root / "gone"), str(self.root / "b")
        order = [(good, 0, 5000, True), (gone, 0, 100, True), (cut, 80 * KB, 20 * KB, True), (good, 9000, 70, True)]
        for ahead in (True, False):
            with self.subTest(ahead=ahead):
                reads = self.reader()
                if ahead:
                    reads.follow(order)
                    self.wait(lambda: reads._idle)
                for path, offset, size, _ in order:
                    if path == good:
                        self.assertTakes(reads, [(path, offset, size)])
                    else:
                        with self.assertRaises(OSError):
                            reads.take(path, offset, size)
                self.assertTakes(reads, [(cut, 0, 90 * KB)])   # the file's own bytes still come

    def test_files_that_are_gone_hold_no_memory_and_the_rest_of_the_order_is_read_ahead(self):
        good, gone = str(self.root / "a"), str(self.root / "gone")
        order = [(gone, at, 30_011, True) for at in range(40)]   # several times what may wait
        order[20:20] = [(good, at * 7000, 7000, True) for at in range(10)]
        reads = self.reader()
        self.no_collection()
        reads.follow(order)
        self.wait(lambda: reads._idle)
        self.assertEqual((reads._held[True], len(self.alive(30_011))), (70_000, 0))
        self.assertTakes(reads, order[20:30])
        self.assertEqual(reads.counts["ahead"], 10)

    def test_a_take_that_fails_leaves_nothing_of_the_load_behind(self):
        gone = (str(self.root / "gone"), 0, 5000)

        def load(reads):
            mine = torch.empty(31_013, dtype=torch.uint8)
            return reads.take(*gone), mine
        for ahead in (True, False):
            with self.subTest(ahead=ahead):
                reads = self.reader()
                self.no_collection()
                if ahead:
                    reads.follow([gone])
                    self.wait(lambda: reads._idle)
                try:   # assertRaises would clear the frames itself
                    load(reads)
                except OSError as error:
                    self.assertEqual(error.errno, errno.ENOENT)
                else:
                    self.fail("the file is not there")
                self.assertFalse(self.alive(31_013))

    def test_finish_ends_the_reading_and_a_later_take_reads_by_itself(self):
        spans = self.spans(50, 8)
        reads = self.reader()
        reads.follow([(*span, True) for span in spans])
        self.assertTakes(reads, spans[:10])
        reads.finish()
        self.assertEqual((reads._held, len(reads._made)), ({False: 0, True: 0}, 0))
        self.assertFalse([thread for thread in threading.enumerate() if thread.name == "crit-load-reads"])
        self.assertTakes(reads, spans[10:20])
        with self.assertRaises(OSError):
            reads.take(str(self.root / "gone"), 0, 4)
        # What is taken after the end is no part of the order: the next load would read it ahead for nothing.
        self.assertEqual(len(reads.order()), 10)
        reads.finish()

    def test_a_take_that_waits_when_the_reading_ends_reads_by_itself(self):
        path, began, go = str(self.root / "a"), threading.Event(), threading.Event()
        read = FileReads.read

        def slow(files, requests):
            if threading.current_thread().name == "crit-load-reads":
                began.set()
                go.wait(10)
            return read(files, requests)
        with mock.patch.object(FileReads, "read", slow):
            reads, found = self.reader(), []
            taker = threading.Thread(target=lambda: found.append(reads.take(path, 5, 1000)))
            taker.start()
            self.assertTrue(began.wait(10))
            ending = threading.Thread(target=reads.finish)
            ending.start()
            taker.join(10)
            go.set()
            ending.join(10)
        self.assertEqual(found[0].numpy().tobytes(), self.data[path][5:1005])
        self.assertFalse(ending.is_alive())

    def test_a_reader_that_breaks_says_so_to_the_load(self):
        with mock.patch.object(FileReads, "read", side_effect=ZeroDivisionError("a bug")):
            reads = self.reader()
            reads.follow([(str(self.root / "a"), 0, 10, True)])
            with self.assertRaisesRegex(RuntimeError, "reader ended") as caught:
                reads.take(str(self.root / "a"), 0, 10)
            self.assertIsInstance(caught.exception.__cause__, ZeroDivisionError)

    def test_a_reader_that_breaks_leaves_nothing_of_the_load_behind(self):
        path = str(self.root / "a")

        def bug(files, requests):
            raise ZeroDivisionError("a bug")
        with mock.patch.object(FileReads, "read", bug):
            reads = self.reader()
            self.no_collection()
            reads.follow([(path, at * 40_000, 31_013, True) for at in range(4)])
            self.wait(lambda: reads._failure)
            for at in (0, 2):
                try:   # assertRaises would clear the frames itself
                    reads.take(path, at * 40_000, 31_013)
                except RuntimeError as error:
                    self.assertIn("in bug", "".join(error.__cause__.__notes__))   # where the reader broke
                else:
                    self.fail("the reader broke")
            reads.finish()
        self.assertEqual((reads._held, len(reads._made), self.alive(31_013)), ({False: 0, True: 0}, 0, []))

    def test_a_load_that_takes_little_locks_little(self):
        with mock.patch.object(load_reads, "SLOT", 128 << 20), \
             mock.patch.object(load_reads, "_Slot", side_effect=load_reads._Slot) as slot:
            reads, (path, *_) = self.reader(), sorted(self.data)
            self.assertTakes(reads, [(path, 0, 300 * KB)])
            self.assertTakes(reads, [(path, 5, 100 * KB)])   # the same slot again
            reads.finish()
        self.assertEqual([call.args for call in slot.call_args_list], [(300 * KB, False)])

    def test_a_load_that_takes_nothing_starts_nothing(self):
        reads = self.reader()
        reads.follow([])
        reads.expect([])
        self.assertEqual(reads.take(str(self.root / "a"), 0, 0).shape, (0,))
        self.assertIsNone(reads._thread)
        reads.finish()

    def test_takes_from_several_threads_at_once_each_get_their_own(self):
        spans, failures = self.spans(160, 9), []
        reads = self.reader()
        reads.follow([(*span, True) for span in spans])

        def take(mine):
            try:
                self.assertTakes(reads, mine)
            except BaseException as error:  # noqa: BLE001 - raised on the test's thread
                failures.append(error)
        threads = [threading.Thread(target=take, args=(spans[at::4],)) for at in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertFalse(failures or any(thread.is_alive() for thread in threads), failures)
        self.assertEqual(sorted(reads.order()), sorted((*span, True) for span in spans))


class DeviceTests(Files):
    """On a CUDA device: the takes land on it, behind the copies, whatever stream asks; and its memory comes back."""

    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available():
            self.skipTest("no CUDA device")
        from crit_plugins.memory import of
        self.memory = of("cuda:0")
        torch.cuda.empty_cache()   # memory given back is then what the next tensors are made of
        self.factor = torch.ones((8192, 8192), device="cuda:0")
        self.product = torch.empty_like(self.factor)

    def keep_busy(self, stream, times=6):
        """Queue work on the stream that takes the device far longer than the test's calls take the host."""
        with torch.cuda.stream(stream):
            for _ in range(times):
                torch.mm(self.factor, self.factor, out=self.product)

    def apart(self, stream):
        """Whether the default stream's work does not lie behind this one's (two may share a queue of the device)."""
        self.keep_busy(stream, 3)
        last = stream.record_event()
        torch.zeros(1, device="cuda:0")
        torch.cuda.current_stream().record_event().synchronize()
        found = not last.query()
        torch.cuda.synchronize()
        return found

    def stream_apart(self):
        for _ in range(16):
            stream = torch.cuda.Stream()
            if self.apart(stream):
                return stream
        self.skipTest("every stream shares its queue with the default one")

    def reader_apart(self):
        """A reader whose own stream lies apart from the default one, which is its load's."""
        for _ in range(16):
            reads = self.started(self.reader("cuda:0", self.memory))
            if self.apart(reads._stream):
                return reads
            reads.finish()
        self.skipTest("every stream shares its queue with the default one")

    def started(self, reads):
        """The reader with its first slot made, a whole one: the driver waits for the device where a slot goes, and a
        wait that is missing would not show."""
        reads.take(str(self.root / "a"), 0, load_reads.SLOT)
        return reads

    def late_copies(self, reads):
        """Let every copy the reader queues lie behind work of its stream, until the test ends."""
        read = FileReads.read

        def reading(files, requests):
            if threading.current_thread().name == "crit-load-reads":
                self.keep_busy(reads._stream, 1)
            return read(files, requests)
        patch = mock.patch.object(FileReads, "read", reading)
        patch.start()
        self.addCleanup(patch.stop)

    def orders(self, count, seed):
        rng = random.Random(seed)
        return [(*span, rng.random() < .2) for span in self.spans(count, seed)]

    def test_what_a_load_takes_lands_on_the_device_or_the_host_as_asked(self):
        order = self.orders(300, 11)
        for followed in ([], order, order[::-1], order[::3]):
            with self.subTest(followed=len(followed)):
                reads = self.reader("cuda:0", self.memory)
                reads.follow(followed)
                self.assertTakes(reads, order, "cuda")
                self.assertEqual(reads.order(), order)
                reads.finish()

    # Nothing here waits on the host, so a wait that is missing between two streams shows as wrong bytes below: each
    # test keeps the stream that must be waited for busy, and has the other one read or write the same memory at once.
    def bytes_of(self, tensor):
        torch.cuda.synchronize()
        return tensor.cpu().numpy().tobytes()

    def test_what_a_take_gives_is_read_behind_its_copy_and_a_slot_filled_again_behind_its_own(self):
        path, size = str(self.root / "a"), 100 * KB
        order = [(path, at * KB, size, False) for at in range(0, 600, 20)]   # many times SLOTS slots
        for ahead in (True, False):
            with self.subTest(ahead=ahead):
                reads = self.reader("cuda:0", self.memory)
                self.late_copies(reads)
                reads.follow(order if ahead else [])
                found = [reads.take(*span).clone() for span in order]
                for (_, offset, _, _), taken in zip(order, found):
                    self.assertEqual(self.bytes_of(taken), self.data[path][offset:offset + size])

    def test_a_span_lands_in_memory_the_load_just_left_behind_the_loads_last_use_of_it(self):
        path, size = str(self.root / "a"), 600 * KB
        reads = self.reader_apart()
        left = torch.full((size,), 7, dtype=torch.uint8, device="cuda:0")
        place = left.data_ptr()
        torch.cuda.synchronize()
        self.keep_busy(torch.cuda.current_stream())
        copy = left.clone()
        del left
        taken = reads.take(path, 0, size)
        self.assertEqual(taken.data_ptr(), place, "the test means the same memory")
        self.assertEqual(self.bytes_of(copy), bytes([7]) * size)
        self.assertEqual(self.bytes_of(taken), self.data[path][:size])

    def test_memory_a_take_gave_is_used_again_behind_the_stream_that_took_it(self):
        path, size = str(self.root / "a"), 600 * KB
        stream, default = self.stream_apart(), torch.cuda.current_stream()
        for loads in (default, stream):   # the load on its usual stream with a take on another; all of it on another
            with self.subTest(loads=loads):
                torch.cuda.empty_cache()
                reads = self.reader("cuda:0", self.memory)
                with torch.cuda.stream(loads):
                    self.started(reads)
                self.keep_busy(stream)
                with torch.cuda.stream(stream):
                    taken = reads.take(path, 0, size)
                    copy = taken.clone()
                    del taken
                others = [torch.full((size,), 9, dtype=torch.uint8, device="cuda:0") for _ in range(4)]
                self.assertEqual(self.bytes_of(copy), self.data[path][:size])
                self.assertEqual([self.bytes_of(other) for other in others], [bytes([9]) * size] * 4)
                del others
                with torch.cuda.stream(loads):   # the memory is the load's stream's: its next tensor is made of it
                    place = reads.take(path, 0, size).data_ptr()
                    self.assertEqual(torch.empty(size, dtype=torch.uint8, device="cuda:0").data_ptr(), place)
                reads.finish()

    def test_what_is_given_up_leaves_its_memory_behind_its_copies(self):
        from types import SimpleNamespace
        path = str(self.root / "a")
        order = [(path, at * KB, 60 * KB, False) for at in range(0, 600, 60)] + [(path, 640 * KB, 50 * KB, True)]
        reads = self.reader("cuda:0", SimpleNamespace(free=lambda: 600 * KB))
        self.late_copies(reads)
        reads.expect(order)
        self.wait(lambda: reads._idle)
        self.assertGreater(reads.held, 200 * KB)
        self.assertTakes(reads, order[-1:])   # the load passed over all but the last, which comes to the host
        self.assertEqual(reads.held, 0)
        zeros = [torch.zeros(60 * KB, dtype=torch.uint8, device="cuda:0") for _ in order]
        self.assertFalse(any(self.bytes_of(zero).strip(bytes(1)) for zero in zeros))

    def test_what_waits_counts_apart_and_goes_back_at_the_end(self):
        def read():
            return int(torch.cuda.memory_allocated("cuda:0"))
        before, order = read(), self.orders(60, 12)
        reads = self.reader("cuda:0", self.memory)
        reads.follow(order)
        self.wait(lambda: reads._idle)
        self.assertEqual(reads.held, sum(size for _, _, size, host in order if not host))
        self.assertLess(reads.allocated(read) - before, 512 * len(order))   # a tensor's bytes are rounded up to 512
        self.assertGreater(read() - before, reads.held - 1)
        self.assertIsNone(reads.allocated(lambda: None))
        reads.finish()
        self.assertEqual((read(), reads.held), (before, 0))

    def test_the_device_has_back_what_was_made_for_files_that_are_gone(self):
        def read():
            return int(torch.cuda.memory_allocated("cuda:0"))
        before = read()
        trunk = [(str(self.root / "a"), at * 16 * KB, 16 * KB, False) for at in range(8)]
        reads = self.reader("cuda:0", self.memory)
        self.no_collection()
        reads.follow([(str(self.root / "gone"), at, 60 * KB, False) for at in range(50)] + trunk)
        self.wait(lambda: reads._idle)
        self.assertEqual((reads.held, read() - before), (128 * KB, 128 * KB))
        self.assertTakes(reads, trunk, "cuda")
        self.assertEqual((reads.counts["ahead"], read()), (8, before))

    def test_a_full_window_holds_half_of_what_is_free_and_goes_on_as_the_load_takes(self):
        from types import SimpleNamespace
        order = [(str(self.root / "a"), at * KB, 32 * KB, False) for at in range(0, 640, 2)]
        reads = self.reader("cuda:0", SimpleNamespace(free=lambda: 1024 * KB))
        reads.follow(order)
        self.wait(lambda: reads._idle)
        self.assertEqual(reads.held, 512 * KB)
        self.assertTakes(reads, order, "cuda")
        self.assertGreater(reads.counts["ahead"], 100)
        # The load leaves out the first half of a plan: what waits of it is given up for what it asks.
        reads = self.reader("cuda:0", SimpleNamespace(free=lambda: 1024 * KB))
        reads.expect(order)
        self.wait(lambda: reads._idle)
        self.assertTakes(reads, order[160:], "cuda")
        self.assertGreater(reads.counts["ahead"], 100)

    def test_where_the_device_has_no_memory_left_what_waits_goes_for_what_is_asked(self):
        empty, full = torch.empty, threading.Event()
        order = [(str(self.root / "a"), at * KB, 32 * KB, False) for at in range(0, 640, 32)]

        def refusing(*size, **options):
            if threading.current_thread().name == "crit-load-reads" and full.is_set() and reads.held > 128 * KB:
                raise torch.OutOfMemoryError("full")
            return empty(*size, **options)
        reads = self.reader("cuda:0", self.memory)
        with mock.patch.object(torch, "empty", refusing):
            full.set()
            reads.follow(order)
            self.wait(lambda: reads._idle)
            self.assertLess(reads.held, 200 * KB)
            self.assertTakes(reads, order[::-1] + order, "cuda")


if __name__ == "__main__":
    unittest.main()
