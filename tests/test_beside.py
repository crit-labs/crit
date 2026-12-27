"""Copies beside an engine's rounds (crit_plugins.beside): what a fork waits for, what a join lands, and values read
without waiting for the device. The streams are recorded stand-ins; on a CUDA device the copies themselves are checked."""
import contextlib
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
try:
    import torch
except ImportError:
    torch = None

from crit_plugins import beside  # noqa: E402

CUDA = torch is not None and torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") != ""


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")

    def record_event(self):
        self.log.append(f"event of {self.name}")
        return self.name


@unittest.skipIf(torch is None, "needs torch")
class BesideTests(unittest.TestCase):
    def line(self):
        """A Beside over recorded streams: (it, the log, a function that logs work on the current stream)."""
        log = []
        line = beside.Beside("cpu")
        current = [_Stream("main", log)]

        class Cuda:
            @staticmethod
            def current_stream(device):
                return current[-1]

            @staticmethod
            @contextlib.contextmanager
            def stream(stream):
                current.append(stream)
                yield
                current.pop()
        line._cuda, line.stream = Cuda, _Stream("side", log)
        return line, log, lambda what: log.append(f"{what} on {current[-1].name}")

    def test_a_fork_comes_after_the_current_streams_work_and_a_join_lands_it_once(self):
        line, log, work = self.line()
        with line.fork():
            work("copy")
        work("round")
        line.join()
        line.join()   # nothing open: no second wait
        self.assertEqual(log, ["side waits for main", "copy on side", "round on main", "main waits for side"])

    def test_two_forks_are_landed_by_one_join(self):
        line, log, work = self.line()
        for _ in range(2):
            with line.fork():
                work("copy")
        line.join()
        self.assertEqual(log.count("main waits for side"), 1)
        self.assertEqual(log[-1], "main waits for side")

    def test_work_on_the_stream_waits_for_nothing_else_and_its_event_is_the_streams(self):
        line, log, work = self.line()
        with line.on():
            work("stage")
        self.assertEqual(line.event(), "side")
        line.join()   # nothing forked
        self.assertEqual(log, ["stage on side", "event of side"])

    def test_a_device_without_streams_runs_the_same_work_in_line(self):
        line = beside.Beside("cpu")
        ran = []
        with line.fork():
            ran.append(1)
        with line.on():
            ran.append(2)
        line.join()
        self.assertEqual((ran, line.stream, line.event()), ([1, 2], None, None))

    def test_values_of_a_device_without_streams_are_read_at_once(self):
        reading, value = beside.Reading("cpu", 2), torch.tensor([3, 4])
        self.assertEqual(reading.take(lambda: value), [3, 4])
        self.assertEqual(reading.now(lambda: value + 1), [4, 5])


@unittest.skipUnless(CUDA, "needs a CUDA device")
class BesideOnTheDevice(unittest.TestCase):
    def test_a_forked_copy_is_read_after_the_join_in_a_captured_graph(self):
        device = torch.device("cuda")
        line = beside.Beside(device)
        source, side = torch.arange(1 << 20, device=device), torch.zeros(1 << 20, dtype=torch.int64, device=device)
        out = torch.zeros_like(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            source.add_(1)
            with line.fork():
                side.copy_(source)
            line.join()
            out.copy_(side)
        first = source.clone()
        for turn in range(1, 4):
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, first + turn))

    def test_the_first_values_are_waited_for_and_later_ones_are_the_last_that_landed(self):
        value = torch.tensor([1, 2], device="cuda")
        reading = beside.Reading("cuda", 2)
        self.assertEqual(reading.take(lambda: value), [1, 2])
        value.add_(1)
        torch.cuda.synchronize()               # the reading's stream does not wait for this one's work
        reading.take(lambda: value)            # starts a copy of the new values
        torch.cuda.synchronize()
        self.assertEqual(reading.take(lambda: value), [2, 3])


if __name__ == "__main__":
    unittest.main()
