"""Core's captures (crit_plugins.graphs): a pass whose plugins make what they keep in lasting() blocks is captured in one
run, any other after eager ones; a pass that raises in its capture runs eagerly and is captured again; a pass that
leaves something else in the graphs' memory is refused; and an error leaves the capture stream and torch's allocator as
they were."""
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_plugins import graphs  # noqa: E402
from crit_plugins.branches import Branch  # noqa: E402
from crit_plugins.memory import lasting, of  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover - torch is in crit's test environment
    torch = None

CUDA = torch is not None and torch.cuda.is_available()


class Parts:
    """An engine's parts over a selection {slot: facts}, as far as a capture reads them."""

    def __init__(self, **facts):
        self.of = facts

    def facts(self, slot):
        return self.of.get(slot, ())


AT_ONCE = Parts(model=("captures:model",), norms=("rounds:norms", "captures:norms"))


class Pass:
    """A pass over `state` that keeps a table a size, made the way `makes` says: in a lasting() block, or in the pass
    ("inside"). `needs`: what its first call at a size asks for in a capture: an eager call ("eager": it raises), a value
    on the host ("host": a read, which ends the capture), or None."""

    def __init__(self, device, makes="lasting", needs=None, branch=False):
        self.device, self.makes, self.needs, self.branch = device, makes, needs, branch
        self.tables, self.met, self.runs = {}, set(), []
        self.state = torch.zeros((), dtype=torch.long, device=device)
        self.recording = None   # the CPU backend's stand-in for a stream that captures

    def capturing(self):
        return self.recording if self.recording is not None else torch.cuda.is_current_stream_capturing()

    def run(self, size):
        self.runs.append((size, self.capturing()))
        if size not in self.tables:
            with lasting() if self.makes == "lasting" else nullcontext():
                self.tables[size] = torch.arange(size, device=self.device)
        beside = Branch(torch, self.device, lambda: self.state + 1) if self.branch else None
        if size not in self.met:   # with the branch still open
            if self.needs == "eager" and self.capturing():
                raise RuntimeError("run this size eagerly before capturing it")
            if self.needs == "host":
                self.state.item()
            self.met.add(size)
        more = beside.join() if beside is not None else self.state + 1
        self.state += 1
        return self.tables[size].sum() + self.state + more - more

    def ready(self):
        self.state.zero_()


class Recording(graphs.EagerCapture):
    """EagerCapture over a Pass, which it tells when a "capture" runs it."""

    def __init__(self, of):
        super().__init__()
        self.of = of
        of.recording = False

    def graph(self, *asked):
        self.of.recording = True
        try:
            return super().graph(*asked)
        finally:
            self.of.recording = False


@unittest.skipIf(torch is None, "torch is not installed")
class CapturingTests(unittest.TestCase):
    def runs(self, it, sizes, parts):
        capturing = graphs.Capturing(torch.device("cpu"), "passes", parts, ("norms",), backend=Recording(it))
        found = [capturing.capture(str(n), lambda n=n: it.run(n), it.ready) for n in sizes]
        self.assertEqual([int(f.output) for f in found], [n * (n - 1) // 2 + 1 for n in sizes])
        return it.runs

    def test_passes_whose_plugins_keep_nothing_in_a_graph_are_captured_at_once(self):
        # each size: captured, replayed
        self.assertEqual(self.runs(Pass("cpu"), (8, 4), AT_ONCE), [(8, True), (8, False), (4, True), (4, False)])

    def test_every_pass_runs_eagerly_first_where_a_plugin_does_not_say_so(self):
        # as an engine's plugin copies of an earlier crit were written for: twice before the first capture
        for parts in (None, Parts(), Parts(model=("captures:model",), norms=("rounds:norms",)),
                      Parts(norms=("captures:norms",))):
            with self.subTest(parts=parts and parts.of):
                self.assertEqual(self.runs(Pass("cpu"), (8, 4), parts),
                                 [(8, False), (8, False), (8, True), (8, False), (4, False), (4, True), (4, False)])

    def test_a_pass_that_raises_in_its_capture_runs_eagerly_and_is_captured_again(self):
        self.assertEqual(self.runs(Pass("cpu", needs="eager"), (8,), AT_ONCE),
                         [(8, True), (8, False), (8, True), (8, False)])

    def test_an_error_of_the_passes_own_is_raised(self):
        for parts, runs in ((None, 3), (AT_ONCE, 3)):   # eager twice and captured; captured, eager and captured
            with self.subTest(parts=parts and parts.of):
                it, seen = Pass("cpu"), []

                def broken(it=it, seen=seen):
                    seen.append(it.recording)
                    if it.recording:
                        raise ValueError("not capture-safe")
                capturing = graphs.Capturing(torch.device("cpu"), "passes", parts, ("norms",), backend=Recording(it))
                with self.assertRaisesRegex(ValueError, "not capture-safe"):
                    capturing.capture("one", broken, it.ready)
                self.assertEqual(len(seen), runs)


@unittest.skipUnless(CUDA, "no CUDA device")
class CudaCapturingTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")
        self.start()

    def start(self, parts=AT_ONCE):
        self.capturing = graphs.Capturing(self.device, "passes", parts, ("norms",), share_pool=True)
        self.graphs = {}

    def captured(self, it, size):
        found = self.graphs[size] = self.capturing.capture(str(size), lambda: it.run(size), it.ready)
        self.replays(it)
        return found

    def replays(self, it):
        """Every graph so far gives its own sum, whichever ran before it."""
        for _ in range(2):
            for size, found in self.graphs.items():
                it.ready()
                found.graph.replay()
                self.assertEqual(int(found.output), size * (size - 1) // 2 + 1, size)

    def settled(self):
        """New tensors come from torch's own pools again, not the graphs'."""
        pool = {first for first, _, _, its, _ in of(self.device).blocks() if its == self.capturing.pool("any")}
        for stream in (torch.cuda.current_stream(), graphs.capture_stream(self.device)):
            with torch.cuda.stream(stream):
                self.assertNotIn(torch.zeros(1 << 20, device="cuda").data_ptr(), pool)

    def test_a_table_made_in_a_lasting_block_lies_outside_the_graphs(self):
        for branch in (False, True):
            with self.subTest(branch=branch):
                self.start()
                it = Pass(self.device, branch=branch)
                for size in (4096, 1 << 20, 64):
                    self.captured(it, size)
                    self.assertTrue(torch.equal(it.tables[size].cpu(), torch.arange(size)))
                self.assertEqual([recorded for _, recorded in it.runs], [True] * 3, "one run a capture")
                self.settled()

    def test_a_table_made_inside_a_capture_is_refused(self):
        it = Pass(self.device, makes="inside")
        with self.assertRaisesRegex(RuntimeError, r"keeps 1 tensors .*lasting\(\)"):
            self.captured(it, 4096)
        self.settled()
        self.start(parts=None)   # an eager run first: the table lies outside
        self.captured(Pass(self.device, makes="inside"), 4096)

    def test_a_pass_that_raises_in_its_capture_runs_eagerly_and_is_captured_again(self):
        for needs in ("eager", "host"):
            for branch in (False, True):
                with self.subTest(needs=needs, branch=branch):
                    self.start()
                    it = Pass(self.device, needs=needs, branch=branch)
                    for size in (4096, 64):
                        self.captured(it, size)
                    self.assertEqual(it.runs, [(4096, True), (4096, False), (4096, True),
                                               (64, True), (64, False), (64, True)])
                    self.settled()

    def test_a_table_left_by_a_first_pass_that_raised_is_refused(self):
        # torch takes no capture into a memory that lost its last graph while a tensor lies in it
        it = Pass(self.device, makes="inside", needs="eager")
        with self.assertRaisesRegex(RuntimeError, r"keeps 1 tensors .*lasting\(\)"):
            self.captured(it, 4096)
        self.settled()

    def test_lasting_runs_at_once_inside_a_capture(self):
        found = {}

        def run():
            with lasting():
                found["inside"] = torch.cuda.is_current_stream_capturing()
                found["read"] = torch.arange(5, device=self.device).sum().item()
                with lasting():   # a block in a block
                    found["kept"] = torch.full((3,), 7, device=self.device)
            found["after"] = torch.cuda.is_current_stream_capturing()
            return found["kept"] * 2
        captured = self.capturing.capture("one", run, lambda: None)
        self.assertEqual((found["inside"], found["read"], found["after"]), (False, 10, True))
        self.assertEqual((found["kept"].tolist(), captured.output.tolist()), ([7] * 3, [14] * 3))

    def test_scratch_grows_inside_a_capture(self):
        memory = of(self.device)
        scratch = memory.scratch("test", poison=False)
        self.addCleanup(scratch.close)

        def run(size):
            rows = scratch.take(4 * size).view(torch.float32)
            rows.fill_(2.0)
            return rows.sum()
        for size in (1 << 10, 4 << 20, 1 << 12):
            found = self.capturing.capture(str(size), lambda size=size: run(size), lambda: None)
            self.assertEqual(float(found.output), 2.0 * size)

    def test_nothing_gives_memory_back_inside_a_capture(self):
        memory = of(self.device)
        asked = []

        def run():
            with lasting():
                memory.need(memory.total * 2)
        memory.give("test", lambda nbytes: asked.append(nbytes) or 0)
        self.addCleanup(memory.givers.pop, "test")
        backend = self.capturing.backend
        with backend.capturing(self.device):
            *_, error = backend.graph(self.device, run, self.capturing.pool("any"))
        self.assertRegex(str(error), "nothing gives memory back inside a capture")
        self.assertEqual(asked, [])
        error = None   # its frames hold the pass's tensors
        self.settled()


class CollectBeforeCaptureTests(unittest.TestCase):
    def test_a_full_collection_at_most_every_full_collection_s(self):
        clock = [1000.0]
        with mock.patch.object(graphs, "_FULL_COLLECTED", [None]), \
                mock.patch.object(graphs.time, "monotonic", lambda: clock[0]), \
                mock.patch.object(graphs.gc, "collect") as collect:
            graphs.collect_before_capture()
            clock[0] += 1
            graphs.collect_before_capture()
            clock[0] += graphs.FULL_COLLECTION_S + 1
            graphs.collect_before_capture()
        self.assertEqual([c.args for c in collect.call_args_list], [(), (1,), ()])


if __name__ == "__main__":
    unittest.main()
