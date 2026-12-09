"""Branches (crit_plugins.branches): lanes, in-line work, which plugins a branch may call, and core's scratch one range
a lane."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_plugins import branches, memory  # noqa: E402


class Parts:
    def __init__(self, facts):
        self._facts = facts

    def facts(self, slot):
        return self._facts.get(slot, ())


class BranchTests(unittest.TestCase):
    def tearDown(self):
        branches._LANE[0] = 0

    def test_calls_run_in_lane_zero_outside_a_branch(self):
        self.assertEqual(branches.lane(), 0)

    def test_in_line_work_runs_where_it_is_asked_for_and_join_returns_it(self):
        ran = []
        done = branches.InLine(lambda a, b: ran.append(a) or a + b, 2, 3)
        self.assertEqual(ran, [2])
        self.assertEqual(done.join(), 5)

    def test_a_branch_may_call_only_slots_whose_plugins_provide_their_lanes_fact(self):
        both = Parts({"projections": ("projections:lanes",), "norms": ("norms:lanes", "norms:fused")})
        self.assertTrue(branches.usable(both, ("projections", "norms")))
        one = Parts({"projections": ("projections:lanes",), "norms": ("norms:fused",)})
        self.assertFalse(branches.usable(one, ("projections", "norms")))
        self.assertTrue(branches.usable(one, ("projections",)))

    def test_the_scratch_of_a_branch_lane_is_its_own(self):
        import torch
        device = types.SimpleNamespace(elastic_ranges=False, device=torch.device("cpu"))
        scratch = memory.Scratch(device, "test", poison=False)
        self.addCleanup(scratch.close)
        main = scratch.take(100)
        branches._LANE[0] = 1
        side, again = scratch.take(100), scratch.take(64)
        branches._LANE[0] = 0
        self.assertNotEqual(main.data_ptr(), side.data_ptr())         # the two streams never share bytes
        self.assertEqual(side.data_ptr(), again.data_ptr())           # a lane's calls take from its start, in turn
        self.assertEqual(scratch.take(64).data_ptr(), main.data_ptr())
        self.assertEqual(scratch.bytes, 2 * 4096)                     # each lane's one size class
        scratch.close()
        self.assertEqual((scratch.bytes, scratch.lanes), (0, {}))


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@unittest.skipUnless(_cuda(), "a CUDA device")
class BranchDeviceTests(unittest.TestCase):
    """A branch on the device: inside a captured graph it gives the in-line results, each lane computing in its own
    scratch."""

    def test_a_captured_branch_gives_the_in_line_results_in_its_own_scratch(self):
        import torch
        device = torch.device("cuda", torch.cuda.current_device())
        scratch = memory.of(device).scratch("test-branches", poison=False)
        self.addCleanup(scratch.close)
        gen = torch.Generator(device=device).manual_seed(7)
        x = torch.randn(256, 4096, device=device, generator=gen)
        a, b = (torch.randn(256, 4096, device=device, generator=gen) for _ in range(2))
        seen = {}

        def work(x, w, lane):
            buf = scratch.take(x.numel() * 4).view(torch.float32).view(x.shape)   # what a call computes in
            seen[lane] = buf.data_ptr()
            for _ in range(8):   # long enough for the two streams to overlap
                torch.mul(x, w, out=buf)
                buf.sin_()
            return buf * 2.0

        def step():
            side = branches.Branch(torch, device, work, x, a, 1)
            main = work(x, b, 0)
            return side.join() + main

        expected = branches.InLine(work, x, a, 0).join() + work(x, b, 0)
        step()                                   # the lane's scratch grows outside the capture
        torch.cuda.synchronize()
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            step()
            stream.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                out = step()
        torch.cuda.current_stream(device).wait_stream(stream)
        x.add_(1.0)                              # replays read the inputs as they are then
        expected = branches.InLine(work, x, a, 0).join() + work(x, b, 0)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, expected))
        self.assertNotEqual(seen[0], seen[1])    # each lane in its own bytes
        self.assertEqual(branches.lane(), 0)


if __name__ == "__main__":
    unittest.main()
