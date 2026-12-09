"""Core's round steps (crit_plugins.rounds.RoundSteps, round_steps.cu): a round's bookkeeping in three kernels writes
what the driver's torch steps write, every state the same, over random rounds: each width, held, finished, forced and
narrow rows, stop tokens, counters, the chain accept and a verifier's own; and where they do not run (off CUDA, the
switch off) a driver runs the torch steps."""
import os
from pathlib import Path
import random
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
VOCAB = 5   # few ids, so drafts match predictions and predictions stop often
WRITTEN = ("pending", "frontier", "allowance", "out_count", "n_emitted", "n_matched", "catch_up_count", "catch_up",
           "emitted", "counters", "draft_counts", "block", "next_widths")


def built():
    """Whether the round steps' extension builds here (a CUDA toolkit and compiler for this device)."""
    from crit_plugins.rounds import _core_extension
    return _core_extension("crit_round_steps", "round_steps.cu") is not None


def driver(rows, widest, widths, counters, device):
    from crit_plugins.rounds import SpeculativeRounds
    return SpeculativeRounds(None, rows, widest, device, stops=3, counters=counters, widths=widths)


def randomized(rounds, seed):
    """Every state a round reads, random (the same for one seed)."""
    g = torch.Generator().manual_seed(seed)
    rows, cols = rounds.rows, rounds.cols

    def ints(low, high, *shape):
        return torch.randint(low, high, shape, generator=g)
    for name in ("pending", "frontier", "out_count", "n_emitted", "n_matched", "catch_up_count"):
        getattr(rounds, name).copy_(ints(0, 50, rows))
    # finished rows (0), rows short of a column or two, rows with room
    rounds.allowance.copy_(torch.tensor([0, 1, 2, 3, 100])[ints(0, 5, rows)])
    for tensor in rounds.start.values():
        tensor.copy_(ints(0, 50, rows))
    rounds.hold.copy_((ints(0, 4, rows) == 0).long())
    rounds.follow.copy_(ints(0, 3, rows))
    rounds.row_width.copy_(ints(0, rounds.widest + 1, rows))
    rounds.drafts.copy_(ints(-1, VOCAB, *rounds.drafts.shape))
    rounds.predictions.copy_(ints(0, VOCAB, rows, cols))
    rounds.emitted.copy_(ints(-1, VOCAB, rows, cols))
    rounds.catch_up.copy_(ints(0, VOCAB, rows, cols))
    stops = ints(0, VOCAB, *rounds.stops.shape)
    rounds.stops.copy_(torch.where(ints(0, 3, *stops.shape) == 0, stops, -1))
    rounds.counters.copy_(ints(0, 9, *rounds.counters.shape))
    rounds.draft_counts.copy_(ints(0, 1000, *rounds.draft_counts.shape))
    rounds.block.copy_(ints(-5, 5, *rounds.block.shape))
    widths = torch.tensor(rounds.round_widths, dtype=torch.int32)
    rounds.width_table.copy_(widths[ints(0, len(rounds.round_widths), rows)])
    rounds.next_widths.copy_(ints(-1, 9, rows).int())


def verifier_accept(rounds, rows, width, seed):
    """A verifier's own accept (accept_device): its counts, matches and tokens, written alike into either driver."""
    g = torch.Generator().manual_seed(seed + 7)
    count = torch.randint(0, width + 2, (rows,), generator=g)
    count = torch.where(rounds.hold[:rows].cpu() > 0, 0, count)
    rounds.n_emitted[:rows] = count.to(rounds.device)
    rounds.n_matched[:rows] = (count - 1).clamp(min=0).to(rounds.device)
    tokens = torch.randint(0, VOCAB, (rows, rounds.cols), generator=g)
    kept = torch.arange(rounds.cols)[None, :] < count[:, None]
    rounds.emitted[:rows] = torch.where(kept, tokens, -1).to(rounds.device)


def torch_round(rounds, rows, width, logprobs, chain, seed, added):
    view = rounds.view(rows, width, "greedy", logprobs)
    for name, tensor in rounds.start.items():
        tensor[:rows].copy_(getattr(rounds, name)[:rows])
    rounds.counters[:rows].zero_()
    rounds.counters[:rows] += added
    if chain:
        rounds._accept(rows, width)
    else:
        verifier_accept(rounds, rows, width, seed)
    rounds._advance(rows, width)
    rounds._count(view, logprobs)
    judged = rounds._judged(view).clone()
    rounds._block(rows)
    rounds._narrow()
    return judged


def kernel_round(rounds, rows, width, logprobs, chain, seed, added):
    from crit_plugins.rounds import RoundSteps
    steps = RoundSteps.of(rounds)
    view = rounds.view(rows, width, "greedy", logprobs)
    steps.start(rows)
    rounds.counters[:rows] += added
    if not chain:
        verifier_accept(rounds, rows, width, seed)
    judged = steps.end(view, logprobs, chain).clone()
    steps.pack(rows)
    return judged


@unittest.skipIf(torch is None, "torch is not installed")
class WhereTheyRunTests(unittest.TestCase):
    def test_off_cuda_and_with_the_switch_off_a_driver_runs_the_torch_steps(self):
        from crit_plugins.rounds import ROUND_STEPS, RoundSteps
        self.assertIsNone(RoundSteps.of(driver(2, 3, (1, 3), (), "cpu")))
        if CUDA:
            rounds = driver(2, 3, (1, 3), (), "cuda")
            with mock.patch.dict(os.environ, {ROUND_STEPS: "0"}):
                self.assertIsNone(RoundSteps.of(rounds))
            if built():
                self.assertIsNotNone(RoundSteps.of(rounds))
            self.assertIsNone(RoundSteps.of(driver(2, 64, (64,), (), "cuda")), "past 63 drafts a round: torch")


@unittest.skipUnless(CUDA, "the round steps run on a CUDA device")
class SameValuesTests(unittest.TestCase):
    def setUp(self):
        if not built():
            self.skipTest("the round steps' extension does not build here")

    def check(self, rows, widest, widths, counters, rounds_run=4):
        rng = random.Random(rows * 1000 + widest)
        for trial in range(rounds_run):
            seed = rng.randrange(1 << 30)
            a = driver(rows, widest, widths, counters, "cuda")
            b = driver(rows, widest, widths, counters, "cuda")
            randomized(a, seed)
            randomized(b, seed)
            for _ in range(3):   # consecutive rounds, each from the state the last left
                seed = rng.randrange(1 << 30)
                n = rng.randint(1, rows)
                width = rng.choice(widths)
                logprobs, chain = rng.random() < 0.5, rng.random() < 0.7
                added = torch.randint(0, 3, (n, a.counters.shape[1]), generator=torch.Generator().manual_seed(seed))
                added = added.cuda()
                expected = torch_round(a, n, width, logprobs, chain, seed, added)
                found = kernel_round(b, n, width, logprobs, chain, seed, added)
                where = f"{rows} rows (round of {n}), widest {widest}, width {width}, logprobs {logprobs}, chain {chain}"
                self.assertTrue(torch.equal(expected, found), f"judged rows, {where}")
                for name in WRITTEN:
                    self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), f"{name}, {where}")
                for name in a.start:
                    self.assertTrue(torch.equal(a.start[name], b.start[name]), f"start {name}, {where}")

    def test_the_kernels_write_the_torch_steps_values(self):
        for rows, widest, widths, counters in ((1, 0, (0,), ()), (1, 1, (0, 1), ("a",)), (3, 4, (0, 2, 4), ("a", "b")),
                                               (8, 7, (1, 3, 7), ("a",)), (40, 5, (5,), ("a", "b", "c")),
                                               (300, 3, (0, 1, 2, 3), ("a",))):
            with self.subTest(rows=rows, widest=widest):
                self.check(rows, widest, widths, counters)

    def test_the_kernels_replay_from_a_cuda_graph(self):
        from crit_plugins.rounds import RoundSteps
        rows, widest, widths = 6, 4, (2, 4)
        a, b = driver(rows, widest, widths, ("a",), "cuda"), driver(rows, widest, widths, ("a",), "cuda")
        randomized(a, 5)
        randomized(b, 5)
        steps = RoundSteps.of(b)
        view = b.view(rows, 4, "greedy", True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            saved = {name: getattr(b, name).clone() for name in WRITTEN}
            with torch.cuda.graph(graph, stream=stream):
                steps.start(rows)
                steps.end(view, True, True)
                steps.pack(rows)
            for name, tensor in saved.items():
                getattr(b, name).copy_(tensor)
        torch.cuda.current_stream().wait_stream(stream)
        for _ in range(3):
            torch_round(a, rows, 4, True, True, 0, 0)
            graph.replay()
            torch.cuda.synchronize()
            for name in WRITTEN:
                self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)


if __name__ == "__main__":
    unittest.main()
