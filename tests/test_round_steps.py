"""Core's round steps (crit_plugins.rounds.RoundSteps, round_steps.cu): a round's bookkeeping in three kernels writes
what the driver's torch steps write, every state the same, over random rounds: each width, held, finished, forced and
narrow rows, stop tokens, counters, the chain accept and a verifier's own; and where they do not run (off CUDA, the
switch off) a driver runs the torch steps. A round's results reach the host in two halves by turns, each with its
round's number and times (crit_plugins.round_results), eager and replayed."""
import os
from pathlib import Path
import random
import sys
import time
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
    from crit_plugins.extensions import core_extension
    return core_extension("crit_round_steps") is not None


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


@unittest.skipIf(torch is None, "torch is not installed")
class RoundResultsTests(unittest.TestCase):
    """What crit_plugins.round_results promises Core's native rounds and a driver's read()."""

    def results(self, device):
        from crit_plugins.round_results import RoundResults
        return RoundResults(torch, torch.device(device), {   # parts of whole and of odd numbers of 8 bytes
            "block": ((5, 3), torch.long), "logprobs": ((5, 7), torch.float32), "ids": ((5, 1), torch.int32)})

    def a_round(self, seed, rows, device):
        g = torch.Generator().manual_seed(seed)
        return {"block": torch.randint(-9, 9, (rows, 3), generator=g).to(device),
                "logprobs": torch.randn(rows, 7, generator=g).to(device),
                "ids": torch.randint(0, 99, (rows, 1), generator=g).int().to(device)}

    def check(self, half, results, where):
        for name, tensor in results.items():
            self.assertTrue(torch.equal(half[name][:len(tensor)], tensor.cpu()), f"{name}, {where}")

    def test_rounds_that_count_nothing_write_the_first_half(self):
        found = self.results("cpu")
        self.assertFalse(found.numbered)
        for n, rows in enumerate((5, 2, 4)):
            results, widths = self.a_round(n, rows, "cpu"), torch.arange(4) + n
            seen = torch.zeros(4, dtype=torch.long)
            found.publish(results, [(widths, seen)])
            self.assertIs(found.newest(), found.halves[0])
            self.check(found.newest(), results, f"round {n}")
            self.assertTrue(torch.equal(seen, widths))
        self.assertEqual(found.words.tolist(), [[0, 0, 0]] * 2)

    @unittest.skipUnless(CUDA, "the rounds number their results on a CUDA device")
    def test_each_round_writes_the_half_the_last_one_did_not(self):
        if not built():
            self.skipTest("the round steps' extension does not build here")
        found, seen = self.results("cuda"), torch.zeros(4, dtype=torch.long).pin_memory()
        self.assertTrue(found.numbered)
        for n, rows in enumerate((5, 2, 4, 1, 5), start=1):
            half, other = found.halves[n % 2], found.halves[(n + 1) % 2]
            before = {name: (half[name][rows:].clone(), other[name].clone()) for name in half}
            results, widths = self.a_round(n, rows, "cuda"), torch.arange(4, device="cuda") + n
            found.publish(results, [(widths, seen)])
            torch.cuda.synchronize()
            self.assertEqual(found.words[n % 2].tolist(), [n, 0, 0], "a round that notes no start is not timed")
            self.assertIs(found.newest(), half)
            self.check(half, results, f"round {n}")
            for name, (past, whole) in before.items():
                self.assertTrue(torch.equal(half[name][rows:], past), f"{name} past round {n}'s rows")
                self.assertTrue(torch.equal(other[name], whole), f"{name} of the round before round {n}")
            self.assertTrue(torch.equal(seen, widths.cpu()))

    @unittest.skipUnless(CUDA, "the rounds number their results on a CUDA device")
    def test_captured_rounds_count_on_from_whichever_ran_last(self):
        if not built():
            self.skipTest("the round steps' extension does not build here")
        found, rounds = self.results("cuda"), {}
        for rows in (5, 2):   # each row count's round a graph of its own
            results = self.a_round(rows, rows, "cuda")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                found.publish(results, [])
            rounds[rows] = graph, results
        torch.cuda.synchronize()
        self.assertEqual(found.words[:, 0].tolist(), [0, 0], "a capture runs nothing")
        for n, rows in enumerate((5, 5, 2, 5, 2, 2), start=1):
            graph, results = rounds[rows]
            for name, tensor in self.a_round(100 + n, rows, "cuda").items():
                results[name].copy_(tensor)
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(int(found.words[:, 0].max()), n)
            self.assertIs(found.newest(), found.halves[n % 2])
            self.check(found.newest(), results, f"round {n}")

    @unittest.skipUnless(CUDA, "the rounds number their results on a CUDA device")
    def test_a_round_times_itself_and_the_pause_before_it(self):
        if not built():
            self.skipTest("the round steps' extension does not build here")
        from crit_core import clock
        from crit_plugins.rounds import RoundSteps
        rounds = driver(2, 3, (1, 3), (), "cuda")
        steps, words, graph = RoundSteps.of(rounds), rounds.results.words, torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            steps.start(2)
            steps.pack(2)
            rounds.results.publish({"block": rounds.block[:2]}, [])
        host = []

        def now():   # the device's timer keeps time with the unsteered clock (crit_core.clock)
            return int(clock.now() * 1e9)
        for n in range(1, 5):
            started = now()
            graph.replay()
            torch.cuda.synchronize()
            host.append((started, now()))
            number, paused, ran = words[n % 2].tolist()
            self.assertEqual(number, n)
            self.assertTrue(0 < ran <= host[-1][1] - started, (n, ran, host))
            if n == 1:
                self.assertEqual(paused, 0, "no round before it")
            else:   # from the end of one round to the start of the next, both inside the host's times around them
                self.assertTrue(host[-1][0] - host[-2][1] <= paused + 1000 and paused <= host[-1][1] - host[-2][0],
                                (n, paused, host))
            time.sleep(0.003)
        graph.replay(), graph.replay()   # one launched while the last still runs: next to no pause
        torch.cuda.synchronize()
        self.assertTrue(0 < words[0][1] < 1_000_000, words.tolist())


if __name__ == "__main__":
    unittest.main()
