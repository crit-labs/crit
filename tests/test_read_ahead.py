"""Weights read ahead (crit_plugins.read_ahead): which matrices a captured round's reading launches take and after which
product, that Core notes the products of the pass a thread captures, that the round driver settles by its own rounds up
to which size they pay, and that a graph with such launches computes what the pass does."""
import os
from pathlib import Path
import random
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_plugins import read_ahead  # noqa: E402
from crit_plugins.read_ahead import LEAST, MOST, plan  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover - torch is in crit's test environment
    torch = None

CUDA = torch is not None and torch.cuda.is_available() and not getattr(torch.version, "hip", None)
MB = 1 << 20


def matrices(*sizes):
    """Products of matrices of these sizes in MB, each one span."""
    return [[(at, int(size * MB))] for at, size in enumerate(sizes)]


class PlanTests(unittest.TestCase):
    def test_a_launch_reads_until_the_budget_and_the_next_comes_when_most_of_it_is_used(self):
        found = plan(matrices(*[10] * 8), 40 * MB, 24)
        # product 0 reads its own; four matrices wait; once a third or less of the budget is left, the next are read
        self.assertEqual([(at, [address for address, _ in spans]) for at, spans in found], [(0, [1, 2, 3, 4]), (3, [5, 6, 7])])

    def test_what_a_launch_leaves_alone(self):
        small, large = (LEAST - 1) / MB, MOST / MB + 1
        self.assertEqual(plan(matrices(1, small, 1, large, 1), 40 * MB, 24), [(0, [(2, MB), (4, MB)])])
        self.assertEqual(plan(matrices(5), 40 * MB, 24), [])
        self.assertEqual(plan([], 40 * MB, 24), [])
        # a matrix past the budget is read alone, once nothing waits
        self.assertEqual([at for at, _ in plan(matrices(1, 30, 30, 30), 20 * MB, 24)], [0, 1, 2])

    def test_any_pass(self):
        """Every matrix that qualifies is read once and in order, before its product; the bytes that wait keep to the budget
        and a launch to its spans."""
        rng = random.Random(1)
        for case in range(200):
            products = [[(rng.randrange(1 << 40), rng.choice((1 << 16, MB, 3 * MB, 9 * MB))) for _ in range(rng.randint(1, 3))]
                        for _ in range(rng.randint(1, 60))]
            budget, most = rng.choice((8, 30, 60)) * MB, rng.choice((3, 24))
            place = {id(span): at for at, spans in enumerate(products) for span in spans}
            launched, waiting, read = dict(plan(products, budget, most)), 0, []
            for at, spans in enumerate(products):
                if at in read:
                    waiting -= sum(size for _, size in spans)
                if at in launched:
                    taken = sorted({place[id(span)] for span in launched[at]})
                    self.assertTrue(len(launched[at]) <= most and min(taken) > at and taken > read[-1:], (case, at))
                    read += taken
                    waiting += sum(size for _, size in launched[at])
                    self.assertTrue(waiting <= budget or len(taken) == 1, (case, at))
            self.assertEqual(read, sorted(set(read)))
            self.assertEqual([at for at, spans in enumerate(products) if at and at not in read and LEAST <= sum(
                size for _, size in spans) and at - 1 not in read and at - 1 not in launched], [], case)


class NotedTests(unittest.TestCase):
    def test_core_notes_the_products_of_the_pass_its_thread_captures(self):
        from crit_plugins.row_groups import RowGroups

        class Projections:
            def matmul(self, x, matrix, out_dtype=None, *, prompt):
                return x

        class Noting(read_ahead.Reads):
            def __init__(self):
                self.noted = []

            def product(self, projections, matrix):
                self.noted.append(matrix)
        rows, reads = RowGroups(Projections()), Noting()
        x = torch.zeros(20, 4) if torch is not None else None
        if x is None:
            self.skipTest("torch is not installed")
        rows.matmul(x, "before", [(0, 20, True)])
        with reads:
            rows.matmul(x, "one call", [(0, 20, True)])
            rows.matmul(x, "two calls", [(0, 8, False), (8, 16, False)])
            other = threading.Thread(target=rows.matmul, args=(x, "another thread", [(0, 20, True)]))
            other.start()
            other.join()
        rows.matmul(x, "after", [(0, 20, True)])
        self.assertEqual(reads.noted, ["one call", "two calls"])


@unittest.skipIf(torch is None, "torch is not installed")
class ChoiceTests(unittest.TestCase):
    """Rounds._settle_read_ahead over a driver of its own: `times(tokens)`, a round's time without and with reading
    ahead."""
    WIDTHS = (5, 5, None, 5)   # its rounds hold 1 to 6, 2 to 12 and 4 to 24 tokens
    SIZES = sorted({rows * columns for rows in (1, 2, 4) for columns in range(1, 7)})

    def settled(self, times, facts=("projections:weights",), env="", widths=WIDTHS):
        from crit_plugins.rounds import Rounds
        did = []

        def capture(rows, width, mode, logprobs, ahead):
            did.append((rows * (width + 1), ahead))
            driver.graphs[(rows, width, mode, logprobs)] = did[-1]
            return did[-1]
        driver = SimpleNamespace(
            torch=SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda device: "a GPU")),
            device=torch.device("cuda"), graphs={}, reads_ahead=0,
            _checked=(SimpleNamespace(facts=lambda slot: facts if slot == "projections" else ()), None, False),
            _native_graphs=lambda widths: [(r, w) for r, width in enumerate(widths, 1) if width is not None
                                           for w in range(width + 1)],
            _capture=capture, _times=lambda graphs: {way: times(tokens)[way] for way, (tokens, _) in graphs.items()})
        with mock.patch.dict(os.environ, {read_ahead.READ_AHEAD: env}), mock.patch.object(
                read_ahead, "core_extension", lambda name: object()):
            Rounds._settle_read_ahead(driver, list(widths), "greedy")
        return driver, did

    def setUp(self):
        from crit_plugins import decisions
        self.decisions = decisions
        decisions.use_record(None)
        self.addCleanup(decisions.use_record, None)

    def test_rounds_read_ahead_up_to_the_size_where_it_stops_to_pay(self):
        for last in (0, *self.SIZES):
            with self.subTest(last=last):
                self.decisions.use_record(None)
                driver, did = self.settled(lambda tokens: (tokens, tokens * (.97 if tokens <= last else 1.05)))
                self.assertEqual(driver.reads_ahead, last)
                self.assertEqual(did[:2], [(24, False), (24, True)])   # the largest first
                self.assertEqual(did[::2], [(tokens, False) for tokens, _ in did[1::2]])
                self.assertLessEqual(len(did), 2 * (1 + len(self.SIZES).bit_length()))
                self.assertEqual(len(driver.graphs), len(did) // 2)
                self.assertTrue(all(ahead == (tokens <= last) for tokens, ahead in driver.graphs.values()))
                found = self.decisions.settled("rounds", "read-ahead:greedy")["measurement"]["rounds"]
                self.assertEqual([tokens for tokens, _, _ in found], [tokens for tokens, _ in did[::2]])

    def test_a_gain_of_less_than_one_percent_is_none(self):
        self.assertEqual(self.settled(lambda tokens: (3.5, 3.47))[0].reads_ahead, 0)

    def test_a_settled_choice_captures_nothing(self):
        from crit_plugins.policy import current
        self.settled(lambda tokens: (3.5, 3.3 if tokens <= 8 else 3.6))
        kept = current().decisions.known()
        for start in ("the same", "a later one"):
            with self.subTest(start):
                driver, did = self.settled(lambda tokens: (9.0, 99.0))
                self.assertEqual((driver.reads_ahead, did, driver.graphs), (8, [], {}))
            self.decisions.use_record(None)
            current().decisions.follow(kept)

    def test_a_round_reads_ahead_by_its_tokens(self):
        from contextlib import nullcontext
        from crit_plugins.graphs import Captured
        from crit_plugins.rounds import FORMS, Rounds
        asked = []
        driver = SimpleNamespace(
            reads_ahead=12, graphs={}, packed_graphs={}, graph_calls={}, captured_bytes_by_form=dict.fromkeys(FORMS, 0),
            _state_kept=nullcontext, capturing=SimpleNamespace(
                capture=lambda label, run, ready, ahead: asked.append(ahead) or Captured(None, None, [], 0)))
        for rows, width, total in ((2, 5, None), (2, 6, None), (4, 5, 12), (4, 5, 13), (1, 0, None)):
            Rounds._capture(driver, rows, width, "greedy", False, total)
        Rounds._capture(driver, 4, 5, "greedy", False, ahead=True)
        self.assertEqual(asked, [True, False, True, False, True, True])

    def test_where_no_round_reads_ahead_and_nothing_is_timed(self):
        for name, asked in (("a projections plugin that does not name its weights", {"facts": ()}),
                            ("switched off", {"env": "0"}), ("no round", {"widths": (None, None)})):
            with self.subTest(name):
                driver, did = self.settled(lambda tokens: (3.5, 3.3), **asked)
                self.assertEqual((driver.reads_ahead, did), (0, []))
                self.assertIsNone(self.decisions.settled("rounds", "read-ahead:greedy"))
        driver, did = self.settled(lambda tokens: (3.5, 9.9), env="1")
        self.assertEqual((driver.reads_ahead, did), (24, []))   # every round


@unittest.skipUnless(CUDA, "captured graphs need a CUDA device")
class LaunchTests(unittest.TestCase):
    def setUp(self):
        from crit_plugins.extensions import core_extension
        if core_extension("crit_graph_passes") is None:
            self.skipTest("Core's passes do not build here")

    def test_a_graph_that_reads_ahead_computes_what_the_pass_does(self):
        from crit_plugins import graphs

        class Projections:
            def weights(self, matrix):
                return [matrix]
        device = torch.device("cuda")
        weights = [torch.randn(1024, 1024, device=device) for _ in range(12)]   # 4 MB each
        x, out = torch.randn(1, 1024, device=device), torch.zeros(1, 1024, device=device)
        stream = graphs.capture_stream(device)

        def run():
            y = x
            for w in weights:
                y = torch.tanh(y @ w)
                read_ahead.product(Projections(), w)
            out.copy_(y)
        torch.mm(x, weights[0])
        run()
        expected = out.clone()
        for budget in (9 * MB, 64 * MB):
            with self.subTest(budget=budget):
                reads = read_ahead.Reads(device)
                reads.budget = budget
                launched = []
                add = reads.launch
                reads.launch = lambda graph, add=add: launched.append(add(graph))
                graph = graphs.new_graph(reads)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                    with reads:
                        run()
                self.assertEqual(launched, [len(plan([spans for _, spans in reads.products], budget, reads.module.SPANS))])
                self.assertGreater(launched[0], 0)
                for _ in range(3):
                    out.zero_()
                    torch.cuda.synchronize()
                    with torch.cuda.stream(stream):
                        graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
