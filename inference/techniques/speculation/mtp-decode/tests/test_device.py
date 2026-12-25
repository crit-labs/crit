"""mtp-decode's draft:device: copies from each round slot's token history on the device equal the host index's, round
after round, as the rounds' emitted tokens enter the histories on the device."""
import json
from pathlib import Path
import random

from crit_plugins.testing import PluginTestCase


def round_view(rows, width, mode, device, stops=1, counters=()):
    """A round view as Core's round driver gives one (crit_plugins.rounds.RoundView over its buffers)."""
    from crit_plugins.rounds import SpeculativeRounds
    return SpeculativeRounds(None, rows, width, device, stops=stops, counters=counters).view(rows, width, mode)


class DeviceCopyTests(PluginTestCase):
    def test_it_provides_draft_device(self):
        self.assertImplements()

    def test_device_copies_follow_the_host_index(self):
        torch = __import__("torch") if self.device() else None
        long = dict(dtype=torch.int64, device=self.device())
        for window, history, recall in ((2, 4, 0), (3, 6, 0), (3, 6, 48)):
            drafter = self.assemble(options={"window": window, "history_window": history, "capacity": 256,
                                             "recall": recall})["drafter"]
            rows, width, vocab = 3, 4, 5
            drafter.reserve(rows, width, vocab, self.device())
            rng = random.Random(window)
            if recall:   # past requests' texts, which recall holds before each new request's own
                for past in range(4):
                    drafter.start(("past", past), [rng.randrange(vocab) for _ in range(30)])
                    drafter.release(("past", past))
            view = round_view(rows, width, "greedy", self.device())
            for r in range(rows):
                prompt = [rng.randrange(vocab) for _ in range(rng.randrange(3, 40))]
                drafter.start(r, prompt)
                drafter.seed(r, prompt)
                view.frontier[r] = len(prompt) - 1
            for _ in range(25):
                drafter.draft(view)
                emitted = []
                for r in range(rows):
                    host = drafter.propose(r, width)["tokens"][1:]
                    got = view.drafts[r].tolist()
                    self.assertEqual(got, host + [-1] * (width - len(host)))
                    emitted.append(host[:rng.randrange(0, len(host) + 1)] + [rng.randrange(vocab)])
                view.emitted.fill_(-1)
                for r, tokens in enumerate(emitted):
                    view.emitted[r, :len(tokens)] = torch.tensor(tokens)
                    drafter.observe(r, tokens)
                view.n_emitted.copy_(torch.tensor([len(t) for t in emitted], **long))
                view.frontier += view.n_emitted
                drafter.commit_round(view)

    def test_a_round_is_captured_at_once(self):
        # captures:drafter: a copy from the history, and the commit that adds the round's tokens to it
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        drafter = self.assemble(options={"window": 2, "history_window": 4, "capacity": 256})["drafter"]
        drafter.reserve(2, 4, 50, "cuda")
        view = round_view(2, 4, "greedy", "cuda")
        for slot in range(2):
            drafter.seed(slot, [1, 2, 3, 4, 5, 1, 2])
            view.frontier[slot] = 6

        def round_():
            drafter.draft(view)
            drafter.commit_round(view)
            return view.drafts
        found, = self.assertCapturesAtOnce(round_)
        self.assertEqual(found.output.tolist(), [[3, 4, 5, 1]] * 2)

    def test_it_provides_draft_prediction(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] / "plugin.json").read_text(encoding="utf-8"))
        self.assertIn("draft:prediction", manifest["provides"])
        self.assertImplements()
        self.assertEqual(self.assemble()["drafter"].round_counters, ("prediction_drafted", "prediction_accepted"))

    def test_device_copies_of_a_predicted_reply_follow_the_host_index(self):
        """With a predicted reply the device ring and the host index hold the same text (prompt, prediction, the
        prompt's end again, outputs), so their copies agree round after round, with recall too; and the drafts the
        device counts as the prediction's are the ones copied from it."""
        torch = __import__("torch")
        long = dict(dtype=torch.int64, device=self.device())
        for window, history, recall in ((2, 4, 0), (3, 6, 0), (3, 6, 48)):
            drafter = self.assemble(options={"window": window, "history_window": history, "capacity": 512,
                                             "recall": recall})["drafter"]
            rows, width, vocab = 3, 4, 5
            drafter.reserve(rows, width, vocab, self.device())
            rng = random.Random(window)
            if recall:
                for past in range(4):
                    drafter.start(("past", past), [rng.randrange(vocab) for _ in range(30)])
                    drafter.release(("past", past))
            view = round_view(rows, width, "greedy", self.device())
            texts = []
            for r in range(rows):
                prompt = [rng.randrange(vocab) for _ in range(rng.randrange(3, 40))]
                predicted = [rng.randrange(vocab) for _ in range(rng.randrange(1, 50))]
                tokens = prompt + predicted[:1]   # the first output token, as the prediction has it
                drafter.start(r, tokens, predicted, outputs=1)
                drafter.seed(r, tokens, predicted, outputs=1)
                view.frontier[r] = len(tokens) - 1
                texts.append((prompt, predicted))
            sourced = 0
            for _ in range(25):
                drafter.draft(view)
                emitted = []
                for r in range(rows):
                    host = drafter.propose(r, width)["tokens"][1:]
                    self.assertEqual(view.drafts[r].tolist(), host + [-1] * (width - len(host)))
                    self.assertLessEqual(int(drafter.copies.sourced[r]), len(host))
                    sourced += int(drafter.copies.sourced[r])
                    emitted.append(host[:rng.randrange(0, len(host) + 1)] + [rng.randrange(vocab)])
                view.emitted.fill_(-1)
                for r, tokens in enumerate(emitted):
                    view.emitted[r, :len(tokens)] = torch.tensor(tokens)
                    drafter.observe(r, tokens)
                view.n_emitted.copy_(torch.tensor([len(t) for t in emitted], **long))
                view.frontier += view.n_emitted
                drafter.commit_round(view)
            self.assertGreater(sourced, 0)

    def test_the_first_round_copies_a_prediction_the_first_token_begins(self):
        torch = __import__("torch")
        drafter = self.assemble(options={"window": 3, "capacity": 256})["drafter"]
        drafter.reserve(2, 4, 50, self.device())
        view = round_view(2, 4, "greedy", self.device(), counters=drafter.round_counters)
        prompt, predicted = [9, 1, 2, 3], [20, 21, 22, 23, 24, 25]
        drafter.seed(0, prompt + [20], predicted, outputs=1)   # the reply began as predicted
        drafter.seed(1, prompt + [30], predicted, outputs=1)   # and otherwise
        view.frontier.fill_(4)
        drafter.draft(view)
        self.assertEqual(view.drafts.tolist(), [[21, 22, 23, 24], [-1] * 4])
        self.assertEqual(drafter.copies.sourced.tolist(), [4, 0])
        view.limit.fill_(4)
        view.n_emitted.copy_(torch.tensor([3, 1]))
        view.n_matched.copy_(torch.tensor([2, 0]))
        drafter.count_round(view)
        self.assertEqual(view.counter("prediction_drafted").tolist(), [4, 0])
        self.assertEqual(view.counter("prediction_accepted").tolist(), [2, 0])

    def test_a_prediction_keeps_its_head_where_the_ring_cannot_hold_it(self):
        drafter = self.assemble(options={"window": 2, "history_window": 4, "capacity": 128})["drafter"]
        drafter.reserve(1, 3, 500, self.device())
        view = round_view(1, 3, "greedy", self.device())
        prompt = list(range(100, 300))                 # longer than the ring
        predicted = list(range(300, 500))
        drafter.seed(0, prompt + [300], predicted, outputs=1)
        view.frontier[0] = len(prompt)
        drafter.draft(view)
        self.assertEqual(view.drafts[0].tolist(), [301, 302, 303])

    def test_an_unbound_slots_history_leaves_its_prediction_out_of_the_recall_store(self):
        torch = __import__("torch")
        drafter = self.assemble(options={"window": 3, "capacity": 256, "recall": 64})["drafter"]
        drafter.reserve(2, 2, 100, self.device())
        view = round_view(2, 2, "greedy", self.device())
        drafter.seed(1, [9, 1, 2, 3, 4], [4, 50, 51, 52], outputs=1)
        drafter.move(1, 0)
        view.frontier[0] = 4
        view.emitted.fill_(-1)
        view.emitted[0, :2] = torch.tensor([5, 6])
        view.n_emitted[0] = 2
        view.frontier[0] = 6
        drafter.commit_round(view)
        drafter.unbind(0)
        self.assertEqual(drafter.recall.texts[-1][1], (9, 1, 2, 3, 4, 5, 6))
        drafter.start("host", [9, 1, 2, 3, 4], [4, 50, 51, 52], outputs=1)
        drafter.observe("host", [5, 6])
        drafter.release("host")
        self.assertEqual(drafter.recall.texts[-1][1], (9, 1, 2, 3, 4, 5, 6))

    def test_an_unbound_slots_history_joins_the_recall_store(self):
        torch = __import__("torch") if self.device() else None
        drafter = self.assemble(options={"window": 3, "capacity": 256, "recall": 64})["drafter"]
        drafter.reserve(1, 2, 10, self.device())
        view = round_view(1, 2, "greedy", self.device())
        drafter.seed(0, [9, 1, 2, 3])
        view.frontier[0] = 3
        view.emitted.fill_(-1)
        view.emitted[0, :3] = torch.tensor([4, 5, 6])
        view.n_emitted[0] = 3
        view.frontier[0] = 6
        drafter.commit_round(view)
        drafter.unbind(0)
        self.assertEqual(drafter.recall.texts[-1][1], (9, 1, 2, 3, 4, 5, 6))
