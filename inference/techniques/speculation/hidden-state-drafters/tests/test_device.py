"""hidden-state-drafters' draft:device maps draft-vocabulary choices by d2t and learns and applies the confidence cut
on the device, round for round as its host form does."""
from crit_plugins.testing import PluginTestCase


def round_view(rows, width, mode, device, stops=1):
    """A round view as Core's round driver gives one (crit_plugins.rounds.RoundView over its buffers)."""
    from crit_plugins.rounds import SpeculativeRounds
    return SpeculativeRounds(None, rows, width, device, stops=stops).view(rows, width, mode)


FACTS = ["draft:head", "draft:head-device", "taps:hidden-states"]
SURE, UNSURE = [5.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.2, 0.0]


class Head:
    """The host test's head on the device: a 4-token draft vocabulary mapped to 10..13, sure of its first draft."""
    d2t = [10, 10, 10, 10]

    def __init__(self, torch, device):
        self.sure, self.unsure = torch.tensor(SURE, device=device), torch.tensor(UNSURE, device=device)

    def catch_up(self, view):
        pass

    def logits(self, depth, tokens, view, parents=None):
        return (self.sure if depth == 0 else self.unsure).expand(tokens.shape[0], 4).contiguous()

    def __call__(self, paths, rows=None):
        return [SURE if not p else UNSURE for p in paths]


class DeviceDraftTests(PluginTestCase):
    def test_it_provides_draft_device(self):
        self.assertImplements(self.assemble(facts=FACTS))

    def test_the_device_cut_learns_as_the_host_cut(self):
        torch = __import__("torch") if self.device() else None
        drafter = self.assemble(options={"cut_target": 0.8}, facts=FACTS)["drafter"]
        rows, width = 2, 3
        drafter.reserve(rows, width, 14, self.device())
        head = Head(torch, self.device())
        view = round_view(rows, width, "greedy", self.device())
        view.allowance.fill_(9)
        view.n_emitted.fill_(2)
        view.emitted[:, :2] = torch.tensor([10, 11])
        for r in range(rows):
            drafter.start(r, [4])
        for round_ in range(80):
            drafter.draft(view, head)
            self.assertEqual(view.drafts.tolist(), [drafter.propose(r, width, head)["tokens"][1:] for r in range(rows)],
                             round_)
            drafter.commit_round(view)
            drafter.commit_round(view)   # a truncation's second commit: the round counts once
            for r in range(rows):
                drafter.observe(r, [10, 11])
        self.assertEqual(view.drafts[0].tolist(), [10, -1, -1])

    def test_a_round_is_captured_at_once(self):
        # captures:drafter: the draft with its confidence cut, and the commit it learns at
        if self.device() != "cuda":
            self.skipTest("CUDA graphs")
        torch = __import__("torch")
        drafter = self.assemble(options={"cut_target": 0.8}, facts=FACTS)["drafter"]
        drafter.reserve(2, 3, 14, "cuda")
        head, view = Head(torch, "cuda"), round_view(2, 3, "greedy", "cuda")
        view.allowance.fill_(9)

        def round_():
            drafter.draft(view, head)
            drafter.commit_round(view)
            return view.drafts
        self.assertCapturesAtOnce(round_)

    def test_without_a_cut_no_round_computes_confidences(self):
        # Only the cut reads a round's confidences (its threshold in draft, its labels at the commit). Without one
        # (cut_target 0) a round keeps every draft, so it launches no FP64 softmax over the vocabulary a depth.
        import importlib
        from unittest import mock
        torch = __import__("torch")
        rows, width = 2, 3
        head = Head(torch, self.device())
        found = {}
        for target in (0.0, 0.8):
            drafter = self.assemble(options={"cut_target": target}, facts=FACTS)["drafter"]
            package = type(drafter).__module__.rpartition(".")[0]
            device_drafting = importlib.import_module(package + ".drafters.device_drafting")
            drafter.reserve(rows, width, 14, self.device())
            view = round_view(rows, width, "greedy", self.device())
            view.allowance.fill_(9)
            for r in range(rows):
                drafter.start(r, [4])
            with mock.patch.object(device_drafting, "confidences", wraps=device_drafting.confidences) as computed:
                drafter.draft(view, head)
                drafter.commit_round(view)
            found[target] = (view.drafts.tolist(), computed.call_count)
            self.assertEqual(view.drafts.tolist(), [drafter.propose(r, width, head)["tokens"][1:] for r in range(rows)])
        self.assertEqual(found[0.0], ([[10, 12, 12]] * rows, 0))        # every draft kept, nothing computed
        self.assertEqual(found[0.8][1], width)                          # the cut reads one a depth
