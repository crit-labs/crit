from crit_plugins.testing import PluginTestCase


class MTPDecodeTests(PluginTestCase):
    def test_it_has_the_drafter_interface(self):
        self.assertImplements()

    def test_it_copies_the_continuation_of_the_last_tokens(self):
        drafter = self.assemble(options={"window": 2})["drafter"]
        drafter.start(1, [7, 1, 2, 3, 4, 5, 9, 1, 2])
        proposal = drafter.propose(1, 3)
        self.assertEqual(proposal["tokens"], [2, 3, 4, 5])
        self.assertEqual(proposal["parents"], [-1, 0, 1, 2])
        drafter.observe(1, [3, 8])
        self.assertEqual(drafter.propose(1, 2)["tokens"], [8])   # no earlier continuation of (3, 8)

    def test_recall_copies_what_an_earlier_request_wrote_and_reset_forgets_it(self):
        # A past request wrote 4 5 6 7 8 after 1 2 3; a new request ending in 1 2 3 drafts that continuation from it.
        drafter = self.assemble(options={"window": 3, "recall": 64})["drafter"]
        drafter.start(1, [9, 1, 2, 3])
        drafter.observe(1, [4, 5, 6, 7, 8])
        drafter.release(1)
        drafter.start(2, [0, 0, 1, 2, 3])
        self.assertEqual(drafter.propose(2, 4)["tokens"], [3, 4, 5, 6, 7])
        drafter.release(2)
        drafter.reset_recall()
        drafter.start(3, [0, 0, 1, 2, 3])
        self.assertEqual(drafter.propose(3, 4)["tokens"], [3])
        # Off by default: no request sees another's text.
        plain = self.assemble(options={"window": 3})["drafter"]
        plain.start(1, [9, 1, 2, 3])
        plain.observe(1, [4, 5, 6])
        plain.release(1)
        plain.start(2, [0, 1, 2, 3])
        self.assertEqual(plain.propose(2, 3)["tokens"], [3])

    def test_the_recall_store_keeps_its_budget_and_picks_the_most_alike_texts(self):
        from crit_plugins.assemble import load_module
        store = load_module(self.registry()["mtp-decode"]).prompt_copy.RecallStore(16, window=2)
        store.add([1, 2, 3, 4, 5])
        store.add([7, 8, 9, 7, 8])
        store.add([1, 2, 6, 6])
        self.assertEqual(store.held, 14)
        self.assertEqual(store.recall([5, 1, 2], 9), (1, 2, 3, 4, 5, 1, 2, 6, 6))   # both share (1, 2), oldest first
        self.assertEqual(store.recall([5, 1, 2], 4), (1, 2, 6, 6))                  # within the budget
        self.assertEqual(store.recall([0, 0], 9), ())
        store.add(list(range(20, 30)))
        self.assertLessEqual(store.held, 16)
        self.assertEqual(store.recall([5, 1, 2], 9), (1, 2, 6, 6), "the oldest text left first")
