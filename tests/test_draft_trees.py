"""Host fixtures for draft-trees' reference: ancestor-closed kept sets, masks and depths, chains walking as greedy
speculation, emitted tokens that are always the target's, and compaction that keeps exactly the accepted rows."""
import importlib.util
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "cli"):   # crit.models mounts the model techniques (TreeHeadTests)
    sys.path.insert(0, str(ROOT / _folder))


def load():
    name = "crit_test_draft_trees_tree"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "inference" / "techniques" / "speculation" / "draft-trees" / "code" / "tree.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def random_drafter(seed, vocab=12):
    def rows(paths):
        out = []
        for path in paths:
            rng = random.Random(hash((seed,) + tuple(path)))
            out.append([rng.gauss(0, 2) for _ in range(vocab)])
        return out
    return rows


class TreeHeadTests(unittest.TestCase):
    """The models core's MTP head drafts trees (draft:head-tree): a model plugin whose layout has an MTP draft layer
    provides it, and the head's frontier entries, run as one pass of the MTP layer's own tree under ancestor masks,
    give each entry the logits of the chain along its path; a tree round's commit lays the accepted path's features
    where the next catch-up reads them."""

    def test_model_plugins_with_an_mtp_layer_provide_the_tree_head(self):
        import json
        manifest = lambda folder: json.loads((folder / "plugin.json").read_text(encoding="utf-8"))   # noqa: E731
        trees = manifest(ROOT / "inference" / "techniques" / "speculation" / "draft-trees")
        self.assertIn("draft:head-tree", trees["needs"])
        drafting = 0
        for folder in sorted((ROOT / "models" / "cache").glob("*/plugin.json")):
            plugin = manifest(folder.parent)
            layout = json.loads((folder.parent / "layout.json").read_text(encoding="utf-8"))
            mtp = (layout.get("draft") or {}).get("block", "mtp" if "draft" in layout else None) == "mtp"
            with self.subTest(plugin=plugin["id"]):
                self.assertTrue("draft:head-device" in plugin.get("provides", []) or "draft" not in layout)
                self.assertEqual("draft:head-tree" in plugin.get("provides", []), mtp)
                drafting += mtp
        self.assertTrue(drafting)

    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch")
        from crit.models import mounted
        import importlib
        package = mounted("eagle_drafter").__name__.rsplit(".", 2)[0]
        self.torch, self.model_module = torch, importlib.import_module(package + ".template.model")

    def fake(self, width=4, vocab=9):
        """A model whose MTP layer's rows read their ancestors as attention would: a row's hidden state is its input
        feature plus the terms of the positions before its batch (the pool: written by catch-ups and chains) and of
        its own column and the columns it may read (a chain's earlier ones, a tree's ancestors), each term its token's
        row turned by its rotary position."""
        torch = self.torch
        from types import SimpleNamespace
        g = torch.Generator().manual_seed(2)
        embed, phase = torch.randn(vocab, width, generator=g), torch.randn(11, width, generator=g)
        out_matrix = torch.randn(width, vocab, generator=g)
        pool = torch.zeros(1, 64, width)

        def mtp(tokens, features, batch):
            rows, cols = batch.rows, batch.width + 1
            writes = batch.positions_t.view(rows, cols)
            rope = getattr(batch, "tree_positions_t", None)
            rope = writes if rope is None else rope.view(rows, cols)
            parents = getattr(batch, "tree_parents_t", None)
            terms = embed[tokens.view(rows, cols)] * phase[rope % 11]
            for r in range(rows):
                pool[r, writes[r]] = terms[r]
            hidden = features.view(rows, cols, width).float().clone()
            for r in range(rows):
                start = int(batch.frontier_t[r])
                for c in range(cols):
                    seen = [c]
                    if parents is None:
                        seen = list(range(c + 1))
                    else:
                        a = c
                        while int(parents.view(rows, cols)[r, a]) >= 0:
                            a = int(parents.view(rows, cols)[r, a])
                            seen.append(a)
                    hidden[r, c] += pool[r, :start].sum(0) + terms[r, seen].sum(0)
            hidden = hidden.view(rows * cols, width)
            return hidden.to(torch.bfloat16), torch.tanh(hidden).to(torch.bfloat16)

        model = SimpleNamespace(torch=torch, device=torch.device("cpu"), hidden=width,
                                residual=SimpleNamespace(width=width), _mtp=mtp,
                                _logits_rows=lambda h, draft=False: h.float() @ out_matrix)
        return model

    def round(self, head, frontier, pending):
        torch = self.torch
        tokens = torch.zeros(1, head.cols, dtype=torch.int64)
        tokens[0, 0] = pending
        from types import SimpleNamespace
        view = SimpleNamespace(rows=1, frontier=torch.tensor([frontier]), catch_up_count=torch.tensor([1]),
                               catch_up_tokens=tokens, hold=torch.zeros(1, dtype=torch.int64))
        head.catch_up(view)
        return view

    def test_each_frontier_entry_drafts_the_chain_along_its_path(self):
        torch = self.torch
        model = self.fake()
        tree = self.model_module.MtpHead(model, 1, 6, trees=True)
        chain = self.model_module.MtpHead(model, 1, 6)
        for head in (tree, chain):
            head.features[0, 0] = torch.linspace(-1, 1, 4).to(torch.bfloat16)
        frontier, pending = 20, 3
        view = self.round(tree, frontier, pending)
        root = tree.logits(0, torch.tensor([[pending]]), view, parents=torch.tensor([[-1]]))
        first = tree.logits(1, torch.tensor([[5, 7]]), view, parents=torch.tensor([[0, 0]]))
        second = tree.logits(2, torch.tensor([[1, 2, 8]]), view, parents=torch.tensor([[0, 1, 1]]))
        paths = {(): root[0, 0], (5,): first[0, 0], (7,): first[0, 1], (5, 1): second[0, 0], (7, 2): second[0, 1],
                 (7, 8): second[0, 2]}
        for path, logits in paths.items():
            with self.subTest(path=path):
                view = self.round(chain, frontier, pending)
                found = chain.logits(0, torch.tensor([pending]), view)
                for depth, token in enumerate(path, 1):
                    found = chain.logits(depth, torch.tensor([token]), view)
                self.assertTrue(torch.allclose(found[0], logits, atol=1e-5), path)
        with self.assertRaisesRegex(ValueError, "at most the width"):
            tree.logits(3, torch.tensor([[1, 2, 3, 4]]), view, parents=torch.tensor([[0, 1, 2, 2]]))
        with self.assertRaisesRegex(ValueError, "drafts trees where"):
            chain.logits(1, torch.tensor([[5]]), view, parents=torch.tensor([[0]]))

    def test_a_tree_rounds_commit_lays_the_accepted_path_where_the_catch_up_reads(self):
        torch = self.torch
        from types import SimpleNamespace
        head = self.model_module.MtpHead(self.fake(), 2, 4, trees=True)
        hidden = torch.arange(2 * 5 * 4, dtype=torch.float32).view(2, 5, 4).to(torch.bfloat16)
        view = SimpleNamespace(rows=2, width=4, hold=torch.tensor([0, 1]),
                               tree_path=torch.tensor([[0, 3, 4, -1, -1], [0, -1, -1, -1, -1]]))
        before = head.features.clone()
        head.keep_features(view, hidden)
        self.assertTrue(torch.equal(head.features, before))   # the verify keeps them aside
        for _ in range(2):                                     # idempotent: a truncation commits again
            head.commit_round(view)
            self.assertTrue(torch.equal(head.features[0, :3], hidden[0, [0, 3, 4]]))
            self.assertTrue(torch.equal(head.features[1], before[1]))   # a held row keeps its features


class DraftTreeTests(unittest.TestCase):
    def test_trees_are_ancestor_closed_with_path_masks(self):
        m = load()
        for seed in range(30):
            candidates, tree = m.draft(random_drafter(seed), root=5, depth=4, branch=3, beam=3, nodes=1 + seed % 20)
            self.assertEqual(tree.tokens[0], 5)
            for i in range(1, tree.nodes):
                p = tree.parents[i]
                self.assertLess(p, i)
                self.assertEqual(tree.masks[i], tree.masks[p] | (1 << i))
                self.assertEqual(tree.depths[i], bin(tree.masks[i]).count("1") - 1)
            # every kept candidate's parent is kept (scores never grow along a path)
            kept = m.rank(candidates, range(len(candidates)), tree.nodes - 1)
            self.assertTrue(all(candidates[k].parent in kept or candidates[k].parent == -1 for k in kept))

    def test_nan_ranks_as_minus_infinity(self):
        m = load()
        nan = float("nan")
        self.assertEqual([t for t, _ in m.expand([nan] * 5, 3)], [0, 1, 2])
        self.assertTrue(all(s == float("-inf") for _, s in m.expand([nan] * 5, 3)))
        row = [nan, 1.0, nan, 3.0, 2.0]
        self.assertEqual([t for t, _ in m.expand(row, 3)], [3, 4, 1])
        self.assertTrue(all(s > float("-inf") for _, s in m.expand(row, 3)))
        # a drafter that only returns NaN rows drafts nothing: its candidates are never kept
        candidates, tree = m.draft(lambda paths: [[nan] * 6 for _ in paths], root=2, depth=3, branch=2, beam=2, nodes=5)
        self.assertEqual(tuple(tree.tokens), (2,))

    def test_walk_emits_only_target_tokens(self):
        m = load()
        rng = random.Random(4)
        for seed in range(50):
            _, tree = m.draft(random_drafter(seed), root=0, depth=3, branch=2, beam=2, nodes=9)
            predictions = [rng.randrange(12) for _ in range(tree.nodes)]
            emitted, path = m.accept(tree, predictions, remaining=6, stops=(11,))
            self.assertEqual(path[0], 0)
            # each emitted token is the prediction of the node before it on the path
            for i, token in enumerate(emitted):
                self.assertEqual(token, predictions[path[i]])
            for a, b in zip(path, path[1:]):
                self.assertEqual(tree.parents[b], a)
            self.assertLessEqual(len(emitted), 6)
            moves = m.compaction(path, len(emitted))
            rows = m.apply(list(range(tree.nodes)), moves)
            self.assertEqual(rows[:len(emitted)], path[:len(emitted)])

    def test_chains_walk_as_greedy_speculation(self):
        m = load()
        line = m.chain(9, [1, 2, 3, 4])
        self.assertEqual(line.masks, (1, 3, 7, 15, 31))
        self.assertEqual(m.accept(line, [1, 2, 3, 4, 8], remaining=9), ([1, 2, 3, 4, 8], [0, 1, 2, 3, 4]))
        self.assertEqual(m.accept(line, [1, 7, 0, 0, 0], remaining=9), ([1, 7], [0, 1]))
        self.assertEqual(m.accept(line, [1, 2, 3, 4, 8], remaining=2), ([1, 2], [0, 1, 2]))
        self.assertEqual(m.accept(line, [1, 2, 3, 4, 8], remaining=9, stops=(2,)), ([1, 2], [0, 1, 2]))
        with self.assertRaises(ValueError):
            m.accept(line, [1, 2], remaining=3)
        with self.assertRaises(ValueError):
            m.draft(random_drafter(0), root=0, depth=2, branch=2, beam=2, nodes=65)

    def test_draft_ranks_measure_what_a_wider_tree_would_accept(self):
        m = load()
        drafter, vocab, K, ranks = random_drafter(5), 12, 4, 3
        stats = m.DraftRanks(K, ranks)
        rng = random.Random(8)
        accepted_at, compared_at, cut = [0] * K, [0] * K, 0
        for trial in range(300):
            root = trial % vocab
            rows, path, drafts = [], [], []   # drafter paths are the tokens after the root
            for _ in range(K):   # a chain of the drafter's first choices
                rows.append(drafter([path])[0])
                drafts.append(m.expand(rows[-1], 1)[0][0])
                path.append(drafts[-1])
            # The target takes the draft or a token of rank 1 .. 5 in the drafter's row.
            predictions = [m.expand(r, 6)[0 if rng.random() < 0.6 else rng.randrange(1, 6)][0] for r in rows] + [0]
            # Every third round has a smaller output allowance, so some end on the allowance with nothing rejected.
            emitted, walk = m.accept(m.chain(root, drafts), predictions, remaining=K + 1 if trial % 3 else 1 + trial % K)
            matched = len(walk) - 1
            for d in range(matched):
                accepted_at[d] += 1
                compared_at[d] += 1
            if len(emitted) > matched and matched < K:
                compared_at[matched] += 1   # the correction's position was compared
            cut += len(emitted) == matched
            stats.record(rows, predictions, matched, len(emitted))
            # At position 0 a one-level tree of width w holds the target's token exactly when its rank is below w.
            for width in range(1, 6):
                _, tree = m.draft(drafter, root=root, depth=1, branch=width, beam=1, nodes=width + 1)
                held = m.accept(tree, [predictions[0]] + [0] * width, remaining=2)[1] != [0]
                self.assertEqual(held, m.draft_rank(rows[0], predictions[0]) < width)
        self.assertEqual([stats.counts[d][0] for d in range(K)], accepted_at)
        self.assertEqual([stats.reached(d) for d in range(K)], compared_at)
        self.assertGreater(cut, 0)   # rounds cut off by their allowance occurred and compared nothing past their drafts
        for d in range(K):
            shares = [stats.covered(d, w) for w in range(1, ranks + 2)]
            self.assertEqual(shares, sorted(shares))
            self.assertEqual(shares[-1], 1.0 if stats.reached(d) else 0.0)
        self.assertGreater(stats.counts[0][ranks], 0)   # ranks >= 3 land in the last column
        with self.assertRaises(ValueError):
            m.DraftRanks(0, 1)
        with self.assertRaises(ValueError):
            stats.record(rows, predictions, 1, 3)   # at most one token past the accepted drafts


if __name__ == "__main__":
    unittest.main()
