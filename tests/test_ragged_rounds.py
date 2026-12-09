"""Ragged verify (crit_plugins.rounds' packed rounds): a packed round verifies only the columns each row drafts, and a
row's tokens do not depend on the packing. A packed driver emits exactly what the rectangular driver emits over the
same rows, greedy token for token and sampled with the same seeds under both draws (inverse and the race), through
chains, rows of mixed widths, rows that do not draft, held rows, forced and replay rows, the log-probability form and
truncations; a stateful model over packed rows emits what it emits over rectangular ones through slot moves; its
packed tables give each token its round slot, column and position; a part that cannot verify packed rows keeps the
rounds rectangular and is named; and the load width policy prices a packed round by its packed rows."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "inference" / "core" / "python"))
sys.path.insert(0, str(ROOT))
from test_device_drafting import DEVICE, HEAD, Head, Target, plugins, torch  # noqa: E402

WIDTHS = (0, 1, 2, 3, 4)
GRAPHS = DEVICE == "cuda"   # a GPU runs a packed round only from its captured graph (Rounds.launch)
# test_core_rounds' toy plugins of the verify's slots, each saying it verifies packed rows (packed:<slot>).
PACKED = {"toy-kv": ["packed:kv_cache"], "toy-attention": ["packed:attention"], "toy-projections": ["packed:projections"]}


def every_bucket(rows, widths):
    """Every packed total of every (rows, width): a packed round of exactly the columns its rows draft."""
    return {(r, w): list(range(r, r * (w + 1))) for r in range(1, rows + 1) for w in widths if w}


class PackedTarget(Target):
    """Test_device_drafting's toy target over a round's tokens as the batch gives them (rectangular or packed), its
    logits back as [rows][width + 1] (RoundBatch.unpack). It records each eager verify's (packed, tokens, columns)."""

    def __init__(self, vocab, seed):
        super().__init__(vocab, seed)
        self.seen = []

    def verify(self, view, batch):
        self.seen.append((batch.packed, batch.tokens, batch.rows * (batch.width + 1)))
        return batch.unpack(self.logits(batch.tokens_t, batch.positions_t))


@unittest.skipIf(torch is None, "torch is not installed")
class RoundBatchTests(unittest.TestCase):
    def test_a_packed_batch_gives_each_token_its_slot_column_and_position(self):
        from crit_plugins.device import RoundBatch
        batch = RoundBatch(4, 4, "cpu")
        columns = torch.arange(3 * 5).view(3, 5) + 100
        frontier = torch.tensor([10, 20, 30])
        batch.fill_packed(3, 4, frontier, columns, torch.tensor([2, 1, 5]), 8)
        self.assertTrue(batch.packed)
        self.assertEqual(batch.tokens, 8)
        self.assertEqual(batch.rows_t.tolist(), [0, 0, 1, 2, 2, 2, 2, 2])
        self.assertEqual(batch.column_t.tolist(), [0, 1, 0, 0, 1, 2, 3, 4])
        self.assertEqual(batch.positions_t.tolist(), [10, 11, 20, 30, 31, 32, 33, 34])
        self.assertEqual(batch.tokens_t.tolist(), [100, 101, 105, 110, 111, 112, 113, 114])
        self.assertEqual(batch.starts_t.tolist(), [0, 2, 3, 8])
        self.assertEqual(batch.counts_t.tolist(), [2, 1, 5])
        self.assertTrue(torch.equal(batch.columns_t, columns))
        values = torch.arange(8.0)[:, None].expand(8, 3)
        rect = batch.unpack(values)
        self.assertEqual(tuple(rect.shape), (3, 5, 3))
        self.assertEqual(rect[:, :, 0].tolist(), [[0, 1, 0, 0, 0], [2, 0, 0, 0, 0], [3, 4, 5, 6, 7]])
        self.assertTrue(torch.equal(batch.pack(rect), values))

    def test_a_full_batch_is_the_rectangular_round(self):
        from crit_plugins.device import RoundBatch
        packed, full = RoundBatch(2, 3, "cpu"), RoundBatch(2, 3, "cpu")
        columns, frontier = torch.arange(8).view(2, 4), torch.tensor([5, 9])
        packed.fill_packed(2, 3, frontier, columns, torch.tensor([4, 4]), 8)
        full.fill(2, 3, frontier, columns)
        for name in ("tokens_t", "positions_t", "rows_t"):
            self.assertTrue(torch.equal(getattr(packed, name), getattr(full, name)), name)
        self.assertEqual(packed.starts_t.tolist(), full.starts_t.tolist())
        self.assertIsNone(full.counts_t)
        self.assertTrue(torch.equal(full.unpack(torch.arange(8)), columns - columns + torch.arange(8).view(2, 4)))


@unittest.skipIf(torch is None, "torch is not installed")
class AllocationTests(unittest.TestCase):
    def driver(self, rows, widest=4, widths=None):
        from crit_plugins.rounds import SpeculativeRounds
        rounds = SpeculativeRounds(None, rows, widest, "cpu", widths=widths or WIDTHS[:widest + 1], packed=True)
        rounds.allowance[:rows] = 100
        return rounds

    def allocate(self, rounds, rows, width, total, widths, hold=(), allowance=None):
        rounds.draft_width[:rows] = torch.tensor(widths)
        rounds.hold[:rows] = torch.tensor([1 if r in hold else 0 for r in range(rows)])
        if allowance is not None:
            rounds.allowance[:rows] = torch.tensor(allowance)
        view = rounds.view(rows, width, "greedy")
        rounds._allocate(view, total)
        return view.counts.tolist(), view.limit.tolist()

    def test_each_row_packs_its_drafts_then_the_bucket_pads_in_slot_order(self):
        rounds = self.driver(4)
        # Widths 4, 0, 2, 1 at round width 4: 5 + 1 + 3 + 2 = 11 columns drafted.
        self.assertEqual(self.allocate(rounds, 4, 4, 11, [4, 0, 2, 1]), ([5, 1, 3, 2], [4, 0, 2, 1]))
        # A bucket of 13: the two spare columns go to the first row with room (row 1), kept as cut.
        self.assertEqual(self.allocate(rounds, 4, 4, 13, [4, 0, 2, 1]), ([5, 3, 3, 2], [4, 0, 2, 1]))
        # A held row and a finished one take one column each, whatever their widths.
        self.assertEqual(self.allocate(rounds, 3, 4, 7, [4, 4, 4], hold=(1,), allowance=[9, 9, 0]),
                         ([5, 1, 1], [4, 0, 0]))

    def test_a_bucket_below_the_drafted_columns_cuts_drafts_in_slot_order(self):
        rounds = self.driver(3)
        self.assertEqual(self.allocate(rounds, 3, 4, 6, [4, 4, 4]), ([4, 1, 1], [3, 0, 0]))

    def test_the_next_round_takes_the_cheapest_bucket_holding_what_its_rows_draft(self):
        rounds = self.driver(4)
        rounds.use_buckets(every_bucket(4, WIDTHS))
        rounds.allowance[:4] = 100
        rounds.row_width[:4] = torch.tensor([4, 0, 0, 1])   # each row's own width: what it drafts next
        rounds.width_table.fill_(4)
        rounds._narrow()
        rounds.host_bucket_table.copy_(rounds.next_bucket_table)
        self.assertEqual(rounds._total(4, 4), 5 + 1 + 1 + 2)
        self.assertEqual(rounds._total(2, 4), 6)
        self.assertEqual(rounds._total(1, 4), None)   # one row at its full width: the rectangular round
        rounds.start_row(1, 0, 0, 10)                 # a row bound between rounds: its row counts unpack
        self.assertEqual(rounds._total(4, 4), None)
        self.assertEqual(rounds._total(1, 4), None)

    def test_calibrated_times_choose_a_wider_bucket_where_it_is_cheaper(self):
        rounds = self.driver(2, widest=2, widths=(2,))
        rounds.rect_times = [[1.0], [3.0]]
        rounds.packed_times = {(2, 2, 2): 5.0, (2, 2, 4): 2.0}
        rounds.use_buckets({(2, 2): [2, 4]})
        self.assertTrue(bool(rounds.packed_timed))
        choice = rounds.packed_choice[1, 0].tolist()
        self.assertEqual(choice[:5], [1, 1, 1, 1, 1])   # totals 0 .. 4: the 4-token round, the cheapest
        self.assertEqual(choice[5:7], [-1, -1])         # 5, 6: only the rectangular round holds them


@unittest.skipIf(torch is None, "torch is not installed")
class PackedEqualsRectangularTests(unittest.TestCase):
    """The same rows through a rectangular and a packed driver: the same tokens, log-probabilities and draws."""

    PROMPTS = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]

    def decode(self, packed, mode, rules, counts, prompts=None, row_widths=None, hold=None, truncate=None,
               logprobs=0, follows=None, text=None, draw="inverse", policy=None, stops=(5,), vocab=40, graphs=GRAPHS):
        from crit_plugins.rounds import FixedWidth, Rounds
        prompts = prompts or self.PROMPTS[:len(counts)]
        widest = max(WIDTHS)
        assembly = plugins({"drafter": "greedy-head-drafter", "sampler": "token-sampling"},
                           {"token-sampling": {"draw": draw}}, facts=HEAD)
        target = PackedTarget(vocab, 21)
        head = Head(vocab, widest, 22).like(target, 1.2)
        rows = len(prompts)
        rounds = Rounds(target, assembly["sampler"], rows=rows, widest=widest, device=DEVICE,
                        drafter=assembly["drafter"], head=head, stops=2, vocabulary=vocab, sampled=mode == "sampled",
                        widths=WIDTHS, width_policy=policy() if policy else FixedWidth(3), packed=packed,
                        logprobs=logprobs, continuation=64 if follows else 0)
        self.assertEqual(rounds.packed, packed, rounds.packed_refused)
        if packed:
            rounds.use_buckets(every_bucket(rows, WIDTHS))
        if graphs:   # on a GPU a packed round runs from its graph only: every round of these rows, rectangular and packed
            for width in WIDTHS:
                rounds.capture(rows, width, mode)
                for total in rounds.buckets.get((rows, width), ()) if packed else ():
                    rounds.capture(rows, width, mode, total)
        sampler = assembly["sampler"]
        firsts = [sampler.select([target.host(p[-1], len(p) - 1)], dict(rules[r], position=0))[0]
                  for r, p in enumerate(prompts)]
        for slot, (prompt, rule) in enumerate(zip(prompts, rules)):
            follow = (follows or {}).get(slot)
            pending = text[0] if follow else firsts[slot]
            rounds.bind(slot, ("sequence", slot), len(prompt), pending, counts[slot] - 1,
                        len(prompt) + counts[slot] + widest + 1, stops=stops, params=rule,
                        tokens=list(prompt) + [pending], width=row_widths[slot] if row_widths else None,
                        logprobs=bool(logprobs), follow=follow, continuation=text if follow else ())
            firsts[slot] = pending
        outputs, scores = [[f] for f in firsts], [[] for _ in prompts]
        done = [len(o) >= c or o[-1] in stops for o, c in zip(outputs, counts)]
        for cycle in range(400):
            if all(done):
                break
            held = sorted({r for r in range(rows) if done[r]} | set(hold(cycle) if hold else ()))
            width = rounds.width(rows)
            rounds.launch(rows, width, mode, hold=held)
            found = rounds.read()
            if truncate and cycle in truncate:
                keep = [min(len(r["tokens"]), truncate[cycle]) for r in found]
                rounds.truncate(keep)
                found = [{**r, "tokens": r["tokens"][:k], "logprobs": r.get("logprobs", [])[:k]}
                         for r, k in zip(found, keep)]
            for r, result in enumerate(found):
                if r in held:
                    self.assertEqual(result["tokens"], [])
                    continue
                outputs[r] += result["tokens"]
                scores[r] += [round(v, 5) for v in result.get("logprobs", [])]
                done[r] = outputs[r][-1] in stops or len(outputs[r]) >= counts[r]
        return outputs, scores, rounds, target.seen

    def same(self, **case):
        rect = self.decode(False, **case)
        packed = self.decode(True, **case)
        self.assertEqual(packed[0], rect[0])
        self.assertEqual(packed[1], rect[1])
        if not GRAPHS:   # eager verifies only: a captured round's replays call no verify
            ran = [(t, full) for p, t, full in packed[3] if p]
            self.assertTrue(ran, "the packed driver ran packed rounds")
            self.assertTrue(any(t < full for t, full in ran), ("a packed round verified fewer columns", ran))
            self.assertTrue(all(not p for p, _, _ in rect[3]))
        telemetry = packed[2].telemetry()["rounds"]["packed"]
        self.assertGreater(telemetry["rounds"], 0)
        self.assertLess(telemetry["columns"], telemetry["full_columns"])
        return rect, packed

    GREEDY = [{"temperature": 0.0}] * 3
    SAMPLED = [{"temperature": 0.8, "top_k": 12, "seed": 3}, {"temperature": 1.0, "seed": 9},
               {"temperature": 1.1, "top_p": 0.9, "seed": 17, "stream": 1}]

    def test_chains_of_mixed_widths_and_rows_that_do_not_draft(self):
        for mode, rules in (("greedy", self.GREEDY), ("sampled", self.SAMPLED)):
            for widths in ([4, 0, 2], [0, 0, 1], [1, 4, 0]):
                with self.subTest(mode=mode, widths=widths):
                    self.same(mode=mode, rules=rules, counts=[40, 33, 37], row_widths=widths)

    def test_the_race_draw_emits_the_same_sampled_text_packed(self):
        for widths in ([4, 0, 2], None):
            with self.subTest(widths=widths):
                self.same(mode="sampled", rules=self.SAMPLED, counts=[40, 33, 37], row_widths=widths, draw="race")

    def test_held_rows_and_truncations(self):
        def hold(cycle):
            return (1,) if cycle % 3 == 1 else ()
        for mode, rules in (("greedy", self.GREEDY), ("sampled", self.SAMPLED)):
            with self.subTest(mode=mode):
                self.same(mode=mode, rules=rules, counts=[41, 37, 39], row_widths=[3, 0, 2], hold=hold,
                          truncate={2: 1, 5: 2, 9: 1})

    def test_the_log_probability_form_scores_the_same_tokens(self):
        for mode, rules in (("greedy", self.GREEDY), ("sampled", self.SAMPLED)):
            with self.subTest(mode=mode):
                rect, _ = self.same(mode=mode, rules=rules, counts=[30, 27, 33], row_widths=[4, 0, 1], logprobs=2)
                self.assertTrue(all(len(s) for s in rect[1]))

    def test_forced_and_replay_rows_ride_packed_rounds(self):
        text = [7, 3, 9, 1, 4, 4, 2, 8, 6, 0, 3, 3, 1, 9, 2, 7, 5, 8, 6, 1]
        self.same(mode="greedy", rules=self.GREEDY, counts=[30, len(text), len(text)], row_widths=[2, None, None],
                  follows={1: "forced", 2: "replay"}, text=text, stops=())

    def test_the_load_policy_decodes_the_same_text_in_packed_rounds(self):
        from crit_plugins.rounds import LoadWidth
        outputs, _, rounds, seen = self.decode(True, "greedy", self.GREEDY, [60, 41, 52],
                                               policy=lambda: LoadWidth(column_cost=0.02))
        plain, _, _, _ = self.decode(False, "greedy", self.GREEDY, [60, 41, 52], policy=lambda: LoadWidth(0, column_cost=0.02))
        self.assertEqual(outputs, plain)
        if GRAPHS:
            self.assertGreater(rounds.telemetry()["rounds"]["packed"]["rounds"], 0)
        else:
            self.assertTrue(any(p for p, _, _ in seen))


@unittest.skipIf(torch is None, "torch is not installed")
class StatefulModelTests(unittest.TestCase):
    """test_core_rounds' toy model, whose rows hash every token they take in order, over packed rows: its rounds emit
    what its rectangular rounds emit, through row moves, held rows and truncations."""

    def build(self, packed, rows=3, widest=4):
        from test_core_rounds import COUNTERS, ROUNDS_FACTS, USE, Parts, ToyDrafter, ToyHead, ToyModel, ToyPool, \
            ToySampler
        from crit_plugins.rounds import Rounds

        class Packed(ToyModel):
            def verify(self, view, batch):
                rows, cols = view.rows, view.width + 1
                self.batches.append((batch.packed, batch.tokens))
                self.start[:rows] = self.state[:rows]
                state = self.state[:rows].clone()
                column = batch.column_t if batch.packed else torch.arange(cols).repeat(rows)
                row = batch.rows_t
                for j in range(cols):
                    at = (column == j).nonzero().squeeze(1)
                    r = row.index_select(0, at)
                    state[r] = (state[r] * 31 + batch.tokens_t[at] * 17 + batch.positions_t[at] * 13 + 7) % 1_000_003
                    self.features[r, j] = state[r]
                logits = torch.zeros(len(row), 50)
                logits.scatter_(1, (self.features[row, column] % 50)[:, None], 10.0)
                return batch.unpack(logits)

        facts = {**ROUNDS_FACTS, **{k: ROUNDS_FACTS[k] + v for k, v in PACKED.items()}}
        model = Packed(rows, widest, "cpu")
        self.model, head, drafter = model, ToyHead(model), ToyDrafter()
        rounds = Rounds(model, ToySampler(), rows=rows, widest=widest, device="cpu", drafter=drafter, head=head,
                        pools=[ToyPool(rows, "cpu")], parts=Parts(USE, facts), counters=COUNTERS, packed=packed)
        self.assertEqual(rounds.packed, packed, rounds.packed_refused)
        if packed:
            rounds.use_buckets(every_bucket(rows, (widest,)))
        return rounds

    def run_rows(self, packed):
        rounds = self.build(packed)
        prompts, counts, widths = [[5, 6], [7, 8, 9], [1, 2, 3, 4]], [30, 26, 34], [0, 4, 1]
        outputs = []
        for slot, prompt in enumerate(prompts):
            first = self.model.prefill(slot, prompt)
            rounds.bind(slot, ("sequence", slot), len(prompt), first, counts[slot] - 1, capacity=128,
                        width=widths[slot])
            outputs.append([first])
        order = [0, 1, 2]   # the slot each sequence sits in
        for cycle in range(200):
            live = [i for i in range(3) if len(outputs[i]) < counts[i]]
            if not live:
                break
            if cycle == 6:   # the first sequence leaves early: the last one moves into its slot
                rounds.unbind(order[0])
                rounds.move(order[2], order[0])
                self.model.move(order[2], order[0])
                order = [None, 1, 0]
                counts[0] = len(outputs[0])
            rows = 1 + max(order[i] for i in range(3) if order[i] is not None)
            hold = [order[i] for i in range(3) if order[i] is not None and len(outputs[i]) >= counts[i]]
            if cycle % 4 == 2:
                hold = sorted(set(hold) | {order[1]})
            rounds.launch(rows, 4, hold=hold)
            found = rounds.read()
            if cycle in (3, 8):
                keep = [min(len(f["tokens"]), 1) for f in found]
                rounds.truncate(keep)
                found = [{**f, "tokens": f["tokens"][:k]} for f, k in zip(found, keep)]
            for i in range(3):
                if order[i] is not None and order[i] < rows:
                    outputs[i] += found[order[i]]["tokens"]
        return outputs, self.model.batches

    def test_a_stateful_model_emits_the_same_tokens_packed_through_moves_holds_and_truncations(self):
        rect, _ = self.run_rows(False)
        packed, batches = self.run_rows(True)
        self.assertEqual(packed, rect)
        self.assertTrue(any(p for p, _ in batches))


@unittest.skipIf(torch is None, "torch is not installed")
class RefusalTests(unittest.TestCase):
    def rounds(self, facts, objects=None, verifier=None, model=None):
        from test_core_rounds import ROUNDS_FACTS, USE, Parts, ToyDrafter, ToyHead, ToyModel, ToyPool, ToySampler
        from crit_plugins.rounds import Rounds
        model = model or ToyModel(2, 3, "cpu")
        return Rounds(model, ToySampler(), rows=2, widest=3, device="cpu", drafter=ToyDrafter(), head=ToyHead(model),
                      verifier=verifier, pools=[ToyPool(2, "cpu")],
                      parts=Parts(USE, {k: v + facts.get(k, []) for k, v in ROUNDS_FACTS.items()}, objects),
                      packed=True)

    def test_a_slot_without_rounds_packed_keeps_the_rounds_rectangular_and_is_named(self):
        every = PACKED
        self.assertTrue(self.rounds(every).packed)
        lacking = self.rounds({**every, "toy-attention": []})
        self.assertFalse(lacking.packed)
        self.assertEqual(len(lacking.packed_refused), 1)
        self.assertIn("toy-attention in attention does not provide packed:attention", lacking.packed_refused[0])
        facts = lacking.width_facts()["ragged_verify"]
        self.assertEqual((facts["on"], facts["refused"]), (False, lacking.packed_refused))
        self.assertIsNone(lacking._total(2, 3))

    def test_a_plugin_and_a_model_say_why_they_cannot_verify_packed_rows(self):
        from test_core_rounds import ToyModel
        every = PACKED

        class Kv:
            def round_problems(self, packed=False):
                return ["its pages are read on the host"] if packed else []

        class Old:
            def round_problems(self):
                return []

        refused = self.rounds(every, objects={"kv_cache": Kv(), "attention": Old()})
        self.assertFalse(refused.packed)
        self.assertEqual(refused.packed_refused,
                         ["toy-kv in kv_cache cannot verify packed rows as configured: its pages are read on the host"])

        class Model(ToyModel):
            def round_problems(self, packed=False):
                return ["a block reads rows x (width + 1)"] if packed else []

        named = self.rounds(every, model=Model(2, 3, "cpu"))
        self.assertEqual(named.packed_refused, ["toy-model (the model) cannot verify packed rows: a block reads rows x "
                                                "(width + 1)"])

    def test_trees_keep_their_own_packing(self):
        from test_core_rounds import ToyTree
        every = PACKED
        tree = self.rounds(every, verifier=ToyTree(2, "cpu"))
        self.assertFalse(tree.packed)
        self.assertIn("trees keep their own packing", tree.packed_refused[0])

    def test_round_problems_with_packed_names_the_slots(self):
        from test_core_rounds import ROUNDS_FACTS, USE, Parts
        from crit_plugins.rounds import packed_problems, round_problems
        parts = Parts(USE, ROUNDS_FACTS)
        uses = ["kv_cache", "attention", "projections"]
        self.assertEqual(round_problems(parts, uses), [])
        self.assertEqual(len(round_problems(parts, uses, packed=True)), 3)
        self.assertEqual(round_problems(parts, uses, packed=True), packed_problems(parts, uses))


@unittest.skipIf(torch is None, "torch is not installed")
class PackedPricingTests(unittest.TestCase):
    """The load policy over a packed driver: rows whose drafts land keep their depths, rows whose drafts fail cost
    one column, and a round stays below a cost step its calibrated times show."""

    def driver(self, rows=4, timed=None):
        from crit_plugins.rounds import LoadWidth, SpeculativeRounds
        policy = LoadWidth(column_cost=0.05)
        rounds = SpeculativeRounds(None, rows, 4, "cpu", widths=WIDTHS, width_policy=policy, packed=True)
        if timed is not None:
            rounds.rect_times = [[timed(r * (w + 1)) for w in WIDTHS] for r in range(1, rows + 1)]
            rounds.packed_times = {(r, w, t): timed(t) for (r, w), totals in every_bucket(rows, WIDTHS).items()
                                   for t in totals}
        rounds.use_buckets(every_bucket(rows, WIDTHS))
        rounds.allowance[:rows] = 100
        rounds.start["allowance"][:rows] = 100
        return rounds, policy

    def choose(self, rounds, policy, landing):
        """One round's observation with each slot's acceptance history (landing: True drafts that land, False ones
        that fail), its next widths and each row's own."""
        rows = len(landing)
        for r, lands in enumerate(landing):
            policy.row_reached[r] = 50.0
            policy.row_accepted[r] = 50.0 if lands else 0.0
        view = rounds.view(rows, 4, "greedy")
        rounds.n_matched[:rows] = torch.tensor([4 if lands else 0 for lands in landing])
        rounds._choose(view)
        rounds._narrow()
        return rounds.width_table.tolist(), policy.own.tolist(), rounds.draft_width.tolist()

    def test_rows_whose_drafts_fail_cost_one_column(self):
        rounds, policy = self.driver()
        table, own, drafted = self.choose(rounds, policy, [True, False, False, False])
        self.assertEqual(own, [4, 0, 0, 0])
        self.assertEqual(drafted, [4, 0, 0, 0])
        self.assertEqual(table[3], 4)
        rounds.host_bucket_table.copy_(rounds.next_bucket_table)
        self.assertEqual(rounds._total(4, 4), 5 + 1 + 1 + 1)

    def test_a_round_stays_below_its_measured_cost_step(self):
        # 10 a round plus 1 a column up to 8 columns, 30 past them: the rows' best round packs at most 8.
        rounds, policy = self.driver(timed=lambda total: 10.0 + total if total <= 8 else 30.0 + total)
        self.assertTrue(bool(rounds.packed_timed))
        _, own, _ = self.choose(rounds, policy, [True, True, False, False])
        self.assertLessEqual(sum(own) + 4, 8)
        self.assertGreater(sum(own), 0)
        untimed, policy = self.driver()
        _, more, _ = self.choose(untimed, policy, [True, True, False, False])
        self.assertEqual(more, [4, 4, 0, 0])


if __name__ == "__main__":
    unittest.main()
