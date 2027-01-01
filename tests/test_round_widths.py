"""Draft widths chosen round by round (crit_plugins.rounds: FixedWidth, StepWidth, RateWidth): each round's width is
picked among the driver's captured widths from the rounds before it, on the device inside the round, and the choice
never changes what a row emits: greedy rounds emit plain greedy decoding at any policy, sampled rounds are the host
forms' rounds at the widths they ran (so the law is the rejection rule's at every width) and keep the target's law
over many seeds, eagerly and replayed from CUDA graphs."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "inference" / "core" / "python"))
sys.path.insert(0, str(ROOT))
from test_device_drafting import DEVICE, GRAPHS, HEAD, Head, Target, host_decode, plugins, torch  # noqa: E402

WIDTHS = (1, 2, 3, 4, 6)


def driver(rows, policy, widths=WIDTHS, widest=None):
    from crit_plugins.rounds import SpeculativeRounds
    rounds = SpeculativeRounds(None, rows, widest or max(widths), DEVICE, widths=widths, width_policy=policy)
    rounds.start["allowance"][:rows] = 100
    return rounds


def judge(rounds, width, matched, hold=(), allowance=None):
    """One round's acceptance as the policy reads it inside a round: rows of n_matched, held rows, start allowance."""
    rows = len(matched)
    view = rounds.view(rows, width, "greedy")
    rounds.n_matched[:rows] = torch.tensor(matched)
    rounds.hold[:rows] = torch.tensor([1 if r in hold else 0 for r in range(rows)])
    if allowance is not None:
        rounds.start["allowance"][:rows] = torch.tensor(allowance)
    rounds._choose(view)
    rounds.hold.zero_()
    return rounds.width_table.tolist()


@unittest.skipIf(torch is None, "torch is not installed")
class PolicyTests(unittest.TestCase):
    def test_the_step_policy_steps_one_width_up_after_a_round_that_kept_every_draft_and_down_after_fewer(self):
        from crit_plugins.rounds import StepWidth
        rounds = driver(2, StepWidth(start=3))
        self.assertEqual(rounds.width(1), 3)
        self.assertEqual(judge(rounds, 3, [3, 3]), [4, 4])
        self.assertEqual(judge(rounds, 4, [4, 2]), [3, 3], "one row kept fewer: down")
        self.assertEqual(judge(rounds, 3, [3, 0], hold=(1,)), [4, 4], "a held row is not judged")
        self.assertEqual(judge(rounds, 4, [4, 0], allowance=[100, 3]), [6, 6], "nor a row whose allowance ran out")
        self.assertEqual(judge(rounds, 6, [6, 6]), [6, 6], "the widest stays")
        self.assertEqual(judge(rounds, 1, [0, 0]), [1, 1], "the narrowest stays")
        self.assertEqual(judge(rounds, 2, [0, 0], hold=(0, 1)), [1, 1], "a round of held rows changes nothing")
        self.assertEqual(judge(rounds, 5, [5, 5]), [1, 1], "a width outside the policy's changes nothing")
        rounds.width_table[1] = -1   # a row count native rounds leave to step()
        self.assertEqual(judge(rounds, 1, [1, 1]), [2, -1])

    def test_a_band_between_down_and_up_keeps_the_width(self):
        from crit_plugins.rounds import StepWidth
        rounds = driver(4, StepWidth(start=3, up=0.95, down=0.5))
        self.assertEqual(judge(rounds, 3, [3, 3, 3, 2]), [3] * 4, "11 of 12 kept: in the band")
        self.assertEqual(judge(rounds, 3, [3, 3, 3, 3]), [4] * 4)
        self.assertEqual(judge(rounds, 4, [1, 1, 2, 3]), [3] * 4, "7 of 16 kept: down")

    def test_the_rate_policy_widens_with_acceptance_narrows_without_and_weighs_each_row_counts_cost(self):
        from crit_plugins.rounds import RateWidth
        policy = RateWidth(decay=0.9, column_cost=0.02)
        rounds = driver(2, policy)
        self.assertEqual(rounds.width(1), 1)
        for _ in range(30):
            table = judge(rounds, 6, [6, 6])
        self.assertEqual(table, [6, 6], "every draft kept: the widest pays")
        self.assertGreater(float(policy.rates()[-1]), 0.9)
        for _ in range(60):
            table = judge(rounds, 6, [0, 0])
        self.assertEqual(table, [1, 1], "drafts rejected at once: the narrowest")
        for _ in range(60):
            table = judge(rounds, 6, [4, 4])
        self.assertIn(table[0], (3, 4, 6))
        # Rounds of two rows past two drafts that cost ten times as much: a narrower width for two rows than for one.
        policy.set_costs([[1.0 + 0.02 * (w + 1) for w in WIDTHS], [1.0, 1.0, 10.0, 10.0, 10.0]])
        table = judge(rounds, 6, [4, 4])
        self.assertLess(table[1], table[0])
        with self.assertRaises(ValueError):
            policy.set_costs([[1.0] * len(WIDTHS)])

    def test_calibrated_costs_are_fitted_so_timing_noise_cannot_swap_two_widths(self):
        # Two loads timed widths 2, 4 and 6 at nearly the same cost, noise swapping 4 and 6; the fit keeps the order
        # a round's columns give (cost grows with width) and the same table up to the noise.
        from crit_plugins.rounds import fitted_costs
        inf = float("inf")
        first = fitted_costs([[19.0, 20.4, 20.2], [21.0, inf, 23.0]], [2, 4, 6])
        second = fitted_costs([[19.1, 20.1, 20.5], [21.0, inf, 23.0]], [2, 4, 6])
        for table in (first, second):
            self.assertLessEqual(table[0][0], table[0][1])
            self.assertLessEqual(table[0][1], table[0][2])
            self.assertEqual(table[1][1], inf)
        self.assertAlmostEqual(first[0][2], second[0][2], delta=0.3)
        self.assertEqual(fitted_costs([[7.0, inf, inf]], [2, 4, 6]), [[7.0, inf, inf]])

    def test_rounds_are_timed_in_turn_on_a_device_they_warmed(self):
        # A device that runs slowly for its first 0.3 s of work (an idle GPU's clocks): timed one after the other from
        # the first replay on, the round timed first would read 12 ms for its 8. Warmed first and timed in turn,
        # every round reads its own time, and a slow stretch in the middle reaches all of them alike.
        from crit_plugins.rounds import times_in_turn
        own = {"narrow": 8.0, "middle": 9.0, "wide": 10.0}
        now, calls = [0.0], []

        def span(key):
            slow = 1.5 if now[0] < 0.3 or 0.6 <= now[0] < 0.63 else 1.0
            now[0] += own[key] * slow / 1000
            calls.append((key, now[0]))
            return own[key] * slow
        found = times_in_turn(own, span, trials=5, warm=0.5, clock=lambda: now[0])
        self.assertEqual(found, own)
        timed = [key for key, _ in calls[-15:]]
        self.assertEqual(timed, list(own) * 5)   # in turn, not one round's trials after another's
        self.assertGreaterEqual(calls[-16][1], 0.5)   # nothing timed before the warm-up's time has passed
        self.assertEqual(times_in_turn([], span, 5), {})
        self.assertEqual(times_in_turn(["wide"], span, trials=1, warm=0.0, clock=lambda: now[0]), {"wide": 10.0})

    def test_a_drafter_whose_experts_miss_is_timed_against_no_drafts(self):
        from crit_plugins.rounds import draft_widths
        self.assertEqual(draft_widths("auto", [], 7), ("fixed", [7]))
        self.assertEqual(draft_widths("auto", ["1", "3"], 7), ("fixed", [1, 3, 7]))
        self.assertEqual(draft_widths("auto", [], 7, misses=True), ("load", [0, 7]))
        self.assertEqual(draft_widths("auto", ["3"], 7, misses=True), ("load", [0, 3, 7]))
        self.assertEqual(draft_widths("fixed", [], 7, misses=True), ("fixed", [7]), "a stated policy stands")

    def test_policies_take_only_the_drivers_widths_and_name_themselves(self):
        from crit_plugins.rounds import FixedWidth, StepWidth, width_policy
        self.assertEqual(driver(1, None).width(1), 6, "fixed at the widest by default")
        self.assertEqual(driver(1, FixedWidth(2)).width(1), 2)
        for policy in (FixedWidth(5), StepWidth(start=5)):
            with self.assertRaises(ValueError):
                driver(1, policy)
        with self.assertRaises(ValueError):
            driver(1, None, widths=(2, 9), widest=8)
        self.assertIsInstance(width_policy("step", up=1.0), StepWidth)
        with self.assertRaises(ValueError):
            width_policy("random")
        rounds = driver(1, StepWidth())
        self.assertEqual(rounds.width_facts(), {"draft_widths": list(WIDTHS), "width_policy": "step"})


def loaded(rows, policy, frontier=10, widths=WIDTHS):
    """A driver whose first `rows` rows decode (allowance left) at `frontier`, as the load policy reads them."""
    rounds = driver(rows, policy, widths)
    rounds.allowance[:rows] = 100
    rounds.frontier[:rows] = frontier
    rounds.start["frontier"][:rows] = frontier
    return rounds


@unittest.skipIf(torch is None, "torch is not installed")
class LoadPolicyTests(unittest.TestCase):
    def test_each_row_is_judged_by_its_own_acceptance(self):
        # Two rows, one whose drafts always land and one whose drafts never do: each gets its own width, and the
        # round's width is the one that pays for both (the landing row's tokens beat the failing row's columns).
        from crit_plugins.rounds import LoadWidth, RateWidth
        policy = LoadWidth(decay=0.9, column_cost=0.02)
        rounds = loaded(2, policy)
        for _ in range(40):
            table = judge(rounds, 6, [6, 0])
        self.assertEqual(policy.row_widths(), [6, 1])
        rates = policy.row_rates()
        self.assertGreater(float(rates[0, -1]), 0.9)
        self.assertLess(float(rates[1, 0]), 0.2)
        self.assertEqual(table[1], 6, "one row's six tokens a round outweigh the other's wasted columns")
        # The pooled policy sees half its drafts land and settles lower for one row than the landing row asks.
        pooled = RateWidth(decay=0.9, column_cost=0.02)
        other = loaded(2, pooled)
        for _ in range(40):
            judge(other, 6, [6, 0])
        self.assertEqual(policy.row_widths()[0], 6)
        self.assertLess(float(pooled.rates()[-1]), float(rates[0, -1]))

    def test_a_new_request_in_a_slot_starts_from_the_pooled_rate_and_moves_follow_the_row(self):
        from crit_plugins.rounds import LoadWidth
        policy = LoadWidth(decay=0.9, column_cost=0.02)
        rounds = loaded(2, policy)
        for _ in range(40):
            judge(rounds, 6, [6, 0])
        failing = policy.row_rates()[1].clone()
        rounds.move(1, 0)
        self.assertTrue(torch.equal(policy.row_rates()[0], failing))
        self.assertTrue(torch.equal(policy.row_reached[1], torch.zeros_like(policy.row_reached[1])))
        rounds.start_row(0, 10, 3, 50)
        fresh = policy.row_rates()[0]
        self.assertTrue(torch.allclose(fresh, policy.rates()[:1].expand_as(fresh)), "the pooled first-draft rate")

    def test_round_times_learned_online_narrow_the_rounds_of_a_deep_context_only(self):
        # Rounds at a deep context take three times their table cost past width 2: the policy learns it in that
        # context bucket and narrows there, while a short context keeps the width its acceptance earns.
        from crit_plugins.rounds import LoadWidth, context_bucket
        policy = LoadWidth(decay=0.9, column_cost=0.02, cost_decay=0.8)
        deep = 1 << 17
        rounds = loaded(1, policy, frontier=deep)
        for _ in range(30):
            judge(rounds, 6, [4])
        start = list(rounds.width_table.tolist())
        self.assertIn(start[0], (4, 6))
        for width in WIDTHS:
            rounds.round_ms = torch.tensor([3.0 if width > 2 else 1.0], dtype=torch.float64, device=DEVICE) \
                * policy.costs[0, WIDTHS.index(width)]
            for _ in range(6):
                judge(rounds, width, [min(4, width)])
        self.assertEqual(rounds.width_table.tolist(), [2])
        corrections = policy.corrections()
        here, short = int(context_bucket(torch.tensor([deep]))), int(context_bucket(torch.tensor([10])))
        self.assertGreater(float(corrections[here, 0, -1]), 2.0)
        # A bucket never timed inherits one overall factor, the same at every width: its choice is its acceptance's.
        self.assertTrue(torch.allclose(corrections[short, 0], corrections[short, 0, :1].expand(len(WIDTHS))))
        rounds.round_ms = None
        rounds.frontier[:1] = 10
        rounds.start["frontier"][:1] = 10
        self.assertEqual(judge(rounds, 6, [4]), start)

    def test_corrections_are_one_until_rounds_are_timed_and_shrink_toward_their_neighbours(self):
        from crit_plugins.rounds import LoadWidth
        policy = LoadWidth()
        rounds = loaded(2, policy)
        self.assertTrue(torch.equal(policy.corrections(), torch.ones_like(policy.corrections())))
        policy.correct(2, 6, 5, float(policy.costs[1, -1]) * 2.0)
        factors = policy.corrections()
        self.assertGreater(float(factors[5, 1, -1]), float(factors[5, 1, 0]))
        self.assertGreater(float(factors[5, 1, 0]), float(factors[5, 0, 0]))
        self.assertGreater(float(factors[5, 0, 0]), float(factors[9, 0, 0]))
        self.assertGreater(float(factors[9, 0, 0]), 1.0)
        policy.correct(2, 5, 5, 99.0)   # a width the driver never captured: nothing learned
        self.assertTrue(torch.equal(policy.corrections(), factors))
        self.assertEqual(rounds.width_facts()["width_policy"], "load")

    def serve(self, rounds, times, matched, count):
        """`count` judged rounds of one row at the widths the policy asks for, each taking its width's time and
        landing `matched` drafts: the widths they ran at."""
        ran = []
        for _ in range(count):
            width = rounds.width_table.tolist()[0]
            rounds.round_ms = torch.tensor([times[width]], dtype=torch.float64, device=DEVICE)
            judge(rounds, width, [min(matched, width)])
            ran.append(width)
        return ran

    def misjudged(self, **options):
        """A policy whose calibration priced a drafting round at four plain ones (Qwen3.8-Flash-Next's, whose experts
        are offloaded)."""
        from crit_plugins.rounds import LoadWidth
        policy = LoadWidth(**options)
        rounds = loaded(1, policy, widths=(0, 3))
        policy.set_costs([[9.3, 37.0]])
        return policy, rounds

    def test_a_trial_finds_the_drafts_a_wrong_calibration_priced_out(self):
        from crit_plugins.rounds import TRIALS
        times = {0: 17.0, 3: 33.0}   # what served rounds take
        _, rounds = self.misjudged()
        self.assertEqual(set(self.serve(rounds, times, 3, 300)), {0}, "without trials it never drafts to find out")
        policy, rounds = self.misjudged(**TRIALS)
        ran = self.serve(rounds, times, 3, 300)
        self.assertEqual(ran[:16], [0] * 8 + [3] * 8)
        self.assertGreater(ran.count(3), 260, "all but the trials of no drafts")
        self.assertAlmostEqual(float(policy.costs[0, 1]), 33.0, places=6)

    def test_a_width_that_loses_its_trials_is_tried_ever_more_rarely(self):
        _, rounds = self.misjudged(trial=8, again=64, rarest=256)
        ran = self.serve(rounds, {0: 17.0, 3: 70.0}, 1, 1200)
        starts = [i for i, w in enumerate(ran) if w == 3 and ran[i - 1] == 0]
        gaps = [b - a for a, b in zip(starts, starts[1:])]
        self.assertEqual(gaps, sorted(gaps))
        self.assertGreaterEqual(gaps[-1], 256)
        self.assertLess(ran.count(3), 80)
        after = self.serve(rounds, {0: 17.0, 3: 20.0}, 3, 600)
        self.assertGreater(after[-200:].count(3), 180, "a text where drafting pays wins its next trial")

    def test_a_few_rejected_rounds_do_not_end_drafting_that_pays(self):
        from crit_plugins.rounds import TRIALS
        times = {0: 12.0, 3: 25.0}
        _, rounds = self.misjudged(**TRIALS)
        self.serve(rounds, times, 3, 100)
        self.serve(rounds, times, 0, 3)
        self.assertGreaterEqual(self.serve(rounds, times, 2, 60).count(3), 52, "at most one trial of no drafts")

    def test_a_round_without_drafts_forgets_no_acceptance_under_trials(self):
        policy, rounds = self.misjudged(trial=8)
        self.serve(rounds, {0: 17.0, 3: 33.0}, 3, 20)
        before = policy.rates().clone()
        judge(rounds, 0, [0])
        self.assertTrue(torch.equal(policy.rates(), before))

    def test_without_a_device_clock_no_round_is_timed(self):
        from crit_plugins.rounds import LoadWidth, RoundClock
        rounds = driver(1, LoadWidth())
        if not RoundClock.available(DEVICE):
            self.assertIsNone(rounds.round_ms)
        self.assertFalse(RoundClock.available("cpu"))


def policies():
    from crit_plugins.rounds import FixedWidth, LoadWidth, RateWidth, StepWidth
    return {"fixed": FixedWidth(3), "step": StepWidth(start=2), "rate": RateWidth(column_cost=0.02),
            "load": LoadWidth(column_cost=0.02)}


@unittest.skipIf(torch is None, "torch is not installed")
class DecodeTests(unittest.TestCase):
    """Rounds through Core's round driver at the widths a policy chose, against the host forms at those widths."""

    def decode(self, graphs, mode, rules, policy, prompts, counts, stops=(5,), vocab=40, head_weight=1.2):
        from crit_plugins.rounds import Rounds
        widest = max(WIDTHS)
        assembly = plugins({"drafter": "greedy-head-drafter", "verifier": "chain-verifier", "sampler": "token-sampling"},
                           facts=HEAD)
        target = Target(vocab, 21)
        head = Head(vocab, widest, 22).like(target, head_weight)
        rows = len(prompts)
        rounds = Rounds(target, assembly["sampler"], rows=rows, widest=widest, device=DEVICE,
                        drafter=assembly["drafter"], head=head, verifier=assembly["verifier"], stops=2,
                        vocabulary=vocab, sampled=mode == "sampled", widths=WIDTHS, width_policy=policy)
        if graphs:
            for width in WIDTHS:
                rounds.capture(rows, width, mode)
        sampler = assembly["sampler"]
        firsts = [sampler.select([target.host(p[-1], len(p) - 1)], dict(rules[r], position=0))[0]
                  for r, p in enumerate(prompts)]
        for slot, (prompt, rule) in enumerate(zip(prompts, rules)):
            rounds.bind(slot, ("sequence", slot), len(prompt), firsts[slot], counts[slot] - 1,
                        len(prompt) + counts[slot] + widest + 1, stops=stops, params=rule,
                        tokens=list(prompt) + [firsts[slot]])
        outputs = [[f] for f in firsts]
        done = [len(o) >= c or o[-1] in stops for o, c in zip(outputs, counts)]
        ran = [[] for _ in prompts]
        for _ in range(400):
            if all(done):
                break
            held = [r for r in range(rows) if done[r]]
            width = rounds.width(rows)
            rounds.launch(rows, width, mode, hold=held)
            for r, result in enumerate(rounds.read()):
                if r in held:
                    continue
                ran[r].append(width)
                outputs[r] += result["tokens"]
                done[r] = outputs[r][-1] in stops or len(outputs[r]) >= counts[r]
        return outputs, (assembly, target, head, prompts, firsts, counts, rules, stops), ran, rounds

    PROMPTS = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]

    @unittest.skipUnless(DEVICE == "cuda", "calibrating times captured rounds on a GPU")
    def test_calibrated_round_costs_are_a_recorded_decision_a_reopen_replays(self):
        # The round times a rate policy weighs are a measured decision: a warm load's are recorded with the package,
        # and a reopen (another process, another context) weighs the recorded table without timing a round.
        import tempfile
        from unittest import mock
        from crit_plugins import decisions
        from crit_plugins.rounds import RateWidth, Rounds
        assembly = plugins({"drafter": "greedy-head-drafter", "verifier": "chain-verifier", "sampler": "token-sampling"},
                           facts=HEAD)
        target = Target(40, 21)
        head = Head(40, max(WIDTHS), 22).like(target, 1.2)

        def opened():
            policy = RateWidth(column_cost=0.02)
            rounds = Rounds(target, assembly["sampler"], rows=2, widest=max(WIDTHS), device=DEVICE,
                            drafter=assembly["drafter"], head=head, verifier=assembly["verifier"], stops=2,
                            vocabulary=40, widths=WIDTHS, width_policy=policy)
            for rows in (1, 2):
                for width in WIDTHS:
                    rounds.capture(rows, width, "greedy")
            return rounds, policy

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.json"
            self.addCleanup(decisions.use_record, None)
            decisions.use_record(None)
            decisions.use_record(None)          # a warm load (the process's second): its measurement is recorded
            rounds, policy = opened()
            measured = rounds.calibrate("greedy")
            self.assertEqual(decisions.settled("rounds", "width-costs:greedy")["source"], "measured")
            self.assertTrue(all(v > 0 for row in measured for v in row))
            decisions.write(path)
            decisions.use_record(path)
            again, policy = opened()
            with mock.patch.object(Rounds, "_time_rounds", side_effect=AssertionError("timed a round")):
                self.assertEqual(again.calibrate("greedy"), measured)
            self.assertEqual(decisions.settled("rounds", "width-costs:greedy")["source"], "recorded")
            self.assertTrue(torch.allclose(policy.costs, policy.costs.new_tensor(measured)))

    def test_greedy_rounds_emit_plain_greedy_decoding_at_every_policy(self):
        # Three rows, and one (its rounds narrower than the widest write a strided slice of the predictions).
        for prompts, counts in ((self.PROMPTS, [60, 41, 52]), (self.PROMPTS[:1], [60])):
            rules = [{"temperature": 0.0}] * len(prompts)
            for (name, policy), graphs in ((p, g) for p in policies().items() for g in GRAPHS):
                outputs, host, ran, rounds = self.decode(graphs, "greedy", rules, policy, prompts, counts)
                plain = host_decode(*host[:6], [[0]] * len(prompts), host[6], host[7], {}, {})
                with self.subTest(policy=name, graphs=graphs, rows=len(prompts)):
                    self.assertEqual(outputs, plain)
                    by_width = rounds.telemetry()["drafts"]["rounds_by_width"]
                    self.assertEqual(sum(by_width.values()), max(len(r) for r in ran))
                    if name == "fixed":
                        self.assertEqual(set(by_width), {"3"})
                    elif not getattr(policy, "timed", False):
                        self.assertGreater(len(by_width), 1, ("the policy chose more than one width", by_width))
                    # a timed policy (load) chooses by the toy's round times on this device, which may keep one
                    # width for the whole decode: its outputs are still plain greedy decoding's

    def test_sampled_rounds_are_the_host_forms_rounds_at_the_widths_they_ran(self):
        rules = [{"temperature": 0.8, "top_k": 12, "seed": 3}, {"temperature": 1.0, "seed": 9},
                 {"temperature": 1.1, "top_p": 0.9, "seed": 17, "stream": 1}]
        counts = [40, 33, 37]
        for name, policy in policies().items():
            for graphs in GRAPHS:
                outputs, host, ran, rounds = self.decode(graphs, "sampled", rules, policy, self.PROMPTS, counts)
                with self.subTest(policy=name, graphs=graphs):
                    self.assertEqual(outputs, host_decode(*host[:6], ran, host[6], host[7], {}, {}))
                    if name != "fixed":
                        self.assertGreater(len({w for r in ran for w in r}), 1)

    def test_sampled_rounds_keep_the_targets_law_whatever_widths_the_batch_chose(self):
        """64 rows of different seeds a decode, 3 tokens each after a fixed first one, widths chosen by the step
        policy from the whole batch's acceptance: the 3-token sequences' frequencies against the target's law
        (chi-square, cells of expected count 5 or more merged)."""
        from crit_plugins.rounds import StepWidth
        vocab, rows, runs, prompt, first = 5, 64, 24, [1, 2], 3
        target = Target(vocab, 31)
        seen = {}
        for run in range(runs):
            rules = [{"temperature": 1.0, "seed": 1000 * run + r} for r in range(rows)]
            outputs = self.law_decode(target, rows, rules, prompt, first, StepWidth(start=1))
            for o in outputs:
                seen[tuple(o)] = seen.get(tuple(o), 0) + 1
        law = self.target_law(target, prompt, first, 3)
        n = rows * runs
        cells = sorted(law, key=law.get, reverse=True)
        chi, pooled_p, pooled_seen, dof = 0.0, 0.0, 0, -1
        for cell in cells:
            expected = n * law[cell]
            if expected >= 5:
                chi += (seen.get(cell, 0) - expected) ** 2 / expected
                dof += 1
            else:
                pooled_p, pooled_seen = pooled_p + law[cell], pooled_seen + seen.get(cell, 0)
        if n * pooled_p >= 5:
            chi += (pooled_seen - n * pooled_p) ** 2 / (n * pooled_p)
            dof += 1
        # Wilson-Hilferty: the chi-square quantile at p = 0.001 (z = 3.09).
        bound = dof * (1 - 2 / (9 * dof) + 3.09 * math.sqrt(2 / (9 * dof))) ** 3
        self.assertLess(chi, bound, (chi, dof))

    def law_decode(self, target, rows, rules, prompt, first, policy):
        from crit_plugins.rounds import Rounds
        widths = (1, 2, 3)
        assembly = plugins({"drafter": "greedy-head-drafter", "verifier": "chain-verifier",
                            "sampler": "token-sampling"}, facts=HEAD)
        head = Head(target.table.shape[0], 3, 7).like(target, 1.5)
        rounds = Rounds(target, assembly["sampler"], rows=rows, widest=3, device=DEVICE, drafter=assembly["drafter"],
                        head=head, verifier=assembly["verifier"], stops=1, vocabulary=target.table.shape[0],
                        sampled=True, widths=widths, width_policy=policy)
        for slot in range(rows):
            rounds.bind(slot, slot, len(prompt), first, 3, len(prompt) + 8, params=rules[slot],
                        tokens=list(prompt) + [first])
        outputs = [[] for _ in range(rows)]
        for _ in range(8):
            if all(len(o) >= 3 for o in outputs):
                break
            rounds.launch(rows, rounds.width(rows), "sampled", hold=[r for r in range(rows) if len(outputs[r]) >= 3])
            for r, result in enumerate(rounds.read()):
                outputs[r] += result["tokens"]
        return outputs

    @staticmethod
    def target_law(target, prompt, first, count):
        """The target's law of the `count` tokens after `first` (at position len(prompt)), temperature 1."""
        law = {(): 1.0}
        for step in range(count):
            grown = {}
            for path, p in law.items():
                token = path[-1] if path else first
                row = torch.tensor(target.host(token, len(prompt) + step), dtype=torch.float64)
                probabilities = torch.softmax(row, 0).tolist()
                for t, q in enumerate(probabilities):
                    grown[path + (t,)] = p * q
            law = grown
        return law


if __name__ == "__main__":
    unittest.main()
