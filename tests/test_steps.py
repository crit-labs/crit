"""Core's prompt-step budget (crit_plugins.steps): a prompt chunk's rows by the position it starts at, within the
run's bound, learned from the steps the engine runs (the load's calibration only the first guess)."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))

from crit_plugins.steps import (CHUNK, CHUNKS, CORE, GRACE, QUANTUM, SECONDS, STALL, StepBudget, Steps,  # noqa: E402
                                chosen_chunk)  # noqa: E402


def fit(timings):
    """The calibration's fit for three steps (a model plugin's, model-template's rows.fit without the bytes)."""
    (r1, _), (r2, _), (_, p) = sorted(timings, key=lambda k: (k[1], k[0]))
    t1, t2, t3 = timings[(r1, 0)], timings[(r2, 0)], timings[(r2, p)]
    b = max(0.0, (t3 - t2) / (r2 * p))
    a = max(0.0, (t2 - t1) / (r2 - r1) - b * (r1 + r2))
    return {"c": max(0.0, t1 - a * r1 - b * r1 * r1), "a": a, "b": b}


class SpanTests(unittest.TestCase):
    def test_spans_are_the_longest_within_the_bound_at_each_position(self):
        costs = fit({(128, 0): 0.02, (512, 0): 0.06, (512, 200_000): 0.9})
        spans = StepBudget(512, prior=costs, seconds=0.5)
        for position in (0, 50_000, 120_000, 200_000):
            found = spans.rows(position)
            self.assertEqual(found % QUANTUM, 0)
            self.assertLessEqual(spans.predicted(found, position), 0.5)
            if found < 512:
                self.assertGreater(spans.predicted(found + QUANTUM, position), 0.5)
        self.assertEqual(spans.rows(0), 512)
        self.assertLess(spans.rows(200_000), 512)
        self.assertEqual(spans.stop(1000), 1000 + spans.rows(1000))

    def test_a_prefill_s_seconds_are_its_chunks_predictions_at_their_depths(self):
        # What a prompt cache weighs a restore against: the chunks rows() spans from `start` to `stop`, each predicted
        # at its own depth (deeper chunks cost more, b), times the ratio the steps there taught.
        costs = {"c": 0.01, "a": 1e-4, "b": 1e-9}
        spans = StepBudget(512, prior=costs, seconds=10.0)
        expected = sum(spans.predicted(512, p) for p in range(0, 4096, 512)) + spans.predicted(100, 4096)
        self.assertAlmostEqual(spans.prefill_seconds(0, 4196), expected)
        self.assertGreater(spans.prefill_seconds(20_000, 21_000), spans.prefill_seconds(0, 1000))
        spans.ran(512, 0)
        spans.observe(2 * spans.predicted(512, 0))     # the engine's steps took twice what the fit said
        self.assertAlmostEqual(spans.prefill_seconds(0, 512), 2 * spans._form(512, 0))
        self.assertIsNone(StepBudget(512).prefill_seconds(0, 512), "no calibration predicts nothing")

    def test_a_span_leaves_the_room_s_bytes_and_one_without_a_calibration_is_the_chunk(self):
        costs = {"c": 0.001, "a": 1e-5, "b": 0.0}
        self.assertEqual(StepBudget(64, prior=costs, seconds=10.0, room=40 << 20, per_row=1 << 20).rows(0), 32)
        self.assertEqual(StepBudget(64).rows(10 ** 6), 64)

    def test_a_steps_fixed_bytes_are_counted_once_not_a_row(self):
        # Qwen3.8-27B's calibration: at the short step's bytes a row, a 1,024-row chunk was taken for 1,174 MB where it
        # takes 480: the step arena was sized for it, and with less free the chunks were cut
        from crit_plugins.steps import bytes_of, fit
        timings = {(256, 0): 0.0761, (1024, 0): 0.1033, (1024, 200_992): 0.7671}
        costs = fit(timings, {256: 293_601_280, 1024: 480_247_808})
        held = bytes_of(costs)
        spans = StepBudget(1024, prior=costs, seconds=10.0, room=800e6, **held)
        self.assertAlmostEqual(spans.bytes(256) / 293_601_280, 1, places=3)
        self.assertAlmostEqual(spans.bytes(1024) / 480_247_808, 1, places=3)
        self.assertEqual(spans.rows(0), 1024)
        self.assertEqual(StepBudget(1024, prior=costs, seconds=10.0, room=300e6, **held).rows(0), 256)
        self.assertEqual(spans.rows_in(spans.bytes(512) + 1), 512)
        self.assertEqual(spans.rows_in(1 << 20), 0)
        # a record from before the fixed part was measured, and peaks that show none, keep the most a row took
        old = {k: costs[k] for k in ("c", "a", "b", "m")}
        self.assertEqual(bytes_of(old), {"per_row": costs["m"], "fixed": 0.0, "row": costs["m"]})
        self.assertEqual(spans.per_row, costs["m"])              # the most a row took, which older plugins read
        self.assertNotIn("f", fit(timings, {256: 256 << 20, 1024: 1024 << 20}))
        self.assertNotIn("f", fit(timings, {1024: 480_247_808}))
        self.assertEqual(chosen_chunk({**costs, "c": 0.0, "a": 0.0, "b": 0.0}, 4096, room=4 << 30), 2048)

    def test_where_no_span_meets_the_bound_spans_are_the_ones_that_prefill_fastest(self):
        fixed = {"c": 0.6, "a": 2e-4, "b": 0.0}
        spans = StepBudget(1024, prior=fixed, seconds=0.5, deepest=200_000)
        self.assertEqual([spans.rows(p) for p in (0, 100_000, 200_000)], [1024, 1024, 1024])
        self.assertIn("0.60 s of it whatever its span", spans.facts()["over_budget"])
        staged = {"c": 0.45, "a": 4.8e-4, "b": 0.0}
        self.assertEqual(SECONDS, 0.75 * GRACE)
        self.assertEqual((StepBudget(1024, prior=staged, seconds=SECONDS).rows(0),
                          StepBudget(1024, prior=staged, seconds=0.5).rows(0)), (608, 96))


class LoopTests(unittest.TestCase):
    """The budget follows what the engine's steps take: a calibration that underestimates the deep steps (zeroed KV,
    a cache that held more at load) is corrected by the steps that ran past the bound."""

    def serve(self, spans, truth, position, steps=12):
        for _ in range(steps):
            rows = spans.rows(position)
            spans.ran(rows, position)
            spans.observe(truth(rows, position))
        return spans.rows(position)

    def test_deep_steps_that_take_longer_than_the_calibration_said_shrink_their_spans(self):
        prior = {"c": 0.05, "a": 2e-4, "b": 1e-9}            # the load's guess: 0.25 s for 1,024 rows at 200k
        def truth(rows, position):                            # what the steps take: three times the depth cost
            return 0.05 + 2e-4 * rows + 3e-9 * rows * (position + rows)
        spans = StepBudget(1024, prior=prior, seconds=SECONDS, deepest=200_000)
        self.assertEqual(spans.rows(200_000), 1024)            # the guess: the whole chunk fits
        found = self.serve(spans, truth, 200_000)
        self.assertLess(found, 1024)
        self.assertLessEqual(truth(found, 200_000), SECONDS * 1.05)   # the steps end within the bound again
        self.assertGreater(spans.over_bound, 0)
        self.assertGreater(spans.facts()["ratios"][200_000 // 8192 * 8192], 1.0)
        self.assertEqual(spans.rows(0), 1024)                  # shallow steps still take the whole chunk

    def test_spans_whose_boundaries_change_bits_stay_the_calibration_s_and_count_what_overran(self):
        prior = {"c": 0.05, "a": 2e-4, "b": 1e-9}
        spans = StepBudget(1024, prior=prior, seconds=SECONDS, adaptive=False)
        before = spans.rows(200_000)
        self.serve(spans, lambda rows, position: 2.0, 200_000)
        self.assertEqual((spans.rows(200_000), spans.costs, spans.ratios), (before, prior, {}))
        self.assertEqual(spans.over_bound, 12)

    def test_no_span_is_predicted_past_the_gpu_watchdog_even_where_spans_keep_their_calibration(self):
        # One engine build ran a 2,048-row prompt step at a 200k context under WSL that passed Windows' 2 s GPU
        # watchdog (TDR): the GPU was lost until the machine restarted. Its spans kept the calibration's chunk; the
        # steps that ran deeper each took relatively longer than the form said.
        prior = {"c": 0.05, "a": 2e-4, "b": 1e-9}             # the load's guess: 0.87 s for 2,048 rows at 200k
        def truth(rows, position):                            # what they take: the depth cost growing with depth
            return 0.05 + 2e-4 * rows + 1e-9 * rows * (position + rows) * (1 + position / 25_000)
        spans = StepBudget(2048, prior=prior, seconds=SECONDS, adaptive=False, limit=1.5)
        calibrated = StepBudget(2048, prior=prior, seconds=SECONDS, adaptive=False).rows(199_000)
        self.assertEqual(spans.rows(199_000), calibrated)      # nothing ran yet: the calibration's span
        position = 0
        while position < 200_000:                              # one prompt, chunk after chunk
            rows = spans.rows(position)
            spans.ran(rows, position)
            took = truth(rows, position)
            self.assertLess(took, 2.0, f"a step at {position:,} took {took:.2f} s")   # never past the watchdog
            spans.observe(took)
            position += rows
        self.assertLess(spans.rows(199_000), calibrated)
        self.assertLessEqual(truth(spans.rows(199_000), 199_000), 1.5 * 1.05)
        self.assertEqual(spans.rows(0), 2048)                  # shallow steps keep the whole chunk
        facts = spans.facts()
        self.assertEqual(facts["limit_seconds"], 1.5)
        self.assertGreater(facts["guarded"], 0)
        self.assertEqual(spans.ratios, {})                     # the calibration's spans, not adapted, elsewhere
        # Without a limit (a host without a watchdog) the same prompt keeps the calibration's chunk all the way.
        unguarded = StepBudget(2048, prior=prior, seconds=SECONDS, adaptive=False)
        unguarded.ran(2048, 190_000)
        unguarded.observe(truth(2048, 190_000))
        self.assertEqual(unguarded.rows(199_000), calibrated)
        self.assertNotIn("limit_seconds", unguarded.facts())

    def test_a_short_chunk_teaches_neither_the_spans_nor_the_guard(self):
        # Qwen3.8-27B's first warm request, 8 tokens, took 0.64 s on a first start, 8 times their form: the guard then
        # cut every chunk past 40,000 tokens, down to 160 rows at 180,000. A long prompt's last 8 did the same later.
        for adaptive in (False, True):
            spans = StepBudget(1024, prior={"c": 0.077, "a": 2e-5, "b": 3.2e-9}, seconds=SECONDS, adaptive=adaptive,
                               limit=1.5)
            before = [spans.rows(p) for p in range(0, 200_000, 8192)]
            spans.ran(8, 0)
            spans.observe(0.6447)
            spans.ran(8, 199_616)
            spans.observe(1.8)
            self.assertEqual([spans.rows(p) for p in range(0, 200_000, 8192)], before)
            self.assertEqual((spans.observed, spans.over_bound, spans.seen, spans.ratios), (2, 1, {}, {}))
            spans.ran(8, 190_000)                              # beside a whole chunk the step is judged
            spans.ran(1024, 180_000)
            spans.observe(2.4)
            self.assertLess(spans.rows(199_000), before[-1])

    def test_the_guard_carries_a_growing_ratio_to_depths_not_run_yet(self):
        spans = StepBudget(1024, prior={"c": 0.0, "a": 0.0, "b": 1e-9}, limit=1.5)
        self.assertEqual(spans.guard_ratio(100_000), 1.0)
        spans.seen = {0: 1.0, 2: 2.0}                          # 1x at depth 0, 2x at 16k
        self.assertEqual(spans.guard_ratio(16_384), 2.0)
        self.assertAlmostEqual(spans.guard_ratio(24 * 8192), 13.0)   # the line carried on to 196k
        spans.seen = {0: 2.0, 2: 1.0}                          # relatively faster deeper: the most seen
        self.assertEqual(spans.guard_ratio(24 * 8192), 2.0)

    def test_cores_budgets_take_the_hosts_watchdog(self):
        from unittest.mock import patch
        from crit_core import machine
        with patch.dict("os.environ", {machine.WATCHDOG_ENV: "2"}):
            self.assertEqual(Steps().budget(512).limit, 1.5)
            self.assertIsNone(Steps().budget(512, limit=None).limit)
        with patch.dict("os.environ", {machine.WATCHDOG_ENV: "off"}):
            self.assertIsNone(Steps().budget(512).limit)

    def test_a_step_of_a_pass_counts_the_units_it_ran(self):
        prior = {"c": 0.0, "a": 1e-3, "b": 0.0}               # a chunk through every layer: 1 ms a row
        spans = StepBudget(512, prior=prior, seconds=SECONDS, units=48)
        spans.ran(512, 0, units=4)                             # four layers of the chunk in this step
        spans.observe(4 * 512e-3 / 48 * 2)                     # twice what the form says for four layers
        self.assertAlmostEqual(spans.ratio(0), 2.0)

    def test_the_engine_s_steps_tell_every_budget_and_a_step_without_chunks_teaches_nothing(self):
        steps = Steps()
        first = steps.budget(256, prior={"c": 0.1, "a": 1e-4, "b": 0.0})
        steps.observe(0.5)                                     # no chunk ran: nothing learned
        self.assertEqual(first.observed, 0)
        first.ran(256, 0)
        steps.observe(0.9)
        self.assertEqual((first.observed, first.over_bound), (1, 1))

    def test_a_gpu_step_is_judged_by_its_own_work_not_by_what_waited_before_it(self):
        # Qwen3.8-27B's 14,336-token prompt: 13 steps returned with their work queued and the last waited 0.55 s for
        # all of it, 4 times its own 0.135 s. By the host's clock that taught the guard to cut every later prompt's
        # deep chunks to 416 rows.
        gpu = {"now": 0.0, "done": 0.0}

        class Event:
            def __init__(self):
                self.at = gpu["now"]

            def query(self):
                return self.at <= gpu["done"]

            def elapsed_time(self, other):
                return 1e3 * (other.at - self.at)
        steps = Steps(device="cuda:0")
        steps._event = Event
        spans = steps.budget(1024, prior={"c": 0.082, "a": 3e-5, "b": 3.2e-9}, adaptive=False, limit=1.5)
        before = [spans.rows(p) for p in range(0, 200_000, 8192)]
        for k in range(14):
            steps.begin_step(1024)
            spans.ran(1024, k * 1024)
            gpu["now"] += 0.135                                # the step's work, queued behind the others'
            if k == 13:
                gpu["done"] = gpu["now"]
            steps.observe(0.552 if k == 13 else 0.001)
            self.assertEqual(spans.observed, 14 if k == 13 else 0)
        self.assertLess(max(spans.seen.values()), 1.5)
        self.assertAlmostEqual(spans.slowest, 0.135)
        self.assertEqual([spans.rows(p) for p in range(0, 200_000, 8192)], before)
        steps.begin_step(1024, score=True)                     # a score is no prompt step
        self.assertIsNone(steps._begun)
        hosts = Steps(device="cpu")                            # no GPU: the host's clock, at once
        first = hosts.budget(256, prior={"c": 0.1, "a": 1e-4, "b": 0.0})
        hosts.begin_step(256)
        first.ran(256, 0)
        hosts.observe(0.9)
        self.assertEqual((first.observed, first.slowest), (1, 0.9))


class StepPlanTests(unittest.TestCase):
    """Core's step plan (Steps): the lanes, the waiting places, a step's bound and the activation reserve are Core's,
    the model's options their bounds, the caller's cap over both; Core calibrates the spans as the plugin's decision."""

    def test_lanes_and_waiting_places_are_cores_within_the_bounds_and_the_cap(self):
        from crit_plugins.steps import LANES, PENDING
        self.assertEqual((Steps().lanes(), Steps().pending()), (LANES, PENDING))
        self.assertEqual((Steps().lanes(8), Steps().pending(5)), (8, 5))   # the model's bound where it names one
        capped = Steps(max_concurrent_requests=5)
        self.assertEqual((capped.lanes(8), capped.pending(4, 5)), (5, 0))
        self.assertEqual(Steps(max_concurrent_requests=6).pending(4, 4), 2)
        self.assertEqual(Steps(max_concurrent_requests=1).lanes(4), 2)     # every engine batches: Core's runtime caps

    def test_a_steps_bound_is_at_most_cores(self):
        self.assertEqual((Steps().seconds(None), Steps().seconds(0), Steps().seconds(5.0)), (SECONDS, SECONDS, SECONDS))
        self.assertEqual(Steps().seconds(0.25), 0.25)
        from crit_plugins.steps import ACTIVATIONS
        self.assertEqual((Steps().activations(), Steps().activations(1 << 20)), (ACTIVATIONS, 1 << 20))

    def test_core_chooses_the_longest_chunk_that_fits_the_stall_and_the_memory(self):
        costs = {"c": 0.045, "a": 3.7e-5, "b": 0.0, "m": 100_000.0}
        self.assertEqual(chosen_chunk(costs, 4096), 4096)
        self.assertEqual(chosen_chunk(costs, 2048), 2048)                      # no longer than the model takes
        self.assertEqual(chosen_chunk({**costs, "a": 2e-4}, 4096), 1024)       # 0.25 s; 2,048 would take 0.45 s
        self.assertEqual(chosen_chunk({**costs, "a": 1.0}, 4096), CHUNK)       # none fits: the shortest
        self.assertEqual(chosen_chunk(costs, 4096, memory=8 << 30), 2048)      # 409 MB of an 8 GiB device is too much
        self.assertEqual(chosen_chunk(costs, 4096, memory=32 << 30, room=1 << 30), 2048)
        self.assertEqual(chosen_chunk(costs, 300), 300)
        self.assertLess(STALL, SECONDS)

    def test_a_pass_takes_the_longer_chunk_its_timed_passes_and_the_memory_are_worth(self):
        from crit_plugins import policy
        from crit_plugins.steps import chosen_pass, passed_chunks
        costs, ran = {"c": 1.0, "a": 1e-4, "b": 0.0, "m": 100_000.0}, []

        def passes(seconds, unit=0.02):
            def run(chunk, tokens):
                ran.append((chunk, tokens))
                return seconds[chunk], unit
            return run

        def taken(*args, **kw):
            return chosen_pass(costs, passed_chunks(costs, *args, **kw))
        times = {512: 3.0, 1024: 2.2, 2048: 1.6, 4096: 1.57}
        self.assertEqual(taken(passes(times), 4096, 4096), 2048)                # 4,096 rows compute it 5 % faster only
        self.assertEqual(ran, [(c, 4096) for c in CHUNKS])                      # but every length is timed
        self.assertEqual(taken(passes({**times, 1024: 2.9}), 4096, 4096), 2048)   # past one that gave nothing
        # beside the experts' second on the link a gain of half the computing is 5 % of the pass, and it counts
        self.assertEqual(taken(passes({512: 1.2, 1024: 1.14, 2048: 1.1, 4096: 1.1}), 4096, 4096), 2048)
        ran.clear()                                                             # a chunk past the memory is not run
        self.assertEqual(taken(passes(times), 4096, 4096, memory=8 << 30), 2048)
        self.assertEqual(taken(passes(times), 4096, 4096, memory=4 << 30), 1024)
        self.assertNotIn((4096, 4096), ran)
        self.assertEqual(taken(passes(times, STALL * 2), 4096, 4096), 512)   # a cancel's wait
        self.assertEqual(taken(passes(times), 4096, 1024), 1024)             # the model's most

        # the calibration records them, and the step arena holds the chunk taken, not the longer one it timed
        class Memory:
            most = {"decode": 5}

        def measure():
            Memory.most["prompt"] = 2048 * 50_000
            return {"timings": [[512, 0, 1.2], [2048, 0, 1.3], [2048, 8192, 1.4]],
                    "peaks": [[512, 512 * 50_000], [2048, 2048 * 50_000]]}
        steps = Steps(memory=Memory())
        slow = {**times, 2048: 2.15, 4096: 2.15}
        with policy.Policy(load=2).active():
            budget = steps.calibrated("a-model", 4096, key={"shape": 1}, measure=measure, chosen=True,
                                      passes=(passes(slow), 4096))
        self.assertEqual((budget.chunk, Memory.most), (1024, {"decode": 5, "prompt": 1024 * 50_000}))

    def test_a_chunk_is_the_configurations_or_cores(self):
        self.assertEqual([Steps().chunk(b) for b in (768, CORE, None)], [768, CHUNKS[-1], CHUNKS[-1]])
        self.assertEqual((Steps().chunk(CORE, least=True), Steps().chunk(2048, least=True)), (CHUNK, 2048))
        # pools that hold every row of a chunk for each sequence: the longest whose rows past CHUNK they hold cheaply
        self.assertEqual([Steps().chunk(CORE, held=h) for h in (0, 50_000, 100_000, 400_000, 10_000_000)],
                         [4096, 4096, 2048, 1024, CHUNK])
        self.assertEqual(Steps().chunk(2048, held=10_000_000), 2048)

    def test_a_calibration_step_that_stalls_is_run_again(self):
        from crit_plugins.steps import chosen_chunk, fit, repeated
        def timed(*seconds):
            left = list(seconds)
            return repeated(lambda: left.pop(0)), len(left)
        self.assertEqual(timed(0.402, 0.033, 0.032, 9), (0.032, 1))
        self.assertEqual(timed(0.032, 0.033, 9), (0.032, 1))
        self.assertEqual(timed(8, 7, 6, 5, 4, 3, 2, 1, 9), (1, 1))   # never the same twice: bounded
        # one stalled short step had settled the shortest chunk
        costs = lambda short: fit({(512, 0): short, (2048, 0): 0.119, (2048, 206112): 0.127}, {512: 151e6, 2048: 434e6})
        self.assertEqual([chosen_chunk(costs(s), 4096) for s in (0.402, 0.033)], [512, 4096])

    def test_the_chosen_chunk_is_recorded_with_the_spans_and_a_pinned_ones_record_stays_apart(self):
        from crit_plugins import policy
        rooms = []

        def measure():
            rooms.append(1)
            return {"timings": [[512, 0, 0.06], [2048, 0, 0.12], [2048, 8192, 0.13]], "peaks": [[2048, 2048 * 50_000]]}
        with policy.Policy(load=2).active():
            steps = Steps()
            pinned = steps.calibrated("a-model", 4096, key={"shape": 1}, measure=measure)
            first = steps.calibrated("a-model", 4096, key={"shape": 1}, measure=measure, chosen=True, room=8 << 30)
            again = steps.calibrated("a-model", 4096, key={"shape": 1}, measure=measure, chosen=True, room=1 << 20)
        self.assertEqual((pinned.chunk, first.chunk, again.chunk), (4096, 4096, 4096))   # replayed whatever is free
        self.assertEqual(len(rooms), 2)

    def test_core_calibrates_the_spans_as_the_plugins_recorded_decision(self):
        from crit_plugins import decisions, policy
        measured = []

        def measure():
            measured.append(1)
            return {"timings": [[64, 0, 0.02], [256, 0, 0.05], [256, 4096, 0.09]], "peaks": [[256, 256 << 10]]}
        engine = policy.Policy(load=2)
        with engine.active():
            steps = Steps()
            budget = steps.calibrated("a-model", 256, key={"shape": 1}, measure=measure, seconds=0.5, deepest=4096)
            again = steps.calibrated("a-model", 256, key={"shape": 1}, measure=measure)
            row = decisions.settled("a-model", "spans")
        self.assertEqual(len(measured), 1)                       # settled once, replayed after
        self.assertEqual(budget.costs, again.costs)
        self.assertEqual(row["choice"]["m"], 1024.0)             # the most bytes a row took
        self.assertEqual((budget.seconds, again.seconds), (0.5, SECONDS))
        self.assertIn(budget, steps.budgets)


class StepContractTests(unittest.TestCase):
    """Step contract 3: the model plugin declares what it can take (its manifest's steps), its options leave the
    settings to Core (CORE), and Core chooses within both."""

    def test_core_chooses_within_what_the_model_declares(self):
        from crit_plugins.steps import CORE, LANES, PENDING, ACTIVATIONS
        plan = Steps().capable({"lanes": 3, "pending": 1})
        self.assertEqual((plan.lanes(CORE), plan.pending(CORE, 3)), (3, 1))   # Core's 4 and 2, within the model's
        self.assertEqual(plan.lanes(8), 3)                                     # a bound past what the model takes
        self.assertEqual(Steps().lanes(CORE), LANES)
        self.assertEqual(Steps().pending(CORE), PENDING)
        self.assertEqual(Steps().activations(CORE << 20), ACTIVATIONS)
        self.assertEqual(Steps().seconds(float(CORE)), SECONDS)
        self.assertEqual(Steps(max_concurrent_requests=2).capable({"lanes": 64}).lanes(CORE), 2)

    def test_model_template_leaves_the_settings_to_core_and_its_plugins_inherit_what_it_takes(self):
        # no second copy of Core's values: the core's options for Core's settings default to CORE, and a model
        # plugin extending it takes its steps
        import json
        from crit_plugins.manifest import load_manifest
        from crit_plugins.steps import CORE
        template = ROOT / "models" / "core" / "model-template"
        options = json.loads((template / "plugin.json").read_text(encoding="utf-8"))["options"]
        for name in ("concurrency", "pending", "activations_mib", "span_seconds"):
            self.assertEqual(options[name]["default"], CORE, name)
        core = load_manifest(template)["steps"]
        self.assertEqual(load_manifest(ROOT / "models" / "cache" / "llama-qwen3-model")["steps"], core)
        from crit_plugins.manifest import PluginError, _steps
        with self.assertRaisesRegex(PluginError, "most requests"):
            _steps({"lanes": 1}, {"fills": ["model"]}, "x")
        with self.assertRaisesRegex(PluginError, "model plugin"):
            _steps({"lanes": 4}, {"fills": ["attention"]}, "x")


if __name__ == "__main__":
    unittest.main()
