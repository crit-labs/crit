"""What crit serve reports of a request is timed with the clock the system does not steer (crit_core.clock), as crit Eval
times it, whatever the steered one does (WSL2's ran 3 to 6 % fast)."""
from pathlib import Path
import re
import sys
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "inference" / "core" / "python"), str(ROOT / "api")]

from crit_core import clock  # noqa: E402

RUNTIME = ROOT / "inference" / "core" / "src" / "runtime"


class ClockTests(unittest.TestCase):
    @unittest.skipIf(clock.RAW is None, "the system has no unsteered clock")
    def test_it_is_the_unsteered_clock_and_evals(self):
        from crit_eval.run.clock import now
        for read in (clock.now, now):
            before = time.clock_gettime(clock.RAW)
            found = read()
            self.assertTrue(before <= found <= time.clock_gettime(clock.RAW))

    @unittest.skipIf(clock.RAW is None, "the system has no unsteered clock")
    def test_a_steered_clock_that_runs_fast_changes_no_request_s_seconds(self):
        from crit_api.metrics import Metrics
        real = time.perf_counter
        with mock.patch("time.perf_counter", lambda: 1000 * real()), mock.patch("time.monotonic", lambda: 1000 * real()):
            metrics = Metrics()
            timing = metrics.begin()
            time.sleep(0.01)
            metrics.dispatched(timing)
            metrics.end("openai", "completed", timing=timing)
        self.assertTrue(0.009 <= metrics.seconds < 5, metrics.seconds)   # 10 s and more by the steered clock

    @unittest.skipIf(clock.RAW is None, "the system has no unsteered clock")
    def test_a_start_is_timed_with_it(self):
        from crit_core.start import Start
        self.assertIs(Start().clock, clock.now)

    def test_a_sleep_to_a_moment_never_ends_before_it(self):
        moment, real, slept = clock.now() + 0.02, time.sleep, []

        def short(seconds):          # a system clock that runs fast ends a sleep early
            slept.append(seconds)
            real(seconds / 2)
        with mock.patch("time.sleep", short):
            clock.sleep_until(moment)
        self.assertGreaterEqual(clock.now(), moment)
        self.assertGreater(len(slept), 1)

    def test_nothing_that_times_a_request_reads_the_steered_clock(self):
        for path in ("api/crit_api/metrics.py", "api/crit_api/api_chat.py", "inference/core/python/crit_core/native.py"):
            self.assertNotRegex((ROOT / path).read_text(encoding="utf-8"), r"perf_counter|time\.monotonic", path)
        for path in sorted(RUNTIME.glob("*.cpp")) + sorted(RUNTIME.glob("*.h")):
            if path.name != "clock.h":
                self.assertIsNone(re.search("steady_clock", path.read_text(encoding="utf-8")), path.name)


if __name__ == "__main__":
    unittest.main()
