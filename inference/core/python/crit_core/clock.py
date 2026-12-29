"""The clock crit times an engine with: requests, steps and what crit serve reports of them.

Linux steers the clock that programs read (CLOCK_MONOTONIC, Python's perf_counter and monotonic) towards the time of day
it is told; under WSL2 that ran it 3 to 6 % fast, so every speed read that much too low. CLOCK_MONOTONIC_RAW is the same
counter without the steering. Core's runtime reads it too (core/src/runtime/clock.h), and so does crit Eval
(crit_eval.run.clock), so their figures agree. Deadlines and waits stay on time.monotonic(), which a sleep counts in;
sleep_until() waits for a moment on this one.
"""
import time

RAW = getattr(time, "CLOCK_MONOTONIC_RAW", None)


def now():
    """Seconds on the clock an engine is timed with; only differences mean something."""
    return time.perf_counter() if RAW is None else time.clock_gettime(RAW)


def sleep_until(moment):
    """Sleep to `moment` on now(): a sleep counts the system's seconds, which may be shorter."""
    while (left := moment - now()) > 0:
        time.sleep(left)
