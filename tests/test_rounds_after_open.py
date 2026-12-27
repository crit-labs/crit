"""Native rounds whose graphs are captured after the engine opened (crit_plugins.rounds.captures "background"): held,
every decode step goes to step() until released, and reopen() swaps the launcher only while held."""
from contextlib import contextmanager, nullcontext
import ctypes
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))

from crit_core.native import ModelTurns, NativeError, NativeRounds, _LAUNCH, _WAIT  # noqa: E402
from crit_plugins import decisions, rounds  # noqa: E402
from crit_plugins.host import Lane  # noqa: E402
from crit_plugins.policy import Policy  # noqa: E402


class HeldRoundsTests(unittest.TestCase):
    def setUp(self):
        self.block = (ctypes.c_int32 * 8)()
        self.widths = (ctypes.c_int32 * 1)(1)
        self.native = NativeRounds(_LAUNCH(), _WAIT(), 11, ctypes.addressof(self.block), 8, 4, 1,
                                   ctypes.addressof(self.widths), 1)

    def test_held_rounds_send_every_step_to_step_until_released(self):
        self.assertFalse(self.native.asked(clear=True))
        self.native.hold()
        for _ in range(3):   # each step begins clearing the boundary; a held one stays asked
            self.assertTrue(self.native.asked(clear=True))
        self.native.release()
        self.assertTrue(self.native.asked(clear=True))   # the step that begins now is the last through step()
        self.assertFalse(self.native.asked())

    def test_reopen_swaps_the_launcher_only_while_held(self):
        closed = []
        self.native._closer = lambda user: (lambda: closed.append(user))
        self.native._close = self.native._closer(11)
        self.native._keep = ("lib", "tables", ())
        self.native._reopen = lambda graphs, logprob_graphs: (22, ("new", graphs, logprob_graphs))
        with self.assertRaises(NativeError):
            self.native.reopen({(1, 1): 5})
        self.native.hold()
        self.native.reopen({(1, 1): 5}, {(1, 1): 6})
        self.assertEqual(self.native.struct.user, 22)
        self.assertEqual(closed, [11])
        self.assertEqual(self.native._keep[1], ("new", {(1, 1): 5}, {(1, 1): 6}))
        self.native.close()
        self.assertEqual(closed, [11, 22])


class ModelTurnsTests(unittest.TestCase):
    """A step waiting for the model lock goes ahead of a capture waiting for it: the first request after a load
    takes its steps between captures instead of waiting for all of them."""

    def test_a_waiting_step_goes_before_a_waiting_capture(self):
        turns, order = ModelTurns(), []
        holding, release = threading.Event(), threading.Event()

        def first():
            with turns.step():
                holding.set()
                release.wait(5)
                order.append("first step")

        def capture():
            with turns.capture():
                order.append("capture")

        def step():
            with turns.step():
                order.append("second step")

        threads = [threading.Thread(target=first)]
        threads[0].start()
        holding.wait(5)
        threads.append(threading.Thread(target=capture))
        threads[1].start()
        time.sleep(.05)   # the capture waits for the lock the first step holds
        threads.append(threading.Thread(target=step))
        threads[2].start()
        deadline = time.monotonic() + 5
        while turns._waiting < 1 and time.monotonic() < deadline:
            time.sleep(.001)
        release.set()
        for thread in threads:
            thread.join(5)
        self.assertEqual(order, ["first step", "second step", "capture"])

    def test_a_capture_runs_at_once_when_no_step_waits_and_the_lock_is_reentrant(self):
        turns = ModelTurns()
        with turns.capture():
            with turns.step():   # the capture's own thread (a step the capture's model code runs)
                pass
        with turns.step(), turns.step():
            pass
        self.assertEqual(turns._waiting, 0)


class BackgroundTests(unittest.TestCase):
    """Rounds._native_later over a driver of its own: what the captures' thread does in which turn of the model."""

    def captured(self, close_at=None):
        """[(what the thread did, its turn or None)] and the engine's policy. close_at: the engine closes while the
        thread does this."""
        did, turns, model, policy = [], [], threading.Lock(), Policy(load=0)
        ended, closing, close = threading.Event(), threading.Event(), Lane.close

        def does(what):
            did.append((what, len(turns) if model.locked() else None))
            if what == close_at:
                threading.Thread(target=native.stop).start()
                closing.wait(5)

        def closed(lane):   # the last a close does: it waits for the captures' lane
            closing.set()
            close(lane)

        @contextmanager
        def guard():
            with model:
                turns.append(1)
                yield

        def settle(widths, mode, turn):
            for size in (4, 1):
                with turn():
                    does(f"time {size}")
            decisions.settle("rounds", "a decision", key={}, measure=lambda: does("decide") or 1, decide=lambda ms: ms)

        def failing():
            does("a prompt chunk")
            raise ValueError("no graph")
        native = SimpleNamespace(hold=lambda: None, reopen=lambda *graphs: does("reopen"),
                                 release=lambda: does("release"))
        cuda = SimpleNamespace(set_device=lambda index: None)
        driver = SimpleNamespace(
            torch=SimpleNamespace(cuda=cuda, device=lambda device: SimpleNamespace(index=0)), device="cuda:0",
            later_work=[failing, lambda: does("another")], width_policy=None, forms=(False,), graphs={}, graph_calls={},
            _settle_read_ahead=settle, _to_capture=lambda widths: [(2, 1), (1, 1)],
            _capture_native=lambda rows, width, mode: does(f"capture {rows}"), warm=lambda mode: does("warm"))
        with mock.patch.object(rounds.SpeculativeRounds, "native_rounds", lambda *args, **options: native), \
             mock.patch.object(Lane, "close", closed), mock.patch("sys.stderr"):
            with policy.active():
                rounds.Rounds._native_later(driver, None, [1, 1], "greedy", False)
            native.later(guard, ended.set)   # what the load does after the captures, but where the engine closes
            self.assertTrue((ended if close_at is None else closing).wait(5))
            native.stop()
        self.assertEqual(ended.is_set(), close_at is None)
        self.assertFalse(hasattr(driver, "native_failed"), getattr(driver, "native_failed", None))
        return did, policy

    def test_every_capture_and_every_timed_round_has_a_turn_of_its_own(self):
        did, policy = self.captured()
        self.assertEqual(did, [("time 4", 1), ("time 1", 2), ("decide", None), ("capture 2", 3), ("capture 1", 4),
                               ("a prompt chunk", 5), ("another", 6), ("warm", 7), ("reopen", 7), ("release", 7)])
        self.assertEqual(policy.decisions.settled("rounds", "a decision")["choice"], 1)   # the engine's own record

    def test_a_capture_that_fails_is_a_fallback_the_engines_facts_carry(self):
        policy, released, ended = Policy(load=0), [], threading.Event()
        native = SimpleNamespace(hold=lambda: None, release=lambda: released.append(1))

        def refused(rows, width, mode):
            raise RuntimeError("nothing gives memory back inside a capture")
        driver = SimpleNamespace(
            torch=SimpleNamespace(cuda=SimpleNamespace(set_device=lambda index: None),
                                  device=lambda device: SimpleNamespace(index=0)), device="cuda:0",
            _settle_read_ahead=lambda *asked: None, _to_capture=lambda widths: [(1, 1)], _capture_native=refused)
        with mock.patch.object(rounds.SpeculativeRounds, "native_rounds", lambda *args, **options: native), \
             mock.patch("sys.stderr"):
            with policy.active():
                rounds.Rounds._native_later(driver, None, [1], "greedy", False)
            native.later(nullcontext, ended.set)
            self.assertTrue(ended.wait(5))
            native.stop()
        self.assertEqual((released, policy.plain_steps), ([], {"rounds": [
            "their capture after the engine opened failed: RuntimeError: nothing gives memory back inside a capture"]}))

    def test_an_engine_that_closes_leaves_out_what_was_still_to_come(self):
        order = [what for what, _ in self.captured()[0]]
        for at, what in enumerate(order[:order.index("warm")]):
            with self.subTest(what):
                done = at + 1 if what != "time 1" else at + 2   # a decision that is measured is kept
                self.assertEqual([found for found, _ in self.captured(close_at=what)[0]], order[:done])


class CapturesSettingTests(unittest.TestCase):
    def test_load_by_default_background_when_asked_and_nothing_else(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("CRIT_CAPTURES", None)
            self.assertEqual(rounds.captures(), "load")
            os.environ["CRIT_CAPTURES"] = "background"
            self.assertEqual(rounds.captures(), "background")
            os.environ["CRIT_CAPTURES"] = "later"
            with self.assertRaises(Exception):
                rounds.captures()


if __name__ == "__main__":
    unittest.main()
