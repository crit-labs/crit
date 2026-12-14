"""Native rounds whose graphs are captured after the engine opened (crit_plugins.rounds.captures "background"): held,
every decode step goes to step() until released, and reopen() swaps the launcher only while held."""
import ctypes
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))

from crit_core.native import NativeError, NativeRounds, _LAUNCH, _WAIT  # noqa: E402
from crit_plugins import rounds  # noqa: E402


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
