"""crit_plugins.rounds before a capture: collect_before_capture (a full garbage collection where none ran recently, else
the young generations only, so a load's dozens of captures in a row do not each walk every object) and warm_ups."""
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_plugins import rounds  # noqa: E402


class CollectBeforeCaptureTests(unittest.TestCase):
    def test_a_full_collection_at_most_every_full_collection_s(self):
        clock = [1000.0]
        with mock.patch.object(rounds, "_FULL_COLLECTED", [None]), \
                mock.patch.object(rounds.time, "monotonic", lambda: clock[0]), \
                mock.patch.object(rounds.gc, "collect") as collect:
            rounds.collect_before_capture()
            clock[0] += 1
            rounds.collect_before_capture()
            clock[0] += rounds.FULL_COLLECTION_S + 1
            rounds.collect_before_capture()
        self.assertEqual([c.args for c in collect.call_args_list], [(), (1,), ()])

    def test_a_drivers_first_capture_warms_twice_and_every_later_one_once(self):
        self.assertEqual((rounds.warm_ups(False), rounds.warm_ups(True)), (2, 1))


if __name__ == "__main__":
    unittest.main()
